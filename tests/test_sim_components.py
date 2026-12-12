"""仿真管线组件测试 — SimPerception/PredictiveSafety/BasicSafety。

覆盖组件的核心行为与 Protocol 契约：
  - SimPerception: 无 gate 时读真值快照（source="truth"）；有 gate 时按
    ``observe(step, *, now)`` 交样本，并在显式时刻 ``get_ball_estimate``
    只读查询；重复 step 不二次融合，reset 换代次
  - PredictiveSafetyFilter: beta 递降 + X 平面墙 + 紧急制动 fallback
  - BasicSafetyFilter: 无预测的纯限位检查
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import src.ilqt.components.sim_component as sim_component_module
from src.ilqt.components.basic_safety import BasicSafetyFilter
from src.ilqt.components.execution_physics import refresh_kinematic_queries
from src.ilqt.components.predictive_safety import PredictiveSafetyFilter
from src.ilqt.components.protocols import (
    PerceptionComponent,
    SafetyComponent,
)
from src.ilqt.components.sim_component import SimComponent
from src.ilqt.components.sim_perception import SimPerception
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.tube_types import TubeConfig
from src.perception.ball_estimator import BallEstimator
from src.perception.ball_obs_gate import BallObservationGate
from src.real.config import RealRobotConfig
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_robot_limits,
)
from src.sim.rm65_env import RM65Env
from tests.test_active_dof_addressing import (
    _ACTIVE_DOF_INDICES,
    _NU,
    _NV,
    _FakeR1DExecutionEnv,
)

_CFG = RealRobotConfig()


def _build_planning_env() -> PlanningEnv:
    """构建位置模式 PlanningEnv（INIT_Q 位姿满足 X 平面墙，左臂位姿已设置）。"""
    env = PlanningEnv(dt=DT)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left
    return env


class _FakeBallEnv:
    """最小球环境：只提供真值读取与采样接口，不依赖 RM65Env 估计链。"""

    def __init__(self) -> None:
        self.pos = np.array([1.0, 2.0, 3.0])
        self.vel = np.array([0.0, -1.0, 0.0])

    def set_ball_state(self, pos: np.ndarray, vel: np.ndarray) -> None:
        """设置真值球状态。"""
        self.pos = np.asarray(pos, dtype=float).copy()
        self.vel = np.asarray(vel, dtype=float).copy()

    def get_ball_state(self) -> tuple[np.ndarray, np.ndarray]:
        """返回真值球状态 (pos, vel)。"""
        return self.pos.copy(), self.vel.copy()

    def get_ball_truth_state(self) -> tuple[np.ndarray, np.ndarray]:
        """与 get_ball_state 等价的真值入口。"""
        return self.get_ball_state()

    def get_ball_pos(self) -> np.ndarray:
        """返回真值球位置。"""
        return self.pos.copy()

    def get_ball_vel(self) -> np.ndarray:
        """返回真值球速度。"""
        return self.vel.copy()


def _rng_snapshot(rng: np.random.Generator) -> dict:
    """深拷贝随机数状态（断言噪声是否被消耗）。"""
    return copy.deepcopy(rng.bit_generator.state)


# ── Test 1: SimPerception ──────────────────────────────────────────────────


def test_sim_perception_reads_ball() -> None:
    """无 gate：get_ball_estimate 读真值快照，标注 source="truth"。"""
    env = _FakeBallEnv()
    pos = np.array([1.0, 2.0, 3.0])
    vel = np.array([0.0, 0.0, -1.0])
    env.set_ball_state(pos, vel)
    perc = SimPerception(env)

    estimate = perc.get_ball_estimate(step=3, state_at=0.015)
    assert estimate is not None
    assert estimate.source == "truth"
    assert estimate.sample_id == (0, 3)
    assert estimate.observed_at == 0.015
    assert estimate.state_at == 0.015
    np.testing.assert_array_equal(estimate.position, pos)
    np.testing.assert_array_equal(estimate.velocity, vel)
    assert perc.unavailable_reason is None


def test_sim_perception_truth_estimate_is_read_only_copy() -> None:
    """真值路径每次重新读取环境，查询时刻不推进任何内部状态。"""
    env = _FakeBallEnv()
    env.set_ball_state(np.array([1.0, 2.0, 3.0]), np.zeros(3))
    perc = SimPerception(env)

    early = perc.get_ball_estimate(step=0, state_at=0.0)
    later = perc.get_ball_estimate(step=1, state_at=0.5)
    assert early is not None and later is not None
    np.testing.assert_array_equal(later.position, early.position)
    assert later.observed_at == 0.5
    # 返回副本：改写估计不污染环境真值。
    early.position[0] = 99.0
    np.testing.assert_array_equal(env.get_ball_pos(), np.array([1.0, 2.0, 3.0]))


def test_sim_perception_obs_gate_reports_truth_sample() -> None:
    """有 gate：observe 采样环境真值并交门控，查询返回 filtered/observed。"""
    env = _FakeBallEnv()
    env.set_ball_state(np.array([1.0, 2.0, 3.0]), np.array([0.5, -1.0, 0.0]))
    gate = BallObservationGate(200, DT)
    perc = SimPerception(env, gate)

    perc.observe(step=0, now=0.0)
    assert gate.last_sample_id == (0, 0)
    assert gate.last_observation_time == 0.0
    estimate = perc.get_ball_estimate(step=0, state_at=0.0)
    assert estimate is not None
    assert estimate.source == "observed"
    np.testing.assert_array_equal(estimate.position, env.get_ball_pos())
    np.testing.assert_array_equal(estimate.velocity, env.get_ball_vel())


def test_sim_perception_duplicate_step_not_refiltered() -> None:
    """同一 step 重复 observe（同 sample_id）：不消耗噪声、不二次融合。"""
    env = _FakeBallEnv()
    rng = np.random.default_rng(0)
    kf = BallEstimator(dt=DT, pos_noise_std=0.01, vel_noise_std=0.1)
    gate = BallObservationGate(
        200, DT, noise_pos=0.01, noise_vel=0.1, kf=kf, rng=rng
    )
    perc = SimPerception(env, gate)

    perc.observe(step=0, now=0.0)
    rng_before = _rng_snapshot(rng)
    pos_before, vel_before = kf.state
    first = perc.get_ball_estimate(step=0, state_at=0.0)

    # 同一步重复采样：sample_id 相同 → 必须被门控忽略。
    env.set_ball_state(np.array([9.0, 9.0, 9.0]), np.zeros(3))
    perc.observe(step=0, now=0.0)

    assert rng.bit_generator.state == rng_before
    pos_after, vel_after = kf.state
    np.testing.assert_array_equal(pos_after, pos_before)
    np.testing.assert_array_equal(vel_after, vel_before)
    second = perc.get_ball_estimate(step=0, state_at=0.0)
    assert first is not None and second is not None
    np.testing.assert_array_equal(second.position, first.position)
    np.testing.assert_array_equal(second.velocity, first.velocity)


def test_sim_perception_reset_bumps_generation() -> None:
    """reset 换代次：同样的 step=0 样本不再被视为重复。"""
    env = _FakeBallEnv()
    gate = BallObservationGate(200, DT)
    perc = SimPerception(env, gate)

    perc.observe(step=0, now=0.0)
    first = perc.get_ball_estimate(step=0, state_at=0.0)
    assert first is not None
    assert first.sample_id == (0, 0)

    perc.reset()
    assert gate.last_observation_time is None
    assert gate.last_sample_id is None
    perc.observe(step=0, now=0.0)
    second = perc.get_ball_estimate(step=0, state_at=0.0)
    assert second is not None
    assert second.sample_id == (1, 0)
    assert gate.last_sample_id == (1, 0)


def test_sim_perception_forwards_unavailable_reason() -> None:
    """门控拒绝样本的原因通过 SimPerception 转发；无 gate 时为 None。"""
    env = _FakeBallEnv()
    gate = BallObservationGate(200, DT)
    perc = SimPerception(env, gate)

    # 首帧（step=0）带仿真已知初态速度，门控接纳后可查询。
    perc.observe(step=0, now=0.01)
    assert perc.unavailable_reason is None
    # 乱序样本：时刻早于最后接纳时刻。
    perc.observe(step=2, now=0.0)
    assert perc.unavailable_reason == "out_of_order_observation"

    truth_only = SimPerception(env)
    assert truth_only.unavailable_reason is None


# ── Test 2: PredictiveSafetyFilter ─────────────────────────────────────────


def test_predictive_safety_beta_descent() -> None:
    """INIT_Q 位姿 + 限位内 u → 通过安全检查（无需 beta 递降）。"""
    env = _build_planning_env()
    limits = build_robot_limits(env, _CFG)
    safety = PredictiveSafetyFilter(env, limits, is_position_mode=True)
    safety.k_hit_remaining = 99  # 无终段豁免，全程施加 qdot/TCP 检查

    u_cmd = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    arm_state = env.get_arm_state()
    _safe_u, is_safe = safety.filter(u_cmd, arm_state)

    assert is_safe
    # 预测应在 env 状态被恢复后不改变读数
    np.testing.assert_array_almost_equal(env.get_arm_state(), arm_state)


def test_predictive_safety_emergency_fallback() -> None:
    """当前位姿即违反 q 上限 → 全部 beta 失败 → 紧急 hold q（位置模式，视为安全）。

    紧急制动是最后一道防线：当所有 beta（含 beta=0 保持）预测都违反硬约束时触发。
    本测试人为收紧 q_upper 至当前位姿之下，使任何预测都超上限。
    """
    env = _build_planning_env()
    limits = build_robot_limits(env, _CFG)
    # 收紧 q 上限：使 INIT_Q 各关节 q 均超出上限 → 任何预测都违反 q upper
    limits.q_upper = np.array([-10.0] * 6)
    safety = PredictiveSafetyFilter(env, limits, is_position_mode=True)
    safety.k_hit_remaining = 99

    arm_state = env.get_arm_state()
    u_cmd = np.array([0.1] * 6)
    safe_u, is_safe = safety.filter(u_cmd, arm_state)

    assert is_safe  # 紧急保持视为安全（episode 不中止）
    assert safety.emergency_stop_count == 1
    # 位置模式紧急制动 → 保持当前 q
    np.testing.assert_array_almost_equal(safe_u, arm_state[:6])
    # env 状态应被恢复
    np.testing.assert_array_almost_equal(env.get_arm_state(), arm_state)


# ── Test 3: BasicSafetyFilter ──────────────────────────────────────────────


def test_basic_safety_limit_check() -> None:
    """超限 q_desired → is_safe=False；限位内 → True。"""
    safety = BasicSafetyFilter(
        q_lower=-np.ones(6),
        q_upper=np.ones(6),
        max_qdot=np.ones(6) * 10.0,
    )
    arm = np.zeros(12)  # q=0, qdot=0

    u_over = np.array([5.0] * 6)  # 超出 [-1, 1]
    _, is_safe = safety.filter(u_over, arm)
    assert not is_safe

    u_ok = np.array([0.5] * 6)  # 在限位内
    safe_u, is_safe = safety.filter(u_ok, arm)
    assert is_safe
    # 通过时 u 不被修改
    np.testing.assert_array_almost_equal(safe_u, u_ok)


def test_basic_safety_qdot_violation() -> None:
    """关节速度超限 → is_safe=False。"""
    safety = BasicSafetyFilter(
        q_lower=-np.ones(6),
        q_upper=np.ones(6),
        max_qdot=np.ones(6) * 1.0,
    )
    arm = np.zeros(12)
    arm[6:] = 5.0  # qdot 超限
    _, is_safe = safety.filter(np.zeros(6), arm)
    assert not is_safe


# ── Protocol 契约 ───────────────────────────────────────────────────────────


def test_components_satisfy_protocols() -> None:
    """所有组件满足对应的 @runtime_checkable Protocol。"""
    env = _build_planning_env()
    limits = build_robot_limits(env, _CFG)

    assert isinstance(SimPerception(env), PerceptionComponent)
    assert isinstance(
        PredictiveSafetyFilter(env, limits, is_position_mode=True), SafetyComponent
    )
    assert isinstance(
        BasicSafetyFilter(-np.ones(6), np.ones(6), np.ones(6) * 10.0), SafetyComponent
    )


# ── BasicSafetyFilter 构造警告 ──────────────────────────────────────────────


class TestBasicSafetyFilterWarning:
    """BasicSafetyFilter 构造时应发出 RuntimeWarning（标记为不完整）。"""

    def test_construction_emits_warning(self):
        """构造 BasicSafetyFilter 时触发 RuntimeWarning，警告缺少 TCP 检查。"""
        import numpy as np

        from src.ilqt.components.basic_safety import BasicSafetyFilter
        with pytest.warns(RuntimeWarning, match="TCP"):
            BasicSafetyFilter(
                q_lower=-np.ones(6), q_upper=np.ones(6),
                max_qdot=np.ones(6) * 10,
            )


# ── PT-R1-01：执行层广义力按绑定主动 dof 地址采集 ──────────────────────


def test_effort_excludes_ball_and_inactive_dofs() -> None:
    """tau_history 只取主动关节 dof；球/非主动 dof 不得混入（R1D 执行布局）。

    主体 fake 与等价覆盖见 tests/test_active_dof_addressing.py（PT-R1-01）；
    本 node 名与计划验收（tuning:T01）一致。
    """
    from tests.test_active_dof_addressing import (
        _ACTIVE_DOF_INDICES,
        _NU,
        _FakeR1DExecutionEnv,
        _fill_effort,
        _prepare_step,
        _sim,
    )

    env = _FakeR1DExecutionEnv()
    actuator, applied = _fill_effort(env)
    component = _sim(env)
    _prepare_step(component)
    component.execute(np.zeros(_NU, dtype=np.float64))

    expected = (
        actuator[list(_ACTIVE_DOF_INDICES)] + applied[list(_ACTIVE_DOF_INDICES)]
    )
    np.testing.assert_array_equal(component.tau_history[0], expected)
    # 鉴别力：旧 [:nu] 前缀会把球 dof 0..6 的广义力混入，结果不同。
    prefix_expected = actuator[:_NU] + applied[:_NU]
    assert not np.array_equal(expected, prefix_expected)


# ── Test 6: R1-12 保持控制律唯一实现（wait 与无计划启动步共享） ─────────────


class _HoldFakeEnv:
    """仅覆盖保持控制与单步执行所需接口的最小执行环境替身。"""

    def __init__(self, nq: int = 7, dt: float = 0.01) -> None:
        self.NQ = nq
        self.NU = nq
        self.dt = dt
        self.control_range = np.tile(
            np.array([-50.0, 50.0], dtype=np.float64), (nq, 1),
        )
        self._x = np.zeros(2 * nq, dtype=np.float64)
        self._ball = np.array([0.3, 0.0, 1.0], dtype=np.float64)
        self._ball_vel = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        # 无真实接触：单步执行只走诊断/六类 history 记录路径。
        self.data = type(
            "Data", (), {
                "ncon": 0,
                "contact": [],
                "qfrc_actuator": np.zeros(nq, dtype=np.float64),
                "qfrc_applied": np.zeros(nq, dtype=np.float64),
            },
        )()
        self.steps = 0

    def get_arm_state(self) -> np.ndarray:
        return self._x.copy()

    def set_arm_collision(self, enabled: bool) -> None:
        self.collision = bool(enabled)

    def step_full(
        self, u_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._x[: self.NQ] = np.asarray(u_cmd, dtype=np.float64)
        self.steps += 1
        return self._x.copy(), self._ball.copy(), self._ball_vel.copy()

    def get_ball_pos(self) -> np.ndarray:
        return self._ball.copy()

    def get_ball_vel(self) -> np.ndarray:
        return self._ball_vel.copy()

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_normal(self) -> np.ndarray:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def get_racket_face_speed(self) -> float:
        return 0.0


def _hold_component(
    env: _HoldFakeEnv, *, is_position_mode: bool,
) -> SimComponent:
    nq = int(env.NQ)
    return SimComponent(
        env=env,
        robot_limits=type(
            "Limits", (), {"qdot_max": np.full(nq, 10.0, dtype=np.float64)},
        )(),
        init_q=np.zeros(nq, dtype=np.float64),
        is_position_mode=is_position_mode,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        active_dof_indices=tuple(range(nq)),
    )


def test_hold_control_law_is_shared_between_wait_and_unplanned_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-12：wait 与无计划启动保持步共用唯一实现，冻结 q_hold 由调用方传入。

    B2/S6：首飞专属 ``SimComponent.advance_ball`` 已退休；其“进入时冻结
    ``q_hold``、逐物理步保持”的语义由 Runner WAIT 路径承担——Runner 进入
    时冻结一次 ``q_hold``，每个物理步用当前状态重新求控制并经唯一无计划
    入口 ``execute_unplanned`` 执行。本用例按同一调用面验证共享保持律。
    """
    calls: list[dict[str, object]] = []
    original = sim_component_module._hold_control_for

    def _recording(arm_state, *, q_hold, is_position_mode, control_range):
        calls.append(
            {
                "arm": np.asarray(arm_state, dtype=np.float64).copy(),
                "q_hold": np.asarray(q_hold, dtype=np.float64).copy(),
                "is_position_mode": bool(is_position_mode),
            },
        )
        return original(
            arm_state,
            q_hold=q_hold,
            is_position_mode=is_position_mode,
            control_range=control_range,
        )

    monkeypatch.setattr(
        sim_component_module, "_hold_control_for", _recording,
    )
    env = _HoldFakeEnv()
    component = _hold_component(env, is_position_mode=False)
    q_hold = np.full(env.NQ, 0.2, dtype=np.float64)
    arm = np.concatenate(
        [q_hold + 0.1, np.full(env.NQ, -0.3, dtype=np.float64)],
    )
    env_initial_arm = env.get_arm_state()
    # Runner WAIT 路径：进入时冻结一次 q_hold；此后每步用当前状态重新求控制。
    frozen_q_hold = env_initial_arm[: env.NQ].copy()

    wait_u = component.wait_hold_control(arm, q_hold=q_hold)
    for k in range(2):
        step_u = component.wait_hold_control(
            env.get_arm_state(), q_hold=frozen_q_hold,
        )
        component.execute_unplanned(
            step_u, control_source="startup_hold", physical_step=k,
        )

    # wait 1 次 + 无计划启动保持 2 个物理步，全部走同一实现。
    assert len(calls) == 3
    assert all(call["is_position_mode"] is False for call in calls)
    # wait 用调用方传入的状态与 q_hold；无计划启动步冻结进入时的 env 状态。
    np.testing.assert_array_equal(calls[0]["arm"], arm)
    np.testing.assert_array_equal(calls[0]["q_hold"], q_hold)
    for call in calls[1:]:
        np.testing.assert_array_equal(call["arm"], env_initial_arm)
        np.testing.assert_array_equal(
            call["q_hold"], env_initial_arm[: env.NQ],
        )

    # 力矩模式 wait 保持律与独立参考公式一致。
    reference = np.clip(
        100.0 * (q_hold - arm[: env.NQ]) - 10.0 * arm[env.NQ:],
        env.control_range[:, 0],
        env.control_range[:, 1],
    )
    np.testing.assert_array_equal(wait_u, reference)
    # 无计划启动两物理步的 history 控制与其冻结目标一致（env 初始 q=0）。
    hold_reference = np.clip(
        100.0 * (env_initial_arm[: env.NQ] - env_initial_arm[: env.NQ])
        - 10.0 * env_initial_arm[env.NQ:],
        env.control_range[:, 0],
        env.control_range[:, 1],
    )
    np.testing.assert_array_equal(
        np.asarray(component.U_history[0]), hold_reference,
    )
    np.testing.assert_array_equal(
        np.asarray(component.U_history[1]), hold_reference,
    )
    assert env.steps == 2
    # 无计划入口的真实执行事实：物理步前进、逻辑步保持 0、来源为启动保持。
    assert component.physical_step == 2
    assert component._step_count == 0
    assert component.completed_execute_count == 2
    facts = component.last_executed_facts
    assert facts is not None
    assert facts["control_source"] == "startup_hold"
    assert facts["execution_kind"] == "unplanned"
    assert facts["logical_step"] == 0
    assert facts["physical_step_count"] == 2
    assert facts["history_committed"] is True

    # 位置模式：wait 直接保持调用方冻结目标；无计划启动步保持 env 进入时 q。
    position_env = _HoldFakeEnv()
    position_component = _hold_component(position_env, is_position_mode=True)
    position_frozen_q_hold = position_env.get_arm_state()[
        : position_env.NQ
    ].copy()
    position_u = position_component.wait_hold_control(arm, q_hold=q_hold)
    position_step_u = position_component.wait_hold_control(
        position_env.get_arm_state(), q_hold=position_frozen_q_hold,
    )
    position_component.execute_unplanned(
        position_step_u, control_source="startup_hold", physical_step=0,
    )
    np.testing.assert_array_equal(position_u, q_hold)
    assert position_component.physical_step == 1
    np.testing.assert_array_equal(
        np.asarray(position_component.U_history[0]),
        np.zeros(position_env.NQ, dtype=np.float64),
    )


# ── B2/S6：首飞退出后的行为迁移（原 test_first_plan_flight_history.py） ─────
#
# 首飞模式整体退休（``EpisodeRunner.run`` 不再接收 ``first_plan_flight``，
# ``SimComponent.advance_ball`` 已删除）；其中仍有效的通用行为迁到唯一无计划
# 入口：Runner WAIT 路径先 ``wait_hold_control`` 求控制，再逐物理步
# ``execute_unplanned(control_source="startup_hold", physical_step=k)`` 执行。
# 下列夹具为半隐式欧拉积分环境，不加载 MuJoCo、不跑完整回合。

# 初始位形/速度取非零值：旧实现“每步取当前 q”会立刻产生可观测漂移。
_HOLD_Q0 = np.array(
    [0.10, -0.20, 0.30, 0.05, -0.15, 0.25, -0.10], dtype=np.float64,
)
_HOLD_QDOT0 = np.array(
    [0.50, -0.40, 0.30, -0.20, 0.10, -0.05, 0.04], dtype=np.float64,
)


class _IntegratingHoldEnv(_FakeR1DExecutionEnv):
    """半隐式欧拉积分执行环境替身：q += dt*qdot；qdot += dt*u。

    与真实 ``step_full`` 一样：一次调用只推进一个 ``dt``，返回
    ``(arm_state, ball_pos, ball_vel)``。步前状态与所有 ``step_full`` 入参
    都被记录，供“保持目标是否固定”的断言使用。
    """

    def __init__(self, q0: np.ndarray, qdot0: np.ndarray) -> None:
        super().__init__()
        q0 = np.asarray(q0, dtype=np.float64)
        qdot0 = np.asarray(qdot0, dtype=np.float64)
        assert q0.shape == (int(self.NQ),) and qdot0.shape == (int(self.NQ),)
        self._state[: self.NQ] = q0
        self._state[self.NQ:] = qdot0
        self.step_full_calls = 0
        self.executed_u: list[np.ndarray] = []
        self.pre_states: list[np.ndarray] = []
        # 力矩记录判据：所有 dof 取可区分值，错误索引会立刻暴露。
        self.data.qfrc_actuator = np.linspace(1.0, 2.0, _NV)
        self.data.qfrc_applied = np.linspace(-0.5, 0.5, _NV)

    def get_arm_state(self) -> np.ndarray:
        """返回当前臂状态 [q(n), qdot(n)]（模拟真实执行环境接口）。"""
        return self._state.copy()

    def step_full(
        self, u_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """半步显式欧拉（先位置后速度），并记录调用证据。"""
        u = np.asarray(u_cmd, dtype=np.float64)
        self.step_full_calls += 1
        self.executed_u.append(u.copy())
        q_before = self._state[: self.NQ].copy()
        qdot_before = self._state[self.NQ:].copy()
        self.pre_states.append(self._state.copy())
        dt = float(self.dt)
        self._state[: self.NQ] = q_before + dt * qdot_before
        self._state[self.NQ:] = qdot_before + dt * u[: self.NQ]
        return self._state.copy(), self.get_ball_pos(), self.get_ball_vel()


def _integrating_component(
    env: _IntegratingHoldEnv, *, is_position_mode: bool = False,
) -> SimComponent:
    """构造被测 ``SimComponent``（R1D 布局，无 X 墙）。"""
    return SimComponent(
        env=env,
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NU, dtype=np.float64),
        is_position_mode=is_position_mode,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        active_dof_indices=_ACTIVE_DOF_INDICES,
    )


def _unplanned_hold_steps(
    component: SimComponent,
    env: _IntegratingHoldEnv,
    step_count: int,
) -> np.ndarray:
    """按 Runner WAIT 调用面执行 ``step_count`` 个无计划启动保持步。

    冻结 ``q_hold`` 只在进入时取一次（与 Runner 相同）；每个物理步用当前
    臂状态重新求控制并交给唯一无计划执行入口。

    Returns:
        进入时冻结的 ``q_hold`` 副本。
    """
    frozen_q_hold = env.get_arm_state()[: int(env.NQ)].copy()
    for k in range(int(step_count)):
        step_u = component.wait_hold_control(
            env.get_arm_state(), q_hold=frozen_q_hold,
        )
        component.execute_unplanned(
            step_u, control_source="startup_hold", physical_step=k,
        )
    return frozen_q_hold


def _six_histories(component: SimComponent) -> list[list[Any]]:
    """按设计合同顺序返回六类逐物理步 history。"""
    return [
        component.X_history,
        component.U_history,
        component.ball_pos_history,
        component.ball_vel_history,
        component.tcp_speed_history,
        component.tau_history,
    ]


def _implied_torque_target(
    u: np.ndarray, q_before: np.ndarray, qdot_before: np.ndarray,
) -> np.ndarray:
    """由力矩模式控制律反解隐含保持目标：q = q_before + (u + 10 qdot)/100。"""
    return q_before + (u + 10.0 * qdot_before) / 100.0


def test_unplanned_hold_target_is_frozen_at_entry() -> None:
    """力矩模式：每步隐含目标恒等于进入时冻结的 q_hold（不随当前 q 漂移）。"""
    env = _IntegratingHoldEnv(_HOLD_Q0, _HOLD_QDOT0)
    component = _integrating_component(env)

    frozen_q_hold = _unplanned_hold_steps(component, env, 4)

    np.testing.assert_array_equal(frozen_q_hold, _HOLD_Q0)
    assert env.step_full_calls == 4
    # 每步的控制都指向同一个进入时目标，而不是“当时的当前位形”。
    for pre_state, u in zip(env.pre_states, env.executed_u):
        implied = _implied_torque_target(
            u, pre_state[: env.NQ], pre_state[env.NQ:],
        )
        np.testing.assert_allclose(implied, _HOLD_Q0, rtol=0.0, atol=1e-12)
    # fake 环境确实在运动：末步步前位置已偏离初值（旧实现会据此漂移）。
    assert not np.allclose(env.pre_states[-1][: env.NQ], _HOLD_Q0)
    assert not np.allclose(
        env.pre_states[-1][: env.NQ], env.pre_states[0][: env.NQ],
    )


def test_unplanned_position_mode_hold_repeats_entry_configuration() -> None:
    """位置模式：每步 U 恒等于进入时冻结的 q_hold（固定，不随步进更新）。"""
    env = _IntegratingHoldEnv(_HOLD_Q0, _HOLD_QDOT0)
    component = _integrating_component(env, is_position_mode=True)

    _unplanned_hold_steps(component, env, 4)

    assert env.step_full_calls == 4
    for u in env.executed_u:
        np.testing.assert_array_equal(u, _HOLD_Q0)


def test_unplanned_steps_record_six_histories_and_advance_physical_step() -> None:
    """无计划物理步：六类 history 同长同口径，且只推进权威物理步号。"""
    env = _IntegratingHoldEnv(_HOLD_Q0, _HOLD_QDOT0)
    component = _integrating_component(env)

    _unplanned_hold_steps(component, env, 4)

    assert [len(history) for history in _six_histories(component)] == [4] * 6
    # X / U / ball_pos / ball_vel 与最后一步真实状态一致。
    np.testing.assert_array_equal(component.X_history[-1], env.get_arm_state())
    np.testing.assert_array_equal(component.U_history[-1], env.executed_u[-1])
    np.testing.assert_array_equal(
        component.ball_pos_history[-1], env.get_ball_pos(),
    )
    np.testing.assert_array_equal(
        component.ball_vel_history[-1], env.get_ball_vel(),
    )
    # tcp_speed_history = norm(env.get_ee_vel())（fake 恒为 0）。
    assert component.tcp_speed_history == [0.0, 0.0, 0.0, 0.0]
    # tau_history = 主动 dof 的 qfrc_actuator + qfrc_applied（不是 [:nu] 前缀）。
    active = list(_ACTIVE_DOF_INDICES)
    expected_tau = env.data.qfrc_actuator[active] + env.data.qfrc_applied[active]
    assert expected_tau.shape == (_NU,)
    for tau in component.tau_history:
        np.testing.assert_array_equal(tau, expected_tau)

    # R1-P05：无计划步只推进真实物理步，主循环逻辑步保持 0。
    assert component.physical_step == 4
    assert component.prediction_facts().step == 4
    assert component._step_count == 0
    assert component.completed_execute_count == 4
    facts = component.last_executed_facts
    assert facts is not None
    assert facts["physical_step_index"] == 3
    assert facts["physical_step_count"] == 4
    assert facts["logical_step"] == 0
    assert facts["control_source"] == "startup_hold"
    assert facts["execution_kind"] == "unplanned"
    assert facts["history_committed"] is True


# ── S2：尾段单步唯一执行入口 execute_post_hit_step ─────────────────────
#
# post_hit 保持段不再旁路直调 execution.step_full，也不再从外部反射调用
# _record_step_histories；物理推进、权威物理步递增、运动学刷新、X 墙锁存
# 与 6 类 history 原子写入统一走 SimComponent.execute_post_hit_step。

_RM65_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
)
# 非零初始关节速度：保证一个 0.005 s 物理步的 TCP 位移可观测（非零）。
_REAL_QDOT0 = np.array(
    [0.30, -0.20, 0.15, -0.10, 0.08, -0.05], dtype=np.float64,
)


def _build_real_rm65_env() -> RM65Env:
    """构建真实 RM65 执行环境（力矩模式，dt=0.005，非零初始关节速度）。"""
    env = RM65Env(_RM65_MODEL_PATH, dt=0.005)
    env.reset(INIT_Q)
    env.set_arm_state(
        np.concatenate(
            [np.asarray(INIT_Q, dtype=np.float64), _REAL_QDOT0],
        ),
    )
    return env


def _real_rm65_component(
    env: RM65Env,
    *,
    x_wall_enabled: bool = False,
    x_wall_limit: float | None = None,
    hard_x_body_ids: list[int] | None = None,
) -> SimComponent:
    """在真实 RM65Env 上构造被测组件（主动 dof 由真实模型事实推导）。"""
    return SimComponent(
        env=env,
        robot_limits=SimpleNamespace(
            qdot_max=np.full(env.NU, 10.0, dtype=np.float64),
        ),
        init_q=np.asarray(INIT_Q, dtype=np.float64).copy(),
        is_position_mode=False,
        hard_x_body_ids=[] if hard_x_body_ids is None else hard_x_body_ids,
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=float(env.dt),
        x_wall_enabled=x_wall_enabled,
        x_wall_limit=x_wall_limit,
    )


class _PostHitFakeEnv:
    """尾段单步接口的窄替身环境（不加载 MuJoCo 模型、不推进真实物理）。

    只提供 ``execute_post_hit_step`` 的物理步进与记录读取面；``step_full``
    真实推进替身臂状态并像真实环境一样返回非 ``None`` 第 3 项球速真值
    （生产实现不采用该旁路，步后球速统一经 ``get_ball_vel()`` 单轨读取）。
    """

    NQ = 6
    NU = 6

    def __init__(self) -> None:
        self.dt = 0.005
        self.control_range = np.tile(
            np.array([-100.0, 100.0], dtype=np.float64), (self.NU, 1),
        )
        self._arm_state = np.zeros(2 * self.NQ, dtype=np.float64)
        self.ball_pos = np.array([0.30, 0.0, 1.0], dtype=np.float64)
        self.ball_vel = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        self.step_count = 0
        self.data = SimpleNamespace(
            ncon=0,
            contact=[],
            xpos=np.zeros((2, 3), dtype=np.float64),
            qfrc_actuator=np.linspace(1.0, 2.0, self.NQ),
            qfrc_applied=np.linspace(-0.5, 0.5, self.NQ),
        )

    def get_arm_state(self) -> np.ndarray:
        return self._arm_state.copy()

    def step_full(
        self, u_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.step_count += 1
        self._arm_state[: self.NQ] = np.asarray(u_cmd, dtype=np.float64)
        return (
            self._arm_state.copy(),
            self.ball_pos.copy(),
            self.ball_vel.copy(),
        )

    def get_ball_pos(self) -> np.ndarray:
        return self.ball_pos.copy()

    def get_ball_vel(self) -> np.ndarray:
        return self.ball_vel.copy()

    def get_ee_pos(self) -> np.ndarray:
        return np.array([0.10, 0.20, 0.30], dtype=np.float64)

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_normal(self) -> np.ndarray:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def get_racket_face_speed(self) -> float:
        return 0.0

    def set_arm_collision(self, enabled: bool) -> None:
        self.collision = bool(enabled)


class _BallVelRuntimeErrorEnv(_PostHitFakeEnv):
    """``get_ball_vel`` 抛普通异常的替身环境（模拟击球后观测链路故障）。"""

    def get_ball_vel(self) -> np.ndarray:
        raise RuntimeError("vel boom")


def _fake_component(env: _PostHitFakeEnv) -> SimComponent:
    """窄替身环境上的被测组件（显式注入主动 dof 地址）。"""
    return SimComponent(
        env=env,
        robot_limits=SimpleNamespace(
            qdot_max=np.full(env.NU, 10.0, dtype=np.float64),
        ),
        init_q=np.zeros(env.NQ, dtype=np.float64),
        is_position_mode=False,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        active_dof_indices=tuple(range(env.NU)),
    )


def test_execute_post_hit_step_advances_physical_step_and_isolates_main_metrics() -> None:
    """尾段单步只推进权威物理步与 6 类 history，不污染主段指标/诊断/击球态。"""
    env = _build_real_rm65_env()
    component = _real_rm65_component(env)
    refresh_kinematic_queries(env)
    tcp_before = env.get_ee_pos().copy()

    result = component.execute_post_hit_step(np.zeros(env.NU, dtype=np.float64))

    assert isinstance(result, sim_component_module.PostHitStepResult)
    assert result.observation_error is None
    assert component.physical_step == 1
    assert component.prediction_facts().step == 1
    # 主段计数全部保持 0：尾段不是 execute/execute_unplanned。
    assert component.logical_step == 0
    assert component.total_mpc_steps == 0
    assert component.completed_execute_count == 0
    assert component.execute_attempts == 0
    # 5 类主段诊断历史不得追加。
    for name in (
        "distances_history",
        "normal_align_history",
        "ball_near_history",
        "tube_ready_history",
        "pos_error_history",
    ):
        assert len(getattr(component, name)) == 0, f"{name} 不得被尾段写入"
    assert component.ball_was_hit is False
    # 6 类逐物理步 history 各追加 1 帧。
    assert [len(history) for history in _six_histories(component)] == [1] * 6

    # 返回的 tcp_pos 是刷新运动学后的当步最新值，且与步前不同（非滞后一步）。
    refresh_kinematic_queries(env)
    np.testing.assert_array_equal(result.tcp_pos, env.get_ee_pos())
    assert not np.array_equal(result.tcp_pos, tcp_before)
    assert float(np.linalg.norm(result.tcp_pos - tcp_before)) > 0.0


def test_execute_post_hit_step_latches_x_wall_and_keeps_frame() -> None:
    """尾段单步越 X 墙：锁存停止原因，同时保留已执行的该帧 6 类 history。"""
    env = _build_real_rm65_env()
    # world body xpos[0, 0] 恒为 0；阈值 -10.0 保证本步必然判越墙。
    component = _real_rm65_component(
        env,
        x_wall_enabled=True,
        x_wall_limit=-10.0,
        hard_x_body_ids=[0],
    )

    component.execute_post_hit_step(np.zeros(env.NU, dtype=np.float64))

    assert component.execution_stop_reason == "x_wall_violation"
    assert component.physical_step == 1
    assert [len(history) for history in _six_histories(component)] == [1] * 6


def test_execute_post_hit_step_handles_ball_vel_observation_error_with_nan() -> None:
    """step_full 已成功但球速观测抛异常：保留该帧、球速记 NaN 并标记观测错误。"""
    env = _BallVelRuntimeErrorEnv()
    component = _fake_component(env)

    result = component.execute_post_hit_step(np.zeros(env.NU, dtype=np.float64))

    assert env.step_count == 1
    assert component.physical_step == 1
    assert np.isnan(result.ball_vel).all()
    assert result.observation_error is not None
    assert result.observation_error == (
        "post-hit observation failed after executed step: RuntimeError: vel boom"
    )
    assert [len(history) for history in _six_histories(component)] == [1] * 6
    assert np.isnan(component.ball_vel_history[-1]).all()


def test_execute_post_hit_step_real_env_reads_ball_vel_through_single_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实 RM65Env 的球速观测故障也必须被尾段单步捕获（R6-C 单轨契约）。

    ``RM65Env.step_full`` 第 3 项恒返回非 None 球速真值；若实现按“非 None
    直接采用”短路，则真实环境上 ``get_ball_vel()`` 的观测异常降级分支不可
    达，尾段会退化为安全滤波拒绝而非“保留已执行帧并标记 observation_error”。
    本用例在真实环境上注入观测故障，断言单轨读取、物理步推进、帧保留与
    NaN 标记同时成立；重建完整真实链路由
    ``tests/test_r6_real_execution_evidence.py`` 的 ``-k observation`` 覆盖。
    """
    env = _build_real_rm65_env()
    component = _real_rm65_component(env)
    observation_error = (
        "观测链路注入故障：ball_vel unavailable (boost::bad_any_cast)"
    )

    def _raising_get_ball_vel(self: RM65Env) -> np.ndarray:
        """模拟真实执行环境步后球速观测链路故障。"""
        raise RuntimeError(observation_error)

    monkeypatch.setattr(RM65Env, "get_ball_vel", _raising_get_ball_vel)

    result = component.execute_post_hit_step(np.zeros(env.NU, dtype=np.float64))

    assert component.physical_step == 1
    assert np.isnan(result.ball_vel).all()
    assert result.observation_error == (
        "post-hit observation failed after executed step: "
        f"RuntimeError: {observation_error}"
    )
    # 已执行帧不丢：6 类 history 仍各追加 1 帧，球速以 NaN 显式标记缺失。
    assert [len(history) for history in _six_histories(component)] == [1] * 6
    assert np.isnan(component.ball_vel_history[-1]).all()


def test_execute_post_hit_step_rolls_back_half_frame_on_record_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """记录中途抛错：物理步已推进不回退，6 类 history 回滚且锁存 post_hit 证据。"""
    env = _build_real_rm65_env()
    component = _real_rm65_component(env)
    assert [len(history) for history in _six_histories(component)] == [0] * 6

    def _partial_then_raise(
        self: SimComponent, *args: Any, **kwargs: Any,
    ) -> None:
        self.X_history.append(np.zeros(2 * int(self._nq), dtype=np.float64))
        self.U_history.append(np.zeros(int(self._nu), dtype=np.float64))
        raise RuntimeError("disk/mem")

    monkeypatch.setattr(
        SimComponent, "_record_step_histories", _partial_then_raise,
    )

    with pytest.raises(RuntimeError, match="disk/mem"):
        component.execute_post_hit_step(np.zeros(env.NU, dtype=np.float64))

    assert component.physical_step == 1, "已推进物理步不得因记录故障回退"
    assert [len(history) for history in _six_histories(component)] == [0] * 6
    error = component.record_error
    assert error is not None
    assert error["source"] == "post_hit"
    assert error["error_type"] == "RuntimeError"
    assert error["physical_step_index"] == 0
    assert error["physical_step_count"] == 1
    assert error["history_truncated"] is True
