"""仿真管线组件测试 — SimPerception/PredictiveSafety/BasicSafety。

覆盖组件的核心行为与 Protocol 契约：
  - SimPerception: 从环境读球状态（含 obs_gate 回调路径）
  - PredictiveSafetyFilter: beta 递降 + X 平面墙 + 紧急制动 fallback
  - BasicSafetyFilter: 无预测的纯限位检查
"""

from __future__ import annotations

import numpy as np
import pytest

import src.ilqt.components.sim_component as sim_component_module
from src.ilqt.components.basic_safety import BasicSafetyFilter
from src.ilqt.components.predictive_safety import PredictiveSafetyFilter
from src.ilqt.components.protocols import (
    PerceptionComponent,
    SafetyComponent,
)
from src.ilqt.components.sim_component import SimComponent
from src.ilqt.components.sim_perception import SimPerception
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.tube_types import TubeConfig
from src.real.config import RealRobotConfig
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_robot_limits,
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


# ── Test 1: SimPerception ──────────────────────────────────────────────────


def test_sim_perception_reads_ball() -> None:
    """SimPerception 无 obs_gate 时直接从环境读球状态真值。"""
    env = PlanningEnv(dt=DT)
    pos = np.array([1.0, 2.0, 3.0])
    vel = np.array([0.0, 0.0, -1.0])
    env.set_ball_state(pos, vel)
    perc = SimPerception(env)
    ball = perc.get_ball_state()
    assert ball is not None
    got_pos, got_vel = ball
    np.testing.assert_array_almost_equal(got_pos, pos)
    np.testing.assert_array_almost_equal(got_vel, vel)


def test_sim_perception_obs_gate() -> None:
    """obs_gate 回调对原始 (pos, vel) 做变换后再返回。"""
    env = PlanningEnv(dt=DT)
    env.set_ball_state(np.zeros(3), np.array([1.0, -1.0, 0.0]))

    def gate(pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return pos + 1.0, vel * 2.0

    perc = SimPerception(env, obs_gate=gate)
    ball = perc.get_ball_state()
    assert ball is not None
    got_pos, got_vel = ball
    np.testing.assert_array_almost_equal(got_pos, np.ones(3))
    np.testing.assert_array_almost_equal(got_vel, np.array([2.0, -2.0, 0.0]))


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
        _sim,
    )

    env = _FakeR1DExecutionEnv()
    actuator, applied = _fill_effort(env)
    component = _sim(env)
    component.execute(np.zeros(_NU, dtype=np.float64))

    expected = (
        actuator[list(_ACTIVE_DOF_INDICES)] + applied[list(_ACTIVE_DOF_INDICES)]
    )
    np.testing.assert_array_equal(component.tau_history[0], expected)
    # 鉴别力：旧 [:nu] 前缀会把球 dof 0..6 的广义力混入，结果不同。
    prefix_expected = actuator[:_NU] + applied[:_NU]
    assert not np.array_equal(expected, prefix_expected)


# ── Test 6: R1-12 保持控制律唯一实现（wait 与首次飞行共享） ────────────────


class _HoldFakeEnv:
    """仅覆盖保持控制所需接口的最小执行环境替身。"""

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
        self.data = type(
            "Data", (), {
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

    def get_ball_vel(self) -> np.ndarray:
        return self._ball_vel.copy()

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)


def _hold_component(
    env: _HoldFakeEnv, *, is_position_mode: bool,
) -> SimComponent:
    nq = int(env.NQ)
    return SimComponent(
        env=env,
        mpc=type(
            "Mpc", (), {
                "_k_hit": 10,
                "_p_hit": np.array([0.3, 0.0, 1.0], dtype=np.float64),
                "_n_des": np.array([0.0, -1.0, 0.0], dtype=np.float64),
            },
        )(),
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


def test_hold_control_law_is_shared_between_wait_and_first_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-12：wait 与首次飞行保持律共用唯一实现且冻结进入时 q_hold。"""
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

    wait_u = component.wait_hold_control(arm, q_hold=q_hold)
    advanced = component.advance_ball(2 * env.dt)

    # wait 1 次 + 首次飞行 2 个物理步，全部走同一实现。
    assert advanced == 2
    assert len(calls) == 3
    assert all(call["is_position_mode"] is False for call in calls)
    # wait 用调用方传入的状态与 q_hold；首次飞行冻结进入时的 env 状态。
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
    # 首次飞行两物理步的 history 控制与其冻结目标一致（env 初始 q=0）。
    flight_reference = np.clip(
        100.0 * (env_initial_arm[: env.NQ] - env_initial_arm[: env.NQ])
        - 10.0 * env_initial_arm[env.NQ:],
        env.control_range[:, 0],
        env.control_range[:, 1],
    )
    np.testing.assert_array_equal(
        np.asarray(component.U_history[0]), flight_reference,
    )
    np.testing.assert_array_equal(
        np.asarray(component.U_history[1]), flight_reference,
    )
    assert env.steps == 2

    # 位置模式：wait 直接保持调用方冻结目标；首次飞行保持 env 进入时 q。
    position_env = _HoldFakeEnv()
    position_component = _hold_component(position_env, is_position_mode=True)
    position_u = position_component.wait_hold_control(arm, q_hold=q_hold)
    position_advanced = position_component.advance_ball(env.dt)
    np.testing.assert_array_equal(position_u, q_hold)
    assert position_advanced == 1
    np.testing.assert_array_equal(
        np.asarray(position_component.U_history[0]),
        np.zeros(position_env.NQ, dtype=np.float64),
    )
