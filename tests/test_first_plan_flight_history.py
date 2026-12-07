"""C-004：``first_plan_flight`` 固定保持目标 + 六类 history 记录回归测试。

设计合同（evidence/B6/design.md §2）：

* ``advance_ball`` 进入时固定一次 ``q_hold = x_current[:nq].copy()``，每步都
  以**同一保持目标**产生控制（旧实现每步取当前 q 导致目标随动力学漂移）；
* 每物理步统一记录六类 history：X / U / ball_pos / ball_vel /
  ``tcp_speed_history`` / ``tau_history``，与 ``execute`` 同口径同顺序；
* ``elapsed_s <= 0`` 返回 0、不步进不记录；正 ``elapsed_s`` 按
  ``round(elapsed_s / dt)`` 步进（Python half-to-even）；
* 观察停止时截断后续步进、返回实际完成步数，已完成步证据保留。

本文件使用半隐式欧拉 fake 环境（不加载 MuJoCo、不跑完整回合）。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.tube_types import TubeConfig
from src.perception.types import BallEstimate
from tests.test_active_dof_addressing import (
    _ACTIVE_DOF_INDICES,
    _NQ,
    _NU,
    _NV,
    _FakeR1DExecutionEnv,
)

# 初始位形/速度取非零值：旧实现的“每步取当前 q”会立刻产生可观测漂移。
_Q0 = np.array([0.10, -0.20, 0.30, 0.05, -0.15, 0.25, -0.10], dtype=np.float64)
_QDOT0 = np.array([0.50, -0.40, 0.30, -0.20, 0.10, -0.05, 0.04], dtype=np.float64)


class _FlightEnv(_FakeR1DExecutionEnv):
    """半隐式欧拉 fake 环境：q += dt*qdot；qdot += dt*u。

    与真实 ``step_full`` 一样：一次调用只推进一个 ``dt``，返回
    ``(arm_state, ball_pos, ball_vel)``。所有 ``step_full`` 入参、
    步前状态都被记录，供“保持目标是否固定”的断言使用。
    """

    def __init__(self, q0: np.ndarray, qdot0: np.ndarray) -> None:
        super().__init__()
        q0 = np.asarray(q0, dtype=np.float64)
        qdot0 = np.asarray(qdot0, dtype=np.float64)
        assert q0.shape == (_NQ,) and qdot0.shape == (_NQ,)
        self._state[: _NQ] = q0
        self._state[_NQ:] = qdot0
        self.step_full_calls = 0
        self.executed_u: list[np.ndarray] = []
        # 每步步前状態（用于核对保持目标）
        self.pre_states: list[np.ndarray] = []
        self.contact_observer: Any = None
        # 观测停止注入：第 N 次 step_full 后由 fake 环境写入停止原因。
        self._stop_after_step_full_calls: int | None = None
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
        q_before = self._state[: _NQ].copy()
        qdot_before = self._state[_NQ:].copy()
        self.pre_states.append(self._state.copy())
        dt = float(self.dt)
        q_next = q_before + dt * qdot_before
        qdot_next = qdot_before + dt * u[: _NQ]
        self._state[: _NQ] = q_next
        self._state[_NQ:] = qdot_next
        # 可选的观测停止注入（模拟真实禁止接触/观测故障）。
        observer = self.contact_observer
        if (
            observer is not None
            and self._stop_after_step_full_calls is not None
            and self.step_full_calls >= self._stop_after_step_full_calls
        ):
            observer.stop_reason = "observed_forbidden_contact"
        return self._state.copy(), self.get_ball_pos(), self.get_ball_vel()


class _StoppingObserver:
    """记录相位、可被 fake 环境注入停止原因的最小观测器。"""

    def __init__(self) -> None:
        self.phase: str | None = None
        self.stop_reason: str | None = None
        self.phases: list[str] = []

    def begin_phase(self, phase: str) -> None:
        self.phase = phase
        self.phases.append(phase)


def _component(
    env: _FlightEnv,
    *,
    dt: float | None = None,
    is_position_mode: bool = False,
) -> SimComponent:
    """构造被测 SimComponent（无 X 墙，R1D 布局）。"""
    return SimComponent(
        env=env,
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NQ, dtype=np.float64),
        is_position_mode=is_position_mode,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt if dt is None else float(dt),
    )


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


# ---------------------------------------------------------------------------
# 1. 固定保持目标（旧实现逐步漂移，新实现不漂移）
# ---------------------------------------------------------------------------


def test_torque_hold_target_is_frozen_at_entry() -> None:
    """力矩模式：每步隐含目标恒等于进入时 q_hold（不随当前 q 漂移）。"""
    env = _FlightEnv(_Q0, _QDOT0)
    component = _component(env)

    completed = component.advance_ball(0.02)  # 0.02 / 0.005 = 4 步

    assert completed == 4
    assert env.step_full_calls == 4
    # 每步的控制都指向同一个进入时目标，而不是“当时的当前位形”。
    for pre_state, u in zip(env.pre_states, env.executed_u):
        implied = _implied_torque_target(u, pre_state[: _NQ], pre_state[_NQ:])
        np.testing.assert_allclose(implied, _Q0, rtol=0.0, atol=1e-12)
    # fake 环境确实在运动：末步步前位置已偏离初值（旧实现会据此漂移）。
    assert not np.allclose(env.pre_states[-1][: _NQ], _Q0)
    assert not np.allclose(env.pre_states[-1][: _NQ], env.pre_states[0][: _NQ])


def test_position_mode_hold_repeats_entry_configuration() -> None:
    """位置模式：每步 U 恒等于进入时 q_hold（固定，不随步进更新）。"""
    env = _FlightEnv(_Q0, _QDOT0)
    component = _component(env, is_position_mode=True)

    completed = component.advance_ball(0.02)

    assert completed == 4
    assert env.step_full_calls == 4
    for u in env.executed_u:
        np.testing.assert_array_equal(u, _Q0)


# ---------------------------------------------------------------------------
# 2. 六类 history：长度一致且值与 execute 同口径
# ---------------------------------------------------------------------------


def test_each_physical_step_records_six_histories() -> None:
    """每个物理步都追加六类 history，取值与 execute 口径一致。"""
    env = _FlightEnv(_Q0, _QDOT0)
    component = _component(env)

    completed = component.advance_ball(0.02)

    assert completed == 4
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
    expected_tau = (
        env.data.qfrc_actuator[active] + env.data.qfrc_applied[active]
    )
    assert expected_tau.shape == (_NU,)
    for tau in component.tau_history:
        np.testing.assert_array_equal(tau, expected_tau)


# ---------------------------------------------------------------------------
# 3. elapsed_s 语义：<=0 零步；正数按 round 取整
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("elapsed_s", [0.0, -0.004, -0.02, -1.0])
def test_zero_or_negative_elapsed_is_noop(elapsed_s: float) -> None:
    """``elapsed_s <= 0``：返回 0、不步进、不记录。"""
    env = _FlightEnv(_Q0, _QDOT0)
    component = _component(env)

    assert component.advance_ball(elapsed_s) == 0
    assert env.step_full_calls == 0
    assert [len(history) for history in _six_histories(component)] == [0] * 6
    assert component._step_count == 0


@pytest.mark.parametrize(
    ("elapsed_s", "expected_steps"),
    [
        (2.5, 2),   # round(2.5) = 2（half-to-even）
        (3.5, 4),   # round(3.5) = 4（half-to-even）
        (0.4, 0),   # round(0.4) = 0 → 不记录
        (0.6, 1),
    ],
)
def test_elapsed_rounds_to_planned_steps(
    elapsed_s: float, expected_steps: int,
) -> None:
    """正 ``elapsed_s`` 按 ``round(elapsed_s / dt)`` 决定步数（dt=1.0）。"""
    env = _FlightEnv(_Q0, _QDOT0)
    component = _component(env, dt=1.0)

    completed = component.advance_ball(elapsed_s)

    assert completed == expected_steps
    assert env.step_full_calls == expected_steps
    assert [len(history) for history in _six_histories(component)] == [
        expected_steps
    ] * 6


# ---------------------------------------------------------------------------
# 4. 观察停止：截断后续步进，已完成步证据保留
# ---------------------------------------------------------------------------


def test_observer_stop_truncates_flight_keeping_completed_evidence() -> None:
    """第 1 步观测停止：返回 1 步、六类各 1 帧、只声明 1 次飞行相位。"""
    env = _FlightEnv(_Q0, _QDOT0)
    observer = _StoppingObserver()
    env.contact_observer = observer
    # fake 环境在第一次 step_full 后注入停止原因（模拟真实禁止接触）。
    env._stop_after_step_full_calls = 1  # type: ignore[attr-defined]
    component = _component(env)

    completed = component.advance_ball(0.02)

    assert completed == 1
    assert env.step_full_calls == 1
    assert [len(history) for history in _six_histories(component)] == [1] * 6
    assert observer.phases == ["first_plan_flight"]
    assert observer.stop_reason == "observed_forbidden_contact"


# ---------------------------------------------------------------------------
# 5. runner first_plan_flight 路径：相位顺序与 history 完整性
# ---------------------------------------------------------------------------


class _ConstantMPC:
    """runner + SimComponent 共用的最小 MPC 替身（永不 done）。"""

    _k_hit = 50
    _p_hit = np.array([0.30, 0.0, 1.00], dtype=np.float64)
    _n_des = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def __init__(self) -> None:
        self._done = False
        self.step_calls = 0
        # S2：执行目标通过正式只读快照通道交付；数组与旧遥测字段同源。
        self._target = ExecutionTarget(
            k_hit=int(self._k_hit),
            p_hit=self._p_hit,
            n_des=self._n_des,
        )

    def start(self, ball_pos: Any, ball_vel: Any, arm_state: Any, *, ball_estimate: object | None = None) -> None:
        return None

    def step(self, ball_pos: Any, ball_vel: Any, arm_state: Any, *, ball_estimate: object | None = None) -> MPCStepResult:
        self.step_calls += 1
        return MPCStepResult(
            u_cmd=np.zeros(_NU, dtype=np.float64),
            phase="far",
            k_hit=50,
            p_hit=self._p_hit.copy(),
            n_des=self._n_des.copy(),
            execution_target=self._target,
        )

    def execution_target_snapshot(self) -> ExecutionTarget:
        """返回首计划成功后已接纳的只读执行目标快照。"""
        return self._target

    def stop(self) -> None:
        return None

    @property
    def done(self) -> bool:
        return self._done


class _FlightPerception:
    """返回固定来球状态的最小感知替身。"""

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([0.3, 0.0, 1.0], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        """接纳本步观测（测试替身：无滤波，只记录步/时刻）。"""
        del step, now

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """返回纯读估计（测试替身：把固定球态映射为 BallEstimate）。"""
        state = self.get_ball_state(step=step)
        if state is None:
            return None
        position, velocity = state
        return BallEstimate(
            sample_id=(0, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.asarray(position, dtype=np.float64).copy(),
            velocity=np.asarray(velocity, dtype=np.float64).copy(),
            source="truth",
        )

    def reset(self) -> None:
        return None


class _AllowAllSafety:
    """总是放行的安全滤波替身。"""

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray):
        return u_cmd, True


class _FixedElapsedComponent(SimComponent):
    """把首次规划墙钟固定折算为 0.02 s（4 步），避免墙钟抖动影响断言。"""

    def advance_ball(self, elapsed_s: float, *, deadline_monotonic: float | None = None, cancellation: object | None = None) -> int:
        """忽略传入墙钟，固定按 0.02 s 推进（dt=0.005 → 4 步）。"""
        return super().advance_ball(0.02)


def test_runner_first_plan_flight_records_six_histories_and_phases() -> None:
    """runner 集成：4 个飞行步 + 2 个执行步、六类 history 同长、相位有序。"""
    env = _FlightEnv(_Q0, _QDOT0)
    observer = _StoppingObserver()
    env.contact_observer = observer
    mpc = _ConstantMPC()
    component = _FixedElapsedComponent(
        env=env,
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NQ, dtype=np.float64),
        is_position_mode=False,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
    )
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_FlightPerception(),
        safety=_AllowAllSafety(),
        executor=component,
    )

    metrics = runner.run(max_steps=2, first_plan_flight=True)

    assert metrics["total_steps"] == 2
    assert metrics["stop_reason"] == "max_steps"
    # 4 个首次飞行物理步 + 2 个执行物理步。
    assert env.step_full_calls == 6
    assert [len(history) for history in _six_histories(component)] == [6] * 6
    # 相位：前 4 个飞行相位，随后 execute 推进到 execution；第二次
    # execute 不重复声明 execution（只在 initial/first_plan_flight 时推进）。
    assert observer.phases == [
        "first_plan_flight",
        "first_plan_flight",
        "first_plan_flight",
        "first_plan_flight",
        "execution",
    ]
    # 六类 history 在 runner 指标中同样完整（与 execute 同口径）。
    assert len(metrics["tcp_speed_history"]) == 6
    assert len(metrics["tau_history"]) == 6


class _FailingFirstPlanMPC(_ConstantMPC):
    """首规划即失败的 MPC 替身：start 内直接置 done/planning_failed/planner_error。"""

    def __init__(self) -> None:
        super().__init__()
        self._planning_failed = False
        self._planner_error: str | None = None

    def start(self, ball_pos: Any, ball_vel: Any, arm_state: Any, *, ball_estimate: object | None = None) -> None:
        """模拟控制器首规划 outcome=error 的终态。"""
        self._done = True
        self._planning_failed = True
        self._planner_error = "first_plan_failed"

    def execution_target_snapshot(self) -> ExecutionTarget | None:
        """首计划失败/未接纳：无可用执行目标快照。"""
        return None

    @property
    def planning_failed(self) -> bool:
        return self._planning_failed

    @property
    def planner_error(self) -> str | None:
        return self._planner_error


def test_first_plan_failure_skips_flight_advance_and_execution() -> None:
    """R1-08：首规划失败时不得推进首次飞行球物理，也不得执行控制步。"""
    env = _FlightEnv(_Q0, _QDOT0)
    observer = _StoppingObserver()
    env.contact_observer = observer
    mpc = _FailingFirstPlanMPC()
    component = _FixedElapsedComponent(
        env=env,
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NQ, dtype=np.float64),
        is_position_mode=False,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
    )
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_FlightPerception(),
        safety=_AllowAllSafety(),
        executor=component,
    )

    metrics = runner.run(max_steps=2, first_plan_flight=True)

    # 规划失败门控在 advance_ball 之前：零物理步、零 execute。
    assert env.step_full_calls == 0
    assert mpc.step_calls == 0
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "planner_error"
    assert metrics["planning_failed"] is True
    assert metrics["planner_error"] == "first_plan_failed"


def test_advance_ball_advances_real_physical_step_index() -> None:
    """R1-P05：首飞 advance_ball 推进真实物理步，计划 step 保持 0。"""
    env = _FlightEnv(_Q0, _QDOT0)
    component = _component(env)

    completed = component.advance_ball(0.02)

    assert completed == 4
    assert component.prediction_facts().step == 4
    assert component.prediction_facts().step == 4
    # 主循环计划步仍从 0 开始（首飞不消耗主段计划索引）
    assert component._step_count == 0
