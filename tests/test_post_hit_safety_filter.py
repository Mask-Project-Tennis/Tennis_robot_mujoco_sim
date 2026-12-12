"""T4：击打后 20 步尾段控制统一经执行安全器过滤。

本文件覆盖：预测拒绝不得执行/补步、已执行帧与记录保留、过滤后的真实
命令进入 history、预测拒绝写 ``run_metrics["unsafe"]`` 而不伪造
``execution_stop_reason``、纯函数 ``post_hit_hold_control`` 的原公式，
以及生产入口缺少安全器时 fail-closed。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.components.execution_physics import (
    ActuatorGravityPolicy,
    refresh_kinematic_queries,
)
from src.ilqt.components.predictive_safety import PredictiveSafetyFilter
from src.ilqt.components.sim_component import PostHitStepResult, SimComponent
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.tube_types import TubeConfig
from src.real.config import RealRobotConfig
from src.real.runner_factory import build_robot_limits
from src.real.trajectory_recorder import TrajectoryRecorder
from src.robot.constants import INIT_Q_REAL
from src.sim.episode import post_hit
from src.sim.episode.assembly import _build_recovery_tail_control
from src.sim.rm65_env import RM65Env
from tests.test_post_hit_deadline import (
    _FakePostHitExecution,
    _FakeTailExecutionHost,
)


class _ScriptedSafety:
    """可编排安全器：按调用次序放行/拒绝/改写命令。"""

    def __init__(self, decisions: list[tuple[np.ndarray | None, bool]]) -> None:
        self._decisions = list(decisions)
        self.calls: list[np.ndarray] = []
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None
        self._nu = 7
        self.windows: list[object] = []

    def set_recovery_window(self, window: object) -> None:
        self.windows.append(window)

    def reset_recovery_tracking(self) -> None:
        self.windows.clear()

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        self.calls.append(np.array(u_cmd, dtype=np.float64, copy=True))
        index = min(len(self.calls), len(self._decisions)) - 1
        rewritten, is_safe = self._decisions[index]
        if is_safe:
            self.last_stop_reason = None
        else:
            self.last_stop_reason = "predicted joint limit"
            self.emergency_stop_count += 1
        if rewritten is None:
            return np.array(u_cmd, dtype=np.float64, copy=True), is_safe
        return np.array(rewritten, dtype=np.float64, copy=True), is_safe


def _run_post_hit(
    safety: Any,
    *,
    execution: _FakePostHitExecution | None = None,
    is_position_mode: bool = False,
) -> tuple[
    _FakePostHitExecution,
    _FakeTailExecutionHost,
    list[dict[str, Any]],
    dict[str, Any],
    int,
    str | None,
]:
    """用最小装配跑真实 ``run_post_hit`` 入口并返回全部事实。"""
    actual_execution = execution or _FakePostHitExecution()
    host = _FakeTailExecutionHost(actual_execution)
    records: list[dict[str, Any]] = []
    prep = SimpleNamespace(
        execution=actual_execution,
        is_position_mode=is_position_mode,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
    )
    recorder = SimpleNamespace(record=lambda **kwargs: records.append(dict(kwargs)))
    assembly = SimpleNamespace(
        sim_component=host,
        recorder=recorder,
        mpc=SimpleNamespace(ball_unreachable=False),
        safety=safety,
    )
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}
    steps, skipped = post_hit.run_post_hit(
        prep=prep, assembly=assembly, run_metrics=run_metrics
    )
    return actual_execution, host, records, run_metrics, steps, skipped


def test_first_candidate_rejected_executes_nothing() -> None:
    """首个尾段候选即被预测拒绝：0 步、0 执行、无可伪造成果。"""
    safety = _ScriptedSafety([(None, False)])
    execution, host, records, metrics, steps, skipped = _run_post_hit(safety)

    assert (steps, skipped) == (0, "safety_filter_stop")
    assert execution.step_calls == 0
    assert host.X_history == []
    assert host.U_history == []
    assert records == []
    assert metrics["unsafe"] is True
    assert metrics["stop_reason"] == "unsafe"
    assert "execution_stop_reason" not in metrics
    assert metrics["safety_filter_rejection_reason"] == "predicted joint limit"


def test_rejection_after_two_steps_keeps_executed_frames() -> None:
    """第 3 个候选被拒：前两帧真实执行并保留，不补步、不继续第三步。"""
    safety = _ScriptedSafety([(None, True), (None, True), (None, False)])
    execution, host, records, metrics, steps, skipped = _run_post_hit(safety)

    assert (steps, skipped) == (2, "safety_filter_stop")
    assert execution.step_calls == 2
    assert len(host.X_history) == 2
    assert len(host.U_history) == 2
    assert len(records) == 2
    assert len(safety.calls) == 3
    assert metrics["unsafe"] is True
    assert metrics["safety_filter_rejection_reason"] == "predicted joint limit"
    # 真实已执行帧的绝对时间戳连续，证明未丢失也未补步。
    stamps = [record["timestamp"] for record in records]
    assert stamps == [0.005 * (10 + 5 + i) for i in range(2)]


def test_filter_rewritten_command_is_the_executed_command() -> None:
    """安全器改写后的命令才是实际执行/记录命令；原始候选不得冒充。"""
    original_u = np.zeros(7, dtype=np.float64)
    rewritten_u = np.full(7, 0.25, dtype=np.float64)
    safety = _ScriptedSafety([(rewritten_u, True)])
    execution, host, records, _metrics, steps, skipped = _run_post_hit(
        safety, execution=_FakePostHitExecution()
    )

    assert (steps, skipped) == (20, None)
    assert execution.step_calls == 20
    np.testing.assert_allclose(host.U_history[0], rewritten_u)
    np.testing.assert_allclose(records[0]["u"], rewritten_u)
    assert not np.allclose(host.U_history[0], original_u)


def test_missing_safety_component_fails_closed() -> None:
    """生产入口缺少安全器时必须 fail-closed，不得静默放行未滤波尾段。"""
    execution = _FakePostHitExecution()
    prep = SimpleNamespace(
        execution=execution,
        is_position_mode=False,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
    )
    assembly = SimpleNamespace(
        sim_component=_FakeTailExecutionHost(execution),
        recorder=None,
        mpc=SimpleNamespace(ball_unreachable=False),
    )
    with pytest.raises(ValueError, match="缺少 assembly.safety"):
        post_hit.run_post_hit(
            prep=prep,
            assembly=assembly,
            run_metrics={"stop_reason": "mpc_done", "unsafe": False},
        )


def test_post_hit_hold_control_preserves_original_formulas() -> None:
    """纯函数与原尾段公式逐位一致：位置保持/力矩阻尼并裁剪。"""
    arm_state = np.concatenate(
        [np.linspace(-0.4, 0.4, 7), np.linspace(-1.0, 1.0, 7)]
    )
    bounds = np.tile(np.array([-0.5, 0.5]), (7, 1))

    position_u = post_hit.post_hit_hold_control(
        arm_state, is_position_mode=True, nq=7, control_bounds=bounds
    )
    np.testing.assert_allclose(position_u, arm_state[:7])

    torque_u = post_hit.post_hit_hold_control(
        arm_state, is_position_mode=False, nq=7, control_bounds=bounds
    )
    expected = np.clip(-10.0 * arm_state[7:], -0.5, 0.5)
    np.testing.assert_allclose(torque_u, expected)

    unclipped = post_hit.post_hit_hold_control(
        arm_state, is_position_mode=False, nq=7, control_bounds=None
    )
    np.testing.assert_allclose(unclipped, -10.0 * arm_state[7:])


class _FilterOnlySafety:
    """合法 SafetyComponent：只实现公共 filter 协议（R2-S02）。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        return np.array(u_cmd, dtype=np.float64, copy=True), True


def test_post_hit_accepts_filter_only_safety_component() -> None:
    """R2-S02：仅 filter 的合法组件不因缺少窗口 setter 而 AttributeError。"""
    safety = _FilterOnlySafety()
    assert not hasattr(safety, "set_recovery_window")
    execution, _host, records, metrics, steps, skipped = _run_post_hit(safety)
    assert (steps, skipped) == (20, None)
    assert execution.step_calls == 20
    assert len(records) == 20
    assert "unsafe" not in metrics or metrics["unsafe"] is False


class _ExplodingExecution(_FakePostHitExecution):
    """第二步执行抛异常，用于 R2-P01 尾段执行异常 fail-closed 回归。"""

    def step_full(self, u: np.ndarray):
        self.step_calls += 1
        if self.step_calls == 2:
            raise RuntimeError("synthetic live step failure")
        return np.zeros(14, dtype=np.float64), np.zeros(3), None


def test_execution_exception_fails_closed_and_keeps_prior_frames() -> None:
    """R2-P01：尾段 step_full 异常不得外逃；保留已执行帧并锁存具体原因。"""
    safety = _FilterOnlySafety()
    execution, host, records, metrics, steps, skipped = _run_post_hit(
        safety, execution=_ExplodingExecution()
    )
    assert (steps, skipped) == (1, "safety_filter_stop")
    assert execution.step_calls == 2
    assert len(host.X_history) == 1
    assert len(records) == 1
    assert metrics["unsafe"] is True
    assert "synthetic live step failure" in str(
        metrics["safety_filter_rejection_reason"]
    )


class _ObservationFailingExecution(_FakePostHitExecution):
    """step_full 成功但观测读取失败：必须保留已执行帧并标记 incomplete。"""

    def __init__(self) -> None:
        super().__init__()
        self.fail_after_ball_vel = True

    def get_ball_vel(self) -> np.ndarray:
        if self.fail_after_ball_vel:
            raise RuntimeError("synthetic observation failure")
        return np.zeros(3, dtype=np.float64)


def test_observation_failure_after_executed_step_keeps_frame() -> None:
    """R2-P01：已执行物理步不得因观测异常被回滚成 0 步。"""
    execution = _ObservationFailingExecution()
    execution, host, records, metrics, steps, skipped = _run_post_hit(
        _ScriptedSafety([(None, True)]), execution=execution,
    )
    assert execution.step_calls == 1
    assert steps == 1
    assert skipped == "observation_error"
    assert len(host.X_history) == 1
    assert len(host.U_history) == 1
    assert np.isnan(host.ball_vel_history[0]).all()
    assert "observation_error" in metrics
    assert "synthetic observation failure" in str(metrics["observation_error"])
    # R4-01：已执行帧必须进入 recorder（含 q_actual/tcp_pos/u）；缺失的
    # ball 观测以 NaN 结构化标记，不伪造完整采样。下游结果层据
    # observation_error 归因为 incomplete/failed，而不是 completed。
    assert len(records) == 1
    record = records[0]
    assert not np.isnan(record["ball_pos"]).all()  # ball_pos 来自 step_full
    assert np.isfinite(record["q_actual"]).all()
    assert np.isfinite(record["u"]).all()


def test_latch_keeps_wall_and_observation_facts_independent() -> None:
    """R5-04：同一步 wall + observation 时墙保持主原因，观察事实独立保留。"""
    metrics: dict[str, Any] = {}
    post_hit._latch_execution_stop_fact(metrics, "post-hit observation failed: boom")
    assert metrics["execution_stop_reason"] == "post-hit observation failed: boom"
    assert "boom" in metrics["observation_error"]
    post_hit._latch_execution_stop_fact(metrics, "x_wall_violation")
    assert metrics["execution_stop_reason"] == "x_wall_violation"
    assert "boom" in metrics["observation_error"]
    assert metrics["safety_stop_count"] == 1


# ── S3 集成：真实 RM65Env + 真实 SimComponent + 真实 PredictiveSafetyFilter ──
#
# 红线（设计规格 §5）：删除 ``_PostHitPhysicsView`` 后，尾段必须直接与
# ``SimComponent`` 的公开事实协作——安全器绑定对象全程恒为真实
# ``SimComponent``，``physical_step`` 由 ``execute_post_hit_step`` 递增，
# 20 步连续窗口零紧急停止；recorder 的 ``tcp_pos`` 取运动学刷新后的当步
# 最新值；``KeyboardInterrupt`` 中断时 ``finally`` 必须清除尾段窗口。

_MODEL_PATH = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
# 非零初始关节速度：保证 0.005 s 物理步的拍面位置变化可观测。
_REAL_QDOT0 = np.array(
    [0.30, -0.20, 0.15, -0.10, 0.08, -0.05], dtype=np.float64,
)


class _GeometryCacheRM65Env(RM65Env):
    """真实 RM65 物理 + 显式几何查询缓存（锁定“刷新后再取样”顺序）。

    基础 ``RM65Env`` 的 ``mj_step`` 会顺带更新 ``site_xpos``，直接调用
    ``get_ee_pos`` 无法区分“刷新前/后”的语义差异。本替身在真实物理之上
    增加一层只在运动学刷新时失效的几何查询缓存：``get_ee_pos`` 返回上次
    刷新时的拍面位置，直到 ``refresh_kinematic_queries``（内部调用
    ``_invalidate_jacobian_cache``）才更新。若 recorder 在刷新前取样，
    记录的将是上一步的陈旧几何位置。
    """

    def __init__(self, model_path: Path, **kwargs: Any) -> None:
        self._cached_ee_pos: np.ndarray | None = None
        super().__init__(model_path, **kwargs)

    def _invalidate_jacobian_cache(self) -> None:
        super()._invalidate_jacobian_cache()
        data = getattr(self, "data", None)
        self._cached_ee_pos = (
            None if data is None else super().get_ee_pos()
        )

    def get_ee_pos(self) -> np.ndarray:
        if self._cached_ee_pos is None:
            self._cached_ee_pos = super().get_ee_pos()
        return self._cached_ee_pos.copy()


def _build_real_post_hit_runtime(
    env_cls: type[RM65Env] = RM65Env,
) -> tuple[RM65Env, SimComponent, PredictiveSafetyFilter]:
    """真实执行环境 + 尾段执行组件 + 绑定同一组件事实的真实安全滤波器。"""
    env = env_cls(_MODEL_PATH)
    # 用真机初始位形（J2=1.40 rad）构造：RealRobotConfig 的 q_upper 在
    # J2 为 90°（1.5708 rad），仿真 INIT_Q 的 J2=1.57 恰在限位边界，重力
    # 前馈会让预测步越过 q upper。真机位形留出正常安全裕度。
    env.reset(INIT_Q_REAL)
    env.set_arm_state(
        np.concatenate([np.asarray(INIT_Q_REAL, dtype=np.float64), _REAL_QDOT0]),
    )
    limits = build_robot_limits(env, RealRobotConfig())
    component = SimComponent(
        env,
        limits,
        np.asarray(INIT_Q_REAL, dtype=np.float64).copy(),
        False,
        [],
        None,
        TubeConfig(),
        float(env.dt),
    )
    tail_control = _build_recovery_tail_control(
        SimpleNamespace(is_position_mode=False), env,
    )
    safety = PredictiveSafetyFilter(
        env,
        limits,
        is_position_mode=False,
        recovery_tail_control=tail_control,
        require_recovery_window=True,
        gravity_control=ActuatorGravityPolicy(),
    )
    safety.bind_execution_physics(component)
    return env, component, safety


def _run_real_post_hit(
    env: RM65Env,
    component: SimComponent,
    safety: PredictiveSafetyFilter,
    *,
    recorder: Any = None,
    total_horizon: int = 0,
) -> tuple[tuple[int, str | None], dict[str, Any]]:
    """用真实组件装配调用生产入口 ``run_post_hit``。"""
    prep = SimpleNamespace(
        execution=env,
        is_position_mode=False,
        dt=float(env.dt),
        total_horizon=total_horizon,
        follow_through_steps=0,
    )
    assembly = SimpleNamespace(
        safety=safety,
        sim_component=component,
        recorder=recorder,
        mpc=SimpleNamespace(ball_unreachable=False),
    )
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done"}
    result = post_hit.run_post_hit(
        prep=prep, assembly=assembly, run_metrics=run_metrics,
    )
    return result, run_metrics


def _advance_main_segment(
    env: RM65Env, component: SimComponent, count: int,
) -> None:
    """用合法 ``prepare_execution_step`` + ``execute`` 推进主段物理步。"""
    target = ExecutionTarget(
        k_hit=99,
        p_hit=np.array([0.30, 0.0, 1.00], dtype=np.float64),
        n_des=np.array([0.0, -1.0, 0.0], dtype=np.float64),
    )
    for k in range(count):
        component.prepare_execution_step(target, physical_step=k)
        component.execute(np.zeros(int(env.NU), dtype=np.float64))


def test_post_hit_real_predictive_safety_runs_without_physics_view_monkeypatch() -> None:
    """真实安全器直接绑定真实 SimComponent：20 步尾段零紧急停止且步号连续。"""
    env, component, safety = _build_real_post_hit_runtime()
    _advance_main_segment(env, component, 2)
    assert component.physical_step == 2

    (steps, skipped), _run_metrics = _run_real_post_hit(
        env, component, safety,
    )

    assert (steps, skipped) == (20, None)
    assert component.physical_step == 22
    assert safety.emergency_stop_count == 0
    # 不再存在“尾段临时掉包物理视图”的分支：绑定对象全程就是真实组件。
    assert safety._physics_view is component
    assert not hasattr(post_hit, "_PostHitPhysicsView")


class _InterruptingPostHitHost:
    """尾段公开窄接口替身：第 2 个物理步抛 ``KeyboardInterrupt``。

    同时保留旧四类 history 属性，使“旧实现未走公开入口”也能执行到
    20 步（红灯表现为未抛异常，而不是替身缺属性）。
    """

    def __init__(self) -> None:
        self._physical_step = 0
        self.calls = 0
        self.phases: list[str] = []
        self.X_history: list[np.ndarray] = []
        self.U_history: list[np.ndarray] = []
        self.ball_pos_history: list[np.ndarray] = []
        self.ball_vel_history: list[np.ndarray] = []

    @property
    def physical_step(self) -> int:
        return self._physical_step

    @property
    def execution_stop_reason(self) -> str | None:
        return None

    def begin_post_hit_phase(self) -> None:
        self.phases.append("post_hit")

    def execute_post_hit_step(self, u_cmd: np.ndarray) -> PostHitStepResult:
        self.calls += 1
        if self.calls == 2:
            raise KeyboardInterrupt("synthetic post-hit interrupt")
        self._physical_step += 1
        return PostHitStepResult(
            arm_state=np.zeros(2 * 7, dtype=np.float64),
            ball_pos=np.zeros(3, dtype=np.float64),
            ball_vel=np.zeros(3, dtype=np.float64),
            tcp_pos=np.zeros(3, dtype=np.float64),
        )


def test_post_hit_clears_recovery_window_on_keyboard_interrupt() -> None:
    """尾段执行抛 ``KeyboardInterrupt`` 时异常透传且窗口被 finally 清除。"""
    execution = _FakePostHitExecution()
    host = _InterruptingPostHitHost()
    safety = _ScriptedSafety([(None, True)])
    prep = SimpleNamespace(
        execution=execution,
        is_position_mode=False,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
    )
    assembly = SimpleNamespace(
        safety=safety,
        sim_component=host,
        recorder=None,
        mpc=SimpleNamespace(ball_unreachable=False),
    )

    with pytest.raises(KeyboardInterrupt):
        post_hit.run_post_hit(
            prep=prep,
            assembly=assembly,
            run_metrics={"stop_reason": "mpc_done"},
        )

    assert host.phases == ["post_hit"]
    assert host.calls == 2
    # 第 2 步抛出前已写入当步窗口；finally 必须再写一次 None。
    assert safety.windows[-1] is None
    non_none = [window for window in safety.windows if window is not None]
    assert [window.physical_step for window in non_none] == [0, 1]
    assert [
        window.remaining_post_hit_steps for window in non_none
    ] == [20, 19]


def test_post_hit_recorder_receives_refreshed_current_step_tcp_pos() -> None:
    """尾段 recorder 的 tcp_pos 是刷新运动学后的当步最新值，不滞后一步。"""
    env, component, safety = _build_real_post_hit_runtime(
        _GeometryCacheRM65Env,
    )
    recorder = TrajectoryRecorder(
        env=env,
        init_q=np.asarray(INIT_Q_REAL, dtype=np.float64).copy(),
        init_q_left=np.zeros(0, dtype=np.float64),
        dt=float(env.dt),
        metadata={"p0": [0.30, 0.0, 1.0]},
        is_position_mode=False,
    )

    (steps, skipped), _run_metrics = _run_real_post_hit(
        env, component, safety, recorder=recorder,
    )

    assert (steps, skipped) == (20, None)
    trajectory = recorder.to_trajectory()
    assert trajectory.tcp_pos.shape == (20, 3)
    # 结束态与尾段末帧是同一物理步：刷新后取样必须逐元素相等（零容差）。
    refresh_kinematic_queries(env)
    expected = env.get_ee_pos()
    np.testing.assert_array_equal(trajectory.tcp_pos[-1], expected)
    # 非零初始关节速度下拍面显著运动，排除“全程同一缓存值”造成的假通过。
    assert not np.array_equal(trajectory.tcp_pos[0], trajectory.tcp_pos[-1])
