"""T4：击打后 20 步尾段控制统一经执行安全器过滤。

本文件覆盖：预测拒绝不得执行/补步、已执行帧与记录保留、过滤后的真实
命令进入 history、预测拒绝写 ``run_metrics["unsafe"]`` 而不伪造
``execution_stop_reason``、纯函数 ``post_hit_hold_control`` 的原公式，
以及生产入口缺少安全器时 fail-closed。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.sim.episode import post_hit
from tests.test_post_hit_deadline import _FakeHistoryHost, _FakePostHitExecution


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
    _FakeHistoryHost,
    list[dict[str, Any]],
    dict[str, Any],
    int,
    str | None,
]:
    """用最小装配跑真实 ``run_post_hit`` 入口并返回全部事实。"""
    actual_execution = execution or _FakePostHitExecution()
    host = _FakeHistoryHost()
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
        sim_component=_FakeHistoryHost(),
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
