"""R2-05 phase 侧取消门禁回归：post_hit / recovery 消费协作取消事实。

设计要点：

- ``run_metrics["cancelled"] is True`` 是既成事实：即使旧 ``stop_reason`` 仍是
  正常值（例如 ``mpc_done``），阶段也必须在入口直接停止，零新增普通步；
- 取消优先于超时：同一协作边界同时到期/取消时按取消处理；
- 阶段内取消只能在下一个可协作边界生效（物理步本身不可抢占），已完整返回
  的步保留真实轨迹/计数，之后不再新增普通步；
- 取消事实回写 ``run_metrics["cancelled"]=True`` 与 ``stop_reason="cancelled"``
  （仅可变映射）；recovery 取消使用固定 ``failure_reason="cancelled"``
  （``RecoveryOutcome`` 字段冻结，不新增字段）。

本文件全部使用真实的 :class:`~src.ilqt.run_control.CancelToken` 在阶段循环
内部/入口置位，不传预构造的取消结果；执行环境/安全滤波器为轻量替身，不加载
MuJoCo 模型，不把调用计数当作真实机器人运行证据。
"""

from __future__ import annotations

import logging
import types
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.run_control import (
    CancellationToken,
    CancelToken,
    cooperative_stop_fact,
    latch_cooperative_stop,
)
from src.sim.episode import post_hit
from src.sim.episode.assessment.recovery import run_recovery_hold
from src.sim.episode.evaluation_protocol import EvaluationProtocol
from tests.test_post_hit_deadline import _FakeTailExecutionHost


class _PassThroughPostHitSafety:
    """测试替身：显式提供必需 safety 协议，不改写控制/不拒绝。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None


    def filter(self, u: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        return np.asarray(u, dtype=np.float64).copy(), True


_PASS_THROUGH_SAFETY = _PassThroughPostHitSafety()


# ---------------------------------------------------------------------------
# 替身组件（复用 tests/test_post_hit_deadline.py 的 _FakeTailExecutionHost：
# 本文件通过顶层导入共享同一标准尾段执行器替身，不再维护第二份同形状实现）
# ---------------------------------------------------------------------------


class _FakePostHitExecution:
    """post_hit 替身执行环境：记录 step_full 次数，可注入步内回调。"""

    NQ = 7
    NU = 7

    def __init__(self, on_step: Callable[[int], None] | None = None) -> None:
        self.model = SimpleNamespace(
            actuator_ctrlrange=np.tile(
                np.array([-2.0, 2.0], dtype=np.float64), (self.NU, 1)
            )
        )
        self.step_calls = 0
        self.contact_observer = None
        self._on_step = on_step

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(14, dtype=np.float64)

    def step_full(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
        self.step_calls += 1
        if self._on_step is not None:
            self._on_step(self.step_calls)
        return np.zeros(14, dtype=np.float64), np.zeros(3, dtype=np.float64), None

    def get_ball_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)


class _PassThroughSafety:
    """测试直通安全器：不改写命令、始终安全（生产使用真实 SafetyComponent）。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None

    def filter(self, u_cmd, arm_state):
        return u_cmd, True

    def set_recovery_window(self, window: object) -> None:
        self.last_recovery_window = window

    def reset_recovery_tracking(self) -> None:
        self.last_recovery_window = None


class _FakeRecoveryExecution:
    """恢复段替身执行环境：记录 execute 次数，可注入步内回调。"""

    NQ = 7
    NU = 7

    def __init__(self, on_execute: Callable[[int], None] | None = None) -> None:
        self.execute_calls = 0
        self.execution_stop_reason: str | None = None
        self._on_execute = on_execute

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(14, dtype=np.float64)

    def execute(self, u: np.ndarray) -> None:
        self.execute_calls += 1
        if self._on_execute is not None:
            self._on_execute(self.execute_calls)


class _FakeRecoverySafety:
    """恢复段替身安全滤波器：默认全部放行，可注入 filter 内回调。"""

    def __init__(self, on_filter: Callable[[int], None] | None = None) -> None:
        self.last_stop_reason: str | None = None
        self.filter_calls = 0
        self._on_filter = on_filter

    def filter(
        self, u: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        self.filter_calls += 1
        if self._on_filter is not None:
            self._on_filter(self.filter_calls)
        return u, True


# ---------------------------------------------------------------------------
# 输入构造辅助
# ---------------------------------------------------------------------------


def _call_post_hit(
    execution: _FakePostHitExecution,
    run_metrics: dict[str, Any],
    *,
    cancellation: CancellationToken | None = None,
) -> tuple[tuple[int, str | None], _FakeTailExecutionHost]:
    """调用真实 ``_apply_post_hit_phase``（可选传取消令牌）。"""
    sim_component = _FakeTailExecutionHost(execution)
    kwargs: dict[str, Any] = {
        "run_metrics": run_metrics,
        "execution": execution,
        "sim_component": sim_component,
        "is_position_mode": True,
        "dt": 0.005,
        "total_horizon": 10,
        "follow_through_steps": 5,
        "recorder": None,
        "ball_unreachable": False,
    }
    if cancellation is not None:
        kwargs["cancellation"] = cancellation
    return post_hit._apply_post_hit_phase(
        **kwargs, safety=_PASS_THROUGH_SAFETY
    ), sim_component


def _recovery_protocol(total_steps: int = 10) -> EvaluationProtocol:
    """构造满足冻结校验的短评价协议（10 步预算）。"""
    return EvaluationProtocol(
        total_steps=total_steps,
        min_post_contact_steps=0,
        contact_deadline_step=total_steps,
        settle_window_steps=1,
        recovery_hold=True,
    )


def _recovery_inputs(
    execution: _FakeRecoveryExecution,
    safety: _FakeRecoverySafety | None = None,
) -> tuple[SimpleNamespace, SimpleNamespace, dict[str, Any]]:
    """构造恢复保持段的 prep/assembly/run_metrics（主段正常走到第 4 步）。"""
    prep = SimpleNamespace(is_position_mode=True, execution=execution)
    assembly = SimpleNamespace(
        mpc=SimpleNamespace(ball_unreachable=False),
        safety=safety if safety is not None else _FakeRecoverySafety(),
        sim_component=execution,
    )
    run_metrics: dict[str, Any] = {
        "total_steps": 4,
        "safe_steps": 4,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    return prep, assembly, run_metrics


def _run_recovery(
    execution: _FakeRecoveryExecution,
    run_metrics: dict[str, Any],
    *,
    safety: _FakeRecoverySafety | None = None,
    cancellation: CancellationToken | None = None,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[Any, SimpleNamespace, SimpleNamespace]:
    """调用真实 ``run_recovery_hold`` 并返回 outcome 与 assembly（便于断言）。"""
    prep, assembly, _ = _recovery_inputs(execution, safety)
    kwargs: dict[str, Any] = {
        "prep": prep,
        "assembly": assembly,
        "protocol": _recovery_protocol(),
        "run_metrics": run_metrics,
    }
    if cancellation is not None:
        kwargs["cancellation"] = cancellation
    if deadline_monotonic is not None:
        kwargs["deadline_monotonic"] = deadline_monotonic
    if clock is not None:
        kwargs["clock"] = clock
    return run_recovery_hold(**kwargs), prep, assembly


# ---------------------------------------------------------------------------
# post_hit 取消门禁
# ---------------------------------------------------------------------------


def test_post_hit_entry_cancelled_metric_skips_phase() -> None:
    """入口 ``run_metrics["cancelled"]`` 已置位：0 步、不再执行 step_full。

    旧 ``stop_reason`` 故意保留正常值 ``mpc_done``，检验取消事实的优先级
    （R2-SPEC-02 反例）。
    """
    execution = _FakePostHitExecution()
    run_metrics: dict[str, Any] = {
        "stop_reason": "mpc_done",
        "unsafe": False,
        "cancelled": True,
    }

    result, sim_component = _call_post_hit(execution, run_metrics)

    assert result == (0, "cancelled")
    assert execution.step_calls == 0
    assert len(sim_component.X_history) == 0
    assert run_metrics["cancelled"] is True
    assert run_metrics["stop_reason"] == "cancelled"


def test_post_hit_entry_cancelled_token_skips_phase_via_run_post_hit() -> None:
    """入口令牌已取消：``run_post_hit`` 透传后仍 0 步并回写取消事实。"""
    execution = _FakePostHitExecution()
    sim_component = _FakeTailExecutionHost(execution)
    token = CancelToken()
    token.cancel()
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    steps, skipped = post_hit.run_post_hit(
        prep=SimpleNamespace(
            execution=execution,
            is_position_mode=True,
            dt=0.005,
            total_horizon=10,
            follow_through_steps=5,
        ),
        assembly=SimpleNamespace(
            sim_component=sim_component,
            recorder=None,
            mpc=SimpleNamespace(ball_unreachable=False),
            safety=_PassThroughSafety(),
        ),
        run_metrics=run_metrics,
        cancellation=token,
    )

    assert (steps, skipped) == (0, "cancelled")
    assert execution.step_calls == 0
    assert run_metrics["cancelled"] is True
    assert run_metrics["stop_reason"] == "cancelled"


def test_post_hit_mid_phase_cancellation_stops_after_completed_steps() -> None:
    """阶段内第 3 个物理步返回后取消：已完成 3 步保留，立即停止且不补步。"""
    token = CancelToken()
    execution = _FakePostHitExecution(
        on_step=lambda calls: token.cancel() if calls == 3 else None
    )
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    result, sim_component = _call_post_hit(
        execution, run_metrics, cancellation=token
    )

    assert result == (3, "cancelled")
    assert execution.step_calls == 3
    assert len(sim_component.X_history) == 3
    assert len(sim_component.U_history) == 3
    assert run_metrics["cancelled"] is True
    assert run_metrics["stop_reason"] == "cancelled"


# ---------------------------------------------------------------------------
# recovery 取消门禁
# ---------------------------------------------------------------------------


def test_recovery_entry_cancelled_metric_returns_failed_cancelled() -> None:
    """入口 ``run_metrics["cancelled"]``：直接 failed cancelled，0 步 0 execute。"""
    execution = _FakeRecoveryExecution()
    run_metrics: dict[str, Any] = {
        "total_steps": 4,
        "safe_steps": 4,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
        "cancelled": True,
    }

    outcome, _, assembly = _run_recovery(execution, run_metrics)

    assert outcome.failed is True
    assert outcome.failure_reason == "cancelled"
    assert outcome.steps == 0
    assert outcome.start_step == 4
    assert outcome.end_step == 4
    assert outcome.safety_stop_reason is None
    assert execution.execute_calls == 0
    assert assembly.safety.filter_calls == 0
    assert run_metrics["cancelled"] is True
    assert run_metrics["stop_reason"] == "cancelled"


def test_recovery_entry_cancelled_token_returns_failed_cancelled() -> None:
    """入口令牌已取消：即使旧 ``stop_reason=mpc_done`` 也直接 failed cancelled。"""
    execution = _FakeRecoveryExecution()
    _, _, run_metrics = _recovery_inputs(execution)
    token = CancelToken()
    token.cancel()

    outcome, _, assembly = _run_recovery(
        execution, run_metrics, cancellation=token
    )

    assert outcome.failed is True
    assert outcome.failure_reason == "cancelled"
    assert outcome.steps == 0
    assert outcome.end_step == 4
    assert execution.execute_calls == 0
    assert assembly.safety.filter_calls == 0
    assert run_metrics["cancelled"] is True
    assert run_metrics["stop_reason"] == "cancelled"


def test_recovery_mid_phase_cancellation_in_safety_filter_blocks_execute() -> None:
    """``safety.filter`` 内取消：返回后的协作边界立即失败，不再 execute。"""
    token = CancelToken()
    execution = _FakeRecoveryExecution()
    safety = _FakeRecoverySafety(
        on_filter=lambda calls: token.cancel() if calls == 1 else None
    )
    _, _, run_metrics = _recovery_inputs(execution)

    outcome, _, _assembly = _run_recovery(
        execution, run_metrics, safety=safety, cancellation=token
    )

    assert outcome.failed is True
    assert outcome.failure_reason == "cancelled"
    assert outcome.steps == 0
    assert outcome.end_step == 4
    assert outcome.safety_stop_reason is None
    assert safety.filter_calls == 1
    assert execution.execute_calls == 0
    assert run_metrics["cancelled"] is True
    assert run_metrics["stop_reason"] == "cancelled"


def test_recovery_mid_phase_cancellation_in_execute_keeps_completed_steps() -> None:
    """第 2 个恢复物理步返回后取消：已完成 2 步保留，之后不再 execute。"""
    token = CancelToken()
    execution = _FakeRecoveryExecution(
        on_execute=lambda calls: token.cancel() if calls == 2 else None
    )
    _, _, run_metrics = _recovery_inputs(execution)

    outcome, _, assembly = _run_recovery(
        execution, run_metrics, cancellation=token
    )

    assert outcome.failed is True
    assert outcome.failure_reason == "cancelled"
    assert outcome.steps == 2
    assert outcome.start_step == 4
    assert outcome.end_step == 6
    assert outcome.safety_stop_reason is None
    assert execution.execute_calls == 2
    assert assembly.safety.filter_calls == 2
    assert run_metrics["cancelled"] is True
    assert run_metrics["stop_reason"] == "cancelled"


def test_recovery_cancellation_priority_over_deadline() -> None:
    """入口同时到期且已取消：取消优先（``cancelled`` 而非 ``timed_out``）。"""
    execution = _FakeRecoveryExecution()
    _, _, run_metrics = _recovery_inputs(execution)
    token = CancelToken()
    token.cancel()

    outcome, _, _ = _run_recovery(
        execution,
        run_metrics,
        cancellation=token,
        deadline_monotonic=1.0,
        clock=lambda: 2.0,
    )

    assert outcome.failed is True
    assert outcome.failure_reason == "cancelled"
    assert outcome.steps == 0
    assert execution.execute_calls == 0
    assert "timed_out" not in run_metrics
    assert run_metrics["cancelled"] is True


# ---------------------------------------------------------------------------
# 共享协作终态原语（src.ilqt.run_control）
# ---------------------------------------------------------------------------


def test_cooperative_stop_fact_prioritizes_cancel_over_deadline() -> None:
    """终态事实判定：取消优先于 deadline；两者都未命中时返回 None。"""
    token = CancelToken()
    assert (
        cooperative_stop_fact(10.0, clock=lambda: 5.0, cancellation=token) is None
    )
    assert (
        cooperative_stop_fact(10.0, clock=lambda: 10.0, cancellation=token)
        == "timed_out"
    )
    token.cancel()
    assert (
        cooperative_stop_fact(10.0, clock=lambda: 10.0, cancellation=token)
        == "cancelled"
    )


def test_latch_cooperative_stop_writes_metrics_or_warns_readonly(
    caplog: Any,
) -> None:
    """可变映射写终态事实；只读映射按 phase/fact 告警且不抛异常。"""
    test_logger = logging.getLogger("src.sim.episode.evaluation")
    metrics: dict[str, Any] = {}
    latch_cooperative_stop(
        metrics, fact="cancelled", phase="recovery", logger=test_logger
    )
    assert metrics == {"cancelled": True, "stop_reason": "cancelled"}
    metrics.clear()
    latch_cooperative_stop(
        metrics, fact="timed_out", phase="recovery", logger=test_logger
    )
    assert metrics == {"timed_out": True, "stop_reason": "timeout"}
    with caplog.at_level(logging.WARNING, logger="src.sim.episode.evaluation"):
        latch_cooperative_stop(
            types.MappingProxyType({}),
            fact="cancelled",
            phase="recovery",
            logger=test_logger,
        )
    assert "recovery" in caplog.text
    assert "cancelled" in caplog.text


def test_latch_cooperative_stop_rejects_invalid_fact() -> None:
    """非法终态事实显式 ValueError，不静默当作超时/取消写入。"""
    with pytest.raises(ValueError, match="fact 非法"):
        latch_cooperative_stop(
            {},
            fact="unknown",  # type: ignore[arg-type] - 故意传入非法事实
            phase="post_hit",
            logger=logging.getLogger("src.sim.episode.post_hit"),
        )
