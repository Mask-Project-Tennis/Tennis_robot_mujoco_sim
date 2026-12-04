"""R2-04/R2-07/R2-09：恢复保持段共享 StepContext 与完成事实测试。

这些测试不加载 MuJoCo 模型、不 mock 评分/物理；用轻量替身覆盖恢复段
“真实完成步事实先于可能抛错 hook 落账”“末段失败不抹掉此前安全步”
“零步门禁拒绝不回填主段指标”“取消/超时与滤波拒绝留独立事实”。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.step_context import StepContext
from src.sim.episode.evaluation import (
    EvaluationProtocol,
    RecoveryOutcome,
    run_recovery_hold,
)

_NQ = 7
_NU = 7


def _prep() -> SimpleNamespace:
    """构造恢复保持需要的准备快照（只含被恢复模块读取的字段）。"""
    execution = SimpleNamespace(
        NQ=_NQ,
        NU=_NU,
        get_arm_state=lambda: np.arange(2 * _NQ, dtype=np.float64) * 0.01,
    )
    bundle = SimpleNamespace(hold_kp=None, hold_kd=None)
    return SimpleNamespace(
        execution=execution,
        limits=None,
        dt=0.005,
        is_position_mode=True,
        bundle=bundle,
    )


def _metrics(steps: int, *, stop_reason: str = "mpc_done") -> dict[str, Any]:
    """构造主控制段指标（恢复段只读 total_steps/stop_reason/unsafe）。"""
    return {
        "total_steps": steps,
        "safe_steps": steps,
        "mpc_done": stop_reason == "mpc_done",
        "stop_reason": stop_reason,
        "unsafe": False,
    }


class _Sim:
    """恢复段 sim_component 替身：记录真实执行控制与可选停止原因。"""

    def __init__(self, *, stop_after: int | None = None) -> None:
        self.history: list[np.ndarray] = []
        self.completed_execute_calls = 0
        self.stop_after = stop_after
        self.execution_stop_reason: str | None = None
        self.begin_recovery_calls = 0
        self.observer_phase_calls: list[str] = []

    def begin_recovery_phase(self) -> bool:
        """记录组件相位推进入口调用（幂等语义由真实组件保证）。"""
        self.begin_recovery_calls += 1
        return True

    def execute(self, u_cmd: np.ndarray) -> None:
        """执行一步并可选在指定步数后锁存执行层安全停止。"""
        self.completed_execute_calls += 1
        self.history.append(np.asarray(u_cmd, dtype=np.float64).copy())
        if self.stop_after is not None and len(self.history) >= self.stop_after:
            self.execution_stop_reason = "observed_forbidden_contact"

    def get_arm_state(self) -> np.ndarray:
        """返回当前机械臂状态（与 prep.execution 同源）。"""
        return np.asarray(_prep().execution.get_arm_state(), dtype=np.float64)


class _Filter:
    """恢复段安全器替身：默认放行，可拒绝首步。"""

    def __init__(self, *, allow: bool = True, reason: str = "tcp_speed") -> None:
        self.allow = allow
        self.last_stop_reason: str | None = None if allow else reason
        self.calls: list[np.ndarray] = []

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """记录调用并返回放行/拒绝结果。"""
        del arm_state
        self.calls.append(np.asarray(u_cmd, dtype=np.float64).copy())
        if not self.allow:
            return np.zeros(_NU, dtype=np.float64), False
        return np.asarray(u_cmd, dtype=np.float64), True


def _assembly(
    sim: _Sim | None = None, *, allow_filter: bool = True
) -> tuple[SimpleNamespace, _Sim, _Filter]:
    """构造恢复段装配快照（无 mpc，与旧轻量替身一致）。"""
    component = _Sim() if sim is None else sim
    safety = _Filter(allow=allow_filter)
    return SimpleNamespace(sim_component=component, safety=safety), component, safety


def _protocol(total_steps: int = 10) -> EvaluationProtocol:
    """构造只关心恢复预算的评价协议。"""
    return EvaluationProtocol(
        total_steps=total_steps,
        min_post_contact_steps=0,
        contact_deadline_step=total_steps - 1,
    )


def test_recovery_hooks_receive_step_context_with_consumed_control() -> None:
    """R2-04：恢复 hooks 收到与主段一致的 StepContext（含实际下发控制）。"""
    assembly, sim, _ = _assembly()
    contexts: list[StepContext] = []
    run_metrics = _metrics(2)

    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(4),
        run_metrics=run_metrics,
        on_executed_hooks=(contexts.append,),
    )

    assert outcome.failed is False
    assert outcome.steps == 2
    assert len(contexts) == 2
    for index, context in enumerate(contexts):
        assert isinstance(context, StepContext)
        assert context.step_count == 2 + index
        assert context.arm_state.shape == (2 * _NQ,)
        assert context.u_cmd is not None
        np.testing.assert_allclose(context.u_cmd, sim.history[index])
        assert context.is_safe is True
        assert context.metrics is run_metrics
    assert sim.begin_recovery_calls == 1


def test_recovery_hook_error_keeps_completed_step_facts_and_raises() -> None:
    """R2-09：hook 抛错按原合同抛出，同时已完成步事实不丢失。"""
    assembly, sim, _ = _assembly()
    calls: list[int] = []

    def _raising_hook(context: StepContext) -> None:
        calls.append(int(context.step_count))
        if len(calls) == 2:
            raise RuntimeError("hook boom")

    run_metrics = _metrics(1)
    with pytest.raises(RuntimeError, match="hook boom"):
        run_recovery_hold(
            prep=_prep(),
            assembly=assembly,
            protocol=_protocol(6),
            run_metrics=run_metrics,
            on_executed_hooks=(_raising_hook,),
        )

    # 第二步步 execute 已完整返回并在 hook 前落账；异常不改写已完成事实。
    assert sim.completed_execute_calls == 2
    assert run_metrics["recovery_steps"] == 2
    assert run_metrics["recovery_executed_physical_steps"] == [1, 2]
    assert run_metrics["recovery_safe_steps"] == 2
    assert run_metrics["recovery_violation_steps"] == 0
    assert run_metrics["recovery_failed"] is True
    assert "hook_error:RuntimeError" in str(
        run_metrics["recovery_failure_reason"]
    )


def test_recovery_last_step_violation_keeps_prior_safe_steps() -> None:
    """R2-09：末段违规只记违规帧，此前安全步不因失败被抹掉。"""
    assembly, sim, _ = _assembly(sim=_Sim(stop_after=3))
    run_metrics = _metrics(2)

    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(10),
        run_metrics=run_metrics,
    )

    assert outcome.steps == 3
    assert outcome.failed is True
    assert outcome.safety_stop_reason == "observed_forbidden_contact"
    assert sim.completed_execute_calls == 3
    assert run_metrics["recovery_steps"] == 3
    assert run_metrics["recovery_executed_physical_steps"] == [2, 3, 4]
    assert run_metrics["recovery_safe_steps"] == 2
    assert run_metrics["recovery_violation_steps"] == 1
    assert run_metrics["recovery_failed"] is True
    assert run_metrics["recovery_hold_steps"] == 3


def test_recovery_zero_step_filter_rejection_records_independent_facts() -> None:
    """R2-09：零步滤波拒绝也留独立失败事实，且不误报成功步。"""
    assembly, sim, safety = _assembly(allow_filter=False)
    run_metrics = _metrics(4)

    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(8),
        run_metrics=run_metrics,
    )

    assert outcome.failed is True
    assert outcome.steps == 0
    assert outcome.safety_stop_reason == "tcp_speed"
    assert len(safety.calls) == 1
    assert sim.completed_execute_calls == 0
    assert run_metrics["recovery_steps"] == 0
    assert run_metrics["recovery_executed_physical_steps"] == []
    assert run_metrics["recovery_safe_steps"] == 0
    assert run_metrics["recovery_failed"] is True
    assert run_metrics["recovery_safety_stop_reason"] == "tcp_speed"
    assert run_metrics["total_steps"] == 4
    assert run_metrics["safe_steps"] == 4


def test_recovery_entry_timeout_keeps_prior_steps_and_latches_terminal_fact() -> None:
    """R2-09：入口超时零步失败只补独立终态事实，不重置主段安全步。"""
    assembly, sim, _ = _assembly()
    run_metrics = _metrics(5)

    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(10),
        run_metrics=run_metrics,
        deadline_monotonic=0.0,
        clock=lambda: 1.0,
    )

    assert isinstance(outcome, RecoveryOutcome)
    assert outcome.failed is True
    assert outcome.steps == 0
    assert sim.completed_execute_calls == 0
    assert run_metrics["timed_out"] is True
    assert run_metrics["total_steps"] == 5
    assert run_metrics["safe_steps"] == 5
    assert run_metrics["recovery_steps"] == 0
    assert run_metrics["recovery_failed"] is True
    assert run_metrics["recovery_terminal_fact"] == "timed_out"


def test_recovery_gate_refusal_does_not_backfill_main_metrics() -> None:
    """R2-09：未真正开始恢复的门禁拒绝不回填主段指标（旧契约保持）。"""
    assembly, _, _ = _assembly()
    run_metrics = _metrics(5, stop_reason="main_cutoff")
    before = dict(run_metrics)

    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(10),
        run_metrics=run_metrics,
    )

    assert outcome.failed is True
    assert outcome.failure_reason == "main_stop_main_cutoff"
    assert dict(run_metrics) == before


# ──────────────────────────────────────────────────────────────────────
# S7（F-01）：恢复段安全失败必须进入原结果归一（plan.md §S7/S8）
# ──────────────────────────────────────────────────────────────────────


def test_recovery_zero_step_safety_stop_maps_to_failed_terminal_state() -> None:
    """主段 2 安全步 + 恢复首步 tcp_speed 拒绝 → total/safe 保持 2、执行 failed。

    期望语义来自 plan.md §S7 ``test_timed_recovery_safety_stop_reaches_payload``
    与 §S8 检查项：恢复段真实安全停止必须经共享桥接进入
    ``finalize_execution_status`` 归一为 failed，而不是只留一个
    ``recovery_failed`` 键或继续报 completed；恢复拒绝步不执行、不补步。
    """
    from src.sim.episode.execution import (
        _merge_timed_recovery_metrics,
    )
    from src.sim.episode.results import finalize_execution_status

    run_metrics = _metrics(2)
    # 真实恢复保持段：首步即被安全滤波以 tcp_speed 拒绝（新增执行 0 步）。
    assembly, sim, safety = _assembly(allow_filter=False)
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(5),
        run_metrics=run_metrics,
        step_contract="timed_braking",
    )
    assert outcome.failed is True
    assert outcome.steps == 0
    assert outcome.end_step == 2
    assert outcome.safety_stop_reason == "tcp_speed"
    assert sim.completed_execute_calls == 0
    assert safety.calls, "恢复段必须真实经过安全滤波"

    # S8 共享桥接：Codex F-01 反例链路（run_recovery_hold ->
    # _merge_timed_recovery_metrics -> finalize_execution_status）本身
    # 就必须把恢复段安全停止写回 execution_stop_reason；不得依赖编排层
    # 额外调用 helper 才生效。
    _merge_timed_recovery_metrics(
        run_metrics, recovery=outcome, observation_steps=5, dt=0.005
    )
    assert run_metrics["execution_stop_reason"] == "tcp_speed", (
        "F-01（Codex 反例）：merge 后 metrics.execution_stop_reason 必须"
        f"为 tcp_speed，实际 {run_metrics.get('execution_stop_reason')!r}"
    )

    status = finalize_execution_status(run_metrics)
    assert run_metrics["total_steps"] == 2, "恢复拒绝步不得补步"
    assert run_metrics["safe_steps"] == 2
    assert status["execution_outcome"] == "failed", (
        "F-01（plan.md §S8）：恢复段安全停止必须归一为执行 failed，"
        f"实际 {status['execution_outcome']!r}（metrics={run_metrics!r}）"
    )
    assert status["status"] == "error"
    assert status["execution_stop_reason"] == "tcp_speed"
    assert run_metrics["observation_complete"] is False, "2/5 步不是完整观察"


def test_recovery_last_step_violation_keeps_observation_completion() -> None:
    """主段 2 步 + 恢复 3 步且末步违规：total=5/safe=4、观察完整、恢复失败。

    期望语义来自 plan.md §S7
    ``test_timed_recovery_last_observed_step_keeps_completion``：恢复末步已到
    T 时，观察完成（真实执行到窗口末）与恢复成功必须分开；不得因 failed
    抹掉 observation_complete，也不得把恢复失败写成恢复成功。
    """
    from src.sim.episode.execution import (
        _apply_recovery_terminal_facts,
        _merge_timed_recovery_metrics,
    )
    from src.sim.episode.results import finalize_execution_status

    run_metrics = _metrics(2)
    # 第 3 个恢复步（物理步 4）执行后观测到禁止接触：该步计入 total、不计 safe。
    sim = _Sim(stop_after=3)
    assembly, sim, _safety = _assembly(sim=sim)
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(5),
        run_metrics=run_metrics,
        step_contract="timed_braking",
    )
    assert outcome.failed is True
    assert outcome.steps == 3
    assert outcome.end_step == 5
    assert outcome.safety_stop_reason == "observed_forbidden_contact"

    _apply_recovery_terminal_facts(run_metrics, outcome)
    _merge_timed_recovery_metrics(
        run_metrics, recovery=outcome, observation_steps=5, dt=0.005
    )

    status = finalize_execution_status(run_metrics)
    assert run_metrics["total_steps"] == 5
    assert run_metrics["safe_steps"] == 4, "末步违规只计 total 不计 safe"
    assert status["execution_outcome"] == "failed"
    assert status["execution_stop_reason"] == "observed_forbidden_contact"
    assert run_metrics["observation_complete"] is True, (
        "F-01（plan.md §S8）：恢复末步已执行到 T，观察完整性不得因恢复失败被抹掉；"
        f"实际 {run_metrics.get('observation_complete')!r}"
    )
    assert run_metrics.get("recovery_hold_completed") is False, (
        "恢复失败时 recovery_hold_completed 必须是 False 而不是缺失/True"
    )


def test_recovery_safety_stop_and_cancellation_coexist_with_hard_priority() -> None:
    """F-01/S8：同刻安全拒绝与取消并存时，硬安全优先且取消事实不丢失。

    恢复段首步既被滤波以 tcp_speed 拒绝、又已收到协作取消（同一真实
    边界）：原结果归一必须取硬安全失败（failed/error + 安全停止原因），
    而取消是独立终态事实（``cancelled=True``），不得互相覆盖，也不得
    因为取消把安全失败降级为普通取消。
    """
    from src.sim.episode.execution import (
        _apply_recovery_terminal_facts,
        _merge_timed_recovery_metrics,
    )
    from src.sim.episode.results import finalize_execution_status

    run_metrics = _metrics(2)
    assembly, _sim, _safety = _assembly(allow_filter=False)
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=_protocol(5),
        run_metrics=run_metrics,
        step_contract="timed_braking",
    )
    assert outcome.failed is True
    assert outcome.safety_stop_reason == "tcp_speed"

    # 同一真实边界上协作取消事实已锁存：先记录取消，再做共享桥接。
    run_metrics["cancelled"] = True
    _apply_recovery_terminal_facts(run_metrics, outcome)
    _merge_timed_recovery_metrics(
        run_metrics, recovery=outcome, observation_steps=5, dt=0.005
    )
    status = finalize_execution_status(run_metrics)
    assert status["execution_outcome"] == "failed", (
        "F-01/S8：同刻安全+取消必须硬安全优先，不得降级为 cancelled"
    )
    assert status["status"] == "error"
    assert status["execution_stop_reason"] == "tcp_speed"
    assert run_metrics["cancelled"] is True, "取消事实必须独立保留"
    assert run_metrics["total_steps"] == 2
    assert run_metrics["safe_steps"] == 2
