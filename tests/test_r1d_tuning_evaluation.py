"""T1 评价协议与恢复保持的快速单元测试。

这些测试不加载 MuJoCo 模型，也不跑完整回合；用轻量 fake 覆盖：

* 协议哈希/校验；
* 合格接触判定（拍面、主动、拍速、deadline）；
* ``safe_complete_success`` 的失败分支与失败原因；
* 恢复保持逐步安全过滤、禁止在安全拒绝后推进物理步；
* 全 miss 的退化输出。
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.sim.episode.evaluation import (
    EvaluationProtocol,
    RecoveryOutcome,
    contact_success,
    evaluate_episode,
    evaluate_unreachable,
    run_recovery_hold,
)

_NQ = 7
_NU = 7


def _states(steps: int, *, qdot: float = 0.0) -> list[np.ndarray]:
    """构造 ``steps`` 个 [q, qdot] 状态。"""
    state = np.zeros(2 * _NQ, dtype=np.float64)
    state[_NQ:] = qdot
    return [state.copy() for _ in range(steps)]


def _limits() -> SimpleNamespace:
    """构造评价需要的关节限位事实。"""
    return SimpleNamespace(
        q_lower=np.full(_NQ, -2.0, dtype=np.float64),
        q_upper=np.full(_NQ, 2.0, dtype=np.float64),
        qdot_max=np.full(_NQ, 10.0, dtype=np.float64),
    )


def _contact(
    step: int = 100,
    *,
    speed: float = 1.0,
    surface: str = "face",
    geom: str = "racket_face",
    hit_type: str = "active",
) -> dict[str, Any]:
    """构造一个物理拍面接触事件。"""
    return {
        "step": step,
        "time_s": step * 0.005,
        "surface_kind": surface,
        "other_geom_name": geom,
        "face_speed_m_s": speed,
        "physical_contact": True,
        "hit_type": hit_type,
        "distance_m": 0.0,
    }


def _prep(*, position_mode: bool = True) -> SimpleNamespace:
    """构造恢复保持需要的准备快照（只含被评价模块读取的字段）。"""
    execution = SimpleNamespace(
        NQ=_NQ,
        NU=_NU,
        get_arm_state=lambda: np.zeros(2 * _NQ, dtype=np.float64),
    )
    bundle = SimpleNamespace(hold_kp=None, hold_kd=None)
    return SimpleNamespace(
        execution=execution,
        limits=_limits(),
        dt=0.005,
        is_position_mode=position_mode,
        bundle=bundle,
    )


def _assembly(
    steps: int,
    *,
    contact_step: int | None = 100,
    unsafe: bool = False,
    last_stop_reason: str | None = None,
    tau_history_length: int | None = None,
) -> SimpleNamespace:
    """构造评价需要的组装快照。"""
    events = [] if contact_step is None else [_contact(contact_step)]
    tcp = [0.0] * steps
    tau_len = steps if tau_history_length is None else tau_history_length
    sim = SimpleNamespace(
        X_history=_states(steps),
        U_history=[np.zeros(_NU) for _ in range(steps)],
        ball_pos_history=[np.zeros(3) for _ in range(steps)],
        ball_vel_history=[np.zeros(3) for _ in range(steps)],
        contact_events=events,
        tcp_speed_history=tcp,
        tau_history=[np.zeros(_NU) for _ in range(tau_len)],
    )
    safety = SimpleNamespace(last_stop_reason=last_stop_reason)
    return SimpleNamespace(sim_component=sim, safety=safety)


def _metrics(steps: int, *, stop_reason: str = "mpc_done", unsafe: bool = False) -> dict[str, Any]:
    """构造主控制段指标。"""
    return {
        "total_steps": steps,
        "safe_steps": steps,
        "mpc_done": stop_reason == "mpc_done",
        "stop_reason": stop_reason,
        "unsafe": unsafe,
    }


class _SafeFilter:
    """每次过滤都放行并记录控制量。"""

    last_stop_reason: str | None = None

    def __init__(self) -> None:
        self.controls: list[np.ndarray] = []

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        del arm_state
        self.controls.append(np.asarray(u_cmd, dtype=np.float64).copy())
        return np.asarray(u_cmd, dtype=np.float64), True


class _RejectFilter:
    """模拟安全层拒绝；不得推进物理步。"""

    def __init__(self, reason: str = "tcp_speed") -> None:
        self.last_stop_reason = reason

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        del u_cmd, arm_state
        return np.zeros(_NU), False


def test_protocol_hash_tracks_fields_and_roundtrip() -> None:
    """协议哈希随字段变化，且 to_dict/from_dict 可往返。"""
    a = EvaluationProtocol()
    b = EvaluationProtocol(total_steps=501, contact_deadline_step=401)
    assert a.hash != b.hash
    restored = EvaluationProtocol.from_dict(a.to_dict())
    assert restored == a
    assert restored.hash == a.hash


def test_protocol_rejects_invalid_window() -> None:
    """接触 deadline + 触后观察窗不能超过总步数。"""
    with pytest.raises(ValueError):
        EvaluationProtocol(total_steps=500, contact_deadline_step=450,
                           min_post_contact_steps=100)


def test_contact_success_requires_face_active_speed_and_deadline() -> None:
    """合格接触必须同时满足拍面、主动、拍速与 deadline。

    plan L79：deadline 是“完成步上限”，事件索引 step 先换算成完成步
    ``step+1`` 再与 ``contact_deadline_step=400`` 比较；因此 399 合格、
    400 不合格（旧实现比较 ``step > deadline``，会误放行 400）。
    """
    protocol = EvaluationProtocol()
    assert contact_success([_contact(100)], protocol)["contact_success"] is True
    assert contact_success([_contact(399)], protocol)["contact_success"] is True
    assert contact_success([_contact(400)], protocol)["contact_success"] is False
    assert contact_success([_contact(401)], protocol)["contact_success"] is False
    assert contact_success([_contact(100, surface="edge")], protocol)[
        "contact_success"
    ] is False
    assert contact_success([_contact(100, speed=0.2)], protocol)[
        "contact_success"
    ] is False
    assert contact_success([_contact(100, hit_type="passive")], protocol)[
        "contact_success"
    ] is False


def test_evaluate_complete_success() -> None:
    """500 步、合格接触、末段稳定且恢复成功时主指标为真。"""
    protocol = EvaluationProtocol()
    prep = _prep()
    assembly = _assembly(500, contact_step=100)
    recovery = RecoveryOutcome(start_step=500, end_step=500, steps=0)
    result = evaluate_episode(
        prep=prep,
        assembly=assembly,
        run_metrics=_metrics(500),
        protocol=protocol,
        recovery=recovery,
    )
    assert result["status"] == "ok"
    assert result["safe_complete_success"] is True
    assert result["failure_reason"] is None
    # plan L71-81：事件 step=100 的完成步是 101，触后观察 = 500-101 = 399
    # （旧实现误用事件索引得到 400）。
    assert result["post_contact_steps"] == 399
    assert result["schema"] == "r1d_tuning_evaluation_v2"
    assert result["index_convention"] == {
        "event_step": "zero_based_post_step",
        "completed_step": "one_based_count",
        "post_contact_steps": "executed_minus_contact_completed",
    }
    assert result["contact"]["contact_completed_step"] == 101
    assert result["contact"]["contact_completed_time_s"] == pytest.approx(0.505)
    assert result["settle"]["ok"] is True
    assert result["metrics"]["control_effort_integral_n2m2s"] == 0.0


def test_evaluate_post_contact_short_fails() -> None:
    """触后观察不足 100 步不能判成功。"""
    protocol = EvaluationProtocol()
    assembly = _assembly(150, contact_step=100)
    result = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_metrics(150, stop_reason="max_steps"),
        protocol=protocol,
        recovery=RecoveryOutcome(start_step=150, end_step=150, steps=0),
    )
    assert result["safe_complete_success"] is False
    assert result["failure_reason"] == "post_contact_observation_short"
    assert result["status"] == "failed"


def test_evaluate_safety_stop_after_contact_fails() -> None:
    """触后安全拒绝必须失败，且记录触后停止原因。"""
    protocol = EvaluationProtocol()
    assembly = _assembly(150, contact_step=20, unsafe=True,
                         last_stop_reason="tcp_speed")
    result = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_metrics(150, stop_reason="unsafe", unsafe=True),
        protocol=protocol,
        recovery=RecoveryOutcome(
            start_step=150,
            end_step=150,
            steps=0,
            failed=True,
            failure_reason="safety_filter_stop",
            safety_stop_reason="tcp_speed",
        ),
    )
    assert result["safe_complete_success"] is False
    assert result["failure_reason"] == "safety_filter_stop_after_contact"
    assert result["safety"]["stop_after_contact"] is True
    assert result["status"] == "failed"


def test_no_contact_safety_stop_is_not_post_contact() -> None:
    """无合格接触的安全停不能计入触后安全停。"""
    protocol = EvaluationProtocol()
    assembly = _assembly(120, contact_step=None, unsafe=True, last_stop_reason="forbidden_contact")
    recovery = RecoveryOutcome(
        start_step=120,
        end_step=120,
        steps=0,
        failed=True,
        failure_reason="main_stop_unsafe",
    )
    evaluation = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_metrics(120, stop_reason="unsafe", unsafe=True),
        protocol=protocol,
        recovery=recovery,
    )
    assert evaluation["contact_success"] is False
    assert evaluation["safety"]["stop_before_contact"] is True
    assert evaluation["safety"]["stop_after_contact"] is False
    assert evaluation["failure_reason"].startswith("no_qualified_contact")


def test_evaluate_forbidden_contact_is_reported() -> None:
    """禁止接触进入评价字典，不能静默当作普通安全停。"""
    protocol = EvaluationProtocol()
    assembly = _assembly(150, contact_step=20, unsafe=True,
                         last_stop_reason="forbidden_contact")
    result = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_metrics(150, stop_reason="unsafe", unsafe=True),
        protocol=protocol,
        recovery=RecoveryOutcome(
            start_step=150, end_step=150, steps=0, failed=True,
            failure_reason="forbidden_contact",
        ),
    )
    assert result["safe_complete_success"] is False
    assert result["safety"]["forbidden_contact"] is True


def test_evaluate_effort_requires_complete_history() -> None:
    """控制量积分只在完整 500 步且 tau history 完整时报告。"""
    protocol = EvaluationProtocol()
    assembly = _assembly(500, contact_step=100, tau_history_length=499)
    result = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_metrics(500),
        protocol=protocol,
        recovery=RecoveryOutcome(start_step=500, end_step=500, steps=0),
    )
    assert result["metrics"]["control_effort_integral_n2m2s"] is None


def test_evaluate_unreachable_is_explicit_failure() -> None:
    """球不可达必须显式失败，不能伪装成功。"""
    result = evaluate_unreachable(EvaluationProtocol())
    assert result["status"] == "failed"
    assert result["safe_complete_success"] is False
    assert result["failure_reason"] == "ball_unreachable"
    assert result["recovery"]["failed"] is True
    # plan L71-81：不可达字典同属 v2 输出族，带索引约定且没有接触完成步。
    assert result["schema"] == "r1d_tuning_evaluation_v2"
    assert result["index_convention"] == {
        "event_step": "zero_based_post_step",
        "completed_step": "one_based_count",
        "post_contact_steps": "executed_minus_contact_completed",
    }
    assert result["evidence_issues"] == []
    assert result["contact"]["contact_completed_step"] is None
    assert result["contact"]["contact_completed_time_s"] is None


def test_run_recovery_hold_steps_each_through_filter() -> None:
    """恢复保持每一步都先过滤再执行，并跑到协议总步数。"""
    protocol = EvaluationProtocol(total_steps=5, min_post_contact_steps=1, contact_deadline_step=4)
    prep = _prep(position_mode=True)
    sim = SimpleNamespace(execute_calls=0)

    def _execute(u_cmd: np.ndarray) -> None:
        del u_cmd
        sim.execute_calls += 1

    sim.execute = _execute
    safety = _SafeFilter()
    assembly = SimpleNamespace(sim_component=sim, safety=safety)
    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=protocol,
        run_metrics=_metrics(2, stop_reason="max_steps"),
    )
    assert outcome.failed is False
    assert outcome.steps == 3
    assert outcome.end_step == 5
    assert sim.execute_calls == 3
    assert len(safety.controls) == 3
    assert all(np.array_equal(u, np.zeros(_NU)) for u in safety.controls)


def test_run_recovery_hold_stops_before_unsafe_physical_step() -> None:
    """安全拒绝后不推进物理步，并保留拒绝原因。"""
    protocol = EvaluationProtocol(total_steps=5, min_post_contact_steps=1, contact_deadline_step=4)
    sim = SimpleNamespace(execute_calls=0)

    def _execute(u_cmd: np.ndarray) -> None:
        del u_cmd
        sim.execute_calls += 1

    sim.execute = _execute
    assembly = SimpleNamespace(sim_component=sim, safety=_RejectFilter("tcp_speed"))
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=protocol,
        run_metrics=_metrics(2, stop_reason="max_steps"),
    )
    assert outcome.failed is True
    assert outcome.steps == 0
    assert outcome.safety_stop_reason == "tcp_speed"
    assert sim.execute_calls == 0


def test_history_initial_state_is_not_counted_as_physics_step() -> None:
    """assemble 播种的初始状态不应把 500 步统计成 501 帧。"""
    protocol = EvaluationProtocol()
    assembly = _assembly(500, contact_step=239)
    initial = np.zeros(2 * _NQ, dtype=np.float64)
    assembly.sim_component.X_history = [initial] + _states(500)
    assembly.sim_component.history_includes_initial_state = True
    assembly.sim_component.tcp_speed_history = [0.0] * 500
    assembly.sim_component.tau_history = [np.zeros(_NU) for _ in range(500)]
    recovery = RecoveryOutcome(
        start_step=500, end_step=500, steps=0, failed=False, failure_reason=None
    )
    evaluation = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_metrics(302),
        protocol=protocol,
        recovery=recovery,
    )
    assert evaluation["evaluated_steps"] == 500
    # plan L71-81：初始帧不是执行步，事件 step=239 的完成步是 240，
    # 触后观察 = 500-240 = 260（旧实现误用事件索引得到 261）。
    assert evaluation["post_contact_steps"] == 260
    assert evaluation["contact"]["contact_completed_step"] == 240
    assert evaluation["safe_complete_success"] is True


def test_run_recovery_hold_refuses_unsafe_main_stop() -> None:
    """主控制安全停止后不得执行恢复保持。"""
    protocol = EvaluationProtocol(total_steps=5, min_post_contact_steps=1, contact_deadline_step=4)
    assembly = SimpleNamespace(
        sim_component=SimpleNamespace(execute=lambda u: None),
        safety=_SafeFilter(),
    )
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=protocol,
        run_metrics=_metrics(2, stop_reason="unsafe", unsafe=True),
    )
    assert outcome.failed is True
    assert outcome.steps == 0
    assert outcome.failure_reason == "main_stop_unsafe"


# ---------------------------------------------------------------------------
# E2a（S2）：恢复门禁顺序与恢复段异常契约
# ---------------------------------------------------------------------------


class _RecoverySim:
    """恢复段 ``sim_component`` 替身：记录 execute 调用，可按需注入异常。"""

    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events
        self.execute_invocations = 0
        self.completed_execute_calls = 0
        self.history: list[np.ndarray] = []
        self.error: BaseException | None = None
        self.mutate_before_error = False

    def execute(self, u_cmd: np.ndarray) -> None:
        """执行一步恢复控制；异常注入时可在写 history 前后抛出同一对象。"""
        self.execute_invocations += 1
        if self.events is not None:
            self.events.append("execute")
        if self.error is not None:
            if self.mutate_before_error:
                self.history.append(np.asarray(u_cmd, dtype=np.float64).copy())
            raise self.error
        self.history.append(np.asarray(u_cmd, dtype=np.float64).copy())
        self.completed_execute_calls += 1


class _RecordingFilter:
    """恢复段安全器替身：记录 filter 调用，默认放行，可配置拒绝。"""

    def __init__(
        self,
        events: list[str] | None = None,
        *,
        allow: bool = True,
        reason: str = "tcp_speed",
    ) -> None:
        self.events = events
        self.allow = allow
        self.last_stop_reason: str | None = None if allow else reason
        self.calls: list[np.ndarray] = []

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """记录调用并返回放行/拒绝结果。"""
        del arm_state
        if self.events is not None:
            self.events.append("filter")
        self.calls.append(np.asarray(u_cmd, dtype=np.float64).copy())
        if not self.allow:
            return np.zeros(_NU, dtype=np.float64), False
        return np.asarray(u_cmd, dtype=np.float64), True


class _RaisingFilter:
    """恢复段安全器替身：``filter`` 直接抛出给定异常对象。"""

    last_stop_reason: str | None = None

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """抛出构造时给定的异常对象。"""
        del u_cmd, arm_state
        raise self.error


def _recovery_assembly(
    mpc: Any = None,
    events: list[str] | None = None,
    *,
    allow_filter: bool = True,
) -> tuple[SimpleNamespace, _RecoverySim, _RecordingFilter]:
    """构造恢复段组装快照；``mpc=None`` 时不添加 ``.mpc``（旧轻量替身）。"""
    sim = _RecoverySim(events)
    safety = _RecordingFilter(events, allow=allow_filter)
    assembly = SimpleNamespace(sim_component=sim, safety=safety)
    if mpc is not None:
        assembly.mpc = mpc
    return assembly, sim, safety


@pytest.mark.parametrize("stop_reason", ["mpc_done", "max_steps"])
@pytest.mark.parametrize("start", [0, 2, 5])
def test_recovery_rejects_unreachable_before_budget_success(
    stop_reason: str, start: int
) -> None:
    """MPC 不可达拒绝必须先于“预算已满零步成功”，且不回填主段指标。"""
    protocol = EvaluationProtocol(
        total_steps=5, min_post_contact_steps=1, contact_deadline_step=4
    )
    assembly, sim, safety = _recovery_assembly(
        SimpleNamespace(ball_unreachable=True)
    )
    run_metrics = _metrics(start, stop_reason=stop_reason)
    run_metrics_before = dict(run_metrics)

    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=protocol,
        run_metrics=run_metrics,
    )

    assert outcome.failed is True
    assert outcome.failure_reason == "ball_unreachable"
    assert outcome.steps == 0
    assert outcome.start_step == start
    assert outcome.end_step == start
    assert sim.execute_invocations == 0
    assert safety.calls == []
    assert dict(run_metrics) == run_metrics_before


def test_recovery_stop_gate_precedence() -> None:
    """主段 unsafe/非正常停止拒绝优先于不可达与预算门禁。"""
    protocol = EvaluationProtocol(
        total_steps=5, min_post_contact_steps=1, contact_deadline_step=4
    )
    cases = [
        (
            "unsafe 搭配正常 stop_reason",
            _metrics(2, stop_reason="mpc_done", unsafe=True),
            None,
            "main_stop_unsafe",
        ),
        (
            "stop_reason=unsafe",
            _metrics(2, stop_reason="unsafe", unsafe=True),
            None,
            "main_stop_unsafe",
        ),
        (
            "stop_reason=no_ball",
            _metrics(2, stop_reason="no_ball"),
            None,
            "main_stop_no_ball",
        ),
        (
            "空 stop_reason",
            _metrics(2, stop_reason=""),
            None,
            "main_stop_unknown",
        ),
        (
            "unsafe 与不可达同时成立",
            _metrics(2, stop_reason="mpc_done", unsafe=True),
            SimpleNamespace(ball_unreachable=True),
            "main_stop_unsafe",
        ),
    ]
    for label, run_metrics, mpc, expected_reason in cases:
        assembly, sim, safety = _recovery_assembly(mpc)
        outcome = run_recovery_hold(
            prep=_prep(),
            assembly=assembly,
            protocol=protocol,
            run_metrics=run_metrics,
        )
        assert outcome.failed is True, label
        assert outcome.steps == 0, label
        assert outcome.failure_reason == expected_reason, label
        assert sim.execute_invocations == 0, label
        assert safety.calls == [], label


def test_recovery_normal_budget_matrix() -> None:
    """正常停止后按剩余协议预算逐步 filter→execute；拒绝当步不执行。"""
    protocol = EvaluationProtocol(
        total_steps=5, min_post_contact_steps=1, contact_deadline_step=4
    )

    # 两种正常停止原因、start=2：3 步，且每步恰好一次 filter 再 execute。
    for stop_reason in ("mpc_done", "max_steps"):
        events: list[str] = []
        assembly, sim, safety = _recovery_assembly(events=events)
        outcome = run_recovery_hold(
            prep=_prep(),
            assembly=assembly,
            protocol=protocol,
            run_metrics=_metrics(2, stop_reason=stop_reason),
        )
        assert outcome.failed is False, stop_reason
        assert outcome.start_step == 2, stop_reason
        assert outcome.end_step == 5, stop_reason
        assert outcome.steps == 3, stop_reason
        assert events == ["filter", "execute"] * 3, stop_reason
        assert len(safety.calls) == 3, stop_reason
        assert sim.completed_execute_calls == 3, stop_reason

    # start 已等于协议总步数：零步成功，不进入控制/安全/执行。
    assembly, sim, safety = _recovery_assembly()
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=protocol,
        run_metrics=_metrics(5, stop_reason="mpc_done"),
    )
    assert outcome.failed is False
    assert outcome.start_step == 5
    assert outcome.end_step == 5
    assert outcome.steps == 0
    assert sim.execute_invocations == 0
    assert safety.calls == []

    # 显式 start_step 覆盖 run_metrics["total_steps"]（否则按 metrics=5 为零步）。
    assembly, sim, safety = _recovery_assembly()
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=protocol,
        run_metrics=_metrics(5, stop_reason="max_steps"),
        start_step=2,
    )
    assert outcome.failed is False
    assert outcome.start_step == 2
    assert outcome.steps == 3
    assert sim.completed_execute_calls == 3

    # recovery_hold=False 且仍有预算：保持 recovery_disabled 结构化失败。
    disabled_protocol = EvaluationProtocol(
        total_steps=5,
        min_post_contact_steps=1,
        contact_deadline_step=4,
        recovery_hold=False,
    )
    assembly, sim, safety = _recovery_assembly()
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=disabled_protocol,
        run_metrics=_metrics(2, stop_reason="max_steps"),
    )
    assert outcome.failed is True
    assert outcome.failure_reason == "recovery_disabled"
    assert outcome.steps == 0
    assert sim.execute_invocations == 0
    assert safety.calls == []

    # 安全拒绝发生在当步：filter 恰好一次，execute 零次。
    assembly, sim, safety = _recovery_assembly(allow_filter=False)
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=assembly,
        protocol=protocol,
        run_metrics=_metrics(2, stop_reason="max_steps"),
    )
    assert outcome.failed is True
    assert outcome.steps == 0
    assert outcome.safety_stop_reason == "tcp_speed"
    assert len(safety.calls) == 1
    assert sim.execute_invocations == 0


@pytest.mark.parametrize(
    "mutate_before_error",
    [False, True],
    ids=["before_mutation", "after_history_append"],
)
def test_recovery_execute_error_propagates_without_guessing_steps(
    mutate_before_error: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """execute 异常原对象重抛；日志只报确认完整返回次数，不推测物理步数。"""
    protocol = EvaluationProtocol(
        total_steps=5, min_post_contact_steps=1, contact_deadline_step=4
    )
    sentinel = RuntimeError("恢复段 execute 哨兵异常")
    events: list[str] = []
    assembly, sim, safety = _recovery_assembly(events=events)
    sim.error = sentinel
    sim.mutate_before_error = mutate_before_error
    caplog.set_level(logging.ERROR, logger="src.sim.episode.evaluation")

    with pytest.raises(RuntimeError) as exc_info:
        run_recovery_hold(
            prep=_prep(),
            assembly=assembly,
            protocol=protocol,
            run_metrics=_metrics(2, stop_reason="max_steps"),
        )

    assert exc_info.value is sentinel
    assert sim.execute_invocations == 1
    assert sim.completed_execute_calls == 0
    # 异常 execute 可能已经推进物理（fake 已记录 history），不回滚也不据此补造步数。
    assert len(sim.history) == (1 if mutate_before_error else 0)
    # 已经过当步 filter，异常后不再有下一轮控制。
    assert events == ["filter", "execute"]
    assert len(safety.calls) == 1
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "确认完整返回的 execute 次数" in text
    assert "=0" in text
    assert "未知" in text
    assert "不足以证明" in text


def test_recovery_control_error_remains_structured() -> None:
    """控制生成失败保持 recovery_control_error 结构化失败，且不进入安全/执行。"""
    protocol = EvaluationProtocol(
        total_steps=5, min_post_contact_steps=1, contact_deadline_step=4
    )
    assembly, sim, safety = _recovery_assembly()
    outcome = run_recovery_hold(
        # torque 模式且 bundle 未提供 hold 增益：_hold_control 真实 ValueError 路径。
        prep=_prep(position_mode=False),
        assembly=assembly,
        protocol=protocol,
        run_metrics=_metrics(2, stop_reason="max_steps"),
    )
    assert outcome.failed is True
    assert outcome.steps == 0
    assert outcome.failure_reason is not None
    assert outcome.failure_reason.startswith("recovery_control_error:")
    assert "ValueError" in outcome.failure_reason
    assert safety.calls == []
    assert sim.execute_invocations == 0


def test_recovery_filter_error_propagates() -> None:
    """安全滤波异常原对象传播，且不执行物理步。"""
    protocol = EvaluationProtocol(
        total_steps=5, min_post_contact_steps=1, contact_deadline_step=4
    )
    sentinel = RuntimeError("恢复段 filter 哨兵异常")
    sim = _RecoverySim()
    assembly = SimpleNamespace(
        sim_component=sim,
        safety=_RaisingFilter(sentinel),
    )

    with pytest.raises(RuntimeError) as exc_info:
        run_recovery_hold(
            prep=_prep(),
            assembly=assembly,
            protocol=protocol,
            run_metrics=_metrics(2, stop_reason="max_steps"),
        )

    assert exc_info.value is sentinel
    assert sim.execute_invocations == 0


def test_recovery_bias_uses_active_dofs() -> None:
    """力矩恢复前馈按主动 dof 地址取 mj_rne 偏置；球 dof 不混入（R1D 布局）。

    主体 fake 与等价覆盖见 tests/test_active_dof_addressing.py（PT-R1-01）；
    本 node 名与计划验收（tuning:T01）一致。
    """
    from src.sim.episode.assessment.recovery import _hold_control
    from tests.test_active_dof_addressing import _recovery_prep, _reference_bias

    prep, model, data = _recovery_prep(active_dof_indices=(6, 7))
    q_ref = np.array([0.55, -0.10], dtype=np.float64)
    arm_state = np.array([0.40, -0.30, 0.0, 0.0], dtype=np.float64)
    control = _hold_control(
        prep=prep, q_ref=q_ref, arm_state=arm_state, nq=2, nu=2,
    )

    bias = _reference_bias(model, data)
    expected = 10.0 * (q_ref - arm_state[:2]) + bias[[6, 7]]
    ctrl_range = np.asarray(model.actuator_ctrlrange[:2], dtype=np.float64)
    expected = np.clip(expected, ctrl_range[:, 0], ctrl_range[:, 1])
    np.testing.assert_allclose(control, expected, rtol=0.0, atol=1e-12)
    # 鉴别力：球 dof 0,1 偏置与主动 dof 6,7 偏置必须可区分。
    assert not np.allclose(bias[[0, 1]], bias[[6, 7]])
