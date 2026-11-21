"""T1 评价协议与恢复保持的快速单元测试。

这些测试不加载 MuJoCo 模型，也不跑完整回合；用轻量 fake 覆盖：

* 协议哈希/校验；
* 合格接触判定（拍面、主动、拍速、deadline）；
* ``safe_complete_success`` 的失败分支与失败原因；
* 恢复保持逐步安全过滤、禁止在安全拒绝后推进物理步；
* 全 miss 的退化输出。
"""

from __future__ import annotations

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
    """合格接触必须同时满足拍面、主动、拍速与 deadline。"""
    protocol = EvaluationProtocol()
    assert contact_success([_contact(100)], protocol)["contact_success"] is True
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
    assert result["post_contact_steps"] == 400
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
    assert evaluation["post_contact_steps"] == 261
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
