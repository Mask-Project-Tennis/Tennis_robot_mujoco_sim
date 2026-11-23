"""B5/S12 v3 评分合同（``r1d_protocol_scoring_v3``）测试。

覆盖 design §1.1 的 v3 契约：

* 常量与公开入口：``EVALUATION_CONTRACT_VERSION_V3`` 存在且进入白名单；
* D-001：评价协议阈值 0.1/0.3/0.5 下 face_speed 恰等阈值失败（严格 >）、
  略高通过；同一证据在 legacy（``hit_type=miss``）失败而 v3 成功；
  v3 不依赖 raw ``hit_type=="active"`` 标签；
* v3 继承 v2 安全否决：安全证据缺失/适用性未知/不完整/观测违例/初始接触/
  执行步数非法均不得通过；applicable+complete+0 且 contact 合格时通过；
* 严格 bool：``physical_contact`` 为字符串/整数/NaN/缺失时 v3 记为
  ``evaluation_incomplete``（``evidence_issues`` 含
  ``contact_event_physical_contact_invalid``），legacy 行为不变；
* face identity：``face_geom_name`` 缺失/空→``face_geometry_unresolved``，
  其它 geom 名不通过，权威机构面名通过；
* 显式版本：非法值 ``ValueError``；显式 legacy/v2 的 19/23 键输出与旧路径
  逐字段不变；默认（``None``）遇 applicable 安全证据→v3，无安全证据→legacy；
* ``evaluate_unreachable`` 的版本键行为。

本文件自包含构造证据（无外部 golden、不 import H1/H2 测试模块），
只调用被测实现，不 mock 评分/安全判定逻辑。
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.sim.episode.assessment import scoring
from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol

NQ = 7
NU = 7
DT = 0.005

#: 显式版本常量（v3 由实现提供；此处只在测试内保存字面量以便断言）。
_V2 = "r1d_execution_safety_v2"
_V3 = "r1d_protocol_scoring_v3"
_LEGACY = "legacy_v1"

#: 旧路径冻结的 19 键输出（顺序无关，用于键集断言）。
_LEGACY_OUTPUT_KEYS = frozenset(
    {
        "schema",
        "index_convention",
        "protocol_version",
        "protocol_hash",
        "status",
        "safe_complete_success",
        "failure_reason",
        "contact_success",
        "contact",
        "post_contact_steps",
        "min_post_contact_steps",
        "evaluated_steps",
        "total_steps",
        "evidence_issues",
        "safety",
        "settle",
        "metrics",
        "recovery",
        "run_metrics",
    }
)

#: v2/v3 在 19 键上追加的 4 键。
_V2_NEW_OUTPUT_KEYS = frozenset(
    {
        "evaluation_contract_version",
        "safety_evidence",
        "safety_pass",
        "safety_problems",
    }
)

#: 与父 fixture 一致的完整协议（24 步、接触截止 18、恢复窗口 4）。
_PROTOCOL_FULL: dict[str, Any] = {
    "total_steps": 24,
    "min_post_contact_steps": 4,
    "contact_deadline_step": 18,
    "settle_window_steps": 4,
}
_RUN_METRICS_FULL: dict[str, Any] = {
    "total_steps": 24,
    "safe_steps": 24,
    "mpc_done": True,
    "stop_reason": "mpc_done",
    "unsafe": False,
}
_RECOVERY_FULL = RecoveryOutcome(start_step=24, end_step=24, steps=0)

#: 显式传参哨兵：区分“不传版本参数”与“显式传 None”。
_UNSET = object()


# ---------------------------------------------------------------------------
# 证据构造（与 H1/H3 fixture 公式一致，纯 numpy 自包含）
# ---------------------------------------------------------------------------


def _protocol(**overrides: Any) -> EvaluationProtocol:
    """基于默认协议构造并覆盖显式字段。"""
    payload = EvaluationProtocol().to_dict()
    payload.update(_PROTOCOL_FULL)
    payload.update(overrides)
    return EvaluationProtocol.from_dict(payload)


def _q_limits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造 fixture 统一的关节限位（±2.0 rad、qdot 10.0 rad/s）。"""
    return (
        np.full(NQ, -2.0, dtype=np.float64),
        np.full(NQ, 2.0, dtype=np.float64),
        np.full(NQ, 10.0, dtype=np.float64),
    )


def _history_arrays(n_steps: int) -> dict[str, np.ndarray]:
    """按 H1 fixture 的确定性公式构造六类 history 数组。"""
    frames = n_steps + 1
    x_history = np.zeros((frames, 2 * NQ), dtype=np.float64)
    u_history = np.zeros((n_steps, NU), dtype=np.float64)
    tau_history = np.zeros((n_steps, NU), dtype=np.float64)
    tcp_history = np.zeros(n_steps, dtype=np.float64)
    ball_pos = np.zeros((frames, 3), dtype=np.float64)
    ball_vel = np.zeros((frames, 3), dtype=np.float64)
    for frame in range(frames):
        for joint in range(NQ):
            x_history[frame, joint] = 0.05 - 0.0005 * frame + 0.01 * joint
            x_history[frame, NQ + joint] = 0.002 * joint - 0.0001 * frame
        ball_pos[frame] = (
            0.6 + 0.01 * frame,
            0.15 + 0.001 * frame,
            0.9 - 0.002 * frame,
        )
        ball_vel[frame] = (-0.05, 0.02, -0.3)
    for step in range(n_steps):
        u_history[step] = 0.01 * step - 0.002 * np.arange(NU, dtype=np.float64)
        tau_history[step] = (
            0.05 - 0.001 * step + 0.002 * np.arange(NU, dtype=np.float64)
        )
        tcp_history[step] = 0.001 * (step + 1)
    return {
        "x": x_history,
        "u": u_history,
        "tau": tau_history,
        "tcp": tcp_history,
        "ball_pos": ball_pos,
        "ball_vel": ball_vel,
    }


def _histories(n_steps: int) -> dict[str, Any]:
    """构造 EvaluationEvidence 的 history 字段（含初始帧标记）。"""
    arrays = _history_arrays(n_steps)
    return {
        "history_includes_initial_state": True,
        "x_history": arrays["x"],
        "u_history": arrays["u"],
        "ball_pos_history": arrays["ball_pos"],
        "ball_vel_history": arrays["ball_vel"],
        "tcp_speed_history": arrays["tcp"],
        "tau_history": arrays["tau"],
    }


def _contact_event(
    step: int,
    *,
    face_speed: float = 1.5,
    physical: Any = True,
    distance: float | None = 0.0,
    surface: str = "face",
    other_geom: str = "racket_face",
    hit_type: str = "active",
) -> ContactEvidence:
    """构造单个接触证据（``physical`` 允许任意非法值以测严格 bool）。"""
    return ContactEvidence(
        step=step,
        time_s=step * DT,
        ball_geom_name="ball_geom",
        other_geom_name=other_geom,
        surface_kind=surface,
        distance_m=None if distance is None else float(distance),
        face_speed_m_s=float(face_speed),
        physical_contact=physical,
        hit_type=hit_type,
    )


def _safety_evidence(**overrides: Any) -> dict[str, Any]:
    """构造 S3 12 字段安全证据；``None`` 覆盖值表示删除该键。"""
    payload: dict[str, Any] = {
        "version": 1,
        "applicability": "applicable",
        "sampling_complete": True,
        "executed_physical_steps": 24,
        "observed_forbidden_contact_steps": 0,
        "initial_forbidden_contact": False,
        "first_observed_forbidden_contact": None,
        "events": [],
        "safety_stop_count": 0,
        "emergency_stop_count": 0,
        "incomplete_reasons": [],
        "observation_error": None,
    }
    for key, value in overrides.items():
        if value is None:
            payload.pop(key, None)
        else:
            payload[key] = value
    return payload


def _make_evidence(
    *,
    n_steps: int = 24,
    contact_events: Sequence[Any] = (),
    face_geom_name: str | None = None,
    safety_evidence: Mapping[str, Any] | None = None,
    run_metrics: Mapping[str, Any] | None = None,
    recovery: RecoveryOutcome | None = None,
    wall_time_s: float | None = None,
    tcp_nan: bool = False,
    histories: dict[str, Any] | None = None,
) -> EvaluationEvidence:
    """构造 EvaluationEvidence；仅在需要时传 ``face_geom_name`` 关键字。

    这样 ``face_geom_name=None`` 分支验证的是 records 默认值，而
    ``face_geom_name=""`` 等显式值仍会真实传入实现。
    """
    fields = dict(_histories(n_steps) if histories is None else histories)
    if tcp_nan:
        tcp_values = np.array(fields["tcp_speed_history"], dtype=np.float64, copy=True)
        tcp_values[3] = np.nan
        fields["tcp_speed_history"] = tcp_values
    if run_metrics is None:
        run_metrics = dict(_RUN_METRICS_FULL)
    if recovery is None:
        recovery = _RECOVERY_FULL
    q_lower, q_upper, qdot_max = _q_limits()
    kwargs: dict[str, Any] = {
        "nq": NQ,
        "nu": NU,
        "dt": DT,
        "contact_events": tuple(contact_events),
        "q_lower": q_lower,
        "q_upper": q_upper,
        "qdot_max": qdot_max,
        "run_metrics": dict(run_metrics),
        "last_stop_reason": None,
        "recovery": recovery,
        "wall_time_s": wall_time_s,
        "safety_evidence": safety_evidence,
    }
    kwargs.update(fields)
    if face_geom_name is not None:
        kwargs["face_geom_name"] = face_geom_name
    return EvaluationEvidence(**kwargs)


def _evaluate(
    evidence: EvaluationEvidence,
    protocol: EvaluationProtocol | None = None,
    *,
    version: Any = _UNSET,
) -> dict[str, Any]:
    """调用 ``evaluate_evidence``；``version`` 为哨兵时不传版本参数。"""
    protocol = _protocol() if protocol is None else protocol
    if version is _UNSET:
        return scoring.evaluate_evidence(evidence, protocol)
    return scoring.evaluate_evidence(
        evidence,
        protocol,
        evaluation_contract_version=version,
    )


def _evaluation_success_evidence(
    *, contact_step: int = 8, face_geom_name: str | None = "racket_face", **event: Any
) -> EvaluationEvidence:
    """构造一条 v3 合格评价证据（合格接触 + applicable 安全证据）。"""
    return _make_evidence(
        contact_events=(_contact_event(contact_step, **event),),
        face_geom_name=face_geom_name,
        safety_evidence=_safety_evidence(),
    )


# ---------------------------------------------------------------------------
# 常量与内部 helper 契约
# ---------------------------------------------------------------------------


def test_v3_constant_and_version_whitelist() -> None:
    """v3 常量值、白名单与 ``__all__`` 同步。"""
    assert scoring.EVALUATION_CONTRACT_VERSION_V3 == _V3
    assert scoring.EVALUATION_CONTRACT_VERSION_LEGACY == _LEGACY
    assert scoring.EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2 == _V2
    versions = tuple(scoring._EVALUATION_CONTRACT_VERSIONS)
    assert versions == (_LEGACY, _V2, _V3)
    # ``__all__`` 导出的是符号名，不是常量值。
    assert "EVALUATION_CONTRACT_VERSION_V3" in scoring.__all__


def test_strict_event_bool_contract() -> None:
    """``_strict_event_bool``：只接受 bool/np.bool_，非法值消息明确。"""
    helper = scoring._strict_event_bool
    assert helper(_contact_event(1, physical=True), "physical_contact") is True
    assert helper(_contact_event(1, physical=False), "physical_contact") is False
    assert helper(_contact_event(1, physical=np.True_), "physical_contact") is True
    assert helper(_contact_event(1, physical=np.False_), "physical_contact") is False
    for bad in ("false", "0", 0, 1, np.nan, None, np.int64(1)):
        with pytest.raises(ValueError) as excinfo:
            helper(_contact_event(1, physical=bad), "physical_contact")
        message = str(excinfo.value)
        assert "physical_contact" in message
        assert "必须是布尔值" in message


def test_contact_success_v3_structure() -> None:
    """``_contact_success_v3`` 输出与 legacy 相同的 10 键结构。"""
    contact = scoring._contact_success_v3(
        (_contact_event(8),),
        _protocol(),
        "racket_face",
    )
    assert set(contact) == {
        "contact_success",
        "contact_step",
        "contact_time_s",
        "contact_completed_step",
        "face_speed_m_s",
        "surface_kind",
        "other_geom_name",
        "hit_type",
        "contact_distance_m",
        "reason",
    }
    assert contact["contact_success"] is True
    assert contact["reason"] == "ok"
    assert contact["contact_completed_step"] == 9


# ---------------------------------------------------------------------------
# D-001：阈值严格大于
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threshold", [0.1, 0.3, 0.5])
def test_v3_face_speed_strictly_greater_than_threshold(threshold: float) -> None:
    """恰等阈值→不合格；``nextafter`` 略高→合格（严格 >）。"""
    protocol = _protocol(contact_min_face_speed_m_s=threshold)
    equal_evidence = _make_evidence(
        contact_events=(_contact_event(8, face_speed=threshold),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    equal = _evaluate(equal_evidence, protocol, version=_V3)
    assert equal["contact"]["contact_success"] is False
    assert equal["contact"]["reason"] == "face_speed_too_low"
    assert equal["contact_success"] is False

    above_value = math.nextafter(threshold, math.inf)
    above_evidence = _make_evidence(
        contact_events=(_contact_event(8, face_speed=above_value),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    above = _evaluate(above_evidence, protocol, version=_V3)
    assert above["contact"]["contact_success"] is True
    assert above["contact"]["reason"] == "ok"
    assert above["safe_complete_success"] is True


def test_v3_ignores_hit_type_and_legacy_flip() -> None:
    """同一证据 hit_type=miss：legacy 失败、v3 成功；v3 不要求 raw active。"""
    event = _contact_event(8, hit_type="miss")
    evidence = _make_evidence(
        contact_events=(event,),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    legacy = _evaluate(evidence, version=_LEGACY)
    assert legacy["contact"]["contact_success"] is False
    assert legacy["contact"]["reason"] == "not_active"
    assert legacy["safe_complete_success"] is False

    v3 = _evaluate(evidence, version=_V3)
    assert v3["contact"]["contact_success"] is True
    assert v3["contact"]["reason"] == "ok"
    # v3 不重写生产层标签：contact 子字典如实保留 miss。
    assert v3["contact"]["hit_type"] == "miss"
    assert v3["safe_complete_success"] is True
    assert v3["status"] == "ok"

    # 显式 active 不再是必要条件：unknown 标签同样通过。
    unknown = _make_evidence(
        contact_events=(_contact_event(8, hit_type="unknown"),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    assert _evaluate(unknown, version=_V3)["contact_success"] is True


# ---------------------------------------------------------------------------
# 严格 bool：physical_contact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", ["false", "0", 0, 1, math.nan, None])
def test_v3_strict_bool_invalid_physical_contact(bad_value: Any) -> None:
    """非 bool 的 physical_contact 不得被当真/假，v3 记为不完整。"""
    event = dataclasses.replace(_contact_event(8), physical_contact=bad_value)
    evidence = _make_evidence(
        contact_events=(event,),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    v3 = _evaluate(evidence, version=_V3)
    assert "contact_event_physical_contact_invalid" in v3["evidence_issues"]
    assert v3["contact_success"] is False
    assert v3["safe_complete_success"] is False
    assert v3["status"] != "ok"
    assert v3["failure_reason"] is not None


def test_v3_missing_physical_contact_key_is_incomplete() -> None:
    """缺少 physical_contact 键同样不得当作 False/True。"""
    event = SimpleNamespace(
        step=8,
        time_s=8 * DT,
        ball_geom_name="ball_geom",
        other_geom_name="racket_face",
        surface_kind="face",
        distance_m=0.0,
        face_speed_m_s=1.5,
        hit_type="active",
    )
    evidence = _make_evidence(
        contact_events=(event,),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    v3 = _evaluate(evidence, version=_V3)
    assert "contact_event_physical_contact_invalid" in v3["evidence_issues"]
    assert v3["contact_success"] is False
    assert v3["status"] != "ok"


def test_legacy_physical_contact_behavior_unchanged() -> None:
    """legacy 仍按 truthy 处理字符串 ``"false"``，行为不变。"""
    event = dataclasses.replace(_contact_event(8), physical_contact="false")
    evidence = _make_evidence(contact_events=(event,))
    legacy = _evaluate(evidence, version=_LEGACY)
    assert legacy["contact_success"] is True
    assert legacy["contact"]["reason"] == "ok"


# ---------------------------------------------------------------------------
# face identity
# ---------------------------------------------------------------------------


def test_v3_face_geometry_unresolved_when_name_missing() -> None:
    """face_geom_name 缺失/空：v3 不通过且 reason 明确。"""
    for name in (None, ""):
        evidence = _make_evidence(
            contact_events=(_contact_event(8),),
            face_geom_name=name,
            safety_evidence=_safety_evidence(),
        )
        result = _evaluate(evidence, version=_V3)
        assert result["contact"]["contact_success"] is False
        assert result["contact"]["reason"] == "face_geometry_unresolved"
        assert result["safe_complete_success"] is False


def test_v3_face_identity_accepts_authoritative_name() -> None:
    """``other_geom_name == face_geom_name``（racket_face）→通过。"""
    evidence = _evaluation_success_evidence()
    result = _evaluate(evidence, version=_V3)
    assert result["contact"]["other_geom_name"] == "racket_face"
    assert result["contact"]["contact_success"] is True
    assert result["safe_complete_success"] is True


def test_v3_rejects_non_authoritative_other_geom() -> None:
    """other_geom_name 不是权威拍面名→v3 不通过（legacy 反而通过）。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(8, other_geom="some_other_geom"),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    v3 = _evaluate(evidence, version=_V3)
    assert v3["contact"]["contact_success"] is False
    assert v3["failure_reason"] is not None
    # legacy 只认字符串 racket_face（同样拒绝），固定旧行为便于对照。
    legacy = _evaluate(evidence, version=_LEGACY)
    assert legacy["contact"]["contact_success"] is False
    assert legacy["contact"]["reason"] == "non_racket_face_geom"


def test_v3_face_identity_uses_bundle_resolved_name_not_literal() -> None:
    """D-006：权威名来自 bundle 解析结果，而不是硬编码字符串猜测。"""
    # 解析出的权威拍面名不是字面量 "racket_face"（例如右臂内部命名）。
    evidence = _make_evidence(
        contact_events=(_contact_event(8, other_geom="r_racket_face"),),
        face_geom_name="r_racket_face",
        safety_evidence=_safety_evidence(),
    )
    v3 = _evaluate(evidence, version=_V3)
    assert v3["contact"]["contact_success"] is True
    assert v3["contact"]["reason"] == "ok"
    # legacy 硬编码 "racket_face"，因此同一证据在旧规则下失败——证明 v3 走身份。
    legacy = _evaluate(evidence, version=_LEGACY)
    assert legacy["contact"]["contact_success"] is False
    assert legacy["contact"]["reason"] == "non_racket_face_geom"


def test_v3_rejects_other_geom_whose_name_contains_face() -> None:
    """名字含 "face" 但不是权威 geom → 仍必须拒绝（不得按子串猜测）。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(8, other_geom="racket_face_cover"),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    result = _evaluate(evidence, version=_V3)
    assert result["contact"]["contact_success"] is False
    assert result["contact"]["reason"] == "non_face_geom"
    assert result["safe_complete_success"] is False


def test_v3_rejects_surface_kind_containing_face_but_not_face() -> None:
    """surface_kind 含 "face" 子串但不是 "face" → 视为非拍面事件，不得成功。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(8, surface="face_cover"),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    result = _evaluate(evidence, version=_V3)
    assert result["contact"]["contact_success"] is False
    assert result["contact"]["reason"] == "no_physical_contact"


def test_v3_rejects_non_face_surface_kind() -> None:
    """surface_kind 非 face 事件不参与物理拍面成功。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(8, surface="body"),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    result = _evaluate(evidence, version=_V3)
    assert result["contact_success"] is False


def test_v3_contact_deadline() -> None:
    """completed_step 超过 contact_deadline_step→contact_too_late。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(18),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    result = _evaluate(evidence, version=_V3)
    assert result["contact"]["contact_success"] is False
    assert result["contact"]["reason"] == "contact_too_late"


# ---------------------------------------------------------------------------
# v3 继承 v2 安全否决
# ---------------------------------------------------------------------------


def _veto_cases() -> list[tuple[str, Mapping[str, Any] | None, str, frozenset[str]]]:
    """返回（标签、安全证据、期望 failure_reason、期望 problems 集合）。"""
    return [
        ("missing", None, "safety_evidence_incomplete", {"safety_evidence_missing"}),
        (
            "unknown_applicability",
            _safety_evidence(applicability="unknown"),
            "safety_evidence_incomplete",
            {"safety_applicability_unknown"},
        ),
        (
            "incomplete_sampling",
            _safety_evidence(sampling_complete=False),
            "safety_evidence_incomplete",
            {"safety_evidence_incomplete"},
        ),
        (
            "incomplete_version",
            _safety_evidence(version=2),
            "safety_evidence_incomplete",
            {"safety_evidence_incomplete"},
        ),
        (
            "observed_contact",
            _safety_evidence(observed_forbidden_contact_steps=1),
            "observed_forbidden_contact",
            {"observed_forbidden_contact"},
        ),
        (
            "initial_forbidden",
            _safety_evidence(initial_forbidden_contact=True),
            "observed_forbidden_contact",
            {"observed_forbidden_contact"},
        ),
        (
            "bad_executed_steps",
            _safety_evidence(executed_physical_steps="24"),
            "safety_evidence_incomplete",
            {"safety_evidence_incomplete"},
        ),
    ]


@pytest.mark.parametrize(
    ("label", "safety", "expected_reason", "expected_problems"),
    _veto_cases(),
    ids=[case[0] for case in _veto_cases()],
)
def test_v3_inherits_v2_safety_veto(
    label: str,
    safety: Mapping[str, Any] | None,
    expected_reason: str,
    expected_problems: frozenset[str],
) -> None:
    """v3 复用 v2 安全否决：不通过、failure_reason 与 problems 明确。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(8),),
        face_geom_name="racket_face",
        safety_evidence=safety,
    )
    result = _evaluate(evidence, version=_V3)
    assert result["evaluation_contract_version"] == _V3
    assert result["safety_pass"] is False
    assert result["safe_complete_success"] is False
    assert result["failure_reason"] == expected_reason
    assert set(result["safety_problems"]) & expected_problems
    # contact 本身合格，失败只能来自安全否决。
    assert result["contact_success"] is True
    if expected_reason != "safety_evidence_incomplete":
        assert result["status"] == "error"


def test_v3_safety_applicable_complete_zero_passes() -> None:
    """applicable+complete+0 且 contact 合格→v3 通过。"""
    evidence = _evaluation_success_evidence()
    result = _evaluate(evidence, version=_V3)
    assert result["safety_pass"] is True
    assert result["safety_problems"] == []
    assert result["safe_complete_success"] is True
    assert result["status"] == "ok"
    assert result["failure_reason"] is None


def test_v3_safety_reason_precedence_over_contact() -> None:
    """安全违例优先于接触原因（v2 规则先于 legacy 优先级）。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(8, face_speed=0.0),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(observed_forbidden_contact_steps=1),
    )
    result = _evaluate(evidence, version=_V3)
    assert result["contact_success"] is False
    assert result["failure_reason"] == "observed_forbidden_contact"


# ---------------------------------------------------------------------------
# 版本解析与旧路径不变性
# ---------------------------------------------------------------------------


def test_invalid_explicit_version_raises() -> None:
    """显式非法版本→ValueError，消息含“不支持的评分合同版本”。"""
    evidence = _evaluation_success_evidence()
    with pytest.raises(ValueError) as excinfo:
        _evaluate(evidence, version="r1d_protocol_scoring_v4")
    message = str(excinfo.value)
    assert "不支持的评分合同版本" in message
    assert "r1d_protocol_scoring_v4" in message


def test_default_version_infers_v3_for_applicable_safety() -> None:
    """默认（None）遇 applicable 安全证据→v3，兼容旧 v2 推断被删除。"""
    evidence = _evaluation_success_evidence()
    inferred = _evaluate(evidence)
    assert set(inferred) == _LEGACY_OUTPUT_KEYS | _V2_NEW_OUTPUT_KEYS
    assert inferred["evaluation_contract_version"] == _V3
    assert len(inferred) == 23

    explicit_none = _evaluate(evidence, version=None)
    assert explicit_none["evaluation_contract_version"] == _V3
    assert explicit_none == inferred


def test_default_version_legacy_without_safety_evidence() -> None:
    """默认（None）无安全证据→legacy 19 键。"""
    evidence = _make_evidence(contact_events=(_contact_event(8),))
    inferred = _evaluate(evidence)
    assert set(inferred) == _LEGACY_OUTPUT_KEYS
    assert "evaluation_contract_version" not in inferred
    assert len(inferred) == 19


def test_legacy_and_v2_outputs_unchanged() -> None:
    """显式 legacy/v2 与旧路径逐字段一致（v2 = legacy 19 键 + 4 键）。"""
    evidence = _evaluation_success_evidence()
    legacy = _evaluate(evidence, version=_LEGACY)
    assert set(legacy) == _LEGACY_OUTPUT_KEYS
    assert len(legacy) == 19

    v2 = _evaluate(evidence, version=_V2)
    assert set(v2) == _LEGACY_OUTPUT_KEYS | _V2_NEW_OUTPUT_KEYS
    assert v2["evaluation_contract_version"] == _V2
    for key in _LEGACY_OUTPUT_KEYS:
        assert v2[key] == legacy[key], key

    v3 = _evaluate(evidence, version=_V3)
    assert v3["evaluation_contract_version"] == _V3
    for key in _LEGACY_OUTPUT_KEYS:
        assert v3[key] == legacy[key], key


def test_v2_explicit_still_uses_legacy_contact_rules() -> None:
    """v2 仍按 hit_type=active 判定（不是 v3 的宽松规则）。"""
    evidence = _make_evidence(
        contact_events=(_contact_event(8, hit_type="miss"),),
        face_geom_name="racket_face",
        safety_evidence=_safety_evidence(),
    )
    v2 = _evaluate(evidence, version=_V2)
    assert v2["contact"]["reason"] == "not_active"
    assert v2["contact_success"] is False
    assert v2["safe_complete_success"] is False


# ---------------------------------------------------------------------------
# evaluate_unreachable 版本键
# ---------------------------------------------------------------------------


def test_evaluate_unreachable_version_keys() -> None:
    """unreachable：legacy 19 键；显式 v2/v3 追加 4 键；默认保持 legacy。"""
    protocol = _protocol()

    default_result = scoring.evaluate_unreachable(protocol)
    assert set(default_result) == _LEGACY_OUTPUT_KEYS
    assert default_result["status"] == "failed"
    assert default_result["failure_reason"] == "ball_unreachable"

    explicit_legacy = scoring.evaluate_unreachable(
        protocol, evaluation_contract_version=_LEGACY
    )
    assert explicit_legacy == default_result

    v2_result = scoring.evaluate_unreachable(
        protocol, "no_hit_window", evaluation_contract_version=_V2
    )
    assert set(v2_result) == _LEGACY_OUTPUT_KEYS | _V2_NEW_OUTPUT_KEYS
    assert v2_result["evaluation_contract_version"] == _V2
    assert v2_result["failure_reason"] == "no_hit_window"

    v3_result = scoring.evaluate_unreachable(
        protocol, evaluation_contract_version=_V3
    )
    assert set(v3_result) == _LEGACY_OUTPUT_KEYS | _V2_NEW_OUTPUT_KEYS
    assert v3_result["evaluation_contract_version"] == _V3

    # 失败形状与旧实现一致：contact 7 键、settle 3 键、run_metrics 为空。
    assert len(v3_result["contact"]) == 7
    assert set(v3_result["settle"]) == {"ok", "qdot_ok", "tcp_ok"}
    assert v3_result["run_metrics"] == {}


def test_evaluate_unreachable_invalid_version_raises() -> None:
    """unreachable 的显式非法版本同样 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        scoring.evaluate_unreachable(
            _protocol(), evaluation_contract_version="not_a_version"
        )
    assert "不支持的评分合同版本" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 输出与输入契约
# ---------------------------------------------------------------------------


def test_v3_output_is_strict_json_and_does_not_mutate_evidence() -> None:
    """v3 输出严格 JSON 可序列化；评分不修改输入证据数组。"""
    evidence = _evaluation_success_evidence()
    x_before = np.array(evidence.x_history, copy=True)
    u_before = np.array(evidence.u_history, copy=True)
    result = _evaluate(evidence, version=_V3)
    scoring_json_ok(result)
    assert np.array_equal(evidence.x_history, x_before)
    assert np.array_equal(evidence.u_history, u_before)


def scoring_json_ok(result: Mapping[str, Any]) -> None:
    """断言输出可用 ``json.dumps(allow_nan=False)`` 严格序列化。"""
    import json

    json.dumps(result, allow_nan=False)
