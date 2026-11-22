"""规范行构造：基础字段、评价字段、完成字段与隔离行（canonical invalid row）。

行 dict 的字段名/顺序与 ``evaluation_sha256`` 属于 C3/extract 外溢字节合同。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    AttemptResult,
    TaskSpec,
    sha256_file,
    sha256_payload,
)
from scripts.exp.tuning_evidence.constants import (
    ATTEMPT_RESOLUTION_NAME,
    EVIDENCE_JSON_NAME,
    EVIDENCE_NPZ_NAME,
    EVIDENCE_ROW_SCHEMA,
    INPUT_VALIDATION_NAME,
)
from scripts.exp.tuning_evidence.errors import EvidenceIntegrityError
from scripts.exp.tuning_evidence.identity import _attempt_id_from_dir

# ---------------------------------------------------------------------------
# 规范行与 verify
# ---------------------------------------------------------------------------


def _base_row(task: TaskSpec, attempt_id: str) -> dict[str, Any]:
    """构造规范行的任务身份骨架（所有终态行共享）。"""
    return {
        "row_schema": EVIDENCE_ROW_SCHEMA,
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "campaign_id": task.campaign_id,
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "code_identity_hash": task.code_identity_hash,
        "physics_model_hash": task.physics_model_hash,
        "evaluation_protocol_hash": task.evaluation_protocol_hash,
        "task_payload_sha256": task.task_payload_sha256,
        "kind": None,
        "evaluation_schema": None,
        "status": None,
        "effective_status": None,
        "validation_status": None,
        "error_kind": None,
        "safe_complete_success": False,
        "success": False,
        "failure_reason": None,
        "diagnostic_status": "unknown",
        "resolution_reason": None,
        "evidence_sha256": None,
        "evidence_npz_sha256": None,
        "input_validation_sha256": None,
        "completion_sha256": None,
        "resolution_sha256": None,
        "evaluation_sha256": None,
        "started_utc": None,
        "finished_utc": None,
        "completion_status": None,
        "wall_time_s": None,
        # gates._selected_digest 的稳定键：verify 产出的行都经过证据链校验。
        "legacy": False,
        "verified": False,
    }


def _fill_evaluation_fields(
    row: dict[str, Any], evaluation: Mapping[str, Any]
) -> None:
    """把评价字典中的 contact/safety/settle/metrics 排序键填入规范行。"""
    contact = evaluation.get("contact")
    safety = evaluation.get("safety")
    settle = evaluation.get("settle")
    metrics = evaluation.get("metrics")
    contact = contact if isinstance(contact, Mapping) else {}
    safety = safety if isinstance(safety, Mapping) else {}
    settle = settle if isinstance(settle, Mapping) else {}
    metrics = metrics if isinstance(metrics, Mapping) else {}
    row.update(
        {
            "kind": "evaluation",
            "evaluation_schema": evaluation.get("schema"),
            "contact_success": evaluation.get("contact_success"),
            "contact_step": contact.get("contact_step"),
            "contact_time_s": contact.get("contact_time_s"),
            "contact_completed_step": contact.get("contact_completed_step"),
            "contact_completed_time_s": contact.get("contact_completed_time_s"),
            "face_speed_m_s": contact.get("face_speed_m_s"),
            "surface_kind": contact.get("surface_kind"),
            "other_geom_name": contact.get("other_geom_name"),
            "hit_type": contact.get("hit_type"),
            "contact_distance_m": contact.get("contact_distance_m"),
            "contact_reason": contact.get("reason"),
            "post_contact_steps": evaluation.get("post_contact_steps"),
            "min_post_contact_steps": evaluation.get("min_post_contact_steps"),
            "evaluated_steps": evaluation.get("evaluated_steps"),
            "total_steps": evaluation.get("total_steps"),
            "evidence_issues": list(evaluation.get("evidence_issues") or []),
            "unsafe_stop": safety.get("unsafe_stop"),
            "stop_reason": safety.get("stop_reason"),
            "stop_before_contact": safety.get("stop_before_contact"),
            "stop_after_contact": safety.get("stop_after_contact"),
            "recovery_failed": safety.get("recovery_failed"),
            "recovery_failure_reason": safety.get("recovery_failure_reason"),
            "forbidden_contact": safety.get("forbidden_contact"),
            "numerical_failure": safety.get("numerical_failure"),
            "numerical_failure_sources": list(
                safety.get("numerical_failure_sources") or []
            ),
            "last_stop_reason": safety.get("last_stop_reason"),
            "settle_ok": settle.get("ok"),
            "qdot_ok": settle.get("qdot_ok"),
            "tcp_ok": settle.get("tcp_ok"),
            "settle_window_steps": settle.get("window_steps"),
            "settle_qdot_limit_rad_s": settle.get("qdot_limit_rad_s"),
            "settle_qdot_ratio_limit": settle.get("qdot_ratio_limit"),
            "settle_tcp_limit_m_s": settle.get("tcp_limit_m_s"),
            "min_joint_margin_rad": metrics.get("min_joint_margin_rad"),
            "max_qdot_rad_s": metrics.get("max_qdot_rad_s"),
            "max_tcp_speed_m_s": metrics.get("max_tcp_speed_m_s"),
            "control_effort_integral_n2m2s": metrics.get(
                "control_effort_integral_n2m2s"
            ),
            "wall_time_s": metrics.get("wall_time_s"),
            "evaluation_sha256": sha256_payload(dict(evaluation)),
        }
    )


def _finalize_row(
    row: dict[str, Any],
    *,
    effective_status: str,
    validation_status: str,
    diagnostic_status: str,
    safe_complete_success: bool,
    success: bool,
    failure_reason: str | None,
    error_kind: str | None = None,
    kind: str = "evaluation",
) -> dict[str, Any]:
    """写入规范行的终态字段并返回（success 只在本函数按统一定义赋值）。"""
    if diagnostic_status not in ("known", "unknown"):
        raise ValueError(f"diagnostic_status 非法：{diagnostic_status!r}")
    row["kind"] = kind
    row["status"] = effective_status
    row["effective_status"] = effective_status
    row["validation_status"] = validation_status
    row["error_kind"] = error_kind
    row["safe_complete_success"] = bool(safe_complete_success)
    row["success"] = bool(success)
    row["failure_reason"] = failure_reason
    row["diagnostic_status"] = diagnostic_status
    row["verified"] = True
    row["legacy"] = False
    return row


def _artifact_sha_or_none(path: Path) -> str | None:
    """文件存在则计算 sha256，否则 None（用于规范行摘要字段）。"""
    if not path.is_file():
        return None
    try:
        return sha256_file(path)
    except OSError as exc:
        raise EvidenceIntegrityError(f"artifact 无法读取摘要：{path}：{exc}") from exc


def _set_row_artifact_digests(
    row: dict[str, Any], attempt_dir: Path
) -> None:
    """填入 attempt 目录下各记录/证据文件摘要（缺失为 None）。"""
    row["input_validation_sha256"] = _artifact_sha_or_none(
        attempt_dir / INPUT_VALIDATION_NAME
    )
    row["completion_sha256"] = _artifact_sha_or_none(attempt_dir / "completion.json")
    row["resolution_sha256"] = _artifact_sha_or_none(
        attempt_dir / ATTEMPT_RESOLUTION_NAME
    )
    row["evidence_sha256"] = _artifact_sha_or_none(
        attempt_dir / EVIDENCE_JSON_NAME
    )
    row["evidence_npz_sha256"] = _artifact_sha_or_none(
        attempt_dir / EVIDENCE_NPZ_NAME
    )


def _set_completion_row_fields(row: dict[str, Any], completion: AttemptResult) -> None:
    """把 completion 的时间/状态原始值填入规范行。"""
    row["completion_status"] = completion.status
    row["started_utc"] = completion.started_utc
    row["finished_utc"] = completion.finished_utc


def _canonical_invalid_row(
    task: TaskSpec, attempt_dir: Path, exc: BaseException
) -> dict[str, Any]:
    """把无法复核的 attempt 映射为 invalid 规范行（不向外抛证据异常）。"""
    attempt_dir = Path(attempt_dir)
    attempt_id = _attempt_id_from_dir(attempt_dir)
    row = _base_row(task, attempt_id)
    try:
        _set_row_artifact_digests(row, attempt_dir)
    except (EvidenceIntegrityError, OSError):
        # 摘要读不到时保持 None：invalid 行不因二次 I/O 失败而丢失。
        pass
    kind = str(getattr(exc, "error_kind", "") or "artifact_integrity_error")
    if kind not in ("input_integrity_error", "artifact_integrity_error"):
        kind = "artifact_integrity_error"
    reason = f"canonical_row_unavailable：{type(exc).__name__}: {exc}"
    row = _finalize_row(
        row,
        effective_status="invalid",
        validation_status="invalid",
        diagnostic_status="unknown",
        safe_complete_success=False,
        success=False,
        failure_reason=reason,
        error_kind=kind,
    )
    # 该行来自隔离而非完整复核，不能宣称已验证。
    row["verified"] = False
    row["legacy"] = False
    return row
