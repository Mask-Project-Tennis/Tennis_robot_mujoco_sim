"""输入验证记录与不可变运行判定记录（``attempt_resolution.json``）的写读。

时间戳经 :mod:`seams` 的可变引用在调用期解析，保留 ``capture.py`` 对旧
facade ``_utc_now_text`` 的运行期 monkeypatch 兼容 seam。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import TaskSpec, atomic_write_json
from scripts.exp.tuning_evidence import seams
from scripts.exp.tuning_evidence.codec import (
    _decode_bool,
    _decode_required_str,
    _decode_sha256,
    _record_digest,
    _verify_record_digest,
)
from scripts.exp.tuning_evidence.constants import (
    _INPUT_VALIDATION_FIELDS,
    _RESOLUTION_FIELDS,
    ATTEMPT_RESOLUTION_NAME,
    ATTEMPT_RESOLUTION_SCHEMA,
    EFFECTIVE_STATUSES,
    ERROR_KINDS,
    INPUT_VALIDATION_NAME,
    INPUT_VALIDATION_SCHEMA,
    VALIDATION_STATUSES,
)
from scripts.exp.tuning_evidence.errors import (
    AttemptResolutionError,
    EvidenceIntegrityError,
)
from scripts.exp.tuning_evidence.identity import (
    _attempt_id_from_dir,
    _require_executable_task,
)
from scripts.exp.tuning_evidence.store import (
    _atomic_write_json_exclusive,
    _read_json_file,
)

# ---------------------------------------------------------------------------
# 输入验证与运行判定记录
# ---------------------------------------------------------------------------


def write_input_validation(
    task: TaskSpec,
    attempt_dir: Path,
    *,
    input_manifest_hash: str | None = None,
    validated: bool = True,
    failure_reason: str | None = None,
    source: str | None = None,
) -> Path:
    """写 worker 输入验证记录（必须在全部校验后、回合执行前调用）。

    记录是不可变事实的**声明**：只有 worker 已完成模型/载荷/输入清单校验，
    才能调用本函数；调用方不得在回放或失败恢复路径中补写。默认写
    ``validated=True`` 的正常记录；E2d 扩展允许写入 ``validated=False`` 的
    无效记录，用于 coordinator 记录「worker 明确判定输入无效（尚未进入
    回合）」的隔离事实——这类记录不得被任何成功路径消费。

    合同 §4.1：无效记录只要求 schema/身份六键/``record_sha256``，因此
    ``input_manifest_hash`` 在 ``validated=False`` 时可以被省略（或保持
    ``None``）；``validated=True`` 的正常记录仍必须提供完整清单摘要。

    Args:
        task: 可执行任务（v3 当前默认，v2 为显式 legacy 边界；v1 只读拒绝）。
        attempt_dir: 本次 attempt 目录（名字必须以 ``attempt-`` 开头）。
        input_manifest_hash: 输入清单的 SHA256 摘要；``validated=True`` 时
            必须是非空字符串，``validated=False`` 时允许 ``None``（不写该键）。
        validated: 输入校验是否通过；``False`` 表示明确的无效输入记录。
        failure_reason: 无效原因（仅 ``validated=False`` 时可携带）。
        source: 可选来源标记（P0 无 freeze 时记 ``"task_identity"``）。

    Returns:
        写入的 ``input_validation.json`` 路径。

    Raises:
        ValueError: 任务是 v1 不可执行、目录名非法、摘要为空，或
            ``validated=True`` 同时给了非法 ``failure_reason``。
    """
    _require_executable_task(task)
    attempt_dir = Path(attempt_dir)
    attempt_id = _attempt_id_from_dir(attempt_dir)
    if not isinstance(validated, bool):
        raise TypeError("validated 必须是 bool")
    if validated:
        if not isinstance(input_manifest_hash, str) or not input_manifest_hash:
            raise ValueError("validated=True 时 input_manifest_hash 必须是非空字符串")
        if failure_reason is not None:
            raise ValueError("validated=True 的记录不允许携带 failure_reason")
    else:
        if input_manifest_hash is not None and (
            not isinstance(input_manifest_hash, str) or not input_manifest_hash
        ):
            raise ValueError(
                "validated=False 时 input_manifest_hash 必须是 None 或非空字符串"
            )
        if failure_reason is not None and not isinstance(failure_reason, str):
            raise ValueError("failure_reason 必须是字符串或 None")
    if source is not None and not isinstance(source, str):
        raise ValueError("source 必须是字符串或 None")
    payload: dict[str, Any] = {
        "schema": INPUT_VALIDATION_SCHEMA,
        "campaign_id": task.campaign_id,
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "code_identity_hash": task.code_identity_hash,
        "task_payload_hash": task.task_payload_sha256,
        "protocol_hash": task.evaluation_protocol_hash,
        "validated": validated,
        "validated_utc": seams._utc_now_text(),
    }
    if input_manifest_hash is not None:
        payload["input_manifest_hash"] = input_manifest_hash
    if failure_reason is not None:
        # 仅无效记录携带可选失败原因字段；正常记录的字段集保持 v1 契约不变。
        payload["failure_reason"] = failure_reason
    if source is not None:
        payload["source"] = source
    payload["record_sha256"] = _record_digest(
        payload, record_field="record_sha256"
    )
    path = attempt_dir / INPUT_VALIDATION_NAME
    atomic_write_json(path, payload)
    return path


def read_input_validation(attempt_dir: Path) -> dict[str, Any] | None:
    """读取并校验 worker 输入验证记录；缺失返回 ``None``，损坏抛错。

    Args:
        attempt_dir: attempt 目录。

    Returns:
        校验通过的记录 dict；文件不存在时返回 ``None``。

    Raises:
        EvidenceIntegrityError: schema/必填字段/``record_sha256`` 不符。
    """
    path = Path(attempt_dir) / INPUT_VALIDATION_NAME
    if not path.is_file():
        return None
    payload = _read_json_file(path, what=INPUT_VALIDATION_NAME)
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError(f"{INPUT_VALIDATION_NAME} 顶层必须是字典")
    if payload.get("schema") != INPUT_VALIDATION_SCHEMA:
        raise EvidenceIntegrityError(
            f"{INPUT_VALIDATION_NAME} schema 不支持：{payload.get('schema')!r}"
        )
    expected_fields = set(_INPUT_VALIDATION_FIELDS)
    actual_fields = set(payload.keys())
    # E2d 扩展：无效记录允许额外携带可选 ``failure_reason``/``source``；
    # 其余字段集合必须与 v1 契约严格一致，避免借扩展字段绕过身份/摘要校验。
    allowed_fields = expected_fields | {"failure_reason", "source"}
    missing = expected_fields - actual_fields
    extra = actual_fields - allowed_fields
    # 合同 §4.1：``validated=False`` 的隔离记录可以省略 input_manifest_hash。
    if missing and not (
        missing == {"input_manifest_hash"} and payload.get("validated") is False
    ):
        raise EvidenceIntegrityError(
            f"{INPUT_VALIDATION_NAME} 字段集合与规范不一致："
            f"缺少 {sorted(missing)}，多出 {sorted(extra)}"
        )
    if extra:
        raise EvidenceIntegrityError(
            f"{INPUT_VALIDATION_NAME} 字段集合与规范不一致："
            f"缺少 {sorted(missing)}，多出 {sorted(extra)}"
        )
    for field in (
        "campaign_id",
        "task_id",
        "attempt_id",
        "code_identity_hash",
        "task_payload_hash",
        "protocol_hash",
        "validated_utc",
    ):
        _decode_required_str(payload[field], field=f"{INPUT_VALIDATION_NAME}.{field}")
    # ``validated`` 只校验类型并原样返回：无效记录（False）是合法记录，
    # 由消费方（resolution/verify）决定是否阻断，读层不做降级或伪造。
    validated = _decode_bool(
        payload["validated"], field=f"{INPUT_VALIDATION_NAME}.validated"
    )
    if "input_manifest_hash" in payload:
        _decode_required_str(
            payload["input_manifest_hash"],
            field=f"{INPUT_VALIDATION_NAME}.input_manifest_hash",
        )
    elif validated:
        raise EvidenceIntegrityError(
            f"{INPUT_VALIDATION_NAME} 的 validated=True 记录缺少 input_manifest_hash"
        )
    _verify_record_digest(
        payload, record_field="record_sha256", what=INPUT_VALIDATION_NAME
    )
    if "failure_reason" in payload:
        _decode_required_str(
            payload["failure_reason"],
            field=f"{INPUT_VALIDATION_NAME}.failure_reason",
        )
    if "source" in payload:
        _decode_required_str(
            payload["source"], field=f"{INPUT_VALIDATION_NAME}.source"
        )
    return dict(payload)


def _validate_resolution_payload(
    payload: Mapping[str, Any], *, attempt_id: str
) -> None:
    """校验运行判定 payload 的字段集合、枚举与类型。

    ``record_sha256`` 在写入前尚未生成，因此允许“基础字段集合”与“完整
    字段集合”两种形态；读回路径必须走完整字段集合。
    """
    expected_fields = set(_RESOLUTION_FIELDS)
    base_fields = expected_fields - {"record_sha256"}
    actual_fields = set(payload.keys())
    if actual_fields not in (base_fields, expected_fields):
        raise AttemptResolutionError(
            "attempt_resolution 字段集合与规范不一致："
            f"缺少 {sorted(base_fields - actual_fields)}，"
            f"多出 {sorted(actual_fields - expected_fields)}"
        )
    if payload.get("schema") != ATTEMPT_RESOLUTION_SCHEMA:
        raise AttemptResolutionError(
            f"attempt_resolution schema 不支持：{payload.get('schema')!r}"
        )
    task_id = payload.get("task")
    if not isinstance(task_id, str) or not task_id:
        raise AttemptResolutionError("attempt_resolution.task 必须是非空字符串")
    attempt = payload.get("attempt")
    if not isinstance(attempt, str) or not attempt:
        raise AttemptResolutionError("attempt_resolution.attempt 必须是非空字符串")
    if attempt != attempt_id:
        raise AttemptResolutionError(
            f"attempt_resolution.attempt 与目录不一致：{attempt!r} != {attempt_id!r}"
        )
    _decode_sha256(
        payload.get("input_validation_sha256"),
        field="attempt_resolution.input_validation_sha256",
    )
    _decode_sha256(
        payload.get("completion_sha256"),
        field="attempt_resolution.completion_sha256",
    )
    exit_code = payload.get("exit_code")
    if exit_code is not None and (
        isinstance(exit_code, bool) or not isinstance(exit_code, int)
    ):
        raise AttemptResolutionError(
            f"attempt_resolution.exit_code 必须是 int 或 None：{exit_code!r}"
        )
    _decode_bool(payload.get("timed_out"), field="attempt_resolution.timed_out")
    _decode_bool(
        payload.get("interrupted"), field="attempt_resolution.interrupted"
    )
    effective_status = payload.get("effective_status")
    if effective_status not in EFFECTIVE_STATUSES:
        raise AttemptResolutionError(
            f"attempt_resolution.effective_status 非法：{effective_status!r}"
        )
    validation_status = payload.get("validation_status")
    if validation_status not in VALIDATION_STATUSES:
        raise AttemptResolutionError(
            f"attempt_resolution.validation_status 非法：{validation_status!r}"
        )
    error_kind = payload.get("error_kind")
    if error_kind not in ERROR_KINDS:
        raise AttemptResolutionError(
            f"attempt_resolution.error_kind 非法：{error_kind!r}"
        )
    reason = payload.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise AttemptResolutionError(
            f"attempt_resolution.reason 必须是字符串或 None：{reason!r}"
        )


def write_attempt_resolution(
    attempt_dir: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """写一次不可变的运行判定记录；已存在时拒绝覆盖。

    Args:
        attempt_dir: attempt 目录（名字必须以 ``attempt-`` 开头）。
        payload: 不含 ``schema``/``record_sha256`` 的判定字段；若显式给出
            ``schema`` 必须与本模块 schema 一致。字段与枚举见
            :data:`_RESOLUTION_FIELDS`。

    Returns:
        写入的完整记录（含 ``record_sha256``）。

    Raises:
        AttemptResolutionError: 字段/枚举非法，或文件已存在（不可变）。
    """
    attempt_dir = Path(attempt_dir)
    attempt_id = _attempt_id_from_dir(attempt_dir)
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"attempt_resolution payload 必须是映射：{type(payload).__name__}"
        )
    data: dict[str, Any] = dict(payload)
    provided_schema = data.get("schema")
    if provided_schema is not None and provided_schema != ATTEMPT_RESOLUTION_SCHEMA:
        raise AttemptResolutionError(
            f"attempt_resolution schema 必须为 {ATTEMPT_RESOLUTION_SCHEMA!r}："
            f"{provided_schema!r}"
        )
    data["schema"] = ATTEMPT_RESOLUTION_SCHEMA
    data.pop("record_sha256", None)
    _validate_resolution_payload(data, attempt_id=attempt_id)
    data["record_sha256"] = _record_digest(data, record_field="record_sha256")
    _atomic_write_json_exclusive(attempt_dir / ATTEMPT_RESOLUTION_NAME, data)
    return data


def read_attempt_resolution(attempt_dir: Path) -> dict[str, Any] | None:
    """读取并校验运行判定记录；缺失返回 ``None``，损坏/冲突抛错。"""
    path = Path(attempt_dir) / ATTEMPT_RESOLUTION_NAME
    if not path.is_file():
        return None
    payload = _read_json_file(path, what=ATTEMPT_RESOLUTION_NAME)
    if not isinstance(payload, Mapping):
        raise AttemptResolutionError(
            f"{ATTEMPT_RESOLUTION_NAME} 顶层必须是字典"
        )
    attempt_id = _attempt_id_from_dir(attempt_dir)
    _validate_resolution_payload(payload, attempt_id=attempt_id)
    _verify_record_digest(
        payload, record_field="record_sha256", what=ATTEMPT_RESOLUTION_NAME
    )
    return dict(payload)
