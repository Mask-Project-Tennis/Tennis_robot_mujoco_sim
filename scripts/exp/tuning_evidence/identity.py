"""身份字符串、评价协议与任务身份/可执行性校验。

本模块只依赖常量/异常与 E1 的 ``EvaluationProtocol``/``TaskSpec`` 类型；
评分模块只在 ``verify.py`` 引入。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    SCORING_CONTRACT_VERSION,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    TaskSpec,
    _require_sha256_hex,
    assert_task_executable,
)
from scripts.exp.tuning_evidence.constants import IDENTITY_KEYS
from scripts.exp.tuning_evidence.errors import (
    EvidenceIdentityError,
    EvidenceIntegrityError,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol


def _attempt_id_from_dir(directory: Path, *, field: str = "attempt_dir") -> str:
    """从 attempt 目录名取 attempt_id；目录名必须以 ``attempt-`` 开头。"""
    name = Path(directory).name
    if not name.startswith("attempt-"):
        raise ValueError(f"{field} 目录名必须以 attempt- 开头：{name!r}")
    return name


def _resolve_within_root(root: Path, relative: str, *, field: str) -> Path:
    """把 artifacts 中的相对路径解析到 attempt 根内；拒绝绝对/越界路径。"""
    if not isinstance(relative, str) or not relative:
        raise EvidenceIntegrityError(f"{field} 的 artifact 路径非法：{relative!r}")
    candidate = Path(relative)
    if candidate.is_absolute():
        raise EvidenceIntegrityError(
            f"{field} 拒绝绝对路径 artifact：{relative!r}"
        )
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise EvidenceIntegrityError(
            f"{field} 的 artifact 路径越出 attempt 根：{relative!r}"
        )
    return resolved


# ---------------------------------------------------------------------------
# 身份与协议校验
# ---------------------------------------------------------------------------


def _validate_identity_mapping(
    identity: Mapping[str, str], *, require_attempt: str | None = None
) -> dict[str, str]:
    """校验证据身份六键完整且非空，返回规范化 dict。"""
    if not isinstance(identity, Mapping):
        raise TypeError(f"identity 必须是映射：{type(identity).__name__}")
    normalized: dict[str, str] = {}
    for key in IDENTITY_KEYS:
        value = identity.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"identity[{key!r}] 必须是非空字符串：{value!r}")
        normalized[key] = value
    if require_attempt is not None and normalized["attempt"] != require_attempt:
        raise EvidenceIdentityError(
            "identity attempt 与 attempt 目录不一致："
            f"{normalized['attempt']!r} != {require_attempt!r}"
        )
    return normalized


def _require_protocol(protocol: EvaluationProtocol) -> EvaluationProtocol:
    """要求协议对象类型正确（与 E1 评分入口保持同一契约）。"""
    if type(protocol) is not EvaluationProtocol:
        raise TypeError(
            "protocol 必须是 EvaluationProtocol："
            f"{type(protocol).__name__}"
        )
    return protocol


def _check_protocol_identity(
    protocol: EvaluationProtocol, identity: Mapping[str, str]
) -> None:
    """协议摘要必须与证据身份中的 ``protocol_hash`` 一致。"""
    if protocol.hash != identity["protocol_hash"]:
        raise EvidenceIdentityError(
            "protocol_hash 与证据身份不一致："
            f"{protocol.hash!r} != {identity['protocol_hash']!r}"
        )


def _protocol_from_payload(
    payload: Mapping[str, Any], *, identity: Mapping[str, str], what: str
) -> EvaluationProtocol:
    """从证据 JSON 的 ``protocol`` 字段恢复协议并校验摘要。"""
    raw_protocol = payload.get("protocol")
    if not isinstance(raw_protocol, Mapping):
        raise EvidenceIntegrityError(f"{what} 缺少 protocol 字典")
    try:
        protocol = EvaluationProtocol.from_dict(raw_protocol)
    except (TypeError, ValueError) as exc:
        raise EvidenceIntegrityError(f"{what} 的 protocol 无法解析：{exc}") from exc
    stored_hash = payload.get("protocol_hash")
    if not isinstance(stored_hash, str) or stored_hash != protocol.hash:
        raise EvidenceIntegrityError(
            f"{what} 的 protocol_hash 与 protocol 内容不一致：{stored_hash!r}"
        )
    if protocol.hash != identity["protocol_hash"]:
        raise EvidenceIdentityError(
            f"{what} 的 protocol_hash 与身份不一致："
            f"{protocol.hash!r} != {identity['protocol_hash']!r}"
        )
    return protocol


def _protocol_from_task(task: TaskSpec) -> EvaluationProtocol:
    """从 TaskSpec 恢复评价协议并核对顶层摘要。"""
    raw_protocol = task.evaluation_protocol
    if not isinstance(raw_protocol, Mapping):
        raise TypeError("task.evaluation_protocol 必须是映射")
    protocol = EvaluationProtocol.from_dict(raw_protocol)
    if protocol.hash != task.evaluation_protocol_hash:
        raise ValueError(
            "task.evaluation_protocol_hash 与协议内容不一致："
            f"{task.evaluation_protocol_hash!r} != {protocol.hash!r}"
        )
    return protocol


def _task_identity(task: TaskSpec, attempt_id: str) -> dict[str, str]:
    """由 TaskSpec 构造证据身份六键。"""
    campaign = task.campaign_id
    payload_hash = task.task_payload_sha256
    if not isinstance(campaign, str) or not campaign:
        raise ValueError(f"task.campaign_id 非法：{campaign!r}")
    if not isinstance(payload_hash, str) or not payload_hash:
        raise ValueError(
            "task.task_payload_sha256 缺失：v1 任务不可生成证据身份，"
            "请重新物化 v2 任务"
        )
    return {
        "campaign": campaign,
        "task": task.task_id,
        "attempt": attempt_id,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": payload_hash,
    }


def _require_v3_identity(task: TaskSpec) -> None:
    """校验 v3 任务的评分合同、有效物理摘要与协议摘要一致（不放松）。

    v3 任务新增 ``evaluation_contract_version`` 与 ``effective_physics_hash``
    两个身份字段：前者必须等于当前评分合同，后者必须是 64 位小写十六进制
    摘要；同时协议摘要必须与协议内容一致，避免摘要与内容脱钩后仍被写证据。

    Args:
        task: 待校验的 v3 任务。

    Raises:
        ValueError: 评分合同版本不匹配、有效物理摘要非法或协议摘要不一致。
    """
    if task.evaluation_contract_version != SCORING_CONTRACT_VERSION:
        raise ValueError(
            "v3 任务的 evaluation_contract_version 必须是当前评分合同："
            f"期望 {SCORING_CONTRACT_VERSION!r}，"
            f"实际 {task.evaluation_contract_version!r}；"
            "请使用当前评分合同重新物化任务（不自动改写旧任务）"
        )
    _require_sha256_hex("effective_physics_hash", task.effective_physics_hash)
    # 复用既有协议恢复逻辑：协议内容与 task.evaluation_protocol_hash 必须一致。
    _protocol_from_task(task)


def _require_executable_task(task: TaskSpec) -> TaskSpec:
    """校验任务可生成证据身份。

    v1 旧任务只读、不可执行；v2 保持 B5 之前的 legacy 可执行边界（仅要求
    载荷摘要非空且 ``assert_task_executable`` 通过）；v3 是当前默认 schema，
    额外要求评分合同版本、有效物理摘要与协议摘要严格自洽。不自动升级旧
    campaign 的任务 schema。

    Args:
        task: 待校验任务。

    Returns:
        校验通过的任务本身。

    Raises:
        TypeError: task 不是 TaskSpec。
        ValueError: schema 版本不可执行、载荷摘要缺失或身份字段不自洽。
    """
    if not isinstance(task, TaskSpec):
        raise TypeError(f"task 必须是 TaskSpec：{type(task).__name__}")
    if task.schema_version == TASK_SCHEMA_VERSION_V3:
        _require_v3_identity(task)
    elif task.schema_version != TASK_SCHEMA_VERSION_V2:
        raise ValueError(
            "v1 任务不可执行：证据校验要求 r1d_tuning_task_v2 或 "
            f"r1d_tuning_task_v3（当前 {task.schema_version!r}），"
            "请重新物化任务（不自动改写旧文件）"
        )
    if task.task_payload_sha256 is None:
        raise ValueError(
            "task.task_payload_sha256 缺失：不可执行任务，请重新物化 v2/v3 任务"
        )
    assert_task_executable(task)
    return task


# ---------------------------------------------------------------------------
# 证据写入
# ---------------------------------------------------------------------------


def _evidence_identity_for_write(
    destination: Path, identity: Mapping[str, str]
) -> dict[str, str]:
    """校验写入身份；attempt 目录名与身份 attempt 必须一致。"""
    require_attempt = (
        Path(destination).name if Path(destination).name.startswith("attempt-") else None
    )
    return _validate_identity_mapping(identity, require_attempt=require_attempt)


def _check_input_validation_identity(
    payload: Mapping[str, Any],
    task: TaskSpec,
    attempt_id: str,
    *,
    require_validated: bool = True,
) -> None:
    """输入验证记录必须与任务科学身份逐项一致。

    Args:
        payload: 已读回的 ``input_validation.json``。
        task: 任务载荷。
        attempt_id: attempt 目录名。
        require_validated: 为 ``True`` 时要求 ``validated=True``；运行判定已
            明确给出 ``invalid/input_integrity_error`` 时可传 ``False``，让
            resolution 的隔离结论（而不是身份异常）决定规范行分类。
    """
    expected = {
        "campaign_id": task.campaign_id,
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "code_identity_hash": task.code_identity_hash,
        "task_payload_hash": task.task_payload_sha256,
        "protocol_hash": task.evaluation_protocol_hash,
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise EvidenceIdentityError(
                f"input_validation.{field} 与任务身份不一致："
                f"{payload.get(field)!r} != {value!r}"
            )
    if require_validated and payload.get("validated") is not True:
        raise EvidenceIdentityError(
            "input_validation.validated 不是 True，不能证明输入已验证"
        )


def _check_resolution_identity(
    payload: Mapping[str, Any], task: TaskSpec, attempt_id: str
) -> None:
    """运行判定记录必须属于同一任务/attempt。"""
    if payload.get("task") != task.task_id:
        raise EvidenceIdentityError(
            "attempt_resolution.task 与任务不一致："
            f"{payload.get('task')!r} != {task.task_id!r}"
        )
    if payload.get("attempt") != attempt_id:
        raise EvidenceIdentityError(
            "attempt_resolution.attempt 与 attempt 目录不一致："
            f"{payload.get('attempt')!r} != {attempt_id!r}"
        )
