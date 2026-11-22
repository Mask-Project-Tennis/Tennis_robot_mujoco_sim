"""通用摘要与序列化小工具（阶段闭包/决策/冻结共用底座）。

``_selected_digest`` 的行证据排序键与 19 个稳定字段必须原字节不变（C2 合同）；
``_payload_digest`` 是决策与冻结记录摘要的唯一实现，``_existing_same`` 提供
不可变历史的幂等比较。不得在其它模块复制这些实现。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    TaskSpec,
    canonical_json,
    load_json,
    sha256_file,
    sha256_payload,
)
from scripts.exp.tuning_gates.errors import GateError

# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    """返回带时区的 UTC ISO 时间字符串。"""
    return datetime.now(timezone.utc).isoformat()

def _is_sha256(value: Any) -> bool:
    """判断值是否为 64 位十六进制摘要。"""
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdefABCDEF" for character in value)

def _require_sha256(
    value: Any, *, field: str, error_type: type[GateError]
) -> str:
    """要求字段是 64 位十六进制摘要，否则抛出给定异常类型。"""
    if not _is_sha256(value):
        raise error_type(f"{field} 必须是 64 位十六进制 SHA256：{value!r}")
    return str(value)

def _require_non_empty_str(value: Any, *, field: str) -> str:
    """要求字段是非空字符串。"""
    if not isinstance(value, str) or not value.strip():
        raise GateError(f"{field} 必须是非空字符串：{value!r}")
    return value

def _require_positive_int(value: Any, *, field: str) -> int:
    """要求字段是正整数（拒绝 bool 与浮点伪装）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GateError(f"{field} 必须是正整数：{value!r}")
    return value

def _require_positive_number(value: Any, *, field: str) -> float:
    """要求字段是有限正数（int/float 均可，拒绝 bool）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(f"{field} 必须是正数：{value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise GateError(f"{field} 必须是有限正数：{value!r}")
    return number

def _jsonable(payload: Any, *, field: str) -> str:
    """用规范 JSON 序列化做一次 allow_nan=False 校验。"""
    try:
        return canonical_json(payload)
    except (TypeError, ValueError) as exc:
        raise GateError(f"{field} 不可规范 JSON 序列化：{exc}") from exc

def _json_ready(value: Any) -> Any:
    """递归把元组等容器转换为 JSON 原生结构（用于清单稳定比较）。"""
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value

def _selected_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """计算阶段证据摘要：按 task/attempt/digest 排序后的稳定摘要。

    只纳入与证据身份相关的稳定字段，不纳入 wall-time 等易变指标；排序
    键固定为 ``(task_id, attempt_id, evidence_sha256, resolution_sha256)``，
    保证同一证据集合在重复提取时得到同一摘要。
    """
    stable: list[dict[str, Any]] = []
    for row in rows:
        stable.append(
            {
                "task_id": str(row.get("task_id") or ""),
                "attempt_id": str(row.get("attempt_id") or ""),
                "phase": str(row.get("phase") or ""),
                "mode": str(row.get("mode") or ""),
                "candidate_id": str(row.get("candidate_id") or ""),
                "case_id": str(row.get("case_id") or ""),
                "physics_condition_id": str(
                    row.get("physics_condition_id") or ""
                ),
                "status": str(row.get("status") or ""),
                "validation_status": str(row.get("validation_status") or ""),
                "diagnostic_status": str(
                    row.get("diagnostic_status") or ""
                ),
                "success": bool(row.get("success")),
                "legacy": bool(row.get("legacy")),
                "verified": bool(row.get("verified")),
                "task_payload_sha256": row.get("task_payload_sha256"),
                "evidence_sha256": row.get("evidence_sha256"),
                "evidence_npz_sha256": row.get("evidence_npz_sha256"),
                "completion_sha256": row.get("completion_sha256"),
                "resolution_sha256": row.get("resolution_sha256"),
                "input_validation_sha256": row.get("input_validation_sha256"),
            }
        )
    stable.sort(
        key=lambda item: (
            item["task_id"],
            item["attempt_id"],
            str(item["evidence_sha256"] or ""),
            str(item["resolution_sha256"] or ""),
        )
    )
    return sha256_payload(stable)

def _canonical_task_payload(tasks: Sequence[TaskSpec]) -> list[dict[str, Any]]:
    """任务清单的规范序列化（无 tasks 文件时的摘要回退）。"""
    return [task.to_dict() for task in tasks]

def _source_tasks_sha256(
    tasks: Sequence[TaskSpec], tasks_path: Path | None
) -> tuple[str, str]:
    """返回 ``(任务摘要, 摘要来源)``。

    优先使用真实任务文件摘要（运行器/生成器读取的同一份不可变清单）；
    未提供路径时退回任务对象规范序列化的摘要。两者都能被独立复核，
    但只有文件摘要与磁盘内容严格一致。
    """
    if tasks_path is not None:
        path = Path(tasks_path)
        if not path.is_file():
            raise GateError(f"任务清单不存在：{path}")
        return sha256_file(path), "tasks_file"
    return sha256_payload(_canonical_task_payload(tasks)), "tasks_payload"

def _payload_digest(payload: Mapping[str, Any], *, field: str) -> str:
    """计算排除自校验字段后的规范 JSON 摘要。"""
    body = {key: value for key, value in payload.items() if key != field}
    try:
        return sha256_payload(body)
    except (TypeError, ValueError) as exc:
        raise GateError(f"决策/冻结记录不可规范序列化：{exc}") from exc

def _existing_same(
    path: Path,
    payload: Mapping[str, Any],
    *,
    volatile: frozenset[str] = frozenset(),
) -> bool:
    """判断已存在文件是否与待写内容语义一致（排除时间戳等易变字段）。

    幂等语义：同一份证据与选择重复写入时，只允许易变字段不同；其余业务
    字段必须完全一致。任何其它差异都视为篡改或语义变化，由调用方拒绝
    覆盖。

    Args:
        path: 已存在的记录路径。
        payload: 本次准备写入的记录。
        volatile: 允许随重复写入变化的字段名集合。

    Returns:
        业务字段是否一致。

    Raises:
        GateError: 已存在文件损坏或不可规范比较。
    """
    try:
        existing = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise GateError(f"已存在的记录损坏，不能覆盖：{path}：{exc}") from exc
    if not isinstance(existing, Mapping):
        raise GateError(f"已存在的记录顶层不是对象：{path}")
    try:
        existing_body = {
            key: value
            for key, value in dict(existing).items()
            if key not in volatile
        }
        payload_body = {
            key: value
            for key, value in dict(payload).items()
            if key not in volatile
        }
        return canonical_json(existing_body) == canonical_json(payload_body)
    except (TypeError, ValueError) as exc:
        raise GateError(f"已存在的记录不可规范比较：{path}：{exc}") from exc
