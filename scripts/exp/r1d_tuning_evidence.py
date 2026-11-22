"""调参原始证据编解码与尝试终态校验（E2d S2）。

本模块位于 ``scripts/exp`` 层，是 R1D 调参证据链的**唯一**序列化/校验入口：

- :func:`write_evaluation_evidence` / :func:`read_evaluation_evidence`：
  把 E1 的 :class:`~src.sim.episode.assessment.records.EvaluationEvidence`
  与 :class:`~src.sim.episode.evaluation_protocol.EvaluationProtocol` 写成
  ``evidence.json`` + ``evidence.npz`` 并可逐键读回；评分算法完全复用
  :func:`~src.sim.episode.assessment.scoring.evaluate_evidence`，本模块不复制、
  不改写评分逻辑。
- :func:`write_unreachable_evidence` / :func:`read_unreachable_evidence`：
  球不可达等“未构造装配”的专门失败记录（``kind="unreachable"``），不伪造
  轨迹数组，``safe_complete_success`` 必须为 ``False``。
- :func:`write_input_validation` / :func:`read_input_validation`：
  worker 在全部输入校验之后、回合执行之前原子写入的输入验证记录。
- :func:`write_attempt_resolution` / :func:`read_attempt_resolution`：
  scheduler 在子进程结束/确认终止后写一次的不可变运行判定记录。
- :func:`verify_attempt_evidence`：综合输入验证、运行判定、真实
  ``completion.json`` 与证据摘要的校验入口，返回 S3 extractor 唯一消费的
  规范行；有效终态绝不单独由 ``completion.json`` 决定。

设计约束（合同 B）：

- 纯统计读取：本模块不 import MuJoCo / 模型 / 网络 / 硬件，import 期不写文件；
- 身份冲突、摘要损坏、路径逃逸一律抛 ``ValueError`` 子类（``error_kind =
  "artifact_integrity_error"``），不得降级为普通 ``failed`` / ``unknown``；
- 非有限浮点（NaN/±Inf）在 JSON 侧用版本标签
  ``{"nonfinite": "nan"|"+inf"|"-inf"}`` 编码，``None`` 与 NaN 严格区分；
  原始 NaN/Inf 在 NPZ 中按原值保存；
- ``attempt_resolution.json`` 不可变，已存在时拒绝覆盖；读回时校验
  ``record_sha256``，损坏必须抛错而不是返回 ``None``。
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import fields as dataclass_fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION_V2,
    AttemptResult,
    TaskSpec,
    assert_task_executable,
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    sha256_file,
    sha256_payload,
)
from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.assessment.scoring import (
    EVALUATION_SCHEMA,
    INDEX_CONVENTION,
    evaluate_evidence,
    evaluate_unreachable,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol

__all__ = [
    "ATTEMPT_RESOLUTION_NAME",
    "ATTEMPT_RESOLUTION_SCHEMA",
    "EFFECTIVE_STATUSES",
    "ERROR_KINDS",
    "EVIDENCE_JSON_ARTIFACT",
    "EVIDENCE_JSON_NAME",
    "EVIDENCE_KINDS",
    "EVIDENCE_NPZ_ARTIFACT",
    "EVIDENCE_NPZ_NAME",
    "EVIDENCE_ROW_SCHEMA",
    "EVIDENCE_SCHEMA",
    "IDENTITY_KEYS",
    "INPUT_VALIDATION_NAME",
    "INPUT_VALIDATION_SCHEMA",
    "READ_EVIDENCE_ARRAY_NAMES",
    "REQUIRED_ARRAY_NAMES",
    "RUN_METRIC_KEYS",
    "VALIDATION_STATUSES",
    "AttemptResolutionError",
    "EvidenceError",
    "EvidenceIdentityError",
    "EvidenceIncompleteError",
    "EvidenceIntegrityError",
    "collect_phase_canonical_rows",
    "read_attempt_resolution",
    "read_evaluation_evidence",
    "read_input_validation",
    "read_unreachable_evidence",
    "verify_attempt_evidence",
    "write_attempt_resolution",
    "write_evaluation_evidence",
    "write_input_validation",
    "write_unreachable_evidence",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: ``evidence.json`` 的 schema 版本（证据文件格式版本，不是评分 schema）。
EVIDENCE_SCHEMA = "r1d_tuning_evidence_v1"
#: 输入验证记录 schema。
INPUT_VALIDATION_SCHEMA = "r1d_tuning_input_validation_v1"
#: 运行判定记录 schema。
ATTEMPT_RESOLUTION_SCHEMA = "r1d_tuning_attempt_resolution_v1"
#: 统一规范行的 schema（S3 extractor 唯一消费格式）。
EVIDENCE_ROW_SCHEMA = "r1d_tuning_evidence_row_v1"

#: 证据文件固定文件名（写入 attempt 目录）。
EVIDENCE_JSON_NAME = "evidence.json"
EVIDENCE_NPZ_NAME = "evidence.npz"
#: 输入验证/运行判定的固定文件名。
INPUT_VALIDATION_NAME = "input_validation.json"
ATTEMPT_RESOLUTION_NAME = "attempt_resolution.json"

#: completion artifacts 中的证据条目名。
EVIDENCE_JSON_ARTIFACT = "evidence_json"
EVIDENCE_NPZ_ARTIFACT = "evidence_npz"

#: 证据文件允许的 kind。
EVIDENCE_KINDS: tuple[str, ...] = ("evaluation", "unreachable")

#: 证据身份必须包含的六个键（跨 campaign/task/attempt/代码/协议/科学载荷）。
IDENTITY_KEYS: tuple[str, ...] = (
    "campaign",
    "task",
    "attempt",
    "code_identity_hash",
    "protocol_hash",
    "task_payload_hash",
)

#: run_metrics 的固定六个键；每个键的“原始缺失状态”单独记录。
RUN_METRIC_KEYS: tuple[str, ...] = (
    "total_steps",
    "safe_steps",
    "mpc_done",
    "stop_reason",
    "unsafe",
    "error",
)

#: NPZ 数组名（与 ``EvaluationEvidence`` 字段一一对应）。
READ_EVIDENCE_ARRAY_NAMES: tuple[str, ...] = (
    "X",
    "U",
    "ball_pos",
    "ball_vel",
    "TCP",
    "tau",
    "q_lower",
    "q_upper",
    "qdot_max",
)
#: 证据不可缺少的数组（缺少即视为证据不完整，不能重评分）。
REQUIRED_ARRAY_NAMES: tuple[str, ...] = ("X", "U", "q_lower", "q_upper", "qdot_max")
#: 可选数组：``None`` 表示没有观测到该历史，而不是空数组。
OPTIONAL_ARRAY_NAMES: tuple[str, ...] = ("ball_pos", "ball_vel", "TCP", "tau")

#: 可重评分所需的全部历史/限位数组（verify 判定“完整证据”的依据）。
_COMPLETE_ARRAY_NAMES: tuple[str, ...] = READ_EVIDENCE_ARRAY_NAMES

#: 运行判定的枚举值。
VALIDATION_STATUSES: tuple[str, ...] = ("validated", "invalid", "unknown")
EFFECTIVE_STATUSES: tuple[str, ...] = (
    "ok",
    "failed",
    "timeout",
    "error",
    "interrupted",
    "invalid",
    "unknown",
)
ERROR_KINDS: tuple[str | None, ...] = (
    None,
    "execution_error",
    "timeout",
    "interrupted",
    "input_integrity_error",
    "artifact_integrity_error",
)

#: 非有限浮点在 JSON 中的标签键与允许标签。
_NONFINITE_KEY = "nonfinite"
_NONFINITE_LABELS: Mapping[str, float] = {
    "nan": math.nan,
    "+inf": math.inf,
    "-inf": -math.inf,
}

#: 运行判定 payload 的必填字段（``schema`` 由写入函数补齐/校验）。
_RESOLUTION_FIELDS: tuple[str, ...] = (
    "schema",
    "task",
    "attempt",
    "input_validation_sha256",
    "completion_sha256",
    "exit_code",
    "timed_out",
    "interrupted",
    "effective_status",
    "validation_status",
    "error_kind",
    "reason",
    "record_sha256",
)

#: 输入验证 payload 的必填字段。
_INPUT_VALIDATION_FIELDS: tuple[str, ...] = (
    "schema",
    "campaign_id",
    "task_id",
    "attempt_id",
    "code_identity_hash",
    "task_payload_hash",
    "input_manifest_hash",
    "protocol_hash",
    "validated",
    "validated_utc",
    "record_sha256",
)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class EvidenceError(ValueError):
    """证据编解码/校验错误基类。

    ``error_kind`` 固定为 ``"artifact_integrity_error"``：任何证据损坏都必须
    阻断 phase 闭合，不能降级为普通失败。
    """

    error_kind = "artifact_integrity_error"


class EvidenceIntegrityError(EvidenceError):
    """证据文件缺失、摘要不符、schema 不支持或内容自相矛盾。"""


class EvidenceIncompleteError(EvidenceError):
    """证据存在但缺少可重评分所需的必要数组/字段。"""


class EvidenceIdentityError(EvidenceError):
    """证据/输入记录/运行判定与任务身份不一致（身份冲突必须抛错）。"""


class AttemptResolutionError(ValueError):
    """运行判定记录损坏或违反不可变契约。"""

    error_kind = "artifact_integrity_error"


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _utc_now_text() -> str:
    """当前 UTC 时间（秒级、``Z`` 后缀）文本。"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _encode_nonfinite_float(value: float, *, field: str) -> float | dict[str, str]:
    """把浮点编码为 JSON 安全值：NaN/±Inf 使用版本标签。"""
    number = float(value)
    if math.isnan(number):
        return {_NONFINITE_KEY: "nan"}
    if math.isinf(number):
        return {_NONFINITE_KEY: "+inf" if number > 0 else "-inf"}
    return number


def _encode_optional_nonfinite_float(
    value: float | None, *, field: str
) -> float | dict[str, str] | None:
    """可选浮点编码：``None`` 保持 JSON ``null``，与 NaN 严格区分。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{field} 必须是浮点或 None：{type(value).__name__}")
    return _encode_nonfinite_float(value, field=field)


def _decode_optional_nonfinite_float(
    value: Any, *, field: str
) -> float | None:
    """解码可选浮点；只接受 JSON null、数字或固定非有限标签。"""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if set(value.keys()) != {_NONFINITE_KEY}:
            raise EvidenceIntegrityError(
                f"{field} 的非有限标签格式非法：{dict(value)!r}"
            )
        label = value[_NONFINITE_KEY]
        if not isinstance(label, str) or label not in _NONFINITE_LABELS:
            raise EvidenceIntegrityError(f"{field} 的非有限标签未知：{label!r}")
        return float(_NONFINITE_LABELS[label])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceIntegrityError(
            f"{field} 必须是浮点/None/非有限标签：{value!r}"
        )
    return float(value)


def _plain_int(value: Any, *, field: str) -> int:
    """校验并转换整数（拒绝 bool 冒充 int）。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{field} 必须是整数：{type(value).__name__}")
    return int(value)


def _decode_int(value: Any, *, field: str) -> int:
    """从 JSON 值解码整数。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceIntegrityError(f"{field} 必须是整数：{value!r}")
    return int(value)


def _plain_bool(value: Any, *, field: str) -> bool:
    """校验并转换布尔。"""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} 必须是布尔：{type(value).__name__}")
    return bool(value)


def _decode_bool(value: Any, *, field: str) -> bool:
    """从 JSON 值解码布尔。"""
    if not isinstance(value, bool):
        raise EvidenceIntegrityError(f"{field} 必须是布尔：{value!r}")
    return value


def _plain_optional_str(value: Any, *, field: str) -> str | None:
    """校验可选字符串。"""
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"{field} 必须是字符串或 None：{type(value).__name__}")


def _decode_optional_str(value: Any, *, field: str) -> str | None:
    """从 JSON 值解码可选字符串。"""
    if value is None or isinstance(value, str):
        return value
    raise EvidenceIntegrityError(f"{field} 必须是字符串或 None：{value!r}")


def _plain_str(value: Any, *, field: str) -> str:
    """校验必填字符串。"""
    if not isinstance(value, str):
        raise TypeError(f"{field} 必须是字符串：{type(value).__name__}")
    return value


def _decode_required_str(value: Any, *, field: str) -> str:
    """从 JSON 值解码必填字符串。"""
    if not isinstance(value, str):
        raise EvidenceIntegrityError(f"{field} 必须是字符串：{value!r}")
    return value


def _decode_positive_int(value: Any, *, field: str) -> int:
    """解码正整数（nq/nu 维数）。"""
    number = _decode_int(value, field=field)
    if number < 1:
        raise EvidenceIntegrityError(f"{field} 必须为正整数：{number!r}")
    return number


def _decode_sha256(value: Any, *, field: str) -> str | None:
    """解码可空 SHA256 摘要（64 位小写十六进制）。"""
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise EvidenceIntegrityError(f"{field} 必须为 64 位小写十六进制：{value!r}")
    return value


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


def _record_digest(payload: Mapping[str, Any], *, record_field: str) -> str:
    """计算记录摘要（排除记录摘要字段自身的规范 JSON SHA256）。"""
    content = {key: value for key, value in payload.items() if key != record_field}
    return sha256_payload(content)


def _verify_record_digest(
    payload: Mapping[str, Any], *, record_field: str, what: str
) -> str:
    """校验并返回记录摘要；不符或缺失一律视为损坏。"""
    stored = payload.get(record_field)
    if not isinstance(stored, str) or len(stored) != 64:
        raise EvidenceIntegrityError(
            f"{what} 的 {record_field} 缺失或格式非法：{stored!r}"
        )
    expected = _record_digest(payload, record_field=record_field)
    if stored != expected:
        raise EvidenceIntegrityError(
            f"{what} 的 {record_field} 与内容不符（文件被篡改）："
            f"{stored!r} != {expected!r}"
        )
    return stored


def _artifact_entry(path: Path) -> dict[str, Any]:
    """构造 completion artifacts 的既有条目格式 ``{path, sha256, size}``。"""
    return {
        "path": Path(path).name,
        "sha256": sha256_file(Path(path)),
        "size": Path(path).stat().st_size,
    }


def _read_json_file(path: Path, *, what: str) -> Any:
    """读 JSON；解析/IO 失败统一包装为证据损坏错误。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceIntegrityError(f"{what} 无法读取/解析：{exc}") from exc


def _atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """同目录临时文件 + ``os.replace`` 原子写 NPZ。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **dict(arrays))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json_exclusive(path: Path, payload: Any) -> None:
    """原子创建 JSON 文件；目标已存在时抛 ``AttemptResolutionError``。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(payload) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise AttemptResolutionError(
                f"{path.name} 已存在；attempt_resolution 不可覆盖"
            ) from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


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


def _require_executable_task(task: TaskSpec) -> TaskSpec:
    """v1 任务不可执行；v2 任务必须能通过 ``assert_task_executable``。"""
    if not isinstance(task, TaskSpec):
        raise TypeError(f"task 必须是 TaskSpec：{type(task).__name__}")
    if task.schema_version != TASK_SCHEMA_VERSION_V2:
        raise ValueError(
            "v1 任务不可执行：证据校验要求 r1d_tuning_task_v2"
            f"（当前 {task.schema_version!r}），请重新物化任务"
        )
    if task.task_payload_sha256 is None:
        raise ValueError(
            "task.task_payload_sha256 缺失：v1 任务不可执行，请重新物化 v2 任务"
        )
    assert_task_executable(task)
    return task


# ---------------------------------------------------------------------------
# 证据数组与事件编解码
# ---------------------------------------------------------------------------


def _to_storage_array(value: Any, *, name: str) -> np.ndarray:
    """把历史/限位转换为可存 NPZ 的 ndarray，保持 dtype/shape。"""
    if isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        try:
            array = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"证据数组 {name} 无法转换为 ndarray：{exc}") from exc
    else:
        raise TypeError(
            f"证据数组 {name} 必须是 ndarray 或序列：{type(value).__name__}"
        )
    if array.dtype.kind in "OUSV" or array.dtype.kind == "M":
        raise ValueError(f"证据数组 {name} 的 dtype 不支持：{array.dtype}")
    if not (np.issubdtype(array.dtype, np.number) or array.dtype == np.bool_):
        raise ValueError(f"证据数组 {name} 的 dtype 非数值：{array.dtype}")
    return array


def _array_values_of_evidence(
    evidence: EvaluationEvidence,
) -> dict[str, Any]:
    """按 NPZ 键读取 EvaluationEvidence 的九个数组字段。"""
    return {
        "X": evidence.x_history,
        "U": evidence.u_history,
        "ball_pos": evidence.ball_pos_history,
        "ball_vel": evidence.ball_vel_history,
        "TCP": evidence.tcp_speed_history,
        "tau": evidence.tau_history,
        "q_lower": evidence.q_lower,
        "q_upper": evidence.q_upper,
        "qdot_max": evidence.qdot_max,
    }


def _written_history_width(name: str, *, nq: int, nu: int) -> int | None:
    """返回写盘历史字段的存储列宽；TCP 保持一维、非历史字段返回 ``None``。

    ``X``/``U``/``tau``/``ball_pos``/``ball_vel`` 在 NPZ 中以二维
    ``(帧数, 列宽)`` 独立数组存储，列宽由 nq/nu 和字段角色唯一确定。
    ``TCP`` 按合同保持一维 ``(帧数,)``，``q_lower``/``q_upper``/``qdot_max``
    是单帧限位向量，均不参与空历史规范化。
    """
    if name == "X":
        return 2 * nq
    if name in ("U", "tau"):
        return nu
    if name in ("ball_pos", "ball_vel"):
        return 3
    return None


def _normalize_empty_history(
    array: np.ndarray, *, name: str, nq: int, nu: int
) -> np.ndarray:
    """把合法的一维空历史规范化为明确的二维存储形状（仅写端执行）。

    生产侧零执行步的 ``U_history=[]``/``tau_history=[]`` 经
    ``_as_float_array`` 得到一维 ``(0,)``，其列宽本身不可判定（E01）。写盘时
    按字段角色和 nq/nu 把它规范化为 ``(0, 列宽)`` 的独立二维数组；返回的是
    新数组，借用自 ``EvaluationEvidence`` 的原输入对象保持不变。非空数组、
    已是二维的空数组以及 TCP/限位字段一律原样返回：``(1,0)``、``(0,错误列数)``
    和维度不明的空数组仍由 ``_validate_array_shapes`` 严格拒绝，不做补零或
    reshape。

    Args:
        array: 经 ``_to_storage_array`` 转换后的待存数组。
        name: 证据数组名（``READ_EVIDENCE_ARRAY_NAMES`` 之一）。
        nq: 广义坐标维数。
        nu: 控制维数。

    Returns:
        可写入 NPZ 的数组；仅一维空历史会被替换为新构造的二维空数组。
    """
    width = _written_history_width(name, nq=nq, nu=nu)
    if width is None:
        return array
    if array.size == 0 and array.ndim == 1:
        return np.zeros((0, width), dtype=array.dtype)
    return array


def _validate_array_shapes(
    arrays: Mapping[str, np.ndarray], *, nq: int, nu: int, what: str
) -> None:
    """严格校验数组维数与 nq/nu/字段角色一致（空历史也必须维度明确）。

    写端在调用本函数前会先把合法一维空历史规范化为二维存储（见
    ``_normalize_empty_history``）；读端不做任何规范化，因此 ``(0,)`` 冒充
    历史数组、``(1,0)``、``(0,错误列数)`` 或维度不明的数组都会被拒绝。
    """
    for name, array in arrays.items():
        if name == "X":
            width = 2 * nq
            if array.ndim != 2 or array.shape[1] != width:
                raise ValueError(f"{what} X 形状必须为 (N,{width})：{array.shape}")
        elif name == "U":
            if array.ndim != 2 or array.shape[1] != nu:
                raise ValueError(f"{what} U 形状必须为 (N,{nu})：{array.shape}")
        elif name == "tau":
            if array.ndim != 2 or array.shape[1] != nu:
                raise ValueError(f"{what} tau 形状必须为 (N,{nu})：{array.shape}")
        elif name in ("q_lower", "q_upper", "qdot_max"):
            if array.ndim != 1 or array.shape[0] != nq:
                raise ValueError(
                    f"{what} {name} 形状必须为 ({nq},)：{array.shape}"
                )
        elif name in ("ball_pos", "ball_vel"):
            if array.ndim != 2 or array.shape[1] != 3:
                raise ValueError(
                    f"{what} {name} 形状必须为 (N,3)：{array.shape}"
                )
        elif name == "TCP":
            if array.ndim != 1:
                raise ValueError(f"{what} TCP 必须是一维数组：{array.shape}")


def _encode_contact_event(event: ContactEvidence) -> dict[str, Any]:
    """把一条 ContactEvidence 原样编码为 JSON（None 与非有限值分别处理）。"""
    if not isinstance(event, ContactEvidence):
        raise TypeError(
            f"contact_events 必须包含 ContactEvidence：{type(event).__name__}"
        )
    return {
        "step": _plain_int(event.step, field="contact_events.step"),
        "time_s": _encode_optional_nonfinite_float(
            event.time_s, field="contact_events.time_s"
        ),
        "ball_geom_name": _plain_str(
            event.ball_geom_name, field="contact_events.ball_geom_name"
        ),
        "other_geom_name": _plain_str(
            event.other_geom_name, field="contact_events.other_geom_name"
        ),
        "surface_kind": _plain_str(
            event.surface_kind, field="contact_events.surface_kind"
        ),
        "distance_m": _encode_optional_nonfinite_float(
            event.distance_m, field="contact_events.distance_m"
        ),
        "face_speed_m_s": _encode_optional_nonfinite_float(
            event.face_speed_m_s, field="contact_events.face_speed_m_s"
        ),
        "physical_contact": _plain_bool(
            event.physical_contact, field="contact_events.physical_contact"
        ),
        "hit_type": _plain_str(event.hit_type, field="contact_events.hit_type"),
    }


def _decode_contact_event(payload: Any) -> ContactEvidence:
    """解码一条 ContactEvidence；缺键/多键/类型不符均视为损坏。"""
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError(
            f"contact_events 项必须是字典：{type(payload).__name__}"
        )
    expected = {field.name for field in dataclass_fields(ContactEvidence)}
    if set(payload.keys()) != expected:
        raise EvidenceIntegrityError(
            "contact_events 项字段与 ContactEvidence 不一致："
            f"缺少 {sorted(expected - set(payload))}，"
            f"多出 {sorted(set(payload) - expected)}"
        )
    return ContactEvidence(
        step=_decode_int(payload["step"], field="contact_events.step"),
        time_s=_decode_optional_nonfinite_float(
            payload["time_s"], field="contact_events.time_s"
        ),
        ball_geom_name=_decode_required_str(
            payload["ball_geom_name"], field="contact_events.ball_geom_name"
        ),
        other_geom_name=_decode_required_str(
            payload["other_geom_name"], field="contact_events.other_geom_name"
        ),
        surface_kind=_decode_required_str(
            payload["surface_kind"], field="contact_events.surface_kind"
        ),
        distance_m=_decode_optional_nonfinite_float(
            payload["distance_m"], field="contact_events.distance_m"
        ),
        face_speed_m_s=_decode_optional_nonfinite_float(
            payload["face_speed_m_s"], field="contact_events.face_speed_m_s"
        ),
        physical_contact=_decode_bool(
            payload["physical_contact"], field="contact_events.physical_contact"
        ),
        hit_type=_decode_required_str(
            payload["hit_type"], field="contact_events.hit_type"
        ),
    )


def _encode_recovery(recovery: RecoveryOutcome) -> dict[str, Any]:
    """把 RecoveryOutcome 编码为 JSON 字典。"""
    if not isinstance(recovery, RecoveryOutcome):
        raise TypeError(f"recovery 必须是 RecoveryOutcome：{type(recovery)}")
    payload: dict[str, Any] = {}
    for field in dataclass_fields(RecoveryOutcome):
        value = getattr(recovery, field.name)
        if field.name in ("start_step", "end_step", "steps"):
            payload[field.name] = _plain_int(value, field=f"recovery.{field.name}")
        elif field.name in ("failed", "numerical_failure"):
            payload[field.name] = _plain_bool(value, field=f"recovery.{field.name}")
        else:
            payload[field.name] = _plain_optional_str(
                value, field=f"recovery.{field.name}"
            )
    return payload


def _decode_recovery(payload: Any) -> RecoveryOutcome:
    """解码 RecoveryOutcome；字段集合必须完全一致。"""
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 recovery 字段")
    expected = {field.name for field in dataclass_fields(RecoveryOutcome)}
    if set(payload.keys()) != expected:
        raise EvidenceIntegrityError(
            "recovery 字段与 RecoveryOutcome 不一致："
            f"缺少 {sorted(expected - set(payload))}，"
            f"多出 {sorted(set(payload) - expected)}"
        )
    values: dict[str, Any] = {}
    for field in dataclass_fields(RecoveryOutcome):
        raw_value = payload[field.name]
        if field.name in ("start_step", "end_step", "steps"):
            values[field.name] = _decode_int(
                raw_value, field=f"recovery.{field.name}"
            )
        elif field.name in ("failed", "numerical_failure"):
            values[field.name] = _decode_bool(
                raw_value, field=f"recovery.{field.name}"
            )
        else:
            values[field.name] = _decode_optional_str(
                raw_value, field=f"recovery.{field.name}"
            )
    return RecoveryOutcome(**values)


def _encode_run_metrics(
    run_metrics: Mapping[str, object],
) -> tuple[dict[str, Any], dict[str, bool]]:
    """编码 run_metrics 及其存在标志，保留每个键的原始缺失状态。"""
    if not isinstance(run_metrics, Mapping):
        raise TypeError(
            f"run_metrics 必须是映射：{type(run_metrics).__name__}"
        )
    unexpected = sorted(set(run_metrics.keys()) - set(RUN_METRIC_KEYS))
    if unexpected:
        raise ValueError(f"run_metrics 含未知键：{unexpected}")
    encoded: dict[str, Any] = {}
    presence: dict[str, bool] = {}
    for key in RUN_METRIC_KEYS:
        if key not in run_metrics:
            presence[key] = False
            continue
        presence[key] = True
        value = run_metrics[key]
        if value is None:
            encoded[key] = None
        elif isinstance(value, (bool, np.bool_)):
            encoded[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            encoded[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            encoded[key] = _encode_nonfinite_float(float(value), field=f"run_metrics.{key}")
        elif isinstance(value, str):
            encoded[key] = value
        else:
            raise TypeError(
                f"run_metrics[{key!r}] 类型不支持：{type(value).__name__}"
            )
    return encoded, presence


def _decode_run_metrics(
    encoded: Any, presence: Any
) -> dict[str, object]:
    """解码 run_metrics，并核对存在标志与键集合一致。"""
    if not isinstance(encoded, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 run_metrics 字典")
    if not isinstance(presence, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 run_metrics_presence 字典")
    if set(presence.keys()) != set(RUN_METRIC_KEYS):
        raise EvidenceIntegrityError(
            "run_metrics_presence 键集合与规范不一致："
            f"{sorted(set(RUN_METRIC_KEYS) - set(presence))} / "
            f"{sorted(set(presence) - set(RUN_METRIC_KEYS))}"
        )
    presence_flags: dict[str, bool] = {}
    for key in RUN_METRIC_KEYS:
        presence_flags[key] = _decode_bool(
            presence[key], field=f"run_metrics_presence.{key}"
        )
    unexpected = sorted(set(encoded.keys()) - set(RUN_METRIC_KEYS))
    if unexpected:
        raise EvidenceIntegrityError(f"run_metrics 含未知键：{unexpected}")
    decoded: dict[str, object] = {}
    for key in RUN_METRIC_KEYS:
        if not presence_flags[key]:
            if key in encoded:
                raise EvidenceIntegrityError(
                    f"run_metrics_presence[{key!r}]=False 但 run_metrics 中存在该键"
                )
            continue
        if key not in encoded:
            raise EvidenceIntegrityError(
                f"run_metrics_presence[{key!r}]=True 但 run_metrics 缺少该键"
            )
        raw_value = encoded[key]
        if raw_value is None or isinstance(raw_value, (str, bool, int)):
            decoded[key] = raw_value
        elif isinstance(raw_value, Mapping):
            decoded[key] = _decode_optional_nonfinite_float(
                raw_value, field=f"run_metrics.{key}"
            )
        elif isinstance(raw_value, float):
            decoded[key] = float(raw_value)
        else:
            raise EvidenceIntegrityError(
                f"run_metrics[{key!r}] 类型不支持：{type(raw_value).__name__}"
            )
    return decoded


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


def write_evaluation_evidence(
    evidence: EvaluationEvidence,
    protocol: EvaluationProtocol,
    destination: Path,
    *,
    identity: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """把完整评价证据写成 ``evidence.json`` + ``evidence.npz``。

    本函数只写证据文件，不写 completion；返回 completion artifacts 的既有
    条目格式，供 worker 组装 completion。

    Args:
        evidence: E1 的不可变评价证据对象（真实类型，不做鸭子类型）。
        protocol: E1 的评价协议对象；其摘要必须等于 ``identity["protocol_hash"]``。
        destination: attempt 目录；文件名固定为 ``evidence.json`` /
            ``evidence.npz``。
        identity: 六个身份键的映射（campaign/task/attempt/code_identity_hash/
            protocol_hash/task_payload_hash）。

    Returns:
        ``{"evidence_json": {path, sha256, size}, "evidence_npz": {...}}``。

    Raises:
        TypeError: evidence/protocol/identity 类型不符合契约。
        ValueError: 身份不完整、协议摘要不符、数组维数不符或证据不完整。
    """
    if not isinstance(evidence, EvaluationEvidence):
        raise TypeError(
            f"evidence 必须是 EvaluationEvidence：{type(evidence).__name__}"
        )
    protocol = _require_protocol(protocol)
    destination = Path(destination)
    normalized_identity = _evidence_identity_for_write(destination, identity)
    _check_protocol_identity(protocol, normalized_identity)

    nq = _plain_int(evidence.nq, field="nq")
    nu = _plain_int(evidence.nu, field="nu")
    if nq < 1 or nu < 1:
        raise ValueError(f"nq/nu 必须为正整数：nq={nq!r}, nu={nu!r}")
    dt_value = _encode_optional_nonfinite_float(evidence.dt, field="dt")
    if dt_value is None:
        raise ValueError("dt 不允许为 None")
    history_includes_initial_state = _plain_bool(
        evidence.history_includes_initial_state,
        field="history_includes_initial_state",
    )
    wall_time_s = _encode_optional_nonfinite_float(
        evidence.wall_time_s, field="wall_time_s"
    )
    last_stop_reason = _plain_optional_str(
        evidence.last_stop_reason, field="last_stop_reason"
    )
    recovery_payload = _encode_recovery(evidence.recovery)
    contact_events = [_encode_contact_event(event) for event in evidence.contact_events]
    run_metrics, run_metrics_presence = _encode_run_metrics(evidence.run_metrics)

    raw_arrays = _array_values_of_evidence(evidence)
    arrays: dict[str, np.ndarray] = {}
    arrays_presence: dict[str, bool] = {}
    for name in READ_EVIDENCE_ARRAY_NAMES:
        value = raw_arrays[name]
        if value is None:
            if name in REQUIRED_ARRAY_NAMES:
                raise ValueError(f"证据数组 {name} 不允许为 None（可重评分必需）")
            arrays_presence[name] = False
            continue
        array = _to_storage_array(value, name=name)
        # E01：合法一维空历史先按字段角色规范化为明确二维存储，再严格校验；
        # 规范化只作用于写出的独立数组，不含借用自证据对象的原输入。
        array = _normalize_empty_history(array, name=name, nq=nq, nu=nu)
        _validate_array_shapes({name: array}, nq=nq, nu=nu, what="写入证据时")
        arrays[name] = array
        arrays_presence[name] = True

    destination.mkdir(parents=True, exist_ok=True)
    npz_path = destination / EVIDENCE_NPZ_NAME
    json_path = destination / EVIDENCE_JSON_NAME
    _atomic_write_npz(npz_path, arrays)

    payload = {
        "schema": EVIDENCE_SCHEMA,
        "kind": "evaluation",
        "identity": normalized_identity,
        "nq": nq,
        "nu": nu,
        "dt": dt_value,
        "history_includes_initial_state": history_includes_initial_state,
        "index_convention": dict(INDEX_CONVENTION),
        "recovery": recovery_payload,
        "last_stop_reason": last_stop_reason,
        "protocol": protocol.to_dict(),
        "protocol_hash": protocol.hash,
        "wall_time_s": wall_time_s,
        "contact_events": contact_events,
        "run_metrics": run_metrics,
        "run_metrics_presence": run_metrics_presence,
        "arrays_presence": arrays_presence,
    }
    atomic_write_text(json_path, canonical_json(payload) + "\n")
    return {
        EVIDENCE_JSON_ARTIFACT: _artifact_entry(json_path),
        EVIDENCE_NPZ_ARTIFACT: _artifact_entry(npz_path),
    }


def write_unreachable_evidence(
    evaluation: Mapping[str, Any],
    protocol: EvaluationProtocol,
    destination: Path,
    *,
    identity: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """写入球不可达的专门失败证据（只写 ``evidence.json``）。

    不可达结果使用 ``kind="unreachable"`` 专用格式，不伪造任何轨迹数组；
    写入函数会按 :func:`evaluate_unreachable` 重算固定失败字典并逐键比对，
    杜绝伪造“已观察失败”。

    Args:
        evaluation: ``evaluate_unreachable`` 返回的固定失败字典。
        protocol: 评价协议。
        destination: attempt 目录。
        identity: 六个身份键。

    Returns:
        ``{"evidence_json": {path, sha256, size}}``。

    Raises:
        ValueError: 结果不是合法不可达失败格式、身份/协议不符。
    """
    if not isinstance(evaluation, Mapping):
        raise TypeError(
            f"evaluation 必须是映射：{type(evaluation).__name__}"
        )
    protocol = _require_protocol(protocol)
    destination = Path(destination)
    normalized_identity = _evidence_identity_for_write(destination, identity)
    _check_protocol_identity(protocol, normalized_identity)

    evaluation_dict = dict(evaluation)
    reason = evaluation_dict.get("failure_reason")
    if not isinstance(reason, str) or not reason:
        raise ValueError(
            "不可达证据的 failure_reason 必须是非空字符串（不可达原因）"
        )
    expected = evaluate_unreachable(protocol, reason=reason)
    if evaluation_dict != expected:
        raise ValueError(
            "不可达证据与 evaluate_unreachable 固定失败字典不一致："
            "不得伪造不可达结果"
        )

    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / EVIDENCE_JSON_NAME
    payload = {
        "schema": EVIDENCE_SCHEMA,
        "kind": "unreachable",
        "identity": normalized_identity,
        "protocol": protocol.to_dict(),
        "protocol_hash": protocol.hash,
        "evaluation": evaluation_dict,
        "evaluation_sha256": sha256_payload(evaluation_dict),
    }
    atomic_write_text(json_path, canonical_json(payload) + "\n")
    return {EVIDENCE_JSON_ARTIFACT: _artifact_entry(json_path)}


# ---------------------------------------------------------------------------
# 证据读取
# ---------------------------------------------------------------------------


def _verify_artifact_entries(
    root: Path, artifacts: Mapping[str, Any]
) -> dict[str, Path]:
    """校验 artifacts 全部条目：路径在根内、文件存在、摘要/size 相符。"""
    if not isinstance(artifacts, Mapping):
        raise TypeError(f"artifacts 必须是映射：{type(artifacts).__name__}")
    verified: dict[str, Path] = {}
    for name, entry in artifacts.items():
        if not isinstance(name, str) or not name:
            raise EvidenceIntegrityError(f"artifact 名称非法：{name!r}")
        expected_sha256: str | None = None
        expected_size: int | None = None
        if isinstance(entry, str):
            relative = entry
        elif isinstance(entry, Mapping):
            relative = entry.get("path")
            if not isinstance(relative, str) or not relative:
                raise EvidenceIntegrityError(
                    f"artifact {name!r} 缺少合法 path：{dict(entry)!r}"
                )
            expected_sha256 = _decode_sha256(
                entry.get("sha256"), field=f"artifact.{name}.sha256"
            )
            raw_size = entry.get("size")
            if raw_size is not None:
                expected_size = _decode_int(
                    raw_size, field=f"artifact.{name}.size"
                )
                if expected_size < 0:
                    raise EvidenceIntegrityError(
                        f"artifact {name!r} size 非法：{expected_size!r}"
                    )
        else:
            raise EvidenceIntegrityError(
                f"artifact {name!r} 条目格式不支持：{type(entry).__name__}"
            )
        path = _resolve_within_root(root, relative, field=f"artifact {name!r}")
        if not path.is_file():
            raise EvidenceIntegrityError(
                f"artifact 文件缺失：{name!r} -> {relative!r}"
            )
        if expected_size is not None and path.stat().st_size != expected_size:
            raise EvidenceIntegrityError(
                f"artifact {name!r} 大小不符："
                f"{path.stat().st_size} != {expected_size}"
            )
        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            raise EvidenceIntegrityError(
                f"artifact {name!r} 摘要不符（文件被篡改或替换）：{relative!r}"
            )
        verified[name] = path
    return verified


def _require_digest_artifact(
    artifacts: Mapping[str, Any], name: str
) -> Mapping[str, Any]:
    """证据条目必须带摘要/size，不能只有路径字符串。"""
    entry = artifacts.get(name)
    if not isinstance(entry, Mapping):
        raise EvidenceIntegrityError(
            f"completion artifacts 缺少带摘要的 {name!r} 条目：{entry!r}"
        )
    if entry.get("sha256") is None or entry.get("size") is None:
        raise EvidenceIntegrityError(
            f"completion artifacts 的 {name!r} 条目缺少 sha256/size"
        )
    return entry


def _require_artifact_path(
    verified: Mapping[str, Path], name: str
) -> Path:
    """从已校验的 artifact 路径表取路径。"""
    path = verified.get(name)
    if path is None:
        raise EvidenceIntegrityError(f"completion artifacts 缺少 {name!r} 条目")
    return path


def _load_npz_arrays(
    path: Path, *, expected_names: Sequence[str]
) -> dict[str, np.ndarray]:
    """以 ``allow_pickle=False`` 读取 NPZ，并核对键集合完全一致。"""
    import zipfile

    expected = set(expected_names)
    try:
        with np.load(path, allow_pickle=False) as data:
            if not isinstance(data, np.lib.npyio.NpzFile):
                raise EvidenceIntegrityError("evidence.npz 不是 NPZ 文件")
            available = set(data.files)
            if available != expected:
                raise EvidenceIntegrityError(
                    "evidence.npz 数组键集合与 presence 标志不一致："
                    f"缺少 {sorted(expected - available)}，"
                    f"多出 {sorted(available - expected)}"
                )
            arrays = {name: np.array(data[name], copy=True) for name in expected_names}
    except EvidenceIntegrityError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise EvidenceIntegrityError(
            f"evidence.npz 无法以 allow_pickle=False 读取：{exc}"
        ) from exc
    return arrays


def _decode_presence_flags(
    payload: Mapping[str, Any], *, field: str, names: Sequence[str]
) -> dict[str, bool]:
    """解码 presence 标志映射，键集合必须完全一致。"""
    raw = payload.get(field)
    if not isinstance(raw, Mapping):
        raise EvidenceIntegrityError(f"evidence.json 缺少 {field} 字典")
    expected = set(names)
    if set(raw.keys()) != expected:
        raise EvidenceIntegrityError(
            f"{field} 键集合与规范不一致："
            f"缺少 {sorted(expected - set(raw))}，"
            f"多出 {sorted(set(raw) - expected)}"
        )
    return {
        name: _decode_bool(raw[name], field=f"{field}.{name}")
        for name in names
    }


def _read_evidence_document(
    source: Path,
    *,
    identity: Mapping[str, str],
    artifacts: Mapping[str, Any],
) -> tuple[dict[str, Any], EvaluationProtocol, Path, dict[str, Path]]:
    """读取并校验证据 JSON 骨架，返回 (payload, protocol, root, 已校验路径)。"""
    root = Path(source)
    if not root.is_dir():
        raise EvidenceIntegrityError(f"证据 source 必须是 attempt 目录：{root}")
    root = root.resolve()
    expected_identity = _validate_identity_mapping(identity)
    if root.name != expected_identity["attempt"]:
        raise EvidenceIdentityError(
            "attempt 目录名与身份 attempt 不一致："
            f"{root.name!r} != {expected_identity['attempt']!r}"
        )
    verified = _verify_artifact_entries(root, artifacts)
    json_path = _require_artifact_path(verified, EVIDENCE_JSON_ARTIFACT)
    payload = _read_json_file(json_path, what="evidence.json")
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError("evidence.json 顶层必须是字典")
    if payload.get("schema") != EVIDENCE_SCHEMA:
        raise EvidenceIntegrityError(
            f"evidence schema 不支持：{payload.get('schema')!r}"
        )
    kind = payload.get("kind")
    if kind not in EVIDENCE_KINDS:
        raise EvidenceIntegrityError(f"evidence kind 不支持：{kind!r}")
    stored_identity = payload.get("identity")
    if not isinstance(stored_identity, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 identity 字典")
    for key in IDENTITY_KEYS:
        if stored_identity.get(key) != expected_identity[key]:
            raise EvidenceIdentityError(
                f"证据身份 {key!r} 与任务身份不一致："
                f"{stored_identity.get(key)!r} != {expected_identity[key]!r}"
            )
    protocol = _protocol_from_payload(
        payload, identity=expected_identity, what="evidence.json"
    )
    return payload, protocol, root, verified


def _build_evaluation_evidence(
    payload: Mapping[str, Any], verified: Mapping[str, Path]
) -> EvaluationEvidence:
    """由已校验 JSON/NPZ 重建 EvaluationEvidence（保持原始数值与缺失状态）。"""
    if payload.get("kind") != "evaluation":
        raise EvidenceIntegrityError(
            f"read_evaluation_evidence 只接受 kind='evaluation'："
            f"{payload.get('kind')!r}"
        )
    nq = _decode_positive_int(payload.get("nq"), field="nq")
    nu = _decode_positive_int(payload.get("nu"), field="nu")
    dt = _decode_optional_nonfinite_float(payload.get("dt"), field="dt")
    if dt is None:
        raise EvidenceIntegrityError("evidence.json 的 dt 不允许为 null")
    history_includes_initial_state = _decode_bool(
        payload.get("history_includes_initial_state"),
        field="history_includes_initial_state",
    )
    raw_index_convention = payload.get("index_convention")
    if not isinstance(raw_index_convention, Mapping) or dict(
        raw_index_convention
    ) != dict(INDEX_CONVENTION):
        raise EvidenceIntegrityError(
            "evidence.json 的 index_convention 与评分契约不一致"
        )
    presence = _decode_presence_flags(
        payload, field="arrays_presence", names=READ_EVIDENCE_ARRAY_NAMES
    )
    present_names = [
        name for name in READ_EVIDENCE_ARRAY_NAMES if presence[name]
    ]
    for name in REQUIRED_ARRAY_NAMES:
        if not presence[name]:
            raise EvidenceIncompleteError(
                f"证据不完整：缺少可重评分必需的数组 {name!r}"
            )
    npz_path = _require_artifact_path(verified, EVIDENCE_NPZ_ARTIFACT)
    arrays = _load_npz_arrays(npz_path, expected_names=present_names)
    for name, array in arrays.items():
        if array.dtype.kind in "OUSV":
            raise EvidenceIntegrityError(
                f"evidence.npz 数组 {name!r} dtype 不支持：{array.dtype}"
            )
    _validate_array_shapes(arrays, nq=nq, nu=nu, what="读取证据时")

    contact_events_raw = payload.get("contact_events")
    if not isinstance(contact_events_raw, list):
        raise EvidenceIntegrityError("evidence.json 缺少 contact_events 列表")
    contact_events = tuple(
        _decode_contact_event(item) for item in contact_events_raw
    )
    run_metrics = _decode_run_metrics(
        payload.get("run_metrics"), payload.get("run_metrics_presence")
    )
    last_stop_reason = _decode_optional_str(
        payload.get("last_stop_reason"), field="last_stop_reason"
    )
    wall_time_s = _decode_optional_nonfinite_float(
        payload.get("wall_time_s"), field="wall_time_s"
    )
    recovery = _decode_recovery(payload.get("recovery"))
    return EvaluationEvidence(
        nq=nq,
        nu=nu,
        dt=dt,
        history_includes_initial_state=history_includes_initial_state,
        x_history=arrays["X"],
        u_history=arrays["U"],
        ball_pos_history=arrays.get("ball_pos"),
        ball_vel_history=arrays.get("ball_vel"),
        tcp_speed_history=arrays.get("TCP"),
        tau_history=arrays.get("tau"),
        contact_events=contact_events,
        q_lower=arrays["q_lower"],
        q_upper=arrays["q_upper"],
        qdot_max=arrays["qdot_max"],
        run_metrics=run_metrics,
        last_stop_reason=last_stop_reason,
        recovery=recovery,
        wall_time_s=wall_time_s,
    )


def _build_unreachable_evaluation(
    payload: Mapping[str, Any],
    protocol: EvaluationProtocol,
    verified: Mapping[str, Path],
) -> dict[str, Any]:
    """由已校验 JSON 重建并核对不可达固定失败字典。"""
    if payload.get("kind") != "unreachable":
        raise EvidenceIntegrityError(
            f"read_unreachable_evidence 只接受 kind='unreachable'："
            f"{payload.get('kind')!r}"
        )
    evaluation = payload.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise EvidenceIntegrityError("unreachable 证据缺少 evaluation 字典")
    evaluation_dict = dict(evaluation)
    stored_sha = payload.get("evaluation_sha256")
    if not isinstance(stored_sha, str) or stored_sha != sha256_payload(evaluation_dict):
        raise EvidenceIntegrityError(
            "unreachable 证据的 evaluation_sha256 与内容不符"
        )
    if evaluation_dict.get("schema") != EVALUATION_SCHEMA:
        raise EvidenceIntegrityError(
            f"不可达评价 schema 不支持：{evaluation_dict.get('schema')!r}"
        )
    if evaluation_dict.get("status") != "failed":
        raise EvidenceIntegrityError("不可达评价 status 必须为 'failed'")
    if evaluation_dict.get("safe_complete_success") is not False:
        raise EvidenceIntegrityError(
            "不可达评价的 safe_complete_success 必须为 False"
        )
    if evaluation_dict.get("contact_success") is not False:
        raise EvidenceIntegrityError("不可达评价的 contact_success 必须为 False")
    if evaluation_dict.get("protocol_hash") != protocol.hash:
        raise EvidenceIdentityError(
            "不可达评价的 protocol_hash 与协议不一致"
        )
    reason = evaluation_dict.get("failure_reason")
    if not isinstance(reason, str) or not reason:
        raise EvidenceIntegrityError("不可达评价缺少 failure_reason")
    expected = evaluate_unreachable(protocol, reason=reason)
    if evaluation_dict != expected:
        raise EvidenceIntegrityError(
            "不可达评价与 evaluate_unreachable 固定失败字典不一致"
        )
    return evaluation_dict


def read_evaluation_evidence(
    source: Path,
    *,
    identity: Mapping[str, str],
    artifacts: Mapping[str, Any],
) -> tuple[EvaluationEvidence, EvaluationProtocol]:
    """从 attempt 目录读回完整评价证据并校验摘要/身份/维数。

    Args:
        source: attempt 目录（必须是 ``attempt-`` 目录且与 identity 一致）。
        identity: 六个身份键；必须与证据内记录逐项相等。
        artifacts: completion artifacts 映射；所有条目都会被校验路径与摘要。

    Returns:
        ``(EvaluationEvidence, EvaluationProtocol)``；读回的数组为 ndarray，
        dtype/数值（含 NaN/Inf）与写入时一致。

    Raises:
        EvidenceIntegrityError: 文件缺失、摘要不符、schema/内容损坏、NPZ 需
            pickle 或路径越界。
        EvidenceIncompleteError: 必要数组缺失（证据不完整）。
        EvidenceIdentityError: 身份/协议摘要冲突。
    """
    payload, protocol, _root, verified = _read_evidence_document(
        Path(source), identity=identity, artifacts=artifacts
    )
    _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    if payload.get("kind") == "evaluation":
        _require_digest_artifact(artifacts, EVIDENCE_NPZ_ARTIFACT)
    evidence = _build_evaluation_evidence(payload, verified)
    return evidence, protocol


def read_unreachable_evidence(
    source: Path,
    *,
    identity: Mapping[str, str],
    artifacts: Mapping[str, Any],
) -> tuple[dict[str, Any], EvaluationProtocol]:
    """读回球不可达专门失败证据（``kind="unreachable"``）。"""
    payload, protocol, _root, verified = _read_evidence_document(
        Path(source), identity=identity, artifacts=artifacts
    )
    _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    evaluation = _build_unreachable_evaluation(payload, protocol, verified)
    return evaluation, protocol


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
        task: v2 可执行任务。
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
        "validated_utc": _utc_now_text(),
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


def _load_completion(
    completion_path: Path, task: TaskSpec, attempt_id: str
) -> AttemptResult:
    """解析 completion.json 并核对任务身份（不据此单独决定有效终态）。"""
    try:
        completion = AttemptResult.load(completion_path)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise EvidenceIntegrityError(
            f"completion.json 无法解析：{exc}"
        ) from exc
    if completion.schema_version != ATTEMPT_SCHEMA_VERSION:
        raise EvidenceIntegrityError(
            f"completion schema 不支持：{completion.schema_version!r}"
        )
    if completion.task_id != task.task_id:
        raise EvidenceIdentityError(
            f"completion.task_id 与任务不一致：{completion.task_id!r}"
        )
    if completion.attempt_id != attempt_id:
        raise EvidenceIdentityError(
            f"completion.attempt_id 与目录不一致：{completion.attempt_id!r}"
        )
    metadata = completion.execution_metadata
    if isinstance(metadata, Mapping):
        expected_metadata = {
            "mode": task.mode,
            "candidate_id": task.candidate_id,
            "case_id": task.case_id,
            "physics_condition_id": task.physics_condition_id,
        }
        for field, value in expected_metadata.items():
            if field in metadata and metadata[field] != value:
                raise EvidenceIdentityError(
                    f"completion.execution_metadata.{field} 与任务不一致："
                    f"{metadata[field]!r} != {value!r}"
                )
    return completion


def _require_mapping_artifacts(completion: AttemptResult) -> Mapping[str, Any]:
    """completion.artifacts 必须是映射。"""
    artifacts = completion.artifacts
    if not isinstance(artifacts, Mapping):
        raise EvidenceIntegrityError("completion.artifacts 必须是映射")
    return artifacts


def _read_completion_evaluation_artifact(
    completion: AttemptResult, attempt_dir: Path
) -> dict[str, Any] | None:
    """读取并校验 completion 中记录的 evaluation.json（若有）。"""
    artifacts = _require_mapping_artifacts(completion)
    entry = artifacts.get("evaluation")
    if entry is None:
        return None
    if isinstance(entry, str):
        relative = entry
        expected_sha256 = None
        expected_size = None
    elif isinstance(entry, Mapping):
        relative = entry.get("path")
        if not isinstance(relative, str) or not relative:
            raise EvidenceIntegrityError("evaluation artifact 缺少合法 path")
        expected_sha256 = _decode_sha256(
            entry.get("sha256"), field="artifact.evaluation.sha256"
        )
        raw_size = entry.get("size")
        expected_size = (
            _decode_int(raw_size, field="artifact.evaluation.size")
            if raw_size is not None
            else None
        )
    else:
        raise EvidenceIntegrityError(
            "evaluation artifact 条目格式不支持："
            f"{type(entry).__name__}"
        )
    path = _resolve_within_root(
        attempt_dir.resolve(), relative, field="artifact 'evaluation'"
    )
    if not path.is_file():
        raise EvidenceIntegrityError("completion 记录的 evaluation.json 缺失")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise EvidenceIntegrityError("evaluation.json 大小与 completion 记录不符")
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise EvidenceIntegrityError("evaluation.json 摘要与 completion 记录不符")
    payload = _read_json_file(path, what="evaluation.json")
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError("evaluation.json 顶层必须是字典")
    return dict(payload)


def _check_completion_metrics(
    completion: AttemptResult, rescored: Mapping[str, Any]
) -> None:
    """completion.metrics 与重评分结果必须一致，冲突即损坏。"""
    metrics = completion.metrics
    if not isinstance(metrics, Mapping):
        raise EvidenceIntegrityError("completion.metrics 必须是映射")
    for key in ("status", "safe_complete_success", "failure_reason"):
        if key in metrics and metrics[key] != rescored[key]:
            raise EvidenceIntegrityError(
                f"completion.metrics[{key!r}] 与重评分结果冲突："
                f"{metrics[key]!r} != {rescored[key]!r}"
            )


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


def verify_attempt_evidence(
    task: TaskSpec, completion_path: Path
) -> dict[str, Any]:
    """校验一次 attempt 的完整证据链，返回 S3 唯一消费的规范行。

    判定顺序（合同 B / plan L68）：

    1. 运行判定记录缺失 → ``unknown``（不晋级），``success=False``；
    2. 记录明确 ``invalid``（输入/产物身份损坏）→ 返回 ``invalid`` 行阻断；
    3. 主动中断 → ``interrupted`` 非终态行；
    4. ``validated`` 但缺少输入验证记录 → 降级 ``unknown``；
    5. ``validated`` + ``ok``/``failed``：必须有完整证据且重评分与
       completion 记录的 ``evaluation.json`` 全字典相等，否则抛错；
    6. ``validated`` + ``timeout``/``error``：有完整证据保留诊断值但主成功
       仍为 ``False``；无完整证据则诊断 ``unknown``；证据损坏仍抛错；
    7. 不可达专门格式单独校验，成功必为 ``False``。

    Args:
        task: v2 可执行任务。
        completion_path: 真实 ``completion.json`` 路径（``attempt_dir`` 为其父目录）。

    Returns:
        规范行 dict（JSON 可序列化），键集合见模块文档与 S2 报告。

    Raises:
        ValueError: v1 任务不可执行、身份冲突。
        EvidenceIntegrityError: 记录/证据/摘要损坏或内容冲突（阻断 phase）。
    """
    task = _require_executable_task(task)
    completion_path = Path(completion_path)
    attempt_dir = completion_path.parent
    attempt_id = _attempt_id_from_dir(attempt_dir)
    protocol = _protocol_from_task(task)
    identity = _task_identity(task, attempt_id)
    row = _base_row(task, attempt_id)
    _set_row_artifact_digests(row, attempt_dir)

    input_validation = read_input_validation(attempt_dir)
    resolution = read_attempt_resolution(attempt_dir)

    if resolution is not None:
        _check_resolution_identity(resolution, task, attempt_id)
        validation_status = str(resolution["validation_status"])
        effective_status = str(resolution["effective_status"])
        error_kind = resolution.get("error_kind")
        reason = resolution.get("reason")
        row["resolution_reason"] = reason
        if input_validation is not None:
            # resolution 已明确隔离为输入完整性无效时，validated=False 是
            # 期望事实而非身份冲突；其余情况仍要求 validated=True。
            _check_input_validation_identity(
                input_validation,
                task,
                attempt_id,
                require_validated=not (
                    validation_status == "invalid"
                    and error_kind == "input_integrity_error"
                ),
            )
        if validation_status == "invalid" or error_kind in (
            "input_integrity_error",
            "artifact_integrity_error",
        ):
            if error_kind is None:
                raise EvidenceIdentityError(
                    "resolution 标记 invalid 但未给出输入/产物损坏原因"
                )
            return _finalize_row(
                row,
                effective_status=effective_status,
                validation_status="invalid",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or str(error_kind),
                error_kind=str(error_kind) if error_kind is not None else None,
            )
        if effective_status == "interrupted" or error_kind == "interrupted":
            # R1-06：中断分支必须先核对运行判定绑定的记录摘要，再保持非终态。
            # 允许缺少完整轨迹，但任何已声明的 artifact 损坏都不得被忽略。
            _check_resolution_binding(
                resolution,
                completion_exists=completion_path.is_file(),
                completion_sha256=row["completion_sha256"],
                input_validation_exists=(
                    attempt_dir / INPUT_VALIDATION_NAME
                ).is_file(),
                input_validation_sha256=row["input_validation_sha256"],
            )
            if completion_path.is_file():
                completion = _load_completion(
                    completion_path, task, attempt_id
                )
                _set_completion_row_fields(row, completion)
                declared_artifacts = _require_mapping_artifacts(completion)
                if declared_artifacts:
                    _verify_artifact_entries(attempt_dir, declared_artifacts)
            return _finalize_row(
                row,
                effective_status="interrupted",
                validation_status=(
                    validation_status
                    if validation_status in VALIDATION_STATUSES
                    else "unknown"
                ),
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "interrupted",
                error_kind="interrupted",
            )
        _check_resolution_binding(
            resolution,
            completion_exists=completion_path.is_file(),
            completion_sha256=row["completion_sha256"],
            input_validation_exists=(
                attempt_dir / INPUT_VALIDATION_NAME
            ).is_file(),
            input_validation_sha256=row["input_validation_sha256"],
        )
        row["error_kind"] = (
            str(error_kind) if error_kind is not None else None
        )
        if validation_status == "unknown":
            # R2-01：非终态/unknown 也要核验已声明产物；坏产物不得被
            # unknown 降级掩盖（损坏优先于「无法完全验证」）。
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "validation_unknown",
                error_kind=row["error_kind"],
            )
        if input_validation is None:
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason="input_validation_missing",
                error_kind=row["error_kind"],
            )
        if validation_status != "validated":
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "validation_status_unknown",
                error_kind=row["error_kind"],
            )
        if effective_status in ("ok", "failed"):
            if not completion_path.is_file():
                raise EvidenceIntegrityError(
                    "resolution 认为有效正常终态但 completion.json 缺失"
                )
            completion = _load_completion(completion_path, task, attempt_id)
            _set_completion_row_fields(row, completion)
            return _verify_normal_evaluation(
                row,
                task=task,
                attempt_dir=attempt_dir,
                completion=completion,
                completion_path=completion_path,
                protocol=protocol,
                identity=identity,
                effective_status=effective_status,
            )
        if effective_status in ("timeout", "error"):
            if not completion_path.is_file():
                return _finalize_row(
                    row,
                    effective_status=effective_status,
                    validation_status="validated",
                    diagnostic_status="unknown",
                    safe_complete_success=False,
                    success=False,
                    failure_reason=reason or effective_status,
                    error_kind=row["error_kind"] or effective_status,
                )
            completion = _load_completion(completion_path, task, attempt_id)
            _set_completion_row_fields(row, completion)
            return _verify_degraded_diagnostics(
                row,
                task=task,
                attempt_dir=attempt_dir,
                completion=completion,
                protocol=protocol,
                identity=identity,
                effective_status=effective_status,
                resolution_reason=reason,
            )
        if effective_status == "unknown":
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "effective_status_unknown",
                error_kind=row["error_kind"],
            )
        raise ValueError(
            f"resolution.effective_status 与 validated 状态组合非法："
            f"{effective_status!r}"
        )

    # 运行判定缺失：即使 completion 看起来正常，也不得晋级；但已存在的
    # completion 及其声明 artifact 仍必须完整可核验（损坏优先于 unknown，
    # 否则坏产物会被 resolution 缺失降级掩盖）。
    if input_validation is not None:
        _check_input_validation_identity(
            input_validation, task, attempt_id, require_validated=False
        )
    if completion_path.is_file():
        completion = _load_completion(completion_path, task, attempt_id)
        declared_artifacts = _require_mapping_artifacts(completion)
        if declared_artifacts:
            _verify_artifact_entries(attempt_dir, declared_artifacts)
    _set_row_artifact_digests(row, attempt_dir)
    return _finalize_row(
        row,
        effective_status="unknown",
        validation_status="unknown",
        diagnostic_status="unknown",
        safe_complete_success=False,
        success=False,
        failure_reason="resolution_missing",
        error_kind=None,
    )


def _verify_declared_completion_artifacts(
    *,
    attempt_dir: Path,
    completion_path: Path,
    task: TaskSpec,
    attempt_id: str,
    row: dict[str, Any],
) -> None:
    """核验现存 completion 已声明的产物（R2-01 非终态/unknown 分支）。

    中断/unknown 允许缺少完整轨迹，但运行判定既然绑定了 completion，它声明的
    每个 artifact 都必须完整可核验；缺失、大小或摘要不符时抛
    ``EvidenceIntegrityError``，不得降级为 unknown。completion 不存在是合法
    事实，由调用方按 unknown/interrupted 处理。

    Args:
        attempt_dir: attempt 目录。
        completion_path: ``completion.json`` 路径。
        task: v2 可执行任务。
        attempt_id: attempt 目录名。
        row: 规范行（用于回填 completion 状态/时间字段）。

    Raises:
        EvidenceIntegrityError: completion 身份/schema 冲突，或声明产物损坏。
    """
    if not completion_path.is_file():
        return
    completion = _load_completion(completion_path, task, attempt_id)
    _set_completion_row_fields(row, completion)
    declared_artifacts = _require_mapping_artifacts(completion)
    if declared_artifacts:
        _verify_artifact_entries(attempt_dir, declared_artifacts)


def _check_resolution_binding(
    resolution: Mapping[str, Any],
    *,
    completion_exists: bool,
    completion_sha256: str | None,
    input_validation_exists: bool,
    input_validation_sha256: str | None,
) -> None:
    """运行判定的摘要绑定必须与实际文件一致（不绑定也算冲突）。"""
    recorded_completion = resolution.get("completion_sha256")
    if recorded_completion is not None:
        if not completion_exists or completion_sha256 is None:
            raise EvidenceIntegrityError(
                "resolution 绑定了 completion 摘要但 completion.json 缺失"
            )
        if completion_sha256 != recorded_completion:
            raise EvidenceIntegrityError(
                "completion.json 摘要与运行判定绑定值不符（文件被替换）"
            )
    elif completion_exists:
        raise EvidenceIntegrityError(
            "completion.json 存在但运行判定未绑定其摘要（无法证明一致性）"
        )
    recorded_input = resolution.get("input_validation_sha256")
    if recorded_input is not None:
        if not input_validation_exists or input_validation_sha256 is None:
            raise EvidenceIntegrityError(
                "resolution 绑定了 input_validation 摘要但记录文件缺失"
            )
        if input_validation_sha256 != recorded_input:
            raise EvidenceIntegrityError(
                "input_validation.json 摘要与运行判定绑定值不符（文件被替换）"
            )
    elif input_validation_exists:
        raise EvidenceIntegrityError(
            "input_validation.json 存在但运行判定未绑定其摘要（无法证明一致性）"
        )


def _verify_normal_evaluation(
    row: dict[str, Any],
    *,
    task: TaskSpec,
    attempt_dir: Path,
    completion: AttemptResult,
    completion_path: Path,
    protocol: EvaluationProtocol,
    identity: Mapping[str, str],
    effective_status: str,
) -> dict[str, Any]:
    """校验 validated ok/failed：完整证据 + 重评分与记录逐字典相等。"""
    artifacts = _require_mapping_artifacts(completion)
    if EVIDENCE_JSON_ARTIFACT not in artifacts:
        raise EvidenceIntegrityError(
            "ok/failed 终态缺少 evidence_json artifact，不能用 CSV/completion 替代证据"
        )
    payload, protocol_read, _root, verified = _read_evidence_document(
        attempt_dir, identity=identity, artifacts=artifacts
    )
    _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    kind = payload.get("kind")
    if kind == "unreachable":
        _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
        unreachable = _build_unreachable_evaluation(
            payload, protocol_read, verified
        )
        recorded = _read_completion_evaluation_artifact(completion, attempt_dir)
        if recorded is not None and recorded != unreachable:
            raise EvidenceIntegrityError(
                "不可达证据与 completion 记录的 evaluation.json 不一致"
            )
        if completion.status != effective_status:
            raise EvidenceIntegrityError(
                "completion.status 与运行判定 effective_status 不一致："
                f"{completion.status!r} != {effective_status!r}"
            )
        _fill_evaluation_fields(row, unreachable)
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="known",
            safe_complete_success=False,
            success=False,
            failure_reason=str(unreachable.get("failure_reason")),
            kind="unreachable",
        )
    if kind != "evaluation":
        raise EvidenceIntegrityError(f"ok/failed 终态证据 kind 非法：{kind!r}")
    _require_digest_artifact(artifacts, EVIDENCE_NPZ_ARTIFACT)
    evidence = _build_evaluation_evidence(payload, verified)
    if not _evidence_is_complete(evidence):
        raise EvidenceIncompleteError(
            "ok/failed 终态证据不完整，不能支持重新评分"
        )
    rescored = evaluate_evidence(evidence, protocol_read)
    recorded = _read_completion_evaluation_artifact(completion, attempt_dir)
    if recorded is None:
        raise EvidenceIntegrityError(
            "ok/failed 终态缺少 completion 记录的 evaluation.json，"
            "无法证明重评分一致"
        )
    if recorded != rescored:
        raise EvidenceIntegrityError(
            "证据重评分结果与 completion 记录的 evaluation.json 不逐键一致"
        )
    if completion.status != effective_status:
        raise EvidenceIntegrityError(
            "completion.status 与运行判定 effective_status 不一致："
            f"{completion.status!r} != {effective_status!r}"
        )
    if rescored.get("status") != completion.status:
        raise EvidenceIntegrityError(
            "重评分 status 与 completion.status 不一致："
            f"{rescored.get('status')!r} != {completion.status!r}"
        )
    _check_completion_metrics(completion, rescored)
    if completion_path.is_file() is not True:  # 防御性：调用方已检查
        raise EvidenceIntegrityError("completion.json 缺失")
    _fill_evaluation_fields(row, rescored)
    safe_complete_success = bool(rescored.get("safe_complete_success"))
    success = bool(
        effective_status in ("ok", "failed") and safe_complete_success
    )
    return _finalize_row(
        row,
        effective_status=effective_status,
        validation_status="validated",
        diagnostic_status="known",
        safe_complete_success=safe_complete_success,
        success=success,
        failure_reason=_decode_optional_str(
            rescored.get("failure_reason"), field="evaluation.failure_reason"
        ),
    )


def _verify_degraded_diagnostics(
    row: dict[str, Any],
    *,
    task: TaskSpec,
    attempt_dir: Path,
    completion: AttemptResult,
    protocol: EvaluationProtocol,
    identity: Mapping[str, str],
    effective_status: str,
    resolution_reason: str | None,
) -> dict[str, Any]:
    """validated timeout/error：有完整证据则保留诊断，但主成功永远为 False。"""
    artifacts = _require_mapping_artifacts(completion)
    # R1-06：任何已声明的 artifact 摘要不符都必须阻断，不能静默降级 unknown。
    if artifacts:
        _verify_artifact_entries(attempt_dir, artifacts)
    if EVIDENCE_JSON_ARTIFACT not in artifacts:
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason
            or completion.failure_reason
            or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    try:
        payload, protocol_read, _root, verified = _read_evidence_document(
            attempt_dir, identity=identity, artifacts=artifacts
        )
        _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    except EvidenceIncompleteError:
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    kind = payload.get("kind")
    if kind == "unreachable":
        unreachable = _build_unreachable_evaluation(
            payload, protocol_read, verified
        )
        recorded = _read_completion_evaluation_artifact(completion, attempt_dir)
        if recorded is not None and recorded != unreachable:
            raise EvidenceIntegrityError(
                "不可达证据与 completion 记录的 evaluation.json 不一致"
            )
        _fill_evaluation_fields(row, unreachable)
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="known",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason
            or str(unreachable.get("failure_reason")),
            error_kind=row["error_kind"] or effective_status,
            kind="unreachable",
        )
    if kind != "evaluation":
        raise EvidenceIntegrityError(f"证据 kind 非法：{kind!r}")
    _require_digest_artifact(artifacts, EVIDENCE_NPZ_ARTIFACT)
    try:
        evidence = _build_evaluation_evidence(payload, verified)
    except EvidenceIncompleteError:
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    if not _evidence_is_complete(evidence):
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    rescored = evaluate_evidence(evidence, protocol_read)
    recorded = _read_completion_evaluation_artifact(completion, attempt_dir)
    if recorded is not None and recorded != rescored:
        raise EvidenceIntegrityError(
            "timeout/error 场景证据重评分与 completion 记录的 evaluation.json 不一致"
        )
    _fill_evaluation_fields(row, rescored)
    safe_complete_success = bool(rescored.get("safe_complete_success"))
    return _finalize_row(
        row,
        effective_status=effective_status,
        validation_status="validated",
        diagnostic_status="known",
        safe_complete_success=safe_complete_success,
        success=False,
        failure_reason=resolution_reason
        or _decode_optional_str(
            rescored.get("failure_reason"), field="evaluation.failure_reason"
        )
        or effective_status,
        error_kind=row["error_kind"] or effective_status,
    )


def _evidence_is_complete(evidence: EvaluationEvidence) -> bool:
    """判断证据是否包含可重评分所需的全部历史与限位数组。"""
    values = _array_values_of_evidence(evidence)
    return all(values[name] is not None for name in _COMPLETE_ARRAY_NAMES)


# ---------------------------------------------------------------------------
# 阶段规范行收集（S3 extractor / phase 决策复用）
# ---------------------------------------------------------------------------


def _task_attempt_dirs(task: TaskSpec, campaign_root: Path) -> list[Path]:
    """枚举一个 task 磁盘上真实存在的 attempt 目录（按 attempt 数字升序）。"""
    campaign_root = Path(campaign_root)
    try:
        parent = task.attempt_dir(campaign_root, 1).parent
    except (KeyError, ValueError) as exc:
        raise EvidenceIntegrityError(
            f"无法由 output_template 计算 attempt 目录：task={task.task_id!r}：{exc}"
        ) from exc
    if not parent.is_dir():
        return []
    prefix = "attempt-"
    found: list[tuple[int, Path]] = []
    for entry in parent.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix):]
        if not suffix.isdigit():
            continue
        found.append((int(suffix), entry))
    found.sort(key=lambda item: item[0])
    return [entry for _number, entry in found]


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


def collect_phase_canonical_rows(
    tasks_path: Path,
    tasks: Sequence[TaskSpec],
    *,
    campaign_root: Path,
) -> list[dict[str, Any]]:
    """收集一个阶段全部已存在 attempt 的规范行（S3 extractor 复用入口）。

    逐 planned task、attempt_id 升序，对磁盘上存在 ``completion.json`` 或
    ``attempt_resolution.json`` 的 attempt 调 :func:`verify_attempt_evidence`；
    verify 抛出的证据异常（``EvidenceError`` 及其子类、``AttemptResolutionError``、
    ``OSError``）**不会**向外传播，而是生成 ``status=invalid`` 的隔离规范行，
    防止坏证据被其它有效终态遮蔽（R1-06）。

    返回行可以是 ``invalid``/``interrupted``/``unknown`` 等非终态；没有
    completion/resolution 记录的空 attempt 不返回行（缺失行由 extractor
    自行合成）。行内含 gates ``_selected_digest`` 使用的全部稳定键。

    Args:
        tasks_path: 本阶段任务 JSONL 路径（用于审计与存在性校验）。
        tasks: 本阶段计划任务序列；顺序即返回行的 task 顺序。
        campaign_root: campaign 根目录（attempt 目录的祖先）。

    Returns:
        list[dict]: 规范行列表（JSON 可序列化）。

    Raises:
        FileNotFoundError: 任务清单文件不存在（调用方 bug，不是证据损坏）。
    """
    tasks_path = Path(tasks_path)
    campaign_root = Path(campaign_root)
    if not tasks_path.is_file():
        raise FileNotFoundError(f"任务清单不存在：{tasks_path}")
    rows: list[dict[str, Any]] = []
    for task in tasks:
        for attempt_dir in _task_attempt_dirs(task, campaign_root):
            completion_path = attempt_dir / "completion.json"
            if not completion_path.is_file() and not (
                attempt_dir / ATTEMPT_RESOLUTION_NAME
            ).is_file():
                continue
            try:
                row = verify_attempt_evidence(task, completion_path)
            except (EvidenceError, AttemptResolutionError, OSError) as exc:
                row = _canonical_invalid_row(task, attempt_dir, exc)
            rows.append(row)
    return rows
