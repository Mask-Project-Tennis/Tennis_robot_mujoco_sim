"""调参证据链的模块级常量：schema 版本、文件名、artifact 名与键集合契约。

本模块只定义不可变常量，不 import 任何本项目内部模块，import 期无副作用。
"""

from __future__ import annotations

import math
from collections.abc import Mapping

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
