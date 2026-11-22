"""调参原始证据编解码与尝试终态校验的深模块包（C2 结构拆分）。

旧路径 ``scripts.exp.r1d_tuning_evidence`` 保留为同对象 facade；本包按职责
拆分为 constants/errors/codec/identity/arrays/store/attempt_records/rows/
verify/phase 十个模块，``__init__`` 只做显式转发，不包含任何逻辑。
"""

# 33 个公开名全部列于 __all__，ruff 视作显式 re-export。
from __future__ import annotations

from scripts.exp.tuning_evidence.attempt_records import (
    read_attempt_resolution,
    read_input_validation,
    write_attempt_resolution,
    write_input_validation,
)
from scripts.exp.tuning_evidence.constants import (
    ATTEMPT_RESOLUTION_NAME,
    ATTEMPT_RESOLUTION_SCHEMA,
    EFFECTIVE_STATUSES,
    ERROR_KINDS,
    EVIDENCE_JSON_ARTIFACT,
    EVIDENCE_JSON_NAME,
    EVIDENCE_KINDS,
    EVIDENCE_NPZ_ARTIFACT,
    EVIDENCE_NPZ_NAME,
    EVIDENCE_ROW_SCHEMA,
    EVIDENCE_SCHEMA,
    IDENTITY_KEYS,
    INPUT_VALIDATION_NAME,
    INPUT_VALIDATION_SCHEMA,
    READ_EVIDENCE_ARRAY_NAMES,
    REQUIRED_ARRAY_NAMES,
    RUN_METRIC_KEYS,
    VALIDATION_STATUSES,
)
from scripts.exp.tuning_evidence.errors import (
    AttemptResolutionError,
    EvidenceError,
    EvidenceIdentityError,
    EvidenceIncompleteError,
    EvidenceIntegrityError,
)
from scripts.exp.tuning_evidence.phase import (
    collect_phase_canonical_rows,
)
from scripts.exp.tuning_evidence.store import (
    read_evaluation_evidence,
    write_evaluation_evidence,
)
from scripts.exp.tuning_evidence.verify import (
    read_unreachable_evidence,
    verify_attempt_evidence,
    write_unreachable_evidence,
)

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
