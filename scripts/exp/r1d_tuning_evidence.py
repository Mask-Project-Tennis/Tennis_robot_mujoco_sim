"""调参原始证据编解码与尝试终态校验（兼容 facade）。

E2d S2 的实现已迁入深模块包 :mod:`scripts.exp.tuning_evidence`；本模块只做
同对象再导出，保留旧 import 路径与运行期 patch seam（``np``/
``_record_digest``/``_utc_now_text``/``collect_phase_canonical_rows``）。
其中 ``_utc_now_text`` 的赋值会经模块类垫片同步到实现包
:mod:`scripts.exp.tuning_evidence.seams`，保持历史捕获脚本/测试的
monkeypatch 语义，同时不产生实现包对旧 facade 的反向依赖。
禁止在此新增实现；新代码请直接 import 新包。
"""

# ruff: noqa: F401
# 兼容 facade 只做再导出，不是未使用 import。
from __future__ import annotations

import sys
from types import ModuleType

import numpy as np

from scripts.exp.tuning_evidence import (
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
    AttemptResolutionError,
    EvidenceError,
    EvidenceIdentityError,
    EvidenceIncompleteError,
    EvidenceIntegrityError,
    collect_phase_canonical_rows,
    read_attempt_resolution,
    read_evaluation_evidence,
    read_input_validation,
    read_unreachable_evidence,
    seams,
    verify_attempt_evidence,
    write_attempt_resolution,
    write_evaluation_evidence,
    write_input_validation,
    write_unreachable_evidence,
)
from scripts.exp.tuning_evidence.codec import _record_digest
from scripts.exp.tuning_evidence.seams import _utc_now_text


class _FacadeModule(ModuleType):
    """兼容垫片：把历史 patch seam 的赋值同步到实现包可变引用点。"""

    _SEAM_NAMES = frozenset({"_utc_now_text"})

    def __setattr__(self, name: str, value: object) -> None:
        if name in self._SEAM_NAMES:
            setattr(seams, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _FacadeModule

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
