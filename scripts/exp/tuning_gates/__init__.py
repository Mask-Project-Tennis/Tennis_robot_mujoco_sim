"""R1D V12 T7 调参门禁深模块包（C3 结构拆分）。

旧路径 ``scripts.exp.r1d_tuning_gates`` 保留为同对象 facade；本包按职责拆分为
errors/constants/digests/closure/decisions/identity/start 七个模块加 seams 可变引用，
``__init__`` 只转发公开面（``__all__``），私有 helper 由旧 facade 从子模块逐名转发。
依赖方向：标准库、:mod:`scripts.exp.r1d_tuning_schema`、包内模块；
不 import runner/extractor/cases/evidence。
"""

from __future__ import annotations

from scripts.exp.tuning_gates.closure import phase_completion_status
from scripts.exp.tuning_gates.constants import (
    _INPUT_MANIFEST_SCHEMA,
    CANDIDATE_MANIFEST_SCHEMA,
    FIXED_INPUT_MANIFEST_SCHEMA,
    FREEZE_CHECKS,
    FREEZE_REQUIRED_FIELDS,
    FREEZE_SCHEMA,
    FREEZE_VOLATILE_FIELDS,
    PHASE_DECISION_SCHEMA,
)
from scripts.exp.tuning_gates.decisions import (
    validate_phase_decision,
    write_phase_decision,
)
from scripts.exp.tuning_gates.errors import (
    FreezeError,
    GateError,
    PhaseNotClosedError,
)
from scripts.exp.tuning_gates.identity import (
    build_candidate_manifest,
    build_fixed_input_manifest,
    installed_environment,
    load_freeze_manifests,
    save_candidate_manifest,
    save_fixed_input_manifest,
    validate_freeze,
    validate_physics_source_copies,
    verify_task_inputs_against_freeze,
    write_freeze,
)
from scripts.exp.tuning_gates.start import validate_phase_start

__all__ = [
    "CANDIDATE_MANIFEST_SCHEMA",
    "FIXED_INPUT_MANIFEST_SCHEMA",
    "FREEZE_CHECKS",
    "FREEZE_REQUIRED_FIELDS",
    "FREEZE_SCHEMA",
    "FREEZE_VOLATILE_FIELDS",
    "PHASE_DECISION_SCHEMA",
    "_INPUT_MANIFEST_SCHEMA",
    "FreezeError",
    "GateError",
    "PhaseNotClosedError",
    "build_candidate_manifest",
    "build_fixed_input_manifest",
    "installed_environment",
    "load_freeze_manifests",
    "phase_completion_status",
    "save_candidate_manifest",
    "save_fixed_input_manifest",
    "validate_freeze",
    "validate_phase_decision",
    "validate_phase_start",
    "validate_physics_source_copies",
    "verify_task_inputs_against_freeze",
    "write_freeze",
    "write_phase_decision",
]
