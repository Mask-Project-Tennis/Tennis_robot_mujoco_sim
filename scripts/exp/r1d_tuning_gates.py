"""R1D 调参门禁兼容 facade（C3 结构拆分，禁止新增实现）。

实现全部位于 :mod:`scripts.exp.tuning_gates`；本文件只按原顶层命名空间逐名
重导出同一对象（``is`` 同一），并保留旧模块上的 patch seam：对
``collect_code_identity`` / ``installed_environment`` / ``build_candidate_manifest``
的 monkeypatch 会经 ``_FacadeModule.__setattr__`` 同步到包内 seams。
"""

# facade 逐名 re-export 原命名空间，F401/PLC0414 属预期；导入顺序按职责分块。
# ruff: noqa: F401, I001, PLC0414

from __future__ import annotations

import importlib.metadata
import math
import platform
import sys as _sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import ModuleType as _ModuleType
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    atomic_write_json as atomic_write_json,
    canonical_json as canonical_json,
    code_identity_digest as code_identity_digest,
    collect_code_identity as collect_code_identity,
    compute_physics_model_hash as compute_physics_model_hash,
    load_json as load_json,
    MODES as MODES,
    normalize_p4_selection as normalize_p4_selection,
    PHASES as PHASES,
    read_tasks as read_tasks,
    sha256_file as sha256_file,
    sha256_payload as sha256_payload,
    TASK_SCHEMA_VERSION_V2 as TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3 as TASK_SCHEMA_VERSION_V3,
    TaskSpec as TaskSpec,
)
from scripts.exp.tuning_gates import seams as _seams
from scripts.exp.tuning_gates.closure import (
    _classify_row as _classify_row,
    _new_mode_stats as _new_mode_stats,
    _row_index as _row_index,
    _terminal_sort_key as _terminal_sort_key,
    phase_completion_status as phase_completion_status,
)
from scripts.exp.tuning_gates.constants import (
    _ARGV_ROLE_TO_REPO_ROLE as _ARGV_ROLE_TO_REPO_ROLE,
    _DECISION_LIMITS as _DECISION_LIMITS,
    _DECISION_PHASES as _DECISION_PHASES,
    _DEFAULT_REPO_ROOT as _DEFAULT_REPO_ROOT,
    _ENVIRONMENT_FIELDS as _ENVIRONMENT_FIELDS,
    _FIXED_CAMPAIGN_FILES as _FIXED_CAMPAIGN_FILES,
    _FIXED_INPUT_EXCLUDED as _FIXED_INPUT_EXCLUDED,
    _FIXED_REPO_FILE_FIELDS as _FIXED_REPO_FILE_FIELDS,
    _FREEZE_DIGEST_FIELDS as _FREEZE_DIGEST_FIELDS,
    _FREEZE_MANIFEST_NAMES as _FREEZE_MANIFEST_NAMES,
    _INPUT_MANIFEST_SCHEMA as _INPUT_MANIFEST_SCHEMA,
    _INVALID_ERROR_KINDS as _INVALID_ERROR_KINDS,
    _LAUNCH_CONFIG_FILES as _LAUNCH_CONFIG_FILES,
    _PREVIOUS_PHASE as _PREVIOUS_PHASE,
    _TERMINAL_STATUSES as _TERMINAL_STATUSES,
    CANDIDATE_MANIFEST_SCHEMA as CANDIDATE_MANIFEST_SCHEMA,
    FIXED_INPUT_MANIFEST_SCHEMA as FIXED_INPUT_MANIFEST_SCHEMA,
    FREEZE_CHECKS as FREEZE_CHECKS,
    FREEZE_REQUIRED_FIELDS as FREEZE_REQUIRED_FIELDS,
    FREEZE_SCHEMA as FREEZE_SCHEMA,
    FREEZE_VOLATILE_FIELDS as FREEZE_VOLATILE_FIELDS,
    PHASE_DECISION_SCHEMA as PHASE_DECISION_SCHEMA,
)
from scripts.exp.tuning_gates.decisions import (
    _candidate_meta_entry as _candidate_meta_entry,
    _decision_selected_list as _decision_selected_list,
    _validate_selected as _validate_selected,
    _validate_source_rows as _validate_source_rows,
    validate_phase_decision as validate_phase_decision,
    write_phase_decision as write_phase_decision,
)
from scripts.exp.tuning_gates.digests import (
    _canonical_task_payload as _canonical_task_payload,
    _existing_same as _existing_same,
    _is_sha256 as _is_sha256,
    _json_ready as _json_ready,
    _jsonable as _jsonable,
    _payload_digest as _payload_digest,
    _require_non_empty_str as _require_non_empty_str,
    _require_positive_int as _require_positive_int,
    _require_positive_number as _require_positive_number,
    _require_sha256 as _require_sha256,
    _selected_digest as _selected_digest,
    _source_tasks_sha256 as _source_tasks_sha256,
    _utc_now as _utc_now,
)
from scripts.exp.tuning_gates.errors import (
    FreezeError as FreezeError,
    GateError as GateError,
    PhaseNotClosedError as PhaseNotClosedError,
)
from scripts.exp.tuning_gates.identity import (
    _campaign_files as _campaign_files,
    _campaign_physics_files as _campaign_physics_files,
    _campaign_relative_file as _campaign_relative_file,
    _campaign_relative_posix as _campaign_relative_posix,
    _candidate_entry as _candidate_entry,
    _candidate_manifest_modes as _candidate_manifest_modes,
    _collect_current_identity as _collect_current_identity,
    _collect_model_dependency as _collect_model_dependency,
    _compare_candidate_manifests as _compare_candidate_manifests,
    _compare_entry_sets as _compare_entry_sets,
    _compare_fixed_manifests as _compare_fixed_manifests,
    _config_path as _config_path,
    _entries_by_key as _entries_by_key,
    _freeze_path_and_root as _freeze_path_and_root,
    _load_freeze_document as _load_freeze_document,
    _load_manifest_json as _load_manifest_json,
    _manifest_body as _manifest_body,
    _manifest_entry as _manifest_entry,
    _package_version as _package_version,
    _repo_file_entry as _repo_file_entry,
    _repo_relative_path as _repo_relative_path,
    _require_freeze_fields as _require_freeze_fields,
    _resolve_evidence_path as _resolve_evidence_path,
    _resolve_freeze_manifests as _resolve_freeze_manifests,
    _save_manifest as _save_manifest,
    _validate_checks as _validate_checks,
    _validate_environment as _validate_environment,
    _validate_fixed_manifest as _validate_fixed_manifest,
    _validate_freeze_payload as _validate_freeze_payload,
    _validate_run_parameters as _validate_run_parameters,
    _verify_campaign_rebuild as _verify_campaign_rebuild,
    _verify_current_code_identity as _verify_current_code_identity,
    _verify_repo_file_entry as _verify_repo_file_entry,
    build_candidate_manifest as build_candidate_manifest,
    build_fixed_input_manifest as build_fixed_input_manifest,
    installed_environment as installed_environment,
    load_freeze_manifests as load_freeze_manifests,
    save_candidate_manifest as save_candidate_manifest,
    save_fixed_input_manifest as save_fixed_input_manifest,
    validate_freeze as validate_freeze,
    validate_physics_source_copies as validate_physics_source_copies,
    verify_task_inputs_against_freeze as verify_task_inputs_against_freeze,
    write_freeze as write_freeze,
)
from scripts.exp.tuning_gates.start import (
    _baseline_candidate_ids as _baseline_candidate_ids,
    _check_p4_lock as _check_p4_lock,
    _check_previous_decision as _check_previous_decision,
    _load_candidate_meta as _load_candidate_meta,
    _read_candidate_manifest_loose as _read_candidate_manifest_loose,
    _validate_start_freeze as _validate_start_freeze,
    _validate_tasks_for_start as _validate_tasks_for_start,
    _verify_p0_identity as _verify_p0_identity,
    validate_phase_start as validate_phase_start,
)

_SEAM_NAMES = ("build_candidate_manifest", "collect_code_identity", "installed_environment")


class _FacadeModule(_ModuleType):
    """兼容 facade 模块类型：把历史 patch seam 同步到实现包的 seams。"""

    def __setattr__(self, name: str, value: Any) -> None:
        """先写入 facade 命名空间，再把 seam 名同步给实现调用点。"""
        super().__setattr__(name, value)
        if name in _SEAM_NAMES:
            setattr(_seams, name, value)


_sys.modules[__name__].__class__ = _FacadeModule
