"""R1D 诊断集成流程（配置/执行器/采集/清理）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_diagnostics`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_diagnostics``。
"""

from __future__ import annotations

from src.real.r1d.r1d_diagnostics import (
    _GIT_SHA_TIMEOUT_S as _GIT_SHA_TIMEOUT_S,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _INTERNAL_ERROR_FALLBACK_REASON as _INTERNAL_ERROR_FALLBACK_REASON,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _NPZ_FLOAT_NONE as _NPZ_FLOAT_NONE,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _NPZ_INT_NONE as _NPZ_INT_NONE,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _PUBLISH_INTERVAL_OVERRUN_RATIO as _PUBLISH_INTERVAL_OVERRUN_RATIO,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _PUBLISH_INTERVAL_TOLERANCE_S as _PUBLISH_INTERVAL_TOLERANCE_S,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _PUBLISH_KIND_CODES as _PUBLISH_KIND_CODES,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _SEND_CODE_NAMES as _SEND_CODE_NAMES,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _STOP_PROBE_SAMPLES as _STOP_PROBE_SAMPLES,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    R1D_ARM_JOINT_COUNT as R1D_ARM_JOINT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    R1D_DIAGNOSTIC_MODES as R1D_DIAGNOSTIC_MODES,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    R1D_DIAGNOSTIC_SCHEMA_VERSION as R1D_DIAGNOSTIC_SCHEMA_VERSION,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    R1D_SDK_IDENTITY as R1D_SDK_IDENTITY,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    SEND_ACCEPTED as SEND_ACCEPTED,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    SEND_REJECT_INVALID_TARGET as SEND_REJECT_INVALID_TARGET,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    SEND_REJECT_LATCHED as SEND_REJECT_LATCHED,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    SEND_REJECT_PHASE as SEND_REJECT_PHASE,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    DiagnosticEvaluation as DiagnosticEvaluation,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    DiagnosticProvenance as DiagnosticProvenance,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    DiagnosticRecords as DiagnosticRecords,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    PublishRecord as PublishRecord,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    R1DDiagnosticConfig as R1DDiagnosticConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    R1DPublishRecord as R1DPublishRecord,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    SampleRecord as SampleRecord,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    SendRecord as SendRecord,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    StatusEvent as StatusEvent,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    StopInfo as StopInfo,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    UnitreeR1DInterface as UnitreeR1DInterface,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _DiagnosticCollector as _DiagnosticCollector,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _git_commit_sha as _git_commit_sha,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _log_evaluation_failure_reasons as _log_evaluation_failure_reasons,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _pair_feedback_frames as _pair_feedback_frames,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _require_non_negative_or_none as _require_non_negative_or_none,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    _require_positive as _require_positive,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    build_summary as build_summary,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    compute_publish_interval_metrics as compute_publish_interval_metrics,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    compute_tracking_error_metrics as compute_tracking_error_metrics,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    datetime as datetime,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    evaluate_diagnostic as evaluate_diagnostic,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    logger as logger,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    run_r1d_diagnostic as run_r1d_diagnostic,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    snapshot_records as snapshot_records,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    timezone as timezone,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    write_raw_artifacts as write_raw_artifacts,  # noqa: PLC0414
)
from src.real.r1d.r1d_diagnostics import (
    write_summary as write_summary,  # noqa: PLC0414
)

__all__ = [
    "R1D_DIAGNOSTIC_MODES",
    "R1D_DIAGNOSTIC_SCHEMA_VERSION",
    "R1D_SDK_IDENTITY",
    "R1DDiagnosticConfig",
    "compute_publish_interval_metrics",
    "compute_tracking_error_metrics",
    "run_r1d_diagnostic",
]
