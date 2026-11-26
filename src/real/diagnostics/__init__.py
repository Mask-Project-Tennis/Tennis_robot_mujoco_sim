"""R1D 诊断纯数据子包（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.diagnostics`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.diagnostics``。
"""

from __future__ import annotations

from src.real.r1d.diagnostics import (
    ACCEPTANCE_REQUIRED_THRESHOLDS as ACCEPTANCE_REQUIRED_THRESHOLDS,
)
from src.real.r1d.diagnostics import (
    AcceptanceAttemptIdentity as AcceptanceAttemptIdentity,
)
from src.real.r1d.diagnostics import (
    AcceptanceConfigView as AcceptanceConfigView,
)
from src.real.r1d.diagnostics import (
    AcceptanceEvaluation as AcceptanceEvaluation,
)
from src.real.r1d.diagnostics import (
    AcceptanceProvenance as AcceptanceProvenance,
)
from src.real.r1d.diagnostics import (
    AcceptanceRecords as AcceptanceRecords,
)
from src.real.r1d.diagnostics import (
    DiagnosticConfigView as DiagnosticConfigView,
)
from src.real.r1d.diagnostics import (
    DiagnosticEvaluation as DiagnosticEvaluation,
)
from src.real.r1d.diagnostics import (
    DiagnosticProvenance as DiagnosticProvenance,
)
from src.real.r1d.diagnostics import (
    DiagnosticRecords as DiagnosticRecords,
)
from src.real.r1d.diagnostics import (
    PublishRecord as PublishRecord,
)
from src.real.r1d.diagnostics import (
    SampleRecord as SampleRecord,
)
from src.real.r1d.diagnostics import (
    SdkCallEventRecord as SdkCallEventRecord,
)
from src.real.r1d.diagnostics import (
    SdkPublishPayloadRecord as SdkPublishPayloadRecord,
)
from src.real.r1d.diagnostics import (
    SendRecord as SendRecord,
)
from src.real.r1d.diagnostics import (
    StatusEvent as StatusEvent,
)
from src.real.r1d.diagnostics import (
    StopInfo as StopInfo,
)
from src.real.r1d.diagnostics import (
    build_acceptance_summary as build_acceptance_summary,
)
from src.real.r1d.diagnostics import (
    build_summary as build_summary,
)
from src.real.r1d.diagnostics import (
    compute_publish_interval_metrics as compute_publish_interval_metrics,
)
from src.real.r1d.diagnostics import (
    compute_tracking_error_metrics as compute_tracking_error_metrics,
)
from src.real.r1d.diagnostics import (
    evaluate_acceptance as evaluate_acceptance,
)
from src.real.r1d.diagnostics import (
    evaluate_diagnostic as evaluate_diagnostic,
)
from src.real.r1d.diagnostics import (
    snapshot_acceptance_records as snapshot_acceptance_records,
)
from src.real.r1d.diagnostics import (
    snapshot_records as snapshot_records,
)
from src.real.r1d.diagnostics import (
    write_acceptance_artifacts as write_acceptance_artifacts,
)
from src.real.r1d.diagnostics import (
    write_acceptance_summary as write_acceptance_summary,
)
from src.real.r1d.diagnostics import (
    write_raw_artifacts as write_raw_artifacts,
)
from src.real.r1d.diagnostics import (
    write_summary as write_summary,
)

__all__ = [
    "ACCEPTANCE_REQUIRED_THRESHOLDS",
    "AcceptanceAttemptIdentity",
    "AcceptanceConfigView",
    "AcceptanceEvaluation",
    "AcceptanceProvenance",
    "AcceptanceRecords",
    "DiagnosticConfigView",
    "DiagnosticEvaluation",
    "DiagnosticProvenance",
    "DiagnosticRecords",
    "PublishRecord",
    "SampleRecord",
    "SdkCallEventRecord",
    "SdkPublishPayloadRecord",
    "SendRecord",
    "StatusEvent",
    "StopInfo",
    "build_acceptance_summary",
    "build_summary",
    "compute_publish_interval_metrics",
    "compute_tracking_error_metrics",
    "evaluate_acceptance",
    "evaluate_diagnostic",
    "snapshot_acceptance_records",
    "snapshot_records",
    "write_acceptance_artifacts",
    "write_acceptance_summary",
    "write_raw_artifacts",
    "write_summary",
]
