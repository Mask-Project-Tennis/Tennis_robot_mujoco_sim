"""R1D 诊断与验收纯数据子包（records / evaluation / writing）。

依赖方向：``records ← evaluation`` 与 ``records ← writing`` 是两条并行分支，
``evaluation`` 与 ``writing`` 都只消费 ``records`` 的纯数据，二者互不导入、
互不依赖；三者均不反向依赖同包集成模块 ``src.real.r1d.r1d_diagnostics``。该模块是配置、
执行器、采集、cleanup/wait/stop 与外部 Git/UTC 来源的唯一集成边界。本包不
import 驱动/SDK/MuJoCo，也不在 import 期启动线程或写文件。
"""

from __future__ import annotations

from src.real.r1d.diagnostics.evaluation import (
    ACCEPTANCE_REQUIRED_THRESHOLDS,
    compute_publish_interval_metrics,
    compute_tracking_error_metrics,
    evaluate_acceptance,
    evaluate_diagnostic,
)
from src.real.r1d.diagnostics.records import (
    AcceptanceAttemptIdentity,
    AcceptanceConfigView,
    AcceptanceEvaluation,
    AcceptanceProvenance,
    AcceptanceRecords,
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticProvenance,
    DiagnosticRecords,
    PublishRecord,
    SampleRecord,
    SdkCallEventRecord,
    SdkPublishPayloadRecord,
    SendRecord,
    StatusEvent,
    StopInfo,
    snapshot_acceptance_records,
    snapshot_records,
)
from src.real.r1d.diagnostics.writing import (
    build_acceptance_summary,
    build_summary,
    write_acceptance_artifacts,
    write_acceptance_summary,
    write_raw_artifacts,
    write_summary,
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
