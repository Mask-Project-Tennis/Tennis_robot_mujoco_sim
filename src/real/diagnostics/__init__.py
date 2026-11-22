"""R1D 诊断纯数据子包（records / evaluation / writing）。

依赖方向：``records ← evaluation`` 与 ``records ← writing`` 是两条并行分支，
``evaluation`` 与 ``writing`` 都只消费 ``records`` 的纯数据，二者互不导入、
互不依赖；三者均不反向依赖旧模块 ``src.real.r1d_diagnostics``。旧模块是配置、
执行器、采集、cleanup/wait/stop 与外部 Git/UTC 来源的唯一集成边界。本包不
import 驱动/SDK/MuJoCo，也不在 import 期启动线程或写文件。
"""

from __future__ import annotations

from src.real.diagnostics.evaluation import (
    compute_publish_interval_metrics,
    compute_tracking_error_metrics,
    evaluate_diagnostic,
)
from src.real.diagnostics.records import (
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticProvenance,
    DiagnosticRecords,
    PublishRecord,
    SampleRecord,
    SendRecord,
    StatusEvent,
    StopInfo,
    snapshot_records,
)
from src.real.diagnostics.writing import (
    build_summary,
    write_raw_artifacts,
    write_summary,
)

__all__ = [
    "DiagnosticConfigView",
    "DiagnosticEvaluation",
    "DiagnosticProvenance",
    "DiagnosticRecords",
    "PublishRecord",
    "SampleRecord",
    "SendRecord",
    "StatusEvent",
    "StopInfo",
    "build_summary",
    "compute_publish_interval_metrics",
    "compute_tracking_error_metrics",
    "evaluate_diagnostic",
    "snapshot_records",
    "write_raw_artifacts",
    "write_summary",
]
