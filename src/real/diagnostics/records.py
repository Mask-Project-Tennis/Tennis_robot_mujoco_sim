"""R1D 诊断证据快照（records）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.diagnostics.records`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.diagnostics.records``。
"""

from __future__ import annotations

from src.real.r1d.diagnostics.records import (
    R1D_RECORDS_FORMAT as R1D_RECORDS_FORMAT,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    AcceptanceAttemptIdentity as AcceptanceAttemptIdentity,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    AcceptanceConfigView as AcceptanceConfigView,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    AcceptanceEvaluation as AcceptanceEvaluation,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    AcceptanceProvenance as AcceptanceProvenance,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    AcceptanceRecords as AcceptanceRecords,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    DiagnosticConfigView as DiagnosticConfigView,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    DiagnosticEvaluation as DiagnosticEvaluation,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    DiagnosticProvenance as DiagnosticProvenance,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    DiagnosticRecords as DiagnosticRecords,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    FloatArray as FloatArray,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    PublishRecord as PublishRecord,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    SampleRecord as SampleRecord,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    SdkCallEventRecord as SdkCallEventRecord,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    SdkPublishPayloadRecord as SdkPublishPayloadRecord,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    SendRecord as SendRecord,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    StatusEvent as StatusEvent,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    StopInfo as StopInfo,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    _copy_readonly_array as _copy_readonly_array,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    _copy_row as _copy_row,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    _copy_sdk_event_row as _copy_sdk_event_row,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    _copy_sdk_payload_row as _copy_sdk_payload_row,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    _RowT as _RowT,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    snapshot_acceptance_records as snapshot_acceptance_records,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.records import (
    snapshot_records as snapshot_records,  # noqa: PLC0414
)
