"""R1D 诊断摘要装配与原始产物写盘（writing）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.diagnostics.writing`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.diagnostics.writing``。
"""

from __future__ import annotations

from src.real.r1d.diagnostics.writing import (
    _ACCEPTANCE_SUMMARY_JSON_NAME as _ACCEPTANCE_SUMMARY_JSON_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _ACCEPTANCE_SUMMARY_SCHEMA as _ACCEPTANCE_SUMMARY_SCHEMA,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _ARM_JOINT_COUNT as _ARM_JOINT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _FULL_STATE_COUNT as _FULL_STATE_COUNT,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _NPZ_FLOAT_NONE as _NPZ_FLOAT_NONE,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _NPZ_INT_NONE as _NPZ_INT_NONE,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _NPZ_NAME as _NPZ_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _PUBLISH_CSV_NAME as _PUBLISH_CSV_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _PUBLISH_KIND_CODES as _PUBLISH_KIND_CODES,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _SAMPLES_CSV_NAME as _SAMPLES_CSV_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _SDK_EVENT_COLUMNS as _SDK_EVENT_COLUMNS,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _SDK_EVENTS_CSV_NAME as _SDK_EVENTS_CSV_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _SDK_PAYLOADS_NPZ_NAME as _SDK_PAYLOADS_NPZ_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _SEND_CSV_NAME as _SEND_CSV_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _SUMMARY_JSON_NAME as _SUMMARY_JSON_NAME,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    R1D_SLOT_COUNT as R1D_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    DiagnosticConfigView as DiagnosticConfigView,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    DiagnosticEvaluation as DiagnosticEvaluation,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    DiagnosticProvenance as DiagnosticProvenance,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    DiagnosticRecords as DiagnosticRecords,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _acceptance_config_echo as _acceptance_config_echo,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _config_echo as _config_echo,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _format_scalar as _format_scalar,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _format_vector as _format_vector,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _stack_or_nan as _stack_or_nan,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    _validate_send_call_times as _validate_send_call_times,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    build_acceptance_summary as build_acceptance_summary,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    build_summary as build_summary,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    csv as csv,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    json as json,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    np as np,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    write_acceptance_artifacts as write_acceptance_artifacts,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    write_acceptance_summary as write_acceptance_summary,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    write_raw_artifacts as write_raw_artifacts,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.writing import (
    write_summary as write_summary,  # noqa: PLC0414
)
