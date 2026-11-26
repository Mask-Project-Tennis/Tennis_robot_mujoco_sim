"""R1D 帧、状态与传输 Protocol 类型定义（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_types`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_types``。
"""

from __future__ import annotations

from src.real.r1d.r1d_types import (
    _SDK_DETAIL_SCALAR_TYPES as _SDK_DETAIL_SCALAR_TYPES,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _UINT8_MAX as _UINT8_MAX,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _UINT8_MIN as _UINT8_MIN,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1D_COMMAND_SLOT_COUNT as R1D_COMMAND_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1D_PHASES as R1D_PHASES,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1D_SDK_API_NAMES as R1D_SDK_API_NAMES,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1D_SDK_EVENT_OUTCOMES as R1D_SDK_EVENT_OUTCOMES,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1D_SDK_STAGES as R1D_SDK_STAGES,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1D_SLOT_COUNT as R1D_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1D_STATE_SLOT_COUNT as R1D_STATE_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1DCommandFrame as R1DCommandFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1DSdkCallEvent as R1DSdkCallEvent,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1DSdkEventSource as R1DSdkEventSource,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1DSdkPublishPayload as R1DSdkPublishPayload,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1DStateFrame as R1DStateFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1DStatus as R1DStatus,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    R1DTransport as R1DTransport,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _copy_finite_vector as _copy_finite_vector,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _copy_motor_mode_vector as _copy_motor_mode_vector,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _copy_sdk_detail as _copy_sdk_detail,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _require_finite_float as _require_finite_float,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _require_non_negative_int as _require_non_negative_int,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _require_optional_finite_float as _require_optional_finite_float,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _require_plain_int as _require_plain_int,  # noqa: PLC0414
)
from src.real.r1d.r1d_types import (
    _require_uint8 as _require_uint8,  # noqa: PLC0414
)
