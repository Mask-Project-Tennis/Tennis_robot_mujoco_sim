"""R1D 状态缓冲（包序号/回绕/去重）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_state_buffer`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_state_buffer``。
"""

from __future__ import annotations

from src.real.r1d.r1d_state_buffer import (
    _NUMBER_TYPES as _NUMBER_TYPES,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    _SEQUENCE_WRAPAROUND_THRESHOLD as _SEQUENCE_WRAPAROUND_THRESHOLD,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    _UINT8_MAX as _UINT8_MAX,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    _UINT8_MIN as _UINT8_MIN,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    _UINT32_MAX as _UINT32_MAX,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    R1D_STATE_SLOT_COUNT as R1D_STATE_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    R1DStateBuffer as R1DStateBuffer,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    R1DStateError as R1DStateError,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    R1DStateFrame as R1DStateFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    _Number as _Number,  # noqa: PLC0414
)
from src.real.r1d.r1d_state_buffer import (
    _require_plain_int as _require_plain_int,  # noqa: PLC0414
)
