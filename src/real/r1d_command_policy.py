"""R1D 命令策略（模式/槽位/保持语义）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_command_policy`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_command_policy``。
"""

from __future__ import annotations

from src.real.r1d.r1d_command_policy import (
    _DEFAULT_MODE_PR as _DEFAULT_MODE_PR,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    _FLOAT_EPS as _FLOAT_EPS,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    _HEAD_SLOTS as _HEAD_SLOTS,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    _LEFT_ARM_SLOTS as _LEFT_ARM_SLOTS,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    _MODE_ENABLE as _MODE_ENABLE,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    _RIGHT_ARM_SLOTS as _RIGHT_ARM_SLOTS,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1D_SLOT_COUNT as R1D_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1DCommandFrame as R1DCommandFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1DCommandPolicy as R1DCommandPolicy,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1DCommandPolicyError as R1DCommandPolicyError,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1DHardwareConfig as R1DHardwareConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1DJointMapping as R1DJointMapping,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1DSlotHold as R1DSlotHold,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    R1DStateFrame as R1DStateFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    RobotProfile as RobotProfile,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    _MotionNumbers as _MotionNumbers,  # noqa: PLC0414
)
from src.real.r1d.r1d_command_policy import (
    _require_uint8_int as _require_uint8_int,  # noqa: PLC0414
)
