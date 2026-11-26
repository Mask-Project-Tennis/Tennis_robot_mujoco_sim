"""R1D 关节映射（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_mapping`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_mapping``。
"""

from __future__ import annotations

from src.real.r1d.r1d_mapping import (
    R1D_ARM_JOINT_COUNT as R1D_ARM_JOINT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_mapping import (
    R1D_SLOT_COUNT as R1D_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_mapping import (
    R1DHardwareConfig as R1DHardwareConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_mapping import (
    R1DJointMapping as R1DJointMapping,  # noqa: PLC0414
)
from src.real.r1d.r1d_mapping import (
    R1DStateFrame as R1DStateFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_mapping import (
    RobotProfile as RobotProfile,  # noqa: PLC0414
)
