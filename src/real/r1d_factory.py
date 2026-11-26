"""R1D 真机接口装配工厂（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_factory`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_factory``。
"""

from __future__ import annotations

from src.real.r1d.r1d_factory import (
    R1D_FACTORY_DEFAULT_JOIN_TIMEOUT_S as R1D_FACTORY_DEFAULT_JOIN_TIMEOUT_S,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    R1DHardwareConfig as R1DHardwareConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    R1DSlotHold as R1DSlotHold,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    R1DTransport as R1DTransport,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    RobotProfile as RobotProfile,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    SdkR1DTransport as SdkR1DTransport,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    UnitreeR1DInterface as UnitreeR1DInterface,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    build_r1d_arm as build_r1d_arm,  # noqa: PLC0414
)
from src.real.r1d.r1d_factory import (
    validate_r1d_hardware_config as validate_r1d_hardware_config,  # noqa: PLC0414
)

__all__ = [
    "R1D_FACTORY_DEFAULT_JOIN_TIMEOUT_S",
    "build_r1d_arm",
]
