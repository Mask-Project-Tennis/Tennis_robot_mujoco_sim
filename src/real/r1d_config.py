"""R1D 硬件配置加载与校验（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_config`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_config``。
"""

from __future__ import annotations

from src.real.r1d.r1d_config import (
    _CALIBRATION_FIELDS as _CALIBRATION_FIELDS,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _COMMUNICATION_FIELDS as _COMMUNICATION_FIELDS,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _LAYOUT_FIELDS as _LAYOUT_FIELDS,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _LIMIT_FIELDS as _LIMIT_FIELDS,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _TIMING_FIELDS as _TIMING_FIELDS,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _TOP_FIELDS as _TOP_FIELDS,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1D_ARM_JOINT_COUNT as R1D_ARM_JOINT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1D_HARDWARE_SCHEMA_VERSION as R1D_HARDWARE_SCHEMA_VERSION,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1D_PURPOSES as R1D_PURPOSES,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1D_SIDES as R1D_SIDES,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1D_SLOT_COUNT as R1D_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1DCalibrationConfig as R1DCalibrationConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1DCommunicationConfig as R1DCommunicationConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1DHardwareConfig as R1DHardwareConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1DLayoutConfig as R1DLayoutConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1DLimitConfig as R1DLimitConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    R1DTimingConfig as R1DTimingConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    RobotProfile as RobotProfile,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _parse_calibration as _parse_calibration,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _parse_communication as _parse_communication,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _parse_layout as _parse_layout,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _parse_limits as _parse_limits,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _parse_named_float_map as _parse_named_float_map,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _parse_named_int_map as _parse_named_int_map,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _parse_timing as _parse_timing,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _require_bool as _require_bool,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _require_int as _require_int,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _require_nonempty_str as _require_nonempty_str,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    _require_section as _require_section,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    load_r1d_hardware_config as load_r1d_hardware_config,  # noqa: PLC0414
)
from src.real.r1d.r1d_config import (
    validate_r1d_hardware_config as validate_r1d_hardware_config,  # noqa: PLC0414
)
