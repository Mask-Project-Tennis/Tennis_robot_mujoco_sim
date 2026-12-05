"""Unitree R1D 设备接口（生命周期/发布/调度）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.unitree_r1d_interface`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.unitree_r1d_interface``。
"""

from __future__ import annotations

from src.real.r1d.unitree_r1d_interface import (
    _CONTROL_READ_PHASES as _CONTROL_READ_PHASES,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    _DEFAULT_JOIN_TIMEOUT_S as _DEFAULT_JOIN_TIMEOUT_S,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    _EVIDENCE_READ_PHASES as _EVIDENCE_READ_PHASES,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    _RECORD_ACTIVE as _RECORD_ACTIVE,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    _RECORD_STOP as _RECORD_STOP,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    _SCHEDULER_POLL_S as _SCHEDULER_POLL_S,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1D_PUBLISH_RECORD_CAPACITY as R1D_PUBLISH_RECORD_CAPACITY,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    SEND_ACCEPTED as SEND_ACCEPTED,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    SEND_REJECT_INVALID_TARGET as SEND_REJECT_INVALID_TARGET,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    SEND_REJECT_LATCHED as SEND_REJECT_LATCHED,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    SEND_REJECT_PHASE as SEND_REJECT_PHASE,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DCommandFrame as R1DCommandFrame,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DCommandPolicy as R1DCommandPolicy,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DCommandPolicyError as R1DCommandPolicyError,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DHardwareConfig as R1DHardwareConfig,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DInterfaceError as R1DInterfaceError,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DJointMapping as R1DJointMapping,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DPublishRecord as R1DPublishRecord,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DSlotHold as R1DSlotHold,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DStateBuffer as R1DStateBuffer,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DStateError as R1DStateError,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DStateFrame as R1DStateFrame,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DStatus as R1DStatus,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    R1DTransport as R1DTransport,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    RobotProfile as RobotProfile,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    UnitreeR1DInterface as UnitreeR1DInterface,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    logger as logger,  # noqa: PLC0414
)
from src.real.r1d.unitree_r1d_interface import (
    validate_r1d_hardware_config as validate_r1d_hardware_config,  # noqa: PLC0414
)
