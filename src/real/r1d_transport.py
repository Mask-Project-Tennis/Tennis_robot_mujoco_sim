"""R1D SDK 传输层（DDS 通道/组包/CRC）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.r1d_transport`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.r1d_transport``。
"""

from __future__ import annotations

from src.real.r1d.r1d_transport import (
    _CLOSE_SLOW_WARN_S as _CLOSE_SLOW_WARN_S,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1D_DDS_DOMAIN_DEFAULT as R1D_DDS_DOMAIN_DEFAULT,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1D_LOWCMD_TOPIC as R1D_LOWCMD_TOPIC,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1D_LOWSTATE_TOPIC as R1D_LOWSTATE_TOPIC,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1D_RELEASE_RETRY_INTERVAL_S_EXAMPLE as R1D_RELEASE_RETRY_INTERVAL_S_EXAMPLE,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1D_SLOT_COUNT as R1D_SLOT_COUNT,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1D_STATE_QUEUE_LEN_EXAMPLE as R1D_STATE_QUEUE_LEN_EXAMPLE,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1D_SWITCHER_TIMEOUT_S_EXAMPLE as R1D_SWITCHER_TIMEOUT_S_EXAMPLE,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DChannelError as R1DChannelError,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DCommandFrame as R1DCommandFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DControlError as R1DControlError,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DDependencyError as R1DDependencyError,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DHardwareConfig as R1DHardwareConfig,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DPublishError as R1DPublishError,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DStateFrame as R1DStateFrame,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DTransportError as R1DTransportError,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    R1DTransportUsageError as R1DTransportUsageError,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    SdkR1DTransport as SdkR1DTransport,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _build_lowcmd as _build_lowcmd,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _load_sdk_bundle as _load_sdk_bundle,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _publish_payload as _publish_payload,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _require_non_negative_finite as _require_non_negative_finite,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _require_positive_finite as _require_positive_finite,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _require_topic as _require_topic,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _scalar as _scalar,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _SdkBundle as _SdkBundle,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    _state_frame_from_lowstate as _state_frame_from_lowstate,  # noqa: PLC0414
)
from src.real.r1d.r1d_transport import (
    logger as logger,  # noqa: PLC0414
)
