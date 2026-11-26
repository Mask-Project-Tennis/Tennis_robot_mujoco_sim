"""轨迹数据源与 TCP 速度限制（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.trajectory_source`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。
"""

from __future__ import annotations

from src.real.rm65.trajectory_source import (
    FileSource as FileSource,  # noqa: PLC0414
)
from src.real.rm65.trajectory_source import (
    ResampledSource as ResampledSource,  # noqa: PLC0414
)
from src.real.rm65.trajectory_source import (
    ResampleStrategy as ResampleStrategy,  # noqa: PLC0414
)
from src.real.rm65.trajectory_source import (
    TcpSpeedControllable as TcpSpeedControllable,  # noqa: PLC0414
)
from src.real.rm65.trajectory_source import (
    TcpSpeedLimiter as TcpSpeedLimiter,  # noqa: PLC0414
)
from src.real.rm65.trajectory_source import (
    TrajectoryRecorder as TrajectoryRecorder,  # noqa: PLC0414
)
from src.real.rm65.trajectory_source import (
    TrajectorySource as TrajectorySource,  # noqa: PLC0414
)
