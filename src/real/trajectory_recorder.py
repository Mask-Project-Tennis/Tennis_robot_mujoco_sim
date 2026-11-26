"""真机轨迹记录器（``TrajectoryRecorder``）（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.trajectory_recorder`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。
"""

from __future__ import annotations

from src.real.rm65.trajectory_recorder import (
    ReplayTrajectory as ReplayTrajectory,  # noqa: PLC0414
)
from src.real.rm65.trajectory_recorder import (
    TrajectoryRecorder as TrajectoryRecorder,  # noqa: PLC0414
)
from src.real.rm65.trajectory_recorder import (
    _json_default as _json_default,  # noqa: PLC0414
)
from src.real.rm65.trajectory_recorder import (
    logger as logger,  # noqa: PLC0414
)
