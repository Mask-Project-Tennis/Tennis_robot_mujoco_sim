"""轨迹指令输出 sink 组合（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.trajectory_sink`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。
"""

from __future__ import annotations

from src.real.rm65.trajectory_sink import (
    AdaptiveTimer as AdaptiveTimer,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    CommandSink as CommandSink,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    RecorderSink as RecorderSink,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    RobotArmInterface as RobotArmInterface,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    RobotSink as RobotSink,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    SafetyMonitor as SafetyMonitor,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    StepState as StepState,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    TeeSink as TeeSink,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    TrajectoryRecorder as TrajectoryRecorder,  # noqa: PLC0414
)
from src.real.rm65.trajectory_sink import (
    logger as logger,  # noqa: PLC0414
)
