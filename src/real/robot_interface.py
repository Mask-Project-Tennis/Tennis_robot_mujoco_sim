"""RM65 真机 SDK 接口封装（``RobotInterface``）（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.robot_interface`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。

``time`` 以同名对象重导出，供 ``monkeypatch.setattr("src.real.robot_interface.time.perf_counter", ...)``
这类历史字符串 patch 目标继续生效（实现内仍以模块属性方式调用）。
"""

from __future__ import annotations

from src.real.rm65.robot_interface import (
    RealRobotConfig as RealRobotConfig,  # noqa: PLC0414
)
from src.real.rm65.robot_interface import (
    RobotInterface as RobotInterface,  # noqa: PLC0414
)
from src.real.rm65.robot_interface import (
    logger as logger,  # noqa: PLC0414
)
from src.real.rm65.robot_interface import (
    time as time,  # noqa: PLC0414
)
