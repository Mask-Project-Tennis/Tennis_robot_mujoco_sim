"""真机回合运行器（``RealRunner``）（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.real_runner`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。

``time`` 以同名对象重导出，供 ``monkeypatch.setattr("src.real.real_runner.time.sleep", ...)``
这类历史字符串 patch 目标继续生效（实现内仍以模块属性方式调用）。
"""

from __future__ import annotations

from src.real.rm65.real_runner import (
    AdaptiveTimer as AdaptiveTimer,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    AsyncReplanner as AsyncReplanner,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    BallPerceiver as BallPerceiver,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    PlanRequest as PlanRequest,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    RealRunner as RealRunner,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    ReplanState as ReplanState,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    RobotArmInterface as RobotArmInterface,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    SafetyMonitor as SafetyMonitor,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    _ball_request_provenance as _ball_request_provenance,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    do_replan as do_replan,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    logger as logger,  # noqa: PLC0414
)
from src.real.rm65.real_runner import (
    time as time,  # noqa: PLC0414
)
