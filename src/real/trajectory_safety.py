"""关节限位安全检查（``check_joint_limits``/``_JOINT_NAMES``）（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.trajectory_safety`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。

私有名 ``_JOINT_NAMES`` 一并重导出：``scripts/tools/inspect_trajectory.py`` 仍在旧路径导入它。
"""

from __future__ import annotations

from src.real.rm65.trajectory_safety import (
    _JOINT_NAMES as _JOINT_NAMES,  # noqa: PLC0414
)
from src.real.rm65.trajectory_safety import (
    check_joint_limits as check_joint_limits,  # noqa: PLC0414
)
