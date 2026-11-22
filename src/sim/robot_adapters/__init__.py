"""V12 机器人适配层深模块包（C1 拆分自 ``src/sim/v12_robot_adapter.py``）。

公开入口与拆分前旧模块的 ``__all__`` 完全一致（7 项、顺序不变），全部为同一
对象转发；旧路径 ``src/sim/v12_robot_adapter.py`` 保留为兼容 facade。

模块布局与依赖方向：``types ← rm65 / r1d ← factory``。
"""

from __future__ import annotations

from src.sim.robot_adapters.factory import build_v12_robot as build_v12_robot
from src.sim.robot_adapters.rm65 import RM65SimulationEnv as RM65SimulationEnv
from src.sim.robot_adapters.types import ReplayState as ReplayState
from src.sim.robot_adapters.types import RobotGeometry as RobotGeometry
from src.sim.robot_adapters.types import SimulationEnv as SimulationEnv
from src.sim.robot_adapters.types import V12RobotBundle as V12RobotBundle
from src.sim.robot_adapters.types import XWallSpec as XWallSpec

__all__ = [
    "RM65SimulationEnv",
    "ReplayState",
    "RobotGeometry",
    "SimulationEnv",
    "V12RobotBundle",
    "XWallSpec",
    "build_v12_robot",
]
