"""V12 机器人统一工厂（C1 拆分后唯一公共构造入口）。

``build_v12_robot`` 按 :class:`~src.sim.v12_config.ResolvedV12Config` 的
``robot_id`` 分派到 :mod:`~src.sim.robot_adapters.rm65` 或
:mod:`~src.sim.robot_adapters.r1d`，两条路径返回同一
:class:`~src.sim.robot_adapters.types.V12RobotBundle` 契约。

依赖方向：``types ← rm65 / r1d ← factory``；本模块不解析配置、不装配机器人细节。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.sim.robot_adapters.r1d import _build_r1d_v12_robot
from src.sim.robot_adapters.rm65 import _build_rm65_v12_robot
from src.sim.robot_adapters.types import V12RobotBundle

if TYPE_CHECKING:
    from src.sim.v12_config import ResolvedV12Config


def build_v12_robot(config: ResolvedV12Config) -> V12RobotBundle:
    """按 resolved 配置构造 V12 机器人事实集合。

    这是 T5 ``run_v12_episode`` 唯一的机器人构造入口：两条路径都返回同一
    :class:`V12RobotBundle` 契约，管线不感知具体机器人。

    Args:
        config: :class:`ResolvedV12Config`（T3 交付）。

    Returns:
        :class:`V12RobotBundle`。

    Raises:
        ValueError: ``robot_id`` 未知。
    """
    robot_id = str(config.robot_id)
    if robot_id == "rm65":
        return _build_rm65_v12_robot(config)
    if robot_id == "unitree_r1d":
        return _build_r1d_v12_robot(config)
    raise ValueError(
        f"未知机器人 robot_id={robot_id!r}：build_v12_robot 只支持 "
        "'rm65' / 'unitree_r1d'"
    )
