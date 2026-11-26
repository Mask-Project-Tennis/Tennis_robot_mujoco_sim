"""RM65 运行装配工厂（限位/TCP/求解器/MPC 配置/机械臂）（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.runner_factory`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。
"""

from __future__ import annotations

from src.real.rm65.runner_factory import (
    _RM65_ACTIVE_JOINTS as _RM65_ACTIVE_JOINTS,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    _RM65_ACTUATORS as _RM65_ACTUATORS,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    _RM65_HELD_JOINTS as _RM65_HELD_JOINTS,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    _RM65_MODEL_PATH as _RM65_MODEL_PATH,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    _RM65_REAL_SOURCE as _RM65_REAL_SOURCE,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    _RM65_ROBOT_ID as _RM65_ROBOT_ID,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    _RM65_TCP_SITE as _RM65_TCP_SITE,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    DT as DT,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    INIT_Q as INIT_Q,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    INIT_Q_LEFT as INIT_Q_LEFT,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    INIT_Q_REAL as INIT_Q_REAL,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    KD as KD,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    KP as KP,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    SHOULDER_POS as SHOULDER_POS,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    WORKSPACE_RADIUS as WORKSPACE_RADIUS,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    ModelBinding as ModelBinding,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    PlanningEnv as PlanningEnv,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    RealRobotConfig as RealRobotConfig,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    RobotLimits as RobotLimits,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    RobotProfile as RobotProfile,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    RobotRuntimeParameters as RobotRuntimeParameters,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    TubeConfig as TubeConfig,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    bind_robot_model as bind_robot_model,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    build_real_robot_mpc_config as build_real_robot_mpc_config,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    build_robot_arm as build_robot_arm,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    build_robot_limits as build_robot_limits,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    build_solver as build_solver,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    load_mujoco_model as load_mujoco_model,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    load_validated_rm65_binding as load_validated_rm65_binding,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    resolve_rm65_real_parameters as resolve_rm65_real_parameters,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    symmetric_torque_max as symmetric_torque_max,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    validate_rm65_profile as validate_rm65_profile,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    validate_rm65_runtime as validate_rm65_runtime,  # noqa: PLC0414
)
from src.real.rm65.runner_factory import (
    validate_runtime_parameters as validate_runtime_parameters,  # noqa: PLC0414
)

__all__ = [
    "DT",
    "INIT_Q",
    "INIT_Q_LEFT",
    "KD",
    "KP",
    "SHOULDER_POS",
    "WORKSPACE_RADIUS",
    "build_real_robot_mpc_config",
    "build_robot_arm",
    "build_robot_limits",
    "build_solver",
    "load_validated_rm65_binding",
    "resolve_rm65_real_parameters",
    "validate_rm65_profile",
    "validate_rm65_runtime",
]
