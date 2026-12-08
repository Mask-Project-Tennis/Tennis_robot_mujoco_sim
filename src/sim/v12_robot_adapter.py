# ruff: noqa: I001, PLC0414
"""V12 机器人适配层兼容 facade（实现已迁至 :mod:`src.sim.robot_adapters`）。

拆分自 F 基线 ``3517c6b`` 的单文件模块；本模块只做同名对象重导出，保证旧导入
路径不变：``__all__`` 与迁移前完全一致（7 项、顺序不变）、``is`` 相同、
``__module__`` 指向新模块。私有常量 ``_RM65_*`` / ``_R1D_*`` /
``_DEFAULT_CONFIG_PATH`` 与 ``default_rm65_profile_path`` 同样在此重导出，
供既有消费者（``src/sim/artifacts/source_paths.py``、``tests/test_r1d_v12_damping.py``
等）与 monkeypatch 注入点继续使用；原模块的 13 个模块级私有 helper 也全部
同对象重导出，保证旧命名空间 ``getattr``/延迟 import 兼容。

兼容垫片（本模块自身的本地约定，服务于历史 monkeypatch）：
拆分前 ``tests/test_v12_runtime_restore.py`` 通过 monkeypatch 替换本模块的
``_DEFAULT_CONFIG_PATH``；拆分后真实读取点在 ``robot_adapters.rm65``。下面的
``_FacadeModule`` 把对旧 facade 的属性写入同步到定义该名字的新子模块，使旧
patch 语义继续生效（teardown 恢复时同样同步），不承载任何业务逻辑。该垫片是
本模块的现行兼容行为，不属于 ``src/sim/episode_artifacts.py`` 已按用户批准
退休的跨模块赋值广播（2026-12-08）范围。
"""

from __future__ import annotations

from src.ilqt.components.predictive_safety import (
    X_WALL_BODY_NAMES as X_WALL_BODY_NAMES,
)
from src.robot.robot_profile import (
    default_rm65_profile_path as default_rm65_profile_path,
)
from src.sim.robot_adapters.r1d import (
    _R1D_BALL_GEOM as _R1D_BALL_GEOM,
    _R1D_BALL_JOINT as _R1D_BALL_JOINT,
    _R1D_ESTIMATED_DOF_ARMATURE as _R1D_ESTIMATED_DOF_ARMATURE,
    _R1D_ESTIMATED_DOF_DAMPING as _R1D_ESTIMATED_DOF_DAMPING,
    _R1D_MAX_STEPS as _R1D_MAX_STEPS,
    _R1D_PROVISIONAL_BALL_POSITION as _R1D_PROVISIONAL_BALL_POSITION,
    _R1D_PROVISIONAL_BALL_VELOCITY as _R1D_PROVISIONAL_BALL_VELOCITY,
    _R1D_RACKET_BODY as _R1D_RACKET_BODY,
    _R1D_RACKET_CENTER_SITE as _R1D_RACKET_CENTER_SITE,
    _R1D_RACKET_FACE_GEOM as _R1D_RACKET_FACE_GEOM,
    _R1D_RIGHT_PROTECTED_GEOM_PAIRS as _R1D_RIGHT_PROTECTED_GEOM_PAIRS,
    _R1D_TORSO_BODY as _R1D_TORSO_BODY,
    _R1D_TORSO_GEOM as _R1D_TORSO_GEOM,
)
from src.sim.robot_adapters.rm65 import (
    _DEFAULT_CONFIG_PATH as _DEFAULT_CONFIG_PATH,
    _REPO_ROOT as _REPO_ROOT,
    _RM65_BALL_GEOM as _RM65_BALL_GEOM,
    _RM65_BALL_JOINT as _RM65_BALL_JOINT,
    _RM65_FLANGE_BODY as _RM65_FLANGE_BODY,
    _RM65_RACKET_BODY as _RM65_RACKET_BODY,
    _RM65_RACKET_CENTER_SITE as _RM65_RACKET_CENTER_SITE,
    _RM65_RACKET_FACE_GEOM as _RM65_RACKET_FACE_GEOM,
    _RM65_X_WALL_LIMIT as _RM65_X_WALL_LIMIT,
    logger as logger,
)
from src.sim.robot_adapters.r1d import (
    _apply_r1d_estimated_joint_dynamics as _apply_r1d_estimated_joint_dynamics,
)
from src.sim.robot_adapters.r1d import (
    _build_r1d_v12_robot as _build_r1d_v12_robot,
)
from src.sim.robot_adapters.r1d import (
    _resolve_r1d_backend as _resolve_r1d_backend,
)
from src.sim.robot_adapters.r1d import (
    _resolve_r1d_sim_task as _resolve_r1d_sim_task,
)
from src.sim.robot_adapters.rm65 import (
    _build_rm65_robot_limits as _build_rm65_robot_limits,
)
from src.sim.robot_adapters.rm65 import (
    _build_rm65_v12_robot as _build_rm65_v12_robot,
)
from src.sim.robot_adapters.types import (
    Array as Array,
    ReplayState as ReplayState,
    RobotGeometry as RobotGeometry,
    SimulationEnv as SimulationEnv,
    V12RobotBundle as V12RobotBundle,
    XWallSpec as XWallSpec,
    _apply_actuator_configuration as _apply_actuator_configuration,
    _body_geom_names as _body_geom_names,
    _body_name as _body_name,
    _broadcast_gain as _broadcast_gain,
    _mj_id as _mj_id,
    _resolve_geometry as _resolve_geometry,
)

# 公开入口（与迁移前 __all__ 完全一致）
from src.sim.robot_adapters import (
    RM65SimulationEnv as RM65SimulationEnv,
)
from src.sim.robot_adapters import build_v12_robot as build_v12_robot

__all__ = [
    "RM65SimulationEnv",
    "ReplayState",
    "RobotGeometry",
    "SimulationEnv",
    "V12RobotBundle",
    "XWallSpec",
    "build_v12_robot",
]

# ---------------------------------------------------------------------------
# 兼容垫片：保持旧 facade 的“可变属性 patch”语义
# ---------------------------------------------------------------------------
import sys as _sys
import types as _module_types

from src.sim.robot_adapters import r1d as _r1d_module
from src.sim.robot_adapters import rm65 as _rm65_module

_SYNC_MODULES = (_rm65_module, _r1d_module)


class _FacadeModule(_module_types.ModuleType):
    """旧 facade 模块类：属性写入同时同步到新实现子模块。"""

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        for module in _SYNC_MODULES:
            if name in vars(module):
                setattr(module, name, value)


_sys.modules[__name__].__class__ = _FacadeModule
