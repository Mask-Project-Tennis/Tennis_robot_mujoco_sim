"""RM65 V12 装配模块（C1 从 ``src/sim/v12_robot_adapter.py`` 纯结构搬迁）。

职责：
- ``RM65SimulationEnv``：补齐 T0 ``RM65Env`` 的 ``SimulationEnv`` 协议缺口
  （``NV`` / ``torque_max`` / 不污染 live data 的 ``step_from_state``）；
- RM65 场景几何名与 X 墙常量；
- ``_build_rm65_robot_limits`` / ``_build_rm65_v12_robot``：RM65 限位与
  bundle 装配（保持 ``planning is execution`` 的 T0 行为）。

兼容说明：
- 默认配置路径 ``_DEFAULT_CONFIG_PATH`` 定义在本模块，旧 facade
  ``src/sim/v12_robot_adapter.py`` 通过 ``_FacadeModule`` 属性同步垫片把对
  旧路径的 monkeypatch 转发到本模块（见 facade 中的说明）；
- logger 名称沿用拆分前的 ``src.sim.v12_robot_adapter``，保证日志行为不变。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from src.ilqt.components.predictive_safety import X_WALL_BODY_NAMES
from src.ilqt.robot_limits import RobotLimits
from src.robot.constants import INIT_Q, INIT_Q_LEFT
from src.robot.model_binding import bind_robot_model
from src.robot.robot_profile import default_rm65_profile_path, load_robot_profile
from src.sim.rm65_env import RM65Env
from src.sim.robot_adapters.types import (
    Array,
    V12RobotBundle,
    XWallSpec,
    _apply_actuator_configuration,
    _resolve_geometry,
)
from src.utils.yaml_utils import load_config

if TYPE_CHECKING:
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.robot.model_binding import ModelBinding
    from src.sim.v12_config import ResolvedV12Config

logger = logging.getLogger("src.sim.v12_robot_adapter")

#: 仓库根目录（``src/sim/robot_adapters/rm65.py`` 向上四级）
_REPO_ROOT = Path(__file__).resolve().parents[3]
#: T0 仿真默认配置（RM65 仿真限位来源，与 ``scripts/rm65_mpc_v12.py`` 一致）
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "default.yaml"


# T0 的 X 平面墙语义：世界坐标 X 不得越过 -0.1（``src/ilqt/components/
# predictive_safety.py`` 中 ``_X_WALL_LIMIT`` 的同一数值，此处显式记录适配
# 事实，避免 adapter 依赖其私有常量）。
_RM65_X_WALL_LIMIT = -0.1

# RM65 场景几何名（与 ``src/robot/rm65_model.xml`` 一致）
_RM65_BALL_JOINT = "ball_freejoint"
_RM65_BALL_GEOM = "ball"
_RM65_RACKET_FACE_GEOM = "r_racket_face"
_RM65_RACKET_BODY = "r_racket_body"
_RM65_FLANGE_BODY = "r_flange"
_RM65_RACKET_CENTER_SITE = "racket_center"


class RM65SimulationEnv(RM65Env):
    """RM65 执行环境适配器 — 补齐 ``SimulationEnv`` 协议缺口。

    ``RM65Env`` 缺少 ``NV`` / ``torque_max`` 两个协议事实，且其
    ``step_from_state`` 直接改写 live ``MjData``（会污染主线程执行状态）。
    本适配器：
    - ``NV`` 取 ``model.nv``（RM65 为 18：双臂 12 + 球 6）；
    - ``torque_max`` 在构造时从力矩模式 ``ctrlrange`` 快照（切换位置模式后
      ``ctrlrange`` 会变成关节范围，不能晚读）；
    - ``step_from_state`` 保存/恢复 ``qpos`` / ``qvel`` / ``ctrl`` /
      ``qfrc_applied`` / ``time``，保证 trial step 不污染 live 状态。
    """

    def __init__(self, model_path: Path, *, dt: float) -> None:
        """构造 RM65 适配环境。

        Args:
            model_path: RM65 MuJoCo 模型路径。
            dt: 仿真步长（秒）。
        """
        super().__init__(model_path, dt=dt)
        ctrlrange = np.asarray(
            getattr(
                self,
                "_torque_ctrlrange",
                self.model.actuator_ctrlrange[: self.NU],
            ),
            dtype=np.float64,
        )
        self._torque_max_snapshot = np.maximum(
            np.abs(ctrlrange[:, 0]),
            np.abs(ctrlrange[:, 1]),
        )

    @property
    def NV(self) -> int:
        """模型速度维数（RM65 含左臂与球 = 18）。"""
        return int(self.model.nv)

    @property
    def torque_max(self) -> Array:
        """力矩上限快照，形状 ``(NU,)``。"""
        return self._torque_max_snapshot.copy()

    def step_from_state(
        self,
        x: Array,
        u: Array,
        preserve_cache: bool = False,
    ) -> Array:
        """从给定状态前进一步且不污染 live 数据（T4 §4.5 约束）。

        Args:
            x: 主动臂状态 ``[q, qdot]``，形状 ``(NX,)``。
            u: 控制量，形状 ``(NU,)``。
            preserve_cache: 是否沿用调用前的球状态缓存（trial step 语义）。

        Returns:
            前进一步后的主动臂状态，形状 ``(NX,)``。
        """
        data = self.data
        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        ctrl = data.ctrl.copy()
        qfrc_applied = data.qfrc_applied.copy()
        sim_time = float(data.time)
        try:
            return super().step_from_state(x, u, preserve_cache=preserve_cache)
        finally:
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            data.ctrl[:] = ctrl
            data.qfrc_applied[:] = qfrc_applied
            data.time = sim_time
            mujoco.mj_forward(self.model, data)
            self._invalidate_jacobian_cache()


def _build_rm65_robot_limits(
    execution: RM65SimulationEnv,
    *,
    dt: float,
) -> RobotLimits:
    """按 T0 仿真路径构造 RM65 限位。

    T0 ``scripts/rm65_mpc_v12.py`` 使用 ``RobotLimits.from_config(
    config_dict["robot_limits"], dt=dt, ctrlrange=model.actuator_ctrlrange[:NU])
    ``；本函数逐字复刻该语义。

    Args:
        execution: RM65 执行环境。
        dt: 仿真步长（秒）。

    Returns:
        RM65 仿真限位。
    """
    config_dict = load_config(_DEFAULT_CONFIG_PATH)
    robot_limits_config = dict(config_dict.get("robot_limits", {}))
    ctrlrange = np.asarray(
        execution.model.actuator_ctrlrange[: execution.NU],
        dtype=np.float64,
    ).copy()
    return RobotLimits.from_config(
        robot_limits_config,
        dt=dt,
        ctrlrange=ctrlrange,
    )


def _build_rm65_v12_robot(config: ResolvedV12Config) -> V12RobotBundle:
    """构造 RM65 的 V12 机器人事实（保持 T0 执行/规划同一对象语义）。

    Args:
        config: resolved V12 配置（``robot_id == "rm65"``）。

    Returns:
        :class:`V12RobotBundle`。
    """
    profile_path = (
        Path(config.robot_profile_path)
        if config.robot_profile_path is not None
        else default_rm65_profile_path()
    )
    profile = load_robot_profile(profile_path)
    dt = float(config.dt)
    execution = RM65SimulationEnv(profile.model_path, dt=dt)
    # T0：env.init_q_left = INIT_Q_LEFT（左臂保持零位/初始位）
    execution.init_q_left = np.array(INIT_Q_LEFT, dtype=np.float64)
    _apply_actuator_configuration(execution, config)
    binding: ModelBinding = bind_robot_model(profile, execution.model)
    robot_limits = _build_rm65_robot_limits(execution, dt=dt)
    model_path = Path(profile.model_path)

    def _planning_env_factory() -> RobotEnv:
        """构造独立 RM65 规划环境（复刻 T0 AsyncReplanner 创建逻辑）。"""
        plan_env = RM65Env(model_path, dt=dt, planning_contact_mode=True)
        plan_env.init_q_left = np.array(
            execution.init_q_left, dtype=np.float64, copy=True
        )
        execution.clone_actuator_config(plan_env)
        mujoco.mj_forward(plan_env.model, plan_env.data)
        logger.info(
            "RM65 planning_env_factory 创建独立规划环境：nq=%d nv=%d nu=%d",
            plan_env.NQ,
            plan_env.model.nv,
            plan_env.NU,
        )
        return plan_env

    geometry = _resolve_geometry(
        execution.model,
        racket_center_site=_RM65_RACKET_CENTER_SITE,
        racket_face_geom=_RM65_RACKET_FACE_GEOM,
        racket_body=_RM65_RACKET_BODY,
        ball_geom=_RM65_BALL_GEOM,
        ball_joint=_RM65_BALL_JOINT,
        flange_body=_RM65_FLANGE_BODY,
    )
    logger.info(
        "构造 RM65 V12 bundle：joints=%d nq=%d nv=%d nu=%d backend=%s",
        len(profile.active_joint_names),
        execution.NQ,
        execution.NV,
        execution.NU,
        config.solver_backend,
    )
    return V12RobotBundle(
        robot_id=profile.robot_id,
        joint_names=tuple(profile.active_joint_names),
        execution=execution,
        planning=execution,
        robot_limits=robot_limits,
        init_q=np.array(INIT_Q, dtype=np.float64),
        geometry=geometry,
        protected_contacts=(),
        x_wall=XWallSpec(
            mode="world_x",
            limit=_RM65_X_WALL_LIMIT,
            body_names=tuple(X_WALL_BODY_NAMES),
            protected_geom_names=(),
            enabled=True,
            coordinate_frame="world",
        ),
        planning_env_factory=_planning_env_factory,
        backend=str(config.solver_backend),
        racket=None,
        robot_model_bundle=None,
        _qpos_indices=tuple(binding.qpos_indices),
        _qvel_indices=tuple(binding.qvel_indices),
        _ball_qpos_start=int(RM65Env.BALL_QPOS_START),
        _ball_qvel_start=int(RM65Env.BALL_QVEL_START),
    )
