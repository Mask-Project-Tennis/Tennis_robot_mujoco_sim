"""R1D（Unitree R1-A7-D）V12 装配模块（C1 纯结构搬迁）。

职责：
- R1D 场景几何名、临时来球初态、估计关节阻尼/armature 与躯干保护对常量；
- ``_apply_r1d_estimated_joint_dynamics``：七主动关节估计物理注入；
- ``_resolve_r1d_sim_task`` / ``_resolve_r1d_backend`` / ``_build_r1d_v12_robot``：
  任务解析、后端事实与 bundle 装配（执行/规划模型独立）。

兼容说明：
- 常量按原样搬迁，旧 facade ``src/sim/v12_robot_adapter.py`` 重导出同一对象；
- logger 名称沿用拆分前的 ``src.sim.v12_robot_adapter``，保证日志行为不变。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.ilqt.profile_planning_env import ProfilePlanningEnv
from src.ilqt.robot_limits import RobotLimits
from src.robot.model_factory import load_robot_model
from src.robot.racket_profile import load_racket_profile
from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.env_factory import build_r1d_environments
from src.sim.robot_adapters.types import (
    SimulationEnv,
    V12RobotBundle,
    XWallSpec,
    _apply_actuator_configuration,
    _resolve_geometry,
)
from src.sim.sim_config import SimTaskConfig, load_sim_task_config
from src.sim.tennis_scene import TennisSceneBundle
from src.utils.mujoco_model_state import refresh_model_constants

if TYPE_CHECKING:
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.robot.model_binding import ModelBinding
    from src.robot.racket_profile import RacketProfile
    from src.robot.runtime_parameters import RobotRuntimeParameters
    from src.sim.v12_config import ResolvedV12Config

logger = logging.getLogger("src.sim.v12_robot_adapter")


# R1D 场景几何名（与 ``r1d_model_right.xml`` / T2 ``build_tennis_scene`` 一致）
_R1D_BALL_JOINT = "ball_freejoint"
#: R1D 力矩模式数值 parity 的估计关节阻尼（N·m·s/rad，7 主动关节同序）。
#:
#: 来源与性质（**estimated / provisional，非 URDF 声明值**）：
#: R1D 官方 URDF 导出模型未声明关节 damping / armature（T2 决定不虚构），
#: 而 RM65 模型 ``src/robot/rm65_model.xml`` 六关节声明了
#: damping=[2.0, 2.0, 1.0, 0.5, 0.3, 0.2]、armature=[0.2, 0.2, 0.1, 0.05,
#: 0.03, 0.02]。力矩模式 iLQR 的解析/有限差分校准与 warm-start JT 控制律
#: 依赖关节速度阻尼，缺失时 R1D 七关节模型在首 plan rollout 内发散
#: （见 T7 诊断 plan_debug_j7cap2 / probe_tcp）。为恢复与 RM65 同口径的
#: 数值 parity，这里按 RM65 同序延展末项，作为**仅 R1D V12 路径生效**的
#: 显式仿真参数注入；不改 URDF/XML 资产，不影响 RM65 与旧 R1D stage3 路径。
_R1D_ESTIMATED_DOF_DAMPING: tuple[float, ...] = (
    2.0,
    2.0,
    1.0,
    0.5,
    0.3,
    0.2,
    0.1,
)

#: R1D 力矩模式数值 parity 的估计关节 armature（kg·m²，7 主动关节同序）。
#: 性质与来源同 :data:`_R1D_ESTIMATED_DOF_DAMPING`（estimated / provisional）。
_R1D_ESTIMATED_DOF_ARMATURE: tuple[float, ...] = (
    0.2,
    0.2,
    0.1,
    0.05,
    0.03,
    0.02,
    0.01,
)

_R1D_BALL_GEOM = "ball"
_R1D_RACKET_FACE_GEOM = "racket_face"
_R1D_RACKET_BODY = "r1d_racket"
_R1D_RACKET_CENTER_SITE = "racket_center"
_R1D_TORSO_BODY = "r1d_torso"
_R1D_TORSO_GEOM = "torso_box"

# R1D overlay 任务未提供仿真任务文件时使用的临时来球初态：数值沿用阶段 3
# ``configs/r1d_sim_right.yaml``（provisional），T5 运行期以 serve 配置覆盖。
_R1D_PROVISIONAL_BALL_POSITION: tuple[float, float, float] = (0.3, -0.6, 2.2)
_R1D_PROVISIONAL_BALL_VELOCITY: tuple[float, float, float] = (-11.5, -0.3, 4.25)
_R1D_MAX_STEPS = 900
#: R1D 躯干接触保护对（右臂链路 7 个 visual geom + 拍面 vs 躯干盒）。
_R1D_RIGHT_PROTECTED_GEOM_PAIRS: tuple[tuple[str, str], ...] = (
    ("right_shoulder_pitch_Link_visual", "torso_box"),
    ("right_shoulder_roll_link_visual", "torso_box"),
    ("right_shoulder_yaw_link_visual", "torso_box"),
    ("right_elbow_link_visual", "torso_box"),
    ("right_wrist_roll_link_visual", "torso_box"),
    ("right_wrist_pitch_link_visual", "torso_box"),
    ("right_wrist_yaw_link_visual", "torso_box"),
    ("racket_face", "torso_box"),
)


def _apply_r1d_estimated_joint_dynamics(env: SimulationEnv) -> None:
    """给 R1D 七主动关节注入估计关节阻尼/armature（仅 R1D V12 路径）。

    只改内存中的 ``model.dof_damping`` / ``model.dof_armature``，不写回
    XML/URDF 资产。数值为 estimated / provisional（URDF 未声明，参考 RM65
    模型同口径延展，见 :data:`_R1D_ESTIMATED_DOF_DAMPING`）。

    注入完成后调用 :func:`src.utils.mujoco_model_state.refresh_model_constants`
    刷新 ``mj_setConst`` 派生常量（``dof_M0`` / ``dof_invweight0`` /
    ``body_subtreemass`` / ``body_invweight0``）恰好一次：该函数只建 scratch
    ``MjData`` 计算，不改注入数值、不重建环境、不推进物理步、不触碰 live
    ``MjData``。三个调用入口（执行环境/规划环境/规划环境工厂）共享此逻辑。

    Args:
        env: R1D 执行环境或规划环境（须带 ``binding`` 与 ``model``）。

    Raises:
        ValueError: 环境缺少 ``binding``，或绑定关节数与估计值长度不一致。
    """
    binding = getattr(env, "binding", None)
    if binding is None:
        raise ValueError(
            "R1D 环境缺少 binding，无法注入关节阻尼/armature（数值 parity）"
        )
    joint_ids = [int(joint_id) for joint_id in binding.joint_ids]
    if len(joint_ids) != len(_R1D_ESTIMATED_DOF_DAMPING):
        raise ValueError(
            "R1D 关节数不匹配：估计 damping/armature 针对 "
            f"{len(_R1D_ESTIMATED_DOF_DAMPING)} 个主动关节，"
            f"实际绑定 {len(joint_ids)} 个"
        )
    for index, joint_id in enumerate(joint_ids):
        dof = int(env.model.jnt_dofadr[joint_id])
        env.model.dof_damping[dof] = _R1D_ESTIMATED_DOF_DAMPING[index]
        env.model.dof_armature[dof] = _R1D_ESTIMATED_DOF_ARMATURE[index]
    # 成组赋值完成后刷新派生常量（mj_setConst）一次，保证
    # dof_M0/dof_invweight0/body_subtreemass/body_invweight0 与注入值自洽。
    refresh_model_constants(env.model)


def _resolve_r1d_sim_task(
    config: ResolvedV12Config,
    profile: RobotProfile,
) -> SimTaskConfig:
    """解析 R1D 仿真任务配置。

    ``r1d_fixed_ball_compat`` 模式直接读取 T3 指定的 legacy 任务文件（阶段 3
    ``SimTaskConfig`` 语义）；``r1d_overlay`` 模式由 resolved 配置合成任务，
    来球初态使用阶段 3 的 provisional 数值（T5 运行期以 serve 覆盖）。

    Args:
        config: resolved V12 配置。
        profile: R1D 机器人描述。

    Returns:
        :class:`SimTaskConfig`。

    Raises:
        ValueError: fixed_ball_compat 模式缺少 task 路径。
    """
    if config.task_mode == "r1d_fixed_ball_compat":
        if config.task_path is None:
            raise ValueError(
                "r1d_fixed_ball_compat 模式需要 --sim-task-config 指定任务文件"
            )
        return load_sim_task_config(Path(config.task_path), profile)
    return SimTaskConfig(
        robot_id=profile.robot_id,
        joint_names=tuple(profile.active_joint_names),
        ball_joint_name=_R1D_BALL_JOINT,
        ball_geom_name=_R1D_BALL_GEOM,
        racket_geom_names=(_R1D_RACKET_FACE_GEOM,),
        protected_geom_pairs=_R1D_RIGHT_PROTECTED_GEOM_PAIRS,
        workspace_center=np.asarray(config.target_center, dtype=np.float64),
        workspace_radius=float(config.workspace_radius),
        initial_ball_position=np.array(
            _R1D_PROVISIONAL_BALL_POSITION, dtype=np.float64
        ),
        initial_ball_velocity=np.array(
            _R1D_PROVISIONAL_BALL_VELOCITY, dtype=np.float64
        ),
        max_steps=_R1D_MAX_STEPS,
        actuator_mode=str(config.actuator_mode),
        solver_config=dict(config.solver_config),
        mpc_config=dict(config.mpc_config),
        cost_config=dict(config.cost_config),
    )


def _resolve_r1d_backend(config: ResolvedV12Config) -> str:
    """返回 R1D 实际求解后端事实。

    ``cpp`` 已在 :func:`_build_r1d_v12_robot` 入口拒绝；``auto`` / ``python``
    由 ``build_solver`` 落到有限差分（FD），本函数把该事实显式记录为
    ``"python"``，避免下游误以为仍可使用 C++ 解析线性化。

    Args:
        config: resolved V12 配置。

    Returns:
        ``"python"``。
    """
    backend = str(config.solver_backend)
    if backend not in {"auto", "python"}:
        raise ValueError(
            f"R1D 只支持 auto/python 后端，收到 {backend!r}"
        )
    return "python"


def _build_r1d_v12_robot(config: ResolvedV12Config) -> V12RobotBundle:
    """构造 R1D 的 V12 机器人事实（七关节按名绑定 + 独立规划环境）。

    Args:
        config: resolved V12 配置（``robot_id == "unitree_r1d"``）。

    Returns:
        :class:`V12RobotBundle`。

    Raises:
        ValueError: 强制 cpp 后端、缺少 profile/runtime 路径，或非右臂注册表。
    """
    if str(config.solver_backend) == "cpp":
        raise ValueError(
            "R1D 七关节绑定环境不支持 C++ 后端：C++ 线性化只实现 RM65 六维"
            "前缀布局。请使用 --solver-backend auto/python（有限差分 FD），"
            "不静默降级。"
        )
    if config.robot_profile_path is None:
        raise ValueError("R1D 构造需要 robot_profile_path（resolved 配置缺失）")
    if config.runtime_path is None:
        raise ValueError("R1D 构造需要 runtime_path（resolved 配置缺失）")
    profile = load_robot_profile(Path(config.robot_profile_path))
    parameters: RobotRuntimeParameters = load_runtime_parameters(
        Path(config.runtime_path), profile
    )
    racket_profile: RacketProfile | None = (
        load_racket_profile(Path(config.racket_path))
        if config.racket_path is not None
        else None
    )
    task = _resolve_r1d_sim_task(config, profile)
    envs = build_r1d_environments(
        profile,
        parameters,
        task,
        racket_profile=racket_profile,
    )
    execution = envs.execution
    planning = envs.planning
    scene: TennisSceneBundle = execution.scene
    filled = scene.robot.parameters
    _apply_actuator_configuration(
        execution, config, runtime_kp=filled.kp, runtime_kd=filled.kd
    )
    _apply_actuator_configuration(
        planning, config, runtime_kp=filled.kp, runtime_kd=filled.kd
    )
    # R1D 力矩模式数值 parity：URDF 未声明 damping/armature，按 RM65 同口径
    # 注入估计值（estimated / provisional，仅本 V12 R1D 路径生效）。
    _apply_r1d_estimated_joint_dynamics(execution)
    _apply_r1d_estimated_joint_dynamics(planning)
    logger.info(
        "R1D V12 数值 parity：注入估计关节阻尼/armature（URDF 未声明，"
        "estimated/provisional）damping=%s armature=%s",
        list(_R1D_ESTIMATED_DOF_DAMPING),
        list(_R1D_ESTIMATED_DOF_ARMATURE),
    )
    robot_limits = RobotLimits.from_runtime_parameters(
        filled,
        execution.control_range,
    )
    binding: ModelBinding = execution.binding

    def _planning_env_factory() -> RobotEnv:
        """构造独立 R1D 规划环境（全新模型与 MjData）。"""
        bare_bundle = load_robot_model(
            profile,
            parameters,
            racket_profile=racket_profile,
        )
        plan_env = ProfilePlanningEnv(bare_bundle)
        _apply_actuator_configuration(
            plan_env, config, runtime_kp=filled.kp, runtime_kd=filled.kd
        )
        _apply_r1d_estimated_joint_dynamics(plan_env)
        logger.info(
            "R1D planning_env_factory 创建独立规划环境：nq=%d nv=%d nu=%d",
            plan_env.NQ,
            plan_env.NV,
            plan_env.NU,
        )
        return plan_env

    geometry = _resolve_geometry(
        execution.model,
        racket_center_site=_R1D_RACKET_CENTER_SITE,
        racket_face_geom=_R1D_RACKET_FACE_GEOM,
        racket_body=_R1D_RACKET_BODY,
        ball_geom=_R1D_BALL_GEOM,
        ball_joint=_R1D_BALL_JOINT,
        flange_body=None,
    )
    logger.info(
        "构造 R1D V12 bundle：joints=%d nq_exec=%d nq_plan=%d nu=%d backend=%s",
        len(profile.active_joint_names),
        execution.NQ,
        planning.NQ,
        execution.NU,
        _resolve_r1d_backend(config),
    )
    return V12RobotBundle(
        robot_id=profile.robot_id,
        joint_names=tuple(profile.active_joint_names),
        execution=execution,
        planning=planning,
        robot_limits=robot_limits,
        init_q=np.asarray(filled.init_q, dtype=np.float64).copy(),
        geometry=geometry,
        protected_contacts=tuple(task.protected_geom_pairs),
        x_wall=XWallSpec(
            mode="body_plane",
            limit=0.0,
            body_names=(_R1D_TORSO_BODY,),
            protected_geom_names=(_R1D_TORSO_GEOM,),
            enabled=False,
            coordinate_frame="torso_local",
        ),
        planning_env_factory=_planning_env_factory,
        backend=_resolve_r1d_backend(config),
        racket=scene.robot.racket,
        robot_model_bundle=scene.robot,
        _qpos_indices=tuple(binding.qpos_indices),
        _qvel_indices=tuple(binding.qvel_indices),
        _ball_qpos_start=int(scene.ball_qpos_start),
        _ball_qvel_start=int(scene.ball_qvel_start),
        hold_kp=np.asarray(filled.kp, dtype=np.float64).copy(),
        hold_kd=np.asarray(filled.kd, dtype=np.float64).copy(),
    )
