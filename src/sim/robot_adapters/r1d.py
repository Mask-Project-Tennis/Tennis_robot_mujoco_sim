"""R1D（Unitree R1-A7-D）V12 装配模块（C1 纯结构搬迁 + S13 单源化）。

职责：
- R1D 场景几何名、临时来球初态与躯干保护对（数值单一来源：
  ``src/robot/constants.py``）；
- ``_resolve_r1d_sim_task`` / ``_resolve_r1d_backend`` / ``_build_r1d_v12_robot``：
  任务解析（含 task 球物理）、后端事实与 bundle 装配（执行/规划模型独立）；
- 有效物理身份（``effective_physics_identity``，每回合计算一次，A-002）与
  dt 四方一致性断言（``assert_r1d_timestep_consistency``，A-101）。

兼容说明：
- 常量按原样搬迁，旧 facade ``src/sim/v12_robot_adapter.py`` 重导出同一对象；
- logger 名称沿用拆分前的 ``src.sim.v12_robot_adapter``，保证日志行为不变；
- ``_R1D_*`` 私有别名保留（与 ``src/robot/constants.py`` 同对象），供旧测试/
  日志/门禁导入，禁止在本模块产生第二份数值。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.robot_limits import RobotLimits
from src.robot.constants import (
    R1D_ESTIMATED_DOF_ARMATURE,
    R1D_ESTIMATED_DOF_DAMPING,
    R1D_RACKET_BODY,
)
from src.robot.racket_profile import load_racket_profile
from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.robot.runtime_parameters import (
    RobotRuntimeParameters,
    load_runtime_parameters,
    resolve_joint_dynamics,
)
from src.sim.configuration.validation import resolve_fixed_serve_initial_state
from src.sim.env_factory import build_r1d_environments
from src.sim.episode.physics import effective_physics_identity
from src.sim.robot_adapters.r1d_envs import (
    apply_r1d_joint_dynamics,
    assert_r1d_timestep_consistency,
    build_r1d_planning_env,
)
from src.sim.robot_adapters.types import (
    SimulationEnv,
    V12RobotBundle,
    XWallSpec,
    _apply_actuator_configuration,
    _resolve_geometry,
)
from src.sim.sim_config import (
    BallPhysicsConfig,
    SimTaskConfig,
    resolve_ball_physics,
)
from src.sim.tennis_scene import TennisSceneBundle

if TYPE_CHECKING:
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.robot.model_binding import ModelBinding
    from src.robot.racket_profile import RacketProfile
    from src.sim.v12_config import ResolvedV12Config

logger = logging.getLogger("src.sim.v12_robot_adapter")


# R1D 场景几何名（与 ``r1d_model_right.xml`` / T2 ``build_tennis_scene`` 一致）
_R1D_BALL_JOINT = "ball_freejoint"
#: R1D 七主动关节估计阻尼（N·m·s/rad，7 主动关节同序）。
#:
#: 单一来源：:data:`src.robot.constants.R1D_ESTIMATED_DOF_DAMPING`；本模块的
#: ``_R1D_*`` 私有别名与 constants **同对象**（旧 facade/测试/门禁导入兼容），
#: 禁止在此产生第二份数值。性质（**estimated / provisional，非 URDF 声明值**）：
#: R1D 官方 URDF 导出模型未声明关节 damping / armature（T2 决定不虚构），
#: 而 RM65 模型 ``src/robot/rm65_model.xml`` 六关节声明了
#: damping=[2.0, 2.0, 1.0, 0.5, 0.3, 0.2]、armature=[0.2, 0.2, 0.1, 0.05,
#: 0.03, 0.02]。力矩模式 iLQR 的解析/有限差分校准与 warm-start JT 控制律
#: 依赖关节速度阻尼，缺失时 R1D 七关节模型在首 plan rollout 内发散
#: （见 T7 诊断 plan_debug_j7cap2 / probe_tcp）。为恢复与 RM65 同口径的
#: 数值 parity，这里按 RM65 同序延展末项，作为**仅 R1D V12 路径生效**的
#: 显式仿真参数注入；不改 URDF/XML 资产，不影响 RM65 与旧 R1D stage3 路径。
_R1D_ESTIMATED_DOF_DAMPING: tuple[float, ...] = R1D_ESTIMATED_DOF_DAMPING

#: R1D 七主动关节估计 armature（kg·m²，7 主动关节同序）。
#: 性质与单一来源同 :data:`_R1D_ESTIMATED_DOF_DAMPING`（estimated / provisional）。
_R1D_ESTIMATED_DOF_ARMATURE: tuple[float, ...] = R1D_ESTIMATED_DOF_ARMATURE

_R1D_BALL_GEOM = "ball"
_R1D_RACKET_FACE_GEOM = "racket_face"
#: R1D 拍 body 名（单一来源：:data:`src.robot.constants.R1D_RACKET_BODY`）。
_R1D_RACKET_BODY: str = R1D_RACKET_BODY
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


def _apply_r1d_joint_dynamics(
    env: SimulationEnv,
    dof_damping: tuple[float, ...] | np.ndarray,
    dof_armature: tuple[float, ...] | np.ndarray,
) -> None:
    """给 R1D 绑定关节注入显式关节阻尼/armature（薄包装，A-001/A-102）。

    实际实现已迁移到共享模块 :func:`src.sim.robot_adapters.r1d_envs.
    apply_r1d_joint_dynamics`（执行/规划/规划工厂三条路径唯一入口）；本函数
    仅保留 r1d 私有命名以兼容旧 caller/测试，参数与行为完全一致。

    Args:
        env: R1D 执行环境或规划环境（须带 ``binding`` 与 ``model``）。
        dof_damping: 与绑定关节同序的阻尼数组。
        dof_armature: 与绑定关节同序的 armature 数组。

    Raises:
        ValueError: 环境缺少 ``binding``，或数组长度/数值非法。
    """
    apply_r1d_joint_dynamics(env, dof_damping, dof_armature)


def _apply_r1d_estimated_joint_dynamics(env: SimulationEnv) -> None:
    """旧命名兼容：按 constants 标称估计值注入关节阻尼/armature。

    数值单一来源为 ``src/robot/constants.py``（estimated / provisional）。
    正式装配路径由 ``build_r1d_env_pair``/``build_r1d_planning_env`` 注入
    runtime 解析值，不再经过本函数；本函数保留仅为旧 facade/测试导入兼容。

    Args:
        env: R1D 执行环境或规划环境（须带 ``binding`` 与 ``model``）。

    Raises:
        ValueError: 环境缺少 ``binding``，或绑定关节数与估计值长度不一致。
    """
    _apply_r1d_joint_dynamics(
        env, _R1D_ESTIMATED_DOF_DAMPING, _R1D_ESTIMATED_DOF_ARMATURE
    )


def _coerce_ball_physics(value: Any) -> BallPhysicsConfig | None:
    """把可能来自产物回放的 dict 球物理参数还原为 ``BallPhysicsConfig``。

    实时解析路径（``resolve_v12_config``）已在配置层构造 ``BallPhysicsConfig``；
    但产物回放经 ``config_from_dict`` 还原配置时，JSON 里只有 dict。此处做一次
    显式类型还原，保证 ``SimTaskConfig`` 的单源校验（C 的
    ``ball_physics`` 字段要求 ``BallPhysicsConfig | None``）对回放路径同样成立。

    Args:
        value: ``BallPhysicsConfig``、原样 dict 或 None。

    Returns:
        ``BallPhysicsConfig`` 或 None。

    Raises:
        ValueError: dict 字段不符合 ``BallPhysicsConfig`` 契约。
    """
    if value is None or isinstance(value, BallPhysicsConfig):
        return value
    if isinstance(value, Mapping):
        return BallPhysicsConfig(**dict(value))
    raise ValueError(
        f"配置字段 ball_physics 类型不受支持：{type(value).__name__}；"
        "期望 BallPhysicsConfig、Mapping 或 None"
    )


def _resolve_r1d_ball_initial_state(
    config: ResolvedV12Config,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 R1D SimTask 来球初态：配置 fixed 优先，否则 provisional。

    ``serve.mode="fixed"`` 时与 World 准备共用同一配置提取点
    （:func:`resolve_fixed_serve_initial_state`），保证模型构造与首帧真实
    安装使用同一份 (p0, v0)，不得在此维护第二份 fixed 解析；非 fixed 保留
    阶段 3 provisional 行为（T5 运行期仍以 serve 覆盖）。

    Args:
        config: resolved V12 配置。

    Returns:
        ``(initial_ball_position, initial_ball_velocity)`` 三维 float64 数组。
    """
    fixed_state = resolve_fixed_serve_initial_state(dict(config.serve_config))
    if fixed_state is not None:
        return fixed_state
    return (
        np.array(_R1D_PROVISIONAL_BALL_POSITION, dtype=np.float64),
        np.array(_R1D_PROVISIONAL_BALL_VELOCITY, dtype=np.float64),
    )


def _resolve_r1d_sim_task(
    config: ResolvedV12Config,
    profile: RobotProfile,
) -> SimTaskConfig:
    """解析 R1D 仿真任务配置（含 task 球物理与拍 body 名单一来源）。

    S6 起 R1D 只有原生 overlay 任务模式：由 resolved 配置合成任务。来球初态
    在 ``serve.mode="fixed"`` 时取配置固定值（与 World 准备同源），否则使用
    阶段 3 的 provisional 数值（T5 运行期以 serve 覆盖）。overlay 路径把
    resolved 配置中的 ``ball_physics``（``configs/r1d_v12.yaml`` 的
    ``physics`` 节解析结果）传给 :class:`SimTaskConfig`，保证场景组装、执行
    环境与规划层使用同一份球物理参数。

    Args:
        config: resolved V12 配置。
        profile: R1D 机器人描述。

    Returns:
        :class:`SimTaskConfig`。
    """
    initial_ball_position, initial_ball_velocity = (
        _resolve_r1d_ball_initial_state(config)
    )
    return SimTaskConfig(
        robot_id=profile.robot_id,
        joint_names=tuple(profile.active_joint_names),
        ball_joint_name=_R1D_BALL_JOINT,
        ball_geom_name=_R1D_BALL_GEOM,
        racket_geom_names=(_R1D_RACKET_FACE_GEOM,),
        protected_geom_pairs=_R1D_RIGHT_PROTECTED_GEOM_PAIRS,
        workspace_center=np.asarray(config.target_center, dtype=np.float64),
        workspace_radius=float(config.workspace_radius),
        initial_ball_position=initial_ball_position,
        initial_ball_velocity=initial_ball_velocity,
        max_steps=_R1D_MAX_STEPS,
        actuator_mode=str(config.actuator_mode),
        solver_config=dict(config.solver_config),
        mpc_config=dict(config.mpc_config),
        cost_config=dict(config.cost_config),
        # A-101/A-103：球物理与拍 body 名单一来源（task 字段）；回放路径的
        # JSON dict 在此还原为 BallPhysicsConfig。
        ball_physics=_coerce_ball_physics(config.ball_physics),
        racket_body_name=_R1D_RACKET_BODY,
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


def _resolve_r1d_feedforward(config: ResolvedV12Config) -> bool:
    """解析 R1D 前馈开关，保持旧 ``_apply_actuator_configuration`` 语义。

    ``config.feedforward`` 为 None 时旧行为按 True 处理（位置模式默认启用
    重力/科氏力前馈），这里显式还原该默认值，避免两条构造路径分叉。

    Args:
        config: resolved V12 配置。

    Returns:
        前馈开关布尔值。
    """
    return True if config.feedforward is None else bool(config.feedforward)


def _build_r1d_v12_robot(config: ResolvedV12Config) -> V12RobotBundle:
    """构造 R1D 的 V12 机器人事实（七关节按名绑定 + 独立规划环境）。

    Args:
        config: resolved V12 配置（``robot_id == "unitree_r1d"``）。

    Returns:
        :class:`V12RobotBundle`（含 ``physics_identity`` 与 ``ball_physics``）。

    Raises:
        ValueError: 强制 cpp 后端、缺少 profile/runtime 路径、非右臂注册表，
            或 dt 四方一致性/几何契约校验失败。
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
    # A-001/A-101：关节动力学与球物理单一来源解析（runtime / task；缺节回退
    # constants 标称值并 warning）。环境对构建内部使用同一解析结果注入。
    joint_dynamics = resolve_joint_dynamics(parameters)
    ball_physics = resolve_ball_physics(task)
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
    # A-001：关节阻尼/armature 已由共享入口按 runtime ``joint_dynamics`` 注入
    # （缺失时回退 constants 并 warning）；这里不再二次注入标称常量。
    logger.info(
        "R1D 关节动力学来源=%s（damping=%s armature=%s，estimated/provisional）",
        joint_dynamics.source,
        list(np.asarray(joint_dynamics.dof_damping, dtype=np.float64)),
        list(np.asarray(joint_dynamics.dof_armature, dtype=np.float64)),
    )
    # A-101：dt 四方一致性（config.dt / runtime.dt / 两模型 opt.timestep，
    # 1e-12 判据），防止配置时间步与模型编译时间步漂移。
    assert_r1d_timestep_consistency(
        float(config.dt),
        float(parameters.dt),
        execution.model,
        planning.model,
    )
    robot_limits = RobotLimits.from_runtime_parameters(
        filled,
        execution.control_range,
    )
    binding: ModelBinding = execution.binding
    feedforward = _resolve_r1d_feedforward(config)

    def _planning_env_factory() -> RobotEnv:
        """构造独立 R1D 规划环境（同一 runtime/task/球初态来源）。"""
        plan_env = build_r1d_planning_env(
            profile,
            parameters,
            task,
            joint_dynamics=joint_dynamics,
            actuator_mode=str(config.actuator_mode),
            kp=config.kp,
            kd=config.kd,
            feedforward=feedforward,
            racket_profile=racket_profile,
        )
        logger.info(
            "R1D planning_env_factory 创建独立规划环境：nq=%d nv=%d nu=%d"
            "（关节动力学来源=%s）",
            plan_env.NQ,
            plan_env.NV,
            plan_env.NU,
            joint_dynamics.source,
        )
        return plan_env

    # A-104：拍 body 名来自 task（缺省 constants.R1D_RACKET_BODY），几何契约
    # 校验（TCP site 属拍体、拍面 geom 属拍体子树、初始位形距离容差）。
    racket_body = task.racket_body_name or _R1D_RACKET_BODY
    geometry = _resolve_geometry(
        execution.model,
        racket_center_site=_R1D_RACKET_CENTER_SITE,
        racket_face_geom=_R1D_RACKET_FACE_GEOM,
        racket_body=racket_body,
        ball_geom=_R1D_BALL_GEOM,
        ball_joint=_R1D_BALL_JOINT,
        flange_body=None,
        face_tolerance_m=0.05,
    )
    # A-002：有效物理身份每回合计算一次；规划/执行 parity 不满足时抛
    # ValueError（在哈希之前），保证产物中的身份与真实物理一致。
    physics_identity = effective_physics_identity(
        execution_model=execution.model,
        planning_model=planning.model,
        ball_physics=ball_physics,
    )
    logger.info(
        "构造 R1D V12 bundle：joints=%d nq_exec=%d nq_plan=%d nu=%d backend=%s "
        "physics_identity=%s ball_physics=%s",
        len(profile.active_joint_names),
        execution.NQ,
        planning.NQ,
        execution.NU,
        _resolve_r1d_backend(config),
        physics_identity.get("hash"),
        ball_physics.source,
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
        physics_identity=physics_identity,
        ball_physics=ball_physics,
    )
