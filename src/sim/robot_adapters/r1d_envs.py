"""R1D 执行/规划环境统一构建与一致性断言（S13 C 任务）。

职责（design §3.1 C / §4.1 dt / §4.2 A-102 / §4.3 A-103）：
- :func:`build_r1d_env_pair`：单一入口构建执行环境（带球场景
  ``ProfileSimEnv``）与规划副本（裸模型 ``ProfilePlanningEnv``），统一
  装配执行器模式、注入关节阻尼/armature、写入两侧球初态，返回前做环境
  parity 断言；
- :func:`build_r1d_planning_env`：只构建规划环境（供 ``r1d.py`` 的
  ``_planning_env_factory`` 复用，D 任务接入）；
- :func:`apply_r1d_joint_dynamics`：七主动关节估计阻尼/armature 注入
  （从 ``r1d.py`` 迁出的唯一实现，旧私有函数保留为薄 wrapper）；
- :func:`assert_r1d_env_parity`：执行/规划环境的关节动力学、执行器参数、
  时间步/积分器逐项一致（不一致抛 ``ValueError``）；
- :func:`assert_r1d_timestep_consistency`：config.dt / runtime.dt /
  执行模型 / 规划模型时间步 1e-12 一致（由 ``r1d.py`` 构建链在载入
  runtime 与两环境后调用）。

边界：本模块只组装模型与内存参数，不读 YAML、不启动仿真/物理步、不写
文件；执行/规划两侧 model 与 data 始终是独立编译实例。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
from numpy.typing import NDArray

from src.ilqt.profile_planning_env import ProfilePlanningEnv
from src.robot.model_factory import RobotModelBundle, load_robot_model
from src.robot.racket_profile import RacketProfile
from src.robot.robot_profile import RobotProfile
from src.robot.runtime_parameters import (
    JointDynamicsConfig,
    RobotRuntimeParameters,
    resolve_joint_dynamics,
)
from src.sim.profile_sim_env import ProfileSimEnv
from src.sim.robot_adapters.types import SimulationEnv, _broadcast_gain
from src.sim.sim_config import (
    BallPhysicsConfig,
    SimTaskConfig,
    resolve_ball_physics,
)
from src.sim.tennis_scene import TennisSceneBundle
from src.utils.mujoco_model_state import refresh_model_constants

logger = logging.getLogger(__name__)

Array = NDArray[np.float64]

#: 时间步/数组一致性默认容差（与 V12 硬验收的 1e-12 判据一致）
TIMESTEP_ATOL = 1e-12


@dataclass(frozen=True)
class R1DActuatorSettings:
    """R1D 执行器配置（从 ``ResolvedV12Config`` 解耦的显式事实）。

    Attributes:
        mode: ``"torque"`` 或 ``"position"``。
        kp: position 模式比例增益（已广播为 ``(NU,)``）；torque 模式为 None。
        kd: position 模式速度增益（已广播为 ``(NU,)``）；torque 模式为 None。
        feedforward: 前馈开关；None 表示不显式调用 ``configure_feedforward``
            （保持构造默认，避免改变环境工厂既有行为）。
    """

    mode: Literal["torque", "position"]
    kp: Array | None = None
    kd: Array | None = None
    feedforward: bool | None = None


def resolve_r1d_actuator_settings(
    runtime_parameters: RobotRuntimeParameters,
    task_parameters: SimTaskConfig,
    *,
    mode: str | None = None,
    kp: Array | None = None,
    kd: Array | None = None,
    feedforward: bool | None = None,
) -> R1DActuatorSettings:
    """解析 R1D 执行器配置（模式来自 task，增益缺省回退 runtime）。

    Args:
        runtime_parameters: 运行参数（position 模式的 kp/kd 回退来源）。
        task_parameters: 仿真任务配置（actuator_mode 来源）。
        mode: 显式覆盖执行器模式；None 时取 ``task_parameters.actuator_mode``。
        kp: 显式比例增益（标量/长度 1/长度 nu）；None 时回退 runtime kp。
        kd: 显式速度增益；None 时回退 runtime kd。
        feedforward: 前馈开关；None 表示保持环境构造默认。

    Returns:
        解析后的执行器配置（position 模式下 kp/kd 已广播为数组）。

    Raises:
        ValueError: 模式非法，或 position 模式缺少 kp/kd。
    """
    raw_mode = str(task_parameters.actuator_mode if mode is None else mode)
    if raw_mode == "torque":
        return R1DActuatorSettings(mode="torque", feedforward=feedforward)
    if raw_mode != "position":
        raise ValueError(
            f"未知 actuator_mode={raw_mode!r}，只支持 'torque' / 'position'"
        )
    kp_source = kp if kp is not None else runtime_parameters.kp
    kd_source = kd if kd is not None else runtime_parameters.kd
    if kp_source is None or kd_source is None:
        raise ValueError(
            "position 模式必须提供 kp/kd：显式参数缺失时需由 runtime 参数"
            "（kp/kd）回退；未知增益不得进入 R1D 环境构建"
        )
    # 广播目标维数在 apply 时按 env.NU 决定；此处先规整为 (1,) 或 (NU,)
    kp_arr = _as_gain_array(kp_source, "kp")
    kd_arr = _as_gain_array(kd_source, "kd")
    return R1DActuatorSettings(
        mode="position", kp=kp_arr, kd=kd_arr, feedforward=feedforward
    )


def apply_r1d_actuator_settings(
    env: SimulationEnv | ProfilePlanningEnv, settings: R1DActuatorSettings
) -> None:
    """把执行器配置写入环境（torque/position 两分支同源）。

    Args:
        env: 目标执行/规划环境。
        settings: 已解析的执行器配置。

    Raises:
        ValueError: position 模式缺少 kp/kd 或增益长度/数值非法。
    """
    if settings.mode == "torque":
        env.configure_actuator_mode("torque")
        return
    if settings.kp is None or settings.kd is None:
        raise ValueError(
            "position 模式写入前必须提供 kp/kd（R1DActuatorSettings 不完整）"
        )
    kp = _broadcast_gain(settings.kp, int(env.NU), "kp")
    kd = _broadcast_gain(settings.kd, int(env.NU), "kd")
    env.configure_actuator_mode("position", kp, kd)
    if settings.feedforward is not None:
        env.configure_feedforward(bool(settings.feedforward))


def apply_r1d_joint_dynamics(
    env: SimulationEnv | ProfilePlanningEnv,
    dof_damping: Sequence[float] | Array,
    dof_armature: Sequence[float] | Array,
) -> None:
    """给 R1D 绑定关节注入关节阻尼/armature（内存模型，不写回资产）。

    数值为 estimated / provisional（URDF 未声明），由
    :func:`resolve_joint_dynamics` 或显式 runtime ``joint_dynamics`` 节提供。
    注入完成后调用 ``refresh_model_constants`` 刷新 ``mj_setConst`` 派生
    常量（``dof_M0`` / ``dof_invweight0`` / ``body_subtreemass`` /
    ``body_invweight0``）恰好一次：该函数只建 scratch ``MjData`` 计算，
    不改注入数值、不重建环境、不推进物理步、不触碰 live ``MjData``。

    Args:
        env: R1D 执行环境或规划环境（须带 ``binding`` 与 ``model``）。
        dof_damping: 与绑定关节同序的阻尼数组（长度 = 绑定关节数）。
        dof_armature: 与绑定关节同序的 armature 数组。

    Raises:
        ValueError: 环境缺少 ``binding``、长度与绑定关节数不一致，或
            damping/armature 含非有限非正值。
    """
    binding = getattr(env, "binding", None)
    if binding is None:
        raise ValueError(
            "R1D 环境缺少 binding，无法注入关节阻尼/armature（数值 parity）"
        )
    joint_ids = [int(joint_id) for joint_id in binding.joint_ids]
    damping = _as_dynamics_array(dof_damping, "dof_damping")
    armature = _as_dynamics_array(dof_armature, "dof_armature")
    if len(joint_ids) != len(damping) or len(joint_ids) != len(armature):
        raise ValueError(
            "R1D 关节数不匹配：dof_damping/dof_armature 长度 "
            f"{len(damping)}/{len(armature)} 与绑定关节数 {len(joint_ids)} "
            "不一致"
        )
    for index, joint_id in enumerate(joint_ids):
        dof = int(env.model.jnt_dofadr[joint_id])
        env.model.dof_damping[dof] = float(damping[index])
        env.model.dof_armature[dof] = float(armature[index])
    # 成组赋值完成后刷新派生常量（mj_setConst）一次，保证
    # dof_M0/dof_invweight0/body_subtreemass/body_invweight0 与注入值自洽。
    refresh_model_constants(env.model)


def build_r1d_planning_env(
    profile: RobotProfile,
    parameters: RobotRuntimeParameters,
    task_parameters: SimTaskConfig,
    *,
    joint_dynamics: JointDynamicsConfig | None = None,
    actuator_mode: str | None = None,
    kp: Array | None = None,
    kd: Array | None = None,
    feedforward: bool | None = None,
    racket_profile: RacketProfile | None = None,
    set_ball_state: bool = True,
    ball_physics: BallPhysicsConfig | None = None,
) -> ProfilePlanningEnv:
    """构建独立 R1D 规划环境（裸模型 + 执行器配置 + 动力学注入 + 球初态）。

    供 ``r1d.py`` 的 ``_planning_env_factory`` 复用：与执行环境共享同一
    runtime/task/球初态来源，但 model/data 为全新独立编译实例。

    Args:
        profile: 机器人描述（R1D 单侧）。
        parameters: 运行参数。
        task_parameters: 仿真任务配置（球初位/初速来源）。
        joint_dynamics: 关节动力学配置；None 时由
            :func:`resolve_joint_dynamics` 从 runtime 解析（缺节回退
            constants 并 warning）。
        actuator_mode: 执行器模式覆盖；None 取 task.actuator_mode。
        kp: position 模式比例增益覆盖；None 回退 runtime kp。
        kd: position 模式速度增益覆盖；None 回退 runtime kd。
        feedforward: 前馈开关覆盖；None 保持构造默认。
        racket_profile: 可选球拍档案（与执行场景保持同一拍模型）。
        set_ball_state: True 时把 task 球初态写入规划虚拟球 reset 基准
            （A-103：规划虚拟球初态与执行物理球一致）。
        ball_physics: 显式球物理配置；None 时按 task 解析
            （``resolve_ball_physics``，缺省回落 constants）。R1-09 要求
            规划侧 ``BallPredictor`` 与执行侧/主规划环境使用同一份解析值。

    Returns:
        装配完成的 ProfilePlanningEnv（nq=nv=nu=裸模型维数）。

    Raises:
        ValueError: 模型组装/执行器配置/动力学注入失败。
    """
    bare_bundle = load_robot_model(
        profile, parameters, racket_profile=racket_profile
    )
    # R1-09：规划侧预测器与执行侧使用同一份任务解析球物理（缺省回落
    # constants）；显式传入优先，便于调用方复用已解析事实。
    effective_ball = (
        ball_physics
        if ball_physics is not None
        else resolve_ball_physics(task_parameters)
    )
    planning_env = ProfilePlanningEnv(
        bare_bundle, ball_physics=effective_ball
    )
    dynamics = (
        joint_dynamics
        if joint_dynamics is not None
        else resolve_joint_dynamics(parameters)
    )
    apply_r1d_joint_dynamics(
        planning_env, dynamics.dof_damping, dynamics.dof_armature
    )
    settings = resolve_r1d_actuator_settings(
        parameters,
        task_parameters,
        mode=actuator_mode,
        kp=kp,
        kd=kd,
        feedforward=feedforward,
    )
    apply_r1d_actuator_settings(planning_env, settings)
    if set_ball_state:
        planning_env.set_initial_ball_state(
            task_parameters.initial_ball_position,
            task_parameters.initial_ball_velocity,
        )
    logger.info(
        "R1D 规划环境构建完成: nq=%d nv=%d nu=%d 模式=%s "
        "关节动力学来源=%s 球初态=%s",
        planning_env.NQ,
        planning_env.NV,
        planning_env.NU,
        settings.mode,
        dynamics.source,
        "task" if set_ball_state else "zeros",
    )
    return planning_env


def build_r1d_env_pair(
    scene_model: TennisSceneBundle,
    *,
    runtime_parameters: RobotRuntimeParameters,
    task_parameters: SimTaskConfig,
    joint_dynamics: JointDynamicsConfig | None = None,
    ball_physics: BallPhysicsConfig | None = None,
    actuator_mode: str | None = None,
    kp: Array | None = None,
    kd: Array | None = None,
    feedforward: bool | None = None,
    racket_profile: RacketProfile | None = None,
    planning_model: RobotModelBundle | None = None,
    validate_parity: bool = True,
    atol: float = TIMESTEP_ATOL,
) -> tuple[ProfileSimEnv, ProfilePlanningEnv]:
    """统一构建 R1D 执行/规划环境对（单入口，避免两条路径行为分叉）。

    执行环境 = 带球场景 ``ProfileSimEnv``（物理球 + 保护碰撞）；规划环境 =
    裸模型 ``ProfilePlanningEnv``（解析虚拟球，独立 model/data）。两侧统一：
    执行器模式（task/显式覆盖）、关节阻尼/armature（runtime
    ``joint_dynamics`` 或 constants 回退）、球初态（task 球初位/初速，A-103
    规划虚拟球同源）。返回前默认调用 :func:`assert_r1d_env_parity`。

    Args:
        scene_model: 已组装的带球场景（``build_tennis_scene`` 产物）。
        runtime_parameters: 运行参数（执行器增益回退、关节动力学解析）。
        task_parameters: 仿真任务配置（执行器模式、球初态）。
        joint_dynamics: 关节动力学配置；None 时从 runtime 解析（缺节回退
            constants 并 warning）。
        ball_physics: 显式球物理配置；None 时取 ``scene_model.ball_physics``。
            给出时必须与场景组装结果逐字段相同（单一来源校验）。
        actuator_mode: 执行器模式覆盖；None 取 task.actuator_mode。
        kp: position 模式比例增益覆盖；None 回退 runtime kp。
        kd: position 模式速度增益覆盖；None 回退 runtime kd。
        feedforward: 前馈开关覆盖；None 保持构造默认。
        racket_profile: 可选球拍档案（构建规划裸模型时与执行场景同源）。
        planning_model: 可选预构建规划裸模型；None 时本函数加载
            （``load_robot_model``）。
        validate_parity: True 时返回前断言执行/规划环境参数一致。
        atol: parity 断言容差（默认 1e-12）。

    Returns:
        ``(execution_env, planning_env)``。

    Raises:
        ValueError: 球物理与场景不一致、执行器/动力学配置非法、模型组装
            失败，或 parity 断言不通过。
    """
    effective_ball = (
        scene_model.ball_physics if ball_physics is None else ball_physics
    )
    if effective_ball != scene_model.ball_physics:
        raise ValueError(
            "球物理参数与场景组装结果不一致：显式 ball_physics="
            f"{effective_ball}，scene.ball_physics={scene_model.ball_physics}"
            "（球物理必须单一来源，禁止两套数值）"
        )

    execution_env = ProfileSimEnv(scene_model)
    dynamics = (
        joint_dynamics
        if joint_dynamics is not None
        else resolve_joint_dynamics(runtime_parameters)
    )
    apply_r1d_joint_dynamics(
        execution_env, dynamics.dof_damping, dynamics.dof_armature
    )

    if planning_model is None:
        planning_model = load_robot_model(
            scene_model.robot.profile,
            runtime_parameters,
            racket_profile=racket_profile,
        )
    # R1-09：规划侧预测器使用与执行侧同一份解析球物理（effective_ball）。
    planning_env = ProfilePlanningEnv(
        planning_model, ball_physics=effective_ball
    )
    apply_r1d_joint_dynamics(
        planning_env, dynamics.dof_damping, dynamics.dof_armature
    )

    settings = resolve_r1d_actuator_settings(
        runtime_parameters,
        task_parameters,
        mode=actuator_mode,
        kp=kp,
        kd=kd,
        feedforward=feedforward,
    )
    apply_r1d_actuator_settings(execution_env, settings)
    apply_r1d_actuator_settings(planning_env, settings)

    # A-103：两侧球初态同源（执行=物理球 reset 基准，规划=虚拟球 reset 基准）
    execution_env.set_initial_ball_state(
        task_parameters.initial_ball_position,
        task_parameters.initial_ball_velocity,
    )
    planning_env.set_initial_ball_state(
        task_parameters.initial_ball_position,
        task_parameters.initial_ball_velocity,
    )

    if validate_parity:
        assert_r1d_env_parity(execution_env, planning_env, atol=atol)

    logger.info(
        "R1D 执行/规划环境对构建完成: exec(nq=%d nv=%d nu=%d) "
        "plan(nq=%d nv=%d nu=%d) 模式=%s 关节动力学来源=%s "
        "球物理来源=%s（dt=%.6f）",
        execution_env.NQ,
        execution_env.NV,
        execution_env.NU,
        planning_env.NQ,
        planning_env.NV,
        planning_env.NU,
        settings.mode,
        dynamics.source,
        scene_model.ball_physics.source,
        float(execution_env.dt),
    )
    return execution_env, planning_env


def assert_r1d_env_parity(
    execution_env: SimulationEnv,
    planning_env: SimulationEnv | ProfilePlanningEnv,
    *,
    atol: float = TIMESTEP_ATOL,
) -> None:
    """断言执行/规划环境的关节动力学、执行器参数与时间步逐项一致。

    比较项（design §3.1 C）：
    - 绑定关节 ``dof_damping`` / ``dof_armature``（按 qvel 地址取，允许
      两模型整体布局不同，如执行模型多出球 free joint）；
    - 执行器 ``gainprm`` / ``biasprm`` / ``biastype`` / ``ctrlrange`` /
      ``forcerange`` / ``gear``（按 actuator_ids 取）；
    - ``opt.timestep`` 与 ``opt.integrator``。

    Args:
        execution_env: 执行环境（带球）。
        planning_env: 规划环境（裸模型）。
        atol: 数值比较绝对容差（默认 1e-12）。

    Raises:
        ValueError: 任一参数不一致（错误文本含字段名与最大偏差）。
    """
    exec_binding = getattr(execution_env, "binding", None)
    plan_binding = getattr(planning_env, "binding", None)
    if exec_binding is None or plan_binding is None:
        raise ValueError(
            "R1D 环境 parity 断言需要 binding：执行/规划环境至少一侧缺少"
            " binding"
        )
    exec_joint_ids = [int(joint_id) for joint_id in exec_binding.joint_ids]
    plan_joint_ids = [int(joint_id) for joint_id in plan_binding.joint_ids]
    if len(exec_joint_ids) != len(plan_joint_ids):
        raise ValueError(
            "R1D 执行/规划环境绑定关节数不一致："
            f"exec={len(exec_joint_ids)}, planning={len(plan_joint_ids)}"
        )
    exec_dofs = np.array(
        [int(execution_env.model.jnt_dofadr[jid]) for jid in exec_joint_ids],
        dtype=np.int64,
    )
    plan_dofs = np.array(
        [int(planning_env.model.jnt_dofadr[jid]) for jid in plan_joint_ids],
        dtype=np.int64,
    )
    _assert_allclose(
        "dof_damping",
        execution_env.model.dof_damping[exec_dofs],
        planning_env.model.dof_damping[plan_dofs],
        atol,
    )
    _assert_allclose(
        "dof_armature",
        execution_env.model.dof_armature[exec_dofs],
        planning_env.model.dof_armature[plan_dofs],
        atol,
    )

    exec_actuator_ids = [int(actuator_id) for actuator_id in exec_binding.actuator_ids]
    plan_actuator_ids = [
        int(actuator_id) for actuator_id in plan_binding.actuator_ids
    ]
    if len(exec_actuator_ids) != len(plan_actuator_ids):
        raise ValueError(
            "R1D 执行/规划环境绑定执行器数不一致："
            f"exec={len(exec_actuator_ids)}, planning={len(plan_actuator_ids)}"
        )
    exec_aids = np.array(exec_actuator_ids, dtype=np.int64)
    plan_aids = np.array(plan_actuator_ids, dtype=np.int64)
    for field in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gear",
    ):
        _assert_allclose(
            field,
            getattr(execution_env.model, field)[exec_aids],
            getattr(planning_env.model, field)[plan_aids],
            atol,
        )
    _assert_equal_int(
        "actuator_biastype",
        execution_env.model.actuator_biastype[exec_aids],
        planning_env.model.actuator_biastype[plan_aids],
    )

    _assert_allclose(
        "opt.timestep",
        np.array([float(execution_env.model.opt.timestep)]),
        np.array([float(planning_env.model.opt.timestep)]),
        atol,
    )
    _assert_equal_int(
        "opt.integrator",
        np.array([int(execution_env.model.opt.integrator)]),
        np.array([int(planning_env.model.opt.integrator)]),
    )


def assert_r1d_timestep_consistency(
    config_dt: float,
    runtime_dt: float,
    execution_model: mujoco.MjModel,
    planning_model: mujoco.MjModel,
    *,
    atol: float = TIMESTEP_ATOL,
) -> None:
    """断言 R1D 时间步四方一致：config.dt / runtime.dt / 两模型 opt.timestep。

    由 ``r1d.py`` 构建链在载入 runtime 与两环境后调用（design §4.1），
    防止配置时间步与模型编译时间步漂移（1e-12 判据）。

    Args:
        config_dt: resolved 配置时间步（s）。
        runtime_dt: runtime 参数时间步（s）。
        execution_model: 执行环境 MuJoCo 模型。
        planning_model: 规划环境 MuJoCo 模型。
        atol: 绝对容差（默认 1e-12）。

    Raises:
        ValueError: 四个时间步不一致（错误文本列出全部实际值）。
    """
    values = {
        "config.dt": _as_finite_scalar(config_dt, "config.dt"),
        "runtime.dt": _as_finite_scalar(runtime_dt, "runtime.dt"),
        "execution.model.opt.timestep": _as_finite_scalar(
            execution_model.opt.timestep, "execution.model.opt.timestep"
        ),
        "planning.model.opt.timestep": _as_finite_scalar(
            planning_model.opt.timestep, "planning.model.opt.timestep"
        ),
    }
    reference = values["config.dt"]
    deviations = {
        name: abs(value - reference) for name, value in values.items()
    }
    if max(deviations.values()) > atol:
        summary = "，".join(
            f"{name}={value:.17g}" for name, value in values.items()
        )
        raise ValueError(
            f"R1D dt 身份不一致：{summary}"
            f"（配置/模型时间步必须一致，atol={atol:.1e}）"
        )


# ---------------------------------------------------------------- 内部辅助


def _as_finite_scalar(value: object, name: str) -> float:
    """把对象转为有限 float（bool/非数值类型抛 TypeError，NaN/Inf 抛 ValueError）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{name} 必须是数值标量，收到 {type(value).__name__}")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} 含非有限值：{value!r}")
    return result


def _as_gain_array(value: object, name: str) -> Array:
    """把增益规整为有限 float64 一维数组（标量视为长度 1）。"""
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} 不能为空")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含非有限值：{array.tolist()}")
    return array


def _as_dynamics_array(
    value: Sequence[float] | Array, name: str
) -> Array:
    """把关节动力学数组规整为有限、严格正的 float64 一维数组。"""
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} 不能为空")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含非有限值：{array.tolist()}")
    if not np.all(array > 0.0):
        raise ValueError(f"{name} 必须严格为正：{array.tolist()}")
    return array


def _assert_allclose(field: str, actual: Array, expected: Array, atol: float) -> None:
    """断言两数组逐项接近，否则抛带字段名与偏差的 ValueError。"""
    actual_arr = np.asarray(actual, dtype=np.float64)
    expected_arr = np.asarray(expected, dtype=np.float64)
    if actual_arr.shape != expected_arr.shape:
        raise ValueError(
            f"R1D 执行/规划环境参数不一致：{field} 形状不同 "
            f"（exec={actual_arr.shape}, planning={expected_arr.shape}）"
        )
    difference = np.abs(actual_arr - expected_arr)
    max_diff = float(difference.max()) if difference.size else 0.0
    if not np.all(difference <= atol):
        raise ValueError(
            f"R1D 执行/规划环境参数不一致：{field} max|Δ|={max_diff:.3e} "
            f"（atol={atol:.1e}）"
        )


def _assert_equal_int(field: str, actual: Array, expected: Array) -> None:
    """断言两整数数组逐项相等，否则抛带字段名的 ValueError。"""
    actual_arr = np.asarray(actual).astype(np.int64)
    expected_arr = np.asarray(expected).astype(np.int64)
    difference = np.abs(actual_arr - expected_arr)
    if difference.size and difference.max() != 0:
        raise ValueError(
            f"R1D 执行/规划环境参数不一致：{field} 不相等 "
            f"（exec={actual_arr.tolist()}, planning={expected_arr.tolist()}）"
        )
