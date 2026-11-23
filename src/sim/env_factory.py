"""R1D 环境工厂 — 带球执行环境 + 规划副本（阶段 3 · Task 3.4）。

职责（施工计划 §共享接口契约 RobotEnvironments 条目）：
- ``RobotEnvironments``：冻结 dataclass，``execution: ProfileSimEnv``（带
  物理球执行环境）+ ``planning: BoundRobotEnv``（规划副本，实际交付
  ``ProfilePlanningEnv`` —— 绑定 BallPredictor 球预测适配层）；
- ``build_r1d_environments(profile, parameters, task)``：分别构造执行与
  规划模型 —— 执行 = 3.2 带球场景（球物理 + 保护碰撞），规划 = 阶段 2
  裸模型（无球、无显式 pair、几何掩码全 0：禁用球接触、不承担真实碰撞
  判定）。两侧 model 与 data 均为独立编译实例，互不共享可变状态。

预检复用说明：3.1 的 ``validate_simulation_inputs`` 每次调用会加载一次
裸模型；本工厂组装带球场景时已获得回填限位后的同源参数，故直接调用
``validate_runtime_parameters(purpose="simulation")`` 复刻同一仿真预检
（身份/关节序校验由 ``build_tennis_scene`` 承担），避免双重加载。

执行器与关节动力学同步（S13）：两环境由 ``build_r1d_env_pair`` 统一配置
——位置模式同步 ``configure_actuator_mode("position", kp, kd)``（增益取
runtime kp/kd，3.1 预检保证完整）、torque 模式显式 torque、runtime
``joint_dynamics`` 注入 ``dof_damping``/``dof_armature``（缺节回退
constants），返回前执行/规划数组 parity 断言。

球初态（S13，A-103）：task 球初态同时写入 execution 物理球与 planning
虚拟球的 reset 基准（``set_initial_ball_state`` 双侧同源），reset 可重现
发球初态。球预测复用 ``BallPredictor``，绑定在 planning 侧（与 execution
物理球存储分离）。

时间步（S13）：runtime ``dt`` 与两模型 ``opt.timestep`` 在本工厂内做二方
断言（1e-12）；四方一致性（含 config.dt）由 ``r1d.py`` 构建链调用
``assert_r1d_timestep_consistency`` 完成。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from src.robot.racket_profile import RacketProfile
from src.robot.robot_profile import RobotProfile
from src.robot.runtime_parameters import (
    RobotRuntimeParameters,
    validate_runtime_parameters,
)
from src.sim.bound_robot_env import BoundRobotEnv
from src.sim.profile_sim_env import ProfileSimEnv
from src.sim.sim_config import SimTaskConfig
from src.sim.tennis_scene import build_tennis_scene

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RobotEnvironments:
    """R1D 仿真环境对 — 带球执行环境 + 规划副本。

    Attributes:
        execution: 带物理球的执行环境（球由 MuJoCo 推进；球—拍接触经
            pair_margin 单独控制通道开关）。
        planning: 规划副本环境（裸模型，无球物理/无碰撞判定；实际类型
            为 ``ProfilePlanningEnv``，绑定解析球预测适配层）。
    """

    execution: ProfileSimEnv
    planning: BoundRobotEnv


def build_r1d_environments(
    profile: RobotProfile,
    parameters: RobotRuntimeParameters,
    task: SimTaskConfig,
    *,
    racket_profile: RacketProfile | None = None,
) -> RobotEnvironments:
    """构造 R1D 执行 + 规划环境对（模型/data 独立，预检严格）。

    流程：
    1. ``build_tennis_scene`` 组装带球场景（内含 task/profile 身份与
       关节序校验、带球形状校验、q 限位回填）；
    2. 仿真完整性预检：``validate_runtime_parameters(purpose="simulation")``
       （复用场景回填后的同源参数，不二次加载模型）+ 位置模式 kp/kd
       完整性（同 3.1 规则）；
    3. ``build_r1d_env_pair`` 统一构建执行/规划环境对：载入规划裸模型、
       同步执行器配置（task 模式 + runtime/显式 kp/kd）、注入 runtime
       ``joint_dynamics``（缺节回退 constants）、写入两侧 task 球初态，
       并在返回前做环境 parity 断言；
    4. 二方 dt 校验：``parameters.dt`` 与两模型 ``opt.timestep`` 一致
       （四方断言 ``config.dt`` 由 ``r1d.py`` 构建链调用
       ``assert_r1d_timestep_consistency`` 完成）。

    Args:
        profile: 机器人描述（robot_id 须为 unitree_r1d，侧别经 model_path
            显式表达）。
        parameters: 仿真运行参数（q_lower/q_upper 通常为 None，由模型回填）。
        task: 仿真任务配置（球初态/执行器模式/几何名称来源）。
        racket_profile: T4 新增 keyword-only。V12 球拍档案（T1
            ``RacketProfile``）；None 时保持 T2 旧语义（runtime 里的
            legacy ``racket_*`` 字段生效）。非 None 时同时传给带球场景
            组装与裸规划模型组装，保证执行/规划两侧球拍几何与质量一致。

    Returns:
        环境对（execution/planning 的 model 与 data 均不共享可变实例）。

    Raises:
        ValueError: 身份/关节序不一致、场景组装失败、仿真完整性预检
            失败，或位置模式缺 kp/kd（不隐式补默认值）。
    """
    # 1. 带球场景（身份校验 + 限位回填内含；每次调用独立编译模型）
    scene = build_tennis_scene(
        profile, parameters, task, racket_profile=racket_profile
    )

    # 2. 仿真完整性预检（scene.robot.parameters 已从 jnt_range 回填；
    #    与 validate_simulation_inputs 同规则，但不二次加载模型）
    filled = scene.robot.parameters
    validate_runtime_parameters(filled, profile, purpose="simulation")
    if task.actuator_mode == "position":
        missing = [
            field
            for field in ("kp", "kd")
            if getattr(filled, field) is None
        ]
        if missing:
            context = f"robot_id: {profile.robot_id}，来源: {filled.source}"
            raise ValueError(
                f"字段 {'/'.join(missing)} position 模式需要完整 kp/kd "
                f"仿真 PD 增益，当前为 None（不得隐式补默认值）（{context}）"
            )

    # 3. 统一构建执行/规划环境对（S13 单一入口）：内含规划裸模型载入、
    #    执行器配置、关节阻尼/armature 注入、两侧球初态与 parity 断言。
    #    joint_dynamics 显式传 None → 由 runtime joint_dynamics 节解析
    #    （缺节回退 constants 并 warning）；球物理必须与场景组装同源。
    # 延迟导入：robot_adapters 包 __init__ 导入 r1d.py 时会反向导入本模块，
    # 顶层导入 r1d_envs 会形成循环导入。
    from src.sim.robot_adapters.r1d_envs import (
        TIMESTEP_ATOL,
        build_r1d_env_pair,
    )

    execution, planning = build_r1d_env_pair(
        scene,
        runtime_parameters=parameters,
        task_parameters=task,
        joint_dynamics=None,
        ball_physics=scene.ball_physics,
        actuator_mode=task.actuator_mode,
        kp=filled.kp,
        kd=filled.kd,
        racket_profile=racket_profile,
    )

    # 4. 二方 dt 校验：runtime dt 必须与两模型编译时间步一致（1e-12）。
    #    config.dt 的四方一致性由 r1d.py 构建链调用
    #    assert_r1d_timestep_consistency 负责（此处无 resolved 配置）。
    runtime_dt = float(parameters.dt)
    for label, model in (
        ("execution", execution.model),
        ("planning", planning.model),
    ):
        model_dt = float(model.opt.timestep)
        if abs(model_dt - runtime_dt) > TIMESTEP_ATOL:
            raise ValueError(
                f"R1D dt 不一致：runtime.dt={runtime_dt!r} 与 "
                f"{label}.model.opt.timestep={model_dt!r} 不等"
                "（配置/模型时间步必须一致）"
            )

    logger.info(
        "R1D 环境对构造完成: execution(带球 nq=%d) + planning(裸 nq=%d) "
        "模式=%s 球初态=%s 球拍=%s（robot_id: %s）",
        execution.model.nq,
        planning.model.nq,
        task.actuator_mode,
        np.asarray(task.initial_ball_position).tolist(),
        None if racket_profile is None else racket_profile.racket_id,
        profile.robot_id,
    )
    return RobotEnvironments(execution=execution, planning=planning)
