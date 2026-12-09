"""生产仿真配置守卫 —— R1D 左右两侧任务配置对真实模型的可运行性。

背景（acceptance-repair-v2 B1 / WP3）：

- 生产仿真配置分三层维护：机器人描述 ``configs/robots/r1d_{side}.yaml``、
  运行参数 ``configs/robots/r1d_sim_runtime_{side}.yaml``、仿真任务配置
  ``configs/r1d_sim_{side}.yaml``。三者是同一次运行的单源输入，重叠字段
  （身份、关节序、dt）必须一致。
- 2026-11 底座高度由 z=1.0 下移到 z=0.155、球拍由短拍（偏置 0.25m）
  重标定为全尺寸球拍（法兰→拍面中心 0.54m）后，左臂任务配置中心仍停在
  旧值 ``[0.25, 0.25, 1.35]``：真实模型上 IK 解 wrist_pitch=-1.055rad
  超下界 -0.524rad（超限约 0.531rad/30.4°），历史 R1D 闭环入口在首步
  之前就因 ``validate_workspace_against_model`` 失败（旧 ``run_r1d_episode``
  入口已随 S6 退休，本守卫保留历史基线读取语义）。本守卫用真实模型
  FK/关节限位/生产校验接口固定"任务配置必须与两侧真实模型自洽"，防止
  配置与模型再次无声漂移。
- 本测试**不运行真实 episode**（慢），只用模型工厂、MuJoCo FK 与生产
  校验接口做轻量验证。

关于取值口径：``configs/r1d_sim_left.yaml`` 的中心 ``[0.55, 0.25, 1.35]``
与来球初位置 ``[2.75, 0.40, 2.75]`` 是 **provisional 仿真任务配置**
（可追溯的仿真试验取值），**不是真机硬件标定事实**；真机击球区/底座位姿
仍待 G4/G5 现场冻结。下方显式断言仅是"provisional 仿真配置守卫"。
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from src.ilqt.mpc_helpers import validate_workspace_against_model
from src.ilqt.robot_limits import RobotLimits
from src.robot.model_building.loading import load_robot_model
from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.robot.runtime_parameters import (
    RobotRuntimeParameters,
    load_runtime_parameters,
)
from src.sim.env_factory import build_r1d_environments
from src.sim.sim_config import (
    SimTaskConfig,
    load_sim_task_config,
    validate_simulation_inputs,
)

# 仓库根目录：tests/ 的上一级（与其它入口测试同口径，不依赖进程 CWD）
REPO_ROOT = Path(__file__).resolve().parent.parent

# 左右两侧：只用 robot_id + 文件名定位；侧别由 profile 的 model_path 表达
SIDES: tuple[str, ...] = ("left", "right")
PROFILE_PATHS: dict[str, Path] = {
    side: REPO_ROOT / "configs" / "robots" / f"r1d_{side}.yaml"
    for side in SIDES
}
RUNTIME_PATHS: dict[str, Path] = {
    side: REPO_ROOT / "configs" / "robots" / f"r1d_sim_runtime_{side}.yaml"
    for side in SIDES
}
TASK_PATHS: dict[str, Path] = {
    side: REPO_ROOT / "configs" / f"r1d_sim_{side}.yaml" for side in SIDES
}

# 仿真重力（球在 MuJoCo 场景中按该值自由落体；文件头抛物线验算同值）
GRAVITY = 9.81


def _load_side_configs(
    side: str,
) -> tuple[RobotProfile, RobotRuntimeParameters, SimTaskConfig]:
    """加载一侧的生产 profile/runtime/task 三份 YAML（纯配置阶段，不建模型）。

    Args:
        side: ``"left"`` 或 ``"right"``。

    Returns:
        (profile, parameters, task)：运行参数尚未经模型回填 q 限位。

    Raises:
        ValueError: YAML 结构/身份/关节序非法（生产加载器既有拒绝行为）。
    """
    profile = load_robot_profile(PROFILE_PATHS[side])
    parameters = load_runtime_parameters(RUNTIME_PATHS[side], profile)
    task = load_sim_task_config(TASK_PATHS[side], profile)
    return profile, parameters, task


def _model_joint_names(model: mujoco.MjModel) -> list[str]:
    """按 MuJoCo 关节索引返回关节名（模型是关节序的唯一权威）。"""
    names: list[str] = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        assert name is not None, f"模型关节索引 {joint_id} 无名字"
        names.append(name)
    return names


def _torso_world_box(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[np.ndarray, np.ndarray]:
    """返回简化机身（torso_box）世界系中心与半尺寸。

    机身中心位置由 MuJoCo FK 的 ``r1d_torso`` body 世界位姿给出（模型/场景
    单一来源），半尺寸取自 runtime scene 参数；调用方需保证底座无旋转
    （当前 production runtime 的 base_quaternion 为单位四元数）。

    Args:
        model: 已加载的 R1D 模型。
        data: 已完成 ``mj_forward`` 的 data（qpos 已按 init_q 设置）。

    Returns:
        (center (3,), half_size (3,))，世界系、轴对齐。
    """
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1d_torso")
    assert torso_id >= 0, "模型缺少简化机身 body r1d_torso"
    center = np.asarray(data.xpos[torso_id], dtype=np.float64).copy()
    rotation = np.asarray(data.xmat[torso_id], dtype=np.float64).reshape(3, 3)
    # 当前 production 底座无旋转：机身轴与世界轴对齐（文件头已声明前提）
    assert np.allclose(rotation, np.eye(3), atol=1e-9), (
        "简化机身在世界系非轴对齐（底座旋转）；请改用带旋转的 OBB 判定"
    )
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso_box")
    assert geom_id >= 0, "模型缺少简化机身 geom torso_box"
    assert int(model.geom_bodyid[geom_id]) == torso_id, (
        "torso_box geom 不在 r1d_torso body 上，模型结构已漂移"
    )
    half = np.asarray(model.geom_size[geom_id], dtype=np.float64).copy()
    return center, half


def _chain_reach_upper_bound(model: mujoco.MjModel, shoulder_body_id: int) -> float:
    """肩→拍心链式可达上界（各连杆平移范数之和，保守上界）。

    每个关节只能旋转，无法让连杆平移向量全部同向对齐，因此沿
    shoulder→wrist→racket 的固定平移范数之和是拍心离肩距离的严格上界：
    用来快速拒绝"中心明显超出臂+拍长度"的配置，不替代 IK 校验。

    Args:
        model: 已加载的 R1D 模型。
        shoulder_body_id: 肩 pitch 连杆 body id。

    Returns:
        拍心相对肩的最大可能距离（m）。
    """
    racket_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1d_racket")
    assert racket_id >= 0, "模型缺少球拍 body r1d_racket"
    total = 0.0
    body_id = racket_id
    while body_id != shoulder_body_id:
        assert body_id != 0, (
            "从 r1d_racket 沿父链未走到肩 pitch 连杆，模型结构已漂移"
        )
        total += float(np.linalg.norm(model.body_pos[body_id]))
        body_id = int(model.body_parentid[body_id])
    return total


def _time_to_height(
    position: np.ndarray, velocity: np.ndarray, target_z: float
) -> float:
    """解析抛物线：求球下降到高度 target_z 的正时间解。

    运动方程（g 向下）：z(t) = z0 + v_z t - 0.5 g t²。

    Args:
        position: 球初位置 (3,)，m。
        velocity: 球初速度 (3,)，m/s。
        target_z: 目标高度（世界系 z），m。

    Returns:
        正时间解 t（s）。

    Raises:
        ValueError: 该高度在抛物线上不可达（判别式 < 0 或解非正）。
    """
    z0 = float(position[2])
    vz = float(velocity[2])
    disc = vz * vz - 2.0 * GRAVITY * (target_z - z0)
    if disc < 0.0:
        raise ValueError(
            f"目标高度 {target_z} 在抛物线上不可达（判别式 {disc}）"
        )
    t = (vz + math.sqrt(disc)) / GRAVITY
    if t <= 0.0:
        raise ValueError(f"目标高度 {target_z} 的正时间解非正：{t}")
    return t


def _ball_position_at(
    position: np.ndarray, velocity: np.ndarray, t: float
) -> np.ndarray:
    """抛物线球位：p(t) = p0 + v t - 0.5 g t² ẑ。"""
    pos = np.asarray(position, dtype=np.float64).copy()
    vel = np.asarray(velocity, dtype=np.float64)
    result = pos + vel * t
    result[2] -= 0.5 * GRAVITY * t * t
    return result


@pytest.mark.parametrize("side", SIDES)
def test_production_configs_load_and_overlap_single_source(side: str) -> None:
    """生产三份配置可加载解析，且重叠字段单源一致（身份/关节序/dt）。"""
    profile, parameters, task = _load_side_configs(side)

    # 生产预检：身份/关节序/模型回填限位/simulation 动态限值完整性
    validate_simulation_inputs(profile, parameters, task)

    # 身份与关节序：task/profile/runtime 三份文件必须同源
    assert task.robot_id == profile.robot_id == parameters.robot_id
    assert task.robot_id == "unitree_r1d"
    assert list(task.joint_names) == list(profile.active_joint_names)
    assert list(task.joint_names) == list(parameters.joint_names)

    # dt：task mpc_config / runtime / 模型编译 timestep 三处一致
    assert float(task.mpc_config["dt"]) == pytest.approx(
        float(parameters.dt), abs=1e-12
    )
    bundle = load_robot_model(profile, parameters)
    assert bundle.model.nq == bundle.model.nv == bundle.model.nu == 7
    assert float(bundle.model.opt.timestep) == pytest.approx(
        float(parameters.dt), abs=1e-12
    )

    # 关节序：模型 joint 名必须与 profile/task 声明逐项同序（单一事实来源）
    assert _model_joint_names(bundle.model) == list(task.joint_names)

    # 回填后的 q 限位必须与模型 jnt_range 完全一致（不二次抄数字）
    filled = bundle.parameters
    assert np.allclose(
        np.asarray(filled.q_lower, dtype=np.float64),
        np.asarray(bundle.model.jnt_range[:, 0], dtype=np.float64),
        atol=1e-12,
    )
    assert np.allclose(
        np.asarray(filled.q_upper, dtype=np.float64),
        np.asarray(bundle.model.jnt_range[:, 1], dtype=np.float64),
        atol=1e-12,
    )


@pytest.mark.parametrize("side", SIDES)
def test_real_model_fk_and_joint_limit_constraints(side: str) -> None:
    """真实模型 FK/关节限位约束：init_q 合法、中心在躯干外、肩距在可达范围。"""
    profile, parameters, task = _load_side_configs(side)
    bundle = load_robot_model(profile, parameters)
    model = bundle.model
    filled = bundle.parameters

    # 1) init_q 形状与关节限位（模型 jnt_range 是位置限位唯一权威）
    init_q = np.asarray(filled.init_q, dtype=np.float64)
    assert init_q.shape == (model.nq,)
    lower = np.asarray(model.jnt_range[:, 0], dtype=np.float64)
    upper = np.asarray(model.jnt_range[:, 1], dtype=np.float64)
    assert np.all(init_q >= lower - 1e-12), (
        f"{side} init_q={init_q.tolist()} 低于关节下界 {lower.tolist()}"
    )
    # 上界容差方向必须与下界一致（MC-40）：init_q 允许等于上界，
    # 因此用 upper + 1e-12（不是 upper - 1e-12，后者会把恰好等于
    # 上界的合法初值误判为越界）。
    assert np.all(init_q <= upper + 1e-12), (
        f"{side} init_q={init_q.tolist()} 高于关节上界 {upper.tolist()}"
    )

    # 2) FK：init_q 下拍心 site 与肩 body 位姿有限
    data = mujoco.MjData(model)
    data.qpos[:] = init_q
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, profile.tcp_site_name
    )
    assert site_id >= 0, f"模型缺少 TCP site {profile.tcp_site_name}"
    racket_pos = np.asarray(data.site_xpos[site_id], dtype=np.float64)
    assert np.all(np.isfinite(racket_pos)), f"{side} init_q 下拍心位姿非有限"
    shoulder_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_shoulder_pitch_Link"
    )
    assert shoulder_id >= 0, f"模型缺少 {side} 肩 pitch 连杆"
    shoulder_pos = np.asarray(data.xpos[shoulder_id], dtype=np.float64)

    # 3) 工作中心不在简化机身内，且留出非零安全距离
    center = np.asarray(task.workspace_center, dtype=np.float64)
    assert center.shape == (3,) and np.all(np.isfinite(center))
    torso_center, torso_half = _torso_world_box(model, data)
    inside = bool(np.all(np.abs(center - torso_center) <= torso_half))
    assert not inside, (
        f"{side} workspace_center={center.tolist()} 落在简化机身 "
        f"{torso_center.tolist()}±{torso_half.tolist()} 内部"
    )
    gap = float(
        np.linalg.norm(np.maximum(np.abs(center - torso_center) - torso_half, 0.0))
    )
    assert gap > 0.2, (
        f"{side} workspace_center 距机身仅 {gap:.3f}m，安全余量不足 0.2m"
    )

    # 4) 肩→中心距离在臂+拍可达范围内（链式上界；精确可达性由 IK 合同校验）
    reach_upper = _chain_reach_upper_bound(model, shoulder_id)
    shoulder_dist = float(np.linalg.norm(center - shoulder_pos))
    assert 0.1 < shoulder_dist < reach_upper, (
        f"{side} 中心距肩 {shoulder_dist:.3f}m 不在 (0.1, 臂+拍上界 "
        f"{reach_upper:.3f}m) 内"
    )

    # 5) 工作区半径：覆盖球拍半径、不超臂+拍上界
    radius = float(task.workspace_radius)
    assert radius >= float(filled.scene.racket_radius)
    assert radius <= reach_upper


@pytest.mark.parametrize("side", SIDES)
def test_workspace_passes_production_contract_validation(side: str) -> None:
    """生产合同：环境对组装 + 工作区中心/半径通过真实模型 IK/限位校验。

    等价于历史 R1D 闭环入口在跑回合之前的配置/模型预检链路
    （环境对组装 + RobotLimits + ``validate_workspace_against_model``；
    旧 ``run_r1d_episode`` 入口已随 S6 退休，此处保留历史读取语义），
    不执行任何仿真步。
    """
    profile, parameters, task = _load_side_configs(side)
    envs = build_r1d_environments(profile, parameters, task)
    execution = envs.execution
    planning = envs.planning

    # 场景回填后的同源运行参数与 dt 二方一致（环境工厂内部已断言，再显式核对）
    filled = execution.scene.robot.parameters
    assert float(planning.dt) == pytest.approx(float(filled.dt), abs=1e-12)

    # 球/球拍/机身几何名必须真的能在带球场景模型中解析（防配置静默失效）
    for geom_name in (task.ball_geom_name, "torso_box", *task.racket_geom_names):
        assert (
            mujoco.mj_name2id(
                execution.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name
            )
            >= 0
        ), f"{side} 场景模型缺少配置声明的 geom {geom_name!r}"
    for first, second in task.protected_geom_pairs:
        assert first != second
        for geom_name in (first, second):
            assert (
                mujoco.mj_name2id(
                    execution.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name
                )
                >= 0
            ), f"{side} 禁止接触对引用了不存在的 geom {geom_name!r}"

    # 生产工作区校验（中心 IK 可达 + 关节限位内）；通过即不抛异常
    limits = RobotLimits.from_runtime_parameters(
        filled, execution.control_range
    )
    validate_workspace_against_model(
        planning,
        np.asarray(task.workspace_center, dtype=np.float64),
        float(task.workspace_radius),
        robot_limits=limits,
    )


def test_left_provisional_values_and_ballistics() -> None:
    """左臂新取值守卫（provisional 仿真配置）：数值 + 文件头依据 + 抛物线自洽。

    注意：这些值只是可追溯的仿真任务配置（provisional），不是真机击球区
    标定事实；真机击球区待 G4/G5 现场冻结，不得据此转述为硬件参数。
    """
    profile, parameters, task = _load_side_configs("left")
    assert profile.robot_id == "unitree_r1d"

    # provisional 取值（用户确认值，不允许无声漂移）
    assert np.allclose(
        np.asarray(task.workspace_center, dtype=np.float64),
        np.array([0.55, 0.25, 1.35]),
    )
    assert np.allclose(
        np.asarray(task.initial_ball_position, dtype=np.float64),
        np.array([2.75, 0.40, 2.75]),
    )
    assert np.allclose(
        np.asarray(task.initial_ball_velocity, dtype=np.float64),
        np.array([-5.0, -0.3, -1.0]),
    )
    # 其余既有取值不随本次中心/来球调整而变化
    assert float(task.workspace_radius) == pytest.approx(0.45)
    assert int(task.max_steps) == 600

    # 注释必须显式标注 provisional 并给出重标定依据（改值必须同步说明）
    task_text = TASK_PATHS["left"].read_text(encoding="utf-8")
    assert "provisional" in task_text
    for keyword in ("底座", "全尺寸球拍", "抛物线"):
        assert keyword in task_text, (
            f"左任务配置注释缺少重标定依据关键词 {keyword!r}（provisional）"
        )
    assert "wrist_pitch" in task_text, "注释应记录旧中心超限的关节依据"

    # 抛物线：来球在第 88 步左右落到工作区中心高度，落点距中心约 2cm
    position = np.asarray(task.initial_ball_position, dtype=np.float64)
    velocity = np.asarray(task.initial_ball_velocity, dtype=np.float64)
    center = np.asarray(task.workspace_center, dtype=np.float64)
    t_hit = _time_to_height(position, velocity, float(center[2]))
    assert t_hit == pytest.approx(0.442, abs=5e-3)
    ball_at_hit = _ball_position_at(position, velocity, t_hit)
    dist = float(np.linalg.norm(ball_at_hit - center))
    assert dist <= float(task.workspace_radius)
    assert dist == pytest.approx(0.020, abs=3e-3)
    # 到达步数必须落在规划视野/回合长度内（否则第 0 步即判不可达）
    hit_steps = t_hit / float(parameters.dt)
    assert hit_steps <= float(task.mpc_config["total_horizon"])
    assert hit_steps <= float(task.max_steps)


def test_right_production_values_and_ballistics() -> None:
    """右臂生产取值守卫：基座系中心/来球 + 上抛弧线到达时间自洽。"""
    profile, parameters, task = _load_side_configs("right")
    assert profile.robot_id == "unitree_r1d"

    center = np.asarray(task.workspace_center, dtype=np.float64)
    assert np.allclose(center, np.array([-11.75, -0.9, 1.25]))
    assert float(task.workspace_radius) == pytest.approx(0.80)
    assert np.allclose(
        np.asarray(task.initial_ball_position, dtype=np.float64),
        np.array([0.3, -0.6, 2.2]),
    )
    assert np.allclose(
        np.asarray(task.initial_ball_velocity, dtype=np.float64),
        np.array([-11.5, -0.3, 4.25]),
    )
    assert int(task.max_steps) == 900

    # 右底座在世界系 x=-12.5；中心是"基线前 0.75m"的击球区（不是旧左臂系中心）
    base = np.asarray(parameters.scene.base_position, dtype=np.float64)
    assert float(base[0]) == pytest.approx(-12.5)
    assert float(center[0] - base[0]) == pytest.approx(0.75, abs=1e-9)

    # 上抛弧线：约 t≈1.05s（≈210 步）降到中心高度，落点在工作区内
    position = np.asarray(task.initial_ball_position, dtype=np.float64)
    velocity = np.asarray(task.initial_ball_velocity, dtype=np.float64)
    t_hit = _time_to_height(position, velocity, float(center[2]))
    assert t_hit == pytest.approx(1.05, abs=5e-3)
    ball_at_hit = _ball_position_at(position, velocity, t_hit)
    dist = float(np.linalg.norm(ball_at_hit - center))
    assert dist <= float(task.workspace_radius)
    # 生产规划视野必须覆盖来球到达时刻（total_horizon=320 步=1.6s）
    hit_steps = t_hit / float(parameters.dt)
    assert hit_steps <= float(task.mpc_config["total_horizon"])
    assert hit_steps <= float(task.max_steps)
