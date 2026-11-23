"""R1-09：任务解析球物理接入三条预测路径 + 显式 override 边界。

覆盖契约（review-1 R1 / standards S-02）：

1. ``SimTaskConfig.ball_physics``（``ball_radius`` / ``bounce_restitution`` /
   ``bounce_friction``）解析后必须进入三条预测路径：①执行环境
   ``ProfileSimEnv.ball_predictor``；②主规划环境 ``ProfilePlanningEnv``
   （``build_r1d_env_pair`` 的执行/规划对）；③独立 planning factory
   ``build_r1d_planning_env``；
2. 自定义球物理（radius=0.0343、restitution=0.70、friction=0.90）下，三条
   入口从 ``p0=[0,0,0.0343]``、``v0=[1,0,-1]`` 出发的少量步轨迹逐元素一致，
   并满足：落地高度钳位为 0.0343、竖直反弹 = 0.70 × 弹跳前竖直速度、
   水平速度 × 0.90；
3. 缺省（任务无 physics 节 → constants 回退）时三处参数与改动前一致
   （0.033 / 0.75 / 0.95），轨迹与直接构造的默认 ``BallPredictor`` 逐元素
   一致；
4. 显式 ``PhysicsOverride`` 只改执行侧解析弹跳（``set_bounce_restitution``
   口径），预测器保持标称；生效事实进入有效物理身份（``ball_physics`` 段
   与任务声明一致、``applied_restitution`` 为覆盖值）。

所有构建都是真实配置解析 + MuJoCo 短构造/单步，不运行回合或闭环搜索。
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

pytest.importorskip("mujoco")

from src.ilqt.ball_predictor import BallPredictor
from src.robot import constants
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.episode.physics import (
    PhysicsOverride,
    apply_physics_override,
    effective_physics_identity,
)
from src.sim.profile_sim_env import ProfileSimEnv
from src.sim.robot_adapters.r1d_envs import (
    build_r1d_env_pair,
    build_r1d_planning_env,
)
from src.sim.sim_config import (
    BallPhysicsConfig,
    SimTaskConfig,
    load_sim_task_config,
    resolve_ball_physics,
)
from src.sim.tennis_scene import build_tennis_scene

_R1D_PROFILE_YAML = ROOT / "configs" / "robots" / "r1d_right.yaml"
_R1D_RUNTIME_YAML = ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
_R1D_TASK_YAML = ROOT / "configs" / "r1d_sim_right.yaml"

#: 验收用自定义球物理（与 constants 不同，证明接线非默认值）。
_CUSTOM_RADIUS = 0.0343
_CUSTOM_RESTITUTION = 0.70
_CUSTOM_FRICTION = 0.90


# ---------------------------------------------------------------- 夹具/辅助


def _profile() -> Any:
    """加载 R1D 右侧机器人描述。"""
    return load_robot_profile(_R1D_PROFILE_YAML)


def _runtime() -> Any:
    """加载 R1D V12 runtime 参数。"""
    return load_runtime_parameters(_R1D_RUNTIME_YAML, _profile())


def _base_task_fields() -> dict[str, Any]:
    """构造 SimTaskConfig 的固定几何/工作空间字段（不含球物理）。"""
    profile = _profile()
    return {
        "robot_id": "unitree_r1d",
        "joint_names": profile.active_joint_names,
        "ball_joint_name": "ball_freejoint",
        "ball_geom_name": "ball",
        "racket_geom_names": ("racket_face",),
        "protected_geom_pairs": (("racket_face", "torso_box"),),
        "workspace_center": np.array([-11.75, -0.9, 1.25], dtype=np.float64),
        "workspace_radius": 0.80,
        "initial_ball_position": np.array([0.3, -0.6, 2.2], dtype=np.float64),
        "initial_ball_velocity": np.array(
            [-11.5, -0.3, 4.25], dtype=np.float64
        ),
        "max_steps": 900,
        "actuator_mode": "torque",
        "solver_config": {},
        "mpc_config": {},
        "cost_config": {},
    }


def _custom_ball_physics() -> BallPhysicsConfig:
    """验收用自定义球物理配置（半径/恢复系数/切向摩擦均偏离常量）。"""
    return BallPhysicsConfig(
        ball_radius=_CUSTOM_RADIUS,
        bounce_restitution=_CUSTOM_RESTITUTION,
        bounce_friction=_CUSTOM_FRICTION,
        ball_mass=constants.BALL_MASS,
        source="r1-09-test",
        provisional=True,
    )


def _task_with_physics(
    ball_physics: BallPhysicsConfig | None,
) -> SimTaskConfig:
    """按显式球物理构造仿真任务配置。"""
    return SimTaskConfig(
        **_base_task_fields(),
        ball_physics=ball_physics,
        racket_body_name=constants.R1D_RACKET_BODY,
    )


def _three_entries(
    task: SimTaskConfig,
) -> tuple[ProfileSimEnv, Any, Any]:
    """构建三条预测入口的环境：执行、主规划、独立 planning factory。

    Returns:
        ``(execution_env, paired_planning_env, factory_planning_env)``。
    """
    profile = _profile()
    parameters = _runtime()
    scene = build_tennis_scene(profile, parameters, task)
    execution_env = ProfileSimEnv(scene)
    _, paired_planning_env = build_r1d_env_pair(
        scene, runtime_parameters=parameters, task_parameters=task
    )
    factory_planning_env = build_r1d_planning_env(profile, parameters, task)
    return execution_env, paired_planning_env, factory_planning_env


def _predictor_params(predictor: BallPredictor) -> tuple[float, float, float]:
    """读取预测器的生效球物理三元组。"""
    return (
        float(predictor.ball_radius),
        float(predictor.bounce_restitution),
        float(predictor.bounce_friction),
    )


def _bounce_expectations(
    predictor: BallPredictor,
    p0: np.ndarray,
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """从 ``p0``/``v0`` 预测少量步（验收口径的初始状态）。"""
    return predictor.predict_from(p0, v0, 4)


# ---------------------------------------------------------------- 自定义球物理


def test_custom_ball_physics_reaches_all_three_prediction_paths() -> None:
    """自定义球物理进入三入口，预测参数与轨迹逐元素一致。"""
    task = _task_with_physics(_custom_ball_physics())
    assert resolve_ball_physics(task) == _custom_ball_physics()
    execution_env, paired_planning_env, factory_planning_env = _three_entries(
        task
    )
    predictors = [
        execution_env.ball_predictor,
        paired_planning_env.ball_predictor,
        factory_planning_env.ball_predictor,
    ]
    expected = (_CUSTOM_RADIUS, _CUSTOM_RESTITUTION, _CUSTOM_FRICTION)
    for predictor in predictors:
        assert _predictor_params(predictor) == pytest.approx(expected)

    p0 = np.array([0.0, 0.0, _CUSTOM_RADIUS])
    v0 = np.array([1.0, 0.0, -1.0])
    predictions = [
        _bounce_expectations(predictor, p0, v0) for predictor in predictors
    ]
    positions, velocities = predictions[0]
    for other_positions, other_velocities in predictions[1:]:
        np.testing.assert_array_equal(other_positions, positions)
        np.testing.assert_array_equal(other_velocities, velocities)

    # 弹跳发生在第一步：竖直反弹 = 恢复系数 × 弹跳前竖直速度，水平 × 摩擦。
    dt = float(predictors[0]._dt)
    pre_bounce_vz = v0[2] - abs(predictors[0]._g) * dt
    assert positions[0, 2] == pytest.approx(_CUSTOM_RADIUS)
    assert velocities[0, 2] == pytest.approx(
        -pre_bounce_vz * _CUSTOM_RESTITUTION
    )
    assert velocities[0, 0] == pytest.approx(v0[0] * _CUSTOM_FRICTION)
    assert positions[1, 2] > _CUSTOM_RADIUS  # 反弹后上升


def test_custom_ball_physics_enters_scene_and_execution_bounce() -> None:
    """自定义球物理同时进入执行模型几何/质量与解析弹跳实际效果。"""
    task = _task_with_physics(_custom_ball_physics())
    execution_env, _, _ = _three_entries(task)
    assert execution_env.bounce_restitution == pytest.approx(
        _CUSTOM_RESTITUTION
    )
    assert execution_env._bounce_tangential_friction == pytest.approx(
        _CUSTOM_FRICTION
    )
    dt = float(execution_env.model.opt.timestep)
    execution_env.set_ball_state(
        np.array([0.0, 0.0, _CUSTOM_RADIUS]), np.array([1.0, 0.0, -1.0])
    )
    execution_env.step(np.zeros(execution_env.NU))
    ball_pos, ball_vel = execution_env.get_ball_state()
    pre_bounce_vz = -1.0 - 9.81 * dt
    assert ball_pos[2] == pytest.approx(_CUSTOM_RADIUS)
    assert ball_vel[2] == pytest.approx(
        -pre_bounce_vz * _CUSTOM_RESTITUTION
    )
    assert ball_vel[0] == pytest.approx(_CUSTOM_FRICTION)


# ---------------------------------------------------------------- 缺省不变


def test_default_ball_physics_keeps_previous_constants() -> None:
    """任务无 physics 节时三入口回落 constants，行为与改动前一致。"""
    profile = _profile()
    task = load_sim_task_config(_R1D_TASK_YAML, profile)
    assert task.ball_physics is None
    resolved = resolve_ball_physics(task)
    assert resolved.ball_radius == pytest.approx(constants.BALL_RADIUS)
    assert resolved.bounce_restitution == pytest.approx(
        constants.BOUNCE_RESTITUTION
    )
    execution_env, paired_planning_env, factory_planning_env = _three_entries(
        task
    )
    predictors = [
        execution_env.ball_predictor,
        paired_planning_env.ball_predictor,
        factory_planning_env.ball_predictor,
    ]
    expected = (
        constants.BALL_RADIUS,
        constants.BOUNCE_RESTITUTION,
        constants.BOUNCE_TANGENTIAL_FRICTION,
    )
    for predictor in predictors:
        assert _predictor_params(predictor) == pytest.approx(expected)
        # 类级默认常量保留（旧测试/旧调用方读取点不破）。
        assert BallPredictor.BALL_RADIUS == constants.BALL_RADIUS
        assert (
            BallPredictor.BOUNCE_RESTITUTION
            == constants.BOUNCE_RESTITUTION
        )
        assert (
            BallPredictor.BOUNCE_TANGENTIAL_FRICTION
            == constants.BOUNCE_TANGENTIAL_FRICTION
        )

    p0 = np.array([0.0, 0.0, constants.BALL_RADIUS])
    v0 = np.array([1.0, 0.0, -1.0])
    baseline = BallPredictor(dt=float(predictors[0]._dt))
    expected_pos, expected_vel = baseline.predict_from(p0, v0, 4)
    for predictor in predictors:
        positions, velocities = predictor.predict_from(p0, v0, 4)
        np.testing.assert_array_equal(positions, expected_pos)
        np.testing.assert_array_equal(velocities, expected_vel)


# ---------------------------------------------------------------- override 边界


def _override_bundle(
    task: SimTaskConfig,
) -> tuple[Any, ProfileSimEnv, Any]:
    """构造可应用 P3 覆盖的最小 bundle 视图（执行/规划为独立模型）。"""
    scene = build_tennis_scene(_profile(), _runtime(), task)
    execution_env, planning_env = build_r1d_env_pair(
        scene, runtime_parameters=_runtime(), task_parameters=task
    )
    qvel_indices = tuple(
        int(execution_env.model.jnt_dofadr[int(joint_id)])
        for joint_id in execution_env.binding.joint_ids
    )
    bundle = SimpleNamespace(
        execution=execution_env,
        planning=planning_env,
        _qvel_indices=qvel_indices,
        joint_names=tuple(_profile().active_joint_names),
    )
    return bundle, execution_env, planning_env


def test_explicit_override_only_changes_execution_bounce() -> None:
    """显式 PhysicsOverride 只改执行侧解析弹跳，预测器保持标称。"""
    profile = _profile()
    task = load_sim_task_config(_R1D_TASK_YAML, profile)
    ball_physics = resolve_ball_physics(task)
    nominal_restitution = float(ball_physics.bounce_restitution)
    override_value = 0.65
    bundle, execution_env, planning_env = _override_bundle(task)
    nominal_prediction = planning_env.ball_predictor.predict_from(
        np.array([0.0, 0.0, float(ball_physics.ball_radius)]),
        np.array([1.0, 0.0, -1.0]),
        1,
    )
    snapshot = apply_physics_override(
        bundle,
        PhysicsOverride(condition_id="restitution_0p65", restitution=override_value),
        nominal_restitution=nominal_restitution,
        ball_physics=ball_physics,
    )
    assert execution_env.bounce_restitution == pytest.approx(override_value)
    # 预测器（执行/规划两侧）都不随 override 变，保持标称。
    for predictor in (
        execution_env.ball_predictor,
        planning_env.ball_predictor,
    ):
        assert predictor.bounce_restitution == pytest.approx(
            nominal_restitution
        )
        positions, velocities = predictor.predict_from(
            np.array([0.0, 0.0, float(ball_physics.ball_radius)]),
            np.array([1.0, 0.0, -1.0]),
            1,
        )
        np.testing.assert_array_equal(positions, nominal_prediction[0])
        np.testing.assert_array_equal(velocities, nominal_prediction[1])

    # 生效事实进入有效物理身份：ball_physics 段与任务声明一致、覆盖值生效。
    identity = snapshot["physics_identity"]
    assert identity["inputs"]["ball_physics"] == dataclasses.asdict(
        ball_physics
    )
    assert identity["inputs"]["applied_restitution"] == pytest.approx(
        override_value
    )
    recomputed = effective_physics_identity(
        execution_model=execution_env.model,
        planning_model=planning_env.model,
        override=PhysicsOverride(
            condition_id="restitution_0p65", restitution=override_value
        ),
        ball_physics=ball_physics,
    )
    assert identity["hash"] == recomputed["hash"]

    # 执行侧真实解析弹跳使用覆盖值，因而偏离标称预测。
    dt = float(execution_env.model.opt.timestep)
    execution_env.set_ball_state(
        np.array([0.0, 0.0, float(ball_physics.ball_radius)]),
        np.array([1.0, 0.0, -1.0]),
    )
    execution_env.step(np.zeros(execution_env.NU))
    _, ball_vel = execution_env.get_ball_state()
    pre_bounce_vz = -1.0 - 9.81 * dt
    assert ball_vel[2] == pytest.approx(-pre_bounce_vz * override_value)
    assert ball_vel[2] != pytest.approx(
        -pre_bounce_vz * nominal_restitution
    )
