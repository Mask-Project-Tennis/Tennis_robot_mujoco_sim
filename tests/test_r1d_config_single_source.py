"""S13 A-001/A-101：配置单一来源与球/关节物理接线测试。

覆盖契约（B5 design §3.1 / analysis-s13 §2、§6.2）：

1. ``src/robot/constants.py`` 是球半径/质量/切向摩擦与 R1D 估计关节阻尼/
   armature 的单一标称来源，数值逐项等于 T7 调参配置
   ``configs/experiments/r1d_v12_tuning.yaml`` 的 ``physics_estimates``；
2. runtime ``joint_dynamics`` 节解析为 ``JointDynamicsConfig``，数值与
   constants 一致；缺节时 ``resolve_joint_dynamics`` 回退 constants 并
   warning；非法值（长度/负值/NaN/未知键/缺键）在加载期拒绝；
3. task ``physics`` 节解析为 ``BallPhysicsConfig``；缺节时
   ``resolve_ball_physics`` 回退 constants 并 warning；非法值拒绝；
4. 生效球物理实际进入带球场景/执行环境：球 geom size、body mass、
   解析弹跳恢复系数与切向摩擦均来自生效配置，不保留字面量副本；
   修改配置副本不会被静默接受（冻结/只读数组）；同一生效配置同时进入
   执行环境、主规划环境与独立 planning factory 的 ``BallPredictor``
   （三条预测路径参数与轨迹一致，R1-09）。
5. 拍 body 名单源：``SimTaskConfig.racket_body_name`` 默认取
   ``constants.R1D_RACKET_BODY``，带球场景按该名解析拍 body；错误名
   在场景构造期即抛 ``ValueError``（模板漂移防护）。

说明：本文件只做短构造（加载配置 + 组装一次场景），不跑仿真回合。
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("mujoco")

import mujoco

from src.robot import constants
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import (
    JointDynamicsConfig,
    load_runtime_parameters,
    resolve_joint_dynamics,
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

# 仓库根目录（tests/ 的父目录）
REPO_ROOT = Path(__file__).resolve().parents[1]

_R1D_PROFILE_YAML = REPO_ROOT / "configs" / "robots" / "r1d_right.yaml"
_R1D_RUNTIME_YAML = REPO_ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
_R1D_TASK_YAML = REPO_ROOT / "configs" / "r1d_sim_right.yaml"
_TUNING_YAML = REPO_ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml"

#: T7 调参配置 physics_estimates 的期望值（与 constants 单一来源逐项一致）。
_EXPECTED_DOF_DAMPING = (2.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1)
_EXPECTED_DOF_ARMATURE = (0.2, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01)


# ---------------------------------------------------------------- 夹具


def _profile():
    """加载 R1D 右侧机器人描述（只读，进程内可重复加载）。"""
    return load_robot_profile(_R1D_PROFILE_YAML)


def _runtime_parameters():
    """加载 R1D V12 runtime 参数（含 joint_dynamics 节）。"""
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


def _task_with_physics(
    ball_physics: BallPhysicsConfig | None,
    *,
    racket_body_name: str = constants.R1D_RACKET_BODY,
) -> SimTaskConfig:
    """按显式球物理构造仿真任务配置（测试专用短路径）。"""
    return SimTaskConfig(
        **_base_task_fields(),
        ball_physics=ball_physics,
        racket_body_name=racket_body_name,
    )


def _custom_ball_physics() -> BallPhysicsConfig:
    """构造与 constants 不同但合法的球物理配置（用于证明接线非默认值）。"""
    return BallPhysicsConfig(
        ball_radius=0.0343,
        bounce_restitution=0.70,
        bounce_friction=0.90,
        ball_mass=0.060,
        source="tmp-test",
        provisional=True,
    )


def _write_runtime_variant(
    tmp_path: Path, mutate: Any
) -> Path:
    """把 R1D runtime YAML 复制到 tmp_path 并按 mutate 改写（失败注入）。"""
    raw = yaml.safe_load(_R1D_RUNTIME_YAML.read_text(encoding="utf-8"))
    mutate(raw)
    target = tmp_path / "r1d_v12_runtime_variant.yaml"
    target.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return target


# ---------------------------------------------------------------- A-001 constants 单源


def test_constants_ball_physics_nominal_values() -> None:
    """球物理常量逐项等于既有字面量契约（round-trip 迁移不变）。"""
    assert constants.BALL_RADIUS == 0.033
    assert constants.BALL_MASS == 0.058
    assert constants.BOUNCE_TANGENTIAL_FRICTION == 0.95
    assert constants.BOUNCE_RESTITUTION == 0.75
    assert isinstance(constants.BALL_RADIUS, float)
    assert isinstance(constants.BALL_MASS, float)
    assert isinstance(constants.BOUNCE_TANGENTIAL_FRICTION, float)


def test_constants_r1d_estimated_joint_dynamics_exact() -> None:
    """R1D 估计关节阻尼/armature 常量与 lead 批准初值逐项一致。"""
    assert constants.R1D_ESTIMATED_DOF_DAMPING == _EXPECTED_DOF_DAMPING
    assert constants.R1D_ESTIMATED_DOF_ARMATURE == _EXPECTED_DOF_ARMATURE
    assert isinstance(constants.R1D_ESTIMATED_DOF_DAMPING, tuple)
    assert isinstance(constants.R1D_ESTIMATED_DOF_ARMATURE, tuple)


def test_tuning_physics_estimates_match_constants() -> None:
    """T7 调参 physics_estimates 与 constants 单一来源逐项相等。"""
    raw = yaml.safe_load(_TUNING_YAML.read_text(encoding="utf-8"))
    estimates = raw["physics_estimates"]
    assert list(estimates["dof_damping"]) == list(
        constants.R1D_ESTIMATED_DOF_DAMPING
    )
    assert list(estimates["dof_armature"]) == list(
        constants.R1D_ESTIMATED_DOF_ARMATURE
    )
    assert float(estimates["ball_radius"]) == constants.BALL_RADIUS
    assert float(estimates["bounce_restitution"]) == constants.BOUNCE_RESTITUTION
    assert float(estimates["bounce_friction"]) == (
        constants.BOUNCE_TANGENTIAL_FRICTION
    )


# ---------------------------------------------------------------- A-001 runtime joint_dynamics


def test_runtime_joint_dynamics_parsed_matches_constants() -> None:
    """runtime joint_dynamics 节解析成功且数值等于 constants 标称值。"""
    params = _runtime_parameters()
    config = params.joint_dynamics
    assert isinstance(config, JointDynamicsConfig)
    assert np.array_equal(
        config.dof_damping,
        np.asarray(constants.R1D_ESTIMATED_DOF_DAMPING, dtype=np.float64),
    )
    assert np.array_equal(
        config.dof_armature,
        np.asarray(constants.R1D_ESTIMATED_DOF_ARMATURE, dtype=np.float64),
    )
    assert config.source == "estimated"
    assert config.provisional is True
    # values 映射供注入/门禁复读，返回只读数组
    values = config.values
    assert set(values) == {"dof_damping", "dof_armature"}
    assert not values["dof_damping"].flags.writeable
    # 生效解析副本即该配置（不重新构造数值）
    resolved = resolve_joint_dynamics(params)
    assert resolved is config
    assert (
        "joint_dynamics.dof_damping" in params.provisional_fields
        and "joint_dynamics.dof_armature" in params.provisional_fields
    )


def test_runtime_joint_dynamics_absent_falls_back_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """缺 joint_dynamics 节：加载为 None，解析回退 constants 且 warning。"""
    def _drop(raw: dict[str, Any]) -> None:
        raw.pop("joint_dynamics")
        raw["provisional_fields"] = [
            name
            for name in raw["provisional_fields"]
            if not str(name).startswith("joint_dynamics.")
        ]

    variant = _write_runtime_variant(tmp_path, _drop)
    params = load_runtime_parameters(variant, _profile())
    assert params.joint_dynamics is None

    with caplog.at_level(logging.WARNING):
        resolved = resolve_joint_dynamics(params)
    assert resolved.source == "constants.py"
    assert resolved.provisional is True
    assert resolved.dof_damping == pytest.approx(
        np.asarray(constants.R1D_ESTIMATED_DOF_DAMPING, dtype=np.float64)
    )
    assert resolved.dof_armature == pytest.approx(
        np.asarray(constants.R1D_ESTIMATED_DOF_ARMATURE, dtype=np.float64)
    )
    assert any(
        "回退" in record.getMessage() and record.levelno >= logging.WARNING
        for record in caplog.records
    ), "缺节回退必须有 warning（不得静默）"


@pytest.mark.parametrize(
    ("mutate", "keyword"),
    [
        (
            lambda raw: raw["joint_dynamics"].__setitem__(
                "dof_damping", [2.0, 2.0, 1.0, 0.5, 0.3, 0.2]
            ),
            "长度必须一致",
        ),
        (
            lambda raw: raw["joint_dynamics"].__setitem__(
                "dof_armature", [0.2, 0.2, 0.1, 0.05, 0.03, 0.02, -0.01]
            ),
            "正",
        ),
        (
            lambda raw: raw["joint_dynamics"]["dof_damping"].__setitem__(
                3, float("nan")
            ),
            "NaN",
        ),
        (
            lambda raw: raw["joint_dynamics"].__setitem__("dof_friction", 1.0),
            "未知键",
        ),
        (
            lambda raw: raw["joint_dynamics"].pop("dof_armature"),
            "缺少键",
        ),
    ],
    ids=["len-short", "negative", "nan", "unknown-key", "missing-key"],
)
def test_runtime_joint_dynamics_invalid_rejected(
    tmp_path: Path, mutate: Any, keyword: str
) -> None:
    """runtime joint_dynamics 非法值在加载期抛 ValueError（不静默接受）。"""
    variant = _write_runtime_variant(tmp_path, mutate)
    with pytest.raises(ValueError) as excinfo:
        load_runtime_parameters(variant, _profile())
    assert keyword in str(excinfo.value), str(excinfo.value)


def test_joint_dynamics_config_rejects_invalid_arrays() -> None:
    """JointDynamicsConfig 直接构造期同样拒绝非一维/非正/非有限数值。"""
    with pytest.raises(ValueError):
        JointDynamicsConfig(
            dof_damping=np.array([[2.0] * 7], dtype=np.float64),
            dof_armature=np.asarray(
                constants.R1D_ESTIMATED_DOF_ARMATURE, dtype=np.float64
            ),
            source="unit-test",
            provisional=True,
        )
    with pytest.raises(ValueError):
        JointDynamicsConfig(
            dof_damping=np.zeros(7, dtype=np.float64),
            dof_armature=np.asarray(
                constants.R1D_ESTIMATED_DOF_ARMATURE, dtype=np.float64
            ),
            source="unit-test",
            provisional=True,
        )
    with pytest.raises(ValueError):
        JointDynamicsConfig(
            dof_damping=np.asarray(
                constants.R1D_ESTIMATED_DOF_DAMPING, dtype=np.float64
            ),
            dof_armature=np.full(7, np.inf, dtype=np.float64),
            source="unit-test",
            provisional=True,
        )


def test_joint_dynamics_arrays_read_only_and_copied() -> None:
    """解析后的数组只读且为独立副本：局部改写不会被静默接受。"""
    params = _runtime_parameters()
    config = params.joint_dynamics
    assert config is not None
    assert not config.dof_damping.flags.writeable
    with pytest.raises(ValueError):
        config.dof_damping[0] = 9.0  # type: ignore[index]
    # 原值未被未写操作影响
    assert config.dof_damping[0] == 2.0


# ---------------------------------------------------------------- A-101 task ball physics


def test_task_physics_absent_falls_back_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """task 缺 physics 节：回退 constants 标称值并 warning。"""
    task = _task_with_physics(None)
    with caplog.at_level(logging.WARNING):
        physics = resolve_ball_physics(task)
    assert physics.source == "constants.py"
    assert physics.provisional is True
    assert physics.ball_radius == constants.BALL_RADIUS
    assert physics.ball_mass == constants.BALL_MASS
    assert physics.bounce_restitution == constants.BOUNCE_RESTITUTION
    assert physics.bounce_friction == constants.BOUNCE_TANGENTIAL_FRICTION
    assert any(
        "回退" in record.getMessage() and record.levelno >= logging.WARNING
        for record in caplog.records
    ), "缺 physics 节回退必须有 warning（不得静默）"


def test_task_physics_enters_scene_model_and_env() -> None:
    """自定义球物理实际进入场景模型（size/mass）与执行环境（弹跳参数）。"""
    custom = _custom_ball_physics()
    task = _task_with_physics(custom)
    scene = build_tennis_scene(_profile(), _runtime_parameters(), task)

    # 场景携带的生效配置就是 task 解析结果（同一对象语义）
    assert scene.ball_physics.ball_radius == custom.ball_radius
    assert scene.ball_physics.bounce_restitution == custom.bounce_restitution
    assert scene.ball_physics.bounce_friction == custom.bounce_friction
    assert scene.ball_physics.ball_mass == custom.ball_mass
    assert scene.ball_physics.source == custom.source

    # 球 geom size / 球 body mass 来自生效配置
    model = scene.robot.model
    assert float(model.geom_size[scene.ball_geom_id][0]) == custom.ball_radius
    ball_body_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    )
    assert ball_body_id >= 0
    assert float(model.body_mass[ball_body_id]) == custom.ball_mass

    # 执行环境的解析弹跳参数来自生效配置
    env = ProfileSimEnv(scene)
    assert env.bounce_restitution == custom.bounce_restitution
    assert env._ball_radius == custom.ball_radius
    assert env._bounce_tangential_friction == custom.bounce_friction


def test_task_physics_enters_all_ball_predictors() -> None:
    """生效球物理进入三条预测路径（执行/主规划/独立 planning factory）。"""
    custom = _custom_ball_physics()
    task = _task_with_physics(custom)
    profile = _profile()
    parameters = _runtime_parameters()
    scene = build_tennis_scene(profile, parameters, task)
    execution_env = ProfileSimEnv(scene)
    _, paired_planning_env = build_r1d_env_pair(
        scene, runtime_parameters=parameters, task_parameters=task
    )
    factory_planning_env = build_r1d_planning_env(profile, parameters, task)

    expected = (
        custom.ball_radius,
        custom.bounce_restitution,
        custom.bounce_friction,
    )
    for env in (execution_env, paired_planning_env, factory_planning_env):
        predictor = env.ball_predictor
        assert predictor.ball_radius == expected[0]
        assert predictor.bounce_restitution == expected[1]
        assert predictor.bounce_friction == expected[2]

    # 三入口预测结果逐元素一致（同一球物理、同一步长）。
    p0 = np.array([0.0, 0.0, custom.ball_radius], dtype=np.float64)
    v0 = np.array([1.0, 0.0, -1.0], dtype=np.float64)
    reference = execution_env.ball_predictor.predict_from(p0, v0, 4)
    for env in (paired_planning_env, factory_planning_env):
        positions, velocities = env.ball_predictor.predict_from(p0, v0, 4)
        np.testing.assert_array_equal(positions, reference[0])
        np.testing.assert_array_equal(velocities, reference[1])


def test_task_physics_default_enters_scene_as_constants() -> None:
    """无 physics 节的真实旧任务仍按 constants 标称值组装（数值不变）。"""
    task = load_sim_task_config(_R1D_TASK_YAML, _profile())
    assert task.ball_physics is None
    scene = build_tennis_scene(_profile(), _runtime_parameters(), task)
    assert scene.ball_physics.ball_radius == constants.BALL_RADIUS
    assert scene.ball_physics.ball_mass == constants.BALL_MASS
    assert scene.ball_physics.bounce_restitution == constants.BOUNCE_RESTITUTION
    assert scene.ball_physics.bounce_friction == (
        constants.BOUNCE_TANGENTIAL_FRICTION
    )


def test_ball_physics_config_frozen_mutation_rejected() -> None:
    """BallPhysicsConfig 冻结：改写副本字段立即失败（不被静默接受）。"""
    physics = resolve_ball_physics(_task_with_physics(None))
    with pytest.raises(dataclasses.FrozenInstanceError):
        physics.ball_radius = 0.1  # type: ignore[misc]


# ---------------------------------------------------------------- A-104 拍 body 名单源


def test_racket_body_name_default_is_constants() -> None:
    """SimTaskConfig.racket_body_name 默认取 constants.R1D_RACKET_BODY。"""
    assert constants.R1D_RACKET_BODY == "r1d_racket"
    task = _task_with_physics(None)
    assert task.racket_body_name == constants.R1D_RACKET_BODY
    loaded = load_sim_task_config(_R1D_TASK_YAML, _profile())
    assert loaded.racket_body_name == constants.R1D_RACKET_BODY


def test_scene_rejects_unknown_racket_body_name() -> None:
    """拍 body 名不存在时场景组装期抛 ValueError（模板漂移防护）。"""
    task = _task_with_physics(None, racket_body_name="no_such_racket_body")
    with pytest.raises(ValueError) as excinfo:
        build_tennis_scene(_profile(), _runtime_parameters(), task)
    assert "no_such_racket_body" in str(excinfo.value), str(excinfo.value)


def test_scene_uses_task_racket_body_name() -> None:
    """改用已存在的其它 body 名时场景组装的拍子树语义随之变化。"""
    default_scene = build_tennis_scene(
        _profile(), _runtime_parameters(), _task_with_physics(None)
    )
    # 改用躯干 body：拍 body 子树不再被排除，掩码结果与默认名不同，
    # 证明场景按 task.racket_body_name 解析而不是内部字面量。
    other_scene = build_tennis_scene(
        _profile(),
        _runtime_parameters(),
        _task_with_physics(None, racket_body_name="r1d_torso"),
    )
    default_model = default_scene.robot.model
    other_model = other_scene.robot.model
    same_contype = np.array_equal(
        default_model.geom_contype, other_model.geom_contype
    )
    same_conaffinity = np.array_equal(
        default_model.geom_conaffinity, other_model.geom_conaffinity
    )
    assert not (same_contype and same_conaffinity), (
        "task.racket_body_name 改变后碰撞掩码应随之变化（否则该字段未生效）"
    )
