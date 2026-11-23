"""S13 A-102/A-103：R1D 执行/规划环境 parity 与球初态一致性测试。

覆盖契约（B5 design §3.1 C / §4.1-§4.3）：

1. A-102：``build_r1d_env_pair`` 是执行/规划环境唯一构建入口；两侧
   ``dof_damping`` / ``dof_armature``、执行器 ``gainprm/biasprm/biastype/
   ctrlrange/forcerange/gear``、``opt.timestep`` / ``opt.integrator``
   逐项一致；``assert_r1d_env_parity`` 对任一项偏离抛 ``ValueError``；
   ``assert_r1d_timestep_consistency`` 对 config.dt / runtime.dt /
   两模型 timestep 的 1e-12 四方一致性做断言；
2. A-103：规划虚拟球初态 = task 球初态（执行物理球同源）；``reset`` 后
   恢复 reset 基准；主 episode bundle.reset() 语义保留（执行/规划球状态
   仍一致且等于 task 初态）。

说明：本文件只做短构造（组装场景/环境对 + reset），不推进物理步。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

pytest.importorskip("mujoco")


import rm65_mpc_v12 as v12

from src.ilqt.profile_planning_env import ProfilePlanningEnv
from src.robot import constants
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import (
    JointDynamicsConfig,
    load_runtime_parameters,
)
from src.sim.profile_sim_env import ProfileSimEnv
from src.sim.robot_adapters.r1d_envs import (
    TIMESTEP_ATOL,
    assert_r1d_env_parity,
    assert_r1d_timestep_consistency,
    build_r1d_env_pair,
    build_r1d_planning_env,
)
from src.sim.sim_config import BallPhysicsConfig, load_sim_task_config
from src.sim.tennis_scene import build_tennis_scene
from src.sim.v12_robot_adapter import build_v12_robot

_R1D_PROFILE_YAML = ROOT / "configs" / "robots" / "r1d_right.yaml"
_R1D_RUNTIME_YAML = ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
_R1D_TASK_YAML = ROOT / "configs" / "r1d_sim_right.yaml"


# ---------------------------------------------------------------- 夹具/辅助


def _profile():
    """加载 R1D 右侧机器人描述。"""
    return load_robot_profile(_R1D_PROFILE_YAML)


def _runtime_parameters():
    """加载 R1D V12 runtime 参数。"""
    return load_runtime_parameters(_R1D_RUNTIME_YAML, _profile())


def _task():
    """加载 R1D 固定球仿真任务配置（旧任务无 physics 节 → constants 回退）。"""
    return load_sim_task_config(_R1D_TASK_YAML, _profile())


def _build_scene():
    """组装 R1D 带球执行场景（短构造，不推进物理步）。"""
    return build_tennis_scene(_profile(), _runtime_parameters(), _task())


@pytest.fixture()
def scene():
    """每个测试独立带球场景：环境对构建会写 model 物理参数，共享会互相污染。"""
    return _build_scene()


@pytest.fixture()
def env_pair(scene):
    """每个测试独立执行/规划环境对（构建会写 model 物理参数）。"""
    return build_r1d_env_pair(
        scene,
        runtime_parameters=_runtime_parameters(),
        task_parameters=_task(),
    )


def _active_dof_addresses(env) -> np.ndarray:
    """按 binding 关节取 qvel 地址（执行模型多球 free joint 也能对齐）。"""
    joint_ids = [int(joint_id) for joint_id in env.binding.joint_ids]
    return np.asarray(
        [int(env.model.jnt_dofadr[joint_id]) for joint_id in joint_ids],
        dtype=np.int64,
    )


def _active_damping(env) -> np.ndarray:
    """读取执行/规划环境中主动关节的 dof_damping（按绑定顺序）。"""
    return np.asarray(env.model.dof_damping[_active_dof_addresses(env)])


def _active_armature(env) -> np.ndarray:
    """读取执行/规划环境中主动关节的 dof_armature（按绑定顺序）。"""
    return np.asarray(env.model.dof_armature[_active_dof_addresses(env)])


def _actuator_rows(model, actuator_ids) -> np.ndarray:
    """按绑定执行器 id 取行（parity 断言的同一口径）。"""
    return np.asarray(model)[np.asarray(actuator_ids, dtype=np.int64)]


# ---------------------------------------------------------------- A-102 parity


def test_env_pair_types_and_independence(env_pair) -> None:
    """环境对类型正确且 model/data 完全独立（不允许共享实例）。"""
    execution, planning = env_pair
    assert isinstance(execution, ProfileSimEnv)
    assert isinstance(planning, ProfilePlanningEnv)
    assert execution.model is not planning.model
    assert execution.data is not planning.data
    # 执行模型含球 free joint，规划模型为裸 7 自由度（比较模型维度）
    assert execution.model.nq > planning.model.nq
    assert planning.model.nq == planning.model.nv == planning.NU == 7
    assert execution.NU == planning.NU == 7
    assert execution.model.nq == 14 and execution.model.nv == 13


def test_env_pair_joint_dynamics_match_constants(env_pair) -> None:
    """两侧主动关节阻尼/armature 均注入 constants 标称估计值。"""
    execution, planning = env_pair
    expected_damping = np.asarray(
        constants.R1D_ESTIMATED_DOF_DAMPING, dtype=np.float64
    )
    expected_armature = np.asarray(
        constants.R1D_ESTIMATED_DOF_ARMATURE, dtype=np.float64
    )
    assert np.array_equal(_active_damping(execution), expected_damping)
    assert np.array_equal(_active_damping(planning), expected_damping)
    assert np.array_equal(_active_armature(execution), expected_armature)
    assert np.array_equal(_active_armature(planning), expected_armature)
    # 执行模型其余自由度（球 free joint）不被误改
    assert np.all(
        execution.model.dof_damping[
            np.setdiff1d(
                np.arange(execution.model.nv), _active_dof_addresses(execution)
            )
        ]
        == 0.0
    )


def test_env_pair_parity_passes_for_fresh_pair(env_pair) -> None:
    """新构建环境对通过 parity 断言（默认调用与显式调用均通过）。"""
    execution, planning = env_pair
    assert_r1d_env_parity(execution, planning)
    # 执行器与时间步/积分器逐项一致
    exec_ids = [int(a) for a in execution.binding.actuator_ids]
    plan_ids = [int(a) for a in planning.binding.actuator_ids]
    assert exec_ids == plan_ids
    for field in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gear",
    ):
        assert np.array_equal(
            _actuator_rows(getattr(execution.model, field), exec_ids),
            _actuator_rows(getattr(planning.model, field), plan_ids),
        ), field
    assert np.array_equal(
        _actuator_rows(execution.model.actuator_biastype, exec_ids),
        _actuator_rows(planning.model.actuator_biastype, plan_ids),
    )
    assert float(execution.model.opt.timestep) == pytest.approx(
        float(planning.model.opt.timestep), abs=TIMESTEP_ATOL
    )
    assert int(execution.model.opt.integrator) == int(
        planning.model.opt.integrator
    )


@pytest.mark.parametrize("field", ["dof_damping", "dof_armature"])
def test_parity_rejects_joint_dynamics_mismatch(scene, field: str) -> None:
    """执行/规划关节动力学不一致时 parity 抛 ValueError（含字段名）。"""
    execution, planning = build_r1d_env_pair(
        scene,
        runtime_parameters=_runtime_parameters(),
        task_parameters=_task(),
    )
    dof = int(_active_dof_addresses(planning)[3])
    getattr(planning.model, field)[dof] += 0.5
    with pytest.raises(ValueError) as excinfo:
        assert_r1d_env_parity(execution, planning)
    assert field in str(excinfo.value), str(excinfo.value)


@pytest.mark.parametrize(
    "field",
    [
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gear",
    ],
)
def test_parity_rejects_actuator_mismatch(scene, field: str) -> None:
    """执行/规划执行器参数不一致时 parity 抛 ValueError（含字段名）。"""
    execution, planning = build_r1d_env_pair(
        scene,
        runtime_parameters=_runtime_parameters(),
        task_parameters=_task(),
    )
    actuator_id = int(planning.binding.actuator_ids[0])
    getattr(planning.model, field)[actuator_id, 0] += 1.0
    with pytest.raises(ValueError) as excinfo:
        assert_r1d_env_parity(execution, planning)
    assert field in str(excinfo.value), str(excinfo.value)


def test_parity_rejects_biastype_mismatch(scene) -> None:
    """执行/规划执行器类型（biastype）不一致时 parity 抛 ValueError。"""
    execution, planning = build_r1d_env_pair(
        scene,
        runtime_parameters=_runtime_parameters(),
        task_parameters=_task(),
    )
    actuator_id = int(planning.binding.actuator_ids[0])
    execution_id = int(execution.binding.actuator_ids[0])
    original = int(execution.model.actuator_biastype[execution_id])
    planning.model.actuator_biastype[actuator_id] = (original + 1) % 4
    with pytest.raises(ValueError) as excinfo:
        assert_r1d_env_parity(execution, planning)
    assert "biastype" in str(excinfo.value), str(excinfo.value)


def test_parity_rejects_timestep_and_integrator_mismatch(scene) -> None:
    """执行/规划模型 opt.timestep / opt.integrator 不一致时抛 ValueError。"""
    execution, planning = build_r1d_env_pair(
        scene,
        runtime_parameters=_runtime_parameters(),
        task_parameters=_task(),
    )
    original_timestep = float(planning.model.opt.timestep)
    planning.model.opt.timestep = original_timestep + 1e-6
    with pytest.raises(ValueError) as excinfo:
        assert_r1d_env_parity(execution, planning)
    assert "timestep" in str(excinfo.value), str(excinfo.value)
    planning.model.opt.timestep = original_timestep

    original_integrator = int(planning.model.opt.integrator)
    # MuJoCo 积分器取值 0..3（EULER/RK4/IMPLICIT/IMPLICITFAST）
    planning.model.opt.integrator = (original_integrator + 1) % 4
    with pytest.raises(ValueError) as excinfo:
        assert_r1d_env_parity(execution, planning)
    assert "integrator" in str(excinfo.value), str(excinfo.value)


def test_timestep_consistency_accepts_equal_and_rejects_divergence(
    env_pair,
) -> None:
    """四方 dt 相等通过；任一来源分叉 1e-12 以上即拒绝。"""
    execution, planning = env_pair
    dt = float(execution.model.opt.timestep)
    assert dt == pytest.approx(execution.dt, abs=TIMESTEP_ATOL)
    # 全相等：通过（config.dt / runtime.dt / 两模型 timestep 四方）
    assert_r1d_timestep_consistency(
        dt, dt, execution.model, planning.model
    )
    # config.dt 分叉
    with pytest.raises(ValueError, match="dt 身份不一致"):
        assert_r1d_timestep_consistency(
            dt + 1e-9, dt, execution.model, planning.model
        )
    # runtime.dt 分叉
    with pytest.raises(ValueError, match="dt 身份不一致"):
        assert_r1d_timestep_consistency(
            dt, dt + 1e-9, execution.model, planning.model
        )
    # 规划模型 timestep 分叉
    original = float(planning.model.opt.timestep)
    planning.model.opt.timestep = original + 1e-9
    try:
        with pytest.raises(ValueError, match="dt 身份不一致"):
            assert_r1d_timestep_consistency(
                dt, dt, execution.model, planning.model
            )
    finally:
        planning.model.opt.timestep = original


def test_build_pair_rejects_ball_physics_mismatch(scene) -> None:
    """显式 ball_physics 与场景组装结果不一致时构建即拒绝（单一来源）。"""
    other = BallPhysicsConfig(
        ball_radius=0.0343,
        bounce_restitution=0.70,
        bounce_friction=0.90,
        ball_mass=0.060,
        source="tmp-test",
        provisional=True,
    )
    with pytest.raises(ValueError) as excinfo:
        build_r1d_env_pair(
            scene,
            runtime_parameters=_runtime_parameters(),
            task_parameters=_task(),
            ball_physics=other,
        )
    assert "球物理" in str(excinfo.value), str(excinfo.value)


def test_build_pair_uses_explicit_joint_dynamics(scene) -> None:
    """显式 joint_dynamics 覆盖生效，且两侧逐项一致（parity 通过）。"""
    dynamics = JointDynamicsConfig(
        dof_damping=np.full(7, 1.5, dtype=np.float64),
        dof_armature=np.full(7, 0.5, dtype=np.float64),
        source="unit-test",
        provisional=True,
    )
    execution, planning = build_r1d_env_pair(
        scene,
        runtime_parameters=_runtime_parameters(),
        task_parameters=_task(),
        joint_dynamics=dynamics,
    )
    assert np.array_equal(_active_damping(execution), dynamics.dof_damping)
    assert np.array_equal(_active_damping(planning), dynamics.dof_damping)
    assert np.array_equal(_active_armature(execution), dynamics.dof_armature)
    assert np.array_equal(_active_armature(planning), dynamics.dof_armature)
    assert_r1d_env_parity(execution, planning)


def test_build_planning_env_parity_with_execution(env_pair) -> None:
    """规划环境工厂单建路径与执行环境的关节动力学/执行器/球初态一致。"""
    execution, _ = env_pair
    planning = build_r1d_planning_env(
        _profile(), _runtime_parameters(), _task()
    )
    assert isinstance(planning, ProfilePlanningEnv)
    assert np.array_equal(_active_damping(planning), _active_damping(execution))
    assert np.array_equal(
        _active_armature(planning), _active_armature(execution)
    )
    exec_ids = [int(a) for a in execution.binding.actuator_ids]
    plan_ids = [int(a) for a in planning.binding.actuator_ids]
    assert np.array_equal(
        _actuator_rows(execution.model.actuator_gainprm, exec_ids),
        _actuator_rows(planning.model.actuator_gainprm, plan_ids),
    )
    assert float(planning.model.opt.timestep) == pytest.approx(
        float(execution.model.opt.timestep), abs=TIMESTEP_ATOL
    )


# ---------------------------------------------------------------- A-103 球初态


def test_planning_and_execution_initial_ball_match_task(env_pair) -> None:
    """构造后执行物理球与规划虚拟球初态都等于 task 球初态。"""
    execution, planning = env_pair
    task = _task()
    exec_pos, exec_vel = execution.get_ball_state()
    plan_pos, plan_vel = planning.get_ball_state()
    assert np.array_equal(exec_pos, task.initial_ball_position)
    assert np.array_equal(exec_vel, task.initial_ball_velocity)
    assert np.array_equal(plan_pos, task.initial_ball_position)
    assert np.array_equal(plan_vel, task.initial_ball_velocity)


def test_planning_reset_restores_initial_ball(env_pair) -> None:
    """规划虚拟球被改写后 reset 恢复 task 球初态（reset 基准语义）。"""
    _, planning = env_pair
    task = _task()
    planning.set_ball_state(
        np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])
    )
    moved_pos, _ = planning.get_ball_state()
    assert np.array_equal(moved_pos, np.array([1.0, 2.0, 3.0]))
    planning.reset()
    pos, vel = planning.get_ball_state()
    assert np.array_equal(pos, task.initial_ball_position)
    assert np.array_equal(vel, task.initial_ball_velocity)


def test_main_bundle_reset_preserves_ball_parity() -> None:
    """主 episode bundle.reset() 语义保留：执行/规划球状态一致且为初态。"""
    parser = v12._build_parser()
    argv = [
        "--robot-config",
        "configs/robots/r1d_right.yaml",
        "--seed",
        "42",
        "--no-plot",
    ]
    args = parser.parse_args(argv)
    explicit = v12._explicit_cli_actions(parser, argv)
    config = v12.resolve_v12_config(args, explicit)

    bundle = build_v12_robot(config)
    assert isinstance(bundle, object)
    bundle.reset()
    exec_pos, exec_vel = bundle.execution.get_ball_state()
    plan_pos, plan_vel = bundle.planning.get_ball_state()
    task = _task()
    assert np.array_equal(exec_pos, task.initial_ball_position)
    assert np.array_equal(exec_vel, task.initial_ball_velocity)
    assert np.array_equal(plan_pos, task.initial_ball_position)
    assert np.array_equal(plan_vel, task.initial_ball_velocity)
