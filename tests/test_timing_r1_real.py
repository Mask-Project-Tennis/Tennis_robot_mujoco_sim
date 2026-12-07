"""R1-11：timed 四阶段执行物理与预测同源的真实克隆对照测试。

在真实 R1D 执行环境（``ProfileSimEnv``，配置来自 ``configs/``）上执行一步
``SimComponent`` 后，用 ``clone_prediction_environment`` 克隆的隔离环境重放
同一控制，逐步对照 qpos/qvel/球状态，证明 WAIT/ACTIVE/策略停止/正常恢复
四个相位与预测共用同一物理原语（不 mock 安全器、不放宽任何容差）。

两模式（torque/position）的整回合等价由 R1-14 八回合重跑覆盖；本文件锁定
执行/预测物理同源这一更强的不变量。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.ilqt.components.predictive_safety import (
    PredictiveSafetyFilter,
    RecoveryWindow,
    clone_prediction_environment,
)
from src.ilqt.components.sim_component import SimComponent
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.tube_types import TubeConfig
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.profile_sim_env import ProfileSimEnv
from src.sim.sim_config import load_sim_task_config
from src.sim.tennis_scene import TennisSceneBundle, build_tennis_scene

REPO_ROOT = Path(__file__).resolve().parent.parent
_BALL_POS = np.array([-6.0, 3.0, 2.5], dtype=np.float64)
_BALL_VEL = np.array([0.5, -0.2, -0.1], dtype=np.float64)


@pytest.fixture(scope="module")
def r1d_scene() -> tuple[TennisSceneBundle, object]:
    """真实 R1D 右臂场景与运行参数（module 级共享；每用例重建 env）。"""
    profile = load_robot_profile(REPO_ROOT / "configs" / "robots" / "r1d_right.yaml")
    parameters = load_runtime_parameters(
        REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_right.yaml", profile
    )
    task = load_sim_task_config(REPO_ROOT / "configs" / "r1d_sim_right.yaml", profile)
    scene = build_tennis_scene(profile, parameters, task)
    return scene, parameters


def _make_env(
    scene: TennisSceneBundle, parameters: object, mode: str
) -> ProfileSimEnv:
    """按模式创建真实执行环境（R1-11：torque/position 两模式同源对照）。"""
    env = ProfileSimEnv(scene)
    if mode == "position":
        kp = getattr(parameters, "kp", None)
        kd = getattr(parameters, "kd", None)
        assert kp is not None and kd is not None
        env.configure_actuator_mode("position", kp, kd)
        env.configure_feedforward(True)
    else:
        env.configure_actuator_mode("torque")
        env.configure_feedforward(False)
    return env


def _build_limits(env: ProfileSimEnv) -> RobotLimits:
    """按执行环境模型构造最小限位（SimComponent 执行路径不读限位值）。"""
    nq = int(env.NQ if hasattr(env, "NQ") else env.model.nq)
    nu = int(env.NU if hasattr(env, "NU") else env.model.nu)
    model = env.model
    q_lower = np.array(model.jnt_range[:nq, 0], dtype=np.float64)
    q_upper = np.array(model.jnt_range[:nq, 1], dtype=np.float64)
    ctrl = np.array(model.actuator_ctrlrange[:nu], dtype=np.float64)
    return RobotLimits(
        q_lower=q_lower,
        q_upper=q_upper,
        qdot_max=np.full(nq, 1.0e3),
        qddot_max=np.full(nq, 1.0e5),
        u_min=ctrl[:, 0],
        u_max=ctrl[:, 1],
    )


def _execution_target() -> ExecutionTarget:
    """构造 accepted plan 的执行目标（数值与旧假 MPC 事实逐字一致）。"""
    return ExecutionTarget(
        k_hit=40,
        p_hit=np.array([0.3, 0.0, 1.0], dtype=np.float64),
        n_des=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )


def _build_component(
    env: ProfileSimEnv, *, mode: str = "position"
) -> SimComponent:
    """构建只含执行/安全事实的最小 SimComponent（构造不再接收 MPC）。"""
    nq = int(env.NQ if hasattr(env, "NQ") else env.model.nq)
    return SimComponent(
        env=env,  # type: ignore[arg-type]
        robot_limits=_build_limits(env),
        init_q=np.array(env.data.qpos[:nq], dtype=np.float64, copy=True),
        is_position_mode=(mode == "position"),
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=float(env.dt),
        always_collision=False,
    )


def _reset_env(env: ProfileSimEnv) -> None:
    env.reset()
    env.set_contact_observer(None)
    env.set_ball_state(_BALL_POS, _BALL_VEL)


def _assert_same_state(env: ProfileSimEnv, clone: ProfileSimEnv) -> None:
    """逐步对照 qpos/qvel/球状态（真实物理，不放宽容差）。"""
    np.testing.assert_array_equal(
        np.array(env.data.qpos, copy=True), np.array(clone.data.qpos, copy=True)
    )
    np.testing.assert_array_equal(
        np.array(env.data.qvel, copy=True), np.array(clone.data.qvel, copy=True)
    )
    ball_env = env.get_ball_state()
    ball_clone = clone.get_ball_state()
    assert ball_env is not None and ball_clone is not None
    np.testing.assert_array_equal(ball_env[0], ball_clone[0])
    np.testing.assert_array_equal(ball_env[1], ball_clone[1])


@pytest.mark.parametrize("mode", ["torque", "position"])
@pytest.mark.parametrize(
    "phase", ["waiting", "active", "policy_stop", "recovery"]
)
def test_timed_phase_step_matches_isolated_clone(
    r1d_scene: tuple[TennisSceneBundle, object],
    phase: str,
    mode: str,
) -> None:
    """四相位×两模式：真实执行一步与隔离克隆重放逐步逐位一致。"""
    scene, parameters = r1d_scene
    env = _make_env(scene, parameters, mode)
    _reset_env(env)
    comp = _build_component(env, mode=mode)
    arm = np.asarray(env.get_arm_state(), dtype=np.float64)
    nq = int(env.NQ if hasattr(env, "NQ") else env.model.nq)
    q_hold = arm[:nq].copy()
    clone = clone_prediction_environment(env)

    if phase == "waiting":
        comp.enable_timed_phase_contract()
        comp.prepare_execution_step(None, phase="waiting", physical_step=0)
        u_cmd = comp.wait_hold_control(arm, q_hold=q_hold)
        comp.execute_unplanned(
            u_cmd, control_source="startup_hold", physical_step=0
        )
    elif phase == "active":
        comp.enable_timed_phase_contract()
        comp.prepare_execution_step(
            _execution_target(), phase="active", physical_step=0
        )
        u_cmd = np.full(int(env.NU if hasattr(env, "NU") else env.model.nu), 0.01)
        comp.execute(u_cmd)
    elif phase == "policy_stop":
        comp.enable_timed_phase_contract()
        comp.prepare_execution_step(None, phase="policy_stop", physical_step=0)
        u_cmd = comp.stop_braking_control(arm)
        comp.execute_unplanned(
            u_cmd, control_source="policy_stop", physical_step=0
        )
    else:
        comp.enable_timed_phase_contract()
        comp.prepare_execution_step(None, phase="recovery", physical_step=0)
        u_cmd = comp.wait_hold_control(arm, q_hold=q_hold)
        comp.execute(u_cmd)

    clone.step_full(u_cmd)
    _assert_same_state(env, clone)


def test_timed_filter_never_uses_small_k_hit_exemption(monkeypatch) -> None:
    """R1-06：timed 相位不把协议/窗口倒计时当终段豁免预算。"""
    import src.ilqt.components.predictive_safety as safety_module
    from tests.test_timed_episode import _FakeFilterEnv, _make_limits

    calls: list[int | None] = []

    def fake_strict(
        x_prev, x_next, u_try, limits, dt, k_hit_remaining=99, env=None,
        actuator_mode=0,
    ):
        calls.append(k_hit_remaining)
        return True, ""

    monkeypatch.setattr(safety_module, "strict_braking_check", fake_strict)
    safety = PredictiveSafetyFilter(
        _FakeFilterEnv(nq=3),
        _make_limits(3),
        is_position_mode=True,
        arm_nq=3,
        enable_x_wall=False,
        recovery_tail_control=lambda arm: np.zeros(3, dtype=np.float64),
        x_wall_body_names=(),
    )
    safety.k_hit_remaining = 5
    safety.set_timed_braking_continuation(True)
    reason = safety._finite_recovery_reason(
        np.zeros(3), np.zeros(6), RecoveryWindow(0, 3, 0)
    )
    assert reason is None
    assert calls, "有限恢复必须执行续段硬检查"
    assert all(value is None for value in calls), calls
