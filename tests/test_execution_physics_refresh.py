"""R6-A：FK/jac 查询刷新语义与主段/恢复窄物理步统一回归。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

MODEL_PATH = Path(__file__).resolve().parent.parent / "src" / "robot" / "rm65_model.xml"


@pytest.fixture()
def rm65_env():
    from src.sim.rm65_env import RM65Env

    env = RM65Env(MODEL_PATH)
    env.reset(np.zeros(env.NQ))
    env.set_ball_state(np.array([0.5, -0.2, 1.0]), np.array([0.0, 5.0, 0.0]))
    env.set_arm_collision(True)
    return env


def test_refresh_kinematic_queries_does_not_touch_integrator_state(rm65_env):
    from src.ilqt.components.execution_physics import refresh_kinematic_queries

    env = rm65_env
    env.step(np.zeros(env.NU))
    data = env.data
    before = {
        key: np.array(getattr(data, key), copy=True)
        for key in (
            "qpos",
            "qvel",
            "qacc_warmstart",
            "qacc",
            "ctrl",
            "qfrc_applied",
            "time",
        )
    }
    ncon = int(data.ncon)
    refresh_kinematic_queries(env)
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(data, key), value, err_msg=key)
    assert int(data.ncon) == ncon


def test_refresh_kinematic_queries_restores_correct_site_velocity(rm65_env):
    """只做 mj_kinematics 的查询在改 qpos 后会用陈旧 cdof；刷新必须修正。"""
    from src.ilqt.components.execution_physics import refresh_kinematic_queries

    env = rm65_env
    model = env.model
    data = env.data
    base = env.get_arm_state()
    qdot = np.linspace(-0.6, 0.8, env.NQ)
    eps = 1e-6
    env._invalidate_jacobian_cache()
    # 构造“位置已变但只刷新 kinematics”的查询态：cdof 仍是旧位形。
    data.qpos[: env.NQ] = base[: env.NQ] + 0.05
    data.qvel[: env.NQ] = qdot
    import mujoco

    mujoco.mj_kinematics(model, data)
    env._invalidate_jacobian_cache()
    stale = env.get_ee_vel()
    # 独立中心差分：位置是 q 的函数，用 set_arm_state（含完整 forward）取。
    env.set_arm_state(np.concatenate([base[: env.NQ] + 0.05 + eps * qdot, np.zeros(env.NQ)]))
    p_plus = env.get_ee_pos()
    env.set_arm_state(np.concatenate([base[: env.NQ] + 0.05 - eps * qdot, np.zeros(env.NQ)]))
    p_minus = env.get_ee_pos()
    fd = (p_plus - p_minus) / (2.0 * eps)
    # 回到待查状态后显式刷新，速度应与独立差分一致。
    data.qpos[: env.NQ] = base[: env.NQ] + 0.05
    data.qvel[: env.NQ] = qdot
    refresh_kinematic_queries(env)
    fresh = env.get_ee_vel()
    np.testing.assert_allclose(fresh, fd, atol=2e-6, rtol=2e-6)
    assert np.max(np.abs(stale - fd)) > 1e-4


def test_recovery_main_steps_reuse_predict_state_primitive(rm65_env):
    """有限恢复主段与单步预测必须走同一个窄物理步函数。"""
    from src.ilqt.components.predictive_safety import PredictiveSafetyFilter
    from src.ilqt.robot_limits import RobotLimits

    env = rm65_env
    limits = RobotLimits.from_config(
        {}, dt=env.dt, ctrlrange=env.model.actuator_ctrlrange[: env.NU]
    )
    safety = PredictiveSafetyFilter(
        env,
        limits,
        is_position_mode=False,
        recovery_tail_control=lambda arm: np.zeros(env.NU, dtype=np.float64),
        require_recovery_window=False,
        x_wall_body_names=(),
        enable_x_wall=False,
    )
    view = _View()
    safety.bind_execution_physics(view)
    from src.ilqt.components.predictive_safety import RecoveryWindow

    safety.set_recovery_window(RecoveryWindow(physical_step=0, remaining_main_steps=2, remaining_post_hit_steps=1))
    ws = safety._ensure_workspace()
    calls: list[int] = []
    original = safety._advance_main_step

    def spy(workspace, u_try, *, index, ball_pre, enable_collision=None):
        calls.append(int(index))
        return original(
            workspace,
            u_try,
            index=index,
            ball_pre=ball_pre,
            enable_collision=enable_collision,
        )

    safety._advance_main_step = spy  # type: ignore[method-assign]
    reason = safety._finite_recovery_reason(
        np.zeros(env.NU), env.get_arm_state(), RecoveryWindow(0, 2, 1), ws
    )
    assert reason is None or isinstance(reason, str)
    assert calls == [0, 1]


class _View:
    def __init__(self) -> None:
        self._k_hit = 9
        self.ball_was_hit = False
        self._always_collision = False
        self._step_count = 0

    def prediction_facts(self):
        from src.ilqt.components.execution_physics import ExecutionPhysicsFacts

        return ExecutionPhysicsFacts(
            k_hit=self._k_hit,
            step=self._step_count,
            ball_was_hit=self.ball_was_hit,
            always_collision=self._always_collision,
            ball_geom_id=None,
            racket_geom_ids=None,
        )
