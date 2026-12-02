"""R4-03：力矩制动/保持的重力前馈单源与静态保持语义。"""

from __future__ import annotations

import numpy as np
import pytest

from src.ilqt.components.execution_physics import (
    gravity_feedforward,
    make_gravity_feedforward,
)
from src.ilqt.components.predictive_safety import braking_control
from src.sim.episode.post_hit import post_hit_hold_control
from src.sim.robot_adapters.rm65 import _build_rm65_v12_robot
from tests.test_v12_shared_pipeline import _RM65_SHORT_ARGV, _parse_and_resolve


@pytest.fixture(scope="module")
def rm65_env():
    """构造真实 RM65 执行环境（V12 bundle）。"""
    _, cfg = _parse_and_resolve(list(_RM65_SHORT_ARGV))
    env = _build_rm65_v12_robot(cfg).execution
    try:
        env.reset()
    except Exception:  # noqa: BLE001, S110 - reset 失败不影响本测试构造
        pass
    return env


def test_gravity_holds_arm_static(rm65_env) -> None:
    """u=g(q) 施加 0.1 s：RM65 初始构型应保持静止（不靠阻尼）。"""
    q0 = rm65_env.data.qpos[:6].copy()
    g = gravity_feedforward(rm65_env, rm65_env.get_arm_state())
    assert g.shape == (6,)
    assert np.isfinite(g).all()
    assert np.linalg.norm(g) > 1.0  # 重力不为零
    for _ in range(20):
        u = gravity_feedforward(rm65_env, rm65_env.get_arm_state())
        rm65_env.step(u)
    np.testing.assert_allclose(rm65_env.data.qpos[:6], q0, atol=1e-10)


def test_braking_control_torque_adds_gravity_and_position_ignores_it(rm65_env) -> None:
    """力矩制动 = -20*qdot + g；位置模式忽略 gravity（伺服自身抗重力）。"""
    state = rm65_env.get_arm_state()
    g = gravity_feedforward(rm65_env, state)
    torque = braking_control(
        state, is_position_mode=False, nq=6, gravity=g
    )
    np.testing.assert_allclose(
        torque, -20.0 * state[6:] + g, rtol=0.0, atol=1e-12
    )
    position = braking_control(
        state, is_position_mode=True, nq=6, gravity=g
    )
    np.testing.assert_array_equal(position, state[:6])


def test_post_hit_hold_control_torque_uses_gravity() -> None:
    """尾段保持控制：力矩模式保持当前 q 且叠加 g；与位置模式互斥。"""
    state = np.zeros(12, dtype=np.float64)
    state[6:] = 0.0
    gravity = np.arange(6, dtype=np.float64)
    torque = post_hit_hold_control(
        state, is_position_mode=False, nq=6, control_bounds=None,
        gravity=gravity,
    )
    np.testing.assert_allclose(torque, gravity, rtol=0.0, atol=1e-12)
    position = post_hit_hold_control(
        state, is_position_mode=True, nq=6, control_bounds=None,
        gravity=gravity,
    )
    np.testing.assert_array_equal(position, state[:6])


def test_make_gravity_feedforward_reuses_scratch(rm65_env) -> None:
    """闭包复用 MjData，且与直接调用逐位一致。"""
    state = rm65_env.get_arm_state()
    fn = make_gravity_feedforward(rm65_env)
    direct = gravity_feedforward(rm65_env, state)
    np.testing.assert_array_equal(fn(state), direct)


def test_gravity_fake_env_returns_zeros() -> None:
    """无真实 MjModel 的轻量替身：零前馈且不崩溃（能力边界显式）。"""
    class _Fake:
        data = object()

    state = np.zeros(12, dtype=np.float64)
    g = gravity_feedforward(_Fake(), state)
    np.testing.assert_array_equal(g, np.zeros(6))
