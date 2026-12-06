"""R6-A：生产尾段 ``step_full`` 与 plain ``step`` 的物理/查询量等价性。

生产 post_hit 尾段通过 ``RM65Env.step_full``（物理步 + 观测）推进并随后
调用 ``check_x_wall_stop``（内部 ``refresh_kinematic_queries``）。oracle
复算若用 ``step`` + 同一刷新，必须与生产逐字段一致；若省略刷新，只允许
派生查询量（xpos/site_xpos）滞后，物理状态不得变化。本测试固定这一合同，
防止为凑 exact 让 oracle 复制 DUT 的观测副作用。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from mujoco import MjModel

from src.ilqt.components.predictive_safety import (
    clone_prediction_environment,
    refresh_kinematic_queries,
)
from src.robot.constants import INIT_Q
from src.sim.rm65_env import RM65Env

MODEL_PATH = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
_TORQUE = np.array([1.2, -0.8, 0.6, -0.4, 0.3, -0.2], dtype=np.float64)
_POSITION_TARGET = INIT_Q + np.array([0.05, -0.04, 0.03, -0.02, 0.01, -0.01])
_KP = np.full(6, 80.0)
_KD = np.full(6, 8.0)


def _build_env(mode: str) -> RM65Env:
    env = RM65Env(MODEL_PATH)
    if mode == "position":
        env.configure_actuator_mode("position", kp=_KP, kd=_KD)
    else:
        env.configure_actuator_mode("torque")
    x0 = np.concatenate([INIT_Q, np.zeros(6)]).astype(np.float64)
    env.set_arm_state(x0)
    return env


def _physical_snapshot(env: RM65Env) -> dict[str, np.ndarray]:
    refresh_kinematic_queries(env)
    return {
        "qpos": env.data.qpos.copy(),
        "qvel": env.data.qvel.copy(),
        "qacc": env.data.qacc.copy(),
        "ctrl": env.data.ctrl.copy(),
        "qfrc_applied": env.data.qfrc_applied.copy(),
        "xpos": env.data.xpos.copy(),
        "site_xpos": env.data.site_xpos.copy(),
    }


@pytest.mark.parametrize("mode", ["torque", "position"])
def test_plain_step_plus_refresh_equals_step_full(mode: str) -> None:
    """``step_full+refresh`` 与 ``step+refresh`` 物理/查询量逐位一致。"""
    observed = _build_env(mode)
    plain = _build_env(mode)
    refresh_kinematic_queries(observed)
    refresh_kinematic_queries(plain)

    u = _POSITION_TARGET if mode == "position" else _TORQUE
    for _ in range(5):
        observed_x, _, _ = observed.step_full(u)
        plain_x = plain.step(u)
        refresh_kinematic_queries(observed)
        refresh_kinematic_queries(plain)
        assert np.array_equal(observed_x, plain_x)
        snap_observed = _physical_snapshot(observed)
        snap_plain = _physical_snapshot(plain)
        for name, value in snap_observed.items():
            np.testing.assert_array_equal(value, snap_plain[name], err_msg=name)

    # S2 责任退出后执行环境只读物理真值：step_full 只多读一次真值，
    # 不推进滤波/缓存，两条路径的球态逐位一致。
    np.testing.assert_array_equal(
        observed.get_ball_truth_state()[0], plain.get_ball_truth_state()[0]
    )
    np.testing.assert_array_equal(
        observed.get_ball_truth_state()[1], plain.get_ball_truth_state()[1]
    )


@pytest.mark.parametrize("mode", ["torque", "position"])
def test_without_refresh_only_derived_geometry_differs(mode: str) -> None:
    """省略刷新只让派生查询量滞后；物理积分状态仍逐位一致。"""
    observed = _build_env(mode)
    plain = _build_env(mode)
    u = _POSITION_TARGET if mode == "position" else _TORQUE
    for _ in range(3):
        observed.step_full(u)
        plain.step(u)
        for name in ("qpos", "qvel", "qacc", "ctrl", "qfrc_applied"):
            np.testing.assert_array_equal(
                getattr(observed.data, name), getattr(plain.data, name), err_msg=name
            )

    # 两者都未刷新时派生量与物理状态对应同一时刻；刷新后应改变派生量而
    # 不改变物理状态（说明 refresh 只更新查询缓存）。
    stale_xpos = plain.data.xpos.copy()
    refresh_kinematic_queries(plain)
    np.testing.assert_array_equal(plain.data.qpos, observed.data.qpos)
    assert not np.array_equal(stale_xpos, plain.data.xpos)


def test_clone_prediction_environment_preserves_model_mode() -> None:
    """预测克隆保留执行器模式与模型副本（S2 后无执行层观测缓存需隔离）。"""
    env = _build_env("position")
    clone = clone_prediction_environment(env)
    assert clone._actuator_mode == env._actuator_mode
    assert clone.model is not env.model
    assert isinstance(clone.model, MjModel)
    np.testing.assert_allclose(clone.model.actuator_gainprm, env.model.actuator_gainprm)
