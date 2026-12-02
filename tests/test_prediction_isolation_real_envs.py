"""R6-C：预测隔离必须覆盖真实执行环境（RM65SimulationEnv / R1D ProfileSimEnv）。

只读 live 指纹：预测工作区/一步候选/克隆步进不得写 live MjData、模型碰撞
数组、观测缓存或估计器；clone 的球观测缓存不得与 live 共享。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.ilqt.components.execution_physics import ExecutionPhysicsFacts
from src.ilqt.components.predictive_safety import (
    PredictiveSafetyFilter,
    clone_prediction_environment,
)
from src.ilqt.robot_limits import RobotLimits
from src.robot.constants import INIT_Q_LEFT
from src.robot.robot_profile import default_rm65_profile_path, load_robot_profile
from src.sim.robot_adapters.rm65 import RM65SimulationEnv


class _FakePhysicsView:
    """提供真实环境下 filter 所需的只读执行事实。"""

    def prediction_facts(self) -> ExecutionPhysicsFacts:
        return ExecutionPhysicsFacts(
            k_hit=99,
            step=0,
            ball_was_hit=False,
            always_collision=False,
            ball_geom_id=-1,
            racket_geom_ids=(),
        )


def _fingerprint(env: Any) -> dict[str, Any]:
    data = env.data
    model = env.model
    estimator = getattr(env, "_estimator", None)
    cached = getattr(env, "_cached_ball_state", None)
    return {
        "qpos": np.array(data.qpos, copy=True),
        "qvel": np.array(data.qvel, copy=True),
        "qacc_warmstart": np.array(data.qacc_warmstart, copy=True),
        "act": np.array(data.act, copy=True) if data.act.size else np.array([]),
        "ctrl": np.array(data.ctrl, copy=True),
        "qfrc_applied": np.array(data.qfrc_applied, copy=True),
        "time": float(data.time),
        "ncon": int(data.ncon),
        "contype": np.array(model.geom_contype, copy=True),
        "conaffinity": np.array(model.geom_conaffinity, copy=True),
        "pair_margin": np.array(model.pair_margin, copy=True),
        "estimator": None
        if estimator is None
        else (
            np.array(estimator.state[0], copy=True),
            np.array(estimator.state[1], copy=True),
        ),
        "cached_ball": None
        if cached is None
        else (np.array(cached[0], copy=True), np.array(cached[1], copy=True)),
    }


def _assert_unchanged(before: dict[str, Any], after: dict[str, Any]) -> None:
    for key, value in before.items():
        other = after[key]
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, other, err_msg=key)
        elif isinstance(value, tuple) and value and isinstance(value[0], np.ndarray):
            for left, right in zip(value, other, strict=True):
                np.testing.assert_array_equal(left, right, err_msg=key)
        else:
            assert value == other, key


def _rm65_exec_env() -> RM65SimulationEnv:
    profile = load_robot_profile(default_rm65_profile_path())
    env = RM65SimulationEnv(Path(profile.model_path), dt=0.005)
    env.init_q_left = np.array(INIT_Q_LEFT, dtype=np.float64)
    return env


def _r1d_exec_env() -> Any:
    from tests.test_multi_robot_safety import _exec_env

    return _exec_env("right", "torque")


def _limits(env: Any) -> RobotLimits:
    if env.NU == 6:
        return RobotLimits.from_config(
            {}, dt=env.dt, ctrlrange=env.model.actuator_ctrlrange[: env.NU]
        )
    from tests.test_multi_robot_safety import _r1d_limits

    return _r1d_limits("right")


@pytest.mark.parametrize("env_factory", [_rm65_exec_env, _r1d_exec_env])
def test_clone_step_does_not_touch_real_live_env(env_factory: Any) -> None:
    env = env_factory()
    before = _fingerprint(env)
    clone = clone_prediction_environment(env)
    clone.step(np.zeros(env.NU, dtype=np.float64))
    _assert_unchanged(before, _fingerprint(env))
    # 未持有这些 Python 状态的环境不要求克隆新增属性；持有的必须是隔离副本。
    for attr in ("_estimator", "_preprocessor", "_cached_ball_state"):
        assert getattr(clone, attr, None) is None, attr


@pytest.mark.parametrize("env_factory", [_rm65_exec_env, _r1d_exec_env])
def test_clone_ball_cache_is_not_shared_with_live(env_factory: Any) -> None:
    env = env_factory()
    if env.NU == 6:
        # RM65SimulationEnv 也有观测缓存接口；先制造 live 缓存再克隆。
        env._cached_ball_state = (
            np.full(3, 1.5, dtype=np.float64),
            np.full(3, 0.5, dtype=np.float64),
        )
    live_cached_before = getattr(env, "_cached_ball_state", None)
    before = _fingerprint(env)
    clone = clone_prediction_environment(env)
    assert getattr(clone, "_cached_ball_state", None) is None
    clone._cached_ball_state = (
        np.full(3, 9.0, dtype=np.float64),
        np.full(3, 9.0, dtype=np.float64),
    )
    _assert_unchanged(before, _fingerprint(env))
    assert getattr(env, "_cached_ball_state", None) is live_cached_before


@pytest.mark.parametrize("env_factory", [_rm65_exec_env, _r1d_exec_env])
def test_real_filter_candidate_does_not_write_live(env_factory: Any) -> None:
    env = env_factory()
    safety = PredictiveSafetyFilter(
        env,
        _limits(env),
        is_position_mode=False,
        require_recovery_window=False,
        x_wall_body_names=(),
        enable_x_wall=False,
    )
    safety.bind_execution_physics(_FakePhysicsView())
    arm_state = np.asarray(env.get_arm_state(), dtype=np.float64)
    before = _fingerprint(env)
    u_cmd, is_safe = safety.filter(np.zeros(env.NU, dtype=np.float64), arm_state)
    after = _fingerprint(env)
    _assert_unchanged(before, after)
    assert np.asarray(u_cmd).shape == (env.NU,)
    assert isinstance(is_safe, bool)
