"""R4-02：击球点 refiner 必须在独立克隆环境上运行，不得触碰 live 执行状态。"""

from __future__ import annotations

import types

import mujoco
import numpy as np
import pytest

from src.ilqt.mpc_controller import MPCController
from src.ilqt.strategies.hit_point_refiner import HybridRefiner
from tests.test_hit_point_refiner import _build_env, _build_limits


class _RecordingMutatingRefiner:
    """refiner 桩：记录收到的 env 并尝试污染它的模型/数据/缓存。"""

    def __init__(self) -> None:
        self.seen_envs: list[object] = []

    def refine(self, *, env: object, **_: object) -> object:
        self.seen_envs.append(env)
        data = env.data  # type: ignore[attr-defined]
        data.qpos[:] = 9.0
        data.qvel[:] = -3.0
        data.qacc_warmstart[:] = 5.0
        data.time += 1.0
        model = env.model  # type: ignore[attr-defined]
        if getattr(model, "geom_contype", None) is not None:
            model.geom_contype[:] = 0
        return types.SimpleNamespace(p_hit=np.zeros(3), k_hit=0, log="stub")


def _minimal_model_data() -> tuple[mujoco.MjModel, mujoco.MjData]:
    xml = """
    <mujoco>
      <worldbody>
        <body name="arm">
          <joint name="j0" type="hinge"/>
          <geom name="arm_geom" size="0.05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)


class _FakeEnv:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.NQ = 1
        self.NU = 1
        self.NX = 2
        self.dt = 0.005


def _controller(env: object, refiner: object) -> MPCController:
    controller = MPCController.__new__(MPCController)
    controller._env = env
    controller._refiner = refiner
    return controller


def test_refiner_runs_on_clone_and_live_env_is_untouched() -> None:
    """refiner 收到独立克隆；其写操作不得改变 live MjData。"""
    model, data = _minimal_model_data()
    data.qpos[0] = 0.25
    data.qvel[0] = 0.5
    data.time = 0.15
    mujoco.mj_forward(model, data)
    before = {
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "qacc_warmstart": data.qacc_warmstart.copy(),
        "time": float(data.time),
         "contype": model.geom_contype.copy(),
    }
    env = _FakeEnv(model, data)
    refiner = _RecordingMutatingRefiner()
    controller = _controller(env, refiner)

    controller._refine_preserving_live_env()

    assert len(refiner.seen_envs) == 1
    assert refiner.seen_envs[0] is not env
    assert np.array_equal(data.qpos, before["qpos"])
    assert np.array_equal(data.qvel, before["qvel"])
    assert np.array_equal(data.qacc_warmstart, before["qacc_warmstart"])
    assert float(data.time) == before["time"]
    assert np.array_equal(model.geom_contype, before["contype"])


def test_real_rm65_hybrid_refiner_preserves_live_kinematics_and_model() -> None:
    """R4-02：真实 HybridRefiner 的 IK/轨迹预测不得留下 live 副作用。"""
    env = _build_env()
    limits = _build_limits(env)
    refiner = HybridRefiner(
        shoulder_pos=np.array([-0.1, -0.22693, 1.302645]),
        workspace_radius=0.90,
    )
    controller = _controller(env, refiner)
    arm_state = env.get_arm_state()
    p_hit = env.get_ee_pos().copy()
    before_ee_vel = env.get_ee_vel().copy()
    before_contype = env.model.geom_contype.copy()
    before_conaffinity = env.model.geom_conaffinity.copy()
    before_pair_margin = env.model.pair_margin.copy()
    before_qpos = env.data.qpos.copy()
    before_qvel = env.data.qvel.copy()
    before_warmstart = env.data.qacc_warmstart.copy()
    before_time = float(env.data.time)

    controller._refine_preserving_live_env(
        p_hit=p_hit,
        k_hit=100,
        remaining=200,
        arm_state=arm_state,
        robot_limits=limits,
    )

    np.testing.assert_array_equal(env.model.geom_contype, before_contype)
    np.testing.assert_array_equal(env.model.geom_conaffinity, before_conaffinity)
    np.testing.assert_array_equal(env.model.pair_margin, before_pair_margin)
    np.testing.assert_array_equal(env.data.qpos, before_qpos)
    np.testing.assert_array_equal(env.data.qvel, before_qvel)
    np.testing.assert_array_equal(env.data.qacc_warmstart, before_warmstart)
    assert float(env.data.time) == before_time
    np.testing.assert_array_equal(env.get_ee_vel(), before_ee_vel)


class _MutatingFailingRefiner:
    def refine(self, *, env: object, **_: object) -> object:
        env.model.geom_contype[:] = 0
        env.model.geom_conaffinity[:] = 0
        env._jacp_cache = np.full((3, env.model.nv), 7.0)  # type: ignore[attr-defined]
        env._cached_ball_state = (np.full(3, 9.0), np.full(3, 9.0))  # type: ignore[attr-defined]
        raise RuntimeError("synthetic refine failure")


def test_refiner_exception_leaves_live_env_intact_and_propagates() -> None:
    """refiner 异常：克隆上的污染不外溢，异常原样传播。"""
    model, data = _minimal_model_data()
    mujoco.mj_forward(model, data)
    env = _FakeEnv(model, data)
    before_contype = model.geom_contype.copy()
    before_conaffinity = model.geom_conaffinity.copy()
    controller = _controller(env, _MutatingFailingRefiner())

    try:
        controller._refine_preserving_live_env()
    except RuntimeError as exc:
        assert "synthetic refine failure" in str(exc)
    else:  # pragma: no cover - 必须抛出
        raise AssertionError("refiner 异常必须原样传播")

    np.testing.assert_array_equal(model.geom_contype, before_contype)
    np.testing.assert_array_equal(model.geom_conaffinity, before_conaffinity)
    assert getattr(env, "_jacp_cache", None) is None
    assert getattr(env, "_cached_ball_state", None) is None


class _ReadOnlyCacheEnv(_FakeEnv):
    """clone 拷贝只读 property 时不得失败（真实环境的只读属性保护）。"""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        super().__init__(model, data)
        self._cached = (np.zeros(3), np.zeros(3), np.zeros(1))

    @property
    def _cached_ball_state(self):
        return self._cached

    @_cached_ball_state.setter
    def _cached_ball_state(self, value):
        raise AttributeError("read-only cached ball state")


def test_clone_with_read_only_cache_property_fails_closed() -> None:
    """R5-03：只读观测缓存无法隔离时必须在计算前拒绝，不能共享 live 状态。"""
    model, data = _minimal_model_data()
    env = _ReadOnlyCacheEnv(model, data)
    refiner = _RecordingMutatingRefiner()
    controller = _controller(env, refiner)

    with pytest.raises(RuntimeError, match="预测隔离失败"):
        controller._refine_preserving_live_env()
    assert refiner.seen_envs == []


def test_real_hybrid_refiner_ik_restores_live_model_and_caches() -> None:
    """真实 HybridRefiner 通过克隆运行；live 缓存/模型/运动学全保持。"""
    env = _build_env()
    limits = _build_limits(env)
    arm_state = env.get_arm_state()
    env.set_arm_state(arm_state)
    mujoco.mj_forward(env.model, env.data)
    p_hit = env.get_ee_pos().copy()
    refiner = HybridRefiner(
        shoulder_pos=np.array([-0.1, -0.22693, 1.302645]),
        workspace_radius=0.90,
    )
    controller = _controller(env, refiner)

    before = {
        "qpos": np.array(env.data.qpos, copy=True),
        "qvel": np.array(env.data.qvel, copy=True),
        "qacc_warmstart": np.array(env.data.qacc_warmstart, copy=True),
        "time": float(env.data.time),
        "contype": np.array(env.model.geom_contype, copy=True),
        "conaffinity": np.array(env.model.geom_conaffinity, copy=True),
        "pair_margin": np.array(env.model.pair_margin, copy=True),
        "ee_vel": env.get_ee_vel().copy(),
        "cached_ball": getattr(env, "_cached_ball_state", None),
    }

    controller._refine_preserving_live_env(
        p_hit=p_hit, k_hit=234, remaining=240,
        arm_state=arm_state, robot_limits=limits,
    )

    np.testing.assert_array_equal(env.data.qpos, before["qpos"])
    np.testing.assert_array_equal(env.data.qvel, before["qvel"])
    np.testing.assert_array_equal(env.data.qacc_warmstart, before["qacc_warmstart"])
    assert float(env.data.time) == before["time"]
    np.testing.assert_array_equal(env.model.geom_contype, before["contype"])
    np.testing.assert_array_equal(env.model.geom_conaffinity, before["conaffinity"])
    if before["pair_margin"].size:
        np.testing.assert_array_equal(env.model.pair_margin, before["pair_margin"])
    np.testing.assert_allclose(env.get_ee_vel(), before["ee_vel"], rtol=0.0, atol=1e-12)
    assert getattr(env, "_cached_ball_state", None) == before["cached_ball"]


class _BallFakeEnv(_FakeEnv):
    """带球状态的最小执行环境（R5-03 观测所有权回归）。"""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        super().__init__(model, data)
        self._ball_pos = np.array([1.0, 2.0, 3.0])
        self._ball_vel = np.array([4.0, 5.0, 6.0])

    def get_ball_pos(self) -> np.ndarray:
        return self._ball_pos.copy()

    def get_ball_vel(self) -> np.ndarray:
        return self._ball_vel.copy()

    def set_ball_state(self, pos: np.ndarray, vel: np.ndarray) -> None:
        self._ball_pos = np.array(pos, dtype=np.float64, copy=True)
        self._ball_vel = np.array(vel, dtype=np.float64, copy=True)


class _BallReadingRefiner:
    def __init__(self) -> None:
        self.seen_pos: np.ndarray | None = None
        self.seen_vel: np.ndarray | None = None

    def refine(self, *, env: object, **_: object) -> object:
        self.seen_pos = np.asarray(env.get_ball_pos()).copy()  # type: ignore[attr-defined]
        self.seen_vel = np.asarray(env.get_ball_vel()).copy()  # type: ignore[attr-defined]
        return types.SimpleNamespace(p_hit=np.zeros(3), k_hit=0, log="stub")


def test_planning_observation_is_written_only_to_isolated_copy() -> None:
    """R5-03：规划观测只进 refiner 克隆；live 球位/球速不得被改写。"""
    model, data = _minimal_model_data()
    env = _BallFakeEnv(model, data)
    refiner = _BallReadingRefiner()
    controller = _controller(env, refiner)
    before_pos = env.get_ball_pos()
    before_vel = env.get_ball_vel()
    obs_pos = np.array([-1.0, -2.0, -3.0])
    obs_vel = np.array([-4.0, -5.0, -6.0])

    controller._refine_preserving_live_env(
        ball_pos=obs_pos, ball_vel=obs_vel, p_hit=np.zeros(3), k_hit=10,
        remaining=50, arm_state=np.zeros(2),
    )

    np.testing.assert_allclose(refiner.seen_pos, obs_pos)
    np.testing.assert_allclose(refiner.seen_vel, obs_vel)
    np.testing.assert_allclose(env.get_ball_pos(), before_pos)
    np.testing.assert_allclose(env.get_ball_vel(), before_vel)
