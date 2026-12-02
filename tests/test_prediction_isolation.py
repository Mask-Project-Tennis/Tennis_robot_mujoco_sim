"""R1-S04：隔离预测的 live 不变量与多步回放（RM65 真实模型）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

MODEL_PATH = Path(__file__).resolve().parent.parent / "src" / "robot" / "rm65_model.xml"


def _fingerprint(env: object) -> dict[str, object]:
    """抓取 live 环境全部可观测物理/缓存指纹（不含仅 Python 身份）。"""
    data = env.data  # type: ignore[attr-defined]
    model = env.model  # type: ignore[attr-defined]
    estimator = getattr(env, "_estimator", None)
    return {
        "qpos": np.array(data.qpos, copy=True),
        "qvel": np.array(data.qvel, copy=True),
        "qacc_warmstart": np.array(data.qacc_warmstart, copy=True),
        "act": np.array(data.act, copy=True) if data.act.size else np.array([]),
        "ctrl": np.array(data.ctrl, copy=True),
        "qfrc_applied": np.array(data.qfrc_applied, copy=True),
        "time": float(data.time),
        "contype": np.array(model.geom_contype, copy=True),
        "conaffinity": np.array(model.geom_conaffinity, copy=True),
        "pair_margin": np.array(model.pair_margin, copy=True),
        "estimator": None
        if estimator is None
        else (np.array(estimator.state[0], copy=True), np.array(estimator.state[1], copy=True)),
        "cached_ball": getattr(env, "_cached_ball_state", None),
    }


def _assert_same(before: dict[str, object], after: dict[str, object]) -> None:
    for key, value in before.items():
        other = after[key]
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, other, err_msg=key)
        elif isinstance(value, tuple) and value and isinstance(value[0], np.ndarray):
            for a, b in zip(value, other):  # type: ignore[arg-type]
                np.testing.assert_array_equal(a, b, err_msg=key)
        else:
            assert value == other, key


@pytest.fixture()
def rm65_env():
    from src.sim.rm65_env import RM65Env

    env = RM65Env(MODEL_PATH)
    env.reset(np.zeros(env.NQ))
    env.set_ball_state(np.array([0.5, -0.2, 1.0]), np.array([0.0, 5.0, 0.0]))
    env.set_arm_collision(True)
    return env


class _View:
    """SimComponent.prediction_facts 的最小 duck-type（只读）。"""

    def __init__(self, *, k_hit: int = 9, ball_was_hit: bool = False) -> None:
        self._k_hit = k_hit
        self.ball_was_hit = ball_was_hit
        self._always_collision = False
        self._step_count = 3
        self.calls: list[str] = []

    def prediction_facts(self):
        from src.ilqt.components.execution_physics import ExecutionPhysicsFacts

        self.calls.append("facts")
        return ExecutionPhysicsFacts(
            k_hit=self._k_hit,
            step=self._step_count,
            ball_was_hit=self.ball_was_hit,
            always_collision=self._always_collision,
            ball_geom_id=None,
            racket_geom_ids=None,
        )


def _make_safety(env: object, *, view: object | None = None, window_required: bool = False):
    from src.ilqt.components.predictive_safety import PredictiveSafetyFilter
    from src.ilqt.robot_limits import RobotLimits

    limits = RobotLimits.from_config(
        {}, dt=env.dt, ctrlrange=env.model.actuator_ctrlrange[: env.NU]
    )
    safety = PredictiveSafetyFilter(
        env,
        limits,
        is_position_mode=False,
        require_recovery_window=window_required,
        recovery_tail_control=lambda arm: np.zeros(env.NU, dtype=np.float64)
        if window_required
        else None,
        x_wall_body_names=(),
        enable_x_wall=False,
    )
    if view is not None:
        safety.bind_execution_physics(view)
    return safety


class TestLiveIsolation:
    def test_success_path_leaves_live_state_and_model_untouched(self, rm65_env):
        env = rm65_env
        safety = _make_safety(env, view=_View())
        before = _fingerprint(env)
        safe_u, is_safe = safety.filter(np.zeros(env.NU), env.get_arm_state())
        assert is_safe
        assert safe_u.shape == (env.NU,)
        _assert_same(before, _fingerprint(env))

    def test_rejection_path_leaves_live_state_and_model_untouched(self, rm65_env):
        env = rm65_env
        safety = _make_safety(env, view=_View())

        class _RejectChecker:
            def __init__(self) -> None:
                self.count = 0

            def has_contact_at_q(self, q: np.ndarray) -> bool:
                self.count += 1
                return self.count > 1  # 层 0 放行，候选终态拒绝

        safety._contact_checker = _RejectChecker()
        before = _fingerprint(env)
        _, is_safe = safety.filter(np.zeros(env.NU), env.get_arm_state())
        assert not is_safe
        _assert_same(before, _fingerprint(env))

    def test_live_ball_estimator_is_not_read_by_filter(self, rm65_env, monkeypatch):
        """生产预测走物理真值，不调用执行层 get_ball_state（KF/缓存）。"""
        env = rm65_env
        safety = _make_safety(env, view=_View())

        def _boom(*args, **kwargs):
            raise AssertionError("filter 不应读取 live 球估计状态")

        monkeypatch.setattr(env, "get_ball_state", _boom)
        safe_u, is_safe = safety.filter(np.zeros(env.NU), env.get_arm_state())
        assert is_safe
        assert np.all(np.isfinite(safe_u))


class TestPredictionWorkspace:
    def test_clone_model_is_independent(self, rm65_env):
        from src.ilqt.components.predictive_safety import clone_prediction_environment

        env = rm65_env
        clone = clone_prediction_environment(env)
        original = np.array(env.model.geom_contype, copy=True)
        clone.model.geom_contype[:] = 0
        np.testing.assert_array_equal(env.model.geom_contype, original)
        clone.set_arm_collision(False)
        np.testing.assert_array_equal(env.model.geom_contype, original)

    def test_collision_gate_replays_execution_window(self, rm65_env):
        env = rm65_env
        view = _View(k_hit=9)
        safety = _make_safety(env, view=view)
        import src.ilqt.components.predictive_safety as ps

        recorded: list[tuple[int, float]] = []
        original = ps.collision_gate_enabled

        def _record(*, ball_was_hit, always_collision, k_hit, distance):
            recorded.append((int(k_hit), float(distance)))
            return original(
                ball_was_hit=ball_was_hit,
                always_collision=always_collision,
                k_hit=k_hit,
                distance=distance,
            )

        ps.collision_gate_enabled = _record  # type: ignore[assignment]
        try:
            safety.filter(np.zeros(env.NU), env.get_arm_state())
        finally:
            ps.collision_gate_enabled = original  # type: ignore[assignment]
        assert recorded, "过滤过程应至少经过一次执行层碰撞门控"
        assert recorded[0][0] == 9

    def test_multistep_recovery_does_not_touch_live(self, rm65_env):
        from src.ilqt.components.predictive_safety import RecoveryWindow

        env = rm65_env
        safety = _make_safety(env, view=_View(k_hit=9), window_required=True)
        safety.set_recovery_window(
            RecoveryWindow(physical_step=10, remaining_main_steps=2, remaining_post_hit_steps=2)
        )
        before = _fingerprint(env)
        _, is_safe = safety.filter(np.zeros(env.NU), env.get_arm_state())
        assert isinstance(is_safe, bool)
        _assert_same(before, _fingerprint(env))


class TestFailClosed:
    def test_isolation_exception_fails_closed_without_live_writes(self, rm65_env, monkeypatch):
        env = rm65_env
        safety = _make_safety(env, view=_View())
        import src.ilqt.components.predictive_safety as ps

        def _boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(ps._PredictionWorkspace, "create", staticmethod(_boom))
        before = _fingerprint(env)
        safe_u, is_safe = safety.filter(np.zeros(env.NU), env.get_arm_state())
        assert not is_safe
        assert "prediction isolation failed" in (safety.last_stop_reason or "")
        assert np.all(np.isfinite(safe_u))
        _assert_same(before, _fingerprint(env))

    def test_recovery_gate_k_hit_follows_execution_counter(self, rm65_env):
        from src.ilqt.components.predictive_safety import RecoveryWindow

        env = rm65_env
        safety = _make_safety(env, view=_View(k_hit=9), window_required=True)
        import src.ilqt.components.predictive_safety as ps

        recorded: list[int] = []
        original = ps.collision_gate_enabled

        def _record(*, ball_was_hit, always_collision, k_hit, distance):
            recorded.append(int(k_hit))
            return original(
                ball_was_hit=ball_was_hit,
                always_collision=always_collision,
                k_hit=k_hit,
                distance=distance,
            )

        ps.collision_gate_enabled = _record  # type: ignore[assignment]
        try:
            safety.set_recovery_window(
                RecoveryWindow(physical_step=3, remaining_main_steps=3, remaining_post_hit_steps=2)
            )
            safety.filter(np.zeros(env.NU), env.get_arm_state())
        finally:
            ps.collision_gate_enabled = original  # type: ignore[assignment]
        # 候选一步预测 + 有限恢复主段逐步：k_hit 必须随预测索引递减
        assert 9 in recorded and 8 in recorded and 7 in recorded


class TestR1DBinding:
    def test_r1d_runner_binds_execution_physics(self):
        source = (
            Path(__file__).resolve().parent.parent / "src" / "sim" / "r1d_runner.py"
        ).read_text(encoding="utf-8")
        assert "bind_execution_physics" in source


class TestPhaseExplicitAndExceptions:
    """R1-P01 相位显式 + R2-P01 异常 fail-closed。"""

    def test_tail_only_window_enables_collision_for_first_prediction(self, rm65_env):
        import src.ilqt.components.predictive_safety as ps
        from src.ilqt.components.predictive_safety import RecoveryWindow

        env = rm65_env
        safety = _make_safety(env, view=_View(k_hit=9), window_required=True)
        recorded: list[bool] = []
        original = ps._PredictionWorkspace.set_collision

        def _record(self, enabled: bool) -> None:
            recorded.append(bool(enabled))
            original(self, bool(enabled))

        ps._PredictionWorkspace.set_collision = _record  # type: ignore[method-assign]
        try:
            safety.set_recovery_window(
                RecoveryWindow(
                    physical_step=3,
                    remaining_main_steps=0,
                    remaining_post_hit_steps=2,
                )
            )
            safety.filter(np.zeros(env.NU), env.get_arm_state())
        finally:
            ps._PredictionWorkspace.set_collision = original  # type: ignore[method-assign]
        # tail-only 相位：候选首步与尾段每一步都必须显式启用碰撞。
        assert recorded
        assert all(recorded)

    def test_prediction_exception_fails_closed_without_live_write(self, rm65_env):
        import src.ilqt.components.predictive_safety as ps
        from src.ilqt.components.predictive_safety import RecoveryWindow

        env = rm65_env
        safety = _make_safety(env, view=_View(k_hit=9), window_required=True)
        before = env.get_arm_state().copy()
        original = ps._PredictionWorkspace.step

        def _raise(self, u):
            raise RuntimeError("synthetic isolation failure")

        ps._PredictionWorkspace.step = _raise  # type: ignore[method-assign]
        try:
            safety.set_recovery_window(
                RecoveryWindow(
                    physical_step=3,
                    remaining_main_steps=0,
                    remaining_post_hit_steps=1,
                )
            )
            _u, is_safe = safety.filter(np.zeros(env.NU), env.get_arm_state())
        finally:
            ps._PredictionWorkspace.step = original  # type: ignore[method-assign]
        assert is_safe is False
        assert safety.emergency_stop_count == 1
        assert safety.last_stop_reason is not None
        assert "isolated prediction failed" in safety.last_stop_reason
        np.testing.assert_allclose(env.get_arm_state(), before)

    def test_clone_drops_observation_pipeline(self, rm65_env):
        from src.ilqt.components.predictive_safety import clone_prediction_environment

        env = rm65_env
        clone = clone_prediction_environment(env)
        assert clone._preprocessor is None
        assert clone._estimator is None
        assert getattr(clone, "_contact_observer", None) is None
        # 物理步进不触发 live 观测管线；clone 直接调用 env.step。
        clone.step(np.zeros(env.NU))
        assert clone._preprocessor is None


def test_workspace_fact_exception_is_fail_closed(rm65_env, monkeypatch):
    """R2-P01：facts/workspace 异常不得逃出 filter。"""
    safety = _make_safety(rm65_env)

    def _boom(self):
        raise RuntimeError("synthetic facts failure")

    monkeypatch.setattr(
        type(safety), "_ensure_workspace", _boom, raising=True
    )
    u, ok = safety.filter(np.zeros(int(safety._nu)), rm65_env.get_arm_state())

    assert ok is False
    assert safety.emergency_stop_count == 1
    assert safety.last_stop_reason is not None
    assert "prediction failed" in safety.last_stop_reason
    assert "synthetic facts failure" in safety.last_stop_reason
    assert np.all(np.isfinite(u))


def test_initial_contact_exception_is_fail_closed(rm65_env, monkeypatch):
    """R2-P01 层 0 接触事实异常同样 fail-closed。"""
    safety = _make_safety(rm65_env)

    class _RaisingChecker:
        def has_contact_at_q(self, q):
            raise RuntimeError("synthetic contact failure")

    safety._contact_checker = _RaisingChecker()
    u, ok = safety.filter(np.zeros(int(safety._nu)), rm65_env.get_arm_state())

    assert ok is False
    assert safety.emergency_stop_count == 1
    assert "synthetic contact failure" in str(safety.last_stop_reason)
    assert np.all(np.isfinite(u))


def test_clone_rejects_readonly_shared_observation_state() -> None:
    """R5-03：只读观测缓存 property 无法隔离时必须 fail-closed，不能共享 live。"""
    import mujoco

    from src.ilqt.components.predictive_safety import clone_prediction_environment

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco model="readonly-cache">
          <worldbody><body name="b"><joint name="j" type="hinge"/>
            <geom name="g" size="0.01"/></body></worldbody>
        </mujoco>
        """
    )

    class _ReadOnlyCacheEnv:
        def __init__(self) -> None:
            self.model = model
            self.data = mujoco.MjData(model)
            self.dt = 0.002
            self.NQ = 1
            self.NU = 1
            self.NX = 2

        @property
        def _cached_ball_state(self):
            return (object(), object())

    with pytest.raises(RuntimeError, match="预测隔离失败"):
        clone_prediction_environment(_ReadOnlyCacheEnv())
