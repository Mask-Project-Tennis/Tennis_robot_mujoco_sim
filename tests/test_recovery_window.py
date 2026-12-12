"""T5：有限恢复窗口（RecoveryWindow）与多步恢复后续验证。

覆盖：窗口值校验、缺失窗口不改变旧一步语义、候选一步安全但有限制动
后继越界时必须拒绝、完整预算可行时通过、窗口只消费一次，以及尾段循环
每步提供 tail-only 窗口并在结束后清除。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.components.predictive_safety import (
    PredictiveSafetyFilter,
    RecoveryWindow,
)
from src.ilqt.robot_limits import RobotLimits
from src.sim.episode import post_hit
from tests.test_post_hit_deadline import _FakeTailExecutionHost


class _PassThroughPostHitSafety:
    """测试替身：显式提供必需 safety 协议，不改写控制/不拒绝。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None


    def filter(self, u: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        return np.asarray(u, dtype=np.float64).copy(), True


_PASS_THROUGH_SAFETY = _PassThroughPostHitSafety()



class _RecoveryEnv:
    """二维线性积分环境：q' = q + dt*qdot，qdot' = qdot + dt*u。"""

    dt = 0.001
    NU = 2
    NQ = 2
    actuator_mode = 0

    def __init__(self, *, q: np.ndarray, qdot: np.ndarray) -> None:
        self._arm_state = np.concatenate([q, qdot]).astype(np.float64)
        self._ball = (np.zeros(3), np.zeros(3))
        self.model = SimpleNamespace(
            actuator_ctrlrange=np.tile(
                np.array([-100.0, 100.0]), (self.NU, 1)
            )
        )
        self.update_kinematics_calls = 0

    @property
    def control_range(self) -> np.ndarray:
        return np.asarray(self.model.actuator_ctrlrange[: self.NU], dtype=np.float64)

    def get_arm_state(self) -> np.ndarray:
        return self._arm_state.copy()

    def set_arm_state(self, state: np.ndarray) -> None:
        self._arm_state = np.asarray(state, dtype=np.float64).copy()

    def get_ball_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self._ball[0].copy(), self._ball[1].copy()

    def set_ball_state(self, pos: np.ndarray, vel: np.ndarray) -> None:
        self._ball = (
            np.asarray(pos, dtype=np.float64).copy(),
            np.asarray(vel, dtype=np.float64).copy(),
        )

    def step_from_state(
        self, state: np.ndarray, u: np.ndarray
    ) -> np.ndarray:
        x = np.asarray(state, dtype=np.float64)
        nq = self.NQ
        q_next = x[:nq] + self.dt * x[nq:]
        qdot_next = x[nq:] + self.dt * np.asarray(u, dtype=np.float64)
        return np.concatenate([q_next, qdot_next])

    def update_kinematics(self) -> None:
        self.update_kinematics_calls += 1

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(2, dtype=np.float64)


class _NoContact:
    """禁止对检查器替身：始终无接触（只用于让注入模式返回 is_safe=False）。"""

    def has_contact_at_q(self, q: np.ndarray) -> bool:
        return False


def _limits(*, q_upper: float = 0.56) -> RobotLimits:
    return RobotLimits(
        q_lower=np.array([-1.0, -1.0]),
        q_upper=np.array([q_upper, q_upper]),
        qdot_max=np.array([100.0, 100.0]),
        qddot_max=np.array([10000.0, 10000.0]),
        u_min=np.array([-100.0, -100.0]),
        u_max=np.array([100.0, 100.0]),
        terminal_exempt_steps=20,
    )


def _filter(
    env: _RecoveryEnv, tail_control: Any, *, injected: bool = False
) -> PredictiveSafetyFilter:
    return PredictiveSafetyFilter(
        env,
        _limits(),
        is_position_mode=False,
        arm_nq=env.NQ,
        enable_x_wall=False,
        contact_checker=_NoContact() if injected else None,
        recovery_tail_control=tail_control,
    )


def test_recovery_window_rejects_negative_or_empty_budget() -> None:
    with pytest.raises(ValueError):
        RecoveryWindow(physical_step=-1, remaining_main_steps=1, remaining_post_hit_steps=0)
    with pytest.raises(ValueError):
        RecoveryWindow(physical_step=0, remaining_main_steps=-1, remaining_post_hit_steps=1)
    with pytest.raises(ValueError):
        RecoveryWindow(physical_step=0, remaining_main_steps=0, remaining_post_hit_steps=0)
    valid = RecoveryWindow(physical_step=3, remaining_main_steps=2, remaining_post_hit_steps=4)
    assert valid.physical_step == 3


def test_missing_window_keeps_legacy_one_step_semantics() -> None:
    """无窗口时保持旧一步语义，不因未验证的有限恢复而拒绝。"""
    env = _RecoveryEnv(q=np.array([0.555, 0.0]), qdot=np.array([0.0, 0.0]))
    safety = _filter(env, tail_control=lambda state: np.zeros(2))
    safe_u, is_safe = safety.filter(np.zeros(2), env.get_arm_state())
    assert is_safe is True
    np.testing.assert_allclose(safe_u, np.zeros(2))


def test_window_rejects_when_braking_continuation_exceeds_limit() -> None:
    """候选一步安全，但有限制动后续在尾段越上限：必须拒绝并制动。"""
    env = _RecoveryEnv(q=np.array([0.555, 0.0]), qdot=np.array([5.0, 0.0]))
    safety = _filter(env, tail_control=lambda state: np.zeros(2), injected=True)
    safety.set_recovery_window(
        RecoveryWindow(physical_step=7, remaining_main_steps=1, remaining_post_hit_steps=3)
    )
    safe_u, is_safe = safety.filter(np.zeros(2), env.get_arm_state())

    assert is_safe is False
    assert safety.emergency_stop_count == 1
    assert safety.last_stop_reason is not None
    assert "recovery continuation rejected" in safety.last_stop_reason
    np.testing.assert_allclose(safe_u, -20.0 * np.array([5.0, 0.0]))


def test_window_accepts_when_full_budget_is_safe_and_restores_env() -> None:
    """完整预算逐步安全时放行，且预测副作用完全恢复。"""
    env = _RecoveryEnv(q=np.array([0.0, 0.0]), qdot=np.array([1.0, -1.0]))
    tail_calls: list[np.ndarray] = []

    def _tail(state: np.ndarray) -> np.ndarray:
        tail_calls.append(np.array(state, copy=True))
        return -20.0 * np.asarray(state[2:], dtype=np.float64)

    safety = _filter(env, tail_control=_tail)
    before = env.get_arm_state()
    ball_before = env.get_ball_state()
    safety.set_recovery_window(
        RecoveryWindow(physical_step=0, remaining_main_steps=2, remaining_post_hit_steps=2)
    )
    safe_u, is_safe = safety.filter(np.array([0.5, -0.5]), before)

    assert is_safe is True
    np.testing.assert_allclose(safe_u, np.array([0.5, -0.5]))
    np.testing.assert_allclose(env.get_arm_state(), before)
    np.testing.assert_allclose(env.get_ball_state()[0], ball_before[0])
    # 主段 2 步（第 1 步候选 + 第 2 步制动）+ 尾段 2 步。
    assert len(tail_calls) == 2


def test_window_is_consumed_once() -> None:
    """窗口只消费一次：第二次 filter 无窗口时回到旧一步语义。"""
    env = _RecoveryEnv(q=np.array([0.555, 0.0]), qdot=np.array([5.0, 0.0]))
    safety = _filter(env, tail_control=lambda state: np.zeros(2), injected=True)
    safety.set_recovery_window(
        RecoveryWindow(physical_step=0, remaining_main_steps=1, remaining_post_hit_steps=3)
    )
    _u, first_safe = safety.filter(np.zeros(2), env.get_arm_state())
    _u, second_safe = safety.filter(np.zeros(2), env.get_arm_state())

    assert first_safe is False
    assert second_safe is True


def test_tail_loop_provides_tail_only_window_and_clears() -> None:
    """尾段每步在 filter 前提供 tail-only 窗口，结束后清除窗口。"""
    windows: list[RecoveryWindow | None] = []

    class _RecordingSafety:
        def __init__(self) -> None:
            self.emergency_stop_count = 0
            self.last_stop_reason: str | None = None
            self._window: RecoveryWindow | None = None

        def set_recovery_window(self, window: RecoveryWindow | None) -> None:
            self._window = window
            windows.append(window)

        def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray):
            assert self._window is not None
            return np.array(u_cmd, copy=True), True

    class _Execution:
        NQ = 2
        NU = 2
        model = SimpleNamespace(
            actuator_ctrlrange=np.tile(np.array([-10.0, 10.0]), (2, 1))
        )
        contact_observer = None

        def __init__(self) -> None:
            self.step_calls = 0

        def get_arm_state(self) -> np.ndarray:
            return np.zeros(4, dtype=np.float64)

        def step_full(self, u: np.ndarray):
            self.step_calls += 1
            return np.zeros(4, dtype=np.float64), np.zeros(3), None

        def get_ball_vel(self) -> np.ndarray:
            return np.zeros(3)

        def get_ee_pos(self) -> np.ndarray:
            return np.zeros(3)

    safety = _RecordingSafety()
    execution = _Execution()
    steps = post_hit._run_post_hit_hold(
        execution=execution,
        sim_component=_FakeTailExecutionHost(
            execution, initial_physical_step=15,
        ),
        is_position_mode=False,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        safety=safety,  # type: ignore[arg-type]
    )

    assert steps == post_hit._POST_HIT_STEPS
    set_windows = [w for w in windows if w is not None]
    assert len(set_windows) == post_hit._POST_HIT_STEPS
    assert set_windows[0].physical_step == 15
    assert set_windows[0].remaining_main_steps == 0
    assert set_windows[0].remaining_post_hit_steps == post_hit._POST_HIT_STEPS
    assert set_windows[-1].remaining_post_hit_steps == 1
    assert windows[-1] is None


def test_verified_braking_candidate_is_used_after_all_normal_candidates_fail() -> None:
    """I2：普通候选全失败后，经一步+完整有限恢复验证的制动候选可执行。"""
    env = _RecoveryEnv(q=np.array([0.0, 0.0]), qdot=np.array([5.0, 5.0]))
    safety = PredictiveSafetyFilter(
        env,
        _limits(q_upper=100.0),
        is_position_mode=False,
        arm_nq=env.NQ,
        enable_x_wall=False,
        contact_checker=_NoContact(),
        recovery_tail_control=lambda state: np.zeros(2),
    )
    # qdot 限速 1.0：命令 +100 会使速度继续增加 → 普通候选全被拒；
    # -20*qdot 制动每步降低速度，完整有限预算逐步验证通过。
    safety._limits = RobotLimits(
        q_lower=np.array([-100.0, -100.0]),
        q_upper=np.array([100.0, 100.0]),
        qdot_max=np.array([1.0, 1.0]),
        qddot_max=np.array([10000.0, 10000.0]),
        u_min=np.array([-100.0, -100.0]),
        u_max=np.array([100.0, 100.0]),
        terminal_exempt_steps=20,
    )
    safety.set_recovery_window(
        RecoveryWindow(
            physical_step=0,
            remaining_main_steps=20,
            remaining_post_hit_steps=0,
        )
    )
    arm_state = env.get_arm_state()
    safe_u, is_safe = safety.filter(np.array([100.0, 100.0]), arm_state)
    assert is_safe
    assert safety.verified_braking_count == 1
    np.testing.assert_allclose(safe_u, -20.0 * arm_state[2:])


def test_braking_candidate_still_rejected_when_continuation_unsafe() -> None:
    """I2 反例：制动候选后续越界时仍 fail-closed，不因“试过制动”放行。"""
    env = _RecoveryEnv(q=np.array([0.555, 0.0]), qdot=np.array([5.0, 0.0]))
    safety = _filter(env, tail_control=lambda state: np.zeros(2), injected=True)
    safety.set_recovery_window(
        RecoveryWindow(
            physical_step=7,
            remaining_main_steps=1,
            remaining_post_hit_steps=3,
        )
    )
    _safe_u, is_safe = safety.filter(np.zeros(2), env.get_arm_state())
    assert not is_safe
    assert safety.verified_braking_count == 0
    assert safety.last_stop_reason is not None


class _FactsView:
    """提供真实执行物理索引的只读预测事实视图（R1-P05 / R2 断言）。"""

    def __init__(self, *, step: int, k_hit: int = 9) -> None:
        from src.ilqt.components.execution_physics import ExecutionPhysicsFacts

        self._facts = ExecutionPhysicsFacts(
            k_hit=k_hit,
            step=step,
            ball_was_hit=False,
            always_collision=False,
            ball_geom_id=None,
            racket_geom_ids=None,
        )

    def prediction_facts(self):
        return self._facts


def test_window_rejects_mismatched_physical_step() -> None:
    """窗口物理步与执行边界不一致：fail-closed，不能把序号当真实步。"""
    env = _RecoveryEnv(q=np.array([0.0, 0.0]), qdot=np.array([0.0, 0.0]))
    safety = _filter(env, tail_control=lambda state: np.zeros(2), injected=True)
    safety.bind_execution_physics(_FactsView(step=50))
    safety.set_recovery_window(
        RecoveryWindow(physical_step=1, remaining_main_steps=0, remaining_post_hit_steps=1)
    )
    _safe_u, is_safe = safety.filter(np.zeros(2), env.get_arm_state())
    assert is_safe is False
    assert safety.last_stop_reason is not None
    assert "physical_step mismatch" in safety.last_stop_reason


def test_window_rejects_epoch_mismatch_after_reset() -> None:
    """reset 后 epoch 变化：旧窗口必须失效，不能继续当作已验证。"""
    env = _RecoveryEnv(q=np.array([0.0, 0.0]), qdot=np.array([0.0, 0.0]))
    safety = _filter(env, tail_control=lambda state: np.zeros(2), injected=True)
    safety.set_recovery_window(
        RecoveryWindow(physical_step=0, remaining_main_steps=0, remaining_post_hit_steps=1)
    )
    safety.reset_recovery_tracking()
    _safe_u, is_safe = safety.filter(np.zeros(2), env.get_arm_state())
    assert is_safe is False
    assert safety.last_stop_reason is not None
    assert "epoch mismatch" in safety.last_stop_reason


def test_stale_repeated_window_rejected_before_consumption() -> None:
    """同一物理步重复安装过期窗口：拒绝安装并 fail-closed。"""
    env = _RecoveryEnv(q=np.array([0.0, 0.0]), qdot=np.array([0.0, 0.0]))
    safety = _filter(env, tail_control=lambda state: np.zeros(2), injected=True)
    window = RecoveryWindow(
        physical_step=0, remaining_main_steps=0, remaining_post_hit_steps=1
    )
    safety.set_recovery_window(window)
    _u, first_safe = safety.filter(np.zeros(2), env.get_arm_state())
    assert first_safe is True
    safety.set_recovery_window(window)
    _u, second_safe = safety.filter(np.zeros(2), env.get_arm_state())
    assert second_safe is False
    assert safety.last_stop_reason is not None
    assert "stale" in safety.last_stop_reason
