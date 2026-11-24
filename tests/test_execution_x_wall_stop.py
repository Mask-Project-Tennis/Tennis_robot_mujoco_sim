"""C-003/C-008：RM65 X 平面墙执行层锁存停止回归测试。

设计合同（evidence/B6/design.md §1）：

* ``SimComponent.__init__`` 新增 keyword-only ``x_wall_limit`` /
  ``x_wall_enabled``，缺省不启用；
* ``execute`` 在 ``env.step_full`` 之后只**检查并锁存**
  ``execution_stop_reason="x_wall_violation"``，**不再**追加 PD 推回
  ``step_full``（一次 execute 只推进一个 dt）；
* 本步真实 X/U/history/接触记录照常完成，``execution_stop_reason`` 属性
  observer 原因优先、否则返回锁存值；
* runner 既有 B3/S4 通道读到该原因后：一步即停、不计 safe_steps、
  ``stop_reason="execution_stop"``、metrics 追加
  ``execution_stop_reason`` / ``safety_stop_count=1``。

本文件全部使用 fake 环境（不加载 MuJoCo、不跑完整回合）。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_active_dof_addressing import (
    _NQ,
    _NU,
    _FakeR1DExecutionEnv,
)

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.tube_types import TubeConfig

# RM65 bundle 的 X 墙默认（cp. rm65.py 的 _RM65_X_WALL_LIMIT）
_DEFAULT_X_LIMIT = -0.1
# 被测组件使用第一个硬约束 body（fake data.xpos 的 0 号行）。
_X_BODY_ID = 0


class _WallEnv(_FakeR1DExecutionEnv):
    """可注入 X 墙 body 世界 x 坐标的 fake 执行环境。"""

    def __init__(self, x_body_x: float) -> None:
        super().__init__()
        self.x_body_x = float(x_body_x)
        # fake data.xpos 形状 (2, 3)，0 号 body 用于 X 墙检查。
        self.data.xpos = np.zeros((2, 3), dtype=np.float64)
        self.step_full_calls = 0
        self.returned_states: list[np.ndarray] = []

    def get_arm_state(self) -> np.ndarray:
        """返回当前臂状态 [q(n), qdot(n)]（模拟真实执行环境接口）。"""
        return self._state.copy()

    def step_full(
        self, u_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """记录调用次数，并把 body 的 x 坐标设为测试注入值。"""
        self.step_full_calls += 1
        state, ball_pos, ball_vel = super().step_full(u_cmd)
        self.data.xpos[_X_BODY_ID, 0] = self.x_body_x
        self.returned_states.append(state.copy())
        return state, ball_pos, ball_vel


def _component(
    env: _WallEnv,
    *,
    x_wall_limit: float | None = None,
    x_wall_enabled: bool = False,
    hard_x_body_ids: list[int] | None = None,
    is_position_mode: bool = False,
) -> SimComponent:
    """构造被测 SimComponent（X 墙参数走新增 keyword-only 接口）。"""
    return SimComponent(
        env=env,
        mpc=SimpleNamespace(
            _k_hit=50,
            _p_hit=np.array([0.30, 0.0, 1.00], dtype=np.float64),
            _n_des=np.array([0.0, -1.0, 0.0], dtype=np.float64),
        ),
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NQ, dtype=np.float64),
        is_position_mode=is_position_mode,
        hard_x_body_ids=(
            [_X_BODY_ID] if hard_x_body_ids is None else list(hard_x_body_ids)
        ),
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        x_wall_limit=x_wall_limit,
        x_wall_enabled=x_wall_enabled,
    )


def _assert_single_step_history(component: SimComponent) -> None:
    """断言一个逻辑步只产生一帧六类 history（六类长度一致均为 1）。"""
    assert len(component.X_history) == 1
    assert len(component.U_history) == 1
    assert len(component.ball_pos_history) == 1
    assert len(component.ball_vel_history) == 1
    assert len(component.tcp_speed_history) == 1
    assert len(component.tau_history) == 1


# ---------------------------------------------------------------------------
# 1. 一步墙：锁存停止、无额外 PD 补步、本步证据完整
# ---------------------------------------------------------------------------


def test_rm65_x_wall_violation_latches_without_extra_step() -> None:
    """越界一步：step_full 只调 1 次，锁存 x_wall_violation，本步记录完整。"""
    env = _WallEnv(x_body_x=-0.05)  # -0.05 > -0.1 → 越界
    component = _component(
        env,
        x_wall_limit=_DEFAULT_X_LIMIT,
        x_wall_enabled=True,
    )
    u_cmd = np.full(_NU, 0.1, dtype=np.float64)

    component.execute(u_cmd)

    # C-003：删除隐藏 PD 推回后，一次 execute 只推进一个 dt。
    assert env.step_full_calls == 1
    assert component.execution_stop_reason == "x_wall_violation"
    # 真实 X/U/history 即该违例步状态（不是被推回步覆盖后的状态）。
    assert component.X_history[-1].shape == (2 * _NQ,)
    np.testing.assert_array_equal(component.X_history[-1][: _NQ], u_cmd)
    np.testing.assert_array_equal(component.U_history[-1], u_cmd)
    _assert_single_step_history(component)
    assert component.distances_history == pytest.approx(
        [np.linalg.norm(np.array([-0.3, 0.0, -1.0]))]
    )
    assert component._step_count == 1


def test_rm65_x_wall_violation_latch_is_not_overwritten() -> None:
    """已锁存的原因不会被后续非越界步覆盖（锁存语义）。"""
    env = _WallEnv(x_body_x=-0.05)
    component = _component(
        env, x_wall_limit=_DEFAULT_X_LIMIT, x_wall_enabled=True,
    )
    component.execute(np.zeros(_NU, dtype=np.float64))
    assert component.execution_stop_reason == "x_wall_violation"

    # 第二次 execute 不越界：历史继续累积，但锁存原因不变。
    env.x_body_x = -0.5
    component.execute(np.zeros(_NU, dtype=np.float64))
    assert env.step_full_calls == 2
    assert component.execution_stop_reason == "x_wall_violation"
    assert len(component.X_history) == 2


# ---------------------------------------------------------------------------
# 2. 墙关闭 / 未越界 / R1D 无墙：保持旧行为（一步、无停止）
# ---------------------------------------------------------------------------


def test_x_wall_disabled_keeps_old_single_step_behavior() -> None:
    """x_wall_enabled=False：即使 xpos 越界也不检查、无停止。"""
    env = _WallEnv(x_body_x=0.5)
    component = _component(
        env, x_wall_limit=_DEFAULT_X_LIMIT, x_wall_enabled=False,
    )

    component.execute(np.zeros(_NU, dtype=np.float64))

    assert env.step_full_calls == 1
    assert component.execution_stop_reason is None
    _assert_single_step_history(component)


def test_x_wall_not_violated_continues() -> None:
    """启用墙但未越界：无停止、仍一步。"""
    env = _WallEnv(x_body_x=-0.2)
    component = _component(
        env, x_wall_limit=_DEFAULT_X_LIMIT, x_wall_enabled=True,
    )

    component.execute(np.zeros(_NU, dtype=np.float64))

    assert env.step_full_calls == 1
    assert component.execution_stop_reason is None
    _assert_single_step_history(component)


def test_r1d_empty_hard_x_body_ids_skips_check() -> None:
    """R1D（hard_x_body_ids=[]）无墙：即使 enabled=True 也不检查。"""
    env = _WallEnv(x_body_x=0.5)
    component = _component(
        env,
        x_wall_limit=_DEFAULT_X_LIMIT,
        x_wall_enabled=True,
        hard_x_body_ids=[],
    )

    component.execute(np.zeros(_NU, dtype=np.float64))

    assert env.step_full_calls == 1
    assert component.execution_stop_reason is None


# ---------------------------------------------------------------------------
# 3. 自定义 limit：不得硬编码 -0.1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x_body_x", "limit", "expect_violation"),
    [
        (-0.2, -0.5, True),   # 自定义 -0.5：-0.2 > -0.5 → 越界
        (-0.2, -0.1, False),  # 默认 -0.1：-0.2 未越界
        (-0.35, -0.3, False),  # -0.35 未越界
        (-0.25, -0.3, True),   # -0.25 > -0.3 → 越界
    ],
)
def test_custom_x_wall_limit_takes_effect(
    x_body_x: float, limit: float, expect_violation: bool,
) -> None:
    """越界判据使用构造注入的 limit，而非旧硬编码 -0.1。"""
    env = _WallEnv(x_body_x=x_body_x)
    component = _component(
        env, x_wall_limit=limit, x_wall_enabled=True,
    )

    component.execute(np.zeros(_NU, dtype=np.float64))

    expected = "x_wall_violation" if expect_violation else None
    assert component.execution_stop_reason == expected
    assert env.step_full_calls == 1


def test_x_wall_enabled_requires_finite_limit() -> None:
    """启用墙但缺 limit：拒绝构造（不得静默退回硬编码/无检查）。"""
    env = _WallEnv(x_body_x=0.0)
    with pytest.raises(ValueError, match="x_wall_limit"):
        _component(env, x_wall_limit=None, x_wall_enabled=True)
    with pytest.raises(ValueError, match="x_wall_limit"):
        _component(env, x_wall_limit=float("nan"), x_wall_enabled=True)


# ---------------------------------------------------------------------------
# 4. execution_stop_reason：observer 优先、否则锁存值
# ---------------------------------------------------------------------------


def test_observer_stop_reason_takes_precedence_over_latched_wall() -> None:
    """observer.stop_reason 非空时优先返回；清空后回退到锁存墙原因。"""
    env = _WallEnv(x_body_x=-0.05)
    observer = SimpleNamespace(stop_reason=None, phase=None)
    env.contact_observer = observer
    component = _component(
        env, x_wall_limit=_DEFAULT_X_LIMIT, x_wall_enabled=True,
    )

    component.execute(np.zeros(_NU, dtype=np.float64))
    # 墙原因已锁存，但 observer 原因优先。
    observer.stop_reason = "observed_forbidden_contact"
    assert component.execution_stop_reason == "observed_forbidden_contact"
    # observer 清空（模拟未停止）后回退到执行层锁存值。
    observer.stop_reason = None
    assert component.execution_stop_reason == "x_wall_violation"


def test_execution_stop_reason_none_without_observer_or_violation() -> None:
    """无 observer、未越界：属性返回 None。"""
    env = _WallEnv(x_body_x=-0.2)
    component = _component(
        env, x_wall_limit=_DEFAULT_X_LIMIT, x_wall_enabled=True,
    )
    component.execute(np.zeros(_NU, dtype=np.float64))
    assert component.execution_stop_reason is None


# ---------------------------------------------------------------------------
# 5. runner 集成：既有 B3/S4 通道一步即停
# ---------------------------------------------------------------------------


class _RunnerMPC:
    """runner + SimComponent 共用的最小 MPC 替身。"""

    _k_hit = 50
    _p_hit = np.array([0.30, 0.0, 1.00], dtype=np.float64)
    _n_des = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def __init__(self) -> None:
        self._done = False
        self.step_calls = 0

    def start(self, ball_pos: Any, ball_vel: Any, arm_state: Any) -> None:
        return None

    def step(self, ball_pos: Any, ball_vel: Any, arm_state: Any) -> MPCStepResult:
        self.step_calls += 1
        return MPCStepResult(
            u_cmd=np.zeros(_NU, dtype=np.float64), phase="far", k_hit=50,
        )

    def stop(self) -> None:
        return None

    @property
    def done(self) -> bool:
        return self._done


class _RunnerPerception:
    """始终返回同一来球状态的最小感知替身。"""

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0.3, 0.0, 1.0], dtype=np.float64), np.zeros(
            3, dtype=np.float64
        )

    def reset(self) -> None:
        return None


class _RunnerSafety:
    """总是放行的安全滤波替身。"""

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray):
        return u_cmd, True


def test_runner_stops_after_single_wall_violation_execute() -> None:
    """runner 读到锁存原因：1 个 execute 即停，metrics 两键正确。"""
    env = _WallEnv(x_body_x=-0.05)
    mpc = _RunnerMPC()
    component = SimComponent(
        env=env,
        mpc=mpc,
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NQ, dtype=np.float64),
        is_position_mode=False,
        hard_x_body_ids=[_X_BODY_ID],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        x_wall_limit=_DEFAULT_X_LIMIT,
        x_wall_enabled=True,
    )
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_RunnerPerception(),
        safety=_RunnerSafety(),
        executor=component,
    )

    metrics = runner.run(max_steps=10)

    assert env.step_full_calls == 1, "不得执行第二个物理步"
    assert mpc.step_calls == 1, "不得有下一次普通规划步"
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "x_wall_violation"
    assert metrics["safety_stop_count"] == 1
    assert metrics["unsafe"] is False
    assert metrics["mpc_done"] is False
    assert metrics["total_mpc_steps"] == 1


def test_runner_stop_step_records_one_recorder_frame() -> None:
    """MC-10：真实 SimComponent 的停止步也要落一条 recorder 帧（不追加物理步）。

    复现调查探针的最短形态：真实 ``EpisodeRunner`` + 真实 ``SimComponent`` +
    真实 ``TrajectoryRecorder``，X 墙在第 1 个 execute 后锁存停止；记录 hook
    走 ``on_executed_hooks`` 槽位，故 recorder 帧数 = 真实执行步数 = 1。
    """
    from src.real.trajectory_recorder import TrajectoryRecorder

    env = _WallEnv(x_body_x=-0.05)
    mpc = _RunnerMPC()
    component = SimComponent(
        env=env,
        mpc=mpc,
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NQ, dtype=np.float64),
        is_position_mode=False,
        hard_x_body_ids=[_X_BODY_ID],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        x_wall_limit=_DEFAULT_X_LIMIT,
        x_wall_enabled=True,
    )
    recorder = TrajectoryRecorder(
        env=env,
        init_q=np.zeros(_NU, dtype=np.float64),
        init_q_left=np.zeros(0, dtype=np.float64),
        dt=env.dt,
        metadata={"p0": [0.3, 0.0, 1.0], "v0": [0.0, 0.0, 0.0]},
    )
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_RunnerPerception(),
        safety=_RunnerSafety(),
        executor=component,
        on_executed_hooks=[recorder.make_hook()],
    )

    metrics = runner.run(max_steps=10)

    assert env.step_full_calls == 1, "不得执行第二个物理步"
    traj = recorder.to_trajectory()
    assert traj.q_actual.shape[0] == 1, "停止步必须有且只有一条 recorder 帧"
    assert traj.q_actual.shape[0] == metrics["total_steps"] == 1
    np.testing.assert_allclose(traj.timestamps, [0.0])
