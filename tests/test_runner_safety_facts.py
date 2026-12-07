"""R3-04：EpisodeRunner 与打后阶段的安全事实保留回归测试。

设计合同（review-3-fix/design.md R3-04）：

* 安全滤波拒绝（``is_safe=False``）是既成安全事件：先记录
  ``stopped_unsafe``/``unsafe``/``on_unsafe`` hooks，再判协作终态；同一
  step 同时命中取消/超时两类事实都保留，终止原因按
  ``execution_stop > unsafe > cancelled > timeout > planner_error >
  mpc_done > max_steps > no_ball`` 归因；
* ``execute``/``post_exec`` 之后先读 ``executor.execution_stop_reason``：
  非空时该步计入 ``step_count`` 但**不计** ``safe_steps``，并立即退出；
  违例步的真实 history 保留，安全原因不被同一步的 deadline/取消覆盖；
* 打后阶段若 ``sim_component.execution_stop_reason`` 锁存，必须写入
  ``run_metrics["execution_stop_reason"]`` 并停止，回合不得归一为 completed；
* 普通 timeout/cancel（无安全事件）不得误报 ``unsafe``。

测试使用真实 ``SimComponent.execute``（X 墙锁存）、真实 ``EpisodeRunner``、
真实 ``build_result``；MPC/环境仅用轻量替身，不加载 MuJoCo、不跑完整回合。
"""

from __future__ import annotations

import time as _real_time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_execution_x_wall_stop import (
    _NU,
    _component,
    _execute,
    _RunnerMPC,
    _RunnerPerception,
    _RunnerSafety,
    _WallEnv,
)
from test_results_status_propagation import _build_episode_result
from test_runner_deadline_planning import _Clock

from src.ilqt import episode_runner as episode_runner_module
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.run_control import CancelToken
from src.sim.episode.post_hit import run_post_hit

_REAL_PERF_COUNTER = _real_time.perf_counter


@pytest.fixture()
def fake_clock(monkeypatch: Any) -> _Clock:
    """把 ``episode_runner.time`` 换成可控 monotonic + 真实 perf_counter。"""
    clock = _Clock()
    monkeypatch.setattr(
        episode_runner_module,
        "time",
        SimpleNamespace(
            monotonic=clock.monotonic,
            perf_counter=_REAL_PERF_COUNTER,
        ),
    )
    return clock


class _PassThroughSafety:
    """测试直通安全器：不改写命令、始终安全（生产使用真实 SafetyComponent）。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None

    def filter(self, u_cmd, arm_state):
        return u_cmd, True

    def set_recovery_window(self, window: object) -> None:
        self.last_recovery_window = window

    def reset_recovery_tracking(self) -> None:
        self.last_recovery_window = None



class _CountingMPC(_RunnerMPC):
    """最小 MPC 替身 + start/stop 调用计数（MC-12 预取消零规划用）。"""

    def __init__(self) -> None:
        super().__init__()
        self.start_calls = 0
        self.stop_calls = 0

    def start(self, ball_pos: Any, ball_vel: Any, arm_state: Any, *, ball_estimate: object | None = None) -> None:
        self.start_calls += 1

    def stop(self) -> None:
        self.stop_calls += 1


class _Observer:
    """最小接触观测器替身（只读 ``stop_reason``/``phase``）。"""

    def __init__(self) -> None:
        self.phase: str | None = None
        self.stop_reason: str | None = None
        self.phases: list[str] = []

    def begin_phase(self, phase: str) -> None:
        self.phase = phase
        self.phases.append(phase)


class _StepEventEnv(_WallEnv):
    """可在 ``step_full`` 内推进假时钟 / 取消令牌 / 注入观测停止的环境。"""

    def __init__(self, x_body_x: float) -> None:
        super().__init__(x_body_x)
        self.clock: _Clock | None = None
        self.expire_clock_to: float | None = None
        self.cancel_token: CancelToken | None = None
        self.observer_stop_after_calls: int | None = None

    def step_full(
        self, u_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """真实单步物理后注入同一边界的协同终止/观测停止事实。"""
        result = super().step_full(u_cmd)
        if self.clock is not None and self.expire_clock_to is not None:
            self.clock.value = float(self.expire_clock_to)
        if self.cancel_token is not None:
            self.cancel_token.cancel()
        observer = getattr(self, "contact_observer", None)
        if (
            observer is not None
            and self.observer_stop_after_calls is not None
            and self.step_full_calls >= self.observer_stop_after_calls
        ):
            observer.stop_reason = "observation_error"
        return result


class _SilentExecutor:
    """无执行侧停止原因的最小 executor（仅用于协作终态用例）。"""

    def __init__(self) -> None:
        self.execution_stop_reason: str | None = None
        self.executed: list[np.ndarray] = []
        self.get_metrics_calls = 0
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(_NU, dtype=np.float64)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.executed.append(np.asarray(u_cmd, dtype=np.float64).copy())

    def get_metrics(self) -> dict[str, Any]:
        self.get_metrics_calls += 1
        return {}


def _make_runner(
    *,
    component: Any,
    mpc: _CountingMPC | None = None,
    safety: Any = None,
    on_unsafe_hooks: tuple[Any, ...] = (),
) -> tuple[EpisodeRunner, _CountingMPC]:
    """构造真实 EpisodeRunner + 轻量感知/安全/MPC 替身。"""
    mpc = _CountingMPC() if mpc is None else mpc
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_RunnerPerception(),
        safety=_RunnerSafety() if safety is None else safety,
        executor=component,
        on_unsafe_hooks=list(on_unsafe_hooks),
    )
    return runner, mpc


def test_x_wall_execution_stop_wins_over_same_step_deadline(
    fake_clock: _Clock,
) -> None:
    """X 墙锁存 + 同一步 deadline 到期：安全原因保留、违例步不计 safe。"""
    env = _StepEventEnv(x_body_x=0.0)
    env.clock = fake_clock
    env.expire_clock_to = 2.0
    component = _component(env, x_wall_limit=-0.05, x_wall_enabled=True)
    runner, mpc = _make_runner(component=component)

    metrics = runner.run(max_steps=10, deadline_monotonic=1.0)

    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "x_wall_violation"
    assert metrics["safety_stop_count"] == 1
    assert metrics["unsafe"] is False
    assert metrics["mpc_done"] is False
    # 唯一物理步真实执行并记录；之后没有后续步，MPC 只停止一次
    assert env.step_full_calls == 1
    assert component._step_count == 1
    assert len(component.X_history) == 1
    assert mpc.step_calls == 1
    assert mpc.stop_calls == 1

    result = _build_episode_result(metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"
    assert "x_wall_violation" in str(result.metrics["failure_reason"])
    assert result.metrics["execution_stop_reason"] == "x_wall_violation"


def test_x_wall_execution_stop_wins_over_same_step_cancellation(
    fake_clock: _Clock,
) -> None:
    """X 墙锁存 + 同一步 token 取消：安全原因同样优先且保留。"""
    token = CancelToken()
    env = _StepEventEnv(x_body_x=0.0)
    env.cancel_token = token
    component = _component(env, x_wall_limit=-0.05, x_wall_enabled=True)
    runner, mpc = _make_runner(component=component)

    metrics = runner.run(max_steps=10, cancellation=token)

    assert token.is_cancelled() is True
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "x_wall_violation"
    assert metrics["safety_stop_count"] == 1
    assert metrics["unsafe"] is False
    assert env.step_full_calls == 1
    assert mpc.stop_calls == 1

    result = _build_episode_result(metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"
    assert "x_wall_violation" in str(result.metrics["failure_reason"])


def test_observation_error_not_lost_with_same_step_deadline(
    fake_clock: _Clock,
) -> None:
    """观测器故障 + 同一步 deadline：失败归因为证据不完整，不归一成超时。"""
    env = _StepEventEnv(x_body_x=-0.5)
    env.contact_observer = _Observer()
    env.observer_stop_after_calls = 1
    env.clock = fake_clock
    env.expire_clock_to = 2.0
    component = _component(env)
    runner, mpc = _make_runner(component=component)

    metrics = runner.run(max_steps=10, deadline_monotonic=1.0)

    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "observation_error"
    assert metrics["unsafe"] is False
    assert mpc.stop_calls == 1

    result = _build_episode_result(metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"
    assert result.metrics["failure_reason"] == "safety_evidence_incomplete"


def test_observation_error_not_lost_with_same_step_cancellation() -> None:
    """观测器故障 + 同一步 token 取消：取消不得覆盖安全失败原因。"""
    token = CancelToken()
    env = _StepEventEnv(x_body_x=-0.5)
    env.contact_observer = _Observer()
    env.observer_stop_after_calls = 1
    env.cancel_token = token
    component = _component(env)
    runner, mpc = _make_runner(component=component)

    metrics = runner.run(max_steps=10, cancellation=token)

    assert token.is_cancelled() is True
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "observation_error"
    assert metrics["safe_steps"] == 0
    assert mpc.stop_calls == 1

    result = _build_episode_result(metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["failure_reason"] == "safety_evidence_incomplete"


class _ExpiringUnsafeSafety(_RunnerSafety):
    """在 filter 内推进假时钟到 deadline 之后，并返回不安全。"""

    def __init__(self, clock: _Clock) -> None:
        super().__init__()
        self._clock = clock
        self.unsafe_calls = 0

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> Any:
        self._clock.value = 2.0
        self.unsafe_calls += 1
        return u_cmd, False


class _AdvancingSafety(_RunnerSafety):
    """在 filter 内推进假时钟到 deadline 之后，但仍返回安全。"""

    def __init__(self, clock: _Clock) -> None:
        super().__init__()
        self._clock = clock

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> Any:
        self._clock.value = 2.0
        return u_cmd, True


class _CancellingSafety(_RunnerSafety):
    """在 filter 内取消令牌，但仍返回安全。"""

    def __init__(self, token: CancelToken) -> None:
        super().__init__()
        self._token = token

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> Any:
        self._token.cancel()
        return u_cmd, True


def test_unsafe_fact_preserved_when_deadline_also_reached(
    fake_clock: _Clock,
) -> None:
    """filter 拒绝 + 同边界 deadline：unsafe 事实保留，终止与失败按安全类。"""
    executor = _SilentExecutor()
    safety = _ExpiringUnsafeSafety(fake_clock)
    unsafe_calls: list[Any] = []
    runner, mpc = _make_runner(
        component=executor,
        safety=safety,
        on_unsafe_hooks=(unsafe_calls.append,),
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert metrics["stop_reason"] == "unsafe"
    assert metrics["unsafe"] is True
    # 协作超时事实仍保留（允许并存），但不得覆盖安全终止
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert executor.executed == []
    assert mpc.stop_calls == 1
    assert len(unsafe_calls) == 1

    result = _build_episode_result(metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"
    assert result.metrics["failure_reason"] == "safety_filter_stop"


def test_plain_deadline_or_cancellation_does_not_report_unsafe(
    fake_clock: _Clock,
) -> None:
    """普通 timeout/cancel 不误报 unsafe：终止与失败仍为协作终态。"""
    executor = _SilentExecutor()
    runner, mpc = _make_runner(
        component=executor, safety=_AdvancingSafety(fake_clock)
    )

    timeout_metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert timeout_metrics["stop_reason"] == "timeout"
    assert timeout_metrics["unsafe"] is False
    assert timeout_metrics["timed_out"] is True
    assert mpc.stop_calls == 1
    timeout_result = _build_episode_result(timeout_metrics)
    assert timeout_result.metrics["execution_outcome"] == "timed_out"
    # 结果层把软 deadline 记为 wall_timeout（与 runner 的 timeout 事实同源）
    assert timeout_result.metrics["failure_reason"] == "wall_timeout"

    token = CancelToken()
    cancel_runner, cancel_mpc = _make_runner(
        component=_SilentExecutor(), safety=_CancellingSafety(token)
    )
    cancel_metrics = cancel_runner.run(max_steps=5, cancellation=token)

    assert cancel_metrics["stop_reason"] == "cancelled"
    assert cancel_metrics["unsafe"] is False
    assert cancel_metrics["cancelled"] is True
    assert cancel_mpc.stop_calls == 1
    cancel_result = _build_episode_result(cancel_metrics)
    assert cancel_result.metrics["execution_outcome"] == "cancelled"
    assert cancel_result.metrics["failure_reason"] == "cancelled"


# ──────────────────────────────────────────────────────────────────────
# 打后阶段：执行侧停止原因必须写入 run_metrics 并阻止 completed 归一
# ──────────────────────────────────────────────────────────────────────
def _post_hit_fixtures(
    component: Any, env: Any,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """构造 ``run_post_hit`` 所需的最小 prep/assembly 替身。"""
    env.model.actuator_ctrlrange = np.tile(
        np.array([-100.0, 100.0]), (int(env.NU), 1)
    )
    prep = SimpleNamespace(
        execution=env,
        is_position_mode=False,
        dt=0.005,
        total_horizon=2,
        follow_through_steps=2,
    )
    assembly = SimpleNamespace(
        sim_component=component,
        recorder=None,
        mpc=SimpleNamespace(ball_unreachable=False),
        safety=_PassThroughSafety(),
    )
    return prep, assembly


def test_post_hit_entry_latched_x_wall_writes_execution_stop() -> None:
    """打后阶段入口已锁存 X 墙：写入 run_metrics、0 步、不得 completed。"""
    env = _WallEnv(x_body_x=0.0)
    component = _component(env, x_wall_limit=-0.05, x_wall_enabled=True)
    _execute(component, np.zeros(_NU, dtype=np.float64))
    assert component.execution_stop_reason == "x_wall_violation"
    prep, assembly = _post_hit_fixtures(component, env)
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done"}

    steps, skipped_reason = run_post_hit(
        prep=prep, assembly=assembly, run_metrics=run_metrics
    )

    assert steps == 0
    assert skipped_reason == "execution_stop"
    assert run_metrics["execution_stop_reason"] == "x_wall_violation"
    result = _build_episode_result(run_metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"
    assert "x_wall_violation" in str(result.metrics["failure_reason"])


def test_post_hit_mid_loop_observation_stop_writes_execution_stop() -> None:
    """打后保持循环内观测器锁存：已完成步保留、原因写入、不得 completed。"""
    env = _StepEventEnv(x_body_x=-0.5)
    env.contact_observer = _Observer()
    env.observer_stop_after_calls = 2
    component = _component(env)
    assert component.execution_stop_reason is None
    prep, assembly = _post_hit_fixtures(component, env)
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done"}

    steps, skipped_reason = run_post_hit(
        prep=prep, assembly=assembly, run_metrics=run_metrics
    )

    assert steps == 2
    assert skipped_reason == "execution_stop"
    assert run_metrics["execution_stop_reason"] == "observation_error"
    # 已完成步证据保留（history/recorder 与计数一致）
    assert len(component.X_history) == 2
    assert len(component.U_history) == 2
    result = _build_episode_result(run_metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"
    assert result.metrics["failure_reason"] == "safety_evidence_incomplete"


# ──────────────────────────────────────────────────────────────────────
# MC-12：mpc.start 之前的预取消 / 预到期不得产生任何规划与物理步
# ──────────────────────────────────────────────────────────────────────
def test_pre_cancel_before_mpc_start_skips_planning_and_steps(
    fake_clock: _Clock,
) -> None:
    """预取消：不调用 mpc.start（零规划）、零物理步，清理与计数准确。"""
    token = CancelToken()
    token.cancel()
    executor = _SilentExecutor()
    runner, mpc = _make_runner(component=executor)

    metrics = runner.run(max_steps=5, cancellation=token)

    assert mpc.start_calls == 0, "预取消不得启动首次规划"
    assert mpc.step_calls == 0, "预取消不得进入普通规划步"
    assert executor.executed == [], "预取消不得执行任何物理步"
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["cancelled"] is True
    assert "timed_out" not in metrics
    # 未发生首次规划，规划耗时事实如实为 0，不伪造。
    assert metrics["first_plan_ms"] == 0.0
    assert mpc.stop_calls == 1, "MPC 清理仍恰好一次"

    result = _build_episode_result(metrics)
    assert result.metrics["execution_outcome"] == "cancelled"
    assert result.metrics["failure_reason"] == "cancelled"


def test_pre_expired_deadline_before_mpc_start_skips_planning(
    fake_clock: _Clock,
) -> None:
    """预到期：deadline 在 start 前已过，零规划零物理步，记为超时。"""
    fake_clock.value = 5.0
    executor = _SilentExecutor()
    runner, mpc = _make_runner(component=executor)

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert mpc.start_calls == 0
    assert mpc.step_calls == 0
    assert executor.executed == []
    assert metrics["total_steps"] == 0
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert "cancelled" not in metrics
    assert metrics["first_plan_ms"] == 0.0
    assert mpc.stop_calls == 1


def test_pre_cancel_keeps_latched_safety_fact(fake_clock: _Clock) -> None:
    """预取消 + 执行侧已锁存安全停止：安全原因优先，取消事实并存。"""
    token = CancelToken()
    token.cancel()
    executor = _SilentExecutor()
    executor.execution_stop_reason = "observed_forbidden_contact"
    runner, mpc = _make_runner(component=executor)

    metrics = runner.run(max_steps=5, cancellation=token)

    assert mpc.start_calls == 0
    assert executor.executed == []
    assert metrics["total_steps"] == 0
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["safety_stop_count"] == 1
    assert metrics["cancelled"] is True, "协作终态事实与安全事实并存"
    assert mpc.stop_calls == 1

    result = _build_episode_result(metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"


# ──────────────────────────────────────────────────────────────────────
# MC-06/11：打后保持段的直接物理步进也走同一 X 墙判定，停止步恰记一次
# ──────────────────────────────────────────────────────────────────────
def test_post_hit_mid_loop_x_wall_stop_records_stop_step_once() -> None:
    """打后保持循环内真实 X 墙锁存：停止步记录/计数恰一次且不补步。"""
    env = _WallEnv(x_body_x=0.5)
    component = _component(env, x_wall_limit=0.1, x_wall_enabled=True)
    assert component.execution_stop_reason is None
    prep, assembly = _post_hit_fixtures(component, env)
    # 预置 1 只是为了让“不重复累加”可观察（单回合最多 1 次安全停止）。
    run_metrics: dict[str, Any] = {
        "stop_reason": "mpc_done", "safety_stop_count": 1,
    }

    steps, skipped_reason = run_post_hit(
        prep=prep, assembly=assembly, run_metrics=run_metrics
    )

    assert steps == 1, "锁存发生在第 1 个物理步之后"
    assert skipped_reason == "execution_stop"
    assert env.step_full_calls == 1, "不得推回、不得补步"
    assert component.execution_stop_reason == "x_wall_violation"
    # 停止步的 history 记录恰一次（post_hit 无装配初始帧）。
    assert len(component.X_history) == 1
    assert len(component.U_history) == 1
    assert run_metrics["execution_stop_reason"] == "x_wall_violation"
    assert run_metrics["safety_stop_count"] == 1, "安全停止计数不得重复累加"

    result = _build_episode_result(run_metrics)
    assert result.metrics["execution_outcome"] == "failed"
    assert result.metrics["status"] == "error"
    assert "x_wall_violation" in str(result.metrics["failure_reason"])


def test_post_hit_without_x_wall_params_not_triggers() -> None:
    """R1D 未启用 X 墙：即使 body 世界坐标很大也不得锁存（行为不变）。"""
    from src.sim.episode import post_hit as post_hit_module

    env = _WallEnv(x_body_x=0.5)
    component = _component(env)  # 未传 x_wall_limit/x_wall_enabled
    prep, assembly = _post_hit_fixtures(component, env)
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done"}

    steps, skipped_reason = run_post_hit(
        prep=prep, assembly=assembly, run_metrics=run_metrics
    )

    assert steps == post_hit_module._POST_HIT_STEPS
    assert skipped_reason is None
    assert component.execution_stop_reason is None
    assert "execution_stop_reason" not in run_metrics
    assert env.step_full_calls == post_hit_module._POST_HIT_STEPS
