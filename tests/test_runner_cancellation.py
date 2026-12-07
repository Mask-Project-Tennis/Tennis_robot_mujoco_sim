"""R2-05：``EpisodeRunner`` 协作式取消通道测试（runner 侧）。

背景（review-2-fix R2-05）：runner 需要接受 ``CancellationToken``，在全部
可协作边界按“取消优先于超时”的顺序检查；取消事实写入 ``run_metrics``
（``cancelled=True``）供 phase/results 消费；已完整返回的 ``execute`` 当步保留
真实 ``step_count`` / ``safe_steps``（不因取消回滚轨迹或计数）；``mpc.stop``
仍恰好一次；异常原样重抛、不得被取消吞掉。

本文件使用**真实** ``EpisodeRunner`` + 记录型组件替身（复用
``test_runner_deadline_planning`` 的假时钟与夹具），以真实 ``CancelToken``
在 hook / 安全滤波 / execute / advance_ball 内部置位，锁定停止边界与计数。
"""

from __future__ import annotations

import time as _real_time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_runner_deadline_planning import (
    _Clock,
    _Executor,
    _Perception,
    _runner,
    _Safety,
    _ScriptedMPC,
)

from src.ilqt import episode_runner as episode_runner_module
from src.ilqt.run_control import CancelToken

_REAL_PERF_COUNTER = _real_time.perf_counter


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """把 ``episode_runner.time`` 换成可控 monotonic + 真实 perf_counter。"""
    fake_clock = _Clock()
    monkeypatch.setattr(
        episode_runner_module,
        "time",
        SimpleNamespace(
            monotonic=fake_clock.monotonic,
            perf_counter=_REAL_PERF_COUNTER,
        ),
    )
    return fake_clock


class _CancellingExecutor(_Executor):
    """``execute`` 返回后置位取消令牌（模拟执行阶段收到取消）。"""

    def __init__(self, clock: _Clock, token: CancelToken) -> None:
        super().__init__(clock)
        self._token = token

    def execute(self, u_cmd: np.ndarray) -> None:
        super().execute(u_cmd)
        self._token.cancel()


class _RaisingCancellingExecutor(_CancellingExecutor):
    """取消后仍抛异常：锁定“取消不得吞掉异常”合同。"""

    def execute(self, u_cmd: np.ndarray) -> None:
        super().execute(u_cmd)
        raise RuntimeError("cancelled_execute_boom")


class _CancellingAdvanceExecutor(_Executor):
    """``advance_ball`` 内（旧式单参数签名）置位取消。"""

    def __init__(self, clock: _Clock, token: CancelToken) -> None:
        super().__init__(clock)
        self._token = token

    def advance_ball(self, elapsed_s: float, *, deadline_monotonic: float | None = None, cancellation: object | None = None) -> int:
        self.advance_calls.append(float(elapsed_s))
        self._token.cancel()
        return 0


class _CancellingSafety(_Safety):
    """安全滤波内部置位取消（filter 之后应停止，不得 execute）。"""

    def __init__(self, token: CancelToken) -> None:
        super().__init__()
        self._token = token

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray):
        self._token.cancel()
        return super().filter(u_cmd, arm_state)


class _CancellingPerception(_Perception):
    """每轮感知读取后置位取消（perception 之后应停止）。"""

    def __init__(self, token: CancelToken) -> None:
        super().__init__()
        self._token = token

    def get_ball_state(
        self, step: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        result = super().get_ball_state(step)
        self._token.cancel()
        return result


def _cancel_hook(token: CancelToken):
    """返回在协作 hook 内取消的 hook。"""

    def _hook(_ctx: Any) -> None:
        token.cancel()

    return _hook


def _expire_and_cancel_hook(clock: _Clock, token: CancelToken, *, at: float = 2.0):
    """返回“先越过 deadline 再取消”的 hook，用于锁定取消优先于超时。"""

    def _hook(_ctx: Any) -> None:
        clock.value = at
        token.cancel()

    return _hook


def _assert_cancelled(metrics: dict, mpc: _ScriptedMPC) -> None:
    """断言取消终态：stop_reason/cancelled 键、互斥无 timed_out、stop 恰一次。"""
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["cancelled"] is True
    assert "timed_out" not in metrics
    assert mpc.stop_calls == 1


# ---------------------------------------------------------------------------
# 1. 取消发生在任何普通步之前：零新增步、立即收尾
# ---------------------------------------------------------------------------


def test_preexisting_cancellation_stops_before_first_step(clock: _Clock) -> None:
    """运行前令牌已置位：不启动规划器、不规划、不滤波、不执行，计数全 0。

    MC-12 把取消/超时检查点 0 放在 ``mpc.start`` **之前**：预置取消时
    不初始化规划器，因此 ``start_calls`` 为 0（不是旧口径的 1）。
    """
    token = CancelToken()
    token.cancel()
    mpc = _ScriptedMPC()
    on_done_calls: list[int] = []
    runner, executor, safety = _runner(
        mpc, clock=clock, on_done_hooks=[lambda ctx: on_done_calls.append(1)]
    )

    metrics = runner.run(max_steps=5, cancellation=token)

    _assert_cancelled(metrics, mpc)
    # 检查点 0 在 mpc.start 之前：预置取消不初始化规划器（MC-12）。
    assert mpc.start_calls == 0
    assert mpc.step_calls == 0
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert len(on_done_calls) == 1
    assert runner.timed_out is False


def test_cancel_in_pre_plan_hook_skips_planning_step(clock: _Clock) -> None:
    """pre_plan hook 内取消：本轮不进入 mpc.step。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    pre_plan_calls: list[int] = []

    def _hook(ctx: Any) -> None:
        pre_plan_calls.append(ctx.step_count)
        token.cancel()

    runner, executor, safety = _runner(mpc, clock=clock, pre_plan_hooks=[_hook])

    metrics = runner.run(max_steps=5, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert pre_plan_calls == [0]
    assert mpc.step_calls == 0
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["total_steps"] == 0


def test_cancel_in_post_plan_hook_skips_safety_and_execute(clock: _Clock) -> None:
    """post_plan hook 内取消：不滤波、不执行；该步不计入计数。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    post_plan_calls: list[int] = []

    def _hook(ctx: Any) -> None:
        post_plan_calls.append(ctx.step_count)
        token.cancel()

    runner, executor, safety = _runner(mpc, clock=clock, post_plan_hooks=[_hook])

    metrics = runner.run(max_steps=5, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert post_plan_calls == [0]
    assert mpc.step_calls == 1
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["total_steps"] == 0


def test_cancel_in_perception_skips_planning(clock: _Clock) -> None:
    """感知读取内取消：感知后检查点停止，本轮不规划。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    perception = _CancellingPerception(token)
    runner, executor, safety = _runner(
        mpc, clock=clock, perception=perception
    )

    metrics = runner.run(max_steps=5, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert perception.reset_calls == 1
    assert mpc.step_calls == 0
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["total_steps"] == 0


# ---------------------------------------------------------------------------
# 2. 取消发生在 execute 之前 / 之内 / 之后：计数与 hook 边界
# ---------------------------------------------------------------------------


def test_cancel_in_safety_filter_skips_execute(clock: _Clock) -> None:
    """safety.filter 内取消：filter 已返回但不得 execute。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    safety = _CancellingSafety(token)
    runner, executor, _ = _runner(mpc, clock=clock, safety=safety)

    metrics = runner.run(max_steps=5, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert safety.filter_calls == 1
    assert executor.executed == []
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0


def test_cancel_during_execute_keeps_completed_step(clock: _Clock) -> None:
    """execute 内取消：当步已真实执行，保留计数与轨迹；不运行 post_exec。

    MC-10：记录类 on_executed hook 在 execute 完整返回后、取消判定前运行，
    因此取消步也要有 1 帧记录；post_exec 旧语义保持不运行。
    """
    token = CancelToken()
    mpc = _ScriptedMPC()
    executor = _CancellingExecutor(clock, token)
    post_exec_calls: list[int] = []
    on_executed_calls: list[int] = []
    on_done_calls: list[int] = []
    runner, _, _ = _runner(
        mpc,
        clock=clock,
        executor=executor,
        post_exec_hooks=[lambda ctx: post_exec_calls.append(ctx.step_count)],
        on_executed_hooks=[lambda ctx: on_executed_calls.append(ctx.step_count)],
        on_done_hooks=[lambda ctx: on_done_calls.append(1)],
    )

    metrics = runner.run(max_steps=5, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert len(executor.executed) == 1
    assert on_executed_calls == [0], "取消前已完整执行的步必须被记录类 hook 看到"
    assert post_exec_calls == []
    assert mpc.step_calls == 1  # 取消后不再进入下一轮规划
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1
    assert len(on_done_calls) == 1


def test_cancel_in_post_exec_hook_keeps_completed_step(clock: _Clock) -> None:
    """post_exec hook 内取消：当步计数保留，下一轮不再开始。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    post_exec_calls: list[int] = []

    def _hook(ctx: Any) -> None:
        post_exec_calls.append(ctx.step_count)
        token.cancel()

    runner, executor, _ = _runner(
        mpc, clock=clock, post_exec_hooks=[_hook]
    )

    metrics = runner.run(max_steps=5, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert post_exec_calls == [0]
    assert len(executor.executed) == 1
    assert mpc.step_calls == 1
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1


# ---------------------------------------------------------------------------
# 3. 取消优先于超时
# ---------------------------------------------------------------------------


def test_cancellation_precedes_timeout_at_same_boundary(clock: _Clock) -> None:
    """同一协作边界同时越过 deadline 并置位取消：取消优先。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    runner, executor, safety = _runner(
        mpc,
        clock=clock,
        post_plan_hooks=[_expire_and_cancel_hook(clock, token)],
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert metrics["cancelled"] is True
    assert "timed_out" not in metrics
    assert runner.timed_out is False
    assert mpc.step_calls == 1
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["total_steps"] == 0
    assert mpc.stop_calls == 1


# ---------------------------------------------------------------------------
# 4. 首次规划 / advance_ball 阶段的取消
# ---------------------------------------------------------------------------


def test_cancel_during_first_plan_skips_advance(clock: _Clock) -> None:
    """首规划内取消：不推进首次飞行球、不执行任何步。"""
    token = CancelToken()

    def _on_start(_mpc: _ScriptedMPC) -> None:
        token.cancel()

    mpc = _ScriptedMPC(on_start=_on_start)
    runner, executor, _ = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5, first_plan_flight=True, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert executor.advance_calls == []
    assert executor.executed == []
    assert mpc.step_calls == 0
    assert metrics["total_steps"] == 0


def test_cancel_during_advance_ball_skips_steps(clock: _Clock) -> None:
    """advance_ball 内取消：推进返回后立即停止，不进入控制步。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    executor = _CancellingAdvanceExecutor(clock, token)
    runner, _, _ = _runner(mpc, clock=clock, executor=executor)

    metrics = runner.run(max_steps=5, first_plan_flight=True, cancellation=token)

    _assert_cancelled(metrics, mpc)
    assert len(executor.advance_calls) == 1
    assert executor.executed == []
    assert mpc.step_calls == 0
    assert metrics["total_steps"] == 0


# ---------------------------------------------------------------------------
# 5. 异常合同与多次 run 的状态复位
# ---------------------------------------------------------------------------


def test_exception_after_cancellation_is_not_swallowed(clock: _Clock) -> None:
    """取消后 execute 抛异常：原异常上抛、stop 恰一次、不调 on_done。"""
    token = CancelToken()
    mpc = _ScriptedMPC()
    executor = _RaisingCancellingExecutor(clock, token)
    on_done_calls: list[int] = []
    runner, _, _ = _runner(
        mpc, clock=clock, executor=executor, on_done_hooks=[lambda ctx: on_done_calls.append(1)]
    )

    with pytest.raises(RuntimeError, match="cancelled_execute_boom"):
        runner.run(max_steps=5, cancellation=token)

    assert len(executor.executed) == 1
    assert mpc.stop_calls == 1
    assert on_done_calls == []


def test_runner_resets_cancellation_between_runs(clock: _Clock) -> None:
    """同一 runner 连续两次 run：取消状态在第二次复位为正常路径。"""
    token = CancelToken()
    token.cancel()

    def _on_step(mpc: _ScriptedMPC) -> None:
        if mpc.step_calls >= 2:
            mpc._done = True

    mpc = _ScriptedMPC(on_step=_on_step)
    runner, executor, _ = _runner(mpc, clock=clock)

    first = runner.run(max_steps=5, cancellation=token)

    assert first["stop_reason"] == "cancelled"
    assert first["cancelled"] is True
    assert mpc.step_calls == 0

    second = runner.run(max_steps=5)

    assert second["stop_reason"] == "mpc_done"
    assert "cancelled" not in second
    assert "timed_out" not in second
    assert runner.timed_out is False
    assert second["total_steps"] == 2
    assert len(executor.executed) == 2
    assert mpc.stop_calls == 2
