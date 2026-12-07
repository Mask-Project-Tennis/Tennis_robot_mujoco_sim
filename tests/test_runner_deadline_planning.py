"""R1-08：EpisodeRunner 的绝对 deadline 与规划失败统一门控测试。

背景（审查 spec R6）：

* ``mpc.step`` 返回后旧实现直接进入 ``post_plan_hooks`` → 安全滤波 →
  ``execute``，不再复查绝对 deadline；若该次 ``step`` 同时令 ``done=True``，
  下一轮循环顶的检查点也不会执行，于是超时后仍多执行一步，``stop_reason``
  还被归为 ``mpc_done``；
* 控制器 ``outcome=error`` 时置 ``planning_failed=True``/``planner_error``，
  旧实现同样把回合归为 ``mpc_done`` 并继续执行；
* ``ball_unreachable``（不可达）只写 ``planning_error``，**不是**规划失败，
  不得归一为 ``planner_error``。

本文件使用**真实** ``EpisodeRunner`` + 脚本化 MPC 替身（可推进假时钟、可注入
规划失败/不可达/异常）与记录型执行器，锁定：

1. ``mpc.step`` 返回后立即复查 deadline：到期则当步零执行（post_plan hook、
   安全滤波、execute 均不调用），``stop_reason="timeout"``，只在该分支写
   ``timed_out=True``；``done=True`` 的最后一步不能绕开该检查；
2. 首次规划返回后、``advance_ball`` 前后同样复查 deadline，到期不推进球、
   不执行任何步；
3. 规划失败（含首规划失败、中途失败、只暴露 ``planner_error`` 的旧控制器）
   不执行当步、不归 ``mpc_done``，``stop_reason="planner_error"`` 且
   ``metrics`` 追加 ``planning_failed=True``/``planner_error``；
4. ``ball_unreachable`` 不误判为规划失败；
5. deadline 与同一步规划失败并存时超时优先（互斥写法）；
6. 异常清理合同不变：只 ``stop`` 一次、不调 on_done、原异常上抛。

R2-04 返修（review-2-fix）追加覆盖：perception 后、pre_plan hook 后、
post_plan hook 后、safety.filter 后、execute 后、post_exec hook 后六类新增
协作检查点。到期即锁存并以 ``timeout`` 收尾；``execute`` 已完整返回的当步
保留 ``step_count``/``safe_steps`` 真实计数（post_exec hook 不再运行）；
签名支持 ``deadline_monotonic`` 的 ``advance_ball`` 收到同一绝对 deadline，
旧式单参数实现保持原调用面不变。
"""

from __future__ import annotations

import time as _real_time
from types import SimpleNamespace

import numpy as np
import pytest

from src.ilqt import episode_runner as episode_runner_module
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.step_context import ExecutionTarget
from src.perception.types import BallEstimate

_NU = 7

_REAL_PERF_COUNTER = _real_time.perf_counter


class _Clock:
    """可控单调时钟（只用于 runner 的 time.monotonic 检查）。"""

    def __init__(self) -> None:
        self.value = 0.0

    def monotonic(self) -> float:
        return self.value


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


class _Perception:
    """固定来球状态的最小感知替身。"""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([0.30, 0.0, 1.00], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        """接纳本步观测（测试替身：无滤波，只记录步/时刻）。"""
        del step, now

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """返回纯读估计（测试替身：把固定球态映射为 BallEstimate）。"""
        state = self.get_ball_state(step=step)
        if state is None:
            return None
        position, velocity = state
        return BallEstimate(
            sample_id=(0, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.asarray(position, dtype=np.float64).copy(),
            velocity=np.asarray(velocity, dtype=np.float64).copy(),
            source="truth",
        )


class _Safety:
    """总是放行并记录调用次数的安全滤波替身。"""

    def __init__(self) -> None:
        self.filter_calls = 0

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray):
        self.filter_calls += 1
        return u_cmd, True


class _Executor:
    """记录 execute 调用；可选在 ``advance_ball`` 内推进假时钟。"""

    def __init__(
        self,
        clock: _Clock,
        *,
        advance_clock_to: float | None = None,
    ) -> None:
        self._clock = clock
        self._advance_clock_to = advance_clock_to
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)
        self.executed: list[np.ndarray] = []
        self.advance_calls: list[float] = []
        self.execution_stop_reason: str | None = None

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(_NU, dtype=np.float64)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.executed.append(np.array(u_cmd, dtype=np.float64, copy=True))

    def advance_ball(self, elapsed_s: float, *, deadline_monotonic: float | None = None, cancellation: object | None = None) -> int:
        self.advance_calls.append(float(elapsed_s))
        if self._advance_clock_to is not None:
            self._clock.value = float(self._advance_clock_to)
        return 0


class _ScriptedMPC:
    """脚本化 MPC 替身：记录调用，可在 start/step 内注入终态或推进时钟。"""

    def __init__(
        self,
        *,
        on_start=None,
        on_step=None,
    ) -> None:
        self._done = False
        self._planning_failed = False
        self._planner_error: str | None = None
        self._ball_unreachable = False
        self._on_start = on_start
        self._on_step = on_step
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0

    def start(self, ball_pos, ball_vel, arm_state, *, ball_estimate: object | None = None) -> None:
        self.start_calls += 1
        if self._on_start is not None:
            self._on_start(self)

    def step(self, ball_pos, ball_vel, arm_state, *, ball_estimate: object | None = None) -> MPCStepResult:
        self.step_calls += 1
        if self._on_step is not None:
            self._on_step(self)
        return MPCStepResult(
            u_cmd=np.zeros(_NU, dtype=np.float64),
            phase="far",
            k_hit=10,
            execution_target=ExecutionTarget(
                k_hit=10,
                p_hit=np.array([0.40, 0.20, 0.80], dtype=np.float64),
                n_des=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            ),
        )

    def stop(self) -> None:
        self.stop_calls += 1

    @property
    def done(self) -> bool:
        return self._done

    @property
    def planning_failed(self) -> bool:
        return self._planning_failed

    @property
    def planner_error(self) -> str | None:
        return self._planner_error

    @property
    def ball_unreachable(self) -> bool:
        return self._ball_unreachable


class _LegacyPlannerErrorMPC:
    """旧式控制器替身：不暴露 ``planning_failed``，只有 ``planner_error``。"""

    def __init__(self) -> None:
        self._done = False
        self._planner_error = "injected_legacy_error"
        self.stop_calls = 0
        self.step_calls = 0

    def start(self, ball_pos, ball_vel, arm_state, *, ball_estimate: object | None = None) -> None:
        return None

    def step(self, ball_pos, ball_vel, arm_state, *, ball_estimate: object | None = None) -> MPCStepResult:
        self.step_calls += 1
        self._done = True
        return MPCStepResult(
            u_cmd=np.zeros(_NU, dtype=np.float64),
            phase="far",
            k_hit=10,
            execution_target=ExecutionTarget(
                k_hit=10,
                p_hit=np.array([0.40, 0.20, 0.80], dtype=np.float64),
                n_des=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            ),
        )

    def stop(self) -> None:
        self.stop_calls += 1

    @property
    def done(self) -> bool:
        return self._done

    @property
    def planner_error(self) -> str:
        return self._planner_error


def _runner(
    mpc,
    *,
    executor: _Executor | None = None,
    clock: _Clock | None = None,
    safety: _Safety | None = None,
    perception: _Perception | None = None,
    pre_plan_hooks: list | None = None,
    post_plan_hooks: list | None = None,
    post_exec_hooks: list | None = None,
    on_executed_hooks: list | None = None,
    on_done_hooks: list | None = None,
) -> tuple[EpisodeRunner, _Executor, _Safety]:
    """构造真实 runner + 记录型组件替身。"""
    effective_clock = clock if clock is not None else _Clock()
    effective_executor = executor or _Executor(effective_clock)
    effective_safety = safety or _Safety()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=perception if perception is not None else _Perception(),
        safety=effective_safety,
        executor=effective_executor,
        pre_plan_hooks=pre_plan_hooks,
        post_plan_hooks=post_plan_hooks,
        post_exec_hooks=post_exec_hooks,
        on_executed_hooks=on_executed_hooks,
        on_done_hooks=on_done_hooks,
    )
    return runner, effective_executor, effective_safety


# ---------------------------------------------------------------------------
# 1. mpc.step 返回后的 deadline 复查（含 done=True 最后一步）
# ---------------------------------------------------------------------------


def test_done_step_after_deadline_is_not_executed(clock: _Clock) -> None:
    """step 内越过 deadline 且同时 done=True：当步零执行，归 timeout。"""

    def _on_step(mpc: _ScriptedMPC) -> None:
        clock.value = 2.0
        mpc._done = True

    mpc = _ScriptedMPC(on_step=_on_step)
    post_plan_calls: list[int] = []
    on_done_calls: list[int] = []
    runner, executor, safety = _runner(
        mpc,
        clock=clock,
        post_plan_hooks=[lambda ctx: post_plan_calls.append(1)],
        on_done_hooks=[lambda ctx: on_done_calls.append(1)],
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert executor.executed == []
    assert safety.filter_calls == 0
    assert post_plan_calls == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert metrics["mpc_done"] is True
    assert "planning_failed" not in metrics
    assert runner.timed_out is True
    # 终态收尾恰好一次：start/stop/on_done 各一次。
    assert mpc.start_calls == 1
    assert mpc.step_calls == 1
    assert mpc.stop_calls == 1
    assert len(on_done_calls) == 1


def test_non_done_step_after_deadline_is_not_executed(clock: _Clock) -> None:
    """step 内越过 deadline 但尚未 done：同样不得执行该步。"""

    def _on_step(mpc: _ScriptedMPC) -> None:
        clock.value = 2.0

    mpc = _ScriptedMPC(on_step=_on_step)
    runner, executor, safety = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert executor.executed == []
    assert safety.filter_calls == 0
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert mpc.step_calls == 1
    assert mpc.stop_calls == 1


# ---------------------------------------------------------------------------
# 2. 首次规划返回后 / advance_ball 前后的 deadline 复查
# ---------------------------------------------------------------------------


def test_first_plan_after_deadline_skips_advance_and_execution(
    clock: _Clock,
) -> None:
    """首次规划本身越过 deadline：不推进首次飞行球、不执行任何步。"""

    def _on_start(mpc: _ScriptedMPC) -> None:
        clock.value = 2.0

    mpc = _ScriptedMPC(on_start=_on_start)
    runner, executor, _ = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5, first_plan_flight=True, deadline_monotonic=1.0)

    assert executor.advance_calls == []
    assert executor.executed == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert mpc.step_calls == 0
    assert mpc.stop_calls == 1


def test_advance_ball_crossing_deadline_skips_execution(clock: _Clock) -> None:
    """advance_ball 推进期间越过 deadline：不再执行任何控制步。"""

    mpc = _ScriptedMPC()
    executor = _Executor(clock, advance_clock_to=2.0)
    runner, _, _ = _runner(mpc, clock=clock, executor=executor)

    metrics = runner.run(max_steps=5, first_plan_flight=True, deadline_monotonic=1.0)

    assert executor.advance_calls  # 首次飞行推进确实发生了
    assert executor.executed == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert mpc.step_calls == 0


# ---------------------------------------------------------------------------
# 3. 规划失败门控
# ---------------------------------------------------------------------------


def test_first_plan_failure_blocks_advance_and_is_not_mpc_done(clock: _Clock) -> None:
    """首规划失败：不推进球、不执行、stop_reason=planner_error。"""

    def _on_start(mpc: _ScriptedMPC) -> None:
        mpc._done = True
        mpc._planning_failed = True
        mpc._planner_error = "first_plan_failed"

    mpc = _ScriptedMPC(on_start=_on_start)
    runner, executor, _ = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5, first_plan_flight=True, deadline_monotonic=None)

    assert executor.advance_calls == []
    assert executor.executed == []
    assert metrics["stop_reason"] == "planner_error"
    assert metrics["planning_failed"] is True
    assert metrics["planner_error"] == "first_plan_failed"
    assert "timed_out" not in metrics
    assert metrics["total_steps"] == 0
    assert mpc.stop_calls == 1


def test_mid_episode_planning_failure_step_is_not_executed(clock: _Clock) -> None:
    """中途规划失败：失败步零执行，已完成的步保留。"""

    def _on_step(mpc: _ScriptedMPC) -> None:
        if mpc.step_calls == 2:
            mpc._done = True
            mpc._planning_failed = True
            mpc._planner_error = "mid_planning_failed"

    mpc = _ScriptedMPC(on_step=_on_step)
    runner, executor, safety = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5)

    assert len(executor.executed) == 1
    assert safety.filter_calls == 1
    assert metrics["stop_reason"] == "planner_error"
    assert metrics["planning_failed"] is True
    assert metrics["planner_error"] == "mid_planning_failed"
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1
    assert mpc.step_calls == 2
    assert mpc.stop_calls == 1


def test_legacy_controller_with_only_planner_error_is_detected(clock: _Clock) -> None:
    """旧式控制器只暴露 planner_error（无 planning_failed）也要被识别。"""
    mpc = _LegacyPlannerErrorMPC()
    runner, executor, _ = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5)

    assert executor.executed == []
    assert metrics["stop_reason"] == "planner_error"
    assert metrics["planning_failed"] is True
    assert metrics["planner_error"] == "injected_legacy_error"
    assert "timed_out" not in metrics
    assert mpc.stop_calls == 1


def test_ball_unreachable_is_not_reported_as_planning_failure(clock: _Clock) -> None:
    """不可达（ball_unreachable=True）只写 planning_error，不算规划失败。"""

    def _on_step(mpc: _ScriptedMPC) -> None:
        mpc._done = True
        mpc._ball_unreachable = True
        mpc._planner_error = "ball_unreachable"

    mpc = _ScriptedMPC(on_step=_on_step)
    runner, executor, _ = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5)

    # 该步是既有语义下的最后一步：仍执行，随后按 mpc_done 收尾。
    assert len(executor.executed) == 1
    assert metrics["stop_reason"] == "mpc_done"
    assert "planning_failed" not in metrics
    assert "planner_error" not in metrics
    assert "timed_out" not in metrics


def test_deadline_takes_priority_over_same_step_planning_failure(
    clock: _Clock,
) -> None:
    """同一步同时超时与规划失败：超时优先且不写规划失败键（互斥）。"""

    def _on_step(mpc: _ScriptedMPC) -> None:
        clock.value = 2.0
        mpc._done = True
        mpc._planning_failed = True
        mpc._planner_error = "same_step_failure"

    mpc = _ScriptedMPC(on_step=_on_step)
    runner, executor, _ = _runner(mpc, clock=clock)

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert executor.executed == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert "planning_failed" not in metrics
    assert "planner_error" not in metrics


# ---------------------------------------------------------------------------
# 4. 异常清理合同不因新增门控而改变
# ---------------------------------------------------------------------------


def test_exception_cleanup_stops_once_and_skips_on_done(clock: _Clock) -> None:
    """step 抛异常：原异常上抛、只 stop 一次、不调 on_done、零执行。"""

    def _on_step(mpc: _ScriptedMPC) -> None:
        raise RuntimeError("boom")

    mpc = _ScriptedMPC(on_step=_on_step)
    on_done_calls: list[int] = []
    runner, executor, safety = _runner(
        mpc, clock=clock, on_done_hooks=[lambda ctx: on_done_calls.append(1)]
    )

    with pytest.raises(RuntimeError, match="boom"):
        runner.run(max_steps=5, deadline_monotonic=1.0)

    assert executor.executed == []
    assert safety.filter_calls == 0
    assert mpc.stop_calls == 1
    assert on_done_calls == []


# ---------------------------------------------------------------------------
# 5. R2-04：新增协作检查点全覆盖（perception/pre_plan/post_plan/filter/
#    execute/post_exec 后）与 advance_ball deadline 透传
# ---------------------------------------------------------------------------


def _expire_clock(clock: _Clock, *, at: float = 2.0):
    """返回把假时钟推进到 ``at`` 的 hook（模拟慢 hook 越过 deadline）。"""

    def _hook(ctx) -> None:
        clock.value = at

    return _hook


class _ClockAdvancingPerception(_Perception):
    """读取球状态时推进假时钟的感知替身（模拟慢感知）。"""

    def __init__(
        self,
        clock: _Clock,
        *,
        advance_to: float,
        advance_after_calls: int = 1,
    ) -> None:
        super().__init__()
        self._clock = clock
        self._advance_to = advance_to
        self._advance_after_calls = advance_after_calls
        self.get_calls = 0

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        self.get_calls += 1
        # 首次读取（run 入口）不推进；进入主循环后的读取才模拟慢感知。
        if self.get_calls > self._advance_after_calls:
            self._clock.value = self._advance_to
        return super().get_ball_state(step)


class _ClockAdvancingSafety(_Safety):
    """安全滤波返回时推进假时钟的替身（模拟慢滤波）。"""

    def __init__(self, clock: _Clock, *, advance_to: float) -> None:
        super().__init__()
        self._clock = clock
        self._advance_to = advance_to

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray):
        self._clock.value = self._advance_to
        return super().filter(u_cmd, arm_state)


class _ClockAdvancingExecutor(_Executor):
    """execute 返回时推进假时钟的替身（模拟慢执行）。"""

    def __init__(self, clock: _Clock, *, advance_to: float) -> None:
        super().__init__(clock)
        self._advance_to = advance_to

    def execute(self, u_cmd: np.ndarray) -> None:
        super().execute(u_cmd)
        self._clock.value = self._advance_to


class _DeadlineAwareExecutor(_Executor):
    """签名支持 ``deadline_monotonic`` 的执行器替身，记录透传值。"""

    def __init__(
        self,
        clock: _Clock,
        *,
        advance_clock_to: float | None = None,
    ) -> None:
        super().__init__(clock, advance_clock_to=advance_clock_to)
        self.advance_deadlines: list[float | None] = []

    def advance_ball(
        self,
        elapsed_s: float,
        *,
        deadline_monotonic: float | None = None,
        cancellation: object | None = None,
    ) -> int:
        """记录透传的绝对 deadline 后按父类推进假时钟。"""
        del cancellation
        self.advance_deadlines.append(deadline_monotonic)
        return super().advance_ball(
            elapsed_s, deadline_monotonic=deadline_monotonic
        )


def test_perception_after_deadline_skips_planning(clock: _Clock) -> None:
    """perception 返回后到期：不构建上下文、不跑 pre_plan hook、不规划。"""
    mpc = _ScriptedMPC()
    pre_plan_calls: list[int] = []
    perception = _ClockAdvancingPerception(clock, advance_to=2.0)
    runner, executor, safety = _runner(
        mpc,
        clock=clock,
        perception=perception,
        pre_plan_hooks=[lambda ctx: pre_plan_calls.append(ctx.step_count)],
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert pre_plan_calls == []
    assert mpc.step_calls == 0
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert mpc.start_calls == 1
    assert mpc.stop_calls == 1


def test_pre_plan_hook_after_deadline_skips_planning(clock: _Clock) -> None:
    """pre_plan hook 后到期：不调用 mpc.step、不滤波、不执行。"""
    mpc = _ScriptedMPC()
    runner, executor, safety = _runner(
        mpc,
        clock=clock,
        pre_plan_hooks=[_expire_clock(clock)],
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert mpc.step_calls == 0
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert mpc.stop_calls == 1


def test_post_plan_hook_after_deadline_skips_safety_and_execute(
    clock: _Clock,
) -> None:
    """post_plan hook 后到期：当步 execute=0、filter=0，归 timeout。"""
    mpc = _ScriptedMPC()
    post_plan_calls: list[int] = []
    runner, executor, safety = _runner(
        mpc,
        clock=clock,
        post_plan_hooks=[
            lambda ctx: post_plan_calls.append(ctx.step_count),
            _expire_clock(clock),
        ],
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert post_plan_calls == [0]
    assert mpc.step_calls == 1
    assert safety.filter_calls == 0
    assert executor.executed == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert mpc.stop_calls == 1


def test_safety_filter_after_deadline_skips_execute(clock: _Clock) -> None:
    """safety.filter 返回后到期：当步 execute=0，归 timeout。"""
    mpc = _ScriptedMPC()
    safety = _ClockAdvancingSafety(clock, advance_to=2.0)
    runner, executor, _ = _runner(mpc, clock=clock, safety=safety)

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert safety.filter_calls == 1
    assert executor.executed == []
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert mpc.stop_calls == 1


def test_execute_return_after_deadline_keeps_step_counts(clock: _Clock) -> None:
    """execute 返回后到期：该步计数保留（total/safe 各 1）并立即 timeout。

    这是“已完成 execute 保留真实轨迹/计数”的合同点：不得因到期丢弃该步，
    也不得把 stop 推迟到下一轮循环顶。MC-10：记录类 on_executed hook 必须在
    execute 完整返回后立即运行（超时步也要落 1 帧）；post_exec hook 不再运行。
    """
    mpc = _ScriptedMPC()
    executor = _ClockAdvancingExecutor(clock, advance_to=2.0)
    post_exec_calls: list[int] = []
    on_executed_calls: list[int] = []
    on_done_calls: list[int] = []
    runner, _, safety = _runner(
        mpc,
        clock=clock,
        executor=executor,
        post_exec_hooks=[lambda ctx: post_exec_calls.append(ctx.step_count)],
        on_executed_hooks=[lambda ctx: on_executed_calls.append(ctx.step_count)],
        on_done_hooks=[lambda ctx: on_done_calls.append(1)],
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert len(executor.executed) == 1
    assert on_executed_calls == [0], "超时前已完整执行的步必须被记录类 hook 看到"
    assert post_exec_calls == []
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    # 立即退出：不再有第二步规划/滤波/执行。
    assert mpc.step_calls == 1
    assert safety.filter_calls == 1
    assert mpc.start_calls == 1
    assert mpc.stop_calls == 1
    assert len(on_done_calls) == 1


def test_post_exec_hook_after_deadline_keeps_step_counts(clock: _Clock) -> None:
    """post_exec hook 后到期：该步完整执行，计数保留后立即 timeout。"""
    mpc = _ScriptedMPC()
    post_exec_calls: list[int] = []
    runner, executor, safety = _runner(
        mpc,
        clock=clock,
        post_exec_hooks=[
            lambda ctx: post_exec_calls.append(ctx.step_count),
            _expire_clock(clock),
        ],
    )

    metrics = runner.run(max_steps=5, deadline_monotonic=1.0)

    assert post_exec_calls == [0]
    assert len(executor.executed) == 1
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert mpc.step_calls == 1
    assert safety.filter_calls == 1
    assert mpc.stop_calls == 1


def test_advance_ball_receives_absolute_deadline(clock: _Clock) -> None:
    """签名支持 deadline 的执行器收到同一绝对 deadline（不重算预算）。"""
    mpc = _ScriptedMPC()
    executor = _DeadlineAwareExecutor(clock)
    runner, _, _ = _runner(mpc, clock=clock, executor=executor)

    metrics = runner.run(
        max_steps=0,
        first_plan_flight=True,
        deadline_monotonic=5.0,
    )

    assert executor.advance_deadlines == [5.0]
    assert executor.advance_calls  # 推进确实发生（墙钟折算值透传）
    assert executor.executed == []
    assert metrics["total_steps"] == 0
    assert metrics["stop_reason"] == "max_steps"
    assert "timed_out" not in metrics


def test_advance_ball_supporting_deadline_still_truncates_on_return(
    clock: _Clock,
) -> None:
    """支持 deadline 的 advance_ball 若仍越过截止：返回后复查并锁存 timeout。"""
    mpc = _ScriptedMPC()
    executor = _DeadlineAwareExecutor(clock, advance_clock_to=2.0)
    runner, _, _ = _runner(mpc, clock=clock, executor=executor)

    metrics = runner.run(
        max_steps=5,
        first_plan_flight=True,
        deadline_monotonic=1.0,
    )

    assert executor.advance_deadlines == [1.0]
    assert executor.executed == []
    assert mpc.step_calls == 0
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["total_steps"] == 0
    assert mpc.stop_calls == 1
