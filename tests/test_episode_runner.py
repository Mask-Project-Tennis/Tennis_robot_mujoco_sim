"""EpisodeRunner 管线编排器单元测试 — 全 mock，不依赖 MuJoCo。"""

import logging

import numpy as np
import pytest
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.step_context import StepContext


class FakeMPC:
    """Mock MPC — step 返回固定结果，第 N 步 done。"""

    def __init__(self) -> None:
        self._step_count = 0
        self._done = False

    def start(self, ball_pos, ball_vel, arm_state) -> None:
        pass

    def step(self, ball_pos, ball_vel, arm_state) -> MPCStepResult:
        self._step_count += 1
        if self._step_count >= 5:
            self._done = True
        return MPCStepResult(
            u_cmd=np.zeros(6), phase="far", k_hit=10,
        )

    def stop(self) -> None:
        pass

    @property
    def done(self) -> bool:
        return self._done


class FakePerception:
    """Mock 感知 — 总返回 (zeros(3), zeros(3))。

    与 SimPerception 新接口对齐: get_ball_state(step) + reset()。
    """

    def get_ball_state(self, step: int = 0):
        return np.zeros(3), np.zeros(3)

    def reset(self) -> None:
        """空操作（无门控状态）。"""



class FakeExecutor:
    """Mock 执行器 — 记录所有 execute 调用。"""

    def __init__(self) -> None:
        self.executed: list[np.ndarray] = []

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(12)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.executed.append(u_cmd.copy())


class FakeSafety:
    """Mock 安全 — 总是放行。"""

    def filter(self, u_cmd, arm_state):
        return u_cmd, True


class UnsafeSafety:
    """Mock 安全 — 总是拒绝（用于测试安全停止）。"""

    def filter(self, u_cmd, arm_state):
        return u_cmd, False


def test_runner_basic():
    """tracer: all-mock, run(10) 返回 dict, 5 步后 done。"""
    mpc = FakeMPC()
    executor = FakeExecutor()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=executor,
    )
    metrics = runner.run(max_steps=10)
    assert metrics["total_steps"] == 5  # FakeMPC 在第 5 步 done
    assert metrics["safe_steps"] == 5
    assert len(executor.executed) == 5


def test_runner_safety_stop():
    """safety 返回 is_safe=False → 第一步就停止，0 safe_steps。"""
    runner = EpisodeRunner(
        mpc=FakeMPC(),
        perception=FakePerception(),
        safety=UnsafeSafety(),
        executor=FakeExecutor(),
    )
    metrics = runner.run(max_steps=10)
    assert metrics["safe_steps"] == 0
    assert metrics["total_steps"] == 0


def test_runner_returns_metrics_from_executor():
    """EpisodeRunner 从 executor.get_metrics() 获取指标（不再需要 diagnostics）。"""
    class ExecutorWithMetrics(FakeExecutor):
        def get_metrics(self):
            return {"custom_metric": 42}

    runner = EpisodeRunner(
        mpc=FakeMPC(),
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=ExecutorWithMetrics(),
    )
    metrics = runner.run(max_steps=10)
    assert metrics.get("custom_metric") == 42


def test_pre_plan_hook_called_with_context():
    """pre_plan hook 在规划前被调用，携带 StepContext。"""
    from src.ilqt.step_context import StepContext
    contexts = []
    def hook(ctx: StepContext):
        contexts.append(ctx.step_count)
    runner = EpisodeRunner(
        mpc=FakeMPC(),
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=FakeExecutor(),
        pre_plan_hooks=[hook],
    )
    runner.run(max_steps=5)
    assert len(contexts) == 5
    assert contexts == [0, 1, 2, 3, 4]


def test_post_exec_hook_can_add_metrics():
    """post_exec hook 可向 metrics 字典追加自定义指标。"""
    from src.ilqt.step_context import StepContext
    def hook(ctx: StepContext):
        ctx.metrics["hook_ran"] = True
    runner = EpisodeRunner(
        mpc=FakeMPC(),
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=FakeExecutor(),
        post_exec_hooks=[hook],
    )
    metrics = runner.run(max_steps=5)
    assert metrics.get("hook_ran") is True


def test_mpc_controller_accepts_custom_strategy():
    """MPCController 应接受注入的自定义策略。"""
    from src.ilqt.mpc_controller import MPCController, MPCConfig
    from src.ilqt.strategy_config import StrategyConfig
    from src.ilqt.strategies.direction import ReflectDirection

    custom_direction = ReflectDirection(target_speed=3.0)
    # StrategyConfig 允许注入自定义策略，None 字段使用默认
    config = StrategyConfig(direction_policy=custom_direction)
    assert config.direction_policy is custom_direction
    assert config.follow_through is None  # 未注入 → 使用默认


# ---------------------------------------------------------------------------
# E2a S3：run 的有界异常清理与「确认完整返回的 execute 次数」日志回归
# ---------------------------------------------------------------------------


class _RunnerSentinel(Exception):
    """清理契约测试专用的哨兵异常；用实例身份（is）断言原异常对象传播。"""


class _RecordingMPC:
    """可注入故障的 MPC 替身，记录 start/step/stop 调用次数与 done 状态。"""

    def __init__(
        self,
        *,
        fail_at: str | None = None,
        sentinel: BaseException | None = None,
        stop_error: BaseException | None = None,
        done_after: int = 2,
    ) -> None:
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0
        self._fail_at = fail_at
        self._sentinel = sentinel
        self._stop_error = stop_error
        self._done_after = done_after
        self._step_count = 0
        self._done = False

    def start(
        self, ball_pos: np.ndarray, ball_vel: np.ndarray, arm_state: np.ndarray
    ) -> None:
        """记录启动；``fail_at="start"`` 时抛哨兵。"""
        self.start_calls += 1
        if self._fail_at == "start":
            raise self._sentinel

    def step(
        self, ball_pos: np.ndarray, ball_vel: np.ndarray, arm_state: np.ndarray
    ) -> MPCStepResult:
        """记录规划；``fail_at="step"`` 时抛哨兵；第 done_after 步后 done。"""
        self.step_calls += 1
        if self._fail_at == "step":
            raise self._sentinel
        self._step_count += 1
        if self._step_count >= self._done_after:
            self._done = True
        return MPCStepResult(u_cmd=np.zeros(6), phase="far", k_hit=10)

    def stop(self) -> None:
        """记录清理；``stop_error`` 非空时抛该异常。"""
        self.stop_calls += 1
        if self._stop_error is not None:
            raise self._stop_error

    @property
    def done(self) -> bool:
        """MPC 是否完成。"""
        return self._done


class _RecordingExecutor:
    """记录 execute/metrics/advance_ball 调用并可注入故障的执行器替身。"""

    def __init__(
        self,
        *,
        fail_at: str | None = None,
        sentinel: BaseException | None = None,
    ) -> None:
        self.executed: list[np.ndarray] = []
        self.execute_calls = 0
        self.get_arm_state_calls = 0
        self.get_metrics_calls = 0
        self.advance_ball_calls = 0
        self._fail_at = fail_at
        self._sentinel = sentinel

    def get_arm_state(self) -> np.ndarray:
        """返回固定 12 维臂状态。"""
        self.get_arm_state_calls += 1
        return np.zeros(12)

    def advance_ball(self, dt: float) -> None:
        """记录首次规划期间的球推进；``fail_at="advance_ball"`` 时抛哨兵。"""
        self.advance_ball_calls += 1
        if self._fail_at == "advance_ball":
            raise self._sentinel

    def execute(self, u_cmd: np.ndarray) -> None:
        """记录执行；``fail_at="execute"`` 时抛哨兵。"""
        self.execute_calls += 1
        if self._fail_at == "execute":
            raise self._sentinel
        self.executed.append(u_cmd.copy())

    def get_metrics(self) -> dict:
        """返回固定指标；``fail_at="get_metrics"`` 时抛哨兵。"""
        self.get_metrics_calls += 1
        if self._fail_at == "get_metrics":
            raise self._sentinel
        return {"fake_metric": 1}


class _PartialExecuteExecutor:
    """execute 先推进内部物理计数再抛哨兵，用于验证不猜测/不回滚物理步数。"""

    def __init__(self, sentinel: BaseException) -> None:
        self.physics_steps = 0
        self.execute_calls = 0
        self._sentinel = sentinel

    def get_arm_state(self) -> np.ndarray:
        """返回固定 12 维臂状态。"""
        return np.zeros(12)

    def execute(self, u_cmd: np.ndarray) -> None:
        """先模拟物理推进一次，再抛哨兵（不回滚该 mutation）。"""
        self.execute_calls += 1
        self.physics_steps += 1
        raise self._sentinel


class _ResettingPerception(FakePerception):
    """reset 抛哨兵的感知替身：该失败发生在尝试 start 之前。"""

    def __init__(self, sentinel: BaseException) -> None:
        self._sentinel = sentinel

    def reset(self) -> None:
        """抛哨兵，验证 start 之前不清理 MPC。"""
        raise self._sentinel


class _NoBallPerception(FakePerception):
    """初始球状态不可用（返回 None）的感知替身。"""

    def get_ball_state(self, step: int = 0) -> None:
        """始终返回 None（球不可用）；函数体隐式 return None。"""


class _RaisingSafety:
    """filter 抛哨兵的安全替身。"""

    def __init__(self, sentinel: BaseException) -> None:
        self.calls = 0
        self._sentinel = sentinel

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        """抛哨兵。"""
        self.calls += 1
        raise self._sentinel


def _make_runner(
    fault: str,
    sentinel: BaseException,
) -> tuple[EpisodeRunner, _RecordingMPC, _RecordingExecutor, list[int]]:
    """按故障注入点构造 runner 与可断言替身。

    Args:
        fault: 注入点，取值 start、advance_ball、pre_plan、mpc.step、post_plan、
            safety.filter、execute、post_exec、on_unsafe。
        sentinel: 各注入点共同抛出的哨兵异常对象。

    Returns:
        (runner, mpc, executor, on_done 调用记录列表)。
    """
    mpc_fail_at = {"start": "start", "mpc.step": "step"}.get(fault)
    executor_fail_at = {"advance_ball": "advance_ball", "execute": "execute"}.get(fault)
    mpc = _RecordingMPC(fail_at=mpc_fail_at, sentinel=sentinel)
    executor = _RecordingExecutor(fail_at=executor_fail_at, sentinel=sentinel)
    if fault == "safety.filter":
        safety = _RaisingSafety(sentinel)
    elif fault == "on_unsafe":
        safety = UnsafeSafety()
    else:
        safety = FakeSafety()

    def raising_hook(ctx: StepContext) -> None:
        raise sentinel

    done_calls: list[int] = []

    def on_done_hook(ctx: StepContext) -> None:
        done_calls.append(1)

    hook_kwargs: dict = {}
    if fault == "pre_plan":
        hook_kwargs["pre_plan_hooks"] = [raising_hook]
    elif fault == "post_plan":
        hook_kwargs["post_plan_hooks"] = [raising_hook]
    elif fault == "post_exec":
        hook_kwargs["post_exec_hooks"] = [raising_hook]
    elif fault == "on_unsafe":
        hook_kwargs["on_unsafe_hooks"] = [raising_hook]

    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=safety,
        executor=executor,
        on_done_hooks=[on_done_hook],
        **hook_kwargs,
    )
    return runner, mpc, executor, done_calls


@pytest.mark.parametrize(
    "fault",
    [
        "start",
        "advance_ball",
        "pre_plan",
        "mpc.step",
        "post_plan",
        "safety.filter",
        "execute",
        "post_exec",
        "on_unsafe",
    ],
)
def test_runner_cleans_mpc_once_on_error(fault: str) -> None:
    """从尝试 start 起任一环节抛错：只尝试一次 stop、不调 on_done、原异常对象传播。"""
    sentinel = _RunnerSentinel(f"fault:{fault}")
    runner, mpc, _executor, done_calls = _make_runner(fault, sentinel)

    with pytest.raises(_RunnerSentinel) as excinfo:
        runner.run(max_steps=10, first_plan_flight=fault == "advance_ball")

    assert excinfo.value is sentinel
    assert mpc.stop_calls == 1
    assert done_calls == []


def test_runner_post_exec_error_records_completed_execute(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """execute 已完整返回后 post_exec hook 抛错：计数=1、stop=1、无第二次 execute。"""
    sentinel = _RunnerSentinel("post_exec")
    runner, mpc, executor, done_calls = _make_runner("post_exec", sentinel)

    with caplog.at_level(logging.ERROR), pytest.raises(_RunnerSentinel) as excinfo:
        runner.run(max_steps=10)

    # pytest.raises 同时证明异常路径没有返回任何 metrics（不伪造 total_steps 字典）。
    assert excinfo.value is sentinel
    assert len(executor.executed) == 1  # 底层 fake 只记录到一次完整返回的 execute
    assert executor.execute_calls == 1  # 没有发起第二次 execute
    assert mpc.stop_calls == 1
    assert done_calls == []
    assert "确认完整返回的 execute 次数=1" in caplog.text


def test_runner_partial_execute_error_does_not_guess_physical_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """execute 先推进物理再抛错：不回滚、不猜测物理步数，日志只报告已完整返回次数=0。"""
    sentinel = _RunnerSentinel("partial_execute")
    mpc = _RecordingMPC()
    executor = _PartialExecuteExecutor(sentinel)
    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=executor,
    )

    with caplog.at_level(logging.ERROR), pytest.raises(_RunnerSentinel) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is sentinel
    assert mpc.stop_calls == 1
    assert executor.execute_calls == 1
    assert executor.physics_steps == 1  # 异常 execute 的物理推进不回滚
    assert "确认完整返回的 execute 次数=0" in caplog.text
    assert "不足以证明物理零步" in caplog.text


def test_runner_preserves_primary_error_when_stop_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """主异常与 stop 异常同时出现：保留主异常、记录清理错误、stop 只尝试一次。"""
    primary = _RunnerSentinel("primary")
    cleanup = _RunnerSentinel("cleanup")
    mpc = _RecordingMPC(fail_at="start", sentinel=primary, stop_error=cleanup)
    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=_RecordingExecutor(),
    )

    with caplog.at_level(logging.ERROR), pytest.raises(_RunnerSentinel) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is primary
    assert mpc.stop_calls == 1
    assert "异常清理时 mpc.stop() 抛错" in caplog.text
    assert "保留原始异常" in caplog.text


def test_runner_stop_failure_does_not_retry() -> None:
    """正常主循环结束后 stop 抛错：该异常直接传播、只调用一次 stop、on_done 不执行。"""
    sentinel = _RunnerSentinel("stop")
    mpc = _RecordingMPC(stop_error=sentinel)
    done_calls: list[int] = []

    def on_done_hook(ctx: StepContext) -> None:
        done_calls.append(1)

    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=_RecordingExecutor(),
        on_done_hooks=[on_done_hook],
    )

    with pytest.raises(_RunnerSentinel) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is sentinel
    assert mpc.stop_calls == 1
    assert done_calls == []


def test_runner_does_not_stop_before_start() -> None:
    """start 之前的失败不新增 stop：reset 抛错保持传播，no_ball 返回原字典。"""
    sentinel = _RunnerSentinel("reset")
    reset_mpc = _RecordingMPC()
    reset_runner = EpisodeRunner(
        mpc=reset_mpc,
        perception=_ResettingPerception(sentinel),
        safety=FakeSafety(),
        executor=_RecordingExecutor(),
    )
    with pytest.raises(_RunnerSentinel) as excinfo:
        reset_runner.run(max_steps=10)
    assert excinfo.value is sentinel
    assert reset_mpc.start_calls == 0
    assert reset_mpc.stop_calls == 0

    no_ball_mpc = _RecordingMPC()
    no_ball_runner = EpisodeRunner(
        mpc=no_ball_mpc,
        perception=_NoBallPerception(),
        safety=FakeSafety(),
        executor=_RecordingExecutor(),
    )
    metrics = no_ball_runner.run(max_steps=10)
    # no_ball 原返回字典逐字不变
    assert metrics == {
        "total_steps": 0,
        "safe_steps": 0,
        "error": "no_ball",
        "stop_reason": "no_ball",
        "unsafe": False,
    }
    assert no_ball_mpc.start_calls == 0
    assert no_ball_mpc.stop_calls == 0


def test_runner_done_hook_error_does_not_stop_twice() -> None:
    """正常 run 结束后 on_done hook 抛错：stop 恰好一次、不汇总指标、原异常传播。"""
    sentinel = _RunnerSentinel("on_done")
    mpc = _RecordingMPC()
    executor = _RecordingExecutor()

    def on_done_hook(ctx: StepContext) -> None:
        raise sentinel

    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=executor,
        on_done_hooks=[on_done_hook],
    )

    with pytest.raises(_RunnerSentinel) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is sentinel
    assert mpc.stop_calls == 1
    assert executor.get_metrics_calls == 0  # 指标汇总未执行，不返回 metrics


def test_runner_metrics_error_does_not_stop_twice() -> None:
    """executor.get_metrics 抛错：MPC 已停止，不再 stop，原异常传播。"""
    sentinel = _RunnerSentinel("get_metrics")
    mpc = _RecordingMPC()
    executor = _RecordingExecutor(fail_at="get_metrics", sentinel=sentinel)
    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=executor,
    )

    with pytest.raises(_RunnerSentinel) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is sentinel
    assert mpc.stop_calls == 1
    assert executor.get_metrics_calls == 1
