"""EpisodeRunner 管线编排器单元测试 — 全 mock，不依赖 MuJoCo。"""

import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.step_context import ExecutionTarget, StepContext
from src.perception.types import BallEstimate
from src.sim.episode_runtime import EpisodeBudgetFacts
from tests.helpers.ball_perception import FixedBallPerception


class FakeMPC:
    """Mock MPC — step 返回固定结果，第 N 步 done。"""

    def __init__(self) -> None:
        self._step_count = 0
        self._done = False
        # R2-03a：记录 runner 实际交付的球估计快照（None 表示未携带）。
        self.start_estimates: list[object] = []
        self.step_estimates: list[object] = []
        # S2：已接纳执行窗口的正式只读目标（与旧遥测 k_hit 分开）。
        self._execution_target = ExecutionTarget(
            k_hit=10,
            p_hit=np.array([0.40, 0.20, 0.80], dtype=np.float64),
            n_des=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )

    def start(self, ball_pos, ball_vel, arm_state, *, ball_estimate=None) -> None:
        self.start_estimates.append(ball_estimate)

    def step(self, ball_pos, ball_vel, arm_state, *, physical_step: int | None = None, ball_estimate=None) -> MPCStepResult:
        self.step_estimates.append(ball_estimate)
        self._step_count += 1
        if self._step_count >= 5:
            self._done = True
        return MPCStepResult(
            u_cmd=np.zeros(6),
            phase="far",
            k_hit=10,
            p_hit=self._execution_target.p_hit.copy(),
            n_des=self._execution_target.n_des.copy(),
            execution_target=self._execution_target,
        )

    def execution_target_snapshot(self) -> ExecutionTarget:
        """返回已接纳执行窗口的只读目标快照（首计划成功交付用）。"""
        return self._execution_target

    def stop(self) -> None:
        pass

    @property
    def done(self) -> bool:
        return self._done


# 固定球态替身统一由 tests/helpers/ball_perception.py 维护；本文件保留
# ``FakePerception`` 名称供既有测试与专用子类使用，行为不变。
FakePerception = FixedBallPerception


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
    metrics = runner.run(max_steps=10, simulation_dt=0.005)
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
    metrics = runner.run(max_steps=10, simulation_dt=0.005)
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
    metrics = runner.run(max_steps=10, simulation_dt=0.005)
    assert metrics.get("custom_metric") == 42


def test_explicit_simulation_dt_without_private_backreferences() -> None:
    """S1：普通 run 只消费显式 ``simulation_dt``，不反查私有物理步长。

    真实 ``EpisodeRunner`` 在 MPC 与执行器都**没有** ``config``/``config_dt``/
    ``_env`` 等反查字段时仍完成正常两步：n=0 首边界只需 offset；n=1 才按显式
    dt 推进球查询网格（查询时刻分别为 offset、offset+dt）。旧实现会因未知
    keyword ``simulation_dt`` 直接 TypeError，或试图反查不存在的私有字段。
    """
    offset = 12.5
    dt = 0.004

    class _NoBackreferenceExecutor:
        """无 ``_env`` 等环境反查字段的最小执行器替身。"""

        def __init__(self) -> None:
            self.executed: list[np.ndarray] = []

        def get_arm_state(self) -> np.ndarray:
            return np.zeros(12)

        def execute(self, u_cmd: np.ndarray) -> None:
            self.executed.append(u_cmd.copy())

    class _QueryTimePerception(FixedBallPerception):
        """记录每次查询时刻的固定球态替身（计数专用，留在本测试内）。"""

        def __init__(self) -> None:
            super().__init__()
            self.queries: list[tuple[int, float]] = []

        def get_ball_estimate(
            self, step: int = 0, *, state_at: float = 0.0
        ) -> BallEstimate | None:
            self.queries.append((int(step), float(state_at)))
            return super().get_ball_estimate(step, state_at=state_at)

    class _NoBackreferenceMPC:
        """无 ``config``/``config_dt``/``_env`` 反查字段的最小 MPC 替身。"""

        def __init__(self) -> None:
            self._step_count = 0
            self._done = False
            self.ball_estimates: list[object | None] = []

        def start(
            self,
            ball_pos,
            ball_vel,
            arm_state,
            *,
            physical_step: int | None = None,
            ball_estimate=None,
        ) -> None:
            del ball_pos, ball_vel, arm_state, physical_step
            self.ball_estimates.append(ball_estimate)

        def step(
            self,
            ball_pos,
            ball_vel,
            arm_state,
            *,
            physical_step: int | None = None,
            ball_estimate=None,
        ) -> MPCStepResult:
            del ball_pos, ball_vel, arm_state, physical_step
            self.ball_estimates.append(ball_estimate)
            self._step_count += 1
            if self._step_count >= 2:
                self._done = True
            return MPCStepResult(u_cmd=np.zeros(6), phase="far", k_hit=10)

        def stop(self) -> None:
            pass

        @property
        def done(self) -> bool:
            return self._done

    perception = _QueryTimePerception()
    mpc = _NoBackreferenceMPC()
    executor = _NoBackreferenceExecutor()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=perception,
        safety=FakeSafety(),
        executor=executor,
    )
    metrics = runner.run(max_steps=2, ball_state_at_offset=offset, simulation_dt=dt)

    assert metrics["stop_reason"] == "mpc_done"
    assert metrics["total_steps"] == 2
    assert metrics["safe_steps"] == 2
    assert len(executor.executed) == 2
    # n=0 的首查与主循环读都只需 offset；n=1 的读取按显式 dt 推进网格。
    assert [time for step, time in perception.queries if step == 0] == [offset, offset]
    assert [time for step, time in perception.queries if step == 1] == pytest.approx(
        [offset + dt]
    )
    # 实际交付给 MPC 的快照时刻与查询一致（首规划与逐步读都按同一显式边界）。
    assert mpc.ball_estimates[0] is not None
    assert mpc.ball_estimates[0].state_at == pytest.approx(offset)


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
    runner.run(max_steps=5, simulation_dt=0.005)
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
    metrics = runner.run(max_steps=5, simulation_dt=0.005)
    assert metrics.get("hook_ran") is True


def test_mpc_controller_accepts_custom_strategy():
    """MPCController 应接受注入的自定义策略。"""
    from src.ilqt.strategies.direction import ReflectDirection
    from src.ilqt.strategy_config import StrategyConfig

    custom_direction = ReflectDirection(target_speed=3.0)
    # StrategyConfig 允许注入自定义策略，None 字段使用默认
    config = StrategyConfig(direction_policy=custom_direction)
    assert config.direction_policy is custom_direction
    assert config.follow_through is None  # 未注入 → 使用默认


# ---------------------------------------------------------------------------
# S2：普通路径执行目标捕获/交付顺序与旧诊断副本隔离
# ---------------------------------------------------------------------------


class _TargetSnapshotMPC:
    """每步发布独立只读执行目标、并记录公开快照调用的 MPC 替身。"""

    def __init__(self, *, done_after: int = 2) -> None:
        self._done_after = done_after
        self._done = False
        self.step_calls = 0
        self.snapshot_calls = 0
        self.step_targets: list[ExecutionTarget] = []
        self._snapshot_target = self._make_target(7)

    @staticmethod
    def _make_target(k_hit: int) -> ExecutionTarget:
        """构造与生产同形的只读目标（p/n 不可写，k_hit 为整步窗口）。"""
        p_hit = np.array([0.40, 0.20, 0.80], dtype=np.float64)
        n_des = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        p_hit.setflags(write=False)
        n_des.setflags(write=False)
        return ExecutionTarget(k_hit=int(k_hit), p_hit=p_hit, n_des=n_des)

    def start(self, ball_pos, ball_vel, arm_state, *, ball_estimate=None) -> None:
        return None

    def step(self, ball_pos, ball_vel, arm_state, *, physical_step: int | None = None, ball_estimate=None) -> MPCStepResult:
        self.step_calls += 1
        target = self._make_target(7 - self.step_calls)
        self.step_targets.append(target)
        if self.step_calls >= self._done_after:
            self._done = True
        return MPCStepResult(
            u_cmd=np.full(6, 1.0),
            phase="far",
            k_hit=7 - self.step_calls,
            # 旧诊断副本是独立可写存储：hook 改写不得污染执行目标。
            p_hit=target.p_hit.copy(),
            n_des=target.n_des.copy(),
            execution_target=target,
        )

    def execution_target_snapshot(self) -> ExecutionTarget:
        """返回首计划成功后已接纳的公开只读目标快照。"""
        self.snapshot_calls += 1
        return self._snapshot_target

    def stop(self) -> None:
        return None

    @property
    def done(self) -> bool:
        return self._done


class _RecordingPrepareExecutor:
    """记录 prepare/execute 事件、目标引用与指令的执行器替身。"""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.prepared: list[ExecutionTarget | None] = []
        self.prepared_phases: list[str | None] = []
        self.prepared_physical_steps: list[int | None] = []
        self.executed: list[np.ndarray] = []
        self.executed_targets: list[ExecutionTarget | None] = []

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(12)

    def prepare_execution_step(
        self,
        target: ExecutionTarget | None,
        *,
        phase: str | None = None,
        physical_step: int | None = None,
    ) -> None:
        """记录本步交付的目标与标量（不复制数组、不推进物理）。"""
        self.events.append("prepare")
        self.prepared.append(target)
        self.prepared_phases.append(phase)
        self.prepared_physical_steps.append(physical_step)

    def execute(self, u_cmd: np.ndarray) -> None:
        """记录执行指令及执行时可见的已交付目标。"""
        self.events.append("execute")
        self.executed.append(np.array(u_cmd, copy=True))
        self.executed_targets.append(self.prepared[-1] if self.prepared else None)


class _RecordingSafety:
    """记录 filter 顺序、输入指令与当时已交付目标；总是放行。"""

    def __init__(self, executor: _RecordingPrepareExecutor) -> None:
        self._executor = executor
        self.events = executor.events
        self.inputs: list[np.ndarray] = []
        self.targets: list[ExecutionTarget | None] = []

    def filter(self, u_cmd, arm_state):
        """记录滤波看到的指令与 prepared 目标，原样放行。"""
        self.events.append("filter")
        self.inputs.append(np.array(u_cmd, copy=True))
        self.targets.append(
            self._executor.prepared[-1] if self._executor.prepared else None
        )
        return np.array(u_cmd, copy=True), True


def test_runner_prepares_before_filter_after_post_plan_hook() -> None:
    """S2：首计划快照先交付；每步 hook 之后、filter 之前 prepare，filter/execute 同源。"""
    mpc = _TargetSnapshotMPC(done_after=2)
    executor = _RecordingPrepareExecutor()
    safety = _RecordingSafety(executor)

    def hook(ctx: StepContext) -> None:
        executor.events.append("post_plan")

    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=safety,
        executor=executor,
        post_plan_hooks=[hook],
    )
    metrics = runner.run(max_steps=5, simulation_dt=0.005)

    assert metrics["total_steps"] == 2
    # 首计划成功后显式交付一次公开快照；随后每步 post_plan→prepare→filter→execute。
    assert executor.events == [
        "prepare",
        "post_plan", "prepare", "filter", "execute",
        "post_plan", "prepare", "filter", "execute",
    ]
    assert mpc.snapshot_calls == 1
    assert executor.prepared[0] is mpc._snapshot_target
    # 每步交付的是该步结果携带的目标引用，不是 hook 可改写的旧字段。
    assert executor.prepared[1:] == mpc.step_targets
    assert safety.targets == mpc.step_targets
    assert executor.executed_targets == mpc.step_targets
    for safety_target, step_target in zip(safety.targets, mpc.step_targets):
        assert safety_target is step_target
        assert np.shares_memory(safety_target.p_hit, step_target.p_hit)
        np.testing.assert_array_equal(safety_target.p_hit, step_target.p_hit)
    # 普通路径不传 phase/physical_step（相位保留原记录口径，步号取执行器权威值）。
    assert executor.prepared_phases == [None, None, None]
    assert executor.prepared_physical_steps == [None, None, None]


def test_post_plan_hook_does_not_mutate_captured_execution_target() -> None:
    """hook 改旧 p/n 诊断副本与 u_cmd：已捕获/交付目标不变，指令修改仍进安全滤波。"""
    mpc = _TargetSnapshotMPC(done_after=2)
    executor = _RecordingPrepareExecutor()
    safety = _RecordingSafety(executor)
    hook_calls: list[int] = []

    def hook(ctx: StepContext) -> None:
        executor.events.append("post_plan")
        hook_calls.append(ctx.step_count)
        # 旧遥测诊断副本：生产上 hook 可写，必须与执行目标隔离。
        assert ctx.mpc_result.p_hit is not None
        assert ctx.mpc_result.n_des is not None
        assert not np.shares_memory(
            ctx.mpc_result.p_hit, ctx.mpc_result.execution_target.p_hit
        )
        ctx.mpc_result.p_hit[:] = -9.0
        ctx.mpc_result.n_des[:] = -9.0
        # 替换 result 字段本身同样不得改变 Runner 在 hook 之前捕获的引用。
        ctx.mpc_result.execution_target = ExecutionTarget(
            k_hit=99,
            p_hit=np.full(3, -1.0),
            n_des=np.full(3, -1.0),
        )
        # 旧指令通道保持：hook 写入的 u_cmd 仍进入安全滤波/执行。
        ctx.u_cmd = np.full(6, 3.0)

    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=safety,
        executor=executor,
        post_plan_hooks=[hook],
    )
    runner.run(max_steps=5, simulation_dt=0.005)

    assert hook_calls == [0, 1]
    # 已捕获/交付的目标对象与数值不受 hook 改写旧诊断副本影响。
    assert executor.prepared[1:] == mpc.step_targets
    for target, expected_k_hit in zip(mpc.step_targets, (6, 5)):
        assert target.k_hit == expected_k_hit
        np.testing.assert_array_equal(
            target.p_hit, np.array([0.40, 0.20, 0.80])
        )
        np.testing.assert_array_equal(
            target.n_des, np.array([0.0, 1.0, 0.0])
        )
    # hook 对 u_cmd 的修改进入安全滤波，并原样进入执行。
    for filtered_u in safety.inputs:
        np.testing.assert_array_equal(filtered_u, np.full(6, 3.0))
    for executed_u in executor.executed:
        np.testing.assert_array_equal(executed_u, np.full(6, 3.0))


class _TargetlessStepResult:
    """旧式结果对象：只有控制/相位字段，没有正式的 ``execution_target``。"""

    def __init__(self) -> None:
        self.u_cmd = np.zeros(6)
        self.phase = "far"
        self.k_hit = 7


class _TargetlessResultMPC:
    """发布公开快照、但每步结果缺正式执行目标的 MPC 替身。"""

    def __init__(self) -> None:
        self._done = False
        self.step_calls = 0
        self._snapshot_target = _TargetSnapshotMPC._make_target(7)

    def start(
        self, ball_pos, ball_vel, arm_state, *, ball_estimate=None
    ) -> None:
        return None

    def step(
        self, ball_pos, ball_vel, arm_state, *,
        physical_step: int | None = None,
        ball_estimate=None,
    ) -> _TargetlessStepResult:
        self.step_calls += 1
        return _TargetlessStepResult()

    def execution_target_snapshot(self) -> ExecutionTarget:
        """返回首计划成功后已接纳的公开只读目标快照。"""
        return self._snapshot_target

    def stop(self) -> None:
        return None

    @property
    def done(self) -> bool:
        return self._done


def test_missing_execution_target_raises_attribute_error() -> None:
    """有 prepare 能力时结果缺正式 ``execution_target`` 必须暴露 AttributeError。

    正式执行目标字段不是可选探测点：执行器提供 ``prepare_execution_step``
    后 Runner 必须直接访问 ``result.execution_target``；缺字段静默退 None
    会把“无可交付目标”伪装成显式 None。
    """
    runner = EpisodeRunner(
        mpc=_TargetlessResultMPC(),
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=_RecordingPrepareExecutor(),
    )

    with pytest.raises(AttributeError):
        runner.run(max_steps=3, simulation_dt=0.005)


def test_missing_execution_target_snapshot_raises_attribute_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """首计划交付不得探测快照方法：缺 ``execution_target_snapshot`` 即抛错。

    公开快照是正式交付入口，不能因方法缺失而静默跳过首次交付（
    ``max_steps=0`` 时 prepared 应为空且无异常是缺陷行为）。
    """
    mpc = _TargetSnapshotMPC(done_after=2)
    monkeypatch.delattr(type(mpc), "execution_target_snapshot")
    executor = _RecordingPrepareExecutor()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=executor,
    )

    assert not hasattr(mpc, "execution_target_snapshot")
    with pytest.raises(AttributeError):
        runner.run(max_steps=0, simulation_dt=0.005)
    # 首次交付在异常前未发生（不得先交付其它目标再抛错）。
    assert executor.prepared == []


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
        # 显式物理步长：供 runner 换算显式查询时刻。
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
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: object | None = None,
    ) -> None:
        """记录启动；``fail_at="start"`` 时抛哨兵。"""
        self.start_calls += 1
        if self._fail_at == "start":
            raise self._sentinel

    def step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ) -> MPCStepResult:
        """记录规划；``fail_at="step"`` 时抛哨兵；第 done_after 步后 done。"""
        self.step_calls += 1
        if self._fail_at == "step":
            raise self._sentinel
        self._step_count += 1
        if self._step_count >= self._done_after:
            self._done = True
        return MPCStepResult(
            u_cmd=np.zeros(6),
            phase="far",
            k_hit=10,
            execution_target=ExecutionTarget(
                k_hit=10,
                p_hit=np.array([0.40, 0.20, 0.80], dtype=np.float64),
                n_des=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            ),
        )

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
    """记录 execute/metrics 调用并可注入故障的执行器替身。"""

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
        self._fail_at = fail_at
        self._sentinel = sentinel

    def get_arm_state(self) -> np.ndarray:
        """返回固定 12 维臂状态。"""
        self.get_arm_state_calls += 1
        return np.zeros(12)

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

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """无球语义：查询始终返回 None（保持 runner 的 no_ball 早退）。"""
        del step, state_at
        return None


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
        fault: 注入点，取值 start、pre_plan、mpc.step、post_plan、
            safety.filter、execute、post_exec、on_unsafe。
        sentinel: 各注入点共同抛出的哨兵异常对象。

    Returns:
        (runner, mpc, executor, on_done 调用记录列表)。
    """
    mpc_fail_at = {"start": "start", "mpc.step": "step"}.get(fault)
    executor_fail_at = {"execute": "execute"}.get(fault)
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
        runner.run(max_steps=10, simulation_dt=0.005)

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
        runner.run(max_steps=10, simulation_dt=0.005)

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
        runner.run(max_steps=10, simulation_dt=0.005)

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
        runner.run(max_steps=10, simulation_dt=0.005)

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
        runner.run(max_steps=10, simulation_dt=0.005)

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
        reset_runner.run(max_steps=10, simulation_dt=0.005)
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
    metrics = no_ball_runner.run(max_steps=10, simulation_dt=0.005)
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
        runner.run(max_steps=10, simulation_dt=0.005)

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
        runner.run(max_steps=10, simulation_dt=0.005)

    assert excinfo.value is sentinel
    assert mpc.stop_calls == 1
    assert executor.get_metrics_calls == 1


# ---------------------------------------------------------------------------
# R3-04：结果打包不得反向依赖 execution 的安全流程（行为回归，非源码扫描）
# ---------------------------------------------------------------------------

_R3_NQ = 7
_R3_NU = 7
_R3_NX = _R3_NQ + 6


class _FakeUnavailableExecution:
    """记录 ``set_contact_observer`` 挂接的 live 执行环境替身（R3-04）。

    结果打包若反向调用 execution 的安全证据助手，会通过
    ``set_contact_observer`` 把观察器挂到该替身上——这就是“结果打包改变
    live 环境”的可观察事实，而不是符号是否存在的静态判断。
    """

    NQ = _R3_NQ
    NU = _R3_NU
    NX = _R3_NX

    def __init__(self) -> None:
        self.data = SimpleNamespace(
            qpos=np.zeros(_R3_NQ),
            qvel=np.zeros(_R3_NQ),
            time=0.0,
        )
        self.observers: list[Any] = []

    def set_contact_observer(self, observer: Any) -> None:
        """记录编排挂接的禁止接触观察器（真实环境会绑定 live data）。"""
        self.observers.append(observer)


class _RecordingContactObserver:
    """记录 ``bind_live_data``/``check_initial`` 调用的观察器替身（R3-04）。"""

    def __init__(self) -> None:
        self.bound: Any = None
        self.checked_initial: np.ndarray | None = None
        self.stop_reason: str | None = None

    def bind_live_data(self, live_data: Any) -> None:
        """记录 live 数据绑定。"""
        self.bound = live_data

    def check_initial(self, qpos: np.ndarray) -> bool:
        """记录初始位形检查（返回 False 表示未观察到禁止接触）。"""
        self.checked_initial = np.array(qpos, copy=True)
        return False

    def finalize(
        self, *, safety_stop_count: int, emergency_stop_count: int
    ) -> dict[str, Any]:
        """返回与真实观察器同形的零执行安全证据快照。"""
        return {
            "applicability": "applicable",
            "sampling_complete": True,
            "executed_physical_steps": 0,
            "initial_forbidden_contact": False,
            "safety_stop_count": safety_stop_count,
            "emergency_stop_count": emergency_stop_count,
        }


def _make_ball_state_unavailable_prep() -> tuple[
    Any, _FakeUnavailableExecution, _RecordingContactObserver
]:
    """构造“球状态未就绪”结果打包的最小 prep 替身（R3-04）。

    ``robot_id="r1d_right"`` 使 HEAD 上的反向调用确实进入 R1D 安全证据分支
    并挂接观察器；``bundle.robot_id`` 保持 ``rm65`` 以跳过与本性无关的 R1D
    产物元数据分支。其余字段与 results 层真实读取口径一致。

    Returns:
        ``(prep, execution, observer)``：prep 替身、记录型 live 环境、观察器。
    """
    from src.sim.v12_config import resolve_v12_config

    execution = _FakeUnavailableExecution()
    prep = SimpleNamespace(
        config=resolve_v12_config(),
        bundle=SimpleNamespace(
            init_q=np.zeros(_R3_NQ),
            racket=None,
            robot_id="rm65",
            protected_contacts=(),
            physics_identity=None,
            joint_names=("r_joint1",),
        ),
        execution=execution,
        robot_id="r1d_right",
        # S3：结果层早退缺省只投影准备预算事实（RM65 缺省 H=200/原始 F=0）。
        budget=EpisodeBudgetFacts(
            total_horizon=200,
            follow_through_steps=0,
            requested_cap=None,
            main_steps=200,
            legacy_early_max_steps=200,
        ),
        backend={"requested": "cpp", "effective": "cpp"},
        p0_real=np.array([0.3, 0.0, 1.0]),
        v0_real=np.array([0.0, -5.0, 0.0]),
        rng=np.random.default_rng(0),
        target_center=np.zeros(3),
        workspace_radius=0.5,
        workspace_center=None,
        physics_snapshot=None,
    )
    observer = _RecordingContactObserver()
    return prep, execution, observer


def test_ball_state_unavailable_packing_does_not_bind_live_observer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """结果打包球状态未就绪结果时不得挂接 live 观察器（R3-04）。

    HEAD 行为（修复前）：``build_ball_state_unavailable_result`` 反向 import
    并调用 execution 的安全证据助手，助手会 ``set_contact_observer`` 挂接
    观察器、``bind_live_data`` 绑定真实数据并读取初始位形；因此本测试在未
    修复时失败，修复后通过——用行为断言锁住“结果打包无环境副作用”。
    """
    import src.sim.episode.execution as execution_module
    from src.sim.episode.results import build_ball_state_unavailable_result

    prep, execution, observer = _make_ball_state_unavailable_prep()
    monkeypatch.setattr(
        execution_module,
        "build_episode_contact_observer",
        lambda unavailable_prep: observer,
    )

    result = build_ball_state_unavailable_result(
        prep,
        run_metrics={
            "total_steps": 0,
            "safe_steps": 0,
            "error": "no_ball",
            "stop_reason": "no_ball",
            "unsafe": False,
        },
    )

    # 可观察的依赖方向：结果打包不触碰 live 环境（未挂接、未绑定、未读位形）。
    assert execution.observers == []
    assert observer.bound is None
    assert observer.checked_initial is None
    # 未显式传入安全证据时如实为 None，不伪造安全通过。
    assert result.metrics["safety_evidence"] is None
    assert result.metrics["failure_reason"] == "ball_state_unavailable"
    assert result.metrics["unreachable"] is False


def test_ball_state_unavailable_result_consumes_explicit_safety_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """结果打包只消费编排显式传入的安全证据，不重复挂接观察器（R3-04）。"""
    import src.sim.episode.execution as execution_module
    from src.sim.episode.execution import _finalize_unreachable_safety_evidence
    from src.sim.episode.results import build_ball_state_unavailable_result

    prep, execution, observer = _make_ball_state_unavailable_prep()
    monkeypatch.setattr(
        execution_module,
        "build_episode_contact_observer",
        lambda unavailable_prep: observer,
    )
    # 模拟 execution 编排先产生安全事实（该助手本身会挂接 live 观察器）。
    evidence = _finalize_unreachable_safety_evidence(prep)
    assert evidence is not None
    assert evidence["executed_physical_steps"] == 0
    assert execution.observers == [observer]
    assert observer.checked_initial is not None
    checked_before = np.array(observer.checked_initial, copy=True)

    result = build_ball_state_unavailable_result(
        prep,
        safety_evidence=evidence,
        run_metrics={
            "total_steps": 0,
            "safe_steps": 0,
            "error": "no_ball",
            "stop_reason": "no_ball",
            "unsafe": False,
        },
    )

    # 打包过程不再重复挂接/检查，只把同一份证据写进结果。
    assert result.metrics["safety_evidence"] is evidence
    assert execution.observers == [observer]
    assert np.array_equal(observer.checked_initial, checked_before)
    # 语义保留：非 unreachable、真实球初态、零执行原因不变。
    assert result.metrics["failure_reason"] == "ball_state_unavailable"
    assert result.metrics["unreachable"] is False
    assert result.metrics["serve"]["p0"] == prep.p0_real.tolist()


# ---------------------------------------------------------------------------
# S4：普通 run 的显式物理边界透传与时间来源不继承（time-plan-handoff-v1）
# ---------------------------------------------------------------------------
class _PhysicalStepRecordingMPC(FakeMPC):
    """记录 runner 交付给 ``mpc.step`` 的显式物理边界（None=连续调用面）。"""

    def __init__(self) -> None:
        super().__init__()
        self.physical_steps: list[int | None] = []

    def step(
        self,
        ball_pos,
        ball_vel,
        arm_state,
        *,
        physical_step: int | None = None,
        ball_estimate=None,
    ) -> MPCStepResult:
        self.physical_steps.append(
            None if physical_step is None else int(physical_step)
        )
        return super().step(
            ball_pos, ball_vel, arm_state, ball_estimate=ball_estimate,
        )


def test_ordinary_run_forwards_physical_step_only_with_explicit_dt() -> None:
    """S4：只有显式 ``simulation_dt`` 且无 ``now_provider`` 才透传物理边界。

    普通仿真执行路径必须把当前 ``step_count`` 作为显式物理边界交给
    ``mpc.step``（与执行器物理推进一致）；真机语义（``now_provider``）
    或未声明步长时不得伪装物理时钟，``mpc.step`` 收到 None。
    """
    # (1) 显式 simulation_dt：每次 step 都携带当前物理边界 0/1/2。
    simulation_mpc = _PhysicalStepRecordingMPC()
    simulation_executor = FakeExecutor()
    EpisodeRunner(
        mpc=simulation_mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=simulation_executor,
    ).run(max_steps=3, simulation_dt=0.005)
    assert simulation_mpc.physical_steps == [0, 1, 2]
    assert len(simulation_executor.executed) == 3

    # (2) 真机语义（now_provider）：时刻由宿主提供，不伪装物理边界。
    provider_mpc = _PhysicalStepRecordingMPC()
    EpisodeRunner(
        mpc=provider_mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=FakeExecutor(),
    ).run(max_steps=3, now_provider=lambda: 100.0)
    assert provider_mpc.physical_steps == [None, None, None]

    # (3) 未声明 simulation_dt：n=0 仍可执行，但不得携带显式物理步。
    implicit_mpc = _PhysicalStepRecordingMPC()
    EpisodeRunner(
        mpc=implicit_mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=FakeExecutor(),
    ).run(max_steps=1)
    assert implicit_mpc.physical_steps == [None]


def test_runner_reuse_resets_time_source() -> None:
    """S4：同一 runner 连续两次 run 不继承上一次的时间来源。"""
    mpc = _PhysicalStepRecordingMPC()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=FakeExecutor(),
    )
    runner.run(max_steps=2, simulation_dt=0.004)
    assert mpc.physical_steps == [0, 1]

    # 第二次 run 未声明步长：n=1 需要显式 simulation_dt → RuntimeError，
    # 说明上一次 run 的 simulation_dt 没有被继承；n=0 的 step 仍是连续面。
    del mpc.physical_steps[:]
    with pytest.raises(RuntimeError, match="simulation_dt"):
        runner.run(max_steps=2)
    assert mpc.physical_steps == [None]


class _PlanningFailedMPC:
    """首规划即失败的 MPC 替身：start 内置 done/planning_failed/planner_error。"""

    def __init__(self) -> None:
        self._done = False
        self._planning_failed = False
        self._planner_error: str | None = None
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0

    def start(
        self, ball_pos: Any, ball_vel: Any, arm_state: Any, *,
        ball_estimate: object | None = None,
    ) -> None:
        """模拟控制器首规划 outcome=error 的终态（同时置 done）。"""
        self.start_calls += 1
        self._done = True
        self._planning_failed = True
        self._planner_error = "first_plan_failed"

    def step(
        self, ball_pos: Any, ball_vel: Any, arm_state: Any, *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ) -> MPCStepResult:
        """规划失败后不得进入主循环；被调用即视为门控回归。"""
        self.step_calls += 1
        raise AssertionError("首规划失败后不得进入控制步")

    def stop(self) -> None:
        """记录清理调用。"""
        self.stop_calls += 1

    @property
    def done(self) -> bool:
        """首规划失败后控制器视为终态。"""
        return self._done

    @property
    def planning_failed(self) -> bool:
        """是否首规划失败。"""
        return self._planning_failed

    @property
    def planner_error(self) -> str | None:
        """规划失败文本（供 metrics 如实报告）。"""
        return self._planner_error


def test_first_plan_failure_skips_execution_and_reports_planner_error() -> None:
    """R1-08：首规划失败门控先于任何物理/执行步，且如实报告 planner_error。

    B2/S6：原用例位于首飞历史文件（``first_plan_flight=True`` 路径）；首飞
    入口退休后本普通 run 用例保留门控本身——规划失败不得推进任何物理步、
    不得归为 ``mpc_done``，``mpc.stop`` 仍恰一次。
    """
    executor = _RecordingExecutor()
    mpc = _PlanningFailedMPC()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=FakePerception(),
        safety=FakeSafety(),
        executor=executor,
    )

    metrics = runner.run(max_steps=2, simulation_dt=0.005)

    # 规划失败门控在首次执行前：零物理步、零 execute、零控制步。
    assert executor.execute_calls == 0
    assert executor.executed == []
    assert mpc.step_calls == 0
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "planner_error"
    assert metrics["planning_failed"] is True
    assert metrics["planner_error"] == "first_plan_failed"
    assert mpc.stop_calls == 1
