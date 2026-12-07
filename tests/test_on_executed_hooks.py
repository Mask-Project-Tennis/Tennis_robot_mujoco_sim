"""MC-10：execute 确认完整返回后的 ``on_executed_hooks`` 槽位与四路径帧对齐。

背景：候选 R3-04 在执行侧停止 / execute 后取消 / execute 后超时分支提前退出主
循环，导致 ``--dump-trajectory`` 少一帧（真实执行步=1、组件状态帧=1、recorder
帧=0），且不报错。本文件用**真实** ``EpisodeRunner`` + 记录型组件替身 + 真实
``TrajectoryRecorder`` 锁定：

1. ``execute`` 确认完整返回后立即调用 ``on_executed_hooks``（先于执行侧停止 /
   取消 / 超时判定）；
2. 正常 / 执行侧停止 / execute 后取消 / execute 后超时四条路径，执行步数 =
   组件状态帧数 = recorder 记录帧数；
3. ``post_exec_hooks`` 旧语义保持不变（上述停止步不运行），记录职责迁移到
   新槽位，不把外部副作用回调强行塞进停止步；
4. 不向停止路径追加物理步，停止原因优先级与计数不变。
"""

from __future__ import annotations

import time as _real_time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_execution_evidence_runner import _MemoryEvidence

from src.ilqt import episode_runner as episode_runner_module
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.run_control import CancelToken
from src.perception.types import BallEstimate
from src.real.trajectory_recorder import TrajectoryRecorder

_NU = 6
#: S7：普通 run 在 n>0 的球读取需要显式物理步长（生产 SimComponent 的 dt）。
_SIM_DT = 0.005
_REAL_PERF_COUNTER = _real_time.perf_counter


class _Clock:
    """可控单调时钟（只替换 runner 的 ``time.monotonic``）。"""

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

    def reset(self) -> None:
        return None


class _Safety:
    """总是放行的安全滤波替身。"""

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        return u_cmd, True


class _MockEnv:
    """真实 ``TrajectoryRecorder`` 所需的最小环境替身（执行步推进关节）。"""

    def __init__(self) -> None:
        self.arm_state = np.zeros(12, dtype=np.float64)
        self.steps = 0

    def get_arm_state(self) -> np.ndarray:
        return self.arm_state.copy()

    def get_ee_pos(self) -> np.ndarray:
        return np.array([0.3, 0.0, 1.0], dtype=np.float64)

    def advance(self) -> None:
        """模拟执行一步后的状态变化。"""
        self.steps += 1
        self.arm_state = self.arm_state.copy()
        self.arm_state[:6] += 0.01


class _RecordingExecutor:
    """记录型执行器：可在第 N 步锁存停止 / 置位取消 / 推进假时钟。"""

    def __init__(
        self,
        *,
        env: _MockEnv | None = None,
        clock: _Clock | None = None,
        stop_after: int | None = None,
        stop_reason: str = "observed_forbidden_contact",
        cancel_token: CancelToken | None = None,
        advance_clock_to: float | None = None,
    ) -> None:
        self._env = env
        self._clock = clock
        self._stop_after = stop_after
        self._stop_reason = stop_reason
        self._cancel_token = cancel_token
        self._advance_clock_to = advance_clock_to
        self.executed: list[np.ndarray] = []
        self.execution_stop_reason: str | None = None
        self.get_arm_state_calls = 0

    def get_arm_state(self) -> np.ndarray:
        self.get_arm_state_calls += 1
        if self._env is not None:
            return self._env.get_arm_state()
        return np.zeros(12, dtype=np.float64)

    def execute(self, u_cmd: np.ndarray) -> None:
        """完整执行一步（本步内不抛异常）。"""
        self.executed.append(np.asarray(u_cmd, dtype=np.float64).copy())
        if self._env is not None:
            self._env.advance()
        if self._stop_after is not None and len(self.executed) >= self._stop_after:
            # 该步真实执行完成后观察器才锁存停止原因，与真实 SimComponent 一致。
            self.execution_stop_reason = self._stop_reason
        if self._cancel_token is not None:
            self._cancel_token.cancel()
        if self._advance_clock_to is not None and self._clock is not None:
            self._clock.value = float(self._advance_clock_to)


class _ScriptedMPC:
    """脚本化 MPC 替身：第 ``done_after`` 次 step 后置 ``done=True``。

    S1/S7：物理步长只由 ``runner.run(simulation_dt=...)`` 显式声明，本替身不再
    提供 ``config`` 反查假属性；显式 dt 时 runner 会把物理边界 n 作为
    ``physical_step`` 透传，因此 step 签名接纳该关键字。
    """

    def __init__(self, done_after: int) -> None:
        self._done_after = done_after
        self._done = False
        self.step_calls = 0
        self.stop_calls = 0

    def start(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: object | None = None,
    ) -> None:
        return None

    def step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ) -> MPCStepResult:
        self.step_calls += 1
        if self.step_calls >= self._done_after:
            self._done = True
        return MPCStepResult(
            u_cmd=np.zeros(_NU, dtype=np.float64), phase="far", k_hit=10
        )

    def stop(self) -> None:
        self.stop_calls += 1

    @property
    def done(self) -> bool:
        return self._done


def _runner(
    *,
    mpc: _ScriptedMPC,
    executor: _RecordingExecutor,
    on_executed_hooks: list | None = None,
    post_exec_hooks: list | None = None,
    objective_evidence: Any | None = None,
) -> EpisodeRunner:
    """构造真实 runner + 记录型组件替身。"""
    return EpisodeRunner(
        mpc=mpc,
        perception=_Perception(),
        safety=_Safety(),
        executor=executor,
        on_executed_hooks=on_executed_hooks,
        post_exec_hooks=post_exec_hooks,
        objective_evidence=objective_evidence,
    )


def _recorder_hook(
    *, dt: float = 0.005
) -> tuple[TrajectoryRecorder, Any]:
    """构造真实 recorder 及其记录 hook（与 assembly 中同一职责）。"""
    env = _MockEnv()
    recorder = TrajectoryRecorder(
        env=env,
        init_q=np.zeros(_NU, dtype=np.float64),
        init_q_left=np.zeros(0, dtype=np.float64),
        dt=dt,
        metadata={"p0": [2.0, 0.0, 1.5], "v0": [-7.0, 0.0, 0.0]},
    )
    return recorder, recorder.make_hook()


def _assert_frames_aligned(runner: EpisodeRunner, executor: _RecordingExecutor) -> dict:
    """运行 runner 并断言行对齐，返回 metrics。"""
    metrics = runner.run(max_steps=10, simulation_dt=_SIM_DT)
    assert len(executor.executed) == metrics["total_steps"], (
        "执行步数必须等于 runner 计数"
    )
    return metrics


# ---------------------------------------------------------------------------
# 1. 正常路径：on_executed 与 post_exec 都逐步运行，recorder 帧=执行步
# ---------------------------------------------------------------------------


def test_normal_path_on_executed_runs_before_post_exec() -> None:
    """正常完成：on_executed 每步一次，post_exec 旧语义不变，recorder 帧对齐。"""
    recorder, record_hook = _recorder_hook()
    order: list[str] = []

    def _on_executed(ctx: Any) -> None:
        order.append(f"executed:{ctx.step_count}")
        record_hook(ctx)

    def _post_exec(ctx: Any) -> None:
        order.append(f"post:{ctx.step_count}")

    mpc = _ScriptedMPC(done_after=3)
    executor = _RecordingExecutor()
    runner = _runner(
        mpc=mpc,
        executor=executor,
        on_executed_hooks=[_on_executed],
        post_exec_hooks=[_post_exec],
    )

    metrics = runner.run(max_steps=10, simulation_dt=_SIM_DT)

    assert len(executor.executed) == 3
    assert order == [
        "executed:0", "post:0",
        "executed:1", "post:1",
        "executed:2", "post:2",
    ], "on_executed 必须先于 post_exec，且每步恰好各一次"
    assert metrics["total_steps"] == 3
    assert metrics["safe_steps"] == 3
    traj = recorder.to_trajectory()
    assert traj.q_actual.shape[0] == 3
    np.testing.assert_allclose(traj.timestamps, np.arange(3) * 0.005)
    assert metrics["stop_reason"] == "mpc_done"


# ---------------------------------------------------------------------------
# 2. 执行侧停止路径：停止步也必须有记录帧；post_exec 不运行（旧语义）
# ---------------------------------------------------------------------------


def test_execution_stop_step_is_recorded_and_post_exec_skipped() -> None:
    """执行侧停止：2 步执行 → 2 帧记录；post_exec 仅 1 次；不追加物理步。"""
    recorder, record_hook = _recorder_hook()
    executed_calls: list[int] = []
    post_exec_calls: list[int] = []

    def _on_executed(ctx: Any) -> None:
        executed_calls.append(ctx.step_count)
        record_hook(ctx)

    mpc = _ScriptedMPC(done_after=99)
    executor = _RecordingExecutor(stop_after=2)
    runner = _runner(
        mpc=mpc,
        executor=executor,
        on_executed_hooks=[_on_executed],
        post_exec_hooks=[lambda ctx: post_exec_calls.append(ctx.step_count)],
    )

    metrics = runner.run(max_steps=10, simulation_dt=_SIM_DT)

    assert len(executor.executed) == 2, "不得追加第三个物理步"
    assert executed_calls == [0, 1], "停止步（step 1）也必须记录"
    assert post_exec_calls == [0], "post_exec 旧语义：停止步不运行"
    assert metrics["total_steps"] == 2
    assert metrics["safe_steps"] == 1, "违例步不计入 safe_steps"
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    traj = recorder.to_trajectory()
    assert traj.q_actual.shape[0] == len(executor.executed) == 2
    assert metrics["total_steps"] == traj.q_actual.shape[0]


# ---------------------------------------------------------------------------
# 3. execute 后取消路径：取消步已完整执行，必须有记录帧
# ---------------------------------------------------------------------------


def test_cancel_after_execute_step_is_recorded() -> None:
    """execute 内取消：1 步执行 → 1 帧记录；post_exec 不运行；计数保留。"""
    recorder, record_hook = _recorder_hook()
    executed_calls: list[int] = []
    post_exec_calls: list[int] = []
    token = CancelToken()

    def _on_executed(ctx: Any) -> None:
        executed_calls.append(ctx.step_count)
        record_hook(ctx)

    mpc = _ScriptedMPC(done_after=99)
    executor = _RecordingExecutor(cancel_token=token)
    runner = _runner(
        mpc=mpc,
        executor=executor,
        on_executed_hooks=[_on_executed],
        post_exec_hooks=[lambda ctx: post_exec_calls.append(ctx.step_count)],
    )

    metrics = runner.run(max_steps=10, cancellation=token, simulation_dt=_SIM_DT)

    assert len(executor.executed) == 1
    assert executed_calls == [0]
    assert post_exec_calls == []
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1
    assert metrics["cancelled"] is True
    assert metrics["stop_reason"] == "cancelled"
    traj = recorder.to_trajectory()
    assert traj.q_actual.shape[0] == len(executor.executed) == 1


# ---------------------------------------------------------------------------
# 4. execute 后超时路径：超时步已完整执行，必须有记录帧
# ---------------------------------------------------------------------------


def test_timeout_after_execute_step_is_recorded(clock: _Clock) -> None:
    """execute 内越过 deadline：1 步执行 → 1 帧记录；post_exec 不运行。"""
    recorder, record_hook = _recorder_hook()
    executed_calls: list[int] = []
    post_exec_calls: list[int] = []

    def _on_executed(ctx: Any) -> None:
        executed_calls.append(ctx.step_count)
        record_hook(ctx)

    mpc = _ScriptedMPC(done_after=99)
    executor = _RecordingExecutor(clock=clock, advance_clock_to=2.0)
    runner = _runner(
        mpc=mpc,
        executor=executor,
        on_executed_hooks=[_on_executed],
        post_exec_hooks=[lambda ctx: post_exec_calls.append(ctx.step_count)],
    )

    metrics = runner.run(max_steps=10, deadline_monotonic=1.0, simulation_dt=_SIM_DT)

    assert len(executor.executed) == 1
    assert executed_calls == [0]
    assert post_exec_calls == []
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1
    assert metrics["timed_out"] is True
    assert metrics["stop_reason"] == "timeout"
    traj = recorder.to_trajectory()
    assert traj.q_actual.shape[0] == len(executor.executed) == 1


# ---------------------------------------------------------------------------
# 5. 无 on_executed hook 时旧行为不变（默认空列表）
# ---------------------------------------------------------------------------


def test_on_executed_hooks_default_empty_keeps_old_behavior() -> None:
    """未注入 on_executed hook：正常路径行为与旧版一致。"""
    mpc = _ScriptedMPC(done_after=2)
    executor = _RecordingExecutor()
    runner = _runner(mpc=mpc, executor=executor)

    metrics = runner.run(max_steps=10, simulation_dt=_SIM_DT)

    assert len(executor.executed) == 2
    assert metrics["total_steps"] == 2
    assert metrics["stop_reason"] == "mpc_done"


# ---------------------------------------------------------------------------
# 6. on_executed hook 抛错：异常原样传播，mpc.stop 恰好一次
# ---------------------------------------------------------------------------


def test_on_executed_hook_error_propagates_and_stops_once() -> None:
    """记录 hook 抛错：异常不被吞掉、stop 恰好一次、不伪造完成态。"""
    mpc = _ScriptedMPC(done_after=99)
    executor = _RecordingExecutor()

    def _boom(ctx: Any) -> None:
        raise RuntimeError("on_executed boom")

    runner = _runner(mpc=mpc, executor=executor, on_executed_hooks=[_boom])

    with pytest.raises(RuntimeError, match="on_executed boom"):
        runner.run(max_steps=5, simulation_dt=_SIM_DT)

    assert len(executor.executed) == 1, "抛错发生在 1 次完整 execute 之后"
    assert mpc.stop_calls == 1, "异常路径仍只 stop 一次"


# ---------------------------------------------------------------------------
# 7. B3/T8：hook 抛错不得把 execute 的 completed 改成 raised
# ---------------------------------------------------------------------------


def test_on_executed_hook_error_keeps_execute_completed() -> None:
    """hook 抛错后已完成的执行调用保持 completed，且不重复完成。"""
    evidence = _MemoryEvidence()
    mpc = _ScriptedMPC(done_after=99)
    executor = _RecordingExecutor()

    def _boom(ctx: Any) -> None:
        raise RuntimeError("on_executed boom")

    runner = _runner(
        mpc=mpc,
        executor=executor,
        on_executed_hooks=[_boom],
        objective_evidence=evidence,
    )

    with pytest.raises(RuntimeError, match="on_executed boom"):
        runner.run(max_steps=5, simulation_dt=_SIM_DT)

    assert len(executor.executed) == 1, "抛错发生在 1 次完整 execute 之后"
    assert mpc.stop_calls == 1, "异常路径仍只 stop 一次"
    # 执行调用在 hook 之前已 complete，hook 异常不得改写为 failed/raised。
    assert evidence.statuses == {0: "completed"}
    assert [event[0] for event in evidence.log] == ["consumed", "begin", "complete"]
