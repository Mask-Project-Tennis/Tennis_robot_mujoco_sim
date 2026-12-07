"""B3/T8 执行证据：``EpisodeRunner`` 唯一 ``execute`` 调用点的证据语义测试。

覆盖 Task8 条款：
* ``execute`` 前登记 ``started``，完整返回后立即 ``completed``（先于既有
  ``on_executed`` hooks）；
* 只有 ``execute`` 自身抛 ``BaseException`` 才登记 ``raised``/``fail_execute``
  并原样重抛原异常对象；
* ``on_executed`` hook 抛错不得把已完成的调用改成 raised，也不得重复完成；
* 证据记录器自身抛错只影响证据，不改变执行/停止/异常语义；
* 安全拒绝、检查点 8 取消只写 ``not_called`` 消费事实，不制造执行调用。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.run_control import CancelToken
from src.perception.types import BallEstimate

_NU = 12


class _MemoryEvidence:
    """内存版 ``ExecutionCallEvidence``：按发生顺序记录全部协议调用。

    同时实现可选 ``record_consumed`` 与 ``snapshot``，用中性 dict 保存记录，
    便于断言顺序/调用号/状态，不依赖真实 recording 模块。
    """

    def __init__(self, log: list[tuple[object, ...]] | None = None) -> None:
        self.log: list[tuple[object, ...]] = log if log is not None else []
        self.records: dict[int, dict[str, object]] = {}
        self.statuses: dict[int, str] = {}
        self.consumed_records: list[dict[str, object]] = []
        self._next_call_id = 0

    def begin_execute(self, record: dict[str, object]) -> int:
        """登记一次执行调用开始，返回递增的调用号。"""
        call_id = self._next_call_id
        self._next_call_id += 1
        self.records[call_id] = dict(record)
        self.statuses[call_id] = "started"
        self.log.append(("begin", call_id, record.get("call_status")))
        return call_id

    def complete_execute(self, call_id: int) -> None:
        """标记调用完整返回。"""
        self.statuses[call_id] = "completed"
        self.log.append(("complete", call_id))

    def fail_execute(self, call_id: int, error_type: str, error_message: str) -> None:
        """标记调用自身抛错（raised）。"""
        self.statuses[call_id] = "failed"
        self.log.append(("fail", call_id, error_type, error_message))

    def record_consumed(self, record: dict[str, object]) -> None:
        """记录一次已消费控制事实（可能未真正执行）。"""
        self.consumed_records.append(dict(record))
        self.log.append(
            (
                "consumed",
                record.get("episode_step"),
                record.get("call_status"),
                record.get("reason"),
            )
        )

    def snapshot(self) -> dict[str, object]:
        """返回与真实记录器同构的中性快照（深拷贝一层足够本测试）。"""
        return {
            "consumed": [dict(record) for record in self.consumed_records],
            "execution_calls": [
                {
                    "call_id": call_id,
                    "status": self.statuses[call_id],
                    "record": dict(self.records[call_id]),
                }
                for call_id in sorted(self.records)
            ],
        }


class _ExplodingEvidence:
    """所有协议方法都抛错的记录器：验证证据故障不改变执行语义。"""

    def begin_execute(self, record: dict[str, object]) -> int:
        raise RuntimeError("evidence begin boom")

    def complete_execute(self, call_id: int) -> None:
        raise RuntimeError("evidence complete boom")

    def fail_execute(self, call_id: int, error_type: str, error_message: str) -> None:
        raise RuntimeError("evidence fail boom")

    def record_consumed(self, record: dict[str, object]) -> None:
        raise RuntimeError("evidence consumed boom")


class _FakeMPC:
    """脚本化 MPC：返回带 T8 ``control_source``/``plan_id`` 字段的真实结果对象。"""

    def __init__(self, *, done_after: int | None = None) -> None:
        self.done = False
        self.start_calls = 0
        self.stop_calls = 0
        self.ball_unreachable = False
        self.planning_failed = False
        self.planner_error: str | None = None
        self._steps = 0
        self._done_after = done_after

    def start(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: object | None = None,
    ) -> None:
        self.start_calls += 1

    def step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ) -> MPCStepResult:
        self._steps += 1
        if self._done_after is not None and self._steps >= self._done_after:
            self.done = True
        return MPCStepResult(
            u_cmd=np.full(_NU, 0.2 * self._steps, dtype=np.float64),
            phase="near",
            k_hit=3,
            control_source="accepted_plan",
            plan_id=100 + self._steps,
            accepted_buffer_index=self._steps - 1,
        )

    def stop(self) -> None:
        self.stop_calls += 1


class _FakePerception:
    """固定球状态感知替身。"""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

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


class _FakeSafety:
    """可配置安全滤波替身：默认按 0.5 缩放以区分规划指令与执行器输入。"""

    def __init__(
        self,
        *,
        is_safe: bool = True,
        scale: float = 0.5,
        on_filter: Any = None,
    ) -> None:
        self._is_safe = is_safe
        self._scale = scale
        self._on_filter = on_filter

    def filter(
        self,
        u_cmd: np.ndarray,
        arm_state: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        if self._on_filter is not None:
            self._on_filter()
        return np.asarray(u_cmd, dtype=np.float64) * self._scale, self._is_safe


class _FakeExecutor:
    """可脚本化执行器替身：可在第 N 次调用时先推进状态再抛错。"""

    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        fail_exc: BaseException | None = None,
    ) -> None:
        self.executed = 0
        self.arm_state = np.zeros(_NU, dtype=np.float64)
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)
        self.execution_stop_reason: str | None = None
        self._fail_on_call = fail_on_call
        self._fail_exc = fail_exc
        self._metrics: dict[str, object] = {}

    def get_arm_state(self) -> np.ndarray:
        return np.array(self.arm_state, dtype=np.float64, copy=True)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.executed += 1
        if self._fail_on_call is not None and self.executed == self._fail_on_call:
            # 模拟真实执行器已推进部分物理后才抛错（不得据此反推物理步数）。
            self.arm_state = self.arm_state + np.asarray(u_cmd, dtype=np.float64)
            if self._fail_exc is not None:
                raise self._fail_exc
            raise RuntimeError("executor boom")
        self.arm_state = self.arm_state + np.asarray(u_cmd, dtype=np.float64)

    def get_metrics(self) -> dict[str, object]:
        return dict(self._metrics)


def _build_runner(
    *,
    evidence: Any = None,
    mpc: _FakeMPC | None = None,
    safety: _FakeSafety | None = None,
    executor: _FakeExecutor | None = None,
    post_plan_hooks: list[Any] | None = None,
    on_executed_hooks: list[Any] | None = None,
    on_unsafe_hooks: list[Any] | None = None,
    on_done_hooks: list[Any] | None = None,
) -> tuple[EpisodeRunner, _FakeMPC, _FakeExecutor]:
    """组装 runner 及可断言的替身组件。"""
    fake_mpc = mpc if mpc is not None else _FakeMPC(done_after=None)
    fake_executor = executor if executor is not None else _FakeExecutor()
    runner = EpisodeRunner(
        fake_mpc,
        _FakePerception(),
        safety if safety is not None else _FakeSafety(),
        fake_executor,
        post_plan_hooks=post_plan_hooks,
        on_executed_hooks=on_executed_hooks,
        on_unsafe_hooks=on_unsafe_hooks,
        on_done_hooks=on_done_hooks,
        objective_evidence=evidence,
    )
    return runner, fake_mpc, fake_executor


class _CancellingMPC(_FakeMPC):
    """``step`` 返回后置位取消令牌的 MPC（检查点 6 反例）。"""

    def __init__(self, token: CancelToken) -> None:
        super().__init__(done_after=None)
        self._token = token
        self.step_calls = 0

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
        result = super().step(ball_pos, ball_vel, arm_state)
        self._token.cancel()
        return result


class _PlanningFailureMPC(_FakeMPC):
    """``step`` 返回后置规划失败标记的 MPC（规划失败门控边界）。"""

    def step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ) -> MPCStepResult:
        result = super().step(ball_pos, ball_vel, arm_state)
        self.planning_failed = True
        self.planner_error = "planner boom"
        return result


class _StopRaisingMPC(_FakeMPC):
    """``stop`` 自身抛次级异常的 MPC（E6 清理期间 stop 反例）。"""

    def __init__(self, exc: BaseException) -> None:
        super().__init__(done_after=None)
        self._stop_exc = exc

    def stop(self) -> None:
        self.stop_calls += 1
        raise self._stop_exc


class _SecondaryEvidence:
    """证据层包装：指定协议方法抛次级异常，其余委托内存证据。

    用于复现 E6 反例——执行器抛出原异常时，记录器的 ``fail_execute`` 再抛
    ``KeyboardInterrupt`` 等次级异常不得覆盖原异常；``calls`` 记录实际尝试
    调用的方法名，供断言“清理期间确实尝试登记过”。
    """

    def __init__(self, method: str, exc: BaseException) -> None:
        self.inner = _MemoryEvidence()
        self.calls: list[str] = []
        self._method = method
        self._exc = exc

    def _guard(self, method: str) -> None:
        self.calls.append(method)
        if method == self._method:
            raise self._exc

    def begin_execute(self, record: dict[str, object]) -> int:
        self._guard("begin_execute")
        return self.inner.begin_execute(record)

    def complete_execute(self, call_id: int) -> None:
        self._guard("complete_execute")
        self.inner.complete_execute(call_id)

    def fail_execute(self, call_id: int, error_type: str, error_message: str) -> None:
        self._guard("fail_execute")
        self.inner.fail_execute(call_id, error_type, error_message)

    def record_consumed(self, record: dict[str, object]) -> None:
        self._guard("record_consumed")
        self.inner.record_consumed(record)


def test_memory_evidence_satisfies_execution_call_evidence_protocol() -> None:
    """新增窄协议是 runtime_checkable 的，内存实现可直接通过 isinstance。"""
    from src.ilqt.components.protocols import ExecutionCallEvidence

    assert isinstance(_MemoryEvidence(), ExecutionCallEvidence)


def test_runner_records_started_completed_then_raised_on_execute_error() -> None:
    """两次完整返回记 completed，第三次 execute 抛错记 raised 并原样重抛。"""
    log: list[tuple[object, ...]] = []
    evidence = _MemoryEvidence(log)
    boom = RuntimeError("执行器内部爆炸")
    executor = _FakeExecutor(fail_on_call=3, fail_exc=boom)
    hooks: list[int] = []

    def _on_executed(ctx: Any) -> None:
        hooks.append(ctx.step_count)
        log.append(("hook", ctx.step_count))

    runner, mpc, _ = _build_runner(
        evidence=evidence,
        executor=executor,
        on_executed_hooks=[_on_executed],
    )
    with pytest.raises(RuntimeError) as excinfo:
        runner.run(max_steps=10, simulation_dt=0.005)

    # 原异常对象与 traceback 原样传播；stop 只一次、不 on_done。
    assert excinfo.value is boom
    assert excinfo.value.__traceback__ is not None
    assert mpc.start_calls == 1
    assert mpc.stop_calls == 1
    assert executor.executed == 3
    # hook 只在前两次真实完整返回后运行。
    assert hooks == [0, 1]
    # 证据事件顺序逐字断言：consumed → started → completed → hook，最后 raised。
    assert log == [
        ("consumed", 0, "called", None),
        ("begin", 0, "started"),
        ("complete", 0),
        ("hook", 0),
        ("consumed", 1, "called", None),
        ("begin", 1, "started"),
        ("complete", 1),
        ("hook", 1),
        ("consumed", 2, "called", None),
        ("begin", 2, "started"),
        ("fail", 2, "RuntimeError", "执行器内部爆炸"),
    ]
    # 调用号递增、状态正确、无重复完成。
    assert evidence.statuses == {0: "completed", 1: "completed", 2: "failed"}
    # started 记录携带本步可得的控制/执行字段，且两套指令不混名。
    first = evidence.records[0]
    assert first["episode_step"] == 0
    assert first["phase"] == "near"
    assert first["control_source"] == "accepted_plan"
    assert first["plan_id"] == 101
    assert first["accepted_buffer_index"] == 0
    assert first["call_status"] == "started"
    np.testing.assert_allclose(first["controller_u"], np.full(_NU, 0.2))
    np.testing.assert_allclose(first["executor_input_u"], np.full(_NU, 0.1))
    consumed = evidence.consumed_records[0]
    assert consumed["call_status"] == "called"
    np.testing.assert_allclose(consumed["controller_u"], np.full(_NU, 0.2))
    np.testing.assert_allclose(consumed["executor_input_u"], np.full(_NU, 0.1))
    # 第三次（raised）记录同样先有消费事实，再登记 started。
    assert evidence.consumed_records[2]["call_status"] == "called"
    assert evidence.records[2]["plan_id"] == 103


def test_on_executed_hook_error_keeps_completed_and_does_not_duplicate() -> None:
    """hook 抛错时已完成的调用保持 completed，不改成 raised、不重复完成。"""
    log: list[tuple[object, ...]] = []
    evidence = _MemoryEvidence(log)
    hook_boom = ValueError("记录 hook 失败")
    on_done_calls: list[int] = []

    def _raising_hook(ctx: Any) -> None:
        log.append(("hook", ctx.step_count))
        raise hook_boom

    runner, mpc, executor = _build_runner(
        evidence=evidence,
        on_executed_hooks=[_raising_hook],
        on_done_hooks=[lambda ctx: on_done_calls.append(ctx.step_count)],
    )
    with pytest.raises(ValueError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is hook_boom
    assert mpc.stop_calls == 1
    assert executor.executed == 1
    assert on_done_calls == []
    # 恰好一次完成，且不会被 hook 异常改写成 failed。
    assert evidence.statuses == {0: "completed"}
    assert [event[0] for event in log] == ["consumed", "begin", "complete", "hook"]
    assert evidence.records[0]["call_status"] == "started"


def test_recorder_failure_does_not_change_execution_semantics() -> None:
    """证据记录器自身全部方法抛错时，episode 仍正常完成。"""
    mpc = _FakeMPC(done_after=2)
    executor = _FakeExecutor()
    runner, _, _ = _build_runner(
        evidence=_ExplodingEvidence(),
        mpc=mpc,
        executor=executor,
    )
    metrics = runner.run(max_steps=10, simulation_dt=0.005)

    assert metrics["total_steps"] == 2
    assert metrics["safe_steps"] == 2
    assert metrics["stop_reason"] == "mpc_done"
    assert executor.executed == 2
    assert mpc.stop_calls == 1


def test_safety_rejection_records_not_called_and_skips_execute() -> None:
    """安全拒绝只写 not_called+unsafe 消费事实，不制造执行调用。"""
    log: list[tuple[object, ...]] = []
    evidence = _MemoryEvidence(log)
    executor = _FakeExecutor()
    runner, mpc, _ = _build_runner(
        evidence=evidence,
        safety=_FakeSafety(is_safe=False),
        executor=executor,
    )
    metrics = runner.run(max_steps=10)

    assert metrics["stop_reason"] == "unsafe"
    assert metrics["total_steps"] == 0
    assert executor.executed == 0
    assert mpc.stop_calls == 1
    # 没有任何执行调用证据，只有一条阻断的消费事实。
    assert evidence.records == {}
    assert evidence.statuses == {}
    assert log == [("consumed", 0, "not_called", "unsafe")]
    assert evidence.consumed_records[0]["control_source"] == "accepted_plan"
    np.testing.assert_allclose(
        evidence.consumed_records[0]["executor_input_u"], np.full(_NU, 0.1)
    )


def test_cancelled_before_execute_records_not_called_without_call() -> None:
    """检查点 8 命中取消时当步不执行，只记 not_called+cancelled 消费事实。"""
    log: list[tuple[object, ...]] = []
    evidence = _MemoryEvidence(log)
    token = CancelToken()
    executor = _FakeExecutor()
    runner, mpc, _ = _build_runner(
        evidence=evidence,
        safety=_FakeSafety(on_filter=token.cancel),
        executor=executor,
    )
    metrics = runner.run(max_steps=10, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert metrics["cancelled"] is True
    assert metrics["total_steps"] == 0
    assert executor.executed == 0
    assert mpc.stop_calls == 1
    assert evidence.records == {}
    assert log == [("consumed", 0, "not_called", "cancelled")]


def test_execute_keyboard_interrupt_records_raised_then_reraises() -> None:
    """execute 抛 ``KeyboardInterrupt`` 同样记 raised，并以原对象重抛。"""
    evidence = _MemoryEvidence()
    interrupt = KeyboardInterrupt()
    executor = _FakeExecutor(fail_on_call=2, fail_exc=interrupt)
    on_done_calls: list[int] = []
    runner, mpc, _ = _build_runner(
        evidence=evidence,
        executor=executor,
        on_done_hooks=[lambda ctx: on_done_calls.append(ctx.step_count)],
    )
    with pytest.raises(KeyboardInterrupt) as excinfo:
        runner.run(max_steps=10, simulation_dt=0.005)

    assert excinfo.value is interrupt
    assert evidence.statuses == {0: "completed", 1: "failed"}
    assert on_done_calls == []
    assert mpc.stop_calls == 1


def test_real_objective_evidence_recorder_accepts_runner_calls() -> None:
    """真实 ``ObjectiveEvidenceRecorder`` 满足协议并记录两次 completed。"""
    from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder

    recorder = ObjectiveEvidenceRecorder()
    mpc = _FakeMPC(done_after=2)
    runner, _, executor = _build_runner(evidence=recorder, mpc=mpc)
    metrics = runner.run(max_steps=10, simulation_dt=0.005)

    assert metrics["total_steps"] == 2
    assert executor.executed == 2
    snapshot = recorder.snapshot()
    calls = snapshot["execution_calls"]
    assert [call["call_id"] for call in calls] == [0, 1]
    assert [call["status"] for call in calls] == ["completed", "completed"]
    assert snapshot["consumed"][0]["call_status"] == "called"
    assert snapshot["consumed"][0]["control_source"] == "accepted_plan"


# ──────────────────────────────────────────────────────────────────────
# E5：step 已返回后控制消费事实在各退出边界保留（R1-E5）
# ──────────────────────────────────────────────────────────────────────
def test_cancel_at_checkpoint_6_records_consumption_without_call() -> None:
    """检查点 6 取消：step 已产生控制 → 恰一条 not_called 消费事实，无执行调用。"""
    token = CancelToken()
    evidence = _MemoryEvidence()
    mpc = _CancellingMPC(token)
    executor = _FakeExecutor()
    runner, _, _ = _build_runner(evidence=evidence, mpc=mpc, executor=executor)

    metrics = runner.run(max_steps=10, cancellation=token)

    assert mpc.step_calls == 1
    assert executor.executed == 0
    assert mpc.stop_calls == 1
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["cancelled"] is True
    assert metrics["total_steps"] == 0
    # 不制造执行调用，只保留消费事实。
    assert evidence.records == {}
    assert evidence.statuses == {}
    assert len(evidence.consumed_records) == 1
    consumed = evidence.consumed_records[0]
    assert consumed["episode_step"] == 0
    assert consumed["phase"] == "near"
    assert consumed["control_source"] == "accepted_plan"
    assert consumed["plan_id"] == 101
    assert consumed["accepted_buffer_index"] == 0
    assert consumed["call_status"] == "not_called"
    assert consumed["reason"] == "cancelled"
    # 执行器输入尚未形成：不得用规划指令冒充 executor_input_u。
    assert consumed["executor_input_u"] is None
    np.testing.assert_allclose(consumed["controller_u"], np.full(_NU, 0.2))


def test_cancel_at_checkpoint_7_records_consumption_without_call() -> None:
    """检查点 7（post_plan hook 后）取消：同样保留 not_called 消费事实。"""
    token = CancelToken()
    evidence = _MemoryEvidence()
    executor = _FakeExecutor()
    runner, mpc, _ = _build_runner(
        evidence=evidence,
        executor=executor,
        post_plan_hooks=[lambda ctx: token.cancel()],
    )

    metrics = runner.run(max_steps=10, cancellation=token)

    assert executor.executed == 0
    assert mpc.stop_calls == 1
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 0
    assert evidence.records == {}
    assert len(evidence.consumed_records) == 1
    consumed = evidence.consumed_records[0]
    assert consumed["episode_step"] == 0
    assert consumed["call_status"] == "not_called"
    assert consumed["reason"] == "cancelled"
    assert consumed["executor_input_u"] is None
    assert consumed["plan_id"] == 101


def test_planning_failure_after_step_records_consumption() -> None:
    """step 返回后才可见的规划失败：保留 not_called+planner_error 消费事实。"""
    evidence = _MemoryEvidence()
    executor = _FakeExecutor()
    runner, mpc, _ = _build_runner(
        evidence=evidence,
        mpc=_PlanningFailureMPC(),
        executor=executor,
    )

    metrics = runner.run(max_steps=10)

    assert metrics["stop_reason"] == "planner_error"
    assert metrics["planning_failed"] is True
    assert executor.executed == 0
    assert mpc.stop_calls == 1
    assert evidence.records == {}
    assert len(evidence.consumed_records) == 1
    consumed = evidence.consumed_records[0]
    assert consumed["call_status"] == "not_called"
    assert consumed["reason"] == "planner_error"
    assert consumed["executor_input_u"] is None


def test_post_plan_hook_error_records_consumption_then_reraises() -> None:
    """post_plan hook 抛错：保留消费事实后原样重抛原异常对象。"""
    original = ValueError("post plan boom")
    evidence = _MemoryEvidence()
    executor = _FakeExecutor()

    def _raising_hook(ctx: Any) -> None:
        raise original

    runner, mpc, _ = _build_runner(
        evidence=evidence,
        executor=executor,
        post_plan_hooks=[_raising_hook],
    )
    with pytest.raises(ValueError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert mpc.stop_calls == 1
    assert executor.executed == 0
    assert evidence.records == {}
    assert len(evidence.consumed_records) == 1
    consumed = evidence.consumed_records[0]
    assert consumed["call_status"] == "not_called"
    assert consumed["reason"] == "post_plan_error"
    assert consumed["executor_input_u"] is None


def test_safety_filter_error_records_consumption_then_reraises() -> None:
    """safety.filter 抛错：保留消费事实后原样重抛原异常对象。"""
    original = RuntimeError("safety filter boom")
    evidence = _MemoryEvidence()
    executor = _FakeExecutor()

    def _raising_filter() -> None:
        raise original

    runner, mpc, _ = _build_runner(
        evidence=evidence,
        safety=_FakeSafety(on_filter=_raising_filter),
        executor=executor,
    )
    with pytest.raises(RuntimeError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert mpc.stop_calls == 1
    assert executor.executed == 0
    assert evidence.records == {}
    assert len(evidence.consumed_records) == 1
    consumed = evidence.consumed_records[0]
    assert consumed["call_status"] == "not_called"
    assert consumed["reason"] == "safety_error"
    assert consumed["executor_input_u"] is None


def test_on_unsafe_hook_error_records_consumption_then_reraises() -> None:
    """on_unsafe hook 抛错：保留 not_called+unsafe 消费事实并原样重抛。"""
    boom = ValueError("on_unsafe boom")

    def _hook(ctx: Any) -> None:
        raise boom

    evidence = _MemoryEvidence()
    runner, mpc, executor = _build_runner(
        evidence=evidence,
        safety=_FakeSafety(is_safe=False),
        on_unsafe_hooks=[_hook],
    )
    with pytest.raises(ValueError) as excinfo:
        runner.run(max_steps=10)
    assert excinfo.value is boom
    assert mpc.stop_calls == 1
    assert executor.executed == 0
    assert evidence.records == {}
    consumed = evidence.consumed_records
    assert len(consumed) == 1
    record = consumed[0]
    assert record["episode_step"] == 0
    assert record["call_status"] == "not_called"
    assert record["reason"] == "unsafe"
    # 安全滤波已返回：执行输入已形成，只是不发起 execute。
    assert record["executor_input_u"] is not None
    assert np.allclose(record["executor_input_u"], np.full(12, 0.1))


def test_each_step_records_exactly_one_consumption_with_known_input() -> None:
    """正常步序：每个 step 恰一条 called 消费事实；执行输入为滤波后实际下发值。"""
    evidence = _MemoryEvidence()
    mpc = _FakeMPC(done_after=3)
    executor = _FakeExecutor()
    runner, _, _ = _build_runner(evidence=evidence, mpc=mpc, executor=executor)

    metrics = runner.run(max_steps=10, simulation_dt=0.005)

    assert metrics["total_steps"] == 3
    assert metrics["stop_reason"] == "mpc_done"
    assert executor.executed == 3
    assert [record["episode_step"] for record in evidence.consumed_records] == [0, 1, 2]
    assert [record["call_status"] for record in evidence.consumed_records] == [
        "called",
        "called",
        "called",
    ]
    for index, record in enumerate(evidence.consumed_records, start=1):
        np.testing.assert_allclose(record["controller_u"], np.full(_NU, 0.2 * index))
        np.testing.assert_allclose(
            record["executor_input_u"], np.full(_NU, 0.1 * index)
        )


def test_early_exit_before_step_produced_control_records_nothing() -> None:
    """step 之前的退出边界（预取消/检查点 5）不制造消费事实。"""
    evidence = _MemoryEvidence()
    token = CancelToken()
    token.cancel()
    runner, mpc, executor = _build_runner(evidence=evidence)

    metrics = runner.run(max_steps=10, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert mpc.start_calls == 0
    assert executor.executed == 0
    assert evidence.consumed_records == []
    assert evidence.records == {}

    evidence2 = _MemoryEvidence()
    token2 = CancelToken()
    runner2 = EpisodeRunner(
        _FakeMPC(done_after=None),
        _FakePerception(),
        _FakeSafety(),
        _FakeExecutor(),
        pre_plan_hooks=[lambda ctx: token2.cancel()],
        objective_evidence=evidence2,
    )
    metrics2 = runner2.run(max_steps=10, cancellation=token2)

    assert metrics2["stop_reason"] == "cancelled"
    assert evidence2.consumed_records == []
    assert evidence2.records == {}


def test_mpc_step_error_records_no_consumption() -> None:
    """mpc.step 自身抛错（未形成控制）：不记录消费事实。"""
    evidence = _MemoryEvidence()
    original = RuntimeError("step boom")

    class _RaisingStepMPC(_FakeMPC):
        def step(self, *args: Any, **kwargs: Any) -> MPCStepResult:
            raise original

    runner, mpc, executor = _build_runner(evidence=evidence, mpc=_RaisingStepMPC())
    with pytest.raises(RuntimeError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert mpc.stop_calls == 1
    assert executor.executed == 0
    assert evidence.consumed_records == []


# ──────────────────────────────────────────────────────────────────────
# E6：有原异常时的证据清理不得覆盖原异常（R1-E6）
# ──────────────────────────────────────────────────────────────────────
def test_original_runtime_error_survives_secondary_keyboard_interrupt() -> None:
    """原 RuntimeError + fail_execute 抛 KeyboardInterrupt：外层仍收到原对象。"""
    original = RuntimeError("original execute")
    secondary = KeyboardInterrupt("secondary recorder")
    evidence = _SecondaryEvidence("fail_execute", secondary)
    executor = _FakeExecutor(fail_on_call=1, fail_exc=original)
    on_done_calls: list[int] = []
    runner, mpc, _ = _build_runner(
        evidence=evidence,
        executor=executor,
        on_done_hooks=[lambda ctx: on_done_calls.append(ctx.step_count)],
    )

    with pytest.raises(RuntimeError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert excinfo.value.__traceback__ is not None
    assert mpc.stop_calls == 1
    assert on_done_calls == []
    assert "fail_execute" in evidence.calls
    # 次级异常被吞掉：调用保持 started（未被伪造成 failed 也不得覆盖原异常）。
    assert evidence.inner.statuses == {0: "started"}
    assert evidence.inner.consumed_records[0]["call_status"] == "called"


def test_original_runtime_error_survives_secondary_runtime_error() -> None:
    """原 RuntimeError + fail_execute 抛次级 RuntimeError：外层仍收到原对象。"""
    original = RuntimeError("original execute")
    secondary = RuntimeError("secondary recorder")
    evidence = _SecondaryEvidence("fail_execute", secondary)
    executor = _FakeExecutor(fail_on_call=1, fail_exc=original)
    runner, mpc, _ = _build_runner(evidence=evidence, executor=executor)

    with pytest.raises(RuntimeError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert mpc.stop_calls == 1
    assert "fail_execute" in evidence.calls
    assert evidence.inner.statuses == {0: "started"}


def test_original_keyboard_interrupt_survives_secondary_evidence_error() -> None:
    """原 KeyboardInterrupt + fail_execute 抛次级异常：外层仍是原中断对象。"""
    original = KeyboardInterrupt("user ctrl-c")
    secondary = RuntimeError("secondary recorder")
    evidence = _SecondaryEvidence("fail_execute", secondary)
    executor = _FakeExecutor(fail_on_call=1, fail_exc=original)
    runner, mpc, _ = _build_runner(evidence=evidence, executor=executor)

    with pytest.raises(KeyboardInterrupt) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert mpc.stop_calls == 1
    assert "fail_execute" in evidence.calls


def test_original_error_survives_secondary_mpc_stop_error() -> None:
    """有原异常时 mpc.stop 再抛错：只记日志、stop 恰一次、原异常不被覆盖。"""
    original = RuntimeError("original execute")
    primary_stop = RuntimeError("secondary stop")
    evidence = _MemoryEvidence()
    executor = _FakeExecutor(fail_on_call=1, fail_exc=original)
    mpc = _StopRaisingMPC(primary_stop)
    on_done_calls: list[int] = []
    runner, _, _ = _build_runner(
        evidence=evidence,
        mpc=mpc,
        executor=executor,
        on_done_hooks=[lambda ctx: on_done_calls.append(ctx.step_count)],
    )

    with pytest.raises(RuntimeError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert mpc.stop_calls == 1
    assert on_done_calls == []
    # 证据层在 stop 之前已尝试 fail_execute（原异常路径）。
    assert evidence.statuses == {0: "failed"}


def test_consumption_cleanup_secondary_error_preserves_original_hook_error() -> None:
    """原 hook 异常 + 消费登记清理抛 KeyboardInterrupt：仍保留原异常对象。"""
    original = ValueError("post plan boom")
    secondary = KeyboardInterrupt("secondary recorder")
    evidence = _SecondaryEvidence("record_consumed", secondary)

    def _raising_hook(ctx: Any) -> None:
        raise original

    runner, mpc, _ = _build_runner(
        evidence=evidence,
        post_plan_hooks=[_raising_hook],
    )
    with pytest.raises(ValueError) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is original
    assert mpc.stop_calls == 1
    # 清理期间确实尝试登记消费事实，但次级异常被吞掉、不覆盖原异常。
    assert evidence.calls.count("record_consumed") == 1


def test_normal_path_evidence_keyboard_interrupt_still_propagates() -> None:
    """无原异常的正常路径：证据层 BaseException 仍按既有语义向上传播。"""
    secondary = KeyboardInterrupt("evidence complete interrupt")
    evidence = _SecondaryEvidence("complete_execute", secondary)
    executor = _FakeExecutor()
    runner, mpc, _ = _build_runner(evidence=evidence, executor=executor)

    with pytest.raises(KeyboardInterrupt) as excinfo:
        runner.run(max_steps=10)

    assert excinfo.value is secondary
    assert mpc.stop_calls == 1
    assert evidence.inner.statuses == {0: "started"}


def test_timeout_after_step_records_consumption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """检查点 6 超时：保留消费事实（reason=timeout），不发起执行调用。"""
    import src.ilqt.episode_runner as runner_module

    evidence = _MemoryEvidence()
    runner, mpc, executor = _build_runner(evidence=evidence)

    def _deadline_reached(deadline: float | None, *, clock: Any) -> bool:
        # 只有 step 已返回后才判定到期：即只有 step 内消耗的时间触发超时。
        return mpc._steps >= 1

    monkeypatch.setattr(runner_module, "deadline_reached", _deadline_reached)

    metrics = runner.run(max_steps=10, deadline_monotonic=123.0)

    assert mpc._steps == 1
    assert executor.executed == 0
    assert mpc.stop_calls == 1
    assert metrics["timed_out"] is True
    assert metrics["stop_reason"] == "timeout"
    assert len(evidence.consumed_records) == 1
    record = evidence.consumed_records[0]
    assert record["call_status"] == "not_called"
    assert record["reason"] == "timeout"
    assert record["executor_input_u"] is None
    assert evidence.records == {}
