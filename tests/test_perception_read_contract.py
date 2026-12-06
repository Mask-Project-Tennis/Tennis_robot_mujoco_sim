"""R3-01/R3-02/R3-03：球读取时序、终态清理与不可用原因合同测试。

覆盖集中审查第 3 轮要求（失败 probe 可在
``evidence/R3-fix/lead-r3-red.log`` 复核，修复前均失败）：

- 普通回合首次球输入只读一个物理边界，不为探测再采样；
- 真实调用边界可用显式墙钟读数提供"本次读取"时刻，仿真仍走物理步时域；
- W=None 的位置-only 组合把门控预热原因归为 ``initial_estimate_requires_serving``，
  已知传感器/映射原因原样透传；
- :func:`prepare_initial_response` 构造的候选在所有终态（error/D0 超时/中断）
  都被恰好停止一次，中断异常类型与消息原样保留。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.plan_timing import TimingExperimentSpec
from src.perception.types import BallEstimate
from src.sim.episode.assembly import prepare_initial_response
from tests.test_episode_runner import FakeExecutor, FakeMPC, FakeSafety
from tests.test_perception_timed_start import (
    _make_factory,
    _make_timed_runner,
    _ScriptedPerception,
)
from tests.test_timed_episode import _TimedFakeMpc

_DT = 0.1


class _CountingPerception:
    """记录读取次数的感知替身；可用时总返回同一显式时刻的估计。"""

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.resets = 0
        self.observes: list[tuple[int, float]] = []
        self.queries: list[tuple[int, float]] = []

    def reset(self) -> None:
        self.resets += 1

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        self.observes.append((int(step), float(now)))

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        self.queries.append((int(step), float(state_at)))
        if not self.available:
            return None
        return BallEstimate(
            sample_id=(1, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.array([0.0, 0.0, 1.0]),
            velocity=np.array([0.0, 1.0, 0.0]),
            source="filtered",
        )


def test_ordinary_run_reads_initial_ball_boundary_once() -> None:
    """R3-02：普通回合首个物理边界只 observe 一次（探测不得触发二次采样）。"""
    perception = _CountingPerception(available=False)
    mpc = FakeMPC()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=perception,
        safety=FakeSafety(),
        executor=FakeExecutor(),
    )
    metrics = runner.run(max_steps=0)
    assert perception.resets == 1
    assert perception.observes == [(0, 0.0)]
    assert mpc.start_estimates == []
    assert metrics["stop_reason"] == "no_ball"


def test_ordinary_run_first_boundary_does_not_require_step_dt() -> None:
    """R3-03 兼容：首边界读取只用 offset，不需要物理步长 dt。

    取消/早退用例的执行器与 MPC 替身可能没有 dt 来源；首边界不应因为
    后续步号换算需求而抛 RuntimeError 改变既有取消/异常语义。
    """
    perception = _CountingPerception(available=False)
    mpc = SimpleNamespace(
        start=lambda *args, **kwargs: None,
        step=lambda *args, **kwargs: None,
    )
    runner = EpisodeRunner(
        mpc=mpc,
        perception=perception,
        safety=FakeSafety(),
        executor=FakeExecutor(),
    )
    metrics = runner.run(max_steps=0)
    assert perception.observes == [(0, 0.0)]
    assert metrics["stop_reason"] == "no_ball"


def test_ordinary_run_uses_explicit_now_provider_time() -> None:
    """R3-03：普通回合用调用边界显式时刻读取，不用 offset+n·dt 伪匀步时间。"""
    perception = _CountingPerception()
    mpc = FakeMPC()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=perception,
        safety=FakeSafety(),
        executor=FakeExecutor(),
    )
    clock = [100.0]
    runner.run(
        max_steps=1,
        ball_state_at_offset=99.0,
        now_provider=lambda: clock[0],
    )
    assert perception.observes == [(0, 100.0), (0, 100.0)]
    assert perception.queries == [(0, 100.0), (0, 100.0)]
    assert mpc.start_estimates[0] is not None


def test_unbounded_wait_warming_reason_maps_to_serving() -> None:
    """R3-03：W=None 位置-only 的门控预热原因归为 requires_serving。"""
    perception = _ScriptedPerception(available_from_step=1)
    perception.unavailable_reason = "velocity_warming_up"
    runner, _executor, _safety = _make_timed_runner(perception)
    timing = TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.2,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    metrics = runner.run_timed(
        first_response_factory=_make_factory([], _TimedFakeMpc(), 0.2),
        timing=timing,
        serve_runtime_s=None,
        observation_steps=10,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    assert metrics["served"] is False
    assert metrics["stop_reason"] == "no_usable_initial_plan"
    facts = metrics["timing_initial_estimate"]
    assert facts["unavailable_reason"] == "initial_estimate_requires_serving"


def test_unbounded_wait_sensor_reason_passes_through() -> None:
    """R3-03：已知传感器未运行原因沿适配边界原样透传。"""
    perception = _ScriptedPerception(available_from_step=1)
    perception.unavailable_reason = "sensor_not_running"
    runner, _executor, _safety = _make_timed_runner(perception)
    timing = TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.2,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    metrics = runner.run_timed(
        first_response_factory=_make_factory([], _TimedFakeMpc(), 0.2),
        timing=timing,
        serve_runtime_s=None,
        observation_steps=10,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    assert metrics["stop_reason"] == "no_usable_initial_plan"
    facts = metrics["timing_initial_estimate"]
    assert facts["unavailable_reason"] == "sensor_not_running"


class _TerminalCandidate:
    """计数 stop 的候选控制器：solve 按 mode 抛错或返回空结果。"""

    timed_generation = 0

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.begin_calls = 0
        self.solve_calls = 0
        self.stop_calls = 0

    def begin_deferred_start(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        arm: np.ndarray,
        *,
        ball_estimate: BallEstimate | None = None,
        origin_step: int = 0,
    ) -> SimpleNamespace:
        del pos, vel, arm, ball_estimate
        self.begin_calls += 1
        return SimpleNamespace(step=int(origin_step))

    def solve_deferred_start(self, request: object) -> SimpleNamespace:
        del request
        self.solve_calls += 1
        if self.mode == "error":
            raise RuntimeError("review controlled solver failure")
        if self.mode == "interrupt":
            raise KeyboardInterrupt("review controlled solver interrupt")
        return SimpleNamespace(timing=None)

    def stop(self) -> None:
        self.stop_calls += 1


def _terminal_factory(
    mode: str, candidate: _TerminalCandidate, delay_s: float
):
    """构造真实生产首响应工厂（prepare_initial_response + 计数候选）。"""
    world = SimpleNamespace(
        p0=np.zeros(3), v0=np.zeros(3), x0=np.zeros(12),
    )

    def target_preparer(_world: object) -> SimpleNamespace:
        return SimpleNamespace(
            hit_info={"k_hit": 1}, k_hit_total=1, origin_step=0,
        )

    def factory(estimate, arm_state, physical_step, runtime_s):
        return prepare_initial_response(
            world,
            target_preparer=target_preparer,
            controller_factory=lambda _w, _t: candidate,
            ball_estimate=estimate,
            arm_state=np.asarray(arm_state),
            origin_step=int(physical_step),
            delay_s=float(delay_s),
            start_runtime_s=float(runtime_s),
        )

    return factory



def test_terminal_cleanup_does_not_mask_solver_base_exception() -> None:
    """R3-01：清理自身抛异常时不得覆盖原 BaseException 类型与消息。"""
    candidate = _TerminalCandidate("interrupt")

    def _stop_then_raise() -> None:
        candidate.stop_calls += 1
        raise RuntimeError("cleanup boom")

    candidate.stop = _stop_then_raise  # type: ignore[method-assign]
    runner, _, _ = _make_timed_runner(_ScriptedPerception(available_from_step=0))
    with pytest.raises(KeyboardInterrupt) as caught:
        runner.run_timed(
            first_response_factory=_terminal_factory("interrupt", candidate, 0.0),
            timing=TimingExperimentSpec(
                prepare_wait_s=0.5,
                first_response_delay_s=0.0,
                replan_delay_cycle_s=(0.0,),
                exhaustion_policy="jt",
            ),
            serve_runtime_s=0.5,
            observation_steps=4,
            main_cutoff_step=3,
            plan_deadline_step=2,
            dt=0.1,
        )
    assert candidate.stop_calls == 1
    assert "review controlled solver interrupt" in str(caught.value)


def _terminal_timing(delay_s: float) -> TimingExperimentSpec:
    return TimingExperimentSpec(
        prepare_wait_s=0.5,
        first_response_delay_s=float(delay_s),
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )


def _make_terminal_runner(perception: _ScriptedPerception):
    return _make_timed_runner(perception)


#: 六条终态参数化：(mode, ready_step, delay_s)。
_TERMINAL_CASES = [
    ("error", 0, 0.0),
    ("ok_over_deadline", 0, 10.0),
    ("interrupt", 0, 0.0),
    ("error", 1, 0.0),
    ("ok_over_deadline", 1, 10.0),
    ("interrupt", 1, 0.0),
]


@pytest.mark.parametrize(("mode", "ready_step", "delay_s"), _TERMINAL_CASES)
def test_initial_candidate_closed_exactly_once_per_terminal(
    mode: str, ready_step: int, delay_s: float,
) -> None:
    """R3-01：真实生产工厂的候选在 error/超 D0/中断终态恰好停止一次。"""
    solve_mode = "error" if mode == "error" else (
        "interrupt" if mode == "interrupt" else "ok"
    )
    perception = _ScriptedPerception(available_from_step=ready_step)
    runner, _executor, _safety = _make_terminal_runner(perception)
    candidate = _TerminalCandidate(solve_mode)
    factory = _terminal_factory(solve_mode, candidate, delay_s)
    # 首帧即就绪时工厂在 serve 前构造；晚就绪时在首个规划截止前的物理步构造。
    try:
        metrics = runner.run_timed(
            first_response_factory=factory,
            timing=_terminal_timing(delay_s),
            serve_runtime_s=0.5,
            observation_steps=4,
            main_cutoff_step=3,
            dt=_DT,
            plan_deadline_step=2,
        )
    except KeyboardInterrupt as exc:
        # 中断不是可恢复终态：类型与消息原样，候选已在构造边界停止一次。
        assert str(exc) == "review controlled solver interrupt"
        assert candidate.begin_calls >= 1
        assert candidate.stop_calls == 1
        return
    assert candidate.begin_calls >= 1
    assert candidate.stop_calls == 1
    assert metrics["stop_reason"] in (
        "planner_error", "no_usable_initial_plan",
    )
