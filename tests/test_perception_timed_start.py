"""S4：感知模式 timed/普通入口接线测试（fake 级，不加载 MuJoCo）。

覆盖 plan.md §2.4 要求的四条证据：
- 有限 W 在速度就绪前照常发球，等待经原安全路径继续物理；
- 晚到完整估计只改变首准备开始时刻，不改变绝对截止；
- W=None 且仅发球后可得速度 → 明确 no_usable_initial_plan，不自等；
- 一次回合只 reset 一次、首准备只发生一次（timed 与普通入口）。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.plan_timing import TimingExperimentSpec
from src.ilqt.run_control import CancelToken
from src.perception.types import BallEstimate
from tests.test_episode_runner import FakeExecutor, FakeMPC, FakeSafety
from tests.test_timed_episode import (
    _TimedFakeExecutor,
    _TimedFakeMpc,
    _TimedFakeSafety,
    _TimedResponse,
)

_NU = 6
_DT = 0.1
_W_POSITION = np.array([0.0, 1.0, 0.0])
_V_READY = np.array([0.0, -3.0, 0.0])


class _ScriptedPerception:
    """脚本感知替身：首帧位置-only，完整估计从指定物理步起可用。"""

    def __init__(self, *, available_from_step: int | None) -> None:
        self.available_from_step = available_from_step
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
        if (
            self.available_from_step is None
            or int(step) < self.available_from_step
        ):
            return None
        return BallEstimate(
            sample_id=(3, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=_W_POSITION.copy(),
            velocity=_V_READY.copy(),
            source="filtered",
        )


def _make_timed_runner(perception: _ScriptedPerception):
    executor = _TimedFakeExecutor()
    safety = _TimedFakeSafety()
    runner = EpisodeRunner(
        mpc=None,
        perception=perception,
        safety=safety,
        executor=executor,
    )
    return runner, executor, safety


def _make_factory(
    calls: list[dict[str, object]], mpc: object, delay_s: float | None
):
    """一次性首响应工厂：记录触发事实并返回延迟可见的假首响应。"""

    def factory(estimate, arm_state, physical_step, runtime_s):
        calls.append(
            {
                "sample_id": estimate.sample_id,
                "physical_step": int(physical_step),
                "runtime_s": float(runtime_s),
                "velocity": np.asarray(estimate.velocity).copy(),
                "arm_state": np.asarray(arm_state).copy(),
            }
        )
        return _TimedResponse(
            release_runtime_s=float(runtime_s) + float(delay_s or 0.0),
            mpc=mpc,
        )

    return factory


def test_finite_wait_serves_before_velocity_is_ready():
    """有限 W：首帧位置-only 不早退，W 到期照常发球，晚就绪再启动首准备。"""
    timing = TimingExperimentSpec(
        prepare_wait_s=0.5,
        first_response_delay_s=0.1,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    perception = _ScriptedPerception(available_from_step=3)
    runner, executor, _safety = _make_timed_runner(perception)
    mpc = _TimedFakeMpc()
    calls: list[dict[str, object]] = []
    metrics = runner.run_timed(
        first_response_factory=_make_factory(calls, mpc, 0.1),
        timing=timing,
        serve_runtime_s=0.5,
        observation_steps=10,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    # 未因位置-only 首帧报 no_ball，且发球发生在 W 而非准备完成时刻。
    assert metrics["served"] is True
    assert metrics.get("stop_reason") != "no_ball"
    assert metrics["serve_runtime_s"] == pytest.approx(0.5)
    # 首准备恰好一次，且发生在 n=3（虚拟时刻 W+3·dt），不是 step 0。
    assert len(calls) == 1
    assert calls[0]["physical_step"] == 3
    assert calls[0]["runtime_s"] == pytest.approx(0.5 + 3 * _DT)
    np.testing.assert_array_equal(calls[0]["velocity"], _V_READY)
    # W 到期后、首响应释放前，等待经原 startup_hold 安全路径继续物理。
    sources = [call["source"] for call in executor.calls]
    assert "startup_hold" in sources
    assert "planned" in sources
    # 释放发生在 W 之后（D0 从 n=3 起算），激活使用发球后绝对物理步。
    assert metrics["release_physical_step"] == 4
    assert mpc.activations[-1]["physical_step"] == 4
    assert mpc.activations[-1]["main_cutoff_step"] == 40
    assert metrics["total_steps"] == 10
    facts = metrics["timing_initial_estimate"]
    assert facts["perception_mode"] is True
    assert facts["first_estimate_available"] is True
    assert facts["first_estimate_physical_step"] == 3
    assert facts["sample_id"] == (3, 3)
    assert facts["source"] == "filtered"
    assert perception.resets == 1


def test_late_initial_estimate_keeps_absolute_deadlines():
    """晚到估计不改变发球/主段/观察截止，只把首准备起点抬到 L+n·dt。"""
    perception = _ScriptedPerception(available_from_step=39)
    runner, _executor, _safety = _make_timed_runner(perception)
    mpc = _TimedFakeMpc()
    calls: list[dict[str, object]] = []
    timing = TimingExperimentSpec(
        prepare_wait_s=0.2,
        first_response_delay_s=0.1,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    metrics = runner.run_timed(
        first_response_factory=_make_factory(calls, mpc, 0.1),
        timing=timing,
        serve_runtime_s=0.2,
        observation_steps=45,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    # n=39 < H：允许启动首准备，起点为发球后 L+39·dt。
    assert len(calls) == 1
    assert calls[0]["physical_step"] == 39
    assert calls[0]["runtime_s"] == pytest.approx(0.2 + 39 * _DT)
    # 绝对截止未因晚到而改变：主段截止/观察总步数/发球时刻保持合同值。
    assert mpc.activations[-1]["main_cutoff_step"] == 40
    assert metrics["serve_runtime_s"] == pytest.approx(0.2)
    assert metrics["total_steps"] == 45
    assert metrics["release_physical_step"] == 40
    # 与首帧就绪的同合同回合比较：截止事实相同，仅释放/首准备起点不同。
    early_perception = _ScriptedPerception(available_from_step=0)
    early_runner, _exec, _safety2 = _make_timed_runner(early_perception)
    early_mpc = _TimedFakeMpc()
    early_calls: list[dict[str, object]] = []
    early_metrics = early_runner.run_timed(
        first_response_factory=_make_factory(early_calls, early_mpc, 0.1),
        timing=timing,
        serve_runtime_s=0.2,
        observation_steps=45,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    assert early_calls[0]["physical_step"] == 0
    assert early_mpc.activations[-1]["main_cutoff_step"] == 40
    assert early_metrics["total_steps"] == metrics["total_steps"] == 45
    # n=40 = H 时不再启动新的首准备（规划截止前才有意义）。
    late_perception = _ScriptedPerception(available_from_step=40)
    late_runner, late_executor, _safety3 = _make_timed_runner(late_perception)
    late_mpc = _TimedFakeMpc()
    late_calls: list[dict[str, object]] = []
    late_metrics = late_runner.run_timed(
        first_response_factory=_make_factory(late_calls, late_mpc, 0.1),
        timing=timing,
        serve_runtime_s=0.2,
        observation_steps=45,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    assert late_calls == []
    assert late_metrics["served"] is True
    assert "planned" not in [call["source"] for call in late_executor.calls]
    assert late_metrics["stop_reason"] == "no_usable_initial_plan"


def test_unbounded_wait_position_only_does_not_self_deadlock():
    """W=None 且仅发球后可得速度：明确 no_usable_initial_plan，不伪造/自等。"""
    perception = _ScriptedPerception(available_from_step=1)
    runner, executor, _safety = _make_timed_runner(perception)
    calls: list[dict[str, object]] = []
    timing = TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.2,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    metrics = runner.run_timed(
        first_response_factory=_make_factory(calls, _TimedFakeMpc(), 0.2),
        timing=timing,
        serve_runtime_s=None,
        observation_steps=10,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    assert metrics["served"] is False
    assert metrics["stop_reason"] == "no_usable_initial_plan"
    assert calls == []
    assert executor.calls == []
    # 只做首帧一次接纳/查询，不循环空转、不伪造速度。
    assert perception.resets == 1
    assert perception.observes == [(0, 0.0)]
    facts = metrics["timing_initial_estimate"]
    assert facts["first_estimate_available"] is False
    assert facts["unavailable_reason"] == "initial_estimate_requires_serving"
    # 对照：首帧已是完整估计时，W=None 仍按 D0 发球（不误伤正常热准备）。
    ready_perception = _ScriptedPerception(available_from_step=0)
    ready_runner, ready_executor, _safety2 = _make_timed_runner(
        ready_perception
    )
    ready_calls: list[dict[str, object]] = []
    ready_metrics = ready_runner.run_timed(
        first_response_factory=_make_factory(
            ready_calls, _TimedFakeMpc(), 0.2
        ),
        timing=timing,
        serve_runtime_s=None,
        observation_steps=10,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    assert ready_metrics["served"] is True
    assert len(ready_calls) == 1
    assert ready_calls[0]["physical_step"] == 0
    assert ready_executor.calls


def test_perception_reset_and_first_preparation_happen_once():
    """同一回合 reset 一次、首准备一次；后续逐帧查询不重复准备。"""
    perception = _ScriptedPerception(available_from_step=1)
    runner, _executor, _safety = _make_timed_runner(perception)
    calls: list[dict[str, object]] = []
    timing = TimingExperimentSpec(
        prepare_wait_s=0.1,
        first_response_delay_s=0.1,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    runner.run_timed(
        first_response_factory=_make_factory(calls, _TimedFakeMpc(), 0.1),
        timing=timing,
        serve_runtime_s=0.1,
        observation_steps=8,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
    )
    assert perception.resets == 1
    assert len(calls) == 1
    # 每步边界仍会查询估计（供后续规划），但首准备只发生一次。
    assert len(perception.queries) > 1
    assert len(perception.observes) > 1

    # 普通 run()：准备阶段已交付同一快照时，runner 不再 reset/首采样；
    # 未交付快照时保持原一次 reset + 首采样路径。
    class _RecordingStartMpc(FakeMPC):
        def __init__(self) -> None:
            super().__init__()
            self.start_args: list[tuple[np.ndarray, np.ndarray]] = []

        def start(
            self, ball_pos, ball_vel, arm_state, *, ball_estimate=None
        ) -> None:
            del ball_estimate
            self.start_args.append(
                (np.asarray(ball_pos).copy(), np.asarray(ball_vel).copy())
            )

        def step(self, ball_pos, ball_vel, arm_state, **kwargs):
            # 感知模式下 runner 会携带同一估计快照；替身忽略溯源参数。
            del kwargs
            return super().step(ball_pos, ball_vel, arm_state)

    shared_perception = _ScriptedPerception(available_from_step=0)
    estimate = shared_perception.get_ball_estimate(0, state_at=0.0)
    assert estimate is not None
    mpc = _RecordingStartMpc()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=shared_perception,
        safety=FakeSafety(),
        executor=FakeExecutor(),
    )
    # S1：普通 run 的物理步长改为显式声明（旧 FakeMPC.config.dt=0.005 反查已删除）。
    runner.run(max_steps=2, initial_ball_estimate=estimate, simulation_dt=0.005)
    assert shared_perception.resets == 0
    # 交付快照后不再有"准备阶段 reset + 首帧采样"的重复；逐物理步的
    # 观测边界仍照常采样供后续规划（每步一次，step 0 不再重复初始化）。
    assert shared_perception.observes.count((0, 0.0)) == 1
    np.testing.assert_array_equal(mpc.start_args[0][0], _W_POSITION)
    np.testing.assert_array_equal(mpc.start_args[0][1], _V_READY)

    fresh_perception = _ScriptedPerception(available_from_step=0)
    runner2 = EpisodeRunner(
        mpc=_RecordingStartMpc(),
        perception=fresh_perception,
        safety=FakeSafety(),
        executor=FakeExecutor(),
    )
    # S1：显式声明普通 run 的物理步长（不反查 fake MPC 私有字段）。
    runner2.run(max_steps=2, simulation_dt=0.005)
    assert fresh_perception.resets == 1
    # 真值/未交付快照路径保持原语义：reset 一次 + 首帧读一次 +
    # step 0 的主循环读一次（两次同刻采样由门控按样本身份去重）。
    assert fresh_perception.observes.count((0, 0.0)) == 2


# ===== R1-fix（R1-01/R1-04）：timed 感知物理时域与首工厂停止边界 =====


import time  # （R1-fix 测试用：等待墙钟在测试内推进）

from src.ilqt.components.sim_perception import SimPerception
from src.perception.ball_obs_gate import BallObservationGate


class _TruthBallEnv:
    """最小物理环境替身：球真值 + 显式物理 dt（不加载 MuJoCo）。"""

    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        self.position = np.array([0.0, 1.0, 1.0])
        self.velocity = np.array([0.0, -3.0, 0.0])

    def get_ball_pos(self) -> np.ndarray:
        return self.position.copy()

    def get_ball_vel(self) -> np.ndarray:
        return self.velocity.copy()

    def get_ball_truth_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.position.copy(), self.velocity.copy()


class _FirstQueryPositionOnlyPerception:
    """包装真实 SimPerception+门控：首查位置-only，其后透传真实估计。"""

    def __init__(self, env: _TruthBallEnv, gate: BallObservationGate) -> None:
        self._inner = SimPerception(env, gate)
        self.resets = 0
        self.observes: list[tuple[int, float]] = []
        self.queries: list[tuple[int, float]] = []
        self._first_query = True

    def reset(self) -> None:
        self.resets += 1
        self._inner.reset()

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        self.observes.append((int(step), float(now)))
        self._inner.observe(step, now=float(now))

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        self.queries.append((int(step), float(state_at)))
        if self._first_query:
            self._first_query = False
            return None
        return self._inner.get_ball_estimate(step, state_at=float(state_at))


def _assert_physical_time(value: float, dt: float) -> None:
    """校验时刻落在 episode 物理时域 ``n·dt`` 上。"""
    assert value == pytest.approx(round(value / dt) * dt, abs=1e-9), value


def test_timed_perception_uses_physical_time_not_virtual_runtime() -> None:
    """R1-01：W 只属虚拟可见性，感知观测/查询用发球后物理时域。"""
    dt = 0.03
    env = _TruthBallEnv(dt)
    gate = BallObservationGate(obs_freq=1.0 / dt, physics_dt=dt)
    perception = _FirstQueryPositionOnlyPerception(env, gate)
    runner, _executor, _safety = _make_timed_runner(perception)
    mpc = _TimedFakeMpc()
    calls: list[dict[str, object]] = []

    def factory(estimate, arm_state, physical_step, runtime_s):
        calls.append(
            {
                "state_at": float(estimate.state_at),
                "observed_at": float(estimate.observed_at),
                "runtime_s": float(runtime_s),
                "physical_step": int(physical_step),
                "position": np.asarray(estimate.position).copy(),
            }
        )
        return _TimedResponse(release_runtime_s=float(runtime_s), mpc=mpc)

    timing = TimingExperimentSpec(
        prepare_wait_s=0.5,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    metrics = runner.run_timed(
        first_response_factory=factory,
        timing=timing,
        serve_runtime_s=0.5,
        observation_steps=2,
        main_cutoff_step=40,
        dt=dt,
        plan_deadline_step=40,
    )
    assert metrics["served"] is True
    assert len(calls) == 1
    # 首准备触发于 n=0（发球边界），虚拟 runtime 仍记 W（可见性语义不变）。
    assert calls[0]["runtime_s"] == pytest.approx(0.5)
    assert calls[0]["physical_step"] == 0
    # 估计时刻必须是物理时域，而不是虚拟 runtime（W=0.5 不在 n·dt 网格上）。
    assert calls[0]["state_at"] == pytest.approx(0.0)
    assert calls[0]["observed_at"] == pytest.approx(0.0)
    np.testing.assert_allclose(
        calls[0]["position"], np.array([0.0, 1.0, 1.0]), atol=1e-9
    )
    for _step, now in perception.observes:
        _assert_physical_time(now, dt)
    for _step, state_at in perception.queries:
        _assert_physical_time(state_at, dt)


def test_factory_cancellation_does_not_release_or_apply() -> None:
    """R1-04：工厂内取消后，安全边界不得新增 release/apply。"""
    timing = TimingExperimentSpec(
        prepare_wait_s=0.5,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    perception = _ScriptedPerception(available_from_step=0)
    runner, executor, _safety = _make_timed_runner(perception)
    mpc = _TimedFakeMpc()
    token = CancelToken()
    called: list[int] = []

    def factory(estimate, arm_state, physical_step, runtime_s):
        called.append(int(physical_step))
        token.cancel()
        return _TimedResponse(release_runtime_s=float(runtime_s), mpc=mpc)

    metrics = runner.run_timed(
        first_response_factory=factory,
        timing=timing,
        serve_runtime_s=0.5,
        observation_steps=4,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
        cancellation=token,
    )
    assert called == [0]
    assert metrics.get("stop_reason") == "cancelled"
    assert metrics.get("release_physical_step") is None
    assert executor.calls == []
    assert mpc.accepted_steps == []
    assert mpc.activations == []


def test_runner_forwards_same_estimate_to_controller() -> None:
    """R1-03：普通入口把同一 BallEstimate 沿 runner→MPC 接点下传。"""

    perception = _ScriptedPerception(available_from_step=0)
    estimate = perception.get_ball_estimate(0, state_at=0.0)
    assert estimate is not None
    # FakeMPC 自 R2-03a 起记录 runner 实际交付的快照（start/step 同名列表）。
    mpc = FakeMPC()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=perception,
        safety=FakeSafety(),
        executor=FakeExecutor(),
    )
    # S1：普通 run 的物理步长改为显式声明（旧 FakeMPC.config.dt=0.005 反查已删除）。
    runner.run(max_steps=2, initial_ball_estimate=estimate, simulation_dt=0.005)

    assert len(mpc.start_estimates) == 1
    assert mpc.start_estimates[0] is estimate
    assert len(mpc.step_estimates) == 2
    for index, step_estimate in enumerate(mpc.step_estimates):
        assert step_estimate is not None
        assert step_estimate.sample_id == (3, index)
        assert step_estimate.source == "filtered"


def test_factory_deadline_after_completion_does_not_release() -> None:
    """R1-04：工厂返回时已过墙钟截止，不得再 release/apply。"""
    timing = TimingExperimentSpec(
        prepare_wait_s=0.5,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    perception = _ScriptedPerception(available_from_step=0)
    runner, executor, _safety = _make_timed_runner(perception)
    mpc = _TimedFakeMpc()
    deadline = time.monotonic() + 0.01
    called: list[int] = []

    def factory(estimate, arm_state, physical_step, runtime_s):
        called.append(int(physical_step))
        while time.monotonic() < deadline:
            pass
        return _TimedResponse(release_runtime_s=float(runtime_s), mpc=mpc)

    metrics = runner.run_timed(
        first_response_factory=factory,
        timing=timing,
        serve_runtime_s=0.5,
        observation_steps=4,
        main_cutoff_step=40,
        dt=_DT,
        plan_deadline_step=40,
        deadline_monotonic=deadline,
    )
    assert called == [0]
    assert metrics.get("stop_reason") == "timeout"
    assert metrics.get("release_physical_step") is None
    assert executor.calls == []
    assert mpc.accepted_steps == []
    assert mpc.activations == []


def test_first_estimate_ready_runtime_and_cancel_fact() -> None:
    """R2-01：首次就绪时刻取实际调用边界，取消也保留就绪事实。"""
    for ready_step, cancel, expected_ready in ((0, False, 0.0), (1, True, 0.6)):
        perception = _ScriptedPerception(available_from_step=ready_step)
        runner, _executor, _safety = _make_timed_runner(perception)
        calls: list[dict[str, object]] = []
        token = CancelToken()
        factory = _make_factory(calls, _TimedFakeMpc(), 0.1)

        def cancelling_factory(
            estimate,
            arm_state,
            physical_step,
            runtime_s,
            *,
            _token=token,
            _factory=factory,
        ):
            _token.cancel()
            return _factory(estimate, arm_state, physical_step, runtime_s)

        metrics = runner.run_timed(
            response=None,
            timing=TimingExperimentSpec(
                prepare_wait_s=0.5,
                first_response_delay_s=0.1,
                replan_delay_cycle_s=(0.1,),
                exhaustion_policy="stop",
            ),
            serve_runtime_s=0.5,
            observation_steps=10,
            main_cutoff_step=40,
            dt=_DT,
            first_response_factory=(
                cancelling_factory if cancel else factory
            ),
            cancellation=token,
        )
        facts = metrics["timing_initial_estimate"]
        assert facts["first_estimate_available"] is True
        assert facts["first_estimate_ready_runtime_s"] == pytest.approx(expected_ready)
        if cancel:
            assert metrics["stop_reason"] == "cancelled"


def test_unbounded_wait_preserves_source_reason() -> None:
    """R2-01：W=None 未就绪时沿源真实原因记录，不统一改写。"""
    for source_reason in ("sensor_stopped", "time_mapping_unknown"):
        perception = _ScriptedPerception(available_from_step=None)
        perception.unavailable_reason = source_reason
        runner, _executor, _safety = _make_timed_runner(perception)
        metrics = runner.run_timed(
            response=None,
            timing=TimingExperimentSpec(
                prepare_wait_s=None,
                first_response_delay_s=0.1,
                replan_delay_cycle_s=(0.1,),
                exhaustion_policy="stop",
            ),
            serve_runtime_s=None,
            observation_steps=10,
            main_cutoff_step=40,
            dt=_DT,
            first_response_factory=_make_factory([], _TimedFakeMpc(), 0.1),
        )
        assert metrics["stop_reason"] == "no_usable_initial_plan"
        assert (
            metrics["timing_initial_estimate"]["unavailable_reason"]
            == source_reason
        )


def test_factory_first_call_exception_cleans_candidate() -> None:
    """R2-04：首 factory 抛异常时覆盖异常边界且不空等。"""
    perception = _ScriptedPerception(available_from_step=0)
    runner, _executor, _safety = _make_timed_runner(perception)

    def failing_factory(estimate, arm_state, physical_step, runtime_s):
        raise RuntimeError("factory boom")

    with pytest.raises(RuntimeError, match="factory boom"):
        runner.run_timed(
            response=None,
            timing=TimingExperimentSpec(
                prepare_wait_s=0.5,
                first_response_delay_s=0.1,
                replan_delay_cycle_s=(0.1,),
                exhaustion_policy="stop",
            ),
            serve_runtime_s=0.5,
            observation_steps=10,
            main_cutoff_step=40,
            dt=_DT,
            first_response_factory=failing_factory,
        )


def test_factory_cancellation_cleans_candidate_once() -> None:
    """R2-04：工厂内取消后候选控制器被清理恰一次且不 release/apply。"""
    perception = _ScriptedPerception(available_from_step=0)
    runner, executor, _safety = _make_timed_runner(perception)
    candidate = _TimedFakeMpc()
    token = CancelToken()

    def cancelling_factory(estimate, arm_state, physical_step, runtime_s):
        token.cancel()
        return _TimedResponse(release_runtime_s=runtime_s + 0.0, mpc=candidate)

    metrics = runner.run_timed(
        response=None,
        timing=TimingExperimentSpec(
            prepare_wait_s=None,
            first_response_delay_s=0.0,
            replan_delay_cycle_s=(0.1,),
            exhaustion_policy="stop",
        ),
        serve_runtime_s=None,
        observation_steps=10,
        main_cutoff_step=40,
        dt=_DT,
        first_response_factory=cancelling_factory,
        cancellation=token,
    )
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["release_physical_step"] is None
    assert getattr(executor, "calls", []) == []
    assert candidate.accepted_steps == []
    assert candidate.stopped is True
    # S2：工厂返回的响应被同一清理区间收口，候选恰停止一次。
    assert candidate.stop_calls == 1
