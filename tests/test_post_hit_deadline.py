"""R1-08 第二阶段回归：post_hit / recovery / 评价编排的绝对 deadline。

runner 主控制段的 deadline 检查由 r1-runner 组负责；本文件只覆盖本组作用域：

1. ``_run_post_hit_hold`` 每个物理步前检查绝对 deadline，到期提前返回真实
   步数并回写 ``run_metrics["timed_out"]``（不补步、不重置预算）；
2. ``run_recovery_hold`` 恢复循环同样以绝对 deadline 截断，返回
   ``RecoveryOutcome(failed=True, failure_reason=RECOVERY_TIMED_OUT_REASON)``，
   ``steps`` 为真实完成步数；
3. ``run_v12_episode_impl`` 评价分支：恢复段超时后把 ``timed_out`` 提升到
   run_metrics，跳过恢复后证据采集/评分，但仍固化已发生的 safety_evidence；
4. R1-06：``emergency_stop_count`` 在恢复/击打后阶段结束后从同一
   ``assembly.safety`` 对象读取终值（未知 None 不补 0），并进入安全证据与
   build_result 入参。
5. R2-04：阶段内每个可协作边界（循环头、``_hold_control`` 后、
   ``safety.filter`` 后、``execute``/``step_full`` 后）都要补查绝对 deadline；
   到期后不得再执行普通步，且 ``timed_out`` 事实必须在**返回边界**锁存——
   不能等下一轮循环头（末步返回时循环可能已结束）。

全部测试用替身执行环境/安全滤波器，不加载 MuJoCo 模型；真实接触锁存的
post_hit 测试在 ``tests/test_episode_safety_evidence.py`` 中覆盖。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.components.sim_component import PostHitStepResult
from src.sim.episode import execution as execution_module
from src.sim.episode import post_hit
from src.sim.episode.assessment.records import RecoveryOutcome
from src.sim.episode.assessment.recovery import (
    RECOVERY_TIMED_OUT_REASON,
    run_recovery_hold,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol
from src.sim.episode_runtime import EpisodeBudgetFacts
from src.sim.v12_config import ResolvedV12Config


class _PassThroughPostHitSafety:
    """测试替身：显式提供必需 safety 协议，不改写控制/不拒绝。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None


    def filter(self, u: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        return np.asarray(u, dtype=np.float64).copy(), True


_PASS_THROUGH_SAFETY = _PassThroughPostHitSafety()



class _PassThroughSafety:
    """测试直通安全器：不改写命令、始终安全（生产使用真实 SafetyComponent）。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None

    def filter(self, u_cmd, arm_state):
        return u_cmd, True


class _FakePostHitExecution:
    """post_hit 替身执行环境：只记录 step_full 次数并返回零位形。"""

    NQ = 7
    NU = 7

    def __init__(self) -> None:
        self.model = SimpleNamespace(
            actuator_ctrlrange=np.tile(
                np.array([-2.0, 2.0], dtype=np.float64), (self.NU, 1)
            )
        )
        self.step_calls = 0

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(14, dtype=np.float64)

    def step_full(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
        self.step_calls += 1
        return np.zeros(14, dtype=np.float64), np.zeros(3, dtype=np.float64), None

    def get_ball_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)


class _FakeTailExecutionHost:
    """绑定测试 ``execution`` 的标准尾段执行器替身（S3 统一替身）。

    实现 ``SimComponent`` 尾段公开窄接口：``physical_step``、
    ``begin_post_hit_phase`` / ``begin_recovery_phase``、
    ``execution_stop_reason``、``execute_post_hit_step`` 以及六类 history。
    ``execute_post_hit_step`` 与生产实现同语义：把物理推进委托给测试
    ``execution.step_full``，成功返回后权威物理步 +1；步后球速单轨经
    ``execution.get_ball_vel()`` 读取（不采用 ``step_full`` 第 3 项旁路），
    普通异常下保留该帧、以 NaN 球速与 ``observation_error`` 标记；最后
    读取当步 ``tcp_pos`` 并按固定顺序追加六类 history。可选的 ``observer``
    只经公开入口转发相位声明与停止原因（与真实组件的可选观察器一致）。
    """

    def __init__(
        self,
        execution: Any,
        *,
        initial_physical_step: int = 0,
        observer: Any = None,
        initial_arm_state: np.ndarray | None = None,
        initial_ball_pos: np.ndarray | None = None,
        initial_ball_vel: np.ndarray | None = None,
    ) -> None:
        self._execution = execution
        self._physical_step = int(initial_physical_step)
        self._observer = observer
        self.phases: list[str] = []
        self.X_history: list[np.ndarray] = []
        self.U_history: list[np.ndarray] = []
        self.ball_pos_history: list[np.ndarray] = []
        self.ball_vel_history: list[np.ndarray] = []
        self.tcp_speed_history: list[float] = []
        self.tau_history: list[np.ndarray] = []
        # 可选首帧 seed：与真实 SimComponent 在 assembly 阶段预置的 history
        # 首行对齐，便于迁移既有“首帧已存在”断言。
        if initial_arm_state is not None:
            self.X_history.append(
                np.asarray(initial_arm_state, dtype=np.float64).copy()
            )
        if initial_ball_pos is not None:
            self.ball_pos_history.append(
                np.asarray(initial_ball_pos, dtype=np.float64).copy()
            )
        if initial_ball_vel is not None:
            self.ball_vel_history.append(
                np.asarray(initial_ball_vel, dtype=np.float64).copy()
            )

    @property
    def physical_step(self) -> int:
        """权威物理步（尾段执行入口每次成功推进 +1）。"""
        return self._physical_step

    @property
    def execution_stop_reason(self) -> str | None:
        """公开只读停止事实：转发观察器替身（无观察器时为 None）。"""
        if self._observer is None:
            return None
        return self._observer.stop_reason

    def begin_post_hit_phase(self) -> None:
        """公开相位入口：声明进入 ``post_hit``。"""
        self.phases.append("post_hit")
        if self._observer is not None:
            self._observer.begin_phase("post_hit")

    def begin_recovery_phase(self) -> bool:
        """公开相位入口：声明进入 ``recovery`` 并返回是否生效。"""
        self.phases.append("recovery")
        if self._observer is not None:
            self._observer.begin_phase("recovery")
        return True

    def execute_post_hit_step(self, u_cmd: np.ndarray) -> PostHitStepResult:
        """推进一个尾段物理步并追加六类同帧 history。"""
        u_arr = np.asarray(u_cmd, dtype=np.float64).copy()
        # 与生产实现一致：step_full 的第 3 项不采用，步后球速统一单轨
        # 经 get_ball_vel() 读取（真实环境观测异常降级分支才可达）。
        x_new, ball_pos_new, _ = self._execution.step_full(u_arr)
        x_new = np.asarray(x_new, dtype=np.float64).copy()
        ball_pos_new = np.asarray(ball_pos_new, dtype=np.float64).copy()
        self._physical_step += 1
        observation_error: str | None = None
        try:
            ball_vel_new = np.asarray(
                self._execution.get_ball_vel(), dtype=np.float64,
            ).copy()
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001 - 观测故障按生产合同降级为 NaN
            observation_error = (
                "post-hit observation failed after executed step: "
                f"{type(exc).__name__}: {exc}"
            )
            ball_vel_new = np.full(3, np.nan, dtype=np.float64)
        self.X_history.append(x_new)
        self.U_history.append(u_arr)
        self.ball_pos_history.append(ball_pos_new)
        self.ball_vel_history.append(ball_vel_new)
        get_ee_vel = getattr(self._execution, "get_ee_vel", None)
        self.tcp_speed_history.append(
            0.0 if not callable(get_ee_vel)
            else float(np.linalg.norm(get_ee_vel()))
        )
        nu = int(getattr(self._execution, "NU", u_arr.shape[0]))
        self.tau_history.append(np.zeros(nu, dtype=np.float64))
        tcp_pos = np.asarray(self._execution.get_ee_pos(), dtype=np.float64).copy()
        return PostHitStepResult(
            arm_state=x_new,
            ball_pos=ball_pos_new,
            ball_vel=ball_vel_new,
            tcp_pos=tcp_pos,
            observation_error=observation_error,
        )


def _sequence_clock(values: list[float]) -> Any:
    """返回按序消费的 clock；序列耗尽后重复最后一个值。"""

    state = {"index": 0}

    def _clock() -> float:
        index = min(state["index"], len(values) - 1)
        state["index"] += 1
        return values[index]

    return _clock


def _clock_box(initial: float = 0.5) -> dict[str, float]:
    """可变时钟盒：测试在 fake filter/execute 内部把时间推到 deadline 之后。

    与 ``_sequence_clock`` 相比，本方式不依赖阶段实现内部的 clock 调用次数，
    只依赖“哪个可协作边界之后到期”，因此新增边界检查不会让测试变脆。
    """
    return {"value": initial}


class _ClockAdvancingPostHitExecution(_FakePostHitExecution):
    """在第 N 次 ``step_full`` 完整返回后把时钟推到 deadline 之后。"""

    def __init__(self, clock: dict[str, float], *, expire_after_step: int) -> None:
        super().__init__()
        self._clock = clock
        self._expire_after_step = expire_after_step

    def step_full(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
        result = super().step_full(u)
        if self.step_calls == self._expire_after_step:
            self._clock["value"] = 2.0
        return result


def test_run_post_hit_hold_deadline_before_first_step() -> None:
    """deadline 在首个物理步前已到期：0 步且锁存 timed_out，不执行 step_full。"""
    execution = _FakePostHitExecution()
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    steps, skipped = post_hit._apply_post_hit_phase(
        run_metrics=run_metrics,
        execution=execution,
        sim_component=_FakeTailExecutionHost(execution),
        is_position_mode=False,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        ball_unreachable=False,
        deadline_monotonic=1.0,
        clock=lambda: 2.0,
        safety=_PASS_THROUGH_SAFETY,
    )

    assert (steps, skipped) == (0, None)
    assert execution.step_calls == 0
    # S3：内部 `*_flag` 列表已退休，终态事实只经 run_metrics 真实写入。
    assert run_metrics["timed_out"] is True
    assert run_metrics["stop_reason"] == "timeout"


def test_run_post_hit_hold_deadline_allows_steps_until_expiry() -> None:
    """deadline 到期前已完成步保留，到期后不再补步并锁存 timed_out。"""
    execution = _FakePostHitExecution()
    # 入口检查 1 次 + 每个物理步“循环头/filter 后/execute 返回后”3 次：
    # 前 9 次均未到期（完成 3 步），第 3 步返回边界命中到期并锁存。
    clock = _sequence_clock([0.5] * 9 + [2.0])
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    steps, skipped = post_hit._apply_post_hit_phase(
        run_metrics=run_metrics,
        execution=execution,
        sim_component=_FakeTailExecutionHost(execution),
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        ball_unreachable=False,
        deadline_monotonic=1.0,
        clock=clock,
        safety=_PASS_THROUGH_SAFETY,
    )

    assert steps == 3
    assert skipped is None
    assert execution.step_calls == 3
    assert run_metrics["timed_out"] is True
    assert run_metrics["stop_reason"] == "timeout"


def test_post_hit_deadline_expiring_on_last_execute_is_latched() -> None:
    """最后一个物理步 ``step_full`` 返回时恰好到期：已完成步保留并立即记录。

    R2-04 反例：旧实现只在下一轮循环头检查 deadline；当到期发生在最后一个
    物理步内部时循环已经结束，``timed_out`` 永远不会被锁存。
    """
    clock = _clock_box()
    execution = _ClockAdvancingPostHitExecution(
        clock, expire_after_step=post_hit._POST_HIT_STEPS
    )
    sim_component = _FakeTailExecutionHost(execution)
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    steps, skipped = post_hit._apply_post_hit_phase(
        run_metrics=run_metrics,
        execution=execution,
        sim_component=sim_component,
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        ball_unreachable=False,
        deadline_monotonic=1.0,
        clock=lambda: clock["value"],
        safety=_PASS_THROUGH_SAFETY,
    )

    # 该物理步已完整返回并记录，真实完成步数全部保留，不补步。
    assert steps == post_hit._POST_HIT_STEPS
    assert skipped is None
    assert execution.step_calls == post_hit._POST_HIT_STEPS
    assert len(sim_component.X_history) == post_hit._POST_HIT_STEPS
    assert run_metrics["timed_out"] is True
    assert run_metrics["stop_reason"] == "timeout"


def test_apply_post_hit_phase_normal_path_writes_no_terminal_facts() -> None:
    """正常路径不受影响：无 deadline/取消时不写 timed_out/cancelled/stop_reason。"""
    execution = _FakePostHitExecution()
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    steps, skipped = post_hit._apply_post_hit_phase(
        run_metrics=run_metrics,
        execution=execution,
        sim_component=_FakeTailExecutionHost(execution),
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        ball_unreachable=False,
        safety=_PASS_THROUGH_SAFETY,
    )

    assert (steps, skipped) == (post_hit._POST_HIT_STEPS, None)
    assert "timed_out" not in run_metrics
    assert "cancelled" not in run_metrics
    assert run_metrics["stop_reason"] == "mpc_done"


def test_apply_post_hit_phase_deadline_marks_timed_out() -> None:
    """阶段入口在 deadline 到期时返回 (0, None) 并写回 timed_out。"""
    execution = _FakePostHitExecution()
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    steps, skipped = post_hit._apply_post_hit_phase(
        run_metrics=run_metrics,
        execution=execution,
        sim_component=_FakeTailExecutionHost(execution),
        is_position_mode=False,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        ball_unreachable=False,
        deadline_monotonic=1.0,
        clock=lambda: 2.0,
        safety=_PASS_THROUGH_SAFETY,
    )

    assert (steps, skipped) == (0, None)
    assert run_metrics["timed_out"] is True
    # R2-04：入口到期也要把规范化停止原因回写为 timeout。
    assert run_metrics["stop_reason"] == "timeout"
    assert execution.step_calls == 0


def test_run_post_hit_forwards_deadline_to_hold() -> None:
    """run_post_hit 编排入口把 deadline/clock 透传到保持段。"""
    execution = _FakePostHitExecution()
    prep = SimpleNamespace(
        execution=execution,
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
    )
    assembly = SimpleNamespace(
        sim_component=_FakeTailExecutionHost(execution),
        recorder=None,
        mpc=SimpleNamespace(ball_unreachable=False),
        safety=_PassThroughSafety(),
    )
    run_metrics: dict[str, Any] = {"stop_reason": "mpc_done", "unsafe": False}

    steps, skipped = post_hit.run_post_hit(
        prep=prep,
        assembly=assembly,
        run_metrics=run_metrics,
        deadline_monotonic=1.0,
        clock=lambda: 2.0,
    )

    assert (steps, skipped) == (0, None)
    assert run_metrics["timed_out"] is True


@pytest.mark.parametrize(
    ("metrics", "expected_skipped"),
    [
        ({"stop_reason": "mpc_done", "timed_out": True}, "timed_out"),
        (
            {"stop_reason": "mpc_done", "planning_failed": True},
            "planning_failed",
        ),
        (
            {"stop_reason": "mpc_done", "planner_error": "injected"},
            "planning_failed",
        ),
    ],
)
def test_apply_post_hit_phase_rejects_untrusted_termination(
    metrics: dict[str, Any], expected_skipped: str
) -> None:
    """已超时/规划失败时不得执行未滤波保持控制（R1-08/R6 门控）。"""
    execution = _FakePostHitExecution()

    steps, skipped = post_hit._apply_post_hit_phase(
        run_metrics=dict(metrics, unsafe=False),
        execution=execution,
        sim_component=_FakeTailExecutionHost(execution),
        is_position_mode=False,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        ball_unreachable=False,
        safety=_PASS_THROUGH_SAFETY,
    )

    assert steps == 0
    assert skipped == expected_skipped
    assert execution.step_calls == 0


class _RecoveryExecution:
    """恢复段替身执行环境（位置模式）。"""

    NQ = 7
    NU = 7

    def __init__(self) -> None:
        self.execute_calls = 0
        self.execution_stop_reason: str | None = None
        self.phases: list[str] = []

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(14, dtype=np.float64)

    def begin_recovery_phase(self) -> bool:
        """公开相位入口：声明进入 ``recovery``。"""
        self.phases.append("recovery")
        return True

    def execute(self, u: np.ndarray) -> None:
        self.execute_calls += 1


class _RecoverySafety:
    """恢复段替身安全滤波器：默认全部放行。"""

    def __init__(self) -> None:
        self.last_stop_reason: str | None = None
        self.filter_calls = 0

    def filter(
        self, u: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        self.filter_calls += 1
        return u, True


class _ExpiringRecoverySafety(_RecoverySafety):
    """第 N 次 ``safety.filter`` 返回后把时钟推到 deadline 之后。"""

    def __init__(self, clock: dict[str, float], *, expire_on_call: int = 1) -> None:
        super().__init__()
        self._clock = clock
        self._expire_on_call = expire_on_call

    def filter(
        self, u: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        result = super().filter(u, arm_state)
        if self.filter_calls == self._expire_on_call:
            self._clock["value"] = 2.0
        return result


class _ClockAdvancingRecoveryExecution(_RecoveryExecution):
    """在第 N 次 ``execute`` 完整返回后把时钟推到 deadline 之后。"""

    def __init__(
        self, clock: dict[str, float], *, expire_after_execute: int = 1
    ) -> None:
        super().__init__()
        self._clock = clock
        self._expire_after_execute = expire_after_execute

    def execute(self, u: np.ndarray) -> None:
        super().execute(u)
        if self.execute_calls == self._expire_after_execute:
            self._clock["value"] = 2.0


def _recovery_inputs(
    execution: _RecoveryExecution,
) -> tuple[SimpleNamespace, SimpleNamespace, dict[str, Any]]:
    """构造恢复保持段的 prep/assembly/run_metrics。"""
    prep = SimpleNamespace(is_position_mode=True, execution=execution)
    assembly = SimpleNamespace(
        mpc=SimpleNamespace(ball_unreachable=False),
        safety=_RecoverySafety(),
        sim_component=execution,
    )
    run_metrics = {
        "total_steps": 4,
        "safe_steps": 4,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    return prep, assembly, run_metrics


def _recovery_protocol(total_steps: int = 10) -> EvaluationProtocol:
    """构造满足冻结校验的短评价协议（10 步预算）。"""
    return EvaluationProtocol(
        total_steps=total_steps,
        min_post_contact_steps=0,
        contact_deadline_step=total_steps,
        settle_window_steps=1,
        recovery_hold=True,
    )


def test_recovery_deadline_returns_timed_out_outcome_before_first_step() -> None:
    """恢复循环入口即到期：failed=True/timed_out 固定原因/0 步。"""
    execution = _RecoveryExecution()
    prep, assembly, run_metrics = _recovery_inputs(execution)

    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
        deadline_monotonic=1.0,
        clock=lambda: 2.0,
    )

    assert outcome.failed is True
    assert outcome.failure_reason == RECOVERY_TIMED_OUT_REASON
    assert outcome.steps == 0
    assert outcome.start_step == 4
    assert outcome.end_step == 4
    # 超时不是安全停止，不得写 safety_stop_reason。
    assert outcome.safety_stop_reason is None
    assert execution.execute_calls == 0
    assert assembly.safety.filter_calls == 0


def test_recovery_deadline_after_steps_reports_real_progress() -> None:
    """恢复段执行若干步后到期：steps 为真实完成步数，不补步。"""
    execution = _RecoveryExecution()
    prep, assembly, run_metrics = _recovery_inputs(execution)

    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
        deadline_monotonic=1.0,
        # R2-04 起每步有入口/循环头、_hold_control、safety.filter、execute
        # 返回后四处检查：前两步的九次检查均未到期，第三步循环头到期。
        clock=_sequence_clock([0.5] * 9 + [2.0]),
    )

    assert outcome.failed is True
    assert outcome.failure_reason == RECOVERY_TIMED_OUT_REASON
    assert outcome.steps == 2
    assert outcome.start_step == 4
    assert outcome.end_step == 6
    assert execution.execute_calls == 2
    assert assembly.safety.filter_calls == 2
    # R2-04：超时事实与规范化停止原因回写到同一份 run_metrics。
    assert run_metrics["timed_out"] is True
    assert run_metrics["stop_reason"] == "timeout"


def test_recovery_deadline_expiring_after_hold_control_blocks_filter_and_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_hold_control`` 返回后恰好到期：不再 filter/execute（R2-04 反例）。"""
    from src.sim.episode.assessment import recovery as recovery_module

    clock = _clock_box()
    original_hold_control = recovery_module._hold_control

    def _slow_hold_control(**kwargs: Any) -> np.ndarray:
        control = original_hold_control(**kwargs)
        clock["value"] = 2.0
        return control

    monkeypatch.setattr(recovery_module, "_hold_control", _slow_hold_control)
    execution = _RecoveryExecution()
    prep, assembly, run_metrics = _recovery_inputs(execution)

    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
        deadline_monotonic=1.0,
        clock=lambda: clock["value"],
    )

    assert outcome.failed is True
    assert outcome.failure_reason == RECOVERY_TIMED_OUT_REASON
    assert outcome.steps == 0
    assert outcome.end_step == 4
    assert execution.execute_calls == 0
    assert assembly.safety.filter_calls == 0
    assert run_metrics["timed_out"] is True
    assert run_metrics["stop_reason"] == "timeout"


def test_recovery_deadline_expiring_inside_safety_filter_blocks_execute() -> None:
    """``safety.filter`` 返回后恰好到期：不再 execute（R2-SPEC-01 反例）。

    过滤器是慢协作边界：返回时 deadline 已到期，当前循环不得继续推进物理步；
    该步尚未执行，因此 steps/end_step 保持真实值（0 步）。
    """
    clock = _clock_box()
    execution = _RecoveryExecution()
    prep, assembly, run_metrics = _recovery_inputs(execution)
    assembly.safety = _ExpiringRecoverySafety(clock)

    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
        deadline_monotonic=1.0,
        clock=lambda: clock["value"],
    )

    assert outcome.failed is True
    assert outcome.failure_reason == RECOVERY_TIMED_OUT_REASON
    assert outcome.steps == 0
    assert outcome.start_step == 4
    assert outcome.end_step == 4
    assert outcome.safety_stop_reason is None
    assert assembly.safety.filter_calls == 1
    assert execution.execute_calls == 0
    assert run_metrics["timed_out"] is True
    assert run_metrics["stop_reason"] == "timeout"


def test_recovery_deadline_expiring_on_last_execute_is_latched() -> None:
    """最后一个恢复物理步 ``execute`` 返回时恰好到期：完成步保留并立即失败。

    R2-04 反例：旧实现只在下一轮循环头检查；末步返回后循环自然结束，会把
    超时误判成 ``failed=False`` 的正常恢复。
    """
    clock = _clock_box()
    execution = _ClockAdvancingRecoveryExecution(clock)
    prep, assembly, run_metrics = _recovery_inputs(execution)
    # 主段已走到 9 步、协议总预算 10 步：恢复段只剩最后一个物理步。
    run_metrics.update({"total_steps": 9, "safe_steps": 9})

    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
        deadline_monotonic=1.0,
        clock=lambda: clock["value"],
    )

    assert outcome.failed is True
    assert outcome.failure_reason == RECOVERY_TIMED_OUT_REASON
    assert outcome.steps == 1
    assert outcome.start_step == 9
    assert outcome.end_step == 10
    assert outcome.safety_stop_reason is None
    assert execution.execute_calls == 1
    assert run_metrics["timed_out"] is True
    assert run_metrics["stop_reason"] == "timeout"


def _run_post_hit_tail(
    *,
    run_metrics: dict[str, Any],
    deadline_monotonic: float | None = None,
    clock: Any = None,
) -> tuple[list[str], _FakePostHitExecution, tuple[int, str | None]]:
    """运行 post_hit 尾段单场景，返回相位声明、执行替身与阶段结果。"""
    execution = _FakePostHitExecution()
    sim_component = _FakeTailExecutionHost(execution)
    result = post_hit._apply_post_hit_phase(
        run_metrics=run_metrics,
        execution=execution,
        sim_component=sim_component,
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=5,
        recorder=None,
        ball_unreachable=False,
        deadline_monotonic=deadline_monotonic,
        clock=clock,
        safety=_PASS_THROUGH_SAFETY,
    )
    return sim_component.phases, execution, result


def _run_recovery_tail(
    *,
    run_metrics: dict[str, Any],
    deadline_monotonic: float | None = None,
    clock: Any = None,
) -> tuple[list[str], _RecoveryExecution, _RecoverySafety, RecoveryOutcome]:
    """运行 recovery 尾段单场景，返回相位声明、执行/安全替身与结果。"""
    execution = _RecoveryExecution()
    safety = _RecoverySafety()
    sim_component = execution
    prep = SimpleNamespace(is_position_mode=True, execution=execution)
    assembly = SimpleNamespace(
        mpc=SimpleNamespace(ball_unreachable=False),
        safety=safety,
        sim_component=sim_component,
    )
    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
        deadline_monotonic=deadline_monotonic,
        clock=clock,
    )
    return execution.phases, execution, safety, outcome


@pytest.mark.parametrize("phase", ["post_hit", "recovery"])
def test_tail_phase_declaration_respects_gate_and_first_step_deadline(
    phase: str,
) -> None:
    """尾段相位声明只发生在原门禁通过后；首步前到期保留声明且零新增物理步。

    两种终态必须区分（plan Review Focus / verification V3）：

    1. 原门禁直接跳过：不得声明任何尾段观察相位，零物理步，不新增终态事实键；
    2. 门禁通过、已进入尾段但首个物理步之前命中软 deadline：相位声明保留
       （该段事件仍记入正确相位），仍零新增物理步，终态事实按既有通道写回
       （``timed_out``/``stop_reason=timeout``）。

    两条路径都保持停止步/字典键/安全证据事实不变：不写
    ``execution_stop_reason``/``safety_stop_count``，不伪造安全停止。
    """
    if phase == "post_hit":
        # 场景 1：原门禁直接跳过（unsafe 不在允许进入尾段的停止原因内）。
        gate_metrics: dict[str, Any] = {"stop_reason": "unsafe", "unsafe": True}
        phases, execution, (steps, skipped) = _run_post_hit_tail(
            run_metrics=gate_metrics
        )
        assert phases == []
        assert execution.step_calls == 0
        assert (steps, skipped) == (0, "unsafe")
        assert set(gate_metrics) == {"stop_reason", "unsafe"}

        # 场景 2：门禁通过、进入尾段后、首个物理步之前命中软 deadline。
        tail_metrics: dict[str, Any] = {
            "stop_reason": "mpc_done",
            "unsafe": False,
        }
        phases, execution, (steps, skipped) = _run_post_hit_tail(
            run_metrics=tail_metrics,
            deadline_monotonic=1.0,
            clock=_sequence_clock([0.5, 2.0]),
        )
        assert phases == ["post_hit"]
        assert execution.step_calls == 0
        assert (steps, skipped) == (0, None)
        assert tail_metrics["timed_out"] is True
        assert tail_metrics["stop_reason"] == "timeout"
        assert set(tail_metrics) == {"stop_reason", "unsafe", "timed_out"}
    else:
        # 场景 1：原门禁直接跳过（主段非正常停止，尚未进入恢复段）。
        gate_metrics = {
            "total_steps": 4,
            "safe_steps": 4,
            "stop_reason": "no_ball",
            "unsafe": False,
        }
        phases, execution, safety, outcome = _run_recovery_tail(
            run_metrics=gate_metrics
        )
        assert phases == []
        assert execution.execute_calls == 0
        assert safety.filter_calls == 0
        assert outcome.failed is True
        assert outcome.failure_reason == "main_stop_no_ball"
        assert outcome.steps == 0
        assert set(gate_metrics) == {
            "total_steps",
            "safe_steps",
            "stop_reason",
            "unsafe",
        }

        # 场景 2：门禁通过、进入恢复段后、首个物理步之前命中软 deadline。
        tail_metrics = {
            "total_steps": 4,
            "safe_steps": 4,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        }
        phases, execution, safety, outcome = _run_recovery_tail(
            run_metrics=tail_metrics,
            deadline_monotonic=1.0,
            clock=_sequence_clock([0.5, 2.0]),
        )
        assert phases == ["recovery"]
        assert execution.execute_calls == 0
        assert safety.filter_calls == 0
        assert outcome.failed is True
        assert outcome.failure_reason == RECOVERY_TIMED_OUT_REASON
        assert outcome.steps == 0
        assert outcome.end_step == 4
        assert tail_metrics["timed_out"] is True
        assert tail_metrics["stop_reason"] == "timeout"
        assert tail_metrics["recovery_terminal_fact"] == "timed_out"
        assert tail_metrics["recovery_steps"] == 0
        assert tail_metrics["recovery_failed"] is True

    # 两条路径都不得伪造执行侧安全证据（停止步数/键集合保持既有语义）。
    assert "execution_stop_reason" not in gate_metrics
    assert "execution_stop_reason" not in tail_metrics
    assert "safety_stop_count" not in gate_metrics
    assert "safety_stop_count" not in tail_metrics


# ---------------------------------------------------------------------------
# execution.run_v12_episode_impl：评价/非评价分支的 deadline 与安全事实
# ---------------------------------------------------------------------------


class _FakeEvaluationObserver:
    """评价分支安全观察器替身：记录 finalize 入参并返回证据字典。"""

    def __init__(self) -> None:
        self.stop_reason: str | None = None
        self.finalize_calls: list[dict[str, Any]] = []

    def finalize(
        self, *, safety_stop_count: int, emergency_stop_count: int | None
    ) -> dict[str, Any]:
        payload = {
            "version": 1,
            "applicability": "applicable",
            "sampling_complete": True,
            "executed_physical_steps": 2,
            "observed_forbidden_contact_steps": 0,
            "initial_forbidden_contact": False,
            "observation_error": None,
            "incomplete_reasons": [],
            "safety_stop_count": int(safety_stop_count),
            "emergency_stop_count": emergency_stop_count,
        }
        self.finalize_calls.append(payload)
        return payload


class _ImplHarness:
    """run_v12_episode_impl 替身装配：只记录编排入参。"""

    def __init__(self, *, robot_id: str = "unitree_r1d") -> None:
        self.run_max_steps: int | None = None
        self.build_kwargs: dict[str, Any] = {}
        self.observer = _FakeEvaluationObserver()
        self.safety = SimpleNamespace(k_hit_remaining=0, emergency_stop_count=None)
        # S6：首飞运行选项退休，prep 不再携带 first_plan_flight_value；
        # S1：普通 run 的球读取时域使用显式 prep.execution.dt，不再反查环境。
        self.prep = SimpleNamespace(
            hit_info=object(),
            physics_snapshot=None,
            total_steps=100,
            # S2：编排只消费预算事实投影；替身保持 total_steps == B 的生产形状。
            budget=EpisodeBudgetFacts(
                total_horizon=100,
                follow_through_steps=0,
                requested_cap=None,
                main_steps=100,
                legacy_early_max_steps=100,
            ),
            limits=SimpleNamespace(terminal_exempt_steps=2),
            execution=SimpleNamespace(
                dt=0.005, get_arm_state=lambda: np.zeros(12),
            ),
        )
        self.assembly = SimpleNamespace(
            safety=self.safety,
            runner=SimpleNamespace(run=self._run),
            contact_observer=self.observer,
            contact_face_geom_name=None,
        )
        self.robot_id = robot_id

    def _run(
        self,
        *,
        max_steps: int,
        deadline_monotonic: float | None = None,
        simulation_dt: float | None = None,
    ) -> dict[str, Any]:
        del deadline_monotonic, simulation_dt
        self.run_max_steps = int(max_steps)
        return {
            "total_steps": 2,
            "safe_steps": 2,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        }

    def _build(self, **kwargs: Any) -> object:
        self.build_kwargs = dict(kwargs)
        return object()


def _resolved_config(robot_id: str) -> ResolvedV12Config:
    """与既有无仿真测试同源的冻结配置（不依赖真实模型文件）。"""
    return ResolvedV12Config(
        robot_id=robot_id,
        task_mode="legacy_cli",
        robot_profile_path=None,
        runtime_path=None,
        racket_path=None,
        task_path=None,
        dt=0.005,
        seed=0,
        actuator_mode="torque",
        feedforward=None,
        kp=None,
        kd=None,
        ablation_mode="full",
        solver_backend="cpp",
        solver_config={"backend": "cpp"},
        mpc_config={"total_horizon": 10},
        cost_config={},
        perception_config={},
        hitting_config={},
        scene_config={},
        serve_config={"mode": "serve_box", "ball_speed": 7.0},
        target_center=np.zeros(3),
        target_offset=0.1,
        workspace_radius=0.8,
        output_dir=Path("results/test"),
        viewer=False,
        no_plot=True,
        sources={},
        explicit_options=frozenset(),
    )


def _install_impl_fakes(
    monkeypatch: pytest.MonkeyPatch, harness: _ImplHarness
) -> None:
    """替换准备/装配/评分/证据模块，仅保留编排逻辑。"""
    monkeypatch.setattr(
        execution_module,
        "prepare_episode",
        lambda *args, **kwargs: harness.prep,
    )
    monkeypatch.setattr(
        execution_module,
        "assemble_episode",
        lambda *args, **kwargs: harness.assembly,
    )
    monkeypatch.setattr(
        execution_module, "build_result", harness._build
    )
    monkeypatch.setattr(
        execution_module.evidence_module,
        "capture_evaluation_evidence",
        lambda **kwargs: pytest.fail("恢复段超时后不得采集恢复后证据"),
    )
    monkeypatch.setattr(
        execution_module.scoring_module,
        "evaluate_evidence",
        lambda *args, **kwargs: pytest.fail("恢复段超时后不得评分"),
    )


def test_evaluation_branch_recovery_timeout_skips_evidence_and_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """评价分支恢复段超时：timed_out 提升、跳过证据/评分、仍固化安全证据。"""
    monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)
    monkeypatch.delenv("R1D_EVALUATION_CONTRACT_VERSION", raising=False)
    harness = _ImplHarness(robot_id="unitree_r1d")
    _install_impl_fakes(monkeypatch, harness)

    def _fake_recovery(**kwargs: Any) -> RecoveryOutcome:
        return RecoveryOutcome(
            start_step=2,
            end_step=2,
            steps=0,
            failed=True,
            failure_reason=RECOVERY_TIMED_OUT_REASON,
        )

    monkeypatch.setattr(
        execution_module, "run_recovery_hold", _fake_recovery
    )
    protocol = EvaluationProtocol(
        total_steps=10,
        min_post_contact_steps=0,
        contact_deadline_step=10,
        settle_window_steps=1,
        recovery_hold=True,
    )

    execution_module.run_v12_episode_impl(
        _resolved_config("unitree_r1d"),
        evaluation_protocol=protocol,
    )

    run_metrics = harness.build_kwargs["run_metrics"]
    assert harness.run_max_steps == 10
    assert run_metrics["timed_out"] is True
    assert run_metrics["evaluation_skipped_reason"] == "wall_timeout"
    # 恢复段未产生新的紧急制动，未知 None 不得补 0。
    assert run_metrics["emergency_stop_count"] is None
    # 已发生的安全证据仍被固化并传给 build_result。
    safety_evidence = harness.build_kwargs["safety_evidence"]
    assert safety_evidence is not None
    assert safety_evidence["safety_stop_count"] == 0
    assert safety_evidence["emergency_stop_count"] is None
    assert harness.observer.finalize_calls
    # 证据/评分被跳过、击打后保持段跳过。
    assert harness.build_kwargs["evaluation"] is None
    assert harness.build_kwargs["evaluation_evidence"] is None
    assert harness.build_kwargs["post_hit_steps"] == 0
    assert harness.build_kwargs["post_hit_skipped_reason"] == "timeout"


def test_evaluation_branch_reads_emergency_count_after_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """评价分支：恢复段新增紧急制动后读取同一 safety 对象终值。"""
    monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)
    monkeypatch.delenv("R1D_EVALUATION_CONTRACT_VERSION", raising=False)
    harness = _ImplHarness(robot_id="unitree_r1d")
    _install_impl_fakes(monkeypatch, harness)
    monkeypatch.setattr(
        execution_module.evidence_module,
        "capture_evaluation_evidence",
        lambda **kwargs: {"fake": True},
    )
    monkeypatch.setattr(
        execution_module.scoring_module,
        "evaluate_evidence",
        lambda *args, **kwargs: {"status": "failed"},
    )

    def _fake_recovery(**kwargs: Any) -> RecoveryOutcome:
        # 模拟恢复保持段触发一次新的紧急制动（终值来自同一个 safety 对象）。
        kwargs["assembly"].safety.emergency_stop_count = 1
        return RecoveryOutcome(
            start_step=2, end_step=3, steps=1, failed=False
        )

    monkeypatch.setattr(
        execution_module, "run_recovery_hold", _fake_recovery
    )
    protocol = EvaluationProtocol(
        total_steps=10,
        min_post_contact_steps=0,
        contact_deadline_step=10,
        settle_window_steps=1,
        recovery_hold=True,
    )

    execution_module.run_v12_episode_impl(
        _resolved_config("unitree_r1d"),
        evaluation_protocol=protocol,
    )

    run_metrics = harness.build_kwargs["run_metrics"]
    assert run_metrics["emergency_stop_count"] == 1
    safety_evidence = harness.build_kwargs["safety_evidence"]
    assert safety_evidence["emergency_stop_count"] == 1
    # 恢复成功后仍采集证据/评分（评价分支正常路径）。
    assert harness.build_kwargs["evaluation"] == {"status": "failed"}
    assert harness.build_kwargs["evaluation_evidence"] == {"fake": True}


def test_non_evaluation_branch_reads_emergency_count_after_post_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """非评价分支：post_hit 阶段后的安全对象终值同样进入证据与 build_result。"""
    monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)
    harness = _ImplHarness(robot_id="rm65")
    _install_impl_fakes(monkeypatch, harness)

    def _fake_post_hit(**kwargs: Any) -> tuple[int, None]:
        # 模拟 post_hit 阶段触发新的紧急制动。
        kwargs["assembly"].safety.emergency_stop_count = 2
        return 3, None

    monkeypatch.setattr(execution_module, "run_post_hit", _fake_post_hit)

    execution_module.run_v12_episode_impl(_resolved_config("rm65"))

    run_metrics = harness.build_kwargs["run_metrics"]
    assert run_metrics["emergency_stop_count"] == 2
    safety_evidence = harness.build_kwargs["safety_evidence"]
    assert safety_evidence["emergency_stop_count"] == 2
    assert isinstance(safety_evidence["safety_stop_count"], int)


if __name__ == "__main__":  # pragma: no cover - 便于本地直接运行
    raise SystemExit(pytest.main([__file__]))
