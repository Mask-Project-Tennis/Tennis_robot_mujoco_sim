"""R1 时序回归测试：把 Codex R1 审查反例转成真实回归（R1-fix 批次）。

覆盖矩阵（每一项对应 .workflow/r1d-timing-simulation-v1/review.md 的 R1 编号，
期望语义来源报告在断言失败信息里，便于 RED 报告直接引用）：

- ``R1-01`` ``test_real_ball_initial_state_reaches_live_world_history_and_planner``：
  真实 World 的准备阶段必须在物理推进前把权威真实球初态 ``p0_real/v0_real``
  写入执行世界（live 环境）、球历史首帧与规划输入三处同源；timed 回合
  ``reset_env=False`` 不得让 live 球态停留在模型默认值上。
- ``R1-02`` 首响应表（有限 W+D0=None 不抛错；W=None 结果就绪才发球；
  W=None 普通拒绝→未发球 no_usable_initial_plan；error/unreachable 可见时刻
  锁存并进入受检观察，不得退化为重试）。
- ``R1-03`` 绝对物理步：发球后每次真实 ``MPCController.step`` 的 ``_step_count``
  与真实物理步 n 对齐（接纳结果不得回拨），请求 ``step=n`` 且不延长
  ``total_horizon``/主截止；D0>W 与 W>D0 两种发球时序各一。
- ``R1-04`` 可见结果优先：零延迟首/重规划响应在发球边界/缓冲耗尽边界必须
  先被消费（不得先报 policy_stop/plan_exhausted）；可见 error/unreachable
  即使处于随挥阶段也必须立即停止尝试并报告 planner_error/unreachable。
- ``R1-05`` 请求号与去重：同一回合 request_id 从 0 起唯一递增（首响应占 0，
  后续重规划从 1 起）；重复接纳同一结果不得重复安装（buffer 索引/计划证据/
  ``_step_count`` 不变）。
- ``R1-07`` 停止优先：初始执行锁存禁止发球且零动作；发球后某步执行锁存时该步
  计 total 不计 safe_steps；硬安全停止原因优先于取消（取消事实并存保留）。
- ``R1-08`` 无目标回合证据：served 但目标不可达时结果层保留真实
  total_steps/safe_steps/控制与球轨迹/末状态，而不是重建空轨迹或捏造
  planner_error。

测试纪律：
- 使用真实 ``MPCController``（``object.__new__`` 轻量夹具，与
  ``tests/test_async_plan_generation.py`` 相同建法）与真实 ``EpisodeRunner``；
  ``run_timed`` 主循环真实走通，不 mock 被测语义。
- 需要首响应整包时使用真实 ``InitialResponse``；不直接调用
  ``MPCController._timed_step`` 绕过公共 ``step`` 接口。
- 执行/感知/安全侧使用可观测替身（记录调用与物理步），与
  ``tests/test_timed_episode.py`` 的 fake execution env 模式一致；真实
  R1D World 仅用于 R1-01/R1-08 的端到端场景。
- RED 基线：本文件在 c896bed（R1 修复前）上应真实失败；失败信息中写明
  “期望语义来自 plan.md §X / review R1-YY”。
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanRequest, PlanResult
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCController
from src.ilqt.plan_timing import PlanTiming, TimingExperimentSpec
from src.ilqt.run_control import CancelToken
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.strategies.replan_mode import DelayedReplanMode
from src.ilqt.tube_types import ReplanState
from src.perception.types import BallEstimate
from src.sim.episode import assembly as assembly_module
from src.sim.episode.assembly import (
    InitialResponse,
    assemble_timed_world,
    prepare_initial_response,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol
from src.sim.episode.execution import run_v12_episode_impl
from src.sim.episode.preparation import prepare_episode_world
from src.sim.episode_runtime import UNSET
from src.sim.v12_config import resolve_v12_config

# R1D 单侧 7 自由度：控制维数与关节维数一致（7，不像 RM65 的 6）。
_NQ = 7
_NU = 7
_DT = 0.005


# ──────────────────────────────────────────────────────────────────────
# R1D 真实 World 配置
# ──────────────────────────────────────────────────────────────────────


def _make_r1d_config() -> Any:
    """构建 R1D 右臂 seed=42 解析配置（与既有 timed 测试同一入口）。"""
    return resolve_v12_config(
        argparse.Namespace(
            robot_config="configs/robots/r1d_right.yaml",
            seed=42,
            no_plot=True,
        ),
        frozenset({"--robot-config", "--seed", "--no-plot"}),
    )


# ──────────────────────────────────────────────────────────────────────
# 真实 MPCController 轻量夹具（object.__new__，与既有 async 测试同建法）
# ──────────────────────────────────────────────────────────────────────


class _FakeKinematicsEnv:
    """只提供 ``_refine_preserving_live_env`` 需要的运动学接口。"""

    def __init__(self) -> None:
        self.NQ = _NQ
        self.NU = _NU
        self.NV = _NQ
        self.NX = 2 * _NQ
        self.dt = _DT
        self.control_range = np.tile(np.array([[-10.0, 10.0]]), (_NU, 1))
        self._arm = np.zeros(2 * _NQ)

    def set_arm_state(self, arm: np.ndarray) -> None:
        self._arm = np.asarray(arm, dtype=float).copy()

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3)

    def get_ee_jacp(self) -> np.ndarray:
        return np.zeros((3, _NQ))


def _make_follow_through_stub(*, should_trigger: bool = False) -> SimpleNamespace:
    """随挥策略替身：默认不触发；R1-04(2) 用 ``should_trigger=True``。"""
    return SimpleNamespace(
        is_active=False,
        follow_through_start=0,
        should_trigger=lambda ctx: bool(should_trigger),
        compute_control=lambda ctx, step: np.zeros(_NU),
        is_done=lambda k_hit, ctx: True,
        reset=lambda: None,
    )


def _make_controller(*, generation: int = 1, replan_interval: int = 5) -> MPCController:
    """构造真实 ``MPCController``（跳过重型 __init__，只填纯决策字段）。"""
    controller = object.__new__(MPCController)
    controller._replanner = SimpleNamespace(generation=generation)
    controller._config = SimpleNamespace(
        replan_interval=replan_interval,
        total_horizon=100,
        far_threshold=60,
        is_position_mode=True,
    )
    controller._replan_state = ReplanState()
    controller._planning_failed = False
    controller._planning_error = None
    controller._last_plan_outcome = "ok"
    controller._done = False
    controller._ball_unreachable = False
    controller._U_buffer = np.zeros((0, _NU))
    controller._buffer_idx = 0
    controller._k_hit = 42
    controller._p_hit = np.zeros(3)
    controller._v_ball_hit = np.zeros(3)
    controller._n_des = np.zeros(3)
    controller._U_prev = np.zeros((0, _NU))
    controller._async_prefix_len = 0
    controller._async_short_prefix = False
    controller._last_applied_generation = 0
    controller._refine_suggestion = None
    controller._x_current = np.zeros(2 * _NQ)
    controller._env = SimpleNamespace(set_ball_state=lambda *a, **k: None)
    return controller


def _timed_result(
    *,
    length: int = 20,
    k_hit_new: int = 15,
    solver_ok: bool = True,
    outcome: str = "ok",
    generation: int = 0,
    request_step: int = 0,
    failure_reason: str | None = None,
    error: str | None = None,
) -> PlanResult:
    """构造带 ``PlanTiming`` 的规划结果（7 维控制，U_buffer 为可执行序列）。"""
    rows = np.arange(length, dtype=float)
    u_buffer = np.zeros((length, _NU))
    if length > 0:
        u_buffer[:, 0] = rows
    result = PlanResult(
        U_buffer=u_buffer,
        nu=_NU,
        U_prev=u_buffer[:2].copy(),
        U_mpc_full=np.full((length, _NU), -1.0),
        k_hit_new=k_hit_new,
        p_hit_new=np.array([0.30, 0.0, 1.00]),
        v_ball_hit_new=np.array([0.0, -4.0, 0.0]),
        n_des_new=np.array([0.0, -1.0, 0.0]),
        solver_ok=solver_ok,
        request_step=request_step,
        generation=generation,
        outcome=outcome,
        failure_reason=failure_reason,
        error=error,
    )
    result.timing = PlanTiming(
        request_id=0,
        submitted_runtime_s=0.0,
        ready_runtime_s=0.0,
        origin_step=0,
    )
    return result


def _make_timed_controller(
    *,
    replan_interval: int = 5,
    total_horizon: int = 100,
    dt: float = _DT,
    exhaustion_policy: str = "jt",
    delays: tuple[float, ...] = (0.0,),
    replan_fn: Any = None,
    submitted: list[Any] | None = None,
    follow_through: SimpleNamespace | None = None,
) -> MPCController:
    """构造已进入 timed 模式的真实 ``MPCController``（纯决策字段 + 手动 replay mode）。"""
    controller = _make_controller(
        generation=0, replan_interval=replan_interval
    )
    controller._config = SimpleNamespace(
        replan_interval=replan_interval,
        total_horizon=total_horizon,
        far_threshold=60,
        is_position_mode=True,
        dt=dt,
        async_mode=False,
    )
    controller._NQ = _NQ
    controller._NU = _NU
    controller._env = _FakeKinematicsEnv()
    controller._v_hit_desired = np.array([0.0, -1.8, 0.4])
    controller._d_hat = np.array([0.0, -1.0, 0.3])
    controller._d_follow = np.array([0.0, -1.0, 0.3])
    controller._replanner = None
    controller._phase_schedule = SimpleNamespace(classify=lambda k_hit: "near")
    controller._episode_started = True
    controller._deferred_ball_vel = np.zeros(3)
    controller._timing_spec = TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=tuple(delays),
        exhaustion_policy=exhaustion_policy,
    )
    controller._timed_generation = 0
    controller._timed_served = False
    controller._timed_has_accepted_plan = False
    controller._timed_stop_reason = None
    controller._timed_awaiting_first = False
    controller._timed_first_response_pending = False
    controller._timed_release_runtime_s = 0.0
    controller._timed_clock = 0.0
    controller._timed_deadline_step = total_horizon
    controller._timed_main_cutoff_step = total_horizon
    controller._timed_last_submit_step = None
    controller._timed_jt_active = False
    controller._mpc_horizon = total_horizon
    controller._refine_preserving_live_env = lambda **kwargs: SimpleNamespace(
        p_hit=np.zeros(3), k_hit=0, log="", applied=False
    )
    controller._follow_through = follow_through or _make_follow_through_stub()
    requests = submitted if submitted is not None else []

    def _default_replan(request: PlanRequest) -> PlanResult:
        return _timed_result(
            request_step=request.step, generation=request.generation
        )

    def _recording_replan(request: PlanRequest) -> PlanResult:
        requests.append(copy.deepcopy(request))
        runner = replan_fn or _default_replan
        return runner(request)

    controller._submitted_requests = requests
    # R1-05：首响应由回合宿主持有并占用 request_id=0，本模式首个重提从 1 起。
    controller._replan_mode = DelayedReplanMode(
        _recording_replan, tuple(delays), start_runtime_s=0.0,
        next_request_id=1,
    )
    return controller


def _arm_state() -> np.ndarray:
    """14 维手臂状态（前 7 关节有非零位置）。"""
    return np.concatenate([np.linspace(0.1, 0.7, _NQ), np.zeros(_NQ)])


# ──────────────────────────────────────────────────────────────────────
# EpisodeRunner 侧替身（记录调用/物理步，不 mock 被测的 runner/controller 语义）
# ──────────────────────────────────────────────────────────────────────


class _FakePerception:
    """固定球观测替身。"""

    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        del step
        return np.array([0.0, 1.0, 0.0]), np.array([0.0, -3.0, 0.0])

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
    """安全滤波替身：记录恢复窗口，恒接受控制。"""

    def __init__(self) -> None:
        self.windows: list[Any] = []
        self.timed_enabled = False

    def set_recovery_window(self, window: Any) -> None:
        self.windows.append(window)

    def set_timed_braking_continuation(self, enabled: bool) -> None:
        self.timed_enabled = bool(enabled)

    def bind_execution_physics(self, view: Any) -> None:
        del view

    def filter(
        self, u: np.ndarray, arm: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        del arm
        return np.asarray(u, dtype=float).copy(), True


class _FakeExecutor:
    """执行器替身：记录每次真实执行的物理步与来源。"""

    def __init__(
        self,
        *,
        initial_stop_reason: str | None = None,
        latch_on_execute: bool = False,
        cancel_on_latch: CancelToken | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._physical_step = 0
        self._stop_reason = initial_stop_reason
        self._latch_on_execute = latch_on_execute
        self._cancel_on_latch = cancel_on_latch
        # S2：首输入只经 install_initial_hitting_tube 交付、本步目标经
        # prepare_execution_step 显式准备；替身仅记录，不改变执行/停止断言。
        self.installed: list[Any] = []
        self.prepared: list[tuple[Any, str | None, int | None]] = []
        self.contact_summary: dict[str, Any] = {
            "events": [],
            "physical_hit_type": None,
        }

    # ---- 执行器公开接口 ----
    @property
    def execution_stop_reason(self) -> str | None:
        return self._stop_reason

    def get_arm_state(self) -> np.ndarray:
        return np.concatenate([np.full(_NU, 0.5), np.zeros(_NU)])

    def hold_target(self, arm: np.ndarray) -> np.ndarray:
        return np.asarray(arm, dtype=float)[:_NU].copy()

    def wait_hold_control(
        self, arm: np.ndarray, *, q_hold: np.ndarray
    ) -> np.ndarray:
        del arm
        return np.asarray(q_hold, dtype=float).copy()

    def stop_braking_control(self, arm: np.ndarray) -> np.ndarray:
        del arm
        return np.full(_NU, -0.1)

    def install_initial_hitting_tube(self, tube: Any) -> None:
        """记录 timed 首输入交付（显式 None 也计一次真实交付）。"""
        self.installed.append(tube)

    def prepare_execution_step(
        self,
        target: Any,
        *,
        phase: str | None = None,
        physical_step: int | None = None,
    ) -> None:
        """记录本步执行目标与相位事实；不改变执行/停止行为。"""
        self.prepared.append((target, phase, physical_step))

    def execute(self, u: np.ndarray) -> None:
        del u
        self._record("planned")
        if self._latch_on_execute:
            self._stop_reason = "observed_forbidden_contact"
            if self._cancel_on_latch is not None:
                self._cancel_on_latch.cancel()

    def execute_unplanned(
        self,
        u: np.ndarray,
        *,
        control_source: str,
        physical_step: int,
    ) -> None:
        del u
        assert int(physical_step) == self._physical_step, (
            "无计划执行步必须与真实物理步一致：期望 "
            f"{self._physical_step}，实际 {physical_step}（plan.md §2.2）"
        )
        self._record(control_source)

    def _record(self, source: str) -> None:
        self.calls.append(
            {"source": source, "physical_step": self._physical_step}
        )
        self._physical_step += 1

    def get_metrics(self) -> dict[str, Any]:
        return {"contact_summary": dict(self.contact_summary)}


class _FakeMpc:
    """控制器替身（仅用于 runner 级 R1-02/R1-07 反例，不参与 step 语义测试）。"""

    def __init__(
        self,
        *,
        stop_at: int | None = None,
        stop_reason: str = "plan_exhausted",
        done_at: int | None = None,
        ball_unreachable: bool = False,
    ) -> None:
        self._config = SimpleNamespace(total_horizon=40)
        self._replan_mode = SimpleNamespace(
            request_log=[], advance_to=lambda runtime: None, is_busy=lambda: False
        )
        self.activations: list[dict[str, Any]] = []
        self.accepted_steps: list[int] = []
        self.step_calls = 0
        self.stopped = False
        self.timed_stop_reason: str | None = None
        self.ball_unreachable = bool(ball_unreachable)
        self.retry_submits: list[int] = []
        self._stop_at = stop_at
        self._stop_reason = stop_reason
        self._done_at = done_at

    def activate_timed_serving(
        self,
        release_runtime_s: float,
        *,
        physical_step: int = 0,
        main_cutoff_step: int | None = None,
        first_response_pending: bool = True,
    ) -> None:
        self.activations.append(
            {
                "release_runtime_s": float(release_runtime_s),
                "physical_step": int(physical_step),
                "main_cutoff_step": main_cutoff_step,
                "first_response_pending": bool(first_response_pending),
            }
        )

    def accept_timed_result(
        self,
        result: Any,
        *,
        physical_step: int,
        host_runtime_s: float | None = None,
    ) -> str:
        del result, host_runtime_s
        self.accepted_steps.append(int(physical_step))
        return "applied"

    @property
    def timed_has_accepted_plan(self) -> bool:
        """首响应被接纳后即为 True（供 runner 判定是否进入 ACTIVE）。"""
        return bool(self.accepted_steps)

    def timed_pending_ready_runtime_s(self) -> float | None:
        """替身不做真实重提，恒无待可见结果。"""
        return None

    def submit_timed_retry(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        physical_step: int = 0,
    ) -> bool:
        """替身不支持首计划重提，返回 False（runner 应据此结束尝试）。"""
        del ball_pos, ball_vel, arm_state
        self.retry_submits.append(int(physical_step))
        return False

    def poll_timed_service_result(self, *, physical_step: int = 0) -> str:
        """替身无规划服务结果。"""
        del physical_step
        return "ignored"

    def step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        physical_step: int | None = None,
    ) -> SimpleNamespace:
        del ball_pos, ball_vel, arm_state
        if physical_step is not None:
            n = int(physical_step)
            self.step_calls = n + 1
        else:
            n = self.step_calls
            self.step_calls += 1
        phase = "near"
        source = "accepted_plan"
        if self._stop_at is not None and n >= self._stop_at:
            phase = "policy_stop"
            source = "policy_stop"
            self.timed_stop_reason = self._stop_reason
        elif self._done_at is not None and n >= self._done_at:
            phase = "done"
            source = "hold"
        # S2：已接纳/计划步必须交付正式只读执行目标（结果字段严格访问，
        # 不再允许 Runner 用 getattr 默认值把缺字段当 None）；无计划来源
        # （policy_stop 等）显式交付 None。
        execution_target = (
            None
            if source in {"startup_hold", "policy_stop", "planner_failure"}
            else ExecutionTarget(
                k_hit=7,
                p_hit=np.array([0.40, 0.20, 0.80], dtype=np.float64),
                n_des=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            )
        )
        return SimpleNamespace(
            phase=phase,
            control_source=source,
            plan_id=n + 1,
            accepted_buffer_index=0,
            u_cmd=np.full(_NU, 0.01),
            info={},
            execution_target=execution_target,
        )

    def stop(self) -> None:
        self.stopped = True

    def diagnostic_snapshot(self) -> dict[str, Any]:
        return {"step_calls": self.step_calls}


def _make_runner(
    executor: Any,
    *,
    safety: _FakeSafety | None = None,
    perception: _FakePerception | None = None,
) -> tuple[EpisodeRunner, _FakeSafety]:
    """构造真实 ``EpisodeRunner``（mpc=None，由 run_timed 接管/安装首输入）与安全替身。"""
    safety_view = safety or _FakeSafety()
    runner = EpisodeRunner(
        mpc=None,
        perception=perception or _FakePerception(),
        safety=safety_view,
        executor=executor,
    )
    return runner, safety_view


def _initial_response(
    *,
    controller: Any,
    result: PlanResult | None,
    outcome: str = "ok",
    release_runtime_s: float | None = 0.0,
    error: str | None = None,
    target: Any = None,
) -> InitialResponse:
    """构造真实 ``InitialResponse``（首响应整包）。"""
    if target is None:
        target = SimpleNamespace(
            hit_info=object(), initial_hitting_tube=None
        )
    return InitialResponse(
        target=target,
        mpc=controller,
        request=SimpleNamespace(),
        result=result,
        outcome=outcome,
        release_runtime_s=release_runtime_s,
        error=error,
        preparation_wall_s=0.0,
    )


def _timing(
    *,
    prepare_wait_s: float | None,
    first_response_delay_s: float | None,
    delays: tuple[float, ...] = (0.0,),
    exhaustion_policy: str = "stop",
) -> TimingExperimentSpec:
    return TimingExperimentSpec(
        prepare_wait_s=prepare_wait_s,
        first_response_delay_s=first_response_delay_s,
        replan_delay_cycle_s=tuple(delays),
        exhaustion_policy=exhaustion_policy,
    )


# ──────────────────────────────────────────────────────────────────────
# R1-01 真实球初态（plan.md §2.1 / review R1-01）
# ──────────────────────────────────────────────────────────────────────


def test_real_ball_initial_state_reaches_live_world_history_and_planner() -> None:
    """真实球初态必须写入 live 执行世界、球历史首帧与规划输入（同源）。

    期望语义来自 plan.md §2.1 与 review R1-01：唯一一次初始 reset 后、物理
    推进前安装权威 ``p0_real/v0_real``；``prepare_initial_response`` 的规划
    输入必须使用 ``p0_real/v0_real``（而不是未扰动的名义 ``world.p0/v0``）。
    """
    config = _make_r1d_config()
    ball_pos = np.array([2.5, -1.0, 3.0])
    ball_vel = np.array([-1.0, 0.5, -0.2])
    world = prepare_episode_world(
        config,
        ball_initial_state=(ball_pos, ball_vel),
        ball_speed_perturb_pct=10.0,
    )

    # 扰动让真实初态与名义初态明确不同，防止“恰好相等”掩盖错误。
    assert not np.allclose(world.p0_real, world.p0), (
        "测试前置失败：球速扰动应使 p0_real != p0（plan.md §2.1）"
    )

    live_pos, live_vel = world.execution.get_ball_state()
    assert np.allclose(live_pos, world.p0_real), (
        "R1-01（review R1-01 / plan.md §2.1）：prepare_episode_world 之后的 "
        f"live 球位置必须等于 p0_real={world.p0_real.tolist()}，实际 "
        f"{np.asarray(live_pos).tolist()}；timed 回合 reset_env=False，"
        "live 球态不得停留在模型默认值上。"
    )
    assert np.allclose(live_vel, world.v0_real), (
        "R1-01（review R1-01）：live 球速度必须等于 v0_real="
        f"{world.v0_real.tolist()}，实际 {np.asarray(live_vel).tolist()}。"
    )

    captured: dict[str, np.ndarray] = {}

    class _CapturingController:
        def begin_deferred_start(
            self,
            pos: np.ndarray,
            vel: np.ndarray,
            arm_state: np.ndarray,
        ) -> SimpleNamespace:
            del arm_state
            captured["pos"] = np.asarray(pos, dtype=float).copy()
            captured["vel"] = np.asarray(vel, dtype=float).copy()
            return SimpleNamespace()

        def solve_deferred_start(self, request: Any) -> PlanResult:
            del request
            return _timed_result(length=0, k_hit_new=15)

    response = prepare_initial_response(
        world,
        target_preparer=lambda w: SimpleNamespace(
            hit_info=object(), initial_hitting_tube=None
        ),
        controller_factory=lambda w, t: _CapturingController(),
        delay_s=0.0,
    )
    assert response.outcome == "ok", (
        "测试前置失败：首响应应为 ok；" f"实际 outcome={response.outcome!r}"
    )
    assert np.allclose(captured["pos"], world.p0_real), (
        "R1-01（review R1-01 / plan.md §2.2）：首计划规划输入球位置必须使用 "
        f"p0_real={world.p0_real.tolist()}，实际 {captured['pos'].tolist()}；"
        "当前实现使用了名义 world.p0，会让规划与真实物理世界不同源。"
    )
    assert np.allclose(captured["vel"], world.v0_real), (
        "R1-01（review R1-01）：首计划规划输入球速度必须使用 v0_real="
        f"{world.v0_real.tolist()}，实际 {captured['vel'].tolist()}。"
    )

    # 球历史首帧（timed 世界种子）同样必须与 p0_real/v0_real 同源。
    timed = assemble_timed_world(world)
    sim_component = timed.sim_component
    assert np.allclose(sim_component.ball_pos_history[0], world.p0_real), (
        "R1-01：timed 世界球历史首帧必须等于 p0_real（R07 同源契约）。"
    )
    assert np.allclose(sim_component.ball_vel_history[0], world.v0_real), (
        "R1-01：timed 世界球速度历史首帧必须等于 v0_real（R07 同源契约）。"
    )


# ──────────────────────────────────────────────────────────────────────
# R1-02 首响应表（plan.md §2.2/§3.2 / review R1-02）
# ──────────────────────────────────────────────────────────────────────


def test_finite_wait_unbounded_first_delay_serves_but_does_not_crash() -> None:
    """有限 W + D0=None：W 发球，不得在发球后抛 RuntimeError（R1-02）。

    期望语义来自 plan.md §2.2/§3.2：``D0=None`` 表示首响应永不交付，只允许
    有限 W；发球应在 W 发生，之后按无计划等待到原规划截止
    （``no_usable_initial_plan``）再做受检观察。
    """
    controller = _make_timed_controller(
        total_horizon=100, exhaustion_policy="stop"
    )
    response = _initial_response(
        controller=controller,
        result=_timed_result(length=60, k_hit_new=40),
        outcome="ok",
        release_runtime_s=None,
    )
    executor = _FakeExecutor()
    runner, safety = _make_runner(executor)
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=None, delays=(0.0,)
    )

    try:
        metrics = runner.run_timed(
            response=response,
            timing=timing,
            serve_runtime_s=0.0,
            observation_steps=10,
            main_cutoff_step=100,
            dt=_DT,
            max_steps=10,
            plan_deadline_step=4,
        )
    except RuntimeError as exc:  # pragma: no cover - RED 基线走这里
        pytest.fail(
            "R1-02（review R1-02 / plan.md §2.2）：有限 W + D0=None 必须在 "
            f"W 发球并继续无计划观察，不得抛错；实际抛出 RuntimeError: {exc}"
        )

    assert metrics["served"] is True, (
        "R1-02：有限 W + D0=None 仍应在 W 发球（served=True）；"
        f"实际 {metrics['served']!r}"
    )
    assert float(metrics["serve_runtime_s"]) == pytest.approx(0.0), (
        "R1-02：发球时刻应为 W=0.0（plan.md §2.2 首响应表）。"
    )
    assert metrics["total_steps"] > 0, (
        "R1-02：有限 W 发球后必须推进真实观察步，不能整回合零动作结束；"
        f"实际 total_steps={metrics['total_steps']!r}"
    )
    assert executor.calls, (
        "R1-02：发球后的物理观察必须真实执行控制，不得直接空结束。"
    )
    assert safety.windows, "R1-02：timed 观察每步必须设置有限恢复窗口。"


def test_unbounded_wait_serves_only_after_first_response_ready() -> None:
    """W=None + 有限 D0：结果就绪（D0）才发球（R1-02 首响应表）。"""
    controller = _make_timed_controller(
        total_horizon=100, exhaustion_policy="stop"
    )
    result = _timed_result(length=60, k_hit_new=40)
    result.timing = PlanTiming(
        request_id=0,
        submitted_runtime_s=0.0,
        ready_runtime_s=0.02,
        origin_step=0,
    )
    response = _initial_response(
        controller=controller,
        result=result,
        outcome="ok",
        release_runtime_s=0.02,
    )
    executor = _FakeExecutor()
    runner, _ = _make_runner(executor)
    timing = _timing(
        prepare_wait_s=None, first_response_delay_s=0.02, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=None,
        observation_steps=10,
        main_cutoff_step=100,
        dt=_DT,
        max_steps=10,
        plan_deadline_step=100,
    )

    assert metrics["served"] is True, (
        "R1-02：W=None 时首响应就绪必须发球；"
        f"实际 served={metrics['served']!r}"
    )
    assert float(metrics["serve_runtime_s"]) == pytest.approx(0.02), (
        "R1-02：W=None 时发球时刻应为首响应就绪时刻 D0=0.02；"
        f"实际 {metrics['serve_runtime_s']!r}"
    )
    assert metrics["release_physical_step"] == 0, (
        "R1-02：W=None 时结果就绪即发球，释放物理步应为 0；"
        f"实际 {metrics['release_physical_step']!r}"
    )
    assert controller._timed_has_accepted_plan is True, (
        "R1-02：就绪的首响应必须被真实接纳，控制器 timed 计划标志应为 True。"
    )
    first_trace = metrics["timed_control_trace"][0]
    assert first_trace["physical_step"] == 0, (
        "R1-03：发球后第一个控制边界必须从物理步 0 开始（plan.md §2.2）。"
    )
    assert first_trace["control_source"] == "accepted_plan", (
        "R1-02：发球后首步应执行已接纳计划；"
        f"实际 {first_trace['control_source']!r}"
    )


def test_unbounded_wait_plain_rejection_ends_unserved() -> None:
    """W=None + 普通拒绝（空前缀）：未发球以 no_usable_initial_plan 结束。"""
    controller = _make_timed_controller(
        total_horizon=100, exhaustion_policy="stop"
    )
    response = _initial_response(
        controller=controller,
        result=_timed_result(length=0, k_hit_new=15),
        outcome="ok",
        release_runtime_s=0.0,
    )
    executor = _FakeExecutor()
    runner, safety = _make_runner(executor)
    timing = _timing(
        prepare_wait_s=None, first_response_delay_s=0.0, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=None,
        observation_steps=6,
        main_cutoff_step=100,
        dt=_DT,
        max_steps=6,
        plan_deadline_step=100,
    )

    assert metrics["served"] is False, (
        "R1-02（review R1-02 / plan.md §3.2 情况②）：W=None 且首响应仅普通"
        f"拒绝时必须未发球结束；实际 served={metrics['served']!r}"
    )
    assert metrics["total_steps"] == 0, (
        "R1-02：未发球结束不得推进任何物理步；"
        f"实际 total_steps={metrics['total_steps']!r}"
    )
    assert executor.calls == [], (
        "R1-02：未发球结束不得执行任何控制；"
        f"实际 calls={executor.calls!r}"
    )
    assert metrics["stop_reason"] == "no_usable_initial_plan", (
        "R1-02（review R1-02）：W=None + 普通拒绝应记录 no_usable_initial_plan，"
        f"不得误记为 planner_error；实际 {metrics['stop_reason']!r}"
    )
    assert not safety.windows, (
        "R1-02：未发球结束不应进入制动观察（无恢复窗口）。"
    )


def test_finite_release_unreachable_is_latched_after_serve() -> None:
    """有限 W 且首响应 unreachable：发球后在可见时刻锁存并受检观察。"""
    executor = _FakeExecutor()
    runner, _ = _make_runner(executor)
    target = SimpleNamespace(hit_info=None, initial_hitting_tube=None)
    response = InitialResponse(
        target=target,
        mpc=None,
        request=None,
        result=None,
        outcome="unreachable",
        release_runtime_s=0.0,
        error="target_unreachable",
        preparation_wall_s=0.0,
    )
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=6,
        main_cutoff_step=100,
        dt=_DT,
        max_steps=6,
        plan_deadline_step=2,
    )

    assert metrics["served"] is True, (
        "R1-02（review R1-02 / plan.md §3.2 情况③）：有限 W 时首响应 "
        f"unreachable 仍应发球；实际 served={metrics['served']!r}"
    )
    assert metrics["stop_reason"] == "unreachable", (
        "R1-02（review R1-02）：首响应 unreachable 必须在可见时刻锁存并作为"
        "停止原因，不得退化为 no_usable_initial_plan 重试语义；"
        f"实际 stop_reason={metrics['stop_reason']!r}"
    )
    sources = [call["source"] for call in executor.calls]
    assert sources and set(sources) == {"planner_failure"}, (
        "R1-02：锁存 unreachable 后应全程做 planner_failure 受检观察，不得"
        f"先做 startup_hold 重试；实际 sources={sources!r}"
    )
    assert all(
        item["phase"] == "policy_stop"
        for item in metrics["timed_control_trace"]
    ), (
        "R1-02：unreachable 锁存后的控制轨迹应全部为 policy_stop 观察步；"
        f"实际 {[i['phase'] for i in metrics['timed_control_trace']]!r}"
    )
    assert metrics["total_steps"] == 6, (
        "R1-02：受检观察应覆盖完整 6 步观察预算；"
        f"实际 total_steps={metrics['total_steps']!r}"
    )


# ──────────────────────────────────────────────────────────────────────
# R1-03 绝对物理步（plan.md §2.2 / review R1-03）
# ──────────────────────────────────────────────────────────────────────


def _track_controller_step(
    controller: MPCController,
) -> dict[str, list[Any]]:
    """包装真实 ``controller.step``：记录每次调用的 pre/post 计数与调度索引。"""
    records: dict[str, list[Any]] = {"steps": [], "submits": []}
    original_step = controller.step

    def _wrapped(
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        **kwargs: Any,
    ) -> Any:
        pre = int(controller._step_count)
        call_index = len(records["steps"])
        result = original_step(
            ball_pos, ball_vel, arm_state, **kwargs
        )
        records["steps"].append(
            {
                "pre": pre,
                "post": int(controller._step_count),
                "index": call_index,
                "physical_step": kwargs.get("physical_step"),
            }
        )
        return result

    controller.step = _wrapped  # type: ignore[method-assign]

    original_submit = controller._replan_mode.submit

    def _submit(request: PlanRequest) -> Any:
        records["submits"].append(
            {"request": request, "call_index": len(records["steps"])}
        )
        return original_submit(request)

    controller._replan_mode.submit = _submit  # type: ignore[method-assign]
    return records


def _assert_absolute_step_alignment(
    records: dict[str, list[Any]],
    *,
    first_physical_step: int,
    total_horizon: int,
    phase_label: str,
) -> None:
    """断言 _step_count 与真实物理步 n 对齐、接纳不回拨、请求 step=n。"""
    steps = records["steps"]
    assert steps, f"{phase_label}：runner 必须真实调用 MPCController.step。"
    last_count = -1
    for item in steps:
        expected = first_physical_step + item["index"]
        passed_step = item["physical_step"]
        assert passed_step is not None, (
            f"{phase_label}（review R1-03 / plan.md §2.2）：timed 回合每次调用 "
            "MPCController.step 必须显式传入本边界的真实物理步 n，"
            f"第 {item['index']} 次实际未传（None）。"
        )
        assert int(passed_step) == expected, (
            f"{phase_label}（review R1-03 / plan.md §2.2）：第 "
            f"{item['index']} 次真实 step 调用请求的物理步必须等于真实 n="
            f"{expected}，实际 {passed_step}。"
        )
        assert item["pre"] >= last_count, (
            f"{phase_label}（review R1-03 / plan.md §2.2）：接纳结果不得把 "
            f"_step_count 回拨（第 {item['index']} 次调用前 {item['pre']} < "
            f"上一次 {last_count}）。"
        )
        last_count = item["post"]
    for item in records["submits"]:
        request = item["request"]
        expected_step = first_physical_step + item["call_index"]
        assert int(request.step) == expected_step, (
            f"{phase_label}（review R1-03 / plan.md §2.2）：重规划请求 step "
            f"必须等于提交边界的真实物理步 n={expected_step}，实际 "
            f"{int(request.step)}。"
        )
        assert int(request.k_hit_current) >= 0, (
            f"{phase_label}（review R1-03）：重规划请求必须携带非负剩余求解"
            f"预算，实际 k_hit_current={int(request.k_hit_current)}。"
        )


def test_physical_step_alignment_when_first_response_late() -> None:
    """D0>W：首响应在发球后可见；此后每步 _step_count 与真实 n 对齐。"""
    controller = _make_timed_controller(
        replan_interval=5,
        total_horizon=100,
        exhaustion_policy="stop",
        delays=(0.03,),
    )
    result = _timed_result(length=60, k_hit_new=40)
    result.timing = PlanTiming(
        request_id=0,
        submitted_runtime_s=0.0,
        ready_runtime_s=0.02,
        origin_step=0,
    )
    response = _initial_response(
        controller=controller,
        result=result,
        outcome="ok",
        release_runtime_s=0.02,
    )
    executor = _FakeExecutor()
    runner, _ = _make_runner(executor)
    records = _track_controller_step(controller)
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.02, delays=(0.03,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=20,
        main_cutoff_step=100,
        dt=_DT,
        max_steps=20,
        plan_deadline_step=100,
    )

    assert metrics["release_physical_step"] == 4, (
        "R1-03 前置：D0=0.02 / dt=0.005 时首响应应在发球后第 4 步可见；"
        f"实际 {metrics['release_physical_step']!r}"
    )
    _assert_absolute_step_alignment(
        records,
        first_physical_step=4,
        total_horizon=100,
        phase_label="R1-03 D0>W",
    )
    assert int(controller.timed_deadline_step) == 100, (
        "R1-03（review R1-03）：timed 求解期限不得被延长，应保持 "
        f"total_horizon=100；实际 {controller.timed_deadline_step!r}"
    )
    assert int(controller.timed_main_cutoff_step) == 100, (
        "R1-03（review R1-03）：主控制截止不得被延长，应保持 100；"
        f"实际 {controller.timed_main_cutoff_step!r}"
    )
    assert int(controller._mpc_horizon) == 100, (
        "R1-03（review R1-03）：_mpc_horizon 仍为原 total_horizon；"
        f"实际 {controller._mpc_horizon!r}"
    )


def test_physical_step_alignment_when_served_before_release() -> None:
    """W>D0：先接纳首响应再发球；发球后每步 _step_count 与真实 n 对齐。"""
    controller = _make_timed_controller(
        replan_interval=5,
        total_horizon=100,
        exhaustion_policy="stop",
        delays=(0.03,),
    )
    result = _timed_result(length=60, k_hit_new=40)
    result.timing = PlanTiming(
        request_id=0,
        submitted_runtime_s=0.0,
        ready_runtime_s=0.0,
        origin_step=0,
    )
    response = _initial_response(
        controller=controller,
        result=result,
        outcome="ok",
        release_runtime_s=0.0,
    )
    executor = _FakeExecutor()
    runner, _ = _make_runner(executor)
    records = _track_controller_step(controller)
    timing = _timing(
        prepare_wait_s=0.04, first_response_delay_s=0.0, delays=(0.03,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.04,
        observation_steps=20,
        main_cutoff_step=100,
        dt=_DT,
        max_steps=20,
        plan_deadline_step=100,
    )

    assert metrics["served"] is True, (
        "R1-03 前置：W=0.04 时回合必须发球。"
    )
    assert metrics["release_physical_step"] == 0, (
        "R1-03 前置：W>D0 时首响应应在发球前可见（物理步 0）；"
        f"实际 {metrics['release_physical_step']!r}"
    )
    _assert_absolute_step_alignment(
        records,
        first_physical_step=0,
        total_horizon=100,
        phase_label="R1-03 W>D0",
    )
    assert int(controller.timed_deadline_step) == 100, (
        "R1-03：timed 求解期限不得被延长；"
        f"实际 {controller.timed_deadline_step!r}"
    )


# ──────────────────────────────────────────────────────────────────────
# R1-04 可见结果优先（plan.md §2.2 / §3.2 / review R1-04）
# ──────────────────────────────────────────────────────────────────────


def test_zero_delay_replan_consumed_before_buffer_exhaustion() -> None:
    """零延迟重规划在旧缓冲耗尽边界就绪时必须先消费（不得先 policy_stop）。"""
    controller = _make_timed_controller(
        replan_interval=5,
        total_horizon=100,
        exhaustion_policy="stop",
        delays=(0.0,),
    )
    result = _timed_result(length=5, k_hit_new=15)
    response = _initial_response(
        controller=controller,
        result=result,
        outcome="ok",
        release_runtime_s=0.0,
    )
    executor = _FakeExecutor()
    runner, _ = _make_runner(executor)
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=10,
        main_cutoff_step=10,
        dt=_DT,
        max_steps=10,
        plan_deadline_step=10,
    )

    trace = metrics["timed_control_trace"]
    assert not any(
        item["control_source"] == "policy_stop" for item in trace
    ), (
        "R1-04（review R1-04 / plan.md §2.2 首响应表）：缓冲耗尽边界已就绪的"
        "零延迟重规划必须先被消费，不能先报 policy_stop；"
        f"实际 trace={[(i['physical_step'], i['control_source']) for i in trace]!r}"
    )
    # R2-11：控制器未返回 done 时，观察窗口结束不得逼成 mpc_done；
    # 本用例只锁定“齐备结果先于旧缓冲耗尽被消费”（trace 全 accepted_plan）。
    assert metrics["stop_reason"] == "max_steps"
    assert metrics["mpc_done"] is False
    assert all(item["phase"] == "near" for item in trace), (
        "R1-04：消费新结果后本回合控制相位应保持 near；"
        f"实际 {[i['phase'] for i in trace]!r}"
    )
    assert metrics["total_steps"] == 10 and metrics["observation_complete"], (
        "R1-04：完整观察预算应为 10 步且 observation_complete=True；"
        f"实际 total={metrics['total_steps']!r} "
        f"complete={metrics['observation_complete']!r}"
    )
    assert controller._timed_stop_reason is None, (
        "R1-04：可见结果被正确消费时不得锁存 policy stop；"
        f"实际 {controller._timed_stop_reason!r}"
    )


def test_visible_error_not_masked_by_follow_through() -> None:
    """随挥阶段可见的规划 error 必须立即停止尝试（不得被 follow_through 掩盖）。"""
    error_result = _timed_result(
        length=0,
        k_hit_new=0,
        solver_ok=False,
        outcome="error",
        generation=0,
        request_step=1,
        failure_reason="planner_error",
        error="boom",
    )
    controller = _make_timed_controller(
        replan_interval=5,
        total_horizon=100,
        exhaustion_policy="stop",
        delays=(0.0,),
        replan_fn=lambda request: error_result,
        follow_through=_make_follow_through_stub(should_trigger=True),
    )
    first_result = _timed_result(length=20, k_hit_new=1)
    response = _initial_response(
        controller=controller,
        result=first_result,
        outcome="ok",
        release_runtime_s=0.0,
    )
    executor = _FakeExecutor()
    runner, _ = _make_runner(executor)

    original_step = controller.step
    state = {"calls": 0}

    def _wrapped(
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        **kwargs: Any,
    ) -> Any:
        result = original_step(ball_pos, ball_vel, arm_state, **kwargs)
        state["calls"] += 1
        if state["calls"] == 1:
            request = PlanRequest(
                x_current=np.asarray(arm_state, dtype=float).copy(),
                ball_pos=np.asarray(ball_pos, dtype=float).copy(),
                ball_vel=np.asarray(ball_vel, dtype=float).copy(),
                step=1,
                k_hit_current=1,
                U_prev=np.zeros((0, _NU)),
                p_hit_current=np.asarray(ball_pos, dtype=float).copy(),
                v_hit_desired=np.asarray(
                    controller._v_hit_desired, dtype=float
                ).copy(),
                n_des_current=np.asarray(
                    controller._n_des, dtype=float
                ).copy(),
                d_hat=np.asarray(controller._d_hat, dtype=float).copy(),
                is_first_plan=False,
                generation=0,
            )
            controller._replan_mode.submit(request)
        return result

    controller.step = _wrapped  # type: ignore[method-assign]

    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=10,
        main_cutoff_step=10,
        dt=_DT,
        max_steps=10,
        plan_deadline_step=10,
    )

    trace = metrics["timed_control_trace"]
    # R2-02 恢复真实随挥后，error 可见之前的边界允许原策略先触发随挥；
    # 但 error 一旦可见（本用例在 step 0 提交、边界 1 可见），所有阶段
    # 都必须立即停止尝试，不得继续 follow_through。
    follow_steps = [
        item["physical_step"]
        for item in trace
        if item["control_source"] == "follow_through"
    ]
    assert all(step == 0 for step in follow_steps), (
        "R1-04（review R1-04 / plan.md §2.3）：当前代可见的规划 error 必须在"
        "所有阶段（含随挥）立即停止尝试，不能继续 follow_through；"
        f"实际 trace={[(i['physical_step'], i['control_source']) for i in trace]!r}"
    )
    assert metrics["stop_reason"] == "planner_error", (
        "R1-04（review R1-04）：可见 error 应报告 planner_error；"
        f"实际 stop_reason={metrics['stop_reason']!r}"
    )
    assert controller._planning_failed is True, (
        "R1-04：可见 error 必须锁存控制器规划失败状态"
        "（planning_failed=True）。"
    )
    assert controller._done is True, (
        "R1-04：可见 error 被消费后控制器应进入 done 终态。"
    )


# ──────────────────────────────────────────────────────────────────────
# R1-05 请求号与去重（plan.md §2.2 / review R1-05）
# ──────────────────────────────────────────────────────────────────────


def test_duplicate_accept_does_not_reinstall() -> None:
    """同一相代的结果重复接纳必须被拒绝，不得重复安装（R1-05）。"""
    controller = _make_timed_controller(total_horizon=100)
    controller.activate_timed_serving(0.0, physical_step=0)
    result = _timed_result(length=20, k_hit_new=15)

    first_status = controller.accept_timed_result(result, physical_step=0)
    assert first_status == "applied", (
        "R1-05 前置：首个结果应被接纳；" f"实际 {first_status!r}"
    )
    ball = np.array([0.0, 1.0, 0.0])
    ball_vel = np.array([0.0, -3.0, 0.0])
    arm = _arm_state()
    controller.step(ball, ball_vel, arm, physical_step=1)
    controller.step(ball, ball_vel, arm, physical_step=2)

    buffer_before = controller._U_buffer.copy()
    idx_before = int(controller._buffer_idx)
    plan_counter_before = int(controller._plan_id_counter)
    step_count_before = int(controller._step_count)
    k_hit_before = int(controller._k_hit)
    assert idx_before > 0, (
        "R1-05 前置：应先消费若干已安装控制，使 buffer 索引非 0。"
    )

    second_status = controller.accept_timed_result(result, physical_step=0)
    assert second_status == "ignored", (
        "R1-05（review R1-05 / plan.md §2.2）：同一回合同一 result 重复接纳必须"
        f"被去重为 ignored，实际 {second_status!r}。"
    )
    assert int(controller._buffer_idx) == idx_before, (
        "R1-05：重复接纳不得重置活动缓冲索引；"
        f"期望 {idx_before}，实际 {controller._buffer_idx}"
    )
    assert np.array_equal(controller._U_buffer, buffer_before), (
        "R1-05：重复接纳不得改写活动控制缓冲。"
    )
    assert int(controller._plan_id_counter) == plan_counter_before, (
        "R1-05：重复接纳不得新增计划尝试证据；"
        f"期望 {plan_counter_before}，实际 {controller._plan_id_counter}"
    )
    assert int(controller._step_count) == step_count_before, (
        "R1-05（review R1-05）：重复接纳不得改写绝对物理步计数；"
        f"期望 {step_count_before}，实际 {controller._step_count}"
    )
    assert int(controller._k_hit) == k_hit_before, (
        "R1-05：重复接纳不得改写击球倒计时；"
        f"期望 {k_hit_before}，实际 {controller._k_hit}"
    )


def test_request_ids_unique_and_reserved_first_response() -> None:
    """同回合 request_id 从 0 起唯一递增；首响应占 0，重规划从 1 起（R1-05）。"""
    controller = _make_timed_controller(total_horizon=100)
    controller._episode_started = False
    controller._sync_replan_fn = lambda request: _timed_result(
        request_step=request.step,
        generation=request.generation,
        length=20,
        k_hit_new=15,
    )
    spec = TimingExperimentSpec(
        prepare_wait_s=0.0,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="stop",
    )
    controller.configure_timed_mode(spec)
    controller.activate_timed_serving(0.0, physical_step=0)
    first = _timed_result(length=20, k_hit_new=15)
    assert (
        controller.accept_timed_result(first, physical_step=0) == "applied"
    ), "R1-05 前置：首响应应被接纳。"

    ball = np.array([0.0, 1.0, 0.0])
    ball_vel = np.array([0.0, -3.0, 0.0])
    arm = _arm_state()
    for physical_step in range(11):
        controller.step(
            ball, ball_vel, arm, physical_step=physical_step,
        )

    log = controller._replan_mode.request_log
    submit_ids = [
        int(entry["request_id"])
        for entry in log
        if entry.get("event") == "submit"
    ]
    submit_steps = [
        int(entry["request_step"])
        for entry in log
        if entry.get("event") == "submit"
    ]
    assert submit_ids, "R1-05 前置：应至少发生一次重规划提交。"
    assert submit_ids[0] == 1, (
        "R1-05（review R1-05 / plan.md §2.2）：首响应已占用 request_id=0，"
        f"后续重规划的请求号必须从 1 起；实际 {submit_ids!r}"
    )
    assert submit_ids == list(range(1, len(submit_ids) + 1)), (
        "R1-05：同一回合请求号必须唯一且连续递增；"
        f"实际 {submit_ids!r}"
    )
    assert submit_steps == [5, 10][: len(submit_steps)], (
        "R1-03/R1-05：重规划请求 step 必须等于提交边界的真实物理步；"
        f"实际 {submit_steps!r}"
    )


# ──────────────────────────────────────────────────────────────────────
# R1-07 停止优先（plan.md §2.3 / §3.3 / review R1-07）
# ──────────────────────────────────────────────────────────────────────


def test_initial_execution_stop_prevents_serving() -> None:
    """初始执行锁存时零动作未发球（R1-07 / ST-02）。"""
    executor = _FakeExecutor(initial_stop_reason="observed_forbidden_contact")
    mpc = _FakeMpc()
    response = _initial_response(
        controller=mpc, result=SimpleNamespace(), outcome="ok"
    )
    runner, _safety = _make_runner(executor)
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=2,
        dt=_DT,
        max_steps=4,
        plan_deadline_step=2,
    )

    assert metrics["served"] is False, (
        "R1-07（review R1-07 / plan.md §2.3）：初始执行禁止接触锁存必须阻止"
        f"发球；实际 served={metrics['served']!r}"
    )
    assert metrics["total_steps"] == 0, (
        "R1-07：初始安全锁存时不得执行任何物理步；"
        f"实际 total_steps={metrics['total_steps']!r}"
    )
    assert metrics["safe_steps"] == 0, (
        "R1-07：初始安全锁存时不得把违例帧计为安全步；"
        f"实际 safe_steps={metrics['safe_steps']!r}"
    )
    assert executor.calls == [], (
        "R1-07：初始安全锁存时不得执行任何控制；"
        f"实际 calls={executor.calls!r}"
    )
    assert metrics["stop_reason"] == "execution_stop", (
        "R1-07（review R1-07）：初始执行锁存的停止原因必须是 execution_stop；"
        f"实际 {metrics['stop_reason']!r}"
    )


def test_stop_latch_frame_counts_total_not_safe() -> None:
    """执行锁存的违例帧计 total 不计 safe_steps（R1-07 / ST-02）。"""
    executor = _FakeExecutor(latch_on_execute=True)
    mpc = _FakeMpc()
    response = _initial_response(
        controller=mpc, result=SimpleNamespace(), outcome="ok"
    )
    runner, _ = _make_runner(executor)
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=2,
        dt=_DT,
        max_steps=4,
        plan_deadline_step=2,
    )

    assert metrics["total_steps"] == 1, (
        "R1-07：violation 发生在第 1 个真实执行步后，total_steps 应为 1；"
        f"实际 {metrics['total_steps']!r}"
    )
    assert metrics["safe_steps"] == 0, (
        "R1-07（review R1-07 / ST-02）：违例帧计入 total_steps 但不得计入 "
        f"safe_steps；实际 safe_steps={metrics['safe_steps']!r}"
    )
    assert metrics["stop_reason"] == "execution_stop", (
        "R1-07：执行锁存应停止回合并报告 execution_stop；"
        f"实际 {metrics['stop_reason']!r}"
    )
    assert (
        metrics.get("execution_stop_reason")
        == "observed_forbidden_contact"
    ), (
        "R1-07：必须保留结构化执行停止原因；"
        f"实际 {metrics.get('execution_stop_reason')!r}"
    )


def test_hard_execution_stop_outranks_cancellation() -> None:
    """硬安全停止优先于取消，同时保留取消事实（R1-07 停止优先）。"""
    token = CancelToken()
    executor = _FakeExecutor(
        latch_on_execute=True, cancel_on_latch=token
    )
    mpc = _FakeMpc()
    response = _initial_response(
        controller=mpc, result=SimpleNamespace(), outcome="ok"
    )
    runner, _ = _make_runner(executor)
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.0,)
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=2,
        dt=_DT,
        max_steps=4,
        plan_deadline_step=2,
        cancellation=token,
    )

    assert metrics["stop_reason"] == "execution_stop", (
        "R1-07（review R1-07 / plan.md §2.3）：执行硬安全停止原因必须优先于"
        "同边界取消（run() 终止优先级 execution_stop > unsafe > cancelled）；"
        f"实际 stop_reason={metrics['stop_reason']!r}"
    )
    assert token.is_cancelled() is True, (
        "R1-07：执行帧内请求的取消事实必须保留在取消令牌上，"
        "不得因为同一帧出现硬安全停止而被抹除。"
    )
    assert (
        metrics.get("execution_stop_reason")
        == "observed_forbidden_contact"
    ), (
        "R1-07：硬安全停止的详细原因必须保留；"
        f"实际 {metrics.get('execution_stop_reason')!r}"
    )


# ──────────────────────────────────────────────────────────────────────
# R1-08 无目标回合证据（plan.md §2.4 / review R1-08）
# ──────────────────────────────────────────────────────────────────────


def test_unreachable_target_result_preserves_real_execution_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """served 但目标不可达：结果层必须保留真实执行证据（R1-08）。"""
    config = _make_r1d_config()
    # 目标准备在 timed 首响应路径上返回“不可达”（hit_info=None），避免真实
    # IK 规划开销；这不改变 runner/执行器/结果层的被测语义。
    monkeypatch.setattr(
        assembly_module,
        "prepare_episode_target",
        lambda world: SimpleNamespace(
            hit_info=None, initial_hitting_tube=None
        ),
    )
    protocol = EvaluationProtocol(
        total_steps=6,
        min_post_contact_steps=0,
        contact_deadline_step=4,
        settle_window_steps=1,
    )
    timing = TimingExperimentSpec(
        prepare_wait_s=0.0,
        first_response_delay_s=0.02,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="stop",
    )
    ball_pos = np.array([2.0, -0.5, 2.5])
    ball_vel = np.array([-1.6, 0.4, -0.3])

    result = run_v12_episode_impl(
        config,
        timing=timing,
        evaluation_protocol=protocol,
        ball_initial_state=(ball_pos, ball_vel),
    )

    metrics = result.metrics
    assert metrics["served"] is True, (
        "R1-08 前置：有限 W 且首响应不可达时仍应发球；"
        f"实际 served={metrics.get('served')!r}"
    )
    assert metrics["stop_reason"] == "unreachable", (
        "R1-08（review R1-08 / plan.md §2.4）：目标不可达必须以 unreachable "
        f"作为执行停止原因；实际 {metrics.get('stop_reason')!r}"
    )
    assert metrics["total_steps"] == 6, (
        "R1-08：不可达回合仍应保留真实观察步数；"
        f"实际 total_steps={metrics.get('total_steps')!r}"
    )
    assert metrics["safe_steps"] == 6, (
        "R1-08：不可达回合的真实安全步数必须保留；"
        f"实际 safe_steps={metrics.get('safe_steps')!r}"
    )
    trace = metrics.get("timed_control_trace") or []
    assert len(trace) == 6, (
        "R1-08（review R1-08）：必须保留完整控制来源轨迹（6 步），"
        f"实际 {len(trace)!r}"
    )

    assert metrics.get("timed_evidence_source") == "served_runtime", (
        "R1-08（review R1-08）：served 回合的证据来源必须标记为 "
        f"served_runtime；实际 {metrics.get('timed_evidence_source')!r}"
    )
    # R2-04 更正（追加不改旧事实）：旧断言把“跳过评价”当作正确验收是错误
    # 的——served 回合即使目标不可达也必须 finalize 安全证据并尝试原评分；
    # 只有评价确实采集/评分失败（显式记录失败原因）或超时/取消才允许无评分，
    # 且绝不允许把无目标当作“未发球”静默跳过。
    assert metrics.get("timed_evaluation_skipped_reason") is None, (
        "R2-04：served 不可达回合不得再用 target_unreachable 静默跳过评价；"
        f"实际 {metrics.get('timed_evaluation_skipped_reason')!r}"
    )
    if metrics.get("timed_evaluation_error"):
        assert result.evaluation is None, (
            "R2-04：评价失败时必须显式保留失败原因且不伪造评分；"
            f"实际 error={metrics.get('timed_evaluation_error')!r}"
        )
    else:
        assert result.evaluation is not None, (
            "R2-04：served 不可达回合必须照常采集原评价（未执行恢复≠跳过评价）"
        )
    trace_sources = [item["control_source"] for item in trace]
    assert set(trace_sources) <= {"startup_hold", "planner_failure"}, (
        "R1-08：无目标回合的控制来源必须来自真实等待/规划失败观察，"
        f"实际 {trace_sources!r}"
    )
    final_state = metrics.get("timed_final_state")
    assert final_state is not None and len(final_state) == 2 * _NQ, (
        "R1-08（review R1-08）：served 回合必须保留真实执行器末状态 "
        f"timed_final_state（2NQ 维），实际 {type(final_state)!r}"
    )
    report = result.timing_report or {}
    report_final = report.get("final_state") or {}
    assert report_final.get("q") is not None, (
        "R1-08：timing_report.final_state 必须保留真实末状态，"
        f"实际 {report_final!r}"
    )
    assert np.allclose(report_final["q"], np.asarray(final_state)[:_NQ]), (
        "R1-08：timing_report 末状态必须与真实执行器末状态一致。"
    )
    assert metrics.get("planner_error") is None, (
        "R1-08（review R1-08）：目标不可达不是 planner_error，不得捏造该字段；"
        f"实际 {metrics.get('planner_error')!r}"
    )
    assert (
        metrics.get("ball_unreachable") is True
        or metrics.get("unreachable") is True
    ), (
        "R1-08（review R1-08）：目标不可达事实必须保留在结果 metrics 中"
        "（ball_unreachable/unreachable），不得丢失。"
    )

# ──────────────────────────────────────────────────────────────────────
# R1-12：左臂显式拒绝 + 保持控制知识复用
# ──────────────────────────────────────────────────────────────────────


def test_explicit_timing_rejects_left_arm_before_assembly() -> None:
    """R1-12：左臂配置在准备/物理推进前显式拒绝（不恢复兼容）。

    期望语义来自 plan.md §1/§10 与 review R1-12：显式 timing 仅支持
    R1D 右臂；左臂击球不新增兼容路径，必须 fail-closed。
    """
    from src.sim.episode.execution import _validate_timed_options

    left_profile = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robots"
        / "r1d_left.yaml"
    )
    assert left_profile.is_file(), f"缺少左臂配置：{left_profile}"
    config = SimpleNamespace(
        robot_id="unitree_r1d",
        robot_profile_path=left_profile,
        mpc_config={},
    )
    with pytest.raises(ValueError, match="仅支持 R1D 右臂"):
        _validate_timed_options(
            config,
            timing=TimingExperimentSpec(
                prepare_wait_s=0.0,
                first_response_delay_s=0.0,
                replan_delay_cycle_s=(0.0,),
                exhaustion_policy="stop",
            ),
            dump_trajectory=None,
            physics_override=None,
            evaluation_protocol=EvaluationProtocol(),
            first_plan_flight=UNSET,
            always_collision=UNSET,
            ball_speed_perturb_pct=UNSET,
            fixed_direction=UNSET,
            hit_direction=UNSET,
            limits_config=UNSET,
            max_tcp=UNSET,
            terminal_exempt_steps=UNSET,
            dq_max_fraction=UNSET,
        )


def test_timed_braking_observation_hard_stop_not_overridden_by_cancellation() -> None:
    """R1-07：制动观察内硬安全停止优先于取消/超时，取消事实并存保留。

    期望语义来自 review R1-07（末尾安全的停止不得被取消/超时覆盖）：某帧
    执行锁存禁止接触的同时收到取消，最终 ``stop_reason`` 必须是
    ``execution_stop``，而 ``cancelled`` 作为并存事实为 True；该违例帧计
    total 不计 safe。
    """
    token = CancelToken()

    class _LateLatchExecutor(_FakeExecutor):
        """仅在制动观察（policy_stop 无计划执行）帧锁存 + 取消的替身。"""

        def __init__(self) -> None:
            super().__init__()
            self._armed = False

        def execute_unplanned(
            self,
            u: np.ndarray,
            *,
            control_source: str,
            physical_step: int,
        ) -> None:
            super().execute_unplanned(
                u,
                control_source=control_source,
                physical_step=physical_step,
            )
            if control_source == "policy_stop" and not self._armed:
                self._armed = True
                self._stop_reason = "observed_forbidden_contact"
                token.cancel()

    controller = _make_timed_controller(
        total_horizon=100, exhaustion_policy="stop"
    )
    response = _initial_response(
        controller=controller,
        result=_timed_result(length=1, k_hit_new=40),
        outcome="ok",
        release_runtime_s=0.0,
    )
    executor = _LateLatchExecutor()
    runner, safety = _make_runner(executor)
    timing = _timing(prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.0,))

    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=6,
        main_cutoff_step=100,
        dt=_DT,
        max_steps=6,
        plan_deadline_step=100,
        cancellation=token,
    )

    assert metrics["stop_reason"] == "execution_stop", (
        "R1-07：制动观察内硬安全停止是主因，不得被取消覆盖；"
        f"实际 {metrics['stop_reason']!r}"
    )
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["cancelled"] is True, (
        "R1-07：取消事实必须作为并存事实保留（cancelled=True）。"
    )
    assert metrics["total_steps"] == 2, (
        "R1-07：执行 1 步 planned + 1 步违例制动帧，违例帧计 total；"
        f"实际 {metrics['total_steps']!r}"
    )
    assert metrics["safe_steps"] == 1, (
        "R1-07：违例帧不得计入 safe_steps；"
        f"实际 {metrics['safe_steps']!r}"
    )
    assert safety.windows, "R1-07：制动观察每步必须设置有限恢复窗口。"

# ---------------------------------------------------------------------------
# R1-10：timing_report 单一权威视图（每请求事实/接触结论/哈希）
# ---------------------------------------------------------------------------
def _r1_10_request_log() -> list[dict]:
    """构造 mode 请求日志：request 1 已提交并消费。"""
    return [
        {
            "event": "submit",
            "request_id": 1,
            "request_step": 20,
            "is_first_plan": False,
            "generation": 0,
            "identity_sha256": "b" * 64,
            "submitted_runtime_s": 0.1,
            "ready_runtime_s": 0.1,
            "wall_time_s": 0.0,
        },
        {
            "event": "consumed",
            "request_id": 1,
            "request_step": 20,
            "generation": 0,
            "identity_sha256": "c" * 64,
            "submitted_runtime_s": 0.1,
            "ready_runtime_s": 0.1,
            "consumed_runtime_s": 0.1,
            "wall_time_s": 0.0,
        },
    ]


def _r1_10_report(
    evaluation: dict,
    *,
    observation_complete: bool = True,
) -> dict:
    """用最小事实构造 timing_report（不启动真实仿真）。"""
    from collections.abc import Mapping
    from types import SimpleNamespace

    from src.ilqt.plan_timing import TimingExperimentSpec
    from src.sim.episode.execution import (
        _build_timing_report,
        _export_timed_contact_facts,
        _timing_request_facts,
    )

    world = SimpleNamespace(
        dt=0.005, total_horizon=270, follow_through_steps=60,
    )
    timing = TimingExperimentSpec(
        prepare_wait_s=0.0,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    metrics = {
        "total_steps": 500,
        "sampling_complete": True,
        "observation_complete": observation_complete,
        "timed_control_trace": [
            {"physical_step": 0, "control_source": "accepted_plan",
             "phase": "near", "plan_id": 0},
        ],
        "timing_request_log": _r1_10_request_log(),
        "timing_diagnostics": {
            "controller": {
                "accepted_plans": 2,
                "rejected": 0,
                "rejected_by_reason": {},
                "timed_request_outcomes": {
                    "0": {"decision": "applied", "reject_reason": None,
                          "generation": 0, "physical_step": 0},
                    "1": {"decision": "applied", "reject_reason": None,
                          "generation": 0, "physical_step": 20},
                },
            },
        },
        "timing_events": {
            "schema": "r1d_timing_v1",
            "preparation_wall_s": 0.01,
        },
        # C3：报告只消费最终 metrics 的规范事实。
        "served": True,
        "serve_runtime_s": 0.0,
        "release_outcome": "applied",
        "release_runtime_s": 0.0,
        "timing_evaluation": evaluation,
    }
    metrics["timing_request_facts"] = _timing_request_facts(
        metrics["timing_request_log"], metrics["timing_diagnostics"],
    )
    # R2-03：模拟产品唯一同步点——评价采集前由最终安全证据把采样完整性
    # 写入 metrics 一次，接触事实导出只消费该最终事实。
    if isinstance(evaluation, Mapping):
        safety_evidence = evaluation.get("safety_evidence")
        if isinstance(safety_evidence, Mapping):
            final_sampling = safety_evidence.get("sampling_complete")
            if isinstance(final_sampling, bool):
                metrics["sampling_complete"] = final_sampling
    # R1-02：与真实编排一致，先在最终事实装配处生成采样/接触三态，
    # 报告只做纯投影。
    _export_timed_contact_facts(metrics, evaluation=evaluation)
    return _build_timing_report(
        metrics=metrics,
        timing=timing,
        world=world,
        observation_steps=500,
        main_cutoff_step=330,
        wall_time_s=1.0,
    )


def test_timing_report_request_facts_and_contact_outcome() -> None:
    """R1-10/R1-02：报告为最终事实纯投影（请求事实/哈希/接触三态）。

    三态规则：contact_success=True→qualified；无合格接触且完整观察 +
    最终采样完整→not_qualified；截断观察→unknown；无接触事实→unknown。
    """
    report = _r1_10_report(
        {
            "schema": "r1d_tuning_evaluation_v2",
            "status": "failed",
            "failure_reason": "safety_filter_stop_after_contact",
            "contact_success": True,
            "physical_hit_type": "active",
        }
    )
    assert report["contact_outcome"] == "qualified"
    assert report["sampling_complete"] is True
    assert report["effective_parameters"]["main_cutoff_step"] == 330
    requests = report["requests"]
    ids = {item.get("request_id") for item in requests}
    assert ids == {0, 1}
    for item in requests:
        for key in (
            "apply_decision", "reject_reason", "generation",
            "identity_sha256", "identity_hash", "wall_time_s",
        ):
            assert key in item, (key, item)
        assert item["apply_decision"] == "applied"
    facts = report["request_facts"]
    assert facts["accepted_plans"] == 2
    assert {item["request_id"] for item in facts["requests"]} == {0, 1}
    assert all(item["status"] == "applied" for item in facts["requests"])
    assert len(report["hashes"]["requests_sha256"]) == 64
    assert len(report["hashes"]["controls_sha256"]) == 64
    # R1-02：接触三态只来自最终 metrics 的既有事实装配。
    assert _r1_10_report({"contact_success": True})["contact_outcome"] == "qualified"
    assert (
        _r1_10_report({"contact_success": False}, observation_complete=True)[
            "contact_outcome"
        ]
        == "not_qualified"
    )
    assert (
        _r1_10_report({"contact_success": False}, observation_complete=False)[
            "contact_outcome"
        ]
        == "unknown"
    )
    assert (
        _r1_10_report({"physical_hit_type": "active"})["contact_outcome"]
        == "unknown"
    )


def test_r2_first_plan_rejection_retries_on_real_boundaries() -> None:
    """R2-01：首包普通拒绝后按真实物理边界重提，不得跳过 future ready。"""
    controller = _make_timed_controller(delays=(0.02,), total_horizon=100)
    response = _initial_response(
        controller=controller,
        result=_timed_result(length=0),
        release_runtime_s=0.0,
    )
    executor = _FakeExecutor()
    # R1-fix R1-01 / S2：ignored 只接管作规划服务、不安装首输入；最终恰一次
    # stop，首输入只在重提结果 applied 后安装一次（安装时已接纳计划）。
    # 注意：Runner 构造时捕获执行器安装入口，记录替身必须先于构造挂上。
    install_events: list[tuple[bool, bool]] = []
    original_install = executor.install_initial_hitting_tube

    def _recording_install(tube: Any) -> None:
        install_events.append(
            (
                bool(getattr(controller, "timed_has_accepted_plan", False)),
                tube is None,
            )
        )
        original_install(tube)

    executor.install_initial_hitting_tube = _recording_install  # type: ignore[method-assign]
    runner, _ = _make_runner(executor)
    stop_calls: list[int] = []
    original_stop = controller.stop

    def _counting_stop() -> None:
        stop_calls.append(1)
        original_stop()

    controller.stop = _counting_stop  # type: ignore[method-assign]
    metrics = runner.run_timed(
        response=response,
        timing=_timing(
            prepare_wait_s=0.0, first_response_delay_s=0.0, delays=(0.02,)
        ),
        serve_runtime_s=0.0,
        observation_steps=6,
        main_cutoff_step=100,
        plan_deadline_step=100,
        dt=_DT,
    )
    assert metrics["served"] is True
    submit_steps = [
        event["request_step"]
        for event in controller._replan_mode.request_log
        if event["event"] == "submit"
    ]
    # 每个真实控制边界至多提交一次，且第二个请求落在发球后第 5 个边界。
    assert submit_steps == [0, 5], submit_steps
    assert controller._replan_mode.clock == pytest.approx(0.025)
    assert controller._timed_has_accepted_plan is True
    # ignored 后仅接管作规划服务：最终恰好一次 stop；首输入恰好安装一次且
    # 发生在接纳之后（重提 applied）并携带显式 None，不是 ignored 阶段提前安装。
    assert stop_calls == [1]
    assert install_events == [(True, True)]
    assert runner._mpc is controller


def test_r2_first_solver_error_preserves_planning_failure() -> None:
    """R2-08：首求解 error 在未接管控制器时也必须保留规划失败事实。"""
    controller = _make_timed_controller(total_horizon=100)
    response = _initial_response(
        controller=controller,
        result=_timed_result(
            length=0,
            solver_ok=False,
            outcome="error",
            error="first_solver_failure",
        ),
    )
    executor = _FakeExecutor()
    runner, _ = _make_runner(executor)
    metrics = runner.run_timed(
        response=response,
        timing=_timing(prepare_wait_s=0.0, first_response_delay_s=0.0),
        serve_runtime_s=0.0,
        observation_steps=2,
        main_cutoff_step=100,
        plan_deadline_step=100,
        dt=_DT,
    )
    assert metrics["stop_reason"] == "planner_error"
    assert metrics["planning_failed"] is True
    assert metrics["planner_error"] == "first_solver_failure"


def test_r2_runner_phase_mapping_uses_real_control_sources() -> None:
    """R2-03：所有真实控制来源都必须映射为 ACTIVE（waiting/停止来源除外）。"""
    from src.ilqt.episode_runner import EpisodeRunner as _Runner

    map_phase = staticmethod(_Runner._timed_phase_for_source)
    for source in (
        "accepted_plan",
        "planned",
        "jt",
        "buffer_fallback",
        "follow_through",
        "degraded_plan",
    ):
        assert map_phase(source) == "active", source
    assert map_phase("startup_hold") == "waiting"
    assert map_phase("hold") == "waiting"
    assert map_phase("policy_stop") == "policy_stop"
    assert map_phase("planner_failure") == "planner_failure"


# ──────────────────────────────────────────────────────────────────────
# S7（F-02/F-03）：首响应准备异常/不可达的公开终态与 0 号来源
# ──────────────────────────────────────────────────────────────────────


def _f02_protocol() -> EvaluationProtocol:
    """S7 固定六步协议（与既有不可达回归同一形状）。"""
    return EvaluationProtocol(
        total_steps=6,
        min_post_contact_steps=0,
        contact_deadline_step=4,
        settle_window_steps=1,
    )


def _f02_ball() -> tuple[np.ndarray, np.ndarray]:
    """固定来球初态（与既有不可达回归同一输入，保证可复现）。"""
    return (
        np.array([2.0, -0.5, 2.5]),
        np.array([-1.6, 0.4, -0.3]),
    )


@pytest.mark.parametrize(
    "target_mode, prepare_wait_s, served",
    [
        ("error", None, False),
        ("unreachable", 0.0, True),
        ("unreachable", None, False),
        ("error", 0.0, True),
    ],
    ids=[
        "target_error_unserved",
        "target_unreachable_served",
        "target_unreachable_unserved",
        "target_error_served_w0",
    ],
)
def test_unserved_and_served_first_response_keep_real_preparation_facts(
    monkeypatch: pytest.MonkeyPatch,
    target_mode: str,
    prepare_wait_s: float | None,
    served: bool,
) -> None:
    """首响应真实准备链的 0 号来源与交付事实（F-02/F-03/R1-02/R1-03/R2-01）。

    一个矩阵覆盖四条仅在准备结果/服务状态上不同的真实路径，共用
    ``run_v12_episode_impl`` 公共入口：

    1. ``target_error_unserved``：W=None/D0=.02，Target 准备抛错——未发球
       0 步、planner_error、unreachable=False、恢复未尝试；
    2. ``target_unreachable_served``：W=0/D0=.02，Target 不可达但已交付并
       发球——served=True、total=6、不可达终态，0 号来源 visible 非空；
    3. ``target_unreachable_unserved``：W=None/D0=.02，Target 不可达——
       release 发生但未发球，仍是不可达回合；
    4. ``target_error_served_w0``：W=0/D0=.02，Target 准备抛错但已交付并
       发球——status=error、total=6、制动观察 trace 物理步 0..5（由旧
       W=0 error 独立用例合并而来，R2-01/R2-04）。

    四条路径都要求：0 号请求唯一且保留真实 visible 边界；不可达/拒绝从未
    安装前缀，apply/plan_id/安装哈希为空；delivery 嵌套字段与顶层一致；
    准备阶段事实（outcome/solver_called/wall/failed_phase/phases）真实。
    """
    from src.sim.artifacts.serialization import build_episode_payload

    config = _make_r1d_config()
    if target_mode == "error":

        def _raise_target(world: Any) -> Any:
            """注入真实 Target 准备 RuntimeError（不伪造 hit_info）。"""
            raise RuntimeError("f-02 target preparation error")

        monkeypatch.setattr(
            assembly_module, "prepare_episode_target", _raise_target
        )
    else:
        monkeypatch.setattr(
            assembly_module,
            "prepare_episode_target",
            lambda world: SimpleNamespace(
                hit_info=None, initial_hitting_tube=None
            ),
        )
    timing = _timing(
        prepare_wait_s=prepare_wait_s,
        first_response_delay_s=0.02,
        delays=(0.0,),
    )
    ball_pos, ball_vel = _f02_ball()
    result = run_v12_episode_impl(
        config,
        timing=timing,
        evaluation_protocol=_f02_protocol(),
        ball_initial_state=(ball_pos, ball_vel),
    )
    metrics = result.metrics
    payload = build_episode_payload(result)
    report = payload["timing_report"]

    assert metrics["served"] is served
    assert metrics.get("recovery_attempted") is False
    assert report["timed_stop"]["recovery_attempted"] is False
    if served:
        assert metrics["total_steps"] == 6
        if target_mode == "unreachable":
            # R2-01：W=0 已交付不可达的 serving 终态事实（error 分支语义不同）。
            assert metrics["safe_steps"] == 6
            assert metrics["completed_execute_calls"] == 6
            assert metrics["status"] == "ok"
            assert metrics["execution_outcome"] == "completed"
            assert metrics["failure_reason"] == "ball_unreachable"
            assert metrics.get("execution_stop_reason") is None
            assert report["execution"]["total_steps"] == 6
            assert report["execution"]["safe_steps"] == 6
            assert metrics["stop_reason"] == "unreachable"
            assert metrics["unreachable"] is True
            assert report["stop"]["reason"] == "unreachable"
    else:
        assert metrics["total_steps"] == 0
        assert metrics["safe_steps"] == 0
    requests = report["requests"]
    req0 = [item for item in requests if int(item["request_id"]) == 0]
    assert len(req0) == 1, f"0 号来源必须恰一条；实际 {requests!r}"
    source0 = req0[0]
    assert source0.get("is_first_plan") is True
    assert source0.get("visible_runtime_s") == pytest.approx(0.02)
    assert source0.get("decision") == "rejected"
    assert source0.get("apply_decision") == "rejected"
    # R2-01：未安装前缀时 apply 运行时同样必须为空（不伪造安装账本）。
    assert source0["apply_runtime_s"] is None
    assert source0["apply_step"] is None
    assert source0["plan_id"] is None
    assert source0["installed_source_hash"] is None
    # 交付边界：released 即有真实 visible；未发球时物理步为 0。
    assert source0.get("visible_physical_step") == (4 if served else 0)
    delivery = source0["delivery"]
    assert delivery["released"] is True
    assert delivery["served"] is served
    assert delivery["release_runtime_s"] == pytest.approx(0.02)
    # R1-03：未发球（W=None 直接释放）的交付物理步为 0；W=0 已发球
    # 不可达的发布边界由其虚拟 D0=.02/物理步 4 决定，不能被统一写死。
    assert delivery["release_physical_step"] == (0 if not served else 4)
    assert delivery["visible_runtime_s"] == pytest.approx(0.02)
    assert delivery["visible_physical_step"] == source0["visible_physical_step"]
    assert delivery["disposition"] == (
        "served" if served else "released_not_served"
    )
    # R2-01：交付结果必须投影真实 release outcome（error / unreachable）。
    assert delivery["release_outcome"] == (
        "error" if target_mode == "error" else "unreachable"
    )
    assert source0["solver_called"] is False
    assert source0["solver_wall_s"] is None
    assert source0["wall_source"] is None
    phases = {item["phase"]: item for item in source0["phases"]}
    assert tuple(phases) == _R201_PHASE_ORDER
    if target_mode == "error":
        assert metrics["status"] == "error"
        assert metrics["execution_outcome"] == "failed"
        assert metrics["failure_reason"] == "planner_error"
        assert metrics["stop_reason"] == "planner_error"
        assert metrics["execution_stop_reason"] == "planner_error"
        assert metrics["unreachable"] is False
        assert report["stop"]["reason"] == "planner_error"
        assert report["timed_stop"]["execution_stop_reason"] == "planner_error"
        assert source0["reject_reason"] == "planner_error"
        assert source0["preparation_outcome"] == "error"
        assert source0["preparation_error"].startswith("RuntimeError: ")
        assert isinstance(source0["preparation_wall_s"], float)
        assert source0["preparation_wall_s"] > 0.0
        assert source0["failed_phase"] == "target_preparation"
        assert phases["target_preparation"]["status"] == "error"
        assert isinstance(phases["target_preparation"]["wall_s"], float)
        assert phases["target_preparation"]["error"].startswith(
            "RuntimeError: "
        )
        for name in (
            "controller_creation",
            "first_request",
            "first_solve",
            "result_preparation",
        ):
            assert phases[name]["status"] == "not_started", name
            assert phases[name]["wall_s"] is None, name
            assert phases[name]["error"] is None, name
        if served:
            # R2-04：旧 W=0 error 独立用例并入后的 served 独有事实。
            assert metrics["safe_steps"] == 6
            assert metrics["completed_execute_calls"] == 6
            trace = metrics["timed_control_trace"]
            assert [int(item["physical_step"]) for item in trace] == (
                [0, 1, 2, 3, 4, 5]
            )
            assert [item["control_source"] for item in trace[:4]] == (
                ["startup_hold"] * 4
            )
            assert [item["control_source"] for item in trace[4:]] == (
                ["planner_failure"] * 2
            )
            # 0 号来源唯一：无 controller 时报告不得产生第二个请求号。
            request_ids = [
                int(item["request_id"]) for item in report["requests"]
            ]
            assert request_ids == [0], (
                f"W=0 未接管 controller 时 0 号来源必须唯一；实际 {request_ids!r}"
            )
        preparation = source0["preparation"]
        assert preparation is not None, "0 号来源必须携带真实准备链快照"
        assert preparation["outcome"] == "error"
        assert preparation["failed_phase"] == "target_preparation"
        assert preparation["solver_called"] is False
        assert preparation["solver_wall_s"] is None
        assert preparation["wall_source"] is None
        assert isinstance(preparation["preparation_wall_s"], float)
    else:
        # R1-03：未发球“已交付不可达”仍是真实不可达（不是规划错误）。
        assert metrics["unreachable"] is True
        assert metrics.get("ball_unreachable") is True
        assert metrics["failure_reason"] == "ball_unreachable"
        assert source0["reject_reason"] == "ball_unreachable"
        assert source0["preparation_outcome"] == "unreachable"
        assert source0["preparation_error"] == "target_unreachable"
        assert source0["failed_phase"] is None
        assert phases["target_preparation"]["status"] == "ok"
        assert phases["first_solve"]["status"] == "not_started"
        # R2-01：不可达交付（已发球/未发球）同样必须保留真实准备链快照。
        preparation = source0["preparation"]
        assert preparation["outcome"] == "unreachable"
        assert preparation["failed_phase"] is None
        assert preparation["solver_called"] is False
        assert preparation["solver_wall_s"] is None
        assert preparation["wall_source"] is None
        assert isinstance(preparation["preparation_wall_s"], float)


def test_r1_03_non_grid_visible_step_and_no_fabricated_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-03：非网格 D0=.012/dt=.005 的真实 visible 边界与无账本不伪造 apply。

    W=0 发球、D0=.012 不是 dt 整数倍：首个可见边界应为 .015/物理步 3。
    已交付 unreachable 从未安装前缀，apply/plan_id/安装哈希必须为空。
    """
    from src.sim.artifacts.serialization import build_episode_payload

    config = _make_r1d_config()
    monkeypatch.setattr(
        assembly_module,
        "prepare_episode_target",
        lambda world: SimpleNamespace(
            hit_info=None, initial_hitting_tube=None
        ),
    )
    timing = _timing(
        prepare_wait_s=0.0, first_response_delay_s=0.012, delays=(0.0,)
    )
    ball_pos, ball_vel = _f02_ball()
    result = run_v12_episode_impl(
        config,
        timing=timing,
        evaluation_protocol=_f02_protocol(),
        ball_initial_state=(ball_pos, ball_vel),
    )
    payload = build_episode_payload(result)
    report = payload["timing_report"]
    source0 = next(
        item
        for item in report["requests"]
        if int(item["request_id"]) == 0
    )
    assert source0["visible_runtime_s"] == pytest.approx(0.015)
    assert source0["visible_physical_step"] == 3
    assert source0["decision"] == "rejected"
    assert source0["reject_reason"] == "ball_unreachable"
    for key in (
        "apply_runtime_s",
        "apply_step",
        "plan_id",
        "installed_source_hash",
    ):
        assert source0[key] is None, f"无真实安装账本不得伪造 {key}: {source0!r}"


# ──────────────────────────────────────────────────────────────────────
# R2-01（review R2-01 / S7 缺口补齐）：真实首响应准备来源矩阵。
#
# 本段所有 0 号来源都来自真实 ``prepare_initial_response``（assembly）或
# 真实 ``run_v12_episode_impl`` 接线；不再手写 ``timing_snapshot`` 伪造
# solver_called/wall。阶段语义以准备链真实执行顺序为唯一权威。
# ──────────────────────────────────────────────────────────────────────

# 首响应准备链固定五阶段（assembly.FIRST_RESPONSE_PHASES 的公开语义）。
_R201_PHASE_ORDER = (
    "target_preparation",
    "controller_creation",
    "first_request",
    "first_solve",
    "result_preparation",
)

# 有限 D0：真实可见时刻 0.02（秒）。
_R201_D0 = 0.02


class _R201OkController:
    """首响应准备链最小 controller 替身：真实 begin/solve 接线，不做数值求解。

    只用于验证宿主/准备链的阶段顺序与事实记录；任何数值结果都不参与
    物理仿真（no_ball 渲染用例在发球前已结束）。
    """

    timed_generation = 0

    def __init__(self, *, request_step: int = 0) -> None:
        self.request_step = int(request_step)
        self.begin_calls = 0
        self.solve_calls = 0
        self.solved_requests: list[Any] = []
        self.stop_calls = 0

    def begin_deferred_start(
        self, pos: np.ndarray, vel: np.ndarray, arm_state: np.ndarray
    ) -> SimpleNamespace:
        """真实首请求构造：返回带请求物理步的最小请求对象。"""
        del pos, vel, arm_state
        self.begin_calls += 1
        return SimpleNamespace(step=self.request_step)

    def solve_deferred_start(self, request: Any) -> SimpleNamespace:
        """真实首求解入口：记录调用后返回最小结果对象。"""
        self.solve_calls += 1
        self.solved_requests.append(request)
        return SimpleNamespace(timing=None)

    def stop(self) -> None:
        """timed 清理边界使用的真实 stop 入口（只计数）。"""
        self.stop_calls += 1


class _R201RaiseSolverController(_R201OkController):
    """首求解阶段抛异常的真实接线替身（先记录调用，再失败）。"""

    def solve_deferred_start(self, request: Any) -> SimpleNamespace:
        """记录真实求解调用后抛 RuntimeError（solver_called 必须为真）。"""
        self.solve_calls += 1
        self.solved_requests.append(request)
        raise RuntimeError("r2-01 solve boom")


def _r201_light_world() -> SimpleNamespace:
    """真实准备链所需的最小 world 外观（p0_real/v0_real/x0 与真实同形）。"""
    return SimpleNamespace(
        p0_real=np.array([2.0, -0.5, 2.5]),
        v0_real=np.array([-1.6, 0.4, -0.3]),
        x0=np.concatenate([np.full(_NU, 0.5), np.zeros(_NU)]),
    )


def _r201_ok_target(world: Any) -> SimpleNamespace:
    """真实目标准备成功的最小 Target（hit_info 非 None 语义）。"""
    del world
    return SimpleNamespace(hit_info=object(), initial_hitting_tube=None)


def _r201_unreachable_target(world: Any) -> SimpleNamespace:
    """真实目标准备“不可达”终态（hit_info=None）。"""
    del world
    return SimpleNamespace(hit_info=None, initial_hitting_tube=None)


def _assert_r201_no_private_payload(value: Any) -> None:
    """递归断言快照只含标量/只读结构，不含数组、控制器、目标或私有对象。"""
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        for key, item in value.items():
            assert isinstance(key, str), f"snapshot 键必须是字符串：{key!r}"
            assert not str(key).startswith("_"), (
                f"snapshot 不得含私有键：{key!r}"
            )
            assert key not in {
                "target",
                "mpc",
                "controller",
                "request",
                "result",
                "hit_info",
                "env",
                "world",
            }, f"snapshot 不得含运行时对象键：{key!r}"
            _assert_r201_no_private_payload(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _assert_r201_no_private_payload(item)
        return
    assert value is None or isinstance(value, (bool, int, float, str)), (
        "snapshot 只能含标量/只读结构，实际出现 "
        f"{type(value).__name__}：{value!r}"
    )


def _assert_r201_snapshot_contract(
    response: InitialResponse,
    snap: Any,
    *,
    outcome: str,
    error: str | None,
    phase_status: dict[str, str],
    phase_errors: dict[str, str],
    failed_phase: str | None,
    solver_called: bool,
    generation: int | None,
    request_step: int | None,
    controller_created: bool,
    request_built: bool,
) -> None:
    """断言真实 InitialResponse 快照的阶段/wall/失败阶段/只读契约。

    Args:
        response: 真实 ``prepare_initial_response`` 返回的首响应。
        snap: ``response.timing_snapshot()`` 的返回值。
        outcome: 期望终态（ok/unreachable/error）。
        error: 期望失败描述（成功为 None）。
        phase_status: 各阶段真实 status。
        phase_errors: 异常阶段到真实错误文本的映射。
        failed_phase: 期望的失败阶段（无异常为 None）。
        solver_called: 首求解是否真实被调用。
        generation: 期望 controller 代次。
        request_step: 期望首请求物理步。
        controller_created: 是否真实构造出候选 controller。
        request_built: 是否真实构造出首请求。
    """
    from types import MappingProxyType

    assert isinstance(snap, MappingProxyType), (
        "timing_snapshot() 必须返回只读映射（MappingProxyType），"
        f"实际 {type(snap).__name__}"
    )
    _assert_r201_no_private_payload(snap)
    assert not hasattr(response, "_private_target"), (
        "0 号来源不得暴露 _private_target 等私有对象"
    )
    assert snap["schema"] == "r1d_first_response_timing_v1"
    assert snap["request_id"] == 0
    assert snap["is_first_plan"] is True
    assert snap["origin_step"] == 0
    assert snap["submitted_runtime_s"] == pytest.approx(0.0)
    release_runtime = response.release_runtime_s
    if release_runtime is None:
        assert snap["ready_runtime_s"] is None
        response.advance_to(_R201_D0)
        assert response.has_result() is False
        assert response.release() is None
    else:
        assert snap["ready_runtime_s"] == pytest.approx(release_runtime)
        # 可见门禁：advance_to 到点前不可见、到点可见（未交付前）。
        response.advance_to(release_runtime / 2.0)
        assert response.has_result() is False
        response.advance_to(release_runtime)
        assert response.has_result() is True
    assert snap["outcome"] == outcome
    assert snap["error"] == error
    assert snap["controller_created"] is controller_created
    assert snap["request_built"] is request_built
    assert snap["solver_called"] is solver_called
    assert snap["request_step"] == request_step
    assert snap["generation"] == generation
    if solver_called:
        solver_wall = snap["solver_wall_s"]
        assert isinstance(solver_wall, float), (
            "真实调用首求解必须有数值 solver_wall_s，"
            f"实际 {solver_wall!r}"
        )
        assert solver_wall >= 0.0
        # 首求解真实发生 → 实现定义的 wall 源必须为 perf_counter。
        assert snap["wall_source"] == "perf_counter"
    else:
        assert snap["solver_wall_s"] is None, (
            "未调用首求解时 solver_wall_s 必须为 None（不得伪造 wall）"
        )
        assert snap["wall_source"] is None
    assert snap["failed_phase"] == failed_phase
    assert snap["preparation_wall_source"] == "perf_counter"
    phases = snap["phases"]
    assert isinstance(phases, tuple)
    assert tuple(item["phase"] for item in phases) == _R201_PHASE_ORDER
    actual_status = {item["phase"]: item["status"] for item in phases}
    assert actual_status == phase_status, (
        "各阶段真实 status 必须与准备链实际执行顺序一致；"
        f"期望 {phase_status!r}，实际 {actual_status!r}"
    )
    assert dict(snap["phase_status"]) == phase_status
    for item in phases:
        assert isinstance(item, MappingProxyType)
        name = item["phase"]
        if item["status"] == "not_started":
            assert item["wall_s"] is None, f"{name} 未发生不得有 wall"
            assert item["error"] is None, f"{name} 未发生不得有错误"
        else:
            assert isinstance(item["wall_s"], float)
            assert item["wall_s"] >= 0.0
            if item["status"] == "error":
                assert item["error"] == phase_errors[name]
            else:
                assert item["error"] is None
    # 总准备墙钟至少覆盖各真实阶段墙钟之和（含阶段间开销）。
    counted = sum(
        item["wall_s"] for item in phases if item["wall_s"] is not None
    )
    assert snap["preparation_wall_s"] >= counted - 1e-9
    # 只读：快照与阶段记录都不可就地改写。
    with pytest.raises(TypeError):
        snap["outcome"] = "tampered"
    with pytest.raises(TypeError):
        snap["phase_status"]["first_solve"] = "tampered"
    with pytest.raises(TypeError):
        snap["phases"][0]["status"] = "tampered"


def _assert_r201_fresh_snapshot(response: InitialResponse) -> None:
    """快照每次调用返回独立副本（编号/统计不重复累加）。"""
    first = response.timing_snapshot()
    second = response.timing_snapshot()
    assert first is not second
    assert first["request_id"] == second["request_id"] == 0
    assert first["is_first_plan"] is True
    assert first["phases"] is not second["phases"]
    assert first["phase_status"] is not second["phase_status"]


def _assert_r201_single_release(
    response: InitialResponse, *, outcome: str, error: str | None
) -> None:
    """有限 D0：恰好交付一次，交付包终态与快照一致。"""
    release_runtime = response.release_runtime_s
    assert release_runtime is not None
    response.advance_to(release_runtime)
    assert response.has_result() is True
    package = response.release()
    assert package is not None
    assert package.outcome == outcome
    assert package.error == error
    assert package.release_runtime_s == pytest.approx(release_runtime)
    # request_id=0 的来源唯一：再次交付必须为空。
    assert response.release() is None
    assert response.has_result() is False
    assert response.timing_snapshot()["request_id"] == 0


# R2-04：五类准备来源共享的快照契约（早/晚两档），避免各分支重复抄写。
_R201_EARLY_CONTRACT: dict[str, Any] = {
    "solver_called": False,
    "generation": None,
    "request_step": None,
    "controller_created": False,
    "request_built": False,
}

_R201_LATE_CONTRACT: dict[str, Any] = {
    "solver_called": True,
    "generation": 0,
    "request_step": 0,
    "controller_created": True,
    "request_built": True,
}


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param("target_error", id="target-error"),
        pytest.param("target_unreachable", id="target-unreachable"),
        pytest.param("controller_factory_error", id="controller-factory-error"),
        pytest.param("first_solve_error", id="first-solve-error"),
        pytest.param("never_visible", id="never-visible"),
    ],
)
def test_r2_01_prepare_initial_response_phase_matrix(scenario: str) -> None:
    """R2-01（S7）：真实 prepare_initial_response 五类首响应准备来源矩阵。

    目标异常/不可达/工厂异常/首求解异常/D0=None 未交付五类均走真实准备链
    （不得手写 ``timing_snapshot``）。快照隔离与单次 release 的职责分别由
    ``test_r2_01_snapshot_copy_is_isolated_per_call`` /
    ``test_r2_01_finite_release_is_single_use`` 单独负责，本矩阵不重复。
    """
    light = _r201_light_world()
    target_boom = "RuntimeError: r2-01 target boom"
    factory_boom = "RuntimeError: r2-01 factory boom"
    solve_boom = "RuntimeError: r2-01 solve boom"
    not_started_tail = {
        "controller_creation": "not_started",
        "first_request": "not_started",
        "first_solve": "not_started",
        "result_preparation": "not_started",
    }
    solve_solver = _R201RaiseSolverController()
    ok_controller = _R201OkController()

    def _raise_target(world: Any) -> Any:
        raise RuntimeError("r2-01 target boom")

    def _raise_factory(world: Any, target: Any) -> Any:
        raise RuntimeError("r2-01 factory boom")

    # 五类场景的差异设置 + 快照契约期望；公共调用与契约断言只写一次。
    specs: dict[str, dict[str, Any]] = {
        "target_error": {
            "target_preparer": _raise_target,
            "controller_factory": _raise_factory,
            "delay_s": _R201_D0,
            "expected": {
                "outcome": "error",
                "error": target_boom,
                "phase_status": {
                    "target_preparation": "error",
                    **not_started_tail,
                },
                "phase_errors": {"target_preparation": target_boom},
                "failed_phase": "target_preparation",
                **_R201_EARLY_CONTRACT,
            },
        },
        "target_unreachable": {
            "target_preparer": _r201_unreachable_target,
            "controller_factory": _raise_factory,
            "delay_s": _R201_D0,
            "expected": {
                "outcome": "unreachable",
                "error": "target_unreachable",
                "phase_status": {
                    "target_preparation": "ok",
                    **not_started_tail,
                },
                "phase_errors": {},
                "failed_phase": None,
                **_R201_EARLY_CONTRACT,
            },
        },
        "controller_factory_error": {
            "target_preparer": _r201_ok_target,
            "controller_factory": _raise_factory,
            "delay_s": _R201_D0,
            "expected": {
                "outcome": "error",
                "error": factory_boom,
                "phase_status": {
                    "target_preparation": "ok",
                    "controller_creation": "error",
                    "first_request": "not_started",
                    "first_solve": "not_started",
                    "result_preparation": "not_started",
                },
                "phase_errors": {"controller_creation": factory_boom},
                "failed_phase": "controller_creation",
                **_R201_EARLY_CONTRACT,
            },
        },
        "first_solve_error": {
            "target_preparer": _r201_ok_target,
            "controller_factory": lambda world, target: solve_solver,
            "delay_s": _R201_D0,
            "expected": {
                "outcome": "error",
                "error": solve_boom,
                "phase_status": {
                    "target_preparation": "ok",
                    "controller_creation": "ok",
                    "first_request": "ok",
                    "first_solve": "error",
                    "result_preparation": "not_started",
                },
                "phase_errors": {"first_solve": solve_boom},
                "failed_phase": "first_solve",
                **_R201_LATE_CONTRACT,
            },
        },
        "never_visible": {
            "target_preparer": _r201_ok_target,
            "controller_factory": lambda world, target: ok_controller,
            "delay_s": None,
            "expected": {
                "outcome": "ok",
                "error": None,
                "phase_status": {name: "ok" for name in _R201_PHASE_ORDER},
                "phase_errors": {},
                "failed_phase": None,
                **_R201_LATE_CONTRACT,
            },
        },
    }
    spec = specs.get(scenario)
    if spec is None:
        raise AssertionError(f"unknown scenario {scenario!r}")
    response = prepare_initial_response(
        light,
        target_preparer=spec["target_preparer"],
        controller_factory=spec["controller_factory"],
        delay_s=spec["delay_s"],
    )
    _assert_r201_snapshot_contract(
        response,
        response.timing_snapshot(),
        **spec["expected"],
    )
    if scenario == "first_solve_error":
        # 真实调用事实：begin/solve 各一次，solver 确实被调用后失败。
        assert solve_solver.begin_calls == 1
        assert solve_solver.solve_calls == 1
        assert len(solve_solver.solved_requests) == 1
    if scenario == "never_visible":
        assert ok_controller.begin_calls == 1
        assert ok_controller.solve_calls == 1
        # D0=None：永不自动可见，也不得伪造 ready/交付。
        assert response.release_runtime_s is None
        assert response.has_result() is False
        response.advance_to(1.0)
        assert response.has_result() is False
        assert response.release() is None
        assert response.timing_snapshot()["ready_runtime_s"] is None
        assert response.timing_snapshot()["request_id"] == 0


def test_r2_01_snapshot_copy_is_isolated_per_call() -> None:
    """R2-01：快照每次调用返回独立只读副本（快照隔离唯一负责用例）。"""

    def _raise_target(world: Any) -> Any:
        raise RuntimeError("r2-01 target boom")

    def _raise_factory(world: Any, target: Any) -> Any:
        raise RuntimeError("r2-01 factory boom")

    response = prepare_initial_response(
        _r201_light_world(),
        target_preparer=_raise_target,
        controller_factory=_raise_factory,
        delay_s=_R201_D0,
    )
    _assert_r201_fresh_snapshot(response)


@pytest.mark.parametrize("scenario", ["target_error", "target_unreachable"])
def test_r2_01_finite_release_is_single_use(scenario: str) -> None:
    """R2-01：有限 D0 恰好交付一次（单次 release 唯一负责用例）。"""

    def _raise_target(world: Any) -> Any:
        raise RuntimeError("r2-01 target boom")

    def _raise_factory(world: Any, target: Any) -> Any:
        raise RuntimeError("r2-01 factory boom")

    if scenario == "target_error":
        response = prepare_initial_response(
            _r201_light_world(),
            target_preparer=_raise_target,
            controller_factory=_raise_factory,
            delay_s=_R201_D0,
        )
        _assert_r201_single_release(
            response,
            outcome="error",
            error="RuntimeError: r2-01 target boom",
        )
        return
    response = prepare_initial_response(
        _r201_light_world(),
        target_preparer=_r201_unreachable_target,
        controller_factory=_raise_factory,
        delay_s=_R201_D0,
    )
    _assert_r201_single_release(
        response, outcome="unreachable", error="target_unreachable"
    )


class _R201NoBallPerception(_FakePerception):
    """真实 runner no_ball 路径：初始观测无球。"""

    def get_ball_state(self, step: int = 0) -> None:  # type: ignore[override]
        """初始观测无球：runner 必须在准备链之后走 no_ball 早退。"""
        del step

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """无球语义：查询始终返回 None（保持 runner 的 no_ball 早退）。"""
        del step, state_at
        return None


@pytest.mark.parametrize(
    ("delay_s", "expected_disposition", "expected_reject_reason"),
    [
        pytest.param(
            0.02,
            "ended_before_visible",
            "run_ended_before_visible",
            id="finite-d0",
        ),
        pytest.param(
            None,
            "never_visible",
            "first_response_never_visible",
            id="none-d0",
        ),
    ],
)
def test_r2_01_no_ball_early_exit_uses_real_preparation_snapshot(
    delay_s: float | None,
    expected_disposition: str,
    expected_reject_reason: str,
) -> None:
    """R2-01（f）：no_ball 可见前结束必须投影真实首响应准备快照。

    review R2-01：旧测试（tests/test_timed_episode.py）手写 timing_snapshot
    伪造 solver_called=True/solver_wall=None。本用例改走真实
    ``prepare_initial_response`` + 真实 ``EpisodeRunner.run_timed`` no_ball
    早退：快照必须来自真实准备链（solver_called=True 且 solver_wall_s 有
    真实数值），有限 D0 提前结束 disposition=ended_before_visible（不是
    never_visible），拒绝原因投影 run_ended_before_visible；只有 D0=None
    （永不交付）才是 never_visible/first_response_never_visible。
    """
    from src.sim.episode.execution import _timing_request_facts

    config = _make_r1d_config()
    ball_pos, ball_vel = _f02_ball()
    world = prepare_episode_world(
        config, ball_initial_state=(ball_pos, ball_vel)
    )
    live_controller = _R201OkController()
    response = prepare_initial_response(
        world,
        target_preparer=_r201_ok_target,
        controller_factory=lambda world_, target: live_controller,
        delay_s=delay_s,
    )
    # 准备链真实完成：ok、solver 真实调用、墙钟为数值。
    response_snapshot = response.timing_snapshot()
    assert response_snapshot["outcome"] == "ok"
    assert response_snapshot["solver_called"] is True
    assert isinstance(response_snapshot["solver_wall_s"], float)
    assert response_snapshot["wall_source"] == "perf_counter"
    assert live_controller.begin_calls == 1
    assert live_controller.solve_calls == 1
    # 旧 nodeid（tests/test_timed_episode.py::test_no_ball_early_exit_keeps_first_response_source）
    # 的独有断言迁移：真实释放时刻/首求解阶段完成/准备墙钟为正。
    assert response.release_runtime_s == delay_s
    phases = response_snapshot["phases"]
    assert [item["phase"] for item in phases] == [
        "target_preparation",
        "controller_creation",
        "first_request",
        "first_solve",
        "result_preparation",
    ]
    assert phases[3]["phase"] == "first_solve"
    assert phases[3]["status"] == "ok"

    perception = _R201NoBallPerception()
    executor = _FakeExecutor()
    runner, _safety = _make_runner(executor, perception=perception)
    timing = _timing(
        prepare_wait_s=0.0,
        first_response_delay_s=delay_s,
        delays=(0.0,),
    )
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=6,
        main_cutoff_step=40,
        dt=_DT,
    )

    # no_ball 早退：0 步、无推进、无发球，但保留真实 0 号来源。
    assert metrics["stop_reason"] == "no_ball"
    assert metrics["error"] == "no_ball"
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    # S2：no_ball 早退同样闭合响应候选所有权（恰一次 stop）。
    assert live_controller.stop_calls == 1
    stored_snapshot = metrics.get("timing_initial_response")
    assert stored_snapshot is not None, (
        "no_ball 早退仍必须保留真实首响应准备快照"
    )
    assert stored_snapshot["solver_called"] is True
    # R2-01：no_ball 存储/归并后 wall/solver 来源必须来自真实准备快照。
    assert isinstance(stored_snapshot["solver_wall_s"], float)
    assert stored_snapshot["wall_source"] == "perf_counter"
    if delay_s is None:
        assert stored_snapshot["ready_runtime_s"] is None
    else:
        assert stored_snapshot["ready_runtime_s"] == pytest.approx(delay_s)

    delivery = metrics["timing_first_response_delivery"]
    assert delivery["released"] is False
    assert delivery["served"] is False
    assert delivery["visible_runtime_s"] is None
    assert delivery["disposition"] == expected_disposition
    assert delivery["visible_physical_step"] is None
    # 有限 D0 但提前结束 ≠ 永不交付：D0=None 才是 never_visible。
    if delay_s is not None:
        assert delivery["disposition"] != "never_visible"

    # 真实事实视图：0 号来源的拒绝原因必须投影真实 disposition 语义。
    facts = _timing_request_facts(
        list(metrics.get("timing_request_log") or ()),
        metrics.get("timing_diagnostics"),
        initial_response=stored_snapshot,
        delivery=delivery,
    )
    requests = facts["requests"]
    assert [int(item["request_id"]) for item in requests] == [0]
    source0 = requests[0]
    assert source0["is_first_plan"] is True
    assert source0["preparation"]["outcome"] == "ok"
    # R2-01：no_ball 存储/归并后 wall/solver 来源必须来自真实准备快照。
    assert source0["preparation"]["solver_called"] is True
    assert source0["solver_called"] is True
    assert isinstance(source0["solver_wall_s"], float)
    assert source0["wall_source"] == "perf_counter"
    # 未交付：不得伪造 visible/apply/决策边界。
    assert source0["decision"] is None
    assert source0["apply_decision"] is None
    assert source0["visible_runtime_s"] is None
    assert source0["visible_physical_step"] is None
    assert source0["apply_step"] is None
    assert source0["plan_id"] is None
    assert source0["preparation_wall_s"] > 0.0
    assert source0["reject_reason"] == expected_reject_reason
    assert source0["delivery"]["disposition"] == expected_disposition
