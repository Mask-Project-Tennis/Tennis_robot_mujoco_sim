"""B4/S10：异步规划代际、短前缀应用、终止可见性与远段 JT 装配测试。

本文件对应 S10（异步规划结论被静默丢弃 / 规划异常不可见 / stop 超时双 worker /
refine 建议覆写控制事实 / 远段参考量错误）的测试合同。

S2 迁移（MPC 测试兼容回退退休）：MPCController 相关用例一律使用“真实规划环境 +
生产 MPCConfig/RobotLimits + 正常构造 + 生产 ``start``/``configure_timed_mode``/
``begin_deferred_start``/``activate_timed_serving``/``accept_timed_result``”建立
活动状态；只有昂贵求解边界 ``do_replan`` 用 ``tests.helpers.mpc_controller``
的受控队列替换，候选接纳/投影/安全路径不得 mock。异步代际读数由用例显式固定
（``_make_async_controller``）；timed 用例的代际读数同样按用例显式固定
（``_timed_generation``），两者都只替代代际依赖，不替代真实构造与安装事实。
请求观测溯源通过包裹受控求解边界记录快照（``capture_requests``），不读改写
控制器的安装/投影状态。

保留为 worker 合同的用例（``AsyncReplanner`` 线程语义、``do_replan`` 远段装配）
继续使用文件内局部假环境与假 replan_fn：它们验证后台线程/装配合同，不加载
MuJoCo 模型。

测试纪律：不伪造控制（不补齐/重复/外推行）、不强杀线程、不按名称杀进程、
不改 ``do_replan`` 签名；自建后台线程在 finally 中释放。
"""

from __future__ import annotations

import copy
import hashlib
import threading
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

from src.ilqt import mpc_controller as mpc_controller_module
from src.ilqt import replan_core
from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
from src.ilqt.mpc_controller import MPCController
from src.ilqt.plan_timing import PlanTiming
from src.ilqt.strategies.follow_through import PlannedFollowThrough
from src.ilqt.strategy_config import StrategyConfig
from tests.helpers.mpc_controller import (
    BALL_POS,
    BALL_VEL,
    accept_timed,
    activate_timed,
    begin_timed,
    build_mpc_config,
    build_r1d_right_mpc_config,
    build_rm65_env,
    configure_timed,
    install_controlled_replan,
    make_mpc,
    make_ordinary_mpc,
    prepare_r1d_right_world,
)

# RM65 控制维数（Nu=6）；worker/do_replan 局部夹具的 fake 环境同样用 6。
_NU = 6
# 文件内 fake 规划环境（worker/do_replan 合同）的关节数；真实 RM65 为 6。
_NQ = 7


# ──────────────────────────────────────────────────────────────────────
# 公共构造辅助
# ──────────────────────────────────────────────────────────────────────
def _make_request(step: int = 0, *, k_hit_current: int = 100, is_first_plan: bool = False) -> PlanRequest:
    """构造最小合法 PlanRequest（nu=6，全部数组为有限值）。"""
    return PlanRequest(
        x_current=np.zeros(2 * _NQ),
        ball_pos=np.array([0.30, -0.60, 2.00]),
        ball_vel=np.array([-10.0, 0.0, 3.0]),
        step=step,
        k_hit_current=k_hit_current,
        U_prev=np.zeros((0, _NU)),
        p_hit_current=np.zeros(3),
        v_hit_desired=np.zeros(3),
        n_des_current=np.zeros(3),
        d_hat=np.array([1.0, 0.0, 0.0]),
        is_first_plan=is_first_plan,
    )


def _controlled_plan(
    *,
    k_hit_new: int = 42,
    buffer_len: int = 10,
    p_hit: tuple[float, float, float] = (0.4, 0.2, 0.8),
    n_des: tuple[float, float, float] = (0.0, 1.0, 0.0),
    row_base: float = 0.0,
) -> PlanResult:
    """构造受控首计划结果（只替换昂贵求解边界，安装仍走生产 ``start``）。

    Args:
        k_hit_new: 计划击球期限步数。
        buffer_len: 已安装控制序列行数（每行第 0 列可区分）。
        p_hit: 计划击球点 (3,)。
        n_des: 期望击球法向 (3,)。
        row_base: 第 0 列首行偏移（便于区分不同计划）。

    Returns:
        可直接交给受控 ``do_replan`` 的 :class:`PlanResult`。
    """
    buffer = np.zeros((int(buffer_len), _NU), dtype=np.float64)
    buffer[:, 0] = row_base + np.arange(int(buffer_len), dtype=np.float64)
    return PlanResult(
        U_buffer=buffer,
        U_mpc_full=buffer.copy(),
        U_prev=buffer[:2].copy(),
        k_hit_new=int(k_hit_new),
        p_hit_new=np.array(p_hit, dtype=np.float64),
        v_ball_hit_new=np.zeros(3, dtype=np.float64),
        n_des_new=np.array(n_des, dtype=np.float64),
        nu=_NU,
    )


def _make_async_controller(
    monkeypatch: pytest.MonkeyPatch,
    *,
    generation: int = 1,
    replan_interval: int = 5,
    k_hit_new: int = 42,
) -> tuple[MPCController, np.ndarray]:
    """构造真实 ``start`` 的 RM65 控制器并显式固定异步代际读数。

    构造、首计划接纳与安装锚点全部来自生产 ``start`` 路径；``_replanner``
    的代际是异步用例的显式依赖，这里只把该依赖替换为给定读数（不替代任何
    安装/控制状态）。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        generation: 固定给控制器的异步代际读数。
        replan_interval: 测试用重规划间隔（默认 5 保持旧场景档位）。
        k_hit_new: 受控首计划的击球期限步数（旧用例期望的 ``_k_hit=42``）。

    Returns:
        ``(已 start 的控制器, 真实臂状态)``；调用方负责 ``stop``。
    """
    config = build_mpc_config(total_horizon=100)
    controller, arm_state = make_ordinary_mpc(
        monkeypatch,
        _controlled_plan(k_hit_new=k_hit_new),
        replan_interval=replan_interval,
        config=config,
    )
    monkeypatch.setattr(
        controller, "_replanner", SimpleNamespace(generation=int(generation)),
    )
    return controller, arm_state


class _FakeEnv:
    """AsyncReplanner 所需的执行环境最小替身（只读属性，无 binding）。"""

    dt = 0.005
    NU = _NU
    NQ = _NQ


class _FakePlanningEnv:
    """工厂交付的规划环境替身：只要求与执行环境不是同一对象。"""

    NQ = _NQ
    NU = _NU


def _make_replanner(replan_fn: Any) -> AsyncReplanner:
    """构造带工厂、不接触 MuJoCo 的 AsyncReplanner。"""
    return AsyncReplanner(
        _FakeEnv(),
        replan_fn,
        SimpleNamespace(replan_interval=5, total_horizon=100),
        robot_limits=None,
        solver=None,
        planning_env_factory=_FakePlanningEnv,
    )


# ──────────────────────────────────────────────────────────────────────
# S10-1：短前缀应用与 buffer 档位（B-001）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncShortPrefixApplication:
    """异步结果 1..N 行真实前缀必须可应用，不得因不足 replan_interval 丢弃。"""

    def test_prefix_below_one_tier_is_applied_and_marks_short(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """8 行可用前缀 → 取档位 1*ri=5 行，标记短前缀并修正 k_hit。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            full = np.arange(10 * _NU, dtype=np.float64).reshape(10, _NU)
            result = PlanResult(
                request_step=3, k_hit_new=23, generation=1, U_mpc_full=full,
            )

            status = controller._apply_async_result(result, step=5)

            assert status == "applied"
            assert controller._async_prefix_len == 5
            assert controller._U_buffer.shape == (5, _NU)
            # elapsed=2，只允许真实行：U_mpc_full[2:7]，不补齐、不外推。
            assert np.array_equal(controller._U_buffer, full[2:7])
            assert controller._async_short_prefix is True
            assert controller._k_hit == 21
            assert controller._replan_state is not None
            assert controller._replan_state.k_hit_new == 21
            assert controller._buffer_idx == 0
            assert controller._last_applied_generation == 1
        finally:
            controller.stop()

    def test_largest_fitting_tier_selected_and_short_flag_cleared(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """20 行可用前缀 → 档位 4*ri=20 行；长前缀应用后清除旧短前缀标志。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            # 先用一次真实的 5 行短前缀应用置上短前缀标志（不直接写字段）。
            short = PlanResult(
                request_step=0, k_hit_new=80, generation=1,
                U_mpc_full=np.arange(8 * _NU, dtype=np.float64).reshape(8, _NU),
            )
            assert controller._apply_async_result(short, step=0) == "applied"
            assert controller._async_short_prefix is True

            full = np.arange(21 * _NU, dtype=np.float64).reshape(21, _NU)
            result = PlanResult(
                request_step=1, k_hit_new=60, generation=1, U_mpc_full=full,
            )

            status = controller._apply_async_result(result, step=2)

            assert status == "applied"
            assert controller._async_prefix_len == 20
            assert np.array_equal(controller._U_buffer, full[1:21])
            assert controller._async_short_prefix is False
            assert controller._k_hit == 59
        finally:
            controller.stop()

    def test_single_row_prefix_is_applied(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """只剩 1 行真实前缀也应应用（1..N 行合同），且标记短前缀。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            full = np.arange(6 * _NU, dtype=np.float64).reshape(6, _NU)
            result = PlanResult(
                request_step=0, k_hit_new=100, generation=1, U_mpc_full=full,
            )

            status = controller._apply_async_result(result, step=5)

            assert status == "applied"
            assert controller._async_prefix_len == 1
            assert np.array_equal(controller._U_buffer, full[5:6])
            assert controller._async_short_prefix is True
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# S10-1b：refine 建议只记录、不覆写控制事实（B-007）
# ──────────────────────────────────────────────────────────────────────
class TestRefineAdviceDoesNotOverride:
    """refine 产物只存为建议，控制事实/buffer 仍来自本次求解结果。"""

    def test_sync_refine_advice_is_stored_but_not_applied(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """同步应用路径：advice 不覆写 p_hit/k_hit/buffer（B-007）。"""
        advice = SimpleNamespace(
            p_hit=np.array([9.0, 9.0, 9.0]),
            k_hit=7,
            log="swapped",
        )
        # 只替换击球点 filter 策略（依赖注入），控制器仍走真实构造/start。
        fake_refiner = SimpleNamespace(
            refine=lambda **kwargs: advice,
            reset=lambda: None,
        )
        controller, _arm_state = make_ordinary_mpc(
            monkeypatch,
            _controlled_plan(),
            replan_interval=5,
            config=build_mpc_config(total_horizon=100),
            strategies=StrategyConfig(
                hit_point_refiner=fake_refiner,  # type: ignore[arg-type]
            ),
        )
        try:
            result = PlanResult(
                nu=_NU,
                request_step=3,
                k_hit_new=40,
                U_buffer=np.ones((10, _NU), dtype=np.float64),
                U_mpc_full=np.ones((10, _NU), dtype=np.float64),
                p_hit_new=np.array([1.0, 2.0, 3.0]),
                v_ball_hit_new=np.array([0.0, 0.0, -1.0]),
                n_des_new=np.array([0.0, 1.0, 0.0]),
                U_prev=np.zeros((0, _NU)),
            )

            status = controller._apply_sync_result(
                result, step=3, ball_pos=np.zeros(3), ball_vel=np.zeros(3)
            )

            assert status == "applied"
            # 控制事实来自 result，而不是 advice
            assert np.array_equal(controller._p_hit, result.p_hit_new)
            assert controller._k_hit == 40
            assert controller._replan_state is not None
            assert np.array_equal(
                controller._replan_state.p_hit_new, result.p_hit_new,
            )
            assert controller._replan_state.k_hit_new == 40
            # 建议被保存，且 buffer 仍来自 result
            assert controller._refine_suggestion is advice
            assert np.array_equal(controller._U_buffer, result.U_buffer)
            assert controller._buffer_idx == 0
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# S10-2：无效结果拒绝（不得污染 buffer / 目标）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncInvalidResultRejection:
    """负 elapsed / 越过击球步 / 越界 / 空前缀必须拒绝且不改控制事实。"""

    def _assert_untouched(
        self, controller: MPCController, buffer_before: np.ndarray,
    ) -> None:
        """断言无效结果没有改写 buffer 与 k_hit。"""
        assert np.array_equal(controller._U_buffer, buffer_before)
        assert controller._k_hit == 42
        assert controller._async_prefix_len == 0
        assert controller._done is False

    def test_negative_elapsed_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """request_step 晚于当前步（时钟倒流）→ ignored。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            buffer_before = controller._U_buffer.copy()
            result = PlanResult(
                request_step=9, k_hit_new=30, generation=1,
                U_mpc_full=np.ones((10, _NU)),
            )

            status = controller._apply_async_result(result, step=4)

            assert status == "ignored"
            self._assert_untouched(controller, buffer_before)
        finally:
            controller.stop()

    def test_elapsed_beyond_hit_step_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """elapsed 越过击球步（结果已过期）→ ignored。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            buffer_before = controller._U_buffer.copy()
            result = PlanResult(
                request_step=0, k_hit_new=10, generation=1,
                U_mpc_full=np.ones((10, _NU)),
            )

            status = controller._apply_async_result(result, step=20)

            assert status == "ignored"
            self._assert_untouched(controller, buffer_before)
        finally:
            controller.stop()

    def test_control_sequence_overrun_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """elapsed >= len(U_mpc_full)（控制序列越界）→ ignored。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            buffer_before = controller._U_buffer.copy()
            result = PlanResult(
                request_step=0, k_hit_new=40, generation=1,
                U_mpc_full=np.ones((30, _NU)),
            )

            status = controller._apply_async_result(result, step=30)

            assert status == "ignored"
            self._assert_untouched(controller, buffer_before)
        finally:
            controller.stop()

    def test_empty_control_sequence_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """空控制序列（elapsed>=0 即越界）→ ignored，不应用空 buffer。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            buffer_before = controller._U_buffer.copy()
            result = PlanResult(request_step=0, k_hit_new=30, generation=1)

            status = controller._apply_async_result(result, step=0)

            assert status == "ignored"
            self._assert_untouched(controller, buffer_before)
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# S10-3：代际门禁（迟到跨代结果丢弃）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncGenerationGate:
    """旧代际结果不得影响当前回合控制事实。"""

    def test_stale_generation_result_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """当前代际=2、结果代际=1 → ignored，buffer/k_hit 不变。"""
        controller, _arm_state = _make_async_controller(monkeypatch, generation=2)
        try:
            buffer_before = controller._U_buffer.copy()
            result = PlanResult(
                request_step=0, k_hit_new=30, generation=1,
                U_mpc_full=np.ones((10, _NU)),
            )

            status = controller._apply_async_result(result, step=0)

            assert status == "ignored"
            assert np.array_equal(controller._U_buffer, buffer_before)
            assert controller._k_hit == 42
            assert controller._last_applied_generation == 0
        finally:
            controller.stop()

    def test_current_generation_result_is_applied(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """当前代际=2、结果代际=2 → applied 并记录代际。"""
        controller, _arm_state = _make_async_controller(monkeypatch, generation=2)
        try:
            full = np.ones((10, _NU))
            result = PlanResult(
                request_step=0, k_hit_new=30, generation=2, U_mpc_full=full,
            )

            status = controller._apply_async_result(result, step=0)

            assert status == "applied"
            assert controller._last_applied_generation == 2
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# S10-4：终止 outcome 可见（B-002）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncTerminalOutcome:
    """error / unreachable 终止必须可见且先于长度/时效拒绝。"""

    def test_planning_error_is_terminal_and_visible(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """error outcome 即使 k_hit_new=0、request_step=-1 也报告终止。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            result = PlanResult(
                outcome="error",
                failure_reason="planner_exception",
                error="RuntimeError: boom",
                request_step=7,
                generation=1,
            )

            status = controller._apply_async_result(result, step=7)

            assert status == "error"
            assert controller._done is True
            assert controller._planning_failed is True
            assert controller._planning_error == "RuntimeError: boom"
            assert controller._last_plan_outcome == "error"
        finally:
            controller.stop()

    @pytest.mark.parametrize(
        ("result_kwargs", "expected_error"),
        [
            ({"failure_reason": "solver_not_ok"}, "solver_not_ok"),
            ({}, "planner_error"),
        ],
    )
    def test_planning_error_falls_back_to_reason(
        self,
        monkeypatch: pytest.MonkeyPatch,
        result_kwargs: dict[str, Any],
        expected_error: str,
    ) -> None:
        """无 error 字段时回退 failure_reason，再回退 planner_error。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            result = PlanResult(
                outcome="error", request_step=0, generation=1, **result_kwargs,
            )

            status = controller._apply_async_result(result, step=0)

            assert status == "error"
            assert controller._planning_error == expected_error
        finally:
            controller.stop()

    def test_unreachable_is_terminal_and_visible(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """unreachable 在 k_hit_new=0 时不得被当成无效结果丢弃。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            result = PlanResult(
                outcome="unreachable",
                failure_reason="ball_unreachable",
                ball_unreachable=True,
                request_step=-1,
                generation=1,
            )

            status = controller._apply_async_result(result, step=3)

            assert status == "unreachable"
            assert controller._done is True
            assert controller._ball_unreachable is True
            assert controller._planning_error == "ball_unreachable"
            assert controller._last_plan_outcome == "unreachable"
        finally:
            controller.stop()

    def test_degraded_outcome_is_applied_without_failure(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """degraded 是非终止结果：正常应用，不置规划失败。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            full = np.ones((10, _NU))
            result = PlanResult(
                outcome="degraded",
                failure_reason="solver_not_ok",
                request_step=0,
                k_hit_new=30,
                generation=1,
                U_mpc_full=full,
            )

            status = controller._apply_async_result(result, step=0)

            assert status == "applied"
            assert controller._planning_failed is False
            assert controller._last_plan_outcome == "degraded"
        finally:
            controller.stop()

    def test_terminal_step_result_holds_and_reports_outcome(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """终止后 step 返回 hold + phase=done，并暴露 outcome/规划错误。"""
        controller, arm_state = _make_async_controller(monkeypatch)
        try:
            # 用真实异步接纳路径建立终止状态（不直接写 _done/_planning_error）。
            unreachable = PlanResult(
                outcome="unreachable",
                failure_reason="ball_unreachable",
                ball_unreachable=True,
                request_step=-1,
                generation=1,
            )
            assert (
                controller._apply_async_result(unreachable, step=3)
                == "unreachable"
            )
            # 终止步的 hold 控制是纯原语依赖；替换为可比较的零向量。
            monkeypatch.setattr(
                controller,
                "_hold_control",
                lambda _arm_state: np.zeros(_NU),  # type: ignore[method-assign]
            )

            step_result = controller._terminal_step_result(arm_state)

            assert step_result.phase == "done"
            assert step_result.k_hit == 0
            assert step_result.ball_unreachable is True
            assert step_result.info["plan_outcome"] == "unreachable"
            assert step_result.info["planning_error"] == "ball_unreachable"
            assert np.allclose(step_result.u_cmd, np.zeros(_NU))
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# S10-5：AsyncReplanner 线程语义（真实 request_step / 迟到丢弃 / stop 超时）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncReplannerThreadContract:
    """后台线程发布、代际丢弃与 stop 超时保留线程（不 sleep、不杀线程）。"""

    def test_planner_exception_published_with_real_request_step(self) -> None:
        """规划异常 → PlanResult(error)，带真实 request_step 与代际。"""
        entered = threading.Event()

        def _raising_replan_fn(*args: Any) -> PlanResult:
            entered.set()
            raise RuntimeError("boom")

        replanner = _make_replanner(_raising_replan_fn)
        try:
            replanner.start()
            assert replanner.submit(_make_request(step=7)) is True
            assert entered.wait(2.0) is True
            replanner.stop()

            result = replanner.apply_new_plan()
            assert result is not None
            assert result.outcome == "error"
            assert result.failure_reason == "planner_exception"
            assert result.error == "RuntimeError: boom"
            assert result.solver_ok is False
            assert result.request_step == 7
            assert result.generation == replanner.generation == 1
        finally:
            replanner.stop()

    def test_unfilled_request_step_gets_real_submit_step(self) -> None:
        """replan_fn 未填 request_step（-1）时发布前回填真实请求步。"""
        entered = threading.Event()

        def _plain_replan_fn(*args: Any) -> PlanResult:
            entered.set()
            return PlanResult()

        replanner = _make_replanner(_plain_replan_fn)
        try:
            replanner.start()
            assert replanner.submit(_make_request(step=11)) is True
            assert entered.wait(2.0) is True
            replanner.stop()

            result = replanner.apply_new_plan()
            assert result is not None
            assert result.request_step == 11
            assert result.generation == 1
        finally:
            replanner.stop()

    def test_stale_generation_result_is_discarded_before_publish(self) -> None:
        """发布前代际已变 → 结果丢弃（不置 has_new_plan），计数+1。"""
        entered = threading.Event()
        release = threading.Event()

        def _blocking_replan_fn(*args: Any) -> PlanResult:
            entered.set()
            assert release.wait(5.0) is True
            return PlanResult(request_step=3, k_hit_new=20)

        replanner = _make_replanner(_blocking_replan_fn)
        try:
            replanner.start()
            assert replanner.submit(_make_request(step=3)) is True
            assert entered.wait(2.0) is True
            # 模拟 start() 开启新一代：发布前代际校验必须丢弃本条结果。
            replanner._epoch = replanner.generation + 1
            release.set()
            replanner.stop()

            assert replanner._dropped_stale_count == 1
            assert replanner.apply_new_plan() is None
        finally:
            release.set()
            replanner._stop_join_timeout_s = 5.0
            replanner.stop()

    def test_stop_timeout_keeps_thread_and_rejects_start(self) -> None:
        """stop join 超时：保留线程引用、置标志、拒绝 start；释放后回收。"""
        entered = threading.Event()
        release = threading.Event()

        def _blocking_replan_fn(*args: Any) -> PlanResult:
            entered.set()
            assert release.wait(5.0) is True
            return PlanResult(request_step=1, k_hit_new=30)

        replanner = _make_replanner(_blocking_replan_fn)
        try:
            replanner.start()
            assert replanner.submit(_make_request(step=1)) is True
            assert entered.wait(2.0) is True
            replanner._stop_join_timeout_s = 0.05
            replanner.stop()

            assert replanner.stop_timed_out is True
            assert replanner._thread is not None
            assert replanner.is_running is True
            with pytest.raises(RuntimeError, match="上一代规划线程尚未退出"):
                replanner.start()
        finally:
            release.set()
            replanner._stop_join_timeout_s = 5.0
            replanner.stop()

        assert replanner.stop_timed_out is False
        assert replanner._thread is None

    def test_submit_rejected_when_not_running(self) -> None:
        """未启动/已停止时 submit 返回 False，不排队请求。"""
        replanner = _make_replanner(lambda *args: PlanResult())

        assert replanner.submit(_make_request(step=0)) is False
        assert replanner.submit_count == 0


# ──────────────────────────────────────────────────────────────────────
# S10-6：do_replan 合同（不可达带真实步 / 远段 2*ri / B-008 guard）
# ──────────────────────────────────────────────────────────────────────
class _FakePlanEnv:
    """do_replan 远段分支所需的最小规划环境替身（无 MuJoCo）。"""

    NQ = _NQ
    NU = _NU

    def __init__(self) -> None:
        self._ball_pos = np.zeros(3)
        self._ball_vel = np.zeros(3)
        self._q = np.zeros(2 * _NQ)

    def set_ball_state(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> None:
        self._ball_pos = np.asarray(ball_pos, dtype=np.float64).copy()
        self._ball_vel = np.asarray(ball_vel, dtype=np.float64).copy()

    def get_ball_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self._ball_pos.copy(), self._ball_vel.copy()

    def set_arm_state(self, qpos: np.ndarray) -> None:
        self._q = np.asarray(qpos, dtype=np.float64).copy()

    def solve_ik(
        self,
        target: np.ndarray,
        q_init: np.ndarray | None = None,
        max_iter: int = 50,
        eps: float = 1e-2,
    ) -> np.ndarray:
        return np.zeros(_NQ)

    def get_ee_jacp(self) -> np.ndarray:
        return np.zeros((3, _NQ))


def _make_plan_config(**overrides: Any) -> SimpleNamespace:
    """do_replan 所需配置替身（关闭扰动/select_one，仅保留远段路径）。"""
    values: dict[str, Any] = {
        "total_horizon": 400,
        "replan_interval": 20,
        "fixed_horizon": 20,
        "far_threshold": 60,
        "shared_input_full": False,
        "time_perturb_s": 0.0,
        "dt": 0.005,
        "spatial_perturb_target": "hitpoint",
        "space_perturb_m": 0.0,
        "normal_flip": False,
        "ablation_mode": "full",
        "tube_cfg": None,
        "follow_through_length": 0.1,
        "fix_joint5_angle": None,
        "shoulder_pos": np.array([-11.75, -0.9, 1.25]),
        # B5/B-005：replan_core 消费 effective_workspace_center（MPCConfig 属性），
        # 替身按真实契约显式提供，避免用 shoulder_pos 偷换工作空间中心。
        "effective_workspace_center": np.array([-11.75, -0.9, 1.25]),
        "workspace_radius": 0.80,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _patch_replan_deps(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hit_info: dict[str, Any] | None,
) -> list[int]:
    """替换击打点搜索与 JT 初始化，返回记录下来的 JT horizon 列表。"""
    horizons: list[int] = []

    monkeypatch.setattr(
        replan_core,
        "find_hitting_point_physics",
        lambda *args, **kwargs: hit_info,
    )

    def _fake_jt_dispatch(
        env_plan: Any,
        x_current: np.ndarray,
        p_follow: np.ndarray,
        horizon: int,
        gain: float = 60.0,
        fix_joint5_angle: int | None = None,
    ) -> np.ndarray:
        horizons.append(int(horizon))
        return np.arange(horizon * _NU, dtype=np.float64).reshape(horizon, _NU)

    monkeypatch.setattr(replan_core, "_jt_init_dispatch", _fake_jt_dispatch)
    return horizons


class TestDoReplanContract:
    """真实 do_replan 的前置分支装配（求解器路径被远段/不可达提前返回跳过）。"""

    def test_unreachable_carries_outcome_and_request_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """不可达早退带 outcome/failure_reason/真实 request_step。"""
        _patch_replan_deps(monkeypatch, hit_info=None)
        request = _make_request(step=9)
        request.is_first_plan = False

        result = replan_core.do_replan(
            request,
            _FakePlanEnv(),
            SimpleNamespace(k_hit_new=200),
            _make_plan_config(),
            SimpleNamespace(qdot_max=np.ones(_NQ)),
            solver=None,
        )

        assert result.ball_unreachable is True
        assert result.outcome == "unreachable"
        assert result.failure_reason == "ball_unreachable"
        assert result.request_step == 9

    def test_far_segment_jt_covers_double_replan_interval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """远段 JT 的 U_mpc_full=2*ri 行、U_buffer=ri 行（B-002 异步延迟覆盖）。"""
        horizons = _patch_replan_deps(
            monkeypatch,
            hit_info={
                "k_hit": 200,
                "p_hit": np.array([0.3, -0.6, 1.0]),
                "v_ball_hit": np.array([2.0, 0.0, -1.0]),
            },
        )
        request = _make_request(step=5, k_hit_current=200)
        request.is_first_plan = False

        result = replan_core.do_replan(
            request,
            _FakePlanEnv(),
            SimpleNamespace(k_hit_new=200),
            _make_plan_config(far_threshold=60, replan_interval=20),
            SimpleNamespace(qdot_max=np.ones(_NQ)),
            solver=None,
        )

        assert horizons == [40]
        assert result.k_hit_new == 200
        assert result.outcome == "ok"
        assert result.failure_reason is None
        assert result.request_step == 5
        assert result.U_mpc_full.shape == (40, _NU)
        assert result.U_buffer.shape == (20, _NU)
        assert np.array_equal(result.U_buffer, result.U_mpc_full[:20])
        assert result.iters_plan == 0
        assert result.solver_ok is True

    def test_guard_uses_request_k_hit_current_not_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """B-008：候选过小时用请求携带的当前剩余击球步数钳制，而非状态哨兵。"""
        _patch_replan_deps(
            monkeypatch,
            hit_info={
                "k_hit": 30,
                "p_hit": np.array([0.3, -0.6, 1.0]),
                "v_ball_hit": np.array([2.0, 0.0, -1.0]),
            },
        )
        # 状态哨兵 total_horizon=400；若旧实现用它做参考，钳制结果为 380。
        request = _make_request(step=10, k_hit_current=180)
        request.is_first_plan = False

        result = replan_core.do_replan(
            request,
            _FakePlanEnv(),
            SimpleNamespace(k_hit_new=400),
            _make_plan_config(far_threshold=60, replan_interval=20),
            SimpleNamespace(qdot_max=np.ones(_NQ)),
            solver=None,
        )

        assert result.k_hit_new == 160

    def test_guard_falls_back_to_state_when_request_reference_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """请求参考量非正时回退 state.k_hit_new（保持旧兜底语义）。"""
        _patch_replan_deps(
            monkeypatch,
            hit_info={
                "k_hit": 30,
                "p_hit": np.array([0.3, -0.6, 1.0]),
                "v_ball_hit": np.array([2.0, 0.0, -1.0]),
            },
        )
        request = _make_request(step=10, k_hit_current=0)
        request.is_first_plan = False

        result = replan_core.do_replan(
            request,
            _FakePlanEnv(),
            SimpleNamespace(k_hit_new=200),
            _make_plan_config(far_threshold=60, replan_interval=20),
            SimpleNamespace(qdot_max=np.ones(_NQ)),
            solver=None,
        )

        assert result.k_hit_new == 180


# ──────────────────────────────────────────────────────────────────────
# S10-7：R1-E4 异步 degraded 安装源必须来自真实可安装序列
# ──────────────────────────────────────────────────────────────────────
class _CapturingEvidence:
    """最小 recorder 替身：捕获主线程记录的 attempt / accepted 映射。"""

    def __init__(self) -> None:
        self.attempts: list[dict[str, object]] = []
        self.accepted: list[dict[str, object]] = []

    def record_plan_attempt(self, record: dict[str, object]) -> None:
        self.attempts.append(dict(record))

    def accept_plan(self, record: dict[str, object]) -> None:
        self.accepted.append(dict(record))


def _make_degraded_result(
    *, request_step: int, k_hit_new: int = 20,
) -> tuple[PlanResult, np.ndarray, np.ndarray]:
    """构造生产语义的 degraded 结果：U_mpc_full=失败 solver 序列，U_buffer=JT。"""
    solver_seq = np.full((10, _NU), 7.0, dtype=np.float64)
    jt_seq = np.arange(5 * _NU, dtype=np.float64).reshape(5, _NU) + 100.0
    result = PlanResult(
        request_step=request_step,
        k_hit_new=k_hit_new,
        generation=1,
        solver_ok=False,
        outcome="degraded",
        failure_reason="solver_not_ok",
        U_mpc_full=solver_seq,
        U_buffer=jt_seq,
        control_origin="jt",
        solver_control_hash=None,
        installed_source_hash=replan_core._array_sha256(jt_seq),
    )
    return result, solver_seq, jt_seq


class TestAsyncDegradedInstallSource:
    """R1-E4：degraded（solver_ok=False）不得把失败 solver 序列当 JT 安装。"""

    def test_degraded_installs_ubuffer_jt_not_failed_solver_sequence(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """degraded：安装 U_buffer（JT）的 elapsed 切片，accepted 身份一致。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            evidence = _CapturingEvidence()
            # start 之后再注入记录器，隔离首计划安装事实。
            controller._objective_evidence = evidence
            result, solver_seq, jt_seq = _make_degraded_result(request_step=3)

            status = controller._apply_async_result(result, step=5)  # elapsed=2

            assert status == "applied"
            assert np.array_equal(controller._U_buffer, jt_seq[2:])
            assert not np.array_equal(controller._U_buffer, solver_seq[2:7])
            assert controller._async_prefix_len == 3
            assert controller._async_short_prefix is True
            assert controller._k_hit == 18
            assert controller._last_applied_generation == 1
            assert len(evidence.accepted) == 1
            accepted = evidence.accepted[0]
            assert accepted["source_offset"] == 2
            assert accepted["accepted_prefix_len"] == 3
            assert accepted["control_origin"] == "jt"
            assert accepted["solver_control_hash"] is None
            assert accepted["installed_source_hash"] == replan_core._array_sha256(
                jt_seq,
            )
            assert controller._active_plan_control_source == "accepted_plan"
            assert controller._active_plan_id == accepted["plan_id"]
        finally:
            controller.stop()

    def test_degraded_elapsed_beyond_jt_horizon_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """elapsed 超出 JT 源长度 → 拒绝，不退化为安装失败 solver 序列。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            evidence = _CapturingEvidence()
            controller._objective_evidence = evidence
            buffer_before = controller._U_buffer.copy()
            result, solver_seq, _jt_seq = _make_degraded_result(request_step=0)

            status = controller._apply_async_result(result, step=6)  # elapsed=6

            assert status == "ignored"
            assert np.array_equal(controller._U_buffer, buffer_before)
            assert controller._async_prefix_len == 0
            assert controller._k_hit == 42
            assert evidence.accepted == []
            # 失败 solver 序列（10 行）不得被当作可安装源。
            assert not np.array_equal(controller._U_buffer, solver_seq[:5])
        finally:
            controller.stop()

    def test_degraded_empty_ubuffer_is_rejected_even_with_solver_sequence(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """U_buffer 为空（无可安装 fallback）→ 拒绝，即使 U_mpc_full 非空。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            buffer_before = controller._U_buffer.copy()
            result = PlanResult(
                request_step=0,
                k_hit_new=30,
                generation=1,
                solver_ok=False,
                outcome="degraded",
                failure_reason="solver_not_ok",
                U_mpc_full=np.full((10, _NU), 7.0),
                U_buffer=np.zeros((0, _NU)),
                control_origin="jt",
            )

            status = controller._apply_async_result(result, step=0)

            assert status == "ignored"
            assert np.array_equal(controller._U_buffer, buffer_before)
        finally:
            controller.stop()

    def test_solver_ok_still_installs_mpc_full_slice(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """solver_ok=True：仍安装 U_mpc_full 的 elapsed 切片，忽略 U_buffer。"""
        controller, _arm_state = _make_async_controller(monkeypatch)
        try:
            evidence = _CapturingEvidence()
            controller._objective_evidence = evidence
            full = np.arange(10 * _NU, dtype=np.float64).reshape(10, _NU)
            ubuffer = np.full((2, _NU), -1.0)
            result = PlanResult(
                request_step=3,
                k_hit_new=20,
                generation=1,
                solver_ok=True,
                U_mpc_full=full,
                U_buffer=ubuffer,
                control_origin="solver",
                solver_control_hash=replan_core._array_sha256(full),
                installed_source_hash=replan_core._array_sha256(full),
            )

            status = controller._apply_async_result(result, step=5)

            assert status == "applied"
            assert np.array_equal(controller._U_buffer, full[2:7])
            assert controller._async_prefix_len == 5
            accepted = evidence.accepted[0]
            assert accepted["source_offset"] == 2
            assert accepted["accepted_prefix_len"] == 5
            assert accepted["control_origin"] == "solver"
            assert accepted["solver_control_hash"] == replan_core._array_sha256(
                full,
            )
            assert accepted["installed_source_hash"] == replan_core._array_sha256(
                full,
            )
        finally:
            controller.stop()

    def test_sync_degraded_uses_ubuffer_with_matching_identity(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """同步路径 degraded 已用 U_buffer；accepted 的 origin/hash/offset 吻合。"""
        controller, _arm_state = _make_async_controller(
            monkeypatch, generation=0,
        )
        try:
            evidence = _CapturingEvidence()
            controller._objective_evidence = evidence
            result, solver_seq, jt_seq = _make_degraded_result(request_step=0)

            status = controller._apply_sync_result(
                result, step=2, ball_pos=np.zeros(3), ball_vel=np.zeros(3),
            )

            assert status == "applied"
            assert np.array_equal(controller._U_buffer, jt_seq)
            assert not np.array_equal(controller._U_buffer, solver_seq)
            assert len(evidence.accepted) == 1
            accepted = evidence.accepted[0]
            assert accepted["source_offset"] == 0
            assert accepted["accepted_prefix_len"] == 5
            assert accepted["control_origin"] == "jt"
            assert accepted["solver_control_hash"] is None
            assert accepted["installed_source_hash"] == replan_core._array_sha256(
                jt_seq,
            )
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# S3：显式 timing 集中切换、停止决定与 JT 选择
# ──────────────────────────────────────────────────────────────────────
def _timed_result(
    *,
    length: int = 20,
    k_hit_new: int = 15,
    nu: int = _NU,
    solver_ok: bool = True,
    outcome: str = "ok",
    generation: int = 0,
    request_step: int = 0,
    failure_reason: str | None = None,
    error: str | None = None,
) -> PlanResult:
    """构造带可辨认行值的定时计划结果（第 0 列为绝对行号）。"""
    rows = np.arange(length, dtype=np.float64)
    u_buffer = np.zeros((length, nu), dtype=np.float64)
    u_buffer[:, 0] = rows
    u_mpc_full = np.full((length, nu), -1.0, dtype=np.float64)
    result = PlanResult(
        U_buffer=u_buffer,
        nu=nu,
        U_prev=u_buffer[:2].copy(),
        U_mpc_full=u_mpc_full,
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


def _make_timed_real(
    monkeypatch: pytest.MonkeyPatch,
    *,
    replan_interval: int = 5,
    total_horizon: int = 100,
    dt: float = 0.005,
    exhaustion_policy: Literal["jt", "stop"] = "jt",
    delays: tuple[float, ...] = (0.0,),
    submitted: list[int] | None = None,
    replan_plans: list[PlanResult] | None = None,
    first_plan: PlanResult | None = None,
    main_cutoff_step: int | None = None,
    first_response_pending: bool = True,
    no_follow_through: bool = True,
    strategies: StrategyConfig | None = None,
    capture_requests: list[PlanRequest] | None = None,
) -> tuple[MPCController, np.ndarray]:
    """构造真实 timed 控制器（受控 do_replan 队列 + 生产安装路径）。

    构造、``configure_timed_mode``、``begin_deferred_start``、
    ``activate_timed_serving`` 与首计划 ``accept_timed_result`` 全部走生产
    方法；只有昂贵求解 ``do_replan`` 用受控队列替换。``capture_requests``
    只记录提交给求解边界的完整请求快照，用于断言观测溯源，不改任何控制。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        replan_interval: 周期重规划间隔（绝对步）。
        total_horizon: 主规划期限 H。
        dt: 控制步长（虚拟时钟推进步长）。
        exhaustion_policy: 缓冲耗尽回退策略。
        delays: 重规划虚拟延迟循环序列。
        submitted: 可选列表，按调用顺序记录请求物理步。
        replan_plans: 受控重规划结果队列；None 时用首计划或默认受控计划。
        first_plan: 若给定，经生产 ``accept_timed_result`` 在 step 0 安装。
        main_cutoff_step: 主控制截止步；None 时取 ``total_horizon``。
        first_response_pending: 激活时是否等待首响应。
        no_follow_through: 是否禁用随挥（默认 True 保持旧节点语义）。
        strategies: 策略注入容器。
        capture_requests: 可选列表，记录每次提交给 ``do_replan`` 的请求快照。

    Returns:
        ``(已激活的控制器, 真实臂状态)``；调用方负责 ``stop``。
    """
    env = build_rm65_env()
    config = build_mpc_config(
        total_horizon=total_horizon,
        dt=dt,
        replan_interval=replan_interval,
    )
    config.no_follow_through = bool(no_follow_through)
    if replan_plans is not None:
        queue: list[PlanResult] = list(replan_plans)
    elif first_plan is not None:
        queue = [first_plan]
    else:
        queue = [_controlled_plan()]
    install_controlled_replan(monkeypatch, queue, submitted=submitted)
    if capture_requests is not None:
        controlled = mpc_controller_module.do_replan

        def _recording_do_replan(
            request: PlanRequest, *args: Any, **kwargs: Any,
        ) -> PlanResult:
            capture_requests.append(copy.deepcopy(request))
            return controlled(request, *args, **kwargs)

        monkeypatch.setattr(
            mpc_controller_module, "do_replan", _recording_do_replan,
        )
    controller = make_mpc(env, config, strategies=strategies)
    configure_timed(
        controller, delays=delays, exhaustion_policy=exhaustion_policy,
    )
    arm_state = env.get_arm_state()
    begin_timed(controller, BALL_POS, BALL_VEL, arm_state)
    # helper 的 activate_timed 不暴露 first_response_pending，这里直接调用
    # 生产方法保持“等待首响应”语义可配。
    controller.activate_timed_serving(
        0.0,
        main_cutoff_step=main_cutoff_step,
        first_response_pending=first_response_pending,
    )
    if first_plan is not None:
        accepted = copy.deepcopy(first_plan)
        accepted.timing = PlanTiming(0, 0.0, 0.0, 0)
        assert accept_timed(
            controller, accepted, physical_step=0,
        ) == "applied"
    return controller, arm_state


def test_elapsed_prefix_is_never_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已消耗绝对前缀只裁去、不重播：首步从 origin+elapsed 行开始。"""
    controller, arm_state = _make_timed_real(monkeypatch)
    try:
        result = _timed_result(length=20, k_hit_new=15)
        result.timing = PlanTiming(0, 0.0, 0.0, 0)
        full_rows = result.U_buffer[:, 0].copy()

        status = controller.accept_timed_result(result, physical_step=3)

        assert status == "applied"
        assert np.array_equal(full_rows, np.arange(20, dtype=np.float64))
        assert np.array_equal(controller._U_buffer[:, 0], full_rows[3:])
        first = controller._timed_step(np.zeros(3), np.zeros(3), arm_state, 3)
        second = controller._timed_step(np.zeros(3), np.zeros(3), arm_state, 4)
        assert first.u_cmd[0] == full_rows[3]
        assert second.u_cmd[0] == full_rows[4]
        assert first.u_cmd[0] != full_rows[0]
    finally:
        controller.stop()


def test_rejected_candidate_preserves_all_active_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """过期候选被拒时不得局部改写任何已生效计划字段。"""
    first_plan = _timed_result(length=10, k_hit_new=17)
    controller, arm_state = _make_timed_real(
        monkeypatch, first_plan=first_plan,
    )
    try:
        # 真实投影：首计划在物理步 0 安装（start=0、hit=17），n=8 时投影到
        # 源行 8 并消费该行（之后 buffer_idx=9、k_hit=8）。
        controller._timed_step(np.zeros(3), np.zeros(3), arm_state, 8)
        before = {
            "U_buffer": controller._U_buffer.copy(),
            "buffer_idx": controller._buffer_idx,
            "k_hit": controller._k_hit,
            "p_hit": controller._p_hit.copy(),
            "n_des": controller._n_des.copy(),
            "plan_id": controller._active_plan_id,
            "source": controller._active_plan_control_source,
            "has_accepted": controller._timed_has_accepted_plan,
            "active_start": controller._active_buffer_start_step,
            "active_hit": controller._active_hit_step,
        }
        # 保持真实先前计划安装；过期候选用尚未接纳的新 request_id，避免
        # 复用首计划 request_id=0 先命中重复请求门禁而遮蔽原过期窗口覆盖。
        expired = _timed_result(length=10, k_hit_new=15)
        expired.timing = PlanTiming(1, 0.0, 0.0, 0)

        status = controller.accept_timed_result(expired, physical_step=11)

        assert status == "ignored"
        assert np.array_equal(controller._U_buffer, before["U_buffer"])
        assert controller._buffer_idx == before["buffer_idx"]
        assert controller._k_hit == before["k_hit"]
        assert np.array_equal(controller._p_hit, before["p_hit"])
        assert np.array_equal(controller._n_des, before["n_des"])
        assert controller._active_plan_id == before["plan_id"]
        assert controller._active_plan_control_source == before["source"]
        # 真实已接纳计划不得被拒收候选清除（旧替身初始为 False）。
        assert controller._timed_has_accepted_plan is True
        assert controller._active_buffer_start_step == before["active_start"]
        assert controller._active_hit_step == before["active_hit"]
        # 拒收必须来自候选源窗口耗尽（physical_step=11 已越过首计划源的
        # 10 行），不得被重复请求门禁提前遮蔽。
        assert controller._last_plan_outcome == "stale"
        diag = controller.diagnostic_snapshot()["controller"]
        assert diag["rejected_by_reason"] == {"timed_expired_prefix": 1}, (
            "R1-02：过期候选必须由源窗口耗尽原因码拒收；"
            f"实际 {diag['rejected_by_reason']!r}"
        )
        rejection = diag["rejection_records"][-1]
        assert rejection["reason"] == "timed_expired_prefix"
        assert rejection["step"] == 11
        assert rejection["elapsed"] == 11
        assert rejection["source"] == "U_buffer"
        assert rejection["source_len"] == 10
        assert "timed_duplicate_request" not in diag["rejected_by_reason"]
        request_entry = controller._timed_request_outcomes[1]
        assert request_entry["decision"] == "ignored"
        assert request_entry["reject_reason"] == "timed_expired_prefix"
    finally:
        controller.stop()


def test_stop_latch_wins_over_ready_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """停止决定锁存后：即使有可见结果也不消费、不再产生计划运动。"""
    submitted: list[int] = []
    first_plan = _timed_result(length=2, k_hit_new=20)
    controller, arm_state = _make_timed_real(
        monkeypatch,
        exhaustion_policy="stop",
        submitted=submitted,
        first_plan=first_plan,
    )
    try:
        # 真实耗尽 2 行缓冲：n=0/1 消费，n=2 进入 stopping 并锁存。
        step_result = controller.step(
            BALL_POS, BALL_VEL, arm_state, physical_step=0,
        )
        assert step_result.control_source == "accepted_plan"
        controller.step(BALL_POS, BALL_VEL, arm_state, physical_step=1)
        exhausted = controller.step(
            BALL_POS, BALL_VEL, arm_state, physical_step=2,
        )
        assert exhausted.phase == "policy_stop"
        assert controller.timed_stop_reason == "plan_exhausted"
        assert submitted == []

        controller._replan_mode.submit(_make_request(step=0))
        assert controller._replan_mode.has_result() is True

        step_result = controller._timed_step(
            np.zeros(3), np.zeros(3), arm_state, 5,
        )

        assert step_result.phase == "policy_stop"
        assert step_result.control_source == "policy_stop"
        assert np.array_equal(
            step_result.u_cmd, controller._hold_control(arm_state),
        )
        assert controller._replan_mode.has_result() is True
        # 停止锁存后控制步不得再提交新请求（submitted 只有测试手动提交的一条）。
        assert len(submitted) == 1
        assert controller._timed_last_submit_step is None
    finally:
        controller.stop()


def test_current_error_terminates_but_stale_error_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """当前代求解错误必须终止；旧代错误只记拒收、不终止尝试。"""
    current, _arm_state = _make_timed_real(monkeypatch)
    try:
        current_error = _timed_result(
            length=0, outcome="error", error="solver boom", k_hit_new=0,
        )
        current_error.timing = PlanTiming(0, 0.0, 0.0, 0)
        status = current.accept_timed_result(current_error, physical_step=0)
        assert status == "error"
        assert current._done is True
        assert current._planning_failed is True
        assert current._planning_error == "solver boom"
    finally:
        current.stop()

    stale, _arm_state = _make_timed_real(monkeypatch)
    try:
        # 生产代码当前没有 timed 代际自增路径；显式固定该依赖读数，
        # 不替代任何构造/安装事实（本用例只验证代际门禁）。
        monkeypatch.setattr(stale, "_timed_generation", 1)
        stale_error = _timed_result(length=0, outcome="error", k_hit_new=0)
        stale_error.generation = 0
        stale_error.timing = PlanTiming(0, 0.0, 0.0, 0)
        status = stale.accept_timed_result(stale_error, physical_step=0)
        assert status == "ignored"
        assert stale._done is False
        assert stale._planning_failed is False
        assert stale._last_plan_outcome == "stale"
    finally:
        stale.stop()


def test_timed_degraded_uses_actual_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """降级候选只装实际 U_buffer；不得用 U_mpc_full 换取未来控制。"""
    controller, _arm_state = _make_timed_real(monkeypatch)
    try:
        result = _timed_result(length=12, k_hit_new=10, solver_ok=False)
        result.timing = PlanTiming(0, 0.0, 0.0, 0)
        buffer_rows = result.U_buffer[:, 0].copy()

        status = controller.accept_timed_result(result, physical_step=2)

        assert status == "applied"
        assert np.array_equal(controller._U_buffer[:, 0], buffer_rows[2:])
        assert not np.array_equal(
            controller._U_buffer[:, 0], result.U_mpc_full[:, 0],
        )
        assert controller._warm_start_source.source_kind == "jt"
    finally:
        controller.stop()


def test_jt_formula_matches_existing_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """计划耗尽后的 JT 控制复用原 fallback 原语，且只取已接受目标。"""
    first_plan = _timed_result(length=6, k_hit_new=20)
    controller, arm_state = _make_timed_real(
        monkeypatch, delays=(1.0,), first_plan=first_plan,
    )
    try:
        # H=6 行计划在 n=0..5 被真实消费；n=5 的周期重规划因 1.0s
        # 虚拟延迟尚不可见，n=6 时缓冲耗尽且 k_hit 仍为正。
        for n in range(6):
            controller.step(
                BALL_POS, BALL_VEL, arm_state, physical_step=n,
            )
        expected = controller._compute_buffer_fallback(arm_state)

        step_result = controller.step(
            BALL_POS, BALL_VEL, arm_state, physical_step=6,
        )

        # R2-02：JT 耗尽来源按原计划字面为 buffer_fallback（公式不变）。
        assert step_result.control_source == "buffer_fallback"
        assert np.array_equal(step_result.u_cmd, expected)
        assert controller._timed_jt_active is True
        assert step_result.plan_id == controller._active_plan_id
    finally:
        controller.stop()

    early, early_arm = _make_timed_real(monkeypatch)
    try:
        waiting = early._timed_step(
            np.zeros(3), np.zeros(3), early_arm, 3,
        )
        assert waiting.control_source == "startup_hold"
        assert waiting.phase == "waiting"
        assert early._timed_jt_active is False
    finally:
        early.stop()


def test_expired_first_plan_resubmits_from_current_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """首包过期后从当前观测重提，仍标首次、按剩余预算，且不在同边界重复提交。

    R1-04 后，零延迟重提在同一边界就绪时立即消费（不得拖到下一步），
    因此本用例断言重提后立即安装而不是保持 startup_hold。
    """
    captured: list[PlanRequest] = []
    controller, arm_state = _make_timed_real(
        monkeypatch,
        total_horizon=100,
        capture_requests=captured,
    )
    try:
        expired = _timed_result(length=0, k_hit_new=0)
        expired.timing = PlanTiming(0, 0.0, 0.0, 0)
        assert controller.accept_timed_result(
            expired, physical_step=0,
        ) == "ignored"
        ball = np.array([0.31, -0.55, 2.02])

        step_result = controller._timed_step(
            ball, np.zeros(3), arm_state, 0,
        )

        # R1-04：重提结果零延迟即可见，同边界先消费新候选再进入旧缓冲。
        assert step_result.control_source == "accepted_plan"
        assert len(captured) == 1
        request = captured[0]
        assert request.step == 0
        assert request.is_first_plan is True
        assert request.k_hit_current == 100
        assert np.array_equal(request.ball_pos, ball)
        assert np.array_equal(request.x_current, arm_state)
        assert request.U_prev.shape == (0, _NU)
        controller._timed_step(ball, np.zeros(3), arm_state, 0)
        assert len(captured) == 1
    finally:
        controller.stop()


def test_late_first_plan_uses_absolute_replan_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """迟到首计划被接受后，仍按发球绝对步的 replan 边界提交。"""
    submitted: list[int] = []
    controller, arm_state = _make_timed_real(
        monkeypatch,
        replan_interval=5,
        total_horizon=100,
        submitted=submitted,
    )
    try:
        result = _timed_result(length=30, k_hit_new=20)
        result.timing = PlanTiming(0, 0.0, 0.0, 0)
        assert controller.accept_timed_result(
            result, physical_step=7,
        ) == "applied"

        controller._timed_step(np.zeros(3), np.zeros(3), arm_state, 8)
        controller._timed_step(np.zeros(3), np.zeros(3), arm_state, 9)
        assert submitted == []
        controller._timed_step(np.zeros(3), np.zeros(3), arm_state, 10)

        assert len(submitted) == 1
        assert submitted[0] == 10
        # 迟到重规划仍是普通重规划（非首计划），绝对边界为当前物理步。
        submits = _submit_events(controller)
        assert submits[0]["request_step"] == 10
        assert submits[0]["is_first_plan"] is False
    finally:
        controller.stop()


def test_wait_consumes_original_planning_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """等待首计划消耗原规划期限；到期锁存无可用首计划，不重置期限。"""
    submitted: list[int] = []
    controller, arm_state = _make_timed_real(
        monkeypatch,
        replan_interval=5,
        total_horizon=20,
        submitted=submitted,
    )
    try:
        before = controller._timed_deadline_step

        waiting = controller._timed_step(
            np.zeros(3), np.zeros(3), arm_state, 19,
        )
        assert waiting.control_source == "startup_hold"
        outcome = controller._timed_step(
            np.zeros(3), np.zeros(3), arm_state, 20,
        )

        assert controller._timed_deadline_step == before == 20
        assert outcome.phase == "policy_stop"
        assert controller.timed_stop_reason == "no_usable_initial_plan"
        assert submitted == []
    finally:
        controller.stop()


def test_late_acceptance_does_not_extend_main_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """迟到接纳不得延长主控制截止；截止步给出明确结束。"""
    controller, arm_state = _make_timed_real(
        monkeypatch, total_horizon=100, main_cutoff_step=12,
    )
    try:
        result = _timed_result(length=30, k_hit_new=20)
        result.timing = PlanTiming(0, 0.0, 0.0, 0)
        assert controller.accept_timed_result(
            result, physical_step=10,
        ) == "applied"

        inside = controller._timed_step(
            np.zeros(3), np.zeros(3), arm_state, 11,
        )
        assert inside.phase != "done"
        cutoff = controller._timed_step(
            np.zeros(3), np.zeros(3), arm_state, 12,
        )

        assert controller._timed_main_cutoff_step == 12
        assert cutoff.phase == "done"
        assert cutoff.control_source == "hold"
        assert controller.timed_stop_reason == "main_cutoff"
    finally:
        controller.stop()


# ──────────────────────────────────────────────────────────────────────
# R2 回归：首包重试不得跳过 future ready、随挥/截止/耗尽来源语义
# （对应 review.md “Codex第2轮 R2-01 / R2-02”）
# ──────────────────────────────────────────────────────────────────────
def _submit_events(controller: MPCController) -> list[dict[str, object]]:
    """读取生产 ``request_log`` 中的提交事件（不做实现自比）。"""
    mode = controller._replan_mode
    return [
        event for event in mode.request_log if event["event"] == "submit"
    ]


def test_r2_retry_never_skips_future_ready_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-01：普通拒绝后的重提只按真实推进时钟提交，不推进到 future ready。

    旧实现 ``poll_timed_service_result`` 会把虚拟时钟直接设到 ready 时刻，
    造成下一 step 时钟倒退、同一物理步重复提交或跳过中间物理步。修复后：
    每个物理边界时钟严格为 ``release + n*dt``，重提提交时刻等于该边界，
    同一边界最多一次提交，ready 只在真实推进后可见。
    """
    controller, arm_state = _make_timed_real(
        monkeypatch,
        replan_interval=5,
        total_horizon=20,
        dt=0.1,
        delays=(0.2,),
        replan_plans=[_timed_result(length=0, k_hit_new=5)],
        first_response_pending=False,
    )
    try:
        clocks: list[float] = []
        for n in range(6):
            result = controller.step(
                BALL_POS, BALL_VEL, arm_state, physical_step=n,
            )
            clocks.append(controller._replan_mode.clock)
            submits = _submit_events(controller)
            if n == 0:
                # 首边界提交一次；零延迟/未来延迟都不得同边界二次提交。
                assert len(submits) == 1
                assert submits[0]["request_step"] == 0
                assert result.control_source == "startup_hold"
                # 在途结果未到可见时刻：busy=True 保证同一边界不会二次提交。
                assert controller._replan_mode.is_busy()
                assert controller._replan_mode.pending_ready_runtime_s == (
                    pytest.approx(0.2)
                )
                assert controller._replan_mode.clock == 0.0
            if n == 1:
                # 真实推进 0.1s < ready(0.2s)，不得因重试而把时钟快进到 0.2。
                assert controller._replan_mode.clock == pytest.approx(0.1)
                assert controller._replan_mode.is_busy()
                assert len(submits) == 1, "同一边界不应重复提交"
            if n == 2:
                # 0.2s 可见时刻才可能消费（普通拒绝按过期前缀忽略），但重提
                # 仍受重规划节奏约束，不得在非 RI 边界提交。
                assert controller._replan_mode.clock == pytest.approx(0.2)
                assert not controller._replan_mode.is_busy()
                assert len(submits) == 1
            if n == 5:
                # 下一个 RI 绝对边界：提交时刻必须是当前真实推进时刻 0.5s。
                assert len(submits) == 2
                assert submits[1]["request_step"] == 5
                assert submits[1]["submitted_runtime_s"] == pytest.approx(
                    0.5,
                )
                assert submits[1]["ready_runtime_s"] == pytest.approx(0.7)
        assert clocks == sorted(clocks)
        assert clocks[5] == pytest.approx(0.5)
    finally:
        controller.stop()


def test_r2_timed_jt_exhaustion_source_is_buffer_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-02：原计划耗尽回退来源保持 ``buffer_fallback`` 并关联已接受计划。"""
    first_plan = _timed_result(length=1, k_hit_new=7)
    controller, arm_state = _make_timed_real(
        monkeypatch,
        replan_interval=5,
        total_horizon=20,
        dt=0.1,
        exhaustion_policy="jt",
        replan_plans=[_timed_result(length=0, k_hit_new=5)],
        first_plan=first_plan,
    )
    try:
        # 先真实消费唯一一行，再在下一绝对步检查缓冲耗尽回退。
        controller._timed_step(np.zeros(3), np.zeros(3), arm_state, 0)
        expected = controller._compute_buffer_fallback(arm_state)

        result = controller._timed_step(
            np.zeros(3), np.zeros(3), arm_state, 1,
        )

        assert result.control_source == "buffer_fallback"
        assert result.plan_id == controller._active_plan_id
        assert result.info["timed_jt_active"] is True
        # 公式本身不变：与既有 fallback 原语逐位一致。
        assert np.array_equal(result.u_cmd, expected)
    finally:
        controller.stop()


def test_r2_timed_follow_through_uses_original_policy_until_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-02：timed 模式恢复原 FollowThroughPolicy，求解截止 H 后不再提交。

    构造：H=10、follow=3、截止 H+follow=13；已接纳 10 行计划。k_hit 在
    n=9 触发 planned 随挥，随后 3 步沿用原随挥控制，n=12 正常完成；
    n>=H 期间不得再提交任何重规划请求（旧实现会提交 remaining=0 请求）。
    """
    submitted: list[int] = []
    world = prepare_r1d_right_world()
    config = build_r1d_right_mpc_config(
        world, total_horizon=10, replan_interval=5,
    )
    config.no_follow_through = False
    config.follow_through_steps = 3
    # R1D 右臂是 7/7 维（关节/控制），与 RM65 的 6 维用例严格分开。
    strategies = StrategyConfig(
        follow_through=PlannedFollowThrough(
            follow_through_steps=3,
            follow_trigger="planned",
            dt=0.005,
            is_position_mode=bool(config.is_position_mode),
            NQ=7,
            NU=7,
        ),
    )
    install_controlled_replan(
        monkeypatch,
        [_timed_result(length=0, k_hit_new=5, nu=7)],
        submitted=submitted,
    )
    controller = make_mpc(
        world.planning,
        config,
        robot_limits=world.limits,
        strategies=strategies,
    )
    arm_state = world.planning.get_arm_state()
    try:
        configure_timed(controller, delays=(0.0,), exhaustion_policy="jt")
        begin_timed(controller, BALL_POS, BALL_VEL, arm_state)
        controller.activate_timed_serving(
            0.0, main_cutoff_step=13, first_response_pending=False,
        )
        accepted = _timed_result(length=10, k_hit_new=10, nu=7)
        accepted.timing = PlanTiming(0, 0.0, 0.0, 0)
        assert accept_timed(
            controller, accepted, physical_step=0,
        ) == "applied"

        phases: list[str] = []
        sources: list[str] = []
        for n in range(14):
            step = controller.step(
                np.array([0.0, 0.5, 1.0]), np.zeros(3), arm_state,
                physical_step=n,
            )
            phases.append(step.phase)
            sources.append(step.control_source)
            if n < 9:
                assert "follow_through" not in sources

        assert controller._follow_through.follow_through_start == 9
        # 原策略语义：step_in_follow=0 触发步，随后 1..3 继续，>3 完成。
        assert phases[9:13] == ["follow_through"] * 4
        assert sources[9:13] == ["follow_through"] * 4
        assert phases[13] == "done"
        assert controller._done is True
        # 求解截止 H=10：随挥期间不再提交重规划请求。
        assert all(step < 10 for step in submitted), submitted
        # 旧实现会在 n=10 用 remaining=0 提交并产生 planner_error；这里必须没有。
        assert controller.timed_stop_reason is None
    finally:
        controller.stop()


# ──────────────────────────────────────────────────────────────────────
# S2/S3：候选替换边界与安装长度（time-plan-handoff-v1）
# ──────────────────────────────────────────────────────────────────────


def _install_rows(*, row_base: float, length: int) -> np.ndarray:
    """构造行首可辨识的控制序列（第一列 = row_base + 行号）。"""
    rows = np.zeros((length, _NU), dtype=np.float64)
    rows[:, 0] = row_base + np.arange(length, dtype=np.float64)
    return rows


def _rows_sha256(rows: np.ndarray) -> str:
    """独立计算控制序列 sha256（与生产哈希同一约定，不做实现自比）。"""
    array = np.ascontiguousarray(np.asarray(rows, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _candidate_result(
    *,
    solver_rows: np.ndarray,
    fallback_rows: np.ndarray,
    k_hit_new: int,
    request_step: int,
    solver_ok: bool = True,
    generation: int = 0,
) -> PlanResult:
    """受控候选结果：U_mpc_full（求解器源）与 U_buffer（回退源）可分别辨识。"""
    return PlanResult(
        U_buffer=np.asarray(fallback_rows, dtype=np.float64).copy(),
        U_prev=np.zeros((0, _NU), dtype=np.float64),
        U_mpc_full=np.asarray(solver_rows, dtype=np.float64).copy(),
        nu=_NU,
        k_hit_new=int(k_hit_new),
        p_hit_new=np.array([0.40, -0.20, 1.10]),
        v_ball_hit_new=np.array([-1.0, 0.0, 0.0]),
        n_des_new=np.array([0.0, 1.0, 0.0]),
        request_step=int(request_step),
        generation=int(generation),
        solver_ok=bool(solver_ok),
    )


def _stub_first_plan(
    monkeypatch: pytest.MonkeyPatch, rows: np.ndarray,
) -> None:
    """用受控结果替换首计划求解（真实构造，避免跑真实 iLQR）。"""
    install_controlled_replan(
        monkeypatch,
        _candidate_result(
            solver_rows=rows,
            fallback_rows=rows,
            k_hit_new=40,
            request_step=0,
        ),
    )


def test_replacement_starts_at_accepted_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3：n=8 换计划后按安装边界取新缓冲第 0 行；拒收保持旧锚点与 warm start。"""

    env = build_rm65_env()
    config = build_mpc_config()
    config.replan_interval = 200  # 只观察安装锚点，屏蔽周期重规划
    config.no_follow_through = True
    _stub_first_plan(monkeypatch, _install_rows(row_base=0.0, length=20))
    mpc = make_mpc(env, config)
    arm_state = env.get_arm_state()
    try:
        mpc.start(BALL_POS, BALL_VEL, arm_state)
        consumed = [
            float(
                mpc.step(
                    BALL_POS, BALL_VEL, arm_state, physical_step=n,
                ).u_cmd[0]
            )
            for n in range(8)
        ]
        assert consumed == [float(index) for index in range(8)]
        assert mpc._active_buffer_start_step == 0

        # 候选替换：请求在边界 0 提交（request_step=0），安装于边界 n=8
        # （elapsed=8 → 新缓冲行 0 对应源第 8 行）。
        replacement_source = _install_rows(row_base=100.0, length=20)
        replacement = _candidate_result(
            solver_rows=replacement_source,
            fallback_rows=_install_rows(row_base=9000.0, length=20),
            k_hit_new=40,
            request_step=0,
        )
        assert mpc._apply_async_result(replacement, 8) == "applied"
        assert mpc._active_buffer_start_step == 8
        assert mpc._active_hit_step == 40
        np.testing.assert_array_equal(
            mpc._U_buffer, replacement_source[8:20],
        )

        at_boundary = mpc.step(
            BALL_POS, BALL_VEL, arm_state, physical_step=8,
        )
        assert float(at_boundary.u_cmd[0]) == 108.0, (
            "n=8 边界必须取新安装缓冲第 0 行（源第 8 行），"
            "不是旧缓冲第 8 行（8.0）"
        )
        assert at_boundary.accepted_buffer_index == 0
        assert at_boundary.plan_id == mpc._active_plan_id

        # 拒收的候选：request_step 比当前边界晚 → 负 elapsed，必须零副作用。
        old_buffer = mpc._U_buffer.copy()
        old_warm_source = mpc._warm_start_source
        old_warm_step = mpc._warm_start_installed_step
        rejected = _candidate_result(
            solver_rows=_install_rows(row_base=500.0, length=5),
            fallback_rows=_install_rows(row_base=8000.0, length=5),
            k_hit_new=40,
            request_step=10,
        )
        assert mpc._apply_async_result(rejected, 9) == "ignored"
        np.testing.assert_array_equal(mpc._U_buffer, old_buffer)
        assert mpc._active_buffer_start_step == 8
        assert mpc._active_hit_step == 40
        assert mpc._warm_start_source is old_warm_source
        assert mpc._warm_start_installed_step == old_warm_step

        next_boundary = mpc.step(
            BALL_POS, BALL_VEL, arm_state, physical_step=9,
        )
        assert float(next_boundary.u_cmd[0]) == 109.0
        assert next_boundary.accepted_buffer_index == 1
    finally:
        mpc.stop()


def test_install_lengths_use_shared_candidate_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S2：ri=3、裁后 17 行 → ordinary 12 行、timed 17 行；degraded 用回退源。"""

    # (1) ordinary solver_ok=True：安装 U_mpc_full 的 elapsed 切片，取 6*ri→12 行。
    env = build_rm65_env()
    config = build_mpc_config()
    config.replan_interval = 3
    config.no_follow_through = True
    _stub_first_plan(monkeypatch, _install_rows(row_base=0.0, length=20))
    evidence = _CapturingEvidence()
    mpc = make_mpc(env, config, objective_evidence=evidence)
    try:
        mpc.start(BALL_POS, BALL_VEL, env.get_arm_state())
        solver_rows = _install_rows(row_base=1000.0, length=25)
        fallback_rows = _install_rows(row_base=2000.0, length=25)
        candidate = _candidate_result(
            solver_rows=solver_rows,
            fallback_rows=fallback_rows,
            k_hit_new=40,
            request_step=0,
        )
        assert mpc._apply_async_result(candidate, 8) == "applied"
        expected = solver_rows[8:20]
        np.testing.assert_array_equal(mpc._U_buffer, expected)
        assert mpc._U_buffer.shape == (12, _NU)
        assert not np.array_equal(mpc._U_buffer, fallback_rows[8:20])
        accepted = evidence.accepted[-1]
        assert accepted["installed_prefix_len"] == 12
        assert accepted["installed_prefix_sha256"] == _rows_sha256(expected)
    finally:
        mpc.stop()

    # (2) ordinary degraded（solver_ok=False）：真实回退源 U_buffer 的 18 行。
    env = build_rm65_env()
    config = build_mpc_config()
    config.replan_interval = 3
    config.no_follow_through = True
    _stub_first_plan(monkeypatch, _install_rows(row_base=0.0, length=20))
    evidence = _CapturingEvidence()
    mpc = make_mpc(env, config, objective_evidence=evidence)
    try:
        mpc.start(BALL_POS, BALL_VEL, env.get_arm_state())
        failed_solver_rows = _install_rows(row_base=5000.0, length=25)
        jt_rows = _install_rows(row_base=3000.0, length=25)
        candidate = _candidate_result(
            solver_rows=failed_solver_rows,
            fallback_rows=jt_rows,
            k_hit_new=40,
            request_step=0,
            solver_ok=False,
        )
        assert mpc._apply_async_result(candidate, 5) == "applied"
        expected = jt_rows[5:23]
        np.testing.assert_array_equal(mpc._U_buffer, expected)
        assert mpc._U_buffer.shape == (18, _NU)
        assert not np.array_equal(
            mpc._U_buffer, failed_solver_rows[5:23],
        )
        accepted = evidence.accepted[-1]
        assert accepted["installed_prefix_len"] == 18
        assert accepted["installed_prefix_sha256"] == _rows_sha256(expected)
    finally:
        mpc.stop()

    # (3) timed：裁后 17 行必须整段安装（不做 ordinary 档位裁剪）。
    env = build_rm65_env()
    config = build_mpc_config()
    config.replan_interval = 3
    config.no_follow_through = True
    mpc = make_mpc(env, config)
    try:
        configure_timed(mpc)
        arm_state = env.get_arm_state()
        begin_timed(mpc, BALL_POS, BALL_VEL, arm_state)
        activate_timed(mpc)
        source_rows = _install_rows(row_base=7000.0, length=25)
        candidate = PlanResult(
            U_buffer=source_rows.copy(),
            U_prev=np.zeros((0, _NU)),
            U_mpc_full=_install_rows(row_base=9000.0, length=25),
            nu=_NU,
            k_hit_new=40,
            p_hit_new=np.array([0.40, -0.20, 1.10]),
            v_ball_hit_new=np.array([-1.0, 0.0, 0.0]),
            n_des_new=np.array([0.0, 1.0, 0.0]),
            request_step=0,
        )
        candidate.timing = PlanTiming(
            request_id=0,
            submitted_runtime_s=0.0,
            ready_runtime_s=0.0,
            origin_step=0,
        )
        assert mpc.accept_timed_result(candidate, physical_step=8) == "applied"
        expected = source_rows[8:25]
        np.testing.assert_array_equal(mpc._U_buffer, expected)
        assert mpc._U_buffer.shape == (17, _NU)
        ledger = mpc.timed_request_ledger
        assert ledger[0]["source_prefix_sha256"] == _rows_sha256(expected)
        assert ledger[0]["accepted_prefix_len"] == 17
    finally:
        mpc.stop()
