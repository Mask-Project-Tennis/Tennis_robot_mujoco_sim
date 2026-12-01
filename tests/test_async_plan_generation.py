"""B4/S10：异步规划代际、短前缀应用、终止可见性与远段 JT 装配测试。

本文件对应 S10（异步规划结论被静默丢弃 / 规划异常不可见 / stop 超时双 worker /
refine 建议覆写控制事实 / 远段参考量错误）的测试合同，全部为快速单元级用例，
不加载 MuJoCo 模型、不启动真实回合：

- ``MPCController._apply_async_result`` 在 ``object.__new__`` 实例上直接验证
  纯决策语义（代际门禁、终止先于拒绝、buffer 档位、短前缀标志、k_hit 修正）；
- ``AsyncReplanner`` 用假环境 + 假 replan_fn + ``threading.Event`` 屏障验证
  发布/丢弃/超时保留/拒绝重启，所有时序由事件与 join 确定，不使用 sleep 轮询；
- ``do_replan`` 用 monkeypatch 替换击打点搜索与 JT 初始化，只验证 B-008
  参考量与 B-002 双倍 horizon 的装配，不跑真实求解器。

测试纪律：不伪造控制（不补齐/重复/外推行）、不强杀线程、不按名称杀进程、
不改 ``do_replan`` 签名；自建后台线程在 finally 中释放。
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt import replan_core
from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
from src.ilqt.mpc_controller import MPCController
from src.ilqt.tube_types import ReplanState

_NU = 6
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


def _make_controller(*, generation: int = 1, replan_interval: int = 5) -> MPCController:
    """用 ``object.__new__`` 构造只带 apply 路径依赖的 MPCController 替身。

    不调用真实构造函数（避免加载 MuJoCo 模型），只注入
    ``_apply_async_result`` / ``_terminal_step_result`` 所需的字段。
    """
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
    controller._env = SimpleNamespace(set_ball_state=lambda *args, **kwargs: None)
    return controller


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

    def test_prefix_below_one_tier_is_applied_and_marks_short(self) -> None:
        """8 行可用前缀 → 取档位 1*ri=5 行，标记短前缀并修正 k_hit。"""
        controller = _make_controller(replan_interval=5)
        controller._k_hit = 26
        full = np.arange(10 * _NU, dtype=np.float64).reshape(10, _NU)
        result = PlanResult(request_step=3, k_hit_new=23, generation=1, U_mpc_full=full)

        status = controller._apply_async_result(result, step=5)

        assert status == "applied"
        assert controller._async_prefix_len == 5
        assert controller._U_buffer.shape == (5, _NU)
        # elapsed=2，只允许真实行：U_mpc_full[2:7]，不补齐、不外推。
        assert np.array_equal(controller._U_buffer, full[2:7])
        assert controller._async_short_prefix is True
        assert controller._k_hit == 21
        assert controller._replan_state.k_hit_new == 21
        assert controller._buffer_idx == 0
        assert controller._last_applied_generation == 1

    def test_largest_fitting_tier_selected_and_short_flag_cleared(self) -> None:
        """20 行可用前缀 → 档位 4*ri=20 行；长前缀应用后清除旧短前缀标志。"""
        controller = _make_controller(replan_interval=5)
        controller._async_short_prefix = True
        controller._k_hit = 80
        full = np.arange(21 * _NU, dtype=np.float64).reshape(21, _NU)
        result = PlanResult(request_step=1, k_hit_new=60, generation=1, U_mpc_full=full)

        status = controller._apply_async_result(result, step=2)

        assert status == "applied"
        assert controller._async_prefix_len == 20
        assert np.array_equal(controller._U_buffer, full[1:21])
        assert controller._async_short_prefix is False
        assert controller._k_hit == 59

    def test_single_row_prefix_is_applied(self) -> None:
        """只剩 1 行真实前缀也应应用（1..N 行合同），且标记短前缀。"""
        controller = _make_controller(replan_interval=5)
        full = np.arange(6 * _NU, dtype=np.float64).reshape(6, _NU)
        result = PlanResult(request_step=0, k_hit_new=100, generation=1, U_mpc_full=full)

        status = controller._apply_async_result(result, step=5)

        assert status == "applied"
        assert controller._async_prefix_len == 1
        assert np.array_equal(controller._U_buffer, full[5:6])
        assert controller._async_short_prefix is True


# ──────────────────────────────────────────────────────────────────────
# S10-1b：refine 建议只记录、不覆写控制事实（B-007）
# ──────────────────────────────────────────────────────────────────────
class TestRefineAdviceDoesNotOverride:
    """refine 产物只存为建议，控制事实/buffer 仍来自本次求解结果。"""

    def test_sync_refine_advice_is_stored_but_not_applied(self) -> None:
        """同步应用路径：advice 不覆写 p_hit/k_hit/buffer（B-007）。"""
        controller = _make_controller(generation=0)
        advice = SimpleNamespace(
            p_hit=np.array([9.0, 9.0, 9.0]),
            k_hit=7,
            log="swapped",
        )
        controller._refiner = SimpleNamespace(refine=lambda **kwargs: advice)
        controller._robot_limits = None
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
        assert np.array_equal(controller._replan_state.p_hit_new, result.p_hit_new)
        assert controller._replan_state.k_hit_new == 40
        # 建议被保存，且 buffer 仍来自 result
        assert controller._refine_suggestion is advice
        assert np.array_equal(controller._U_buffer, result.U_buffer)
        assert controller._buffer_idx == 0


# ──────────────────────────────────────────────────────────────────────
# S10-2：无效结果拒绝（不得污染 buffer / 目标）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncInvalidResultRejection:
    """负 elapsed / 越过击球步 / 越界 / 空前缀必须拒绝且不改控制事实。"""

    def _assert_untouched(self, controller: MPCController, buffer_before: np.ndarray) -> None:
        """断言无效结果没有改写 buffer 与 k_hit。"""
        assert np.array_equal(controller._U_buffer, buffer_before)
        assert controller._k_hit == 42
        assert controller._async_prefix_len == 0
        assert controller._done is False

    def test_negative_elapsed_is_ignored(self) -> None:
        """request_step 晚于当前步（时钟倒流）→ ignored。"""
        controller = _make_controller()
        buffer_before = np.full((10, _NU), 0.5)
        controller._U_buffer = buffer_before.copy()
        result = PlanResult(request_step=9, k_hit_new=30, generation=1, U_mpc_full=np.ones((10, _NU)))

        status = controller._apply_async_result(result, step=4)

        assert status == "ignored"
        self._assert_untouched(controller, buffer_before)

    def test_elapsed_beyond_hit_step_is_ignored(self) -> None:
        """elapsed 越过击球步（结果已过期）→ ignored。"""
        controller = _make_controller()
        buffer_before = np.full((10, _NU), 0.5)
        controller._U_buffer = buffer_before.copy()
        result = PlanResult(request_step=0, k_hit_new=10, generation=1, U_mpc_full=np.ones((10, _NU)))

        status = controller._apply_async_result(result, step=20)

        assert status == "ignored"
        self._assert_untouched(controller, buffer_before)

    def test_control_sequence_overrun_is_ignored(self) -> None:
        """elapsed >= len(U_mpc_full)（控制序列越界）→ ignored。"""
        controller = _make_controller()
        buffer_before = np.full((10, _NU), 0.5)
        controller._U_buffer = buffer_before.copy()
        result = PlanResult(request_step=0, k_hit_new=40, generation=1, U_mpc_full=np.ones((30, _NU)))

        status = controller._apply_async_result(result, step=30)

        assert status == "ignored"
        self._assert_untouched(controller, buffer_before)

    def test_empty_control_sequence_is_ignored(self) -> None:
        """空控制序列（elapsed>=0 即越界）→ ignored，不应用空 buffer。"""
        controller = _make_controller()
        buffer_before = np.full((10, _NU), 0.5)
        controller._U_buffer = buffer_before.copy()
        result = PlanResult(request_step=0, k_hit_new=30, generation=1)

        status = controller._apply_async_result(result, step=0)

        assert status == "ignored"
        self._assert_untouched(controller, buffer_before)


# ──────────────────────────────────────────────────────────────────────
# S10-3：代际门禁（迟到跨代结果丢弃）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncGenerationGate:
    """旧代际结果不得影响当前回合控制事实。"""

    def test_stale_generation_result_is_ignored(self) -> None:
        """当前代际=2、结果代际=1 → ignored，buffer/k_hit 不变。"""
        controller = _make_controller(generation=2)
        buffer_before = np.full((10, _NU), 0.5)
        controller._U_buffer = buffer_before.copy()
        result = PlanResult(request_step=0, k_hit_new=30, generation=1, U_mpc_full=np.ones((10, _NU)))

        status = controller._apply_async_result(result, step=0)

        assert status == "ignored"
        assert np.array_equal(controller._U_buffer, buffer_before)
        assert controller._k_hit == 42
        assert controller._last_applied_generation == 0

    def test_current_generation_result_is_applied(self) -> None:
        """当前代际=2、结果代际=2 → applied 并记录代际。"""
        controller = _make_controller(generation=2)
        full = np.ones((10, _NU))
        result = PlanResult(request_step=0, k_hit_new=30, generation=2, U_mpc_full=full)

        status = controller._apply_async_result(result, step=0)

        assert status == "applied"
        assert controller._last_applied_generation == 2


# ──────────────────────────────────────────────────────────────────────
# S10-4：终止 outcome 可见（B-002）
# ──────────────────────────────────────────────────────────────────────
class TestAsyncTerminalOutcome:
    """error / unreachable 终止必须可见且先于长度/时效拒绝。"""

    def test_planning_error_is_terminal_and_visible(self) -> None:
        """error outcome 即使 k_hit_new=0、request_step=-1 也报告终止。"""
        controller = _make_controller()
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

    @pytest.mark.parametrize(
        ("result_kwargs", "expected_error"),
        [
            ({"failure_reason": "solver_not_ok"}, "solver_not_ok"),
            ({}, "planner_error"),
        ],
    )
    def test_planning_error_falls_back_to_reason(
        self, result_kwargs: dict[str, Any], expected_error: str
    ) -> None:
        """无 error 字段时回退 failure_reason，再回退 planner_error。"""
        controller = _make_controller()
        result = PlanResult(outcome="error", request_step=0, generation=1, **result_kwargs)

        status = controller._apply_async_result(result, step=0)

        assert status == "error"
        assert controller._planning_error == expected_error

    def test_unreachable_is_terminal_and_visible(self) -> None:
        """unreachable 在 k_hit_new=0 时不得被当成无效结果丢弃。"""
        controller = _make_controller()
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

    def test_degraded_outcome_is_applied_without_failure(self) -> None:
        """degraded 是非终止结果：正常应用，不置规划失败。"""
        controller = _make_controller()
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

    def test_terminal_step_result_holds_and_reports_outcome(self) -> None:
        """终止后 step 返回 hold + phase=done，并暴露 outcome/规划错误。"""
        controller = _make_controller()
        controller._done = True
        controller._ball_unreachable = True
        controller._last_plan_outcome = "unreachable"
        controller._planning_error = "ball_unreachable"
        controller._hold_control = lambda arm_state: np.zeros(_NU)  # type: ignore[method-assign]

        step_result = controller._terminal_step_result(np.zeros(2 * _NQ))

        assert step_result.phase == "done"
        assert step_result.k_hit == 0
        assert step_result.ball_unreachable is True
        assert step_result.info["plan_outcome"] == "unreachable"
        assert step_result.info["planning_error"] == "ball_unreachable"
        assert np.allclose(step_result.u_cmd, np.zeros(_NU))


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

    def test_degraded_installs_ubuffer_jt_not_failed_solver_sequence(self) -> None:
        """degraded：安装 U_buffer（JT）的 elapsed 切片，accepted 身份一致。"""
        controller = _make_controller(replan_interval=5)
        evidence = _CapturingEvidence()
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
        assert accepted["installed_source_hash"] == replan_core._array_sha256(jt_seq)
        assert controller._active_plan_control_source == "accepted_plan"
        assert controller._active_plan_id == accepted["plan_id"]

    def test_degraded_elapsed_beyond_jt_horizon_is_rejected(self) -> None:
        """elapsed 超出 JT 源长度 → 拒绝，不退化为安装失败 solver 序列。"""
        controller = _make_controller(replan_interval=5)
        evidence = _CapturingEvidence()
        controller._objective_evidence = evidence
        buffer_before = np.full((10, _NU), 0.5)
        controller._U_buffer = buffer_before.copy()
        result, solver_seq, _ = _make_degraded_result(request_step=0)

        status = controller._apply_async_result(result, step=6)  # elapsed=6 >= 5

        assert status == "ignored"
        assert np.array_equal(controller._U_buffer, buffer_before)
        assert controller._async_prefix_len == 0
        assert controller._k_hit == 42
        assert evidence.accepted == []
        # 失败 solver 序列（10 行）不得被当作可安装源。
        assert not np.array_equal(controller._U_buffer, solver_seq[:5])

    def test_degraded_empty_ubuffer_is_rejected_even_with_solver_sequence(self) -> None:
        """U_buffer 为空（无可安装 fallback）→ 拒绝，即使 U_mpc_full 非空。"""
        controller = _make_controller(replan_interval=5)
        buffer_before = np.full((10, _NU), 0.5)
        controller._U_buffer = buffer_before.copy()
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

    def test_solver_ok_still_installs_mpc_full_slice(self) -> None:
        """solver_ok=True：仍安装 U_mpc_full 的 elapsed 切片，忽略 U_buffer。"""
        controller = _make_controller(replan_interval=5)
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
        assert accepted["solver_control_hash"] == replan_core._array_sha256(full)
        assert accepted["installed_source_hash"] == replan_core._array_sha256(full)

    def test_sync_degraded_uses_ubuffer_with_matching_identity(self) -> None:
        """同步路径 degraded 已用 U_buffer；accepted 的 origin/hash/offset 吻合。"""
        controller = _make_controller(generation=0)
        evidence = _CapturingEvidence()
        controller._objective_evidence = evidence
        controller._refiner = SimpleNamespace(
            refine=lambda **kwargs: SimpleNamespace(
                p_hit=np.zeros(3), k_hit=0, log="ok",
            )
        )
        controller._robot_limits = None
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
        assert accepted["installed_source_hash"] == replan_core._array_sha256(jt_seq)
