"""B1/T2 热启动来源合同测试。

覆盖两层：
1. :class:`WarmStartSource` 值对象语义（拷贝只读、绝对步窗口、代际/耗尽）。
2. 控制器安装点语义：只有真实安装的首计划/同步/异步/JT 序列才更新来源；
   跨 FAR_JT 覆盖后旧首计划尾部不得再被当作 warm start；异步 offset 只按
   绝对 ``step - request_step`` 计算一次。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.ilqt.mpc_controller import MPCController
from src.ilqt.warm_start import SOURCE_KINDS, WarmStartSource


def _make_duck_controller(nu: int = 6) -> MPCController:
    """构造只带热启动字段的轻量控制器（不加载 MuJoCo 模型）。"""
    controller = object.__new__(MPCController)
    controller._NU = int(nu)
    controller._replanner = None
    controller._replan_state = None
    controller._U_prev = np.zeros((0, nu))
    controller._warm_start_source = None
    controller._warm_start_installed_step = None
    return controller


def _plan_result(
    controls: np.ndarray, *, request_step: int, solver_ok: bool = True,
    control_origin: str = "solver",
    fallback: np.ndarray | None = None,
) -> SimpleNamespace:
    """构造 PlanResult 兼容替身。"""
    return SimpleNamespace(
        U_mpc_full=np.array(controls, dtype=np.float64, copy=True),
        U_buffer=(
            np.array(controls, dtype=np.float64, copy=True)
            if fallback is None
            else np.array(fallback, dtype=np.float64, copy=True)
        ),
        request_step=int(request_step),
        solver_ok=bool(solver_ok),
        control_origin=str(control_origin),
    )


class TestWarmStartSourceContract:
    """值对象合同：只读拷贝 + 绝对时间轴窗口。"""

    def test_controls_are_copied_and_readonly(self) -> None:
        """构造后外部改写原数组不得影响来源，controls 只读。"""
        controls = np.arange(12, dtype=np.float64).reshape(4, 3)
        source = WarmStartSource(
            controls=controls, request_step=0, generation=1,
            source_kind="sync_accepted",
        )
        controls[0, 0] = 99.0
        assert source.controls[0, 0] == 0.0
        assert not source.controls.flags.writeable
        with pytest.raises(ValueError):
            source.controls[0, 0] = 1.0

    def test_remaining_uses_absolute_step(self) -> None:
        """remaining(step) 截掉 step-request_step 行，行 0 对应 request_step。"""
        controls = np.arange(60, dtype=np.float64).reshape(20, 3)
        source = WarmStartSource(
            controls=controls, request_step=100, generation=7,
            source_kind="async_accepted",
        )
        window = source.remaining(step=107, generation=7)
        assert window.shape == (13, 3)
        np.testing.assert_allclose(window[0], controls[7])
        np.testing.assert_allclose(window[-1], controls[-1])

    def test_remaining_rejects_step_before_request(self) -> None:
        """step < request_step 属调用方错误，必须拒绝。"""
        source = WarmStartSource(
            controls=np.zeros((5, 6)), request_step=10, generation=0,
            source_kind="jt",
        )
        with pytest.raises(ValueError):
            source.remaining(step=9, generation=0)

    def test_remaining_empty_on_generation_or_exhaustion(self) -> None:
        """代际不符/窗口耗尽返回正确 NU 的空序列。"""
        source = WarmStartSource(
            controls=np.zeros((5, 7)), request_step=10, generation=3,
            source_kind="first_plan",
        )
        assert source.remaining(step=12, generation=4).shape == (0, 7)
        assert source.remaining(step=15, generation=3).shape == (0, 7)
        assert source.remaining(step=999, generation=3).shape == (0, 7)

    def test_remaining_returns_no_alias(self) -> None:
        """返回值可写且修改不回写缓存。"""
        source = WarmStartSource(
            controls=np.ones((4, 6)), request_step=0, generation=0,
            source_kind="first_plan",
        )
        window = source.remaining(step=1, generation=0)
        window[:] = 5.0
        assert np.all(source.controls[1:] == 1.0)
        assert np.all(source.remaining(step=1, generation=0) == 1.0)

    def test_source_kind_validated(self) -> None:
        """source_kind 只能取合同枚举。"""
        with pytest.raises(ValueError):
            WarmStartSource(
                controls=np.zeros((1, 6)), request_step=0, generation=0,
                source_kind="unknown",
            )
        assert set(SOURCE_KINDS) == {
            "first_plan", "sync_accepted", "async_accepted", "jt",
        }

    @pytest.mark.parametrize("nu", [6, 7])
    def test_empty_controls_keeps_nu(self, nu: int) -> None:
        """空源序列仍保留 NU 列数。"""
        source = WarmStartSource(
            controls=np.zeros((0, nu)), request_step=0, generation=0,
            source_kind="first_plan",
        )
        assert source.remaining(step=0, generation=0).shape == (0, nu)


class TestControllerWarmStartInstall:
    """控制器安装点：只有真实安装才更新来源。"""

    def test_first_plan_then_far_jt_discards_stale_tail(self) -> None:
        """首计划被 step0 FAR_JT 覆盖后，request200 不得收到旧首计划尾部。"""
        controller = _make_duck_controller(nu=6)
        optimized = np.arange(120 * 6, dtype=np.float64).reshape(120, 6)
        first = _plan_result(optimized, request_step=0)
        controller._install_warm_start_source(
            first, 0, source_kind="first_plan",
        )
        assert controller._warm_start_source is not None
        assert controller._warm_start_source.source_kind == "first_plan"
        # 旧实现此时 _U_prev 仍有 100 行旧首计划尾部；新合同按绝对步取窗口。
        assert controller._warm_start_remaining(0).shape == (120, 6)

        jt = _plan_result(
            np.ones((40, 6)), request_step=0, control_origin="jt",
        )
        controller._install_warm_start_source(
            jt, 0, source_kind="sync_accepted",
        )
        assert controller._warm_start_source.source_kind == "jt"
        assert controller._warm_start_remaining(20).shape == (20, 6)
        # 连续 JT 到 180 后 request200：旧首计划尾部已过期，窗口为空。
        assert controller._warm_start_remaining(200).shape == (0, 6)
        assert controller._warm_start_remaining(39).shape == (1, 6)
        assert controller._warm_start_remaining(40).shape == (0, 6)

    def test_async_offset_applied_once_from_source_row(self) -> None:
        """异步 request100 接受于 107，request120 从源行 20 开始（非 27）。"""
        controller = _make_duck_controller(nu=6)
        controls = np.arange(140 * 6, dtype=np.float64).reshape(140, 6)
        accepted = _plan_result(controls, request_step=100)
        controller._install_warm_start_source(
            accepted, 107, source_kind="async_accepted", generation=0,
        )
        window = controller._warm_start_remaining(120)
        assert window.shape == (120, 6)
        np.testing.assert_allclose(window[0], controls[20])
        # 若按旧“先切 replan_interval 再按 elapsed 切”会从源行 27 开始；
        # 新合同只按绝对步 offset=20 切一次。
        assert not np.array_equal(window[0], controls[27])
        # 兼容投影是安装时刻（107）的未来窗口，不是请求窗口。
        np.testing.assert_allclose(controller._U_prev[0], controls[7])

    def test_degraded_install_uses_fallback_sequence(self) -> None:
        """solver_ok=False 时真实安装的是 U_buffer（JT fallback）。"""
        controller = _make_duck_controller(nu=6)
        garbage = np.full((30, 6), 9.0)
        fallback = np.ones((20, 6))
        degraded = _plan_result(
            garbage, request_step=5, solver_ok=False,
            control_origin="jt", fallback=fallback,
        )
        controller._install_warm_start_source(
            degraded, 5, source_kind="sync_accepted",
        )
        source = controller._warm_start_source
        assert source is not None
        assert source.source_kind == "jt"
        assert source.n_steps == 20
        np.testing.assert_allclose(source.controls, fallback)

    def test_build_request_ignores_stale_uprev_projection(self) -> None:
        """旧 ``_U_prev`` 尾部不得进入新请求（修复前该断言会失败）。"""
        controller = _make_duck_controller(nu=6)
        controller._U_prev = np.arange(100 * 6, dtype=np.float64).reshape(100, 6)
        controller._k_hit = 200
        controller._p_hit = np.zeros(3)
        controller._v_hit_desired = np.zeros(3)
        controller._n_des = np.zeros(3)
        controller._d_hat = np.array([0.0, 0.0, 1.0])
        request = controller._build_replan_request(
            np.zeros(3), np.zeros(3), np.zeros(12), step=200,
        )
        assert request.U_prev.shape == (0, 6)

    def test_no_install_leaves_no_source(self) -> None:
        """未真实安装时来源保持为空，不会凭空产生 warm start。"""
        controller = _make_duck_controller(nu=6)
        assert controller._warm_start_source is None
        assert controller._warm_start_remaining(0).shape == (0, 6)

    def test_empty_install_clears_source(self) -> None:
        """空控制序列安装（异常路径）清空来源，避免继续喂陈旧窗口。"""
        controller = _make_duck_controller(nu=6)
        controller._install_warm_start_source(
            _plan_result(np.ones((5, 6)), request_step=0), 0,
            source_kind="first_plan",
        )
        assert controller._warm_start_source is not None
        controller._install_warm_start_source(
            _plan_result(np.zeros((0, 6)), request_step=3), 3,
            source_kind="sync_accepted",
        )
        assert controller._warm_start_source is None

    @pytest.mark.parametrize("nu", [6, 7])
    def test_install_accepts_both_nu(self, nu: int) -> None:
        """6/7 维两种机器人控制序列均可登记。"""
        controller = _make_duck_controller(nu=nu)
        controls = np.ones((10, nu))
        controller._install_warm_start_source(
            _plan_result(controls, request_step=0), 0,
            source_kind="first_plan",
        )
        assert controller._warm_start_remaining(0).shape == (10, nu)


class TestWarmStartGenerationRefresh:
    """R1-S03：首计划登记 generation0 后 worker.start 升 1 的刷新语义。"""

    def test_refresh_rebuilds_source_with_current_generation(self) -> None:
        """刷新保留 controls/request_step/source_kind，只更新 generation。"""
        controller = _make_duck_controller()
        controls = np.arange(60, dtype=np.float64).reshape(10, 6)
        controller._replan_state = SimpleNamespace(U_prev=np.zeros((0, 6)))
        controller._warm_start_source = WarmStartSource(
            controls=controls, request_step=0, generation=0,
            source_kind="first_plan",
        )
        controller._replanner = SimpleNamespace(generation=1)

        controller._refresh_warm_start_generation(0)

        source = controller._warm_start_source
        assert source is not None
        assert source.generation == 1
        assert source.request_step == 0
        assert source.source_kind == "first_plan"
        np.testing.assert_array_equal(source.controls, controls)
        assert controller._warm_start_remaining(0).shape == (10, 6)
        assert controller._U_prev.shape == (10, 6)

    def test_refresh_noop_when_generation_matches(self) -> None:
        """代际已一致时不重建对象（避免无谓拷贝）。"""
        controller = _make_duck_controller()
        source = WarmStartSource(
            controls=np.zeros((4, 6)), request_step=0, generation=2,
            source_kind="sync_accepted",
        )
        controller._warm_start_source = source
        controller._replanner = SimpleNamespace(generation=2)

        controller._refresh_warm_start_generation(0)

        assert controller._warm_start_source is source

    def test_refresh_without_source_is_noop(self) -> None:
        """未安装来源时安全返回。"""
        controller = _make_duck_controller()
        controller._replanner = SimpleNamespace(generation=3)
        controller._refresh_warm_start_generation(0)
        assert controller._warm_start_source is None
