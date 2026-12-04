"""R1D 显式 timing 实验的时序数据与延迟交付测试（S1）。

本文件只覆盖 S1 的窄接口合同，不涉及回合编排：
- ``TimingExperimentSpec`` / ``PlanTiming`` 的严格时间输入验证；
- ``DelayedReplanMode`` 的“单在途、未就绪不可见、一次消费、busy 不占请求序号”语义；
- 虚拟时钟只能单调前进，非有限/负值/倒退在入口拒绝。

测试使用固定假时钟（``advance_to`` 由测试显式推进）与假求解器
（同步返回预置 ``PlanResult`` 的闭包），不依赖后台线程或真实 MuJoCo。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanRequest, PlanResult
from src.ilqt.plan_timing import PlanTiming, TimingExperimentSpec
from src.ilqt.strategies.replan_mode import (
    DelayedReplanMode,
    ReplanMode,
)


def _make_request(step: int = 10, *, is_first_plan: bool = False) -> PlanRequest:
    """构建测试用 PlanRequest（6 维控制，与 RM65 口径一致）。"""
    return PlanRequest(
        x_current=np.zeros(12),
        ball_pos=np.array([0.0, -1.0, 1.5]),
        ball_vel=np.array([0.0, 2.0, 0.0]),
        step=step,
        k_hit_current=200,
        U_prev=np.zeros((0, 6)),
        p_hit_current=np.array([0.0, -0.5, 1.2]),
        v_hit_desired=np.array([0.0, 1.8, 0.0]),
        n_des_current=np.array([0.0, 1.0, 0.0]),
        d_hat=np.array([0.0, 1.0, 0.0]),
        is_first_plan=is_first_plan,
    )


def _make_result(request: PlanRequest, k_hit: int = 150) -> PlanResult:
    """构建测试用 PlanResult，并带上请求步以便断言。"""
    return PlanResult(
        U_buffer=np.zeros((20, 6)),
        U_prev=np.zeros((10, 6)),
        U_mpc_full=np.zeros((200, 6)),
        k_hit_new=k_hit,
        p_hit_new=np.array([0.1, -0.5, 1.2]),
        v_ball_hit_new=np.array([0.0, -1.0, 0.0]),
        n_des_new=np.array([0.0, 1.0, 0.0]),
        request_step=request.step,
    )


def _make_spec(**overrides: object) -> TimingExperimentSpec:
    """构建合法 TimingExperimentSpec，允许按需覆盖字段。"""
    params: dict[str, object] = {
        "prepare_wait_s": 0.0,
        "first_response_delay_s": 0.0,
        "replan_delay_cycle_s": (0.1,),
        "exhaustion_policy": "jt",
    }
    params.update(overrides)
    return TimingExperimentSpec(**params)  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# 规范点名的五个失败测试（plan.md §5 S1）
# ----------------------------------------------------------------------


def test_result_is_invisible_before_ready() -> None:
    """结果在 ready 虚拟时刻之前对调用方不可见（不提前影响调用方）。"""
    solved: list[PlanRequest] = []

    def fake_solve(request: PlanRequest) -> PlanResult:
        solved.append(request)
        return _make_result(request)

    mode = DelayedReplanMode(
        replan_fn=fake_solve, replan_delay_cycle_s=(0.5,)
    )
    assert mode.is_busy() is False
    mode.submit(_make_request(step=3))
    # 求解已同步完成，但结果尚未到可见时刻。
    assert len(solved) == 1
    assert mode.is_busy() is True
    assert mode.has_result() is False
    assert mode.get_result() is None

    mode.advance_to(0.49)
    assert mode.has_result() is False
    assert mode.get_result() is None

    mode.advance_to(0.5)
    assert mode.has_result() is True
    result = mode.get_result()
    assert result is not None
    assert result.timing is not None
    assert result.timing.request_id == 0
    assert result.timing.submitted_runtime_s == pytest.approx(0.0)
    assert result.timing.ready_runtime_s == pytest.approx(0.5)


def test_busy_rejects_without_consuming_request_id() -> None:
    """busy 期间的提交被拒绝且不占用请求序号。"""
    solved: list[PlanRequest] = []

    def fake_solve(request: PlanRequest) -> PlanResult:
        solved.append(request)
        return _make_result(request)

    mode = DelayedReplanMode(
        replan_fn=fake_solve, replan_delay_cycle_s=(0.2,)
    )
    mode.submit(_make_request(step=5))
    # 单在途：第二次提交必须被拒绝，且不触发求解。
    mode.submit(_make_request(step=6))
    assert len(solved) == 1
    assert solved[0].timing is not None
    assert solved[0].timing.request_id == 0

    mode.advance_to(0.2)
    first = mode.get_result()
    assert first is not None
    assert first.timing is not None
    assert first.timing.request_id == 0
    # 消费后才允许下一次提交，序号从 1 继续。
    mode.submit(_make_request(step=8))
    assert len(solved) == 2
    assert solved[1].timing is not None
    assert solved[1].timing.request_id == 1


def test_same_boundary_result_is_visible_once() -> None:
    """同一虚拟时刻多次检查时结果只交付一次。"""
    mode = DelayedReplanMode(
        replan_fn=lambda request: _make_result(request),
        replan_delay_cycle_s=(0.3,),
    )
    mode.submit(_make_request())
    mode.advance_to(0.3)
    mode.advance_to(0.3)
    assert mode.has_result() is True
    first = mode.get_result()
    assert first is not None
    assert mode.has_result() is False
    assert mode.get_result() is None
    assert mode.is_busy() is False


def test_invalid_clock_and_delay_inputs_rejected() -> None:
    """非法时间输入在入口拒绝（不夹成 0、不接受 bool/NaN/Inf/负值/倒退）。"""
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises((TypeError, ValueError)):
            _make_spec(prepare_wait_s=bad)
        with pytest.raises((TypeError, ValueError)):
            _make_spec(first_response_delay_s=bad)

    # 空周期与逐值非法周期都必须拒绝。
    with pytest.raises(ValueError):
        _make_spec(replan_delay_cycle_s=())
    for bad_cycle in ((-0.1,), (float("nan"),), (float("inf"),), (True,)):
        with pytest.raises((TypeError, ValueError)):
            _make_spec(replan_delay_cycle_s=bad_cycle)

    # 耗尽策略只接受规范列出的两支。
    with pytest.raises(ValueError):
        _make_spec(exhaustion_policy="brake")

    # 虚拟时钟：非有限/负值/倒退都在入口拒绝。
    mode = DelayedReplanMode(
        replan_fn=lambda request: _make_result(request),
        replan_delay_cycle_s=(0.1,),
    )
    for bad_clock in (float("nan"), float("inf"), -1.0):
        with pytest.raises((TypeError, ValueError)):
            mode.advance_to(bad_clock)
    mode.advance_to(1.0)
    with pytest.raises(ValueError):
        mode.advance_to(0.5)

    # PlanTiming 自身也做严格验证。
    with pytest.raises((TypeError, ValueError)):
        PlanTiming(
            request_id=-1,
            submitted_runtime_s=0.0,
            ready_runtime_s=None,
            origin_step=0,
        )
    with pytest.raises(ValueError):
        PlanTiming(
            request_id=0,
            submitted_runtime_s=1.0,
            ready_runtime_s=0.5,
            origin_step=0,
        )


def test_never_first_response_rejects_infinite_wait() -> None:
    """首响应永不交付（D0=None）时不允许无限等待发球（W=None）。"""
    with pytest.raises(ValueError):
        TimingExperimentSpec(
            prepare_wait_s=None,
            first_response_delay_s=None,
            replan_delay_cycle_s=(0.1,),
            exhaustion_policy="jt",
        )
    # 对照：有限 W + D0=None 合法（首响应永不交付但按时发球）。
    spec = TimingExperimentSpec(
        prepare_wait_s=0.0,
        first_response_delay_s=None,
        replan_delay_cycle_s=(0.1,),
        exhaustion_policy="stop",
    )
    assert spec.first_response_delay_s is None
    # 对照：W=None + 有限 D0 合法（等有效首结果就绪才发球）。
    spec = TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.2,
        replan_delay_cycle_s=(0.1,),
        exhaustion_policy="jt",
    )
    assert spec.prepare_wait_s is None


# ----------------------------------------------------------------------
# 补充合同：延迟周期、origin_step、关闭语义、协议实现
# ----------------------------------------------------------------------


def test_delay_cycle_is_consumed_in_order() -> None:
    """每次成功提交按周期顺序取下一档延迟，ready 时刻由提交时刻加延迟得到。"""
    mode = DelayedReplanMode(
        replan_fn=lambda request: _make_result(request),
        replan_delay_cycle_s=(0.1, 0.4),
    )
    mode.submit(_make_request(step=1))
    assert mode.pending_ready_runtime_s == pytest.approx(0.1)
    mode.advance_to(0.1)
    assert mode.get_result() is not None

    mode.advance_to(0.5)
    mode.submit(_make_request(step=2))
    assert mode.pending_ready_runtime_s == pytest.approx(0.9)
    mode.advance_to(0.8)
    assert mode.has_result() is False
    mode.advance_to(0.9)
    assert mode.has_result() is True


def test_origin_step_follows_request_state() -> None:
    """发球前首轨迹的 origin_step 为 0；发球后请求按提交绝对物理步换算。"""
    solved: list[PlanRequest] = []

    def fake_solve(request: PlanRequest) -> PlanResult:
        solved.append(request)
        return _make_result(request)

    mode = DelayedReplanMode(
        replan_fn=fake_solve, replan_delay_cycle_s=(0.1,)
    )
    # 发球前：首轨迹是“相对发球”的预告，origin_step=0。
    mode.submit(_make_request(step=0, is_first_plan=True))
    assert solved[0].timing is not None
    assert solved[0].timing.origin_step == 0
    mode.advance_to(0.1)
    mode.get_result()

    # 发球后：首发/重提请求以提交时的绝对物理步为原点。
    mode.mark_served()
    mode.advance_to(0.2)
    mode.submit(_make_request(step=7))
    assert solved[1].timing is not None
    assert solved[1].timing.origin_step == 7


def test_close_clears_visibility_and_blocks_resurrection() -> None:
    """关闭后未交付结果不可见/不可取，迟到结果不得复活。"""
    mode = DelayedReplanMode(
        replan_fn=lambda request: _make_result(request),
        replan_delay_cycle_s=(0.1,),
    )
    mode.submit(_make_request())
    mode.advance_to(0.1)
    assert mode.has_result() is True
    mode.close()
    assert mode.has_result() is False
    assert mode.get_result() is None
    assert mode.is_busy() is False
    # 关闭后的提交与时钟推进不会再制造可见结果。
    mode.submit(_make_request(step=11))
    mode.advance_to(10.0)
    assert mode.has_result() is False


def test_delayed_mode_implements_replan_protocol() -> None:
    """DelayedReplanMode 满足既有 ReplanMode Protocol。"""
    mode = DelayedReplanMode(
        replan_fn=lambda request: _make_result(request),
        replan_delay_cycle_s=(0.1,),
    )
    assert isinstance(mode, ReplanMode)


def test_solver_exception_is_visible_only_at_ready() -> None:
    """求解异常必须收敛为延迟可见的 error 结果，不得在提交时提前抛错。"""

    def boom(request: PlanRequest) -> PlanResult:
        raise RuntimeError("求解器内部失败")

    mode = DelayedReplanMode(replan_fn=boom, replan_delay_cycle_s=(0.4,))
    # 提交阶段不得抛出异常（异常事实本身也要等到可见时刻才公开）。
    mode.submit(_make_request(step=9))
    assert mode.is_busy() is True
    assert mode.has_result() is False
    assert mode.get_result() is None

    mode.advance_to(0.39)
    assert mode.has_result() is False

    mode.advance_to(0.4)
    assert mode.has_result() is True
    result = mode.get_result()
    assert result is not None
    assert result.outcome == "error"
    assert result.failure_reason == "planner_exception"
    assert result.solver_ok is False
    assert result.request_step == 9
    assert "RuntimeError" in (result.error or "")
    assert result.timing is not None
    assert result.timing.request_id == 0
    assert result.timing.ready_runtime_s == pytest.approx(0.4)
    # 异常结果同样一次消费，不复活。
    assert mode.get_result() is None
    assert mode.is_busy() is False

def test_served_first_request_origin_uses_submission_step() -> None:
    """发球后的首次/重提请求按提交绝对步记录 origin_step（不再是 0）。"""
    mode = DelayedReplanMode(lambda request: _make_result(request), (0.0,))
    mode.advance_to(2.0)
    mode.submit(_make_request(step=0, is_first_plan=True))
    assert mode.get_result().timing.origin_step == 0

    mode.mark_served()
    mode.advance_to(2.5)
    mode.submit(_make_request(step=3, is_first_plan=True))

    result = mode.get_result()
    assert result.timing is not None
    assert result.timing.origin_step == 3
