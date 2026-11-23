"""R3-03：``SimComponent.advance_ball`` 内部物理步循环的取消贯通测试。

设计合同（review-3-fix/design.md R3-03）：

* 每个物理步顶部**先查取消、再查 deadline**；命中取消立即停止推进，保留此前
  已完成步的六类 history（X / U / ball_pos / ball_vel / tcp_speed / tau）与
  返回计数，不再推进后续物理步；
* 进入 ``advance_ball`` 前已取消时返回 0，不推进任何物理步；
* 取消与 deadline 同时满足时取消优先（不读取单调时钟）；
* 未置位的令牌不得改变既有 deadline 语义（R2-04 回归）；
* ``cancellation=None``（默认）行为与旧实现逐字一致。

本文件复用 ``test_first_plan_flight_history`` 的半隐式欧拉 fake 环境与
``test_advance_ball_deadline`` 的确定性时钟，不加载 MuJoCo、不跑完整回合。
"""

from __future__ import annotations

import numpy as np
from test_advance_ball_deadline import (
    _ForbiddenClock,
    _SteppingClock,
)
from test_first_plan_flight_history import (
    _Q0,
    _QDOT0,
    _component,
    _FlightEnv,
    _six_histories,
    _StoppingObserver,
)

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.run_control import CancelToken


class _CancellingFlightEnv(_FlightEnv):
    """在第 N 次 ``step_full`` 返回后置位取消令牌的 fake 环境。

    模拟真实场景：外部调度器在 ``advance_ball`` 的某个物理步内部请求取消，
    执行链必须在下一个物理步顶部（而不是等整段推进结束）观察到取消。
    """

    def __init__(
        self,
        q0: np.ndarray,
        qdot0: np.ndarray,
        *,
        token: CancelToken,
        cancel_after_step_full_calls: int,
    ) -> None:
        super().__init__(q0, qdot0)
        self._token = token
        self._cancel_after_step_full_calls = int(cancel_after_step_full_calls)

    def step_full(
        self, u_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """先执行父类单步物理，再按调用次数决定是否触发取消。"""
        result = super().step_full(u_cmd)
        if self.step_full_calls >= self._cancel_after_step_full_calls:
            self._token.cancel()
        return result


def _make_case(
    *,
    cancel_after_step_full_calls: int | None = None,
) -> tuple[SimComponent, _FlightEnv, _StoppingObserver, CancelToken]:
    """构造真实 SimComponent + fake 环境 + 观测器 + 取消令牌。"""
    token = CancelToken()
    if cancel_after_step_full_calls is None:
        env = _FlightEnv(_Q0, _QDOT0)
    else:
        env = _CancellingFlightEnv(
            _Q0,
            _QDOT0,
            token=token,
            cancel_after_step_full_calls=cancel_after_step_full_calls,
        )
    observer = _StoppingObserver()
    env.contact_observer = observer
    component = _component(env)
    return component, env, observer, token


def test_cancel_after_first_step_keeps_single_recorded_step() -> None:
    """首步执行后取消：只推进 1 步，六类 history 各 1 帧，后续步为 0。"""
    component, env, observer, token = _make_case(
        cancel_after_step_full_calls=1
    )

    completed = component.advance_ball(0.02, cancellation=token)

    assert completed == 1
    assert env.step_full_calls == 1
    assert observer.phases == ["first_plan_flight"]
    for history in _six_histories(component):
        assert len(history) == 1
    assert token.is_cancelled() is True
    # 仅记录已完成的首步，后续 3 个计划步没有推进
    assert len(env.executed_u) == 1


def test_cancel_before_advance_returns_zero_without_physics() -> None:
    """进入 advance 前已取消：返回 0，不推进物理步、不记录 history。"""
    component, env, observer, token = _make_case()
    token.cancel()

    completed = component.advance_ball(0.02, cancellation=token)

    assert completed == 0
    assert env.step_full_calls == 0
    assert observer.phases == []
    for history in _six_histories(component):
        assert len(history) == 0


def test_cancel_on_final_planned_step_keeps_all_four_steps() -> None:
    """最后一个计划步之后取消：4 个计划步全部完成，六类 history 各 4 帧。"""
    component, env, observer, token = _make_case(
        cancel_after_step_full_calls=4
    )

    completed = component.advance_ball(0.02, cancellation=token)

    assert completed == 4
    assert env.step_full_calls == 4
    assert observer.phases == ["first_plan_flight"] * 4
    for history in _six_histories(component):
        assert len(history) == 4


def test_no_cancellation_keeps_legacy_four_steps() -> None:
    """默认 ``cancellation=None``：行为与旧实现逐字一致（4 步）。"""
    component, env, observer, token = _make_case()

    completed = component.advance_ball(0.02)

    assert token.is_cancelled() is False
    assert completed == 4
    assert env.step_full_calls == 4
    assert observer.phases == ["first_plan_flight"] * 4
    for history in _six_histories(component):
        assert len(history) == 4


def test_cancel_takes_priority_over_deadline_without_clock_read() -> None:
    """同时满足取消与 deadline：取消优先，且完全不读取单调时钟。"""
    component, env, observer, token = _make_case()
    token.cancel()
    clock = _ForbiddenClock()

    completed = component.advance_ball(
        0.02,
        deadline_monotonic=5.0,
        clock=clock,
        cancellation=token,
    )

    assert completed == 0
    assert env.step_full_calls == 0
    assert observer.phases == []


def test_uncancelled_token_still_stops_at_mid_loop_deadline() -> None:
    """令牌未置位时 deadline 语义不变：中途到期只推进 1 步（R2-04 回归）。"""
    component, env, _observer, token = _make_case()
    clock = _SteppingClock(start=0.0, step=1.0)

    completed = component.advance_ball(
        0.02,
        deadline_monotonic=0.5,
        clock=clock,
        cancellation=token,
    )

    assert completed == 1
    assert env.step_full_calls == 1
    assert clock.calls == 2
    for history in _six_histories(component):
        assert len(history) == 1


def test_cancel_after_one_step_never_reads_clock_when_deadline_none() -> None:
    """deadline=None 时不读取时钟，取消仍能被逐物理步观测到。"""
    component, env, _observer, token = _make_case(
        cancel_after_step_full_calls=1
    )
    clock = _ForbiddenClock()

    completed = component.advance_ball(
        0.02,
        clock=clock,
        cancellation=token,
    )

    assert completed == 1
    assert env.step_full_calls == 1
