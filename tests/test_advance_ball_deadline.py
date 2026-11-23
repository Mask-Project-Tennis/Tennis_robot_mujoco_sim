"""R2-04：``SimComponent.advance_ball`` 协作式绝对 deadline 测试。

背景（review-2-fix R2-04）：首次规划期间的 ``advance_ball`` 是执行链内部
的多步循环，旧实现只在整段推进返回后由 runner 复查 deadline；一旦单次规划
耗时远超预算，球物理会继续推进到 ``round(elapsed_s / dt)`` 步后才停止。
合同：``advance_ball(elapsed_s, *, deadline_monotonic=None, clock=time.monotonic)``
在每个物理步**顶部**检查绝对 deadline，到期不再推进；已完成步保留；
返回实际完成步数；同一 deadline 不重置预算（后续调用立即返回 0）。

本文件使用真实 ``SimComponent`` + 半隐式欧拉 fake 环境（复用
``test_first_plan_flight_history`` 的夹具，不加载 MuJoCo、不跑完整回合）与
可注入假时钟构造确定性时序。
"""

from __future__ import annotations

from test_first_plan_flight_history import (
    _Q0,
    _QDOT0,
    _component,
    _FlightEnv,
    _six_histories,
    _StoppingObserver,
)

from src.ilqt.components.sim_component import SimComponent


class _FixedClock:
    """恒定时钟：记录调用次数，便于断言“无 deadline 不读时钟”。"""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.value


class _SteppingClock:
    """每次读取返回当前值并推进一步（模拟墙钟单调推进）。"""

    def __init__(self, start: float = 0.0, step: float = 1.0) -> None:
        self.value = start
        self.step = step
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        current = self.value
        self.value += self.step
        return current


class _ForbiddenClock:
    """一旦被读取即失败的时钟：用于锁定“无 deadline 不调用 clock”。"""

    def __call__(self) -> float:
        raise AssertionError("未设置 deadline 时不得读取单调时钟")


def _make_component() -> tuple[SimComponent, _FlightEnv, _StoppingObserver]:
    """构造真实组件 + fake 环境 + 相位观测器（dt=0.005 → 0.02 s 折算 4 步）。"""
    env = _FlightEnv(_Q0, _QDOT0)
    observer = _StoppingObserver()
    env.contact_observer = observer
    return _component(env), env, observer


def test_advance_ball_without_deadline_advances_all_steps() -> None:
    """无 deadline 时推进全部折算步数，且不读取时钟。"""
    component, env, observer = _make_component()
    clock = _ForbiddenClock()

    completed = component.advance_ball(0.02, clock=clock)

    assert completed == 4
    assert env.step_full_calls == 4
    assert [len(history) for history in _six_histories(component)] == [4] * 6
    assert observer.phases == ["first_plan_flight"] * 4


def test_deadline_expired_before_first_step_advances_nothing() -> None:
    """deadline 在首步之前已到期：0 步、无 step_full、无 history。"""
    component, env, observer = _make_component()
    clock = _FixedClock(5.0)

    completed = component.advance_ball(
        0.02, deadline_monotonic=5.0, clock=clock
    )

    assert completed == 0
    assert env.step_full_calls == 0
    assert [len(history) for history in _six_histories(component)] == [0] * 6
    assert observer.phases == []
    assert clock.calls == 1


def test_deadline_expires_mid_loop_keeps_completed_steps() -> None:
    """deadline 在第 2 步前到期：只完成 1 步，已完成步 history 保留。"""
    component, env, observer = _make_component()
    clock = _SteppingClock(start=0.0, step=1.0)

    completed = component.advance_ball(
        0.02, deadline_monotonic=0.5, clock=clock
    )

    # 第 1 次读取 0.0（<0.5）→ 推进 1 步；第 2 次读取 1.0（≥0.5）→ 停止。
    assert completed == 1
    assert clock.calls == 2
    assert env.step_full_calls == 1
    assert [len(history) for history in _six_histories(component)] == [1] * 6
    assert observer.phases == ["first_plan_flight"]


def test_absolute_deadline_budget_is_not_reset_between_calls() -> None:
    """同一绝对 deadline 连续两次调用：第二次立即 0 步（预算不重置）。"""
    component, env, _ = _make_component()
    clock = _SteppingClock(start=0.0, step=1.0)
    deadline = 0.5

    first = component.advance_ball(0.02, deadline_monotonic=deadline, clock=clock)
    second = component.advance_ball(0.02, deadline_monotonic=deadline, clock=clock)

    assert first == 1
    assert second == 0
    assert env.step_full_calls == 1
    assert [len(history) for history in _six_histories(component)] == [1] * 6


def test_deadline_none_never_reads_injected_clock() -> None:
    """显式 ``deadline_monotonic=None`` 时同样不读取时钟（旧路径不变）。"""
    component, env, _ = _make_component()

    completed = component.advance_ball(0.02, deadline_monotonic=None, clock=_ForbiddenClock())

    assert completed == 4
    assert env.step_full_calls == 4


def test_non_positive_elapsed_returns_zero_even_with_deadline() -> None:
    """``elapsed_s <= 0`` 仍优先返回 0，不因 deadline 参数改变既有语义。"""
    component, env, _ = _make_component()
    clock = _FixedClock(0.0)

    assert component.advance_ball(0.0, deadline_monotonic=1.0, clock=clock) == 0
    assert component.advance_ball(-0.02, deadline_monotonic=1.0, clock=clock) == 0
    assert env.step_full_calls == 0
