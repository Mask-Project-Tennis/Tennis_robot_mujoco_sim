"""R1-S02：异步 worker 执行安全候选准入接线的回归测试。

覆盖：
1. 注入 ``execution_safety_factory`` 后，后台线程的 ``do_replan`` 调用携带
   ``candidate_validator``/``candidate_initializer`` 两个窄回调，且回调来自
   start() 构建的 worker 专属对象；
2. 工厂返回对象缺少窄回调时 ``start()`` fail-closed（不启动线程）；
3. ``None`` 工厂保持旧调用面（不注入候选键），由调用方声明能力边界；
4. ``MPCController.set_execution_safety_factory`` 会传播给已构造的 replanner。
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
from src.ilqt.mpc_controller import MPCController
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.tube_types import ReplanState


class _FakeSafety:
    """最小执行安全事实替身（含两个生产窄回调）。"""

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def validate_trajectory(self, X: np.ndarray, U: np.ndarray) -> str:
        self.calls.append((np.asarray(X), np.asarray(U)))
        return ""

    def repair_initial_sequence(
        self, arm_state: np.ndarray, U_init: np.ndarray
    ) -> np.ndarray | None:
        return None


class _InvalidSafety:
    """缺窄回调的非法上下文。"""


def _request() -> PlanRequest:
    return PlanRequest(
        x_current=np.zeros(12),
        ball_pos=np.zeros(3),
        ball_vel=np.zeros(3),
        step=7,
        k_hit_current=50,
        U_prev=np.zeros((0, 6)),
        p_hit_current=np.zeros(3),
        v_hit_desired=np.zeros(3),
        n_des_current=np.zeros(3),
        d_hat=np.zeros(3),
    )


def _replanner(record: dict[str, object], factory: object) -> AsyncReplanner:
    env = PlanningEnv()

    def replan_fn(
        request: PlanRequest,
        env_plan: object,
        state: object,
        config: object,
        robot_limits: object,
        solver: object,
        **kwargs: object,
    ) -> PlanResult:
        record["kwargs"] = kwargs
        record["thread"] = threading.get_ident()
        record["step"] = int(request.step)
        return PlanResult(nu=6, request_step=int(request.step))

    return AsyncReplanner(
        env=env,
        replan_fn=replan_fn,
        config=None,  # type: ignore[arg-type]
        robot_limits=None,  # type: ignore[arg-type]
        solver=None,  # type: ignore[arg-type]
        state=ReplanState(),
        # 测试替身必须显式提供独立 model 来源；这里不触发 env_plan 构造。
        model_path=Path("src/robot/rm65_model.xml"),
        execution_safety_factory=factory,  # type: ignore[arg-type]
    )


def _wait_submit(replanner: AsyncReplanner, timeout: float = 5.0) -> PlanResult | None:
    deadline = threading.Event()
    for _ in range(int(timeout / 0.02)):
        if replanner.has_new_plan():
            return replanner.apply_new_plan()
        deadline.wait(0.02)
    return None


def test_worker_receives_candidate_callbacks() -> None:
    """worker 调用注入两个窄回调，且来自 start() 构建的专属对象。"""
    record: dict[str, object] = {}
    safety = _FakeSafety()
    replanner = _replanner(record, lambda: safety)
    try:
        replanner.start()
        assert replanner.submit(_request()) is True
        result = _wait_submit(replanner)
        assert result is not None
        kwargs = record["kwargs"]
        assert isinstance(kwargs, dict)
        assert kwargs["candidate_validator"] == safety.validate_trajectory
        assert kwargs["candidate_initializer"] == safety.repair_initial_sequence
        assert record["thread"] != threading.get_ident()
        assert record["step"] == 7
    finally:
        replanner.stop()


def test_invalid_factory_fails_closed_without_thread() -> None:
    """工厂返回缺回调对象时 start() 抛 ValueError，不遗留后台线程。"""
    record: dict[str, object] = {}
    replanner = _replanner(record, lambda: _InvalidSafety())
    try:
        try:
            replanner.start()
        except ValueError as exc:
            assert "validate_trajectory" in str(exc)
        else:  # pragma: no cover - 明确失败
            raise AssertionError("非法工厂必须 fail-closed")
        assert replanner.is_running is False
        assert "kwargs" not in record
    finally:
        replanner.stop()


def test_none_factory_keeps_legacy_call_surface() -> None:
    """None 工厂不注入候选键（旧调用/能力边界由报告声明）。"""
    record: dict[str, object] = {}
    replanner = _replanner(record, None)
    try:
        replanner.start()
        assert replanner.submit(_request()) is True
        assert _wait_submit(replanner) is not None
        kwargs = record["kwargs"]
        assert isinstance(kwargs, dict)
        assert "candidate_validator" not in kwargs
        assert "candidate_initializer" not in kwargs
    finally:
        replanner.stop()


class _StubReplanner:
    def __init__(self) -> None:
        self.factory: object = "unset"

    def set_execution_safety_factory(self, factory: object) -> None:
        self.factory = factory


def test_controller_setter_propagates_to_replanner() -> None:
    """controller setter 必须同步给已构造的 AsyncReplanner。"""
    stub = _StubReplanner()
    controller = object.__new__(MPCController)
    controller._replanner = stub  # type: ignore[attr-defined]
    controller._execution_safety_factory = None  # type: ignore[attr-defined]
    factory = lambda: _FakeSafety()
    controller.set_execution_safety_factory(factory)
    assert controller._execution_safety_factory is factory  # type: ignore[attr-defined]
    assert stub.factory is factory


def test_runtime_factory_change_rejected_before_mutation() -> None:
    """R2-S03：运行中清除/替换 factory 必须在改字段前拒绝，worker 仍带回调。"""
    import pytest

    record: dict[str, object] = {}
    safety = _FakeSafety()
    replanner = _replanner(record, lambda: safety)
    try:
        replanner.start()
        assert replanner.submit(_request()) is True
        assert _wait_submit(replanner) is not None
        with pytest.raises(RuntimeError):
            replanner.set_execution_safety_factory(None)
        assert replanner._execution_safety_factory is not None
        record.clear()
        assert replanner.submit(_request()) is True
        assert _wait_submit(replanner) is not None
        kwargs = record["kwargs"]
        assert isinstance(kwargs, dict)
        assert "candidate_validator" in kwargs
        assert "candidate_initializer" in kwargs
    finally:
        replanner.stop()


class _RuntimeStubReplanner:
    """模拟运行中/stop 超时的 replanner 状态（不真正启动线程）。"""

    def __init__(self, *, running: bool, timed_out: bool = False) -> None:
        self.is_running = running
        self.stop_timed_out = timed_out
        self.factory: object = "unchanged"

    def set_execution_safety_factory(self, factory: object) -> None:
        self.factory = factory


def test_controller_setters_reject_running_before_mutation() -> None:
    """R2-S03：controller 所有相关 setter 在运行中改字段前拒绝。"""
    import pytest

    for running, timed_out in ((True, False), (False, True)):
        stub = _RuntimeStubReplanner(running=running, timed_out=timed_out)
        controller = object.__new__(MPCController)
        controller._replanner = stub  # type: ignore[attr-defined]
        controller._execution_safety_factory = "orig-factory"  # type: ignore[attr-defined]
        controller._execution_candidate_validator = "orig-validator"  # type: ignore[attr-defined]
        controller._execution_candidate_initializer = "orig-initializer"  # type: ignore[attr-defined]
        for call in (
            lambda c=controller: c.set_execution_safety_factory(lambda: _FakeSafety()),
            lambda c=controller: c.set_execution_candidate_validator(lambda X, U: ""),
            lambda c=controller: c.set_execution_candidate_initializer(
                lambda x, U: None
            ),
        ):
            with pytest.raises(RuntimeError):
                call()
        assert controller._execution_safety_factory == "orig-factory"  # type: ignore[attr-defined]
        assert controller._execution_candidate_validator == "orig-validator"  # type: ignore[attr-defined]
        assert controller._execution_candidate_initializer == "orig-initializer"  # type: ignore[attr-defined]
        assert stub.factory == "unchanged"
