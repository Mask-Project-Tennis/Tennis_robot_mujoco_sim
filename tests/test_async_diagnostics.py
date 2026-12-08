"""R1-E8：异步拒收 / 丢弃诊断快照测试。

本文件验证 Task 8 的诊断合同：

- ``AsyncReplanner.diagnostic_snapshot()`` 返回冻结的 worker 侧诊断映射
  （请求/发布/消费计数、丢弃原因与明细），``start()`` 开启新代时清空；
- ``MPCController.diagnostic_snapshot()`` 合并 worker 快照与 controller 侧
  拒收记录 / accepted 计数，全部为 JSON 标量并做深拷贝冻结；
- ``stop()`` 冻结保存 ``last_diagnostic_snapshot``，仅主线程通过
  duck-type 调用 ``recorder.record_diagnostic`` 一次，worker 永不写 recorder；
- reset 清空诊断记录，快照不泄漏活动 numpy 数组。

构造纪律（S2 迁移）：controller 侧用例一律正常构造真实 RM65
``PlanningEnv`` + 生产 ``MPCConfig``/``RobotLimits`` 的 ``MPCController``，
活动计划状态由生产 ``start`` 安装路径建立；只用受控 ``do_replan`` 替换昂贵
求解边界，不复制控制器私有默认字段。需要 worker 快照参与合并的用例显式
注入测试自建的 worker 合同夹具（``AsyncReplanner``），不伪造 controller
构造期状态。

全部为快速单元级用例：worker 用事件屏障 + join 确定性同步，不使用 sleep
轮询；自建后台线程在 finally 中释放。
"""

from __future__ import annotations

import copy
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
from src.ilqt.mpc_controller import MPCConfig, MPCController
from tests.helpers.mpc_controller import (
    build_mpc_config,
    build_rm65_env,
    make_mpc,
    make_ordinary_mpc,
)

_NU = 6
# ``_NQ`` 只服务本文件 worker 合同夹具的假环境/假请求（NQ=7），
# 真实 RM65 controller 的状态维度由 ``env.NX``/``get_arm_state()`` 决定。
_NQ = 7

# 旧诊断场景的 horizon / far 阈值（保留原场景值，不改变节点语义）。
_SCENARIO_TOTAL_HORIZON = 100
_SCENARIO_FAR_THRESHOLD = 60


# ──────────────────────────────────────────────────────────────────────
# 公共构造辅助
# ──────────────────────────────────────────────────────────────────────
def _make_request(step: int = 0, *, k_hit_current: int = 100) -> PlanRequest:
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
    )


def _scenario_config() -> MPCConfig:
    """生产 ``MPCConfig``（保留旧诊断场景的 100 步 horizon / far 阈值）。"""
    return build_mpc_config(
        total_horizon=_SCENARIO_TOTAL_HORIZON,
        far_threshold=_SCENARIO_FAR_THRESHOLD,
    )


def _installed_plan(
    *,
    k_hit_new: int = 42,
    row_value: float = 0.5,
    buffer_len: int = 10,
) -> PlanResult:
    """构造可由生产安装路径真实接纳的首计划（``U_buffer`` 行值可辨识）。"""
    return PlanResult(
        U_buffer=np.full((buffer_len, _NU), float(row_value), dtype=np.float64),
        U_prev=np.zeros((0, _NU), dtype=np.float64),
        k_hit_new=int(k_hit_new),
        p_hit_new=np.array([0.4, 0.2, 0.8], dtype=np.float64),
        v_ball_hit_new=np.zeros(3, dtype=np.float64),
        n_des_new=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        nu=_NU,
    )


def _make_running_controller(
    monkeypatch: pytest.MonkeyPatch,
    *,
    plan: PlanResult | None = None,
    objective_evidence: Any | None = None,
) -> MPCController:
    """正常构造并 ``start`` 真实 RM65 MPC（活动计划来自生产首计划安装）。

    首计划求解用受控 ``do_replan`` 替换（只替换昂贵求解边界）；
    ``_install_first_plan`` / ``_accept_plan`` 等安装、诊断与证据写入均走
    生产代码，``_U_buffer`` / ``_k_hit`` / 活动锚点因此是真实安装事实。
    """
    controller, _arm_state = make_ordinary_mpc(
        monkeypatch,
        _installed_plan() if plan is None else plan,
        replan_interval=5,
        config=_scenario_config(),
        objective_evidence=objective_evidence,
    )
    return controller


def _make_idle_controller(
    *,
    objective_evidence: Any | None = None,
) -> MPCController:
    """正常构造真实 RM65 MPC 但不 ``start``（只走 stop / 快照路径）。"""
    return make_mpc(
        build_rm65_env(),
        _scenario_config(),
        objective_evidence=objective_evidence,
    )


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
    """构造带工厂、不接触 MuJoCo 的 AsyncReplanner（worker 合同夹具）。"""
    return AsyncReplanner(
        _FakeEnv(),
        replan_fn,
        SimpleNamespace(replan_interval=5, total_horizon=100),
        robot_limits=None,
        solver=None,
        planning_env_factory=_FakePlanningEnv,
    )


def _make_started_replanner(replan_fn: Any | None = None) -> AsyncReplanner:
    """构造并启动 worker 合同 replanner（generation=1；不提交请求）。"""
    if replan_fn is None:

        def _default_replan(*args: Any, **kwargs: Any) -> PlanResult:
            return PlanResult()

        replanner = _make_replanner(_default_replan)
    else:
        replanner = _make_replanner(replan_fn)
    replanner.start()
    return replanner


class _CapturingRecorder:
    """recorder 替身：记录主线程写入的 attempt / accepted / diagnostic。"""

    def __init__(self) -> None:
        self.attempts: list[dict[str, object]] = []
        self.accepted: list[dict[str, object]] = []
        self.diagnostics: list[dict[str, object]] = []
        self.diagnostic_thread_ids: list[int] = []

    def record_plan_attempt(self, record: dict[str, object]) -> None:
        self.attempts.append(dict(record))

    def accept_plan(self, record: dict[str, object]) -> None:
        self.accepted.append(dict(record))

    def record_diagnostic(self, record: dict[str, object]) -> None:
        self.diagnostics.append(dict(record))
        self.diagnostic_thread_ids.append(threading.get_ident())

    def clear(self) -> None:
        """清空已记录事件（用于只统计 setup 之后阶段的证据写入）。"""
        self.attempts.clear()
        self.accepted.clear()
        self.diagnostics.clear()
        self.diagnostic_thread_ids.clear()


def _walk_json_scalars(value: object) -> None:
    """断言 value 仅由 JSON 标量 / list / dict（字符串键）构成。"""
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), f"非字符串键: {key!r}"
            _walk_json_scalars(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _walk_json_scalars(item)
    else:
        assert value is None or isinstance(value, (bool, int, float, str)), (
            f"快照含非 JSON 标量: {type(value).__name__}"
        )


def _contains_ndarray(value: object) -> bool:
    """递归检查是否泄漏 numpy 活动数组。"""
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, dict):
        return any(_contains_ndarray(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_ndarray(item) for item in value)
    return False


class _ImmediatePlanner:
    """单次发布 worker：记录进入次数，返回固定结果。"""

    def __init__(self, result_factory: Any) -> None:
        self._result_factory = result_factory
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, *args: Any, **kwargs: Any) -> PlanResult:
        self.entered.set()
        assert self.release.wait(5.0) is True, "测试释放屏障超时"
        return self._result_factory()


# ──────────────────────────────────────────────────────────────────────
# R1-E8a：worker 侧诊断快照
# ──────────────────────────────────────────────────────────────────────
class TestAsyncReplannerDiagnosticSnapshot:
    """worker 跨代丢弃只写入线程自有快照，不进入 accepted / recorder。"""

    def test_worker_generation_discard_is_recorded_and_frozen(self) -> None:
        planner = _ImmediatePlanner(lambda: PlanResult(request_step=-1, k_hit_new=20))
        replanner = _make_replanner(planner)
        try:
            replanner.start()
            assert replanner.submit(_make_request(step=3)) is True
            assert planner.entered.wait(2.0) is True
            # 屏障内推进代际：worker 发布时发现 stale，只能丢弃。
            replanner._epoch = replanner.generation + 1
            planner.release.set()
            replanner.stop()
        finally:
            planner.release.set()
            replanner.stop()

        snapshot = replanner.diagnostic_snapshot()
        assert snapshot["schema_version"] == 1
        assert snapshot["generation"] == 2
        assert snapshot["requested"] == 1
        assert snapshot["published"] == 0
        assert snapshot["consumed"] == 0
        assert snapshot["discarded"] == 1
        assert snapshot["discarded_by_reason"] == {"generation": 1}
        assert snapshot["pending"] is False
        assert snapshot["has_unconsumed_result"] is False
        records = snapshot["discard_records"]
        assert isinstance(records, list) and len(records) == 1
        record = records[0]
        assert record["reason"] == "generation"
        assert record["request_step"] == 3
        assert record["request_generation"] == 1
        assert record["current_generation"] == 2
        assert replanner._dropped_stale_count == 1
        _walk_json_scalars(snapshot)
        assert _contains_ndarray(snapshot) is False

        # 返回结构为冻结深拷贝：外部修改不得影响内部状态。
        snapshot["discarded"] = 999
        snapshot["discarded_by_reason"]["generation"] = 999
        records[0]["request_step"] = 999
        fresh = replanner.diagnostic_snapshot()
        assert fresh["discarded"] == 1
        assert fresh["discarded_by_reason"] == {"generation": 1}
        assert fresh["discard_records"][0]["request_step"] == 3

    def test_start_new_generation_clears_worker_diagnostics(self) -> None:
        first = _ImmediatePlanner(lambda: PlanResult(request_step=-1, k_hit_new=20))
        second = _ImmediatePlanner(lambda: PlanResult(request_step=-1, k_hit_new=40))
        replanner = _make_replanner(first)
        try:
            replanner.start()
            assert replanner.submit(_make_request(step=3)) is True
            assert first.entered.wait(2.0) is True
            replanner._epoch = replanner.generation + 1
            first.release.set()
            replanner.stop()
            assert replanner.diagnostic_snapshot()["discarded"] == 1

            # 新一代：上一代的丢弃记录必须清空（reset / 代际隔离）。
            replanner._replan_fn = second
            replanner.start()
            fresh = replanner.diagnostic_snapshot()
            # 第一代被手动推进到 2 后丢弃；start() 再递增到 3。
            assert fresh["generation"] == 3
            assert fresh["requested"] == 0
            assert fresh["published"] == 0
            assert fresh["consumed"] == 0
            assert fresh["discarded"] == 0
            assert fresh["discarded_by_reason"] == {}
            assert fresh["discard_records"] == []

            assert replanner.submit(_make_request(step=7)) is True
            assert second.entered.wait(2.0) is True
            second.release.set()
            replanner.stop()
            snapshot = replanner.diagnostic_snapshot()
            assert snapshot["requested"] == 1
            assert snapshot["published"] == 1
            assert snapshot["consumed"] == 0
            assert snapshot["discarded"] == 0
            result = replanner.apply_new_plan()
            assert result is not None
            assert replanner.diagnostic_snapshot()["consumed"] == 1
        finally:
            first.release.set()
            second.release.set()
            replanner.stop()

    def test_worker_does_not_write_recorder(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """worker 只写自身快照；recorder 仅由主线程在真实安装后写入。"""
        recorder = _CapturingRecorder()
        controller = _make_running_controller(
            monkeypatch, objective_evidence=recorder,
        )
        # 首计划安装由生产 _install_first_plan/_accept_plan 写入 attempt/accepted；
        # 这里只统计 worker 与后续异步安装阶段的证据写入。
        recorder.clear()
        planner = _ImmediatePlanner(
            lambda: PlanResult(
                request_step=-1, k_hit_new=30, U_mpc_full=np.ones((10, _NU)),
            )
        )
        replanner = _make_replanner(planner)
        monkeypatch.setattr(controller, "_replanner", replanner)
        try:
            try:
                replanner.start()
                assert replanner.submit(_make_request(step=0)) is True
                assert planner.entered.wait(2.0) is True
                planner.release.set()
                replanner.stop()
            finally:
                planner.release.set()
                replanner.stop()

            # worker 已结束：它从未写 recorder，丢弃/发布只留在自身快照。
            assert recorder.attempts == []
            assert recorder.accepted == []
            assert recorder.diagnostics == []

            result = replanner.apply_new_plan()
            assert result is not None
            assert controller._apply_async_result(result, step=0) == "applied"
            # 只有主线程在真正安装缓冲后才写 attempt / accepted。
            assert len(recorder.attempts) == 1
            assert len(recorder.accepted) == 1
            assert recorder.accepted[0]["source_offset"] == 0
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# R1-E8b：controller 侧拒收诊断
# ──────────────────────────────────────────────────────────────────────
class TestControllerRejectionDiagnostics:
    """controller 拒收结果必须留下结构化原因，且不污染 accepted。"""

    def test_rejections_recorded_by_reason_without_polluting_accepted(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorder = _CapturingRecorder()
        plan = _installed_plan(k_hit_new=42, row_value=0.5, buffer_len=10)
        controller = _make_running_controller(
            monkeypatch, plan=plan, objective_evidence=recorder,
        )
        # 活动状态来自生产首计划安装（_install_first_plan → _accept_plan）：
        # 已安装缓冲与击球步都是真实安装事实，不是手工伪造字段。
        buffer_before = controller._U_buffer.copy()
        assert np.array_equal(buffer_before, np.full((10, _NU), 0.5))
        assert controller._k_hit == 42
        assert controller._async_prefix_len == 0
        # 首计划安装已写 attempt/accepted：此后只统计拒收阶段的证据写入。
        recorder.clear()
        replanner = _make_started_replanner()
        monkeypatch.setattr(controller, "_replanner", replanner)
        try:
            cases: list[tuple[PlanResult, int, str]] = [
                # 代际不匹配：controller 当前 generation=1，结果 generation=0。
                (PlanResult(request_step=0, k_hit_new=10, generation=0, U_mpc_full=np.ones((10, _NU))), 0, "generation"),
                (PlanResult(request_step=-1, k_hit_new=10, generation=1), 0, "request_step"),
                (PlanResult(request_step=9, k_hit_new=30, generation=1, U_mpc_full=np.ones((10, _NU))), 4, "negative_elapsed"),
                (PlanResult(request_step=0, k_hit_new=40, generation=1, U_mpc_full=np.ones((5, _NU))), 5, "overrun"),
                (PlanResult(request_step=0, k_hit_new=3, generation=1, U_mpc_full=np.ones((10, _NU))), 3, "k_hit"),
                # degraded：solver 序列 10 行不可安装，JT 源只有 2 行 → elapsed=2 越界。
                (
                    PlanResult(
                        request_step=0,
                        k_hit_new=30,
                        generation=1,
                        solver_ok=False,
                        U_mpc_full=np.ones((10, _NU)),
                        U_buffer=np.ones((2, _NU)),
                        control_origin="jt",
                    ),
                    2,
                    "overrun",
                ),
            ]
            for result, step, _expected in cases:
                assert controller._apply_async_result(result, step) == "ignored"

            # 拒绝不得改写安装状态、不得写 attempt/accepted。
            assert np.array_equal(controller._U_buffer, buffer_before)
            assert controller._k_hit == 42
            assert controller._async_prefix_len == 0
            assert recorder.attempts == []
            assert recorder.accepted == []

            snapshot = controller.diagnostic_snapshot()
            assert snapshot["schema_version"] == 1
            assert snapshot["generation"] == 1
            controller_part = snapshot["controller"]
            # 首计划真实安装计入 accepted_plans；6 次拒收不增加该计数。
            assert controller_part["accepted_plans"] == 1
            assert controller_part["rejected"] == len(cases)
            assert controller_part["rejected_by_reason"] == {
                "generation": 1,
                "request_step": 1,
                "negative_elapsed": 1,
                "overrun": 2,
                "k_hit": 1,
            }
            records = controller_part["rejection_records"]
            assert isinstance(records, list) and len(records) == len(cases)
            assert [record["reason"] for record in records] == [case[2] for case in cases]
            degraded = records[-1]
            assert degraded["source"] == "fallback"
            assert degraded["source_len"] == 2
            assert degraded["elapsed"] == 2
            _walk_json_scalars(snapshot)
            assert _contains_ndarray(snapshot) is False

            # 冻结深拷贝：修改返回值不影响后续快照。
            snapshot["controller"]["rejected"] = 999
            records[0]["reason"] = "tampered"
            fresh = controller.diagnostic_snapshot()
            assert fresh["controller"]["rejected"] == len(cases)
            assert fresh["controller"]["rejection_records"][0]["reason"] == "generation"
        finally:
            controller.stop()

    def test_real_worker_flow_reconciles_requested_completed_accepted(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorder = _CapturingRecorder()
        controller = _make_running_controller(
            monkeypatch, objective_evidence=recorder,
        )
        # 只统计 worker/异步阶段：首计划安装证据不属于本节点断言。
        recorder.clear()
        planner = _ImmediatePlanner(
            lambda: PlanResult(
                request_step=-1, k_hit_new=30, U_mpc_full=np.ones((10, _NU)),
            )
        )
        replanner = _make_replanner(planner)
        monkeypatch.setattr(controller, "_replanner", replanner)
        try:
            try:
                replanner.start()
                assert replanner.submit(_make_request(step=0)) is True
                assert planner.entered.wait(2.0) is True
                planner.release.set()
                replanner.stop()
            finally:
                planner.release.set()
                replanner.stop()

            assert replanner.diagnostic_snapshot()["published"] == 1
            result = replanner.apply_new_plan()
            assert result is not None
            # 模拟主线程消费前又开了新一代：结果成为迟到/跨代结果。
            replanner._epoch = replanner.generation + 1
            assert controller._apply_async_result(result, step=0) == "ignored"

            snapshot = controller.diagnostic_snapshot()
            worker = snapshot["worker"]
            assert worker["requested"] == 1
            assert worker["published"] == 1
            assert worker["consumed"] == 1
            assert worker["discarded"] == 0
            controller_part = snapshot["controller"]
            # 首计划真实安装计数 1；迟到的异步结果不增加。
            assert controller_part["accepted_plans"] == 1
            assert controller_part["rejected_by_reason"] == {"generation": 1}
            # 请求/完成/接受差异可被诊断解释：本节点异步请求 1 =
            # 本次 accepted 0 + rejected 1（首计划安装计数另行计入）。
            assert recorder.accepted == []
        finally:
            controller.stop()

    def test_accepted_plan_counted_and_worker_snapshot_merged(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        worker_snapshot = {
            "schema_version": 1,
            "generation": 1,
            "requested": 3,
            "published": 2,
            "consumed": 2,
            "discarded": 1,
            "discarded_by_reason": {"generation": 1},
            "discard_records": [],
        }
        recorder = _CapturingRecorder()
        controller = _make_running_controller(
            monkeypatch, objective_evidence=recorder,
        )
        recorder.clear()
        # worker 合同夹具：真实 AsyncReplanner 实例 + 固定快照（合并语义在
        # controller 侧，worker 自身快照已由 R1-E8a 单独覆盖）。
        replanner = _make_started_replanner()
        monkeypatch.setattr(
            replanner,
            "diagnostic_snapshot",
            lambda: copy.deepcopy(worker_snapshot),
        )
        monkeypatch.setattr(controller, "_replanner", replanner)
        try:
            result = PlanResult(
                request_step=0, k_hit_new=30, generation=1, U_mpc_full=np.ones((10, _NU)),
            )
            assert controller._apply_async_result(result, step=0) == "applied"
            assert len(recorder.accepted) == 1

            snapshot = controller.diagnostic_snapshot()
            # 首计划安装 1 + 本次异步接受 1。
            assert snapshot["controller"]["accepted_plans"] == 2
            assert snapshot["controller"]["rejected"] == 0
            assert snapshot["worker"]["requested"] == 3
            # worker 段与 controller 段相互隔离（深拷贝）。
            snapshot["worker"]["requested"] = 999
            snapshot["controller"]["accepted_plans"] = 999
            fresh = controller.diagnostic_snapshot()
            assert fresh["worker"]["requested"] == 3
            assert fresh["controller"]["accepted_plans"] == 2
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# R1-E8c：stop 收尾冻结 + 主线程写 recorder
# ──────────────────────────────────────────────────────────────────────
class TestFinalizeDiagnosticsContract:
    """stop() 冻结诊断并只由主线程写 record_diagnostic。"""

    def test_stop_freezes_diagnostics_and_writes_recorder_once(self) -> None:
        recorder = _CapturingRecorder()
        controller = _make_idle_controller(objective_evidence=recorder)
        try:
            controller.stop()

            assert len(recorder.diagnostics) == 1
            assert recorder.diagnostic_thread_ids == [threading.get_ident()]
            frozen = controller.last_diagnostic_snapshot
            assert frozen is not None
            assert frozen["schema_version"] == 1
            assert "worker" in frozen and "controller" in frozen
            # 只读属性返回独立副本。
            frozen["controller"]["rejected"] = 123
            assert controller.last_diagnostic_snapshot["controller"]["rejected"] == 0
            assert recorder.diagnostics[0]["controller"]["rejected"] == 0
            # stop 幂等：重复收尾不再重复写 recorder。
            controller.stop()
            assert len(recorder.diagnostics) == 1
        finally:
            controller.stop()

    def test_stop_without_record_diagnostic_method_is_safe(self) -> None:
        old_recorder = SimpleNamespace(
            record_plan_attempt=lambda record: None,
            accept_plan=lambda record: None,
        )
        controller = _make_idle_controller(objective_evidence=old_recorder)
        try:
            # 旧 recorder 没有 record_diagnostic：不得抛异常。
            controller.stop()
            assert controller.last_diagnostic_snapshot is not None
        finally:
            controller.stop()


# ──────────────────────────────────────────────────────────────────────
# R1-E8d：reset 隔离
# ──────────────────────────────────────────────────────────────────────
class TestDiagnosticsResetIsolation:
    """reset 后 controller 侧诊断记录与冻结快照都必须清空。"""

    def test_reset_clears_controller_diagnostics(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorder = _CapturingRecorder()
        controller = _make_running_controller(
            monkeypatch, objective_evidence=recorder,
        )
        replanner = _make_started_replanner()
        monkeypatch.setattr(controller, "_replanner", replanner)
        try:
            rejected = PlanResult(request_step=-1, k_hit_new=10, generation=1)
            assert controller._apply_async_result(rejected, step=0) == "ignored"
            accepted = PlanResult(
                request_step=0, k_hit_new=30, generation=1, U_mpc_full=np.ones((10, _NU)),
            )
            assert controller._apply_async_result(accepted, step=0) == "applied"
            controller.stop()
            snapshot = controller.diagnostic_snapshot()
            assert snapshot["controller"]["rejected"] == 1
            # 首计划真实安装 1 + 本次异步接受 1。
            assert snapshot["controller"]["accepted_plans"] == 2
            assert controller.last_diagnostic_snapshot is not None

            controller._reset_async_diagnostics()

            fresh = controller.diagnostic_snapshot()
            assert fresh["controller"]["rejected"] == 0
            assert fresh["controller"]["accepted_plans"] == 0
            assert fresh["controller"]["rejected_by_reason"] == {}
            assert fresh["controller"]["rejection_records"] == []
            assert controller.last_diagnostic_snapshot is None
        finally:
            replanner.stop()
