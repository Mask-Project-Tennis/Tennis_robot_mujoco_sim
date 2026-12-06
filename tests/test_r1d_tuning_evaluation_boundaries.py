"""R1D 调参评价切片的索引/有限性边界测试（E2b 的 S2 + S3）。

覆盖 plan.md L71–81 冻结的索引契约与 L83–91 冻结的有限性契约：

* 事件 step（零基）→ 完成步 step+1 的转换，``post_contact_steps`` 必须
  用完成步而不是原始事件索引；
* 初始帧（``history_includes_initial_state=True``）不计入已执行物理步，也不
  能混进 settle 窗口；
* 越界接触事件只能作为证据失败，不能成功；
* 早期/末期 TCP、tau 等非有限输入必须安全失败且 ``allow_nan=False`` 可落盘；
* 原始接触事件与 history 数组不得被评价逻辑改写（含 NaN 位模式）。

断言全部来自冻结契约，不从当前实现反推期望。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.episode_runner import EpisodeRunner
from src.perception.types import BallEstimate
from src.sim.episode.evaluation import (
    EvaluationProtocol,
    RecoveryOutcome,
    contact_success,
    evaluate_episode,
    evaluate_unreachable,
    run_recovery_hold,
)

NQ = 7
NU = 7
DT = 0.005

SCHEMA = "r1d_tuning_evaluation_v2"
INDEX_CONVENTION = {
    "event_step": "zero_based_post_step",
    "completed_step": "one_based_count",
    "post_contact_steps": "executed_minus_contact_completed",
}

_ARRAY_SOURCES = (
    "X_history",
    "U_history",
    "ball_pos_history",
    "ball_vel_history",
    "tcp_speed_history",
    "tau_history",
)

_NONFINITE_VALUES = {
    "nan": float("nan"),
    "inf": float("inf"),
    "-inf": float("-inf"),
}


# ---------------------------------------------------------------------------
# 轻量 fake（与评价模块读取的字段一一对应，不加载 MuJoCo）
# ---------------------------------------------------------------------------


def _state(*, qdot: float = 0.0) -> np.ndarray:
    """构造一帧 [q, qdot] 状态（关节角全 0）。"""
    state = np.zeros(2 * NQ, dtype=np.float64)
    state[NQ:] = qdot
    return state


def _states(steps: int, *, qdot: float = 0.0) -> list[np.ndarray]:
    """构造 ``steps`` 个已执行物理帧。"""
    return [_state(qdot=qdot) for _ in range(steps)]


def _limits() -> SimpleNamespace:
    """构造评价需要的关节限位事实。"""
    return SimpleNamespace(
        q_lower=np.full(NQ, -2.0, dtype=np.float64),
        q_upper=np.full(NQ, 2.0, dtype=np.float64),
        qdot_max=np.full(NQ, 10.0, dtype=np.float64),
    )


def _prep(
    *,
    dt: float = DT,
    limits: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """构造评价入口需要的准备快照。"""
    return SimpleNamespace(
        execution=SimpleNamespace(NQ=NQ, NU=NU),
        limits=_limits() if limits is None else limits,
        dt=dt,
    )


def _contact(
    step: int = 100,
    *,
    speed: float = 1.0,
    surface: str = "face",
    geom: str = "racket_face",
    hit_type: str = "active",
) -> dict[str, Any]:
    """构造一个物理拍面接触事件（dict 形式，便于缺键测试）。"""
    return {
        "step": step,
        "time_s": step * DT,
        "surface_kind": surface,
        "other_geom_name": geom,
        "face_speed_m_s": speed,
        "physical_contact": True,
        "hit_type": hit_type,
        "distance_m": 0.0,
    }


def _recovery(*, failed: bool = False, numerical_failure: bool = False) -> RecoveryOutcome:
    """构造恢复保持结果。"""
    return RecoveryOutcome(
        start_step=500,
        end_step=500,
        steps=0,
        failed=failed,
        failure_reason=None,
        numerical_failure=numerical_failure,
    )


def _run_metrics(
    steps: int = 500,
    *,
    stop_reason: str = "mpc_done",
    unsafe: bool = False,
    error: str | None = None,
) -> dict[str, Any]:
    """构造主控制段指标字典。"""
    metrics: dict[str, Any] = {
        "total_steps": steps,
        "safe_steps": steps,
        "mpc_done": stop_reason == "mpc_done",
        "stop_reason": stop_reason,
        "unsafe": unsafe,
    }
    if error is not None:
        metrics["error"] = error
    return metrics


def _assembly(
    steps: int,
    *,
    contact_events: list[dict[str, Any]] | None = None,
    unsafe: bool = False,
    last_stop_reason: str | None = None,
    initial_state: np.ndarray | None = None,
) -> SimpleNamespace:
    """构造评价入口需要的组装快照。

    ``initial_state`` 非空时按 ``assemble`` 的真实行为把初始帧放在
    ``X_history`` 首位并置 ``history_includes_initial_state=True``。
    """
    x_history = _states(steps)
    includes_initial = initial_state is not None
    if initial_state is not None:
        x_history = [np.asarray(initial_state, dtype=np.float64).copy()] + x_history
    sim = SimpleNamespace(
        X_history=x_history,
        U_history=[np.zeros(NU, dtype=np.float64) for _ in range(steps)],
        ball_pos_history=[np.zeros(3, dtype=np.float64) for _ in range(steps)],
        ball_vel_history=[np.zeros(3, dtype=np.float64) for _ in range(steps)],
        tcp_speed_history=[0.0] * steps,
        tau_history=[np.zeros(NU, dtype=np.float64) for _ in range(steps)],
        contact_events=[] if contact_events is None else contact_events,
        history_includes_initial_state=includes_initial,
    )
    safety = SimpleNamespace(last_stop_reason=last_stop_reason)
    return SimpleNamespace(sim_component=sim, safety=safety)


def _evaluate(
    assembly: SimpleNamespace,
    *,
    prep: SimpleNamespace | None = None,
    run_metrics: dict[str, Any] | None = None,
    recovery: RecoveryOutcome | None = None,
    protocol: EvaluationProtocol | None = None,
    wall_time_s: float | None = 0.5,
) -> dict[str, Any]:
    """以默认协议调用评价入口。"""
    return evaluate_episode(
        prep=_prep() if prep is None else prep,
        assembly=assembly,
        run_metrics=_run_metrics() if run_metrics is None else run_metrics,
        protocol=EvaluationProtocol() if protocol is None else protocol,
        recovery=_recovery() if recovery is None else recovery,
        wall_time_s=wall_time_s,
    )


# ---------------------------------------------------------------------------
# 只读快照与断言工具
# ---------------------------------------------------------------------------


def _copy_history(values: Sequence[Any]) -> list[np.ndarray]:
    """逐帧复制 history，用于调用后逐位比较。"""
    return [np.array(np.asarray(value, dtype=np.float64), copy=True) for value in values]


def _assert_history_unchanged(actual: Sequence[Any], before: Sequence[np.ndarray]) -> None:
    """断言 history 未被评价逻辑改写（含 NaN 位模式）。"""
    assert len(actual) == len(before)
    for after_value, before_value in zip(actual, before):
        after_arr = np.asarray(after_value, dtype=np.float64)
        assert np.array_equal(after_arr, before_value, equal_nan=True)
        assert after_arr.tobytes() == before_value.tobytes()


def _assert_events_unchanged(
    actual: Sequence[dict[str, Any]],
    before: Sequence[dict[str, Any]],
) -> None:
    """断言接触事件字典逐字段不变、键集合不变。"""
    assert len(actual) == len(before)
    for after_event, before_event in zip(actual, before):
        assert set(after_event.keys()) == set(before_event.keys())
        for key, expected in before_event.items():
            observed = after_event[key]
            if isinstance(expected, float) and np.isnan(expected):
                assert isinstance(observed, float) and np.isnan(observed)
            else:
                assert observed == expected


def _assert_strict_json(result: dict[str, Any]) -> None:
    """断言返回值可被严格 JSON（禁止 NaN/Inf）序列化。"""
    json.dumps(result, allow_nan=False, ensure_ascii=False)


def _assert_numerical_failure(
    result: dict[str, Any],
    expected_sources: list[str],
) -> None:
    """断言安全失败 + 数值来源精确匹配。"""
    _assert_strict_json(result)
    assert result["status"] == "failed"
    assert result["safe_complete_success"] is False
    assert result["safety"]["numerical_failure"] is True
    assert result["safety"]["numerical_failure_sources"] == expected_sources


def _inject_array(
    sim: SimpleNamespace,
    source: str,
    value: float,
    position: str,
) -> None:
    """把 ``value`` 注入指定 history 的首帧或末帧。"""
    history = getattr(sim, source)
    index = 0 if position == "first" else len(history) - 1
    if source == "tcp_speed_history":
        history[index] = value
        return
    frame = np.array(history[index], dtype=np.float64, copy=True)
    frame[0] = value
    history[index] = frame


# ---------------------------------------------------------------------------
# S2：完成步索引边界
# ---------------------------------------------------------------------------

_INDEX_CASES = (
    (0, True),
    (100, True),
    (399, True),
    (400, False),
    (499, False),
)


@pytest.mark.parametrize(("event_step", "expect_qualified"), _INDEX_CASES)
@pytest.mark.parametrize(
    "with_initial_frame",
    (False, True),
    ids=("no_initial_frame", "with_initial_frame"),
)
def test_completed_contact_index_boundaries(
    event_step: int,
    expect_qualified: bool,
    with_initial_frame: bool,
) -> None:
    """事件 step 0/100/399/400/499 的完成步边界（plan L71–81）。

    deadline 是“完成步上限”：completed=step+1 ≤ 400 才合格，因此 399 合格、
    400 不合格；post_contact_steps 用 completed 而非事件索引。
    """
    initial = _state() if with_initial_frame else None
    assembly = _assembly(500, contact_events=[_contact(event_step)], initial_state=initial)
    result = _evaluate(assembly)

    completed = event_step + 1
    contact = result["contact"]

    # 初始帧不计入已执行物理步：两种 history 形态下 N 都是 500。
    assert result["evaluated_steps"] == 500
    assert result["contact"]["contact_step"] == event_step
    assert contact["contact_time_s"] == pytest.approx(event_step * DT)
    assert contact["contact_completed_step"] == completed
    assert contact["contact_completed_time_s"] == pytest.approx(completed * DT)
    assert result["post_contact_steps"] == 500 - completed
    assert result["contact_success"] is expect_qualified

    if expect_qualified:
        assert result["safe_complete_success"] is True
        assert result["status"] == "ok"
        assert result["failure_reason"] is None
        assert result["evidence_issues"] == []
    else:
        assert result["safe_complete_success"] is False
        # status 规则保持既有“完成度/安全”语义（plan L89、任务书 3.10）：
        # 本回合跑满 500 步且无安全停，status 仍为 ok；科学失败由
        # safe_complete_success=False 与 failure_reason 表达。
        assert result["status"] == "ok"
        assert result["failure_reason"] == "no_qualified_contact:contact_too_late"
        assert result["evidence_issues"] == []


def test_initial_frame_does_not_count_as_step() -> None:
    """初始帧 + 500 执行帧时事件 239 的完成步是 240，触后观察 260 步。"""
    assembly = _assembly(500, contact_events=[_contact(239)], initial_state=_state())
    result = _evaluate(assembly)

    assert result["evaluated_steps"] == 500
    assert result["contact"]["contact_completed_step"] == 240
    assert result["post_contact_steps"] == 260
    assert result["safe_complete_success"] is True
    assert result["status"] == "ok"


def test_settle_window_excludes_initial_frame() -> None:
    """初始帧不得计入 settle 窗口；窗口长度只数已执行物理帧。

    反例判别：初始帧 qdot=0 时，若实现错误地把初始帧计入窗口，则
    “初始帧 + 19 执行帧”会凑满 20 帧并被判 ``qdot_ok=True``；正确实现
    只有 19 个执行帧，窗口不足 20 帧必须 ``qdot_ok=False``。
    """
    initial = np.zeros(2 * NQ, dtype=np.float64)

    # 初始帧 + 19 执行帧：N=19 < settle_window_steps=20，qdot 窗口不可用。
    # 初始帧 qdot 置 0，确保此断言能区分“是否扣除初始帧”，而不是被
    # 初始帧的超限 qdot 顺手判负（评审 M2：旧写法恒假阴性）。
    short = _evaluate(_assembly(19, initial_state=initial))
    assert short["evaluated_steps"] == 19
    assert short["settle"]["qdot_ok"] is False
    assert short["settle"]["ok"] is False

    # 初始帧 qdot 极大、执行帧全 0：N=20 时窗口只取 20 个执行帧，
    # 初始帧不得污染窗口。
    polluted_initial = np.zeros(2 * NQ, dtype=np.float64)
    polluted_initial[NQ:] = 100.0
    enough = _evaluate(_assembly(20, initial_state=polluted_initial))
    assert enough["evaluated_steps"] == 20
    assert enough["settle"]["qdot_ok"] is True
    assert enough["settle"]["tcp_ok"] is True
    assert enough["settle"]["ok"] is True


def test_initial_frame_alone_is_zero_executed_steps() -> None:
    """有初始帧但无执行帧时 N=0，不产生接触/触后观察，且严格 JSON 可落盘。"""
    assembly = _assembly(0, contact_events=[], initial_state=_state())
    result = _evaluate(assembly)

    assert result["evaluated_steps"] == 0
    assert result["contact_success"] is False
    assert result["contact"]["contact_step"] == -1
    assert result["contact"]["contact_completed_step"] is None
    assert result["contact"]["contact_completed_time_s"] is None
    assert result["post_contact_steps"] == 0
    assert result["safe_complete_success"] is False
    assert result["status"] == "failed"
    assert result["evidence_issues"] == []
    json.dumps(result, allow_nan=False)


def test_run_metrics_error_other_value_is_not_numerical_source() -> None:
    """``run_metrics.error`` 只有等于 ``numerical_failure`` 时才记数值来源。"""
    assembly = _assembly(120, contact_events=[])
    metrics = _run_metrics(120, stop_reason="mpc_done", error="timeout")
    result = _evaluate(assembly, run_metrics=metrics)

    assert result["safety"]["numerical_failure"] is False
    assert result["safety"]["numerical_failure_sources"] == []
    json.dumps(result, allow_nan=False)


def test_out_of_range_event_cannot_succeed() -> None:
    """事件 step >= N 只能作为证据失败，不能成功。"""
    # a) 有一帧合格接触 + 一个越界事件：接触指标仍按合格事件计算，
    #    但整回合必须因证据失败，且无其它首要原因时给出 invalid_evaluation_evidence。
    events = [_contact(100), _contact(500)]
    assembly = _assembly(500, contact_events=events)
    snapshot = copy.deepcopy(events)
    result = _evaluate(assembly)

    assert result["evidence_issues"] == ["contact_step_out_of_range"]
    assert result["contact_success"] is True
    assert result["contact"]["contact_step"] == 100
    assert result["contact"]["contact_completed_step"] == 101
    assert result["post_contact_steps"] == 399
    assert result["safe_complete_success"] is False
    assert result["status"] == "failed"
    assert result["failure_reason"] == "invalid_evaluation_evidence"
    _assert_events_unchanged(assembly.sim_component.contact_events, snapshot)

    # b) 唯一事件恰好等于 N：越界 + post=0，首要原因仍按既有优先级链保留。
    events_b = [_contact(100)]
    assembly_b = _assembly(100, contact_events=events_b)
    snapshot_b = copy.deepcopy(events_b)
    result_b = _evaluate(assembly_b)
    assert result_b["evidence_issues"] == ["contact_step_out_of_range"]
    assert result_b["contact_success"] is True
    assert result_b["post_contact_steps"] == 0
    assert result_b["safe_complete_success"] is False
    assert result_b["status"] == "failed"
    assert result_b["failure_reason"] == "post_contact_observation_short"
    _assert_events_unchanged(assembly_b.sim_component.contact_events, snapshot_b)


def test_legacy_contact_event_is_unchanged() -> None:
    """评价入口不得改写原始接触事件与 history 数组。"""
    events = [
        _contact(100),
        _contact(50, speed=0.2),
        _contact(300, surface="edge"),
    ]
    assembly = _assembly(500, contact_events=events)
    sim = assembly.sim_component
    events_before = copy.deepcopy(sim.contact_events)
    histories_before = {
        name: _copy_history(getattr(sim, name)) for name in _ARRAY_SOURCES
    }

    result = _evaluate(assembly)

    _assert_events_unchanged(sim.contact_events, events_before)
    for name, before in histories_before.items():
        _assert_history_unchanged(getattr(sim, name), before)
    # 事件原索引/legacy 时间仍是事件原值，不受完成步换算影响。
    assert result["contact"]["contact_step"] == 100
    assert result["contact"]["contact_time_s"] == pytest.approx(0.5)
    assert result["contact"]["contact_completed_step"] == 101
    # 正确区间（step100）下 contact/status/safety 结论与旧语义一致。
    assert result["contact_success"] is True
    assert result["status"] == "ok"
    assert result["failure_reason"] is None


def test_no_contact_events_is_explicit_failure() -> None:
    """无任何事件时：completed_step/time 为 None、post=0、显式失败。"""
    result = _evaluate(_assembly(500, contact_events=[]))
    contact = result["contact"]

    assert contact["contact_step"] == -1
    assert contact["contact_completed_step"] is None
    assert contact["contact_completed_time_s"] is None
    assert contact["contact_distance_m"] is None
    assert contact["reason"] == "no_physical_contact"
    assert result["contact_success"] is False
    assert result["post_contact_steps"] == 0
    assert result["failure_reason"] == "no_qualified_contact:no_physical_contact"
    # status 仍按既有完成度/安全规则判定（plan L89、任务书 3.10）：跑满 500
    # 步且无安全停时为 ok；失败由 safe_complete_success/failure_reason 表达。
    assert result["status"] == "ok"
    assert result["evidence_issues"] == []
    _assert_strict_json(result)


def test_negative_event_step_is_not_qualified_and_not_out_of_range() -> None:
    """负索引事件不得合格，也不得被当作越界证据。"""
    assembly = _assembly(500, contact_events=[_contact(-1)])
    snapshot = copy.deepcopy(assembly.sim_component.contact_events)
    result = _evaluate(assembly)
    contact = result["contact"]

    assert contact["contact_success"] is False
    assert contact["contact_step"] == -1
    assert contact["contact_completed_step"] is None
    assert contact["contact_completed_time_s"] is None
    assert result["contact_success"] is False
    assert result["evidence_issues"] == []
    assert result["failure_reason"].startswith("no_qualified_contact")
    _assert_events_unchanged(assembly.sim_component.contact_events, snapshot)


def test_multiple_events_pick_first_qualified_in_order() -> None:
    """同回合（含同一帧）多事件时按事件顺序取首个合格接触。"""
    # 第一个是物理 face 事件但 geom 不是 racket_face，第二个合格。
    result = _evaluate(
        _assembly(500, contact_events=[_contact(100, geom="ground"), _contact(101)])
    )
    assert result["contact_success"] is True
    assert result["contact"]["contact_step"] == 101
    assert result["contact"]["contact_completed_step"] == 102
    assert result["contact"]["other_geom_name"] == "racket_face"
    assert result["post_contact_steps"] == 398

    # 同一 step 多事件：第一个拍速不足，第二个合格，选中第二个。
    picked = contact_success(
        [_contact(100, speed=0.1), _contact(100, speed=1.0)],
        EvaluationProtocol(),
    )
    assert picked["contact_success"] is True
    assert picked["contact_step"] == 100
    assert picked["face_speed_m_s"] == pytest.approx(1.0)
    assert picked["contact_completed_step"] == 101


def test_contact_min_face_speed_is_strict() -> None:
    """拍速阈值是严格大于：恰好 0.3 不合格，0.3000001 合格。"""
    protocol = EvaluationProtocol()
    exact = contact_success([_contact(100, speed=0.3)], protocol)
    assert exact["contact_success"] is False
    assert exact["reason"] == "face_speed_too_low"
    assert exact["contact_completed_step"] == 101

    above = contact_success([_contact(100, speed=0.3000001)], protocol)
    assert above["contact_success"] is True
    assert above["reason"] == "ok"


def test_nonfinite_face_speed_is_not_qualified() -> None:
    """非有限拍速不得合格，输出字段必须是 None 而非 NaN。"""
    protocol = EvaluationProtocol()
    for speed in (float("nan"), float("inf"), float("-inf")):
        result = contact_success([_contact(100, speed=speed)], protocol)
        assert result["contact_success"] is False
        assert result["reason"] == "non_finite_face_speed"
        assert result["face_speed_m_s"] is None
        assert result["contact_completed_step"] == 101
        json.dumps(result, allow_nan=False, ensure_ascii=False)


# ---------------------------------------------------------------------------
# S3：有限性/数值失败
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("source", _ARRAY_SOURCES)
@pytest.mark.parametrize("kind", ("nan", "inf", "-inf"))
@pytest.mark.parametrize("position", ("first", "last"))
def test_nonfinite_history_arrays_are_serializable_failure(
    source: str,
    kind: str,
    position: str,
) -> None:
    """任一 history 首/末帧出现 NaN/±Inf：安全失败且严格 JSON 可落盘。"""
    assembly = _assembly(500, contact_events=[_contact(100)])
    sim = assembly.sim_component
    _inject_array(sim, source, _NONFINITE_VALUES[kind], position)
    before = _copy_history(getattr(sim, source))
    events_before = copy.deepcopy(sim.contact_events)

    result = _evaluate(assembly)

    expected = {
        "X_history": ["X_history", "metrics"],
        "U_history": ["U_history"],
        "ball_pos_history": ["ball_pos_history"],
        "ball_vel_history": ["ball_vel_history"],
        "tcp_speed_history": ["tcp_speed_history", "metrics"],
        "tau_history": ["tau_history", "metrics"],
    }[source]
    _assert_numerical_failure(result, expected)
    _assert_history_unchanged(getattr(sim, source), before)
    _assert_events_unchanged(sim.contact_events, events_before)

    metrics = result["metrics"]
    if source == "X_history":
        # ``_inject_array`` 注入的是位置分量：按指标实际依赖分开判断后，
        # 位置污染只抹掉限位裕量，有限的速度指标必须保留（R1-05）。
        assert metrics["min_joint_margin_rad"] is None
        assert metrics["max_qdot_rad_s"] == 0.0
        assert result["settle"]["qdot_ok"] is True
        assert result["settle"]["ok"] is True
    elif source == "tcp_speed_history":
        assert metrics["max_tcp_speed_m_s"] is None
        assert result["settle"]["tcp_ok"] is False
        assert result["settle"]["ok"] is False
    elif source == "tau_history":
        assert metrics["control_effort_integral_n2m2s"] is None
    else:
        # 不直接污染指标的来源：其它真实零指标仍为 0（不是 None）。
        assert metrics["min_joint_margin_rad"] == pytest.approx(2.0)
        assert metrics["max_qdot_rad_s"] == 0.0
        assert metrics["max_tcp_speed_m_s"] == 0.0
        assert metrics["control_effort_integral_n2m2s"] == 0.0
    assert metrics["wall_time_s"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("field", "output_key"),
    (
        ("time_s", "contact_time_s"),
        ("distance_m", "contact_distance_m"),
        ("face_speed_m_s", "face_speed_m_s"),
    ),
)
def test_nonfinite_contact_events_are_serializable_failure(
    field: str,
    output_key: str,
) -> None:
    """接触事件提供的浮点字段非有限：安全失败，输出该字段为 None。"""
    event = _contact(100)
    event[field] = float("nan")
    assembly = _assembly(500, contact_events=[event])
    events_before = copy.deepcopy(assembly.sim_component.contact_events)

    result = _evaluate(assembly)

    _assert_numerical_failure(result, ["contact_events"])
    assert result["contact"][output_key] is None
    _assert_events_unchanged(assembly.sim_component.contact_events, events_before)
    if field == "face_speed_m_s":
        assert result["contact_success"] is False
        assert result["contact"]["reason"] == "non_finite_face_speed"
    else:
        # 非有限时间/距离不改变“是否合格”，只是输出不可信字段置 None。
        assert result["contact_success"] is True


@pytest.mark.parametrize(
    ("case", "expected_sources"),
    (("recovery", ["recovery"]), ("run_metrics", ["run_metrics.error"])),
)
def test_nonfinite_status_sources_are_serializable_failure(
    case: str,
    expected_sources: list[str],
) -> None:
    """恢复保持/主控制段报告的数值失败必须进入来源列表。"""
    assembly = _assembly(500, contact_events=[_contact(100)])
    if case == "recovery":
        result = _evaluate(assembly, recovery=_recovery(numerical_failure=True))
    else:
        result = _evaluate(
            assembly,
            run_metrics=_run_metrics(500, error="numerical_failure"),
        )
    _assert_numerical_failure(result, expected_sources)


def test_nonfinite_evidence_is_serializable_failure() -> None:
    """plan L123 汇总入口：任一证据非有限都必须安全失败且严格 JSON 可落盘。"""
    expected_by_source = {
        "X_history": ["X_history", "metrics"],
        "U_history": ["U_history"],
        "ball_pos_history": ["ball_pos_history"],
        "ball_vel_history": ["ball_vel_history"],
        "tcp_speed_history": ["tcp_speed_history", "metrics"],
        "tau_history": ["tau_history", "metrics"],
    }
    for source in _ARRAY_SOURCES:
        assembly = _assembly(500, contact_events=[_contact(100)])
        _inject_array(assembly.sim_component, source, float("nan"), "last")
        result = _evaluate(assembly)
        _assert_numerical_failure(result, expected_by_source[source])
        assert result["safe_complete_success"] is False

    # 接触事件浮点字段、恢复保持 flag、主控制段 error 与 wall_time 同属
    # 数值失败分类，但来源字符串各不相同。
    bad_event = _contact(100)
    bad_event["face_speed_m_s"] = float("nan")
    _assert_numerical_failure(
        _evaluate(_assembly(500, contact_events=[bad_event])), ["contact_events"]
    )
    _assert_numerical_failure(
        _evaluate(
            _assembly(500, contact_events=[_contact(100)]),
            recovery=_recovery(numerical_failure=True),
        ),
        ["recovery"],
    )
    _assert_numerical_failure(
        _evaluate(
            _assembly(500, contact_events=[_contact(100)]),
            run_metrics=_run_metrics(500, error="numerical_failure"),
        ),
        ["run_metrics.error"],
    )
    wall_result = _evaluate(
        _assembly(500, contact_events=[_contact(100)]), wall_time_s=float("-inf")
    )
    _assert_numerical_failure(wall_result, ["metrics"])
    assert wall_result["metrics"]["wall_time_s"] is None


def test_nonfinite_wall_time_is_metrics_failure() -> None:
    """wall_time_s 非有限：置 None 并记 metrics 来源。"""
    result = _evaluate(_assembly(500, contact_events=[_contact(100)]), wall_time_s=float("nan"))

    _assert_numerical_failure(result, ["metrics"])
    assert result["metrics"]["wall_time_s"] is None
    # 其它指标仍有限，不因 wall_time 污染。
    assert result["metrics"]["min_joint_margin_rad"] == pytest.approx(2.0)
    assert result["metrics"]["max_qdot_rad_s"] == 0.0
    assert result["metrics"]["max_tcp_speed_m_s"] == 0.0
    assert result["metrics"]["control_effort_integral_n2m2s"] == 0.0


def test_nonfinite_failure_keeps_primary_reason() -> None:
    """数值失败不得抢走既有首要失败原因（plan L89 优先级链）。"""
    # a) 无物理接触 + 触后 TCP 非有限：首要原因仍是 no_qualified_contact。
    assembly_a = _assembly(500, contact_events=[])
    assembly_a.sim_component.tcp_speed_history[-1] = float("nan")
    result_a = _evaluate(assembly_a)
    assert result_a["failure_reason"].startswith("no_qualified_contact")
    assert result_a["safety"]["numerical_failure"] is True
    assert result_a["safety"]["numerical_failure_sources"] == [
        "tcp_speed_history",
        "metrics",
    ]

    # b) 触前安全停 + tau 非有限：首要原因仍是无合格接触（既有链最高优先级），
    #    但安全停分类与数值失败分类都必须保留。
    assembly_b = _assembly(500, contact_events=[])
    assembly_b.sim_component.tau_history[-1] = np.full(NU, float("nan"))
    result_b = _evaluate(
        assembly_b,
        run_metrics=_run_metrics(500, stop_reason="unsafe", unsafe=True),
    )
    assert result_b["failure_reason"].startswith("no_qualified_contact")
    assert result_b["safety"]["stop_before_contact"] is True
    assert result_b["safety"]["numerical_failure"] is True
    assert result_b["safety"]["numerical_failure_sources"] == ["tau_history", "metrics"]

    # c) 触后观察不足 + U 非有限：首要原因仍是 post_contact_observation_short。
    assembly_c = _assembly(150, contact_events=[_contact(100)])
    assembly_c.sim_component.U_history[0][0] = float("nan")
    result_c = _evaluate(assembly_c, run_metrics=_run_metrics(150, stop_reason="max_steps"))
    assert result_c["failure_reason"] == "post_contact_observation_short"
    assert result_c["safety"]["numerical_failure"] is True
    assert result_c["safety"]["numerical_failure_sources"] == ["U_history"]


def test_finite_metric_overflow_is_failure() -> None:
    """有限 tau 计算出的 effort 溢出为非有限时同样算数值失败。"""
    assembly = _assembly(500, contact_events=[_contact(100)])
    sim = assembly.sim_component
    overflow_frame = np.zeros(NU, dtype=np.float64)
    overflow_frame[0] = 1e200
    sim.tau_history[0] = overflow_frame
    before = _copy_history(sim.tau_history)

    result = _evaluate(assembly)

    _assert_numerical_failure(result, ["metrics"])
    assert result["metrics"]["control_effort_integral_n2m2s"] is None
    assert result["failure_reason"] == "numerical_failure"
    _assert_history_unchanged(sim.tau_history, before)


def test_missing_optional_values_are_not_nan() -> None:
    """缺失/不可用字段输出 None，绝不伪造 0 或写成 NaN。"""
    # a) 事件缺 distance_m：输出 None（而不是 NaN 或 0）。
    event = _contact(100)
    del event["distance_m"]
    result_a = _evaluate(_assembly(500, contact_events=[event]))
    assert result_a["contact"]["contact_distance_m"] is None
    assert result_a["contact"]["contact_success"] is True
    _assert_strict_json(result_a)

    # b) 空 history：evaluated_steps=0，无法计算的指标为 None，
    #    max_qdot 在空输入下为 0.0（既有语义），严格 JSON 仍可落盘。
    result_b = _evaluate(
        _assembly(0, contact_events=[]),
        run_metrics=_run_metrics(0, stop_reason="max_steps"),
    )
    assert result_b["evaluated_steps"] == 0
    assert result_b["contact"]["contact_step"] == -1
    assert result_b["contact"]["contact_completed_step"] is None
    assert result_b["contact"]["contact_completed_time_s"] is None
    assert result_b["post_contact_steps"] == 0
    assert result_b["metrics"]["min_joint_margin_rad"] is None
    assert result_b["metrics"]["max_qdot_rad_s"] == 0.0
    assert result_b["metrics"]["max_tcp_speed_m_s"] is None
    assert result_b["metrics"]["control_effort_integral_n2m2s"] is None
    assert result_b["status"] == "failed"
    assert result_b["safe_complete_success"] is False
    _assert_strict_json(result_b)

    # c) 500 帧但 tau 只有 499 帧：effort 不伪造积分结果。
    assembly_c = _assembly(500, contact_events=[_contact(100)])
    assembly_c.sim_component.tau_history = assembly_c.sim_component.tau_history[:499]
    result_c = _evaluate(assembly_c)
    assert result_c["metrics"]["control_effort_integral_n2m2s"] is None
    _assert_strict_json(result_c)


@pytest.mark.parametrize(
    "case",
    ("dt_nan", "dt_zero", "qdot_max_nan", "q_lower_shape"),
)
def test_invalid_dt_or_limits_raises_value_error(case: str) -> None:
    """非法 dt/limits 是调用方错误，必须抛 ValueError 而非伪装科学失败。"""
    assembly = _assembly(500, contact_events=[_contact(100)])
    limits = _limits()
    if case == "dt_nan":
        prep = _prep(dt=float("nan"))
    elif case == "dt_zero":
        prep = _prep(dt=0.0)
    elif case == "qdot_max_nan":
        limits.qdot_max = np.full(NQ, float("nan"))
        prep = _prep(limits=limits)
    else:
        limits.q_lower = np.zeros(3, dtype=np.float64)
        prep = _prep(limits=limits)
    with pytest.raises(ValueError):
        _evaluate(assembly, prep=prep)


def test_success_output_v2_and_strict_json() -> None:
    """成功回合输出 v2 schema/index_convention，且严格 JSON 可落盘。"""
    protocol = EvaluationProtocol()
    result = _evaluate(
        _assembly(500, contact_events=[_contact(100)]),
        protocol=protocol,
        recovery=_recovery(),
    )

    _assert_strict_json(result)
    assert result["schema"] == SCHEMA
    assert result["protocol_version"] == "v1"
    assert result["protocol_hash"] == protocol.hash
    assert result["index_convention"] == INDEX_CONVENTION
    assert result["evidence_issues"] == []
    assert result["status"] == "ok"
    assert result["safe_complete_success"] is True
    assert result["failure_reason"] is None
    assert result["post_contact_steps"] == 399
    assert result["contact"]["contact_completed_step"] == 101
    assert result["contact"]["contact_completed_time_s"] == pytest.approx(0.505)
    # 真实零指标仍为 0.0，且不是数值失败。
    assert result["metrics"]["max_qdot_rad_s"] == 0.0
    assert result["metrics"]["max_tcp_speed_m_s"] == 0.0
    assert result["metrics"]["control_effort_integral_n2m2s"] == 0.0
    assert result["metrics"]["wall_time_s"] == pytest.approx(0.5)
    assert result["safety"]["numerical_failure"] is False
    assert result["safety"]["numerical_failure_sources"] == []
    assert result["settle"]["ok"] is True
    assert result["settle"]["qdot_ok"] is True
    assert result["settle"]["tcp_ok"] is True


def test_unreachable_v2_shape() -> None:
    """球不可达字典补齐 v2 字段，且仍显式失败。"""
    result = evaluate_unreachable(EvaluationProtocol())

    _assert_strict_json(result)
    assert result["schema"] == SCHEMA
    assert result["protocol_version"] == "v1"
    assert result["index_convention"] == INDEX_CONVENTION
    assert result["evidence_issues"] == []
    assert result["status"] == "failed"
    assert result["safe_complete_success"] is False
    assert result["failure_reason"] == "ball_unreachable"
    assert result["contact_success"] is False
    contact = result["contact"]
    assert contact["contact_step"] == -1
    assert contact["contact_time_s"] == 0.0
    assert contact["contact_distance_m"] is None
    assert contact["contact_completed_step"] is None
    assert contact["contact_completed_time_s"] is None
    assert contact["contact_success"] is False
    assert contact["reason"] == "ball_unreachable"
    assert result["post_contact_steps"] == 0
    assert result["evaluated_steps"] == 0
    assert result["safety"]["numerical_failure"] is False
    assert result["safety"]["numerical_failure_sources"] == []
    assert result["settle"] == {"ok": False, "qdot_ok": False, "tcp_ok": False}
    assert result["metrics"] == {
        "min_joint_margin_rad": None,
        "max_qdot_rad_s": 0.0,
        "max_tcp_speed_m_s": None,
        "control_effort_integral_n2m2s": None,
        "wall_time_s": None,
    }
    assert result["recovery"]["failed"] is True


# ---------------------------------------------------------------------------
# R1（Codex 集中 review 第 1 轮）：有限溢出、结构、协议对象与 run_metrics
# ---------------------------------------------------------------------------


def test_finite_input_overflow_in_completed_time_is_metrics_failure() -> None:
    """R1-01：有限 dt 使完成时间派生溢出时不得静默丢值后仍判成功。"""
    result = _evaluate(
        _assembly(500, contact_events=[_contact(100)]),
        prep=_prep(dt=1e308),
    )

    _assert_numerical_failure(result, ["metrics"])
    assert result["contact"]["contact_completed_time_s"] is None
    assert result["failure_reason"] == "numerical_failure"
    assert result["safe_complete_success"] is False
    # 其余未受污染的独立指标保留真实有限值。
    assert result["metrics"]["min_joint_margin_rad"] == pytest.approx(2.0)
    assert result["metrics"]["max_qdot_rad_s"] == 0.0
    assert result["metrics"]["max_tcp_speed_m_s"] == 0.0
    assert result["metrics"]["control_effort_integral_n2m2s"] == 0.0
    assert result["settle"]["ok"] is True


def test_finite_threshold_product_overflow_is_metrics_failure() -> None:
    """R1-01：阈值乘积溢出不得被 ``np.minimum`` 掩盖成可信阈值。"""
    limits = _limits()
    limits.qdot_max = np.full(NQ, 1e308, dtype=np.float64)
    protocol = EvaluationProtocol(qdot_ratio_limit=1e308)

    result = _evaluate(
        _assembly(500, contact_events=[_contact(100)]),
        prep=_prep(limits=limits),
        protocol=protocol,
    )

    _assert_numerical_failure(result, ["metrics"])
    assert result["settle"]["qdot_ok"] is False
    assert result["settle"]["ok"] is False
    # 协议原始阈值本身仍是有限输入，输出保持不变。
    assert result["settle"]["qdot_limit_rad_s"] == pytest.approx(0.5)
    assert result["settle"]["qdot_ratio_limit"] == pytest.approx(1e308)
    # 与阈值乘积无关的速度/限位/TCP 指标仍保留。
    assert result["metrics"]["min_joint_margin_rad"] == pytest.approx(2.0)
    assert result["metrics"]["max_qdot_rad_s"] == 0.0
    assert result["metrics"]["max_tcp_speed_m_s"] == 0.0
    assert result["settle"]["tcp_ok"] is True


def test_finite_margin_intermediate_overflow_is_metrics_failure() -> None:
    """R1-01：有限 q 与有限限位相减溢出被 ``np.min`` 掩盖时也数值失败。"""
    limits = SimpleNamespace(
        q_lower=np.full(NQ, -1.7e308, dtype=np.float64),
        q_upper=np.full(NQ, 1.7e308, dtype=np.float64),
        qdot_max=np.full(NQ, 10.0, dtype=np.float64),
    )
    assembly = _assembly(500, contact_events=[_contact(100)])
    frame = assembly.sim_component.X_history[2]
    assembly.sim_component.X_history[2] = frame.copy()
    # 该关节 q - q_lower 与 q_upper - q 都溢出 inf，但其它关节仍有限，
    # 旧实现会用 np.min 得到有限裕量并判成功。
    assembly.sim_component.X_history[2][0] = 1.7e308

    result = _evaluate(assembly, prep=_prep(limits=limits))

    _assert_numerical_failure(result, ["metrics"])
    assert result["metrics"]["min_joint_margin_rad"] is None
    assert result["metrics"]["max_qdot_rad_s"] == 0.0


@pytest.mark.parametrize(
    ("source", "bad_frame"),
    (
        # 长度 8 = NQ+1：旧实现会把速度分量的 (N,1) 广播成 (N,NQ) 后判成功，
        # 正是 review R1-02 的原始复现；修后必须显式拒绝。
        ("X_history", np.zeros(NQ + 1, dtype=np.float64)),
        ("X_history", np.zeros(2 * NQ + 1, dtype=np.float64)),
        ("X_history", np.zeros(2 * NQ - 1, dtype=np.float64)),
        ("U_history", np.zeros(NU - 1, dtype=np.float64)),
        ("tau_history", np.zeros(NU - 1, dtype=np.float64)),
        ("ball_pos_history", np.zeros(2, dtype=np.float64)),
        ("ball_vel_history", np.zeros(2, dtype=np.float64)),
        ("tcp_speed_history", np.array([0.1, 0.2])),
    ),
)
def test_damaged_history_shape_is_rejected(
    source: str,
    bad_frame: object,
) -> None:
    """R1-02：明确损坏的历史形状必须 ValueError，不能被 NumPy 广播成成功。"""
    assembly = _assembly(500, contact_events=[_contact(100)])
    getattr(assembly.sim_component, source)[3] = bad_frame

    with pytest.raises(ValueError) as excinfo:
        _evaluate(assembly)
    # 错误消息必须指明损坏的数组，不能只留下 NumPy 广播的隐式报错。
    assert source in str(excinfo.value)


def _duck_protocol() -> SimpleNamespace:
    """构造字段齐全但非唯一协议类型的替身；公开入口必须拒绝。"""
    return SimpleNamespace(
        protocol_version="v2",
        total_steps=500,
        min_post_contact_steps=100,
        contact_deadline_step=999,
        settle_window_steps=20,
        qdot_limit_rad_s=0.5,
        qdot_ratio_limit=0.1,
        tcp_limit_m_s=0.1,
        k_hit_remaining=99,
        timeout_s=900.0,
        contact_min_face_speed_m_s=0.3,
        recovery_hold=True,
        legacy_post_hit_hold_steps=20,
        hash="fake",
    )


def test_duck_typed_protocol_is_rejected_at_every_entry() -> None:
    """R1-03：公开协议消费/恢复执行入口拒绝鸭子类型替身。"""
    duck = _duck_protocol()
    assembly = _assembly(500, contact_events=[_contact(100)])

    with pytest.raises(TypeError):
        contact_success([_contact(100)], duck)
    with pytest.raises(TypeError):
        evaluate_episode(
            prep=_prep(),
            assembly=assembly,
            run_metrics=_run_metrics(),
            protocol=duck,
            recovery=_recovery(),
        )
    with pytest.raises(TypeError):
        evaluate_unreachable(duck)
    with pytest.raises(TypeError):
        run_recovery_hold(
            prep=_prep(),
            assembly=assembly,
            protocol=duck,
            run_metrics=_run_metrics(),
        )


def test_protocol_guard_keeps_valid_recovery_path() -> None:
    """R1-03：入口 guard 不改变合法协议下的恢复门禁结果。"""
    outcome = run_recovery_hold(
        prep=_prep(),
        assembly=_assembly(500),
        protocol=EvaluationProtocol(),
        run_metrics=_run_metrics(500),
        start_step=500,
    )

    assert outcome.failed is False
    assert outcome.steps == 0


def test_numpy_scalars_in_run_metrics_are_normalized_to_json_native() -> None:
    """R1-04：合法 NumPy 标量归一为 JSON 原生类型且严格 JSON 可落盘。"""
    metrics = {
        "total_steps": np.int64(500),
        "safe_steps": np.int64(500),
        "mpc_done": np.bool_(True),
        "stop_reason": np.str_("mpc_done"),
        "unsafe": np.bool_(False),
    }

    result = _evaluate(
        _assembly(500, contact_events=[_contact(100)]),
        run_metrics=metrics,
    )

    _assert_strict_json(result)
    run_metrics = result["run_metrics"]
    assert type(run_metrics["total_steps"]) is int
    assert type(run_metrics["safe_steps"]) is int
    assert type(run_metrics["mpc_done"]) is bool
    assert type(run_metrics["stop_reason"]) is str
    assert type(run_metrics["unsafe"]) is bool
    assert run_metrics == {
        "total_steps": 500,
        "safe_steps": 500,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    assert result["status"] == "ok"
    assert result["safe_complete_success"] is True


@pytest.mark.parametrize(
    ("field", "bad_value", "expected_error"),
    (
        ("total_steps", float("nan"), TypeError),
        ("total_steps", 500.0, TypeError),
        ("total_steps", True, TypeError),
        ("total_steps", -1, ValueError),
        ("safe_steps", float("nan"), TypeError),
        ("safe_steps", "500", TypeError),
        ("mpc_done", 1, TypeError),
        ("mpc_done", "True", TypeError),
        ("mpc_done", 1.0, TypeError),
        ("stop_reason", 123, TypeError),
        ("unsafe", "yes", TypeError),
        ("error", 1.0, TypeError),
    ),
)
def test_invalid_run_metrics_is_rejected(
    field: str,
    bad_value: object,
    expected_error: type[Exception],
) -> None:
    """R1-04：非法 run_metrics 字段明确报错，不把 NaN 变 0 或伪造成功。"""
    metrics = _run_metrics()
    metrics[field] = bad_value

    with pytest.raises(expected_error):
        _evaluate(
            _assembly(500, contact_events=[_contact(100)]),
            run_metrics=metrics,
        )


def test_run_metrics_must_be_mapping() -> None:
    """R1-04：run_metrics 结构损坏（非映射）必须 TypeError。"""
    with pytest.raises(TypeError):
        _evaluate(
            _assembly(500, contact_events=[_contact(100)]),
            run_metrics=[],  # type: ignore[arg-type]
        )


def test_q_only_nonfinite_keeps_finite_max_qdot() -> None:
    """R1-05：位置分量 NaN 只污染限位裕量，速度指标仍有限。"""
    assembly = _assembly(500, contact_events=[_contact(100)])
    frame = assembly.sim_component.X_history[2]
    assembly.sim_component.X_history[2] = frame.copy()
    assembly.sim_component.X_history[2][1] = float("nan")

    result = _evaluate(assembly)

    _assert_numerical_failure(result, ["X_history", "metrics"])
    assert result["metrics"]["min_joint_margin_rad"] is None
    assert result["metrics"]["max_qdot_rad_s"] == 0.0
    assert result["settle"]["qdot_ok"] is True


def test_qdot_only_nonfinite_keeps_finite_margin() -> None:
    """R1-05：速度分量 NaN 只污染 qdot 指标，限位裕量仍有限。"""
    assembly = _assembly(500, contact_events=[_contact(100)])
    frame = assembly.sim_component.X_history[2]
    assembly.sim_component.X_history[2] = frame.copy()
    assembly.sim_component.X_history[2][NQ + 2] = float("nan")

    result = _evaluate(assembly)

    _assert_numerical_failure(result, ["X_history", "metrics"])
    assert result["metrics"]["max_qdot_rad_s"] is None
    assert result["metrics"]["min_joint_margin_rad"] == pytest.approx(2.0)
    assert result["settle"]["qdot_ok"] is False


# ---------------------------------------------------------------------------
# R2-01：真实 EpisodeRunner no_ball 早退的缺失字段兼容回归
# ---------------------------------------------------------------------------


class _NoBallMpc:
    """记录调用次数的 MPC 替身；no_ball 早退发生在 start 之前，均应为 0。"""

    def __init__(self) -> None:
        self.done = False
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0

    def start(self, *args: Any, **kwargs: Any) -> None:
        self.start_calls += 1
        raise AssertionError("初始 no_ball 早退后不得调用 mpc.start")

    def step(self, *args: Any, **kwargs: Any) -> None:
        self.step_calls += 1
        raise AssertionError("初始 no_ball 早退后不得调用 mpc.step")

    def stop(self) -> None:
        self.stop_calls += 1


class _NoBallPerception:
    """初始球状态不可用的感知替身（触发真实 Runner 的合法 no_ball 早退）。"""

    def reset(self) -> None:
        """生命周期重置；本场景无状态可重置。"""

    def get_ball_state(self, step: int = 0) -> None:
        """初始观测返回 None，模拟“球状态不可用”。"""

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


class _NoBallExecutor:
    """记录 execute 次数的执行替身；no_ball 早退后不得执行。"""

    def __init__(self) -> None:
        self.execute_calls = 0

    def get_arm_state(self) -> np.ndarray:
        """返回满足 NQ 维检查的臂状态。"""
        return np.zeros(2 * NQ, dtype=np.float64)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.execute_calls += 1
        raise AssertionError("初始 no_ball 早退后不得调用 execute")


class _NoBallSafety:
    """记录 filter 次数的安全替身；no_ball 早退后不得滤波。"""

    def __init__(self) -> None:
        self.filter_calls = 0

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        self.filter_calls += 1
        raise AssertionError("初始 no_ball 早退后不得调用 filter")


def _real_runner_no_ball() -> tuple[
    dict[str, Any], _NoBallMpc, _NoBallExecutor, _NoBallSafety
]:
    """用真实 EpisodeRunner（仅 fake 组件）产生合法 no_ball 早退指标。"""
    mpc = _NoBallMpc()
    executor = _NoBallExecutor()
    safety = _NoBallSafety()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_NoBallPerception(),
        safety=safety,
        executor=executor,
    )
    run_metrics = runner.run(max_steps=EvaluationProtocol().total_steps)
    return run_metrics, mpc, executor, safety


def test_real_runner_no_ball_early_exit_evaluation_keeps_structured_failed() -> None:
    """R2-01：真实 Runner 初始 no_ball 缺少 mpc_done 时评价仍须结构化失败。

    真实 ``EpisodeRunner.run`` 的初始 ``no_ball`` 早退字典没有 ``mpc_done``；
    恢复/评价必须沿用旧 c623f7d 的 None 语义，而不能退化为 worker 通用 error。
    整条链路只 fake 感知/执行/安全/MPC 组件，``run_recovery_hold`` 与
    ``evaluate_episode`` 均为真实实现，且不得手工给 run_metrics 补字段。
    """
    run_metrics, mpc, executor, safety = _real_runner_no_ball()

    # 真实早退字典逐键固定（Runner 契约），确实没有 mpc_done。
    assert run_metrics == {
        "total_steps": 0,
        "safe_steps": 0,
        "error": "no_ball",
        "stop_reason": "no_ball",
        "unsafe": False,
    }
    assert "mpc_done" not in run_metrics
    # 早退发生在尝试 mpc.start 之前：零 start/step/stop、零 execute/filter。
    assert (mpc.start_calls, mpc.step_calls, mpc.stop_calls) == (0, 0, 0)
    assert executor.execute_calls == 0
    assert safety.filter_calls == 0

    recovery = run_recovery_hold(
        prep=_prep(),
        assembly=_assembly(0),
        protocol=EvaluationProtocol(),
        run_metrics=run_metrics,
    )
    assert recovery.failed is True
    assert recovery.failure_reason == "main_stop_no_ball"
    assert (recovery.start_step, recovery.end_step, recovery.steps) == (0, 0, 0)
    assert recovery.safety_stop_reason is None
    assert recovery.numerical_failure is False

    evaluation = evaluate_episode(
        prep=_prep(),
        assembly=_assembly(0),
        run_metrics=run_metrics,
        protocol=EvaluationProtocol(),
        recovery=recovery,
    )

    _assert_strict_json(evaluation)
    assert evaluation["status"] == "failed"
    assert evaluation["safe_complete_success"] is False
    # 旧 failure_reason 优先级不变：无合格接触仍是首要原因，no_ball 保留在恢复字段。
    assert evaluation["failure_reason"] == "no_qualified_contact:no_physical_contact"
    assert evaluation["contact_success"] is False
    assert evaluation["contact"]["reason"] == "no_physical_contact"
    assert evaluation["evaluated_steps"] == 0
    assert evaluation["post_contact_steps"] == 0
    assert evaluation["safety"]["stop_reason"] == "no_ball"
    assert evaluation["safety"]["recovery_failed"] is True
    assert evaluation["safety"]["recovery_failure_reason"] == "main_stop_no_ball"
    # 数值分类不凭空新增：no_ball 不是数值失败。
    assert evaluation["safety"]["numerical_failure"] is False
    assert evaluation["safety"]["numerical_failure_sources"] == []
    # 缺失字段保留旧 None 语义：不伪造 False、不删除键、不回填原始 run_metrics。
    assert evaluation["run_metrics"] == {
        "total_steps": 0,
        "safe_steps": 0,
        "mpc_done": None,
        "stop_reason": "no_ball",
        "unsafe": False,
    }
    assert evaluation["run_metrics"]["mpc_done"] is None
    assert "mpc_done" not in run_metrics

    # 整条真实链路未启动/停止/执行（尚未 start 本来就不 stop）。
    assert (mpc.start_calls, mpc.step_calls, mpc.stop_calls) == (0, 0, 0)
    assert executor.execute_calls == 0
    assert safety.filter_calls == 0


def test_absent_mpc_done_keeps_legacy_none_semantics_only_for_absence() -> None:
    """R2-01：仅“缺失或显式 None”恢复旧 None 语义，非法提供值仍明确拒绝。"""
    assembly = _assembly(500, contact_events=[_contact(100)])

    missing = _run_metrics(500)
    missing.pop("mpc_done")
    missing_result = _evaluate(assembly, run_metrics=missing)
    _assert_strict_json(missing_result)
    assert missing_result["run_metrics"]["mpc_done"] is None
    assert missing_result["safe_complete_success"] is True

    explicit_none = _run_metrics(500)
    explicit_none["mpc_done"] = None
    none_result = _evaluate(assembly, run_metrics=explicit_none)
    assert none_result["run_metrics"]["mpc_done"] is None

    for bad_value in (1, "True", 1.0, [True]):
        bad_metrics = _run_metrics(500)
        bad_metrics["mpc_done"] = bad_value
        with pytest.raises(TypeError):
            _evaluate(assembly, run_metrics=bad_metrics)
