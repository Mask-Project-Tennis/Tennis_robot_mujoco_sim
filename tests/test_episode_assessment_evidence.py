"""E1/S2b 只读证据采集测试：``assessment.evidence.capture_evaluation_evidence``。

本测试完全自包含：自造 prep/assembly/fake 组件，不导入父实现、不读取
``.workflow/`` 或父 checkout、不构建机器人模型。覆盖：

* history/限位按同一对象借用（list 同一 list、ndarray 同一 ndarray），
  采集前后内容与 ``writeable`` flags 不变；
* NaN/Inf 在 history/限位/接触事件中原样保留（借用对象用位级 ``tobytes``）；
* 接触事件不筛选/不合并/不重排，Mapping 与对象两种输入归一一致；
* ``step`` 与其他浮点字段一样保留原始值（坏字符串/None/非整数/映射原样），
  缺键取父缺省 -1；提前 ``int()`` 会抢在父消费顺序之前改变异常分类（RV1-SP03）；
* 采集不调用 ``execute``/``filter``/``get_arm_state``/模型 API；
* ``run_metrics`` 六键存在键投影为独立小快照，缺失键不发明默认值；
* 缺失 optional history 保持 ``None``，并由评分层抛父同款 ``ValueError``；
* 兼容入口严格一次 capture → 一次 evaluate_evidence（monkeypatch 计数）；
* 借用非深快照：capture 后外部改原数组，证据会观察到变化（调用者违约示例）。
"""

from __future__ import annotations

import json
import math
import struct
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.sim.episode.assessment import evidence as evidence_module
from src.sim.episode.assessment import scoring
from src.sim.episode.assessment.evidence import (
    capture_evaluation_evidence,
    evaluate_episode,
)
from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol

_NQ = 4
_NU = 2
_DT = 0.005

# 可选 history：缺失时证据保持 None，评分层抛父同款 ValueError。
_OPTIONAL_HISTORY_FIELDS = (
    "tcp_speed_history",
    "tau_history",
    "ball_pos_history",
    "ball_vel_history",
)


def _bits(value: float) -> bytes:
    """返回 float64 的位级表示（非有限值按位比较用）。"""
    return struct.pack("<d", float(value))


def _recovery(**overrides: Any) -> RecoveryOutcome:
    """构造默认成功、零步的恢复结果，可按需覆盖字段。"""
    fields: dict[str, Any] = {
        "start_step": 3,
        "end_step": 3,
        "steps": 0,
        "failed": False,
        "failure_reason": None,
        "safety_stop_reason": None,
        "numerical_failure": False,
    }
    fields.update(overrides)
    return RecoveryOutcome(**fields)


def _run_metrics() -> dict[str, Any]:
    """构造一份合法的主控制段指标。"""
    return {
        "total_steps": 3,
        "safe_steps": 3,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }


def _limits() -> SimpleNamespace:
    """构造形状为 (nq,) 的关节限位替身。"""
    return SimpleNamespace(
        q_lower=np.full(_NQ, -1.0),
        q_upper=np.full(_NQ, 1.0),
        qdot_max=np.full(_NQ, 2.0),
    )


class _FakeExecution:
    """execution 替身：仅暴露 NQ/NU，任何其他属性访问都视为采集越界。"""

    NQ = _NQ
    NU = _NU

    def __init__(self) -> None:
        self.touched: list[str] = []

    def __getattr__(self, name: str) -> Any:
        # 只有缺失属性才会进入 __getattr__：get_arm_state/model/data 均为越界。
        self.touched.append(name)
        raise AssertionError(f"capture 不得访问 execution.{name}")


class _FakeSimComponent:
    """SimComponent 替身：history/contact_events 宿主；execute 一旦调用即失败。"""

    def __init__(self) -> None:
        self.X_history: Any = None
        self.U_history: Any = None
        self.ball_pos_history: Any = None
        self.ball_vel_history: Any = None
        self.tcp_speed_history: Any = None
        self.tau_history: Any = None
        self.contact_events: list[Any] = []
        self.execute_calls = 0

    def execute(self, control: Any) -> None:
        """采集期间不得推进物理步。"""
        self.execute_calls += 1
        raise AssertionError("capture 不得调用 sim_component.execute")


class _FakeSafety:
    """安全滤波替身：filter 一旦调用即失败；只提供 last_stop_reason 标量。"""

    def __init__(self, last_stop_reason: str | None = None) -> None:
        self.last_stop_reason = last_stop_reason
        self.filter_calls = 0

    def filter(self, control: Any, arm_state: Any) -> tuple[Any, bool]:
        """采集期间不得调用安全滤波。"""
        self.filter_calls += 1
        raise AssertionError("capture 不得调用 safety.filter")


def _fill_histories(sim: _FakeSimComponent, *, frames: int = 3) -> None:
    """填充六类 history：x/ball_pos 为堆叠 ndarray，其余混用 list 形态。"""
    sim.X_history = (
        np.arange((frames + 1) * 2 * _NQ, dtype=np.float64).reshape(frames + 1, 2 * _NQ)
        * 0.01
    )
    sim.U_history = [np.full(_NU, 0.1 * index) for index in range(frames)]
    sim.ball_pos_history = (
        np.arange((frames + 1) * 3, dtype=np.float64).reshape(frames + 1, 3) * 0.01
    )
    sim.ball_vel_history = [np.full(3, 0.02 * index) for index in range(frames)]
    sim.tcp_speed_history = np.linspace(0.1, 0.2, frames)
    sim.tau_history = [np.full(_NU, 0.01 * index) for index in range(frames)]


def _prep(
    *,
    execution: Any | None = None,
    limits: Any | None = None,
    dt: Any = _DT,
) -> SimpleNamespace:
    """构造准备阶段替身（capture 只读 execution/limits/dt）。"""
    return SimpleNamespace(
        execution=_FakeExecution() if execution is None else execution,
        limits=_limits() if limits is None else limits,
        dt=dt,
    )


def _assembly(
    sim_component: _FakeSimComponent,
    *,
    safety: Any | None = None,
) -> SimpleNamespace:
    """构造组装阶段替身（capture 只读 sim_component/safety）。"""
    return SimpleNamespace(
        sim_component=sim_component,
        safety=_FakeSafety() if safety is None else safety,
    )


def _capture(
    sim: _FakeSimComponent,
    *,
    prep: Any | None = None,
    assembly: Any | None = None,
    run_metrics: Any | None = None,
    recovery: RecoveryOutcome | None = None,
    wall_time_s: float | None = None,
) -> EvaluationEvidence:
    """用默认 fake 组合调用 capture，减少各测试的重复样板。"""
    return capture_evaluation_evidence(
        prep=_prep() if prep is None else prep,
        assembly=_assembly(sim) if assembly is None else assembly,
        run_metrics=_run_metrics() if run_metrics is None else run_metrics,
        recovery=_recovery() if recovery is None else recovery,
        wall_time_s=wall_time_s,
    )


def test_borrows_histories_and_limits() -> None:
    """六类 history 与三个限位逐一 same object；内容与 flags 不被改动。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    sim.history_includes_initial_state = True
    limits = _limits()
    prep = _prep(limits=limits, dt=np.float64(_DT))
    assembly = _assembly(sim)

    # 采集前的位级快照与 writeable flags，用于证明采集未改写原对象。
    array_names = ("x_history", "ball_pos_history", "tcp_speed_history")
    array_snapshots = {
        name: getattr(sim, name.replace("x_history", "X_history")).tobytes()
        for name in array_names
    }
    limit_snapshots = {
        name: getattr(limits, name).tobytes()
        for name in ("q_lower", "q_upper", "qdot_max")
    }
    list_snapshots = {
        "U_history": [frame.copy() for frame in sim.U_history],
        "ball_vel_history": [frame.copy() for frame in sim.ball_vel_history],
        "tau_history": [frame.copy() for frame in sim.tau_history],
    }

    evidence = _capture(sim, prep=prep, assembly=assembly)

    assert evidence.nq == _NQ
    assert evidence.nu == _NU
    # dt 保留原值（不 float 归一），使评分层异常消息 repr 与父一致。
    assert evidence.dt is prep.dt
    assert evidence.history_includes_initial_state is True
    assert evidence.x_history is sim.X_history
    assert evidence.u_history is sim.U_history
    assert evidence.ball_pos_history is sim.ball_pos_history
    assert evidence.ball_vel_history is sim.ball_vel_history
    assert evidence.tcp_speed_history is sim.tcp_speed_history
    assert evidence.tau_history is sim.tau_history
    assert evidence.q_lower is limits.q_lower
    assert evidence.q_upper is limits.q_upper
    assert evidence.qdot_max is limits.qdot_max

    # 原对象内容逐位不变、仍可写（未 setflags、未替换为 tuple）。
    for name, snapshot in array_snapshots.items():
        original = getattr(sim, name.replace("x_history", "X_history"))
        assert isinstance(original, np.ndarray)
        assert original.flags.writeable
        assert original.tobytes() == snapshot
    for name, snapshot in limit_snapshots.items():
        original = getattr(limits, name)
        assert original.flags.writeable
        assert original.tobytes() == snapshot
    for name, snapshot in list_snapshots.items():
        original = getattr(sim, name)
        assert isinstance(original, list)
        assert len(original) == len(snapshot)
        assert all(np.array_equal(frame, expected) for frame, expected in zip(original, snapshot))


def test_preserves_nonfinite_bits() -> None:
    """NaN/Inf 在借用 history/限位与接触事件中原样保留（按位比较）。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    payload_nan = np.frombuffer(
        struct.pack("<Q", 0x7FF8000000000003), dtype=np.float64
    )[0]
    sim.X_history[0, 0] = payload_nan
    sim.X_history[0, 1] = np.inf
    sim.X_history[1, 2] = -np.inf
    sim.tcp_speed_history[0] = np.nan
    before_x = sim.X_history.tobytes()

    limits = _limits()
    limits.q_lower[0] = np.nan
    limits.q_upper[1] = np.inf
    limits.qdot_max[2] = -np.inf
    before_lower = limits.q_lower.tobytes()
    sim.contact_events = [
        {
            "step": 1,
            "time_s": np.nan,
            "surface_kind": "face",
            "distance_m": np.inf,
            "face_speed_m_s": np.nan,
            "physical_contact": True,
            "hit_type": "active",
        }
    ]

    evidence = _capture(sim, prep=_prep(limits=limits))

    # 借用对象同一 → 位模式必须逐位不变（NaN payload 不被归一化）。
    assert evidence.x_history is sim.X_history
    assert evidence.x_history.tobytes() == before_x
    assert _bits(evidence.x_history[0, 0]) == struct.pack("<Q", 0x7FF8000000000003)
    assert math.isinf(evidence.x_history[0, 1])
    assert math.isinf(evidence.x_history[1, 2])
    assert math.isnan(evidence.tcp_speed_history[0])
    assert evidence.q_lower.tobytes() == before_lower
    assert math.isnan(evidence.q_lower[0])
    assert math.isinf(evidence.q_upper[1])
    assert math.isinf(evidence.qdot_max[2])
    assert limits.q_lower.flags.writeable

    # 接触事件是独立标量快照，但非有限值不 sanitize。
    (contact,) = evidence.contact_events
    assert math.isnan(contact.time_s)
    assert _bits(contact.distance_m) == _bits(np.inf)
    assert math.isnan(contact.face_speed_m_s)


def test_records_every_contact() -> None:
    """同一步多事件/正距离 margin/非 face/缺 distance/NaN 均按原顺序保留。"""
    shared = {
        "step": 3,
        "time_s": 0.015,
        "ball_geom_name": "ball",
        "other_geom_name": "r_racket",
        "surface_kind": "face",
        "distance_m": 0.0,
        "face_speed_m_s": 1.5,
        "physical_contact": True,
        "hit_type": "active",
    }
    sim = _FakeSimComponent()
    _fill_histories(sim)
    sim.contact_events = [
        dict(shared),
        # 同一步第二个事件：非 face、负距离（物理接触边框）。
        {
            "step": 3,
            "time_s": 0.0155,
            "other_geom_name": "r_racket_frame",
            "surface_kind": "frame",
            "distance_m": -0.001,
            "face_speed_m_s": 1.5,
            "physical_contact": True,
            "hit_type": "active",
        },
        # 正距离 margin 的接近事件（非物理接触）。
        SimpleNamespace(
            step=4,
            time_s=0.02,
            ball_geom_name="ball",
            other_geom_name="net",
            surface_kind="net",
            distance_m=0.02,
            face_speed_m_s=0.1,
            physical_contact=False,
            hit_type="miss",
        ),
        # 缺 distance_m 键 → None；显式 None 同样保持 None。
        {"step": 5, "surface_kind": "frame", "physical_contact": False},
        {"step": 6, "distance_m": None},
        # NaN 距离与 NaN 拍速原样保留。
        {
            "step": 7,
            "surface_kind": "face",
            "distance_m": np.nan,
            "face_speed_m_s": np.nan,
            "physical_contact": True,
            "hit_type": "active",
        },
        # 与第一个事件内容等价的“对象形态”输入，用于验证映射/对象归一一致。
        SimpleNamespace(**shared),
    ]

    evidence = _capture(sim)

    assert isinstance(evidence.contact_events, tuple)
    assert len(evidence.contact_events) == 7
    assert all(isinstance(item, ContactEvidence) for item in evidence.contact_events)
    events = evidence.contact_events
    # 原顺序、同一步多事件全部保留。
    assert [event.step for event in events] == [3, 3, 4, 5, 6, 7, 3]
    assert [event.other_geom_name for event in events[:2]] == [
        "r_racket",
        "r_racket_frame",
    ]
    # 正距离 margin 与非 face 类别不被过滤。
    assert events[2].distance_m == pytest.approx(0.02)
    assert events[2].surface_kind == "net"
    assert events[1].surface_kind == "frame"
    # 缺键/显式 None 的 distance 都是 None，不伪装成 NaN/0。
    assert events[3].distance_m is None
    assert events[4].distance_m is None
    # NaN 原样保留。
    assert math.isnan(events[5].distance_m)
    assert math.isnan(events[5].face_speed_m_s)
    # Mapping 与对象两种输入归一一致。
    assert events[0] == events[6]


def test_capture_does_not_step_or_filter() -> None:
    """采集只读字段：不调用 execute/filter/get_arm_state 或任何模型方法。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    execution = _FakeExecution()
    safety = _FakeSafety(last_stop_reason="mpc_done")

    evidence = _capture(
        sim,
        prep=_prep(execution=execution),
        assembly=_assembly(sim, safety=safety),
    )

    assert evidence.last_stop_reason == "mpc_done"
    assert execution.touched == []
    assert sim.execute_calls == 0
    assert safety.filter_calls == 0


def test_freezes_small_stop_metadata() -> None:
    """run_metrics 六键存在键快照独立；其他键丢弃；缺失 mpc_done 保持缺失。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    run_metrics: dict[str, Any] = {
        **_run_metrics(),
        "error": "numerical_failure",
        "unused": "丢弃",
    }

    evidence = _capture(sim, run_metrics=run_metrics)

    assert evidence.run_metrics is not run_metrics
    assert set(evidence.run_metrics) == {
        "total_steps",
        "safe_steps",
        "mpc_done",
        "stop_reason",
        "unsafe",
        "error",
    }
    # 修改原 dict 不影响已采集快照。
    run_metrics["total_steps"] = 999
    run_metrics["safe_steps"] = 0
    run_metrics.pop("unsafe")
    assert evidence.run_metrics["total_steps"] == 3
    assert evidence.run_metrics["safe_steps"] == 3
    assert evidence.run_metrics["mpc_done"] is True
    assert evidence.run_metrics["error"] == "numerical_failure"

    # 缺失键保持缺失（不发明 False/0），mpc_done 缺失留给评分层归一为 None。
    partial = {
        "total_steps": 2,
        "safe_steps": 2,
        "stop_reason": "max_steps",
        "unsafe": False,
    }
    missing_evidence = _capture(sim, run_metrics=partial)
    assert "mpc_done" not in missing_evidence.run_metrics
    assert "error" not in missing_evidence.run_metrics


def test_history_includes_initial_state_defaults_false() -> None:
    """sim_component 未提供初始帧标志时，证据取父同款缺省 False。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    assert not hasattr(sim, "history_includes_initial_state")

    evidence = _capture(sim)

    assert evidence.history_includes_initial_state is False


@pytest.mark.parametrize("field_name", _OPTIONAL_HISTORY_FIELDS)
@pytest.mark.parametrize("mode", ["attr_none", "missing"])
def test_optional_missing_semantics(field_name: str, mode: str) -> None:
    """可选 history 缺失/None → 证据保持 None；兼容入口抛父同款 ValueError。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    if mode == "attr_none":
        setattr(sim, field_name, None)
    else:
        delattr(sim, field_name)

    evidence = _capture(sim)

    assert getattr(evidence, field_name) is None
    with pytest.raises(ValueError) as excinfo:
        evaluate_episode(
            prep=_prep(),
            assembly=_assembly(sim),
            run_metrics=_run_metrics(),
            protocol=EvaluationProtocol(),
            recovery=_recovery(),
        )
    assert str(excinfo.value) == f"评价输入 {field_name} 缺失，无法给出可信评价"


def test_evaluate_episode_captures_once_scores_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """兼容入口严格一次 capture → 一次 evaluate_evidence，且参数对应。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    sim.contact_events = [
        {
            "step": 1,
            "time_s": 0.005,
            "surface_kind": "face",
            "distance_m": 0.0,
            "face_speed_m_s": 1.0,
            "physical_contact": True,
            "hit_type": "active",
        }
    ]
    sim.history_includes_initial_state = True
    prep = _prep()
    assembly = _assembly(sim)
    run_metrics = _run_metrics()
    recovery = _recovery()
    protocol = EvaluationProtocol()

    calls: dict[str, Any] = {"capture": 0, "score": 0}
    original_capture = evidence_module.capture_evaluation_evidence

    def spy_capture(**kwargs: Any) -> EvaluationEvidence:
        calls["capture"] += 1
        calls["capture_kwargs"] = kwargs
        calls["capture_result"] = original_capture(**kwargs)
        return calls["capture_result"]

    def spy_score(evidence: EvaluationEvidence, protocol_arg: Any) -> dict[str, Any]:
        calls["score"] += 1
        calls["score_args"] = (evidence, protocol_arg)
        return {"sentinel": True}

    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", spy_capture)
    monkeypatch.setattr(scoring, "evaluate_evidence", spy_score)

    result = evaluate_episode(
        prep=prep,
        assembly=assembly,
        run_metrics=run_metrics,
        protocol=protocol,
        recovery=recovery,
        wall_time_s=1.25,
    )

    assert result == {"sentinel": True}
    assert calls["capture"] == 1
    assert calls["score"] == 1
    capture_kwargs = calls["capture_kwargs"]
    assert capture_kwargs["prep"] is prep
    assert capture_kwargs["assembly"] is assembly
    assert capture_kwargs["run_metrics"] is run_metrics
    assert capture_kwargs["recovery"] is recovery
    assert capture_kwargs["wall_time_s"] == 1.25
    scored_evidence, scored_protocol = calls["score_args"]
    assert scored_protocol is protocol
    # 一次采集的证据对象就是交给评分的唯一那份（不缓存、不二次采集）。
    assert scored_evidence is calls["capture_result"]
    assert isinstance(scored_evidence, EvaluationEvidence)


def test_evaluate_episode_returns_json_native_dict() -> None:
    """兼容入口端到端：合法输入返回 JSON 原生评价字典。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    sim.contact_events = [
        {
            "step": 1,
            "time_s": 0.005,
            "ball_geom_name": "ball",
            "other_geom_name": "r_racket",
            "surface_kind": "face",
            "distance_m": 0.0,
            "face_speed_m_s": 1.0,
            "physical_contact": True,
            "hit_type": "active",
        }
    ]
    sim.history_includes_initial_state = True

    result = evaluate_episode(
        prep=_prep(),
        assembly=_assembly(sim),
        run_metrics=_run_metrics(),
        protocol=EvaluationProtocol(),
        recovery=_recovery(),
        wall_time_s=1.5,
    )

    assert isinstance(result, dict)
    assert result
    # 父契约：输出必须能被严格 JSON（allow_nan=False）序列化。
    json.dumps(result, allow_nan=False, ensure_ascii=False)


def test_capture_passes_authoritative_face_geom_name() -> None:
    """B5/S12：采集层透传权威拍面 geom 名（显式参数优先于装配属性）。

    v3 评分只用权威名判断“拍面”，不得用几何名字子串或 ``hit_type`` 猜测；
    采集层必须原样携带该名（缺失保持 ``None``，由评分层 fail-closed）。
    """
    sim = _FakeSimComponent()
    _fill_histories(sim)
    assembly = _assembly(sim)

    # 1) 装配缺属性 → None（旧调用方/非 R1D 装配）。
    default_evidence = _capture(sim, assembly=assembly)
    assert default_evidence.face_geom_name is None

    # 2) 装配提供权威名 → 透传。
    assembly.contact_face_geom_name = "r_racket_face"
    from_assembly = _capture(sim, assembly=assembly)
    assert from_assembly.face_geom_name == "r_racket_face"

    # 3) 显式 face_geom_name 优先于装配属性。
    explicit = capture_evaluation_evidence(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_run_metrics(),
        recovery=_recovery(),
        face_geom_name="explicit_face",
    )
    assert explicit.face_geom_name == "explicit_face"

    # 4) 显式 None → 回退装配属性（不是把 None 写死）。
    fallback = capture_evaluation_evidence(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_run_metrics(),
        recovery=_recovery(),
        face_geom_name=None,
    )
    assert fallback.face_geom_name == "r_racket_face"


def test_evaluate_episode_passes_face_geom_name_to_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B5/S12：兼容入口把权威拍面名透传采集，评分看到同一份带名证据。"""
    sim = _FakeSimComponent()
    _fill_histories(sim)
    assembly = _assembly(sim)
    assembly.contact_face_geom_name = "r_racket_face"
    seen: dict[str, Any] = {}
    original_capture = evidence_module.capture_evaluation_evidence

    def spy_capture(**kwargs: Any) -> EvaluationEvidence:
        seen["capture_kwargs"] = kwargs
        return original_capture(**kwargs)

    def spy_score(evidence: EvaluationEvidence, protocol_arg: Any) -> dict[str, Any]:
        seen["evidence"] = evidence
        seen["protocol"] = protocol_arg
        return {"sentinel": True}

    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", spy_capture)
    monkeypatch.setattr(scoring, "evaluate_evidence", spy_score)

    result = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_run_metrics(),
        protocol=EvaluationProtocol(),
        recovery=_recovery(),
    )

    assert result == {"sentinel": True}
    # 兼容入口自身 face_geom_name 默认 None，采集层据此回退装配属性。
    assert seen["capture_kwargs"]["face_geom_name"] is None
    assert seen["evidence"].face_geom_name == "r_racket_face"


def test_evaluate_episode_defaults_to_v3_contract() -> None:
    """B5/S12：适用安全证据 + 未显式传版本时兼容入口按 v3 评分。

    legacy 19 键 + 4 键 = 23 键，版本值为 ``r1d_protocol_scoring_v3``；
    历史 v2 只能显式传版本（本入口不暴露版本参数，故默认即 v3）。
    """
    sim = _FakeSimComponent()
    _fill_histories(sim)
    assembly = _assembly(sim)
    assembly.contact_face_geom_name = "r_racket_face"
    safety_evidence = {
        "version": 1,
        "applicability": "applicable",
        "sampling_complete": True,
        "executed_physical_steps": 3,
        "observed_forbidden_contact_steps": 0,
        "initial_forbidden_contact": False,
        "first_observed_forbidden_contact": None,
        "events": [],
        "safety_stop_count": 0,
        "emergency_stop_count": 0,
        "incomplete_reasons": [],
        "observation_error": None,
    }

    result = evaluate_episode(
        prep=_prep(),
        assembly=assembly,
        run_metrics=_run_metrics(),
        protocol=EvaluationProtocol(),
        recovery=_recovery(),
        safety_evidence=safety_evidence,
    )

    assert result["evaluation_contract_version"] == "r1d_protocol_scoring_v3"
    assert result["safety_pass"] is True
    assert "safety_evidence" in result
    assert len(result) == 23


def test_invalid_lifecycle_is_visible() -> None:
    """借用非深快照：capture 后外部改原数组/列表，证据会观察到变化。

    这是调用者违约的显式示例（窗口内禁止别名写入）；采集层不提供昂贵的
    隐式防护，仅通过本测试固定该语义。
    """
    sim = _FakeSimComponent()
    _fill_histories(sim)
    evidence = _capture(sim)

    sim.X_history[0, 0] = 42.0
    assert evidence.x_history is sim.X_history
    assert evidence.x_history[0, 0] == pytest.approx(42.0)

    sim.U_history.append(np.zeros(_NU))
    assert evidence.u_history is sim.U_history
    assert len(evidence.u_history) == 4


@pytest.mark.parametrize("bad", [[], (), 1, "run_metrics", np.zeros(2)])
def test_non_mapping_run_metrics_raises_parent_error(bad: Any) -> None:
    """非 Mapping 的 run_metrics 抛父同文案 TypeError，且早于任何阶段读取。"""
    with pytest.raises(TypeError) as excinfo:
        capture_evaluation_evidence(
            prep=None,  # type: ignore[arg-type]
            assembly=None,  # type: ignore[arg-type]
            run_metrics=bad,
            recovery=_recovery(),
        )
    assert str(excinfo.value) == f"run_metrics 必须是 Mapping，收到 {type(bad).__name__}"


# ---------------------------------------------------------------------------
# R1-01：接触事件显式 None 与父语义一致（采集层不得提前 float(None)）
# ---------------------------------------------------------------------------

# 父实现（episode-physics-consistency@7426776）在“无合格物理接触”时返回的
# 固定 contact 载荷；用于把新兼容入口的父行为钉成逐键相等。
_PARENT_NO_PHYSICAL_CONTACT: dict[str, Any] = {
    "contact_success": False,
    "contact_step": -1,
    "contact_time_s": 0.0,
    "contact_completed_step": None,
    "face_speed_m_s": 0.0,
    "surface_kind": "",
    "other_geom_name": "",
    "hit_type": "miss",
    "contact_distance_m": None,
    "reason": "no_physical_contact",
    "contact_completed_time_s": None,
}

# 父 ``contact_success``/``_finite_or_none`` 对物理 face 显式 None 的抛错文案。
_PARENT_FLOAT_NONE_MESSAGE = (
    "float() argument must be a string or a real number, not 'NoneType'"
)


def _face_event(**overrides: Any) -> dict[str, Any]:
    """构造物理 face 接触事件模板（可按需覆盖任意字段）。"""
    event: dict[str, Any] = {
        "step": 0,
        "time_s": 0.1,
        "ball_geom_name": "ball",
        "other_geom_name": "racket_face",
        "surface_kind": "face",
        "distance_m": 0.0,
        "face_speed_m_s": 0.5,
        "physical_contact": True,
        "hit_type": "active",
    }
    event.update(overrides)
    return event


def _sim_with_events(events: list[Any], *, frames: int = 3) -> _FakeSimComponent:
    """构造带合法 history 与指定接触事件的 fake 组件。"""
    sim = _FakeSimComponent()
    _fill_histories(sim, frames=frames)
    sim.contact_events = list(events)
    return sim


def _evaluate(
    sim: _FakeSimComponent,
    *,
    protocol: EvaluationProtocol | None = None,
) -> dict[str, Any]:
    """用默认 prep/run_metrics/recovery 走兼容入口（一次 capture + 一次评分）。"""
    return evaluate_episode(
        prep=_prep(),
        assembly=_assembly(sim),
        run_metrics=_run_metrics(),
        protocol=EvaluationProtocol() if protocol is None else protocol,
        recovery=_recovery(),
    )


def test_capture_preserves_explicit_none_on_nonconsuming_paths() -> None:
    """非物理/非 face 事件显式 None 原样保留，不提前抛错、其余取父缺省。"""
    events = [
        {"step": 0, "physical_contact": False, "time_s": None},
        {"step": 0, "physical_contact": False, "face_speed_m_s": None},
        {"step": 0, "physical_contact": True, "surface_kind": "edge", "time_s": None},
        {
            "step": 0,
            "physical_contact": True,
            "surface_kind": "edge",
            "face_speed_m_s": None,
        },
    ]
    evidence = _capture(_sim_with_events(events))

    assert len(evidence.contact_events) == len(events)
    for contact, event in zip(evidence.contact_events, events):
        assert type(contact) is ContactEvidence
        assert contact.step == 0
        if "time_s" in event:
            assert contact.time_s is None
        else:
            assert contact.time_s == 0.0
        if "face_speed_m_s" in event:
            assert contact.face_speed_m_s is None
        else:
            assert contact.face_speed_m_s == 0.0
        assert contact.ball_geom_name == ""
        assert contact.other_geom_name == ""
        assert contact.surface_kind == event.get("surface_kind", "")
        assert contact.distance_m is None
        assert contact.physical_contact is event["physical_contact"]
        assert contact.hit_type == "miss"


@pytest.mark.parametrize(
    ("event", "none_field"),
    [
        (_face_event(time_s=None), "time_s"),
        (_face_event(face_speed_m_s=None), "face_speed_m_s"),
    ],
    ids=["time_none", "face_none"],
)
def test_capture_defers_physical_face_none_to_scoring(
    event: dict[str, Any], none_field: str
) -> None:
    """物理 face 的显式 None 在采集层原样保留，抛错时机留给评分层。"""
    evidence = _capture(_sim_with_events([event]))

    assert len(evidence.contact_events) == 1
    contact = evidence.contact_events[0]
    assert getattr(contact, none_field) is None
    assert contact.step == 0
    assert contact.physical_contact is True
    assert contact.surface_kind == "face"


@pytest.mark.parametrize(
    "malformed_step",
    ["bad", None, 2.5, {"nested": 1}],
    ids=["bad_str", "none", "float", "mapping"],
)
def test_capture_preserves_malformed_step_raw_for_scoring(
    malformed_step: Any,
) -> None:
    """RV1-SP03：``step`` 与其他字段一样保留原始值，采集层不得提前 int()。

    父 ``evaluate_episode`` 只在 contact_success（物理 face）与
    evidence_issues 循环（全部事件）里 int(step)，晚于协议/run_metrics/history
    门禁与更靠前事件的字段转换；采集期强转会抢在父的消费顺序之前改变异常
    分类。坏值必须原样进入证据小快照（不清洗、不丢弃、不臆造 -1）。
    """
    events = [_non_physical_event(step=malformed_step)]
    evidence = _capture(_sim_with_events(events))

    assert len(evidence.contact_events) == 1
    contact = evidence.contact_events[0]
    if malformed_step is None:
        assert contact.step is None
    elif isinstance(malformed_step, dict):
        assert contact.step is malformed_step
    else:
        assert contact.step == malformed_step


def test_capture_missing_step_keeps_parent_default() -> None:
    """缺 step 键：采集层沿用父缺省 -1（不是提前转换失败）。"""
    evidence = _capture(
        _sim_with_events([{"physical_contact": False, "time_s": 0.0}])
    )
    assert evidence.contact_events[0].step == -1


def _non_physical_event(**overrides: Any) -> dict[str, Any]:
    """构造非物理接触事件模板（用于验证“父会跳过”的字段仍原样保留）。"""
    event: dict[str, Any] = {
        "step": 0,
        "time_s": 0.0,
        "ball_geom_name": "ball",
        "other_geom_name": "net",
        "surface_kind": "box",
        "distance_m": None,
        "face_speed_m_s": 0.0,
        "physical_contact": False,
        "hit_type": "miss",
    }
    event.update(overrides)
    return event


@pytest.mark.parametrize(
    "event",
    [
        {"step": 0, "physical_contact": False, "time_s": None},
        {"step": 0, "physical_contact": False, "face_speed_m_s": None},
        {"step": 0, "physical_contact": True, "surface_kind": "edge", "time_s": None},
        {
            "step": 0,
            "physical_contact": True,
            "surface_kind": "edge",
            "face_speed_m_s": None,
        },
    ],
    ids=["nonphysical_time", "nonphysical_face", "nonface_time", "nonface_face"],
)
def test_wrapper_matches_parent_for_unconsumed_none(event: dict[str, Any]) -> None:
    """父不消费的 None 不改变评分结果：父兼容载荷、无数值失败来源。"""
    result = _evaluate(_sim_with_events([event]))

    assert result["contact"] == _PARENT_NO_PHYSICAL_CONTACT
    assert result["contact_success"] is False
    assert result["status"] == "failed"
    assert result["failure_reason"] == "no_qualified_contact:no_physical_contact"
    assert result["safety"]["numerical_failure"] is False
    assert result["safety"]["numerical_failure_sources"] == []


@pytest.mark.parametrize(
    "event",
    [
        _face_event(time_s=None),
        _face_event(face_speed_m_s=None),
    ],
    ids=["time_none", "face_none"],
)
def test_physical_face_explicit_none_raises_parent_type_error(
    event: dict[str, Any],
) -> None:
    """物理 face 的非法 None 仍由评分层抛父同款 TypeError（type+message）。"""
    with pytest.raises(TypeError) as excinfo:
        _evaluate(_sim_with_events([event]))

    assert type(excinfo.value) is TypeError
    assert str(excinfo.value) == _PARENT_FLOAT_NONE_MESSAGE


def test_nonfinite_contact_values_preserved_and_counted() -> None:
    """NaN/Inf 接触字段按位保留，评分把 contact_events 计入数值失败来源。"""
    sim = _sim_with_events(
        [
            _face_event(physical_contact=False, time_s=float("nan")),
            _face_event(physical_contact=False, face_speed_m_s=float("inf")),
        ]
    )

    evidence = _capture(sim)

    assert len(evidence.contact_events) == 2
    first, second = evidence.contact_events
    assert math.isnan(first.time_s)  # type: ignore[arg-type]
    assert math.isinf(second.face_speed_m_s)  # type: ignore[arg-type]
    assert math.copysign(1.0, second.face_speed_m_s) == 1.0  # type: ignore[arg-type]

    result = _evaluate(sim)
    assert result["safety"]["numerical_failure"] is True
    assert "contact_events" in result["safety"]["numerical_failure_sources"]
    assert result["contact"] == _PARENT_NO_PHYSICAL_CONTACT


def test_nonfinite_physical_face_fields_map_to_none_in_contact_payload() -> None:
    """物理 face 的 NaN/Inf 在评分载荷里映射为 None 并计入数值失败来源。"""
    face_nan = _evaluate(_sim_with_events([_face_event(face_speed_m_s=float("nan"))]))
    assert face_nan["contact"]["face_speed_m_s"] is None
    assert face_nan["contact"]["reason"] == "non_finite_face_speed"
    assert "contact_events" in face_nan["safety"]["numerical_failure_sources"]

    time_inf = _evaluate(_sim_with_events([_face_event(time_s=float("inf"))]))
    assert time_inf["contact"]["contact_time_s"] is None
    assert time_inf["contact"]["contact_success"] is True
    assert "contact_events" in time_inf["safety"]["numerical_failure_sources"]

    distance_inf = _evaluate(_sim_with_events([_face_event(distance_m=float("inf"))]))
    assert distance_inf["contact"]["contact_distance_m"] is None
    assert "contact_events" in distance_inf["safety"]["numerical_failure_sources"]


@pytest.mark.parametrize(
    "event",
    [
        {"step": 0, "physical_contact": False},
        {"step": 0, "physical_contact": True},
    ],
    ids=["nonphysical", "physical_nonface"],
)
def test_missing_contact_keys_use_parent_zero_defaults(
    event: dict[str, Any],
) -> None:
    """缺失键仍按父契约取 0.0/空串/None，不因 None 语义而改变。"""
    evidence = _capture(_sim_with_events([event]))

    assert len(evidence.contact_events) == 1
    contact = evidence.contact_events[0]
    assert contact.step == 0
    assert contact.time_s == 0.0
    assert contact.time_s is not None
    assert contact.face_speed_m_s == 0.0
    assert contact.face_speed_m_s is not None
    assert contact.ball_geom_name == ""
    assert contact.other_geom_name == ""
    assert contact.surface_kind == ""
    assert contact.distance_m is None
    assert contact.physical_contact is event["physical_contact"]
    assert contact.hit_type == "miss"


_WRAPPER_EQUALS_DIRECT_CASES: tuple[tuple[str, list[Any], dict[str, Any]], ...] = (
    ("no_events", [], {}),
    (
        "nonphysical_time_none",
        [{"step": 0, "physical_contact": False, "time_s": None}],
        {},
    ),
    (
        "physical_nonface_face_none",
        [
            {
                "step": 0,
                "physical_contact": True,
                "surface_kind": "edge",
                "face_speed_m_s": None,
            }
        ],
        {},
    ),
    ("nonphysical_nan_time", [_face_event(physical_contact=False, time_s=float("nan"))], {}),
    (
        "nonphysical_inf_face",
        [_face_event(physical_contact=False, face_speed_m_s=float("inf"))],
        {},
    ),
    ("missing_keys_nonphysical", [{"step": 0, "physical_contact": False}], {}),
    ("physical_face_distance_none", [_face_event(distance_m=None)], {}),
    ("short_tau", [], {"tau_history": [np.zeros(_NU)]}),
)


@pytest.mark.parametrize(
    ("events", "sim_overrides"),
    [(events, overrides) for _, events, overrides in _WRAPPER_EQUALS_DIRECT_CASES],
    ids=[name for name, _, _ in _WRAPPER_EQUALS_DIRECT_CASES],
)
def test_wrapper_equals_direct_evidence_scoring(
    events: list[Any], sim_overrides: dict[str, Any]
) -> None:
    """兼容入口结果与“先 capture 再直接评分”的结果严格一致（R1-01/R1-02）。"""
    sim = _sim_with_events(events)
    for name, value in sim_overrides.items():
        setattr(sim, name, value)
    protocol = EvaluationProtocol()

    wrapper = _evaluate(sim, protocol=protocol)
    direct = scoring.evaluate_evidence(_capture(sim), protocol)

    assert wrapper == direct
    assert json.dumps(wrapper, sort_keys=True, allow_nan=False) == json.dumps(
        direct, sort_keys=True, allow_nan=False
    )


# ---------------------------------------------------------------------------
# R1-02：短 tau 历史完整借用；只有积分不可得才令指标 None
# ---------------------------------------------------------------------------


def _short_protocol() -> EvaluationProtocol:
    """4 步评分协议：``frames=4`` 时 executed=5>=4，便于隔离 tau 长度影响。"""
    return EvaluationProtocol(
        total_steps=4,
        min_post_contact_steps=0,
        contact_deadline_step=0,
        settle_window_steps=1,
        k_hit_remaining=1,
    )


@pytest.mark.parametrize(
    "build_tau",
    [
        lambda: [np.full(_NU, 0.01)],
        lambda: np.full((1, _NU), 0.01),
    ],
    ids=["short_list", "short_ndarray"],
)
def test_short_tau_history_is_fully_borrowed(build_tau: Any) -> None:
    """较短 tau 历史按原对象完整借用，不转 None/不裁剪；积分不可得仅令指标 None。"""
    sim = _sim_with_events([], frames=4)
    tau_history = build_tau()
    sim.tau_history = tau_history

    evidence = _capture(sim)

    assert evidence.tau_history is tau_history
    assert len(evidence.tau_history) == 1

    result = _evaluate(sim, protocol=_short_protocol())

    assert result["metrics"]["control_effort_integral_n2m2s"] is None


def test_full_tau_history_produces_effort_integral() -> None:
    """tau 帧数达到协议总步数时正常求积分（对照组，避免把 None 当成必然）。"""
    sim = _sim_with_events([], frames=4)

    result = _evaluate(sim, protocol=_short_protocol())

    effort = result["metrics"]["control_effort_integral_n2m2s"]
    assert effort is not None
    assert isinstance(effort, float)


def test_tau_history_missing_raises_parent_value_error_in_direct_scoring() -> None:
    """只有 ``tau_history=None`` 才算缺失：直接评分与兼容入口都抛父同文案。"""
    sim = _sim_with_events([])
    sim.tau_history = None

    evidence = _capture(sim)
    with pytest.raises(ValueError) as excinfo:
        scoring.evaluate_evidence(evidence, EvaluationProtocol())
    assert str(excinfo.value) == "评价输入 tau_history 缺失，无法给出可信评价"

    with pytest.raises(ValueError) as wrapper_excinfo:
        _evaluate(sim)
    assert str(wrapper_excinfo.value) == str(excinfo.value)
