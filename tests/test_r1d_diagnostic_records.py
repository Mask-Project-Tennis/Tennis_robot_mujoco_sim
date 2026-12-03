"""src.real.diagnostics.records 证据快照与冻结接口契约测试（S0）。

验证快照所有权（tuple 行、复制嵌套数组/停止字典、数组只读）、空记录
形状、reasons/notes 复制与重复保留、冻结 dataclass 行为、配置只读视图
以及评估/溯源数据类签名。全部为纯数据测试：不涉及驱动、时钟、文件、
Git 或真实诊断流程。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import FrozenInstanceError
from typing import Any, get_args, get_origin, get_type_hints

import numpy as np
import pytest
from numpy.typing import NDArray

from src.real.diagnostics.records import (
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticProvenance,
    DiagnosticRecords,
    FloatArray,
    PublishRecord,
    SampleRecord,
    SendRecord,
    StatusEvent,
    StopInfo,
    snapshot_records,
)
from src.real.r1d_diagnostics import R1DDiagnosticConfig


def _read_only_config() -> R1DDiagnosticConfig:
    """构造最小合法只读配置（测试专用有限数值）。"""
    return R1DDiagnosticConfig(
        mode="read_only",
        duration_s=0.1,
        sample_period_s=0.02,
        hardware_config_path="tests://hw_left.yaml",
        hardware_config_sha256="0" * 64,
        side="left",
    )


def _tracking_config() -> R1DDiagnosticConfig:
    """构造最小合法跟踪配置（测试专用有限数值）。"""
    return R1DDiagnosticConfig(
        mode="tracking",
        duration_s=0.12,
        send_period_s=0.002,
        selected_joint=0,
        amplitude_rad=0.05,
        frequency_hz=1.0,
        stop_confirm_dq_threshold=0.05,
        publish_deadline_s=0.002,
        tracking_error_limit_rad=1.0,
        stop_latency_limit_s=10.0,
        joint_signs=(1, -1, 1, -1, 1, -1, 1),
        joint_offsets_rad=(0.0, 0.05, -0.1, 0.2, -0.3, 0.4, 0.0),
        hardware_config_path="tests://hw_left.yaml",
        hardware_config_sha256="0" * 64,
        side="left",
    )


def _stop_info() -> dict[str, Any]:
    """构造完整停止信息字典（七键，含 source）。"""
    return {
        "requested": True,
        "requested_at_s": 10.0,
        "software_detected_at_s": 10.01,
        "feedback_below_threshold_at_s": 10.02,
        "stop_confirmed": True,
        "final_phase": "READ_ONLY",
        "source": "diagnostic",
    }


def _empty_stop_info() -> dict[str, Any]:
    """构造未请求停止的空停止信息字典。"""
    return {
        "requested": False,
        "requested_at_s": None,
        "software_detected_at_s": None,
        "feedback_below_threshold_at_s": None,
        "stop_confirmed": None,
        "final_phase": None,
        "source": None,
    }


def _sample_row() -> dict[str, Any]:
    """构造一条完整状态采样记录（含嵌套 q/dq 数组）。"""
    return {
        "t": 10.0,
        "q": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float64),
        "dq": np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6], dtype=np.float64),
        "full_q": np.arange(35, dtype=np.float64),
        "full_dq": np.arange(35, dtype=np.float64) - 2.0,
        "received_at": 9.5,
        "source_time": 9.4,
        "sequence": 7,
        "mode_machine": 7,
        "error": None,
        "model_error": None,
        "full_error": None,
    }


def _publish_row() -> dict[str, Any]:
    """构造一条成功 active 发布记录（含嵌套目标数组）。"""
    return {
        "seq": 0,
        "session_id": 1,
        "kind": "active",
        "published_at": 10.0,
        "q_sdk": np.array([0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02]),
        "mode_machine": 7,
        "success": True,
        "error": None,
    }


def _send_row() -> dict[str, Any]:
    """构造一条发送记录（含嵌套目标数组）。"""
    return {
        "step": 0,
        "call_started_at": 10.0005,
        "call_returned_at": 10.0007,
        "target": np.array([0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02]),
        "code": 0,
    }


def _status_event() -> dict[str, Any]:
    """构造一条状态事件记录。"""
    return {
        "t": 10.0,
        "phase": "READ_ONLY",
        "fault_reason": None,
        "stop_confirmed": False,
        "last_publish_at": None,
    }


def _snapshot(
    *,
    samples: list[dict[str, Any]] | None = None,
    sends: list[dict[str, Any]] | None = None,
    publishes: list[dict[str, Any]] | None = None,
    status_events: list[dict[str, Any]] | None = None,
    stop_info: dict[str, Any] | None = None,
    reasons: list[str] | None = None,
    notes: list[str] | None = None,
    aborted: bool = False,
    aborted_reason: str | None = None,
    completed_normally: bool = True,
    shared_clock: bool = True,
    full_state_available: bool = True,
    frame_aligned: bool = True,
) -> DiagnosticRecords:
    """按统一默认值调用 snapshot_records（测试辅助）。"""
    return snapshot_records(
        samples=samples if samples is not None else [],
        sends=sends if sends is not None else [],
        publishes=publishes if publishes is not None else [],
        status_events=status_events if status_events is not None else [],
        stop_info=stop_info if stop_info is not None else _empty_stop_info(),
        reasons=reasons if reasons is not None else [],
        notes=notes if notes is not None else [],
        aborted=aborted,
        aborted_reason=aborted_reason,
        completed_normally=completed_normally,
        shared_clock=shared_clock,
        full_state_available=full_state_available,
        frame_aligned=frame_aligned,
    )


def test_snapshot_copies_nested_arrays_and_stop_info() -> None:
    """快照复制嵌套数组与停止字典：改源数据不影响快照。"""
    samples = [_sample_row()]
    sends = [_send_row()]
    publishes = [_publish_row()]
    status_events = [_status_event()]
    stop_info = _stop_info()
    records = _snapshot(
        samples=samples,
        sends=sends,
        publishes=publishes,
        status_events=status_events,
        stop_info=stop_info,
    )
    # 修改源数组与源字典（不得穿透到快照）
    samples[0]["q"][0] = 99.0
    samples[0]["full_q"][0] = -99.0
    sends[0]["target"][1] = 88.0
    publishes[0]["q_sdk"][2] = 77.0
    stop_info["requested"] = False
    stop_info["source"] = "cleanup"
    status_events[0]["phase"] = "ACTIVE"

    snapshot_sample = records.samples[0]
    snapshot_send = records.sends[0]
    snapshot_publish = records.publishes[0]
    assert isinstance(snapshot_sample["q"], np.ndarray)
    assert snapshot_sample["q"][0] == 0.1
    assert snapshot_sample["full_q"][0] == 0.0
    assert snapshot_send["target"][1] == -0.02
    assert snapshot_publish["q_sdk"][2] == 0.03
    assert records.stop_info["requested"] is True
    assert records.stop_info["source"] == "diagnostic"
    assert records.status_events[0]["phase"] == "READ_ONLY"
    # 行字典本身也是复制（不是同一对象）
    assert records.samples[0] is not samples[0]
    assert records.publishes[0] is not publishes[0]
    assert records.stop_info is not stop_info
    # 源数组与快照数组不共享内存
    assert not np.shares_memory(snapshot_sample["q"], samples[0]["q"])


def test_snapshot_empty_records() -> None:
    """空记录：容器为 tuple、停止字典完整、布尔字段保持原值。"""
    records = _snapshot()
    assert isinstance(records, DiagnosticRecords)
    assert records.samples == ()
    assert records.sends == ()
    assert records.publishes == ()
    assert records.status_events == ()
    assert records.reasons == ()
    assert records.notes == ()
    assert isinstance(records.samples, tuple)
    assert records.stop_info == _empty_stop_info()
    assert records.aborted is False
    assert records.aborted_reason is None
    assert records.completed_normally is True
    assert records.shared_clock is True
    assert records.full_state_available is True
    assert records.frame_aligned is True


def test_snapshot_arrays_are_read_only() -> None:
    """快照内嵌套数组只读：写入必须抛 ValueError。"""
    records = _snapshot(
        samples=[_sample_row()], sends=[_send_row()], publishes=[_publish_row()]
    )
    sample = records.samples[0]
    arrays = (
        sample["q"],
        sample["dq"],
        sample["full_q"],
        sample["full_dq"],
        records.sends[0]["target"],
        records.publishes[0]["q_sdk"],
    )
    for array in arrays:
        assert isinstance(array, np.ndarray)
        assert array.flags.writeable is False
        with pytest.raises(ValueError):
            array[0] = 1.0


def test_snapshot_rows_are_independent_dicts() -> None:
    """快照行是独立字典：源行增删键不影响快照行。"""
    samples = [_sample_row()]
    records = _snapshot(samples=samples)
    samples[0]["extra_key"] = "later"
    del samples[0]["received_at"]
    assert "extra_key" not in records.samples[0]
    assert records.samples[0]["received_at"] == 9.5


def test_snapshot_reasons_and_notes_preserve_order_and_duplicates() -> None:
    """reasons/notes 复制为 tuple 并保留顺序与重复项。"""
    reasons = ["第一条", "第二条", "第一条"]
    notes = ["备注一", "备注二"]
    records = _snapshot(reasons=reasons, notes=notes)
    reasons.append("第三条")
    notes.clear()
    assert records.reasons == ("第一条", "第二条", "第一条")
    assert records.notes == ("备注一", "备注二")
    assert reasons == ["第一条", "第二条", "第一条", "第三条"]


def test_snapshot_scalar_types_and_none_preserved() -> None:
    """标量类型与 None 哨兵原样保留（不补猜、不转字符串）。"""
    records = _snapshot(samples=[_sample_row()])
    sample = records.samples[0]
    assert sample["received_at"] == 9.5
    assert isinstance(sample["sequence"], int)
    assert sample["error"] is None
    assert sample["source_time"] == 9.4
    assert sample["model_error"] is None
    assert sample["full_error"] is None


def test_records_is_frozen() -> None:
    """DiagnosticRecords 为冻结 dataclass：字段不可重新赋值。"""
    records = _snapshot()
    with pytest.raises(FrozenInstanceError):
        records.aborted = True


def test_evaluation_and_provenance_are_frozen_contracts() -> None:
    """Evaluation/Provenance 字段与冻结语义符合计划签名。"""
    evaluation = DiagnosticEvaluation(
        publish_metrics={"unavailable": True},
        tracking_metrics=None,
        stop_metrics={"requested": False},
        verdict="aborted",
        reasons=("中止：用户中断（Ctrl+C）",),
    )
    assert evaluation.verdict == "aborted"
    assert evaluation.reasons == ("中止：用户中断（Ctrl+C）",)
    with pytest.raises(FrozenInstanceError):
        evaluation.verdict = "pass"

    provenance = DiagnosticProvenance(
        generated_at_utc="2026-11-22T00:00:00+00:00",
        code_sha="a" * 40,
        code_sha_error=None,
        sdk_version="unitree_sdk2py@test",
        schema_version=1,
    )
    assert provenance.code_sha == "a" * 40
    assert provenance.schema_version == 1
    with pytest.raises(FrozenInstanceError):
        provenance.code_sha = None


def test_config_view_protocol_surface() -> None:
    """配置只读视图覆盖 16 个构造字段与期望跨度方法。"""
    view: DiagnosticConfigView = _tracking_config()
    assert view.mode == "tracking"
    assert view.duration_s == 0.12
    assert view.sample_period_s is None
    assert view.send_period_s == 0.002
    assert view.selected_joint == 0
    assert view.amplitude_rad == 0.05
    assert view.frequency_hz == 1.0
    assert view.stop_confirm_dq_threshold == 0.05
    assert view.publish_deadline_s == 0.002
    assert view.tracking_error_limit_rad == 1.0
    assert view.stop_latency_limit_s == 10.0
    assert view.joint_signs == (1, -1, 1, -1, 1, -1, 1)
    assert view.joint_offsets_rad == (0.0, 0.05, -0.1, 0.2, -0.3, 0.4, 0.0)
    assert view.hardware_config_path == "tests://hw_left.yaml"
    assert view.hardware_config_sha256 == "0" * 64
    assert view.side == "left"
    assert view.expected_target_span_rad() == pytest.approx(
        0.006562172066045652, abs=1e-15
    )


def test_config_view_protocol_is_runtime_checkable() -> None:
    """运行期结构检查：合法配置通过、缺字段对象不通过。"""
    assert isinstance(_read_only_config(), DiagnosticConfigView)

    class _Incomplete:
        """缺少 expected_target_span_rad 的不完整替身。"""

        mode = "read_only"

    assert not isinstance(_Incomplete(), DiagnosticConfigView)


def test_snapshot_stop_info_copy_is_independent() -> None:
    """停止字典深复制：嵌套值修改不影响快照。"""
    stop_info = _stop_info()
    records = _snapshot(stop_info=stop_info)
    stop_info["final_phase"] = "ACTIVE"
    stop_info["stop_confirmed"] = False
    assert records.stop_info["final_phase"] == "READ_ONLY"
    assert records.stop_info["stop_confirmed"] is True
    assert records.stop_info is not stop_info


def test_float_array_alias_is_float64_ndarray() -> None:
    """FloatArray 别名必须是 float64 的 numpy.typing.NDArray。"""
    assert FloatArray == NDArray[np.float64]
    assert get_origin(FloatArray) is np.ndarray
    assert get_args(FloatArray) == (tuple[Any, ...], np.dtype[np.float64])


def _optional_payload(hint: Any) -> Any:
    """拆出 Optional 类型的非 None 负载（用于断言数组字段可缺失）。

    Args:
        hint: 待检查的类型注解。

    Returns:
        去除 NoneType 后的负载类型。

    Raises:
        AssertionError: 注解不是两成员 Optional 类型时抛出。
    """
    args = get_args(hint)
    assert len(args) == 2, f"期望 Optional 类型，实际 {hint!r}"
    assert args[1] is type(None)
    return args[0]


def test_sample_record_array_fields_are_optional_float_arrays() -> None:
    """SampleRecord 的 q/dq/full_q/full_dq 均为 FloatArray | None。"""
    hints = get_type_hints(SampleRecord)
    for field_name in ("q", "dq", "full_q", "full_dq"):
        assert _optional_payload(hints[field_name]) == FloatArray, field_name
    assert hints["t"] is float
    assert hints["received_at"] == (float | None)
    assert hints["sequence"] == (int | None)
    assert hints["error"] == (str | None)


def test_send_and_publish_record_array_contracts() -> None:
    """SendRecord.target 为非可选 FloatArray；PublishRecord.q_sdk 可缺失。"""
    send_hints = get_type_hints(SendRecord)
    assert send_hints["target"] == FloatArray
    assert send_hints["step"] is int
    assert _optional_payload(send_hints["call_started_at"]) is float
    assert _optional_payload(send_hints["call_returned_at"]) is float
    assert send_hints["code"] is int
    publish_hints = get_type_hints(PublishRecord)
    assert _optional_payload(publish_hints["q_sdk"]) == FloatArray
    assert publish_hints["kind"] is str
    assert publish_hints["success"] is bool


def test_status_event_and_stop_info_stop_confirmed_optional() -> None:
    """StatusEvent/StopInfo.stop_confirmed 必须是 bool | None（未知不代填）。"""
    status_hints = get_type_hints(StatusEvent)
    assert status_hints["stop_confirmed"] == (bool | None)
    stop_hints = get_type_hints(StopInfo)
    assert stop_hints["stop_confirmed"] == (bool | None)
    assert stop_hints["requested"] is bool


def test_snapshot_records_entry_signature_uses_concrete_row_types() -> None:
    """snapshot_records 入口为具体行类型/StopInfo，而非泛化 Mapping[str, Any]。"""
    hints = get_type_hints(snapshot_records)
    assert hints["samples"] == Sequence[SampleRecord]
    assert hints["sends"] == Sequence[SendRecord]
    assert hints["publishes"] == Sequence[PublishRecord]
    assert hints["status_events"] == Sequence[StatusEvent]
    assert hints["stop_info"] is StopInfo
