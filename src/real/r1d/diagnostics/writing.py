"""R1D 诊断摘要装配与原始产物写盘（纯数据 → 文件，不含驱动/时钟/Git）。

依赖方向：``records ← writing``（另只引用纯数据层 ``r1d_types`` 的槽位数
常量）。本模块不 import 同包集成模块
``src.real.r1d.r1d_diagnostics``、驱动/SDK、时钟（``time``/``datetime``）、
Git 或 ``subprocess``，也不访问网络——输出目录、UTC 时间戳与代码 SHA
全部由调用方注入（``DiagnosticProvenance``），因此同一输入写出的字节完全
相同，可离线做契约测试。

产物格式（字段顺序、列序、dtype、NaN/哨兵语义）以迁移前实现
``src/real/r1d_diagnostics.py`` 的 ``_config_echo`` / ``_write_artifacts`` /
``finalize``（基点 0076b9f）为唯一对照，迁移时逐字节保持兼容。

S3 记录格式 ``r1d_records_v2`` 的显式差异（只影响新写入的产物，不改写旧
产物）：发送记录用真实调用开始/返回时刻 ``call_started_at`` /
``call_returned_at`` 取代 ``accepted_at``；send CSV 对应新增一列；NPZ 对应
替换为两个数组并新增零维 Unicode 标量 ``records_format``；诊断与验收两类
摘要根键在 ``schema`` 后增加 ``records_format``。写任何产物前统一校验发送
记录时间（None/NaN/Inf/返回早于开始一律 ``ValueError``，零发送行合法）。

数据所有权：``build_summary`` 返回**普通可变 dict**（集成层会在写盘前追加
``artifacts``/``artifact_write_error`` 或降级 verdict）；其中
``publish_metrics``/``tracking_metrics``/``stop`` 只是对 ``DiagnosticEvaluation``
对应指标的 ``dict()`` 浅拷贝，嵌套结构仍与 evaluation 共享，调用方按只读约定
消费、不就地修改共享部分。
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.real.r1d.diagnostics.records import (
    R1D_RECORDS_FORMAT,
    AcceptanceConfigView,
    AcceptanceEvaluation,
    AcceptanceProvenance,
    AcceptanceRecords,
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticProvenance,
    DiagnosticRecords,
)
from src.real.r1d.r1d_types import R1D_SLOT_COUNT

# 3 个 CSV 与 1 个 NPZ 的固定文件名（返回给调用方并写入 summary.artifacts）
_PUBLISH_CSV_NAME = "diagnostic_publish_records.csv"
_SAMPLES_CSV_NAME = "diagnostic_samples.csv"
_SEND_CSV_NAME = "diagnostic_send_log.csv"
_NPZ_NAME = "diagnostic_raw.npz"
_SUMMARY_JSON_NAME = "diagnostic_summary.json"
# R1-A7-D 单臂关节数（模型序 7 列格式契约；与
# src.real.r1d.r1d_config._ARM_JOINT_COUNT 一致——本写盘模块只依赖纯数据层，
# 不 import YAML 配置层，一致性由 tests/test_r1d_diagnostic_writing.py 断言）
_ARM_JOINT_COUNT = 7
# 完整状态槽数（整机 35 槽：模型序 7 关节之外的完整帧）
_FULL_STATE_COUNT = R1D_SLOT_COUNT
# 发布记录 kind → NPZ 整数编码（未知 kind 用 _NPZ_INT_NONE）
_PUBLISH_KIND_CODES: dict[str, int] = {"active": 0, "stop": 1}
# NPZ 中 int 列 None 哨兵（-1 不可能是合法序号/编码）
_NPZ_INT_NONE = -1
# NPZ 中 float 列 None 哨兵（NaN 表示"不可得"，不是数值 0）
_NPZ_FLOAT_NONE = float("nan")


def _config_echo(config: DiagnosticConfigView) -> dict[str, Any]:
    """配置回显（数值来源可追溯；未知项 null，数值项 float 化）。

    Args:
        config: 只读诊断配置视图。

    Returns:
        13 键配置回显 dict，键序与旧实现一致。
    """
    return {
        "mode": config.mode,
        "duration_s": float(config.duration_s),
        "sample_period_s": (
            float(config.sample_period_s)
            if config.sample_period_s is not None
            else None
        ),
        "send_period_s": (
            float(config.send_period_s)
            if config.send_period_s is not None
            else None
        ),
        "selected_joint": config.selected_joint,
        "amplitude_rad": (
            float(config.amplitude_rad)
            if config.amplitude_rad is not None
            else None
        ),
        "frequency_hz": (
            float(config.frequency_hz)
            if config.frequency_hz is not None
            else None
        ),
        "stop_confirm_dq_threshold": config.stop_confirm_dq_threshold,
        "publish_deadline_s": config.publish_deadline_s,
        "tracking_error_limit_rad": config.tracking_error_limit_rad,
        "stop_latency_limit_s": config.stop_latency_limit_s,
        "joint_signs": (
            list(config.joint_signs) if config.joint_signs is not None else None
        ),
        "joint_offsets_rad": (
            list(config.joint_offsets_rad)
            if config.joint_offsets_rad is not None
            else None
        ),
    }


def build_summary(
    records: DiagnosticRecords,
    config: DiagnosticConfigView,
    evaluation: DiagnosticEvaluation,
    provenance: DiagnosticProvenance,
    *,
    send_accepted_code: int,
) -> dict[str, Any]:
    """组装诊断摘要 dict（纯内存，不含 artifacts/artifact_write_error）。

    根键顺序、全部嵌套键/文案/units/npz_notes 与旧实现 ``finalize`` 的
    summary 完全一致，另在 ``schema`` 之后追加 ``records_format``（S3 新
    记录格式标识）；``artifacts`` 与实际写盘由调用方在本函数之外追加。

    Args:
        records: 只读诊断记录快照。
        config: 诊断配置视图（只做回显）。
        evaluation: 评估层结论（指标、verdict、失败原因，已含中止前缀）。
        provenance: 外部注入的 schema 版本、UTC 时间戳、SDK 与代码 SHA 事实。
        send_accepted_code: 发送被接受时的返回码（统计 ``counts.send_accepted``）。

    Returns:
        与旧 finalize 摘要同键序的**普通可变 dict**（不含 artifacts 子树）；
        ``publish_metrics``/``tracking_metrics``/``stop`` 为 evaluation 指标的
        浅拷贝，嵌套结构仍与 evaluation 共享（调用方只读使用）。
    """
    status_events = [dict(event) for event in records.status_events]
    return {
        "schema": f"r1d_diagnostic_v{provenance.schema_version}",
        "records_format": R1D_RECORDS_FORMAT,
        "generated_at_utc": provenance.generated_at_utc,
        "verdict": evaluation.verdict,
        "reasons": list(evaluation.reasons),
        "mode": config.mode,
        "config": _config_echo(config),
        "provenance": {
            "sdk_version": provenance.sdk_version,
            "code_sha": provenance.code_sha,
            "code_sha_error": provenance.code_sha_error,
            "hardware_config": {
                "path": config.hardware_config_path,
                "sha256": config.hardware_config_sha256,
            },
            "side": config.side,
            "units": {
                "position": "rad",
                "velocity": "rad/s",
                "time": "s（驱动注入单调时钟；sample/send 调用点与 publish 调用返回点同基）",
                "tracking_error": "rad（模型序）",
            },
            "shared_clock": records.shared_clock,
            "full_state_available": records.full_state_available,
            "frame_aligned": records.frame_aligned,
            "notes": list(records.notes),
        },
        "session": {
            "status_events": status_events,
            "final_phase": (
                status_events[-1]["phase"] if status_events else None
            ),
        },
        "counts": {
            "samples": len(records.samples),
            "samples_ok": sum(
                1 for sample in records.samples if sample["error"] is None
            ),
            "send_calls": len(records.sends),
            "send_accepted": sum(
                1
                for row in records.sends
                if row["code"] == send_accepted_code
            ),
            "publish_records_total": len(records.publishes),
            "publish_active_success": sum(
                1
                for row in records.publishes
                if row["kind"] == "active" and row["success"]
            ),
            "publish_stop": sum(
                1 for row in records.publishes if row["kind"] == "stop"
            ),
        },
        "publish_metrics": dict(evaluation.publish_metrics),
        "tracking_metrics": (
            dict(evaluation.tracking_metrics)
            if evaluation.tracking_metrics is not None
            else None
        ),
        "stop": dict(evaluation.stop_metrics),
        "npz_notes": {
            "pub_kind_code": "0=active, 1=stop, -1=未知",
            "sample_sequence": f"{_NPZ_INT_NONE}=None（协议无序号支持，不编造）",
            "sample_source_time": "NaN=None（无源时间支持）",
            "sample_full_q/full_dq": "NaN=该采样无完整帧（缓存不可用）",
            "pub_q_sdk_model_order": "NaN=该记录 q_sdk 提取失败；列为 SDK 侧数值按模型序排列",
        },
    }


def _format_scalar(value: Any) -> str:
    """CSV 标量格式化：None → 空串，float → 全精度 repr，其余 str。"""
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _format_vector(vector: np.ndarray | None, width: int) -> list[str]:
    """CSV 数组列格式化：None → 空列，否则按 width 截断的全精度 repr。"""
    if vector is None:
        return [""] * width
    return [repr(float(value)) for value in np.asarray(vector)[:width]]


def _stack_or_nan(entries: list[np.ndarray | None], width: int) -> np.ndarray:
    """按行堆叠数组列；None 行整行填 NaN（如校准 null 时模型序不可得）。"""
    rows = np.full((len(entries), width), _NPZ_FLOAT_NONE)
    for index, value in enumerate(entries):
        if value is not None:
            rows[index] = np.asarray(value, dtype=np.float64)[:width]
    return rows


def _validate_send_call_times(records: DiagnosticRecords) -> None:
    """写入任何产物前统一校验发送记录的真实调用时间（S3 契约）。

    这是 ``r1d_records_v2`` 的唯一校验入口：``write_raw_artifacts`` 与
    ``write_acceptance_artifacts`` 都在创建目录/打开任何文件之前调用它，
    保证非法时间不会留下半写产物。零发送行的记录合法（空 CSV 只有表头）。

    Args:
        records: 只读诊断记录快照。

    Raises:
        ValueError: 任一行 ``call_started_at``/``call_returned_at`` 为 None、
            NaN、Inf，或 ``call_returned_at < call_started_at``。
    """
    for index, send_row in enumerate(records.sends):
        started = send_row["call_started_at"]
        returned = send_row["call_returned_at"]
        if started is None or returned is None:
            raise ValueError(
                f"发送记录第 {index} 行缺少 call_started_at/call_returned_at："
                "r1d_records_v2 禁止写入未知调用时刻"
            )
        for field_name, value in (
            ("call_started_at", started),
            ("call_returned_at", returned),
        ):
            if not np.isfinite(float(value)):
                raise ValueError(
                    f"发送记录第 {index} 行 {field_name}={value!r} 非有限数值，"
                    "r1d_records_v2 拒绝写入"
                )
        if float(returned) < float(started):
            raise ValueError(
                f"发送记录第 {index} 行 call_returned_at={returned!r} 早于 "
                f"call_started_at={started!r}，r1d_records_v2 拒绝写入"
            )


def write_raw_artifacts(
    output_dir: Path,
    records: DiagnosticRecords,
    *,
    send_code_names: Mapping[int, str],
) -> dict[str, str]:
    """写 3 个 CSV 与 1 个 NPZ 原始序列产物。

    Args:
        output_dir: 输出目录（不存在则递归创建）。
        records: 只读诊断记录快照。
        send_code_names: 发送返回码 → 具名常量名（未知码写 ``UNKNOWN``）。

    Returns:
        ``{"publish_csv", "samples_csv", "send_csv", "npz"}`` → 文件名。

    Raises:
        ValueError: 发送记录调用时间缺失/非有限/返回早于开始（任何 IO 之前）。
        OSError: 目录创建或任一文件打开/写入失败（异常向上抛，不吞错）。
    """
    # 统一校验先于第一次 IO（mkdir 亦属 IO）：非法记录不产生半写产物。
    _validate_send_call_times(records)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) 发布记录 CSV（published_at = publish 调用返回点）
    with (output_dir / _PUBLISH_CSV_NAME).open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        header = [
            "seq",
            "session_id",
            "kind",
            "published_at",
            "mode_machine",
            "success",
            "error",
        ] + [f"q_sdk_{index}" for index in range(_ARM_JOINT_COUNT)]
        writer.writerow(header)
        for publish_row in records.publishes:
            q_cols = (
                [repr(float(value)) for value in publish_row["q_sdk"]]
                if publish_row["q_sdk"] is not None
                else [""] * _ARM_JOINT_COUNT
            )
            writer.writerow(
                [
                    publish_row["seq"],
                    publish_row["session_id"],
                    publish_row["kind"],
                    repr(publish_row["published_at"]),
                    publish_row["mode_machine"],
                    int(publish_row["success"]),
                    publish_row["error"] or "",
                ]
                + q_cols
            )

    # 2) 状态采样 CSV（模型序 + 完整 35 槽 + 接收/源时间）
    with (output_dir / _SAMPLES_CSV_NAME).open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        header = (
            [
                "index",
                "t",
                "error",
                "model_error",
                "full_error",
                "received_at",
                "source_time",
                "sequence",
                "mode_machine",
            ]
            + [f"q_model_{index}" for index in range(_ARM_JOINT_COUNT)]
            + [f"dq_model_{index}" for index in range(_ARM_JOINT_COUNT)]
            + [f"full_q_{index}" for index in range(_FULL_STATE_COUNT)]
            + [f"full_dq_{index}" for index in range(_FULL_STATE_COUNT)]
        )
        writer.writerow(header)
        for index, sample in enumerate(records.samples):
            writer.writerow(
                [
                    index,
                    repr(float(sample["t"])),
                    sample["error"] or "",
                    sample["model_error"] or "",
                    sample["full_error"] or "",
                    _format_scalar(sample["received_at"]),
                    _format_scalar(sample["source_time"]),
                    _format_scalar(sample["sequence"]),
                    _format_scalar(sample["mode_machine"]),
                ]
                + _format_vector(sample["q"], _ARM_JOINT_COUNT)
                + _format_vector(sample["dq"], _ARM_JOINT_COUNT)
                + _format_vector(sample["full_q"], _FULL_STATE_COUNT)
                + _format_vector(sample["full_dq"], _FULL_STATE_COUNT)
            )

    # 3) send 日志 CSV（目标接受时间——与发布时间分开记录）
    with (output_dir / _SEND_CSV_NAME).open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "step",
                "call_started_at",
                "call_returned_at",
                "code",
                "code_name",
            ]
            + [f"target_model_{index}" for index in range(_ARM_JOINT_COUNT)]
        )
        for send_row in records.sends:
            # 写盘前门禁已拒绝 None/非有限/逆序调用时刻，此处仅做类型收窄
            started_at = send_row["call_started_at"]
            returned_at = send_row["call_returned_at"]
            assert started_at is not None and returned_at is not None
            writer.writerow(
                [
                    send_row["step"],
                    repr(float(started_at)),
                    repr(float(returned_at)),
                    send_row["code"],
                    send_code_names.get(send_row["code"], "UNKNOWN"),
                ]
                + [repr(float(value)) for value in send_row["target"]]
            )

    # 4) NPZ 原始序列（None 用哨兵，规则见 summary.npz_notes）
    n_sample = len(records.samples)
    n_publish = len(records.publishes)
    send_targets = _stack_or_nan(
        [send_row["target"] for send_row in records.sends], _ARM_JOINT_COUNT
    )
    sample_q = _stack_or_nan(
        [sample["q"] for sample in records.samples], _ARM_JOINT_COUNT
    )
    sample_dq = _stack_or_nan(
        [sample["dq"] for sample in records.samples], _ARM_JOINT_COUNT
    )
    sample_full_q = np.full((n_sample, _FULL_STATE_COUNT), _NPZ_FLOAT_NONE)
    sample_full_dq = np.full((n_sample, _FULL_STATE_COUNT), _NPZ_FLOAT_NONE)
    sample_received = np.full(n_sample, _NPZ_FLOAT_NONE)
    sample_source = np.full(n_sample, _NPZ_FLOAT_NONE)
    sample_sequence = np.full(n_sample, _NPZ_INT_NONE, dtype=np.int64)
    for index, sample in enumerate(records.samples):
        if sample["full_q"] is not None:
            sample_full_q[index] = sample["full_q"]
        if sample["full_dq"] is not None:
            sample_full_dq[index] = sample["full_dq"]
        if sample["received_at"] is not None:
            sample_received[index] = sample["received_at"]
        if sample["source_time"] is not None:
            sample_source[index] = sample["source_time"]
        if sample["sequence"] is not None:
            sample_sequence[index] = int(sample["sequence"])
    pub_q_sdk = np.full(
        (n_publish, _ARM_JOINT_COUNT), _NPZ_FLOAT_NONE
    )
    for index, publish_row in enumerate(records.publishes):
        if publish_row["q_sdk"] is not None:
            pub_q_sdk[index] = publish_row["q_sdk"]
    np.savez(
        output_dir / _NPZ_NAME,
        records_format=np.asarray(R1D_RECORDS_FORMAT),
        send_step=np.asarray(
            [send_row["step"] for send_row in records.sends], dtype=np.int64
        ),
        send_call_started_at=np.asarray(
            [send_row["call_started_at"] for send_row in records.sends],
            dtype=np.float64,
        ),
        send_call_returned_at=np.asarray(
            [send_row["call_returned_at"] for send_row in records.sends],
            dtype=np.float64,
        ),
        send_code=np.asarray(
            [send_row["code"] for send_row in records.sends], dtype=np.int64
        ),
        send_target_model=send_targets,
        sample_index=np.arange(n_sample, dtype=np.int64),
        sample_t=np.asarray(
            [float(sample["t"]) for sample in records.samples],
            dtype=np.float64,
        ),
        sample_q_model=sample_q,
        sample_dq_model=sample_dq,
        sample_full_q=sample_full_q,
        sample_full_dq=sample_full_dq,
        sample_received_at=sample_received,
        sample_source_time=sample_source,
        sample_sequence=sample_sequence,
        pub_seq=np.asarray(
            [publish_row["seq"] for publish_row in records.publishes], dtype=np.int64
        ),
        pub_session_id=np.asarray(
            [publish_row["session_id"] for publish_row in records.publishes], dtype=np.int64
        ),
        pub_kind_code=np.asarray(
            [
                _PUBLISH_KIND_CODES.get(publish_row["kind"], _NPZ_INT_NONE)
                for publish_row in records.publishes
            ],
            dtype=np.int64,
        ),
        pub_published_at=np.asarray(
            [publish_row["published_at"] for publish_row in records.publishes],
            dtype=np.float64,
        ),
        pub_mode_machine=np.asarray(
            [publish_row["mode_machine"] for publish_row in records.publishes],
            dtype=np.int64,
        ),
        pub_success=np.asarray(
            [publish_row["success"] for publish_row in records.publishes], dtype=np.int64
        ),
        pub_q_sdk_model_order=pub_q_sdk,
    )
    return {
        "publish_csv": _PUBLISH_CSV_NAME,
        "samples_csv": _SAMPLES_CSV_NAME,
        "send_csv": _SEND_CSV_NAME,
        "npz": _NPZ_NAME,
    }


def write_summary(output_dir: Path, summary: Mapping[str, Any]) -> None:
    """把摘要 dict 写成 UTF-8 JSON（ensure_ascii=False、2 空格缩进、尾换行）。

    参数 ``summary`` 只读，不被修改。

    Args:
        output_dir: 输出目录（调用方保证已存在）。
        summary: 摘要 dict（``build_summary`` 的返回值，可追加 artifacts）。

    Raises:
        OSError: 文件打开/写入失败（异常向上抛，不吞错）。
        ValueError: 摘要含 NaN/Infinity 等非 JSON 值（allow_nan=False）。
    """
    with (output_dir / _SUMMARY_JSON_NAME).open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


# ---------------------------------------------------------------------------
# S4 验收产物写盘（acceptance schema 增量）
# ---------------------------------------------------------------------------
# 旧诊断产物（3 CSV + 1 NPZ + diagnostic_summary.json）的字段、列序、dtype 与
# 字节输出保持不变：验收产物在**同一目录**追加 SDK 调用事件 CSV、发布 payload
# NPZ 与验收摘要 JSON，并复用 ``write_raw_artifacts`` 写项目侧四件套。
# 本模块仍只依赖纯数据层；不 import 时钟/Git/驱动/SDK。

_SDK_EVENTS_CSV_NAME = "sdk_call_events.csv"
_SDK_PAYLOADS_NPZ_NAME = "sdk_publish_payloads.npz"
_ACCEPTANCE_SUMMARY_JSON_NAME = "r1d_acceptance_summary.json"

# 验收摘要 schema 标识（与旧诊断 ``r1d_diagnostic_v{schema_version}`` 并列）。
_ACCEPTANCE_SUMMARY_SCHEMA = "r1d_acceptance_v1"

# SDK 事件 CSV 列序（冻结；追加列只能追加到末尾）。
_SDK_EVENT_COLUMNS: tuple[str, ...] = (
    "sequence",
    "api",
    "stage",
    "outcome",
    "called_at",
    "returned_at",
    "session_id",
    "error_type",
    "error_message",
    "has_payload",
    "detail_json",
)


def _acceptance_config_echo(config: AcceptanceConfigView) -> dict[str, Any]:
    """验收配置回显（字段名冻结；元组按 JSON 数组写出，未知项 null）。

    Args:
        config: 验收配置视图。

    Returns:
        可 JSON 序列化的配置回显字典。
    """

    def _echo_tuple(value: tuple[Any, ...] | None) -> list[Any] | None:
        if value is None:
            return None
        return [float(item) for item in value]

    return {
        "case": config.case,
        "side": config.side,
        "joint_names": list(config.joint_names),
        "control_period_s": float(config.control_period_s),
        "duration_s": float(config.duration_s),
        "sample_period_s": float(config.sample_period_s),
        "motion_mode": config.motion_mode,
        "target_rad": _echo_tuple(config.target_rad),
        "deltas_rad": _echo_tuple(config.deltas_rad),
        "amplitude_rad": (
            None if config.amplitude_rad is None else float(config.amplitude_rad)
        ),
        "frequency_hz": (
            None if config.frequency_hz is None else float(config.frequency_hz)
        ),
        "position_reached_rad": (
            None
            if config.position_reached_rad is None
            else float(config.position_reached_rad)
        ),
        "tracking_error_limit_rad": (
            None
            if config.tracking_error_limit_rad is None
            else float(config.tracking_error_limit_rad)
        ),
        "stop_confirm_dq_rad_s": (
            None
            if config.stop_confirm_dq_rad_s is None
            else float(config.stop_confirm_dq_rad_s)
        ),
        "stop_latency_limit_s": (
            None
            if config.stop_latency_limit_s is None
            else float(config.stop_latency_limit_s)
        ),
        "publish_deadline_s": (
            None
            if config.publish_deadline_s is None
            else float(config.publish_deadline_s)
        ),
        "joint_signs": _echo_tuple(config.joint_signs),
        "joint_offsets_rad": _echo_tuple(config.joint_offsets_rad),
        "source_template_path": config.source_template_path,
        "source_template_sha256": config.source_template_sha256,
        "source_hardware_config_path": config.source_hardware_config_path,
        "source_hardware_config_sha256": config.source_hardware_config_sha256,
    }


def build_acceptance_summary(
    records: AcceptanceRecords,
    config: AcceptanceConfigView,
    evaluation: AcceptanceEvaluation,
    provenance: AcceptanceProvenance,
    *,
    artifacts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """装配验收摘要（普通可变 dict；集成层可追加 artifacts/写盘错误并降级）。

    Args:
        records: 验收证据快照。
        config: 验收配置视图。
        evaluation: 纯函数判定结果。
        provenance: 来源信息（UTC 时间/代码 SHA/SDK 身份/schema 版本）。
        artifacts: 产物文件名映射（写盘成功后由集成层传入；失败时为 None）。

    Returns:
        验收摘要字典，含 schema/records_format/attempt/config/provenance/
        evidence/checks/各指标与 artifacts。
    """
    events = records.sdk_events
    events_by_api: dict[str, int] = {}
    for row in events:
        events_by_api[row["api"]] = events_by_api.get(row["api"], 0) + 1
    error_events = [
        {
            "sequence": row["sequence"],
            "api": row["api"],
            "stage": row["stage"],
            "error_type": row["error_type"],
            "error_message": row["error_message"],
        }
        for row in events
        if row["outcome"] == "error"
    ]
    diagnostic = records.diagnostic
    return {
        "schema": _ACCEPTANCE_SUMMARY_SCHEMA,
        "records_format": R1D_RECORDS_FORMAT,
        "generated_at_utc": provenance.generated_at_utc,
        "verdict": evaluation.verdict,
        "reasons": list(evaluation.reasons),
        "attempt": {
            "attempt_id": records.attempt.attempt_id,
            "case": records.attempt.case,
            "side": records.attempt.side,
            "created_at_utc": records.attempt.created_at_utc,
        },
        "config": _acceptance_config_echo(config),
        "provenance": {
            "code_sha": provenance.code_sha,
            "code_sha_error": provenance.code_sha_error,
            "sdk_version": provenance.sdk_version,
            "schema_version": provenance.schema_version,
            "sdk_observation": {
                "evidence_available": bool(records.sdk_evidence_available),
                "events_total": len(events),
                "payloads_total": len(records.sdk_payloads),
                "observer_error_count": int(records.observer_error_count),
                "events_by_api": dict(sorted(events_by_api.items())),
            },
            # 追加字段：工作树脏/净、解释器与平台、实际安装依赖版本、证据来源类别。
            # 旧键（code_sha/code_sha_error/sdk_version/schema_version/sdk_observation）
            # 的名称与顺序保持不变，新键只追加在其后。
            "code_dirty": provenance.code_dirty,
            "code_dirty_error": provenance.code_dirty_error,
            "python_version": provenance.python_version,
            "platform_name": provenance.platform_name,
            "cyclonedds_version": provenance.cyclonedds_version,
            "installed_sdk_version": provenance.installed_sdk_version,
            "evidence_kind": provenance.evidence_kind,
            "sdk_identity_expected": provenance.sdk_identity_expected,
            # R1D-R04 追加：协议 manifest 溯源 + 驱动有效运行参数快照。
            # 同样只追加、不改动/删除上面的旧键。
            "protocol_manifest_path": provenance.protocol_manifest_path,
            "protocol_manifest_sha256": provenance.protocol_manifest_sha256,
            "protocol_manifest_error": provenance.protocol_manifest_error,
            "driver_parameters": (
                None
                if provenance.driver_parameters is None
                else dict(provenance.driver_parameters)
            ),
            "driver_parameters_error": provenance.driver_parameters_error,
        },
        "evidence": {
            "sdk_events": {
                "events_total": len(events),
                "payloads_total": len(records.sdk_payloads),
                "error_events": error_events,
                "events_by_api": dict(sorted(events_by_api.items())),
            },
            "project_side": {
                "samples": len(diagnostic.samples),
                "samples_ok": sum(
                    1 for row in diagnostic.samples if row.get("error") is None
                ),
                "send_calls": len(diagnostic.sends),
                "publish_records": len(diagnostic.publishes),
                "status_events": len(diagnostic.status_events),
                "shared_clock": bool(diagnostic.shared_clock),
                "full_state_available": bool(diagnostic.full_state_available),
                "frame_aligned": bool(diagnostic.frame_aligned),
                "completed_normally": bool(diagnostic.completed_normally),
                "aborted": bool(diagnostic.aborted),
                "aborted_reason": diagnostic.aborted_reason,
            },
        },
        "checks": dict(evaluation.checks),
        "publish_metrics": dict(evaluation.publish_metrics),
        "tracking_metrics": (
            None
            if evaluation.tracking_metrics is None
            else dict(evaluation.tracking_metrics)
        ),
        "stop": dict(evaluation.stop_metrics),
        "artifacts": None if artifacts is None else dict(artifacts),
    }


def write_acceptance_artifacts(
    output_dir: Path,
    records: AcceptanceRecords,
    *,
    send_code_names: Mapping[int, str],
) -> dict[str, str]:
    """写验收全部原始产物（项目侧四件套 + SDK 事件 CSV + payload NPZ）。

    Args:
        output_dir: 输出目录（尝试独立目录，已存在时由集成层拒绝；本函数
            仍按旧约定 ``exist_ok=True`` 创建）。
        records: 验收证据快照。
        send_code_names: 发送返回码 → 具名常量名（透传给旧写盘函数）。

    Returns:
        ``{"publish_csv", "samples_csv", "send_csv", "npz",
        "sdk_events_csv", "sdk_payloads_npz"}`` → 文件名。

    Raises:
        ValueError: 发送记录调用时间非法（任何 IO 之前统一拒绝）。
        OSError: 目录创建或任一文件打开/写入失败（异常向上抛，不吞错）。
    """
    # 与 write_raw_artifacts 共用同一校验入口，且先于本函数任何 IO。
    _validate_send_call_times(records.diagnostic)
    artifacts = write_raw_artifacts(
        output_dir, records.diagnostic, send_code_names=send_code_names
    )

    # 1) SDK 调用事件 CSV（标量明细以 JSON 列保存，保持列序冻结）
    with (output_dir / _SDK_EVENTS_CSV_NAME).open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(list(_SDK_EVENT_COLUMNS))
        for row in records.sdk_events:
            writer.writerow(
                [
                    row["sequence"],
                    row["api"],
                    row["stage"],
                    row["outcome"],
                    repr(float(row["called_at"])),
                    repr(float(row["returned_at"])),
                    "" if row["session_id"] is None else row["session_id"],
                    row["error_type"] or "",
                    row["error_message"] or "",
                    int(row["has_payload"]),
                    json.dumps(
                        dict(row["detail"]),
                        ensure_ascii=False,
                        sort_keys=True,
                        allow_nan=False,
                    ),
                ]
            )

    # 2) 发布 payload NPZ（大数组走二进制，避免实时循环同步写盘）
    payload_count = len(records.sdk_payloads)
    payload_arrays: dict[str, np.ndarray] = {
        "payload_sequence": np.asarray(
            [row["sequence"] for row in records.sdk_payloads], dtype=np.int64
        ),
    }
    for field, dtype in (
        ("q", np.float64),
        ("dq", np.float64),
        ("kp", np.float64),
        ("kd", np.float64),
        ("tau", np.float64),
        ("motor_mode", np.uint8),
    ):
        if payload_count == 0:
            payload_arrays[f"payload_{field}"] = np.zeros(
                (0, R1D_SLOT_COUNT), dtype=dtype
            )
        else:
            payload_arrays[f"payload_{field}"] = np.stack(
                [
                    np.asarray(row[field], dtype=dtype)  # type: ignore[literal-required]
                    for row in records.sdk_payloads
                ]
            )
    for field in ("mode_pr", "mode_machine", "crc"):
        # `field` 是循环变量，TypedDict 键不是字面量；这里逐个字段的取值
        # 与上方相同，用精确错误码抑制（不做全局 ignore）。
        payload_arrays[f"payload_{field}"] = np.asarray(
            [row[field] for row in records.sdk_payloads],  # type: ignore[literal-required]
            dtype=np.int64,
        )
    # np.savez 的 `allow_pickle` 是具名 bool 形参，`**dict[str, ndarray]`
    # 展开会被 mypy 误判为该形参类型冲突；显式声明为宽松映射后展开。
    keyword_arrays: dict[str, Any] = dict(payload_arrays)
    np.savez(output_dir / _SDK_PAYLOADS_NPZ_NAME, **keyword_arrays)

    artifacts["sdk_events_csv"] = _SDK_EVENTS_CSV_NAME
    artifacts["sdk_payloads_npz"] = _SDK_PAYLOADS_NPZ_NAME
    return artifacts


def write_acceptance_summary(
    output_dir: Path, summary: Mapping[str, Any]
) -> None:
    """写验收摘要 JSON（格式与旧诊断摘要一致，文件名不同）。

    Args:
        output_dir: 输出目录（已存在；不负责创建以外的语义）。
        summary: ``build_acceptance_summary`` 返回的摘要（可含集成层追加字段）。

    Raises:
        OSError: 文件打开/写入失败。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        dict(summary), ensure_ascii=False, indent=2, allow_nan=False
    )
    (output_dir / _ACCEPTANCE_SUMMARY_JSON_NAME).write_text(
        text + "\n", encoding="utf-8"
    )
