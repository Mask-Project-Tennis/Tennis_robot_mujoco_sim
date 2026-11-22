"""R1D 诊断摘要装配与原始产物写盘（纯数据 → 文件，不含驱动/时钟/Git）。

依赖方向：``records ← writing``（另只引用纯数据层 ``r1d_types`` 的槽位数
常量）。本模块不 import 旧诊断模块
``src.real.r1d_diagnostics``、驱动/SDK、时钟（``time``/``datetime``）、
Git 或 ``subprocess``，也不访问网络——输出目录、UTC 时间戳与代码 SHA
全部由调用方注入（``DiagnosticProvenance``），因此同一输入写出的字节完全
相同，可离线做契约测试。

产物格式（字段顺序、列序、dtype、NaN/哨兵语义）以旧实现
``src/real/r1d_diagnostics.py`` 的 ``_config_echo`` / ``_write_artifacts`` /
``finalize``（基点 0076b9f）为唯一对照，迁移时逐字节保持兼容。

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

from src.real.diagnostics.records import (
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticProvenance,
    DiagnosticRecords,
)
from src.real.r1d_types import R1D_SLOT_COUNT

# 3 个 CSV 与 1 个 NPZ 的固定文件名（返回给调用方并写入 summary.artifacts）
_PUBLISH_CSV_NAME = "diagnostic_publish_records.csv"
_SAMPLES_CSV_NAME = "diagnostic_samples.csv"
_SEND_CSV_NAME = "diagnostic_send_log.csv"
_NPZ_NAME = "diagnostic_raw.npz"
_SUMMARY_JSON_NAME = "diagnostic_summary.json"
# R1-A7-D 单臂关节数（模型序 7 列格式契约；与
# src.real.r1d_config._ARM_JOINT_COUNT 一致——本写盘模块只依赖纯数据层，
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
    summary 完全一致；``artifacts`` 与实际写盘由调用方在本函数之外追加。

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
        OSError: 目录创建或任一文件打开/写入失败（异常向上抛，不吞错）。
    """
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
            ["step", "accepted_at", "code", "code_name"]
            + [f"target_model_{index}" for index in range(_ARM_JOINT_COUNT)]
        )
        for send_row in records.sends:
            writer.writerow(
                [
                    send_row["step"],
                    repr(send_row["accepted_at"]),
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
        send_step=np.asarray(
            [send_row["step"] for send_row in records.sends], dtype=np.int64
        ),
        send_accepted_at=np.asarray(
            [send_row["accepted_at"] for send_row in records.sends], dtype=np.float64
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
