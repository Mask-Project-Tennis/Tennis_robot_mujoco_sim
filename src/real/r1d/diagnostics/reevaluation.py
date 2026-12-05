"""R1D 验收产物重评估（M6：只读已落盘产物，纯证据重算判定）。

本模块从 attempt 目录重建判定输入并重算 verdict/reasons/checks，**不**采信
summary 里的 verdict/reasons/checks：

- 序列证据（状态采样 / 发布记录 / 发送记录 / SDK 调用事件 / 发布 payload）
  只从 ``diagnostic_samples.csv``、``diagnostic_publish_records.csv``、
  ``diagnostic_send_log.csv``、``sdk_call_events.csv``、``sdk_publish_payloads.npz``
  重建；
- summary 只用于两类无法从序列产物还原的**元数据**：配置回显/attempt 身份，
  以及执行期语义（完成/中止/时基标记、停止请求信息、逐相
  ``evaluated_at_s``/``anchor_model`` 相位对齐元数据）。

字段不足（老 schema / 手工目录）时返回 ``verdict="unverifiable"`` 并说明原因，
绝不伪造 pass/fail。

为什么单独成模块：``evaluation`` 的 import 白名单由
``tests/test_r1d_diagnostic_evaluation.py`` 用 AST 精确冻结为纯标准库/NumPy/
``records``（无 I/O 入口）；本模块需要 ``csv``/``json``/``pathlib`` 与
``numpy.load`` 读产物，因此必须与纯判定层分离。判定逻辑本身仍与在线执行共用
``evaluation`` 中的同一份纯函数（单一实现，避免两套口径漂移）。
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_INTERNAL_FAILURE_REASON,
    _ACCEPTANCE_JOINT_TRACKING_CASES,
    _JOINT_TRACKING_WAVEFORM_CONTINUOUS,
    _JOINT_TRACKING_WAVEFORM_RAMP,
    _R1D_ARM_JOINT_COUNT,
    _build_joint_tracking_evidence,
    _evaluate_continuous_joint_window,
    _evaluate_joint_phase,
    _joint_ramp_phases,
    _joint_tracking_total_duration,
    _JointRampPhase,
    evaluate_acceptance,
)
from src.real.r1d.diagnostics.records import (
    R1D_RECORDS_FORMAT,
    AcceptanceAttemptIdentity,
    AcceptanceConfigView,
    AcceptanceEvaluation,
    PublishRecord,
    SampleRecord,
    SdkCallEventRecord,
    SdkPublishPayloadRecord,
    SendRecord,
    StopInfo,
    snapshot_acceptance_records,
    snapshot_records,
)

__all__ = ["evaluate_acceptance_artifacts"]

# ---------------------------------------------------------------------------
# 产物重评估（M6：只读已落盘产物，纯证据重算判定）
# ---------------------------------------------------------------------------
# 本节的唯一输入是 attempt 目录：判定所需的序列证据（状态采样 / 发布记录 /
# 发送记录 / SDK 调用事件 / 发布 payload）**只**从 CSV/NPZ 原始产物重建，不
# 采信 summary 里的 verdict/reasons/checks。summary 只用于读取两类无法从序列
# 产物还原的**元数据**：
#
#   1. 配置回显（``config``，与 template/hardware 回显一致）与 attempt 身份；
#   2. 执行期语义元数据：``evidence.project_side`` 的完成/中止/时基标记、
#      ``stop`` 的停止请求信息、以及 ``checks.joint_tracking`` 里的
#      ``started_at_s``/``anchor_model``（仅用于对齐相位窗口与增量口径，
#      逐相判定仍完全由发布/采样序列重算）。
#
# 字段不足（老 schema / 手工目录）时返回 ``verdict="unverifiable"``，绝不伪造
# pass/fail。

_ARTIFACT_SUMMARY_NAME = "r1d_acceptance_summary.json"
_ARTIFACT_SAMPLES_CSV = "diagnostic_samples.csv"
_ARTIFACT_PUBLISH_CSV = "diagnostic_publish_records.csv"
_ARTIFACT_SEND_CSV = "diagnostic_send_log.csv"
_ARTIFACT_SDK_EVENTS_CSV = "sdk_call_events.csv"
_ARTIFACT_SDK_PAYLOADS_NPZ = "sdk_publish_payloads.npz"

# 整机 35 槽布局（与 r1d_types.R1D_SLOT_COUNT 一致）；产物里 full_q/full_dq 的宽度。
_FULL_STATE_COUNT = 35

_UNVERIFIABLE_VERDICT = "unverifiable"

# 验收摘要 schema：重评估只接受该精确值（未知/缺失 → unverifiable）。
_ARTIFACT_SCHEMA = "r1d_acceptance_v1"

# 发送记录 CSV 的旧/新精确表头（列序冻结；精确相等才算匹配，混合列不算）。
_LEGACY_SEND_HEADER = ["step", "accepted_at", "code", "code_name"] + [
    f"target_model_{index}" for index in range(_R1D_ARM_JOINT_COUNT)
]
_V2_SEND_HEADER = [
    "step",
    "call_started_at",
    "call_returned_at",
    "code",
    "code_name",
] + [f"target_model_{index}" for index in range(_R1D_ARM_JOINT_COUNT)]

# 发送记录格式标记（summary 缺省=旧格式；显式 null/未知=不可验证）。
_LEGACY_SEND_FORMAT = "legacy_accepted_at"


class _ArtifactError(RuntimeError):
    """产物缺字段/格式不符，无法重建判定输入（显式不可验证，不伪造结论）。"""


def _artifact_path(attempt_dir: Path, name: str) -> Path:
    """返回产物路径；文件不存在时抛 ``_ArtifactError``。"""
    path = attempt_dir / name
    if not path.is_file():
        raise _ArtifactError(f"缺少产物文件：{name}")
    return path


def _read_artifact_csv_with_header(
    path: Path,
) -> tuple[list[str], list[dict[str, str]]]:
    """读取 CSV 产物并保留表头（空文件/无表头 → 显式不可验证）。

    旧 helper 只返回行列表，空 CSV 时表头信息丢失；发送记录格式判定必须
    精确比对完整表头（含“空 CSV 是否仍有合法表头”），因此在文件入口保留。
    零数据行但表头合法的 CSV 仍返回 ``(header, [])``。
    """
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = (
                []
                if reader.fieldnames is None
                else [str(name) for name in reader.fieldnames]
            )
            rows = [
                {str(key): ("" if value is None else value) for key, value in row.items()}
                for row in reader
            ]
    except OSError as exc:
        raise _ArtifactError(
            f"读取产物失败：{path.name}：{type(exc).__name__}: {exc}"
        ) from exc
    if not header:
        raise _ArtifactError(f"产物表头缺失：{path.name}")
    return header, rows


def _read_artifact_csv(path: Path) -> list[dict[str, str]]:
    """读取 CSV 产物为行字典列表（表头即列名）。"""
    return _read_artifact_csv_with_header(path)[1]


def _artifact_field(row: Mapping[str, str], key: str) -> str | None:
    """取 CSV 文本字段：空串视为 None。"""
    raw = row.get(key)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _artifact_float(row: Mapping[str, str], key: str) -> float | None:
    """取 CSV 浮点字段（空 → None，非法值 → ``_ArtifactError``）。"""
    raw = _artifact_field(row, key)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise _ArtifactError(f"字段 {key} 不是合法浮点数：{raw!r}") from exc


def _artifact_int(row: Mapping[str, str], key: str) -> int | None:
    """取 CSV 整数字段（空 → None，非法值 → ``_ArtifactError``）。"""
    raw = _artifact_field(row, key)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise _ArtifactError(f"字段 {key} 不是合法整数：{raw!r}") from exc


def _artifact_bool(row: Mapping[str, str], key: str) -> bool | None:
    """取 CSV 布尔字段（以 0/1 整数编码）。"""
    value = _artifact_int(row, key)
    return None if value is None else bool(value)


def _artifact_vector(
    row: Mapping[str, str], prefix: str, width: int
) -> np.ndarray | None:
    """取 CSV 向量列：任一列缺失/空视为整列不可得（None）。"""
    columns = [f"{prefix}{index}" for index in range(width)]
    if any(_artifact_field(row, column) is None for column in columns):
        return None
    try:
        return np.asarray(
            [float(str(row[column])) for column in columns], dtype=np.float64
        )
    except ValueError as exc:
        raise _ArtifactError(
            f"向量列 {prefix}*（宽度 {width}）含非法浮点数"
        ) from exc


def _artifact_sample_rows(rows: list[dict[str, str]]) -> tuple[SampleRecord, ...]:
    """把 ``diagnostic_samples.csv`` 行重建为 ``SampleRecord`` 快照。"""
    rebuilt: list[SampleRecord] = []
    for row in rows:
        t_value = _artifact_float(row, "t")
        if t_value is None:
            raise _ArtifactError("状态采样 CSV 缺少 t 列值，无法重建样本时刻")
        rebuilt.append(
            SampleRecord(
                t=t_value,
                q=_artifact_vector(row, "q_model_", _R1D_ARM_JOINT_COUNT),
                dq=_artifact_vector(row, "dq_model_", _R1D_ARM_JOINT_COUNT),
                full_q=_artifact_vector(row, "full_q_", _FULL_STATE_COUNT),
                full_dq=_artifact_vector(row, "full_dq_", _FULL_STATE_COUNT),
                received_at=_artifact_float(row, "received_at"),
                source_time=_artifact_float(row, "source_time"),
                sequence=_artifact_int(row, "sequence"),
                mode_machine=_artifact_int(row, "mode_machine"),
                error=_artifact_field(row, "error"),
                model_error=_artifact_field(row, "model_error"),
                full_error=_artifact_field(row, "full_error"),
            )
        )
    return tuple(rebuilt)


def _artifact_publish_rows(rows: list[dict[str, str]]) -> tuple[PublishRecord, ...]:
    """把 ``diagnostic_publish_records.csv`` 行重建为 ``PublishRecord`` 快照。"""
    rebuilt: list[PublishRecord] = []
    for row in rows:
        seq = _artifact_int(row, "seq")
        session_id = _artifact_int(row, "session_id")
        published_at = _artifact_float(row, "published_at")
        mode_machine = _artifact_int(row, "mode_machine")
        success = _artifact_bool(row, "success")
        if (
            seq is None
            or session_id is None
            or published_at is None
            or mode_machine is None
            or success is None
        ):
            raise _ArtifactError("发布记录 CSV 缺少必需列值，无法重建发布行")
        rebuilt.append(
            PublishRecord(
                seq=int(seq),
                session_id=int(session_id),
                kind=str(_artifact_field(row, "kind") or ""),
                published_at=float(published_at),
                q_sdk=_artifact_vector(row, "q_sdk_", _R1D_ARM_JOINT_COUNT),
                mode_machine=int(mode_machine),
                success=bool(success),
                error=_artifact_field(row, "error"),
            )
        )
    return tuple(rebuilt)


def _artifact_send_format(summary: Mapping[str, Any]) -> str:
    """判定发送记录格式：summary 缺省→旧格式；显式 v2→新格式；其余不可验证。"""
    if "records_format" not in summary:
        return _LEGACY_SEND_FORMAT
    value = summary.get("records_format")
    if value == R1D_RECORDS_FORMAT:
        return R1D_RECORDS_FORMAT
    if value is None:
        raise _ArtifactError(
            "summary.records_format 为显式 null，发送记录格式不可验证"
        )
    raise _ArtifactError(f"未知 records_format：{value!r}")


def _artifact_send_rows(
    header: Sequence[str],
    rows: list[dict[str, str]],
    *,
    records_format: str,
) -> tuple[SendRecord, ...]:
    """按已判定格式重建发送记录；表头必须与格式精确匹配（混合列拒绝）。

    旧格式（summary 无 ``records_format``）：必须完整匹配旧表头，逐行把
    ``accepted_at`` 局部核验为有限数值；归一化时把两个真实调用时间置 None
    （旧产物没有该事件，不能伪造），``accepted_at`` 原值仍保留在原 CSV/NPZ。

    新格式（``r1d_records_v2``）：必须完整匹配新表头，逐行要求
    ``call_started_at``/``call_returned_at`` 非空且有限，且返回不早于开始。
    """
    if records_format == _LEGACY_SEND_FORMAT:
        if list(header) != _LEGACY_SEND_HEADER:
            raise _ArtifactError(
                "summary 未声明 records_format，但发送记录 CSV 表头不是完整"
                f"旧格式（期望 {_LEGACY_SEND_HEADER}，实际 {list(header)}）"
            )
    elif records_format == R1D_RECORDS_FORMAT:
        if list(header) != _V2_SEND_HEADER:
            raise _ArtifactError(
                "records_format=r1d_records_v2 但发送记录 CSV 表头不匹配"
                f"（期望 {_V2_SEND_HEADER}，实际 {list(header)}）"
            )
    else:  # pragma: no cover - _artifact_send_format 已拒绝其他取值
        raise _ArtifactError(f"未知发送记录格式：{records_format!r}")

    rebuilt: list[SendRecord] = []
    for row in rows:
        step = _artifact_int(row, "step")
        code = _artifact_int(row, "code")
        target = _artifact_vector(row, "target_model_", _R1D_ARM_JOINT_COUNT)
        if step is None or code is None or target is None:
            raise _ArtifactError("发送记录 CSV 缺少必需列值，无法重建发送行")
        if records_format == _LEGACY_SEND_FORMAT:
            accepted_at = _artifact_float(row, "accepted_at")
            if accepted_at is None:
                raise _ArtifactError(
                    "旧格式发送记录缺少 accepted_at 列值，发送时刻不可验证"
                )
            if not math.isfinite(accepted_at):
                raise _ArtifactError(
                    f"旧格式发送记录 accepted_at={accepted_at!r} 非有限数值，"
                    "发送时刻不可验证"
                )
            rebuilt.append(
                SendRecord(
                    step=int(step),
                    call_started_at=None,
                    call_returned_at=None,
                    target=target,
                    code=int(code),
                )
            )
            continue
        started = _artifact_float(row, "call_started_at")
        returned = _artifact_float(row, "call_returned_at")
        if started is None or returned is None:
            raise _ArtifactError(
                "r1d_records_v2 发送记录缺少 call_started_at/call_returned_at，"
                "真实调用时刻不可验证"
            )
        if not math.isfinite(started) or not math.isfinite(returned):
            raise _ArtifactError(
                "r1d_records_v2 发送记录调用时间非有限数值，不可验证"
            )
        if returned < started:
            raise _ArtifactError(
                "r1d_records_v2 发送记录 call_returned_at 早于 call_started_at，"
                "不可验证"
            )
        rebuilt.append(
            SendRecord(
                step=int(step),
                call_started_at=float(started),
                call_returned_at=float(returned),
                target=target,
                code=int(code),
            )
        )
    return tuple(rebuilt)


def _artifact_sdk_event_rows(rows: list[dict[str, str]]) -> tuple[SdkCallEventRecord, ...]:
    """把 ``sdk_call_events.csv`` 行重建为 SDK 调用事件快照。"""
    rebuilt: list[SdkCallEventRecord] = []
    for row in rows:
        sequence = _artifact_int(row, "sequence")
        called_at = _artifact_float(row, "called_at")
        returned_at = _artifact_float(row, "returned_at")
        if sequence is None or called_at is None or returned_at is None:
            raise _ArtifactError("SDK 事件 CSV 缺少必需列值，无法重建事件行")
        detail_raw = _artifact_field(row, "detail_json")
        detail: dict[str, Any] = {}
        if detail_raw is not None:
            try:
                parsed = json.loads(detail_raw)
            except ValueError as exc:
                raise _ArtifactError("SDK 事件 detail_json 不是合法 JSON") from exc
            if not isinstance(parsed, dict):
                raise _ArtifactError("SDK 事件 detail_json 必须是 JSON 对象")
            detail = {str(key): value for key, value in parsed.items()}
        rebuilt.append(
            SdkCallEventRecord(
                sequence=int(sequence),
                api=str(_artifact_field(row, "api") or ""),
                stage=str(_artifact_field(row, "stage") or ""),
                outcome=str(_artifact_field(row, "outcome") or ""),
                called_at=float(called_at),
                returned_at=float(returned_at),
                session_id=_artifact_int(row, "session_id"),
                detail=detail,
                error_type=_artifact_field(row, "error_type"),
                error_message=_artifact_field(row, "error_message"),
                has_payload=bool(_artifact_bool(row, "has_payload") or False),
            )
        )
    return tuple(rebuilt)


def _artifact_sdk_payload_rows(path: Path) -> tuple[SdkPublishPayloadRecord, ...]:
    """从 ``sdk_publish_payloads.npz`` 重建发布 payload 快照（只读，禁止 pickle）。

    读取后先校验全部数组的首维行数一致（以 ``payload_sequence`` 为基准），并
    校验 q/dq/kp/kd/tau/motor_mode 的列为 35 槽；任一不符即抛
    ``_ArtifactError``（上层落为 unverifiable）。这样即使某个数组比序列少一
    行，也只是显式不可验证，不会按序列长度越界索引而泄漏 ``IndexError``。

    Args:
        path: ``sdk_publish_payloads.npz`` 路径。

    Returns:
        发布 payload 快照元组（行序与 ``payload_sequence`` 一致）。

    Raises:
        _ArtifactError: 文件不可读、缺键、行数不一致或槽位宽度不符。
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            sequence = np.asarray(data["payload_sequence"], dtype=np.int64)
            q = np.asarray(data["payload_q"], dtype=np.float64)
            dq = np.asarray(data["payload_dq"], dtype=np.float64)
            kp = np.asarray(data["payload_kp"], dtype=np.float64)
            kd = np.asarray(data["payload_kd"], dtype=np.float64)
            tau = np.asarray(data["payload_tau"], dtype=np.float64)
            motor_mode = np.asarray(data["payload_motor_mode"], dtype=np.uint8)
            mode_pr = np.asarray(data["payload_mode_pr"], dtype=np.int64)
            mode_machine = np.asarray(data["payload_mode_machine"], dtype=np.int64)
            crc = np.asarray(data["payload_crc"], dtype=np.int64)
    except (OSError, KeyError, ValueError) as exc:
        raise _ArtifactError(
            f"读取 SDK payload NPZ 失败：{type(exc).__name__}: {exc}"
        ) from exc
    count = int(sequence.size)
    if sequence.ndim != 1:
        raise _ArtifactError(
            "SDK payload NPZ 数组维度不合法："
            f"payload_sequence 应为 1 维，实际 {sequence.ndim} 维"
        )
    # 逐行状态数组：每行 35 槽（与整机状态布局一致）。
    per_row_arrays: dict[str, Any] = {
        "payload_q": q,
        "payload_dq": dq,
        "payload_kp": kp,
        "payload_kd": kd,
        "payload_tau": tau,
        "payload_motor_mode": motor_mode,
    }
    # 每行一个标量的数组：首维必须与序列等长。
    per_record_arrays: dict[str, Any] = {
        "payload_mode_pr": mode_pr,
        "payload_mode_machine": mode_machine,
        "payload_crc": crc,
    }
    for name, array in per_row_arrays.items():
        if array.ndim != 2 or int(array.shape[1]) != _FULL_STATE_COUNT:
            raise _ArtifactError(
                "SDK payload NPZ 数组形状不合法："
                f"{name} 应为 ({count}, {_FULL_STATE_COUNT})，"
                f"实际 {tuple(int(size) for size in array.shape)}"
            )
    for name, array in per_record_arrays.items():
        if array.ndim != 1:
            raise _ArtifactError(
                "SDK payload NPZ 数组形状不合法："
                f"{name} 应为 1 维（每记录一个标量），实际 {array.ndim} 维"
            )
    for name, array in (*per_row_arrays.items(), *per_record_arrays.items()):
        rows = int(array.shape[0])
        if rows != count:
            raise _ArtifactError(
                "SDK payload NPZ 数组行数不一致："
                f"payload_sequence={count}，{name}={rows}"
            )
    rebuilt: list[SdkPublishPayloadRecord] = []
    for index in range(count):
        rebuilt.append(
            SdkPublishPayloadRecord(
                sequence=int(sequence[index]),
                q=q[index],
                dq=dq[index],
                kp=kp[index],
                kd=kd[index],
                tau=tau[index],
                motor_mode=motor_mode[index],
                mode_pr=int(mode_pr[index]),
                mode_machine=int(mode_machine[index]),
                crc=int(crc[index]),
            )
        )
    return tuple(rebuilt)


class _ArtifactConfigView:
    """从 summary 的配置回显重建的只读配置视图（实现 ``AcceptanceConfigView``）。

    该视图只做“字段搬运 + 类型转换”，不含任何判定逻辑；判定仍由
    ``evaluate_acceptance`` 纯函数完成。
    """

    def __init__(self, echo: Mapping[str, Any]) -> None:
        self._echo = dict(echo)

    def _optional_float(self, key: str) -> float | None:
        value = self._echo.get(key)
        if value is None:
            return None
        return float(value)

    def _required_float(self, key: str) -> float:
        """读取必需数值字段；缺失即显式报不可重评估，不做默认代填。"""
        value = self._echo.get(key)
        if value is None:
            raise _ArtifactError(f"summary.config 缺少必需字段 {key}")
        return float(value)

    def _optional_tuple(self, key: str) -> tuple[Any, ...] | None:
        value = self._echo.get(key)
        if value is None:
            return None
        return tuple(value)

    @property
    def case(self) -> str:
        return str(self._echo.get("case", ""))

    @property
    def side(self) -> str:
        return str(self._echo.get("side", ""))

    @property
    def joint_names(self) -> tuple[str, ...]:
        value = self._echo.get("joint_names") or ()
        return tuple(str(item) for item in value)

    @property
    def control_period_s(self) -> float:
        return self._required_float("control_period_s")

    @property
    def duration_s(self) -> float:
        return self._required_float("duration_s")

    @property
    def sample_period_s(self) -> float:
        return self._required_float("sample_period_s")

    @property
    def motion_mode(self) -> str | None:
        value = self._echo.get("motion_mode")
        return None if value is None else str(value)

    @property
    def target_rad(self) -> tuple[float, ...] | None:
        value = self._optional_tuple("target_rad")
        return None if value is None else tuple(float(item) for item in value)

    @property
    def deltas_rad(self) -> tuple[float, ...] | None:
        value = self._optional_tuple("deltas_rad")
        return None if value is None else tuple(float(item) for item in value)

    @property
    def amplitude_rad(self) -> float | None:
        return self._optional_float("amplitude_rad")

    @property
    def frequency_hz(self) -> float | None:
        return self._optional_float("frequency_hz")

    @property
    def position_reached_rad(self) -> float | None:
        return self._optional_float("position_reached_rad")

    @property
    def tracking_error_limit_rad(self) -> float | None:
        return self._optional_float("tracking_error_limit_rad")

    @property
    def stop_confirm_dq_rad_s(self) -> float | None:
        return self._optional_float("stop_confirm_dq_rad_s")

    @property
    def stop_latency_limit_s(self) -> float | None:
        return self._optional_float("stop_latency_limit_s")

    @property
    def publish_deadline_s(self) -> float | None:
        return self._optional_float("publish_deadline_s")

    @property
    def joint_signs(self) -> tuple[int, ...] | None:
        value = self._optional_tuple("joint_signs")
        return None if value is None else tuple(int(item) for item in value)

    @property
    def joint_offsets_rad(self) -> tuple[float, ...] | None:
        value = self._optional_tuple("joint_offsets_rad")
        return None if value is None else tuple(float(item) for item in value)

    @property
    def source_template_path(self) -> str:
        value = self._echo.get("source_template_path")
        return "" if value is None else str(value)

    @property
    def source_template_sha256(self) -> str:
        value = self._echo.get("source_template_sha256")
        return "" if value is None else str(value)

    @property
    def source_hardware_config_path(self) -> str:
        value = self._echo.get("source_hardware_config_path")
        return "" if value is None else str(value)

    @property
    def source_hardware_config_sha256(self) -> str:
        value = self._echo.get("source_hardware_config_sha256")
        return "" if value is None else str(value)

    def expected_sample_count(self) -> int:
        """期望采样数（与 ``R1DAcceptanceConfig.expected_sample_count`` 同式）。"""
        return max(
            1,
            math.floor(
                self._required_float("duration_s")
                / self._required_float("sample_period_s")
            ),
        )


def _artifact_summary_projection(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    """取 summary 的 ``evidence.project_side`` 元数据（缺失即不可验证）。"""
    evidence = summary.get("evidence")
    if not isinstance(evidence, Mapping):
        raise _ArtifactError("summary 缺少 evidence 段，无法重建执行期元数据")
    project_side = evidence.get("project_side")
    if not isinstance(project_side, Mapping):
        raise _ArtifactError("summary 缺少 evidence.project_side 元数据")
    return project_side


def _artifact_flag(project_side: Mapping[str, Any], key: str) -> bool:
    """读取 project_side 的布尔元数据（缺失/非布尔即不可验证）。"""
    value = project_side.get(key)
    if not isinstance(value, bool):
        raise _ArtifactError(f"summary 缺少布尔元数据 evidence.project_side.{key}")
    return value


def _artifact_stop_info(summary: Mapping[str, Any]) -> StopInfo:
    """从 summary 的 ``stop`` 段取回停止证据（无原始产物可替代，显式标注）。"""
    stop = summary.get("stop")
    if not isinstance(stop, Mapping):
        raise _ArtifactError("summary 缺少 stop 段，无法重建停止证据")
    required = (
        "requested",
        "requested_at_s",
        "software_detected_at_s",
        "feedback_below_threshold_at_s",
        "stop_confirmed",
        "final_phase",
        "source",
    )
    missing = [key for key in required if key not in stop]
    if missing:
        raise _ArtifactError(f"summary.stop 缺少字段：{', '.join(missing)}")
    return StopInfo(
        requested=bool(stop["requested"]),
        requested_at_s=(
            None if stop["requested_at_s"] is None else float(stop["requested_at_s"])
        ),
        software_detected_at_s=(
            None
            if stop["software_detected_at_s"] is None
            else float(stop["software_detected_at_s"])
        ),
        feedback_below_threshold_at_s=(
            None
            if stop["feedback_below_threshold_at_s"] is None
            else float(stop["feedback_below_threshold_at_s"])
        ),
        stop_confirmed=stop["stop_confirmed"],
        final_phase=stop["final_phase"],
        source=stop["source"],
    )


_RowT = TypeVar("_RowT", bound=Mapping[str, Any])


def _phase_evidence_rows(
    rows: Sequence[_RowT],
    *,
    count: object,
    time_key: str,
    cutoff_s: float,
    strict: bool,
) -> list[_RowT]:
    """按在线判定记录的证据边界重建一相证据。

    GLM-003：在线判定时记录了“判定时刻已 drain 的发布/采样行数”，重评估优先
    按同一行数前缀切片，从而复现同一证据集（不依赖并发窗口里的时间戳竞争）；
    老 schema 没有该字段时退回按时间戳截断（保持旧行为）。
    """
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int):
            raise _ArtifactError(f"相位证据行数必须是整数，实际 {count!r}")
        if count < 0 or count > len(rows):
            raise _ArtifactError(
                f"相位证据行数 {count} 超出产物行数 {len(rows)}"
                "（产物疑被修改或来自不兼容写入顺序）"
            )
        return list(rows[:count])
    selected: list[_RowT] = []
    for row in rows:
        timestamp = row.get(time_key)
        if timestamp is None:
            continue
        value = float(np.asarray(timestamp, dtype=np.float64))
        if (value < cutoff_s) if strict else (value <= cutoff_s):
            selected.append(row)
    return selected


def _artifact_joint_tracking(
    config: AcceptanceConfigView,
    publishes: Sequence[PublishRecord],
    samples: Sequence[SampleRecord],
    *,
    execution_mode: str,
    started_at_s: float,
    anchor: np.ndarray,
    evaluated_at_s: float,
    phase_metadata: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """由发布/采样序列重算逐相证据（与在线执行共用同一份判定逻辑）。

    GLM-003：每个相位优先按在线判定时记录的“已见发布/采样行数”做前缀切片，
    重建与在线判定完全相同的证据集；老产物没有行数字段时才退回按
    ``phase_evaluated_at_s`` 时间戳截断（保持旧行为）。GLM-005：连续正弦
    （wave）走 ``_evaluate_continuous_joint_window`` 同一份纯判定。
    """
    # 停止帧发布（kind="stop"）不属于逐相运动目标：在线执行是在停止请求
    # 之前固化逐相证据的，必须排除才能与在线判定对齐。
    publishes = [row for row in publishes if row.get("kind") != "stop"]
    deltas = config.deltas_rad
    if deltas is None:
        raise _ArtifactError("配置回显缺少 deltas_rad，无法重建关节跟踪相位")
    indices = tuple(
        index for index, delta in enumerate(deltas) if float(delta) != 0.0
    )
    limit_rad = config.tracking_error_limit_rad
    if limit_rad is None:
        raise _ArtifactError("配置回显缺少 tracking_error_limit_rad")
    sample_horizon_s = 2.0 * float(config.sample_period_s)
    if config.motion_mode == "wave":
        return _artifact_continuous_joint_tracking(
            config,
            publishes,
            samples,
            started_at_s=started_at_s,
            anchor=anchor,
            evaluated_at_s=evaluated_at_s,
            phase_metadata=phase_metadata,
            selected_indices=indices,
            limit_rad=float(limit_rad),
            sample_horizon_s=sample_horizon_s,
        )
    phases = _joint_ramp_phases(config, indices, execution_mode)
    if not phases:
        raise _ArtifactError("配置回显的冻结增量全为零，无法重建关节跟踪相位")
    total_duration_s = _joint_tracking_total_duration(
        config, len(phases), execution_mode
    )
    phase_results: list[dict[str, Any]] = []
    if len(phase_metadata) > len(phases):
        raise _ArtifactError(
            "summary.checks.joint_tracking.phases 数 "
            f"{len(phase_metadata)} 多于重建相位数 {len(phases)}"
        )
    for order, phase in enumerate(phases):
        if order >= len(phase_metadata):
            # 在线执行在某个相位判定失败后中止（sequential 非末相），该相之后
            # 的相位没有判定记录，同样不再重建。
            break
        metadata = phase_metadata[order]
        phase_start_s = started_at_s + phase.start_ratio * total_duration_s
        phase_end_s = started_at_s + phase.end_ratio * total_duration_s
        phase_eval_at = float(metadata.get("evaluated_at_s") or 0.0)
        publish_count = metadata.get("evidence_publish_rows")
        sample_count = metadata.get("evidence_sample_rows")
        phase_publishes = _phase_evidence_rows(
            publishes,
            count=publish_count,
            time_key="published_at",
            cutoff_s=phase_eval_at,
            strict=True,
        )
        phase_samples = _phase_evidence_rows(
            samples,
            count=sample_count,
            time_key="received_at",
            cutoff_s=phase_eval_at,
            strict=False,
        )
        result_row, _phase_reasons = _evaluate_joint_phase(
            config,
            phase,
            anchor=anchor,
            publishes=phase_publishes,
            samples=phase_samples,
            phase_start_s=phase_start_s,
            phase_end_s=phase_end_s,
            total_duration_s=total_duration_s,
            sample_horizon_s=sample_horizon_s,
            limit_rad=float(limit_rad),
            evaluated_at_s=phase_eval_at,
            evidence_publish_rows=(
                int(publish_count)
                if isinstance(publish_count, int) and not isinstance(publish_count, bool)
                else None
            ),
            evidence_sample_rows=(
                int(sample_count)
                if isinstance(sample_count, int) and not isinstance(sample_count, bool)
                else None
            ),
        )
        phase_results.append(result_row)
        # 与在线执行一致：sequential 非末相判定失败即中止，后续关节未执行。
        if (
            execution_mode == "sequential"
            and order < len(phases) - 1
            and not bool(result_row.get("passed"))
        ):
            break
    return _build_joint_tracking_evidence(
        config,
        phases,
        execution_mode,
        phase_results,
        anchor=anchor,
        started_at_s=started_at_s,
        evaluated_at_s=evaluated_at_s,
        waveform=_JOINT_TRACKING_WAVEFORM_RAMP,
    )


def _artifact_continuous_joint_tracking(
    config: AcceptanceConfigView,
    publishes: Sequence[PublishRecord],
    samples: Sequence[SampleRecord],
    *,
    started_at_s: float,
    anchor: np.ndarray,
    evaluated_at_s: float,
    phase_metadata: Sequence[Mapping[str, Any]],
    selected_indices: tuple[int, ...],
    limit_rad: float,
    sample_horizon_s: float,
) -> dict[str, Any]:
    """重算单关节连续正弦（wave）证据（GLM-005；与在线共用纯判定）。"""
    if len(phase_metadata) != 1:
        raise _ArtifactError(
            "single_joint 的连续正弦应恰有 1 条相位判定记录，"
            f"实际 {len(phase_metadata)} 条"
        )
    if len(selected_indices) != 1:
        raise _ArtifactError(
            "single_joint 的连续正弦要求 deltas_rad 恰 1 个非零项，"
            f"实际 {len(selected_indices)} 个：{list(selected_indices)!r}"
        )
    amplitude = config.amplitude_rad
    frequency = config.frequency_hz
    if amplitude is None or frequency is None:
        raise _ArtifactError(
            "配置回显缺少 amplitude_rad/frequency_hz，无法重建连续正弦判定"
        )
    metadata = phase_metadata[0]
    phase_eval_at = float(metadata.get("evaluated_at_s") or 0.0)
    publish_count = metadata.get("evidence_publish_rows")
    sample_count = metadata.get("evidence_sample_rows")
    phase_publishes = _phase_evidence_rows(
        publishes,
        count=publish_count,
        time_key="published_at",
        cutoff_s=phase_eval_at,
        strict=True,
    )
    phase_samples = _phase_evidence_rows(
        samples,
        count=sample_count,
        time_key="received_at",
        cutoff_s=phase_eval_at,
        strict=False,
    )
    joint_index = int(selected_indices[0])
    joint_name = (
        config.joint_names[joint_index]
        if joint_index < len(config.joint_names)
        else f"joint_{joint_index}"
    )
    total_duration_s = float(config.duration_s)
    result_row, _phase_reasons = _evaluate_continuous_joint_window(
        config,
        joint_name=joint_name,
        joint_index=joint_index,
        anchor=anchor,
        publishes=phase_publishes,
        samples=phase_samples,
        phase_start_s=started_at_s,
        phase_end_s=started_at_s + total_duration_s,
        amplitude_rad=float(amplitude),
        frequency_hz=float(frequency),
        sample_horizon_s=sample_horizon_s,
        limit_rad=float(limit_rad),
        evaluated_at_s=phase_eval_at,
        evidence_publish_rows=(
            int(publish_count)
            if isinstance(publish_count, int) and not isinstance(publish_count, bool)
            else None
        ),
        evidence_sample_rows=(
            int(sample_count)
            if isinstance(sample_count, int) and not isinstance(sample_count, bool)
            else None
        ),
    )
    phase = _JointRampPhase(
        joint_name=joint_name,
        joint_index=joint_index,
        delta_rad=float(amplitude),
        start_ratio=0.0,
        end_ratio=1.0,
    )
    return _build_joint_tracking_evidence(
        config,
        [phase],
        "single",
        [result_row],
        anchor=anchor,
        started_at_s=started_at_s,
        evaluated_at_s=evaluated_at_s,
        waveform=_JOINT_TRACKING_WAVEFORM_CONTINUOUS,
    )


def _unverifiable_result(reason: str) -> dict[str, object]:
    """构造“不可验证”结果（显式说明原因，不伪造 pass/fail）。"""
    return {
        "verdict": _UNVERIFIABLE_VERDICT,
        "reasons": [reason],
        "checks": {},
        "matches_summary": False,
        "differences": [reason],
        "unverifiable": True,
        "tracking_metrics": None,
        "stop_metrics": None,
        "publish_metrics": None,
        "evidence_notes": [],
    }


def evaluate_acceptance_artifacts(attempt_dir: Path) -> dict[str, object]:
    """只读一次验收 attempt 的落盘产物，重算判定并与 summary 对账（M6）。

    判定输入中的序列证据只来自 CSV/NPZ 原始产物：
    ``diagnostic_samples.csv``、``diagnostic_publish_records.csv``、
    ``diagnostic_send_log.csv``、``sdk_call_events.csv``、
    ``sdk_publish_payloads.npz``；**不**使用 summary 的 verdict/reasons/checks
    作为结论，只是从 summary 读取无法由序列产物还原的元数据（配置回显、
    attempt 身份、执行期完成/中止标记、停止请求信息，以及关节跟踪的
    ``started_at_s``/``anchor_model`` 相位对齐元数据）。

    S3：只接受 ``schema="r1d_acceptance_v1"``；发送记录按 summary 的
    ``records_format`` 判定格式——缺省→完整旧表头（accepted_at，局部
    isfinite 校验后归一化两新时间为 None），``r1d_records_v2``→完整新表头
    （两个真实调用时间有限且返回不早于开始）；显式 null/未知值/混合列/
    缺列/空 CSV 表头一律 ``unverifiable``。旧发送时间原值保留在原 CSV/NPZ，
    结果顶层 ``evidence_notes`` 说明“精确采时事件未核实”，不改变
    verdict/checks/differences/matches_summary 口径，也不重写旧产物。

    Args:
        attempt_dir: 一次验收 attempt 的输出目录。

    Returns:
        ``{"verdict", "reasons", "checks", "matches_summary", "differences",
        "unverifiable", "tracking_metrics", "stop_metrics", "publish_metrics",
        "motion_executed", "nonexecution_evidence", "evidence_notes"}``。
        重建所需字段不足（老 schema / 手工目录）时 ``verdict="unverifiable"``
        且 ``unverifiable=True``，绝不伪造结论。``motion_executed`` 为 False 时
        表示已核验“明确未执行运动”（``nonexecution_evidence`` 给出证据计数），
        其余为 None（不推断）。
    """
    if not isinstance(attempt_dir, Path):
        raise TypeError("attempt_dir 必须是 pathlib.Path")
    if not attempt_dir.is_dir():
        return _unverifiable_result(f"attempt 目录不存在：{attempt_dir}")
    summary_path = attempt_dir / _ARTIFACT_SUMMARY_NAME
    if not summary_path.is_file():
        return _unverifiable_result(f"缺少验收摘要：{_ARTIFACT_SUMMARY_NAME}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _unverifiable_result(
            f"读取验收摘要失败：{type(exc).__name__}: {exc}"
        )
    if not isinstance(summary, Mapping):
        return _unverifiable_result("验收摘要不是 JSON 对象")
    schema = summary.get("schema")
    if schema != _ARTIFACT_SCHEMA:
        return _unverifiable_result(
            f"未知验收摘要 schema：{schema!r}（只接受 {_ARTIFACT_SCHEMA}）"
        )
    evidence_notes: list[str] = []

    try:
        config = _ArtifactConfigView(_require_mapping(summary, "config"))
        attempt = _artifact_attempt(summary)
        project_side = _artifact_summary_projection(summary)
        completed_normally = _artifact_flag(project_side, "completed_normally")
        aborted = _artifact_flag(project_side, "aborted")
        aborted_reason = project_side.get("aborted_reason")
        if aborted and not isinstance(aborted_reason, str):
            raise _ArtifactError("summary 标记 aborted 但缺少 aborted_reason")
        shared_clock = _artifact_flag(project_side, "shared_clock")
        full_state_available = _artifact_flag(project_side, "full_state_available")
        frame_aligned = _artifact_flag(project_side, "frame_aligned")
        stop_info = _artifact_stop_info(summary)

        sample_rows = _read_artifact_csv(
            _artifact_path(attempt_dir, _ARTIFACT_SAMPLES_CSV)
        )
        publish_rows = _read_artifact_csv(
            _artifact_path(attempt_dir, _ARTIFACT_PUBLISH_CSV)
        )
        send_header, send_rows = _read_artifact_csv_with_header(
            _artifact_path(attempt_dir, _ARTIFACT_SEND_CSV)
        )
        sdk_event_rows = _read_artifact_csv(
            _artifact_path(attempt_dir, _ARTIFACT_SDK_EVENTS_CSV)
        )
        payload_rows = _artifact_sdk_payload_rows(
            _artifact_path(attempt_dir, _ARTIFACT_SDK_PAYLOADS_NPZ)
        )
        samples = _artifact_sample_rows(sample_rows)
        publishes = _artifact_publish_rows(publish_rows)
        send_format = _artifact_send_format(summary)
        sends = _artifact_send_rows(
            send_header, send_rows, records_format=send_format
        )
        if send_format == _LEGACY_SEND_FORMAT:
            evidence_notes.append(
                "发送记录为旧格式（accepted_at）：accepted_at 原值保留在原始"
                "文件中；其精确采时事件未由本次重评核实，不解释为驱动接受"
                "时间，也不据此补造调用开始或返回时间。归一化后 "
                "call_started_at/call_returned_at=None，不据此计算调用延迟。"
            )
        sdk_events = _artifact_sdk_event_rows(sdk_event_rows)

        sdk_observation = _require_mapping(
            _require_mapping(summary, "provenance"), "sdk_observation"
        )
        sdk_evidence_available = bool(
            sdk_observation.get("evidence_available", False)
        )
        observer_error_count = int(sdk_observation.get("observer_error_count") or 0)

        rebuild = _artifact_joint_tracking_from_summary(
            summary, config, publishes, samples, sends, sdk_events, payload_rows
        )
        joint_tracking = rebuild.joint_tracking
        motion_executed = rebuild.motion_executed
        nonexecution_evidence = rebuild.nonexecution_evidence
        if motion_executed is None:
            # 未见“未执行运动”的核验结论时，只在有成功 active 发布这一正面
            # 证据时声称运动已执行；其余情况保持 None（不推断）。
            motion_executed = (
                True
                if any(
                    record["success"] and record["kind"] == "active"
                    for record in publishes
                )
                else None
            )

        # 执行期原因（连接/锚定/激活/发送/停止请求等）没有独立产物，只有
        # summary.reasons 里的一段前缀；用“按同口径重算的评估原因必须是其
        # 后缀”这一可验证条件把它剥离出来，再去掉重算原因得到执行期原因。
        probe = _artifact_evaluate(
            attempt=attempt,
            samples=samples,
            sends=sends,
            publishes=publishes,
            sdk_events=sdk_events,
            payloads=payload_rows,
            stop_info=stop_info,
            executor_reasons=(),
            sdk_evidence_available=sdk_evidence_available,
            observer_error_count=observer_error_count,
            completed_normally=completed_normally,
            aborted=aborted,
            aborted_reason=aborted_reason if aborted else None,
            shared_clock=shared_clock,
            full_state_available=full_state_available,
            frame_aligned=frame_aligned,
            config=config,
            joint_tracking=joint_tracking,
        )
        summary_reasons = [
            str(item) for item in (summary.get("reasons") or [])
        ]
        # 兜底原因由 evaluate_acceptance 在“无原因却未正常完成”时生成，属于
        # 重算阶段产物而非 summary 中的评估原因，剥离时先排除。
        probe_reasons = [
            str(item)
            for item in probe.reasons
            if item != _ACCEPTANCE_INTERNAL_FAILURE_REASON
        ]
        executor_reasons, recover_error = _strip_eval_reasons(
            summary_reasons, probe_reasons, aborted=aborted
        )
        differences: list[str] = []
        if recover_error is not None:
            differences.append(f"无法从 summary 剥离执行期原因：{recover_error}")
            executor_reasons = []
        evaluation = _artifact_evaluate(
            attempt=attempt,
            samples=samples,
            sends=sends,
            publishes=publishes,
            sdk_events=sdk_events,
            payloads=payload_rows,
            stop_info=stop_info,
            executor_reasons=tuple(executor_reasons or ()),
            sdk_evidence_available=sdk_evidence_available,
            observer_error_count=observer_error_count,
            completed_normally=completed_normally,
            aborted=aborted,
            aborted_reason=aborted_reason if aborted else None,
            shared_clock=shared_clock,
            full_state_available=full_state_available,
            frame_aligned=frame_aligned,
            config=config,
            joint_tracking=joint_tracking,
        )
    except _ArtifactError as exc:
        return _unverifiable_result(f"产物不足以重建判定输入：{exc}")

    summary_verdict = summary.get("verdict")
    summary_checks = summary.get("checks")
    if summary_verdict != evaluation.verdict:
        differences.append(
            f"verdict 不一致：summary={summary_verdict!r} 重算={evaluation.verdict!r}"
        )
    if summary_reasons != list(evaluation.reasons):
        differences.append(
            "reasons 不一致："
            f"summary={summary_reasons} 重算={list(evaluation.reasons)}"
        )
    if not isinstance(summary_checks, Mapping):
        differences.append("summary 缺少 checks 段")
    else:
        rebuilt_checks = dict(evaluation.checks)
        for key in sorted(set(summary_checks) | set(rebuilt_checks)):
            if summary_checks.get(key) != rebuilt_checks.get(key):
                differences.append(f"checks.{key} 不一致")
    return {
        "verdict": evaluation.verdict,
        "reasons": list(evaluation.reasons),
        "checks": dict(evaluation.checks),
        "matches_summary": not differences,
        "differences": differences,
        "unverifiable": False,
        "tracking_metrics": evaluation.tracking_metrics,
        "stop_metrics": evaluation.stop_metrics,
        "publish_metrics": evaluation.publish_metrics,
        # C2-SP03：append-only 记录“明确未执行运动”的证据结论（不新增/不改
        # checks 键集合，不影响既有判定与 matches_summary 口径）。
        "motion_executed": motion_executed,
        "nonexecution_evidence": nonexecution_evidence,
        # S3：格式/归因说明（旧格式时非空；不改变 verdict/checks 口径）。
        "evidence_notes": evidence_notes,
    }


def _require_mapping(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """取嵌套 mapping 字段；缺失/类型不符时抛 ``_ArtifactError``。"""
    value = mapping.get(key)
    if not isinstance(value, Mapping):
        raise _ArtifactError(f"summary 缺少对象字段：{key}")
    return value


def _artifact_attempt(summary: Mapping[str, Any]) -> AcceptanceAttemptIdentity:
    """从 summary 的 ``attempt`` 段重建尝试身份。"""
    echo = _require_mapping(summary, "attempt")
    fields: dict[str, str] = {}
    for key in ("attempt_id", "case", "side", "created_at_utc"):
        value = echo.get(key)
        if not isinstance(value, str) or not value:
            raise _ArtifactError(f"summary.attempt 缺少非空字段：{key}")
        fields[key] = value
    return AcceptanceAttemptIdentity(
        attempt_id=fields["attempt_id"],
        case=fields["case"],
        side=fields["side"],
        created_at_utc=fields["created_at_utc"],
    )


@dataclass(frozen=True)
class _JointTrackingRebuild:
    """关节跟踪重建结果（含“明确未执行运动”的显式证据）。

    Attributes:
        joint_tracking: 由 summary 相位元数据 + 产物序列重建的逐相证据；None
            表示本次尝试没有可重建的相位证据。
        motion_executed: 运动是否执行的**证据结论**：False 表示已核验“明确未
            执行运动”（可用于把运动前失败重建为 fail）；None 表示本层无法判定
            （不声称执行与否，也绝不据此伪造相位或起点）。
        nonexecution_evidence: 判定 ``motion_executed=False`` 时核验到的证据
            计数（send_rows/active_publishes/stop_publishes/
            publisher_write_ok_events/publish_rows）；其他情况为 None。
    """

    joint_tracking: dict[str, Any] | None
    motion_executed: bool | None
    nonexecution_evidence: dict[str, int] | None


def _artifact_nonexecution_evidence(
    summary: Mapping[str, Any],
    publishes: Sequence[PublishRecord],
    sends: Sequence[SendRecord],
    sdk_events: Sequence[SdkCallEventRecord],
    samples: Sequence[SampleRecord],
    payloads: Sequence[SdkPublishPayloadRecord],
) -> dict[str, int] | None:
    """核验“本次尝试明确未执行运动”的可验证证据（C2-SP03 + C3-SP01）。

    真实产生的运动前失败（例如整轨迹预检拒绝）没有任何运动指令：send 日志为
    空、没有 ``kind == "active"`` 的发布行；只有进入 ACTIVE 后统一请求的**停止
    帧**发布及其 ``publisher_write`` 事件（停止帧是安全发布，不是运动指令）。

    仅当下列条件**全部**成立时返回证据计数，否则返回 None（调用方按“字段不足”
    处理为 unverifiable，绝不据此重建判定）：

    1. ``summary`` 的在线 verdict 为 ``fail``（不是 pass/aborted）；
    2. **重建计数与 summary 自记计数逐项相等**（C3-SP01）：样本、send、发布、
       SDK 事件、payload 五类序列的行数，以及重建出的 ``publisher_write`` 事件
       数，必须分别等于 ``summary.evidence.project_side`` 的 ``samples``/
       ``send_calls``/``publish_records`` 与 ``summary.evidence.sdk_events`` 的
       ``events_total``/``payloads_total``/``events_by_api.publisher_write``。
       日志被截断/丢失而 summary 仍记录有行时两者不等，本条件不成立：不能把
       “没有记录”当成“没有发生”。summary 缺这些计数字段时也返回 None（不
       伪造默认值）；
    3. 无任何 ``kind == "active"`` 的发布行（成功或失败都算运动指令证据）；
    4. send 日志为空（没有任何关节命令被接受）；
    5. ``publisher_write`` 且 ``outcome == "ok"`` 的 SDK 事件数恰好等于成功的
       ``stop`` 发布行数：每条成功的发布写都能被已记录的停止帧解释，不存在
       “写成功却没有对应停止帧”的隐藏运动发布。

    Note:
        任务书字面条件“无 outcome=='ok' 的 publisher_write SDK 事件”与真实
        预检失败产物冲突——真实产物仍含 1 条停止帧 ``publisher_write`` ok 事件。
        因此这里改为“ok 事件全部可由停止帧解释（计数相等）”：仍能拒绝运动后
        证据缺失/篡改（出现 active 发布行或无法解释的写事件即判不成立），且不
        伪造相位或起点。

    Args:
        summary: attempt 摘要（只读取 verdict 与自记计数，不采信其判定结论）。
        publishes: 发布记录序列。
        sends: 发送记录序列。
        sdk_events: SDK 调用事件序列。
        samples: 状态采样记录序列（C3-SP01 计数交叉核对用）。
        payloads: 发布 payload 快照序列（C3-SP01 计数交叉核对用）。

    Returns:
        证据计数字典（含 ``send_rows``/``active_publishes``/
        ``publisher_write_ok_events`` 与 summary 自记计数等）；条件不成立时 None。
    """
    if summary.get("verdict") != "fail":
        return None
    evidence = summary.get("evidence")
    project_side = evidence.get("project_side") if isinstance(evidence, Mapping) else None
    sdk_summary = evidence.get("sdk_events") if isinstance(evidence, Mapping) else None
    if not isinstance(project_side, Mapping) or not isinstance(sdk_summary, Mapping):
        return None
    events_by_api = sdk_summary.get("events_by_api")
    if not isinstance(events_by_api, Mapping):
        return None
    raw_recorded: dict[str, Any] = {
        "samples": project_side.get("samples"),
        "send_calls": project_side.get("send_calls"),
        "publish_records": project_side.get("publish_records"),
        "events_total": sdk_summary.get("events_total"),
        "payloads_total": sdk_summary.get("payloads_total"),
        "publisher_write_events": events_by_api.get("publisher_write"),
    }
    recorded_counts: dict[str, int] = {}
    for name, raw_value in raw_recorded.items():
        if not isinstance(raw_value, int) or isinstance(raw_value, bool):
            return None
        recorded_counts[name] = raw_value
    rebuilt_counts: dict[str, int] = {
        "samples": len(samples),
        "send_calls": len(sends),
        "publish_records": len(publishes),
        "events_total": len(sdk_events),
        "payloads_total": len(payloads),
        "publisher_write_events": sum(
            1 for event in sdk_events if event["api"] == "publisher_write"
        ),
    }
    for name, rebuilt in rebuilt_counts.items():
        if rebuilt != recorded_counts[name]:
            return None
    active_publishes = sum(
        1 for record in publishes if record["kind"] == "active"
    )
    if active_publishes:
        return None
    if sends:
        return None
    successful_stop_publishes = sum(
        1
        for record in publishes
        if record["kind"] == "stop" and record["success"]
    )
    publisher_write_ok_events = sum(
        1
        for event in sdk_events
        if event["api"] == "publisher_write" and event["outcome"] == "ok"
    )
    if publisher_write_ok_events != successful_stop_publishes:
        return None
    return {
        "publish_rows": len(publishes),
        "send_rows": len(sends),
        "active_publishes": 0,
        "stop_publishes": successful_stop_publishes,
        "publisher_write_ok_events": publisher_write_ok_events,
        "sample_rows": len(samples),
        "payload_rows": len(payloads),
        "summary_samples": recorded_counts["samples"],
        "summary_send_calls": recorded_counts["send_calls"],
        "summary_publish_records": recorded_counts["publish_records"],
        "summary_events_total": recorded_counts["events_total"],
        "summary_payloads_total": recorded_counts["payloads_total"],
        "summary_publisher_write_events": recorded_counts["publisher_write_events"],
    }


def _artifact_joint_tracking_from_summary(
    summary: Mapping[str, Any],
    config: AcceptanceConfigView,
    publishes: Sequence[PublishRecord],
    samples: Sequence[SampleRecord],
    sends: Sequence[SendRecord],
    sdk_events: Sequence[SdkCallEventRecord],
    payloads: Sequence[SdkPublishPayloadRecord],
) -> _JointTrackingRebuild:
    """重建关节跟踪证据：序列判定重算，仅相位对齐元数据取自 summary。

    单/多关节用例缺少 ``checks.joint_tracking`` 时（C2-SP03），先核验“明确未
    执行运动”的序列证据（见 ``_artifact_nonexecution_evidence``）：核验成立
    则返回 ``joint_tracking=None``，由 ``evaluate_acceptance`` 以“缺少关节跟踪
    证据”重建 fail 与 checks；核验不成立（有运动后证据/verdict 非 fail/产物
    字段不足/自记计数与重建计数不一致）仍抛 ``_ArtifactError``，由上层落为
    unverifiable。

    Args:
        summary: attempt 摘要（只读取 verdict 与相位对齐元数据）。
        config: 产物回显配置视图。
        publishes: 发布记录序列。
        samples: 采样记录序列。
        sends: 发送记录序列（C2-SP03 未执行运动核验用）。
        sdk_events: SDK 调用事件序列（C2-SP03 未执行运动核验用）。
        payloads: 发布 payload 快照序列（C3-SP01 计数交叉核对用）。

    Returns:
        重建结果（``_JointTrackingRebuild``）。

    Raises:
        _ArtifactError: summary 字段不足/类型不符，或缺少相位证据且无法证明
            运动未执行。
    """
    if config.case not in _ACCEPTANCE_JOINT_TRACKING_CASES:
        return _JointTrackingRebuild(
            joint_tracking=None,
            motion_executed=None,
            nonexecution_evidence=None,
        )
    checks = summary.get("checks")
    if not isinstance(checks, Mapping):
        raise _ArtifactError("summary 缺少 checks 段，无法读取相位对齐元数据")
    evidence = checks.get("joint_tracking")
    if not isinstance(evidence, Mapping):
        # 缺少相位证据：只有“明确未执行运动”才允许重建（fail + checks），
        # 否则按字段不足处理为 unverifiable（不伪造相位/起点）。
        nonexecution = _artifact_nonexecution_evidence(
            summary, publishes, sends, sdk_events, samples, payloads
        )
        if nonexecution is not None:
            return _JointTrackingRebuild(
                joint_tracking=None,
                motion_executed=False,
                nonexecution_evidence=nonexecution,
            )
        raise _ArtifactError(
            "summary.checks 缺少 joint_tracking 段，无法重建逐相判定"
        )
    execution_mode = evidence.get("execution_mode")
    started_at_s = evidence.get("started_at_s")
    evaluated_at_s = evidence.get("evaluated_at_s")
    anchor_raw = evidence.get("anchor_model")
    if not isinstance(execution_mode, str) or not isinstance(
        started_at_s, (int, float)
    ):
        raise _ArtifactError(
            "summary.checks.joint_tracking 缺少 started_at_s/execution_mode，"
            "无法对齐相位窗口（旧 schema 不可重评估）"
        )
    if not isinstance(evaluated_at_s, (int, float)):
        raise _ArtifactError(
            "summary.checks.joint_tracking 缺少 evaluated_at_s，"
            "无法截断逐相判定证据窗口（旧 schema 不可重评估）"
        )
    phase_rows = evidence.get("phases")
    if not isinstance(phase_rows, Sequence) or isinstance(phase_rows, (str, bytes)):
        raise _ArtifactError("summary.checks.joint_tracking 缺少 phases 段")
    phase_metadata: list[dict[str, Any]] = []
    for row in phase_rows:
        item = row.get("evaluated_at_s") if isinstance(row, Mapping) else None
        if not isinstance(item, (int, float)):
            raise _ArtifactError(
                "summary.checks.joint_tracking.phases 缺少 evaluated_at_s，"
                "无法逐相截断证据窗口（旧 schema 不可重评估）"
            )
        metadata: dict[str, Any] = {"evaluated_at_s": float(item)}
        if isinstance(row, Mapping):
            for key in ("evidence_publish_rows", "evidence_sample_rows"):
                value = row.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    metadata[key] = int(value)
            waveform = row.get("waveform")
            if isinstance(waveform, str):
                metadata["waveform"] = waveform
        phase_metadata.append(metadata)
    if not isinstance(anchor_raw, (list, tuple)) or len(anchor_raw) != _R1D_ARM_JOINT_COUNT:
        raise _ArtifactError(
            "summary.checks.joint_tracking 缺少 anchor_model（7 维），"
            "无法重建目标覆盖口径"
        )
    anchor = np.asarray([float(item) for item in anchor_raw], dtype=np.float64)
    return _JointTrackingRebuild(
        joint_tracking=_artifact_joint_tracking(
            config,
            publishes,
            samples,
            execution_mode=execution_mode,
            started_at_s=float(started_at_s),
            anchor=anchor,
            evaluated_at_s=float(evaluated_at_s),
            phase_metadata=tuple(phase_metadata),
        ),
        motion_executed=None,
        nonexecution_evidence=None,
    )


def _strip_eval_reasons(
    summary_reasons: list[str], eval_reasons: list[str], *, aborted: bool
) -> tuple[list[str] | None, str | None]:
    """从 summary 原因里剥离“按同口径重算的评估原因”，返回执行期原因前缀。

    在线判定顺序保证：``summary.reasons = [执行期原因...] + [评估原因...]``
    （``aborted`` 时最前面再插一条 ``中止：...``）。因此当且仅当重算出的评估
    原因恰好是 summary 原因的**后缀**时，前缀就是执行期原因；否则说明 summary
    与产物不一致，返回错误而不是猜。
    """
    if aborted:
        return (list(summary_reasons[1:]), None) if summary_reasons else (
            [],
            None,
        )
    if not eval_reasons:
        return list(summary_reasons), None
    if len(summary_reasons) < len(eval_reasons):
        return [], (
            f"summary 原因数 {len(summary_reasons)} 少于重算评估原因数 "
            f"{len(eval_reasons)}（产物疑被修改）"
        )
    tail = summary_reasons[-len(eval_reasons):]
    if tail != eval_reasons:
        return [], (
            f"summary 末尾原因与重算评估原因不一致：{tail} != {eval_reasons}"
            "（产物疑被修改）"
        )
    return summary_reasons[: -len(eval_reasons)], None


def _artifact_evaluate(
    *,
    attempt: AcceptanceAttemptIdentity,
    samples: Sequence[SampleRecord],
    sends: Sequence[SendRecord],
    publishes: Sequence[PublishRecord],
    sdk_events: Sequence[SdkCallEventRecord],
    payloads: Sequence[SdkPublishPayloadRecord],
    stop_info: StopInfo,
    executor_reasons: Sequence[str],
    sdk_evidence_available: bool,
    observer_error_count: int,
    completed_normally: bool,
    aborted: bool,
    aborted_reason: str | None,
    shared_clock: bool,
    full_state_available: bool,
    frame_aligned: bool,
    config: AcceptanceConfigView,
    joint_tracking: dict[str, Any] | None,
) -> AcceptanceEvaluation:
    """用重建出的证据快照跑一次纯函数判定（唯一判定入口）。"""
    diagnostic = snapshot_records(
        samples=samples,
        sends=sends,
        publishes=publishes,
        # 状态事件没有独立产物，且不参与判定口径（checks 不读取它），
        # 这里显式重建为空序列而不是从 summary 伪造。
        status_events=(),
        stop_info=stop_info,
        reasons=executor_reasons,
        notes=(),
        aborted=aborted,
        aborted_reason=aborted_reason,
        completed_normally=completed_normally,
        shared_clock=shared_clock,
        full_state_available=full_state_available,
        frame_aligned=frame_aligned,
    )
    records = snapshot_acceptance_records(
        attempt=attempt,
        diagnostic=diagnostic,
        sdk_events=sdk_events,
        sdk_payloads=payloads,
        observer_error_count=observer_error_count,
        sdk_evidence_available=sdk_evidence_available,
    )
    return evaluate_acceptance(records, config, joint_tracking=joint_tracking)
