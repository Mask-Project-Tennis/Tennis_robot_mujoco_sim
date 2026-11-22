"""证据 JSON 侧的标量/非有限浮点/事件/指标编解码与 canonical 记录摘要。

纯数据变换：不含文件 I/O，也不 import 评分模块；``_record_digest`` 的
canonical JSON 字节合同由本模块唯一持有。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from datetime import datetime, timezone
from typing import Any

import numpy as np

from scripts.exp.r1d_tuning_schema import sha256_payload
from scripts.exp.tuning_evidence.constants import (
    _NONFINITE_KEY,
    _NONFINITE_LABELS,
    RUN_METRIC_KEYS,
)
from scripts.exp.tuning_evidence.errors import EvidenceIntegrityError
from src.sim.episode.assessment.records import ContactEvidence, RecoveryOutcome

# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _utc_now_text() -> str:
    """当前 UTC 时间（秒级、``Z`` 后缀）文本。"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _encode_nonfinite_float(value: float, *, field: str) -> float | dict[str, str]:
    """把浮点编码为 JSON 安全值：NaN/±Inf 使用版本标签。"""
    number = float(value)
    if math.isnan(number):
        return {_NONFINITE_KEY: "nan"}
    if math.isinf(number):
        return {_NONFINITE_KEY: "+inf" if number > 0 else "-inf"}
    return number


def _encode_optional_nonfinite_float(
    value: float | None, *, field: str
) -> float | dict[str, str] | None:
    """可选浮点编码：``None`` 保持 JSON ``null``，与 NaN 严格区分。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{field} 必须是浮点或 None：{type(value).__name__}")
    return _encode_nonfinite_float(value, field=field)


def _decode_optional_nonfinite_float(
    value: Any, *, field: str
) -> float | None:
    """解码可选浮点；只接受 JSON null、数字或固定非有限标签。"""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if set(value.keys()) != {_NONFINITE_KEY}:
            raise EvidenceIntegrityError(
                f"{field} 的非有限标签格式非法：{dict(value)!r}"
            )
        label = value[_NONFINITE_KEY]
        if not isinstance(label, str) or label not in _NONFINITE_LABELS:
            raise EvidenceIntegrityError(f"{field} 的非有限标签未知：{label!r}")
        return float(_NONFINITE_LABELS[label])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceIntegrityError(
            f"{field} 必须是浮点/None/非有限标签：{value!r}"
        )
    return float(value)


def _plain_int(value: Any, *, field: str) -> int:
    """校验并转换整数（拒绝 bool 冒充 int）。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{field} 必须是整数：{type(value).__name__}")
    return int(value)


def _decode_int(value: Any, *, field: str) -> int:
    """从 JSON 值解码整数。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceIntegrityError(f"{field} 必须是整数：{value!r}")
    return int(value)


def _plain_bool(value: Any, *, field: str) -> bool:
    """校验并转换布尔。"""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} 必须是布尔：{type(value).__name__}")
    return bool(value)


def _decode_bool(value: Any, *, field: str) -> bool:
    """从 JSON 值解码布尔。"""
    if not isinstance(value, bool):
        raise EvidenceIntegrityError(f"{field} 必须是布尔：{value!r}")
    return value


def _plain_optional_str(value: Any, *, field: str) -> str | None:
    """校验可选字符串。"""
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"{field} 必须是字符串或 None：{type(value).__name__}")


def _decode_optional_str(value: Any, *, field: str) -> str | None:
    """从 JSON 值解码可选字符串。"""
    if value is None or isinstance(value, str):
        return value
    raise EvidenceIntegrityError(f"{field} 必须是字符串或 None：{value!r}")


def _plain_str(value: Any, *, field: str) -> str:
    """校验必填字符串。"""
    if not isinstance(value, str):
        raise TypeError(f"{field} 必须是字符串：{type(value).__name__}")
    return value


def _decode_required_str(value: Any, *, field: str) -> str:
    """从 JSON 值解码必填字符串。"""
    if not isinstance(value, str):
        raise EvidenceIntegrityError(f"{field} 必须是字符串：{value!r}")
    return value


def _decode_positive_int(value: Any, *, field: str) -> int:
    """解码正整数（nq/nu 维数）。"""
    number = _decode_int(value, field=field)
    if number < 1:
        raise EvidenceIntegrityError(f"{field} 必须为正整数：{number!r}")
    return number


def _decode_sha256(value: Any, *, field: str) -> str | None:
    """解码可空 SHA256 摘要（64 位小写十六进制）。"""
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise EvidenceIntegrityError(f"{field} 必须为 64 位小写十六进制：{value!r}")
    return value


def _record_digest(payload: Mapping[str, Any], *, record_field: str) -> str:
    """计算记录摘要（排除记录摘要字段自身的规范 JSON SHA256）。"""
    content = {key: value for key, value in payload.items() if key != record_field}
    return sha256_payload(content)


def _verify_record_digest(
    payload: Mapping[str, Any], *, record_field: str, what: str
) -> str:
    """校验并返回记录摘要；不符或缺失一律视为损坏。"""
    stored = payload.get(record_field)
    if not isinstance(stored, str) or len(stored) != 64:
        raise EvidenceIntegrityError(
            f"{what} 的 {record_field} 缺失或格式非法：{stored!r}"
        )
    expected = _record_digest(payload, record_field=record_field)
    if stored != expected:
        raise EvidenceIntegrityError(
            f"{what} 的 {record_field} 与内容不符（文件被篡改）："
            f"{stored!r} != {expected!r}"
        )
    return stored


def _encode_contact_event(event: ContactEvidence) -> dict[str, Any]:
    """把一条 ContactEvidence 原样编码为 JSON（None 与非有限值分别处理）。"""
    if not isinstance(event, ContactEvidence):
        raise TypeError(
            f"contact_events 必须包含 ContactEvidence：{type(event).__name__}"
        )
    return {
        "step": _plain_int(event.step, field="contact_events.step"),
        "time_s": _encode_optional_nonfinite_float(
            event.time_s, field="contact_events.time_s"
        ),
        "ball_geom_name": _plain_str(
            event.ball_geom_name, field="contact_events.ball_geom_name"
        ),
        "other_geom_name": _plain_str(
            event.other_geom_name, field="contact_events.other_geom_name"
        ),
        "surface_kind": _plain_str(
            event.surface_kind, field="contact_events.surface_kind"
        ),
        "distance_m": _encode_optional_nonfinite_float(
            event.distance_m, field="contact_events.distance_m"
        ),
        "face_speed_m_s": _encode_optional_nonfinite_float(
            event.face_speed_m_s, field="contact_events.face_speed_m_s"
        ),
        "physical_contact": _plain_bool(
            event.physical_contact, field="contact_events.physical_contact"
        ),
        "hit_type": _plain_str(event.hit_type, field="contact_events.hit_type"),
    }


def _decode_contact_event(payload: Any) -> ContactEvidence:
    """解码一条 ContactEvidence；缺键/多键/类型不符均视为损坏。"""
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError(
            f"contact_events 项必须是字典：{type(payload).__name__}"
        )
    expected = {field.name for field in dataclass_fields(ContactEvidence)}
    if set(payload.keys()) != expected:
        raise EvidenceIntegrityError(
            "contact_events 项字段与 ContactEvidence 不一致："
            f"缺少 {sorted(expected - set(payload))}，"
            f"多出 {sorted(set(payload) - expected)}"
        )
    return ContactEvidence(
        step=_decode_int(payload["step"], field="contact_events.step"),
        time_s=_decode_optional_nonfinite_float(
            payload["time_s"], field="contact_events.time_s"
        ),
        ball_geom_name=_decode_required_str(
            payload["ball_geom_name"], field="contact_events.ball_geom_name"
        ),
        other_geom_name=_decode_required_str(
            payload["other_geom_name"], field="contact_events.other_geom_name"
        ),
        surface_kind=_decode_required_str(
            payload["surface_kind"], field="contact_events.surface_kind"
        ),
        distance_m=_decode_optional_nonfinite_float(
            payload["distance_m"], field="contact_events.distance_m"
        ),
        face_speed_m_s=_decode_optional_nonfinite_float(
            payload["face_speed_m_s"], field="contact_events.face_speed_m_s"
        ),
        physical_contact=_decode_bool(
            payload["physical_contact"], field="contact_events.physical_contact"
        ),
        hit_type=_decode_required_str(
            payload["hit_type"], field="contact_events.hit_type"
        ),
    )


def _encode_recovery(recovery: RecoveryOutcome) -> dict[str, Any]:
    """把 RecoveryOutcome 编码为 JSON 字典。"""
    if not isinstance(recovery, RecoveryOutcome):
        raise TypeError(f"recovery 必须是 RecoveryOutcome：{type(recovery)}")
    payload: dict[str, Any] = {}
    for field in dataclass_fields(RecoveryOutcome):
        value = getattr(recovery, field.name)
        if field.name in ("start_step", "end_step", "steps"):
            payload[field.name] = _plain_int(value, field=f"recovery.{field.name}")
        elif field.name in ("failed", "numerical_failure"):
            payload[field.name] = _plain_bool(value, field=f"recovery.{field.name}")
        else:
            payload[field.name] = _plain_optional_str(
                value, field=f"recovery.{field.name}"
            )
    return payload


def _decode_recovery(payload: Any) -> RecoveryOutcome:
    """解码 RecoveryOutcome；字段集合必须完全一致。"""
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 recovery 字段")
    expected = {field.name for field in dataclass_fields(RecoveryOutcome)}
    if set(payload.keys()) != expected:
        raise EvidenceIntegrityError(
            "recovery 字段与 RecoveryOutcome 不一致："
            f"缺少 {sorted(expected - set(payload))}，"
            f"多出 {sorted(set(payload) - expected)}"
        )
    values: dict[str, Any] = {}
    for field in dataclass_fields(RecoveryOutcome):
        raw_value = payload[field.name]
        if field.name in ("start_step", "end_step", "steps"):
            values[field.name] = _decode_int(
                raw_value, field=f"recovery.{field.name}"
            )
        elif field.name in ("failed", "numerical_failure"):
            values[field.name] = _decode_bool(
                raw_value, field=f"recovery.{field.name}"
            )
        else:
            values[field.name] = _decode_optional_str(
                raw_value, field=f"recovery.{field.name}"
            )
    return RecoveryOutcome(**values)


def _encode_run_metrics(
    run_metrics: Mapping[str, object],
) -> tuple[dict[str, Any], dict[str, bool]]:
    """编码 run_metrics 及其存在标志，保留每个键的原始缺失状态。"""
    if not isinstance(run_metrics, Mapping):
        raise TypeError(
            f"run_metrics 必须是映射：{type(run_metrics).__name__}"
        )
    unexpected = sorted(set(run_metrics.keys()) - set(RUN_METRIC_KEYS))
    if unexpected:
        raise ValueError(f"run_metrics 含未知键：{unexpected}")
    encoded: dict[str, Any] = {}
    presence: dict[str, bool] = {}
    for key in RUN_METRIC_KEYS:
        if key not in run_metrics:
            presence[key] = False
            continue
        presence[key] = True
        value = run_metrics[key]
        if value is None:
            encoded[key] = None
        elif isinstance(value, (bool, np.bool_)):
            encoded[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            encoded[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            encoded[key] = _encode_nonfinite_float(float(value), field=f"run_metrics.{key}")
        elif isinstance(value, str):
            encoded[key] = value
        else:
            raise TypeError(
                f"run_metrics[{key!r}] 类型不支持：{type(value).__name__}"
            )
    return encoded, presence


def _decode_run_metrics(
    encoded: Any, presence: Any
) -> dict[str, object]:
    """解码 run_metrics，并核对存在标志与键集合一致。"""
    if not isinstance(encoded, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 run_metrics 字典")
    if not isinstance(presence, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 run_metrics_presence 字典")
    if set(presence.keys()) != set(RUN_METRIC_KEYS):
        raise EvidenceIntegrityError(
            "run_metrics_presence 键集合与规范不一致："
            f"{sorted(set(RUN_METRIC_KEYS) - set(presence))} / "
            f"{sorted(set(presence) - set(RUN_METRIC_KEYS))}"
        )
    presence_flags: dict[str, bool] = {}
    for key in RUN_METRIC_KEYS:
        presence_flags[key] = _decode_bool(
            presence[key], field=f"run_metrics_presence.{key}"
        )
    unexpected = sorted(set(encoded.keys()) - set(RUN_METRIC_KEYS))
    if unexpected:
        raise EvidenceIntegrityError(f"run_metrics 含未知键：{unexpected}")
    decoded: dict[str, object] = {}
    for key in RUN_METRIC_KEYS:
        if not presence_flags[key]:
            if key in encoded:
                raise EvidenceIntegrityError(
                    f"run_metrics_presence[{key!r}]=False 但 run_metrics 中存在该键"
                )
            continue
        if key not in encoded:
            raise EvidenceIntegrityError(
                f"run_metrics_presence[{key!r}]=True 但 run_metrics 缺少该键"
            )
        raw_value = encoded[key]
        if raw_value is None or isinstance(raw_value, (str, bool, int)):
            decoded[key] = raw_value
        elif isinstance(raw_value, Mapping):
            decoded[key] = _decode_optional_nonfinite_float(
                raw_value, field=f"run_metrics.{key}"
            )
        elif isinstance(raw_value, float):
            decoded[key] = float(raw_value)
        else:
            raise EvidenceIntegrityError(
                f"run_metrics[{key!r}] 类型不支持：{type(raw_value).__name__}"
            )
    return decoded
