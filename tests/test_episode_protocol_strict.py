"""B5/S12 评价协议严格解析（``parse_protocol_strict``）测试。

覆盖 design §2：

* ``PROTOCOL_KEYS`` 与 :class:`EvaluationProtocol` 字段一一对应且被冻结；
* ``parse_protocol_strict``：非 Mapping→ValueError；未知键→ValueError，
  消息同时包含未知键与可用键；缺失键回退默认值；随后仍走原校验；
* 合法 payload 与 ``from_dict`` 结果逐字段/哈希一致；
* ``from_dict`` 仍是历史宽松解析（忽略未知键），docstring 标注“仅历史/
  legacy”。

本文件只调用被测实现，不 mock 解析逻辑。
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from src.sim.episode.evaluation_protocol import (
    PROTOCOL_KEYS,
    PROTOCOL_VERSION,
    EvaluationProtocol,
    canonical_json,
    parse_protocol_strict,
    sha256_text,
)

#: 13 个协议字段（与 EvaluationProtocol dataclass 顺序一致，冻结公开键集）。
_EXPECTED_PROTOCOL_FIELDS = (
    "protocol_version",
    "total_steps",
    "min_post_contact_steps",
    "contact_deadline_step",
    "settle_window_steps",
    "qdot_limit_rad_s",
    "qdot_ratio_limit",
    "tcp_limit_m_s",
    "k_hit_remaining",
    "timeout_s",
    "contact_min_face_speed_m_s",
    "recovery_hold",
    "legacy_post_hit_hold_steps",
)


def _default_payload() -> dict[str, Any]:
    """返回默认协议的完整可 JSON 化 payload（13 字段）。"""
    return EvaluationProtocol().to_dict()


# ---------------------------------------------------------------------------
# 键集冻结
# ---------------------------------------------------------------------------


def test_protocol_keys_match_dataclass_fields() -> None:
    """``PROTOCOL_KEYS`` 与 dataclass 字段严格一致且被冻结。"""
    field_names = tuple(field.name for field in dataclasses.fields(EvaluationProtocol))
    assert field_names == _EXPECTED_PROTOCOL_FIELDS
    assert isinstance(PROTOCOL_KEYS, frozenset)
    assert PROTOCOL_KEYS == frozenset(_EXPECTED_PROTOCOL_FIELDS)
    assert frozenset(_default_payload()) == PROTOCOL_KEYS
    assert PROTOCOL_VERSION == "v1"


# ---------------------------------------------------------------------------
# 严格解析：合法输入
# ---------------------------------------------------------------------------


def test_strict_parse_empty_payload_uses_defaults() -> None:
    """缺失键全部回退默认值。"""
    parsed = parse_protocol_strict({})
    assert parsed == EvaluationProtocol()
    assert parsed.hash == EvaluationProtocol().hash


def test_strict_parse_roundtrip_and_overrides() -> None:
    """完整 payload（含覆盖值）解析后逐字段/哈希一致。"""
    payload = _default_payload()
    payload.update(
        {
            "total_steps": 600,
            "min_post_contact_steps": 20,
            "contact_deadline_step": 500,
            "k_hit_remaining": 120,
            "contact_min_face_speed_m_s": 0.5,
        }
    )
    expected = EvaluationProtocol.from_dict(payload)
    parsed = parse_protocol_strict(payload)
    assert parsed == expected
    assert parsed.to_dict() == expected.to_dict()
    assert parsed.hash == expected.hash


def test_strict_parse_partial_payload_defaults_rest() -> None:
    """只给部分键时其余键取默认值，并仍执行原协议校验。"""
    parsed = parse_protocol_strict({"k_hit_remaining": 120})
    assert parsed.k_hit_remaining == 120
    assert parsed.total_steps == EvaluationProtocol().total_steps
    assert parsed.contact_deadline_step == EvaluationProtocol().contact_deadline_step


# ---------------------------------------------------------------------------
# 严格解析：未知键
# ---------------------------------------------------------------------------


def test_strict_parse_unknown_key_rejected_with_names() -> None:
    """未知键→ValueError，消息包含未知键与可用键。"""
    with pytest.raises(ValueError) as excinfo:
        parse_protocol_strict({"unknown_field": 1})
    message = str(excinfo.value)
    assert "未知键" in message
    assert "unknown_field" in message
    assert "可用键" in message
    # 可用键列表应至少包含一个真实字段名。
    assert "total_steps" in message


def test_strict_parse_multiple_unknown_keys_sorted() -> None:
    """多个未知键全部列出（排序后）并保留可用键提示。"""
    with pytest.raises(ValueError) as excinfo:
        parse_protocol_strict({"zzz_bad": 1, "aaa_bad": 2, "total_steps": 500})
    message = str(excinfo.value)
    assert "aaa_bad" in message
    assert "zzz_bad" in message
    assert message.index("aaa_bad") < message.index("zzz_bad")
    assert "total_steps" in message


def test_strict_parse_rejects_non_mapping() -> None:
    """非 Mapping（None/list/数字/协议实例）→ValueError。"""
    for payload in (None, [], 42, "total_steps=500", EvaluationProtocol()):
        with pytest.raises(ValueError):
            parse_protocol_strict(payload)  # type: ignore[arg-type]


def test_strict_parse_still_runs_protocol_validation() -> None:
    """未知键检查通过后仍走原 __post_init__ 校验。"""
    with pytest.raises(ValueError):
        parse_protocol_strict(
            {
                "total_steps": 10,
                "min_post_contact_steps": 100,
                "contact_deadline_step": 400,
            }
        )


# ---------------------------------------------------------------------------
# 历史宽松解析保持
# ---------------------------------------------------------------------------


def test_from_dict_still_ignores_unknown_keys() -> None:
    """``from_dict`` 保持历史宽松：忽略未知键（仅历史/legacy 配置）。"""
    payload = _default_payload()
    payload["unknown_field"] = 1
    parsed = EvaluationProtocol.from_dict(payload)
    assert parsed == EvaluationProtocol()


def test_from_dict_docstring_marks_legacy_only() -> None:
    """``from_dict`` docstring 标注仅历史/legacy 宽松解析。"""
    doc = EvaluationProtocol.from_dict.__doc__ or ""
    assert "宽松" in doc
    assert "历史" in doc or "legacy" in doc.lower()


def test_canonical_hash_helper_stability() -> None:
    """严格解析不改变 canonical JSON/hash 工具语义（回归哨兵）。"""
    payload = EvaluationProtocol().to_dict()
    text = canonical_json(payload)
    assert sha256_text(text) == EvaluationProtocol().hash
    assert parse_protocol_strict(payload).hash == sha256_text(canonical_json(payload))


# ---------------------------------------------------------------------------
# 严格解析对象类型
# ---------------------------------------------------------------------------


def test_strict_parse_returns_protocol_instance() -> None:
    """解析结果是 EvaluationProtocol，可继续取 hash/参与评分门禁。"""
    parsed = parse_protocol_strict(_default_payload())
    assert isinstance(parsed, EvaluationProtocol)
    assert isinstance(parsed.hash, str) and len(parsed.hash) == 64


def test_strict_parse_accepts_mapping_subclass() -> None:
    """接受任意 Mapping 实现（不只 dict）。"""
    from collections import UserDict

    payload = UserDict({"k_hit_remaining": 99})
    parsed = parse_protocol_strict(payload)
    assert isinstance(parsed, EvaluationProtocol)
    assert parsed.k_hit_remaining == 99
