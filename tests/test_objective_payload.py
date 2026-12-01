"""T8 目标证据（objective evidence）产物纵向切片测试。

覆盖计划 T8 的三层合同（只消费中性 mapping，不依赖 ilqt/执行器）：

1. **结果构造入口**：``build_result`` / ``build_early_stop_result`` /
   ``build_unreachable_result`` 增加尾部 keyword ``objective_evidence``；
   非 ``None`` 时把快照递归冻结（拒绝 numpy/非有限浮点/非字符串键）后包成
   ``{"schema_version": 1, "evidence": <深拷贝>}`` 写入 ``metrics["objective"]``；
   ``None`` 时不写键，旧调用形态字节不变。
2. **payload 组装**：``build_episode_payload`` 只透传已存在的
   ``metrics["objective"]``，产物整体仍可经
   ``json.dumps(..., allow_nan=False)``。
3. **受控读取校验**：``_validate_new_protocol_payload`` 对可选
   ``objective`` 段做结构/递归 JSON-safe 校验；段缺失保持兼容（不补填、
   不报错）。attempt 记录旁路同样可携带冻结后的目标证据。

本文件不加载 MuJoCo；正常路径复用
``tests/test_results_status_propagation.py`` 的 fake prep/assembly 夹具，
早退路径复用其 ``_make_early_stop_prep``。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_results_status_propagation import (
    _build_episode_result,
    _completed_run_metrics,
    _make_early_stop_prep,
)

from src.sim.artifacts.serialization import build_episode_payload
from src.sim.artifacts.validation import (
    _objective_section_problems,
)
from src.sim.episode.results import (
    build_attempt_record,
    build_early_stop_result,
    build_unreachable_result,
    write_attempt_record,
)

#: 一份 JSON-safe 的中性目标证据（recorder/objective 快照形态）。
_EVIDENCE: dict[str, Any] = {
    "objective_id": "tennis_joint_reference",
    "spec_version": 1,
    "inputs": {
        "joint_reference": {
            "role": "joint_reference",
            "sha256": "a" * 64,
            "relative_path": "inputs/joint_reference.bin",
        }
    },
    "target": {
        "time_window": [0.1, 0.2],
        "hit_speed": 5.0,
        "enabled": True,
        "optional": None,
    },
}

_EXPECTED_SECTION: dict[str, Any] = {
    "schema_version": 1,
    "evidence": _EVIDENCE,
}

_ENTRIES = ("normal", "early_stop", "unreachable")


def _build_via_entry(entry: str, evidence: dict[str, Any]) -> Any:
    """按三条构造入口之一构造结果（统一签名差异）。"""
    if entry == "normal":
        return _build_episode_result(
            _completed_run_metrics(), objective_evidence=evidence,
        )
    if entry == "early_stop":
        return build_early_stop_result(
            _make_early_stop_prep(),
            cause="timed_out",
            objective_evidence=evidence,
        )
    if entry == "unreachable":
        return build_unreachable_result(
            _make_early_stop_prep(), objective_evidence=evidence,
        )
    raise AssertionError(f"未知入口：{entry}")


@pytest.mark.parametrize("entry", _ENTRIES)
def test_builders_embed_frozen_objective_section(entry: str) -> None:
    """三条入口都写入 ``schema_version=1`` + 冻结证据，并与输入内容一致。"""
    result = _build_via_entry(entry, _EVIDENCE)

    section = result.metrics["objective"]
    assert section == _EXPECTED_SECTION
    assert section["evidence"] is not _EVIDENCE
    assert section["evidence"]["inputs"] is not _EVIDENCE["inputs"]
    assert (
        section["evidence"]["target"]["time_window"]
        is not _EVIDENCE["target"]["time_window"]
    )


@pytest.mark.parametrize("entry", _ENTRIES)
def test_builder_payload_is_strict_json_and_valid(entry: str) -> None:
    """payload 经严格 JSON 编码成功，且通过可选 objective 段校验。"""
    result = _build_via_entry(entry, _EVIDENCE)
    payload = build_episode_payload(result)

    assert payload["schema"] == "v12_episode_v2"
    assert payload["objective"] == _EXPECTED_SECTION
    assert _objective_section_problems(payload) == []
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    assert json.loads(encoded)["objective"] == _EXPECTED_SECTION


@pytest.mark.parametrize("entry", _ENTRIES)
def test_missing_evidence_writes_no_objective_key(entry: str) -> None:
    """缺省 evidence 时不写 ``objective`` 键（旧 payload 形态保持）。"""
    result = _build_via_entry(entry, None)

    assert "objective" not in result.metrics
    payload = build_episode_payload(result)
    assert "objective" not in payload
    assert _objective_section_problems(payload) == []
    json.dumps(payload, ensure_ascii=False, allow_nan=False)


def test_evidence_is_deep_copied_and_isolated() -> None:
    """构造后修改调用方输入 mapping，不影响结果与 payload（深拷贝语义）。"""
    evidence = {
        "objective_id": "demo",
        "inputs": {"role": "joint_reference"},
        "target": {"time_window": [0.1, 0.2]},
    }
    result = _build_via_entry("normal", evidence)
    payload = build_episode_payload(result)
    inner = result.metrics["objective"]["evidence"]
    payload_inner = payload["objective"]["evidence"]

    evidence["objective_id"] = "mutated"
    evidence["inputs"]["role"] = "mutated"
    evidence["target"]["time_window"].append(0.3)

    assert inner["objective_id"] == "demo"
    assert inner["inputs"]["role"] == "joint_reference"
    assert inner["target"]["time_window"] == [0.1, 0.2]
    assert payload_inner["objective_id"] == "demo"
    assert payload_inner["target"]["time_window"] == [0.1, 0.2]


def test_inner_schema_version_must_match_outer() -> None:
    """内层 ``schema_version`` 存在时必须与包外层 1 一致（以包外层为准）。"""
    consistent = {"schema_version": 1, "note": "inner"}
    result = _build_via_entry("normal", consistent)
    assert result.metrics["objective"]["schema_version"] == 1
    assert result.metrics["objective"]["evidence"]["schema_version"] == 1

    with pytest.raises(ValueError, match="schema_version"):
        _build_via_entry("normal", {"schema_version": 2, "note": "inner"})
    with pytest.raises(ValueError, match="schema_version"):
        _build_via_entry("early_stop", {"schema_version": True})


@pytest.mark.parametrize(
    ("bad_value", "match"),
    [
        (np.array([1.0, 2.0]), "numpy 数组"),
        (np.float64(1.0), "numpy 标量"),
        (np.int64(1), "numpy 标量"),
        (float("nan"), "非有限浮点数"),
        (float("inf"), "非有限浮点数"),
        (Path("inputs/joint_reference.bin"), "不是 JSON 原生类型"),
        (b"bytes", "不是 JSON 原生类型"),
    ],
)
def test_evidence_rejects_non_json_safe_values(
    bad_value: Any,
    match: str,
) -> None:
    """数组/dtype/非有限/自定义对象都被构造入口显式拒绝（ValueError）。"""
    with pytest.raises(ValueError, match=match):
        _build_via_entry("normal", {"nested": {"value": bad_value}})


def test_evidence_rejects_non_string_keys_with_path() -> None:
    """非字符串键被拒绝，错误信息带出具体路径。"""
    with pytest.raises(ValueError, match=r"objective\.evidence\.a\.b"):
        _build_via_entry("unreachable", {"a": {"b": {1: "value"}}})


def test_attempt_record_carries_objective_snapshot(tmp_path: Path) -> None:
    """attempt 记录旁路：既有 schema 字段不变，附加冻结后的 objective 段。"""
    record = build_attempt_record(
        outcome="failed",
        failure_reason="ball_unreachable",
        error=None,
        traceback=None,
        artifacts_available=False,
        artifact_committed=False,
        generation_id=7,
        objective_evidence=_EVIDENCE,
    )

    assert record["schema"] == "r1d_episode_attempt_v1"
    assert record["generation_id"] == 7
    assert record["outcome"] == "failed"
    assert record["failure_reason"] == "ball_unreachable"
    assert record["objective"] == _EXPECTED_SECTION
    assert record["objective"]["evidence"] is not _EVIDENCE
    json.dumps(record, ensure_ascii=False, allow_nan=False)

    path = tmp_path / "attempt.json"
    write_attempt_record(path, record)
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["objective"] == _EXPECTED_SECTION
    assert on_disk["schema"] == "r1d_episode_attempt_v1"

    bare = build_attempt_record(
        outcome="ok",
        failure_reason=None,
        error=None,
        traceback=None,
        artifacts_available=True,
        artifact_committed=True,
    )
    assert "objective" not in bare
    with pytest.raises(ValueError, match="numpy 数组"):
        build_attempt_record(
            outcome="ok",
            failure_reason=None,
            error=None,
            traceback=None,
            artifacts_available=True,
            artifact_committed=True,
            objective_evidence={"bad": np.zeros(1)},
        )


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ([], "payload.objective 必须是对象"),
        (
            {"schema_version": 1},
            "payload.objective.evidence 必须是对象",
        ),
        (
            {"evidence": {}},
            "payload.objective.schema_version 必须是整数 1",
        ),
        (
            {"schema_version": 2, "evidence": {}},
            "payload.objective.schema_version 必须是 1",
        ),
        (
            {"schema_version": True, "evidence": {}},
            "payload.objective.schema_version 必须是整数 1",
        ),
        (
            {"schema_version": 1, "evidence": {"cost": float("nan")}},
            "非有限浮点数",
        ),
        (
            {"schema_version": 1, "evidence": {"weights": np.zeros(2)}},
            "numpy 数组",
        ),
        (
            {"schema_version": 1, "evidence": {"a": {"b": [np.int64(1)]}}},
            "numpy 标量",
        ),
        (
            {"schema_version": 1, "evidence": {"a": {1: "x"}}},
            "不是字符串",
        ),
        (
            {"schema_version": 1, "evidence": {"path": Path("x")}},
            "不是 JSON 原生类型",
        ),
    ],
)
def test_validation_rejects_invalid_objective_sections(
    section: Any,
    match: str,
) -> None:
    """validation 拒绝非 Mapping/版本不符/缺 evidence/非 JSON-safe 的段。"""
    problems = _objective_section_problems({"objective": section})

    assert any(match in problem for problem in problems), problems


def test_validation_accepts_missing_and_valid_sections() -> None:
    """缺失段兼容旧产物；合法段（嵌套列表/布尔/None）通过递归校验。"""
    assert _objective_section_problems({}) == []
    valid = {
        "schema_version": 1,
        "evidence": {"values": [1, 2.5], "flags": [True, None], "extra": "x"},
    }
    assert _objective_section_problems({"objective": valid}) == []


def test_valid_payload_roundtrips_through_json() -> None:
    """含 objective 段的完整 payload 经严格 JSON 编码后仍能被校验接受。"""
    payload = build_episode_payload(_build_via_entry("normal", _EVIDENCE))
    restored = json.loads(
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    )

    assert _objective_section_problems(restored) == []
    assert restored["objective"] == _EXPECTED_SECTION
