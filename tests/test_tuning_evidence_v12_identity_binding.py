"""R3-02：v3 任务已声明 v12 产物时物理身份缺失/null 必须阻断。

本模块固化第三轮 Standards 审查 R3-STD-01
（``.workflow/r1d-sim-integrity-v1/evidence/review-3/standards.md``）的
验收点：``_v12_artifact_physics_identity`` 必须区分三种状态——

1. 没有声明 v12 产物（允许，保持既有兼容边界）；
2. 已声明且通过文件摘要核验、顶层 ``physics_identity`` 存在（按既有版本/
   hash 绑定核对）；
3. 已声明且通过文件摘要核验、但顶层 ``physics_identity`` 缺失或为
   ``null``（v3 任务正常终态不得再静默通过）。

覆盖点：

a) v12 产物身份与任务期望匹配 → validated/ok，不被新检查误伤；
b) v12 产物身份 hash 冲突 → ``EvidenceIntegrityError``，phase 隔离 invalid；
c) v12 产物身份缺失或显式 ``null`` → v3 正常终态 ``EvidenceIntegrityError``，
   phase 采集得到 canonical invalid 行（不得当作正常 ok 行/成功率分子）；
d) 未声明 v12 产物 → 不新增强制，v3 正常终态仍 validated/ok；
e) v2 legacy 缺身份字段（含声明 v12 产物但无身份）→ 既有兼容不变；
f) ``timeout``/``error``/``interrupted``/``unknown`` 异常终态 → 缺失/null
   仍允许（未形成模型身份不得伪造），但已记录冲突仍拒绝（边界不变）。

测试数据复用既有测试工厂构造真实 ``evidence.json/npz``、``evaluation.json``、
``input_validation.json``、``completion.json`` 与 ``attempt_resolution.json``
摘要链（不 mock 被测 helper）；v12 产物 JSON 为隔离该字段边界的合成文档，
completion artifact 摘要与 resolution 绑定均按真实字节重算；公共入口为
``verify_attempt_evidence`` 与 ``collect_phase_canonical_rows``。
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp import r1d_tuning_schema as schema
from scripts.exp.r1d_tuning_evidence import (
    collect_phase_canonical_rows,
    verify_attempt_evidence,
    write_attempt_resolution,
)
from scripts.exp.tuning_evidence.constants import ATTEMPT_RESOLUTION_NAME
from scripts.exp.tuning_evidence.errors import EvidenceIntegrityError
from src.sim.episode.physics import EFFECTIVE_PHYSICS_IDENTITY_VERSION
from tests import test_r1d_tuning_evidence as base
from tests import test_tuning_evidence_physics_identity_binding as identity

#: 合法 v3 任务携带的期望生效物理身份 hash（e×64）。
EXPECTED_HASH = identity.EXPECTED_HASH
#: 与任务期望冲突的实际物理身份 hash（f×64，与 R3-STD-01 探针一致）。
CONFLICT_HASH = identity.CONFLICT_HASH
#: completion 与 v12 产物都记录的匹配实际身份。
MATCHING_IDENTITY: dict[str, Any] = {
    "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
    "hash": EXPECTED_HASH,
}
#: 与任务期望冲突的 v12 产物实际身份。
CONFLICT_IDENTITY: dict[str, Any] = {
    "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
    "hash": CONFLICT_HASH,
}
#: 隔离“缺失”状态的 v12 产物最小 JSON（顶层无 physics_identity 键）。
MISSING_PAYLOAD: dict[str, Any] = {
    "schema": "v12_episode_v2",
    "robot_id": "unitree_r1d",
}
#: 隔离“显式 null”状态的 v12 产物最小 JSON。
NULL_PAYLOAD: dict[str, Any] = {
    "schema": "v12_episode_v2",
    "robot_id": "unitree_r1d",
    "physics_identity": None,
}
#: 异常终态（未形成模型身份）的参数化；expected_validation 为期望验证状态。
ABNORMAL_TERMINALS: tuple[tuple[str, dict[str, Any], str], ...] = (
    (
        "timeout",
        {
            "effective_status": "timeout",
            "timed_out": True,
            "error_kind": "timeout",
        },
        "validated",
    ),
    (
        "error",
        {
            "effective_status": "error",
            "timed_out": False,
            "error_kind": "execution_error",
        },
        "validated",
    ),
    (
        "interrupted",
        {
            "effective_status": "interrupted",
            "timed_out": False,
            "interrupted": True,
            "error_kind": "interrupted",
        },
        "validated",
    ),
    (
        "unknown",
        {
            "effective_status": "unknown",
            "validation_status": "unknown",
            "error_kind": None,
        },
        "unknown",
    ),
)


def _v3_task() -> schema.TaskSpec:
    """构造合法 v3 任务（期望生效物理身份 e×64），复用 R2-03 夹具。"""
    return identity._v3_task()


def _rewrite_v12_payload(
    attempt_dir: Path,
    completion_path: Path,
    payload: Mapping[str, Any],
) -> None:
    """重写 v12 产物 JSON，并按真实字节同步 completion artifact 与 resolution。

    构造“产物已声明且摘要核验通过，但顶层 ``physics_identity`` 缺失/null/
    冲突”的证据状态；completion 自身的实际身份保持不变。合成文档不声称来自
    真实仿真，只隔离该字段边界。

    Args:
        attempt_dir: attempt 目录。
        completion_path: ``completion.json`` 路径。
        payload: 新的 v12 产物 JSON 内容。
    """
    v12_dir = attempt_dir / "v12_episode"
    v12_dir.mkdir(parents=True, exist_ok=True)
    v12_path = v12_dir / "v12_episode.json"
    v12_path.write_text(json.dumps(dict(payload)), encoding="utf-8")
    completion = schema.AttemptResult.load(completion_path)
    artifacts = dict(completion.artifacts)
    artifacts["v12_episode"] = {
        "path": "v12_episode/v12_episode.json",
        "sha256": schema.sha256_file(v12_path),
        "size": v12_path.stat().st_size,
    }
    dataclasses.replace(completion, artifacts=artifacts).save(completion_path)
    resolution_path = attempt_dir / ATTEMPT_RESOLUTION_NAME
    resolution = json.loads(resolution_path.read_text(encoding="utf-8"))
    resolution["completion_sha256"] = schema.sha256_file(completion_path)
    resolution.pop("record_sha256", None)
    resolution_path.unlink()
    write_attempt_resolution(attempt_dir, resolution)


def _build_declared_v12_attempt(
    root: Path,
    task: schema.TaskSpec,
    *,
    attempt: int,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """构造“completion 身份匹配 + 已声明 v12 产物”的完整 v3 证据链。

    Args:
        root: campaign 根目录（attempt 目录祖先）。
        task: v3 任务。
        attempt: attempt 序号。
        payload: 覆盖写入 v12 产物的 JSON 内容（可缺失/null/冲突身份）。

    Returns:
        ``tests.test_r1d_tuning_evidence._build_attempt`` 的构建结果字典。
    """
    built = identity._build_v3_attempt(
        root,
        task,
        attempt=attempt,
        completion_identity=MATCHING_IDENTITY,
        v12_identity=MATCHING_IDENTITY,
    )
    _rewrite_v12_payload(built["attempt_dir"], built["completion_path"], payload)
    return built


def _set_resolution_terminal(
    attempt_dir: Path,
    completion_path: Path,
    **fields: Any,
) -> None:
    """把 resolution 改写为指定终态，并按真实 completion 字节重绑摘要。"""
    resolution_path = attempt_dir / ATTEMPT_RESOLUTION_NAME
    resolution = json.loads(resolution_path.read_text(encoding="utf-8"))
    resolution.update(fields)
    resolution["completion_sha256"] = schema.sha256_file(completion_path)
    if resolution.get("timed_out"):
        resolution["exit_code"] = None
    resolution.pop("record_sha256", None)
    resolution_path.unlink()
    write_attempt_resolution(attempt_dir, resolution)


def _assert_row_validated_ok(row: Mapping[str, Any]) -> None:
    """断言规范行为 v3 正常终态（合成证据缺权威拍面字段，成功仍为 False）。"""
    assert row["validation_status"] == "validated"
    assert row["effective_status"] == "ok"
    assert row["diagnostic_status"] == "known"
    assert row["verified"] is True
    assert row["success"] is False


# ---------------------------------------------------------------------------
# a) 未声明 v12 产物：允许（原行为）
# ---------------------------------------------------------------------------


def test_undeclared_v12_artifact_remains_allowed(tmp_path: Path) -> None:
    """未声明 v12 产物不是强制项，v3 正常终态保持 validated/ok。"""
    task = _v3_task()
    built = identity._build_v3_attempt(
        tmp_path,
        task,
        attempt=1,
        completion_identity=MATCHING_IDENTITY,
        v12_identity=None,
    )
    row = verify_attempt_evidence(task, built["completion_path"])
    _assert_row_validated_ok(row)


# ---------------------------------------------------------------------------
# b) 身份匹配：validated/ok
# ---------------------------------------------------------------------------


def test_matching_v12_identity_validates_ok(tmp_path: Path) -> None:
    """v12 产物身份与任务期望一致 → validated 正常终态。"""
    task = _v3_task()
    built = _build_declared_v12_attempt(
        tmp_path,
        task,
        attempt=1,
        payload={**MISSING_PAYLOAD, "physics_identity": MATCHING_IDENTITY},
    )
    row = verify_attempt_evidence(task, built["completion_path"])
    _assert_row_validated_ok(row)


# ---------------------------------------------------------------------------
# c) 身份冲突 / 缺失 / null：EvidenceIntegrityError + phase invalid
# ---------------------------------------------------------------------------


def test_conflicting_v12_identity_raises(tmp_path: Path) -> None:
    """v12 产物身份 hash 与任务期望冲突 → 完整性错误（既有检查不放宽）。"""
    task = _v3_task()
    built = _build_declared_v12_attempt(
        tmp_path,
        task,
        attempt=1,
        payload={**MISSING_PAYLOAD, "physics_identity": CONFLICT_IDENTITY},
    )
    with pytest.raises(EvidenceIntegrityError, match="physics_identity.hash"):
        verify_attempt_evidence(task, built["completion_path"])


@pytest.mark.parametrize(
    "payload",
    [MISSING_PAYLOAD, NULL_PAYLOAD],
    ids=["physics_identity_missing", "physics_identity_null"],
)
def test_declared_v12_missing_or_null_identity_raises(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    """已声明产物但顶层身份缺失/null → v3 正常终态必须完整性错误。"""
    task = _v3_task()
    built = _build_declared_v12_attempt(
        tmp_path, task, attempt=1, payload=payload
    )
    with pytest.raises(EvidenceIntegrityError, match="physics_identity"):
        verify_attempt_evidence(task, built["completion_path"])


def test_phase_isolates_declared_v12_identity_gaps_as_invalid(
    tmp_path: Path,
) -> None:
    """phase 只把匹配 attempt 当正常行；缺失/null/冲突均隔离为 invalid。"""
    task = _v3_task()
    _build_declared_v12_attempt(
        tmp_path,
        task,
        attempt=1,
        payload={**MISSING_PAYLOAD, "physics_identity": MATCHING_IDENTITY},
    )
    _build_declared_v12_attempt(
        tmp_path, task, attempt=2, payload=MISSING_PAYLOAD
    )
    _build_declared_v12_attempt(tmp_path, task, attempt=3, payload=NULL_PAYLOAD)
    _build_declared_v12_attempt(
        tmp_path,
        task,
        attempt=4,
        payload={**MISSING_PAYLOAD, "physics_identity": CONFLICT_IDENTITY},
    )
    tasks_path = identity._write_tasks_file(tmp_path, task)
    rows = collect_phase_canonical_rows(
        tasks_path, [task], campaign_root=tmp_path
    )
    assert [row["attempt_id"] for row in rows] == [
        "attempt-0001",
        "attempt-0002",
        "attempt-0003",
        "attempt-0004",
    ]
    good, missing, null, conflict = rows
    _assert_row_validated_ok(good)
    for row in (missing, null, conflict):
        assert row["status"] == "invalid"
        assert row["effective_status"] == "invalid"
        assert row["validation_status"] == "invalid"
        assert row["diagnostic_status"] == "unknown"
        assert row["error_kind"] == "artifact_integrity_error"
        assert row["success"] is False
        assert row["verified"] is False
    # invalid 行不得进入正常 ok 行与成功率分子。
    ok_rows = [row for row in rows if row["status"] == "ok"]
    assert [row["attempt_id"] for row in ok_rows] == ["attempt-0001"]


# ---------------------------------------------------------------------------
# d) v2 legacy 兼容：缺身份字段不新增强制
# ---------------------------------------------------------------------------


def test_v2_missing_identity_keeps_legacy_compatibility(tmp_path: Path) -> None:
    """v2 legacy 任务缺身份字段保持既有结果（不新增强制、不误判 invalid）。"""
    task, completion_path = identity._write_legacy_v2_attempt(tmp_path)
    row = verify_attempt_evidence(task, completion_path)
    assert row["validation_status"] == "validated"
    assert row["effective_status"] == "ok"
    assert row["diagnostic_status"] == "known"
    assert row["success"] is True


def test_v2_declared_v12_missing_identity_remains_allowed(
    tmp_path: Path,
) -> None:
    """v2 legacy 无 task.effective_physics_hash 时，已声明产物缺身份仍兼容。"""
    protocol = base._protocol()
    task = base._make_task(protocol)
    built = base._build_attempt(tmp_path, task, protocol)
    _rewrite_v12_payload(
        built["attempt_dir"], built["completion_path"], MISSING_PAYLOAD
    )
    row = verify_attempt_evidence(task, built["completion_path"])
    assert row["validation_status"] == "validated"
    assert row["effective_status"] == "ok"
    assert row["success"] is True


# ---------------------------------------------------------------------------
# e) 异常终态边界：缺失/null 允许，已记录冲突仍拒绝
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("terminal", "fields", "expected_validation"),
    ABNORMAL_TERMINALS,
    ids=[item[0] for item in ABNORMAL_TERMINALS],
)
@pytest.mark.parametrize(
    "payload",
    [MISSING_PAYLOAD, NULL_PAYLOAD],
    ids=["physics_identity_missing", "physics_identity_null"],
)
def test_abnormal_terminal_missing_v12_identity_still_allowed(
    tmp_path: Path,
    terminal: str,
    fields: dict[str, Any],
    expected_validation: str,
    payload: dict[str, Any],
) -> None:
    """timeout/error/interrupted/unknown 未形成模型身份，缺失/null 仍允许。"""
    task = _v3_task()
    built = _build_declared_v12_attempt(
        tmp_path, task, attempt=1, payload=payload
    )
    _set_resolution_terminal(
        built["attempt_dir"], built["completion_path"], **fields
    )
    row = verify_attempt_evidence(task, built["completion_path"])
    assert row["effective_status"] == terminal
    assert row["validation_status"] == expected_validation
    assert row["success"] is False


def test_abnormal_terminal_recorded_v12_conflict_still_raises(
    tmp_path: Path,
) -> None:
    """异常终态一旦产物记录了身份，冲突仍必须拒绝（既有检查不放宽）。"""
    task = _v3_task()
    built = _build_declared_v12_attempt(
        tmp_path,
        task,
        attempt=1,
        payload={**MISSING_PAYLOAD, "physics_identity": CONFLICT_IDENTITY},
    )
    _set_resolution_terminal(
        built["attempt_dir"],
        built["completion_path"],
        effective_status="error",
        timed_out=False,
        error_kind="execution_error",
    )
    with pytest.raises(EvidenceIntegrityError, match="physics_identity.hash"):
        verify_attempt_evidence(task, built["completion_path"])


# ---------------------------------------------------------------------------
# f) v3 failed 正常终态：与 ok 共用强制身份语义
# ---------------------------------------------------------------------------


def test_v3_failed_terminal_missing_v12_identity_raises(
    tmp_path: Path,
) -> None:
    """v3 数值失败（failed）也是正常终态，已声明产物缺身份同样必须阻断。"""
    task = _v3_task()
    built = identity._build_v3_attempt(
        tmp_path,
        task,
        attempt=1,
        evidence=base._failed_evidence(),
        completion_identity=MATCHING_IDENTITY,
        v12_identity=MATCHING_IDENTITY,
    )
    _rewrite_v12_payload(
        built["attempt_dir"], built["completion_path"], MISSING_PAYLOAD
    )
    resolution = json.loads(
        (built["attempt_dir"] / ATTEMPT_RESOLUTION_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert resolution["effective_status"] == "failed"
    with pytest.raises(EvidenceIntegrityError, match="physics_identity"):
        verify_attempt_evidence(task, built["completion_path"])
