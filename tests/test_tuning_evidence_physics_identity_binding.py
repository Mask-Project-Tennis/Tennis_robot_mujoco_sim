"""R2-03：v3 任务生效物理身份必须绑定 completion 与 v12 产物。

本模块把 R2-STD-01（``evidence/review-2/standards.md``）的验收点固化为
回归测试：离线 verify/rescore 与 worker 必须使用同一语义判断——对合法 v3
任务，completion 记录的 ``execution_metadata.effective_physics_identity``
必须与 ``task.effective_physics_hash`` 一致（``version`` + ``hash``）。

覆盖点：

a) 身份匹配 → validated / effective ``ok`` 正常终态；
b) 正常终态缺失身份（含显式 ``None``）→ 抛 ``EvidenceIntegrityError``；
c) 身份 hash 或 version 冲突 → 抛 ``EvidenceIntegrityError``；
d) v2 legacy 缺字段保持既有兼容（不新增强制）；
e) phase 采集把冲突 attempt 隔离为 canonical invalid 行，不进入 ok 行/成功率；
f) completion 与 v12 产物同时带身份时由同一语义入口核对一致性。

测试数据全部复用既有测试工厂构造真实 ``evidence.json/npz``、
``evaluation.json``、``input_validation.json``、``completion.json`` 与
``attempt_resolution.json`` 摘要链（不 mock 被测 helper）；仅当既有工厂
默认的评分合同与 v3 任务不一致时，用 ``pytest.MonkeyPatch`` 在“记录评价”
处显式传入 v3 合同（与 verify 重评分使用同一合同，不复制判定逻辑）。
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
from scripts.exp.tuning_evidence.errors import EvidenceIntegrityError
from scripts.exp.tuning_evidence.scoring_contract import evaluate_evidence
from src.sim.episode.physics import EFFECTIVE_PHYSICS_IDENTITY_VERSION
from tests import test_r1d_tuning_evidence as base
from tests import test_tuning_evidence_identity_v3 as identity

#: 合法 v3 任务携带的期望生效物理身份 hash（e×64）。
EXPECTED_HASH = identity._EFFECTIVE_PHYSICS_HASH
#: 与任务期望冲突的实际物理身份 hash（f×64，与 R2-STD-01 复现探针一致）。
CONFLICT_HASH = "f" * 64

#: 未指定身份时的哨兵：表示 completion 完全不携带该字段（历史 v2/旧 v3 形态）。
_ABSENT = object()

#: 合成完整执行安全证据（与应用层合同 S3 相同的键集合），使 v3 评分合同
#: 能判定安全证据通过；不声称来自真实闭环实验。
_SAFETY_EVIDENCE: dict[str, Any] = {
    "version": 1,
    "applicability": "applicable",
    "sampling_complete": True,
    "executed_physical_steps": 5,
    "observed_forbidden_contact_steps": 0,
    "initial_forbidden_contact": False,
    "first_observed_forbidden_contact": None,
    "events": [],
    "safety_stop_count": 0,
    "emergency_stop_count": 0,
    "incomplete_reasons": [],
    "observation_error": None,
}


def _v3_task() -> schema.TaskSpec:
    """构造合法 v3 任务（期望生效物理身份 e×64）。"""
    task = identity._make_task(schema_version=schema.TASK_SCHEMA_VERSION_V3)
    assert task.effective_physics_hash == EXPECTED_HASH
    return task


def _recorded_evaluation_v3(evidence: Any, protocol: Any) -> dict[str, Any]:
    """按 v3 评分合同计算“completion 记录的 evaluation”（与重评分同合同）。"""
    return evaluate_evidence(
        evidence,
        protocol,
        evaluation_contract_version=schema.SCORING_CONTRACT_VERSION,
    )


def _rewrite_completion_identity(
    completion_path: Path,
    attempt_dir: Path,
    *,
    completion_identity: Mapping[str, Any] | None | object,
    v12_identity: Mapping[str, Any] | None,
) -> None:
    """改写 completion 的真实身份字段（并同步 v12 产物/摘要绑定）。

    Args:
        completion_path: ``completion.json`` 路径。
        attempt_dir: attempt 目录。
        completion_identity: 写入 ``execution_metadata.effective_physics_identity``
            的值；``_ABSENT`` 表示不写该键，``None`` 表示写显式 ``None``。
        v12_identity: 若非 ``None``，在 attempt 目录写一个最小
            ``v12_episode/v12_episode.json`` 并把其登记为 completion artifact。
    """
    completion = schema.AttemptResult.load(completion_path)
    metadata = dict(completion.execution_metadata or {})
    if completion_identity is not _ABSENT:
        if completion_identity is None:
            metadata.pop("effective_physics_identity", None)
        else:
            metadata["effective_physics_identity"] = dict(completion_identity)
    artifacts = dict(completion.artifacts)
    if v12_identity is not None:
        v12_dir = attempt_dir / "v12_episode"
        v12_dir.mkdir(parents=True, exist_ok=True)
        v12_path = v12_dir / "v12_episode.json"
        v12_path.write_text(
            json.dumps({"physics_identity": dict(v12_identity)}),
            encoding="utf-8",
        )
        artifacts["v12_episode"] = {
            "path": "v12_episode/v12_episode.json",
            "sha256": schema.sha256_file(v12_path),
            "size": v12_path.stat().st_size,
        }
    completion = dataclasses.replace(
        completion,
        execution_metadata=metadata,
        artifacts=artifacts,
    )
    completion.save(completion_path)


def _build_v3_attempt(
    root: Path,
    task: schema.TaskSpec,
    *,
    attempt: int,
    evidence: Any | None = None,
    completion_identity: Mapping[str, Any] | None | object = _ABSENT,
    v12_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造一条真实 v3 证据/resolution 摘要链（completion 身份可改写）。

    复用 ``tests.test_r1d_tuning_evidence._build_attempt`` 写证据、
    evaluation、input_validation 与 completion；为避免既有工厂默认评分
    合同与 v3 任务不一致，仅在“记录评价”处补 v3 合同。随后按真实文件
    摘要重写 attempt_resolution，保证身份/摘要绑定链完整。
    """
    protocol = identity._protocol()
    if evidence is None:
        evidence = base._evidence(safety_evidence=dict(_SAFETY_EVIDENCE))
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(base, "evaluate_evidence", _recorded_evaluation_v3)
        built = base._build_attempt(
            root,
            task,
            protocol,
            attempt=attempt,
            evidence=evidence,
            write_resolution=False,
        )
    attempt_dir = built["attempt_dir"]
    completion_path = built["completion_path"]
    _rewrite_completion_identity(
        completion_path,
        attempt_dir,
        completion_identity=completion_identity,
        v12_identity=v12_identity,
    )
    completion = schema.AttemptResult.load(completion_path)
    write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": attempt_dir.name,
            "input_validation_sha256": schema.sha256_file(
                built["input_validation_path"]
            ),
            "completion_sha256": schema.sha256_file(completion_path),
            "exit_code": 0,
            "timed_out": False,
            "interrupted": False,
            "effective_status": completion.status,
            "validation_status": "validated",
            "error_kind": None,
            "reason": None,
        },
    )
    return built


def _write_tasks_file(root: Path, task: schema.TaskSpec) -> Path:
    """写 phase 采集所需的 tasks.jsonl（内容不参与校验，仅要求存在）。"""
    tasks_path = root / "tasks.jsonl"
    tasks_path.write_text(json.dumps(task.to_dict()) + "\n", encoding="utf-8")
    return tasks_path


def _write_legacy_v2_attempt(tmp_path: Path) -> tuple[schema.TaskSpec, Path]:
    """构造既有无身份字段的 v2 legacy 正常 attempt，返回 (task, completion 路径)。"""
    protocol = base._protocol()
    task = base._make_task(protocol)
    built = base._build_attempt(tmp_path, task, protocol)
    return task, built["completion_path"]


# ---------------------------------------------------------------------------
# a) 匹配：validated / effective ok
# ---------------------------------------------------------------------------


def test_matching_physics_identity_validates_ok(tmp_path: Path) -> None:
    """completion 身份与任务期望一致 → validated 正常终态（不被新检查误伤）。"""
    task = _v3_task()
    matching_identity = {
        "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
        "hash": EXPECTED_HASH,
    }
    built = _build_v3_attempt(
        tmp_path,
        task,
        attempt=1,
        completion_identity=matching_identity,
        v12_identity=matching_identity,
    )
    row = verify_attempt_evidence(task, built["completion_path"])
    assert row["validation_status"] == "validated"
    assert row["effective_status"] == "ok"
    assert row["diagnostic_status"] == "known"
    assert row["verified"] is True
    # 合成证据缺少权威拍面 geom 名的持久化字段，禁止据此宣称安全成功；
    # 本用例只验证物理身份绑定不误伤合法记录。
    assert row["success"] is False


# ---------------------------------------------------------------------------
# b) 缺失：v3 正常终态必须携带身份
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "completion_identity",
    [_ABSENT, None],
    ids=["field_absent", "explicit_none"],
)
def test_missing_physics_identity_on_v3_normal_terminal_raises(
    tmp_path: Path, completion_identity: Any
) -> None:
    """v3 ok/failed 正常终态缺失实际物理身份 → 完整性错误，不得 validated。"""
    task = _v3_task()
    built = _build_v3_attempt(
        tmp_path,
        task,
        attempt=1,
        completion_identity=completion_identity,
    )
    with pytest.raises(EvidenceIntegrityError, match="effective_physics_identity"):
        verify_attempt_evidence(task, built["completion_path"])


# ---------------------------------------------------------------------------
# c) 冲突：hash / version 与任务期望不一致
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "conflicting_identity",
    [
        {"version": EFFECTIVE_PHYSICS_IDENTITY_VERSION, "hash": CONFLICT_HASH},
        {"version": "r1d_effective_physics_v0", "hash": EXPECTED_HASH},
    ],
    ids=["hash_mismatch", "version_mismatch"],
)
def test_conflicting_physics_identity_raises(
    tmp_path: Path, conflicting_identity: dict[str, Any]
) -> None:
    """completion 身份 hash/version 与任务期望冲突 → 完整性错误。"""
    task = _v3_task()
    built = _build_v3_attempt(
        tmp_path,
        task,
        attempt=1,
        completion_identity=conflicting_identity,
    )
    with pytest.raises(EvidenceIntegrityError, match="effective_physics_identity"):
        verify_attempt_evidence(task, built["completion_path"])


# ---------------------------------------------------------------------------
# d) v2 legacy 兼容：缺字段不新增强制
# ---------------------------------------------------------------------------


def test_v2_missing_physics_identity_keeps_legacy_compatibility(
    tmp_path: Path,
) -> None:
    """v2 legacy 任务缺身份字段保持既有结果（不新增强制、不误判 invalid）。"""
    task, completion_path = _write_legacy_v2_attempt(tmp_path)
    row = verify_attempt_evidence(task, completion_path)
    assert row["validation_status"] == "validated"
    assert row["effective_status"] == "ok"
    assert row["diagnostic_status"] == "known"
    assert row["success"] is True


# ---------------------------------------------------------------------------
# e) phase：冲突 attempt 隔离为 canonical invalid 行
# ---------------------------------------------------------------------------


def test_phase_isolates_conflicting_attempt_as_invalid_row(
    tmp_path: Path,
) -> None:
    """匹配 attempt 仍为 ok 行；冲突 attempt 变 invalid 行，不进入成功率。"""
    task = _v3_task()
    matching_identity = {
        "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
        "hash": EXPECTED_HASH,
    }
    _build_v3_attempt(
        tmp_path,
        task,
        attempt=1,
        completion_identity=matching_identity,
    )
    _build_v3_attempt(
        tmp_path,
        task,
        attempt=2,
        completion_identity={
            "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
            "hash": CONFLICT_HASH,
        },
    )
    tasks_path = _write_tasks_file(tmp_path, task)
    rows = collect_phase_canonical_rows(
        tasks_path, [task], campaign_root=tmp_path
    )
    assert [row["attempt_id"] for row in rows] == ["attempt-0001", "attempt-0002"]
    good, conflict = rows
    assert good["validation_status"] == "validated"
    assert good["effective_status"] == "ok"
    assert good["success"] is False
    assert conflict["status"] == "invalid"
    assert conflict["effective_status"] == "invalid"
    assert conflict["validation_status"] == "invalid"
    assert conflict["diagnostic_status"] == "unknown"
    assert conflict["error_kind"] == "artifact_integrity_error"
    assert conflict["success"] is False
    assert conflict["verified"] is False
    # 冲突行不得进入 ok 行与成功率分子。
    ok_rows = [row for row in rows if row["status"] == "ok"]
    assert [row["attempt_id"] for row in ok_rows] == ["attempt-0001"]
    assert sum(1 for row in rows if row["success"]) == 0


# ---------------------------------------------------------------------------
# f) completion 与 v12 产物同时带身份：同源一致
# ---------------------------------------------------------------------------


def test_v12_artifact_identity_conflict_with_task_raises(tmp_path: Path) -> None:
    """completion 与 v12 产物都带身份时必须由同一入口核对，冲突即阻断。"""
    task = _v3_task()
    matching_identity = {
        "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
        "hash": EXPECTED_HASH,
    }
    built = _build_v3_attempt(
        tmp_path,
        task,
        attempt=1,
        completion_identity=matching_identity,
        v12_identity={
            "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
            "hash": CONFLICT_HASH,
        },
    )
    with pytest.raises(EvidenceIntegrityError, match="physics_identity"):
        verify_attempt_evidence(task, built["completion_path"])
