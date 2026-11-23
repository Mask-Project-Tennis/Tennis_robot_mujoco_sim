"""B5/S12：证据校验的评分合同版本解析与不可达证据版本一致性。

覆盖：

* ``_resolve_rescore_contract_version`` 的解析顺序：显式参数 > completion/
  evaluation 已存版本 > 任务 ``evaluation_contract_version``（v3）> legacy；
  显式/已存冲突与非法版本必须报 :class:`EvidenceIntegrityError`；
* 不可达证据写入/读回必须使用同一评分合同版本：v3（23 键）与 legacy（19 键）
  各自逐键一致，用错版本重算必须被完整性校验拒绝，且禁止伪造不可达结果。
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp.r1d_tuning_cases import build_tasks
from scripts.exp.r1d_tuning_schema import (
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_SAFETY_V2,
    EVALUATION_CONTRACT_VERSION_V3,
    TASK_SCHEMA_VERSION_V3,
    TaskSpec,
    load_campaign,
)
from scripts.exp.tuning_evidence.errors import EvidenceIntegrityError
from scripts.exp.tuning_evidence.verify import (
    _resolve_rescore_contract_version,
    read_unreachable_evidence,
    write_unreachable_evidence,
)
from src.sim.episode.assessment.scoring import evaluate_unreachable
from src.sim.episode.evaluation_protocol import EvaluationProtocol

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"


@pytest.fixture(scope="module")
def campaign():
    """加载冻结 campaign 配置（v2 历史语义，旧 YAML 缺 task_schema_version）。"""
    return load_campaign(CONFIG_PATH)


@pytest.fixture(scope="module")
def v2_task(campaign) -> TaskSpec:
    """一个历史 v2 任务（``evaluation_contract_version`` 为 None）。"""
    return build_tasks(campaign, "P0")[0]


@pytest.fixture(scope="module")
def v3_task(campaign) -> TaskSpec:
    """一个 v3 任务（绑定评分合同版本与有效物理身份摘要）。"""
    campaign_v3 = dataclasses.replace(
        campaign, task_schema_version=TASK_SCHEMA_VERSION_V3
    )
    return build_tasks(campaign_v3, "P0")[0]


def _protocol_of(task: TaskSpec) -> EvaluationProtocol:
    """从任务载荷恢复评价协议对象（测试不可达证据用）。"""
    return EvaluationProtocol.from_dict(task.evaluation_protocol)


def _identity(
    protocol: EvaluationProtocol, task: TaskSpec, *, attempt: str = "attempt-0001"
) -> dict[str, str]:
    """构造证据身份六键（与 ``IDENTITY_KEYS`` 一致）。"""
    return {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": attempt,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": protocol.hash,
        "task_payload_hash": task.task_payload_sha256,
    }


def test_resolve_rescore_contract_version_order(v2_task, v3_task) -> None:
    """解析顺序：显式 > 已存记录 > 任务版本(v3) > legacy。"""
    # 任务默认：v2 任务没有版本字段 → legacy；v3 任务 → v3。
    assert _resolve_rescore_contract_version(v2_task) == (
        EVALUATION_CONTRACT_VERSION_LEGACY
    )
    assert _resolve_rescore_contract_version(v3_task) == (
        EVALUATION_CONTRACT_VERSION_V3
    )

    # 显式参数优先（即使任务本身绑定 v3）。
    assert _resolve_rescore_contract_version(
        v3_task, explicit=EVALUATION_CONTRACT_VERSION_SAFETY_V2
    ) == EVALUATION_CONTRACT_VERSION_SAFETY_V2

    # 已存 evaluation 记录优先于任务版本（旧 v2 结果必须按 v2 重评分）。
    assert _resolve_rescore_contract_version(
        v3_task,
        recorded_evaluation={
            "evaluation_contract_version": EVALUATION_CONTRACT_VERSION_SAFETY_V2
        },
    ) == EVALUATION_CONTRACT_VERSION_SAFETY_V2
    assert _resolve_rescore_contract_version(
        v2_task,
        recorded_evaluation={
            "evaluation_contract_version": EVALUATION_CONTRACT_VERSION_V3
        },
    ) == EVALUATION_CONTRACT_VERSION_V3

    # 显式参数与已存记录一致 → 正常通过。
    assert _resolve_rescore_contract_version(
        v2_task,
        explicit=EVALUATION_CONTRACT_VERSION_SAFETY_V2,
        recorded_evaluation={
            "evaluation_contract_version": EVALUATION_CONTRACT_VERSION_SAFETY_V2
        },
    ) == EVALUATION_CONTRACT_VERSION_SAFETY_V2

    # 旧 legacy 结果没有版本键 → 回退到任务/legacy，不得误判。
    assert _resolve_rescore_contract_version(
        v2_task, recorded_evaluation={"status": "ok"}
    ) == EVALUATION_CONTRACT_VERSION_LEGACY


def test_resolve_rescore_contract_version_rejects_conflict_and_invalid(
    v2_task,
) -> None:
    """显式/已存版本冲突与非法版本必须被校验层拒绝。"""
    with pytest.raises(EvidenceIntegrityError, match="不一致"):
        _resolve_rescore_contract_version(
            v2_task,
            explicit=EVALUATION_CONTRACT_VERSION_SAFETY_V2,
            recorded_evaluation={
                "evaluation_contract_version": EVALUATION_CONTRACT_VERSION_V3
            },
        )
    with pytest.raises(EvidenceIntegrityError, match="不支持"):
        _resolve_rescore_contract_version(v2_task, explicit="r1d_bogus_v9")
    with pytest.raises(EvidenceIntegrityError, match="不支持"):
        _resolve_rescore_contract_version(
            v2_task,
            recorded_evaluation={"evaluation_contract_version": "r1d_bogus_v9"},
        )


def _write_and_read_unreachable(
    tmp_path: Path,
    task: TaskSpec,
    *,
    evaluation_contract_version: str | None,
) -> tuple[dict[str, Any], EvaluationProtocol]:
    """写入并读回一份不可达证据（同一 attempt 目录与版本）。"""
    protocol = _protocol_of(task)
    identity = _identity(protocol, task)
    destination = tmp_path / "attempt-0001"
    evaluation = evaluate_unreachable(
        protocol,
        evaluation_contract_version=evaluation_contract_version,
    )
    artifacts = write_unreachable_evidence(
        evaluation,
        protocol,
        destination,
        identity=identity,
        evaluation_contract_version=evaluation_contract_version,
    )
    restored, restored_protocol = read_unreachable_evidence(
        destination,
        identity=identity,
        artifacts=artifacts,
        evaluation_contract_version=evaluation_contract_version,
    )
    return restored, restored_protocol


def test_unreachable_evidence_v3_roundtrip(tmp_path, v3_task) -> None:
    """v3 不可达证据：23 键逐字节往返一致，用错版本重算必须被拒绝。"""
    restored, protocol = _write_and_read_unreachable(
        tmp_path,
        v3_task,
        evaluation_contract_version=EVALUATION_CONTRACT_VERSION_V3,
    )
    assert protocol.hash == v3_task.evaluation_protocol_hash
    assert restored["evaluation_contract_version"] == (
        EVALUATION_CONTRACT_VERSION_V3
    )
    assert len(restored) == 23
    assert restored["status"] == "failed"
    assert restored["contact_success"] is False
    assert restored["safe_complete_success"] is False
    assert restored["safety_pass"] is False
    assert restored["safety_problems"] == ["safety_evidence_missing"]

    # 用 legacy/无版本重算得到 19 键 → 与存储的 23 键逐键不一致。
    with pytest.raises(EvidenceIntegrityError):
        read_unreachable_evidence(
            tmp_path / "attempt-0001",
            identity=_identity(_protocol_of(v3_task), v3_task),
            artifacts={
                "evidence_json": {
                    "path": "evidence.json",
                    "sha256": None,
                    "size": None,
                }
            },
        )


def test_unreachable_evidence_legacy_roundtrip(tmp_path, v2_task) -> None:
    """legacy 不可达证据：19 键往返，显式 v2 重读必须被拒绝。"""
    restored, _ = _write_and_read_unreachable(
        tmp_path,
        v2_task,
        evaluation_contract_version=None,
    )
    assert "evaluation_contract_version" not in restored
    assert len(restored) == 19
    assert restored["failure_reason"] == "ball_unreachable"

    protocol = _protocol_of(v2_task)
    identity = _identity(protocol, v2_task)
    with pytest.raises(EvidenceIntegrityError):
        read_unreachable_evidence(
            tmp_path / "attempt-0001",
            identity=identity,
            artifacts={
                "evidence_json": {
                    "path": "evidence.json",
                    "sha256": None,
                    "size": None,
                }
            },
            evaluation_contract_version=EVALUATION_CONTRACT_VERSION_SAFETY_V2,
        )


def test_write_unreachable_evidence_rejects_fabricated_version(
    tmp_path, v2_task
) -> None:
    """写入时版本与固定失败字典不匹配 → 拒绝伪造不可达结果。"""
    protocol = _protocol_of(v2_task)
    identity = _identity(protocol, v2_task)
    legacy_evaluation = evaluate_unreachable(protocol)
    with pytest.raises(ValueError, match="不一致"):
        write_unreachable_evidence(
            legacy_evaluation,
            protocol,
            tmp_path / "attempt-0001",
            identity=identity,
            evaluation_contract_version=EVALUATION_CONTRACT_VERSION_V3,
        )
