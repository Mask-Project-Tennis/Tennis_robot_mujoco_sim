"""S12 补齐：v3 task 可执行身份贯通（真实 ``write_input_validation`` 调用链）。

覆盖合同 S12/B6 §5：

1. v3 ``TaskSpec`` 经 ``attempt_records.write_input_validation`` 成功，写出的
   输入验证记录身份六键与 v3 科学载荷摘要一致；
2. v3 篡改（评分合同版本、生效物理摘要格式、协议内容与摘要不符）被拒绝；
   正常构造器在 ``__post_init__`` 即拒绝，绕过构造器的篡改由
   ``_require_executable_task`` 防御；
3. v2 显式 legacy 可执行边界保持 B5 前语义（``task_payload_sha256`` 非空 +
   ``assert_task_executable``），task_id/campaign_id 不因新逻辑改变；
4. v1 旧任务仍被拒绝，错误消息列出可用版本。

测试只构造合成 ``TaskSpec`` 与协议，不运行仿真、不写 campaign。
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.exp.r1d_tuning_evidence import (
    INPUT_VALIDATION_NAME,
    read_input_validation,
    write_input_validation,
)
from scripts.exp.r1d_tuning_schema import (
    SCORING_CONTRACT_VERSION,
    TASK_IDENTITY_V2_FIELDS,
    TASK_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    PhysicalCondition,
    TaskSpec,
    build_task_identity,
    build_task_payload,
    compute_task_id,
    sha256_payload,
    task_payload_digest,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol as ProtocolType

#: v3 合成任务使用的生效物理身份摘要（合法 64 位小写十六进制）。
_EFFECTIVE_PHYSICS_HASH = "e" * 64
#: 固定代码/物理模型摘要（与证据测试既有合成口径一致）。
_CODE_IDENTITY_HASH = "c" * 64
_PHYSICS_MODEL_HASH = "d" * 64
#: 合成 v2 任务的冻结 task_id（B6 变更前后的合同常量；本文件不改变身份算法，
#: 该常量防止后续无意改动 v2 身份/载荷顺序）。
_V2_TASK_ID_LITERAL = (
    "0ea44159cb1f41ddf714e21e3de86c4957fced9452862a7da235c2993a7001f7"
)


def _protocol() -> ProtocolType:
    """小规模评价协议（只用于构造可执行任务身份）。"""
    return ProtocolType(
        total_steps=5,
        min_post_contact_steps=2,
        contact_deadline_step=3,
        settle_window_steps=2,
        k_hit_remaining=1,
        recovery_hold=True,
    )


def _physical_condition() -> PhysicalCondition:
    """合成标称物理条件。"""
    return PhysicalCondition(
        condition_id="nominal",
        damping_scale=1.0,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
    )


def _make_task(*, schema_version: str) -> TaskSpec:
    """构造指定 schema 版本的可执行任务（走真实构造器校验）。"""
    protocol = _protocol()
    physical = _physical_condition()
    is_v3 = schema_version == TASK_SCHEMA_VERSION_V3
    payload = build_task_payload(
        mode="torque",
        effective_config={"tag": "unit-test"},
        task_overrides={},
        ball_initial_state={
            "position": [0.0, 0.0, 1.0],
            "velocity": [1.0, 0.0, 0.0],
        },
        physics_condition=physical.to_dict(),
        evaluation_protocol=protocol.to_dict(),
        schema_version=schema_version,
        evaluation_contract_version=SCORING_CONTRACT_VERSION if is_v3 else None,
        effective_physics_hash=_EFFECTIVE_PHYSICS_HASH if is_v3 else None,
    )
    payload_sha256 = task_payload_digest(payload)
    identity = build_task_identity(
        code_identity_hash=_CODE_IDENTITY_HASH,
        physics_model_hash=_PHYSICS_MODEL_HASH,
        mode="torque",
        candidate_id="cand-a",
        case_id="case-1",
        physics_condition=physical,
        evaluation_protocol_hash=protocol.hash,
        phase="P0",
        campaign_id="camp-test",
        payload_sha256=payload_sha256,
        evaluation_contract_version=SCORING_CONTRACT_VERSION if is_v3 else None,
        effective_physics_hash=_EFFECTIVE_PHYSICS_HASH if is_v3 else None,
    )
    return TaskSpec(
        schema_version=schema_version,
        task_id=compute_task_id(identity),
        campaign_id="camp-test",
        phase="P0",
        mode="torque",
        candidate_id="cand-a",
        case_id="case-1",
        physics_condition_id=physical.condition_id,
        evaluation_protocol_hash=protocol.hash,
        code_identity_hash=_CODE_IDENTITY_HASH,
        physics_model_hash=_PHYSICS_MODEL_HASH,
        identity=identity,
        argv=("--seed", "42"),
        task_overrides={},
        effective_config={"tag": "unit-test"},
        ball_initial_state={
            "position": (0.0, 0.0, 1.0),
            "velocity": (1.0, 0.0, 0.0),
        },
        physics_condition=physical.to_dict(),
        evaluation_protocol=protocol.to_dict(),
        inputs={},
        task_payload_sha256=payload_sha256,
        evaluation_contract_version=(
            SCORING_CONTRACT_VERSION if is_v3 else None
        ),
        effective_physics_hash=_EFFECTIVE_PHYSICS_HASH if is_v3 else None,
    )


def _make_v1_task() -> TaskSpec:
    """构造只读 v1 旧任务（可解析但不可执行）。"""
    protocol = _protocol()
    physical = _physical_condition()
    identity = build_task_identity(
        code_identity_hash=_CODE_IDENTITY_HASH,
        physics_model_hash=_PHYSICS_MODEL_HASH,
        mode="torque",
        candidate_id="cand-a",
        case_id="case-1",
        physics_condition=physical,
        evaluation_protocol_hash=protocol.hash,
    )
    return TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(identity),
        campaign_id="camp-test",
        phase="P0",
        mode="torque",
        candidate_id="cand-a",
        case_id="case-1",
        physics_condition_id=physical.condition_id,
        evaluation_protocol_hash=protocol.hash,
        code_identity_hash=_CODE_IDENTITY_HASH,
        physics_model_hash=_PHYSICS_MODEL_HASH,
        identity=identity,
        argv=("--seed", "42"),
        task_overrides={},
        effective_config={"tag": "unit-test"},
        ball_initial_state={
            "position": (0.0, 0.0, 1.0),
            "velocity": (1.0, 0.0, 0.0),
        },
        physics_condition=physical.to_dict(),
        evaluation_protocol=protocol.to_dict(),
        inputs={},
    )


def _manifests(task: TaskSpec) -> str:
    """写 ``validated=True`` 记录所需的输入清单摘要。"""
    return sha256_payload({"fake_inputs": task.task_id})


# ---------------------------------------------------------------------------
# v3 成功路径
# ---------------------------------------------------------------------------


def test_v3_task_writes_input_validation_with_correct_identity(
    tmp_path: Path,
) -> None:
    """v3 任务经真实写入口成功，记录身份六键绑定 v3 科学载荷摘要。"""
    task = _make_task(schema_version=TASK_SCHEMA_VERSION_V3)
    attempt_dir = tmp_path / "attempt-0001"

    path = write_input_validation(
        task,
        attempt_dir,
        input_manifest_hash=_manifests(task),
        source="task_identity",
    )

    assert path == attempt_dir / INPUT_VALIDATION_NAME
    payload = read_input_validation(attempt_dir)
    assert payload is not None
    assert payload["campaign_id"] == task.campaign_id
    assert payload["task_id"] == task.task_id
    assert payload["attempt_id"] == "attempt-0001"
    assert payload["code_identity_hash"] == task.code_identity_hash
    assert payload["task_payload_hash"] == task.task_payload_sha256
    assert payload["protocol_hash"] == task.evaluation_protocol_hash
    assert payload["validated"] is True
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == payload


# ---------------------------------------------------------------------------
# v3 篡改拒绝
# ---------------------------------------------------------------------------


def test_v3_task_constructor_rejects_other_contract_version() -> None:
    """v3 任务正常构造器拒绝非当前评分合同版本（不放松严格校验）。"""
    task = _make_task(schema_version=TASK_SCHEMA_VERSION_V3)
    with pytest.raises(ValueError, match="evaluation_contract_version"):
        dataclasses.replace(task, evaluation_contract_version="legacy_v1")


def test_v3_task_constructor_rejects_bad_effective_physics_hash() -> None:
    """v3 任务正常构造器拒绝非 64 位小写十六进制的生效物理摘要。"""
    task = _make_task(schema_version=TASK_SCHEMA_VERSION_V3)
    with pytest.raises(ValueError, match="effective_physics_hash"):
        dataclasses.replace(task, effective_physics_hash="not-a-sha256")


def test_v3_other_contract_version_rejected_at_write_boundary(
    tmp_path: Path,
) -> None:
    """绕过构造器的评分合同版本篡改被写入口防御。"""
    task = _make_task(schema_version=TASK_SCHEMA_VERSION_V3)
    object.__setattr__(
        task, "evaluation_contract_version", "r1d_execution_safety_v2"
    )
    with pytest.raises(ValueError, match="evaluation_contract_version"):
        write_input_validation(
            task, tmp_path / "attempt-0001", input_manifest_hash=_manifests(task)
        )


def test_v3_bad_effective_physics_hash_rejected_at_write_boundary(
    tmp_path: Path,
) -> None:
    """绕过构造器的生效物理摘要格式篡改被写入口防御。"""
    task = _make_task(schema_version=TASK_SCHEMA_VERSION_V3)
    object.__setattr__(task, "effective_physics_hash", "ABC")
    with pytest.raises(ValueError, match="effective_physics_hash"):
        write_input_validation(
            task, tmp_path / "attempt-0001", input_manifest_hash=_manifests(task)
        )


def test_v3_protocol_hash_mismatch_rejected_at_write_boundary(
    tmp_path: Path,
) -> None:
    """协议内容被篡改而顶层摘要未更新时，写入口必须拒绝。"""
    task = _make_task(schema_version=TASK_SCHEMA_VERSION_V3)
    tampered_protocol: dict[str, Any] = dict(task.evaluation_protocol)
    tampered_protocol["total_steps"] = int(tampered_protocol["total_steps"]) + 1
    object.__setattr__(task, "evaluation_protocol", tampered_protocol)
    with pytest.raises(
        ValueError, match="evaluation_protocol_hash 与协议内容不一致"
    ):
        write_input_validation(
            task, tmp_path / "attempt-0001", input_manifest_hash=_manifests(task)
        )


# ---------------------------------------------------------------------------
# v2 legacy 边界与 v1 拒绝
# ---------------------------------------------------------------------------


def test_v2_legacy_task_still_writable_and_identity_unchanged(
    tmp_path: Path,
) -> None:
    """v2 显式 legacy 任务仍可写；task_id/campaign_id/载荷摘要不变。"""
    task = _make_task(schema_version=TASK_SCHEMA_VERSION_V2)
    assert task.schema_version == TASK_SCHEMA_VERSION_V2
    assert task.evaluation_contract_version is None
    assert task.effective_physics_hash is None
    assert set(task.identity) == set(TASK_IDENTITY_V2_FIELDS)
    assert task.task_id == _V2_TASK_ID_LITERAL
    assert task.campaign_id == "camp-test"
    on_disk = task.to_dict()
    assert "evaluation_contract_version" not in on_disk
    assert "effective_physics_hash" not in on_disk

    attempt_dir = tmp_path / "attempt-0001"
    write_input_validation(
        task, attempt_dir, input_manifest_hash=_manifests(task)
    )
    payload = read_input_validation(attempt_dir)
    assert payload is not None
    assert payload["task_payload_hash"] == task.task_payload_sha256
    assert "evaluation_contract_version" not in payload
    assert "effective_physics_hash" not in payload


def test_v1_task_still_rejected_with_available_versions(
    tmp_path: Path,
) -> None:
    """v1 旧任务不可执行，消息给出可用的 v2/v3 版本。"""
    task = _make_v1_task()
    with pytest.raises(ValueError) as excinfo:
        write_input_validation(
            task, tmp_path / "attempt-0001", input_manifest_hash=_manifests(task)
        )
    message = str(excinfo.value)
    assert TASK_SCHEMA_VERSION_V2 in message
    assert TASK_SCHEMA_VERSION_V3 in message
