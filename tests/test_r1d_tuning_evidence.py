"""E2d S2 调参原始证据编解码测试。

覆盖合同 B 的八组验收：

1. ``ok`` / ``failed`` 两种完整证据 write → read → ``evaluate_evidence`` 全字典相等；
2. 原始 NaN/Inf 保留（tau 早期 NaN、TCP NaN、事件 time/distance 非有限、
   wall_time 有限/None/Inf），JSON 不含 NaN/Infinity 字面量；
3. ``None`` 与“缺失”严格区分（显式 None 读回 None，presence=false 不洗成 0.0）；
4. dirty 摘要/身份/artifact size 篡改 → 读取抛错；
5. 路径越界（``../``/绝对路径）拒绝，``allow_pickle=False`` 生效；
6. 不可达专门格式 success=false 且 write/read 往返一致；
7. resolution/input_validation 语义（缺失 → unknown；record_sha256 冲突抛错；
   validated + timeout 保留诊断但主成功 false 等）；
8. import 纯统计（subprocess 内 ``sys.modules`` 无 ``mujoco``、import 不写文件）。

测试只使用少量合成 :class:`EvaluationEvidence`（结构来自 records.py 真实
类型），不运行完整仿真、不伪造 freeze。
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.exp import r1d_tuning_evidence as evidence_module
from scripts.exp.r1d_tuning_evidence import (
    ATTEMPT_RESOLUTION_NAME,
    ATTEMPT_RESOLUTION_SCHEMA,
    EVIDENCE_JSON_ARTIFACT,
    EVIDENCE_NPZ_ARTIFACT,
    EVIDENCE_NPZ_NAME,
    INPUT_VALIDATION_NAME,
    INPUT_VALIDATION_SCHEMA,
    AttemptResolutionError,
    EvidenceIdentityError,
    EvidenceIncompleteError,
    EvidenceIntegrityError,
    _record_digest,
    collect_phase_canonical_rows,
    read_attempt_resolution,
    read_evaluation_evidence,
    read_input_validation,
    read_unreachable_evidence,
    verify_attempt_evidence,
    write_attempt_resolution,
    write_evaluation_evidence,
    write_input_validation,
    write_unreachable_evidence,
)
from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION_V2,
    AttemptResult,
    PhysicalCondition,
    TaskSpec,
    atomic_write_json,
    build_task_identity,
    compute_task_id,
    sha256_file,
    sha256_payload,
    task_payload_digest,
)
from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.assessment.scoring import evaluate_evidence, evaluate_unreachable
from src.sim.episode.evaluation_protocol import EvaluationProtocol

REPO_ROOT = Path(__file__).resolve().parents[1]
NQ = 4
NU = 2
STEPS = 5
FAILED_STEPS = 3


# ---------------------------------------------------------------------------
# 合成数据工厂
# ---------------------------------------------------------------------------


def _protocol(**overrides: Any) -> EvaluationProtocol:
    """小规模评价协议：总步数 5，使 ok/failed 都可在合成数据上构造。"""
    values: dict[str, Any] = {
        "total_steps": STEPS,
        "min_post_contact_steps": 2,
        "contact_deadline_step": 3,
        "settle_window_steps": 2,
        "k_hit_remaining": 1,
        "recovery_hold": True,
    }
    values.update(overrides)
    return EvaluationProtocol(**values)


def _contact(**overrides: Any) -> ContactEvidence:
    """构造合格拍面接触事件。"""
    values: dict[str, Any] = {
        "step": 0,
        "time_s": 0.01,
        "ball_geom_name": "ball",
        "other_geom_name": "racket_face",
        "surface_kind": "face",
        "distance_m": 0.0,
        "face_speed_m_s": 1.0,
        "physical_contact": True,
        "hit_type": "active",
    }
    values.update(overrides)
    return ContactEvidence(**values)


def _histories(
    steps: int,
) -> dict[str, Any]:
    """构造长度对齐的完整历史（数值全零，便于逐键比较）。"""
    return {
        "x_history": np.zeros((steps, 2 * NQ), dtype=np.float64),
        "u_history": np.zeros((steps, NU), dtype=np.float64),
        "ball_pos_history": np.zeros((steps, 3), dtype=np.float64),
        "ball_vel_history": np.zeros((steps, 3), dtype=np.float64),
        "tcp_speed_history": np.zeros(steps, dtype=np.float64),
        "tau_history": np.zeros((steps, NU), dtype=np.float64),
    }


def _evidence(steps: int = STEPS, **overrides: Any) -> EvaluationEvidence:
    """构造完整 EvaluationEvidence（合成数据，不跑仿真）。"""
    values: dict[str, Any] = {
        "nq": NQ,
        "nu": NU,
        "dt": 0.005,
        "history_includes_initial_state": False,
        **_histories(steps),
        "contact_events": (_contact(),),
        "q_lower": np.full(NQ, -1.0),
        "q_upper": np.full(NQ, 1.0),
        "qdot_max": np.full(NQ, 2.0),
        "run_metrics": {
            "total_steps": STEPS,
            "safe_steps": STEPS,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        },
        "last_stop_reason": None,
        "recovery": RecoveryOutcome(0, steps, steps),
        "wall_time_s": 1.5,
    }
    values.update(overrides)
    return EvaluationEvidence(**values)


def _failed_evidence() -> EvaluationEvidence:
    """未跑满总步数的失败证据（status=failed，safe_complete=false）。"""
    return _evidence(
        steps=FAILED_STEPS,
        contact_events=(),
        run_metrics={
            "total_steps": STEPS,
            "safe_steps": FAILED_STEPS,
            "mpc_done": False,
            "stop_reason": "deadline",
            "unsafe": False,
        },
    )


def _make_task(
    protocol: EvaluationProtocol,
    *,
    campaign_id: str = "camp-test",
    phase: str = "P0",
    mode: str = "torque",
    candidate_id: str = "cand-a",
    case_id: str = "case-1",
) -> TaskSpec:
    """构造 v2 可执行 TaskSpec（真实 S1 校验路径，不绕过 __post_init__）。"""
    physical = PhysicalCondition(
        condition_id="nominal",
        damping_scale=1.0,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
    )
    science_payload = {
        "mode": mode,
        "effective_config": {"tag": "unit-test"},
        "task_overrides": {},
        "ball_initial_state": {
            "position": [0.0, 0.0, 1.0],
            "velocity": [1.0, 0.0, 0.0],
        },
        "physics_condition": physical.to_dict(),
        "evaluation_protocol": protocol.to_dict(),
    }
    payload_sha256 = task_payload_digest(science_payload)
    identity = build_task_identity(
        code_identity_hash="c" * 64,
        physics_model_hash="d" * 64,
        mode=mode,
        candidate_id=candidate_id,
        case_id=case_id,
        physics_condition=physical,
        evaluation_protocol_hash=protocol.hash,
        phase=phase,
        campaign_id=campaign_id,
        payload_sha256=payload_sha256,
    )
    return TaskSpec(
        schema_version=TASK_SCHEMA_VERSION_V2,
        task_id=compute_task_id(identity),
        campaign_id=campaign_id,
        phase=phase,
        mode=mode,
        candidate_id=candidate_id,
        case_id=case_id,
        physics_condition_id=physical.condition_id,
        evaluation_protocol_hash=protocol.hash,
        code_identity_hash="c" * 64,
        physics_model_hash="d" * 64,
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
    )


def _attempt_identity(attempt_name: str, task: TaskSpec) -> dict[str, str]:
    """由 TaskSpec 构造证据身份六键。"""
    return {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": attempt_name,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": str(task.task_payload_sha256),
    }


def _strict_loads(text: str) -> Any:
    """json.loads，但遇到 NaN/Infinity 字面量立即失败。"""

    def reject(token: str) -> Any:
        raise AssertionError(f"JSON 含非标准常量：{token}")

    return json.loads(text, parse_constant=reject)


def _read_json(path: Path) -> Any:
    """读取 JSON（严格模式）。"""
    return _strict_loads(path.read_text(encoding="utf-8"))


def _artifact(path: Path) -> dict[str, Any]:
    """构造 completion artifacts 条目。"""
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# 证据写入/读回
# ---------------------------------------------------------------------------


def _write_evidence(
    attempt_dir: Path, task: TaskSpec, protocol: EvaluationProtocol, evidence: EvaluationEvidence
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, str]]:
    """写完整证据 + evaluation.json，返回 (artifacts, evaluation, identity)。"""
    identity = _attempt_identity(attempt_dir.name, task)
    artifacts = write_evaluation_evidence(
        evidence, protocol, attempt_dir, identity=identity
    )
    evaluation = evaluate_evidence(evidence, protocol)
    evaluation_path = attempt_dir / "evaluation.json"
    atomic_write_json(evaluation_path, evaluation)
    combined = dict(artifacts)
    combined["evaluation"] = _artifact(evaluation_path)
    return combined, evaluation, identity


def test_roundtrip_rescore_ok_and_failed(tmp_path: Path) -> None:
    """ok/failed 完整证据 write→read→evaluate 全字典逐键相等。"""
    protocol = _protocol()
    task = _make_task(protocol)
    cases = (
        ("attempt-0001", _evidence(), "ok"),
        ("attempt-0002", _failed_evidence(), "failed"),
    )
    for attempt_name, original, expected_status in cases:
        attempt_dir = tmp_path / attempt_name
        artifacts = write_evaluation_evidence(
            original,
            protocol,
            attempt_dir,
            identity=_attempt_identity(attempt_name, task),
        )
        # S2 只写证据，不写 completion
        assert not (attempt_dir / "completion.json").exists()
        assert set(artifacts) == {EVIDENCE_JSON_ARTIFACT, EVIDENCE_NPZ_ARTIFACT}
        assert artifacts[EVIDENCE_JSON_ARTIFACT]["path"] == "evidence.json"
        assert artifacts[EVIDENCE_NPZ_ARTIFACT]["path"] == "evidence.npz"
        assert (attempt_dir / "evidence.npz").is_file()

        readback, read_protocol = read_evaluation_evidence(
            attempt_dir,
            identity=_attempt_identity(attempt_name, task),
            artifacts=artifacts,
        )
        original_evaluation = evaluate_evidence(original, protocol)
        read_evaluation = evaluate_evidence(readback, read_protocol)
        assert read_evaluation == original_evaluation  # 完整字典，不只比 success
        assert read_evaluation["status"] == expected_status
        # 数组/标量逐字段保真
        np.testing.assert_array_equal(readback.x_history, np.asarray(original.x_history))
        np.testing.assert_array_equal(readback.q_lower, original.q_lower)
        assert readback.contact_events == original.contact_events
        assert readback.recovery == original.recovery
        assert readback.run_metrics == original.run_metrics
        assert readback.wall_time_s == original.wall_time_s


def test_nan_inf_preserved_in_npz_and_tagged_in_json(tmp_path: Path) -> None:
    """原始 NaN/Inf 保留：tau/TCP/事件/wall_time；JSON 用标签且无 NaN 字面量。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    tau = np.zeros((STEPS, NU), dtype=np.float64)
    tau[0, 0] = math.nan
    tcp = np.zeros(STEPS, dtype=np.float64)
    tcp[2] = math.nan
    event = _contact(time_s=math.nan, distance_m=math.inf, face_speed_m_s=-math.inf)
    original = _evidence(
        tau_history=tau,
        tcp_speed_history=tcp,
        contact_events=(event,),
        wall_time_s=math.inf,
    )
    artifacts = write_evaluation_evidence(
        original, protocol, attempt_dir, identity=_attempt_identity(attempt_name, task)
    )
    raw = _read_json(attempt_dir / "evidence.json")
    assert raw["wall_time_s"] == {"nonfinite": "+inf"}
    assert raw["contact_events"][0]["time_s"] == {"nonfinite": "nan"}
    assert raw["contact_events"][0]["distance_m"] == {"nonfinite": "+inf"}
    assert raw["contact_events"][0]["face_speed_m_s"] == {"nonfinite": "-inf"}

    readback, _ = read_evaluation_evidence(
        attempt_dir,
        identity=_attempt_identity(attempt_name, task),
        artifacts=artifacts,
    )
    assert math.isnan(readback.tau_history[0, 0])
    assert math.isnan(readback.tcp_speed_history[2])
    assert math.isnan(readback.contact_events[0].time_s)
    assert readback.contact_events[0].distance_m == math.inf
    assert math.isinf(readback.wall_time_s) and readback.wall_time_s > 0
    # NPZ 以 allow_pickle=False 读回原值
    with np.load(attempt_dir / "evidence.npz", allow_pickle=False) as data:
        assert math.isnan(float(data["tau"][0, 0]))
        assert math.isnan(float(data["TCP"][2]))
    # 评分重算可直接消费（NaN 触发数值失败来源，而不是编码错误）
    rescored = evaluate_evidence(readback, protocol)
    assert "tau_history" in rescored["safety"]["numerical_failure_sources"]

    # wall_time_s=None 与 NaN 区分：None 仍为 JSON null
    none_dir = tmp_path / "attempt-0002"
    none_evidence = _evidence(
        steps=FAILED_STEPS,
        contact_events=(_contact(distance_m=None),),
        wall_time_s=None,
    )
    none_artifacts = write_evaluation_evidence(
        none_evidence,
        protocol,
        none_dir,
        identity=_attempt_identity("attempt-0002", task),
    )
    none_raw = _read_json(none_dir / "evidence.json")
    assert none_raw["wall_time_s"] is None
    assert none_raw["contact_events"][0]["distance_m"] is None
    none_readback, _ = read_evaluation_evidence(
        none_dir,
        identity=_attempt_identity("attempt-0002", task),
        artifacts=none_artifacts,
    )
    assert none_readback.wall_time_s is None
    assert none_readback.contact_events[0].distance_m is None


def test_none_versus_missing_not_washed_to_zero(tmp_path: Path) -> None:
    """显式 None 读回 None；缺失数组/指标用 presence=false 表示，不洗成 0.0。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    event = _contact(time_s=None, face_speed_m_s=None, distance_m=None)
    original = _evidence(
        steps=FAILED_STEPS,
        contact_events=(event,),
        tau_history=None,
        run_metrics={
            "total_steps": STEPS,
            "safe_steps": FAILED_STEPS,
            "stop_reason": "deadline",
            "unsafe": False,
        },
    )
    artifacts = write_evaluation_evidence(
        original, protocol, attempt_dir, identity=_attempt_identity(attempt_name, task)
    )
    raw = _read_json(attempt_dir / "evidence.json")
    assert raw["arrays_presence"]["tau"] is False
    assert raw["arrays_presence"]["X"] is True
    assert raw["run_metrics_presence"]["mpc_done"] is False
    assert raw["run_metrics_presence"]["total_steps"] is True
    assert raw["contact_events"][0]["time_s"] is None
    readback, _ = read_evaluation_evidence(
        attempt_dir,
        identity=_attempt_identity(attempt_name, task),
        artifacts=artifacts,
    )
    assert readback.contact_events[0].time_s is None
    assert readback.contact_events[0].face_speed_m_s is None
    assert readback.tau_history is None
    assert "mpc_done" not in readback.run_metrics


def test_missing_required_array_raises_incomplete(tmp_path: Path) -> None:
    """缺少可重评分必需数组 → EvidenceIncompleteError，不静默按空数组处理。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    artifacts = write_evaluation_evidence(
        _evidence(), protocol, attempt_dir, identity=_attempt_identity(attempt_name, task)
    )
    # 篡改 JSON：把 X 的 presence 改为 False，并同步更新 artifact 摘要（攻击者能力）
    payload = _read_json(attempt_dir / "evidence.json")
    payload["arrays_presence"]["X"] = False
    atomic_write_json(attempt_dir / "evidence.json", payload)
    artifacts = dict(artifacts)
    artifacts[EVIDENCE_JSON_ARTIFACT] = _artifact(attempt_dir / "evidence.json")
    with pytest.raises(EvidenceIncompleteError):
        read_evaluation_evidence(
            attempt_dir,
            identity=_attempt_identity(attempt_name, task),
            artifacts=artifacts,
        )


# ---------------------------------------------------------------------------
# 篡改/身份/路径
# ---------------------------------------------------------------------------


def test_dirty_digest_size_and_identity_are_rejected(tmp_path: Path) -> None:
    """摘要/大小/身份任一不符 → 读取抛错（不能降级）。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    identity = _attempt_identity(attempt_name, task)
    artifacts = write_evaluation_evidence(
        _evidence(), protocol, attempt_dir, identity=identity
    )

    # 1) evidence.json 内容被篡改（摘要不符）
    original_text = (attempt_dir / "evidence.json").read_text(encoding="utf-8")
    (attempt_dir / "evidence.json").write_text(original_text + " ", encoding="utf-8")
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(attempt_dir, identity=identity, artifacts=artifacts)
    (attempt_dir / "evidence.json").write_text(original_text, encoding="utf-8")

    # 2) NPZ 被篡改
    original_npz = (attempt_dir / "evidence.npz").read_bytes()
    (attempt_dir / "evidence.npz").write_bytes(original_npz + b"\x00")
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(attempt_dir, identity=identity, artifacts=artifacts)
    (attempt_dir / "evidence.npz").write_bytes(original_npz)

    # 3) artifact size 被改写
    broken = dict(artifacts)
    broken[EVIDENCE_JSON_ARTIFACT] = {
        **artifacts[EVIDENCE_JSON_ARTIFACT],
        "size": artifacts[EVIDENCE_JSON_ARTIFACT]["size"] + 1,
    }
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(attempt_dir, identity=identity, artifacts=broken)

    # 4) 身份六键任一不符
    for key in identity:
        wrong_identity = dict(identity)
        wrong_identity[key] = "f" * 64 if key.endswith("hash") else f"other-{key}"
        if key == "attempt":
            wrong_identity[key] = "attempt-9999"
        with pytest.raises(ValueError):
            read_evaluation_evidence(
                attempt_dir, identity=wrong_identity, artifacts=artifacts
            )

    # 5) schema 被篡改（连摘要一起重算，仍然拒绝）
    payload = _read_json(attempt_dir / "evidence.json")
    payload["schema"] = "r1d_tuning_evidence_v0"
    atomic_write_json(attempt_dir / "evidence.json", payload)
    broken = dict(artifacts)
    broken[EVIDENCE_JSON_ARTIFACT] = _artifact(attempt_dir / "evidence.json")
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(attempt_dir, identity=identity, artifacts=broken)


def test_path_escape_and_absolute_paths_rejected(tmp_path: Path) -> None:
    """artifact 路径 ../ 或绝对路径 → 拒绝越界读取。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    identity = _attempt_identity(attempt_name, task)
    artifacts = write_evaluation_evidence(
        _evidence(), protocol, attempt_dir, identity=identity
    )
    outside = tmp_path / "evil.json"
    outside.write_text("{}", encoding="utf-8")

    for bad_path in ("../evil.json", str(outside)):
        broken = dict(artifacts)
        broken[EVIDENCE_JSON_ARTIFACT] = {
            "path": bad_path,
            "sha256": sha256_file(outside),
            "size": outside.stat().st_size,
        }
        with pytest.raises(EvidenceIntegrityError):
            read_evaluation_evidence(attempt_dir, identity=identity, artifacts=broken)


def test_allow_pickle_false_is_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NPZ 以 allow_pickle=False 读取；含 object 数组的 NPZ 被拒绝。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    identity = _attempt_identity(attempt_name, task)
    artifacts = write_evaluation_evidence(
        _evidence(), protocol, attempt_dir, identity=identity
    )
    calls: list[bool] = []
    real_load = np.load

    def spy_load(*args: Any, **kwargs: Any) -> Any:
        calls.append(bool(kwargs.get("allow_pickle", False)))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(evidence_module.np, "load", spy_load)
    read_evaluation_evidence(attempt_dir, identity=identity, artifacts=artifacts)
    assert calls and all(flag is False for flag in calls)

    # 写入 object 数组的 NPZ（保存端允许 pickle，读取端必须拒绝）
    object_npz = attempt_dir / "evidence.npz"
    np.savez_compressed(
        object_npz,
        X=np.array([{"bad": 1}], dtype=object),
        U=np.zeros((1, NU)),
        ball_pos=np.zeros((1, 3)),
        ball_vel=np.zeros((1, 3)),
        TCP=np.zeros(1),
        tau=np.zeros((1, NU)),
        q_lower=np.full(NQ, -1.0),
        q_upper=np.full(NQ, 1.0),
        qdot_max=np.full(NQ, 2.0),
    )
    broken = dict(artifacts)
    broken[EVIDENCE_NPZ_ARTIFACT] = _artifact(object_npz)
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(attempt_dir, identity=identity, artifacts=broken)


# ---------------------------------------------------------------------------
# 不可达专门格式
# ---------------------------------------------------------------------------


def test_unreachable_evidence_roundtrip_and_no_trajectory(tmp_path: Path) -> None:
    """不可达专门格式 success=false，只写 JSON、不伪造轨迹数组。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    identity = _attempt_identity(attempt_name, task)
    evaluation = evaluate_unreachable(protocol, reason="ball_unreachable")
    assert evaluation["safe_complete_success"] is False
    assert evaluation["status"] == "failed"
    artifacts = write_unreachable_evidence(
        evaluation, protocol, attempt_dir, identity=identity
    )
    assert set(artifacts) == {EVIDENCE_JSON_ARTIFACT}
    assert not (attempt_dir / "evidence.npz").exists()
    raw = _read_json(attempt_dir / "evidence.json")
    assert raw["kind"] == "unreachable"
    assert "arrays_presence" not in raw
    readback, read_protocol = read_unreachable_evidence(
        attempt_dir, identity=identity, artifacts=artifacts
    )
    assert readback == evaluation
    assert read_protocol.hash == protocol.hash
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(attempt_dir, identity=identity, artifacts=artifacts)

    # 伪造 success=true 的不可达结果：写入阶段即拒绝
    forged = dict(evaluation)
    forged["safe_complete_success"] = True
    with pytest.raises(ValueError):
        write_unreachable_evidence(
            forged, protocol, tmp_path / "attempt-0002", identity=_attempt_identity("attempt-0002", task)
        )


# ---------------------------------------------------------------------------
# 输入验证 / 运行判定 / verify
# ---------------------------------------------------------------------------


def _build_attempt(
    root: Path,
    task: TaskSpec,
    protocol: EvaluationProtocol,
    *,
    attempt: int = 1,
    evidence: EvaluationEvidence | None = None,
    write_completion: bool = True,
    completion_status: str | None = None,
    write_input_validation_file: bool = True,
    write_resolution: bool = True,
    validation_status: str = "validated",
    effective_status: str = "ok",
    error_kind: str | None = None,
    timed_out: bool = False,
    reason: str | None = None,
    bind_completion: bool = True,
    bind_input_validation: bool = True,
) -> dict[str, Any]:
    """构造一次 attempt 的完整运行产物（completion/证据/记录），供 verify 测试。"""
    attempt_dir = task.attempt_dir(root, attempt)
    original = evidence if evidence is not None else _evidence()
    artifacts, evaluation, _identity = _write_evidence(
        attempt_dir, task, protocol, original
    )
    if write_completion:
        completion = AttemptResult(
            schema_version=ATTEMPT_SCHEMA_VERSION,
            task_id=task.task_id,
            attempt_id=attempt_dir.name,
            status=completion_status or evaluation["status"],
            failure_reason=evaluation["failure_reason"],
            metrics={
                "safe_complete_success": evaluation["safe_complete_success"],
                "status": evaluation["status"],
                "failure_reason": evaluation["failure_reason"],
            },
            artifacts=artifacts,
            wall_time_s=1.5,
            started_utc="2026-11-22T00:00:00Z",
            finished_utc="2026-11-22T00:00:02Z",
            execution_metadata={
                "mode": task.mode,
                "candidate_id": task.candidate_id,
                "case_id": task.case_id,
                "physics_condition_id": task.physics_condition_id,
            },
        )
        completion.save(attempt_dir / "completion.json")
    completion_path = attempt_dir / "completion.json"
    input_validation_path = (
        write_input_validation(task, attempt_dir, input_manifest_hash="e" * 64)
        if write_input_validation_file
        else None
    )
    if write_resolution:
        payload: dict[str, Any] = {
            "task": task.task_id,
            "attempt": attempt_dir.name,
            "input_validation_sha256": (
                sha256_file(input_validation_path)
                if input_validation_path is not None and bind_input_validation
                else None
            ),
            "completion_sha256": (
                sha256_file(completion_path)
                if completion_path.is_file() and bind_completion
                else None
            ),
            "exit_code": None if timed_out else 0,
            "timed_out": timed_out,
            "interrupted": False,
            "effective_status": effective_status,
            "validation_status": validation_status,
            "error_kind": error_kind,
            "reason": reason,
        }
        write_attempt_resolution(attempt_dir, payload)
    return {
        "attempt_dir": attempt_dir,
        "completion_path": completion_path,
        "input_validation_path": input_validation_path,
        "evaluation": evaluation,
        "artifacts": artifacts,
    }


def _validated_ok_row(tmp_path: Path) -> tuple[TaskSpec, dict[str, Any], dict[str, Any]]:
    """构造一条完全有效的 validated ok attempt 并返回 (task, build, row)。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(tmp_path, task, protocol)
    row = verify_attempt_evidence(task, build["completion_path"])
    return task, build, row


def _build_unreachable_attempt(
    root: Path, task: TaskSpec, protocol: EvaluationProtocol
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """构造不可达 attempt：专门证据 + failed completion + 输入验证/运行判定。"""
    attempt_dir = task.attempt_dir(root, 1)
    identity = _attempt_identity(attempt_dir.name, task)
    evaluation = evaluate_unreachable(protocol, reason="ball_unreachable")
    artifacts = dict(
        write_unreachable_evidence(
            evaluation, protocol, attempt_dir, identity=identity
        )
    )
    atomic_write_json(attempt_dir / "evaluation.json", evaluation)
    artifacts["evaluation"] = _artifact(attempt_dir / "evaluation.json")
    completion = AttemptResult(
        schema_version=ATTEMPT_SCHEMA_VERSION,
        task_id=task.task_id,
        attempt_id=attempt_dir.name,
        status="failed",
        failure_reason=evaluation["failure_reason"],
        metrics={"safe_complete_success": False, "status": "failed"},
        artifacts=artifacts,
        wall_time_s=0.1,
        started_utc="2026-11-22T00:00:00Z",
        finished_utc="2026-11-22T00:00:00Z",
        execution_metadata={
            "mode": task.mode,
            "candidate_id": task.candidate_id,
            "case_id": task.case_id,
            "physics_condition_id": task.physics_condition_id,
        },
    )
    completion.save(attempt_dir / "completion.json")
    input_validation_path = write_input_validation(
        task, attempt_dir, input_manifest_hash="e" * 64
    )
    write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": attempt_dir.name,
            "input_validation_sha256": sha256_file(input_validation_path),
            "completion_sha256": sha256_file(attempt_dir / "completion.json"),
            "exit_code": 0,
            "timed_out": False,
            "interrupted": False,
            "effective_status": "failed",
            "validation_status": "validated",
            "error_kind": None,
            "reason": "ball_unreachable",
        },
    )
    return attempt_dir, artifacts, evaluation


def test_verified_unreachable_row_keeps_kind(tmp_path: Path) -> None:
    """回归：不可达规范行 kind 必须是 "unreachable"，不得被覆盖成 "evaluation"。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_dir, artifacts, _evaluation = _build_unreachable_attempt(
        tmp_path, task, protocol
    )
    row = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert row["kind"] == "unreachable"
    assert row["evaluation_schema"] == "r1d_tuning_evaluation_v2"
    assert row["status"] == "failed"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["success"] is False
    assert row["safe_complete_success"] is False
    assert row["contact_success"] is False
    assert row["evaluated_steps"] == 0
    assert row["evidence_sha256"] == sha256_file(attempt_dir / "evidence.json")
    assert row["evidence_npz_sha256"] is None  # 不可达不伪造轨迹数组
    assert artifacts[EVIDENCE_JSON_ARTIFACT]["path"] == "evidence.json"

    # 普通评价证据（ok）仍报告 "evaluation"，修复不能反向污染正常路径
    normal_build = _build_attempt(tmp_path / "normal", task, protocol)
    normal_row = verify_attempt_evidence(task, normal_build["completion_path"])
    assert normal_row["kind"] == "evaluation"
    assert normal_row["status"] == "ok"
    assert normal_row["success"] is True


def test_verified_ok_row_success_and_digest_binding(tmp_path: Path) -> None:
    """正常 ok：success=true，摘要字段绑定真实文件，行可 JSON 序列化。"""
    task, build, row = _validated_ok_row(tmp_path)
    attempt_dir = build["attempt_dir"]
    assert row["task_id"] == task.task_id
    assert row["attempt_id"] == attempt_dir.name
    assert row["status"] == "ok"
    assert row["effective_status"] == "ok"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["safe_complete_success"] is True
    assert row["success"] is True
    assert row["kind"] == "evaluation"
    assert row["evidence_sha256"] == sha256_file(attempt_dir / "evidence.json")
    assert row["evidence_npz_sha256"] == sha256_file(attempt_dir / "evidence.npz")
    assert row["input_validation_sha256"] == sha256_file(
        attempt_dir / INPUT_VALIDATION_NAME
    )
    assert row["completion_sha256"] == sha256_file(attempt_dir / "completion.json")
    assert row["resolution_sha256"] == sha256_file(
        attempt_dir / ATTEMPT_RESOLUTION_NAME
    )
    # evaluation_sha256 是评价字典的 canonical 摘要（不是 evaluation.json 文件摘要）
    assert row["evaluation_sha256"] == sha256_payload(
        json.loads((attempt_dir / "evaluation.json").read_text(encoding="utf-8"))
    )
    assert row["contact_success"] is True
    assert row["settle_ok"] is True
    json.dumps(row, allow_nan=False, sort_keys=True)
    # 行包含评价 contact/safety/settle/metrics 的排序键
    for key in (
        "contact_step",
        "post_contact_steps",
        "unsafe_stop",
        "forbidden_contact",
        "numerical_failure",
        "settle_ok",
        "qdot_ok",
        "tcp_ok",
        "min_joint_margin_rad",
        "max_qdot_rad_s",
        "wall_time_s",
        "evaluated_steps",
        "total_steps",
    ):
        assert key in row


def test_verified_failed_row_requires_full_rescore(tmp_path: Path) -> None:
    """正常 failed：同样要求完整证据并重评分；success 必为 false。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        evidence=_failed_evidence(),
        effective_status="failed",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "failed"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["safe_complete_success"] is False
    assert row["success"] is False
    assert row["evaluated_steps"] == FAILED_STEPS

    # 证据在 completion 落盘后被替换 → 摘要冲突阻断
    npz_path = build["attempt_dir"] / "evidence.npz"
    npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    with pytest.raises(EvidenceIntegrityError):
        verify_attempt_evidence(task, build["completion_path"])


def test_resolution_missing_never_promotes_completion(tmp_path: Path) -> None:
    """resolution 缺失 → status unknown、success=false（不凭 completion 晋级）。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path, task, protocol, write_resolution=False
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "unknown"
    assert row["effective_status"] == "unknown"
    assert row["validation_status"] == "unknown"
    assert row["diagnostic_status"] == "unknown"
    assert row["success"] is False
    assert row["safe_complete_success"] is False
    assert row["failure_reason"] == "resolution_missing"
    assert row["completion_status"] is None  # resolution 缺失时 completion 不被单独采信


def test_resolution_digest_conflict_blocks(tmp_path: Path) -> None:
    """attempt_resolution record_sha256 冲突 → 读取/verify 抛错。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(tmp_path, task, protocol)
    resolution_path = build["attempt_dir"] / ATTEMPT_RESOLUTION_NAME
    payload = _read_json(resolution_path)
    payload["reason"] = "tampered-after-write"
    atomic_write_json(resolution_path, payload)
    with pytest.raises(ValueError):
        read_attempt_resolution(build["attempt_dir"])
    with pytest.raises(ValueError):
        verify_attempt_evidence(task, build["completion_path"])


def test_resolution_is_immutable(tmp_path: Path) -> None:
    """attempt_resolution 已存在时拒绝覆盖。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_dir = task.attempt_dir(tmp_path, 1)
    attempt_dir.mkdir(parents=True)
    payload = {
        "task": task.task_id,
        "attempt": attempt_dir.name,
        "input_validation_sha256": None,
        "completion_sha256": None,
        "exit_code": None,
        "timed_out": False,
        "interrupted": False,
        "effective_status": "unknown",
        "validation_status": "unknown",
        "error_kind": None,
        "reason": None,
    }
    first = write_attempt_resolution(attempt_dir, payload)
    assert first["schema"] == ATTEMPT_RESOLUTION_SCHEMA
    assert read_attempt_resolution(attempt_dir) == first
    with pytest.raises(AttemptResolutionError):
        write_attempt_resolution(attempt_dir, payload)


def test_input_validation_record_roundtrip_and_corruption(tmp_path: Path) -> None:
    """input_validation 写入/读回正常；record_sha256 冲突抛错。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_dir = task.attempt_dir(tmp_path, 1)
    path = write_input_validation(task, attempt_dir, input_manifest_hash="e" * 64)
    assert path == attempt_dir / INPUT_VALIDATION_NAME
    payload = read_input_validation(attempt_dir)
    assert payload is not None
    assert payload["schema"] == INPUT_VALIDATION_SCHEMA
    assert payload["task_payload_hash"] == task.task_payload_sha256
    assert payload["validated"] is True
    # 缺文件 → None
    other_dir = task.attempt_dir(tmp_path, 2)
    other_dir.mkdir(parents=True)
    assert read_input_validation(other_dir) is None
    # 篡改 → 抛错
    tampered = dict(payload)
    tampered["input_manifest_hash"] = "f" * 64
    atomic_write_json(attempt_dir / INPUT_VALIDATION_NAME, tampered)
    with pytest.raises(EvidenceIntegrityError):
        read_input_validation(attempt_dir)


def test_input_validation_missing_downgrades_to_unknown(tmp_path: Path) -> None:
    """resolution 声称 validated 但输入验证记录缺失 → unknown、success=false。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        write_input_validation_file=False,
        effective_status="timeout",
        error_kind="timeout",
        timed_out=True,
        reason="timed_out",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "unknown"
    assert row["validation_status"] == "unknown"
    assert row["diagnostic_status"] == "unknown"
    assert row["success"] is False
    assert row["failure_reason"] == "input_validation_missing"


def test_validated_timeout_with_full_evidence_keeps_diagnostics(tmp_path: Path) -> None:
    """validated + timeout：保留诊断值（known／safe_complete 原值），主成功必 false。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        effective_status="timeout",
        error_kind="timeout",
        timed_out=True,
        reason="wall_timeout",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "timeout"
    assert row["effective_status"] == "timeout"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["safe_complete_success"] is True  # 诊断值来自完整证据重评分
    assert row["success"] is False  # 但主成功必须为 false
    assert row["completion_status"] == "ok"  # 原始 ok completion 被超时覆盖
    assert row["failure_reason"] == "wall_timeout"


def test_validated_timeout_without_completion_is_unknown(tmp_path: Path) -> None:
    """validated + timeout 且无任何 completion/证据 → 诊断 unknown。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_dir = task.attempt_dir(tmp_path, 1)
    attempt_dir.mkdir(parents=True)
    write_input_validation(task, attempt_dir, input_manifest_hash="e" * 64)
    write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": attempt_dir.name,
            "input_validation_sha256": sha256_file(
                attempt_dir / INPUT_VALIDATION_NAME
            ),
            "completion_sha256": None,
            "exit_code": None,
            "timed_out": True,
            "interrupted": False,
            "effective_status": "timeout",
            "validation_status": "validated",
            "error_kind": "timeout",
            "reason": "wall_timeout",
        },
    )
    row = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert row["status"] == "timeout"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "unknown"
    assert row["safe_complete_success"] is False
    assert row["success"] is False
    assert row["completion_status"] is None


def test_invalid_resolution_blocks_without_promotion(tmp_path: Path) -> None:
    """resolution 标记 invalid（产物损坏）→ invalid 行阻断，即使 completion 看似正常。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        write_completion=False,
        validation_status="invalid",
        effective_status="invalid",
        error_kind="artifact_integrity_error",
        reason="digest_mismatch",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "invalid"
    assert row["effective_status"] == "invalid"
    assert row["validation_status"] == "invalid"
    assert row["error_kind"] == "artifact_integrity_error"
    assert row["success"] is False
    assert row["safe_complete_success"] is False
    assert row["diagnostic_status"] == "unknown"
    assert row["failure_reason"] == "digest_mismatch"

    # invalid 但没有任何输入/产物损坏原因 → 身份冲突，不允许静默降级
    bare_dir = task.attempt_dir(tmp_path, 2)
    bare_dir.mkdir(parents=True)
    write_attempt_resolution(
        bare_dir,
        {
            "task": task.task_id,
            "attempt": bare_dir.name,
            "input_validation_sha256": None,
            "completion_sha256": None,
            "exit_code": None,
            "timed_out": False,
            "interrupted": False,
            "effective_status": "invalid",
            "validation_status": "invalid",
            "error_kind": None,
            "reason": "unknown_damage",
        },
    )
    with pytest.raises(EvidenceIdentityError):
        verify_attempt_evidence(task, bare_dir / "completion.json")


def test_interrupted_resolution_is_non_terminal(tmp_path: Path) -> None:
    """主动中断 → interrupted 非终态行，success=false、诊断 unknown。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        write_completion=False,
        validation_status="validated",
        effective_status="interrupted",
        error_kind="interrupted",
        reason="operator_interrupt",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "interrupted"
    assert row["validation_status"] == "validated"
    assert row["error_kind"] == "interrupted"
    assert row["diagnostic_status"] == "unknown"
    assert row["safe_complete_success"] is False
    assert row["success"] is False


def test_validated_execution_error_without_evidence_is_unknown(tmp_path: Path) -> None:
    """validated + execution_error 且无 completion/证据 → 诊断 unknown，主成功 false。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        write_completion=False,
        validation_status="validated",
        effective_status="error",
        error_kind="execution_error",
        reason="worker_crash",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "error"
    assert row["validation_status"] == "validated"
    assert row["error_kind"] == "execution_error"
    assert row["diagnostic_status"] == "unknown"
    assert row["success"] is False
    assert row["safe_complete_success"] is False


def test_validated_execution_error_with_full_evidence_keeps_diagnostics(
    tmp_path: Path,
) -> None:
    """validated + execution_error 但已有完整证据 → 保留诊断值，主成功仍 false。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        completion_status="error",
        validation_status="validated",
        effective_status="error",
        error_kind="execution_error",
        reason="post_process_crash",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "error"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["safe_complete_success"] is True  # 完整证据重评分得到的诊断值
    assert row["success"] is False  # 执行异常不得晋级
    assert row["completion_status"] == "error"


def test_identity_conflict_raises_value_error(tmp_path: Path) -> None:
    """运行判定/输入验证与任务身份冲突 → ValueError（不能降级为 failed/unknown）。"""
    protocol = _protocol()
    task = _make_task(protocol)
    mismatch_task = _make_task(protocol, campaign_id="camp-other")
    build = _build_attempt(tmp_path, task, protocol, write_resolution=False)
    resolution_path = build["attempt_dir"] / ATTEMPT_RESOLUTION_NAME
    # 用另一任务构造的 resolution（attempt 名一致但 task_id 不同）
    write_attempt_resolution(
        build["attempt_dir"],
        {
            "task": mismatch_task.task_id,
            "attempt": build["attempt_dir"].name,
            "input_validation_sha256": None,
            "completion_sha256": sha256_file(build["completion_path"]),
            "exit_code": 0,
            "timed_out": False,
            "interrupted": False,
            "effective_status": "ok",
            "validation_status": "validated",
            "error_kind": None,
            "reason": None,
        },
    )
    assert resolution_path.is_file()
    with pytest.raises(EvidenceIdentityError):
        verify_attempt_evidence(task, build["completion_path"])

    # 输入验证记录被替换成另一任务的身份 → 同样抛错
    other_attempt = mismatch_task.attempt_dir(tmp_path, 1)
    other_attempt.mkdir(parents=True, exist_ok=True)
    (other_attempt / "evidence.json").write_text("{}", encoding="utf-8")
    swapped = _read_json(build["attempt_dir"] / INPUT_VALIDATION_NAME)
    swapped["task_id"] = mismatch_task.task_id
    swapped["task_payload_hash"] = mismatch_task.task_payload_sha256
    swapped["code_identity_hash"] = mismatch_task.code_identity_hash
    swapped["campaign_id"] = mismatch_task.campaign_id
    swapped["protocol_hash"] = mismatch_task.evaluation_protocol_hash
    swapped.pop("record_sha256")
    swapped["record_sha256"] = _record_digest(swapped, record_field="record_sha256")
    atomic_write_json(build["attempt_dir"] / INPUT_VALIDATION_NAME, swapped)
    with pytest.raises(EvidenceIdentityError):
        verify_attempt_evidence(task, build["completion_path"])


def test_v1_task_rejected(tmp_path: Path) -> None:
    """v1 task 不可执行：verify 直接 ValueError。"""
    protocol = _protocol()
    physical = PhysicalCondition(
        condition_id="nominal",
        damping_scale=1.0,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
    )
    v1_identity = build_task_identity(
        code_identity_hash="c" * 64,
        physics_model_hash="d" * 64,
        mode="torque",
        candidate_id="cand-a",
        case_id="case-1",
        physics_condition=physical,
        evaluation_protocol_hash=protocol.hash,
    )
    v1_task = TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(v1_identity),
        campaign_id="camp-test",
        phase="P0",
        mode="torque",
        candidate_id="cand-a",
        case_id="case-1",
        physics_condition_id=physical.condition_id,
        evaluation_protocol_hash=protocol.hash,
        code_identity_hash="c" * 64,
        physics_model_hash="d" * 64,
        identity=v1_identity,
        argv=(),
        task_overrides={},
        effective_config={},
        ball_initial_state={"position": (0.0, 0.0, 1.0)},
        physics_condition=physical.to_dict(),
        evaluation_protocol=protocol.to_dict(),
        inputs={},
    )
    assert v1_task.is_executable is False
    with pytest.raises(ValueError):
        verify_attempt_evidence(v1_task, tmp_path / "attempt-0001" / "completion.json")
    with pytest.raises(ValueError):
        write_input_validation(
            v1_task, tmp_path / "attempt-0001", input_manifest_hash="e" * 64
        )


# ---------------------------------------------------------------------------
# import 纯度
# ---------------------------------------------------------------------------


def test_import_is_light_and_writes_no_files(tmp_path: Path) -> None:
    """subprocess 中 import 不加载 mujoco，且 import 期不写文件。"""
    script = (
        "import sys\n"
        "import scripts.exp.r1d_tuning_evidence\n"
        "bad = sorted(name for name in sys.modules if name == 'mujoco' or "
        "name.startswith('mujoco.'))\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    env = {
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": "/usr/bin:/bin",
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# R1-C §4.1 证据完整性：中断绑定 / 输入隔离 / 规范行收集 / 降级产物损坏
# ---------------------------------------------------------------------------


def test_interrupted_resolution_binding_tamper_raises(tmp_path: Path) -> None:
    """interrupted 分支必须先核验绑定摘要：completion/input 被替换不得降级。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        completion_status="interrupted",
        effective_status="interrupted",
        error_kind="interrupted",
        reason="operator_interrupt",
    )
    attempt_dir = build["attempt_dir"]
    # 先确认未篡改时是合法的非终态行。
    assert verify_attempt_evidence(task, build["completion_path"])["status"] == "interrupted"

    # 篡改 completion.json：摘要与 resolution 绑定值不符，必须抛错而不是 unknown。
    completion_path = build["completion_path"]
    original = completion_path.read_text(encoding="utf-8")
    completion_path.write_text(original + "\n", encoding="utf-8")
    with pytest.raises(EvidenceIntegrityError):
        verify_attempt_evidence(task, completion_path)

    # 恢复 completion，篡改 input_validation.json：同样必须抛错。
    completion_path.write_text(original, encoding="utf-8")
    input_path = attempt_dir / INPUT_VALIDATION_NAME
    original_input = input_path.read_text(encoding="utf-8")
    input_path.write_text(original_input + "\n", encoding="utf-8")
    with pytest.raises(EvidenceIntegrityError):
        verify_attempt_evidence(task, completion_path)


def test_validated_false_input_isolation_returns_invalid_row(tmp_path: Path) -> None:
    """输入校验失败写 validated=False 隔离记录 → 规范行 invalid/input_integrity_error。"""
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_dir = task.attempt_dir(tmp_path, 1)
    attempt_dir.mkdir(parents=True)
    failure = "InputValidationError: 输入清单漂移"
    validation_path = write_input_validation(
        task,
        attempt_dir,
        validated=False,
        failure_reason=failure,
        source="validation_failed",
    )
    record = read_input_validation(attempt_dir)
    assert record is not None
    assert record["validated"] is False
    assert record["failure_reason"] == failure
    assert record["source"] == "validation_failed"
    assert "input_manifest_hash" not in record

    write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": attempt_dir.name,
            "input_validation_sha256": sha256_file(validation_path),
            "completion_sha256": None,
            "exit_code": 0,
            "timed_out": False,
            "interrupted": False,
            "effective_status": "invalid",
            "validation_status": "invalid",
            "error_kind": "input_integrity_error",
            "reason": "input_validation_integrity_error：input_validation_not_validated",
        },
    )
    row = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert row["status"] == "invalid"
    assert row["validation_status"] == "invalid"
    assert row["error_kind"] == "input_integrity_error"
    assert row["diagnostic_status"] == "unknown"
    assert row["success"] is False
    assert row["verified"] is True

    # validated=True 仍必须提供清单摘要；validated=False 不得写空摘要。
    with pytest.raises(ValueError):
        write_input_validation(task, attempt_dir)
    with pytest.raises(ValueError):
        write_input_validation(task, attempt_dir, input_manifest_hash="", validated=False)


def test_collect_phase_canonical_rows_isolates_corrupt_attempt(tmp_path: Path) -> None:
    """collect 收集全部已存在 attempt：坏 completion → invalid 行，空 attempt 不返回。"""
    protocol = _protocol()
    task = _make_task(protocol)
    good = _build_attempt(tmp_path, task, protocol, attempt=1)
    bad_dir = task.attempt_dir(tmp_path, 2)
    bad_dir.mkdir(parents=True)
    (bad_dir / "completion.json").write_text("{broken json", encoding="utf-8")
    empty_dir = task.attempt_dir(tmp_path, 3)
    empty_dir.mkdir(parents=True)
    tasks_path = tmp_path / "tasks"
    tasks_path.mkdir(parents=True)
    tasks_file = tasks_path / "P0.jsonl"
    tasks_file.write_text("{}\n", encoding="utf-8")

    rows = collect_phase_canonical_rows(tasks_file, (task,), campaign_root=tmp_path)
    assert [row["attempt_id"] for row in rows] == [
        good["attempt_dir"].name,
        bad_dir.name,
    ]
    good_row = verify_attempt_evidence(task, good["completion_path"])
    assert rows[0] == good_row
    assert rows[0]["verified"] is True

    bad_row = rows[1]
    assert bad_row["status"] == "invalid"
    assert bad_row["validation_status"] == "invalid"
    assert bad_row["effective_status"] == "invalid"
    assert bad_row["error_kind"] == "artifact_integrity_error"
    assert bad_row["diagnostic_status"] == "unknown"
    assert bad_row["success"] is False
    assert bad_row["verified"] is False
    assert bad_row["legacy"] is False

    # 行必须携带 gates ``_selected_digest`` 的全部稳定键。
    gates_keys = {
        "task_id",
        "attempt_id",
        "phase",
        "mode",
        "candidate_id",
        "case_id",
        "physics_condition_id",
        "status",
        "validation_status",
        "diagnostic_status",
        "success",
        "legacy",
        "verified",
        "task_payload_sha256",
        "evidence_sha256",
        "evidence_npz_sha256",
        "completion_sha256",
        "resolution_sha256",
        "input_validation_sha256",
    }
    for row in rows:
        assert gates_keys <= set(row)

    # tasks_path 接受 str；结果保持 attempt 升序且可重复读取。
    again = collect_phase_canonical_rows(str(tasks_file), (task,), campaign_root=tmp_path)
    assert again == rows


def test_degraded_timeout_declared_artifact_tamper_raises(tmp_path: Path) -> None:
    """timeout 降级诊断：已声明 artifact 摘要损坏必须抛错，不得降级 unknown。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        completion_status="timeout",
        effective_status="timeout",
        error_kind="timeout",
        timed_out=True,
        reason="wall_timeout",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "timeout"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"

    # 篡改 completion 已声明的 evidence.npz：不得被降级为 diagnostic unknown。
    npz_path = build["attempt_dir"] / "evidence.npz"
    npz_path.write_bytes(npz_path.read_bytes() + b"tamper")
    with pytest.raises(EvidenceIntegrityError):
        verify_attempt_evidence(task, build["completion_path"])


# ---------------------------------------------------------------------------
# R2-01：非终态/unknown 也必须核验 completion 已声明产物
# ---------------------------------------------------------------------------


def test_verifier_rejects_corrupt_declared_artifact_on_unknown_attempt(
    tmp_path: Path,
) -> None:
    """unknown 运行判定下，completion 声明的 evidence.npz 损坏必须抛错。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        validation_status="unknown",
        effective_status="unknown",
    )
    # 基线：证据完整时 unknown 是非终态行，不伪造 success/diagnostic。
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "unknown"
    assert row["validation_status"] == "unknown"
    assert row["success"] is False
    assert row["diagnostic_status"] == "unknown"

    npz_path = build["attempt_dir"] / "evidence.npz"
    npz_path.write_bytes(b"broken-unknown-attempt-evidence")
    with pytest.raises(EvidenceIntegrityError):
        verify_attempt_evidence(task, build["completion_path"])


def test_verifier_keeps_legit_interrupted_without_declared_artifacts(
    tmp_path: Path,
) -> None:
    """合法中断且无声明产物：保持 interrupted 非终态，不得误判 invalid。"""
    protocol = _protocol()
    task = _make_task(protocol)
    build = _build_attempt(
        tmp_path,
        task,
        protocol,
        write_completion=False,
        validation_status="validated",
        effective_status="interrupted",
        error_kind="interrupted",
        reason="operator_interrupt",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "interrupted"
    assert row["validation_status"] == "validated"
    assert row["failure_reason"] == "operator_interrupt"
    assert row["success"] is False

    # unknown 且完全没有 completion：同样是合法 unknown 非终态。
    unknown_dir = task.attempt_dir(tmp_path, 2)
    unknown_dir.mkdir(parents=True, exist_ok=True)
    write_input_validation(task, unknown_dir, input_manifest_hash="e" * 64)
    write_attempt_resolution(
        unknown_dir,
        {
            "task": task.task_id,
            "attempt": unknown_dir.name,
            "input_validation_sha256": sha256_file(
                unknown_dir / "input_validation.json"
            ),
            "completion_sha256": None,
            "exit_code": None,
            "timed_out": True,
            "interrupted": False,
            "effective_status": "unknown",
            "validation_status": "unknown",
            "error_kind": None,
            "reason": "timeout_without_validated_input",
        },
    )
    unknown_row = verify_attempt_evidence(
        task, unknown_dir / "completion.json"
    )
    assert unknown_row["status"] == "unknown"
    assert unknown_row["validation_status"] == "unknown"
    assert unknown_row["success"] is False


def _zero_step_evidence() -> EvaluationEvidence:
    """零执行步的生产形态证据：x/ball_pos 保留初始帧，U/tau 等为空列表。"""
    return _evidence(
        steps=0,
        history_includes_initial_state=True,
        x_history=np.zeros((1, 2 * NQ)),
        ball_pos_history=np.zeros((1, 3)),
        ball_vel_history=[],
        tcp_speed_history=[],
        u_history=[],
        tau_history=[],
        contact_events=(),
        run_metrics={
            "total_steps": 0,
            "safe_steps": 0,
            "mpc_done": False,
            "stop_reason": "deadline",
            "unsafe": False,
        },
        recovery=RecoveryOutcome(0, 0, 0),
    )


def _zero_step_storage_shapes() -> dict[str, tuple[int, ...]]:
    """生产零执行步证据写盘后的规范化存储形状。"""
    return {
        "x_history": (1, 2 * NQ),
        "u_history": (0, NU),
        "ball_pos_history": (1, 3),
        "ball_vel_history": (0, 3),
        "tcp_speed_history": (0,),
        "tau_history": (0, NU),
    }


def test_zero_step_serialization_normalizes_empty_history(tmp_path: Path) -> None:
    """E01/PT-R2-02：零执行步一维空历史写盘按字段角色规范化为二维存储。

    生产侧原样传入 ``U_history=[]/tau_history=[]``（不 reshape）：借用输入
    保持不变，仅写出的独立数组按 nq/nu/字段角色规范化（U/tau→(0,NU)、
    ball_vel→(0,3)、TCP 保持一维 (0,)、X 保持初态帧 (1,2NQ)）。读端不做
    规范化而是严格校验，读回→复评→completion/verify 提取闭合；``(1,0)``、
    ``(0,错误列数)``、维度不明、required=None、旧 ``(0,)`` 存储与坏摘要负例
    仍必须拒绝。
    """
    protocol = _protocol()
    task = _make_task(protocol)
    attempt_name = "attempt-0001"
    attempt_dir = tmp_path / attempt_name
    identity = _attempt_identity(attempt_name, task)
    original = _zero_step_evidence()
    borrowed_u = original.u_history
    borrowed_tau = original.tau_history
    assert np.asarray(borrowed_u).shape == (0,)
    assert np.asarray(borrowed_tau).shape == (0,)

    artifacts = write_evaluation_evidence(
        original, protocol, attempt_dir, identity=identity
    )
    # 借用输入不可被就地替换或清洗。
    assert original.u_history is borrowed_u
    assert original.tau_history is borrowed_tau
    assert np.asarray(original.u_history).shape == (0,)
    assert np.asarray(original.tau_history).shape == (0,)

    # 写出的独立 NPZ 数组已是明确二维存储（TCP 保持一维）。
    with np.load(attempt_dir / EVIDENCE_NPZ_NAME, allow_pickle=False) as stored:
        stored_shapes = {name: stored[name].shape for name in stored.files}
    for field_name, expected in {
        "X": (1, 2 * NQ),
        "U": (0, NU),
        "ball_pos": (1, 3),
        "ball_vel": (0, 3),
        "TCP": (0,),
        "tau": (0, NU),
        "q_lower": (NQ,),
        "q_upper": (NQ,),
        "qdot_max": (NQ,),
    }.items():
        assert stored_shapes[field_name] == expected, field_name

    readback, read_protocol = read_evaluation_evidence(
        attempt_dir, identity=identity, artifacts=artifacts
    )
    for field_name, expected in _zero_step_storage_shapes().items():
        assert np.asarray(getattr(readback, field_name)).shape == expected, (
            field_name
        )
    assert readback.history_includes_initial_state is True
    np.testing.assert_array_equal(
        np.asarray(readback.x_history), np.asarray(original.x_history)
    )
    np.testing.assert_array_equal(
        np.asarray(readback.u_history), np.zeros((0, NU))
    )
    np.testing.assert_array_equal(
        np.asarray(readback.tau_history), np.zeros((0, NU))
    )

    original_evaluation = evaluate_evidence(original, protocol)
    read_evaluation = evaluate_evidence(readback, read_protocol)
    assert read_evaluation == original_evaluation
    assert read_evaluation["status"] == "failed"
    assert read_evaluation["safety"]["numerical_failure_sources"] == []
    json.dumps(read_evaluation, allow_nan=False)  # 严格 JSON 可序列化

    # completion + verify（提取）闭合：规范化存储不得升级为产物损坏。
    build = _build_attempt(
        tmp_path / "verify",
        task,
        protocol,
        evidence=_zero_step_evidence(),
        effective_status="failed",
    )
    row = verify_attempt_evidence(task, build["completion_path"])
    assert row["status"] == "failed"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"

    # 零步 X 不含初态：一维空 X 也按 (0, 2nq) 规范化，flag 语义保持。
    no_initial = dataclasses.replace(
        _zero_step_evidence(),
        x_history=[],
        history_includes_initial_state=False,
    )
    no_initial_dir = tmp_path / "attempt-0002"
    no_initial_artifacts = write_evaluation_evidence(
        no_initial,
        protocol,
        no_initial_dir,
        identity=_attempt_identity("attempt-0002", task),
    )
    no_initial_read, _ = read_evaluation_evidence(
        no_initial_dir,
        identity=_attempt_identity("attempt-0002", task),
        artifacts=no_initial_artifacts,
    )
    assert np.asarray(no_initial_read.x_history).shape == (0, 2 * NQ)
    assert no_initial_read.history_includes_initial_state is False

    # 负例 1：错误列数、单例空维、维度不明、required=None 仍必须拒绝。
    bad_write_cases: tuple[tuple[str, dict[str, Any], str], ...] = (
        ("bad-u-columns", {"u_history": np.zeros((0, NU + 1))}, "U 形状"),
        ("bad-u-singleton", {"u_history": np.zeros((1, 0))}, "U 形状"),
        ("bad-u-3d", {"u_history": np.zeros((0, 1, 0))}, "U 形状"),
        ("bad-ball-columns", {"ball_pos_history": np.zeros((0, 2))}, "ball_pos"),
        ("bad-u-none", {"u_history": None}, "不允许为 None"),
    )
    for case_name, overrides, match in bad_write_cases:
        case_dir = tmp_path / case_name
        with pytest.raises(ValueError, match=match):
            write_evaluation_evidence(
                _evidence(steps=0, **overrides),
                protocol,
                case_dir,
                identity=_attempt_identity(case_name, task),
            )

    # 负例 2：旧 (0,) 存储冒充数组在读取期被严格拒绝（读端不做规范化）。
    legacy_npz = attempt_dir / EVIDENCE_NPZ_NAME
    with np.load(legacy_npz, allow_pickle=False) as stored:
        legacy_arrays = {name: stored[name] for name in stored.files}
    legacy_arrays["U"] = np.zeros((0,), dtype=np.float64)
    np.savez_compressed(legacy_npz, **legacy_arrays)
    legacy_artifacts = dict(artifacts)
    legacy_artifacts[EVIDENCE_NPZ_ARTIFACT] = _artifact(legacy_npz)
    with pytest.raises(ValueError, match="读取证据时 U 形状"):
        read_evaluation_evidence(
            attempt_dir, identity=identity, artifacts=legacy_artifacts
        )

    # 负例 3：artifacts 摘要被篡改仍判完整性错误（合法空历史不放宽校验）。
    tampered = dict(artifacts)
    tampered[EVIDENCE_NPZ_ARTIFACT] = {
        **artifacts[EVIDENCE_NPZ_ARTIFACT],
        "sha256": "0" * 64,
    }
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(
            attempt_dir, identity=identity, artifacts=tampered
        )
