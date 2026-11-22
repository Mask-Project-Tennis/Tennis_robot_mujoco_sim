"""R1D 调参阶段门禁测试：闭包、决策 v2、Q0 冻结与阶段启动校验。

本文件只使用临时目录中合成、但结构真实的证据/冻结文件，不触碰生产
campaign 数据；防篡改测试覆盖缺键、改值、改摘要、超量与旧格式拒绝。
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import r1d_tuning_gates as gates
from scripts.exp.r1d_tuning_gates import (
    CANDIDATE_MANIFEST_SCHEMA,
    FIXED_INPUT_MANIFEST_SCHEMA,
    FREEZE_CHECKS,
    FREEZE_REQUIRED_FIELDS,
    FREEZE_SCHEMA,
    PHASE_DECISION_SCHEMA,
    FreezeError,
    GateError,
    PhaseNotClosedError,
    build_candidate_manifest,
    build_fixed_input_manifest,
    installed_environment,
    load_freeze_manifests,
    phase_completion_status,
    save_candidate_manifest,
    validate_freeze,
    validate_phase_decision,
    validate_phase_start,
    verify_task_inputs_against_freeze,
    write_freeze,
    write_phase_decision,
)
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION_V2,
    CampaignConfig,
    PhysicalCondition,
    TaskSpec,
    build_task_identity,
    code_identity_digest,
    compute_physics_model_hash,
    compute_task_id,
    load_campaign,
    sha256_file,
    sha256_payload,
    task_payload_digest,
    write_tasks,
)
from src.robot.model_assets import dependencies as model_dependencies
from src.sim.episode.evaluation_protocol import EvaluationProtocol

SHA = "a" * 64


@pytest.fixture(scope="module")
def campaign() -> CampaignConfig:
    """加载真实 campaign 配置（只读，仅用于 campaign_id 与路径名）。"""
    return load_campaign(REPO_ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml")


def _make_task(
    campaign_id: str,
    *,
    phase: str,
    mode: str,
    candidate_id: str,
    case_id: str | None = None,
    condition_id: str = "nominal",
    code_identity_hash: str = "c" * 64,
    physics_model_hash: str = "p" * 64,
    protocol: EvaluationProtocol | None = None,
) -> TaskSpec:
    """构造身份自洽的 v2 TaskSpec（科学载荷→摘要→identity→task_id）。

    ``code_identity_hash``/``physics_model_hash`` 可注入，供冻结/阶段启动
    测试构造与假仓库代码身份一致的 P0 任务；``protocol`` 可注入以模拟
    协议摘要漂移。
    """
    condition = PhysicalCondition(
        condition_id=condition_id,
        damping_scale=1.0,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
        notes="测试条件",
    )
    protocol = protocol if protocol is not None else EvaluationProtocol()
    payload: dict[str, Any] = {
        "mode": mode,
        "effective_config": {"seed": 0},
        "task_overrides": {"mpc.total_horizon": 1},
        "ball_initial_state": {"position": [0.0, 0.0, 1.0]},
        "physics_condition": condition.to_dict(),
        "evaluation_protocol": protocol.to_dict(),
    }
    payload_sha256 = task_payload_digest(payload)
    identity = build_task_identity(
        code_identity_hash=code_identity_hash,
        physics_model_hash=physics_model_hash,
        mode=mode,
        candidate_id=candidate_id,
        case_id=case_id or f"{phase}-{mode}-{candidate_id}",
        physics_condition=condition,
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
        case_id=identity["case_id"],
        physics_condition_id=condition.condition_id,
        evaluation_protocol_hash=protocol.hash,
        code_identity_hash=code_identity_hash,
        physics_model_hash=physics_model_hash,
        identity=identity,
        argv=(),
        task_overrides=payload["task_overrides"],
        effective_config=payload["effective_config"],
        ball_initial_state=payload["ball_initial_state"],
        physics_condition=payload["physics_condition"],
        evaluation_protocol=payload["evaluation_protocol"],
        inputs={},
        task_payload_sha256=payload_sha256,
    )


def _make_v1_task(
    campaign_id: str,
    *,
    phase: str,
    mode: str,
    candidate_id: str,
) -> TaskSpec:
    """构造旧 v1 TaskSpec，用于验证门禁拒绝不可执行任务。"""
    identity: dict[str, Any] = {
        "schema": TASK_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "phase": phase,
        "mode": mode,
        "candidate_id": candidate_id,
        "case_id": f"{phase}-{mode}-v1",
        "physics_condition_id": "nominal",
        "evaluation_protocol_hash": "e" * 64,
        "code_identity_hash": "c" * 64,
        "physics_model_hash": "p" * 64,
    }
    return TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(identity),
        campaign_id=campaign_id,
        phase=phase,
        mode=mode,
        candidate_id=candidate_id,
        case_id=identity["case_id"],
        physics_condition_id="nominal",
        evaluation_protocol_hash="e" * 64,
        code_identity_hash="c" * 64,
        physics_model_hash="p" * 64,
        identity=identity,
        argv=(),
        task_overrides={},
        effective_config={},
        ball_initial_state={},
        physics_condition={},
        evaluation_protocol={},
        inputs={},
    )


def _row(task: TaskSpec, **overrides: Any) -> dict[str, Any]:
    """构造门禁可识别的合法终态规范行。"""
    row: dict[str, Any] = {
        "row_schema": "r1d_tuning_evidence_row_v1",
        "task_id": task.task_id,
        "attempt_id": "attempt-0001",
        "campaign_id": task.campaign_id,
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "evaluation_protocol_hash": task.evaluation_protocol_hash,
        "task_payload_sha256": task.task_payload_sha256,
        "status": "ok",
        "validation_status": "validated",
        "diagnostic_status": "known",
        "resolution_sha256": SHA,
        "evidence_sha256": SHA,
        "verified": True,
        "legacy": False,
        "csv_unverified": False,
        "insufficient_evidence": False,
        "safe_complete_success": True,
        "success": True,
        "failure_reason": "",
    }
    row.update(overrides)
    return row


def _phase_tasks(
    campaign_id: str, *, phase: str, candidates: tuple[str, ...] = ("base", "cand")
) -> list[TaskSpec]:
    """构造两模式、给定候选集合的已物化任务列表。"""
    tasks: list[TaskSpec] = []
    for mode in ("torque", "position"):
        for candidate in candidates:
            tasks.append(
                _make_task(
                    campaign_id, phase=phase, mode=mode, candidate_id=candidate
                )
            )
    return tasks


def _write_decision(
    root: Path,
    campaign_id: str,
    *,
    phase: str,
    tasks: list[TaskSpec],
    selected: dict[str, list[str]],
    rows: list[dict[str, Any]] | None = None,
    tasks_path: Path | None = None,
) -> dict[str, Any]:
    """把任务文件与决策写到 root，返回决策 payload。"""
    decisions = root / "decisions"
    decisions.mkdir(parents=True, exist_ok=True)
    return write_phase_decision(
        decisions / f"{phase}.json",
        campaign_id=campaign_id,
        phase=phase,
        tasks=tasks,
        rows=rows if rows is not None else [_row(task) for task in tasks],
        selected=selected,
        tasks_path=tasks_path,
    )


# ---------------------------------------------------------------------------
# 阶段闭包分类
# ---------------------------------------------------------------------------


def test_all_terminal_tasks_close_phase(campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks]
    status = phase_completion_status(tasks, rows)
    assert status["phase_closed"] is True
    assert status["planned_tasks"] == 4
    assert status["terminal_tasks"] == 4
    assert status["terminal_task_ids"] == sorted(task.task_id for task in tasks)
    assert status["missing_task_ids"] == []
    assert status["invalid_task_ids"] == []
    assert status["unexpected_task_ids"] == []
    assert status["status_counts"] == {"ok": 4}
    assert status["per_mode"]["torque"]["closed"] is True
    assert status["per_mode"]["position"]["closed"] is True
    assert status["reasons"][-1] == "全部计划任务均为合法终态，阶段闭合"


def test_one_mode_missing_keeps_whole_phase_open(
    campaign: CampaignConfig,
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks if task.mode == "torque"]
    status = phase_completion_status(tasks, rows)
    assert status["phase_closed"] is False
    assert len(status["missing_task_ids"]) == 2
    assert status["per_mode"]["torque"]["closed"] is True
    assert status["per_mode"]["position"]["closed"] is False
    assert any("position" in reason for reason in status["reasons"])


@pytest.mark.parametrize(
    ("overrides", "expected_key"),
    (
        ({"validation_status": "invalid"}, "invalid_task_ids"),
        ({"status": "missing", "verified": None}, "missing_task_ids"),
        ({"status": "interrupted"}, "interrupted_task_ids"),
        ({"diagnostic_status": "unknown"}, "unknown_task_ids"),
        ({"legacy": True}, "legacy_task_ids"),
        ({"csv_unverified": True}, "unverified_task_ids"),
        ({"verified": False}, "unverified_task_ids"),
    ),
)
def test_non_terminal_or_untrusted_rows_block_phase(
    campaign: CampaignConfig,
    overrides: dict[str, Any],
    expected_key: str,
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks]
    rows[0] = _row(tasks[0], **overrides)
    status = phase_completion_status(tasks, rows)
    assert status["phase_closed"] is False
    assert len(status[expected_key]) == 1


def test_duplicate_rows_block_and_are_not_counted_terminal(
    campaign: CampaignConfig,
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks]
    rows.append(_row(tasks[0]))
    status = phase_completion_status(tasks, rows)
    assert status["phase_closed"] is False
    assert status["duplicate_task_ids"] == [tasks[0].task_id]
    assert status["terminal_tasks"] == 3


def test_cross_phase_row_blocks(campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks]
    rows[0] = _row(tasks[0], phase="P2")
    status = phase_completion_status(tasks, rows)
    assert status["phase_closed"] is False
    assert tasks[0].task_id in status["invalid_task_ids"]


def test_cross_campaign_row_blocks(campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks]
    rows[0] = _row(tasks[0], campaign_id="other-campaign")
    status = phase_completion_status(tasks, rows)
    assert status["phase_closed"] is False
    assert tasks[0].task_id in status["invalid_task_ids"]


def test_unexpected_row_blocks(campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks]
    unexpected = _make_task(
        campaign.campaign_id,
        phase="P1",
        mode="torque",
        candidate_id="unexpected",
        case_id="unexpected-case",
    )
    rows.append(_row(unexpected))
    status = phase_completion_status(tasks, rows)
    assert status["phase_closed"] is False
    assert status["unexpected_task_ids"] == [unexpected.task_id]


def test_empty_inputs_are_not_closed(campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    assert phase_completion_status(tasks, [])["phase_closed"] is False
    assert phase_completion_status([], [])["phase_closed"] is False
    assert phase_completion_status([], [])["planned_tasks"] == 0


def test_duplicate_planned_task_blocks(campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    duplicated = [*tasks, tasks[0]]
    status = phase_completion_status(duplicated, [_row(task) for task in tasks])
    assert status["phase_closed"] is False


def test_bad_row_shapes_raise(campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    with pytest.raises(GateError):
        phase_completion_status(tasks, ["not-a-mapping"])  # type: ignore[list-item]
    with pytest.raises(GateError):
        phase_completion_status(tasks, [{"status": "ok"}])


# ---------------------------------------------------------------------------
# 决策 v2 写入与读取
# ---------------------------------------------------------------------------


def test_decision_roundtrip_and_fields(tmp_path: Path, campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    path = tmp_path / "decisions" / "P1.json"
    payload = write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=[_row(task) for task in tasks],
        selected={"torque": ["cand"], "position": []},
    )
    assert payload["schema"] == PHASE_DECISION_SCHEMA
    assert payload["campaign_id"] == campaign.campaign_id
    assert payload["phase"] == "P1"
    assert payload["phase_closed"] is True
    assert payload["selected"] == {"torque": ["cand"], "position": []}
    assert payload["planned_tasks"] == 4
    assert payload["terminal_tasks"] == 4
    assert payload["tasks_digest_source"] == "tasks_payload"
    assert len(payload["source_tasks_sha256"]) == 64
    assert len(payload["source_evidence_sha256"]) == 64
    assert len(payload["decision_payload_sha256"]) == 64
    loaded = validate_phase_decision(
        path, campaign_id=campaign.campaign_id, source_phase="P1"
    )
    assert loaded["decision_payload_sha256"] == payload["decision_payload_sha256"]


def test_decision_uses_tasks_file_digest(tmp_path: Path, campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    tasks_path = tmp_path / "tasks" / "P1.jsonl"
    write_tasks(tasks_path, tasks)
    payload = _write_decision(
        tmp_path,
        campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        selected={"torque": ["cand"], "position": []},
        tasks_path=tasks_path,
    )
    assert payload["tasks_digest_source"] == "tasks_file"
    assert payload["source_tasks_sha256"] == sha256_file(tasks_path)
    validate_phase_decision(
        tmp_path / "decisions" / "P1.json",
        campaign_id=campaign.campaign_id,
        source_phase="P1",
        source_tasks_sha256=sha256_file(tasks_path),
    )
    with pytest.raises(GateError):
        validate_phase_decision(
            tmp_path / "decisions" / "P1.json",
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            source_tasks_sha256="0" * 64,
        )


def test_decision_field_tamper_rejected(tmp_path: Path, campaign: CampaignConfig) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    path = tmp_path / "decisions" / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=[_row(task) for task in tasks],
        selected={"torque": ["cand"], "position": []},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["campaign_id"] = "tampered-campaign"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(GateError):
        validate_phase_decision(
            path, campaign_id=campaign.campaign_id, source_phase="P1"
        )


def test_decision_payload_hash_tamper_rejected(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    path = tmp_path / "decisions" / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=[_row(task) for task in tasks],
        selected={"torque": ["cand"], "position": []},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["selected"] = {"torque": ["base"], "position": []}
    payload["decision_payload_sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(GateError, match="篡改"):
        validate_phase_decision(
            path, campaign_id=campaign.campaign_id, source_phase="P1"
        )


def test_decision_rejects_too_many_candidates(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    candidates = ("base", "c1", "c2", "c3", "c4", "c5")
    tasks = _phase_tasks(campaign.campaign_id, phase="P1", candidates=candidates)
    with pytest.raises(GateError):
        _write_decision(
            tmp_path,
            campaign.campaign_id,
            phase="P1",
            tasks=tasks,
            selected={"torque": ["c1", "c2", "c3", "c4", "c5"]},
        )


def test_decision_rejects_multiple_candidates_for_p2(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P2")
    with pytest.raises(GateError):
        _write_decision(
            tmp_path,
            campaign.campaign_id,
            phase="P2",
            tasks=tasks,
            selected={"torque": ["base", "cand"]},
        )


def test_decision_rejects_candidate_not_in_tasks(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    with pytest.raises(GateError):
        _write_decision(
            tmp_path,
            campaign.campaign_id,
            phase="P1",
            tasks=tasks,
            selected={"torque": ["ghost"]},
        )


def test_decision_keeps_empty_mode_without_baseline(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _phase_tasks(
        campaign.campaign_id, phase="P1", candidates=("base", "cand")
    )
    path = tmp_path / "decisions" / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=[_row(task) for task in tasks],
        selected={"torque": []},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["selected"] == {"torque": []}
    assert "base" not in payload["selected"]["torque"]
    validate_phase_decision(
        path, campaign_id=campaign.campaign_id, source_phase="P1"
    )


def test_decision_requires_closed_phase(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks if task.mode == "torque"]
    with pytest.raises(PhaseNotClosedError):
        write_phase_decision(
            tmp_path / "decisions" / "P1.json",
            campaign_id=campaign.campaign_id,
            phase="P1",
            tasks=tasks,
            rows=rows,
            selected={"torque": ["cand"]},
        )


def test_decision_idempotent_same_and_rejects_conflict(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    rows = [_row(task) for task in tasks]
    path = tmp_path / "decisions" / "P1.json"
    first = write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=rows,
        selected={"torque": ["cand"]},
    )
    second = write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=rows,
        selected={"torque": ["cand"]},
    )
    assert second["decision_payload_sha256"] == first["decision_payload_sha256"]
    with pytest.raises(GateError):
        write_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            phase="P1",
            tasks=tasks,
            rows=rows,
            selected={"torque": ["base"]},
        )


def test_validate_decision_rejects_v1_and_missing(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    path = tmp_path / "decisions" / "P1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": "r1d_tuning_phase_decision_v1",
                "campaign_id": campaign.campaign_id,
                "phase": "P1",
                "selected": {"torque": ["cand"]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(GateError, match="v1"):
        validate_phase_decision(
            path, campaign_id=campaign.campaign_id, source_phase="P1"
        )
    with pytest.raises(GateError):
        validate_phase_decision(
            tmp_path / "decisions" / "P2.json",
            campaign_id=campaign.campaign_id,
            source_phase="P2",
        )


def test_validate_decision_rejects_wrong_source_phase(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _phase_tasks(campaign.campaign_id, phase="P1")
    path = tmp_path / "decisions" / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=[_row(task) for task in tasks],
        selected={"torque": ["cand"]},
    )
    with pytest.raises(GateError):
        validate_phase_decision(
            path, campaign_id=campaign.campaign_id, source_phase="P2"
        )


# ---------------------------------------------------------------------------
# 假仓库世界：tmp_path 内的 campaign 固定输入、小模型闭包与假代码身份
# ---------------------------------------------------------------------------
# 冻结与阶段启动测试不允许依赖真实工作区的 git 干净状态，也不允许写入生产
# campaign 目录；因此每个测试在 ``tmp_path`` 里构造一个自洽的迷你仓库：
# campaign 六项固定输入 + 启动配置源、带 include 与 mesh/texture 的迷你
# MJCF、假代码身份（dirty=False）与假候选清单。gates 的
# ``collect_code_identity``/``installed_environment``/
# ``build_candidate_manifest`` 以及依赖扫描的仓库根都用 monkeypatch 指向
# 这个临时世界。

FAKE_COMMIT = "0" * 39 + "1"
FAKE_ENV = {
    "python_version": "3.11.16",
    "numpy_version": "2.4.6",
    "platform": "Linux-test",
    "mujoco_version": "3.9.0",
}

_MODEL_XML = """<mujoco model="test_model">
  <include file="test_arm.xml"/>
  <asset>
    <mesh name="frame_mesh" file="assets/mesh.stl"/>
    <texture name="body_tex" file="assets/tex.png" type="2d"/>
  </asset>
  <worldbody>
    <body name="frame">
      <geom name="frame_geom" type="mesh" mesh="frame_mesh"/>
    </body>
  </worldbody>
</mujoco>
"""

_ARM_XML = """<mujoco>
  <worldbody>
    <body name="arm">
      <geom name="arm_geom" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

_MESH_BYTES = b"solid mesh\nfacet normal 0 0 1\nendfacet\nendsolid mesh\n"
_TEXTURE_BYTES = b"\x89PNG\r\n\x1a\nfake-texture"


def _copy_repo_file(repo: Path, relative: str) -> None:
    """把真实仓库里的固定输入复制到假仓库（保持相对路径）。"""
    source = REPO_ROOT / relative
    target = repo / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def _fake_identity(repo: Path) -> dict[str, Any]:
    """构造一份 dirty=False 的假代码身份（不触碰真实 git）。"""
    return {
        "schema": "r1d_tuning_code_identity_v1",
        "repo_root": str(Path(repo)),
        "git_commit": FAKE_COMMIT,
        "dirty": False,
        "status_porcelain": "",
        "tracked_diff_sha256": "1" * 64,
        "untracked_manifest": [],
        "python_version": FAKE_ENV["python_version"],
        "numpy_version": FAKE_ENV["numpy_version"],
        "platform": FAKE_ENV["platform"],
    }


def _fake_candidate_manifest(campaign_id: str) -> dict[str, Any]:
    """构造 2 候选/模式的假候选清单（baseline 固定 ordinal=0）。"""
    modes: dict[str, list[dict[str, Any]]] = {}
    for mode in ("torque", "position"):
        entries: list[dict[str, Any]] = []
        for ordinal, (candidate_id, is_baseline) in enumerate(
            ((f"{mode}-base", True), (f"{mode}-cand", False))
        ):
            payload = {"mode": mode, "candidate_id": candidate_id}
            entries.append(
                {
                    "candidate_id": candidate_id,
                    "ordinal": ordinal,
                    "is_baseline": is_baseline,
                    "payload_sha256": sha256_payload(payload),
                }
            )
        modes[mode] = sorted(entries, key=lambda item: item["candidate_id"])
    flat = [
        {"mode": mode, **entry}
        for mode in ("torque", "position")
        for entry in modes[mode]
    ]
    return {
        "schema": CANDIDATE_MANIFEST_SCHEMA,
        "campaign_id": campaign_id,
        "generator_version": "test-generator-v1",
        "count_per_mode": {
            mode: len(entries) for mode, entries in modes.items()
        },
        "modes": modes,
        "candidates_sha256": sha256_payload(flat),
    }


def _freeze_checks(root: Path) -> dict[str, dict[str, Any]]:
    """构造 7 项合法检查，每项引用一个真实临时证据文件。"""
    evidence_dir = root / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    checks: dict[str, dict[str, Any]] = {}
    for name in FREEZE_CHECKS:
        evidence_path = evidence_dir / f"{name}.json"
        evidence_path.write_text(
            json.dumps({"check": name}), encoding="utf-8"
        )
        checks[name] = {
            "passed": True,
            "evidence": [
                {
                    "path": f"evidence/{name}.json",
                    "sha256": sha256_file(evidence_path),
                }
            ],
            "details": {"name": name},
        }
    return checks


def _make_world(
    tmp_path: Path, campaign: CampaignConfig, monkeypatch: Any
) -> types.SimpleNamespace:
    """构造假仓库 + 假 campaign 配置 + campaign root（不含 freeze）。"""
    repo = tmp_path / "repo"
    for relative in (
        campaign.scenario_path,
        campaign.robot_profile_path,
        campaign.runtime_path,
        campaign.racket_path,
        campaign.task_config_path,
        "configs/default.yaml",
        "configs/mpc.yaml",
    ):
        _copy_repo_file(repo, relative)
    model_dir = repo / "src" / "robot"
    (model_dir / "assets").mkdir(parents=True, exist_ok=True)
    (model_dir / "test_model.xml").write_text(_MODEL_XML, encoding="utf-8")
    (model_dir / "test_arm.xml").write_text(_ARM_XML, encoding="utf-8")
    (model_dir / "assets" / "mesh.stl").write_bytes(_MESH_BYTES)
    (model_dir / "assets" / "tex.png").write_bytes(_TEXTURE_BYTES)

    identity = _fake_identity(repo)
    digest = code_identity_digest(identity)
    monkeypatch.setattr(
        gates, "collect_code_identity", lambda repo_root: dict(identity)
    )
    monkeypatch.setattr(gates, "installed_environment", lambda: dict(FAKE_ENV))
    monkeypatch.setattr(
        gates,
        "build_candidate_manifest",
        lambda campaign_obj: _fake_candidate_manifest(campaign_obj.campaign_id),
    )
    monkeypatch.setattr(
        model_dependencies, "_dependency_repo_root", lambda: repo
    )

    config = dataclasses.replace(
        campaign,
        design_hash="d" * 64,
        code_identity=dict(identity),
        robot_model_path="src/robot/test_model.xml",
        candidate_generator={"seed": 20261120, "count_per_mode": 2},
    )

    root = tmp_path / "campaign"
    for name in ("reports", "tasks", "decisions"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(
        "campaign_id: test\n", encoding="utf-8"
    )
    (root / "protocol.json").write_text(
        json.dumps(campaign.evaluation_protocol.to_dict(), sort_keys=True),
        encoding="utf-8",
    )
    fixed = build_fixed_input_manifest(
        config, repo_root=repo, campaign_root=root
    )
    candidate = _fake_candidate_manifest(config.campaign_id)
    return types.SimpleNamespace(
        repo=repo,
        identity=identity,
        digest=digest,
        config=config,
        root=root,
        fixed=fixed,
        candidate=candidate,
        checks=_freeze_checks(root),
        freeze_path=root / "reports" / "freeze.json",
    )


def _write_p0_files(world: types.SimpleNamespace) -> list[TaskSpec]:
    """写 P0 任务清单与 P0 摘要（身份与假仓库一致）。"""
    tasks = [
        _make_task(
            world.config.campaign_id,
            phase="P0",
            mode=mode,
            candidate_id="base",
            code_identity_hash=world.digest,
        )
        for mode in ("torque", "position")
    ]
    write_tasks(world.root / "tasks" / "P0.jsonl", tasks)
    summary = {
        "schema": "r1d_tuning_p0_summary_v1",
        "campaign_id": world.config.campaign_id,
        "code_identity_hash": world.digest,
        "terminal_tasks": len(tasks),
    }
    (world.root / "reports" / "P0_summary.json").write_text(
        json.dumps(summary, sort_keys=True), encoding="utf-8"
    )
    return tasks


def _write_freeze(
    world: types.SimpleNamespace,
    *,
    workers: int = 2,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """在假世界中写 Q0 冻结记录。"""
    return write_freeze(
        world.freeze_path,
        campaign_id=world.config.campaign_id,
        campaign=world.config,
        code_identity=world.identity,
        fixed_input_manifest=world.fixed,
        candidate_manifest=world.candidate,
        p0_tasks_path=world.root / "tasks" / "P0.jsonl",
        p0_summary_path=world.root / "reports" / "P0_summary.json",
        checks=world.checks,
        run_parameters={"workers": workers, "timeout_s": timeout_s},
        campaign_root=world.root,
        repo_root=world.repo,
    )


def _validate_world_freeze(
    world: types.SimpleNamespace, **overrides: Any
) -> dict[str, Any]:
    """按假世界参数校验冻结记录（默认 verify_current=True）。"""
    kwargs: dict[str, Any] = {
        "campaign_id": world.config.campaign_id,
        "campaign": world.config,
        "campaign_root": world.root,
        "repo_root": world.repo,
        "verify_current": True,
    }
    kwargs.update(overrides)
    return validate_freeze(world.freeze_path, **kwargs)


def _load_json(path: Path) -> dict[str, Any]:
    """读取 JSON 映射（测试辅助）。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """写 JSON（测试辅助）。"""
    Path(path).write_text(
        json.dumps(payload, sort_keys=True), encoding="utf-8"
    )


def _resign_freeze(path: Path, payload: dict[str, Any]) -> None:
    """重算 ``record_sha256`` 后写盘，用于构造“自洽但内容漂移”的冻结。"""
    body = {
        key: value for key, value in payload.items() if key != "record_sha256"
    }
    body["record_sha256"] = gates._payload_digest(
        body, field="record_sha256"
    )
    _write_json(path, body)


def _resign_decision(path: Path, payload: dict[str, Any]) -> None:
    """重算 ``decision_payload_sha256`` 后写盘，用于构造自洽篡改。"""
    body = {
        key: value
        for key, value in payload.items()
        if key != "decision_payload_sha256"
    }
    body["decision_payload_sha256"] = gates._payload_digest(
        body, field="decision_payload_sha256"
    )
    _write_json(path, body)


def _seed_candidate_manifest(world: types.SimpleNamespace) -> None:
    """把假候选清单写到 ``reports/candidate_manifest.json``。"""
    save_candidate_manifest(
        world.root / "reports" / "candidate_manifest.json",
        world.candidate,
    )


def _input_manifest(
    world: types.SimpleNamespace,
    task: TaskSpec,
    *,
    candidate_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 worker 侧单任务输入清单（与冻结清单同源）。"""
    root = world.root
    payload = candidate_payload or {
        "mode": task.mode,
        "candidate_id": task.candidate_id,
    }
    config_file = root / "config.yaml"
    protocol_file = root / "protocol.json"
    return {
        "schema": "r1d_tuning_input_manifest_v1",
        "campaign_id": world.config.campaign_id,
        "task_id": task.task_id,
        "attempt_id": "attempt-0001",
        "files": {
            "config": {
                "path": "config.yaml",
                "sha256": sha256_file(config_file),
                "size": config_file.stat().st_size,
            },
            "evaluation": {
                "path": "protocol.json",
                "sha256": sha256_file(protocol_file),
                "size": protocol_file.stat().st_size,
            },
            "candidate": {
                "path": f"candidates/{task.candidate_id}.json",
                "sha256": sha256_payload(payload),
                "size": 0,
            },
            "case": {
                "path": f"cases/{task.case_id}.json",
                "sha256": SHA,
                "size": 0,
            },
        },
        "argv_files": {
            "robot_config": sha256_file(
                world.repo / world.config.robot_profile_path
            ),
            "runtime_config": sha256_file(
                world.repo / world.config.runtime_path
            ),
            "racket_config": sha256_file(
                world.repo / world.config.racket_path
            ),
        },
    }


def _seed_previous_phase(
    world: types.SimpleNamespace,
    *,
    phase: str,
    tasks: list[TaskSpec],
    selected: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """写前序阶段任务清单/规范行/决策，返回行用于下一步校验。"""
    tasks_path = world.root / "tasks" / f"{phase}.jsonl"
    write_tasks(tasks_path, tasks)
    rows = [_row(task) for task in tasks]
    write_phase_decision(
        world.root / "decisions" / f"{phase}.json",
        campaign_id=world.config.campaign_id,
        phase=phase,
        tasks=tasks,
        rows=rows,
        selected=selected,
        tasks_path=tasks_path,
    )
    return rows


def _phase_candidate_tasks(
    world: types.SimpleNamespace,
    *,
    phase: str,
    candidates: dict[str, list[str]],
) -> list[TaskSpec]:
    """按 mode→候选列表构造该阶段任务。"""
    return [
        _make_task(
            world.config.campaign_id,
            phase=phase,
            mode=mode,
            candidate_id=candidate_id,
            code_identity_hash=world.digest,
            physics_model_hash=world.fixed["physics_model_hash"],
            protocol=world.config.evaluation_protocol,
        )
        for mode, ids in candidates.items()
        for candidate_id in ids
    ]


@pytest.fixture()
def world(
    tmp_path: Path, campaign: CampaignConfig, monkeypatch: Any
) -> types.SimpleNamespace:
    """已写好 P0 证据与冻结记录的假世界。"""
    instance = _make_world(tmp_path, campaign, monkeypatch)
    _write_p0_files(instance)
    _write_freeze(instance)
    return instance


# ---------------------------------------------------------------------------
# 固定输入清单 / 候选清单 / 环境
# ---------------------------------------------------------------------------


def test_installed_environment_has_four_fields() -> None:
    environment = installed_environment()
    assert set(environment) == {
        "python_version",
        "numpy_version",
        "platform",
        "mujoco_version",
    }
    assert all(isinstance(value, str) and value for value in environment.values())


def test_build_fixed_input_manifest_covers_repo_model_and_campaign(
    tmp_path: Path, campaign: CampaignConfig, monkeypatch: Any
) -> None:
    world = _make_world(tmp_path, campaign, monkeypatch)
    fixed = world.fixed
    assert fixed["schema"] == FIXED_INPUT_MANIFEST_SCHEMA
    assert fixed["campaign_id"] == world.config.campaign_id
    assert fixed["design_hash"] == world.config.design_hash
    assert (
        fixed["evaluation_protocol_hash"]
        == world.config.evaluation_protocol.hash
    )
    repo_roles = {entry["role"] for entry in fixed["repo_files"]}
    assert {
        "scenario",
        "robot_profile",
        "runtime",
        "racket",
        "task_config",
        "robot_model",
        "launch_default_config",
        "launch_mpc_config",
    } <= repo_roles
    dependency_roles = {entry["role"] for entry in fixed["model_dependency"]}
    assert {"model", "include", "mesh", "texture"} <= dependency_roles
    relative_paths = {
        entry["relative_path"] for entry in fixed["model_dependency"]
    }
    assert {
        "src/robot/test_model.xml",
        "src/robot/test_arm.xml",
        "src/robot/assets/mesh.stl",
        "src/robot/assets/tex.png",
    } <= relative_paths
    campaign_files = {
        (entry["role"], entry["path"]) for entry in fixed["campaign_files"]
    }
    assert campaign_files == {
        ("protocol", "protocol.json"),
        ("config", "config.yaml"),
    }
    assert "reports/freeze.json" in fixed["excluded"]
    assert "reports/input_manifest.json" in fixed["excluded"]
    assert "raw/" in fixed["excluded"]
    # 物理摘要必须与六项顶层文件 + estimates 的同一口径一致。
    fields = {
        "scenario": world.config.scenario_path,
        "robot_profile": world.config.robot_profile_path,
        "runtime": world.config.runtime_path,
        "racket": world.config.racket_path,
        "task_config": world.config.task_config_path,
        "robot_model": world.config.robot_model_path,
    }
    expected = compute_physics_model_hash(
        file_paths={
            role: world.repo / relative for role, relative in fields.items()
        },
        estimates=world.config.physics_estimates,
    )
    assert fixed["physics_model_hash"] == expected
    assert fixed["physics_estimates"] == world.config.physics_estimates


def test_build_candidate_manifest_real_generator(
    campaign: CampaignConfig,
) -> None:
    manifest = build_candidate_manifest(campaign)
    assert manifest["schema"] == CANDIDATE_MANIFEST_SCHEMA
    assert manifest["campaign_id"] == campaign.campaign_id
    expected = int(campaign.candidate_generator.get("count_per_mode", 48))
    for mode in ("torque", "position"):
        entries = manifest["modes"][mode]
        assert len(entries) == expected == 48
        assert [entry["candidate_id"] for entry in entries] == sorted(
            entry["candidate_id"] for entry in entries
        )
        baselines = [entry for entry in entries if entry["is_baseline"]]
        assert len(baselines) == 1
        assert baselines[0]["ordinal"] == 0
    flat = [
        {"mode": mode, **entry}
        for mode in ("torque", "position")
        for entry in manifest["modes"][mode]
    ]
    assert manifest["candidates_sha256"] == sha256_payload(flat)


def test_save_manifests_idempotent_and_conflict(tmp_path: Path) -> None:
    manifest = _fake_candidate_manifest("campaign-x")
    path = tmp_path / "candidate_manifest.json"
    first = save_candidate_manifest(path, manifest)
    assert first["content_sha256"] == sha256_payload(manifest)
    second = save_candidate_manifest(path, manifest)
    assert second["content_sha256"] == first["content_sha256"]
    changed = dict(manifest)
    changed["generator_version"] = "other"
    with pytest.raises(FreezeError):
        save_candidate_manifest(path, changed)


def test_load_freeze_manifests_checks_refs_without_current_identity(
    world: types.SimpleNamespace,
) -> None:
    frozen = load_freeze_manifests(
        world.freeze_path, campaign_root=world.root
    )
    assert frozen["campaign_id"] == world.config.campaign_id
    assert set(frozen["manifests"]) == {
        "fixed_input_manifest",
        "candidate_manifest",
        "p0_tasks",
        "p0_summary",
    }
    for name, entry in frozen["manifests"].items():
        assert Path(entry["resolved_path"]).is_file(), name
    assert frozen["fixed_input_manifest"]["schema"] == (
        FIXED_INPUT_MANIFEST_SCHEMA
    )
    # 篡改候选清单文件但不改冻结记录 → 引用摘要不符。
    candidate_path = (
        world.root / "reports" / "candidate_manifest.json"
    )
    tampered = _load_json(candidate_path)
    tampered["generator_version"] = "tampered"
    _write_json(candidate_path, tampered)
    with pytest.raises(FreezeError):
        load_freeze_manifests(world.freeze_path, campaign_root=world.root)


# ---------------------------------------------------------------------------
# Q0 冻结：写入/幂等/防篡改/漂移
# ---------------------------------------------------------------------------


def test_write_freeze_roundtrip(world: types.SimpleNamespace) -> None:
    payload = _load_json(world.freeze_path)
    assert set(FREEZE_REQUIRED_FIELDS) <= set(payload)
    assert payload["schema"] == FREEZE_SCHEMA
    assert payload["status"] == "passed"
    assert payload["code_commit"] == FAKE_COMMIT
    assert payload["code_identity_hash"] == world.digest
    assert payload["environment"] == FAKE_ENV
    assert payload["run_parameters"] == {"workers": 2, "timeout_s": 30.0}
    assert set(payload["checks"]) == set(FREEZE_CHECKS)
    assert payload["manifests"]["fixed_input_manifest"]["path"] == (
        "reports/input_manifest.json"
    )
    assert payload["manifests"]["candidate_manifest"]["path"] == (
        "reports/candidate_manifest.json"
    )
    assert payload["manifests"]["p0_tasks"]["path"] == "tasks/P0.jsonl"
    assert payload["manifests"]["p0_summary"]["path"] == (
        "reports/P0_summary.json"
    )
    for ref in payload["manifests"].values():
        assert not Path(ref["path"]).is_absolute()
        assert ".." not in ref["path"]
    validated = _validate_world_freeze(world)
    assert validated["record_sha256"] == payload["record_sha256"]
    assert set(validated["manifests"]) == set(payload["manifests"])


def test_write_freeze_is_idempotent_and_rejects_conflict(
    world: types.SimpleNamespace,
) -> None:
    first = _load_json(world.freeze_path)
    again = _write_freeze(world)
    assert again["record_sha256"] == first["record_sha256"]
    with pytest.raises(FreezeError):
        _write_freeze(world, workers=4)


def test_write_freeze_rejects_dirty_identity(
    tmp_path: Path, campaign: CampaignConfig, monkeypatch: Any
) -> None:
    world = _make_world(tmp_path, campaign, monkeypatch)
    _write_p0_files(world)
    dirty = dict(world.identity)
    dirty["dirty"] = True
    with pytest.raises(FreezeError):
        write_freeze(
            world.freeze_path,
            campaign_id=world.config.campaign_id,
            campaign=world.config,
            code_identity=dirty,
            fixed_input_manifest=world.fixed,
            candidate_manifest=world.candidate,
            p0_tasks_path=world.root / "tasks" / "P0.jsonl",
            p0_summary_path=world.root / "reports" / "P0_summary.json",
            checks=world.checks,
            run_parameters={"workers": 2, "timeout_s": 30.0},
            campaign_root=world.root,
            repo_root=world.repo,
        )


@pytest.mark.parametrize("field", FREEZE_REQUIRED_FIELDS)
def test_validate_freeze_rejects_missing_required_field(
    world: types.SimpleNamespace, field: str
) -> None:
    payload = _load_json(world.freeze_path)
    payload.pop(field)
    _write_json(world.freeze_path, payload)
    with pytest.raises(FreezeError):
        _validate_world_freeze(world, verify_current=False)


def test_validate_freeze_rejects_unknown_environment(
    world: types.SimpleNamespace, monkeypatch: Any
) -> None:
    payload = _load_json(world.freeze_path)
    payload["environment"] = {**payload["environment"], "extra": "x"}
    _resign_freeze(world.freeze_path, payload)
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_environment_drift(
    world: types.SimpleNamespace, monkeypatch: Any
) -> None:
    drifted = dict(FAKE_ENV)
    drifted["mujoco_version"] = "3.10.0"
    monkeypatch.setattr(gates, "installed_environment", lambda: dict(drifted))
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_code_identity_drift(
    world: types.SimpleNamespace, monkeypatch: Any
) -> None:
    dirty = dict(world.identity)
    dirty["dirty"] = True
    monkeypatch.setattr(
        gates, "collect_code_identity", lambda repo_root: dict(dirty)
    )
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)
    other = dict(world.identity)
    other["git_commit"] = "f" * 40
    monkeypatch.setattr(
        gates, "collect_code_identity", lambda repo_root: dict(other)
    )
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_repo_file_drift(
    world: types.SimpleNamespace,
) -> None:
    robot_profile = world.repo / world.config.robot_profile_path
    robot_profile.write_bytes(robot_profile.read_bytes() + b"\n# drift\n")
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_model_include_and_mesh_drift(
    world: types.SimpleNamespace,
) -> None:
    mesh = world.repo / "src" / "robot" / "assets" / "mesh.stl"
    mesh.write_bytes(_MESH_BYTES + b"drift")
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_model_include_drift(
    world: types.SimpleNamespace,
) -> None:
    include = world.repo / "src" / "robot" / "test_arm.xml"
    include.write_text(_ARM_XML + "<!-- drift -->\n", encoding="utf-8")
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_campaign_file_drift(
    world: types.SimpleNamespace,
) -> None:
    config_file = world.root / "config.yaml"
    config_file.write_text("campaign_id: drifted\n", encoding="utf-8")
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


@pytest.mark.parametrize("delta", [-1, 1])
def test_validate_freeze_rejects_candidate_manifest_drift(
    world: types.SimpleNamespace, delta: int
) -> None:
    payload = _load_json(world.freeze_path)
    candidate = _load_json(world.root / "reports" / "candidate_manifest.json")
    mode = "torque"
    if delta < 0:
        removed = candidate["modes"][mode].pop()
        candidate["count_per_mode"][mode] -= 1
        assert removed["candidate_id"]
    else:
        candidate["modes"][mode].append(
            {
                "candidate_id": f"{mode}-extra",
                "ordinal": 2,
                "is_baseline": False,
                "payload_sha256": SHA,
            }
        )
        candidate["count_per_mode"][mode] += 1
    flat = [
        {"mode": name, **entry}
        for name in ("torque", "position")
        for entry in candidate["modes"][name]
    ]
    candidate["candidates_sha256"] = sha256_payload(flat)
    _write_json(world.root / "reports" / "candidate_manifest.json", candidate)
    payload["candidate_manifest_hash"] = sha256_payload(candidate)
    payload["manifests"]["candidate_manifest"]["sha256"] = sha256_file(
        world.root / "reports" / "candidate_manifest.json"
    )
    _resign_freeze(world.freeze_path, payload)
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_p0_tasks_drift(
    world: types.SimpleNamespace,
) -> None:
    tasks_path = world.root / "tasks" / "P0.jsonl"
    tasks_path.write_bytes(
        tasks_path.read_bytes() + b'{"drift": true}\n'
    )
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_rejects_p0_summary_drift(
    world: types.SimpleNamespace,
) -> None:
    summary_path = world.root / "reports" / "P0_summary.json"
    summary_path.write_text('{"drift": true}\n', encoding="utf-8")
    with pytest.raises(FreezeError):
        _validate_world_freeze(world)


def test_validate_freeze_requires_campaign_for_current_verification(
    world: types.SimpleNamespace,
) -> None:
    with pytest.raises(FreezeError):
        validate_freeze(
            world.freeze_path,
            campaign_id=world.config.campaign_id,
            verify_current=True,
        )
    # verify_current=False 只读校验仍然可用。
    loaded = validate_freeze(
        world.freeze_path,
        campaign_id=world.config.campaign_id,
        verify_current=False,
    )
    assert loaded["schema"] == FREEZE_SCHEMA


def test_validate_freeze_rejects_tampered_record(
    world: types.SimpleNamespace,
) -> None:
    payload = _load_json(world.freeze_path)
    payload["run_parameters"]["workers"] = 8
    _write_json(world.freeze_path, payload)
    with pytest.raises(FreezeError):
        _validate_world_freeze(world, verify_current=False)


# ---------------------------------------------------------------------------
# worker 侧单任务输入漂移检查
# ---------------------------------------------------------------------------


def _verify_task(
    world: types.SimpleNamespace,
) -> tuple[TaskSpec, dict[str, Any], dict[str, Any]]:
    """构造 P1 任务、其候选 payload 与输入清单。"""
    task = _phase_candidate_tasks(
        world,
        phase="P1",
        candidates={"torque": ["torque-base"], "position": ["position-base"]},
    )[0]
    frozen = load_freeze_manifests(
        world.freeze_path, campaign_root=world.root
    )
    candidate_payload = {
        "mode": task.mode,
        "candidate_id": task.candidate_id,
    }
    manifest = _input_manifest(
        world, task, candidate_payload=candidate_payload
    )
    return task, candidate_payload, {
        "frozen": frozen,
        "task": task,
        "input_manifest": manifest,
        "candidate_payload": candidate_payload,
        "protocol_hash": world.config.evaluation_protocol.hash,
        "code_identity_hash": world.digest,
        "physics_model_hash": world.fixed["physics_model_hash"],
        "repo_root": world.repo,
    }


def test_verify_task_inputs_against_freeze_accepts_matching_inputs(
    world: types.SimpleNamespace,
) -> None:
    task, _, kwargs = _verify_task(world)
    result = verify_task_inputs_against_freeze(**kwargs)
    assert result["ok"] is True
    assert result["task_id"] == task.task_id
    assert result["verified_model_dependencies"] >= 4


def test_verify_task_inputs_against_freeze_rejects_candidate_drift(
    world: types.SimpleNamespace,
) -> None:
    _, _, kwargs = _verify_task(world)
    kwargs["candidate_payload"] = {
        "mode": "torque",
        "candidate_id": "torque-base",
        "drift": True,
    }
    with pytest.raises(FreezeError):
        verify_task_inputs_against_freeze(**kwargs)


def test_verify_task_inputs_against_freeze_rejects_argv_drift(
    world: types.SimpleNamespace,
) -> None:
    _, _, kwargs = _verify_task(world)
    manifest = dict(kwargs["input_manifest"])
    manifest["argv_files"] = dict(manifest["argv_files"])
    manifest["argv_files"]["robot_config"] = "b" * 64
    kwargs["input_manifest"] = manifest
    with pytest.raises(FreezeError):
        verify_task_inputs_against_freeze(**kwargs)


def test_verify_task_inputs_against_freeze_rejects_physics_drift(
    world: types.SimpleNamespace,
) -> None:
    _, _, kwargs = _verify_task(world)
    kwargs["physics_model_hash"] = "c" * 64
    with pytest.raises(FreezeError):
        verify_task_inputs_against_freeze(**kwargs)


def test_verify_task_inputs_against_freeze_rejects_model_mesh_drift(
    world: types.SimpleNamespace,
) -> None:
    _, _, kwargs = _verify_task(world)
    mesh = world.repo / "src" / "robot" / "assets" / "mesh.stl"
    mesh.write_bytes(_MESH_BYTES + b"drift")
    with pytest.raises(FreezeError):
        verify_task_inputs_against_freeze(**kwargs)


# ---------------------------------------------------------------------------
# 阶段闭包：多 attempt、validated 终态与 invalid 优先级
# ---------------------------------------------------------------------------


def _two_mode_tasks(campaign_id: str) -> list[TaskSpec]:
    """构造两模式各一个 P1 任务。"""
    return [
        _make_task(campaign_id, phase="P1", mode="torque", candidate_id="base"),
        _make_task(
            campaign_id, phase="P1", mode="position", candidate_id="base"
        ),
    ]


@pytest.mark.parametrize("status", ["timeout", "error"])
def test_validated_terminal_completes_without_diagnostic_known(
    campaign: CampaignConfig, status: str
) -> None:
    tasks = _two_mode_tasks(campaign.campaign_id)
    rows = [
        _row(
            task,
            status=status,
            validation_status="validated",
            diagnostic_status="missing",
            success=False,
            safe_complete_success=False,
            resolution_sha256=SHA,
        )
        for task in tasks
    ]
    summary = phase_completion_status(tasks, rows)
    assert summary["phase_closed"] is True
    assert summary["terminal_tasks"] == 2
    assert summary["invalid_task_ids"] == []
    assert summary["task_categories"] == {
        task.task_id: "terminal" for task in tasks
    }


def test_invalid_row_blocks_terminal_even_with_terminal_attempt(
    campaign: CampaignConfig,
) -> None:
    tasks = _two_mode_tasks(campaign.campaign_id)
    first = tasks[0]
    rows = [
        _row(first, attempt_id="attempt-0001"),
        _row(
            first,
            attempt_id="attempt-0002",
            status="error",
            validation_status="invalid",
            diagnostic_status="invalid",
            success=False,
            safe_complete_success=False,
        ),
        _row(tasks[1]),
    ]
    summary = phase_completion_status(tasks, rows)
    assert summary["phase_closed"] is False
    assert summary["invalid_task_ids"] == [first.task_id]
    assert first.task_id not in summary["terminal_task_ids"]


def test_multiple_attempts_pick_first_terminal(
    campaign: CampaignConfig,
) -> None:
    tasks = _two_mode_tasks(campaign.campaign_id)
    first = tasks[0]
    rows = [
        _row(first, attempt_id="attempt-0002"),
        _row(first, attempt_id="attempt-0001", status="timeout"),
        _row(tasks[1]),
    ]
    summary = phase_completion_status(tasks, rows)
    assert summary["phase_closed"] is True
    assert summary["terminal_attempt_ids"][first.task_id] == "attempt-0001"


def test_diagnostic_unknown_cannot_claim_success(
    campaign: CampaignConfig,
) -> None:
    tasks = _two_mode_tasks(campaign.campaign_id)
    rows = [
        _row(
            task,
            diagnostic_status="unknown",
            success=True,
            safe_complete_success=True,
        )
        for task in tasks
    ]
    summary = phase_completion_status(tasks, rows)
    assert summary["phase_closed"] is False
    assert set(summary["unknown_task_ids"]) == {
        task.task_id for task in tasks
    }


# ---------------------------------------------------------------------------
# 阶段决策 v2：真实源核验
# ---------------------------------------------------------------------------


def _decision_fixture(
    tmp_path: Path, campaign: CampaignConfig
) -> tuple[Path, list[TaskSpec], list[dict[str, Any]], Path]:
    """构造一份 P1 决策（带 tasks_path，记录文件摘要）。"""
    tasks = [
        _make_task(campaign.campaign_id, phase="P1", mode=mode, candidate_id=cid)
        for mode in ("torque", "position")
        for cid in ("base", "cand")
    ]
    rows = [_row(task) for task in tasks]
    tasks_path = tmp_path / "P1.jsonl"
    write_tasks(tasks_path, tasks)
    path = tmp_path / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=rows,
        selected={"torque": ["cand"], "position": ["cand"]},
        tasks_path=tasks_path,
    )
    return path, tasks, rows, tasks_path


def test_validate_decision_accepts_file_digest_plus_tasks_and_rows(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    path, tasks, rows, tasks_path = _decision_fixture(tmp_path, campaign)
    payload = validate_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        source_phase="P1",
        source_tasks_sha256=sha256_file(tasks_path),
        source_tasks=tasks,
        source_rows=rows,
        require_source_verification=True,
    )
    assert payload["phase_closed"] is True


def test_validate_decision_accepts_canonical_tasks_digest(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = [
        _make_task(campaign.campaign_id, phase="P1", mode=mode, candidate_id=cid)
        for mode in ("torque", "position")
        for cid in ("base", "cand")
    ]
    rows = [_row(task) for task in tasks]
    path = tmp_path / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=rows,
        selected={"torque": ["cand"], "position": ["cand"]},
    )
    payload = validate_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        source_phase="P1",
        source_tasks=tasks,
        source_rows=rows,
        require_source_verification=True,
    )
    assert payload["phase_closed"] is True


def test_validate_decision_rejects_tampered_source_rows(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    path, tasks, rows, tasks_path = _decision_fixture(tmp_path, campaign)
    tampered = [dict(row) for row in rows]
    tampered[0]["evidence_sha256"] = "b" * 64
    with pytest.raises(GateError):
        validate_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            source_tasks_sha256=sha256_file(tasks_path),
            source_tasks=tasks,
            source_rows=tampered,
            require_source_verification=True,
        )


def test_validate_decision_rejects_source_tasks_mismatch(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    path, tasks, rows, _ = _decision_fixture(tmp_path, campaign)
    other = list(tasks[:-1])
    with pytest.raises(GateError):
        validate_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            source_tasks=other,
            source_rows=rows,
            require_source_verification=True,
        )


def test_validate_decision_requires_sources_when_requested(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    path, _, _, _ = _decision_fixture(tmp_path, campaign)
    with pytest.raises(GateError):
        validate_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            require_source_verification=True,
        )


def test_validate_decision_rejects_tampered_source_evidence(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    path, _, rows, _ = _decision_fixture(tmp_path, campaign)
    payload = _load_json(path)
    payload["source_evidence_sha256"] = "b" * 64
    _resign_decision(path, payload)
    with pytest.raises(GateError):
        validate_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            source_rows=rows,
            require_source_verification=True,
        )


def test_validate_decision_rejects_selected_not_in_source_tasks(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = [
        _make_task(campaign.campaign_id, phase="P1", mode=mode, candidate_id=cid)
        for mode in ("torque", "position")
        for cid in ("base", "ghost")
    ]
    rows = [_row(task) for task in tasks]
    path = tmp_path / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=rows,
        selected={"torque": ["ghost"], "position": ["ghost"]},
    )
    real_tasks = [
        _make_task(campaign.campaign_id, phase="P1", mode=mode, candidate_id="base")
        for mode in ("torque", "position")
    ]
    real_rows = [_row(task) for task in real_tasks]
    with pytest.raises(GateError):
        validate_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            source_tasks=real_tasks,
            source_rows=real_rows,
        )


def test_validate_decision_rejects_p1_baseline_selection(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = _two_mode_tasks(campaign.campaign_id)
    rows = [_row(task) for task in tasks]
    path = tmp_path / "P1.json"
    write_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=rows,
        selected={"torque": ["base"], "position": ["base"]},
    )
    candidate_meta = {
        "base": {"candidate_id": "base", "mode": "torque", "is_baseline": True},
    }
    with pytest.raises(GateError):
        validate_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            source_tasks=tasks,
            source_rows=rows,
            candidate_meta=candidate_meta,
        )


def _rewrite_decision_evidence(path: Path, rows: list[dict[str, Any]]) -> None:
    """把决策证据摘要改写为给定规范行的重算值并重签，构造自洽伪造。"""
    payload = _load_json(path)
    payload["source_evidence_sha256"] = sha256_payload(
        gates._selected_digest(rows)
    )
    _resign_decision(path, payload)


def test_phase_decision_strict_rejects_empty_source_rows_even_with_recomputed_digests(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    """R2-03：空规范行即使改写了证据摘要与自身 hash，严格消费仍须拒绝。"""
    path, tasks, _rows, tasks_path = _decision_fixture(tmp_path, campaign)
    _rewrite_decision_evidence(path, [])
    with pytest.raises(GateError):
        validate_phase_decision(
            path,
            campaign_id=campaign.campaign_id,
            source_phase="P1",
            source_tasks_sha256=sha256_file(tasks_path),
            source_tasks=tasks,
            source_rows=[],
            require_source_verification=True,
        )


def test_phase_decision_strict_rejects_missing_and_unknown_and_invalid_source_rows(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    """R2-03：缺行、unknown 行、invalid 行在摘要自洽时仍须拒绝。"""
    path, tasks, rows, tasks_path = _decision_fixture(tmp_path, campaign)
    missing = [dict(row) for row in rows[:-1]]
    unknown = [dict(row) for row in rows]
    unknown[0]["validation_status"] = "unvalidated"
    invalid = [dict(row) for row in rows]
    invalid[0]["status"] = "invalid"
    invalid[0]["failure_reason"] = "invalid"
    for source_rows in (missing, unknown, invalid):
        _rewrite_decision_evidence(path, source_rows)
        with pytest.raises(GateError):
            validate_phase_decision(
                path,
                campaign_id=campaign.campaign_id,
                source_phase="P1",
                source_tasks_sha256=sha256_file(tasks_path),
                source_tasks=tasks,
                source_rows=source_rows,
                require_source_verification=True,
            )


def test_phase_decision_strict_accepts_fully_closed_source_rows(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    """R2-03：真实全终态前序证据在严格模式下仍然合法通过。"""
    path, tasks, rows, tasks_path = _decision_fixture(tmp_path, campaign)
    payload = validate_phase_decision(
        path,
        campaign_id=campaign.campaign_id,
        source_phase="P1",
        source_tasks_sha256=sha256_file(tasks_path),
        source_tasks=tasks,
        source_rows=rows,
        require_source_verification=True,
    )
    assert payload["phase_closed"] is True


def test_phase_decision_strict_rejects_cross_phase_or_campaign_source_rows(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    """R2-03：跨阶段或跨 campaign 的前序行必须拒绝。"""
    path, tasks, rows, tasks_path = _decision_fixture(tmp_path, campaign)
    mutations = {
        "phase": "P2",
        "campaign_id": "other-campaign",
    }
    for key, value in mutations.items():
        cross = [dict(row) for row in rows]
        cross[0][key] = value
        _rewrite_decision_evidence(path, cross)
        with pytest.raises(GateError):
            validate_phase_decision(
                path,
                campaign_id=campaign.campaign_id,
                source_phase="P1",
                source_tasks_sha256=sha256_file(tasks_path),
                source_tasks=tasks,
                source_rows=cross,
                require_source_verification=True,
            )


def test_write_phase_decision_rejects_changed_rows_on_idempotent_path(
    tmp_path: Path, campaign: CampaignConfig
) -> None:
    tasks = [
        _make_task(campaign.campaign_id, phase="P1", mode=mode, candidate_id=cid)
        for mode in ("torque", "position")
        for cid in ("base", "cand")
    ]
    rows = [_row(task) for task in tasks]
    path = tmp_path / "P1.json"
    kwargs = {
        "campaign_id": campaign.campaign_id,
        "phase": "P1",
        "tasks": tasks,
        "selected": {"torque": ["cand"], "position": ["cand"]},
    }
    write_phase_decision(path, rows=rows, **kwargs)
    write_phase_decision(path, rows=rows, **kwargs)
    changed = [dict(row) for row in rows]
    changed[0]["evidence_sha256"] = "b" * 64
    with pytest.raises(GateError):
        write_phase_decision(path, rows=changed, **kwargs)


# ---------------------------------------------------------------------------
# 阶段启动
# ---------------------------------------------------------------------------


def test_validate_phase_start_p0_accepts_identity_match(
    world: types.SimpleNamespace,
) -> None:
    tasks = [
        _make_task(
            world.config.campaign_id,
            phase="P0",
            mode=mode,
            candidate_id="base",
            code_identity_hash=world.digest,
        )
        for mode in ("torque", "position")
    ]
    result = validate_phase_start(
        world.config,
        world.root,
        "P0",
        tasks,
        workers=2,
        timeout_s=30.0,
        repo_root=world.repo,
    )
    assert result["ok"] is True
    assert result["checks"] == ["tasks_identity", "code_identity"]
    assert result["code_identity_hash"] == world.digest


def test_validate_phase_start_p0_rejects_dirty_checkout(
    world: types.SimpleNamespace, monkeypatch: Any
) -> None:
    dirty = dict(world.identity)
    dirty["dirty"] = True
    monkeypatch.setattr(
        gates, "collect_code_identity", lambda repo_root: dict(dirty)
    )
    tasks = [
        _make_task(
            world.config.campaign_id,
            phase="P0",
            mode=mode,
            candidate_id="base",
            code_identity_hash=world.digest,
        )
        for mode in ("torque", "position")
    ]
    with pytest.raises(GateError):
        validate_phase_start(
            world.config,
            world.root,
            "P0",
            tasks,
            workers=2,
            timeout_s=30.0,
            repo_root=world.repo,
        )


def test_validate_phase_start_p0_rejects_config_identity_mismatch(
    world: types.SimpleNamespace,
) -> None:
    other_identity = dict(world.identity)
    other_identity["git_commit"] = "f" * 40
    config = dataclasses.replace(
        world.config, code_identity=dict(other_identity)
    )
    tasks = [
        _make_task(
            config.campaign_id,
            phase="P0",
            mode=mode,
            candidate_id="base",
            code_identity_hash=world.digest,
        )
        for mode in ("torque", "position")
    ]
    with pytest.raises(GateError):
        validate_phase_start(
            config,
            world.root,
            "P0",
            tasks,
            workers=2,
            timeout_s=30.0,
            repo_root=world.repo,
        )


def test_validate_phase_start_p1_accepts_freeze(
    world: types.SimpleNamespace,
) -> None:
    tasks = _phase_candidate_tasks(
        world,
        phase="P1",
        candidates={"torque": ["torque-base"], "position": ["position-base"]},
    )
    result = validate_phase_start(
        world.config,
        world.root,
        "P1",
        tasks,
        workers=2,
        timeout_s=30.0,
        repo_root=world.repo,
    )
    assert result["ok"] is True
    assert result["p0_tasks_sha256"] == sha256_file(
        world.root / "tasks" / "P0.jsonl"
    )
    assert result["environment"] == FAKE_ENV


def test_validate_phase_start_p1_rejects_run_parameter_mismatch(
    world: types.SimpleNamespace,
) -> None:
    tasks = _phase_candidate_tasks(
        world,
        phase="P1",
        candidates={"torque": ["torque-base"], "position": ["position-base"]},
    )
    with pytest.raises(GateError):
        validate_phase_start(
            world.config,
            world.root,
            "P1",
            tasks,
            workers=4,
            timeout_s=30.0,
            repo_root=world.repo,
        )


def test_validate_phase_start_p1_rejects_p0_tasks_drift(
    world: types.SimpleNamespace,
) -> None:
    tasks = _phase_candidate_tasks(
        world,
        phase="P1",
        candidates={"torque": ["torque-base"], "position": ["position-base"]},
    )
    tasks_path = world.root / "tasks" / "P0.jsonl"
    tasks_path.write_bytes(tasks_path.read_bytes() + b'{"drift": true}\n')
    with pytest.raises(GateError):
        validate_phase_start(
            world.config,
            world.root,
            "P1",
            tasks,
            workers=2,
            timeout_s=30.0,
            repo_root=world.repo,
        )


def test_validate_phase_start_p1_requires_freeze(
    tmp_path: Path, campaign: CampaignConfig, monkeypatch: Any
) -> None:
    world = _make_world(tmp_path, campaign, monkeypatch)
    _write_p0_files(world)
    tasks = _phase_candidate_tasks(
        world,
        phase="P1",
        candidates={"torque": ["torque-base"], "position": ["position-base"]},
    )
    with pytest.raises((GateError, FreezeError)):
        validate_phase_start(
            world.config,
            world.root,
            "P1",
            tasks,
            workers=2,
            timeout_s=30.0,
            repo_root=world.repo,
        )


def test_validate_phase_start_p2_accepts_selected_union_baseline(
    world: types.SimpleNamespace,
) -> None:
    _seed_candidate_manifest(world)
    previous_candidates = {
        "torque": ["torque-base", "torque-cand"],
        "position": ["position-base", "position-cand"],
    }
    previous = _phase_candidate_tasks(
        world, phase="P1", candidates=previous_candidates
    )
    rows = _seed_previous_phase(
        world,
        phase="P1",
        tasks=previous,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    current = _phase_candidate_tasks(
        world, phase="P2", candidates=previous_candidates
    )
    result = validate_phase_start(
        world.config,
        world.root,
        "P2",
        current,
        workers=2,
        timeout_s=30.0,
        repo_root=world.repo,
        previous_rows=rows,
    )
    assert result["ok"] is True
    assert result["previous"] == "P1"


def test_validate_phase_start_p2_requires_previous_rows(
    world: types.SimpleNamespace,
) -> None:
    _seed_candidate_manifest(world)
    previous_candidates = {
        "torque": ["torque-base", "torque-cand"],
        "position": ["position-base", "position-cand"],
    }
    previous = _phase_candidate_tasks(
        world, phase="P1", candidates=previous_candidates
    )
    _seed_previous_phase(
        world,
        phase="P1",
        tasks=previous,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    current = _phase_candidate_tasks(
        world, phase="P2", candidates=previous_candidates
    )
    with pytest.raises(GateError):
        validate_phase_start(
            world.config,
            world.root,
            "P2",
            current,
            workers=2,
            timeout_s=30.0,
            repo_root=world.repo,
        )


def test_validate_phase_start_p2_rejects_missing_baseline(
    world: types.SimpleNamespace,
) -> None:
    _seed_candidate_manifest(world)
    previous_candidates = {
        "torque": ["torque-base", "torque-cand"],
        "position": ["position-base", "position-cand"],
    }
    previous = _phase_candidate_tasks(
        world, phase="P1", candidates=previous_candidates
    )
    rows = _seed_previous_phase(
        world,
        phase="P1",
        tasks=previous,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    current = _phase_candidate_tasks(
        world,
        phase="P2",
        candidates={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    with pytest.raises(GateError):
        validate_phase_start(
            world.config,
            world.root,
            "P2",
            current,
            workers=2,
            timeout_s=30.0,
            repo_root=world.repo,
            previous_rows=rows,
        )


def test_validate_phase_start_p3_accepts_previous_decision(
    world: types.SimpleNamespace,
) -> None:
    _seed_candidate_manifest(world)
    candidates = {
        "torque": ["torque-base", "torque-cand"],
        "position": ["position-base", "position-cand"],
    }
    p1 = _phase_candidate_tasks(world, phase="P1", candidates=candidates)
    p1_rows = _seed_previous_phase(
        world,
        phase="P1",
        tasks=p1,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    p2 = _phase_candidate_tasks(
        world,
        phase="P2",
        candidates={
            "torque": ["torque-base", "torque-cand"],
            "position": ["position-base", "position-cand"],
        },
    )
    p2_rows = _seed_previous_phase(
        world,
        phase="P2",
        tasks=p2,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    del p1_rows
    p3 = _phase_candidate_tasks(world, phase="P3", candidates=candidates)
    result = validate_phase_start(
        world.config,
        world.root,
        "P3",
        p3,
        workers=2,
        timeout_s=30.0,
        repo_root=world.repo,
        previous_rows=p2_rows,
    )
    assert result["ok"] is True
    assert result["previous"] == "P2"


def test_validate_phase_start_p4_requires_lock(
    world: types.SimpleNamespace,
) -> None:
    _seed_candidate_manifest(world)
    candidates = {
        "torque": ["torque-base", "torque-cand"],
        "position": ["position-base", "position-cand"],
    }
    p1 = _phase_candidate_tasks(world, phase="P1", candidates=candidates)
    _seed_previous_phase(
        world,
        phase="P1",
        tasks=p1,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    p2 = _phase_candidate_tasks(world, phase="P2", candidates=candidates)
    _seed_previous_phase(
        world,
        phase="P2",
        tasks=p2,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    p3 = _phase_candidate_tasks(world, phase="P3", candidates=candidates)
    p3_rows = _seed_previous_phase(
        world,
        phase="P3",
        tasks=p3,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    p4 = _phase_candidate_tasks(world, phase="P4", candidates=candidates)
    with pytest.raises(GateError):
        validate_phase_start(
            world.config,
            world.root,
            "P4",
            p4,
            workers=2,
            timeout_s=30.0,
            repo_root=world.repo,
            previous_rows=p3_rows,
        )


def test_validate_phase_start_p4_accepts_lock(
    world: types.SimpleNamespace,
) -> None:
    _seed_candidate_manifest(world)
    candidates = {
        "torque": ["torque-base", "torque-cand"],
        "position": ["position-base", "position-cand"],
    }
    p1 = _phase_candidate_tasks(world, phase="P1", candidates=candidates)
    _seed_previous_phase(
        world,
        phase="P1",
        tasks=p1,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    p2 = _phase_candidate_tasks(world, phase="P2", candidates=candidates)
    _seed_previous_phase(
        world,
        phase="P2",
        tasks=p2,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    p3 = _phase_candidate_tasks(world, phase="P3", candidates=candidates)
    p3_rows = _seed_previous_phase(
        world,
        phase="P3",
        tasks=p3,
        selected={"torque": ["torque-cand"], "position": ["position-cand"]},
    )
    _write_json(
        world.root / "decisions" / "P4_lock.json",
        {"selected": {"torque": "torque-cand", "position": "position-cand"}},
    )
    p4 = _phase_candidate_tasks(world, phase="P4", candidates=candidates)
    result = validate_phase_start(
        world.config,
        world.root,
        "P4",
        p4,
        workers=2,
        timeout_s=30.0,
        repo_root=world.repo,
        previous_rows=p3_rows,
    )
    assert result["ok"] is True
    assert result["lock"]["torque"] == "torque-cand"
