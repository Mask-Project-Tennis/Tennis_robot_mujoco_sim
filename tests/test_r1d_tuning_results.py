"""T3 提取与统计测试：失败分母、阶段选择、配对统计与全 miss 退化。"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import r1d_tuning_evidence as evidence_module
from scripts.exp import r1d_tuning_gates
from scripts.exp.r1d_tuning_evidence import EvidenceIntegrityError
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION_V2,
    PhysicalCondition,
    TaskSpec,
    build_task_identity,
    compute_task_id,
    sha256_file,
    sha256_payload,
    task_payload_digest,
    write_tasks,
)
from scripts.extract import extract_r1d_tuning_results as extractor
from scripts.extract.extract_r1d_tuning_results import (
    ExtractError,
    PhaseNotClosedError,
    _condition_candidate_entries,
    _load_decision,
    holm_adjust,
    load_campaign_data,
    mcnemar_exact,
    paired_bootstrap_diff,
    select_p1,
    select_p2,
    select_p3,
    summarize_campaign,
    wilson_interval,
    write_results_csv,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol

RESULT_COLUMNS = (
    "task_id",
    "attempt_id",
    "phase",
    "mode",
    "candidate_id",
    "case_id",
    "physics_condition_id",
    "status",
    "failure_reason",
    "safe_complete_success",
    "forbidden_contact",
    "post_contact_safety_stop",
    "contact_success",
    "post_contact_steps",
    "settle_ok",
    "numerical_failure",
    "error",
    "attempt_dir",
    "completion_path",
)


def _make_task(
    *,
    phase: str,
    mode: str,
    candidate_id: str,
    case_id: str,
    condition_id: str = "nominal",
) -> TaskSpec:
    """构造最小但身份自洽的 TaskSpec，避免依赖真实 campaign 生成。"""
    identity: dict[str, Any] = {
        "schema": TASK_SCHEMA_VERSION,
        "campaign_id": "test-campaign",
        "phase": phase,
        "mode": mode,
        "candidate_id": candidate_id,
        "case_id": case_id,
        "physics_condition_id": condition_id,
        "evaluation_protocol_hash": "e" * 64,
        "code_identity_hash": "c" * 64,
        "physics_model_hash": "p" * 64,
    }
    return TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(identity),
        campaign_id="test-campaign",
        phase=phase,
        mode=mode,
        candidate_id=candidate_id,
        case_id=case_id,
        physics_condition_id=condition_id,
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


def _write_campaign(
    root: Path,
    *,
    phase: str,
    tasks: list[TaskSpec],
    rows: list[dict[str, Any]],
    candidate_modes: dict[str, str] | None = None,
    baselines: set[str] | None = None,
    write_results: bool = True,
    write_valid_manifest: bool = True,
) -> Path:
    """写一个最小 RunCatalog v1 campaign，供 T3 读取。"""
    root.mkdir(parents=True, exist_ok=True)
    write_tasks(root / "tasks" / f"{phase}.jsonl", tasks)
    candidates_dir = root / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    for candidate_id, mode in sorted((candidate_modes or {}).items()):
        payload = {
            "candidate_id": candidate_id,
            "mode": mode,
            "is_baseline": bool(baselines and candidate_id in baselines),
            "ordinal": 0,
        }
        (candidates_dir / f"{candidate_id}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    if write_results:
        with (root / "results.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(RESULT_COLUMNS), extrasaction="ignore"
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in RESULT_COLUMNS})
    if write_valid_manifest:
        (root / "manifest.json").write_text(
            json.dumps(
                {
                    "run_root": ".",
                    "data_root": ".",
                    "identity": {"robot_id": "unitree_r1d"},
                }
            ),
            encoding="utf-8",
        )
    catalog = {
        "schema_version": 1,
        "robot_id": "unitree_r1d",
        "run_root": ".",
        "data_root": ".",
        "runs_csv": "results.csv",
        "manifest_path": "manifest.json",
        "source_sets": {"r1d_v12_tuning": phase},
        "path_base": "run_root",
    }
    catalog_path = root / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    return catalog_path


def _row(
    task: TaskSpec,
    *,
    status: str = "ok",
    success: bool = False,
    forbidden: bool = False,
    post_stop: bool = False,
    contact: bool = False,
    numerical: bool = False,
    failure: str = "",
    attempt: str = "attempt-0001",
) -> dict[str, Any]:
    """生成一条 results.csv 行。"""
    return {
        "task_id": task.task_id,
        "attempt_id": attempt,
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "status": status,
        "failure_reason": failure,
        "safe_complete_success": "1" if success else "0",
        "forbidden_contact": "1" if forbidden else "0",
        "post_contact_safety_stop": "1" if post_stop else "0",
        "contact_success": "1" if contact else "0",
        "post_contact_steps": "100" if contact else "0",
        "settle_ok": "1" if success else "0",
        "numerical_failure": "1" if numerical else "0",
        "error": "",
        "attempt_dir": f"raw/{task.task_id}/{attempt}",
        "completion_path": "",
    }


def _make_v2_task(
    *,
    phase: str,
    mode: str,
    candidate_id: str,
    case_id: str,
    condition_id: str = "nominal",
    campaign_id: str = "test-campaign",
) -> TaskSpec:
    """构造身份自洽的 v2 TaskSpec（科学载荷→摘要→identity→task_id）。"""
    condition = PhysicalCondition(
        condition_id=condition_id,
        damping_scale=1.0,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
        notes="测试条件",
    )
    protocol = EvaluationProtocol()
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
        code_identity_hash="c" * 64,
        physics_model_hash="p" * 64,
        mode=mode,
        candidate_id=candidate_id,
        case_id=case_id,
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
        case_id=case_id,
        physics_condition_id=condition.condition_id,
        evaluation_protocol_hash=protocol.hash,
        code_identity_hash="c" * 64,
        physics_model_hash="p" * 64,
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


def _evidence_row(
    task: TaskSpec,
    *,
    status: str = "ok",
    success: bool = True,
    attempt: str = "attempt-0001",
    **overrides: Any,
) -> dict[str, Any]:
    """构造 71 键规范证据行的测试替身（真实身份字段来自 task）。"""
    row: dict[str, Any] = {
        "row_schema": "r1d_tuning_evidence_row_v1",
        "task_id": task.task_id,
        "attempt_id": attempt,
        "campaign_id": task.campaign_id,
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "code_identity_hash": task.code_identity_hash,
        "physics_model_hash": task.physics_model_hash,
        "evaluation_protocol_hash": task.evaluation_protocol_hash,
        "task_payload_sha256": task.task_payload_sha256,
        "kind": "evaluated",
        "evaluation_schema": "r1d_tuning_evaluation_v1",
        "status": status,
        "effective_status": status,
        "validation_status": "validated",
        "error_kind": None,
        "safe_complete_success": success,
        "success": success,
        "failure_reason": "",
        "diagnostic_status": "known",
        "resolution_reason": "ok",
        "resolution_sha256": "a" * 64,
        "completion_sha256": "b" * 64,
        "input_validation_sha256": "1" * 64,
        "evidence_sha256": "d" * 64,
        "evidence_npz_sha256": "2" * 64,
        "evaluation_sha256": "3" * 64,
        "completion_status": status,
        "started_utc": "2026-01-01T00:00:00+00:00",
        "finished_utc": "2026-01-01T00:01:00+00:00",
        "contact_success": success,
        "stop_after_contact": False,
        "post_contact_steps": 100 if success else 0,
        "settle_ok": success,
        "numerical_failure": False,
        "forbidden_contact": False,
    }
    row.update(overrides)
    return row


def _materialise_attempts(
    root: Path, tasks: list[TaskSpec], attempt: str = "attempt-0001"
) -> None:
    """为每个任务创建 attempt 目录与 completion.json（内容由 seam 替身决定）。"""
    for task in tasks:
        attempt_dir = root / "raw" / task.task_id / attempt
        attempt_dir.mkdir(parents=True, exist_ok=True)
        (attempt_dir / "completion.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def fake_evidence(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[str, str], dict[str, Any]]:
    """把 extractor 的证据 seam 替换成内存规范行表。"""
    rows: dict[tuple[str, str], dict[str, Any]] = {}

    def _fake_verify(
        task: TaskSpec, completion_path: Path
    ) -> dict[str, Any]:
        key = (task.task_id, completion_path.parent.name)
        if key not in rows:
            raise AssertionError(f"测试缺少规范证据行：{key}")
        return dict(rows[key])

    monkeypatch.setattr(extractor, "_verify_completion_row", _fake_verify)
    return rows


@pytest.fixture
def stubbed_canonical_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list[dict[str, Any]]]:
    """把前序规范行收集器换成内存表（键=tasks 路径，值=该阶段全部规范行）。

    P3/P4 前序决策的 source_rows 绑定仍由 gates 真实校验；这里只隔离磁盘证据
    编解码（其自身由 tests/test_r1d_tuning_evidence.py 覆盖）。
    """
    registry: dict[str, list[dict[str, Any]]] = {}

    def _fake_collect(
        tasks_path: Path,
        _tasks: Any,
        *,
        campaign_root: Path,
    ) -> list[dict[str, Any]]:
        del campaign_root
        return [dict(row) for row in registry.get(str(tasks_path), [])]

    monkeypatch.setattr(
        evidence_module,
        "collect_phase_canonical_rows",
        _fake_collect,
        raising=False,
    )
    return registry


def _write_previous_p3_decision(
    root: Path,
    evidence: dict[tuple[str, str], dict[str, Any]],
    *,
    campaign_id: str = "test-campaign",
    selected: dict[str, list[str]] | None = None,
    canonical_rows: dict[str, list[dict[str, Any]]] | None = None,
) -> list[TaskSpec]:
    """构造闭合 P3 阶段并写经验证的 P3 决策，供 P4 测试消费。"""
    p3_tasks = [
        _make_v2_task(
            phase="P3", mode="torque", candidate_id="base", case_id="p3-base"
        ),
        _make_v2_task(
            phase="P3", mode="torque", candidate_id="cand", case_id="p3-cand"
        ),
    ]
    for task in p3_tasks:
        evidence[(task.task_id, "attempt-0001")] = _evidence_row(
            task, success=task.candidate_id == "cand"
        )
    tasks_path = root / "tasks" / "P3.jsonl"
    write_tasks(tasks_path, p3_tasks)
    rows = [evidence[(task.task_id, "attempt-0001")] for task in p3_tasks]
    r1d_tuning_gates.write_phase_decision(
        root / "decisions" / "P3.json",
        campaign_id=campaign_id,
        phase="P3",
        tasks=p3_tasks,
        rows=rows,
        selected=selected or {"torque": ["cand"], "position": []},
        tasks_path=tasks_path,
    )
    if canonical_rows is not None:
        canonical_rows[str(tasks_path)] = [dict(row) for row in rows]
    return p3_tasks


def test_wilson_interval_matches_known_value() -> None:
    low, high = wilson_interval(7, 10)
    assert low == pytest.approx(0.3968, abs=1e-3)
    assert high == pytest.approx(0.8922, abs=1e-3)
    assert wilson_interval(0, 0) is None


def test_mcnemar_exact_matches_known_value() -> None:
    assert mcnemar_exact(3, 1) == pytest.approx(0.625)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(2, 10) == pytest.approx(2 * 79 / 4096)


def test_holm_adjust_matches_known_order() -> None:
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx(
        [0.03, 0.06, 0.06]
    )
    assert holm_adjust([]) == []


def test_paired_bootstrap_is_deterministic() -> None:
    first = paired_bootstrap_diff([True, False, True, True], [False] * 4)
    second = paired_bootstrap_diff([True, False, True, True], [False] * 4)
    assert first is not None and second is not None
    assert first == second
    assert first[0] == pytest.approx(0.75)


def _entry(
    candidate_id: str,
    rate: float | None,
    *,
    baseline: bool = False,
    forbidden: int = 0,
    numerical: int = 0,
) -> dict[str, Any]:
    """构造候选汇总行供选择函数单测。"""
    return {
        "candidate_id": candidate_id,
        "mode": "torque",
        "is_baseline": baseline,
        "success_rate": rate,
        "forbidden_contact": forbidden,
        "numerical_failure": numerical,
        "forbidden_rate": 0.0 if rate is None else forbidden,
        "post_contact_stop_rate": 0.0,
    }


def test_select_p1_ranking_and_veto() -> None:
    candidates = {
        "torque": [
            _entry("base", 0.5, baseline=True),
            _entry("a", 0.7),
            _entry("b", 0.7),
            _entry("c", 0.9, forbidden=1),
            _entry("d", 0.6, numerical=1),
        ]
    }
    selected = select_p1(candidates)
    assert selected["torque"] == ["a", "b"]


def test_select_p2_requires_strict_improvement() -> None:
    candidates = {
        "torque": [
            _entry("base", 0.5, baseline=True),
            _entry("same", 0.5),
            _entry("better", 0.6),
        ]
    }
    assert select_p2(candidates)["torque"] == "better"


def test_select_p3_per_condition_non_inferiority_and_veto() -> None:
    candidates = {
        "torque": [_entry("base", 0.5, baseline=True), _entry("cand", 0.4)],
        "position": [_entry("pbase", 0.5, baseline=True), _entry("pcand", 0.39)],
    }
    conditions = {
        ("torque", "cand", "nominal"): {"success_rate": 0.40},
        ("torque", "base", "nominal"): {"success_rate": 0.50},
        ("torque", "cand", "hard"): {"success_rate": 0.30},
        ("torque", "base", "hard"): {"success_rate": 0.35},
        ("position", "pcand", "nominal"): {"success_rate": 0.39},
        ("position", "pbase", "nominal"): {"success_rate": 0.50},
        ("position", "pcand", "hard"): {
            "success_rate": 0.30,
            "forbidden_contact": 1,
        },
        ("position", "pbase", "hard"): {"success_rate": 0.30},
    }
    promoted = {"torque": "cand", "position": "pcand"}
    selected = select_p3(
        candidates, conditions, promoted, ["nominal", "hard"]
    )
    assert selected["torque"] == "cand"
    assert selected["position"] is None


def test_loading_uses_planned_denominator_and_keeps_failures(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    tasks = [
        _make_v2_task(
            phase="P0", mode="torque", candidate_id="base", case_id=f"case-{i}"
        )
        for i in range(4)
    ]
    rows = [
        _row(tasks[0], success=True, contact=True),
        _row(tasks[1], status="failed", failure="safety_filter_stop"),
        _row(tasks[2], status="timeout", failure="timeout"),
    ]
    catalog = _write_campaign(
        tmp_path / "campaign",
        phase="P0",
        tasks=tasks,
        rows=rows,
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(tmp_path / "campaign", tasks[:3])
    fake_evidence[(tasks[0].task_id, "attempt-0001")] = _evidence_row(
        tasks[0], success=True
    )
    fake_evidence[(tasks[1].task_id, "attempt-0001")] = _evidence_row(
        tasks[1], status="failed", success=False
    )
    fake_evidence[(tasks[2].task_id, "attempt-0001")] = _evidence_row(
        tasks[2], status="timeout", success=False
    )
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    overall = summary["overall"]["torque"]
    assert data.phase == "P0"
    assert overall["planned"] == 4
    assert overall["success"] == 1
    assert overall["safe_complete_success"] == 1
    assert overall["success_rate"] == pytest.approx(0.25)
    assert overall["error"] == 0
    assert overall["timeout"] == 1
    assert overall["missing"] == 1
    assert overall["observed"] == 3
    assert overall["inference_available"] is False
    assert overall["unavailable_reason"] == "incomplete_plan"

    output = tmp_path / "stats" / "results.csv"
    write_results_csv(output, data)
    with output.open(encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 4
    assert {row["status"] for row in written} == {
        "ok",
        "failed",
        "timeout",
        "missing",
    }
    assert sum(int(row["selected"]) for row in written) == 4


def test_p1_end_to_end_selects_best_candidate(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """P1 闭合后写 decision v2，且决策摘要可被 gates 复核。"""
    tasks: list[TaskSpec] = []
    rows: list[dict[str, Any]] = []
    for candidate_id, successes in (("base", 2), ("cand", 4)):
        for case_index in range(4):
            task = _make_v2_task(
                phase="P1",
                mode="torque",
                candidate_id=candidate_id,
                case_id=f"case-{case_index}",
            )
            tasks.append(task)
            rows.append(
                _row(
                    task,
                    success=case_index < successes,
                    contact=case_index < successes,
                )
            )
            fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
                task, success=case_index < successes
            )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=tasks,
        rows=rows,
        candidate_modes={"base": "torque", "cand": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, tasks)
    # 额外终态 attempt：决策必须封存“全部规范行”，不能只封存被选中的 attempt。
    retried = tasks[0]
    _materialise_attempts(root, [retried], attempt="attempt-0002")
    fake_evidence[(retried.task_id, "attempt-0002")] = _evidence_row(
        retried, status="timeout", success=False, failure_reason="timeout"
    )
    summary = summarize_campaign(catalog)
    assert summary["phase_closed"] is True
    assert summary["stage"]["P1"]["selected"]["torque"] == ["cand"]
    assert summary["by_candidate"]["torque"][0]["is_baseline"] is True
    decision_path = root / "decisions" / "P1.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assert decision["schema"] == r1d_tuning_gates.PHASE_DECISION_SCHEMA
    assert decision["selected"] == {"torque": ["cand"], "position": []}
    tasks_sha = sha256_file(root / "tasks" / "P1.jsonl")
    assert decision["source_tasks_sha256"] == tasks_sha
    data = load_campaign_data(catalog)
    assert len(data.rows) == len(tasks) + 1
    # source_evidence_sha256 必须由全部规范行（含未选中的 attempt-0002）重算。
    assert decision["source_evidence_sha256"] == sha256_payload(
        r1d_tuning_gates._selected_digest(data.rows)
    )
    recomputed_rows = list(data.rows)
    validated = r1d_tuning_gates.validate_phase_decision(
        decision_path,
        campaign_id="test-campaign",
        source_phase="P1",
        source_tasks_sha256=tasks_sha,
        source_rows=recomputed_rows,
        candidate_meta=data.candidate_meta,
        require_source_verification=True,
    )
    assert validated["source_evidence_sha256"] == decision["source_evidence_sha256"]
    # 任何一行被篡改都必须复核失败（all-rows 封存不可绕过）。
    recomputed_rows[-1]["status"] = "failed"
    with pytest.raises(r1d_tuning_gates.GateError, match="source_evidence_sha256"):
        r1d_tuning_gates.validate_phase_decision(
            decision_path,
            campaign_id="test-campaign",
            source_phase="P1",
            source_tasks_sha256=tasks_sha,
            source_rows=recomputed_rows,
        )


@pytest.mark.parametrize(
    "lock_payload",
    [
        {"selected": {"torque": "cand"}},
        {"torque": ["cand"]},
        {"selected": {"torque": ["cand"]}},
        {"torque": "cand"},
    ],
    ids=["wrapped-str", "direct-single-list", "wrapped-single-list", "direct-str"],
)
def test_p4_lock_and_paired_comparison(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    stubbed_canonical_rows: dict[str, list[dict[str, Any]]],
    lock_payload: dict[str, Any],
) -> None:
    """P4 使用已校验 P3 决策与锁参文件做配对检验，并写 P4 decision。

    锁参形状由门禁/提取共用的 ``normalize_p4_selection`` 规范化：包裹式
    与直接 mode 映射、字符串与单元素列表都必须得到同一候选集合。
    """
    tasks: list[TaskSpec] = []
    rows: list[dict[str, Any]] = []
    # 四例：候选 3 胜 1 负；基线 1 胜 3 负；b=3, c=1。
    candidate_success = [True, True, True, False]
    baseline_success = [False, False, False, True]
    for case_index in range(4):
        for candidate_id, outcome in (
            ("base", baseline_success[case_index]),
            ("cand", candidate_success[case_index]),
        ):
            task = _make_v2_task(
                phase="P4",
                mode="torque",
                candidate_id=candidate_id,
                case_id=f"case-{case_index}",
            )
            tasks.append(task)
            rows.append(_row(task, success=outcome, contact=outcome))
            fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
                task, success=outcome
            )
    # 一个基线对子诊断未知：仍留在配对分母，单独报告 unknown_pairs。
    first_base = tasks[0]
    fake_evidence[(first_base.task_id, "attempt-0001")] = _evidence_row(
        first_base, success=False, diagnostic_status="unknown"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P4",
        tasks=tasks,
        rows=rows,
        candidate_modes={"base": "torque", "cand": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, tasks)
    _write_previous_p3_decision(
        root, fake_evidence, canonical_rows=stubbed_canonical_rows
    )
    (root / "decisions" / "P4_lock.json").write_text(
        json.dumps(lock_payload), encoding="utf-8"
    )
    summary = summarize_campaign(catalog)
    stage = summary["stage"]["P4"]
    assert stage["locked"]["torque"] == "cand"
    comparison = stage["comparisons"][0]
    assert comparison["paired_cases"] == 4
    assert comparison["discordant_candidate_only"] == 3
    assert comparison["discordant_baseline_only"] == 1
    assert comparison["mcnemar_exact_p"] == pytest.approx(0.625)
    assert comparison["holm_adjusted_p"] == pytest.approx(0.625)
    assert comparison["candidate_rate"] == pytest.approx(0.75)
    assert comparison["baseline_rate"] == pytest.approx(0.25)
    assert comparison["unknown_pairs"] == 1
    decision = json.loads(
        (root / "decisions" / "P4.json").read_text(encoding="utf-8")
    )
    assert decision["schema"] == r1d_tuning_gates.PHASE_DECISION_SCHEMA
    assert decision["selected"] == {"torque": ["cand"], "position": []}


def test_p4_requires_lock(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    stubbed_canonical_rows: dict[str, list[dict[str, Any]]],
) -> None:
    tasks = [
        _make_v2_task(
            phase="P4", mode="torque", candidate_id="base", case_id="case-0"
        )
    ]
    task = tasks[0]
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task, success=True
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P4",
        tasks=tasks,
        rows=[_row(task, success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, tasks)
    _write_previous_p3_decision(
        root, fake_evidence, canonical_rows=stubbed_canonical_rows
    )
    summary = summarize_campaign(catalog)
    assert summary["stage"]["P4"]["unavailable_reason"] == "missing_p4_lock"
    assert not (root / "decisions" / "P4.json").exists()


@pytest.mark.parametrize(
    "raw_lock",
    [
        "[]",
        '{"selected": {"torque": ["cand", "base"]}}',
        '{"selected": {"mode-x": "cand"}}',
    ],
    ids=["top-level-list", "two-item-list", "unknown-mode"],
)
def test_p4_bad_lock_shape_raises_extract_error(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    stubbed_canonical_rows: dict[str, list[dict[str, Any]]],
    raw_lock: str,
) -> None:
    """坏锁参形状在提取侧必须清晰拒绝，不得字符串化成伪候选或静默降级。"""
    tasks = [
        _make_v2_task(
            phase="P4", mode="torque", candidate_id="base", case_id="case-0"
        )
    ]
    task = tasks[0]
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task, success=True
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P4",
        tasks=tasks,
        rows=[_row(task, success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, tasks)
    _write_previous_p3_decision(
        root, fake_evidence, canonical_rows=stubbed_canonical_rows
    )
    (root / "decisions" / "P4_lock.json").write_text(raw_lock, encoding="utf-8")
    with pytest.raises(ExtractError, match="形状不合法"):
        summarize_campaign(catalog)


def test_p4_bad_lock_json_raises_extract_error(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    stubbed_canonical_rows: dict[str, list[dict[str, Any]]],
) -> None:
    """坏 JSON 锁参文件按“损坏”拒绝，而不是当成无锁参。"""
    tasks = [
        _make_v2_task(
            phase="P4", mode="torque", candidate_id="base", case_id="case-0"
        )
    ]
    task = tasks[0]
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task, success=True
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P4",
        tasks=tasks,
        rows=[_row(task, success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, tasks)
    _write_previous_p3_decision(
        root, fake_evidence, canonical_rows=stubbed_canonical_rows
    )
    (root / "decisions" / "P4_lock.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ExtractError, match="损坏"):
        summarize_campaign(catalog)


def test_all_miss_degrades_to_null_inference(tmp_path: Path) -> None:
    tasks = [
        _make_task(
            phase="P0", mode="torque", candidate_id="base", case_id=f"case-{i}"
        )
        for i in range(2)
    ]
    catalog = _write_campaign(
        tmp_path / "campaign",
        phase="P0",
        tasks=tasks,
        rows=[_row(task, status="failed", failure="safety_filter_stop") for task in tasks],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    summary = summarize_campaign(catalog)
    overall = summary["overall"]["torque"]
    assert overall["success_rate"] == 0.0
    assert overall["success_rate_ci95"][0] == 0.0
    assert overall["inference_available"] is False
    assert overall["unavailable_reason"] == "all_miss"


def test_no_contact_completion_stop_after_contact_is_ignored(tmp_path: Path) -> None:
    """旧 completion 把无接触回合写成 stop_after_contact 时，T3 必须忽略。"""
    task = _make_task(
        phase="P0",
        mode="position",
        candidate_id="position-base",
        case_id="case-x",
    )
    row = _row(task, contact=False, post_stop=False, failure="no_qualified_contact")
    row["post_contact_safety_stop"] = ""
    row["contact_success"] = "0"
    catalog_path = _write_campaign(
        tmp_path,
        phase="P0",
        tasks=[task],
        rows=[row],
        candidate_modes={"position-base": "position"},
        baselines={"position-base"},
    )
    attempt = tmp_path / "raw" / task.task_id / "attempt-0001"
    attempt.mkdir(parents=True)
    (attempt / "completion.json").write_text(
        json.dumps(
            {
                "metrics": {
                    "contact": {"contact_success": False},
                    "safety": {"stop_after_contact": True},
                    "safe_complete_success": False,
                }
            }
        ),
        encoding="utf-8",
    )
    data = load_campaign_data(catalog_path)
    assert data.rows[0]["contact_success"] is False
    assert data.rows[0]["post_contact_safety_stop"] is False


def test_bad_journal_is_reported(tmp_path: Path) -> None:
    tasks = [
        _make_task(
            phase="P0", mode="torque", candidate_id="base", case_id="case-0"
        )
    ]
    catalog = _write_campaign(
        tmp_path / "campaign",
        phase="P0",
        tasks=tasks,
        rows=[],
        candidate_modes={"base": "torque"},
        baselines={"base"},
        write_results=False,
    )
    (tmp_path / "campaign" / "journal.jsonl").write_text(
        "{not valid json\n", encoding="utf-8"
    )
    with pytest.raises(ExtractError):
        load_campaign_data(catalog)


def test_condition_candidate_entries_separate_by_candidate(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    tasks = [
        _make_v2_task(
            phase="P3",
            mode="torque",
            candidate_id=candidate_id,
            case_id=f"case-{candidate_id}-{condition}",
            condition_id=condition,
        )
        for candidate_id in ("base", "cand")
        for condition in ("nominal", "hard")
    ]
    rows = [
        _row(task, success=(task.candidate_id == "cand"), contact=True)
        for task in tasks
    ]
    catalog = _write_campaign(
        tmp_path / "campaign",
        phase="P3",
        tasks=tasks,
        rows=rows,
        candidate_modes={"base": "torque", "cand": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(tmp_path / "campaign", tasks)
    for task in tasks:
        fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
            task, success=task.candidate_id == "cand"
        )
    data = load_campaign_data(catalog)
    conditions = _condition_candidate_entries(data)
    assert conditions[("torque", "cand", "nominal")]["success_rate"] == 1.0
    assert conditions[("torque", "base", "nominal")]["success_rate"] == 0.0


def test_load_decision_rejects_non_object(tmp_path: Path) -> None:
    decisions = tmp_path / "decisions"
    decisions.mkdir()
    (decisions / "P4_lock.json").write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError):
        _load_decision(tmp_path, "P4_lock.json")


def test_csv_success_without_evidence_is_not_trusted(tmp_path: Path) -> None:
    """CSV 声称成功但无证据：标 csv_unverified，阶段不闭合、不写决策。"""
    task = _make_v2_task(
        phase="P1", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=[task],
        rows=[_row(task, success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    row = next(item for item in data.rows if item["task_id"] == task.task_id)
    assert row["csv_unverified"] is True
    assert row["verified"] is False
    assert row["success"] is False
    assert summary["phase_closed"] is False
    assert summary["stage"]["P1"]["status"] == "progress"
    assert "selected" not in summary["stage"]["P1"]
    assert not (root / "decisions" / "P1.json").exists()


def test_csv_conflict_with_evidence_raises(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """CSV 成功与已验证证据失败冲突时必须抛错，绝不 best-of。"""
    task = _make_v2_task(
        phase="P1", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=[task],
        rows=[_row(task, success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task])
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task, success=False
    )
    with pytest.raises(ExtractError, match="CSV 与证据冲突"):
        load_campaign_data(catalog)


def test_invalid_evidence_blocks_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """证据校验异常转成 invalid 行，阶段不闭合且不写决策。"""
    task = _make_v2_task(
        phase="P1", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=[task],
        rows=[_row(task, success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task])

    def _raise_integrity(
        _task: TaskSpec, _completion_path: Path
    ) -> dict[str, Any]:
        raise EvidenceIntegrityError("证据摘要不一致")

    monkeypatch.setattr(extractor, "_verify_completion_row", _raise_integrity)
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    row = next(item for item in data.rows if item["task_id"] == task.task_id)
    assert row["status"] == "invalid"
    assert row["validation_status"] == "invalid"
    assert row["error_kind"] == "artifact_integrity_error"
    assert row["verified"] is False
    assert summary["phase_closed"] is False
    assert not (root / "decisions" / "P1.json").exists()


def test_unclosed_phase_writes_no_decision(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """一个模式有 missing 任务时整阶段不闭合，只输出 progress。"""
    complete = _make_v2_task(
        phase="P1", mode="torque", candidate_id="base", case_id="case-0"
    )
    missing = _make_v2_task(
        phase="P1", mode="position", candidate_id="pbase", case_id="case-1"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=[complete, missing],
        rows=[_row(complete, success=True, contact=True)],
        candidate_modes={"base": "torque", "pbase": "position"},
        baselines={"base", "pbase"},
    )
    _materialise_attempts(root, [complete])
    fake_evidence[(complete.task_id, "attempt-0001")] = _evidence_row(
        complete, success=True
    )
    summary = summarize_campaign(catalog)
    assert summary["phase_closed"] is False
    assert missing.task_id in summary["completion_status"]["missing_task_ids"]
    assert summary["stage"]["P1"]["status"] == "progress"
    assert summary["stage"]["P1"]["terminal_tasks"] == 1
    assert not (root / "decisions" / "P1.json").exists()


def test_direct_select_rejects_unclosed_phase() -> None:
    """直接调用 select_* 并传入未闭合状态时也必须拒绝晋级。"""
    candidates = {"torque": [_entry("a", 0.9)]}
    status = {"phase_closed": False, "reasons": ["存在缺失任务"]}
    with pytest.raises(PhaseNotClosedError, match="阶段未闭合"):
        select_p1(candidates, completion_status=status)
    with pytest.raises(PhaseNotClosedError, match="阶段未闭合"):
        select_p2(candidates, completion_status=status)
    with pytest.raises(PhaseNotClosedError, match="阶段未闭合"):
        select_p3(candidates, {}, {}, [], completion_status=status)


def test_empty_selected_mode_keeps_empty_list_without_baseline(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """候选未严格优于基线时该模式停止：决策保留空列表，不补 baseline。"""
    tasks: list[TaskSpec] = []
    rows: list[dict[str, Any]] = []
    for candidate_id, successes in (("base", 2), ("cand", 1)):
        for case_index in range(4):
            task = _make_v2_task(
                phase="P2",
                mode="torque",
                candidate_id=candidate_id,
                case_id=f"case-{case_index}",
            )
            tasks.append(task)
            rows.append(
                _row(
                    task,
                    success=case_index < successes,
                    contact=case_index < successes,
                )
            )
            fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
                task, success=case_index < successes
            )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P2",
        tasks=tasks,
        rows=rows,
        candidate_modes={"base": "torque", "cand": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, tasks)
    summary = summarize_campaign(catalog)
    assert summary["phase_closed"] is True
    assert summary["stage"]["P2"]["selected"]["torque"] is None
    decision = json.loads(
        (root / "decisions" / "P2.json").read_text(encoding="utf-8")
    )
    assert decision["selected"] == {"torque": [], "position": []}
    assert "base" not in decision["selected"]["torque"]


def test_v1_tasks_are_legacy_insufficient_evidence(tmp_path: Path) -> None:
    """旧 v1 任务只读 CSV 历史值：legacy/证据不足，永不闭合或晋级。"""
    tasks = [
        _make_task(
            phase="P1",
            mode="torque",
            candidate_id="base",
            case_id=f"case-{index}",
        )
        for index in range(2)
    ]
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=tasks,
        rows=[_row(task, success=True, contact=True) for task in tasks],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    assert data.legacy is True
    assert data.phase_closed is False
    assert all(row["legacy"] is True for row in data.rows)
    assert all(row["verified"] is False for row in data.rows)
    assert summary["phase_closed"] is False
    assert summary["legacy"] is True
    assert summary["insufficient_evidence"] is True
    assert summary["legacy_tasks"] == 2
    assert summary["stage"]["P1"]["status"] == "progress"
    assert not (root / "decisions" / "P1.json").exists()
    with pytest.raises(PhaseNotClosedError):
        select_p1(
            {"torque": [_entry("base", 1.0, baseline=True)]},
            completion_status=data.completion_status,
        )


# ---------------------------------------------------------------------------
# R1 返修：有效 success、unknown 计数、attempt 完整性、decision source rows
# ---------------------------------------------------------------------------


def test_validated_timeout_with_completion_success_is_not_main_success(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """completion 报成功但 verified timeout：主 success=0、评分入诊断列、无 CSV 伪冲突。"""
    task = _make_v2_task(
        phase="P0", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P0",
        tasks=[task],
        rows=[_row(task, status="timeout", success=False, failure="timeout")],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task])
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task, status="timeout", success=False, safe_complete_success=True
    )
    # 旧口径会把 CSV 的 0 与原始评分 1 判成“CSV 与证据冲突”；新口径用有效 success 不冲突。
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    overall = summary["overall"]["torque"]
    assert data.phase_closed is True
    assert summary["phase_closed"] is True
    assert overall["success"] == 0
    assert overall["safe_complete_success"] == 0
    assert overall["success_rate"] == 0.0
    assert overall["timeout"] == 1
    row = next(item for item in data.rows if item["task_id"] == task.task_id)
    assert row["success"] is False
    assert row["safe_complete_success"] is False
    assert row["scoring_safe_complete_success"] is True

    output = tmp_path / "stats" / "results.csv"
    write_results_csv(output, data)
    with output.open(encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    written_row = next(
        item for item in written if item["attempt_id"] == "attempt-0001"
    )
    assert written_row["safe_complete_success"] == "0"
    assert written_row["scoring_safe_complete_success"] == "1"


def test_validated_timeout_without_diagnostics_can_close_phase(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """合法 timeout 无轨迹：诊断 unknown 仍算 terminal，阶段可闭合且 success=0。"""
    task = _make_v2_task(
        phase="P0", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P0",
        tasks=[task],
        rows=[_row(task, status="timeout", success=False, failure="timeout")],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task])
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task,
        status="timeout",
        success=False,
        safe_complete_success=True,
        diagnostic_status="unknown",
    )
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    assert data.phase_closed is True
    assert summary["phase_closed"] is True
    assert summary["overall"]["torque"]["success"] == 0
    assert summary["overall"]["torque"]["timeout"] == 1
    assert summary["overall"]["torque"]["success_unknown"] == 1
    assert data.selected[task.task_id]["attempt_id"] == "attempt-0001"
    assert (
        summary["completion_status"]["task_categories"][task.task_id]
        == "terminal"
    )


def test_direct_select_rejects_explicit_incomplete_entries_without_status() -> None:
    """未传 completion_status 时，显式 incomplete/missing/observed<planned/unavailable 仍拒绝。"""
    p1_candidates = {
        "torque": [_entry("a", 1.0), {**_entry("inc", 1.0), "incomplete": True}]
    }
    with pytest.raises(PhaseNotClosedError, match="阶段未闭合"):
        select_p1(p1_candidates)

    p2_candidates = {
        "torque": [
            _entry("base", 0.5, baseline=True),
            {
                **_entry("bad", 0.7),
                "planned": 40,
                "observed": 1,
                "missing": 39,
            },
        ]
    }
    with pytest.raises(PhaseNotClosedError, match="阶段未闭合"):
        select_p2(p2_candidates)

    p3_conditions = {
        ("torque", "cand", "nominal"): {
            "success_rate": 0.5,
            "unavailable_reason": "incomplete_plan",
        }
    }
    with pytest.raises(PhaseNotClosedError, match="阶段未闭合"):
        select_p3(
            {
                "torque": [
                    _entry("base", 0.5, baseline=True),
                    _entry("cand", 0.5),
                ]
            },
            p3_conditions,
            {"torque": "cand"},
            ["nominal"],
        )


def test_invalid_later_attempt_blocks_and_is_selected(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """terminal attempt1 + invalid attempt2：不得选 attempt1，阶段不得闭合。"""
    task = _make_v2_task(
        phase="P1", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=[task],
        rows=[_row(task, success=True, contact=True, attempt="attempt-0001")],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task], attempt="attempt-0001")
    _materialise_attempts(root, [task], attempt="attempt-0002")
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(task, success=True)
    verified_first = extractor._verify_completion_row

    def _verify(task_arg: TaskSpec, completion_path: Path) -> dict[str, Any]:
        if completion_path.parent.name == "attempt-0002":
            raise EvidenceIntegrityError("attempt-0002 摘要损坏")
        return verified_first(task_arg, completion_path)

    monkeypatch.setattr(extractor, "_verify_completion_row", _verify)
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    chosen = data.selected[task.task_id]
    assert chosen["attempt_id"] == "attempt-0002"
    assert chosen["status"] == "invalid"
    assert chosen["selected"] is True
    assert data.phase_closed is False
    assert summary["phase_closed"] is False
    assert not (root / "decisions" / "P1.json").exists()


def test_unknown_diagnostic_metrics_are_counted_not_false(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """诊断 unknown 的逐指标不得伪造成 False，且计数保留在 summary。"""
    task = _make_v2_task(
        phase="P0", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P0",
        tasks=[task],
        rows=[_row(task, status="timeout", success=False, failure="timeout")],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task])
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task,
        status="timeout",
        success=False,
        safe_complete_success=True,
        diagnostic_status="unknown",
        forbidden_contact=None,
        contact_success=None,
        settle_ok=None,
        numerical_failure=None,
    )
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    overall = summary["overall"]["torque"]
    assert overall["success_unknown"] == 1
    assert overall["diagnostic_unknown"] == 1
    for field in (
        "forbidden_contact_unknown",
        "post_contact_safety_stop_unknown",
        "contact_success_unknown",
        "settle_unknown",
        "numerical_failure_unknown",
    ):
        assert overall[field] == 1, field
        assert summary[field] == 1, field
    assert overall["forbidden_contact"] == 0
    assert overall["contact_success"] == 0
    assert overall["success"] == 0
    row = next(item for item in data.rows if item["task_id"] == task.task_id)
    assert row["forbidden_contact"] is None
    assert row["contact_success"] is None
    assert row["scoring_safe_complete_success"] is True


def test_csv_conflict_uses_effective_success_not_scoring(
    tmp_path: Path, fake_evidence: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """CSV=1 但证据是 timeout（评分 1、有效 success 0）：必须报冲突，不得按评分放行。"""
    task = _make_v2_task(
        phase="P1", mode="torque", candidate_id="base", case_id="case-0"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P1",
        tasks=[task],
        rows=[_row(task, status="timeout", success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task])
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(
        task, status="timeout", success=False, safe_complete_success=True
    )
    with pytest.raises(ExtractError, match="CSV 与证据冲突"):
        load_campaign_data(catalog)


def _setup_p4_for_previous_decision(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    canonical_rows: dict[str, list[dict[str, Any]]],
) -> tuple[Path, Path]:
    """构造单任务 P4 + 已封存 P3 决策，供前序 source_rows 校验测试。"""
    task = _make_v2_task(
        phase="P4", mode="torque", candidate_id="base", case_id="p4-base"
    )
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P4",
        tasks=[task],
        rows=[_row(task, success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    _materialise_attempts(root, [task])
    fake_evidence[(task.task_id, "attempt-0001")] = _evidence_row(task, success=True)
    _write_previous_p3_decision(
        root, fake_evidence, canonical_rows=canonical_rows
    )
    return root, catalog


def test_p4_rejects_tampered_previous_source_rows(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    stubbed_canonical_rows: dict[str, list[dict[str, Any]]],
) -> None:
    """P3 决策封存的 source rows 被篡改（摘要不再匹配）时必须拒绝 P4。"""
    root, catalog = _setup_p4_for_previous_decision(
        tmp_path, fake_evidence, stubbed_canonical_rows
    )
    key = str(root / "tasks" / "P3.jsonl")
    assert stubbed_canonical_rows[key]
    stubbed_canonical_rows[key][0]["evidence_sha256"] = "f" * 64
    with pytest.raises(ExtractError, match="校验失败"):
        summarize_campaign(catalog)


def test_p4_rejects_missing_previous_source_rows(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    stubbed_canonical_rows: dict[str, list[dict[str, Any]]],
) -> None:
    """前序决策存在但 source rows 缺失（摘要不符）时必须拒绝 P4。"""
    root, catalog = _setup_p4_for_previous_decision(
        tmp_path, fake_evidence, stubbed_canonical_rows
    )
    stubbed_canonical_rows[str(root / "tasks" / "P3.jsonl")] = []
    with pytest.raises(ExtractError, match="校验失败"):
        summarize_campaign(catalog)


def test_p4_rejects_missing_previous_tasks_file(
    tmp_path: Path,
    fake_evidence: dict[tuple[str, str], dict[str, Any]],
    stubbed_canonical_rows: dict[str, list[dict[str, Any]]],
) -> None:
    """前序 tasks 清单缺失时必须在读取前拒绝。"""
    root, catalog = _setup_p4_for_previous_decision(
        tmp_path, fake_evidence, stubbed_canonical_rows
    )
    (root / "tasks" / "P3.jsonl").unlink()
    with pytest.raises(ExtractError, match="缺少前序任务清单"):
        summarize_campaign(catalog)


def _synthetic_row(
    task: TaskSpec, *, attempt: str, **overrides: Any
) -> dict[str, Any]:
    """构造供分类/选择单测使用的最小规范行（不经过 verify seam）。"""
    row: dict[str, Any] = {
        "task_id": task.task_id,
        "attempt_id": attempt,
        "status": "ok",
        "validation_status": "validated",
        "error_kind": None,
        "diagnostic_status": "known",
        "resolution_sha256": "a" * 64,
        "verified": True,
        "success": True,
    }
    row.update(overrides)
    return row


def test_attempt_category_allows_unknown_diagnostics_for_terminal() -> None:
    """合法 timeout 即使诊断 unknown 也属 terminal（与 gates 口径一致）。"""
    task = _make_v2_task(
        phase="P0", mode="torque", candidate_id="base", case_id="case-0"
    )
    row = _synthetic_row(
        task,
        attempt="attempt-0001",
        status="timeout",
        diagnostic_status="unknown",
        success=False,
    )
    assert extractor._attempt_category(row) == "terminal"
    assert extractor._row_is_verified(row) is True


def test_attempt_selection_prioritises_input_integrity_error() -> None:
    """input_integrity_error 的 attempt 属 invalid，必须优先于先前 terminal。"""
    task = _make_v2_task(
        phase="P1", mode="torque", candidate_id="base", case_id="case-0"
    )
    terminal = _synthetic_row(task, attempt="attempt-0001")
    broken = _synthetic_row(
        task,
        attempt="attempt-0002",
        status="invalid",
        validation_status="invalid",
        error_kind="input_integrity_error",
        diagnostic_status="unknown",
        verified=False,
        success=False,
    )
    chosen = extractor._select_attempts([task], [terminal, broken])
    selected = chosen[task.task_id]
    assert selected["attempt_id"] == "attempt-0002"
    assert selected["status"] == "invalid"
    assert selected["selected"] is True
