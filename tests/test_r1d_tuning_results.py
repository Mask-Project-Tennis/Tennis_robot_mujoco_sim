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

from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    TaskSpec,
    compute_task_id,
    write_tasks,
)
from scripts.extract.extract_r1d_tuning_results import (
    ExtractError,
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


def test_loading_uses_planned_denominator_and_keeps_failures(tmp_path: Path) -> None:
    tasks = [
        _make_task(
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
    data = load_campaign_data(catalog)
    summary = summarize_campaign(catalog)
    overall = summary["overall"]["torque"]
    assert data.phase == "P0"
    assert overall["planned"] == 4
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


def test_p1_end_to_end_selects_best_candidate(tmp_path: Path) -> None:
    tasks: list[TaskSpec] = []
    rows: list[dict[str, Any]] = []
    for candidate_id, successes in (("base", 2), ("cand", 4)):
        for case_index in range(4):
            task = _make_task(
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
    catalog = _write_campaign(
        tmp_path / "campaign",
        phase="P1",
        tasks=tasks,
        rows=rows,
        candidate_modes={"base": "torque", "cand": "torque"},
        baselines={"base"},
    )
    summary = summarize_campaign(catalog)
    assert summary["stage"]["P1"]["selected"]["torque"] == ["cand"]
    assert summary["by_candidate"]["torque"][0]["is_baseline"] is True


def test_p4_lock_and_paired_comparison(tmp_path: Path) -> None:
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
            task = _make_task(
                phase="P4",
                mode="torque",
                candidate_id=candidate_id,
                case_id=f"case-{case_index}",
            )
            tasks.append(task)
            rows.append(_row(task, success=outcome, contact=outcome))
    root = tmp_path / "campaign"
    catalog = _write_campaign(
        root,
        phase="P4",
        tasks=tasks,
        rows=rows,
        candidate_modes={"base": "torque", "cand": "torque"},
        baselines={"base"},
    )
    decisions = root / "decisions"
    decisions.mkdir(parents=True, exist_ok=True)
    (decisions / "P4_lock.json").write_text(
        json.dumps({"selected": {"torque": "cand"}}), encoding="utf-8"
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


def test_p4_requires_lock(tmp_path: Path) -> None:
    tasks = [
        _make_task(
            phase="P4", mode="torque", candidate_id="base", case_id="case-0"
        )
    ]
    catalog = _write_campaign(
        tmp_path / "campaign",
        phase="P4",
        tasks=tasks,
        rows=[_row(tasks[0], success=True, contact=True)],
        candidate_modes={"base": "torque"},
        baselines={"base"},
    )
    summary = summarize_campaign(catalog)
    assert summary["stage"]["P4"]["unavailable_reason"] == "missing_p4_lock"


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
    tmp_path: Path,
) -> None:
    tasks = [
        _make_task(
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
