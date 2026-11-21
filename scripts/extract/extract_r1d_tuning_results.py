"""T3 提取与统计：读 RunCatalog v1 / journal / completion，生成结果表与阶段决策。

本模块只处理已落盘的 campaign 产物，不导入 MuJoCo，也不启动任何仿真。核心口径：

- 计划任务数（planned）是主分母；error/timeout/missing 不删行；
- 只把 ``safe_complete_success`` 当作完整成功，``status=ok`` 不算；
- P1/P2/P3/P4 的选择与统计规则对应施工方案 §5/§6；
- 全 miss 时保留 0 成功率与二项区间，但推断标记 ``unavailable_reason=all_miss``；
- P4 输出 Wilson 区间、配对 bootstrap、精确 McNemar 与 Holm 校正。

CLI::

    python scripts/extract/extract_r1d_tuning_results.py \\
        --catalog experiment_data/r1d_v12_tuning/<campaign>/catalog.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.exp.r1d_tuning_schema import (
    PHASES,
    TaskSpec,
    atomic_write_json,
    canonical_json,
    read_tasks,
)
from scripts.exp.run_catalog import (
    RunCatalog,
    load_catalog,
    resolve_run_path,
)

RESULTS_SCHEMA = "r1d_tuning_results_v1"
SUMMARY_SCHEMA = "r1d_tuning_summary_v1"
DECISION_SCHEMA = "r1d_tuning_phase_decision_v1"
TERMINAL_STATUSES = frozenset({"ok", "failed", "timeout", "error"})
MISSING_STATUS = "missing"
RESULT_FIELDS = (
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
    "selected",
    "attempt_dir",
    "completion_path",
)

_BOOL_FIELDS = frozenset(
    {
        "safe_complete_success",
        "forbidden_contact",
        "post_contact_safety_stop",
        "contact_success",
        "settle_ok",
        "numerical_failure",
        "selected",
    }
)
_P1_ADVANCE = 4
_P3_NON_INFERIORITY = 0.10
_BOOTSTRAP_SAMPLES = 10_000
_BOOTSTRAP_SEED = 20261120


class ExtractError(RuntimeError):
    """提取链路的可预期错误；CLI 返回 2，不静默伪造结果。"""


@dataclass(frozen=True)
class CampaignData:
    """一个阶段的输入数据。"""

    catalog: RunCatalog
    phase: str
    tasks: tuple[TaskSpec, ...]
    rows: tuple[dict[str, Any], ...]
    selected: Mapping[str, dict[str, Any]]
    candidate_meta: Mapping[str, Mapping[str, Any]]


# ---------------------------------------------------------------------------
# 基础统计
# ---------------------------------------------------------------------------


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson 得分区间（比例 0–1）；n=0 返回 None。"""
    if n <= 0:
        return None
    p = hits / n
    denominator = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (
        max(0.0, (centre - half) / denominator),
        min(1.0, (centre + half) / denominator),
    )


def mcnemar_exact(b: int, c: int) -> float:
    """配对 McNemar 精确检验（双侧，二项分布）。"""
    if b < 0 or c < 0:
        raise ValueError("McNemar 的 b/c 不能为负")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_diff(
    candidate: Sequence[bool],
    baseline: Sequence[bool],
    *,
    samples: int = _BOOTSTRAP_SAMPLES,
    seed: int = _BOOTSTRAP_SEED,
) -> tuple[float, float, float] | None:
    """配对 bootstrap 的平均差值及 95% 百分位区间。"""
    if len(candidate) != len(baseline):
        raise ValueError("配对 bootstrap 的样本长度必须一致")
    if not candidate:
        return None
    differences = [
        float(bool(c)) - float(bool(b)) for c, b in zip(candidate, baseline)
    ]
    observed = fmean(differences)
    rng = random.Random(seed)
    n = len(differences)
    means = [
        fmean(rng.choices(differences, k=n)) for _ in range(max(1, samples))
    ]
    means.sort()
    lower = means[int(0.025 * (len(means) - 1))]
    upper = means[int(0.975 * (len(means) - 1))]
    return observed, lower, upper


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni 校正；保持输入顺序，结果截断到 [0, 1]。"""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda index: pvalues[index])
    adjusted = [0.0] * m
    previous = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * float(pvalues[index]))
        value = max(value, previous)
        adjusted[index] = value
        previous = value
    return adjusted


def _rate(numerator: int, denominator: int) -> float | None:
    """安全除法；分母 0 返回 None。"""
    if denominator <= 0:
        return None
    return numerator / denominator


# ---------------------------------------------------------------------------
# 数据加载与归一化
# ---------------------------------------------------------------------------


def _as_bool(value: Any) -> bool:
    """把常见落盘布尔写法解析为 bool；缺失/空串为 False。"""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "ok", "active"}


def _as_optional_int(value: Any) -> int | None:
    """解析可空整数。"""
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _phase_from_catalog(catalog: RunCatalog, phase: str | None) -> str:
    """从 catalog 的 source_sets 推断阶段；显式 phase 必须匹配。"""
    declared = sorted({str(value) for value in catalog.source_sets.values()})
    if phase is None:
        if len(declared) == 1:
            return declared[0]
        raise ExtractError(
            f"catalog 未唯一声明阶段（{declared}），请用 --phase 指定"
        )
    if phase not in PHASES:
        raise ExtractError(f"未知阶段：{phase!r}")
    if declared and phase not in declared:
        raise ExtractError(
            f"catalog 声明的阶段 {declared} 与 --phase {phase!r} 不一致"
        )
    return phase


def _tasks_path(catalog: RunCatalog, phase: str) -> Path:
    """返回阶段任务清单路径。"""
    return catalog.run_root / "tasks" / f"{phase}.jsonl"


def _read_rows(catalog: RunCatalog) -> list[dict[str, Any]]:
    """读 results.csv；缺失时退回 journal.jsonl。"""
    if catalog.runs_csv.is_file():
        with catalog.runs_csv.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    journal = catalog.run_root / "journal.jsonl"
    if not journal.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        journal.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ExtractError(
                f"journal 第 {line_number} 行不是合法 JSON：{exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise ExtractError(f"journal 第 {line_number} 行不是对象")
        rows.append(dict(payload))
    return rows


def _load_completion(
    catalog: RunCatalog, row: Mapping[str, Any]
) -> dict[str, Any] | None:
    """读取并解析行内 ``completion_path``；不存在/损坏返回 None。"""
    raw = str(row.get("completion_path") or "").strip()
    if not raw:
        return None
    path = resolve_run_path(catalog, raw)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return dict(payload) if isinstance(payload, Mapping) else None


def _normalise_row(
    catalog: RunCatalog, row: Mapping[str, Any]
) -> dict[str, Any]:
    """把 CSV/journal 行与 completion 指标合并成统一结果行。"""
    completion = _load_completion(catalog, row)
    metrics: Mapping[str, Any] = {}
    if completion is not None:
        raw_metrics = completion.get("metrics")
        if isinstance(raw_metrics, Mapping):
            metrics = raw_metrics
    status = str(row.get("status") or "").strip().lower()
    if not status and completion is not None:
        status = str(completion.get("status") or "").strip().lower()
    # T1 的 completion.metrics 把细分结果放在 safety/settle/contact 子字典中；
    # CSV/journal 行只有扁平字段。这里统一取值，兼容两种产物。
    safety = metrics.get("safety")
    safety = safety if isinstance(safety, Mapping) else {}
    settle = metrics.get("settle")
    settle = settle if isinstance(settle, Mapping) else {}
    contact = metrics.get("contact")
    contact = contact if isinstance(contact, Mapping) else {}

    def _flat_or_nested(
        name: str, nested: Mapping[str, Any], nested_name: str | None = None
    ) -> Any:
        value = row.get(name)
        if str(value if value is not None else "").strip() != "":
            return value
        value = metrics.get(name)
        if value is not None:
            return value
        return nested.get(nested_name or name)

    contact_success = _as_bool(_flat_or_nested("contact_success", contact))
    post_contact_stop = _as_bool(
        _flat_or_nested("post_contact_safety_stop", safety, "stop_after_contact")
    )
    return {
        "task_id": str(row.get("task_id") or ""),
        "attempt_id": str(row.get("attempt_id") or ""),
        "phase": str(row.get("phase") or ""),
        "mode": str(row.get("mode") or ""),
        "candidate_id": str(row.get("candidate_id") or ""),
        "case_id": str(row.get("case_id") or ""),
        "physics_condition_id": str(row.get("physics_condition_id") or ""),
        "status": status,
        "failure_reason": str(row.get("failure_reason") or ""),
        "safe_complete_success": _as_bool(
            row.get("safe_complete_success")
            if str(row.get("safe_complete_success", "")).strip() != ""
            else metrics.get("safe_complete_success")
        ),
        "forbidden_contact": _as_bool(_flat_or_nested("forbidden_contact", safety)),
        # 无合格接触的回合不能计入触后安全停；旧 completion 可能把
        # “安全停后 recovery 被拒绝”误写成 stop_after_contact。
        "post_contact_safety_stop": bool(post_contact_stop and contact_success),
        "contact_success": contact_success,
        "post_contact_steps": _as_optional_int(
            _flat_or_nested("post_contact_steps", {})
        ),
        "settle_ok": _as_bool(_flat_or_nested("settle_ok", settle, "ok")),
        "numerical_failure": _as_bool(
            _flat_or_nested("numerical_failure", safety)
        ),
        "error": str(row.get("error") or ""),
        "attempt_dir": str(row.get("attempt_dir") or ""),
        "completion_path": str(row.get("completion_path") or ""),
        "selected": False,
        "completion": completion,
    }


def _missing_row(task: TaskSpec, status: str = MISSING_STATUS) -> dict[str, Any]:
    """计划任务没有可用 attempt 时的占位行。"""
    return {
        "task_id": task.task_id,
        "attempt_id": "",
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "status": status,
        "failure_reason": "",
        "safe_complete_success": False,
        "forbidden_contact": False,
        "post_contact_safety_stop": False,
        "contact_success": False,
        "post_contact_steps": None,
        "settle_ok": False,
        "numerical_failure": False,
        "error": "计划任务没有可用 attempt",
        "attempt_dir": "",
        "completion_path": "",
        "selected": True,
        "completion": None,
    }


def _select_attempts(
    tasks: Sequence[TaskSpec], rows: Sequence[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """每个任务选最早的终态 attempt；没有终态则标 interrupted/missing。"""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row)
    selected: dict[str, dict[str, Any]] = {}
    for task in tasks:
        candidates = sorted(
            by_task.get(task.task_id, []),
            key=lambda item: item.get("attempt_id", ""),
        )
        terminal = [
            row for row in candidates if row["status"] in TERMINAL_STATUSES
        ]
        if terminal:
            chosen = terminal[0]
            chosen["selected"] = True
            selected[task.task_id] = chosen
            continue
        interrupted = [
            row for row in candidates if row["status"] == "interrupted"
        ]
        if interrupted:
            chosen = interrupted[-1]
            chosen["selected"] = True
            selected[task.task_id] = chosen
            continue
        missing = _missing_row(task)
        selected[task.task_id] = missing
    return selected


def _load_candidate_meta(
    root: Path,
) -> dict[str, dict[str, Any]]:
    """读 candidates/*.json，建立 candidate_id → 元数据映射。"""
    candidates_dir = root / "candidates"
    meta: dict[str, dict[str, Any]] = {}
    if not candidates_dir.is_dir():
        return meta
    for path in sorted(candidates_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping):
            continue
        candidate_id = str(payload.get("candidate_id") or "")
        if candidate_id:
            meta[candidate_id] = dict(payload)
    return meta


def load_campaign_data(
    catalog_path: Path, phase: str | None = None
) -> CampaignData:
    """加载一个阶段的 catalog、任务、结果与候选元数据。"""
    catalog = load_catalog(Path(catalog_path))
    resolved_phase = _phase_from_catalog(catalog, phase)
    tasks_path = _tasks_path(catalog, resolved_phase)
    if not tasks_path.is_file():
        raise ExtractError(f"阶段任务清单不存在：{tasks_path}")
    tasks = tuple(read_tasks(tasks_path))
    raw_rows = _read_rows(catalog)
    normalised = [
        _normalise_row(catalog, row)
        for row in raw_rows
        if str(row.get("task_id") or "").strip()
    ]
    selected = _select_attempts(tasks, normalised)
    return CampaignData(
        catalog=catalog,
        phase=resolved_phase,
        tasks=tasks,
        rows=tuple(normalised),
        selected=selected,
        candidate_meta=_load_candidate_meta(catalog.run_root),
    )


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def _summarise_group(
    tasks: Sequence[TaskSpec],
    selected: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """对一个任务集合按“计划任务”分母汇总。"""
    planned = len(tasks)
    rows = [selected[task.task_id] for task in tasks]
    observed = sum(1 for row in rows if row["status"] != MISSING_STATUS)
    safe = sum(1 for row in rows if row["safe_complete_success"])
    forbidden = sum(1 for row in rows if row["forbidden_contact"])
    post_stop = sum(1 for row in rows if row["post_contact_safety_stop"])
    contact = sum(1 for row in rows if row["contact_success"])
    errors = sum(1 for row in rows if row["status"] == "error")
    timeouts = sum(1 for row in rows if row["status"] == "timeout")
    interrupted = sum(1 for row in rows if row["status"] == "interrupted")
    missing = sum(1 for row in rows if row["status"] == MISSING_STATUS)
    diverged = sum(1 for row in rows if row["numerical_failure"])
    rate = _rate(safe, planned)
    interval = wilson_interval(safe, planned)
    if planned == 0:
        unavailable = "no_planned_tasks"
    elif missing > 0 or interrupted > 0:
        unavailable = "incomplete_plan"
    elif safe == 0:
        unavailable = "all_miss"
    else:
        unavailable = None
    return {
        "planned": planned,
        "observed": observed,
        "safe_complete_success": safe,
        "success_rate": rate,
        "success_rate_ci95": list(interval) if interval else None,
        "forbidden_contact": forbidden,
        "forbidden_rate": _rate(forbidden, planned),
        "post_contact_safety_stop": post_stop,
        "post_contact_stop_rate": _rate(post_stop, planned),
        "contact_success": contact,
        "error": errors,
        "timeout": timeouts,
        "interrupted": interrupted,
        "missing": missing,
        "numerical_failure": diverged,
        "inference_available": unavailable is None,
        "unavailable_reason": unavailable,
    }


def _group_tasks(
    tasks: Sequence[TaskSpec],
    key: Any,
) -> dict[Any, list[TaskSpec]]:
    """按 key 函数分组任务。"""
    grouped: dict[Any, list[TaskSpec]] = defaultdict(list)
    for task in tasks:
        grouped[key(task)].append(task)
    return dict(grouped)


def _candidate_entries(data: CampaignData) -> dict[str, list[dict[str, Any]]]:
    """按模式返回候选汇总（含基线标记）。"""
    output: dict[str, list[dict[str, Any]]] = {}
    for mode in ("torque", "position"):
        mode_tasks = [task for task in data.tasks if task.mode == mode]
        grouped = _group_tasks(mode_tasks, lambda task: task.candidate_id)
        entries: list[dict[str, Any]] = []
        for candidate_id, tasks in grouped.items():
            summary = _summarise_group(tasks, data.selected)
            meta = data.candidate_meta.get(candidate_id, {})
            summary.update(
                {
                    "candidate_id": candidate_id,
                    "mode": mode,
                    "is_baseline": bool(meta.get("is_baseline", False)),
                    "ordinal": meta.get("ordinal"),
                    "follow_enabled": meta.get("follow_enabled"),
                }
            )
            entries.append(summary)
        entries.sort(key=lambda item: (not item["is_baseline"], item["candidate_id"]))
        output[mode] = entries
    return output


def _condition_entries(data: CampaignData) -> dict[tuple[str, str], dict[str, Any]]:
    """按 (mode, physics_condition) 汇总（跨候选，仅用于概览）。"""
    output: dict[tuple[str, str], dict[str, Any]] = {}
    for mode in ("torque", "position"):
        mode_tasks = [task for task in data.tasks if task.mode == mode]
        grouped = _group_tasks(
            mode_tasks, lambda task: task.physics_condition_id
        )
        for condition_id, tasks in grouped.items():
            output[(mode, condition_id)] = _summarise_group(
                tasks, data.selected
            )
    return output


def _condition_candidate_entries(
    data: CampaignData,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """按 (mode, candidate_id, physics_condition) 汇总，供 P3 逐条件比较。"""
    output: dict[tuple[str, str, str], dict[str, Any]] = {}
    for mode in ("torque", "position"):
        for candidate_id in sorted(
            {task.candidate_id for task in data.tasks if task.mode == mode}
        ):
            tasks = [
                task
                for task in data.tasks
                if task.mode == mode and task.candidate_id == candidate_id
            ]
            grouped = _group_tasks(
                tasks, lambda task: task.physics_condition_id
            )
            for condition_id, condition_tasks in grouped.items():
                output[(mode, candidate_id, condition_id)] = _summarise_group(
                    condition_tasks, data.selected
                )
    return output


def _rank_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    """P1 排序：成功率降序 → 禁止接触率升序 → 触后停率升序 → id。"""
    rate = entry.get("success_rate")
    return (
        -(float(rate) if rate is not None else -1.0),
        float(entry.get("forbidden_rate") or 0.0),
        float(entry.get("post_contact_stop_rate") or 0.0),
        str(entry.get("candidate_id") or ""),
    )


def select_p1(candidates: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, list[str]]:
    """P1 每模式选前 4 个非基线候选；硬否决禁止接触/数值发散。"""
    selected: dict[str, list[str]] = {}
    for mode, entries in candidates.items():
        pool = [
            entry
            for entry in entries
            if not entry.get("is_baseline")
            and not entry.get("forbidden_contact")
            and not entry.get("numerical_failure")
        ]
        ordered = sorted(pool, key=_rank_key)
        selected[mode] = [
            str(entry["candidate_id"]) for entry in ordered[:_P1_ADVANCE]
        ]
    return selected


def select_p2(
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, str | None]:
    """P2 点估计严格高于基线才晋级；否则该模式停止。"""
    selected: dict[str, str | None] = {}
    for mode, entries in candidates.items():
        baseline = next(
            (entry for entry in entries if entry.get("is_baseline")), None
        )
        if baseline is None or baseline.get("success_rate") is None:
            selected[mode] = None
            continue
        pool = [
            entry
            for entry in entries
            if not entry.get("is_baseline")
            and not entry.get("forbidden_contact")
            and not entry.get("numerical_failure")
            and entry.get("success_rate") is not None
        ]
        if not pool:
            selected[mode] = None
            continue
        best = min(pool, key=_rank_key)
        selected[mode] = (
            str(best["candidate_id"])
            if float(best["success_rate"]) > float(baseline["success_rate"])
            else None
        )
    return selected


def select_p3(
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    condition_candidates: Mapping[tuple[str, str, str], Mapping[str, Any]],
    promoted: Mapping[str, str | None],
    condition_ids: Sequence[str],
) -> dict[str, str | None]:
    """P3 每条件不得低于同条件基线超过 0.10，且无禁止接触/发散。"""
    selected: dict[str, str | None] = {}
    for mode, candidate_id in promoted.items():
        if candidate_id is None:
            selected[mode] = None
            continue
        baseline = next(
            (
                entry["candidate_id"]
                for entry in candidates.get(mode, [])
                if entry.get("is_baseline")
            ),
            None,
        )
        if baseline is None:
            selected[mode] = None
            continue
        passed = True
        for condition_id in condition_ids:
            candidate = condition_candidates.get(
                (mode, candidate_id, condition_id)
            )
            baseline_entry = condition_candidates.get(
                (mode, baseline, condition_id)
            )
            if candidate is None or baseline_entry is None:
                passed = False
                break
            if candidate.get("success_rate") is None or baseline_entry.get(
                "success_rate"
            ) is None:
                passed = False
                break
            if candidate.get("forbidden_contact") or candidate.get(
                "numerical_failure"
            ):
                passed = False
                break
            if float(candidate["success_rate"]) < (
                float(baseline_entry["success_rate"]) - _P3_NON_INFERIORITY
            ):
                passed = False
                break
        selected[mode] = candidate_id if passed else None
    return selected


def _paired_compare(
    data: CampaignData, mode: str, candidate_id: str
) -> dict[str, Any] | None:
    """P4 候选 vs 基线的同 case 成对比较。"""
    baseline = next(
        (
            candidate_id_value
            for candidate_id_value, meta in data.candidate_meta.items()
            if meta.get("mode") == mode and meta.get("is_baseline")
        ),
        None,
    )
    if baseline is None:
        baseline = next(
            (
                task.candidate_id
                for task in data.tasks
                if task.mode == mode and task.candidate_id != candidate_id
            ),
            None,
        )
    if baseline is None:
        return None
    candidate_rows = {
        task.case_id: data.selected[task.task_id]
        for task in data.tasks
        if task.mode == mode and task.candidate_id == candidate_id
    }
    baseline_rows = {
        task.case_id: data.selected[task.task_id]
        for task in data.tasks
        if task.mode == mode and task.candidate_id == baseline
    }
    common = sorted(set(candidate_rows) & set(baseline_rows))
    candidate_success = [
        bool(candidate_rows[case_id]["safe_complete_success"])
        for case_id in common
    ]
    baseline_success = [
        bool(baseline_rows[case_id]["safe_complete_success"])
        for case_id in common
    ]
    if not common:
        return None
    b = sum(1 for cand, base in zip(candidate_success, baseline_success) if cand and not base)
    c = sum(1 for cand, base in zip(candidate_success, baseline_success) if base and not cand)
    bootstrap = paired_bootstrap_diff(candidate_success, baseline_success)
    return {
        "mode": mode,
        "candidate_id": candidate_id,
        "baseline_candidate_id": baseline,
        "paired_cases": len(common),
        "candidate_success": sum(candidate_success),
        "baseline_success": sum(baseline_success),
        "candidate_rate": _rate(sum(candidate_success), len(common)),
        "baseline_rate": _rate(sum(baseline_success), len(common)),
        "discordant_candidate_only": b,
        "discordant_baseline_only": c,
        "mcnemar_exact_p": mcnemar_exact(b, c),
        "bootstrap_diff": None
        if bootstrap is None
        else {
            "mean": bootstrap[0],
            "ci95_low": bootstrap[1],
            "ci95_high": bootstrap[2],
            "samples": _BOOTSTRAP_SAMPLES,
            "seed": _BOOTSTRAP_SEED,
        },
    }


def _holm_for_comparisons(
    comparisons: Sequence[Mapping[str, Any]],
) -> list[float]:
    """对 P4 两模式比较做 Holm 校正。"""
    return holm_adjust(
        [float(comparison.get("mcnemar_exact_p", 1.0)) for comparison in comparisons]
    )


def _load_decision(
    root: Path, name: str
) -> dict[str, str] | None:
    """读取阶段决策文件中的 selected 映射；不存在返回 None。"""
    path = root / "decisions" / name
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"决策文件不是对象：{path}")
    selected = payload.get("selected", payload)
    if not isinstance(selected, dict):
        raise TypeError(f"决策文件缺少 selected 映射：{path}")
    return {
        str(mode): str(candidate_id)
        for mode, candidate_id in selected.items()
        if candidate_id is not None
    }


def summarize_campaign(
    catalog_path: Path, phase: str | None = None
) -> dict[str, Any]:
    """读取一个 campaign 阶段并输出汇总/阶段决策。"""
    data = load_campaign_data(catalog_path, phase)
    candidates = _candidate_entries(data)
    conditions = _condition_entries(data)
    overall = {
        mode: _summarise_group(
            [task for task in data.tasks if task.mode == mode], data.selected
        )
        for mode in ("torque", "position")
    }
    planned = len(data.tasks)
    observed = sum(1 for row in data.rows if row["status"] != MISSING_STATUS)
    selected_rows = list(data.selected.values())
    stage: dict[str, Any] = {}
    if data.phase == "P1":
        stage["P1"] = {"selected": select_p1(candidates)}
    elif data.phase == "P2":
        stage["P2"] = {"selected": select_p2(candidates)}
    elif data.phase == "P3":
        condition_candidates = _condition_candidate_entries(data)
        condition_ids = sorted(
            {task.physics_condition_id for task in data.tasks}
        )
        recorded = _load_decision(data.catalog.run_root, "P2.json")
        promoted = recorded if recorded is not None else select_p2(candidates)
        stage["P3"] = {
            "promoted": promoted,
            "promotion_source": "decisions/P2.json"
            if recorded is not None
            else "recomputed_from_p3_data",
            "selected": select_p3(
                candidates,
                condition_candidates,
                promoted,
                condition_ids,
            ),
        }
    elif data.phase == "P4":
        lock = _load_decision(data.catalog.run_root, "P4_lock.json")
        if lock is None:
            stage["P4"] = {
                "comparisons": [],
                "holm_adjusted_p": [],
                "unavailable_reason": "missing_p4_lock",
            }
        else:
            comparisons: list[dict[str, Any]] = []
            for mode in ("torque", "position"):
                candidate_id = lock.get(mode)
                if candidate_id is None:
                    continue
                comparison = _paired_compare(data, mode, candidate_id)
                if comparison is not None:
                    comparisons.append(comparison)
            adjusted = _holm_for_comparisons(comparisons)
            for comparison, adjusted_p in zip(comparisons, adjusted):
                comparison["holm_adjusted_p"] = adjusted_p
                comparison["unadjusted_p"] = comparison["mcnemar_exact_p"]
            stage["P4"] = {
                "locked": lock,
                "comparisons": comparisons,
                "holm_adjusted_p": adjusted,
            }
    else:
        stage["P0"] = {"note": "诊断阶段不选参"}
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_path": str(data.catalog.catalog_path),
        "campaign_id": data.catalog.run_root.name,
        "phase": data.phase,
        "planned_tasks": planned,
        "observed_attempts": observed,
        "selected_tasks": len(selected_rows),
        "unfinished_planned_tasks": sum(
            1 for row in selected_rows if row["status"] == MISSING_STATUS
        ),
        "overall": overall,
        "by_candidate": candidates,
        "by_condition": {
            f"{mode}/{condition}": entry
            for (mode, condition), entry in sorted(conditions.items())
        },
        "stage": stage,
        "results_csv": str(data.catalog.runs_csv),
    }
    return summary


# ---------------------------------------------------------------------------
# 落盘与 CLI
# ---------------------------------------------------------------------------


def _result_rows(data: CampaignData) -> list[dict[str, Any]]:
    """生成一行一个 task/attempt 的结果表；附加 selected 标记。"""
    rows: list[dict[str, Any]] = []
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in data.rows:
        by_task[row["task_id"]].append(row)
    for task in data.tasks:
        attempts = sorted(
            by_task.get(task.task_id, []),
            key=lambda item: item.get("attempt_id", ""),
        )
        selected = data.selected[task.task_id]
        if not attempts:
            rows.append(selected)
            continue
        for row in attempts:
            copy = dict(row)
            copy["selected"] = row is selected or (
                row.get("attempt_id") == selected.get("attempt_id")
                and row.get("task_id") == selected.get("task_id")
            )
            rows.append(copy)
    return rows


def write_results_csv(path: Path, data: CampaignData) -> None:
    """写出提取后的 results.csv（含 missing 行，不删失败）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RESULT_FIELDS))
        writer.writeheader()
        for row in _result_rows(data):
            writer.writerow(
                {
                    field: (
                        "1"
                        if field in _BOOL_FIELDS and bool(row.get(field))
                        else "0"
                        if field in _BOOL_FIELDS
                        else row.get(field, "")
                    )
                    for field in RESULT_FIELDS
                }
            )


def _output_dir(data: CampaignData, output: Path | None) -> Path:
    """默认写到 campaign root/stats。"""
    return Path(output) if output is not None else data.catalog.run_root / "stats"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI：提取并汇总一个阶段。"""
    parser = argparse.ArgumentParser(
        description="R1D V12 T7 调参结果提取与统计（T3）"
    )
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--phase", choices=list(PHASES), default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="只打印 summary JSON")
    args = parser.parse_args(argv)
    try:
        summary = summarize_campaign(args.catalog, args.phase)
        data = load_campaign_data(args.catalog, summary["phase"])
        output = _output_dir(data, args.output)
        output.mkdir(parents=True, exist_ok=True)
        write_results_csv(output / "results.csv", data)
        atomic_write_json(output / "summary.json", summary)
        decision = {
            "schema": DECISION_SCHEMA,
            "campaign_id": summary["campaign_id"],
            "phase": summary["phase"],
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "stage": summary["stage"],
        }
        atomic_write_json(
            output / "decisions" / f"{summary['phase']}.json", decision
        )
        if args.json:
            print(canonical_json(summary))
        else:
            print(f"已写出：{output / 'results.csv'}")
            print(f"已写出：{output / 'summary.json'}")
        return 0
    except (ExtractError, OSError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
