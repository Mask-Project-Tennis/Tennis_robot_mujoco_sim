"""阶段闭包检查（``phase_completion_status``）：按计划任务核对规范行。

返回字典的键顺序即写决策 payload 的输入；``*_ids`` 均为 sorted；
成功 reason 尾部固定追加“全部计划任务均为合法终态，阶段闭合”。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    MODES,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    TaskSpec,
)
from scripts.exp.tuning_gates.constants import (
    _INVALID_ERROR_KINDS,
    _TERMINAL_STATUSES,
)
from scripts.exp.tuning_gates.digests import _is_sha256
from scripts.exp.tuning_gates.errors import GateError

# ---------------------------------------------------------------------------
# 1) 阶段闭包检查
# ---------------------------------------------------------------------------

def _row_index(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """按 task_id 聚合行；非映射行直接视为损坏。"""
    index: dict[str, list[dict[str, Any]]] = {}
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise GateError(
                f"第 {position} 条结果行不是映射：{type(row).__name__}"
            )
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise GateError(f"第 {position} 条结果行缺少合法 task_id")
        index.setdefault(task_id, []).append(dict(row))
    return index

def _classify_row(
    task: TaskSpec,
    row: Mapping[str, Any],
) -> tuple[str, str | None]:
    """把一条任务结果行分类为终态/未闭合类别。

    规则（R1-A 合同 §2.5）：

    - ``status=="invalid"`` / ``validation_status=="invalid"`` /
      ``error_kind`` 属于完整性错误 → 最高优先级 ``invalid``；
    - legacy、仅 CSV、missing、interrupted、未验证语义保持原优先级；
    - 合法终态 = ``validation_status=="validated"``、``status`` 属于终态、
      ``resolution_sha256`` 可核验。**不再要求** ``diagnostic_status`` 为
      ``known``（timeout/execution_error 没有轨迹时诊断本来就未知）；
    - 但如果行声称主成功（``success`` 或 ``safe_complete_success``）而诊断
      未知，则视为证据自相矛盾，归入 ``unknown`` 阻断。

    Returns:
        ``(category, reason)``；category 取
        ``"terminal"``/``"missing"``/``"invalid"``/``"unknown"``/
        ``"interrupted"``/``"legacy"``/``"unverified"``。
    """
    status = str(row.get("status") or "").strip().lower()
    validation = str(row.get("validation_status") or "").strip().lower()
    diagnostic = str(row.get("diagnostic_status") or "").strip().lower()
    error_kind = str(row.get("error_kind") or "").strip().lower()
    # invalid 优先级最高：证据链损坏的行不能被“重试终态”洗白。
    if (
        status == "invalid"
        or validation == "invalid"
        or error_kind in _INVALID_ERROR_KINDS
    ):
        return "invalid", str(row.get("error") or "结果行明确标记 invalid")
    # 历史数据与未验证行永远不能闭合阶段。v2/v3 均为可执行 schema；旧 v2
    # 行为逐字保留，v3 结果行不再被误判为 legacy。
    supported_schemas = (TASK_SCHEMA_VERSION_V2, TASK_SCHEMA_VERSION_V3)
    row_schema = str(row.get("schema_version") or "")
    legacy = bool(row.get("legacy")) or (
        row_schema not in ("",) + supported_schemas
        and task.schema_version not in supported_schemas
    )
    if legacy or task.schema_version not in supported_schemas:
        return "legacy", "任务或结果来自 v1/legacy 数据，证据不足"
    if bool(row.get("csv_unverified")):
        return "unverified", "该行只存在于 results.csv，没有对应证据"
    if status == "missing" or not status:
        return "missing", "计划任务没有可用 attempt 记录"
    if status == "interrupted":
        return "interrupted", "attempt 被中断，不是终态"
    if row.get("verified") is False:
        return "unverified", "该行未通过证据链校验（verified=False）"
    if row.get("insufficient_evidence"):
        return "unverified", "证据不足（insufficient_evidence=True）"
    if validation != "validated":
        return "unknown", "validation_status 不是 validated"
    if status not in _TERMINAL_STATUSES:
        return "unknown", f"status={status!r} 不是合法终态"
    resolution_sha = row.get("resolution_sha256")
    if not isinstance(resolution_sha, str) or not _is_sha256(resolution_sha):
        return "unknown", "attempt_resolution 缺失或摘要非法"
    claims_success = bool(row.get("success")) or bool(
        row.get("safe_complete_success")
    )
    if diagnostic != "known" and claims_success:
        return (
            "unknown",
            "诊断状态未知但结果行声称主成功，证据自相矛盾",
        )
    return "terminal", None

def _new_mode_stats() -> dict[str, Any]:
    """返回单个 mode 的闭合计数字典。"""
    return {
        "planned": 0,
        "terminal": 0,
        "missing": 0,
        "invalid": 0,
        "unknown": 0,
        "interrupted": 0,
        "legacy": 0,
        "unverified": 0,
        "closed": False,
    }

def _terminal_sort_key(row: Mapping[str, Any]) -> str:
    """终态行的 attempt_id 升序键（字符串形式，不允许缺失）。"""
    attempt_id = row.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise GateError("终态结果行缺少合法 attempt_id")
    return attempt_id

def phase_completion_status(
    tasks: Sequence[TaskSpec],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """检查一个阶段的计划任务是否全部有合法终态证据（闭包门禁）。

    规则（R1-A 合同 §2.5）：

    - 每个计划 ``task_id`` 允许存在**多条** attempt 规范行（重试/补充
      证据）；``rows`` 可以是该阶段全部 attempt 行；
    - 同一任务任一行 ``invalid``（或跨阶段/跨 campaign）→ 该任务
      ``invalid`` 阻断，**优先于** duplicate 与终态；
    - 同一任务同一 ``attempt_id`` 出现多行 → ``duplicate`` 阻断；
    - 否则取 ``attempt_id`` 升序第一个合法终态；多条不同 attempt 的终态
      允许同时存在，统计首次有效终态；
    - 无终态时按 ``interrupted > unknown > missing > legacy > unverified``
      取最高优先级类别计数；
    - **任一 mode 未闭合则整个阶段未闭合**；空任务或空 rows 一律
      ``phase_closed=False``。

    Args:
        tasks: 本阶段计划任务（``TaskSpec``）。
        rows: 本阶段全部规范结果行（可含同一任务多条 attempt）。

    Returns:
        含 ``campaign_id``/``phase``/``planned_tasks``/``terminal_tasks``/
        各类阻断 ``*_ids``/``status_counts``/``per_mode``/``phase_closed``/
        ``reasons``，以及 R1-A 新增的 ``task_categories``
        （``task_id → 类别``）与 ``terminal_attempt_ids``
        （``task_id → 首个终态 attempt_id``）。
    """
    reasons: list[str] = []
    planned_ids = {task.task_id for task in tasks}
    campaign_ids = {task.campaign_id for task in tasks}
    phases = {task.phase for task in tasks}
    modes = {task.mode for task in tasks}

    campaign_id: str | None
    if len(campaign_ids) == 1:
        campaign_id = str(next(iter(campaign_ids)))
    elif campaign_ids:
        campaign_id = None
        reasons.append(f"计划任务混有多个 campaign_id：{sorted(campaign_ids)}")
    else:
        campaign_id = None

    phase: str | None
    if len(phases) == 1:
        phase = str(next(iter(phases)))
    elif phases:
        phase = None
        reasons.append(f"计划任务混有多个 phase：{sorted(phases)}")
    else:
        phase = None

    if not tasks:
        reasons.append("计划任务为空，不能闭合")
    if any(not task.is_executable for task in tasks):
        reasons.append("存在 v1 或载荷摘要缺失的不可执行任务")
    duplicate_planned = len(tasks) - len(planned_ids)
    if duplicate_planned:
        reasons.append(f"计划任务出现重复 task_id（{duplicate_planned} 条）")

    index = _row_index(rows)
    unexpected_ids = sorted(set(index) - planned_ids)
    if unexpected_ids:
        reasons.append(f"存在不属于本阶段计划的额外结果行：{unexpected_ids}")

    missing_ids: list[str] = []
    invalid_ids: list[str] = []
    unknown_ids: list[str] = []
    interrupted_ids: list[str] = []
    duplicate_ids: list[str] = []
    legacy_ids: list[str] = []
    unverified_ids: list[str] = []
    terminal_ids: list[str] = []
    status_counts: dict[str, int] = {}
    task_categories: dict[str, str] = {}
    terminal_attempt_ids: dict[str, str] = {}
    per_mode: dict[str, dict[str, Any]] = {
        mode: _new_mode_stats() for mode in MODES if mode in modes
    }

    for task in tasks:
        stats = per_mode.setdefault(task.mode, _new_mode_stats())
        stats["planned"] += 1
        task_rows = index.get(task.task_id, [])
        if not task_rows:
            missing_ids.append(task.task_id)
            task_categories[task.task_id] = "missing"
            stats["missing"] += 1
            status_counts["missing"] = status_counts.get("missing", 0) + 1
            reasons.append(f"任务缺少结果行：{task.task_id}")
            continue
        # 跨阶段/跨 campaign 行属于证据损坏，优先于其它分类。
        cross_phase = False
        for row in task_rows:
            row_phase = str(row.get("phase") or task.phase)
            row_campaign = row.get("campaign_id")
            if row_phase != task.phase or (
                row_campaign is not None and row_campaign != task.campaign_id
            ):
                cross_phase = True
                reasons.append(
                    f"结果行跨越阶段/campaign：task={task.task_id} "
                    f"phase={row_phase!r} campaign={row_campaign!r}"
                )
                break
        if cross_phase:
            invalid_ids.append(task.task_id)
            task_categories[task.task_id] = "invalid"
            stats["invalid"] += 1
            status_counts["invalid"] = status_counts.get("invalid", 0) + 1
            continue
        classified: list[tuple[dict[str, Any], str, str | None]] = []
        for row in task_rows:
            status = str(row.get("status") or "")
            key = status or "unknown"
            status_counts[key] = status_counts.get(key, 0) + 1
            category, reason = _classify_row(task, row)
            classified.append((row, category, reason))
        invalid_rows = [
            (row, reason)
            for row, category, reason in classified
            if category == "invalid"
        ]
        if invalid_rows:
            invalid_ids.append(task.task_id)
            task_categories[task.task_id] = "invalid"
            stats["invalid"] += 1
            reasons.append(
                f"任务存在 invalid 行，重试终态不能洗白：{task.task_id}："
                f"{invalid_rows[0][1]}"
            )
            continue
        attempt_ids = [
            str(row.get("attempt_id") or "") for row, _, _ in classified
        ]
        if len(set(attempt_ids)) != len(attempt_ids):
            duplicate_ids.append(task.task_id)
            task_categories[task.task_id] = "duplicate"
            reasons.append(
                f"任务同一 attempt_id 出现多条结果行，不能判定唯一终态："
                f"{task.task_id}"
            )
            continue
        terminal_rows = [
            row for row, category, _ in classified if category == "terminal"
        ]
        if terminal_rows:
            chosen = min(terminal_rows, key=_terminal_sort_key)
            terminal_ids.append(task.task_id)
            task_categories[task.task_id] = "terminal"
            terminal_attempt_ids[task.task_id] = str(chosen["attempt_id"])
            stats["terminal"] += 1
            continue
        categories = {category for _, category, _ in classified}
        chosen_category = next(
            (
                category
                for category in (
                    "interrupted",
                    "unknown",
                    "missing",
                    "legacy",
                    "unverified",
                )
                if category in categories
            ),
            "unknown",
        )
        task_categories[task.task_id] = chosen_category
        stats[chosen_category] += 1
        if chosen_category == "missing":
            missing_ids.append(task.task_id)
        elif chosen_category == "unknown":
            unknown_ids.append(task.task_id)
        elif chosen_category == "interrupted":
            interrupted_ids.append(task.task_id)
        elif chosen_category == "legacy":
            legacy_ids.append(task.task_id)
        else:
            unverified_ids.append(task.task_id)
        reason = next(
            (
                reason
                for _, category, reason in classified
                if category == chosen_category
            ),
            None,
        )
        reasons.append(
            f"任务未闭合（{chosen_category}）：{task.task_id}：{reason}"
        )

    for stats in per_mode.values():
        stats["closed"] = (
            stats["planned"] > 0 and stats["terminal"] == stats["planned"]
        )
    unclosed_modes = sorted(
        mode for mode, stats in per_mode.items() if not stats["closed"]
    )
    if unclosed_modes:
        reasons.append(f"以下 mode 未闭合：{unclosed_modes}")

    phase_closed = (
        bool(tasks)
        and len(campaign_ids) == 1
        and len(phases) == 1
        and duplicate_planned == 0
        and campaign_id is not None
        and phase is not None
        and len(terminal_ids) == len(planned_ids)
        and not missing_ids
        and not invalid_ids
        and not unknown_ids
        and not interrupted_ids
        and not duplicate_ids
        and not legacy_ids
        and not unverified_ids
        and not unexpected_ids
        and all(stats["closed"] for stats in per_mode.values())
        and len(per_mode) > 0
    )
    if phase_closed:
        reasons.append("全部计划任务均为合法终态，阶段闭合")
    elif not reasons:  # pragma: no cover - 兜底，正常逻辑不会走到
        reasons.append("阶段未闭合")

    return {
        "campaign_id": campaign_id,
        "phase": phase,
        "planned_tasks": len(tasks),
        "terminal_tasks": len(terminal_ids),
        "terminal_task_ids": sorted(terminal_ids),
        "missing_task_ids": sorted(missing_ids),
        "invalid_task_ids": sorted(invalid_ids),
        "unknown_task_ids": sorted(unknown_ids),
        "interrupted_task_ids": sorted(interrupted_ids),
        "unexpected_task_ids": unexpected_ids,
        "duplicate_task_ids": sorted(duplicate_ids),
        "legacy_task_ids": sorted(legacy_ids),
        "unverified_task_ids": sorted(unverified_ids),
        "status_counts": status_counts,
        "per_mode": per_mode,
        "phase_closed": phase_closed,
        "reasons": reasons,
        "task_categories": task_categories,
        "terminal_attempt_ids": terminal_attempt_ids,
    }
