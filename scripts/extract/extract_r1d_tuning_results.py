"""T3 提取与统计：读证据规范行/legacy CSV，生成结果表、汇总与阶段决策。

本模块只处理已落盘的 campaign 产物，不导入 MuJoCo，也不启动任何仿真。核心口径：

- 计划任务数（planned）是主分母；error/timeout/missing 不删行；
- v2 任务只用 ``scripts.exp.r1d_tuning_evidence.verify_attempt_evidence`` 的
  规范行决定成功；``status=ok`` 或 CSV 里的历史 success 都不算完整成功；
- 旧 v1 数据只作为 legacy 历史行保留，永不晋级、永不闭合阶段；
- 阶段闭包走 ``scripts.exp.r1d_tuning_gates.phase_completion_status``，
  未闭合只出 progress summary，不写决策、不选参；
- 闭合后才写 ``<campaign_root>/decisions/{phase}.json`` 的 v2 决策；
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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.exp.r1d_tuning_evidence import (
    ATTEMPT_RESOLUTION_NAME,
    EvidenceError,
    verify_attempt_evidence,
)
from scripts.exp.r1d_tuning_gates import (
    PHASE_DECISION_SCHEMA,
    GateError,
    PhaseNotClosedError,
    phase_completion_status,
    validate_phase_decision,
    write_phase_decision,
)
from scripts.exp.r1d_tuning_schema import (
    MODES,
    PHASES,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    TaskSpec,
    atomic_write_json,
    canonical_json,
    normalize_p4_selection,
    read_tasks,
    sha256_file,
)
from scripts.exp.run_catalog import (
    RunCatalog,
    load_catalog,
)

RESULTS_SCHEMA = "r1d_tuning_results_v1"
SUMMARY_SCHEMA = "r1d_tuning_summary_v1"

#: 可执行且有证据行的任务 schema（v2 历史任务与 v3 新任务都按证据链读取；
#: v1 旧任务仍走 legacy 行路径）。
_EXECUTABLE_TASK_SCHEMAS = (TASK_SCHEMA_VERSION_V2, TASK_SCHEMA_VERSION_V3)
# 兼容旧导入名：新路径统一写 v2 决策（schema 由 gates 定义）。
DECISION_SCHEMA = PHASE_DECISION_SCHEMA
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
    # 以下为 v2 证据列；只追加在旧 20 列之后，保持旧 CSV 列顺序兼容。
    "validation_status",
    "error_kind",
    "diagnostic_status",
    "resolution_sha256",
    "input_validation_sha256",
    "evidence_sha256",
    "task_payload_sha256",
    "legacy",
    # 诊断字段：保留原始评分口径（不参与主成功率），缺失记 None。
    "scoring_safe_complete_success",
)

_BOOL_FIELDS = frozenset(
    {
        "safe_complete_success",
        "scoring_safe_complete_success",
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
    # 阶段闭包结果（gates.phase_completion_status 的返回值）；
    # 旧 v1 campaign 恒为未闭合，避免历史数据被误晋级。
    completion_status: Mapping[str, Any] = field(default_factory=dict)
    legacy: bool = False
    phase_closed: bool = False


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


def _is_sha256(value: Any) -> bool:
    """判断是否为 64 位十六进制摘要。"""
    if not isinstance(value, str):
        return False
    candidate = value.strip().lower()
    return len(candidate) == 64 and all(
        char in "0123456789abcdef" for char in candidate
    )


def _relative_path(catalog: RunCatalog, path: Path) -> str:
    """把产物路径转成相对 campaign root 的 POSIX 字符串（失败则原样）。"""
    try:
        return path.resolve().relative_to(catalog.run_root.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _attempt_dirs(catalog: RunCatalog, task: TaskSpec) -> list[Path]:
    """扫描任务的 attempt 目录并按名字排序；目录不存在返回空列表。"""
    template = Path(
        task.output_template.format(task_id=task.task_id, attempt=1)
    )
    task_dir = catalog.run_root / template.parent
    if not task_dir.is_dir():
        return []
    return sorted(
        (candidate for candidate in task_dir.glob("attempt-*") if candidate.is_dir()),
        key=lambda candidate: candidate.name,
    )


def _attempt_category(row: Mapping[str, Any]) -> str:
    """按 gates 的闭包口径给单行分类（terminal/interrupted/invalid/unknown/missing）。

    invalid 优先：validation/status 为 invalid 或输入/工件完整性错误都阻断该 task。
    terminal 只要求 validated + 终态 + resolution 摘要，允许 diagnostic unknown
    （诊断未知不能把合法 timeout/error 永久挂起）。
    """
    status = str(row.get("status") or "").strip().lower()
    validation = str(row.get("validation_status") or "").strip().lower()
    error_kind = str(row.get("error_kind") or "").strip().lower()
    if (
        validation == "invalid"
        or status == "invalid"
        or error_kind in ("input_integrity_error", "artifact_integrity_error")
    ):
        return "invalid"
    if status == MISSING_STATUS or not status:
        return "missing"
    if status == "interrupted":
        return "interrupted"
    if validation != "validated":
        return "unknown"
    if status not in TERMINAL_STATUSES:
        return "unknown"
    if not _is_sha256(row.get("resolution_sha256")):
        return "unknown"
    return "terminal"


def _row_is_verified(row: Mapping[str, Any]) -> bool:
    """一行是否可作为“完整证据支持的有效终态”。"""
    return row.get("verified") is not False and _attempt_category(row) == "terminal"


def _empty_result_row(task: TaskSpec, status: str = MISSING_STATUS) -> dict[str, Any]:
    """构造缺证据/无 attempt 的占位行，保持结果表列形状一致。"""
    return {
        "row_schema": "",
        "task_id": task.task_id,
        "attempt_id": "",
        "campaign_id": task.campaign_id,
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "status": status,
        "effective_status": status,
        "validation_status": "unknown",
        "error_kind": None,
        "diagnostic_status": "unknown",
        "failure_reason": "",
        "safe_complete_success": False,
        "scoring_safe_complete_success": None,
        "success": False,
        "forbidden_contact": False,
        "post_contact_safety_stop": False,
        "contact_success": False,
        "post_contact_steps": None,
        "settle_ok": False,
        "numerical_failure": False,
        "error": "计划任务没有可用 attempt",
        "attempt_dir": "",
        "completion_path": "",
        "selected": False,
        "legacy": False,
        "insufficient_evidence": False,
        "csv_unverified": False,
        # 合成占位行不是“已验证失败”，而是没有证据；用 None 以免被闭包检查
        # 误分类成 unverified（missing 行必须计入 missing 统计）。
        "verified": None,
        "resolution_sha256": None,
        "input_validation_sha256": None,
        "evidence_sha256": None,
        "task_payload_sha256": task.task_payload_sha256,
    }


def _finalise_row(
    catalog: RunCatalog,
    task: TaskSpec,
    row: Mapping[str, Any],
    attempt_id: str,
    attempt_dir: Path,
    completion_path: Path,
) -> dict[str, Any]:
    """把 ``verify_attempt_evidence`` 规范行转成 extractor 结果行。"""
    result = dict(row)
    verified = _row_is_verified(result)
    # 唯一有效成功口径由 verify_attempt_evidence 计算：timeout/error 即使评分
    # 完整也为 False；原始评分只作为诊断字段 scoring_safe_complete_success 保留。
    success = bool(result.get("success"))
    recorded_safe = result.get("safe_complete_success")
    if not verified:
        # 未验证成功的行绝不计入完整成功分子。
        success = False
    diagnostic_known = (
        str(result.get("diagnostic_status") or "").strip().lower() == "known"
    )

    def _diagnostic_bool(name: str) -> bool | None:
        """诊断未知时返回 None（unknown），不把缺失指标伪造成 False。"""
        raw = result.get(name)
        if not diagnostic_known or raw is None:
            return None
        return bool(raw)

    stop_after = _diagnostic_bool("stop_after_contact")
    contact_success = _diagnostic_bool("contact_success")
    post_contact_stop = (
        None
        if stop_after is None or contact_success is None
        else bool(stop_after and contact_success)
    )
    result.update(
        {
            "task_id": task.task_id,
            "attempt_id": attempt_id,
            "campaign_id": str(result.get("campaign_id") or task.campaign_id),
            "phase": str(result.get("phase") or task.phase),
            "mode": str(result.get("mode") or task.mode),
            "candidate_id": str(result.get("candidate_id") or task.candidate_id),
            "case_id": str(result.get("case_id") or task.case_id),
            "physics_condition_id": str(
                result.get("physics_condition_id") or task.physics_condition_id
            ),
            "status": str(result.get("status") or "unknown").strip().lower(),
            "failure_reason": str(result.get("failure_reason") or ""),
            "safe_complete_success": success,
            "success": success,
            "scoring_safe_complete_success": (
                None if recorded_safe is None else bool(recorded_safe)
            ),
            "forbidden_contact": _diagnostic_bool("forbidden_contact"),
            "post_contact_safety_stop": post_contact_stop,
            "contact_success": contact_success,
            "post_contact_steps": result.get("post_contact_steps"),
            "settle_ok": _diagnostic_bool("settle_ok"),
            "numerical_failure": _diagnostic_bool("numerical_failure"),
            "error": str(result.get("error") or result.get("failure_reason") or ""),
            "attempt_dir": _relative_path(catalog, attempt_dir),
            "completion_path": _relative_path(catalog, completion_path),
            "selected": False,
            "legacy": False,
            "insufficient_evidence": False,
            "csv_unverified": False,
            "verified": verified,
            "task_payload_sha256": str(
                result.get("task_payload_sha256")
                or task.task_payload_sha256
                or ""
            ),
            "resolution_sha256": result.get("resolution_sha256"),
            "input_validation_sha256": result.get("input_validation_sha256"),
            "evidence_sha256": result.get("evidence_sha256"),
            "validation_status": str(result.get("validation_status") or "unknown"),
            "error_kind": result.get("error_kind"),
            "diagnostic_status": str(result.get("diagnostic_status") or "unknown"),
        }
    )
    return result


def _invalid_row(
    catalog: RunCatalog,
    task: TaskSpec,
    attempt_id: str,
    attempt_dir: Path,
    error: str,
) -> dict[str, Any]:
    """证据读取/校验失败时的 invalid 行（阻断闭合，不降级为成功）。"""
    completion_path = attempt_dir / "completion.json"
    row = _empty_result_row(task, status="invalid")
    resolution_sha = None
    resolution_path = attempt_dir / ATTEMPT_RESOLUTION_NAME
    if resolution_path.is_file():
        try:
            resolution_sha = sha256_file(resolution_path)
        except (OSError, ValueError):
            resolution_sha = None
    row.update(
        {
            "attempt_id": attempt_id,
            "attempt_dir": _relative_path(catalog, attempt_dir),
            "completion_path": _relative_path(catalog, completion_path),
            "validation_status": "invalid",
            "error_kind": "artifact_integrity_error",
            "diagnostic_status": "unknown",
            # 完整性失败没有可信诊断指标：记 unknown（None），不伪装为 False。
            "forbidden_contact": None,
            "post_contact_safety_stop": None,
            "contact_success": None,
            "settle_ok": None,
            "numerical_failure": None,
            "scoring_safe_complete_success": None,
            "verified": False,
            "error": error,
            "failure_reason": "evidence_integrity_error",
            "resolution_sha256": resolution_sha,
        }
    )
    return row


def _verify_completion_row(
    task: TaskSpec, completion_path: Path
) -> dict[str, Any]:
    """调用 S2 证据校验入口；测试可 monkeypatch 此 seam 模拟规范行。"""
    return dict(verify_attempt_evidence(task, completion_path))


def _evidence_rows(catalog: RunCatalog, task: TaskSpec) -> list[dict[str, Any]]:
    """为一个 v2 任务读取全部 attempt 的规范证据行。"""
    rows: list[dict[str, Any]] = []
    for attempt_dir in _attempt_dirs(catalog, task):
        completion_path = attempt_dir / "completion.json"
        try:
            raw = _verify_completion_row(task, completion_path)
        except EvidenceError as exc:
            rows.append(
                _invalid_row(catalog, task, attempt_dir.name, attempt_dir, str(exc))
            )
            continue
        rows.append(
            _finalise_row(
                catalog,
                task,
                raw,
                attempt_dir.name,
                attempt_dir,
                completion_path,
            )
        )
    return rows


def _legacy_rows(
    catalog: RunCatalog, task: TaskSpec, csv_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """旧 v1 任务只读 CSV 历史行；明确标 legacy/证据不足，永不晋级。"""
    rows: list[dict[str, Any]] = []
    for csv_row in sorted(csv_rows, key=lambda item: str(item.get("attempt_id") or "")):
        attempt_id = str(csv_row.get("attempt_id") or "")
        status = str(csv_row.get("status") or "").strip().lower() or "unknown"
        legacy = _empty_result_row(task, status=status)
        legacy.update(
            {
                "attempt_id": attempt_id,
                "failure_reason": str(csv_row.get("failure_reason") or ""),
                # 历史 CSV 的 safe 值只作记录保留，success 恒为 False。
                "safe_complete_success": _as_bool(
                    csv_row.get("safe_complete_success")
                ),
                "success": False,
                "forbidden_contact": _as_bool(csv_row.get("forbidden_contact")),
                "post_contact_safety_stop": _as_bool(
                    csv_row.get("post_contact_safety_stop")
                ),
                "contact_success": _as_bool(csv_row.get("contact_success")),
                "post_contact_steps": _as_optional_int(
                    csv_row.get("post_contact_steps")
                ),
                "settle_ok": _as_bool(csv_row.get("settle_ok")),
                "numerical_failure": _as_bool(csv_row.get("numerical_failure")),
                "error": str(csv_row.get("error") or ""),
                "attempt_dir": str(csv_row.get("attempt_dir") or ""),
                "completion_path": str(csv_row.get("completion_path") or ""),
                "legacy": True,
                "insufficient_evidence": True,
                "verified": False,
                "validation_status": "unknown",
                "diagnostic_status": "unknown",
                "error_kind": None,
                "task_payload_sha256": task.task_payload_sha256,
            }
        )
        rows.append(legacy)
    return rows


def _csv_only_row(
    catalog: RunCatalog, task: TaskSpec, csv_row: Mapping[str, Any]
) -> dict[str, Any]:
    """CSV 有、证据无的尝试行：标 csv_unverified，不参与晋级。"""
    attempt_id = str(csv_row.get("attempt_id") or "")
    status = str(csv_row.get("status") or "").strip().lower() or "unknown"
    row = _empty_result_row(task, status=status)
    row.update(
        {
            "attempt_id": attempt_id,
            "attempt_dir": str(csv_row.get("attempt_dir") or ""),
            "completion_path": str(csv_row.get("completion_path") or ""),
            "failure_reason": str(csv_row.get("failure_reason") or ""),
            "error": "CSV 行缺少对应证据，不能验证",
            "csv_unverified": True,
            "verified": False,
            "safe_complete_success": False,
            "success": False,
            "validation_status": "unknown",
            "diagnostic_status": "unknown",
        }
    )
    return row


def _check_csv_consistency(
    task: TaskSpec,
    evidence_rows: Sequence[Mapping[str, Any]],
    csv_index: Mapping[tuple[str, str], Mapping[str, Any]],
) -> None:
    """verified 证据行与 CSV 冲突时抛错；绝不 best-of 采信。"""
    for row in evidence_rows:
        if not _row_is_verified(row):
            continue
        key = (task.task_id, str(row.get("attempt_id") or ""))
        csv_row = csv_index.get(key)
        if csv_row is None:
            continue
        csv_status = str(csv_row.get("status") or "").strip().lower()
        if csv_status and csv_status != str(row.get("status")):
            raise ExtractError(
                "CSV 与证据冲突："
                f"task={task.task_id} attempt={key[1]} "
                f"status CSV={csv_status!r} 证据={row.get('status')!r}"
            )
        csv_safe_raw = csv_row.get("safe_complete_success")
        csv_safe_text = str(
            csv_safe_raw if csv_safe_raw is not None else ""
        ).strip()
        # scheduler CSV 的 safe_complete_success 列写的是有效 success；对账必须
        # 用同一口径，否则 completed-then-timeout 会被误报为 CSV 冲突。
        if csv_safe_text and _as_bool(csv_safe_raw) != bool(row.get("success")):
            raise ExtractError(
                "CSV 与证据冲突："
                f"task={task.task_id} attempt={key[1]} "
                f"safe CSV={csv_safe_raw!r} "
                f"有效 success={bool(row.get('success'))!r}"
            )
        csv_validation = csv_row.get("validation_status")
        if (
            csv_validation is not None
            and str(csv_validation).strip() != ""
            and str(csv_validation).strip().lower()
            != str(row.get("validation_status"))
        ):
            raise ExtractError(
                "CSV 与证据冲突："
                f"task={task.task_id} attempt={key[1]} "
                f"validation CSV={csv_validation!r} "
                f"证据={row.get('validation_status')!r}"
            )


def _select_attempts(
    tasks: Sequence[TaskSpec], rows: Sequence[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """每个任务选首次有效终态；任一 attempt 完整性失败优先阻断。

    顺序：invalid（检查全部 attempt，先核验完整性）→ attempt_id 升序第一个
    terminal → interrupted → unknown → missing。
    """
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row)
    selected: dict[str, dict[str, Any]] = {}
    for task in tasks:
        candidates = sorted(
            by_task.get(task.task_id, []),
            key=lambda item: item.get("attempt_id", ""),
        )
        candidates = [
            row for row in candidates if not row.get("csv_unverified")
        ]
        chosen: dict[str, Any] | None = None
        invalid = [
            row for row in candidates if _attempt_category(row) == "invalid"
        ]
        if invalid:
            chosen = invalid[0]
        else:
            for category in ("terminal", "interrupted", "unknown"):
                matches = [
                    row
                    for row in candidates
                    if _attempt_category(row) == category
                ]
                if matches:
                    chosen = matches[0]
                    break
        if chosen is None:
            chosen = _empty_result_row(task)
        chosen["selected"] = True
        selected[task.task_id] = chosen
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
    """加载一个阶段的任务、证据行、观测选择与闭包状态。"""
    catalog = load_catalog(Path(catalog_path))
    resolved_phase = _phase_from_catalog(catalog, phase)
    tasks_path = _tasks_path(catalog, resolved_phase)
    if not tasks_path.is_file():
        raise ExtractError(f"阶段任务清单不存在：{tasks_path}")
    tasks = tuple(read_tasks(tasks_path))
    csv_rows = [
        dict(row)
        for row in _read_rows(catalog)
        if str(row.get("task_id") or "").strip()
    ]
    csv_index = {
        (str(row.get("task_id")), str(row.get("attempt_id") or "")): row
        for row in csv_rows
    }
    rows: list[dict[str, Any]] = []
    matched_keys: set[tuple[str, str]] = set()
    legacy_tasks = 0
    for task in tasks:
        if task.schema_version in _EXECUTABLE_TASK_SCHEMAS:
            evidence = _evidence_rows(catalog, task)
            _check_csv_consistency(task, evidence, csv_index)
            matched_keys.update(
                (task.task_id, str(row.get("attempt_id") or ""))
                for row in evidence
            )
            rows.extend(evidence)
        else:
            legacy_tasks += 1
            task_csv = [
                row
                for row in csv_rows
                if str(row.get("task_id") or "") == task.task_id
            ]
            matched_keys.update(
                (task.task_id, str(row.get("attempt_id") or ""))
                for row in task_csv
            )
            rows.extend(_legacy_rows(catalog, task, task_csv))
    # CSV 有而证据无的行：标 csv_unverified，不晋级。
    planned_by_id = {task.task_id: task for task in tasks}
    for key, csv_row in csv_index.items():
        if key in matched_keys:
            continue
        task = planned_by_id.get(key[0])
        if task is None:
            continue
        rows.append(_csv_only_row(catalog, task, csv_row))
    selected = _select_attempts(tasks, rows)
    # 闭包按全部规范行判断（首有效终态 + 任一 invalid 阻断），不能用 selected
    # 子集，否则后续 attempt 的完整性失败会被静默忽略。
    completion = phase_completion_status(tasks, rows)
    legacy = legacy_tasks > 0
    phase_closed = bool(completion.get("phase_closed")) and not legacy
    if legacy and not phase_closed:
        completion = dict(completion)
        completion["reasons"] = list(completion.get("reasons", [])) + [
            "检测到旧 v1 任务，证据不足，阶段不得闭合"
        ]
    return CampaignData(
        catalog=catalog,
        phase=resolved_phase,
        tasks=tasks,
        rows=tuple(rows),
        selected=selected,
        candidate_meta=_load_candidate_meta(catalog.run_root),
        completion_status=completion,
        legacy=legacy,
        phase_closed=phase_closed,
    )



# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def _summarise_group(
    tasks: Sequence[TaskSpec],
    selected: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """对一个任务集合按“计划任务”分母汇总。

    主成功率只用有效 ``success``（timeout/error 即使评分完整也不算成功，分母
    仍是计划任务数）；旧 ``safe_complete_success`` 字段保留为同值兼容别名。
    诊断未知的行逐指标记 unknown 而不是 False，诊断率用 known 分母。
    """
    planned = len(tasks)
    rows = [selected[task.task_id] for task in tasks]
    observed = sum(1 for row in rows if row["status"] != MISSING_STATUS)

    def _count_true(field: str) -> int:
        return sum(1 for row in rows if row.get(field) is True)

    def _count_known(field: str) -> int:
        return sum(
            1
            for row in rows
            if row["status"] != MISSING_STATUS and row.get(field) is not None
        )

    success = sum(1 for row in rows if row.get("success"))
    success_unknown = sum(
        1
        for row in rows
        if str(row.get("validation_status") or "") == "validated"
        and row["status"] != MISSING_STATUS
        and str(row.get("diagnostic_status") or "") != "known"
    )
    diagnostic_unknown = sum(
        1
        for row in rows
        if row["status"] != MISSING_STATUS
        and str(row.get("diagnostic_status") or "") != "known"
    )
    forbidden = _count_true("forbidden_contact")
    forbidden_unknown = sum(
        1 for row in rows if row.get("forbidden_contact") is None
    )
    post_stop = _count_true("post_contact_safety_stop")
    post_stop_unknown = sum(
        1 for row in rows if row.get("post_contact_safety_stop") is None
    )
    contact = _count_true("contact_success")
    contact_unknown = sum(
        1 for row in rows if row.get("contact_success") is None
    )
    settle_unknown = sum(1 for row in rows if row.get("settle_ok") is None)
    diverged = _count_true("numerical_failure")
    numerical_unknown = sum(
        1 for row in rows if row.get("numerical_failure") is None
    )
    errors = sum(1 for row in rows if row["status"] == "error")
    timeouts = sum(1 for row in rows if row["status"] == "timeout")
    interrupted = sum(1 for row in rows if row["status"] == "interrupted")
    missing = sum(1 for row in rows if row["status"] == MISSING_STATUS)
    rate = _rate(success, planned)
    interval = wilson_interval(success, planned)
    if planned == 0:
        unavailable = "no_planned_tasks"
    elif missing > 0 or interrupted > 0:
        unavailable = "incomplete_plan"
    elif success == 0:
        unavailable = "all_miss"
    else:
        unavailable = None
    return {
        "planned": planned,
        "observed": observed,
        "success": success,
        "success_unknown": success_unknown,
        "diagnostic_unknown": diagnostic_unknown,
        # 旧字段保留兼容：现在与 success 同值（有效 success，不再用原评分）。
        "safe_complete_success": success,
        "success_rate": rate,
        "success_rate_ci95": list(interval) if interval else None,
        "forbidden_contact": forbidden,
        "forbidden_contact_unknown": forbidden_unknown,
        "forbidden_rate": _rate(forbidden, _count_known("forbidden_contact")),
        "post_contact_safety_stop": post_stop,
        "post_contact_safety_stop_unknown": post_stop_unknown,
        "post_contact_stop_rate": _rate(
            post_stop, _count_known("post_contact_safety_stop")
        ),
        "contact_success": contact,
        "contact_success_unknown": contact_unknown,
        "settle_unknown": settle_unknown,
        "numerical_failure": diverged,
        "numerical_failure_unknown": numerical_unknown,
        "error": errors,
        "timeout": timeouts,
        "interrupted": interrupted,
        "missing": missing,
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


def _entry_incomplete(entry: Mapping[str, Any]) -> bool:
    """候选/条件汇总行是否含显式不完整标记（直接 select 且无闭包状态时用）。"""
    if entry.get("incomplete"):
        return True
    missing = entry.get("missing")
    try:
        if missing is not None and int(missing) > 0:
            return True
    except (TypeError, ValueError):
        return True
    planned = entry.get("planned")
    observed = entry.get("observed")
    try:
        if (
            planned is not None
            and observed is not None
            and int(planned) > 0
            and int(observed) < int(planned)
        ):
            return True
    except (TypeError, ValueError):
        return True
    reason = entry.get("unavailable_reason")
    return bool(reason is not None and str(reason).strip())


def _require_phase_closed(
    completion_status: Mapping[str, Any] | None,
    entries: Sequence[Mapping[str, Any]] = (),
) -> None:
    """选参前校验阶段闭包；未传状态时仍拒绝带显式不完整标记的汇总。"""
    if completion_status is None:
        if any(_entry_incomplete(entry) for entry in entries):
            raise PhaseNotClosedError(
                "阶段未闭合，禁止选参/晋级：候选汇总含 "
                "incomplete/missing/observed<planned/unavailable 标记"
            )
        return
    if not isinstance(completion_status, Mapping):
        raise PhaseNotClosedError("completion_status 必须是映射")
    if completion_status.get("phase_closed") is not True:
        reasons = "；".join(
            str(reason) for reason in completion_status.get("reasons", [])
        )
        raise PhaseNotClosedError(
            "阶段未闭合，禁止选参/晋级：" + (reasons or "未提供闭合原因")
        )


def select_p1(
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    completion_status: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """P1 每模式选前 4 个非基线候选；硬否决禁止接触/数值发散。"""
    _require_phase_closed(
        completion_status,
        [entry for entries in candidates.values() for entry in entries],
    )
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
    *,
    completion_status: Mapping[str, Any] | None = None,
) -> dict[str, str | None]:
    """P2 点估计严格高于基线才晋级；否则该模式停止（不补 baseline）。"""
    _require_phase_closed(
        completion_status,
        [entry for entries in candidates.values() for entry in entries],
    )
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
    *,
    completion_status: Mapping[str, Any] | None = None,
) -> dict[str, str | None]:
    """P3 每条件不得低于同条件基线超过 0.10，且无禁止接触/发散。"""
    _require_phase_closed(
        completion_status,
        [
            entry
            for entries in candidates.values()
            for entry in entries
        ]
        + list(condition_candidates.values()),
    )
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
    if not common:
        return None
    candidate_success = [
        bool(candidate_rows[case_id]["success"]) for case_id in common
    ]
    baseline_success = [
        bool(baseline_rows[case_id]["success"]) for case_id in common
    ]
    unknown_pairs = sum(
        1
        for case_id in common
        if str(candidate_rows[case_id].get("diagnostic_status") or "")
        != "known"
        or str(baseline_rows[case_id].get("diagnostic_status") or "")
        != "known"
    )
    b = sum(1 for cand, base in zip(candidate_success, baseline_success) if cand and not base)
    c = sum(1 for cand, base in zip(candidate_success, baseline_success) if base and not cand)
    bootstrap = paired_bootstrap_diff(candidate_success, baseline_success)
    return {
        "mode": mode,
        "candidate_id": candidate_id,
        "baseline_candidate_id": baseline,
        "paired_cases": len(common),
        # 诊断未知的对子仍留在分母里，只单独报告数量（不新增统计否决）。
        "unknown_pairs": unknown_pairs,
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


def _load_p4_lock(root: Path) -> dict[str, str | None] | None:
    """读取 P4 锁参并规范化为 ``{mode: 单个候选 ID 或 None}``。

    与阶段启动门禁（``gates._check_p4_lock``）共用
    :func:`scripts.exp.r1d_tuning_schema.normalize_p4_selection`（唯一形状
    解析），保证两边对同一 ``decisions/P4_lock.json`` 得到一致的候选集合：

    - 支持直接 mode 映射与 ``{"selected": ...}`` 包裹两种写法；
    - ``None``/空列表表示该模式不锁参，单元素字符串列表解包为字符串；
    - 未知 mode、两项及以上列表、非字符串值等坏形状抛 ``ExtractError``。

    文件不存在返回 ``None``（保留 ``missing_p4_lock`` 语义）；只做形状
    解析，授权/候选子集/P3 一致性仍由 :func:`summarize_campaign` 的 P4
    分支校验。P0–P3 的通用 :func:`_load_decision` 行为不受影响。
    """
    path = root / "decisions" / "P4_lock.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractError(f"P4 锁参文件损坏：{path}：{exc}") from exc
    try:
        return normalize_p4_selection(payload)
    except ValueError as exc:
        raise ExtractError(f"P4 锁参形状不合法：{path}：{exc}") from exc


def _campaign_id(data: CampaignData) -> str:
    """取 campaign id：优先任务声明，其次 run_root 目录名。"""
    if data.tasks:
        return data.tasks[0].campaign_id
    return data.catalog.run_root.name


def _write_decision(
    data: CampaignData,
    phase: str,
    selected: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """闭合后写阶段决策 v2；路径约定 ``<root>/decisions/{phase}.json``。"""
    completion = data.completion_status
    return write_phase_decision(
        data.catalog.run_root / "decisions" / f"{phase}.json",
        campaign_id=str(completion.get("campaign_id") or _campaign_id(data)),
        phase=phase,
        tasks=data.tasks,
        # 前序阶段全部规范行（不传 selected 子集），供 gates 重算证据摘要。
        rows=data.rows,
        selected=selected,
        tasks_path=_tasks_path(data.catalog, phase),
        candidate_meta=data.candidate_meta,
    )


def _validated_previous_decision(
    data: CampaignData, phase: str, previous_phase: str
) -> dict[str, Any]:
    """读取并真实校验前一阶段决策；缺失/旧 v1/证据漂移/损坏都抛 ExtractError。"""
    previous_tasks_path = _tasks_path(data.catalog, previous_phase)
    if not previous_tasks_path.is_file():
        raise ExtractError(f"{phase} 缺少前序任务清单：{previous_tasks_path}")
    previous_tasks = tuple(read_tasks(previous_tasks_path))
    path = data.catalog.run_root / "decisions" / f"{previous_phase}.json"
    try:
        # 延迟导入：本函数只在 P3/P4 需要前序决策时调用，且 B 切片与 C 切片
        # 可分批落盘（collect_phase_canonical_rows 由 evidence 模块提供）。
        from scripts.exp.r1d_tuning_evidence import collect_phase_canonical_rows

        previous_rows = collect_phase_canonical_rows(
            previous_tasks_path,
            previous_tasks,
            campaign_root=data.catalog.run_root,
        )
        return validate_phase_decision(
            path,
            campaign_id=str(
                data.completion_status.get("campaign_id") or _campaign_id(data)
            ),
            source_phase=previous_phase,
            # 决策由 _write_decision 传 tasks_path 写入（source_tasks_sha256 为
            # JSONL 文件摘要）；同时提供任务对象与文件摘要，gates 按“任一引用
            # 匹配即可”复核，既覆盖文件未变也覆盖任务清单内容一致。
            source_tasks_sha256=sha256_file(previous_tasks_path),
            source_tasks=previous_tasks,
            source_rows=previous_rows,
            candidate_meta=data.candidate_meta,
            require_source_verification=True,
        )
    except GateError as exc:
        raise ExtractError(
            f"{phase} 需要已校验的 {previous_phase} 决策，但校验失败：{exc}"
        ) from exc
    except EvidenceError as exc:
        raise ExtractError(
            f"{phase} 需要已校验的 {previous_phase} 证据，但收集失败：{exc}"
        ) from exc


def _selection_lists(
    selection: Mapping[str, str | None],
) -> dict[str, list[str]]:
    """把 mode→单个候选（None=停止）转成决策 v2 的 mode→列表（空列表=停止）。"""
    return {
        mode: ([str(selection[mode])] if selection.get(mode) else [])
        for mode in MODES
    }


def _progress_stage(data: CampaignData) -> dict[str, Any]:
    """未闭合阶段的 progress summary：只报进度，不含 selected。"""
    completion = data.completion_status
    return {
        data.phase: {
            "status": "progress",
            "phase_closed": False,
            "reasons": list(completion.get("reasons", [])),
            "planned_tasks": completion.get("planned_tasks", len(data.tasks)),
            "terminal_tasks": completion.get("terminal_tasks", 0),
            "missing_task_ids": list(completion.get("missing_task_ids", [])),
            "status_counts": dict(completion.get("status_counts", {})),
            "legacy": data.legacy,
            "insufficient_evidence": True,
        }
    }


def summarize_campaign(
    catalog_path: Path, phase: str | None = None
) -> dict[str, Any]:
    """读取一个 campaign 阶段并输出汇总；仅闭合阶段写选参决策。"""
    data = load_campaign_data(catalog_path, phase)
    candidates = _candidate_entries(data)
    conditions = _condition_entries(data)
    overall = {
        mode: _summarise_group(
            [task for task in data.tasks if task.mode == mode], data.selected
        )
        for mode in MODES
    }
    # 跨 mode 聚合（供 summary 顶层直接携带 unknown 计数）。
    all_summary = _summarise_group(data.tasks, data.selected)
    planned = len(data.tasks)
    observed = sum(1 for row in data.rows if row["status"] != MISSING_STATUS)
    selected_rows = [data.selected[task.task_id] for task in data.tasks]
    completion = dict(data.completion_status)
    stage: dict[str, Any] = {}
    decision_info: dict[str, Any] = {}
    if not data.phase_closed:
        stage = _progress_stage(data)
    elif data.phase == "P1":
        selection = select_p1(candidates, completion_status=completion)
        decision = _write_decision(
            data, "P1", {mode: selection.get(mode, []) for mode in MODES}
        )
        decision_info["P1"] = {
            "decision_path": str(
                data.catalog.run_root / "decisions" / "P1.json"
            ),
            "decision_sha256": decision["decision_payload_sha256"],
        }
        stage["P1"] = {
            "selected": selection,
            **decision_info["P1"],
        }
    elif data.phase == "P2":
        selection = select_p2(candidates, completion_status=completion)
        decision = _write_decision(data, "P2", _selection_lists(selection))
        decision_info["P2"] = {
            "decision_path": str(
                data.catalog.run_root / "decisions" / "P2.json"
            ),
            "decision_sha256": decision["decision_payload_sha256"],
        }
        stage["P2"] = {"selected": selection, **decision_info["P2"]}
    elif data.phase == "P3":
        previous = _validated_previous_decision(data, "P3", "P2")
        previous_lists = {
            str(mode): [str(value) for value in values]
            for mode, values in previous["selected"].items()
        }
        promoted: dict[str, str | None] = {
            mode: (
                previous_lists[mode][0] if previous_lists.get(mode) else None
            )
            for mode in MODES
        }
        condition_candidates = _condition_candidate_entries(data)
        condition_ids = sorted(
            {task.physics_condition_id for task in data.tasks}
        )
        selection = select_p3(
            candidates,
            condition_candidates,
            promoted,
            condition_ids,
            completion_status=completion,
        )
        decision = _write_decision(data, "P3", _selection_lists(selection))
        decision_info["P3"] = {
            "decision_path": str(
                data.catalog.run_root / "decisions" / "P3.json"
            ),
            "decision_sha256": decision["decision_payload_sha256"],
        }
        stage["P3"] = {
            "promoted": promoted,
            "promotion_source": "decisions/P2.json",
            "selected": selection,
            **decision_info["P3"],
        }
    elif data.phase == "P4":
        # P4 必须先通过 P3 决策校验；绝不从 P3 数据重算 P2 晋级。
        previous = _validated_previous_decision(data, "P4", "P3")
        previous_lists = {
            str(mode): [str(value) for value in values]
            for mode, values in previous["selected"].items()
        }
        lock = _load_p4_lock(data.catalog.run_root)
        if lock is None:
            stage["P4"] = {
                "comparisons": [],
                "holm_adjusted_p": [],
                "unavailable_reason": "missing_p4_lock",
            }
        else:
            comparisons: list[dict[str, Any]] = []
            for mode in MODES:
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
            locked_lists: dict[str, list[str]] = {}
            for mode in MODES:
                candidate_id = lock.get(mode)
                if candidate_id is not None and candidate_id not in (
                    previous_lists.get(mode) or []
                ):
                    raise ExtractError(
                        f"P4 锁参 {mode}/{candidate_id} 不在 P3 已校验决策内"
                    )
                locked_lists[mode] = (
                    [candidate_id] if candidate_id is not None else []
                )
            decision = _write_decision(data, "P4", locked_lists)
            decision_info["P4"] = {
                "decision_path": str(
                    data.catalog.run_root / "decisions" / "P4.json"
                ),
                "decision_sha256": decision["decision_payload_sha256"],
            }
            stage["P4"] = {
                "locked": lock,
                "comparisons": comparisons,
                "holm_adjusted_p": adjusted,
                **decision_info["P4"],
            }
    else:
        stage["P0"] = {"note": "诊断阶段不选参"}
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_path": str(data.catalog.catalog_path),
        "campaign_id": str(completion.get("campaign_id") or _campaign_id(data)),
        "phase": data.phase,
        "planned_tasks": planned,
        "observed_attempts": observed,
        "success_tasks": all_summary["success"],
        "success_unknown": all_summary["success_unknown"],
        "diagnostic_unknown": all_summary["diagnostic_unknown"],
        "forbidden_contact_unknown": all_summary["forbidden_contact_unknown"],
        "post_contact_safety_stop_unknown": all_summary[
            "post_contact_safety_stop_unknown"
        ],
        "settle_unknown": all_summary["settle_unknown"],
        "numerical_failure_unknown": all_summary[
            "numerical_failure_unknown"
        ],
        "contact_success_unknown": all_summary["contact_success_unknown"],
        "selected_tasks": len(selected_rows),
        "unfinished_planned_tasks": sum(
            1 for row in selected_rows if row["status"] == MISSING_STATUS
        ),
        "phase_closed": data.phase_closed,
        "reasons": list(completion.get("reasons", [])),
        "legacy": data.legacy,
        "insufficient_evidence": data.legacy or not data.phase_closed,
        "legacy_tasks": sum(
            1
            for task in data.tasks
            if task.schema_version not in _EXECUTABLE_TASK_SCHEMAS
        ),
        "completion_status": completion,
        "decisions": decision_info,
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
                        ""
                        if row.get(field) is None
                        else "1"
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
