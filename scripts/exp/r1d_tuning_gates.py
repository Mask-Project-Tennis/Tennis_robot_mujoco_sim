"""R1D V12 T7 调参的闭包门禁、阶段决策与 Q0 冻结校验（T3 / R1-A）。

本模块是阶段晋级前的唯一门禁实现，只依赖标准库与
:mod:`scripts.exp.r1d_tuning_schema`；**不导入** runner、extractor、cases 或
evidence，避免形成反向依赖，也保证它可以被生成器、提取器与运行器共同
``import`` 而不产生循环。需要模型依赖闭包或候选生成时才在函数内部延迟
导入（``build_fixed_input_manifest`` / ``build_candidate_manifest``）。

五类职责：

1. :func:`phase_completion_status`：按计划任务检查闭包。同一任务允许存在
   多条 attempt 规范行：任一行 ``invalid`` 即阻断；否则取 ``attempt_id``
   升序第一个合法终态；同 ``attempt_id`` 重复行阻断。``validated`` 且
   ``status`` 属于终态（含 ``timeout``/``error``）即合法终态，不再要求
   ``diagnostic_status=="known"``（但声称主成功却诊断未知仍拒绝）。
2. :func:`write_phase_decision` / :func:`validate_phase_decision`：写读
   ``r1d_tuning_phase_decision_v2`` 决策。校验时可提供前序任务清单与规范
   行（``source_tasks``/``source_rows``）真实重算摘要，避免只核 hash 外形。
3. :func:`build_fixed_input_manifest` / :func:`build_candidate_manifest`：
   构建 Q0 固定输入清单（六项 campaign 配置 + 启动配置源 + 模型
   include/mesh/texture 完整闭包 + 物理估计）与 96 个候选 payload 清单。
4. :func:`write_freeze` / :func:`validate_freeze` / :func:`load_freeze_manifests`：
   Q0 冻结记录与四份 manifest 引用；``verify_current=True`` 时核对当前
   checkout 并把固定输入/候选清单逐项重算比对。worker 侧用
   :func:`load_freeze_manifests` + :func:`verify_task_inputs_against_freeze`
   做单任务输入漂移检查。
5. :func:`validate_phase_start`：运行器启动前校验阶段前置条件（P0 代码身份、
   P1 冻结与 P0 摘要、P2–P4 前序闭合决策与候选集合、P4 锁参）。

设计约束：

- 所有写入均为 ``atomic_write_json``；决策/冻结记录/manifest 一旦写入同
  内容幂等、不同内容拒绝覆盖（不可变历史）。
- 所有 JSON 输出都经过 :func:`scripts.exp.r1d_tuning_schema.canonical_json`
  校验，``NaN``/``Inf`` 会直接抛错而不是静默写入。
- 门禁失败一律抛 :class:`GateError`（或其子类），不返回 ``None``。
- import 期不加载 MuJoCo、不加载模型、不读写文件、不启动仿真。
"""

from __future__ import annotations

import importlib.metadata
import math
import platform
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    MODES,
    PHASES,
    TASK_SCHEMA_VERSION_V2,
    TaskSpec,
    atomic_write_json,
    canonical_json,
    code_identity_digest,
    collect_code_identity,
    compute_physics_model_hash,
    load_json,
    normalize_p4_selection,
    read_tasks,
    sha256_file,
    sha256_payload,
)

# ---------------------------------------------------------------------------
# 常量与异常
# ---------------------------------------------------------------------------

#: 阶段决策 schema（v1 仅历史只读，新路径拒绝）。
PHASE_DECISION_SCHEMA = "r1d_tuning_phase_decision_v2"
#: Q0 冻结记录 schema。
FREEZE_SCHEMA = "r1d_tuning_freeze_v1"
#: 固定输入清单 schema（配置/模型闭包/物理估计）。
FIXED_INPUT_MANIFEST_SCHEMA = "r1d_tuning_fixed_input_manifest_v1"
#: 候选清单 schema（两模式 48×2 候选 payload 摘要）。
CANDIDATE_MANIFEST_SCHEMA = "r1d_tuning_candidate_manifest_v1"
#: worker 单任务输入清单 schema（与运行器 ``_build_input_manifest`` 对齐）。
_INPUT_MANIFEST_SCHEMA = "r1d_tuning_input_manifest_v1"

#: Q0 冻结必须覆盖的 7 项检查（键名冻结，生成器/运行器共同消费）。
FREEZE_CHECKS: tuple[str, ...] = (
    "regression",
    "candidate_wiring",
    "physics_consistency",
    "p0_complete",
    "evidence_integrity",
    "parallel_equivalence",
    "resume_integrity",
)

#: 冻结记录必需顶层字段；缺一即拒绝（不接受“可选字段”形态）。
FREEZE_REQUIRED_FIELDS: tuple[str, ...] = (
    "schema",
    "campaign_id",
    "status",
    "created_utc",
    "code_commit",
    "code_identity_hash",
    "protocol_hash",
    "candidate_manifest_hash",
    "input_manifest_hash",
    "p0_tasks_sha256",
    "p0_summary_sha256",
    "manifests",
    "environment",
    "run_parameters",
    "checks",
    "record_sha256",
)

#: 冻结记录中的易变字段（同内容幂等时允许不同）。
FREEZE_VOLATILE_FIELDS: tuple[str, ...] = ("created_utc", "record_sha256")

#: 允许产生阶段决策的阶段（P0 仅诊断，不写决策）。
_DECISION_PHASES: tuple[str, ...] = ("P1", "P2", "P3", "P4")
#: 合法终态 status（error/timeout 是终态，interrupted/missing 不是）。
_TERMINAL_STATUSES = frozenset({"ok", "failed", "timeout", "error"})
#: 结果行中显式表示“证据损坏”的 error_kind（invalid 优先级最高）。
_INVALID_ERROR_KINDS = frozenset(
    {"invalid", "input_integrity_error", "artifact_integrity_error"}
)
#: 决策 selected 中单个模式的候选数量上限。
_DECISION_LIMITS: dict[str, int] = {
    "P1": 4,
    "P2": 1,
    "P3": 1,
    "P4": 1,
}
#: P2/P3/P4 启动时应存在的前序决策阶段。
_PREVIOUS_PHASE: dict[str, str] = {"P2": "P1", "P3": "P2", "P4": "P3"}
#: 冻结记录中如需携带、则必须是 64 位十六进制摘要的字段。
_FREEZE_DIGEST_FIELDS: tuple[str, ...] = (
    "code_identity_hash",
    "protocol_hash",
    "candidate_manifest_hash",
    "input_manifest_hash",
    "p0_tasks_sha256",
    "p0_summary_sha256",
)
#: 冻结记录 ``manifests`` 必须恰好引用的四份文件。
_FREEZE_MANIFEST_NAMES: tuple[str, ...] = (
    "fixed_input_manifest",
    "candidate_manifest",
    "p0_tasks",
    "p0_summary",
)

#: 默认仓库根（worktree 根）。
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

#: 固定输入清单排除项：由任务/候选/运行产物承载，避免清单自我引用。
_FIXED_INPUT_EXCLUDED: tuple[str, ...] = (
    "reports/freeze.json",
    "reports/input_manifest.json",
    "reports/candidate_manifest.json",
    "results.csv",
    "journal.jsonl",
    "tasks/",
    "cases/",
    "candidates/",
    "physics/",
    "raw/",
    "decisions/",
    "manifests/",
)

#: campaign 六项固定输入（仓库相对路径字段）。
_FIXED_REPO_FILE_FIELDS: tuple[tuple[str, str], ...] = (
    ("scenario", "scenario_path"),
    ("robot_profile", "robot_profile_path"),
    ("runtime", "runtime_path"),
    ("racket", "racket_path"),
    ("task_config", "task_config_path"),
    ("robot_model", "robot_model_path"),
)
#: 启动时读取、但不在 campaign 字段里的固定配置源（V12 默认参数层）。
_LAUNCH_CONFIG_FILES: tuple[tuple[str, str], ...] = (
    ("launch_default_config", "configs/default.yaml"),
    ("launch_mpc_config", "configs/mpc.yaml"),
)
#: campaign 根目录下由物化写入的固定文件（角色 → campaign 相对路径）。
_FIXED_CAMPAIGN_FILES: tuple[tuple[str, str], ...] = (
    ("protocol", "protocol.json"),
    ("config", "config.yaml"),
)
#: worker argv 角色 → 冻结 repo_files 角色。
_ARGV_ROLE_TO_REPO_ROLE: dict[str, str] = {
    "robot_config": "robot_profile",
    "runtime_config": "runtime",
    "racket_config": "racket",
}


class GateError(ValueError):
    """阶段门禁的通用失败；调用方不得吞掉后继续晋级。"""


class PhaseNotClosedError(GateError):
    """阶段存在 missing/invalid/interrupted/unknown 记录，不能晋级。"""


class FreezeError(GateError):
    """Q0 冻结记录缺失、不完整或证据不可验证。"""


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    """返回带时区的 UTC ISO 时间字符串。"""
    return datetime.now(timezone.utc).isoformat()


def _is_sha256(value: Any) -> bool:
    """判断值是否为 64 位十六进制摘要。"""
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdefABCDEF" for character in value)


def _require_sha256(
    value: Any, *, field: str, error_type: type[GateError]
) -> str:
    """要求字段是 64 位十六进制摘要，否则抛出给定异常类型。"""
    if not _is_sha256(value):
        raise error_type(f"{field} 必须是 64 位十六进制 SHA256：{value!r}")
    return str(value)


def _require_non_empty_str(value: Any, *, field: str) -> str:
    """要求字段是非空字符串。"""
    if not isinstance(value, str) or not value.strip():
        raise GateError(f"{field} 必须是非空字符串：{value!r}")
    return value


def _require_positive_int(value: Any, *, field: str) -> int:
    """要求字段是正整数（拒绝 bool 与浮点伪装）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GateError(f"{field} 必须是正整数：{value!r}")
    return value


def _require_positive_number(value: Any, *, field: str) -> float:
    """要求字段是有限正数（int/float 均可，拒绝 bool）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(f"{field} 必须是正数：{value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise GateError(f"{field} 必须是有限正数：{value!r}")
    return number


def _jsonable(payload: Any, *, field: str) -> str:
    """用规范 JSON 序列化做一次 allow_nan=False 校验。"""
    try:
        return canonical_json(payload)
    except (TypeError, ValueError) as exc:
        raise GateError(f"{field} 不可规范 JSON 序列化：{exc}") from exc


def _json_ready(value: Any) -> Any:
    """递归把元组等容器转换为 JSON 原生结构（用于清单稳定比较）。"""
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _selected_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """计算阶段证据摘要：按 task/attempt/digest 排序后的稳定摘要。

    只纳入与证据身份相关的稳定字段，不纳入 wall-time 等易变指标；排序
    键固定为 ``(task_id, attempt_id, evidence_sha256, resolution_sha256)``，
    保证同一证据集合在重复提取时得到同一摘要。
    """
    stable: list[dict[str, Any]] = []
    for row in rows:
        stable.append(
            {
                "task_id": str(row.get("task_id") or ""),
                "attempt_id": str(row.get("attempt_id") or ""),
                "phase": str(row.get("phase") or ""),
                "mode": str(row.get("mode") or ""),
                "candidate_id": str(row.get("candidate_id") or ""),
                "case_id": str(row.get("case_id") or ""),
                "physics_condition_id": str(
                    row.get("physics_condition_id") or ""
                ),
                "status": str(row.get("status") or ""),
                "validation_status": str(row.get("validation_status") or ""),
                "diagnostic_status": str(
                    row.get("diagnostic_status") or ""
                ),
                "success": bool(row.get("success")),
                "legacy": bool(row.get("legacy")),
                "verified": bool(row.get("verified")),
                "task_payload_sha256": row.get("task_payload_sha256"),
                "evidence_sha256": row.get("evidence_sha256"),
                "evidence_npz_sha256": row.get("evidence_npz_sha256"),
                "completion_sha256": row.get("completion_sha256"),
                "resolution_sha256": row.get("resolution_sha256"),
                "input_validation_sha256": row.get("input_validation_sha256"),
            }
        )
    stable.sort(
        key=lambda item: (
            item["task_id"],
            item["attempt_id"],
            str(item["evidence_sha256"] or ""),
            str(item["resolution_sha256"] or ""),
        )
    )
    return sha256_payload(stable)


def _canonical_task_payload(tasks: Sequence[TaskSpec]) -> list[dict[str, Any]]:
    """任务清单的规范序列化（无 tasks 文件时的摘要回退）。"""
    return [task.to_dict() for task in tasks]


def _source_tasks_sha256(
    tasks: Sequence[TaskSpec], tasks_path: Path | None
) -> tuple[str, str]:
    """返回 ``(任务摘要, 摘要来源)``。

    优先使用真实任务文件摘要（运行器/生成器读取的同一份不可变清单）；
    未提供路径时退回任务对象规范序列化的摘要。两者都能被独立复核，
    但只有文件摘要与磁盘内容严格一致。
    """
    if tasks_path is not None:
        path = Path(tasks_path)
        if not path.is_file():
            raise GateError(f"任务清单不存在：{path}")
        return sha256_file(path), "tasks_file"
    return sha256_payload(_canonical_task_payload(tasks)), "tasks_payload"


def _payload_digest(payload: Mapping[str, Any], *, field: str) -> str:
    """计算排除自校验字段后的规范 JSON 摘要。"""
    body = {key: value for key, value in payload.items() if key != field}
    try:
        return sha256_payload(body)
    except (TypeError, ValueError) as exc:
        raise GateError(f"决策/冻结记录不可规范序列化：{exc}") from exc


def _existing_same(
    path: Path,
    payload: Mapping[str, Any],
    *,
    volatile: frozenset[str] = frozenset(),
) -> bool:
    """判断已存在文件是否与待写内容语义一致（排除时间戳等易变字段）。

    幂等语义：同一份证据与选择重复写入时，只允许易变字段不同；其余业务
    字段必须完全一致。任何其它差异都视为篡改或语义变化，由调用方拒绝
    覆盖。

    Args:
        path: 已存在的记录路径。
        payload: 本次准备写入的记录。
        volatile: 允许随重复写入变化的字段名集合。

    Returns:
        业务字段是否一致。

    Raises:
        GateError: 已存在文件损坏或不可规范比较。
    """
    try:
        existing = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise GateError(f"已存在的记录损坏，不能覆盖：{path}：{exc}") from exc
    if not isinstance(existing, Mapping):
        raise GateError(f"已存在的记录顶层不是对象：{path}")
    try:
        existing_body = {
            key: value
            for key, value in dict(existing).items()
            if key not in volatile
        }
        payload_body = {
            key: value
            for key, value in dict(payload).items()
            if key not in volatile
        }
        return canonical_json(existing_body) == canonical_json(payload_body)
    except (TypeError, ValueError) as exc:
        raise GateError(f"已存在的记录不可规范比较：{path}：{exc}") from exc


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
    # 历史数据与未验证行永远不能闭合阶段。
    legacy = bool(row.get("legacy")) or (
        str(row.get("schema_version") or "")
        not in ("", TASK_SCHEMA_VERSION_V2)
        and task.schema_version != TASK_SCHEMA_VERSION_V2
    )
    if legacy or task.schema_version != TASK_SCHEMA_VERSION_V2:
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


# ---------------------------------------------------------------------------
# 2) 阶段决策 v2
# ---------------------------------------------------------------------------


def _candidate_meta_entry(
    candidate_meta: Mapping[str, Any] | None,
    *,
    mode: str,
    candidate_id: str,
) -> Mapping[str, Any] | None:
    """在候选元数据中按候选 id 查找条目（兼容扁平/按 mode 嵌套两种形态）。"""
    if candidate_meta is None:
        return None
    direct = candidate_meta.get(candidate_id)
    if isinstance(direct, Mapping):
        return direct
    nested = candidate_meta.get(mode)
    if isinstance(nested, Mapping):
        value = nested.get(candidate_id)
        if isinstance(value, Mapping):
            return value
    return None


def _validate_selected(
    selected: Mapping[str, Any],
    *,
    phase: str,
    tasks: Sequence[TaskSpec] | None = None,
    candidate_meta: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """校验 mode→候选列表的数量、类型、任务归属与 baseline 禁令。

    Args:
        selected: ``mode → [candidate_id, ...]`` 映射；空列表表示该 mode 停止。
        phase: 该选择所属阶段（决定数量上限）。
        tasks: 可选计划任务；提供时校验候选确实属于该 mode 的计划任务。
        candidate_meta: 可选候选元数据；提供时拒绝 P1 选择 baseline 候选。

    Returns:
        规范化后的 ``mode → [candidate_id, ...]``。

    Raises:
        GateError: 类型/重复/超量/归属/baseline 不合法。
    """
    if not isinstance(selected, Mapping) or not selected:
        raise GateError("selected 必须是非空的 mode→候选列表映射")
    normalized: dict[str, list[str]] = {}
    tasks_by_mode: dict[str, set[str]] = {}
    for task in tasks or ():
        tasks_by_mode.setdefault(task.mode, set()).add(task.candidate_id)
    limit = _DECISION_LIMITS[phase]
    for mode, candidate_ids in selected.items():
        mode_name = str(mode)
        if mode_name not in MODES:
            raise GateError(f"selected 含未知 mode：{mode_name!r}")
        if isinstance(candidate_ids, str) or not isinstance(
            candidate_ids, Sequence
        ):
            raise GateError(
                f"selected[{mode_name!r}] 必须是候选 id 列表："
                f"{candidate_ids!r}"
            )
        values: list[str] = []
        for candidate_id in candidate_ids:
            if not isinstance(candidate_id, str) or not candidate_id:
                raise GateError(
                    f"selected[{mode_name!r}] 含非字符串候选 id："
                    f"{candidate_id!r}"
                )
            if candidate_id in values:
                raise GateError(
                    f"selected[{mode_name!r}] 出现重复候选：{candidate_id!r}"
                )
            values.append(candidate_id)
        if len(values) > limit:
            raise GateError(
                f"{phase} 的 {mode_name!r} 最多选择 {limit} 个候选，"
                f"实际 {len(values)} 个"
            )
        allowed = tasks_by_mode.get(mode_name, set())
        if tasks is not None and not allowed and values:
            raise GateError(
                f"selected[{mode_name!r}] 含候选，但该 mode 没有计划任务"
            )
        for candidate_id in values:
            if tasks is not None and candidate_id not in allowed:
                raise GateError(
                    f"{phase} 选择的候选不在该 mode 计划任务中："
                    f"{mode_name}/{candidate_id}"
                )
            if phase == "P1":
                meta = _candidate_meta_entry(
                    candidate_meta,
                    mode=mode_name,
                    candidate_id=candidate_id,
                )
                if meta is not None and bool(meta.get("is_baseline")):
                    raise GateError(
                        f"P1 不能选择 baseline 候选晋级：{candidate_id!r}"
                    )
        normalized[mode_name] = values
    return normalized


def write_phase_decision(
    path: Path,
    *,
    campaign_id: str,
    phase: str,
    tasks: Sequence[TaskSpec],
    rows: Sequence[Mapping[str, Any]],
    selected: Mapping[str, Sequence[str]],
    evidence: Mapping[str, Any] | None = None,
    tasks_path: Path | None = None,
    candidate_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """写阶段决策 v2；只有阶段闭合且选择合法时才允许写入。

    Args:
        path: 决策文件路径（约定 ``<campaign_root>/decisions/{phase}.json``）。
        campaign_id: 期望 campaign id，必须与任务一致。
        phase: 决策阶段（P1–P4）。
        tasks: 本阶段计划任务。
        rows: 本阶段**全部**规范结果行（可含同一任务多条 attempt）；证据
            摘要按 :func:`_selected_digest` 排序后再次 hash 写入。
        selected: ``mode → [candidate_id, ...]``；空列表表示该模式停止，
            绝不自动补 baseline。
        evidence: 可选附加证据映射（原样写入并参与 payload hash）。
        tasks_path: 可选真实任务清单路径；提供时用文件摘要，否则用任务
            对象规范摘要。
        candidate_meta: 可选候选元数据（用于拒绝 P1 选 baseline）。

    Returns:
        实际写入（或幂等复用）的决策 payload。

    Raises:
        PhaseNotClosedError: 阶段未闭合。
        GateError: campaign/phase 不符、选择非法或文件内容冲突。
    """
    if phase not in _DECISION_PHASES:
        raise GateError(f"阶段 {phase!r} 不产生选参决策（仅 P1–P4）")
    campaign = _require_non_empty_str(campaign_id, field="campaign_id")
    status = phase_completion_status(tasks, rows)
    if status["campaign_id"] != campaign:
        raise GateError(
            f"决策 campaign_id 与任务不一致：{campaign!r} != "
            f"{status['campaign_id']!r}"
        )
    if status["phase"] != phase:
        raise GateError(
            f"决策 phase 与任务不一致：{phase!r} != {status['phase']!r}"
        )
    if not status["phase_closed"]:
        raise PhaseNotClosedError(
            "阶段未闭合，不能写决策：" + "；".join(status["reasons"])
        )
    normalized = _validate_selected(
        selected,
        phase=phase,
        tasks=tasks,
        candidate_meta=candidate_meta,
    )
    tasks_digest, digest_source = _source_tasks_sha256(tasks, tasks_path)
    payload: dict[str, Any] = {
        "schema": PHASE_DECISION_SCHEMA,
        "campaign_id": campaign,
        "phase": phase,
        "phase_closed": True,
        "source_tasks_sha256": tasks_digest,
        # 证据摘要 = 稳定行摘要的再次 hash；评审可重算同一表达式。
        "source_evidence_sha256": sha256_payload(_selected_digest(rows)),
        "selected": {
            mode: list(normalized[mode]) for mode in sorted(normalized)
        },
        "tasks_digest_source": digest_source,
        "planned_tasks": status["planned_tasks"],
        "terminal_tasks": status["terminal_tasks"],
        "generated_utc": _utc_now(),
    }
    if evidence is not None:
        if not isinstance(evidence, Mapping):
            raise GateError("evidence 必须是映射")
        payload["evidence"] = dict(evidence)
    _jsonable(payload, field="phase_decision")
    payload["decision_payload_sha256"] = _payload_digest(
        payload, field="decision_payload_sha256"
    )
    path = Path(path)
    if path.exists():
        # 重复提取/重跑时允许时间戳与自校验 hash 变化，但业务内容必须一致；
        # 复用前再用完整校验证实旧文件自洽，避免“半篡改+同语义”被放过。
        if _existing_same(
            path,
            payload,
            volatile=frozenset({"generated_utc", "decision_payload_sha256"}),
        ):
            validate_phase_decision(
                path,
                campaign_id=campaign,
                source_phase=phase,
                source_tasks_sha256=tasks_digest,
                source_tasks=tasks,
                source_rows=rows,
                candidate_meta=candidate_meta,
                require_source_verification=True,
            )
            return dict(load_json(path))
        raise GateError(
            f"决策文件已存在且内容不同，拒绝覆盖不可变历史：{path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload)
    return payload


def _validate_source_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    campaign_id: str,
    phase: str,
) -> None:
    """校验参与证据重算的规范行形态（映射、task_id、阶段/campaign 一致）。"""
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise GateError(
                f"source_rows 第 {position} 条不是映射：{type(row).__name__}"
            )
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise GateError(f"source_rows 第 {position} 条缺少合法 task_id")
        row_phase = row.get("phase")
        if row_phase is not None and str(row_phase) != phase:
            raise GateError(
                f"source_rows 第 {position} 条 phase={row_phase!r} "
                f"不是前序阶段 {phase!r}"
            )
        row_campaign = row.get("campaign_id")
        if row_campaign is not None and str(row_campaign) != campaign_id:
            raise GateError(
                f"source_rows 第 {position} 条 campaign_id={row_campaign!r} "
                f"与决策不一致"
            )


def validate_phase_decision(
    path: Path,
    *,
    campaign_id: str,
    source_phase: str,
    source_tasks_sha256: str | None = None,
    source_tasks: Sequence[TaskSpec] | None = None,
    source_rows: Sequence[Mapping[str, Any]] | None = None,
    candidate_meta: Mapping[str, Any] | None = None,
    require_source_verification: bool = False,
) -> dict[str, Any]:
    """真实读取并校验阶段决策 v2；任何不合法都抛 :class:`GateError`。

    校验项：文件存在、schema、campaign、阶段一致、``phase_closed is True``、
    ``selected`` 类型/数量/重复/归属、两份 64 位摘要、payload 自校验 hash、
    evidence 结构；旧 v1 决策直接拒绝。R1-A 起支持真实源核验：

    - 提供 ``source_tasks`` 时按 ``sha256_payload([t.to_dict(), ...])``
      重算任务摘要；提供 ``source_tasks_sha256`` 时代表任务 JSONL 文件摘要；
      两者同时提供时记录值命中任一候选即通过（写决策传 ``tasks_path`` 时
      记录的是文件摘要，二者不可互推，故按合同 §2.4“任一匹配即可”）；
    - 提供 ``source_rows`` 时按 ``sha256_payload(_selected_digest(rows))``
      重算证据摘要，不一致即认为前序证据被篡改；
    - 提供 ``candidate_meta`` 时校验 selected 属于前序任务该 mode 的候选，
      且 P1 不得选 baseline；
    - **同时提供** ``source_tasks`` 与 ``source_rows`` 时（严格消费者），
      在摘要重算之外还会调用 :func:`phase_completion_status` 用真实任务与
      规范行重建前序阶段状态，要求重算 ``campaign_id``/``phase`` 与决策一致
      且 ``phase_closed is True``；空行、缺行、unknown/invalid/interrupted/
      legacy/unverified/unexpected/duplicate、跨阶段/跨 campaign 行一律
      拒绝（R2-03）；
    - ``require_source_verification=True`` 要求同时提供任务与行来源。

    Args:
        path: 决策文件路径。
        campaign_id: 期望 campaign id。
        source_phase: 该决策对应的阶段（P1–P4）。
        source_tasks_sha256: 可选，期望的任务清单摘要（文件摘要）。
        source_tasks: 可选，前序阶段任务对象；用于重算任务摘要并核归属。
        source_rows: 可选，前序阶段全部规范行；用于重算证据摘要。
        candidate_meta: 可选候选元数据（P1 baseline 禁令/归属校验）。
        require_source_verification: 是否强制提供任务与行来源真实重算。

    Returns:
        校验通过的决策 payload（dict）。

    Raises:
        GateError: 任一校验失败。
    """
    path = Path(path)
    if not path.is_file():
        raise GateError(f"阶段决策文件不存在：{path}")
    try:
        payload = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise GateError(f"阶段决策文件损坏：{path}：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise GateError(f"阶段决策顶层必须是对象：{path}")
    payload = dict(payload)
    if source_phase not in _DECISION_PHASES:
        raise GateError(f"source_phase 非法：{source_phase!r}")
    if payload.get("schema") != PHASE_DECISION_SCHEMA:
        raise GateError(
            f"阶段决策 schema 不受支持（旧 v1 决策拒绝）："
            f"{payload.get('schema')!r}"
        )
    expected_campaign = _require_non_empty_str(
        campaign_id, field="campaign_id"
    )
    if payload.get("campaign_id") != expected_campaign:
        raise GateError(
            f"决策 campaign_id 不一致：{payload.get('campaign_id')!r} != "
            f"{expected_campaign!r}"
        )
    if payload.get("phase") != source_phase:
        raise GateError(
            f"决策 phase 不一致：{payload.get('phase')!r} != {source_phase!r}"
        )
    if payload.get("phase_closed") is not True:
        raise GateError("阶段决策的 phase_closed 必须为 True")
    selected = payload.get("selected")
    if not isinstance(selected, Mapping):
        raise GateError("阶段决策缺少 selected 映射")
    source_task_list = list(source_tasks) if source_tasks is not None else None
    _validate_selected(
        selected,
        phase=source_phase,
        tasks=source_task_list,
        candidate_meta=candidate_meta,
    )
    recorded_tasks = _require_sha256(
        payload.get("source_tasks_sha256"),
        field="source_tasks_sha256",
        error_type=GateError,
    )
    # 任务摘要有两种合法口径：写决策时传 ``tasks_path`` 记录的是任务 JSONL
    # 文件摘要（``sha256_file``），不传则记录任务对象的规范载荷摘要
    # （``sha256_payload([t.to_dict(), ...])``）。两者无法互相推导，因此按
    # 合同 §2.4 采用“任一提供的引用匹配即可”的宽松规则：同时提供时记录值
    # 命中任一候选即视为已核验，避免生产路径（写文件摘要、校验传任务对象）
    # 被误判为篡改。
    canonical_tasks: str | None = None
    if source_tasks is not None:
        canonical_tasks = sha256_payload(
            _canonical_task_payload(source_tasks)
        )
    expected_task_digests = {
        digest
        for digest in (canonical_tasks, source_tasks_sha256)
        if digest is not None
    }
    tasks_verified = False
    if expected_task_digests:
        tasks_verified = recorded_tasks in expected_task_digests
        if not tasks_verified:
            raise GateError(
                "决策记录的任务摘要与前序任务清单不一致（可能被篡改）："
                f"{recorded_tasks!r} 不在 {sorted(expected_task_digests)!r} 中"
            )
    recorded_evidence = _require_sha256(
        payload.get("source_evidence_sha256"),
        field="source_evidence_sha256",
        error_type=GateError,
    )
    evidence_verified = False
    if source_rows is not None:
        source_row_list = list(source_rows)
        _validate_source_rows(
            source_row_list,
            campaign_id=expected_campaign,
            phase=source_phase,
        )
        computed_evidence = sha256_payload(_selected_digest(source_row_list))
        if computed_evidence != recorded_evidence:
            raise GateError(
                "决策 source_evidence_sha256 与提供的规范行重算不一致"
                "（前序证据可能被篡改）"
            )
        evidence_verified = True
    # R2-03：严格消费者同时提供真实任务与规范行时，摘要相等还不够——必须
    # 用同一套闭包规则重建前序阶段状态，拒绝“空行 / 缺行 / unknown /
    # invalid / 跨阶段行 + 重新签名的摘要”这种自洽伪造。非严格历史只读路径
    # （未提供 rows）保持兼容，只做摘要核验。
    if source_tasks is not None and source_rows is not None:
        closure = phase_completion_status(
            list(source_tasks), list(source_rows)
        )
        closure_campaign = closure.get("campaign_id")
        if closure_campaign != expected_campaign:
            raise GateError(
                "前序任务清单与规范行重算的 campaign_id 与决策期望不一致："
                f"{closure_campaign!r} != {expected_campaign!r}"
            )
        closure_phase = closure.get("phase")
        if closure_phase != source_phase:
            raise GateError(
                "前序任务清单与规范行重算的 phase 与决策阶段不一致："
                f"{closure_phase!r} != {source_phase!r}"
            )
        if closure.get("phase_closed") is not True:
            reasons = [
                str(reason) for reason in closure.get("reasons") or ()
            ]
            raise GateError(
                "前序任务清单与规范行重算后阶段未闭合，不能消费决策："
                f"phase={source_phase} campaign={expected_campaign} "
                f"planned={closure.get('planned_tasks')} "
                f"terminal={closure.get('terminal_tasks')} "
                f"missing={closure.get('missing_task_ids')} "
                f"invalid={closure.get('invalid_task_ids')} "
                f"unknown={closure.get('unknown_task_ids')} "
                f"interrupted={closure.get('interrupted_task_ids')} "
                f"duplicate={closure.get('duplicate_task_ids')} "
                f"unexpected={closure.get('unexpected_task_ids')} "
                f"legacy={closure.get('legacy_task_ids')} "
                f"unverified={closure.get('unverified_task_ids')}"
                f"（{'；'.join(reasons[:8])}）"
            )
    if require_source_verification:
        if not tasks_verified:
            raise GateError(
                "require_source_verification=True 需要 source_tasks 或 "
                "source_tasks_sha256 重算前序任务摘要"
            )
        if not evidence_verified:
            raise GateError(
                "require_source_verification=True 需要 source_rows 重算前序"
                "证据摘要"
            )
    if evidence := payload.get("evidence"):
        if not isinstance(evidence, Mapping):
            raise GateError("阶段决策 evidence 必须是映射")
        _jsonable(evidence, field="phase_decision.evidence")
    recorded = _require_sha256(
        payload.get("decision_payload_sha256"),
        field="decision_payload_sha256",
        error_type=GateError,
    )
    computed = _payload_digest(payload, field="decision_payload_sha256")
    if recorded != computed:
        raise GateError(
            "阶段决策 decision_payload_sha256 与内容不一致（可能被篡改）"
        )
    if not isinstance(payload.get("generated_utc"), str) or not payload.get(
        "generated_utc"
    ):
        raise GateError("阶段决策缺少 generated_utc")
    return payload


# ---------------------------------------------------------------------------
# 3) Q0 固定输入 / 候选清单
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str:
    """返回已安装 Python 包版本；未安装时返回 ``"not-installed"``。"""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "not-installed"


def installed_environment() -> dict[str, str]:
    """采集冻结所需的解释器环境（不 import MuJoCo）。

    Returns:
        ``{"python_version","numpy_version","platform","mujoco_version"}``。
    """
    return {
        "python_version": platform.python_version(),
        "numpy_version": _package_version("numpy"),
        "platform": platform.platform(),
        "mujoco_version": _package_version("mujoco"),
    }


_ENVIRONMENT_FIELDS: tuple[str, ...] = (
    "python_version",
    "numpy_version",
    "platform",
    "mujoco_version",
)


def _repo_relative_path(raw: Any, *, field: str) -> PurePosixPath:
    """把仓库相对路径规范化为 ``PurePosixPath`` 并禁止绝对/越界。"""
    if not isinstance(raw, str) or not raw.strip():
        raise FreezeError(f"{field} 必须是非空仓库相对路径：{raw!r}")
    posix = PurePosixPath(raw.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise FreezeError(
            f"{field} 必须是仓库内相对路径（不允许绝对/..）：{raw!r}"
        )
    return posix


def _repo_file_entry(
    role: str, relative: PurePosixPath, *, repo_root: Path
) -> dict[str, Any]:
    """构造仓库文件条目（role/path/sha256/size）。"""
    path = Path(repo_root) / Path(*relative.parts)
    if not path.is_file():
        raise FreezeError(f"固定输入文件不存在（{role}）：{path}")
    return {
        "role": role,
        "path": relative.as_posix(),
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }


def _campaign_physics_files(
    campaign: Any, *, repo_root: Path
) -> dict[str, Path]:
    """按 ``cases._physics_files`` 同一口径返回六项物理输入文件路径。"""
    paths: dict[str, Path] = {}
    for role, field in _FIXED_REPO_FILE_FIELDS:
        raw = getattr(campaign, field, None)
        relative = _repo_relative_path(raw, field=f"campaign.{field}")
        paths[role] = Path(repo_root) / Path(*relative.parts)
    return paths


def _collect_model_dependency(
    campaign: Any, *, repo_root: Path
) -> list[dict[str, Any]]:
    """收集模型完整依赖闭包（include/mesh/texture），排序去重。"""
    from src.robot.model_assets.dependencies import (
        collect_model_file_dependencies,
    )

    raw_model = getattr(campaign, "robot_model_path", None)
    relative = _repo_relative_path(
        raw_model, field="campaign.robot_model_path"
    )
    model_path = Path(repo_root) / Path(*relative.parts)
    if not model_path.is_file():
        raise FreezeError(f"模型文件不存在：{model_path}")
    try:
        entries, missing = collect_model_file_dependencies(model_path)
    except (OSError, ValueError, TypeError) as exc:
        raise FreezeError(f"收集模型依赖失败：{exc}") from exc
    if missing:
        raise FreezeError(
            "模型依赖存在缺失项，禁止冻结不完整闭包："
            f"{list(missing)[:10]}（共 {len(missing)} 项）"
        )
    dependencies: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise FreezeError("模型依赖条目必须是映射")
        role = str(entry.get("role") or "")
        relative_path = str(entry.get("relative_path") or "")
        digest = entry.get("sha256")
        size = entry.get("size")
        if not role or not relative_path:
            raise FreezeError(f"模型依赖条目缺少 role/relative_path：{entry!r}")
        if not _is_sha256(digest):
            raise FreezeError(
                f"模型依赖摘要非法：{relative_path}：{digest!r}"
            )
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise FreezeError(f"模型依赖 size 非法：{relative_path}：{size!r}")
        key = (role, relative_path)
        if key in seen:
            continue
        seen.add(key)
        dependencies.append(
            {
                "role": role,
                "relative_path": relative_path,
                "sha256": str(digest).lower(),
                "size": size,
            }
        )
    dependencies.sort(key=lambda item: (item["relative_path"], item["role"]))
    return dependencies


def _campaign_files(campaign_root: Path | None) -> list[dict[str, Any]]:
    """构造 campaign 物化固定文件条目（protocol.json/config.yaml）。"""
    if campaign_root is None:
        raise FreezeError(
            "构建固定输入清单需要 campaign_root 以哈希 protocol.json/"
            "config.yaml"
        )
    root = Path(campaign_root)
    entries: list[dict[str, Any]] = []
    for role, name in _FIXED_CAMPAIGN_FILES:
        path = root / name
        if not path.is_file():
            raise FreezeError(f"campaign 固定文件缺失：{path}")
        entries.append(
            {
                "role": role,
                "path": name,
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
            }
        )
    return entries


def _manifest_entry(
    entry: Mapping[str, Any],
    *,
    field: str,
    path_key: str,
) -> dict[str, Any]:
    """校验并规范化单个清单条目（role/path|relative_path/sha256/size）。"""
    expected_keys = {"role", path_key, "sha256", "size"}
    if set(entry) != expected_keys:
        raise FreezeError(
            f"{field} 条目字段必须恰好为 {sorted(expected_keys)}："
            f"{sorted(entry)}"
        )
    role = entry.get("role")
    if not isinstance(role, str) or not role:
        raise FreezeError(f"{field} 条目缺少 role：{entry!r}")
    raw_path = entry.get(path_key)
    if not isinstance(raw_path, str) or not raw_path:
        raise FreezeError(f"{field} 条目缺少 {path_key}：{entry!r}")
    digest = _require_sha256(
        entry.get("sha256"),
        field=f"{field}.sha256",
        error_type=FreezeError,
    )
    size = entry.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise FreezeError(f"{field} 条目 size 非法：{entry!r}")
    return {
        "role": role,
        path_key: raw_path,
        "sha256": digest.lower(),
        "size": size,
    }


def _validate_fixed_manifest(manifest: Any) -> None:
    """校验固定输入清单结构与排除项（不核当前仓库，只核形状）。"""
    if not isinstance(manifest, Mapping):
        raise FreezeError("固定输入清单必须是映射")
    body = {key: value for key, value in manifest.items()
            if key != "content_sha256"}
    if body.get("schema") != FIXED_INPUT_MANIFEST_SCHEMA:
        raise FreezeError(
            f"固定输入清单 schema 不受支持：{body.get('schema')!r}"
        )
    _require_non_empty_str(
        body.get("campaign_id"), field="fixed_input_manifest.campaign_id"
    )
    _require_sha256(
        body.get("design_hash"),
        field="fixed_input_manifest.design_hash",
        error_type=FreezeError,
    )
    _require_sha256(
        body.get("evaluation_protocol_hash"),
        field="fixed_input_manifest.evaluation_protocol_hash",
        error_type=FreezeError,
    )
    _require_sha256(
        body.get("physics_model_hash"),
        field="fixed_input_manifest.physics_model_hash",
        error_type=FreezeError,
    )
    if not isinstance(body.get("physics_estimates"), Mapping):
        raise FreezeError("固定输入清单 physics_estimates 必须是映射")
    excluded = body.get("excluded")
    if not isinstance(excluded, list) or excluded != list(
        _FIXED_INPUT_EXCLUDED
    ):
        raise FreezeError(
            "固定输入清单 excluded 与冻结排除项不一致：" f"{excluded!r}"
        )
    for field, path_key in (
        ("repo_files", "path"),
        ("campaign_files", "path"),
        ("model_dependency", "relative_path"),
    ):
        entries = body.get(field)
        if not isinstance(entries, list):
            raise FreezeError(f"固定输入清单 {field} 必须是列表")
        seen: set[tuple[str, str]] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise FreezeError(f"固定输入清单 {field} 条目必须是映射")
            normalized = _manifest_entry(
                entry, field=field, path_key=path_key
            )
            key = (
                normalized["role"],
                normalized[path_key],
            )
            if key in seen:
                raise FreezeError(
                    f"固定输入清单 {field} 出现重复条目：{key}"
                )
            seen.add(key)


def build_fixed_input_manifest(
    campaign: Any,
    *,
    repo_root: Path = _DEFAULT_REPO_ROOT,
    campaign_root: Path | None = None,
) -> dict[str, Any]:
    """构建 Q0 固定输入清单（不含任何运行/结果产物）。

    内容：

    - ``repo_files``：campaign 六项固定输入（scenario/robot_profile/
      runtime/racket/task_config/robot_model）+ 启动固定配置源
      ``configs/default.yaml``/``configs/mpc.yaml``；
    - ``model_dependency``：:func:`collect_model_file_dependencies` 的完整
      include/mesh/texture 闭包（排序去重）；
    - ``physics_estimates`` / ``physics_model_hash``：与
      :func:`compute_physics_model_hash` 同口径（六项顶层文件，不包含
      模型 include/mesh 闭包，后者由 ``model_dependency`` 逐条承载）；
    - ``campaign_files``：物化写入的 ``protocol.json`` / ``config.yaml``；
    - ``excluded``：由任务/候选/运行产物承载的路径，避免清单自我引用。

    Args:
        campaign: 真实 ``CampaignConfig``。
        repo_root: 仓库根目录（worktree 根）。
        campaign_root: campaign 根目录；哈希 campaign 固定文件时需要。

    Returns:
        规范 JSON 可序列化的固定输入清单。

    Raises:
        FreezeError: 任一固定文件缺失、模型闭包不完整或路径越界。
    """
    repo = Path(repo_root)
    campaign_id = _require_non_empty_str(
        getattr(campaign, "campaign_id", None),
        field="campaign.campaign_id",
    )
    design_hash = _require_sha256(
        getattr(campaign, "design_hash", None),
        field="campaign.design_hash",
        error_type=FreezeError,
    )
    protocol = getattr(campaign, "evaluation_protocol", None)
    protocol_hash = getattr(protocol, "hash", None)
    if not _is_sha256(protocol_hash):
        raise FreezeError("campaign.evaluation_protocol 缺少合法 hash")
    repo_files: list[dict[str, Any]] = []
    for role, field in _FIXED_REPO_FILE_FIELDS:
        raw = getattr(campaign, field, None)
        relative = _repo_relative_path(raw, field=f"campaign.{field}")
        repo_files.append(
            _repo_file_entry(role, relative, repo_root=repo)
        )
    for role, raw_path in _LAUNCH_CONFIG_FILES:
        relative = _repo_relative_path(
            raw_path, field=f"启动配置源 {raw_path}"
        )
        repo_files.append(
            _repo_file_entry(role, relative, repo_root=repo)
        )
    physics_files = _campaign_physics_files(campaign, repo_root=repo)
    missing = [
        role for role, path in physics_files.items() if not path.is_file()
    ]
    if missing:
        raise FreezeError(f"物理输入文件缺失：{missing}")
    estimates = _json_ready(getattr(campaign, "physics_estimates", None))
    if not isinstance(estimates, dict):
        raise FreezeError("campaign.physics_estimates 必须是映射")
    try:
        physics_model_hash = compute_physics_model_hash(
            file_paths=physics_files, estimates=estimates
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise FreezeError(f"计算 physics_model_hash 失败：{exc}") from exc
    manifest = {
        "schema": FIXED_INPUT_MANIFEST_SCHEMA,
        "campaign_id": campaign_id,
        "design_hash": str(design_hash).lower(),
        "evaluation_protocol_hash": str(protocol_hash).lower(),
        "repo_files": repo_files,
        "model_dependency": _collect_model_dependency(
            campaign, repo_root=repo
        ),
        "physics_estimates": estimates,
        "physics_model_hash": physics_model_hash,
        "campaign_files": _campaign_files(campaign_root),
        "excluded": list(_FIXED_INPUT_EXCLUDED),
    }
    _validate_fixed_manifest(manifest)
    _jsonable(manifest, field="fixed_input_manifest")
    return manifest


def _manifest_body(
    manifest: Any, *, schema: str, field: str
) -> dict[str, Any]:
    """校验清单 schema 并返回去掉 ``content_sha256`` 的普通副本。"""
    if not isinstance(manifest, Mapping):
        raise FreezeError(f"{field} 必须是映射")
    body = {
        key: value for key, value in manifest.items()
        if key != "content_sha256"
    }
    if body.get("schema") != schema:
        raise FreezeError(
            f"{field} schema 不受支持：{body.get('schema')!r}"
        )
    _jsonable(body, field=field)
    return dict(body)


def _save_manifest(
    path: Path,
    manifest: Any,
    *,
    schema: str,
    field: str,
) -> dict[str, Any]:
    """原子写清单文件；同内容幂等、不同内容拒绝，返回带摘要副本。"""
    body = _manifest_body(manifest, schema=schema, field=field)
    path = Path(path)
    if path.exists():
        try:
            existing = load_json(path)
        except (OSError, ValueError, TypeError) as exc:
            raise FreezeError(f"{field} 文件损坏，不能覆盖：{path}") from exc
        if not isinstance(existing, Mapping):
            raise FreezeError(f"{field} 文件顶层不是对象：{path}")
        if sha256_payload(dict(existing)) != sha256_payload(body):
            raise FreezeError(
                f"{field} 文件已存在且内容不同，拒绝覆盖不可变历史：{path}"
            )
        return {**dict(existing), "content_sha256": sha256_payload(body)}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)
    return {**body, "content_sha256": sha256_payload(body)}


def save_fixed_input_manifest(path: Path, manifest: Any) -> dict[str, Any]:
    """保存固定输入清单（原子写、同内容幂等），返回带摘要副本。"""
    return _save_manifest(
        path,
        manifest,
        schema=FIXED_INPUT_MANIFEST_SCHEMA,
        field="fixed_input_manifest",
    )


def save_candidate_manifest(path: Path, manifest: Any) -> dict[str, Any]:
    """保存候选清单（原子写、同内容幂等），返回带摘要副本。"""
    return _save_manifest(
        path,
        manifest,
        schema=CANDIDATE_MANIFEST_SCHEMA,
        field="candidate_manifest",
    )


def _candidate_manifest_modes(
    manifest: Any, *, campaign: Any = None
) -> dict[str, list[dict[str, Any]]]:
    """校验候选清单结构并返回 ``mode → 规范化条目列表``。

    校验：schema/campaign_id、两模式键、每模式候选唯一、条目字段恰好
    ``candidate_id/ordinal/is_baseline/payload_sha256``、恰好一个 baseline
    （ordinal==0）、``count_per_mode`` 与条目数一致、以及 campaign 声明的
    每模式候选数一致、``candidates_sha256`` 自洽。
    """
    body = _manifest_body(
        manifest,
        schema=CANDIDATE_MANIFEST_SCHEMA,
        field="candidate_manifest",
    )
    _require_non_empty_str(
        body.get("campaign_id"),
        field="candidate_manifest.campaign_id",
    )
    generator_version = body.get("generator_version")
    if not isinstance(generator_version, str) or not generator_version:
        raise FreezeError("candidate_manifest.generator_version 必须是字符串")
    modes_payload = body.get("modes")
    if not isinstance(modes_payload, Mapping) or set(modes_payload) != set(
        MODES
    ):
        raise FreezeError(
            "候选清单 modes 键必须恰好是两个模式："
            f"{sorted(modes_payload)}"
        )
    counts = body.get("count_per_mode")
    if not isinstance(counts, Mapping) or set(counts) != set(MODES):
        raise FreezeError("候选清单 count_per_mode 键必须恰好是两个模式")
    if campaign is not None:
        generator = getattr(campaign, "candidate_generator", None) or {}
        expected = int(generator.get("count_per_mode", 48))
    else:
        expected = None
    normalized: dict[str, list[dict[str, Any]]] = {}
    flat: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for mode in MODES:
        entries = modes_payload[mode]
        if isinstance(entries, str) or not isinstance(entries, Sequence):
            raise FreezeError(f"候选清单 modes[{mode!r}] 必须是列表")
        normalized_mode: list[dict[str, Any]] = []
        baselines = 0
        for position, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise FreezeError(
                    f"候选清单 modes[{mode!r}][{position}] 必须是映射"
                )
            expected_keys = {
                "candidate_id",
                "ordinal",
                "is_baseline",
                "payload_sha256",
            }
            if set(entry) != expected_keys:
                raise FreezeError(
                    f"候选清单条目字段必须恰好为 {sorted(expected_keys)}："
                    f"{sorted(entry)}"
                )
            candidate_id = entry.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise FreezeError("候选清单条目缺少合法 candidate_id")
            if candidate_id in seen_ids:
                raise FreezeError(f"候选清单出现重复 candidate_id：{candidate_id}")
            seen_ids.add(candidate_id)
            ordinal = entry.get("ordinal")
            if isinstance(ordinal, bool) or not isinstance(ordinal, int):
                raise FreezeError(f"候选序号必须是整数：{entry!r}")
            if ordinal < 0:
                raise FreezeError(f"候选序号不能为负：{entry!r}")
            is_baseline = entry.get("is_baseline")
            if not isinstance(is_baseline, bool):
                raise FreezeError(f"候选 is_baseline 必须是布尔：{entry!r}")
            payload_sha = _require_sha256(
                entry.get("payload_sha256"),
                field=f"candidate_manifest.{candidate_id}.payload_sha256",
                error_type=FreezeError,
            )
            if is_baseline:
                baselines += 1
                if ordinal != 0:
                    raise FreezeError(
                        f"baseline 候选序号必须为 0：{candidate_id}"
                    )
            normalized_mode.append(
                {
                    "candidate_id": candidate_id,
                    "ordinal": ordinal,
                    "is_baseline": is_baseline,
                    "payload_sha256": str(payload_sha).lower(),
                }
            )
        if baselines != 1:
            raise FreezeError(
                f"候选清单 {mode!r} 必须恰好一个 baseline，实际 {baselines}"
            )
        if expected is not None and len(normalized_mode) != expected:
            raise FreezeError(
                f"候选清单 {mode!r} 应有 {expected} 个候选，"
                f"实际 {len(normalized_mode)} 个"
            )
        count_value = counts[mode]
        if isinstance(count_value, bool) or not isinstance(count_value, int):
            raise FreezeError(f"候选清单 count_per_mode[{mode!r}] 必须是整数")
        if count_value != len(normalized_mode):
            raise FreezeError(
                f"候选清单 count_per_mode[{mode!r}] 与条目数不一致："
                f"{count_value} != {len(normalized_mode)}"
            )
        normalized[mode] = normalized_mode
        flat.extend({"mode": mode, **item} for item in normalized_mode)
    recorded = _require_sha256(
        body.get("candidates_sha256"),
        field="candidate_manifest.candidates_sha256",
        error_type=FreezeError,
    )
    if str(recorded).lower() != sha256_payload(flat):
        raise FreezeError(
            "候选清单 candidates_sha256 与排序后条目不一致（可能被篡改）"
        )
    return normalized


def build_candidate_manifest(campaign: Any) -> dict[str, Any]:
    """构建候选清单：每模式 48 个候选按 ``candidate_id`` 排序。

    本函数延迟导入 ``scripts.exp.r1d_tuning_candidates``（候选生成器的
    唯一实现；``cases`` 只保留同对象 facade），使用真实
    ``generate_candidates`` 生成候选，保证清单与运行器实际展开的候选
    完全一致。延迟导入只用于避免 import 期依赖环，不掩盖真实依赖方向：
    冻结校验消费候选生成器，方向为 ``gates → candidates``。

    Args:
        campaign: 真实 ``CampaignConfig``。

    Returns:
        含 ``schema``/``campaign_id``/``generator_version``/
        ``count_per_mode``/``modes``/``candidates_sha256`` 的候选清单。

    Raises:
        FreezeError: 候选生成失败或清单自检失败。
    """
    from scripts.exp.r1d_tuning_candidates import (
        CANDIDATE_GENERATOR_VERSION,
        generate_candidates,
    )

    campaign_id = _require_non_empty_str(
        getattr(campaign, "campaign_id", None),
        field="campaign.campaign_id",
    )
    try:
        generated = generate_candidates(campaign)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise FreezeError(f"生成候选失败：{exc}") from exc
    modes: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    for mode in MODES:
        candidates = list(generated.get(mode, ()))
        entries = [
            {
                "candidate_id": str(candidate.candidate_id),
                "ordinal": int(candidate.ordinal),
                "is_baseline": bool(candidate.is_baseline),
                "payload_sha256": sha256_payload(candidate.to_dict()),
            }
            for candidate in candidates
        ]
        entries.sort(key=lambda item: item["candidate_id"])
        modes[mode] = entries
        counts[mode] = len(entries)
    flat = [{"mode": mode, **item} for mode in MODES for item in modes[mode]]
    manifest = {
        "schema": CANDIDATE_MANIFEST_SCHEMA,
        "campaign_id": campaign_id,
        "generator_version": CANDIDATE_GENERATOR_VERSION,
        "count_per_mode": counts,
        "modes": modes,
        "candidates_sha256": sha256_payload(flat),
    }
    _candidate_manifest_modes(manifest, campaign=campaign)
    _jsonable(manifest, field="candidate_manifest")
    return manifest


def _entries_by_key(
    manifest: Mapping[str, Any], *, field: str, key: str
) -> dict[str, dict[str, Any]]:
    """把清单列表按唯一键转映射，重复键视为不合法。"""
    entries = manifest.get(field)
    if not isinstance(entries, list):
        raise FreezeError(f"固定输入清单 {field} 必须是列表")
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise FreezeError(f"固定输入清单 {field} 条目必须是映射")
        value = entry.get(key)
        if not isinstance(value, str) or not value:
            raise FreezeError(f"固定输入清单 {field} 条目缺少 {key}")
        if value in result:
            raise FreezeError(f"固定输入清单 {field} 重复 {key}：{value}")
        result[value] = dict(entry)
    return result


def _compare_entry_sets(
    loaded: Mapping[str, Any],
    rebuilt: Mapping[str, Any],
    *,
    field: str,
    key: str,
    compared_fields: Sequence[str],
) -> list[str]:
    """比较两组清单条目的缺失/多余/漂移，返回中文问题列表。"""
    problems: list[str] = []
    try:
        loaded_map = _entries_by_key(loaded, field=field, key=key)
        rebuilt_map = _entries_by_key(rebuilt, field=field, key=key)
    except FreezeError as exc:
        return [str(exc)]
    missing = sorted(set(rebuilt_map) - set(loaded_map))
    extra = sorted(set(loaded_map) - set(rebuilt_map))
    if missing:
        problems.append(f"{field} 缺少条目：{missing}")
    if extra:
        problems.append(f"{field} 多出条目：{extra}")
    for entry_key in sorted(set(loaded_map) & set(rebuilt_map)):
        loaded_entry = loaded_map[entry_key]
        rebuilt_entry = rebuilt_map[entry_key]
        for name in compared_fields:
            if loaded_entry.get(name) != rebuilt_entry.get(name):
                problems.append(
                    f"{field}[{entry_key}].{name} 漂移："
                    f"{loaded_entry.get(name)!r} != "
                    f"{rebuilt_entry.get(name)!r}"
                )
    return problems


def _compare_fixed_manifests(
    loaded: Mapping[str, Any], rebuilt: Mapping[str, Any]
) -> None:
    """逐项比较固定输入清单；任何漂移都抛 ``FreezeError``。"""
    problems: list[str] = []
    for name in (
        "schema",
        "campaign_id",
        "design_hash",
        "evaluation_protocol_hash",
        "physics_model_hash",
    ):
        if loaded.get(name) != rebuilt.get(name):
            problems.append(
                f"fixed_input_manifest.{name} 漂移："
                f"{loaded.get(name)!r} != {rebuilt.get(name)!r}"
            )
    if _json_ready(loaded.get("physics_estimates")) != _json_ready(
        rebuilt.get("physics_estimates")
    ):
        problems.append(
            "fixed_input_manifest.physics_estimates 漂移："
            f"{loaded.get('physics_estimates')!r} != "
            f"{rebuilt.get('physics_estimates')!r}"
        )
    if list(loaded.get("excluded") or []) != list(
        rebuilt.get("excluded") or []
    ):
        problems.append(
            "fixed_input_manifest.excluded 与当前冻结排除项不一致"
        )
    problems.extend(
        _compare_entry_sets(
            loaded,
            rebuilt,
            field="repo_files",
            key="path",
            compared_fields=("role", "sha256", "size"),
        )
    )
    problems.extend(
        _compare_entry_sets(
            loaded,
            rebuilt,
            field="model_dependency",
            key="relative_path",
            compared_fields=("role", "sha256", "size"),
        )
    )
    problems.extend(
        _compare_entry_sets(
            loaded,
            rebuilt,
            field="campaign_files",
            key="path",
            compared_fields=("role", "sha256", "size"),
        )
    )
    if problems:
        raise FreezeError(
            "固定输入清单与当前仓库逐项重算结果不一致（漂移）："
            + "；".join(problems)
        )


def _compare_candidate_manifests(
    loaded: Mapping[str, Any],
    rebuilt: Mapping[str, Any],
    *,
    loaded_modes: Mapping[str, Sequence[Mapping[str, Any]]],
    rebuilt_modes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """比较候选清单：候选缺失/多出/payload 漂移都拒绝。"""
    if sha256_payload(_json_ready(loaded)) == sha256_payload(
        _json_ready(rebuilt)
    ):
        return
    problems: list[str] = []
    for name in (
        "schema",
        "campaign_id",
        "generator_version",
        "count_per_mode",
        "candidates_sha256",
    ):
        if _json_ready(loaded.get(name)) != _json_ready(rebuilt.get(name)):
            problems.append(
                f"candidate_manifest.{name} 漂移："
                f"{loaded.get(name)!r} != {rebuilt.get(name)!r}"
            )
    for mode in MODES:
        loaded_map = {
            str(item.get("candidate_id")): dict(item)
            for item in loaded_modes.get(mode, ())
        }
        rebuilt_map = {
            str(item.get("candidate_id")): dict(item)
            for item in rebuilt_modes.get(mode, ())
        }
        missing = sorted(set(rebuilt_map) - set(loaded_map))
        extra = sorted(set(loaded_map) - set(rebuilt_map))
        if missing:
            problems.append(f"候选清单 {mode} 缺少候选：{missing}")
        if extra:
            problems.append(f"候选清单 {mode} 多出候选：{extra}")
        for candidate_id in sorted(set(loaded_map) & set(rebuilt_map)):
            if loaded_map[candidate_id] != rebuilt_map[candidate_id]:
                problems.append(
                    f"候选清单 {mode}/{candidate_id} 条目漂移："
                    f"{loaded_map[candidate_id]!r} != "
                    f"{rebuilt_map[candidate_id]!r}"
                )
    raise FreezeError(
        "候选清单与当前生成器重算结果不一致（漂移）：" + "；".join(problems)
    )


# ---------------------------------------------------------------------------
# 4) Q0 冻结记录
# ---------------------------------------------------------------------------


def _resolve_evidence_path(freeze_path: Path, raw: str) -> Path:
    """把冻结证据路径解析为真实文件路径。

    约定冻结记录位于 ``<campaign_root>/reports/freeze.json``，因此相对
    路径先按 campaign root（``freeze_path.parent.parent``）解析；同时兼容
    相对 reports 目录的写法。绝对路径原样使用（测试/特殊部署）。
    """
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    root_relative = freeze_path.parent.parent / candidate
    if root_relative.is_file():
        return root_relative
    reports_relative = freeze_path.parent / candidate
    if reports_relative.is_file():
        return reports_relative
    return root_relative


def _validate_checks(
    checks: Any,
    *,
    freeze_path: Path,
    error_type: type[GateError],
) -> dict[str, dict[str, Any]]:
    """校验 7 项 checklist：键集合、passed is True、证据路径/摘要真实。"""
    if not isinstance(checks, Mapping):
        raise error_type("freeze.checks 必须是映射")
    actual = set(checks)
    expected = set(FREEZE_CHECKS)
    if actual != expected:
        raise error_type(
            "freeze.checks 键集合与冻结清单不一致："
            f"缺少 {sorted(expected - actual)}，多出 {sorted(actual - expected)}"
        )
    normalized: dict[str, dict[str, Any]] = {}
    for name in FREEZE_CHECKS:
        entry = checks[name]
        if not isinstance(entry, Mapping):
            raise error_type(f"freeze.checks[{name!r}] 必须是映射")
        allowed_keys = {"passed", "evidence", "details"}
        unknown = set(entry) - allowed_keys
        if unknown:
            raise error_type(
                f"freeze.checks[{name!r}] 含未知字段：{sorted(unknown)}"
            )
        if entry.get("passed") is not True:
            raise error_type(
                f"freeze.checks[{name!r}].passed 必须为 True："
                f"{entry.get('passed')!r}"
            )
        evidence = entry.get("evidence")
        if not isinstance(evidence, list):
            raise error_type(f"freeze.checks[{name!r}].evidence 必须是列表")
        if not evidence:
            raise error_type(
                f"freeze.checks[{name!r}] 没有任何证据，禁止伪造成通过"
            )
        validated_evidence: list[dict[str, str]] = []
        for position, item in enumerate(evidence):
            if not isinstance(item, Mapping):
                raise error_type(
                    f"freeze.checks[{name!r}].evidence[{position}] 必须是映射"
                )
            if set(item) != {"path", "sha256"}:
                raise error_type(
                    f"freeze.checks[{name!r}].evidence[{position}] 必须恰好"
                    f"包含 path/sha256：{sorted(item)}"
                )
            raw_path = item.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise error_type(
                    f"freeze.checks[{name!r}].evidence[{position}].path 非法"
                )
            expected_sha = _require_sha256(
                item.get("sha256"),
                field=(
                    f"freeze.checks[{name!r}].evidence[{position}].sha256"
                ),
                error_type=error_type,
            )
            resolved = _resolve_evidence_path(freeze_path, raw_path)
            if not resolved.is_file():
                raise error_type(
                    f"冻结证据文件不存在：{raw_path}（解析为 {resolved}）"
                )
            actual_sha = sha256_file(resolved)
            if actual_sha != expected_sha.lower():
                raise error_type(
                    f"冻结证据摘要不符：{raw_path}："
                    f"{actual_sha} != {expected_sha.lower()}"
                )
            validated_evidence.append(
                {"path": raw_path, "sha256": expected_sha.lower()}
            )
        normalized[name] = {
            "passed": True,
            "evidence": validated_evidence,
        }
        if "details" in entry:
            normalized[name]["details"] = entry["details"]
    return normalized


def _validate_run_parameters(run_parameters: Any) -> dict[str, Any]:
    """校验冻结运行参数含正数 workers/timeout_s。"""
    if not isinstance(run_parameters, Mapping):
        raise FreezeError("freeze.run_parameters 必须是映射")
    try:
        workers = _require_positive_int(
            run_parameters.get("workers"),
            field="freeze.run_parameters.workers",
        )
        timeout = _require_positive_number(
            run_parameters.get("timeout_s"),
            field="freeze.run_parameters.timeout_s",
        )
    except GateError as exc:
        # 冻结记录内的一切不合法都归为 FreezeError，调用方只需捕获一种异常。
        raise FreezeError(str(exc)) from exc
    normalized = {
        "workers": workers,
        "timeout_s": float(timeout),
    }
    for key, value in run_parameters.items():
        if key in normalized:
            continue
        _jsonable(value, field=f"freeze.run_parameters[{key!r}]")
        normalized[str(key)] = value
    return normalized


def _freeze_path_and_root(
    path: Path, campaign_root: Path | None
) -> tuple[Path, Path]:
    """规范化冻结路径与 campaign root，并要求冻结位于 ``reports/freeze.json``。"""
    path = Path(path)
    if campaign_root is None:
        root = path.parent.parent
    else:
        root = Path(campaign_root)
    resolved_path = path if path.is_absolute() else (Path.cwd() / path)
    resolved_path = resolved_path.resolve()
    resolved_root = root.resolve()
    if resolved_path.parent.parent != resolved_root:
        raise FreezeError(
            "冻结记录必须位于 <campaign_root>/reports/freeze.json："
            f"{resolved_path} 不属于 {resolved_root}"
        )
    return resolved_path, resolved_root


def _require_freeze_fields(payload: Mapping[str, Any]) -> None:
    """校验冻结记录 16 项必需字段全部存在。"""
    missing = [
        name for name in FREEZE_REQUIRED_FIELDS if name not in payload
    ]
    if missing:
        raise FreezeError(f"冻结记录缺少必需字段：{missing}")


def _validate_environment(payload: Mapping[str, Any]) -> dict[str, str]:
    """校验冻结 environment 字段齐全且与当前解释器环境完全一致。"""
    environment = payload.get("environment")
    if not isinstance(environment, Mapping):
        raise FreezeError("freeze.environment 必须是映射")
    expected = installed_environment()
    actual_keys = set(environment)
    expected_keys = set(_ENVIRONMENT_FIELDS)
    if actual_keys != expected_keys:
        raise FreezeError(
            "freeze.environment 字段集合不合法："
            f"缺少 {sorted(expected_keys - actual_keys)}，"
            f"多出 {sorted(actual_keys - expected_keys)}"
        )
    for name in _ENVIRONMENT_FIELDS:
        value = environment.get(name)
        if not isinstance(value, str) or not value:
            raise FreezeError(f"freeze.environment.{name} 必须是非空字符串")
        if value != expected[name]:
            raise FreezeError(
                f"freeze.environment.{name} 与当前解释器环境不一致："
                f"{value!r} != {expected[name]!r}"
            )
    return dict(environment)


def _campaign_relative_file(
    raw: Any, *, campaign_root: Path, field: str
) -> Path:
    """把路径解析为 campaign root 内已存在且非空的文件。"""
    root = Path(campaign_root).resolve()
    candidate = Path(raw)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (root / candidate).resolve()
    )
    if not resolved.is_relative_to(root):
        raise FreezeError(f"{field} 必须位于 campaign root 内：{raw}")
    if not resolved.is_file():
        raise FreezeError(f"{field} 不存在：{resolved}")
    if resolved.stat().st_size <= 0:
        raise FreezeError(f"{field} 是空文件，不能作为冻结依据：{resolved}")
    return resolved


def _campaign_relative_posix(path: Path, *, campaign_root: Path) -> str:
    """返回 campaign 相对 POSIX 路径。"""
    root = Path(campaign_root).resolve()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:  # pragma: no cover - 已提前校验
        raise FreezeError(f"路径不在 campaign root 内：{resolved}") from exc


def _resolve_freeze_manifests(
    payload: Mapping[str, Any], *, campaign_root: Path
) -> tuple[dict[str, dict[str, str]], dict[str, Path]]:
    """解析并校验四条 manifest 引用（campaign 相对路径 + 文件摘要）。"""
    root = Path(campaign_root).resolve()
    manifests = payload.get("manifests")
    if not isinstance(manifests, Mapping):
        raise FreezeError("freeze.manifests 必须是映射")
    actual = set(manifests)
    expected = set(_FREEZE_MANIFEST_NAMES)
    if actual != expected:
        raise FreezeError(
            "freeze.manifests 引用名不合法："
            f"缺少 {sorted(expected - actual)}，多出 {sorted(actual - expected)}"
        )
    summary: dict[str, dict[str, str]] = {}
    resolved: dict[str, Path] = {}
    for name in _FREEZE_MANIFEST_NAMES:
        reference = manifests[name]
        if not isinstance(reference, Mapping):
            raise FreezeError(f"freeze.manifests[{name!r}] 必须是映射")
        if set(reference) != {"path", "sha256"}:
            raise FreezeError(
                f"freeze.manifests[{name!r}] 必须恰好包含 path/sha256"
            )
        raw_path = reference.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise FreezeError(
                f"freeze.manifests[{name!r}].path 必须是非空字符串"
            )
        posix = PurePosixPath(raw_path.replace("\\", "/"))
        if posix.is_absolute() or ".." in posix.parts:
            raise FreezeError(
                f"freeze.manifests[{name!r}].path 必须是 campaign 相对路径"
                f"（不允许绝对/..）：{raw_path!r}"
            )
        target = (root / Path(*posix.parts)).resolve()
        if not target.is_relative_to(root):
            raise FreezeError(
                f"freeze.manifests[{name!r}].path 越出 campaign root："
                f"{raw_path!r}"
            )
        if not target.is_file():
            raise FreezeError(
                f"冻结引用的文件不存在：{name} → {target}"
            )
        expected_sha = _require_sha256(
            reference.get("sha256"),
            field=f"freeze.manifests[{name!r}].sha256",
            error_type=FreezeError,
        )
        actual_sha = sha256_file(target)
        if actual_sha != str(expected_sha).lower():
            raise FreezeError(
                f"冻结引用的文件摘要不符：{name} → {target}："
                f"{actual_sha} != {expected_sha}"
            )
        summary[name] = {
            "path": posix.as_posix(),
            "sha256": actual_sha,
            "resolved_path": str(target),
        }
        resolved[name] = target
    return summary, resolved


def _load_manifest_json(path: Path, *, field: str) -> dict[str, Any]:
    """读取 manifest JSON 并校验顶层为对象。"""
    try:
        payload = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise FreezeError(f"{field} 字段损坏：{path}：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise FreezeError(f"{field} 顶层必须是对象：{path}")
    return dict(payload)


def _load_freeze_document(path: Path) -> dict[str, Any]:
    """读取冻结 JSON 文档（只做存在/JSON/顶层类型检查）。"""
    path = Path(path)
    if not path.is_file():
        raise FreezeError(f"Q0 冻结记录不存在：{path}")
    try:
        payload = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise FreezeError(f"Q0 冻结记录损坏：{path}：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise FreezeError(f"Q0 冻结记录顶层必须是对象：{path}")
    return dict(payload)


def _collect_current_identity(repo_root: Path) -> dict[str, Any]:
    """采集当前 checkout 代码身份，失败统一转为 ``FreezeError``。"""
    try:
        identity = collect_code_identity(Path(repo_root))
    except Exception as exc:
        raise FreezeError(f"采集当前代码身份失败：{exc}") from exc
    if not isinstance(identity, Mapping):
        raise FreezeError("collect_code_identity 返回的不是映射")
    return dict(identity)


def _verify_current_code_identity(
    payload: Mapping[str, Any], *, repo_root: Path
) -> None:
    """核对当前 checkout：必须干净且 commit/内容摘要与冻结记录一致。"""
    current = _collect_current_identity(repo_root)
    if current.get("dirty") is not False:
        raise FreezeError(
            "当前 checkout 存在未提交改动（dirty=True），禁止冻结/校验："
            f"{current.get('status_porcelain')!r}"
        )
    current_commit = current.get("git_commit")
    if not isinstance(current_commit, str) or not current_commit:
        raise FreezeError("无法读取当前 checkout 的 git_commit")
    if payload.get("code_commit") != current_commit:
        raise FreezeError(
            "冻结记录的 code_commit 与当前 checkout 不一致："
            f"{payload.get('code_commit')!r} != {current_commit!r}"
        )
    current_digest = code_identity_digest(current)
    frozen_digest = str(payload.get("code_identity_hash") or "").lower()
    if current_digest != frozen_digest:
        raise FreezeError(
            "冻结记录的 code_identity_hash 与当前代码身份摘要不一致："
            f"{frozen_digest} != {current_digest}"
        )


def _verify_campaign_rebuild(
    payload: Mapping[str, Any],
    *,
    campaign: Any,
    campaign_root: Path,
    repo_root: Path,
    loaded_fixed: Mapping[str, Any],
    loaded_candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """把冻结清单与当前仓库重算结果逐项比对（R1-01 核心）。"""
    protocol = getattr(campaign, "evaluation_protocol", None)
    protocol_hash = getattr(protocol, "hash", None)
    if str(payload.get("protocol_hash") or "").lower() != str(
        protocol_hash or ""
    ).lower():
        raise FreezeError(
            "冻结记录 protocol_hash 与 campaign 评价协议不一致："
            f"{payload.get('protocol_hash')!r} != {protocol_hash!r}"
        )
    rebuilt_fixed = build_fixed_input_manifest(
        campaign, repo_root=repo_root, campaign_root=campaign_root
    )
    _compare_fixed_manifests(loaded_fixed, rebuilt_fixed)
    if str(payload.get("input_manifest_hash") or "").lower() != (
        sha256_payload(rebuilt_fixed)
    ):
        raise FreezeError(
            "冻结记录 input_manifest_hash 与重算固定输入清单不一致"
        )
    rebuilt_candidate = build_candidate_manifest(campaign)
    loaded_modes = _candidate_manifest_modes(
        loaded_candidate, campaign=campaign
    )
    rebuilt_modes = _candidate_manifest_modes(
        rebuilt_candidate, campaign=campaign
    )
    _compare_candidate_manifests(
        loaded_candidate,
        rebuilt_candidate,
        loaded_modes=loaded_modes,
        rebuilt_modes=rebuilt_modes,
    )
    if str(payload.get("candidate_manifest_hash") or "").lower() != (
        sha256_payload(rebuilt_candidate)
    ):
        raise FreezeError(
            "冻结记录 candidate_manifest_hash 与重算候选清单不一致"
        )
    return rebuilt_fixed


def _validate_freeze_payload(
    payload: Mapping[str, Any],
    *,
    path: Path,
    campaign_id: str | None,
    campaign: Any,
    campaign_root: Path | None,
    repo_root: Path,
    verify_current: bool,
) -> dict[str, Any]:
    """校验一份冻结 payload（可来自磁盘或写入前的内存构造）。"""
    resolved_path, resolved_root = _freeze_path_and_root(
        path, campaign_root
    )
    _require_freeze_fields(payload)
    if payload.get("schema") != FREEZE_SCHEMA:
        raise FreezeError(
            f"冻结记录 schema 不受支持：{payload.get('schema')!r}"
        )
    frozen_campaign = _require_non_empty_str(
        payload.get("campaign_id"), field="freeze.campaign_id"
    )
    if campaign_id is not None and frozen_campaign != campaign_id:
        raise FreezeError(
            f"冻结记录 campaign_id 不一致：{frozen_campaign!r} != "
            f"{campaign_id!r}"
        )
    if payload.get("status") != "passed":
        raise FreezeError(
            f"冻结记录 status 必须为 'passed'：{payload.get('status')!r}"
        )
    if not isinstance(payload.get("created_utc"), str) or not payload.get(
        "created_utc"
    ):
        raise FreezeError("冻结记录 created_utc 必须是非空字符串")
    code_commit = payload.get("code_commit")
    if not isinstance(code_commit, str) or not code_commit.strip():
        raise FreezeError("冻结记录 code_commit 必须是非空字符串")
    for field_name in _FREEZE_DIGEST_FIELDS:
        _require_sha256(
            payload.get(field_name),
            field=f"freeze.{field_name}",
            error_type=FreezeError,
        )
    _validate_checks(
        payload.get("checks"),
        freeze_path=resolved_path,
        error_type=FreezeError,
    )
    _validate_run_parameters(payload.get("run_parameters"))
    _validate_environment(payload)
    recorded = _require_sha256(
        payload.get("record_sha256"),
        field="freeze.record_sha256",
        error_type=FreezeError,
    )
    try:
        computed = _payload_digest(payload, field="record_sha256")
    except GateError as exc:
        raise FreezeError(str(exc)) from exc
    if recorded != computed:
        raise FreezeError(
            "冻结记录 record_sha256 与内容不一致（可能被篡改）"
        )
    summary, resolved = _resolve_freeze_manifests(
        payload, campaign_root=resolved_root
    )
    loaded_fixed = _load_manifest_json(
        resolved["fixed_input_manifest"], field="fixed_input_manifest"
    )
    loaded_candidate = _load_manifest_json(
        resolved["candidate_manifest"], field="candidate_manifest"
    )
    _validate_fixed_manifest(loaded_fixed)
    if str(payload.get("input_manifest_hash") or "").lower() != (
        sha256_payload(loaded_fixed)
    ):
        raise FreezeError(
            "冻结记录 input_manifest_hash 与 input_manifest.json 内容不一致"
        )
    if str(payload.get("candidate_manifest_hash") or "").lower() != (
        sha256_payload(loaded_candidate)
    ):
        raise FreezeError(
            "冻结记录 candidate_manifest_hash 与 candidate_manifest.json "
            "内容不一致"
        )
    p0_tasks_path = resolved["p0_tasks"]
    p0_summary_path = resolved["p0_summary"]
    if sha256_file(p0_tasks_path) != str(
        payload.get("p0_tasks_sha256") or ""
    ).lower():
        raise FreezeError("冻结记录 p0_tasks_sha256 与 P0 任务清单不一致")
    if sha256_file(p0_summary_path) != str(
        payload.get("p0_summary_sha256") or ""
    ).lower():
        raise FreezeError("冻结记录 p0_summary_sha256 与 P0 摘要不一致")
    result: dict[str, Any] = {
        "manifests": summary,
        "resolved_manifests": {
            name: str(target) for name, target in resolved.items()
        },
    }
    if verify_current:
        if campaign is None:
            raise FreezeError(
                "verify_current=True 需要提供 campaign 以重建固定输入/候选"
                "清单；只读校验请传 verify_current=False"
            )
        _verify_current_code_identity(payload, repo_root=repo_root)
        _verify_campaign_rebuild(
            payload,
            campaign=campaign,
            campaign_root=resolved_root,
            repo_root=Path(repo_root),
            loaded_fixed=loaded_fixed,
            loaded_candidate=loaded_candidate,
        )
        try:
            p0_tasks = read_tasks(p0_tasks_path)
        except (OSError, ValueError, TypeError) as exc:
            raise FreezeError(f"读取 P0 任务清单失败：{exc}") from exc
        if not p0_tasks:
            raise FreezeError("P0 任务清单为空，冻结记录缺少 P0 证据")
        first_hash = str(p0_tasks[0].code_identity_hash or "").lower()
        if first_hash != str(payload.get("code_identity_hash") or "").lower():
            raise FreezeError(
                "P0 首个任务的 code_identity_hash 与冻结记录不一致："
                f"{first_hash} != {payload.get('code_identity_hash')}"
            )
    return result


def write_freeze(
    path: Path,
    *,
    campaign_id: str,
    campaign: Any,
    code_identity: Mapping[str, Any],
    fixed_input_manifest: Mapping[str, Any],
    candidate_manifest: Mapping[str, Any],
    p0_tasks_path: Path,
    p0_summary_path: Path,
    checks: Mapping[str, Any],
    run_parameters: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
    campaign_root: Path,
    repo_root: Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """写 Q0 冻结记录 ``reports/freeze.json``（含四份 manifest 引用）。

    本函数不会生成或伪造任何生产数据：``checks``/``run_parameters`` 必须
    由 Q0 真实验证流程提供，证据文件必须真实存在且摘要匹配；``campaign``
    与 ``code_identity`` 必须来自当前 checkout 的真实采集（``dirty`` 必须
    为 ``False``，``code_identity_hash`` 必须等于
    :func:`code_identity_digest` 的结果）。

    Args:
        path: 冻结文件路径（约定 ``<campaign_root>/reports/freeze.json``）。
        campaign_id: 被冻结的 campaign id，必须与 campaign 一致。
        campaign: 真实 ``CampaignConfig``（重建清单与协议摘要）。
        code_identity: :func:`collect_code_identity` 的返回。
        fixed_input_manifest: :func:`build_fixed_input_manifest` 的返回。
        candidate_manifest: :func:`build_candidate_manifest` 的返回。
        p0_tasks_path: campaign root 内的 P0 任务清单（非空文件）。
        p0_summary_path: campaign root 内的 P0 摘要（非空文件）。
        checks: 7 项 checklist；每项 ``{"passed": True, "evidence": [
            "path","sha256"]}``，可带 ``details``。
        run_parameters: 至少含正数 ``workers``/``timeout_s``。
        evidence: 可选附加冻结事实字段，会合并到记录顶层并参与
            ``record_sha256``；禁止与必需字段冲突。
        campaign_root: campaign 根目录。
        repo_root: 仓库根目录（worktree 根）。

    Returns:
        写入（或幂等复用）的冻结记录，含 ``freeze_sha256`` 与解析后的
        ``manifests`` 摘要。

    Raises:
        FreezeError: 检查缺失/false/证据不可验证/参数非法/身份漂移/内容冲突。
    """
    frozen_campaign = _require_non_empty_str(
        campaign_id, field="campaign_id"
    )
    if campaign is None:
        raise FreezeError("write_freeze 需要 campaign 配置对象")
    config_campaign = _require_non_empty_str(
        getattr(campaign, "campaign_id", None),
        field="campaign.campaign_id",
    )
    if config_campaign != frozen_campaign:
        raise FreezeError(
            f"campaign_id 与 campaign 配置不一致：{frozen_campaign!r} != "
            f"{config_campaign!r}"
        )
    resolved_path, resolved_root = _freeze_path_and_root(
        path, campaign_root
    )
    normalized_checks = _validate_checks(
        checks, freeze_path=resolved_path, error_type=FreezeError
    )
    normalized_run = _validate_run_parameters(run_parameters)
    if not isinstance(code_identity, Mapping):
        raise FreezeError("code_identity 必须是映射")
    identity = dict(code_identity)
    commit = identity.get("git_commit")
    if not isinstance(commit, str) or not commit.strip():
        raise FreezeError("code_identity.git_commit 必须是非空字符串")
    if identity.get("dirty") is not False:
        raise FreezeError(
            "code_identity.dirty 必须为 False（禁止冻结未提交改动）："
            f"{identity.get('dirty')!r}"
        )
    frozen_digest = code_identity_digest(identity)
    fixed = _manifest_body(
        fixed_input_manifest,
        schema=FIXED_INPUT_MANIFEST_SCHEMA,
        field="fixed_input_manifest",
    )
    candidate = _manifest_body(
        candidate_manifest,
        schema=CANDIDATE_MANIFEST_SCHEMA,
        field="candidate_manifest",
    )
    if fixed.get("campaign_id") != frozen_campaign:
        raise FreezeError("fixed_input_manifest.campaign_id 与冻结不符")
    if candidate.get("campaign_id") != frozen_campaign:
        raise FreezeError("candidate_manifest.campaign_id 与冻结不符")
    _validate_fixed_manifest(fixed)
    _candidate_manifest_modes(candidate, campaign=campaign)
    protocol = getattr(campaign, "evaluation_protocol", None)
    protocol_hash = getattr(protocol, "hash", None)
    if not _is_sha256(protocol_hash):
        raise FreezeError("campaign.evaluation_protocol 缺少合法 hash")
    report_dir = resolved_path.parent
    report_dir.mkdir(parents=True, exist_ok=True)
    input_manifest_path = report_dir / "input_manifest.json"
    candidate_manifest_path = report_dir / "candidate_manifest.json"
    save_fixed_input_manifest(input_manifest_path, fixed)
    save_candidate_manifest(candidate_manifest_path, candidate)
    p0_tasks_file = _campaign_relative_file(
        p0_tasks_path, campaign_root=resolved_root, field="p0_tasks_path"
    )
    p0_summary_file = _campaign_relative_file(
        p0_summary_path,
        campaign_root=resolved_root,
        field="p0_summary_path",
    )
    manifests = {
        "fixed_input_manifest": {
            "path": _campaign_relative_posix(
                input_manifest_path, campaign_root=resolved_root
            ),
            "sha256": sha256_file(input_manifest_path),
        },
        "candidate_manifest": {
            "path": _campaign_relative_posix(
                candidate_manifest_path, campaign_root=resolved_root
            ),
            "sha256": sha256_file(candidate_manifest_path),
        },
        "p0_tasks": {
            "path": _campaign_relative_posix(
                p0_tasks_file, campaign_root=resolved_root
            ),
            "sha256": sha256_file(p0_tasks_file),
        },
        "p0_summary": {
            "path": _campaign_relative_posix(
                p0_summary_file, campaign_root=resolved_root
            ),
            "sha256": sha256_file(p0_summary_file),
        },
    }
    payload: dict[str, Any] = {
        "schema": FREEZE_SCHEMA,
        "campaign_id": frozen_campaign,
        "status": "passed",
        "created_utc": _utc_now(),
        "code_commit": commit,
        "code_identity_hash": frozen_digest,
        "protocol_hash": str(protocol_hash).lower(),
        "candidate_manifest_hash": sha256_payload(candidate),
        "input_manifest_hash": sha256_payload(fixed),
        "p0_tasks_sha256": sha256_file(p0_tasks_file),
        "p0_summary_sha256": sha256_file(p0_summary_file),
        "manifests": manifests,
        "environment": installed_environment(),
        "run_parameters": normalized_run,
        "checks": normalized_checks,
    }
    if evidence is not None:
        if not isinstance(evidence, Mapping):
            raise FreezeError("freeze.evidence 必须是映射")
        for key, value in evidence.items():
            name = str(key)
            if name in FREEZE_REQUIRED_FIELDS:
                raise FreezeError(f"冻结证据字段与必需字段冲突：{name!r}")
            _jsonable(value, field=f"freeze.evidence[{name!r}]")
            payload[name] = value
    _jsonable(payload, field="freeze")
    payload["record_sha256"] = _payload_digest(
        payload, field="record_sha256"
    )
    info = _validate_freeze_payload(
        payload,
        path=resolved_path,
        campaign_id=frozen_campaign,
        campaign=campaign,
        campaign_root=resolved_root,
        repo_root=Path(repo_root),
        verify_current=True,
    )
    if resolved_path.exists():
        if _existing_same(
            resolved_path,
            payload,
            volatile=frozenset(FREEZE_VOLATILE_FIELDS),
        ):
            existing = _load_freeze_document(resolved_path)
            existing["freeze_sha256"] = sha256_file(resolved_path)
            existing["manifests"] = info["manifests"]
            return existing
        raise FreezeError(
            f"冻结记录已存在且内容不同，拒绝覆盖：{resolved_path}"
        )
    atomic_write_json(resolved_path, payload)
    return {
        **payload,
        "freeze_sha256": sha256_file(resolved_path),
        "manifests": info["manifests"],
    }


def validate_freeze(
    path: Path,
    *,
    campaign_id: str | None = None,
    campaign: Any = None,
    campaign_root: Path | None = None,
    repo_root: Path = _DEFAULT_REPO_ROOT,
    verify_current: bool = True,
) -> dict[str, Any]:
    """真实校验 Q0 冻结记录及其四份 manifest 引用。

    ``verify_current=True``（默认）时额外核对当前 checkout：代码身份必须
    干净且 commit/摘要一致；固定输入清单（六项配置 + 启动配置源 + 模型
    include/mesh/texture 闭包 + 物理估计 + campaign 固定文件）与候选清单
    必须能由当前仓库/生成器逐项重算一致；P0 任务清单与摘要摘要必须一致，
    且 P0 首个任务的代码身份必须等于冻结值。只读环境（如跨机复核）应显式
    传 ``verify_current=False``。

    Args:
        path: 冻结文件路径。
        campaign_id: 可选期望 campaign id。
        campaign: 真实 ``CampaignConfig``；``verify_current=True`` 时必需。
        campaign_root: campaign 根目录；缺省按冻结路径约定推导。
        repo_root: 仓库根目录。
        verify_current: 是否核当前 checkout 与重算清单。

    Returns:
        校验通过的冻结记录（含 ``freeze_sha256`` 与解析后的 manifests
        摘要）。

    Raises:
        FreezeError: 记录缺失/损坏/字段缺失/schema 不符/检查缺失或 false/
            证据缺失或摘要不符/环境或代码身份漂移/清单漂移/记录不自洽。
    """
    path = Path(path)
    payload = _load_freeze_document(path)
    info = _validate_freeze_payload(
        payload,
        path=path,
        campaign_id=campaign_id,
        campaign=campaign,
        campaign_root=campaign_root,
        repo_root=Path(repo_root),
        verify_current=verify_current,
    )
    return {
        **payload,
        "freeze_sha256": sha256_file(path),
        "manifests": info["manifests"],
    }


def load_freeze_manifests(
    path: Path, *, campaign_root: Path
) -> dict[str, Any]:
    """读取冻结记录与四份 manifest（只核引用/摘要/schema，不核当前环境）。

    供运行器 worker 在 P1+ 使用：worker 不做全仓 hash 与
    ``collect_code_identity``，只需按本函数取得冻结身份与清单，再用
    :func:`verify_task_inputs_against_freeze` 做单任务输入漂移检查。

    Args:
        path: 冻结文件路径（``<campaign_root>/reports/freeze.json``）。
        campaign_root: campaign 根目录。

    Returns:
        ``freeze_path``/``freeze_sha256``/``freeze``/``manifests``/
        ``fixed_input_manifest``/``candidate_manifest``/``p0_summary``/
        ``p0_tasks_path``/``campaign_id``/``protocol_hash``/
        ``code_identity_hash``/``p0_tasks_sha256``/``p0_summary_sha256``/
        ``environment``/``run_parameters`` 的字典。

    Raises:
        FreezeError: 记录缺失/损坏、必需字段缺失、引用越界或摘要不符。
    """
    path = Path(path)
    payload = _load_freeze_document(path)
    _require_freeze_fields(payload)
    if payload.get("schema") != FREEZE_SCHEMA:
        raise FreezeError(
            f"冻结记录 schema 不受支持：{payload.get('schema')!r}"
        )
    frozen_campaign = _require_non_empty_str(
        payload.get("campaign_id"), field="freeze.campaign_id"
    )
    summary, resolved = _resolve_freeze_manifests(
        payload, campaign_root=Path(campaign_root)
    )
    fixed = _load_manifest_json(
        resolved["fixed_input_manifest"], field="fixed_input_manifest"
    )
    candidate = _load_manifest_json(
        resolved["candidate_manifest"], field="candidate_manifest"
    )
    _validate_fixed_manifest(fixed)
    _candidate_manifest_modes(candidate)
    p0_summary = _load_manifest_json(
        resolved["p0_summary"], field="p0_summary"
    )
    environment = payload.get("environment")
    run_parameters = payload.get("run_parameters")
    return {
        "freeze_path": path,
        "freeze_sha256": sha256_file(path),
        "freeze": payload,
        "manifests": summary,
        "fixed_input_manifest": fixed,
        "candidate_manifest": candidate,
        "p0_summary": p0_summary,
        "p0_tasks_path": str(resolved["p0_tasks"]),
        "campaign_id": frozen_campaign,
        "protocol_hash": str(payload.get("protocol_hash") or ""),
        "code_identity_hash": str(
            payload.get("code_identity_hash") or ""
        ),
        "p0_tasks_sha256": str(payload.get("p0_tasks_sha256") or ""),
        "p0_summary_sha256": str(
            payload.get("p0_summary_sha256") or ""
        ),
        "environment": dict(environment)
        if isinstance(environment, Mapping)
        else {},
        "run_parameters": dict(run_parameters)
        if isinstance(run_parameters, Mapping)
        else {},
    }


def _candidate_entry(
    candidate_manifest: Mapping[str, Any],
    *,
    mode: str,
    candidate_id: str,
) -> dict[str, Any] | None:
    """在候选清单中查找并校验候选条目。"""
    modes = candidate_manifest.get("modes")
    if not isinstance(modes, Mapping):
        raise FreezeError("candidate_manifest.modes 必须是映射")
    entries = modes.get(mode)
    if entries is None:
        raise FreezeError(f"候选清单缺少 mode：{mode!r}")
    if isinstance(entries, str) or not isinstance(entries, Sequence):
        raise FreezeError(f"候选清单 modes[{mode!r}] 必须是列表")
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise FreezeError(f"候选清单 modes[{mode!r}] 条目必须是映射")
        if entry.get("candidate_id") == candidate_id:
            return dict(entry)
    return None


def _verify_repo_file_entry(
    entry: Mapping[str, Any], *, repo_root: Path, field: str
) -> None:
    """按仓库根目录重新哈希一个固定输入文件。"""
    raw_path = entry.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        raise FreezeError(f"{field} 条目缺少 path")
    posix = PurePosixPath(raw_path.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise FreezeError(f"{field} 条目路径不合法：{raw_path!r}")
    path = Path(repo_root) / Path(*posix.parts)
    if not path.is_file():
        raise FreezeError(f"{field} 文件不存在：{path}")
    actual = sha256_file(path)
    expected = str(entry.get("sha256") or "").lower()
    if actual != expected:
        raise FreezeError(
            f"{field} 文件摘要漂移：{raw_path}：{actual} != {expected}"
        )
    size = entry.get("size")
    if (
        isinstance(size, int)
        and not isinstance(size, bool)
        and path.stat().st_size != size
    ):
        raise FreezeError(
            f"{field} 文件大小漂移：{raw_path}："
            f"{path.stat().st_size} != {size}"
        )


def verify_task_inputs_against_freeze(
    frozen: Mapping[str, Any],
    *,
    task: TaskSpec,
    input_manifest: Mapping[str, Any],
    candidate_payload: Mapping[str, Any],
    protocol_hash: str,
    code_identity_hash: str,
    physics_model_hash: str,
    repo_root: Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """worker 侧单任务输入漂移检查（P1+ 每任务调用，不做全仓身份采集）。

    校验链：

    - campaign/代码身份/协议/物理模型摘要必须与冻结记录及任务身份三方一致；
    - 任务候选的 payload 必须存在于冻结候选清单且摘要一致；
    - worker 实际生成的任务输入清单必须与冻结的 ``protocol.json``/
      ``config.yaml`` 一致，``candidates/<id>.json`` 路径与任务候选一致；
    - argv 引用的 robot/runtime/racket 配置摘要必须等于冻结的仓库文件；
    - 用仓库根目录重新哈希冻结的六项配置、启动配置源与模型 include/mesh/
      texture 闭包，任何文件漂移立即拒绝。

    Args:
        frozen: :func:`load_freeze_manifests` 的返回。
        task: 本任务 ``TaskSpec``。
        input_manifest: worker ``_build_input_manifest`` 生成的映射。
        candidate_payload: 任务候选 JSON（``candidate.to_dict()``）。
        protocol_hash: 任务/协议摘要。
        code_identity_hash: 任务/冻结代码身份摘要。
        physics_model_hash: 任务/冻结物理模型摘要。
        repo_root: 仓库根目录。

    Returns:
        通过摘要的校验结果（含候选与文件计数）。

    Raises:
        FreezeError: 任何身份/路径/摘要不一致或文件漂移。
    """
    if not isinstance(frozen, Mapping):
        raise FreezeError("frozen 必须是 load_freeze_manifests 的返回映射")
    freeze = frozen.get("freeze")
    fixed = frozen.get("fixed_input_manifest")
    candidate_manifest = frozen.get("candidate_manifest")
    if not isinstance(freeze, Mapping):
        raise FreezeError("frozen 缺少 freeze 文档")
    if not isinstance(fixed, Mapping):
        raise FreezeError("frozen 缺少 fixed_input_manifest")
    if not isinstance(candidate_manifest, Mapping):
        raise FreezeError("frozen 缺少 candidate_manifest")
    campaign = _require_non_empty_str(
        freeze.get("campaign_id"), field="freeze.campaign_id"
    )
    if task.campaign_id != campaign:
        raise FreezeError(
            f"任务 campaign_id 与冻结记录不一致：{task.campaign_id!r} != "
            f"{campaign!r}"
        )
    frozen_code = _require_sha256(
        freeze.get("code_identity_hash"),
        field="freeze.code_identity_hash",
        error_type=FreezeError,
    )
    if str(code_identity_hash).lower() != str(frozen_code).lower():
        raise FreezeError(
            "任务代码身份与冻结记录不一致："
            f"{code_identity_hash!r} != {frozen_code!r}"
        )
    if str(task.code_identity_hash or "").lower() != str(
        frozen_code
    ).lower():
        raise FreezeError(
            "任务身份 code_identity_hash 与冻结记录不一致："
            f"{task.code_identity_hash!r} != {frozen_code!r}"
        )
    frozen_protocol = _require_sha256(
        freeze.get("protocol_hash"),
        field="freeze.protocol_hash",
        error_type=FreezeError,
    )
    if str(protocol_hash).lower() != str(frozen_protocol).lower():
        raise FreezeError(
            "协议摘要与冻结记录不一致："
            f"{protocol_hash!r} != {frozen_protocol!r}"
        )
    if str(task.evaluation_protocol_hash or "").lower() != str(
        frozen_protocol
    ).lower():
        raise FreezeError("任务身份 evaluation_protocol_hash 与冻结不一致")
    frozen_physics = _require_sha256(
        fixed.get("physics_model_hash"),
        field="fixed_input_manifest.physics_model_hash",
        error_type=FreezeError,
    )
    if str(physics_model_hash).lower() != str(frozen_physics).lower():
        raise FreezeError(
            "物理模型摘要与冻结记录不一致："
            f"{physics_model_hash!r} != {frozen_physics!r}"
        )
    if str(task.physics_model_hash or "").lower() != str(
        frozen_physics
    ).lower():
        raise FreezeError("任务身份 physics_model_hash 与冻结不一致")
    if not isinstance(candidate_payload, Mapping):
        raise FreezeError("candidate_payload 必须是映射")
    if candidate_payload.get("candidate_id") != task.candidate_id:
        raise FreezeError(
            "候选文件 candidate_id 与任务不一致："
            f"{candidate_payload.get('candidate_id')!r} != "
            f"{task.candidate_id!r}"
        )
    if candidate_payload.get("mode") != task.mode:
        raise FreezeError(
            "候选文件 mode 与任务不一致："
            f"{candidate_payload.get('mode')!r} != {task.mode!r}"
        )
    entry = _candidate_entry(
        candidate_manifest,
        mode=task.mode,
        candidate_id=task.candidate_id,
    )
    if entry is None:
        raise FreezeError(
            f"任务候选不在冻结候选清单中：{task.mode}/{task.candidate_id}"
        )
    candidate_sha = sha256_payload(candidate_payload)
    if candidate_sha != str(
        entry.get("payload_sha256") or ""
    ).lower():
        raise FreezeError(
            "候选 payload 摘要与冻结候选清单不一致："
            f"{candidate_sha} != {entry.get('payload_sha256')}"
        )
    if not isinstance(input_manifest, Mapping):
        raise FreezeError("input_manifest 必须是映射")
    if input_manifest.get("schema") != _INPUT_MANIFEST_SCHEMA:
        raise FreezeError(
            "input_manifest.schema 不受支持："
            f"{input_manifest.get('schema')!r}"
        )
    if input_manifest.get("campaign_id") != campaign:
        raise FreezeError("input_manifest.campaign_id 与冻结不一致")
    if input_manifest.get("task_id") != task.task_id:
        raise FreezeError("input_manifest.task_id 与任务不一致")
    files = input_manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise FreezeError("input_manifest.files 必须是非空映射")
    campaign_files_raw = fixed.get("campaign_files")
    if not isinstance(campaign_files_raw, list):
        raise FreezeError("fixed_input_manifest.campaign_files 必须是列表")
    campaign_files = {
        str(entry.get("role")): dict(entry)
        for entry in campaign_files_raw
        if isinstance(entry, Mapping)
    }
    for role, frozen_role in (
        ("config", "config"),
        ("evaluation", "protocol"),
    ):
        actual = files.get(role)
        if not isinstance(actual, Mapping):
            raise FreezeError(f"input_manifest.files 缺少 {role} 文件")
        frozen_entry = campaign_files.get(frozen_role)
        if frozen_entry is None:
            raise FreezeError(f"冻结固定输入清单缺少 {frozen_role} 文件")
        if str(actual.get("path")) != str(frozen_entry.get("path")):
            raise FreezeError(
                f"输入清单 {role} 路径与冻结不一致："
                f"{actual.get('path')!r} != {frozen_entry.get('path')!r}"
            )
        if str(actual.get("sha256") or "").lower() != str(
            frozen_entry.get("sha256") or ""
        ).lower():
            raise FreezeError(
                f"输入清单 {role} 摘要与冻结不一致：{task.task_id}"
            )
    candidate_file = files.get("candidate")
    if not isinstance(candidate_file, Mapping):
        raise FreezeError("input_manifest.files 缺少 candidate 文件")
    expected_candidate_path = f"candidates/{task.candidate_id}.json"
    if PurePosixPath(
        str(candidate_file.get("path") or "").replace("\\", "/")
    ) != PurePosixPath(expected_candidate_path):
        raise FreezeError(
            "输入清单 candidate 路径与任务候选不一致："
            f"{candidate_file.get('path')!r} != "
            f"{expected_candidate_path!r}"
        )
    argv_files = input_manifest.get("argv_files")
    if not isinstance(argv_files, Mapping):
        raise FreezeError("input_manifest.argv_files 必须是映射")
    repo_files_raw = fixed.get("repo_files")
    if not isinstance(repo_files_raw, list):
        raise FreezeError("fixed_input_manifest.repo_files 必须是列表")
    repo_files = {
        str(entry.get("role")): dict(entry)
        for entry in repo_files_raw
        if isinstance(entry, Mapping)
    }
    for argv_role, repo_role in _ARGV_ROLE_TO_REPO_ROLE.items():
        actual_sha = argv_files.get(argv_role)
        frozen_entry = repo_files.get(repo_role)
        if frozen_entry is None:
            raise FreezeError(f"冻结固定输入清单缺少 {repo_role} 文件")
        if actual_sha is None:
            raise FreezeError(f"input_manifest.argv_files 缺少 {argv_role}")
        if str(actual_sha).lower() != str(
            frozen_entry.get("sha256") or ""
        ).lower():
            raise FreezeError(
                f"argv {argv_role} 配置摘要与冻结不一致：{task.task_id}"
            )
    resolved_repo = Path(repo_root)
    for entry in repo_files_raw:
        if isinstance(entry, Mapping):
            _verify_repo_file_entry(
                entry,
                repo_root=resolved_repo,
                field="repo_files",
            )
    model_dependency_raw = fixed.get("model_dependency")
    if not isinstance(model_dependency_raw, list):
        raise FreezeError("fixed_input_manifest.model_dependency 必须是列表")
    for entry in model_dependency_raw:
        if not isinstance(entry, Mapping):
            raise FreezeError("model_dependency 条目必须是映射")
        relative = entry.get("relative_path")
        if not isinstance(relative, str) or not relative:
            raise FreezeError("model_dependency 条目缺少 relative_path")
        path = resolved_repo / Path(*PurePosixPath(relative).parts)
        if not path.is_file():
            raise FreezeError(f"模型依赖文件不存在：{path}")
        actual_sha = sha256_file(path)
        expected_sha = str(entry.get("sha256") or "").lower()
        if actual_sha != expected_sha:
            raise FreezeError(
                f"模型依赖文件摘要漂移：{relative}："
                f"{actual_sha} != {expected_sha}"
            )
    return {
        "ok": True,
        "campaign_id": campaign,
        "task_id": task.task_id,
        "candidate_id": task.candidate_id,
        "candidate_payload_sha256": candidate_sha,
        "code_identity_hash": str(frozen_code).lower(),
        "protocol_hash": str(frozen_protocol).lower(),
        "physics_model_hash": str(frozen_physics).lower(),
        "verified_repo_files": len(repo_files),
        "verified_model_dependencies": len(model_dependency_raw),
        "verified_campaign_files": len(campaign_files),
    }


# ---------------------------------------------------------------------------
# 5) 阶段启动校验
# ---------------------------------------------------------------------------


def _config_path(config: Any, key: str, default: str) -> Path:
    """从 CampaignConfig.paths 解析子目录（缺失时用约定默认值）。"""
    paths = getattr(config, "paths", None)
    value: Any = default
    if isinstance(paths, Mapping):
        value = paths.get(key, default)
    return Path(str(value))


def _validate_tasks_for_start(
    config: Any,
    phase: str,
    tasks: Sequence[TaskSpec],
    *,
    workers: Any,
    timeout_s: Any,
) -> tuple[int, float, str]:
    """校验启动参数与任务清单的通用条件（P0–P4 共用）。

    P0/P1 必须有任务；P2–P4 允许空清单（全部 mode 停止）。
    """
    if phase not in PHASES:
        raise GateError(f"未知阶段：{phase!r}")
    worker_count = _require_positive_int(workers, field="workers")
    timeout = _require_positive_number(timeout_s, field="timeout_s")
    if not tasks and phase in ("P0", "P1"):
        raise GateError(f"{phase} 任务清单为空，不能启动")
    task_ids = [task.task_id for task in tasks]
    if len(set(task_ids)) != len(task_ids):
        raise GateError(f"{phase} 任务清单出现重复 task_id")
    campaign = _require_non_empty_str(
        getattr(config, "campaign_id", None), field="config.campaign_id"
    )
    for task in tasks:
        if task.phase != phase:
            raise GateError(
                f"{phase} 任务清单混入其他阶段任务：{task.task_id} "
                f"phase={task.phase!r}"
            )
        if task.campaign_id != campaign:
            raise GateError(
                f"{phase} 任务 campaign_id 与配置不一致："
                f"{task.campaign_id!r} != {campaign!r}"
            )
        if task.schema_version != TASK_SCHEMA_VERSION_V2:
            raise GateError(
                f"{phase} 任务不是 v2 可执行任务：{task.task_id}"
                f"（schema={task.schema_version!r}）"
            )
        if not task.is_executable:
            raise GateError(f"{phase} 任务缺少载荷摘要：{task.task_id}")
    return worker_count, timeout, campaign


def _decision_selected_list(
    payload: Mapping[str, Any], mode: str
) -> list[str]:
    """从决策 payload 中提取某 mode 的候选列表。"""
    selected = payload.get("selected")
    if not isinstance(selected, Mapping):  # pragma: no cover - 已校验
        raise GateError("阶段决策缺少 selected 映射")
    values = selected.get(mode, [])
    if not isinstance(values, list):
        raise GateError(f"阶段决策 selected[{mode!r}] 不是列表")
    return [str(value) for value in values]


def _read_candidate_manifest_loose(
    config: Any, root: Path
) -> dict[str, Any] | None:
    """宽松读取 ``reports/candidate_manifest.json``（只用于推导 baseline）。

    阶段启动只需要候选元数据来判断 baseline 与 selected 归属；候选清单的
    完整 48/48 校验由 :func:`validate_freeze` 负责，这里不重复严格校验，
    避免没有冻结记录的历史 root 无法启动。文件缺失返回 ``None``。
    """
    path = (
        Path(root)
        / _config_path(config, "reports", "reports")
        / "candidate_manifest.json"
    )
    if not path.is_file():
        return None
    try:
        payload = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise GateError(f"候选清单损坏，不能推导 baseline：{path}") from exc
    if not isinstance(payload, Mapping):
        raise GateError(f"候选清单顶层不是对象：{path}")
    modes = payload.get("modes")
    if not isinstance(modes, Mapping):
        raise GateError(f"候选清单缺少 modes 映射：{path}")
    meta: dict[str, dict[str, Any]] = {}
    baselines: dict[str, str] = {}
    for mode in MODES:
        entries = modes.get(mode)
        if entries is None:
            continue
        if isinstance(entries, str) or not isinstance(entries, Sequence):
            raise GateError(f"候选清单 modes[{mode!r}] 必须是列表")
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise GateError(f"候选清单 modes[{mode!r}] 条目必须是映射")
            candidate_id = entry.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise GateError("候选清单条目缺少合法 candidate_id")
            is_baseline = bool(entry.get("is_baseline"))
            meta[candidate_id] = {
                "candidate_id": candidate_id,
                "mode": mode,
                "is_baseline": is_baseline,
                "ordinal": entry.get("ordinal"),
            }
            if is_baseline:
                baselines[mode] = candidate_id
    return {"meta": meta, "baselines": baselines}


def _load_candidate_meta(
    config: Any, root: Path
) -> dict[str, Any] | None:
    """返回扁平候选元数据（``candidate_id → 条目``）；无清单时返回 None。"""
    loaded = _read_candidate_manifest_loose(config, root)
    if loaded is None:
        return None
    return dict(loaded["meta"])


def _baseline_candidate_ids(config: Any, root: Path) -> dict[str, str]:
    """确定两模式的 baseline 候选 id（优先候选清单，否则从生成器延迟生成）。

    生成器从 ``scripts.exp.r1d_tuning_candidates`` 延迟导入（唯一实现），
    候选清单缺失时按冻结时的同一生成器推导 baseline，避免 ``gates`` 反向
    依赖 ``cases`` facade。
    """
    loaded = _read_candidate_manifest_loose(config, root)
    if loaded is not None:
        baselines = dict(loaded["baselines"])
        if set(baselines) != set(MODES):
            raise GateError(
                "候选清单缺少某个模式的 baseline：" f"{sorted(baselines)}"
            )
        return baselines
    try:
        from scripts.exp.r1d_tuning_candidates import generate_candidates

        generated = generate_candidates(config)
    except Exception as exc:
        raise GateError(f"无法从生成器确定 baseline 候选：{exc}") from exc
    baselines: dict[str, str] = {}
    for mode in MODES:
        candidates = list(generated.get(mode, ()))
        baseline = next(
            (
                candidate.candidate_id
                for candidate in candidates
                if candidate.is_baseline
            ),
            None,
        )
        if baseline is None:
            raise GateError(f"候选生成器没有为 {mode} 生成 baseline")
        baselines[mode] = baseline
    return baselines


def _check_previous_decision(
    config: Any,
    root: Path,
    phase: str,
    tasks: Sequence[TaskSpec],
    *,
    repo_root: Path = _DEFAULT_REPO_ROOT,
    previous_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """校验 P2–P4 前序决策：路径、v2 schema、源摘要重算与候选展开。"""
    if previous_rows is None:
        raise GateError(
            f"{phase} 启动必须提供前序阶段经验证规范行（previous_rows），"
            "禁止只核 hash 外形而不重算证据摘要"
        )
    previous = _PREVIOUS_PHASE[phase]
    decisions_dir = root / _config_path(config, "decisions", "decisions")
    decision_path = decisions_dir / f"{previous}.json"
    stale_path = root / "stats" / "decisions" / f"{previous}.json"
    if not decision_path.is_file() and stale_path.is_file():
        raise GateError(
            f"发现旧路径决策 {stale_path}，但只接受 "
            f"root/decisions/{previous}.json 的 v2 决策"
        )
    tasks_path = (
        root / _config_path(config, "tasks", "tasks") / f"{previous}.jsonl"
    )
    if not tasks_path.is_file():
        raise GateError(
            f"{phase} 启动需要前序 {previous} 任务清单：{tasks_path}"
        )
    try:
        previous_tasks = read_tasks(tasks_path)
    except (OSError, ValueError, TypeError) as exc:
        raise GateError(
            f"前序 {previous} 任务清单损坏：{tasks_path}：{exc}"
        ) from exc
    if not previous_tasks:
        raise GateError(f"前序 {previous} 任务清单为空：{tasks_path}")
    tasks_digest = sha256_file(tasks_path)
    candidate_meta = _load_candidate_meta(config, root)
    payload = validate_phase_decision(
        decision_path,
        campaign_id=str(config.campaign_id),
        source_phase=previous,
        source_tasks_sha256=tasks_digest,
        source_tasks=previous_tasks,
        source_rows=previous_rows,
        candidate_meta=candidate_meta,
        require_source_verification=True,
    )
    baselines = _baseline_candidate_ids(config, root)
    for mode in MODES:
        selected = _decision_selected_list(payload, mode)
        expected = set(selected)
        if expected:
            expected.add(baselines[mode])
        actual = {task.candidate_id for task in tasks if task.mode == mode}
        if expected != actual:
            raise GateError(
                f"{phase} 的 {mode} 候选集合必须恰等于前一阶段决策 "
                f"selected∪baseline：实际 {sorted(actual)} != "
                f"期望 {sorted(expected)}"
            )
    return {
        "previous": previous,
        "decision_path": decision_path,
        "decision_sha256": sha256_file(decision_path),
        "decision": payload,
        "previous_tasks_sha256": tasks_digest,
        "source_evidence_sha256": str(
            payload.get("source_evidence_sha256") or ""
        ),
    }


def _check_p4_lock(
    config: Any,
    root: Path,
    tasks: Sequence[TaskSpec],
    decision: Mapping[str, Any],
) -> dict[str, Any]:
    """校验 P4 锁参文件存在且与 P3 经验证决策不矛盾。

    锁参形状解析与结果提取器共用
    :func:`scripts.exp.r1d_tuning_schema.normalize_p4_selection`（唯一实现），
    因此门禁与提取对同一 ``decisions/P4_lock.json`` 得到一致的候选集合：
    支持直接 mode 映射与 ``{"selected": ...}`` 包裹两种写法，``None``/
    空列表表示该模式不锁参，单元素字符串列表解包为字符串；未知 mode、
    两项及以上的列表、非字符串值等坏形状统一转成 ``GateError``。

    形状函数不做授权判断，本函数继续保留阶段语义校验：锁参必须是 P3
    经验证决策 selected 中的候选（该 mode 已停止时不得锁参），且锁参候选
    必须出现在 P4 任务清单中，最后返回 ``lock_path``/``lock_sha256`` 与
    规范化后的 ``lock``。
    """
    decisions_dir = root / _config_path(config, "decisions", "decisions")
    lock_path = decisions_dir / "P4_lock.json"
    if not lock_path.is_file():
        raise GateError(f"P4 启动需要锁参记录：{lock_path}")
    try:
        payload = load_json(lock_path)
    except (OSError, ValueError, TypeError) as exc:
        raise GateError(f"P4 锁参文件损坏：{lock_path}：{exc}") from exc
    try:
        normalized = normalize_p4_selection(payload)
    except ValueError as exc:
        raise GateError(f"P4 锁参形状不合法：{exc}") from exc
    for mode, candidate in normalized.items():
        allowed = set(_decision_selected_list(decision, mode))
        if candidate is None:
            continue
        if not allowed:
            raise GateError(
                f"P4 锁参选择了 {mode}/{candidate}，但 P3 决策该 "
                f"mode 已停止，不能继续比较"
            )
        if candidate not in allowed:
            raise GateError(
                f"P4 锁参候选与 P3 决策不一致："
                f"{mode}/{candidate} 不在 {sorted(allowed)} 中"
            )
    lock_candidates = {
        value for value in normalized.values() if value is not None
    }
    task_candidates = {task.candidate_id for task in tasks}
    missing = lock_candidates - task_candidates
    if missing:
        raise GateError(f"P4 任务清单缺少锁参候选：{sorted(missing)}")
    return {
        "lock_path": lock_path,
        "lock_sha256": sha256_file(lock_path),
        "lock": normalized,
    }


def _verify_p0_identity(
    config: Any, tasks: Sequence[TaskSpec], *, repo_root: Path
) -> dict[str, Any]:
    """P0 启动：核对当前代码身份与任务/配置身份一致。"""
    config_identity = getattr(config, "code_identity", None)
    if not isinstance(config_identity, Mapping):
        raise GateError("config.code_identity 必须是映射")
    config_digest = code_identity_digest(dict(config_identity))
    try:
        current = collect_code_identity(Path(repo_root))
    except Exception as exc:
        raise GateError(f"采集当前代码身份失败：{exc}") from exc
    if not isinstance(current, Mapping):
        raise GateError("collect_code_identity 返回的不是映射")
    current = dict(current)
    if current.get("dirty") is not False:
        raise GateError(
            "P0 启动要求干净 checkout（dirty=False）："
            f"{current.get('status_porcelain')!r}"
        )
    current_digest = code_identity_digest(current)
    if config_digest != current_digest:
        raise GateError(
            "campaign 配置的代码身份摘要与当前 checkout 不一致："
            f"{config_digest} != {current_digest}"
        )
    for task in tasks:
        if str(task.code_identity_hash or "").lower() != current_digest:
            raise GateError(
                "P0 任务 code_identity_hash 与当前 checkout 不一致："
                f"{task.task_id}：{task.code_identity_hash!r} != "
                f"{current_digest}"
            )
    return {
        "code_identity_hash": current_digest,
        "code_commit": current.get("git_commit"),
    }


def _validate_start_freeze(
    config: Any,
    root: Path,
    campaign: str,
    *,
    repo_root: Path,
) -> tuple[Path, dict[str, Any]]:
    """P1–P4 阶段启动统一核验 Q0 冻结记录与当前代码/环境身份。

    所有就绪阶段（P1、P2、P3、P4）在启动任何子进程前都必须以
    ``validate_freeze(..., verify_current=True)`` 全量核验冻结记录：冻结
    缺失/损坏、当前 checkout 与冻结代码身份不一致（含 dirty）、解释器
    环境漂移、固定输入清单或候选清单重算不一致都会抛 ``FreezeError``
    （``GateError`` 子类）。resume、dry-run 与合法空任务计划一律不豁免。

    P0 是冻结的产出阶段，不调用本函数；P1 专属的 workers/timeout 与 P0
    证据摘要校验仍在 :func:`validate_phase_start` 内完成，不套用到 P2–P4。

    Args:
        config: 真实 ``CampaignConfig``（读取 paths）。
        root: campaign 根目录。
        campaign: 本次启动的 campaign id。
        repo_root: 仓库根目录（worktree 根）。

    Returns:
        ``(freeze_path, freeze)``：冻结文件路径与已校验 payload。

    Raises:
        FreezeError: 冻结记录缺失、损坏或与当前代码/环境不一致。
    """
    freeze_path = (
        Path(root)
        / _config_path(config, "reports", "reports")
        / "freeze.json"
    )
    freeze = validate_freeze(
        freeze_path,
        campaign_id=campaign,
        campaign=config,
        campaign_root=Path(root),
        repo_root=Path(repo_root),
        verify_current=True,
    )
    return freeze_path, freeze


def validate_phase_start(
    config: Any,
    root: Path,
    phase: str,
    tasks: Sequence[TaskSpec],
    *,
    workers: int,
    timeout_s: float,
    repo_root: Path = _DEFAULT_REPO_ROOT,
    previous_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """运行器启动前的阶段前置校验（含 dry-run 的最终生效参数）。

    规则（R1-A 合同 §2.4）：

    - 通用：workers/timeout 为正、任务唯一、phase/campaign 一致、任务为
      v2 可执行；P0/P1 必须非空，P2–P4 允许空（全部 mode 停止）；
    - P0：核对当前 checkout 代码身份（干净）与任务/配置身份一致；
    - P1：``validate_freeze(verify_current=True)`` 全量校验，冻结
      workers/timeout 必须与本次一致，``tasks`` 代码身份等于冻结值，
      P0 任务清单与 P0 摘要文件摘要等于冻结值；
    - P2/P3/P4：与 P1 一样先做 ``validate_freeze(verify_current=True)``
      全量校验（resume/dry-run/空任务计划都不豁免，且先于任何子进程
      启动）；通过后才校验阶段特有前置：必须存在前序决策与任务清单，
      必须提供 ``previous_rows`` 真实重算证据摘要（拒绝只核 hash 外形），
      前序决策 selected∪baseline 必须恰等于本次任务候选集合；P4 额外
      要求锁参文件。P1 专属的 workers/timeout 与 P0 证据摘要校验不
      套用到 P2–P4。

    Args:
        config: 真实 ``CampaignConfig``（读取 campaign_id 与 paths）。
        root: campaign 根目录。
        phase: 待启动阶段。
        tasks: 本阶段计划任务。
        workers: 本次实际生效的 worker 数（dry-run 也传入最终值）。
        timeout_s: 本次实际生效的单任务超时秒数。
        repo_root: 仓库根目录（worktree 根）。
        previous_rows: P2–P4 前序阶段全部规范行（必填）。

    Returns:
        记录校验结果的字典：``ok``/``phase``/``workers``/``timeout_s``，以及
        P0 的代码身份、P1 的冻结摘要、P2–P4 的决策摘要、P4 的锁参摘要。

    Raises:
        GateError: 任一前置条件不满足。
        FreezeError: 冻结记录不合法。
    """
    worker_count, timeout, campaign = _validate_tasks_for_start(
        config, phase, tasks, workers=workers, timeout_s=timeout_s
    )
    root = Path(root)
    if not root.is_dir():
        raise GateError(f"campaign root 不存在：{root}")
    result: dict[str, Any] = {
        "ok": True,
        "phase": phase,
        "campaign_id": campaign,
        "workers": worker_count,
        "timeout_s": timeout,
        "task_count": len(tasks),
    }
    if phase == "P0":
        result.update(
            _verify_p0_identity(config, tasks, repo_root=Path(repo_root))
        )
        result["checks"] = ["tasks_identity", "code_identity"]
        return result

    if phase == "P1":
        reports_dir = root / _config_path(config, "reports", "reports")
        freeze_path, freeze = _validate_start_freeze(
            config, root, campaign, repo_root=Path(repo_root)
        )
        frozen_run = freeze["run_parameters"]
        if frozen_run["workers"] != worker_count:
            raise GateError(
                "Q0 冻结的 workers 与本次启动不一致："
                f"{frozen_run['workers']} != {worker_count}"
            )
        if float(frozen_run["timeout_s"]) != timeout:
            raise GateError(
                "Q0 冻结的 timeout_s 与本次启动不一致："
                f"{frozen_run['timeout_s']} != {timeout}"
            )
        frozen_code = str(freeze.get("code_identity_hash") or "").lower()
        for task in tasks:
            if str(task.code_identity_hash or "").lower() != frozen_code:
                raise GateError(
                    "P1 任务 code_identity_hash 与冻结记录不一致："
                    f"{task.task_id}：{task.code_identity_hash!r} != "
                    f"{frozen_code}"
                )
        p0_tasks_path = (
            root / _config_path(config, "tasks", "tasks") / "P0.jsonl"
        )
        if not p0_tasks_path.is_file():
            raise GateError(f"P1 启动需要 P0 任务清单：{p0_tasks_path}")
        p0_digest = sha256_file(p0_tasks_path)
        frozen_p0 = str(freeze.get("p0_tasks_sha256") or "")
        if not _is_sha256(frozen_p0):
            raise GateError("Q0 冻结记录缺少可核验的 p0_tasks_sha256")
        if frozen_p0.lower() != p0_digest:
            raise GateError(
                "P0 任务清单摘要与 Q0 冻结记录不一致："
                f"{p0_digest} != {frozen_p0}"
            )
        p0_summary_path = reports_dir / "P0_summary.json"
        if not p0_summary_path.is_file():
            raise GateError(f"P1 启动需要 P0 摘要：{p0_summary_path}")
        p0_summary_digest = sha256_file(p0_summary_path)
        frozen_summary = str(freeze.get("p0_summary_sha256") or "")
        if frozen_summary.lower() != p0_summary_digest:
            raise GateError(
                "P0 摘要与 Q0 冻结记录不一致："
                f"{p0_summary_digest} != {frozen_summary}"
            )
        result.update(
            {
                "freeze_path": freeze_path,
                "freeze_sha256": sha256_file(freeze_path),
                "p0_tasks_sha256": p0_digest,
                "p0_summary_sha256": p0_summary_digest,
                "environment": dict(freeze.get("environment") or {}),
                "code_identity_hash": frozen_code,
                "code_commit": freeze.get("code_commit"),
                "checks": sorted(FREEZE_CHECKS),
            }
        )
        return result

    # P2–P4 与 P1 共用同一条阶段启动身份前置：Q0 冻结记录与当前代码/
    # 环境必须一致（verify_current=True）。该全局冻结校验先于任何阶段
    # 特有约束，也先于运行器对“空任务计划直接成功”的短路（运行器在
    # _run_locked 之前调用本函数），因此 resume/dry-run/空计划都不豁免。
    freeze_path, freeze = _validate_start_freeze(
        config, root, campaign, repo_root=Path(repo_root)
    )
    result.update(
        {
            "freeze_path": freeze_path,
            "freeze_sha256": sha256_file(freeze_path),
            "environment": dict(freeze.get("environment") or {}),
            "code_identity_hash": str(
                freeze.get("code_identity_hash") or ""
            ).lower(),
            "code_commit": freeze.get("code_commit"),
            "checks": sorted(FREEZE_CHECKS),
        }
    )
    previous = _check_previous_decision(
        config,
        root,
        phase,
        tasks,
        repo_root=Path(repo_root),
        previous_rows=previous_rows,
    )
    result.update(previous)
    if phase == "P4":
        result.update(
            _check_p4_lock(config, root, tasks, previous["decision"])
        )
    return result
