"""R1D 时序对照 experiment（v2 合同 / v1 legacy 只读）提取器。

本模块是 R1-fix 返修后的提取器实现，只读扫描协调器产出的 experiment root
（``expansion.json``、``run.json`` 与 ``cases/<case_id>/attempt-NNNN``），生成四份
分析产物：

- ``attempts.csv``：每个实际存在的 attempt 一行（attempt 级事实）；
- ``cases.csv``：每个预定 case 恒一行（含未执行 case，保证分母不缩水）；
- ``pairs.csv``：每个预定 pair 恒一行（任一侧缺失也保留）；
- ``completeness.json``：完整性、身份/后端一致性、legacy 状态与异常摘要。

判定口径（冻结口径，均以“未知不等于 0/False”为准）：

- 主分析 attempt 恒为 ``attempt_id == 0``（目录名 ``attempt-0000``）；重试 attempt 只
  追加为 ``retry_attempt_ids``，**绝不**提升为主分析，也不做 best-of。主分析缺失或
  无效时主字段留空（CSV）或 ``null``（JSON），8 case / 4 pair 的分母恒定。
- 原始摘要与身份：先校验 attempt 自己的 ``case.json``（v2 用
  ``scripts.exp.r1d_timing_contract.validate_case_document``；v1 legacy 用
  ``validate_legacy_case``），再核对 ``completion.artifacts`` 记录路径/大小/sha256
  与实际文件逐字节相符，并核对 payload 的 schema、backend、四类任务输入、timing
  schema/spec 以及 completion 与 payload 的冲突。任何不一致都标记
  ``status="invalid"`` 并把两处原始值写进 ``reason`` 与对应列，不选“较好来源”。
- achievement 只有“证据齐全且逐项为真”才记 ``1``；明确为假记 ``0``；证据缺失、
  未知或 legacy 不可证明一律记空字符串，并把原因写入 ``missing_fields``。v1 legacy
  工件的 ``overall_attempt_success`` 一律记 unknown（不得当成为 1）。
- 三类墙钟严格分列：端到端进程墙钟（``process.json``）、主段墙钟
  （``timing_report.wall_time_s``）、payload 墙钟（``payload.wall_time_s``），互不
  代填；``wrapper_wall_s`` 来自 ``run.json`` 的包装器记录，缺失即 unknown。
- JT 归因：``all_jt_*`` 保留 ``timing_report.jt`` 的原始语义；fallback 步只有在
  ``control_source=="buffer_fallback"``、``plan_id`` 属于已接纳（decision=applied）
  计划且 ``physical_step`` 可定位时才计入 ``exhausted_jt_*``；无法归因的 fallback
  步数单列 ``jt_unattributed_steps``，对应秒数保持 unknown（不能当 0）；controls 的
  ``physical_step`` 必须为整数且严格递增，否则整体归因记 ``invalid_controls``。

CSV 列顺序分两组：前 53 列是 v1 报告沿用的旧列（顺序保持不变），随后依次追加
R1-03（``is_first_attempt``）、R1-02（身份/摘要/后端/物理）、R1-04（进程/资源/
包装器）、R1-08（JT 归因与新增取数）三组新列，最后仍是 ``missing_fields`` /
``reason`` 两个汇总列。所有布尔列输出 ``1``/``0``，未知输出空字符串；JSON 产物中
未知保持 ``null``。legacy v1 数据可提取（原始 pilot 是 v1 工件，未重跑），v2 是未来
合同，两者同时支持；legacy 无法证明的字段只允许 ``legacy_unprovable`` / 空。

只依赖标准库、``scripts.exp.r1d_tuning_schema`` 与
``scripts.exp.r1d_timing_contract``，不导入 ``src``/MuJoCo，不重算评分，不触发仿真。

命令行用法::

    python -m scripts.extract.extract_r1d_timing_comparison \
        --root PATH --output-dir PATH
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.exp import r1d_timing_contract as contract
from scripts.exp import r1d_timing_evidence as evidence
from scripts.exp.r1d_tuning_schema import atomic_write_json, canonical_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: 当前提取器/合同工具版本（v2）。
TOOL_VERSION = contract.TOOL_VERSION
#: 第 1 轮 pilot 的 legacy 工具版本（只读识别，不作为“已验证”）。
LEGACY_TOOL_VERSION = contract.LEGACY_TOOL_VERSION

EXPANSION_SCHEMA = contract.EXPANSION_SCHEMA
LEGACY_EXPANSION_SCHEMA = contract.LEGACY_EXPANSION_SCHEMA
CASE_SCHEMA = contract.CASE_SCHEMA
LEGACY_CASE_SCHEMA = contract.LEGACY_CASE_SCHEMA
COMPLETION_SCHEMA = contract.COMPLETION_SCHEMA
LEGACY_COMPLETION_SCHEMA = contract.LEGACY_COMPLETION_SCHEMA
CONDITION_SCHEMA = contract.CONDITION_SCHEMA
LEGACY_CONDITION_SCHEMA = contract.LEGACY_CONDITION_SCHEMA
RUN_SCHEMA = contract.RUN_SCHEMA
#: legacy run.json 的 schema（contract 未提供常量，提取器只读识别用）。
LEGACY_RUN_SCHEMA = "r1d_timing_run_v1"
PROCESS_SCHEMA = "r1d_tuning_process_v1"
PAYLOAD_SCHEMA = "v12_episode_v2"
TIMING_SCHEMA = "r1d_timing_v1"
COMPLETENESS_SCHEMA = "r1d_timing_completeness_v2"
SUMMARY_SCHEMA = "r1d_timing_extraction_summary_v2"

#: payload.input_sha256 与 case.input_files 需要对账的四个任务输入角色。
INPUT_ROLES: tuple[str, ...] = tuple(contract.INPUT_ROLES)

#: 期望后端三层事实（不在提取器里重写，只核对）。
EXPECTED_BACKEND: Mapping[str, Any] = contract.EXPECTED_BACKEND

#: completion.json 允许的 status 取值。
COMPLETION_STATUSES: frozenset[str] = frozenset(
    {"completed", "timeout", "error", "interrupted"}
)

#: 明确失败类状态（计入分母；overall_attempt_success 记 0）。
FAILED_ATTEMPT_STATUSES: frozenset[str] = frozenset(
    {"timeout", "error", "interrupted"}
)

#: 证据缺失类状态（overall_attempt_success 记空，不当作失败）。
MISSING_ATTEMPT_STATUSES: frozenset[str] = frozenset(
    {"unconfirmed", "missing_completion"}
)

#: completeness.failed_case_ids 使用的失败终态。
FAILED_CASE_STATUSES: frozenset[str] = frozenset(
    {"timeout", "error", "interrupted", "invalid"}
)

#: timing_report.spec 必须与科学条件 timing 逐字段一致的键。
TIMING_SPEC_KEYS: tuple[str, ...] = (
    "prepare_wait_s",
    "first_response_delay_s",
    "replan_delay_cycle_s",
    "exhaustion_policy",
)

#: 后端核心四键（payload.backend 与 completion.backend 冲突核对用）。
BACKEND_CORE_KEYS: tuple[str, ...] = (
    "requested",
    "effective",
    "solver_backend",
    "finite_difference",
)

#: completion.artifacts 允许的角色与其唯一规范相对路径（R2-02 角色/路径绑定）。
ARTIFACT_ROLE_PATHS: Mapping[str, str] = {
    "payload": "v12_episode/v12_episode.json",
    "trajectory": "v12_episode/v12_episode.npz",
    "snapshot": "v12_episode/snapshot/manifest.json",
}

#: run.json 中“跳过已核验终态”的追加状态：不带执行时钟/资源事实，不得当资源证据。
RUN_SKIPPED_STATUS = "skipped_resumed"

#: 同一 (case_id, attempt_id) 存在多条执行记录时必须相互一致的核对字段（R2-01）。

#: pair 实际执行事实比较的 payload 事实键（R2-04，固定顺序便于缺失名可读）。
PAIR_ACTUAL_FACT_KEYS: tuple[str, ...] = (
    "physics_identity_hash",
    "assets_digest",
    "model_sha256",
    "scene_snapshot_sha256",
    "ball_initial_position_sha256",
    "ball_initial_velocity_sha256",
)

#: JT 效应可观测门禁允许的主分析终态（R2-04）。
PAIR_EFFECT_STATUSES: frozenset[str] = frozenset({"completed", "timeout", "error"})

#: 合同事实核验的七项物理/资产/初始球事实名（R3-04，顺序与合同输出一致）。
PAYLOAD_FACT_NAMES: tuple[str, ...] = (
    "scene_snapshot_digest",
    "assets_digest",
    "physics_structure",
    "ball_physics_scene_config",
    "scene_snapshot_condition",
    "ball_initial",
    "snapshot_manifest",
)

#: pair 两侧主分析 attempt 都必须逐侧 match 的合同事实（R3-04）。
PAIR_REQUIRED_PAYLOAD_FACTS: tuple[str, ...] = (
    "physics_structure",
    "assets_digest",
    "scene_snapshot_digest",
    "ball_initial",
)

#: 缺失占位符（与 None 区分）。
_ABSENT = object()


class ExtractError(ValueError):
    """root 结构或输入合同不满足提取前提（CLI 退出码 2）。"""


# --------------------------------------------------------------------------- #
# CSV 列定义（旧列顺序保持不变，新列按分组追加，汇总列恒在末尾）
# --------------------------------------------------------------------------- #

#: attempts.csv 旧列（v1 报告沿用，顺序冻结）。
_OLD_ATTEMPT_FIELDS: tuple[str, ...] = (
    "case_id",
    "case_key",
    "pair_key",
    "mode",
    "delay_profile",
    "policy",
    "attempt_id",
    "is_primary",
    "status",
    "run_attempted",
    "overall_attempt_success",
    "served",
    "observation_complete",
    "sampling_complete",
    "contact_outcome",
    "eval_safe_complete_success",
    "eval_contact_success",
    "eval_settle_ok",
    "eval_status",
    "eval_failure_reason",
    "first_plan_accepted",
    "accepted_plans",
    "rejected_total",
    "first_response_delay_s",
    "replan_delay_cycle_s",
    "jt_cumulative_steps",
    "jt_longest_run_steps",
    "jt_cumulative_s",
    "jt_longest_s",
    "jt_attribution",
    "exhausted_jt_steps",
    "exhausted_jt_s",
    "exhausted_jt_segments",
    "plan_exhausted",
    "policy_stop_steps",
    "stop_reason",
    "planning_terminal_reason",
    "backend_requested",
    "backend_effective",
    "finite_difference",
    "config_solver_backend",
    "identity_sha256",
    "process_exit_code",
    "timed_out",
    "interrupted",
    "episode_wall_s",
    "main_phase_wall_s",
    "payload_wall_time_s",
    "deadline_exceeded",
    "payload_path",
    "payload_sha256",
    "missing_fields",
    "reason",
)

#: attempts.csv 新增列：R1-03 主分析固定 attempt 0。
_R103_FIELDS: tuple[str, ...] = ("is_first_attempt",)

#: attempts.csv 新增列：R1-02 原始摘要与身份校验。
_R102_FIELDS: tuple[str, ...] = (
    "case_identity_sha256",
    "completion_identity_sha256",
    "derived_case_key",
    "completion_case_key",
    "condition_schema",
    "legacy_case",
    "identity_verified",
    "identity_evidence",
    "input_sha256_match",
    "artifact_digest_match",
    "artifact_roles",
    "tool_closure_match",
    "science_closure_match",
    "tool_closure_sha256",
    "science_closure_sha256",
    "science_code_provenance",
    "tool_version",
    "completion_schema",
    "completion_status",
    "payload_status",
    "payload_execution_outcome",
    "backend_match",
    "completion_served",
    "payload_served",
    "completion_backend_core",
    "completion_eval_safe_complete_success",
    "completion_eval_contact_success",
    "completion_eval_settle_ok",
    "completion_payload_conflict",
    "payload_asset_status",
    "payload_asset_digest",
    "physics_identity_hash",
    "physics_identity_available",
    "effective_physics_sha256",
    "model_sha256",
    "assets_sha256",
    "scene_snapshot_sha256",
    "ball_initial_sha256",
    "ball_initial_position_sha256",
    "ball_initial_velocity_sha256",
)

#: attempts.csv 新增列：R1-04 整体成功与完整性（进程/资源/包装器）。
_R104_FIELDS: tuple[str, ...] = (
    "process_schema",
    "process_state",
    "process_error",
    "process_cleanup_error",
    "worker_wall_s",
    "wrapper_wall_s",
    "resource_complete",
    "run_attempt_status",
    "run_completion_sha256_match",
)

#: attempts.csv 新增列：R1-08 JT 归因与新增取数。
_R108_FIELDS: tuple[str, ...] = (
    "jt_cumulative_steps_all",
    "jt_longest_run_steps_all",
    "jt_cumulative_s_all",
    "jt_longest_s_all",
    "jt_unattributed_steps",
    "exhausted_jt_longest_segment_steps",
    "exhausted_jt_segments_json",
    "buffered_fallback_steps",
    "jt_onset_control_step",
    "policy_stop_start_step",
    "plan_exhausted_source",
    "first_plan_control_step",
    "first_plan_apply_runtime_s",
    "first_plan_apply_step",
    "request_count",
    "rejected_reasons",
    "ignored_requests",
    "observation_steps",
    "main_cutoff_step",
    "execution_total_steps",
    "execution_safe_steps",
    "execution_completed_execute_calls",
    "planning_failed",
    "planner_error",
    "record_errors_count",
    "recovery_hold_steps",
    "follow_through_triggered",
    "follow_through_control_count",
    "contact_step",
    "contact_control_source",
    "contact_plan_id",
    "contact_control_alignment",
    "explicit_failure_fields",
)

#: attempts.csv 固定列（顺序即 schema）。
ATTEMPT_FIELDS: tuple[str, ...] = (
    *_OLD_ATTEMPT_FIELDS[:-2],
    *_R103_FIELDS,
    *_R102_FIELDS,
    *_R104_FIELDS,
    *_R108_FIELDS,
    "missing_fields",
    "reason",
)

#: cases.csv 旧列。
_OLD_CASE_FIELDS: tuple[str, ...] = (
    "case_id",
    "case_key",
    "pair_key",
    "mode",
    "delay_profile",
    "policy",
    "expected",
    "executed_attempts",
    "primary_attempt_id",
    "primary_status",
    "overall_case_success",
    "case_complete",
    "missing_fields",
    "reason",
)

#: cases.csv 新增列（主分析固定 attempt 0 后的显式状态）。
_CASE_NEW_FIELDS: tuple[str, ...] = (
    "case_first_attempt_present",
    "case_terminal_status",
    "retry_attempt_ids",
    "primary_identity_verified",
    "primary_condition_schema",
    "primary_legacy_case",
)

#: cases.csv 固定列。
CASE_FIELDS: tuple[str, ...] = (
    *_OLD_CASE_FIELDS[:-2],
    *_CASE_NEW_FIELDS,
    "missing_fields",
    "reason",
)

#: pairs.csv 旧列。
_OLD_PAIR_FIELDS: tuple[str, ...] = (
    "pair_key",
    "mode",
    "delay_profile",
    "jt_case_id",
    "stop_case_id",
    "jt_primary_present",
    "stop_primary_present",
    "pair_complete",
    "jt_exhausted_steps",
    "stop_exhausted_steps",
    "jt_exhausted_s",
    "stop_exhausted_s",
    "jt_buffered_fallback_steps",
    "stop_buffered_fallback_steps",
    "jt_accepted_plans",
    "stop_accepted_plans",
    "jt_first_plan_accepted",
    "stop_first_plan_accepted",
    "jt_safe_complete_success",
    "stop_safe_complete_success",
    "jt_contact_outcome",
    "stop_contact_outcome",
    "jt_effect_observable",
)

#: pairs.csv 新增列（身份匹配、配对准入与证据可定位性）。
_PAIR_NEW_FIELDS: tuple[str, ...] = (
    "pair_identity_match",
    "pair_structure_match",
    "pair_condition_sha256",
    "pair_analysis_eligible",
    "jt_plan_exhausted",
    "stop_plan_exhausted",
    "jt_exhausted_jt_steps",
    "stop_exhausted_jt_steps",
    "jt_observation_complete",
    "stop_observation_complete",
    "jt_jt_attribution",
    "stop_jt_attribution",
)

#: pairs.csv 固定列。
PAIR_FIELDS: tuple[str, ...] = (
    *_OLD_PAIR_FIELDS,
    *_PAIR_NEW_FIELDS,
    "missing_fields",
)


# --------------------------------------------------------------------------- #
# 通用小工具（只读、无副作用）
# --------------------------------------------------------------------------- #
def _is_int(value: Any) -> bool:
    """判断是否为真正的整数（排除 bool）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """判断是否为有限数值（排除 bool）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _strict_bool(value: Any) -> bool | None:
    """严格布尔值；非 bool 返回 None（0/1 不当作布尔）。"""
    return value if isinstance(value, bool) else None


def _text(value: Any) -> str:
    """把标量转成 CSV 文本：None→空，bool→1/0，数值原样。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    return ""


def _optional_int(value: Any) -> int | None:
    """整数读取（排除 bool；CSV 文本里的十进制整数字符串也接受）。"""
    if _is_int(value):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped.lstrip("+-").isdigit():
            try:
                return int(stripped, 10)
            except ValueError:
                return None
    return None


def _sha256_bytes(raw: bytes) -> str:
    """计算字节 sha256 十六进制摘要。"""
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    """分块计算文件 sha256。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error_message(value: Any) -> str:
    """把 completion/process 的 error 字段归一成可读文本。"""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        message = value.get("message", value.get("error"))
        if isinstance(message, str):
            return message.strip()
        kind = value.get("type")
        if isinstance(kind, str):
            return kind.strip()
    return ""


def _read_json_state(path: Path) -> tuple[Any | None, str, str | None]:
    """读取 JSON 文件并返回 (数据, 状态, 错误)；状态为 absent/ok/bad。"""
    if not path.is_file():
        return None, "absent", None
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, "bad", f"读取失败：{exc}"
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError) as exc:
        return None, "bad", f"解析失败：{exc}"
    return data, "ok", None


def _relative_posix(path: Path, root: Path) -> str:
    """返回 path 相对 root 的 POSIX 字符串；不在 root 下时退回绝对 POSIX。"""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _generated_utc() -> str:
    """当前 UTC 时间（秒级 ISO8601）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, str]]
) -> None:
    """原子写 CSV（先写同目录临时文件，再替换目标）。"""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(fieldnames), extrasaction="raise"
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row.get(name, "") for name in fieldnames})
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _tri_text(value: bool | None) -> str:
    """三态布尔转 CSV 文本：True→1，False→0，None→空。"""
    if value is None:
        return ""
    return "1" if value else "0"


def _tri_and(
    checks: Sequence[tuple[str, bool | None]],
) -> tuple[str, list[str], list[str]]:
    """三态合取：返回 (文本, 未知字段名, 明确失败字段名)。"""
    unknown: list[str] = []
    false_names: list[str] = []
    for name, value in checks:
        if value is None:
            unknown.append(name)
        elif not value:
            false_names.append(name)
    if false_names:
        return "0", unknown, false_names
    if unknown:
        return "", unknown, []
    return "1", [], []


def _payload_fact_value(entry: Any) -> bool | None:
    """合同事实证据条目的三态值：match→True，mismatch→False，其余 None。"""
    if not isinstance(entry, Mapping):
        return None
    status = entry.get("status")
    if status == "match":
        return True
    if status == "mismatch":
        return False
    return None


# --------------------------------------------------------------------------- #
# expansion / case / run 读取
# --------------------------------------------------------------------------- #
@dataclass
class _CaseSpec:
    """expansion.json 中一个预定 case 的只读解析结果。"""

    case_id: str
    identity_sha256: str
    raw: Mapping[str, Any]
    kind: str = "unknown"  # "v2" | "legacy" | "unknown"
    schema: str = ""
    condition: Mapping[str, Any] | None = None
    validation_state: str = "unknown"  # "ok" | "invalid" | "unknown_schema"
    validation_error: str | None = None


@dataclass
class _Expansion:
    """expansion.json 的只读解析结果。"""

    path: Path
    raw: Mapping[str, Any]
    legacy: bool
    schema: str
    tool_version: str
    cases: list[_CaseSpec] = field(default_factory=list)
    pairs: list[dict[str, Any]] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)

    def case_spec(self, case_id: str) -> _CaseSpec | None:
        """按 case_id 取预定 case；不存在返回 None。"""
        for spec in self.cases:
            if spec.case_id == case_id:
                return spec
        return None


@dataclass
class _Run:
    """run.json（包装器记录）的只读解析结果。

    同时支持两种 cases 结构：
    - v1 legacy 嵌套格式：cases 每项是 case 级记录（含 case_id 与 attempts 列表）；
    - 当前生产扁平追加格式：cases 每项就是一个 attempt 记录（含 case_id 与
      attempt_id，resume 会额外追加 status="skipped_resumed" 的行）。
    """

    path: Path
    raw: Mapping[str, Any] | None = None
    schema: str = ""
    available: bool = False
    #: legacy 嵌套格式的 case 级记录（仅用于兼容读取；生产无 case 级记录）。
    case_records: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: attempt 记录：键 (case_id, attempt_id)，值按出现顺序保留全部记录。
    attempt_records: dict[tuple[str, int], list[dict[str, Any]]] = field(
        default_factory=dict
    )
    anomalies: list[str] = field(default_factory=list)


def _load_expansion(root: Path) -> _Expansion:
    """读取并校验 root/expansion.json，结构性错误抛 ExtractError。

    Args:
        root: 协调器产出的 experiment root。

    Returns:
        解析后的 ``_Expansion``；case 文档校验失败不抛错，而是记录到
        ``_CaseSpec.validation_state``（attempt 级校验仍独立进行）。

    Raises:
        ExtractError: root/expansion.json 结构不符合提取前提。
    """
    if not root.exists():
        raise ExtractError(f"root 目录不存在：{root}")
    if not root.is_dir():
        raise ExtractError(f"root 不是目录：{root}")
    expansion_path = root / "expansion.json"
    if not expansion_path.is_file():
        raise ExtractError(f"缺少 expansion.json：{expansion_path}")
    try:
        expansion = json.loads(expansion_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise ExtractError(f"expansion.json 读取失败：{exc}") from exc
    if not isinstance(expansion, dict):
        raise ExtractError("expansion.json 顶层必须是 JSON 对象")

    anomalies: list[str] = []
    schema = expansion.get("schema")
    if schema == EXPANSION_SCHEMA:
        legacy = False
    elif schema == LEGACY_EXPANSION_SCHEMA:
        legacy = True
    else:
        raise ExtractError(
            f"expansion.schema 不符：{schema!r}（期望 {EXPANSION_SCHEMA!r} 或 "
            f"{LEGACY_EXPANSION_SCHEMA!r}）"
        )
    tool_version = expansion.get("tool_version")
    tool_version_text = tool_version if isinstance(tool_version, str) else ""
    if legacy and tool_version_text != LEGACY_TOOL_VERSION:
        anomalies.append(
            f"legacy expansion 的 tool_version={tool_version_text!r}，"
            f"期望 {LEGACY_TOOL_VERSION!r}"
        )
    if not legacy and tool_version_text and tool_version_text != TOOL_VERSION:
        anomalies.append(
            f"expansion.tool_version={tool_version_text!r} 与提取器工具版本 "
            f"{TOOL_VERSION!r} 不一致（仍按 v2 合同解析）"
        )

    raw_cases = expansion.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ExtractError("expansion.cases 缺失或为空")
    raw_pairs = expansion.get("pairs")
    if not isinstance(raw_pairs, list):
        raise ExtractError("expansion.pairs 缺失或不是列表")

    case_specs = _load_case_specs(raw_cases, legacy=legacy, anomalies=anomalies)
    case_ids = {spec.case_id for spec in case_specs}
    pairs = _load_pairs(raw_pairs, case_ids)
    return _Expansion(
        path=expansion_path,
        raw=expansion,
        legacy=legacy,
        schema=str(schema),
        tool_version=tool_version_text,
        cases=case_specs,
        pairs=pairs,
        anomalies=anomalies,
    )


def _load_case_specs(
    raw_cases: Sequence[Any], *, legacy: bool, anomalies: list[str]
) -> list[_CaseSpec]:
    """校验 expansion.cases 结构并逐个尝试文档级校验。"""
    specs: list[_CaseSpec] = []
    seen: set[str] = set()
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, dict):
            raise ExtractError(f"expansion.cases[{index}] 不是 JSON 对象")
        case_id = raw_case.get("case_id")
        identity = raw_case.get("identity_sha256")
        if not isinstance(case_id, str) or not case_id:
            raise ExtractError(f"expansion.cases[{index}].case_id 缺失或非法")
        if not isinstance(identity, str) or not identity:
            raise ExtractError(f"expansion.cases[{index}].identity_sha256 缺失或非法")
        if case_id in seen:
            raise ExtractError(f"expansion.cases 中 case_id 重复：{case_id}")
        seen.add(case_id)
        specs.append(_inspect_case_spec(raw_case, case_id, identity, anomalies=anomalies))
    if legacy:
        modern = [spec.case_id for spec in specs if spec.kind == "v2"]
        if modern:
            anomalies.append(
                "expansion 为 legacy v1，但下列 case 文档已是 v2："
                + ",".join(modern)
            )
    else:
        old = [spec.case_id for spec in specs if spec.kind == "legacy"]
        if old:
            anomalies.append(
                "expansion 为 v2，但下列 case 文档仍是 legacy v1："
                + ",".join(old)
            )
    return specs


def _inspect_case_spec(
    raw_case: Mapping[str, Any],
    case_id: str,
    identity: str,
    *,
    anomalies: list[str],
) -> _CaseSpec:
    """对单个预定 case 做文档级校验（不抛错，失败写入 validation 状态）。"""
    schema = raw_case.get("schema")
    spec = _CaseSpec(
        case_id=case_id,
        identity_sha256=identity,
        raw=raw_case,
        schema=schema if isinstance(schema, str) else "",
    )
    if schema == CASE_SCHEMA:
        spec.kind = "v2"
        try:
            spec.condition = dict(contract.validate_case_document(raw_case))
            spec.validation_state = "ok"
        except contract.ContractError as exc:
            spec.validation_state = "invalid"
            spec.validation_error = f"v2 case 文档校验失败：{exc}"
    elif schema == LEGACY_CASE_SCHEMA:
        spec.kind = "legacy"
        try:
            spec.condition = dict(contract.validate_legacy_case(raw_case))
            spec.validation_state = "ok"
        except contract.ContractError as exc:
            spec.validation_state = "invalid"
            spec.validation_error = f"legacy case 文档校验失败：{exc}"
    else:
        spec.kind = "unknown"
        spec.validation_state = "unknown_schema"
        spec.validation_error = f"未知 case schema：{schema!r}"
    if spec.validation_state != "ok":
        anomalies.append(f"{case_id}: {spec.validation_error}")
    return spec


def _load_pairs(
    raw_pairs: Sequence[Any], case_ids: set[str]
) -> list[dict[str, Any]]:
    """校验 expansion.pairs 结构与其引用的 case 是否存在。"""
    pairs: list[dict[str, Any]] = []
    for index, raw_pair in enumerate(raw_pairs):
        if not isinstance(raw_pair, dict):
            raise ExtractError(f"expansion.pairs[{index}] 不是 JSON 对象")
        pair_key = raw_pair.get("pair_key")
        if not isinstance(pair_key, str) or not pair_key:
            raise ExtractError(f"expansion.pairs[{index}].pair_key 缺失或非法")
        for name in ("jt_case_id", "stop_case_id"):
            value = raw_pair.get(name)
            if not isinstance(value, str) or not value:
                raise ExtractError(f"expansion.pairs[{index}].{name} 缺失或非法")
            if value not in case_ids:
                raise ExtractError(
                    f"expansion.pairs[{index}].{name} 引用未知 case：{value}"
                )
        pairs.append(dict(raw_pair))
    return pairs


def _load_run(root: Path) -> _Run:
    """读取 root/run.json（包装器记录）；缺失/损坏只记异常，不抛 ExtractError。"""
    run = _Run(path=root / "run.json")
    data, state, error = _read_json_state(run.path)
    if state == "absent":
        run.anomalies.append(
            "缺少 run.json：包装器端到端证据不可得（resource_complete/wrapper_wall_s 记 unknown）"
        )
        return run
    if state == "bad":
        run.anomalies.append(f"run.json 不可用：{error}")
        return run
    if not isinstance(data, dict):
        run.anomalies.append("run.json 顶层不是对象")
        return run
    run.raw = data
    run.available = True
    schema = data.get("schema")
    run.schema = schema if isinstance(schema, str) else ""
    if run.schema not in {RUN_SCHEMA, LEGACY_RUN_SCHEMA}:
        run.anomalies.append(
            f"run.schema 不受支持：{run.schema!r}（仍尽量读取包装器字段）"
        )
    raw_cases = data.get("cases")
    if isinstance(raw_cases, list):
        for index, item in enumerate(raw_cases):
            if not isinstance(item, dict):
                run.anomalies.append(f"run.cases[{index}] 不是对象（已忽略）")
                continue
            case_id = item.get("case_id")
            if not isinstance(case_id, str) or not case_id:
                run.anomalies.append(f"run.cases[{index}] 缺少 case_id（已忽略）")
                continue
            attempt_id_value = item.get("attempt_id")
            nested_attempts = item.get("attempts")
            if _is_int(attempt_id_value):
                # 当前生产格式：cases 每项就是一个 attempt 记录（扁平追加）。
                run.attempt_records.setdefault(
                    (case_id, int(attempt_id_value)), []
                ).append(item)
            elif isinstance(nested_attempts, list):
                # v1 legacy（以及旧测试）格式：case 级记录内嵌 attempts 列表。
                run.case_records[case_id] = item
                for sub_index, sub_item in enumerate(nested_attempts):
                    if not isinstance(sub_item, dict):
                        run.anomalies.append(
                            f"run.cases[{index}].attempts[{sub_index}] 不是对象（已忽略）"
                        )
                        continue
                    sub_attempt_id = sub_item.get("attempt_id")
                    if not _is_int(sub_attempt_id):
                        run.anomalies.append(
                            f"run.cases[{index}].attempts[{sub_index}] 缺少 attempt_id"
                            "（已忽略）"
                        )
                        continue
                    run.attempt_records.setdefault(
                        (case_id, int(sub_attempt_id)), []
                    ).append(sub_item)
            else:
                run.anomalies.append(
                    f"run.cases[{index}] 既非扁平 attempt 记录也非嵌套 case 记录"
                    "（已忽略）"
                )
    else:
        run.anomalies.append("run.cases 缺失或不是列表（包装器证据不完整）")
    return run


class _Attempt:
    """单个 attempt 目录的只读分析与 CSV 行构造。

    该对象不做任何写入；状态/身份/整体/效应/缺失/无效原因/冲突/工件/payload/
    进程等判定事实统一来自 ``self.report``（EvidenceReport），提取器只保留
    展示投影、本地缺失字段与派生缓存。
    """

    def __init__(
        self,
        root: Path,
        *,
        case_spec: _CaseSpec,
        attempt_id: int,
        attempt_dir: Path,
        closure_cache: dict[str, dict[str, Any]],
        run_evidence: evidence.RunAttemptEvidence | None = None,
    ) -> None:
        self.root = root
        self.case_spec = case_spec
        self.case = case_spec.raw
        self.case_id = case_spec.case_id
        self.attempt_id = attempt_id
        self.attempt_dir = attempt_dir
        self.closure_cache = closure_cache
        self.run_evidence = run_evidence
        self.is_primary = attempt_id == 0
        # 统一证据结论：每个 attempt 只调用一次 evaluate_attempt_evidence；
        # 判定事实直接读该报告，提取器不再复制镜像字段。
        self.report: evidence.EvidenceReport
        # 提取侧本地路径（证据报告只给解析后的 Mapping，不重复路径）。
        self.payload_file = self.attempt_dir / "v12_episode" / "v12_episode.json"
        # 提取侧发现、但报告 missing_fields 未列出的缺失字段（保持追加顺序）。
        self._local_missing: list[str] = []
        # 派生结果缓存。
        self._controls_cache: (
            tuple[list[dict[str, Any]] | None, bool] | None
        ) = None
        self._jt_facts_cache: dict[str, str] | None = None
        self._plan_exhausted_cache: str | None = None
        self._plan_exhausted_source_cache = ""
        self._contact_alignment_cache: dict[str, str] | None = None
        self._first_plan_accepted_cache: str | None = None
        self._row_cache: dict[str, str] | None = None

        self._evaluate_evidence()

    # ---------------------------- 记录工具 ---------------------------- #
    def _mark_missing(self, field_name: str) -> None:
        """记录提取侧发现的缺失字段（报告已有字段不重复追加、保持先后顺序）。"""
        if field_name in self.report.missing_fields:
            return
        if field_name not in self._local_missing:
            self._local_missing.append(field_name)

    # ---------------------------- 统一证据评估 ---------------------------- #
    def _evaluate_evidence(self) -> None:
        """调用统一证据模块一次，保存 EvidenceReport 作为唯一判定来源。

        状态/身份/整体/效应/缺失/无效原因/冲突/工件/payload/进程/评价一致性
        均由 ``scripts.exp.r1d_timing_evidence`` 判定；本对象只读该报告。
        """
        self.report = evidence.evaluate_attempt_evidence(
            self.attempt_dir,
            attempt_id=self.attempt_id,
            case_id=self.case_id,
            expectation=self._case_expectation(),
            run_evidence=self.run_evidence,
            project_root=PROJECT_ROOT,
            closure_cache=self.closure_cache,
            verify_closures=True,
        )

    def _case_expectation(self) -> evidence.CaseExpectation:
        """由 expansion 的预定 case 构造权威证据期望（与协调器同源）。"""
        raw = self.case_spec.raw if isinstance(self.case_spec.raw, Mapping) else {}
        condition = self.case_spec.condition
        timing: Mapping[str, Any] | None = None
        if isinstance(condition, Mapping):
            candidate = condition.get("timing")
            if isinstance(candidate, Mapping):
                timing = candidate
        if timing is None:
            candidate = raw.get("timing")
            if isinstance(candidate, Mapping):
                timing = candidate
        case_key = raw.get("case_key")
        scenario_sha256 = raw.get("scenario_sha256")
        return evidence.CaseExpectation(
            kind=self.case_spec.kind,
            condition=condition,
            identity_sha256=self.case_spec.identity_sha256,
            case_key=case_key if isinstance(case_key, str) else "",
            scenario_sha256=scenario_sha256 if isinstance(scenario_sha256, str) else "",
            timing=timing,
            validation_state="ok",
        )

    # ---------------------------- 展示投影 ---------------------------- #
    def _display_status(self) -> str:
        """行状态投影：统一证据判定为 invalid/冲突时，沿用旧提取器语义记 invalid。"""
        report = self.report
        if report.status == "invalid" or report.invalid_reasons or report.conflicts:
            return "invalid"
        return report.status

    def _overall_success(self) -> str:
        """整体成功三态文本：invalid 行按旧语义记 unknown，其余采用证据结论。"""
        if self._display_status() == "invalid":
            return ""
        return self.report.overall_success

    def _completion_case_key_text(self) -> str:
        """completion case_key 展示值：报告未给出时回退原始 completion 文档。"""
        report = self.report
        if report.completion_case_key:
            return report.completion_case_key
        completion = report.completion
        if isinstance(completion, Mapping):
            document_case_key = completion.get("case_key")
            if isinstance(document_case_key, str):
                return document_case_key
        return ""

    def _physics_identity_available_text(self) -> str:
        """物理身份可用性展示值：证据为 true/false 文本，CSV 旧列用 1/0。"""
        return {
            "true": "1",
            "false": "0",
        }.get(self.report.physics_identity_available, "")

    def _science_code_provenance_text(self) -> str:
        """科学代码来源展示值：dirty→dirty_unverifiable、clean→clean、未知留空。"""
        dirty = self.report.case.science_code_dirty
        if dirty is True:
            return "dirty_unverifiable"
        if dirty is False:
            return "clean"
        return ""

    # ---------------------------- 派生：JT 归因 ---------------------------- #
    def _control_sequence(
        self,
    ) -> tuple[list[dict[str, Any]] | None, bool]:
        """返回 (controls 列表, physical_step 是否合法严格递增)。"""
        if self._controls_cache is not None:
            return self._controls_cache
        if self.report.timing is None:
            return None, False
        controls = self.report.timing.get("controls")
        if not isinstance(controls, list):
            self._mark_missing("controls")
            self._controls_cache = (None, False)
            return self._controls_cache
        sequence: list[dict[str, Any]] = []
        valid = True
        previous: int | None = None
        for index, control in enumerate(controls):
            if not isinstance(control, dict):
                self._mark_missing(f"controls[{index}]")
                valid = False
                continue
            step = control.get("physical_step")
            if not _is_int(step):
                self._mark_missing(f"controls[{index}].physical_step")
                valid = False
                continue
            if previous is not None and step <= previous:
                self._mark_missing("controls.physical_step（重复或乱序）")
                valid = False
            previous = step
            sequence.append(control)
        if not valid:
            self._controls_cache = (sequence, False)
        else:
            self._controls_cache = (sequence, True)
        return self._controls_cache

    def _jt_facts(self) -> dict[str, str]:
        """派生 all_jt / exhausted_jt / 归因段与首计划/停止控制步。"""
        if self._jt_facts_cache is not None:
            return self._jt_facts_cache
        facts: dict[str, str] = {
            "cumulative_steps": "",
            "cumulative_s": "",
            "longest_steps": "",
            "longest_s": "",
            "attribution": "",
            "exhausted_steps": "",
            "exhausted_s": "",
            "exhausted_segments": "",
            "longest_segment_steps": "",
            "segments_json": "",
            "unattributed_steps": "",
            "buffered_fallback_steps": "",
            "onset_control_step": "",
            "first_plan_control_step": "",
            "policy_stop_start_step": "",
        }
        if self.report.timing is None:
            self._jt_facts_cache = facts
            return facts

        jt = self.report.timing.get("jt")
        if isinstance(jt, Mapping):
            cumulative = jt.get("cumulative_steps")
            longest = jt.get("longest_run")
            if _is_int(cumulative):
                facts["cumulative_steps"] = str(cumulative)
                facts["cumulative_s"] = self._seconds_text(cumulative)
            else:
                self._mark_missing("jt.cumulative_steps")
            if _is_int(longest):
                facts["longest_steps"] = str(longest)
                facts["longest_s"] = self._seconds_text(longest)
            else:
                self._mark_missing("jt.longest_run")
        else:
            self._mark_missing("timing_report.jt")

        sequence, controls_valid = self._control_sequence()
        if not controls_valid:
            facts["attribution"] = "invalid_controls"
            self._jt_facts_cache = facts
            return facts

        requests_value = self.report.timing.get("requests")
        if not isinstance(requests_value, list):
            self._mark_missing("requests")
            self._jt_facts_cache = facts
            return facts
        requests: list[Any] = requests_value
        controls: list[dict[str, Any]] = sequence or []

        accepted_plan_ids: set[Any] = set()
        for request in requests:
            if not isinstance(request, Mapping):
                self._mark_missing("requests[i]")
                continue
            if request.get("decision") != "applied":
                continue
            plan_id = request.get("plan_id")
            if plan_id is not None:
                accepted_plan_ids.add(plan_id)
        facts["first_plan_control_step"] = self._first_control_step(
            controls, "accepted_plan"
        )
        if facts["first_plan_control_step"] == "":
            self._mark_missing("controls.accepted_plan")
        facts["onset_control_step"] = self._first_control_step(
            controls, "buffer_fallback"
        )
        if facts["onset_control_step"] == "" and self._policy_text() == "jt":
            self._mark_missing("controls.buffer_fallback")
        facts["policy_stop_start_step"] = self._first_control_step(
            controls, "policy_stop"
        )

        fallback_entries = [
            control
            for control in controls
            if control.get("control_source") == "buffer_fallback"
        ]
        facts["buffered_fallback_steps"] = str(len(fallback_entries))
        attributed_steps: list[int] = []
        for control in fallback_entries:
            plan_id = control.get("plan_id")
            if plan_id is None or plan_id not in accepted_plan_ids:
                continue
            step = control.get("physical_step")
            if _is_int(step):
                attributed_steps.append(step)
        total_fallback = len(fallback_entries)
        unattributed = total_fallback - len(attributed_steps)
        facts["unattributed_steps"] = str(unattributed)
        if total_fallback == 0:
            facts["attribution"] = "none"
            facts["exhausted_steps"] = "0"
            facts["exhausted_s"] = self._seconds_text(0)
            facts["exhausted_segments"] = "0"
            facts["longest_segment_steps"] = "0"
            facts["segments_json"] = "[]"
        elif not attributed_steps:
            facts["attribution"] = "unattributable"
            # 有 fallback 但 0 归因：exhausted 字段保持 unknown（不记 0）
        else:
            facts["attribution"] = "attributed" if unattributed == 0 else "partial"
            attributed_steps.sort()
            segments: list[dict[str, int]] = []
            start = previous = attributed_steps[0]
            for step in attributed_steps[1:]:
                if step == previous + 1:
                    previous = step
                    continue
                segments.append(
                    {
                        "start_step": start,
                        "end_step": previous,
                        "steps": previous - start + 1,
                    }
                )
                start = previous = step
            segments.append(
                {
                    "start_step": start,
                    "end_step": previous,
                    "steps": previous - start + 1,
                }
            )
            facts["exhausted_steps"] = str(len(attributed_steps))
            facts["exhausted_s"] = self._seconds_text(len(attributed_steps))
            facts["exhausted_segments"] = str(len(segments))
            facts["longest_segment_steps"] = str(
                max(segment["steps"] for segment in segments)
            )
            facts["segments_json"] = canonical_json(segments)
        self._jt_facts_cache = facts
        return facts

    def _first_control_step(
        self, controls: Sequence[Mapping[str, Any]], source: str
    ) -> str:
        """返回首个指定 control_source 的 physical_step 文本。"""
        for control in controls:
            if control.get("control_source") == source:
                step = control.get("physical_step")
                if _is_int(step):
                    return str(step)
        return ""

    # ---------------------------- 派生：plan_exhausted ---------------------------- #
    def _plan_exhausted(self) -> tuple[str, str]:
        """返回 (plan_exhausted 三态文本, 证据来源)。"""
        if self._plan_exhausted_cache is not None:
            return self._plan_exhausted_cache, self._plan_exhausted_source_cache
        if self.report.timing is None:
            self._plan_exhausted_cache = ""
            self._plan_exhausted_source_cache = ""
            return "", ""
        reasons: list[str] = []
        missing_blocks: list[str] = []
        for block_name in ("stop", "timed_stop", "planning_terminal"):
            block = self.report.timing.get(block_name)
            if not isinstance(block, Mapping):
                missing_blocks.append(block_name)
                continue
            if "reason" not in block:
                missing_blocks.append(f"{block_name}.reason")
                continue
            reasons.append(_text(block.get("reason")))
        for name in missing_blocks:
            self._mark_missing(name)

        declared = "plan_exhausted" in reasons
        distinct = {reason for reason in reasons if reason}
        facts = self._jt_facts()
        attributed_text = facts.get("exhausted_steps", "")
        if attributed_text.isdigit():
            attributed_positive: bool | None = int(attributed_text) > 0
        elif attributed_text == "":
            attributed_positive = None
        else:
            attributed_positive = None

        if declared and distinct and distinct != {"plan_exhausted"}:
            self._plan_exhausted_cache = ""
            self._plan_exhausted_source_cache = "conflict"
            self._mark_missing("plan_exhausted（reason 证据冲突）")
            return self._plan_exhausted_cache, self._plan_exhausted_source_cache
        if declared:
            self._plan_exhausted_cache = "1"
            self._plan_exhausted_source_cache = "reason"
            return self._plan_exhausted_cache, self._plan_exhausted_source_cache
        if attributed_positive is True:
            self._plan_exhausted_cache = "1"
            self._plan_exhausted_source_cache = "attributed_fallback"
            return self._plan_exhausted_cache, self._plan_exhausted_source_cache
        if missing_blocks:
            self._plan_exhausted_cache = ""
            self._plan_exhausted_source_cache = ""
            return "", ""
        self._plan_exhausted_cache = "0"
        self._plan_exhausted_source_cache = "none"
        return self._plan_exhausted_cache, self._plan_exhausted_source_cache

    # ---------------------------- 派生：接触控制对齐 ---------------------------- #
    def _contact_alignment(self) -> dict[str, str]:
        """把 evaluation.contact.contact_step 精确对齐到 controls 的物理步。"""
        if self._contact_alignment_cache is not None:
            return self._contact_alignment_cache
        result = {
            "contact_step": "",
            "contact_control_source": "",
            "contact_plan_id": "",
            "contact_control_alignment": "",
        }
        if self.report.timing is None:
            self._contact_alignment_cache = result
            return result
        evaluation = self.report.timing.get("evaluation")
        contact = evaluation.get("contact") if isinstance(evaluation, Mapping) else None
        contact_step = contact.get("contact_step") if isinstance(contact, Mapping) else None
        if not _is_int(contact_step):
            self._mark_missing("evaluation.contact.contact_step")
            result["contact_control_alignment"] = "missing_contact_step"
            self._contact_alignment_cache = result
            return result
        result["contact_step"] = str(contact_step)
        if contact_step < 0:
            # 评价合同用 -1 表示“本回合没有接触”，这是已知哨兵值而非缺失证据。
            result["contact_control_alignment"] = "no_contact"
            self._contact_alignment_cache = result
            return result
        sequence, controls_valid = self._control_sequence()
        if sequence is None:
            result["contact_control_alignment"] = "missing_controls"
            self._contact_alignment_cache = result
            return result
        if not controls_valid:
            result["contact_control_alignment"] = "invalid_controls"
            self._contact_alignment_cache = result
            return result
        matches = [
            control
            for control in sequence
            if control.get("physical_step") == contact_step
        ]
        if not matches:
            self._mark_missing(f"controls.physical_step={contact_step}")
            result["contact_control_alignment"] = "missing_step"
            self._contact_alignment_cache = result
            return result
        result["contact_control_source"] = _text(matches[0].get("control_source"))
        result["contact_plan_id"] = _text(matches[0].get("plan_id"))
        result["contact_control_alignment"] = "matched"
        self._contact_alignment_cache = result
        return result

    # ---------------------------- 派生：首计划接纳 ---------------------------- #
    def _first_plan_accepted(self) -> str:
        """计算 first_plan_accepted（三态文本 1/0/空）。"""
        if self._first_plan_accepted_cache is not None:
            return self._first_plan_accepted_cache
        if self.report.timing is None:
            self._first_plan_accepted_cache = ""
            return ""
        timing = self.report.timing
        served = _strict_bool(timing.get("served"))
        release = timing.get("release")
        outcome = release.get("outcome") if isinstance(release, Mapping) else None
        requests = timing.get("requests")
        controls = timing.get("controls")
        if served is None or outcome is None:
            self._mark_missing("first_plan_accepted")
            self._first_plan_accepted_cache = ""
            return ""
        if not isinstance(requests, list) or not isinstance(controls, list):
            self._mark_missing("requests")
            self._mark_missing("controls")
            self._first_plan_accepted_cache = ""
            return ""

        first_request: Mapping[str, Any] | None = None
        for request in requests:
            if isinstance(request, Mapping) and request.get("is_first_plan") is True:
                first_request = request
                break
        if first_request is None:
            for request in requests:
                if isinstance(request, Mapping) and request.get("request_id") == 0:
                    first_request = request
                    break
        if first_request is None:
            self._mark_missing("requests")
            self._first_plan_accepted_cache = ""
            return ""

        status_value = first_request.get("status")
        apply_value = first_request.get("apply_decision")
        if status_value is None and apply_value is None:
            decision_value = first_request.get("decision")
            if decision_value is None:
                self._mark_missing("requests.status")
                self._first_plan_accepted_cache = ""
                return ""
            accepted = decision_value == "applied"
        else:
            accepted = status_value == "applied" or apply_value == "applied"
        if served is False or outcome != "applied" or not accepted:
            self._first_plan_accepted_cache = "0"
            return "0"
        plan_id = first_request.get("plan_id")
        if plan_id is None:
            self._first_plan_accepted_cache = "0"
            return "0"
        first_control_plan: Any = _ABSENT
        for control in controls:
            if (
                isinstance(control, Mapping)
                and control.get("control_source") == "accepted_plan"
            ):
                first_control_plan = control.get("plan_id")
                break
        if first_control_plan is _ABSENT:
            self._first_plan_accepted_cache = "0"
            return "0"
        matched = first_control_plan == plan_id
        self._first_plan_accepted_cache = "1" if matched else "0"
        return self._first_plan_accepted_cache

    # ---------------------------- 派生：请求与执行计数 ---------------------------- #
    def _requests(self) -> list[Any] | None:
        """返回 timing_report.requests 列表；缺失返回 None。"""
        if self.report.timing is None:
            return None
        value = self.report.timing.get("requests")
        if isinstance(value, list):
            return value
        self._mark_missing("requests")
        return None

    def _request_facts(self) -> Mapping[str, Any] | None:
        """返回 timing_report.request_facts（不是对象时返回 None）。"""
        if self.report.timing is None:
            return None
        value = self.report.timing.get("request_facts")
        return value if isinstance(value, Mapping) else None

    def _accepted_plans(self) -> str:
        """已接纳计划数：优先 request_facts，回退 requests 去重计数。"""
        facts = self._request_facts()
        if facts is not None:
            value = facts.get("accepted_plans")
            if _is_int(value):
                return str(value)
        requests = self._requests()
        if requests is None:
            return ""
        plan_ids: set[Any] = set()
        for request in requests:
            if not isinstance(request, Mapping):
                continue
            if request.get("decision") != "applied":
                continue
            plan_id = request.get("plan_id")
            if plan_id is not None:
                plan_ids.add(plan_id)
        return str(len(plan_ids))

    def _rejected_total(self) -> str:
        """拒绝数：优先 request_facts，回退 requests 计数。"""
        facts = self._request_facts()
        if facts is not None:
            value = facts.get("rejected_total")
            if _is_int(value):
                return str(value)
        requests = self._requests()
        if requests is None:
            return ""
        return str(
            sum(
                1
                for request in requests
                if isinstance(request, Mapping)
                and request.get("decision") == "rejected"
            )
        )

    def _rejected_reasons(self) -> str:
        """拒绝原因（request_facts.rejected_by_reason 排序后分号连接）。"""
        facts = self._request_facts()
        if facts is None:
            self._mark_missing("request_facts")
            return ""
        reasons = facts.get("rejected_by_reason")
        if not isinstance(reasons, Mapping):
            self._mark_missing("request_facts.rejected_by_reason")
            return ""
        parts = [f"{_text(key)}={_text(value)}" for key, value in sorted(
            reasons.items(), key=lambda item: str(item[0])
        )]
        return ";".join(parts)

    def _seconds_text(self, steps: Any) -> str:
        """把步数换算成秒文本；步数或 dt 不可知时返回空串。"""
        if not _is_int(steps):
            return ""
        dt = self._dt()
        if dt is None:
            self._mark_missing("dt")
            return ""
        return str(steps * dt)

    def _dt(self) -> float | None:
        """时间步长：优先 timing_report.dt，回退 case.derivation.dt_s。"""
        if self.report.timing is not None and _is_number(self.report.timing.get("dt")):
            return float(self.report.timing["dt"])
        derivation = self.case.get("derivation")
        if isinstance(derivation, Mapping) and _is_number(derivation.get("dt_s")):
            return float(derivation["dt_s"])
        return None

    def _derivation_value(self, key: str) -> Any:
        """读取 case.derivation 字段，缺失时回退 case.timing（历史形态）。"""
        derivation = self.case.get("derivation")
        if isinstance(derivation, Mapping) and key in derivation:
            return derivation[key]
        timing = self.case.get("timing")
        if isinstance(timing, Mapping) and key in timing:
            return timing[key]
        if self.report.case_json is not None:
            derivation = self.report.case_json.get("derivation")
            if isinstance(derivation, Mapping) and key in derivation:
                return derivation[key]
            timing = self.report.case_json.get("timing")
            if isinstance(timing, Mapping) and key in timing:
                return timing[key]
        return None

    def _backend_text(self, key: str) -> str:
        """读取 payload.backend 指定键的文本表示。"""
        if self.report.payload is None:
            return ""
        backend = self.report.payload.get("backend")
        if not isinstance(backend, Mapping) or key not in backend:
            return ""
        return _text(backend.get(key))

    def _steps_text(self, value: Any, field_name: str) -> str:
        """把整数步数转成文本；缺失时登记字段名并返回空串。"""
        if _is_int(value):
            return str(value)
        if field_name:
            self._mark_missing(field_name)
        return ""

    def _block(self, name: str) -> Mapping[str, Any] | None:
        """返回 timing_report 的子块（不是对象时返回 None）。"""
        if self.report.timing is None:
            return None
        block = self.report.timing.get(name)
        return block if isinstance(block, Mapping) else None

    # ---------------------------- 行组装 ---------------------------- #
    def _reason(self, overall: str) -> str:
        """构造人类可读的失败/缺失/冲突原因。"""
        if self._display_status() == "invalid":
            parts = list(self.report.invalid_reasons) + list(self.report.conflicts)
            return "; ".join(parts) if parts else "attempt 数据无效"
        parts: list[str] = []
        completion = self.report.completion
        if isinstance(completion, Mapping):
            failure = completion.get("failure_reason")
            if isinstance(failure, str) and failure.strip():
                parts.append(failure.strip())
            message = _error_message(completion.get("error"))
            if message:
                parts.append(message)
        if isinstance(self.report.attempt_error, Mapping):
            message = _error_message(self.report.attempt_error.get("error"))
            if message:
                parts.append(message)
        if isinstance(self.report.process, Mapping):
            message = _error_message(self.report.process.get("error"))
            if message:
                parts.append(message)
        if self._display_status() == "unconfirmed":
            parts.append("进程仍在运行，尚无 completion")
        if self._display_status() == "missing_completion" and not parts:
            parts.append("缺少 completion.json")
        if self._display_status() == "timeout" and not parts:
            parts.append("attempt 超时，缺少 completion")
        if self._display_status() == "error" and not parts:
            parts.append("attempt 进程失败，缺少 completion")
        if self._display_status() == "interrupted" and not parts:
            parts.append("attempt 被中断，缺少 completion")
        if self._display_status() == "completed":
            if self.report.explicit_failure_fields:
                parts.append("明确失败字段：" + ",".join(self.report.explicit_failure_fields))
            if overall == "":
                if self.report.case.kind == "legacy":
                    parts.append("legacy v1 身份不可证明，整体成功记 unknown（不当 1/0）")
                else:
                    parts.append("关键字段缺失/未知，整体成功不可判定")
            elif overall == "0" and not parts:
                parts.append("整体成功为假")
        unique: list[str] = []
        for part in parts:
            if part and part not in unique:
                unique.append(part)
        return "; ".join(unique)

    def row(self) -> dict[str, str]:
        """返回该 attempt 的完整 CSV 行（结果缓存）。"""
        if self._row_cache is not None:
            return self._row_cache

        timing = self.report.timing
        overall = self._overall_success()
        plan_exhausted, plan_exhausted_source = self._plan_exhausted()
        jt_facts = self._jt_facts()
        contact = self._contact_alignment()

        def timing_field(name: str) -> Any:
            """读取 timing_report 顶层字段（缺失返回 _ABSENT）。"""
            if timing is None:
                return _ABSENT
            return timing.get(name, _ABSENT)

        served_text = _text(timing_field("served")) if timing is not None else ""
        if timing is not None and "served" not in timing:
            self._mark_missing("served")
        stop_block = self._block("stop")
        observation_complete = ""
        if stop_block is not None and "observation_complete" in stop_block:
            observation_complete = _text(stop_block.get("observation_complete"))
        elif timing is not None:
            self._mark_missing("stop.observation_complete")
        sampling_complete = ""
        if timing is not None and "sampling_complete" in timing:
            sampling_complete = _text(timing.get("sampling_complete"))
        elif timing is not None:
            self._mark_missing("sampling_complete")
        contact_outcome = ""
        if timing is not None and "contact_outcome" in timing:
            contact_outcome = _text(timing.get("contact_outcome"))
        elif timing is not None:
            self._mark_missing("contact_outcome")

        evaluation = timing.get("evaluation") if timing is not None else None
        evaluation_map = evaluation if isinstance(evaluation, Mapping) else None
        if timing is not None and evaluation_map is None:
            self._mark_missing("evaluation")

        def evaluation_field(key: str) -> str:
            """读取 payload timing_report.evaluation 的标量字段。"""
            if evaluation_map is None or key not in evaluation_map:
                return ""
            return _text(evaluation_map.get(key))

        settle_ok = ""
        if evaluation_map is not None:
            settle = evaluation_map.get("settle")
            if isinstance(settle, Mapping) and "ok" in settle:
                settle_ok = _text(settle.get("ok"))
            else:
                self._mark_missing("evaluation.settle.ok")

        cycle = self._derivation_value("replan_delay_cycle_s")
        if isinstance(cycle, (list, dict)):
            cycle_text = canonical_json(cycle)
        else:
            cycle_text = _text(cycle)
        if cycle is None:
            self._mark_missing("derivation.replan_delay_cycle_s")
        first_delay = self._derivation_value("first_response_delay_s")
        if first_delay is None:
            self._mark_missing("derivation.first_response_delay_s")

        stop_reason = ""
        if stop_block is not None and "reason" in stop_block:
            stop_reason = _text(stop_block.get("reason"))
        planning_block = self._block("planning_terminal")
        planning_reason = ""
        if planning_block is not None and "reason" in planning_block:
            planning_reason = _text(planning_block.get("reason"))
        else:
            self._mark_missing("planning_terminal.reason")

        policy_stop_steps = self._steps_text(
            timing.get("policy_stop_steps") if timing is not None else None,
            "policy_stop_steps",
        )

        completion = self.report.completion
        completion_map = completion if isinstance(completion, Mapping) else None
        deadline_exceeded = ""
        if completion_map is not None:
            deadline = completion_map.get("deadline")
            if isinstance(deadline, Mapping) and "deadline_exceeded" in deadline:
                deadline_exceeded = _text(deadline.get("deadline_exceeded"))
            else:
                self._mark_missing("deadline.deadline_exceeded")
        else:
            self._mark_missing("deadline.deadline_exceeded")

        process = self.report.process
        process_exit_code = ""
        timed_out = ""
        interrupted = ""
        episode_wall = ""
        if isinstance(process, Mapping):
            exit_code = process.get("exit_code")
            if _is_int(exit_code):
                process_exit_code = str(exit_code)
            else:
                self._mark_missing("process.exit_code")
            timed_out = _text(process.get("timed_out"))
            interrupted = _text(process.get("interrupted"))
            wall = process.get("wall_time_s")
            if _is_number(wall):
                episode_wall = str(wall)
            else:
                self._mark_missing("process.wall_time_s")
        else:
            self._mark_missing("process")

        main_wall = ""
        payload_wall = ""
        if timing is not None:
            value = timing.get("wall_time_s")
            if _is_number(value):
                main_wall = str(value)
            else:
                self._mark_missing("timing_report.wall_time_s")
        if isinstance(self.report.payload, Mapping):
            value = self.report.payload.get("wall_time_s")
            if _is_number(value):
                payload_wall = str(value)
            else:
                self._mark_missing("payload.wall_time_s")

        payload_path = ""
        if self.payload_file.is_file():
            payload_path = _relative_posix(self.payload_file, self.root)

        completion_evaluation = (
            completion_map.get("evaluation") if completion_map is not None else None
        )
        completion_evaluation_map = (
            completion_evaluation
            if isinstance(completion_evaluation, Mapping)
            else None
        )

        def completion_eval_field(key: str) -> str:
            """读取 completion.evaluation 的标量字段。"""
            if completion_evaluation_map is None:
                return ""
            return _text(completion_evaluation_map.get(key))

        completion_settle_ok = ""
        if completion_evaluation_map is not None:
            settle = completion_evaluation_map.get("settle")
            if isinstance(settle, Mapping) and "ok" in settle:
                completion_settle_ok = _text(settle.get("ok"))

        requests = self._requests()
        request_count = str(len(requests)) if requests is not None else ""
        ignored_requests = ""
        first_apply_runtime = ""
        first_apply_step = ""
        if requests is not None:
            ignored_requests = str(
                sum(
                    1
                    for request in requests
                    if isinstance(request, Mapping)
                    and request.get("decision") == "ignored"
                )
            )
            if requests:
                first_request = requests[0]
                if isinstance(first_request, Mapping):
                    runtime = first_request.get("apply_runtime_s")
                    if _is_number(runtime):
                        first_apply_runtime = str(runtime)
                    else:
                        self._mark_missing("requests[0].apply_runtime_s")
                    step = first_request.get("apply_step")
                    if _is_int(step):
                        first_apply_step = str(step)
                    else:
                        self._mark_missing("requests[0].apply_step")

        def timing_int(name: str) -> str:
            """读取 timing_report 顶层整数步数。"""
            if timing is None:
                return ""
            value = timing.get(name)
            if _is_int(value):
                return str(value)
            self._mark_missing(name)
            return ""

        execution = self._block("execution")
        execution_total = ""
        execution_safe = ""
        execution_calls = ""
        recovery_hold = ""
        if execution is not None:
            execution_total = self._steps_text(
                execution.get("total_steps"), "execution.total_steps"
            )
            execution_safe = self._steps_text(
                execution.get("safe_steps"), "execution.safe_steps"
            )
            execution_calls = self._steps_text(
                execution.get("completed_execute_calls"),
                "execution.completed_execute_calls",
            )
            recovery_hold = self._steps_text(
                execution.get("recovery_hold_steps"),
                "execution.recovery_hold_steps",
            )
        else:
            for name in (
                "execution.total_steps",
                "execution.safe_steps",
                "execution.completed_execute_calls",
                "execution.recovery_hold_steps",
            ):
                self._mark_missing(name)

        timed_stop = self._block("timed_stop")
        planning_failed = ""
        planner_error = ""
        if timed_stop is not None:
            planning_failed = _text(timed_stop.get("planning_failed"))
            if "planning_failed" not in timed_stop:
                self._mark_missing("timed_stop.planning_failed")
            if "planner_error" in timed_stop:
                planner_error = _text(timed_stop.get("planner_error"))
            else:
                self._mark_missing("timed_stop.planner_error")
        else:
            self._mark_missing("timed_stop.planning_failed")
            self._mark_missing("timed_stop.planner_error")

        record_errors_count = ""
        if timing is not None:
            record_errors = timing.get("record_errors")
            if isinstance(record_errors, (list, tuple)):
                record_errors_count = str(len(record_errors))
            else:
                self._mark_missing("timing_report.record_errors")

        follow_through = self._block("follow_through")
        follow_through_triggered = ""
        follow_through_control_count = ""
        if follow_through is not None:
            follow_through_triggered = _text(follow_through.get("triggered"))
            if "triggered" not in follow_through:
                self._mark_missing("follow_through.triggered")
            follow_through_control_count = self._steps_text(
                follow_through.get("control_count"), "follow_through.control_count"
            )
        else:
            self._mark_missing("follow_through")

        row: dict[str, str] = {
            "case_id": _text(
                self.report.case_json.get("case_id")
                if isinstance(self.report.case_json, Mapping)
                else self.case.get("case_id")
            )
            or self.case_id,
            "case_key": _text(
                self.report.case_json.get("case_key")
                if isinstance(self.report.case_json, Mapping)
                else ""
            )
            or _text(self.case.get("case_key")),
            "pair_key": _text(
                self.report.case_json.get("pair_key")
                if isinstance(self.report.case_json, Mapping)
                else ""
            )
            or _text(self.case.get("pair_key")),
            "mode": _text(
                self.report.case_json.get("mode")
                if isinstance(self.report.case_json, Mapping)
                else ""
            )
            or _text(self.case.get("mode")),
            "delay_profile": _text(
                self.report.case_json.get("delay_profile")
                if isinstance(self.report.case_json, Mapping)
                else ""
            )
            or _text(self.case.get("delay_profile")),
            "policy": self._policy_text(),
            "attempt_id": str(self.attempt_id),
            "is_primary": "1" if self.attempt_id == 0 else "0",
            "status": self._display_status(),
            "run_attempted": _text(
                completion_map.get("run_attempted") if completion_map else None
            ),
            "overall_attempt_success": overall,
            "served": served_text,
            "observation_complete": observation_complete,
            "sampling_complete": sampling_complete,
            "contact_outcome": contact_outcome,
            "eval_safe_complete_success": evaluation_field("safe_complete_success"),
            "eval_contact_success": evaluation_field("contact_success"),
            "eval_settle_ok": settle_ok,
            "eval_status": evaluation_field("status"),
            "eval_failure_reason": evaluation_field("failure_reason"),
            "first_plan_accepted": self._first_plan_accepted(),
            "accepted_plans": self._accepted_plans(),
            "rejected_total": self._rejected_total(),
            "first_response_delay_s": _text(first_delay),
            "replan_delay_cycle_s": cycle_text,
            "jt_cumulative_steps": jt_facts["cumulative_steps"],
            "jt_longest_run_steps": jt_facts["longest_steps"],
            "jt_cumulative_s": jt_facts["cumulative_s"],
            "jt_longest_s": jt_facts["longest_s"],
            "jt_attribution": jt_facts["attribution"],
            "exhausted_jt_steps": jt_facts["exhausted_steps"],
            "exhausted_jt_s": jt_facts["exhausted_s"],
            "exhausted_jt_segments": jt_facts["exhausted_segments"],
            "plan_exhausted": plan_exhausted,
            "policy_stop_steps": policy_stop_steps,
            "stop_reason": stop_reason,
            "planning_terminal_reason": planning_reason,
            "backend_requested": self._backend_text("requested"),
            "backend_effective": self._backend_text("effective"),
            "finite_difference": self._backend_text("finite_difference"),
            "config_solver_backend": self._backend_text("solver_backend"),
            "identity_sha256": _text(
                completion_map.get("identity_sha256")
                if completion_map is not None
                else None
            ),
            "process_exit_code": process_exit_code,
            "timed_out": timed_out,
            "interrupted": interrupted,
            "episode_wall_s": episode_wall,
            "main_phase_wall_s": main_wall,
            "payload_wall_time_s": payload_wall,
            "deadline_exceeded": deadline_exceeded,
            "payload_path": payload_path,
            "payload_sha256": self.report.payload_sha256 if payload_path else "",
        }

        completion_schema = ""
        if completion_map is not None:
            completion_schema = _text(completion_map.get("schema"))

        row.update(
            {
                "is_first_attempt": "1" if self.attempt_id == 0 else "0",
                "case_identity_sha256": self.report.case.identity_sha256,
                "completion_identity_sha256": self.report.completion_identity_sha256,
                "derived_case_key": self.report.case.derived_case_key,
                "completion_case_key": self._completion_case_key_text(),
                "condition_schema": self._condition_schema_text(),
                "legacy_case": (
                    "1"
                    if self.report.case.kind == "legacy"
                    else ("0" if self.report.case.kind == "v2" else "")
                ),
                "identity_verified": self.report.identity_verified,
                "identity_evidence": self.report.identity_evidence,
                "input_sha256_match": _tri_text(self.report.input_sha256_match),
                "artifact_digest_match": _tri_text(self.report.artifact_digest_match),
                "artifact_roles": ",".join(self.report.artifact_roles),
                "tool_closure_match": _tri_text(self.report.case.tool_closure_match),
                "science_closure_match": _tri_text(self.report.case.science_closure_match),
                "tool_closure_sha256": self.report.case.tool_closure_sha256,
                "science_closure_sha256": self.report.case.science_closure_sha256,
                "science_code_provenance": self._science_code_provenance_text(),
                "tool_version": self.report.case.tool_version,
                "completion_schema": completion_schema,
                "completion_status": self.report.completion_status_raw,
                "payload_status": self.report.payload_status,
                "payload_execution_outcome": self.report.payload_execution_outcome,
                "backend_match": _tri_text(self.report.backend_match),
                "completion_served": _tri_text(self.report.completion_served),
                "payload_served": _tri_text(self.report.payload_served),
                "completion_backend_core": (
                    canonical_json(self.report.completion_backend_core)
                    if self.report.completion_backend_core
                    else ""
                ),
                "completion_eval_safe_complete_success": (
                    completion_eval_field("safe_complete_success")
                ),
                "completion_eval_contact_success": completion_eval_field(
                    "contact_success"
                ),
                "completion_eval_settle_ok": completion_settle_ok,
                "completion_payload_conflict": ";".join(self.report.conflicts),
                "payload_asset_status": self.report.payload_asset_status,
                "payload_asset_digest": self.report.payload_asset_digest,
                "physics_identity_hash": self.report.physics_identity_hash,
                "physics_identity_available": self._physics_identity_available_text(),
                "effective_physics_sha256": self.report.effective_physics_sha256,
                "model_sha256": self.report.model_sha256,
                "assets_sha256": self.report.assets_sha256,
                "scene_snapshot_sha256": self.report.scene_snapshot_sha256,
                "ball_initial_sha256": self.report.ball_initial_sha256,
                "ball_initial_position_sha256": self.report.ball_initial_position_sha256,
                "ball_initial_velocity_sha256": self.report.ball_initial_velocity_sha256,
                "process_schema": self.report.process_schema,
                "process_state": self.report.process_state_value,
                "process_error": self.report.process_error_text,
                "process_cleanup_error": self.report.process_cleanup_error,
                "worker_wall_s": _text(
                    completion_map.get("wall_time_s")
                    if completion_map is not None
                    else None
                ),
                "wrapper_wall_s": self.report.wrapper_wall_s,
                "resource_complete": _tri_text(self.report.resource_complete),
                "run_attempt_status": self.report.run_attempt_status,
                "run_completion_sha256_match": _tri_text(
                    self.report.run_completion_sha256_match
                ),
            }
        )

        if completion_map is None or not _is_number(
            completion_map.get("wall_time_s")
        ):
            self._mark_missing("completion.wall_time_s")

        row.update(
            {
                "jt_cumulative_steps_all": jt_facts["cumulative_steps"],
                "jt_longest_run_steps_all": jt_facts["longest_steps"],
                "jt_cumulative_s_all": jt_facts["cumulative_s"],
                "jt_longest_s_all": jt_facts["longest_s"],
                "jt_unattributed_steps": jt_facts["unattributed_steps"],
                "exhausted_jt_longest_segment_steps": jt_facts[
                    "longest_segment_steps"
                ],
                "exhausted_jt_segments_json": jt_facts["segments_json"],
                "buffered_fallback_steps": jt_facts["buffered_fallback_steps"],
                "jt_onset_control_step": jt_facts["onset_control_step"],
                "policy_stop_start_step": jt_facts["policy_stop_start_step"],
                "plan_exhausted_source": plan_exhausted_source,
                "first_plan_control_step": jt_facts["first_plan_control_step"],
                "first_plan_apply_runtime_s": first_apply_runtime,
                "first_plan_apply_step": first_apply_step,
                "request_count": request_count,
                "rejected_reasons": self._rejected_reasons(),
                "ignored_requests": ignored_requests,
                "observation_steps": timing_int("observation_steps"),
                "main_cutoff_step": timing_int("main_cutoff_step"),
                "execution_total_steps": execution_total,
                "execution_safe_steps": execution_safe,
                "execution_completed_execute_calls": execution_calls,
                "planning_failed": planning_failed,
                "planner_error": planner_error,
                "record_errors_count": record_errors_count,
                "recovery_hold_steps": recovery_hold,
                "follow_through_triggered": follow_through_triggered,
                "follow_through_control_count": follow_through_control_count,
                "contact_step": contact["contact_step"],
                "contact_control_source": contact["contact_control_source"],
                "contact_plan_id": contact["contact_plan_id"],
                "contact_control_alignment": contact["contact_control_alignment"],
                "explicit_failure_fields": ",".join(self.report.explicit_failure_fields),
            }
        )

        # 报告缺失字段在前、提取侧追加字段在后（与旧 _apply + _mark_missing 顺序一致）。
        row["missing_fields"] = ",".join(
            [*self.report.missing_fields, *self._local_missing]
        )
        row["reason"] = self._reason(overall)
        complete = {field_name: row.get(field_name, "") for field_name in ATTEMPT_FIELDS}
        self._row_cache = complete
        return complete

    def _policy_text(self) -> str:
        """读取策略名（v2 为 condition.policy，legacy 为 exhaustion_policy）。"""
        for source in (self.report.case_json, self.case):
            if isinstance(source, Mapping):
                value = source.get("exhaustion_policy")
                if isinstance(value, str) and value:
                    return value
        if self.report.case.condition is not None:
            value = self.report.case.condition.get("policy")
            if isinstance(value, str) and value:
                return value
            timing = self.report.case.condition.get("timing")
            if isinstance(timing, Mapping):
                value = timing.get("exhaustion_policy")
                if isinstance(value, str) and value:
                    return value
        return ""

    def _condition_schema_text(self) -> str:
        """返回条件 schema 文本（v2/legacy；未知留空）。"""
        if self.report.case.kind == "v2":
            return CONDITION_SCHEMA
        if self.report.case.kind == "legacy":
            return LEGACY_CONDITION_SCHEMA
        return ""


# --------------------------------------------------------------------------- #
# 三态与嵌套读取辅助
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# case 级行组装（主分析固定 attempt-0000）
# --------------------------------------------------------------------------- #
def _discover_attempts(
    case_dir: Path, anomalies: list[str]
) -> list[tuple[int, Path]]:
    """枚举 case 目录下 ``attempt-<4 位数字>`` 子目录。"""
    if not case_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in sorted(case_dir.iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        name = child.name
        if not name.startswith("attempt-"):
            anomalies.append(f"忽略非法 attempt 目录名：{name}")
            continue
        suffix = name[len("attempt-") :]
        if len(suffix) != 4 or not suffix.isascii() or not suffix.isdigit():
            anomalies.append(f"attempt 目录名必须是 attempt-<4 位数字>：{name}")
            continue
        found.append((int(suffix), child))
    ids = [attempt_id for attempt_id, _ in found]
    if len(ids) != len(set(ids)):
        anomalies.append("attempt 目录编号重复（非法）")
    return found


def _spec_policy(spec: _CaseSpec) -> str:
    """读取预定 case 的策略名（v2 condition.policy / legacy exhaustion_policy）。"""
    raw = spec.raw if isinstance(spec.raw, Mapping) else {}
    value = raw.get("exhaustion_policy")
    if isinstance(value, str) and value:
        return value
    condition = spec.condition
    if isinstance(condition, Mapping):
        policy = condition.get("policy")
        if isinstance(policy, str) and policy:
            return policy
        timing = condition.get("timing")
        if isinstance(timing, Mapping):
            legacy_policy = timing.get("exhaustion_policy")
            if isinstance(legacy_policy, str) and legacy_policy:
                return legacy_policy
    return ""


def _condition_text(condition: Any, key: str) -> str:
    """从条件文档读取字符串字段（缺失返回空串）。"""
    if not isinstance(condition, Mapping):
        return ""
    value = condition.get(key)
    return value if isinstance(value, str) else ""


def _primary_attempt(attempts: Sequence[_Attempt]) -> _Attempt | None:
    """返回 attempt_id==0 的主分析 attempt；不存在返回 None。

    严禁使用 ``attempts[0]``：目录编号缺失/乱序时重试 attempt 不得顶替主分析。
    """
    for attempt in attempts:
        if attempt.attempt_id == 0:
            return attempt
    return None


def _attempt_documents_readable(attempt: _Attempt) -> bool:
    """case.json 与 completion.json 是否都可读（不要求成功）。"""
    report = attempt.report
    return report.case_state == "ok" and report.completion_state == "ok"


def _build_case_row(
    spec: _CaseSpec, attempts: Sequence[_Attempt]
) -> dict[str, str]:
    """组装 cases.csv 一行：主分析列只取 attempt-0000。"""
    row: dict[str, str] = {name: "" for name in CASE_FIELDS}
    raw = spec.raw if isinstance(spec.raw, Mapping) else {}
    row["case_id"] = spec.case_id
    row["case_key"] = _text(raw.get("case_key"))
    row["pair_key"] = _text(raw.get("pair_key"))
    row["mode"] = _text(raw.get("mode"))
    row["delay_profile"] = _text(raw.get("delay_profile"))
    row["policy"] = _spec_policy(spec)
    row["expected"] = "1"
    row["executed_attempts"] = str(len(attempts))
    row["primary_attempt_id"] = ""
    row["primary_status"] = "missing"
    row["overall_case_success"] = ""
    row["case_complete"] = "0"
    row["case_first_attempt_present"] = "0"
    row["case_terminal_status"] = "missing"
    retry_ids = [attempt.attempt_id for attempt in attempts if attempt.attempt_id != 0]
    row["retry_attempt_ids"] = ",".join(str(attempt_id) for attempt_id in retry_ids)

    primary = _primary_attempt(attempts)
    if primary is None:
        row["missing_fields"] = "attempts"
        row["reason"] = (
            "未执行：没有任何 attempt-0000 目录；重试 attempt 不得替代主分析"
        )
        return row

    primary_row = primary.row()
    row["primary_attempt_id"] = "0"
    row["primary_status"] = primary._display_status()
    row["overall_case_success"] = primary_row["overall_attempt_success"]
    row["case_complete"] = "1" if _attempt_documents_readable(primary) else "0"
    row["case_first_attempt_present"] = "1"
    row["case_terminal_status"] = primary._display_status()
    row["primary_identity_verified"] = primary_row["identity_verified"]
    row["primary_condition_schema"] = primary_row["condition_schema"]
    row["primary_legacy_case"] = primary_row["legacy_case"]

    missing = [name for name in primary_row["missing_fields"].split(",") if name]
    if primary._display_status() == "completed" and not row["overall_case_success"]:
        missing.append("overall_case_success")
    row["missing_fields"] = ",".join(dict.fromkeys(missing))
    reason = primary_row["reason"]
    if not reason and not row["case_complete"]:
        reason = "case.json 或 completion.json 不可读"
    row["reason"] = reason
    return row


# --------------------------------------------------------------------------- #
# pair 级行组装与身份比较
# --------------------------------------------------------------------------- #
def _legacy_pair_comparable(condition: Any) -> dict[str, Any] | None:
    """构造 legacy 两条件可比结构：去掉 case_id 与 exhaustion_policy。"""
    if not isinstance(condition, Mapping):
        return None
    data = dict(condition)
    data.pop("case_id", None)
    data.pop("exhaustion_policy", None)
    timing = data.get("timing")
    if isinstance(timing, Mapping):
        timing_copy = dict(timing)
        timing_copy.pop("exhaustion_policy", None)
        data["timing"] = timing_copy
    return data


def _resolve_pair_identity(
    pair: Mapping[str, Any], specs: Mapping[str, _CaseSpec]
) -> tuple[str, str, str, list[str]]:
    """比较一对计划条件的身份。

    Returns:
        (pair_identity_match, pair_structure_match, pair_condition_sha256, 缺失原因)
        pair_identity_match 取值：``true``/``false``/``legacy_unprovable``/空串。
    """
    jt_id = _text(pair.get("jt_case_id"))
    stop_id = _text(pair.get("stop_case_id"))
    jt_spec = specs.get(jt_id)
    stop_spec = specs.get(stop_id)
    missing: list[str] = []
    if jt_spec is None or stop_spec is None:
        missing.append("pair_identity_match(缺少预定 case)")
        return "", "", "", missing

    kinds = {jt_spec.kind, stop_spec.kind}
    jt_condition = jt_spec.condition
    stop_condition = stop_spec.condition

    if kinds == {"v2"}:
        if not isinstance(jt_condition, Mapping) or not isinstance(
            stop_condition, Mapping
        ):
            missing.append("pair_identity_match(条件不可用)")
            return "", "", "", missing
        try:
            jt_pair_condition = contract.pair_condition(dict(jt_condition))
            stop_pair_condition = contract.pair_condition(dict(stop_condition))
            jt_pair_key = contract.pair_key(dict(jt_condition))
            stop_pair_key = contract.pair_key(dict(stop_condition))
        except Exception as exc:  # noqa: BLE001 - 合同错误转为 unknown
            missing.append(f"pair_identity_match(contract:{exc})")
            return "", "", "", missing
        equal = contract.deep_equal(jt_pair_condition, stop_pair_condition)
        structure = "1" if equal else "0"
        identity = "true" if (equal and jt_pair_key == stop_pair_key) else "false"
        condition_sha = _sha256_bytes(
            canonical_json(jt_pair_condition).encode("utf-8")
        )
        return identity, structure, condition_sha, missing

    if kinds == {"legacy"}:
        jt_comparable = _legacy_pair_comparable(jt_condition)
        stop_comparable = _legacy_pair_comparable(stop_condition)
        if jt_comparable is None or stop_comparable is None:
            missing.append("pair_identity_match(legacy 条件不可用)")
            return "", "", "", missing
        equal = contract.deep_equal(jt_comparable, stop_comparable)
        structure = "1" if equal else "0"
        missing.append("pair_condition_sha256(legacy 无 v2 pair_condition)")
        return "legacy_unprovable", structure, "", missing

    missing.append("pair_identity_match(条件版本混合或未知)")
    return "", "", "", missing


def _bool_row_text(values: Any) -> bool | None:
    """把 CSV 三态文本（``1``/``0``/空）转回布尔。"""
    text = _text(values)
    if text == "":
        return None
    return text == "1"


def _locatable(attempt_row: Mapping[str, str], key: str) -> bool | None:
    """物理步字段是否可定位：非空即 True，空串为 unknown。"""
    return True if _text(attempt_row.get(key)) else None


def _exhausted_positive(attempt_row: Mapping[str, str]) -> bool | None:
    """耗尽 JT 归因步数是否 >0；缺失为 unknown。"""
    text = _text(attempt_row.get("exhausted_jt_steps"))
    if text == "":
        return None
    value = _optional_int(text)
    if value is None:
        return None
    return value > 0


def _attempt_effect_evidence(attempt: _Attempt | None) -> bool | None:
    """主分析 attempt 的 JT 效应可观察三态：映射统一证据结论（不重算）。

    提取行若因 invalid/冲突不可采信，按旧语义记 effect=False，不当作可观察
    执行证据；其余情况直接采用 evidence 给出的 effect 三态文本。
    """
    if attempt is None:
        return None
    if attempt._display_status() == "invalid":
        return False
    return _bool_row_text(attempt.report.effect_observable)


def _pair_actual_facts_state(
    jt_attempt: _Attempt | None, stop_attempt: _Attempt | None
) -> tuple[bool | None, list[str]]:
    """比较两侧主 attempt 的实际物理/工件/初始球事实（R2-04 / R3-04）。

    先要求两侧 ``payload_fact_evidence`` 的必需事实（物理结构、资产摘要、
    场景快照摘要、初始球状态）全部 match，再比较 physics hash、assets
    digest、model/scene_snapshot 输入摘要与 ball_initial position/velocity
    规范摘要。任一侧 payload 未与 artifacts 的 payload 角色绑定或事实缺失
    时返回未知（不把未知当一致）。

    Returns:
        (是否一致, 不一致或未知的事实名列表)：全部已知且一致为 True；
        任一事实冲突为 False；其余为 None。
    """
    if jt_attempt is None or stop_attempt is None:
        return None, []
    jt_report = jt_attempt.report
    stop_report = stop_attempt.report
    unknown: list[str] = []
    mismatched: list[str] = []
    for side, report in (("jt", jt_report), ("stop", stop_report)):
        if not report.payload_artifact_bound:
            unknown.append(f"{side}.payload_artifacts")
            continue
        for name in PAIR_REQUIRED_PAYLOAD_FACTS:
            value = _payload_fact_value(report.payload_fact_evidence.get(name))
            if value is False:
                mismatched.append(f"{side}.payload_fact.{name}")
            elif value is None:
                unknown.append(f"{side}.payload_fact.{name}")
    if not unknown:
        for key in PAIR_ACTUAL_FACT_KEYS:
            left = jt_report.payload_actual_facts.get(key, "")
            right = stop_report.payload_actual_facts.get(key, "")
            if not left or not right:
                unknown.append(key)
            elif left != right:
                mismatched.append(key)
    if mismatched:
        return False, mismatched + unknown
    if unknown:
        return None, unknown
    return True, []


def _jt_effect_observable(
    identity_text: str,
    jt_row: Mapping[str, str],
    stop_row: Mapping[str, str],
    *,
    jt_attempt: _Attempt | None,
    stop_attempt: _Attempt | None,
    pair_analysis_eligible: str,
) -> tuple[str, list[str]]:
    """判断 JT 效应是否可观测（三态；证据缺失不得默认 False）。

    R2-04 门禁：除预定条件身份匹配外，还要求两侧主 attempt 处于可复核终态、
    identity_verified=true、pair_analysis_eligible=1，且无 invalid/冲突证据。
    """
    jt_identity_verified = _text(jt_row.get("identity_verified")) == "true"
    stop_identity_verified = _text(stop_row.get("identity_verified")) == "true"
    eligible = _bool_row_text(pair_analysis_eligible)
    identity_component: bool | None
    if identity_text == "false":
        identity_component = False
    elif identity_text == "true":
        gate_text, _gate_unknown, _gate_false = _tri_and(
            [
                ("jt_identity_verified", jt_identity_verified),
                ("stop_identity_verified", stop_identity_verified),
                ("jt_execution_evidence", _attempt_effect_evidence(jt_attempt)),
                ("stop_execution_evidence", _attempt_effect_evidence(stop_attempt)),
                ("pair_analysis_eligible", eligible),
            ]
        )
        identity_component = _bool_row_text(gate_text)
    else:
        identity_component = None
    checks: list[tuple[str, bool | None]] = [
        ("identity", identity_component),
        ("pair_analysis_eligible", eligible),
        ("jt_first_plan_accepted", _bool_row_text(jt_row.get("first_plan_accepted"))),
        ("stop_first_plan_accepted", _bool_row_text(stop_row.get("first_plan_accepted"))),
        ("jt_attributed_fallback", _exhausted_positive(jt_row)),
        ("stop_plan_exhausted", _bool_row_text(stop_row.get("plan_exhausted"))),
        ("jt_observation_complete", _bool_row_text(jt_row.get("observation_complete"))),
        (
            "stop_observation_complete",
            _bool_row_text(stop_row.get("observation_complete")),
        ),
        ("jt_onset_control_step", _locatable(jt_row, "jt_onset_control_step")),
        ("stop_policy_stop_start_step", _locatable(stop_row, "policy_stop_start_step")),
    ]
    text, unknown_names, _false_names = _tri_and(checks)
    missing = [f"jt_effect_observable.{name}" for name in unknown_names]
    return text, missing


def _build_pair_row(
    pair: Mapping[str, Any],
    specs: Mapping[str, _CaseSpec],
    attempts_by_case: Mapping[str, Sequence[_Attempt]],
    case_rows: Mapping[str, Mapping[str, str]],
) -> dict[str, str]:
    """组装 pairs.csv 一行（两侧主分析固定 attempt-0000）。"""
    row: dict[str, str] = {name: "" for name in PAIR_FIELDS}
    jt_id = _text(pair.get("jt_case_id"))
    stop_id = _text(pair.get("stop_case_id"))
    row["pair_key"] = _text(pair.get("pair_key"))
    row["jt_case_id"] = jt_id
    row["stop_case_id"] = stop_id
    mode = _text(pair.get("mode"))
    delay_profile = _text(pair.get("delay_profile"))
    if not mode:
        mode = _condition_text(specs[jt_id].condition if jt_id in specs else None, "mode")
    if not delay_profile:
        delay_profile = _condition_text(
            specs[jt_id].condition if jt_id in specs else None, "delay_profile"
        )
    row["mode"] = mode
    row["delay_profile"] = delay_profile

    jt_primary = _primary_attempt(list(attempts_by_case.get(jt_id, ())))
    stop_primary = _primary_attempt(list(attempts_by_case.get(stop_id, ())))
    row["jt_primary_present"] = "1" if jt_primary is not None else "0"
    row["stop_primary_present"] = "1" if stop_primary is not None else "0"
    jt_row: Mapping[str, str] = jt_primary.row() if jt_primary is not None else {}
    stop_row: Mapping[str, str] = (
        stop_primary.row() if stop_primary is not None else {}
    )

    complete = (
        jt_primary is not None
        and stop_primary is not None
        and _attempt_documents_readable(jt_primary)
        and _attempt_documents_readable(stop_primary)
    )
    row["pair_complete"] = "1" if complete else "0"

    identity, structure, condition_sha, identity_missing = _resolve_pair_identity(
        pair, specs
    )
    # R2-04：除预定条件外再比较两侧主 attempt 的实际执行事实；legacy 无 v2
    # payload 合同字段，不补造物理证据（跳过严格比较）。
    actual_state: bool | None = None
    actual_names: list[str] = []
    if identity != "legacy_unprovable":
        actual_state, actual_names = _pair_actual_facts_state(
            jt_primary, stop_primary
        )
    if actual_state is False:
        # 条件相同但实际物理/资产/初始球事实不一致：不得当作可比较 pair。
        identity = "false"
        structure = "0"
    row["pair_identity_match"] = identity
    row["pair_structure_match"] = structure
    row["pair_condition_sha256"] = condition_sha

    # 旧列：两侧耗尽/接纳/评价证据（缺失保持空串）。
    row["jt_exhausted_steps"] = _text(jt_row.get("exhausted_jt_steps"))
    row["stop_exhausted_steps"] = _text(stop_row.get("exhausted_jt_steps"))
    row["jt_exhausted_s"] = _text(jt_row.get("exhausted_jt_s"))
    row["stop_exhausted_s"] = _text(stop_row.get("exhausted_jt_s"))
    row["jt_buffered_fallback_steps"] = _text(jt_row.get("buffered_fallback_steps"))
    row["stop_buffered_fallback_steps"] = _text(
        stop_row.get("buffered_fallback_steps")
    )
    row["jt_accepted_plans"] = _text(jt_row.get("accepted_plans"))
    row["stop_accepted_plans"] = _text(stop_row.get("accepted_plans"))
    row["jt_first_plan_accepted"] = _text(jt_row.get("first_plan_accepted"))
    row["stop_first_plan_accepted"] = _text(stop_row.get("first_plan_accepted"))
    row["jt_safe_complete_success"] = _text(jt_row.get("eval_safe_complete_success"))
    row["stop_safe_complete_success"] = _text(
        stop_row.get("eval_safe_complete_success")
    )
    row["jt_contact_outcome"] = _text(jt_row.get("contact_outcome"))
    row["stop_contact_outcome"] = _text(stop_row.get("contact_outcome"))

    # 新列：耗尽分列、观察窗与归因来源。
    row["jt_plan_exhausted"] = _text(jt_row.get("plan_exhausted"))
    row["stop_plan_exhausted"] = _text(stop_row.get("plan_exhausted"))
    row["jt_exhausted_jt_steps"] = _text(jt_row.get("exhausted_jt_steps"))
    row["stop_exhausted_jt_steps"] = _text(stop_row.get("exhausted_jt_steps"))
    row["jt_observation_complete"] = _text(jt_row.get("observation_complete"))
    row["stop_observation_complete"] = _text(stop_row.get("observation_complete"))
    row["jt_jt_attribution"] = _text(jt_row.get("jt_attribution"))
    row["stop_jt_attribution"] = _text(stop_row.get("jt_attribution"))

    # pair_analysis_eligible：身份、终态与实际执行事实都明确时才可用。
    jt_identity_verified = _text(jt_row.get("identity_verified")) == "true"
    stop_identity_verified = _text(stop_row.get("identity_verified")) == "true"
    statuses = {
        jt_primary._display_status() if jt_primary is not None else "",
        stop_primary._display_status() if stop_primary is not None else "",
    }
    status_eligible = (
        jt_primary is not None
        and stop_primary is not None
        and statuses <= {"completed", "timeout", "error"}
        and len(statuses) > 0
    )
    if identity == "false":
        row["pair_analysis_eligible"] = "0"
    elif identity == "true" and jt_primary is not None and stop_primary is not None:
        # R3-02/R3-04：身份、实际事实、状态与两侧执行证据全部可证才可配对。
        eligible_text, _eligible_unknown, _eligible_false = _tri_and(
            [
                ("status", status_eligible),
                ("jt_identity_verified", jt_identity_verified),
                ("stop_identity_verified", stop_identity_verified),
                ("pair_actual_facts", actual_state),
                ("jt_execution_evidence", _attempt_effect_evidence(jt_primary)),
                ("stop_execution_evidence", _attempt_effect_evidence(stop_primary)),
            ]
        )
        row["pair_analysis_eligible"] = eligible_text
    else:
        row["pair_analysis_eligible"] = ""

    effect_text, effect_missing = _jt_effect_observable(
        identity,
        jt_row,
        stop_row,
        jt_attempt=jt_primary,
        stop_attempt=stop_primary,
        pair_analysis_eligible=row["pair_analysis_eligible"],
    )
    row["jt_effect_observable"] = effect_text

    missing: list[str] = list(identity_missing)
    if jt_primary is None:
        missing.append("jt_case")
    if stop_primary is None:
        missing.append("stop_case")
    if jt_primary is not None and stop_primary is not None and not complete:
        missing.append("pair_complete")
    if identity == "":
        missing.append("pair_identity_match")
    if row["pair_analysis_eligible"] == "":
        missing.append("pair_analysis_eligible")
    if effect_text == "":
        missing.append("jt_effect_observable")
    # R2-04：实际执行事实不一致/未知显式写入 missing，不以条件匹配掩盖。
    if actual_state is False:
        missing.append("pair_actual_facts_mismatch")
        missing.extend(
            f"pair_actual_facts_mismatch.{name}" for name in actual_names
        )
    elif actual_state is None and identity != "legacy_unprovable":
        missing.append("pair_actual_facts_unknown")
        missing.extend(f"pair_actual_facts_unknown.{name}" for name in actual_names)
    missing.extend(effect_missing)
    row["missing_fields"] = ",".join(dict.fromkeys(missing))
    return row


# --------------------------------------------------------------------------- #
# 完整性摘要
# --------------------------------------------------------------------------- #
def _attempt_label(row: Mapping[str, str]) -> str:
    """attempt 行的稳定标签：case_id/attempt-0000。"""
    attempt_id = _optional_int(row.get("attempt_id"))
    if attempt_id is None:
        attempt_id = 0
    return f"{row.get('case_id', '')}/attempt-{attempt_id:04d}"


def _build_completeness(
    expansion: _Expansion,
    run: _Run,
    case_specs: Sequence[_CaseSpec],
    pairs: Sequence[Mapping[str, Any]],
    attempts_by_case: Mapping[str, Sequence[_Attempt]],
    attempt_rows: Sequence[Mapping[str, str]],
    case_rows: Sequence[Mapping[str, str]],
    pair_rows: Sequence[Mapping[str, str]],
    anomalies: Sequence[str],
) -> dict[str, Any]:
    """汇总完整性/身份/后端/资源证据；缺证据一律显式 unknown，不默认 true。"""
    case_ids = [spec.case_id for spec in case_specs]
    case_row_map = {row["case_id"]: row for row in case_rows}

    unexecuted_case_ids = [
        case_id for case_id in case_ids if not attempts_by_case.get(case_id)
    ]
    missing_case_ids = [
        case_id
        for case_id in case_ids
        if case_row_map[case_id]["primary_status"] in MISSING_ATTEMPT_STATUSES
    ]
    failed_case_ids = [
        case_id
        for case_id in case_ids
        if case_row_map[case_id]["primary_status"] in FAILED_CASE_STATUSES
    ]
    primary_missing_case_ids = [
        case_id
        for case_id in case_ids
        if case_row_map[case_id]["primary_status"] == "missing"
    ]
    primary_invalid_case_ids = [
        case_id
        for case_id in case_ids
        if case_row_map[case_id]["primary_status"] == "invalid"
    ]
    retry_case_ids = [
        case_id for case_id in case_ids if case_row_map[case_id]["retry_attempt_ids"]
    ]
    retry_attempt_count = sum(
        len([item for item in case_row_map[case_id]["retry_attempt_ids"].split(",") if item])
        for case_id in case_ids
    )

    invalid_attempts = [
        {
            "case_id": row.get("case_id", ""),
            "attempt_id": row.get("attempt_id", ""),
            "reason": row.get("reason", ""),
        }
        for row in attempt_rows
        if row.get("status") == "invalid"
    ]
    invalid_attempt_ids = [
        _attempt_label(row)
        for row in attempt_rows
        if row.get("status") == "invalid"
    ]

    legacy_attempt_count = sum(
        1 for row in attempt_rows if row.get("legacy_case") == "1"
    )
    legacy_case_count = sum(1 for spec in case_specs if spec.kind == "legacy")
    legacy_note = ""
    if legacy_case_count or legacy_attempt_count:
        legacy_note = (
            "v1 legacy 根：identity_verified=legacy_unprovable，overall_attempt_success "
            "一律 unknown（不得当 1）；identity_consistent 为 null；重试 attempt 不得替代 "
            "attempt-0000，相关字段需人工复核。"
        )

    identity_inconsistent = [
        _attempt_label(row)
        for row in attempt_rows
        if row.get("identity_verified") == "false"
    ]
    identity_unknown = [
        _attempt_label(row)
        for row in attempt_rows
        if row.get("identity_verified") == "unknown"
    ]
    identity_legacy = [
        _attempt_label(row)
        for row in attempt_rows
        if row.get("identity_verified") == "legacy_unprovable"
    ]
    identity_true = [
        _attempt_label(row)
        for row in attempt_rows
        if row.get("identity_verified") == "true"
    ]
    if identity_inconsistent:
        identity_consistent: bool | None = False
    elif identity_unknown or identity_legacy:
        identity_consistent = None
    elif identity_true and len(identity_true) == len(attempt_rows):
        identity_consistent = True
    else:
        identity_consistent = None

    backend_inconsistent = [
        _attempt_label(row) for row in attempt_rows if row.get("backend_match") == "0"
    ]
    backend_unknown = [
        _attempt_label(row) for row in attempt_rows if row.get("backend_match") == ""
    ]
    if backend_inconsistent:
        backend_consistent: bool | None = False
    elif backend_unknown:
        backend_consistent = None
    elif attempt_rows:
        backend_consistent = True
    else:
        backend_consistent = None

    resource_unknown = [
        _attempt_label(row)
        for row in attempt_rows
        if row.get("resource_complete") == ""
    ]
    resource_incomplete = [
        _attempt_label(row) for row in attempt_rows if row.get("resource_complete") == "0"
    ]
    conflict_ids = [
        _attempt_label(row)
        for row in attempt_rows
        if row.get("completion_payload_conflict")
    ]

    case_complete_count = sum(1 for row in case_rows if row.get("case_complete") == "1")
    pair_complete_count = sum(1 for row in pair_rows if row.get("pair_complete") == "1")
    pair_analysis_eligible_count = sum(
        1 for row in pair_rows if row.get("pair_analysis_eligible") == "1"
    )
    pairs_with_incomplete_side = [
        row.get("pair_key", "") for row in pair_rows if row.get("pair_complete") != "1"
    ]

    return {
        "schema": COMPLETENESS_SCHEMA,
        "tool_version": TOOL_VERSION,
        "generated_utc": _generated_utc(),
        "root_legacy": expansion.legacy,
        "expansion_schema": expansion.schema,
        "expansion_tool_version": expansion.tool_version,
        "run_schema": run.schema,
        "run_available": run.available,
        "expected_case_count": len(case_specs),
        "expected_pair_count": len(pairs),
        "observed_attempt_count": len(attempt_rows),
        "observed_case_count": len({row.get("case_id", "") for row in attempt_rows}),
        "complete_attempt_count": sum(
            1 for row in attempt_rows if row.get("status") == "completed"
        ),
        "complete_case_count": case_complete_count,
        "pair_complete_count": pair_complete_count,
        "pair_analysis_eligible_count": pair_analysis_eligible_count,
        "unexecuted_case_ids": unexecuted_case_ids,
        "missing_case_ids": missing_case_ids,
        "failed_case_ids": failed_case_ids,
        "primary_missing_case_ids": primary_missing_case_ids,
        "primary_invalid_case_ids": primary_invalid_case_ids,
        "retry_case_ids": retry_case_ids,
        "retry_attempt_count": retry_attempt_count,
        "invalid_attempt_count": len(invalid_attempts),
        "invalid_attempt_ids": invalid_attempt_ids,
        "invalid_attempts": invalid_attempts,
        "legacy_attempt_count": legacy_attempt_count,
        "legacy_case_count": legacy_case_count,
        "legacy_note": legacy_note,
        "identity_consistent": identity_consistent,
        "identity_unknown_attempt_ids": identity_unknown,
        "identity_inconsistent_attempt_ids": identity_inconsistent,
        "identity_legacy_unprovable_attempt_ids": identity_legacy,
        "backend_consistent": backend_consistent,
        "backend_inconsistent_attempt_ids": backend_inconsistent,
        "backend_unknown_attempt_ids": backend_unknown,
        "resource_unknown_attempt_ids": resource_unknown,
        "resource_incomplete_attempt_ids": resource_incomplete,
        "completion_payload_conflict_attempt_ids": conflict_ids,
        "pairs_with_incomplete_side": pairs_with_incomplete_side,
        "anomalies": list(anomalies),
    }


# --------------------------------------------------------------------------- #
# 提取主流程与 CLI
# --------------------------------------------------------------------------- #
def extract_comparison(root: Path | str, *, output_dir: Path | str) -> dict[str, Any]:
    """只读提取 R1D 时序对照实验，写出 attempts/cases/pairs/completeness。

    Args:
        root: 协调器产出的 experiment root（只读）。
        output_dir: 分析产物输出目录（不得与 root/analysis 混淆）。

    Returns:
        提取摘要字典（CLI 以 canonical JSON 打印）。

    Raises:
        ExtractError: root/expansion 结构性错误（退出码 2）。
    """
    root_path = Path(root)
    if not root_path.exists():
        raise ExtractError(f"root 目录不存在：{root_path}")
    if not root_path.is_dir():
        raise ExtractError(f"root 不是目录：{root_path}")

    expansion = _load_expansion(root_path)
    run = _load_run(root_path)
    anomalies: list[str] = list(expansion.anomalies)
    anomalies.extend(run.anomalies)

    if isinstance(run.raw, Mapping):
        declared = run.raw.get("expansion_sha256")
        # 协调器记录的是 canonical JSON 摘要（sha256_text(canonical_json(...))），
        # 与文件字节摘要不同；两者任一匹配即视为一致，避免误报异常。
        candidates = {
            _sha256_file(expansion.path),
            _sha256_bytes(canonical_json(expansion.raw).encode("utf-8")),
        }
        if isinstance(declared, str) and declared and declared not in candidates:
            anomalies.append(
                "run.json 记录的 expansion_sha256 与当前 expansion.json 不一致："
                f"{declared} not in {sorted(candidates)}"
            )

    case_specs = list(expansion.cases)
    specs_by_id = {spec.case_id: spec for spec in case_specs}
    closure_cache: dict[str, dict[str, Any]] = {}
    discovered_by_case: dict[str, list[tuple[int, Path]]] = {}
    completion_sha256_by_key: dict[tuple[str, int], str] = {}
    for spec in case_specs:
        case_dir = root_path / "cases" / spec.case_id
        entries = _discover_attempts(case_dir, anomalies)
        discovered_by_case[spec.case_id] = entries
        for attempt_id, attempt_dir in entries:
            completion_path = attempt_dir / "completion.json"
            if not completion_path.is_file():
                continue
            try:
                completion_sha256_by_key[(spec.case_id, attempt_id)] = _sha256_file(
                    completion_path
                )
            except OSError:
                continue
    # skipped_resumed 记录不是执行证据（旧提取器过滤语义）：先构执行视图再聚合，
    # 避免恢复占位记录与历史执行记录被误判为“同一 attempt 冲突”。
    run_evidence_by_key = {
        key: value
        for key, value in evidence.evaluate_run_record_evidence(
            run.raw,
            completion_sha256_by_key=completion_sha256_by_key,
        ).items()
        if not value.skipped
    }
    attempts_by_case: dict[str, list[_Attempt]] = {}
    attempt_rows: list[dict[str, str]] = []
    for spec in case_specs:
        attempts: list[_Attempt] = []
        for attempt_id, attempt_dir in discovered_by_case.get(spec.case_id, []):
            attempt = _Attempt(
                root_path,
                case_spec=spec,
                attempt_id=attempt_id,
                attempt_dir=attempt_dir,
                closure_cache=closure_cache,
                run_evidence=run_evidence_by_key.get((spec.case_id, attempt_id)),
            )
            attempts.append(attempt)
            attempt_rows.append(attempt.row())
            label = f"{spec.case_id}/attempt-{attempt_id:04d}"
            anomalies.extend(f"{label}：{item}" for item in attempt.report.anomalies)
        attempts_by_case[spec.case_id] = attempts

    case_rows = [
        _build_case_row(spec, attempts_by_case.get(spec.case_id, []))
        for spec in case_specs
    ]
    case_row_map = {row["case_id"]: row for row in case_rows}
    pairs = list(expansion.pairs)
    pair_rows = [
        _build_pair_row(pair, specs_by_id, attempts_by_case, case_row_map)
        for pair in pairs
    ]
    completeness = _build_completeness(
        expansion,
        run,
        case_specs,
        pairs,
        attempts_by_case,
        attempt_rows,
        case_rows,
        pair_rows,
        anomalies,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = out_dir / "attempts.csv"
    cases_path = out_dir / "cases.csv"
    pairs_path = out_dir / "pairs.csv"
    completeness_path = out_dir / "completeness.json"
    _atomic_write_csv(attempts_path, ATTEMPT_FIELDS, attempt_rows)
    _atomic_write_csv(cases_path, CASE_FIELDS, case_rows)
    _atomic_write_csv(pairs_path, PAIR_FIELDS, pair_rows)
    atomic_write_json(completeness_path, completeness)

    return {
        "schema": SUMMARY_SCHEMA,
        "tool_version": TOOL_VERSION,
        "root": str(root_path),
        "output_dir": str(out_dir),
        "expected_case_count": len(case_specs),
        "expected_pair_count": len(pairs),
        "observed_attempt_count": len(attempt_rows),
        "executed_case_count": sum(
            1 for case_id in specs_by_id if attempts_by_case.get(case_id)
        ),
        "complete_attempt_count": completeness["complete_attempt_count"],
        "invalid_attempt_count": completeness["invalid_attempt_count"],
        "legacy_attempt_count": completeness["legacy_attempt_count"],
        "legacy_note": completeness["legacy_note"],
        "identity_consistent": completeness["identity_consistent"],
        "backend_consistent": completeness["backend_consistent"],
        "outputs": {
            "attempts_csv": str(attempts_path),
            "cases_csv": str(cases_path),
            "pairs_csv": str(pairs_path),
            "completeness_json": str(completeness_path),
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    """构造 CLI 参数解析器（--root/--output-dir）。"""
    parser = argparse.ArgumentParser(
        description="R1D 时序对照 pilot 提取器：只读 root，输出四份分析产物。"
    )
    parser.add_argument("--root", required=True, type=Path, help="实验 root 目录（只读）")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="分析产物输出目录"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口：成功返回 0，结构性错误返回 2。"""
    args = _build_parser().parse_args(argv)
    try:
        summary = extract_comparison(args.root, output_dir=args.output_dir)
    except (ExtractError, OSError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    print(canonical_json(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
