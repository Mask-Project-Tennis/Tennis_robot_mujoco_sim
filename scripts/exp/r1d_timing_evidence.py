"""R1D JT/stop 时序实验的 attempt 证据统一判定（本任务专用）。

设计目标（Z1 收敛）
------------------
协调器（执行/恢复策略）与提取器（只读行与统计）过去各自维护一套“完成文档、
进程终态、工件、payload、身份、资源”的校验规则，两边漂移已造成真实事故
（R3-03：协调器放过 timing_report.schema 错误与 evaluation 单字段冲突，提取器
却判 invalid）。本模块把**同一事实的读取与判定**收敛到一个入口：

    ``evaluate_attempt_evidence(attempt_dir, ...) -> EvidenceReport``

流程统一为“读取事实 → 记录缺失/冲突/无效 → 按维度给出三态结论”。消费者只做
各自的策略映射：

- 协调器：根据 report 决定继续 / 跳过 / 停批（身份或证据冲突停批；合法
  timeout/error 科学失败继续），不另写字段级规则。
- 提取器：把 report 的事实、缺失、冲突映射到 CSV 行与统计，不重新判断字段。

本模块只读文件、纯计算：不写盘、不加载 MuJoCo、不启动回合、不调用
``episode_process``。证据规则本身来自既有冻结合同（``r1d_timing_contract``），
这里只做编排，不引入新的通用框架。

维度与三态
----------
- ``completion``：完成文档存在性/schema/status/身份摘要/后端/输入摘要/工件声明；
- ``process``：父进程终态文档与真实 producer 的最小合同；
- ``payload``：v12 payload 的 schema/status/outcome/timing_report 结构/评价/
  后端/输入/物理与资产事实/快照 manifest；
- ``consistency``：completion 与 payload 之间必须互证的事实（评价整份、
  served/contact_outcome、后端四键、执行输入摘要、身份摘要）；
- ``artifacts``：工件角色/路径/摘要与 payload 实际读取绑定；
- ``identity``：case/completion/payload 身份与工具/科学闭包（仅提取器需要
  历史闭包核对时启用）；
- ``remediation``：资源完整性、run.json 运行记录索引与摘要一致性、进程清理。

每个维度用 ``bool | None`` 表示“通过 / 不通过 / 不可知”；缺失与冲突同时以
``EvidenceIssue`` 形式保留精确代码，供提取器写 ``missing_fields`` 与
``completion_payload_conflict`` 列。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.exp import r1d_timing_contract as contract

# 内容摘要用 64 位十六进制；本模块不推断原始数值，只复用合同规则。
_HEX_DIGITS = frozenset("0123456789abcdef")

# 缺失值与“显式 None”区分用的哨兵（消费者不能把缺失当 False）。
_ABSENT = object()

#: attempt 目录内固定相对路径（真实 worker/提取器/协调器共用）。
PAYLOAD_RELATIVE = "v12_episode/v12_episode.json"
TRAJECTORY_RELATIVE = "v12_episode/v12_episode.npz"
SNAPSHOT_RELATIVE = "v12_episode/snapshot/manifest.json"
CASE_RELATIVE = "case.json"
COMPLETION_RELATIVE = "completion.json"
PROCESS_RELATIVE = "process.json"
ATTEMPT_ERROR_RELATIVE = "attempt_error.json"

#: 事件代码前缀：便于提取器把 exact code 写进 missing_fields/conflict 列。
DIMENSION_ORDER = (
    "completion",
    "process",
    "payload",
    "consistency",
    "artifacts",
    "identity",
    "remediation",
    "effect",
)


@dataclass(frozen=True)
class EvidenceIssue:
    """单条证据问题（缺失/无效/冲突），保留精确字段代码与人类可读原因。"""

    dimension: str
    kind: str
    code: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        """返回可序列化的字典（证据与调试输出用）。"""
        return {
            "dimension": self.dimension,
            "kind": self.kind,
            "code": self.code,
            "detail": self.detail,
        }


@dataclass
class JsonDocument:
    """一次 JSON 文档读取结果：区分不存在/不可读/非对象，避免异常路径丢失事实。"""

    path: Path
    state: str = "absent"  # absent / ok / bad
    value: Any = None
    error: str = ""
    raw: bytes = b""

    @property
    def is_mapping(self) -> bool:
        """文档是否为 JSON 对象。"""
        return isinstance(self.value, Mapping)

    def sha256(self) -> str:
        """返回原始字节的 sha256（十六进制）；不可读时返回空串。"""
        return hashlib.sha256(self.raw).hexdigest() if self.raw else ""


@dataclass
class CaseExpectation:
    """调用方给出的 case 期望（协调器来自清单 case 文档，提取器来自 expansion）。

    ``validation_state`` 为 ``ok`` 时，``condition``/``identity_sha256``/``case_key``
    是权威期望值；``unknown`` 表示期望本身不可用（提取历史数据时的缺 case 记录），
    此时只做 attempt 本地自洽判断。
    """

    kind: str = "unknown"  # v2 / legacy / unknown
    condition: Mapping[str, Any] | None = None
    identity_sha256: str = ""
    case_key: str = ""
    scenario_sha256: str = ""
    timing: Mapping[str, Any] | None = None
    validation_state: str = "unknown"


@dataclass
class AttemptDocuments:
    """一次 attempt 目录的全部原始文档（只读）。"""

    attempt_dir: Path
    case: JsonDocument
    completion: JsonDocument
    process: JsonDocument
    attempt_error: JsonDocument
    payload: JsonDocument
    snapshot_manifest: JsonDocument


def _read_json_document(path: Path) -> JsonDocument:
    """读取 JSON 文档；区分不存在/不可读/坏 JSON（不追异常）。"""
    document = JsonDocument(path=path)
    try:
        if not path.is_file():
            return document
        document.raw = path.read_bytes()
        document.value = json.loads(document.raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        document.state = "bad"
        document.error = f"{type(exc).__name__}: {exc}"
        return document
    document.state = "ok"
    return document


def _normalize_json_document(document: JsonDocument) -> JsonDocument:
    """读取边界的统一归一：合法 JSON 但顶层不是对象时记为坏形状。

    消费者（协调器与提取器）此后只看 ``state`` 与 ``value``（Mapping/None），
    不再对原始形状做假设；``absent``/``bad``/``read-error``/``ok`` 的区分只有
    这一处，避免两套消费者各自解释数组/null/标量。
    """
    if document.state == "ok" and not isinstance(document.value, Mapping):
        document.state = "bad"
        document.error = "顶层不是 JSON 对象"
        document.value = None
    return document


def load_attempt_documents(attempt_dir: Path) -> AttemptDocuments:
    """读取 attempt 目录的固定证据文档，并在边界归一化坏形状。"""
    base = Path(attempt_dir)
    documents = {
        "case": _read_json_document(base / CASE_RELATIVE),
        "completion": _read_json_document(base / COMPLETION_RELATIVE),
        "process": _read_json_document(base / PROCESS_RELATIVE),
        "attempt_error": _read_json_document(base / ATTEMPT_ERROR_RELATIVE),
        "payload": _read_json_document(base / PAYLOAD_RELATIVE),
        "snapshot_manifest": _read_json_document(base / SNAPSHOT_RELATIVE),
    }
    for document in documents.values():
        _normalize_json_document(document)
    return AttemptDocuments(
        attempt_dir=base,
        case=documents["case"],
        completion=documents["completion"],
        process=documents["process"],
        attempt_error=documents["attempt_error"],
        payload=documents["payload"],
        snapshot_manifest=documents["snapshot_manifest"],
    )


def _nested(mapping: Mapping[str, Any] | None, *path: str) -> Any:
    """按路径读取嵌套映射；任一层缺失/不是映射时返回缺失哨兵。"""
    current: Any = mapping
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return _ABSENT
        current = current[key]
    return current


def _is_int(value: Any) -> bool:
    """严格整数判定（排除 bool，避免 True 被当成 1）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """有限数值判定（排除 bool）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_text(value: Any) -> bool:
    """非空字符串判定。"""
    return isinstance(value, str) and bool(value.strip())


def _is_digest_text(value: Any) -> bool:
    """64 位小写十六进制摘要文本判定。"""
    if not isinstance(value, str) or len(value) != 64:
        return False
    return set(value) <= _HEX_DIGITS


def _strict_bool(value: Any) -> bool | None:
    """把真实布尔映射为 True/False，其它（缺失/字符串）返回 None。"""
    if isinstance(value, bool):
        return value
    return None


def _condition_input_digest(condition_inputs: Mapping[str, Any] | None, role: str) -> str:
    """从科学条件的 inputs.<role>（{path,sha256} 或字符串）提取摘要字符串。"""
    if not isinstance(condition_inputs, Mapping):
        return ""
    value = condition_inputs.get(role)
    if isinstance(value, Mapping):
        digest = value.get("sha256")
        return str(digest) if _is_digest_text(digest) else ""
    return str(value) if _is_digest_text(value) else ""


def _text(value: Any) -> str:
    """把标量转成 CSV 文本；None/缺失返回空串，其它按 JSON 规则转义。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _flat_mapping(mapping: Mapping[str, Any] | None, prefix: str) -> dict[str, str]:
    """把映射的标量键展平为 ``prefix.key`` 文本（供事实字典使用）。"""
    result: dict[str, str] = {}
    if not isinstance(mapping, Mapping):
        return result
    for key, value in mapping.items():
        if isinstance(key, str) and not isinstance(value, (Mapping, list, tuple)):
            result[f"{prefix}{key}"] = _text(value)
    return result


def _tri_and(values: Sequence[bool | None]) -> bool | None:
    """三态与：任一 False→False；全部 True→True；否则（含空）None。"""
    if not values:
        return None
    if any(value is False for value in values):
        return False
    if any(value is None for value in values):
        return None
    return True


def _tri_text(value: bool | None) -> str:
    """三态转 CSV 文本：1/0/空。"""
    if value is True:
        return "1"
    if value is False:
        return "0"
    return ""


@dataclass
class CaseFacts:
    """case.json 与期望条件核对后的身份事实。"""

    kind: str = "unknown"
    schema: str = ""
    validation: str = "unknown"
    condition: Mapping[str, Any] | None = None
    identity_sha256: str = ""
    expected_identity_sha256: str = ""
    identity_match: bool | None = None
    derived_case_key: str = ""
    case_key_match: bool | None = None
    scenario_sha256: str = ""
    scenario_sha256_match: bool | None = None
    closure: Mapping[str, Any] | None = None
    tool_closure_match: bool | None = None
    science_closure_match: bool | None = None
    tool_closure_sha256: str = ""
    science_closure_sha256: str = ""
    science_code_dirty: bool | None = None
    tool_version: str = ""


def evaluate_case_document(
    document: JsonDocument,
    *,
    expectation: CaseExpectation,
    project_root: Path,
    closure_cache: dict[str, dict[str, Any]] | None = None,
    verify_closures: bool = True,
) -> tuple[CaseFacts, list[EvidenceIssue]]:
    """校验 attempt 目录中的 case.json 并核对 expansion 期望（身份/条件）。

    Args:
        document: attempt 内 ``case.json`` 读取结果。
        expectation: 调用方给出的权威 case 期望（来自清单展开或 extraction）。
        project_root: 仓库根，用于闭包核对。
        closure_cache: 可选的闭包结果缓存（多个 attempt 共享）。
        verify_closures: 是否核对工具/科学代码闭包（协调器执行路径不需要，
            提取器历史复核需要）。

    Returns:
        ``(CaseFacts, issues)``；issue 代码沿用提取器既有缺失字段名。
    """
    facts = CaseFacts(
        kind=expectation.kind,
        expected_identity_sha256=expectation.identity_sha256,
        condition=None if expectation.condition is None else dict(expectation.condition),
    )
    issues: list[EvidenceIssue] = []

    def missing(code: str, detail: str) -> None:
        """记录缺失事实。"""
        issues.append(EvidenceIssue("identity", "missing", code, detail))

    def invalid(code: str, detail: str) -> None:
        """记录无效事实。"""
        issues.append(EvidenceIssue("identity", "invalid", code, detail))

    if document.state == "absent":
        missing("case.json", "attempt 目录缺少 case.json")
        return facts, issues
    if document.state == "bad":
        invalid("case.json", f"case.json 不可读：{document.error}")
        return facts, issues
    raw = document.value
    if not isinstance(raw, Mapping):
        invalid("case.json", "case.json 顶层不是对象")
        return facts, issues

    schema = raw.get("schema")
    facts.schema = schema if isinstance(schema, str) else ""
    try:
        if schema == contract.CASE_SCHEMA:
            facts.kind = "v2"
            condition = contract.validate_case_document(raw)
        elif schema == contract.LEGACY_CASE_SCHEMA:
            facts.kind = "legacy"
            condition = contract.validate_legacy_case(raw)
        else:
            invalid("case.json", f"case.json schema 不受支持：{schema!r}")
            facts.validation = "invalid"
            return facts, issues
    except contract.ContractError as exc:
        invalid("case.json", f"case.json 未通过合同校验：{exc}")
        facts.validation = "invalid"
        return facts, issues
    facts.validation = "ok"
    facts.condition = dict(condition)

    if expectation.validation_state == "ok" and expectation.kind in {"v2", "legacy"}:
        if facts.kind != expectation.kind:
            invalid(
                "case.json",
                f"case.json 版本（{facts.kind}）与 expansion 版本（{expectation.kind}）不一致",
            )
        if (
            expectation.condition is not None
            and not contract.deep_equal(facts.condition, expectation.condition)
        ):
            invalid("case.scientific_condition", "attempt case.json 的科学条件与 expansion 预定 case 不一致")

    attempt_identity = raw.get("identity_sha256")
    if _is_text(attempt_identity):
        facts.identity_sha256 = str(attempt_identity)
        if expectation.validation_state == "ok" and expectation.identity_sha256:
            facts.identity_match = attempt_identity == expectation.identity_sha256
            if not facts.identity_match:
                invalid("case.json.identity_sha256", "attempt case.json identity_sha256 与 expansion 预定 case 不一致")
    else:
        missing("case.json.identity_sha256", "attempt case.json 缺少 identity_sha256")
        invalid("case.json.identity_sha256", "attempt case.json 缺少 identity_sha256")

    stored_scenario = raw.get("scenario_sha256")
    if _is_text(stored_scenario):
        facts.scenario_sha256 = str(stored_scenario)
        if expectation.validation_state == "ok" and expectation.scenario_sha256:
            facts.scenario_sha256_match = stored_scenario == expectation.scenario_sha256
            if not facts.scenario_sha256_match:
                invalid(
                    "case.json.scenario_sha256",
                    "attempt case.json scenario_sha256 与 expansion 预定 case 不一致",
                )
    elif expectation.validation_state == "ok" and expectation.scenario_sha256:
        missing("case.json.scenario_sha256", "attempt case.json 缺少 scenario_sha256")

    if facts.kind == "v2":
        derived_identity = contract.condition_identity(facts.condition)
        if facts.identity_sha256 and facts.identity_sha256 != derived_identity:
            invalid("case.json.identity_sha256", "attempt case.json identity_sha256 与科学条件重算不一致")
        facts.derived_case_key = contract.case_key(facts.condition)
        document_case_key = raw.get("case_key")
        if not _is_text(document_case_key):
            missing("case.json.case_key", "attempt case.json 缺少 case_key")
        else:
            facts.case_key_match = document_case_key == facts.derived_case_key
            if not facts.case_key_match:
                invalid("case.json.case_key", "attempt case.json case_key 与科学条件重算不一致")
        if verify_closures:
            _evaluate_closures(facts, expectation=facts, project_root=project_root, cache=closure_cache)
        tool_code = facts.condition.get("tool_code") if facts.condition else None
        if isinstance(tool_code, Mapping):
            version = tool_code.get("tool_version")
            if isinstance(version, str):
                facts.tool_version = version
    else:
        facts.kind = "legacy"
        science_code = facts.condition.get("science_code") if facts.condition else None
        if isinstance(science_code, Mapping):
            version = science_code.get("tool_version")
            if isinstance(version, str):
                facts.tool_version = version

    if facts.tool_closure_match is False:
        invalid("tool_closure_match", "工具代码闭包与当前工作树不一致（tool_match=false）")
    if facts.science_closure_match is False:
        invalid("science_closure_match", "科学代码闭包与当前工作树不一致（science_match=false）")
    if verify_closures and facts.kind == "v2":
        if facts.tool_closure_match is None:
            missing("tool_closure_match", "工具代码闭包不可核对")
        if facts.science_closure_match is None:
            missing("science_closure_match", "科学代码闭包不可核对")
    return facts, issues


def _evaluate_closures(
    facts: CaseFacts,
    *,
    expectation: CaseFacts | None = None,
    project_root: Path,
    cache: dict[str, dict[str, Any]] | None,
) -> None:
    """核对 v2 条件的工具/科学代码闭包（读取失败按 unknown 处理，不编造）。"""
    del expectation  # 仅保留参数对称性，闭包输入来自 facts.condition
    condition = facts.condition
    if facts.kind != "v2" or condition is None:
        return
    tool_code = condition.get("tool_code")
    science_code = condition.get("science_code")
    cache_key = contract.sha256_text(
        json.dumps(
            {"tool_code": tool_code, "science_code": science_code},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    cached = None if cache is None else cache.get(cache_key)
    if cached is None:
        try:
            cached = contract.verify_condition_closures(condition, project_root=project_root)
        except Exception:  # noqa: BLE001 - 闭包不可用只按 unknown，不把核对失败当无效
            return
        if cache is not None:
            cache[cache_key] = cached
    facts.closure = cached
    facts.tool_closure_match = _strict_bool(cached.get("tool_match"))
    facts.science_closure_match = _strict_bool(cached.get("science_match"))
    facts.tool_closure_sha256 = str(cached.get("tool_closure_sha256") or "")
    facts.science_closure_sha256 = str(cached.get("science_closure_sha256") or "")
    facts.science_code_dirty = _strict_bool(cached.get("science_code_dirty"))


@dataclass
class EvidenceReport:
    """单个 attempt 的统一证据结论（消费者只做策略映射，不重算字段规则）。"""

    attempt_id: int
    attempt_dir: Path
    documents: AttemptDocuments
    case: CaseFacts
    status: str = "missing_completion"
    completion_status_raw: str = ""
    identity_verified: str = "unknown"
    identity_evidence: str = ""
    explicit_failure_fields: list[str] = field(default_factory=list)

    # 原始文档（只读引用；行组装不重新解析）。
    case_json: Mapping[str, Any] | None = None
    completion: Mapping[str, Any] | None = None
    process: Mapping[str, Any] | None = None
    attempt_error: Mapping[str, Any] | None = None
    payload: Mapping[str, Any] | None = None
    timing: Mapping[str, Any] | None = None
    snapshot_manifest: Mapping[str, Any] | None = None
    payload_sha256: str = ""
    #: 协调器/提取器传入的期望 case 标识（用于核对 completion.case_id）。
    expected_case_id: str = ""

    # 文档状态。
    case_state: str = "absent"
    case_error: str = ""
    completion_state: str = "absent"
    completion_error: str = ""
    process_state: str = "absent"
    process_error: str = ""
    attempt_error_state: str = "absent"
    payload_state: str = "absent"
    payload_error: str = ""
    snapshot_manifest_state: str = "absent"

    # completion 事实。
    completion_identity_sha256: str = ""
    completion_case_key: str = ""
    case_identity_match: bool | None = None
    completion_identity_match: bool | None = None
    completion_case_key_match: bool | None = None
    completion_served: bool | None = None
    payload_served: bool | None = None
    release_served: bool | None = None
    release_contact_outcome: str = ""
    completion_backend_core: dict[str, Any] = field(default_factory=dict)
    completion_evaluation: Mapping[str, Any] | None = None

    # 进程事实。
    process_schema: str = ""
    process_state_value: str = ""
    process_finished_utc: str = ""
    process_error_text: str = ""
    process_cleanup_error: str = ""
    process_cleanup_ok: bool | None = None

    # 工件事实。
    artifact_roles: list[str] = field(default_factory=list)
    artifact_digest_match: bool | None = None
    payload_artifact_bound: bool = False

    # payload 事实。
    payload_status: str = ""
    payload_execution_outcome: str = ""
    payload_schema: str = ""
    payload_schema_match: bool | None = None
    payload_timing_schema: str = ""
    timing_spec_match: bool | None = None
    backend_match: bool | None = None
    input_sha256_match: bool | None = None
    payload_asset_status: str = ""
    payload_asset_digest: str = ""
    physics_identity_hash: str = ""
    physics_identity_available: str = ""
    effective_physics_sha256: str = ""
    model_sha256: str = ""
    assets_sha256: str = ""
    scene_snapshot_sha256: str = ""
    ball_initial_sha256: str = ""
    ball_initial_position_sha256: str = ""
    ball_initial_velocity_sha256: str = ""
    physics_identity_version: str = ""
    payload_physics_facts_match: bool | None = None
    payload_actual_facts: dict[str, str] = field(default_factory=dict)
    payload_fact_evidence: dict[str, dict[str, str]] = field(default_factory=dict)
    snapshot_manifest_roles_ok: bool | None = None

    # 运行记录（协调器写出，提取器只读）与资源事实。
    run_attempt_status: str = ""
    run_completion_sha256_match: bool | None = None
    run_process_consistency: bool | None = None
    resource_complete: bool | None = None
    resource_expected: bool | None = None
    resource_consistency: bool | None = None
    resource_verified: bool | None = None
    wrapper_wall_s: str = ""

    # 维度三态检查（True 表示满足；None 表示不可知）。
    dimension_checks: dict[str, list[tuple[str, bool | None]]] = field(default_factory=dict)
    overall_checks: list[tuple[str, bool | None]] = field(default_factory=list)
    effect_checks: list[tuple[str, bool | None]] = field(default_factory=list)

    issues: list[EvidenceIssue] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    computed_overall_success: str = ""
    computed_effect_observable: str = ""

    @property
    def missing_fields(self) -> list[str]:
        """缺失事实代码（去重、保持出现顺序）。"""
        result: list[str] = []
        for issue in self.issues:
            if issue.kind == "missing" and issue.code not in result:
                result.append(issue.code)
        return result

    @property
    def invalid_reasons(self) -> list[str]:
        """无效事实原因（去重，带字段与说明）。"""
        result: list[str] = []
        for issue in self.issues:
            if issue.kind == "invalid":
                reason = f"{issue.code}: {issue.detail}"
                if reason not in result:
                    result.append(reason)
        return result

    @property
    def conflicts(self) -> list[str]:
        """冲突事实名称（去重、保持出现顺序）。"""
        result: list[str] = []
        for issue in self.issues:
            if issue.kind == "conflict" and issue.code not in result:
                result.append(issue.code)
        return result

    @property
    def overall_success(self) -> str:
        """整体可观察成功三态文本：1/0/空（不把 unknown 当成功或失败）。"""
        if self.computed_overall_success or self.overall_checks:
            return self.computed_overall_success
        return _tri_text(_tri_and([value for _name, value in self.overall_checks]))

    @property
    def effect_observable(self) -> str:
        """主分析效应可观察三态文本：1/0/空。"""
        if self.computed_effect_observable or self.effect_checks:
            return self.computed_effect_observable
        return _tri_text(_tri_and([value for _name, value in self.effect_checks]))


class _Collector:
    """在小函数间传递共享状态，避免超长参数列表。"""

    def __init__(self, report: EvidenceReport) -> None:
        self.report = report

    def issue(self, dimension: str, kind: str, code: str, detail: str) -> None:
        """记录一条问题（去重）。"""
        item = EvidenceIssue(dimension, kind, code, detail)
        if item not in self.report.issues:
            self.report.issues.append(item)

    def missing(self, dimension: str, code: str, detail: str) -> None:
        """记录缺失。"""
        self.issue(dimension, "missing", code, detail)

    def invalid(self, dimension: str, code: str, detail: str) -> None:
        """记录无效（明确不符合同/类型/摘要）。"""
        self.issue(dimension, "invalid", code, detail)

    def conflict(self, dimension: str, code: str, detail: str) -> None:
        """记录两侧声明冲突。"""
        self.issue(dimension, "conflict", code, detail)

    def anomaly(self, detail: str) -> None:
        """记录非致命异常。"""
        if detail not in self.report.anomalies:
            self.report.anomalies.append(detail)


def _evaluate_status(report: EvidenceReport, collector: _Collector) -> None:
    """按 case/completion/process 事实判定状态（与既有提取/协调语义一致）。"""
    case = report.case
    documents = report.documents
    completion = report.completion
    process = report.process
    if documents.case.state == "bad":
        collector.invalid("identity", "case.json", f"case.json 不可用：{report.case_error}")
        report.status = "invalid"
        return
    if case.validation == "invalid":
        report.status = "invalid"
        return
    if isinstance(completion, Mapping):
        schema = completion.get("schema")
        if schema not in {contract.COMPLETION_SCHEMA, contract.LEGACY_COMPLETION_SCHEMA}:
            collector.invalid("completion", "completion.schema", f"completion.schema 不符：{schema!r}")
            collector.missing("completion", "completion.schema", "completion.schema 缺失或不符")
            report.status = "invalid"
            return
        if schema == contract.LEGACY_COMPLETION_SCHEMA and case.kind != "legacy":
            collector.invalid(
                "completion",
                "completion.schema",
                "completion 为 legacy v1，但 case.json 不是 legacy v1",
            )
            report.status = "invalid"
            return
        if schema == contract.COMPLETION_SCHEMA and case.kind != "v2":
            collector.invalid(
                "completion",
                "completion.schema",
                "completion 为 v2，但 case.json 不是 v2",
            )
            report.status = "invalid"
            return
        raw_status = completion.get("status")
        if raw_status not in contract.COMPLETION_STATUSES:
            collector.invalid("completion", "completion.status", f"completion.status 非法：{raw_status!r}")
            report.status = "invalid"
            return
        report.completion_status_raw = str(raw_status)
        report.status = str(raw_status)
        return

    if documents.completion.state == "bad":
        collector.invalid("completion", "completion", f"completion.json 不可用：{report.completion_error}")
        collector.missing("completion", "completion", "completion.json 不可读")
        report.status = "invalid"
        return
    if documents.case.state == "absent" and process is None:
        collector.missing("completion", "completion", "缺少 completion.json")
        collector.missing("identity", "case.json", "缺少 case.json")
        report.status = "missing_completion"
        return
    if isinstance(process, Mapping):
        process_state = process.get("state")
        if process_state == "running":
            collector.missing("completion", "completion", "进程运行中，completion 尚未落盘")
            report.status = "unconfirmed"
            return
        if process_state != "finished":
            collector.missing("process", "process.state", "process.state 缺失或非 finished")
            collector.missing("completion", "completion", "缺少 completion.json")
            report.status = "missing_completion"
            return
        if process.get("timed_out") is True:
            collector.missing("completion", "completion", "父进程超时且无 completion")
            report.status = "timeout"
            return
        exit_code = process.get("exit_code")
        if not _is_int(exit_code):
            collector.missing("process", "process.exit_code", "process.exit_code 不是整数")
            collector.missing("completion", "completion", "缺少 completion.json")
            report.status = "missing_completion"
            return
        if exit_code != 0:
            collector.missing("completion", "completion", "父进程非零退出且无 completion")
            report.status = "error"
            return
        collector.missing("completion", "completion", "缺少 completion.json")
        report.status = "missing_completion"
        return
    if documents.process.state == "bad":
        collector.invalid("process", "process", f"process.json 不可用：{report.process_error}")
        report.status = "invalid"
        return
    collector.missing("completion", "completion", "缺少 completion.json")
    report.status = "missing_completion"


def _check_required_text(
    report: EvidenceReport,
    collector: _Collector,
    *,
    dimension: str,
    mapping: Mapping[str, Any],
    key: str,
    code: str,
    expected: str | None = None,
    label: str = "",
) -> str:
    """读取必需的文本字段并核对期望值（缺失→missing，类型/值不符→invalid）。"""
    value = mapping.get(key)
    if not _is_text(value):
        collector.missing(dimension, code, f"{label or key} 缺失或不是非空字符串")
        return ""
    text = str(value)
    if expected is not None and text != expected:
        collector.invalid(dimension, code, f"{label or key} 不符：{text!r} != {expected!r}")
    return text


def _evaluate_completion(
    report: EvidenceReport,
    collector: _Collector,
    *,
    expectation: CaseExpectation,
    case_id: str,
) -> None:
    """校验 completion 文档字段（身份/状态/后端/输入/评价/错误），不判策略。"""
    completion = report.completion
    if not isinstance(completion, Mapping):
        return
    completion_schema = completion.get("schema")
    expected_schema = (
        contract.LEGACY_COMPLETION_SCHEMA if report.case.kind == "legacy" else contract.COMPLETION_SCHEMA
    )
    if completion_schema != expected_schema:
        collector.invalid("completion", "completion.schema", f"completion.schema 应为 {expected_schema!r}")
    attempt_id = completion.get("attempt_id")
    if not _is_int(attempt_id):
        collector.missing("completion", "completion.attempt_id", "completion.attempt_id 缺失或非整数")
    elif attempt_id != report.attempt_id:
        collector.invalid(
            "completion",
            "completion.attempt_id",
            f"completion.attempt_id={attempt_id} 与 attempt 目录 {report.attempt_id} 不一致",
        )
    if case_id:
        completion_case_id = completion.get("case_id")
        if not _is_text(completion_case_id):
            collector.missing("completion", "completion.case_id", "completion.case_id 缺失")
        elif completion_case_id != case_id:
            collector.invalid("completion", "completion.case_id", "completion.case_id 与 case 标识不一致")

    condition = report.case.condition or {}
    case_identity = report.case.identity_sha256
    completion_identity = completion.get("identity_sha256")
    if not _is_text(completion_identity):
        collector.missing("completion", "completion.identity_sha256", "completion.identity_sha256 缺失")
        report.completion_identity_match = None
    else:
        report.completion_identity_sha256 = str(completion_identity)
        report.completion_identity_match = (
            bool(case_identity) and report.completion_identity_sha256 == case_identity
        )
        if report.completion_identity_match is False:
            collector.invalid(
                "completion",
                "completion.identity_sha256",
                "completion.identity_sha256 与 case.json 身份摘要不一致",
            )

    if report.case.kind == "v2":
        document_case_key = completion.get("case_key")
        derived_case_key = report.case.derived_case_key
        if not _is_text(document_case_key):
            collector.missing("completion", "completion.case_key", "completion.case_key 缺失")
            report.completion_case_key_match = None
        else:
            report.completion_case_key = str(document_case_key)
            report.completion_case_key_match = bool(derived_case_key) and (
                report.completion_case_key == derived_case_key
            )
            if report.completion_case_key_match is False:
                collector.invalid(
                    "completion",
                    "completion.case_key",
                    "completion.case_key 与科学条件重算不一致",
                )

    # 后端/输入/评价是“已执行并产出回合”的证据：completed 必须齐全；
    # 合法早停（启动前截止/准备阶段异常）允许不存在，但一旦声明就必须严格核对。
    produced_required = report.status == "completed"
    backend = completion.get("backend")
    if not isinstance(backend, Mapping):
        if backend is not None:
            collector.invalid("completion", "completion.backend", "completion.backend 不是对象")
        elif produced_required:
            collector.missing("completion", "completion.backend", "completion.backend 缺失")
    else:
        report.completion_backend_core = {
            key: backend.get(key) for key in contract.BACKEND_SHARED_KEYS
        }
        for key in contract.BACKEND_SHARED_KEYS:
            value = backend.get(key)
            if value is None:
                collector.missing("completion", f"completion.backend.{key}", f"completion.backend.{key} 缺失")
            elif value != contract.EXPECTED_BACKEND.get(key):
                collector.invalid(
                    "completion",
                    f"completion.backend.{key}",
                    f"completion.backend.{key}={value!r} 不是冻结期望 {contract.EXPECTED_BACKEND.get(key)!r}",
                )

    # 四类执行输入摘要：completed 必须齐全；早停允许不存在，已声明则逐角色核对。
    inputs = completion.get("input_sha256")
    condition_inputs = condition.get("inputs") if isinstance(condition.get("inputs"), Mapping) else {}
    if not isinstance(inputs, Mapping):
        if inputs is not None:
            collector.invalid("completion", "completion.input_sha256", "completion.input_sha256 不是对象")
        elif produced_required:
            collector.missing("completion", "completion.input_sha256", "completion.input_sha256 缺失")
    else:
        for role in contract.EXECUTION_INPUT_ROLES:
            value = inputs.get(role)
            if not _is_digest_text(value):
                collector.missing(
                    "completion", f"completion.input_sha256.{role}", f"completion.input_sha256.{role} 缺失"
                )
            elif (
                _condition_input_digest(condition_inputs, role)
                and value != _condition_input_digest(condition_inputs, role)
            ):
                collector.invalid(
                    "completion",
                    f"completion.input_sha256.{role}",
                    f"completion.input_sha256.{role} 与科学条件输入摘要不一致",
                )

    config_sha = completion.get("config_sha256")
    condition_config = condition.get("config_sha256")
    if _is_text(config_sha) and _is_text(condition_config) and config_sha != condition_config:
        collector.invalid("completion", "completion.config_sha256", "completion.config_sha256 与科学条件不一致")

    # 评价与错误：completed 要求评价对象存在、error 为空；失败态允许 partial。
    evaluation = completion.get("evaluation")
    if isinstance(evaluation, Mapping):
        report.completion_evaluation = dict(evaluation)
    elif evaluation is None:
        if report.status == "completed":
            collector.missing("completion", "completion.evaluation", "completed 缺少 completion.evaluation")
    else:
        collector.invalid("completion", "completion.evaluation", "completion.evaluation 不是对象")
    if "error" in completion:
        error = completion.get("error")
        # 真实 worker 的 completion.error 是 {type,message,stage} 对象；只要求
        # “成功态为空、失败态非空且形状合法”，不臆造 schema 字段。
        error_ok = error is None or isinstance(error, (str, Mapping))
        if not error_ok:
            collector.invalid("completion", "completion.error", "completion.error 类型非法")
        if report.status == "completed" and error is not None:
            collector.invalid("completion", "completion.error", "completed 的 completion.error 非空")
        elif not error_ok:
            collector.invalid("completion", "completion.error", "completion.error 类型非法")
    else:
        collector.missing("completion", "completion.error", "completion.error 键缺失")

    deadline = completion.get("deadline")
    if not isinstance(deadline, Mapping):
        collector.missing("completion", "deadline.deadline_exceeded", "completion.deadline 缺失")
    else:
        deadline_exceeded = _strict_bool(deadline.get("deadline_exceeded"))
        if deadline_exceeded is None:
            collector.missing("completion", "deadline.deadline_exceeded", "deadline.deadline_exceeded 缺失或非布尔")
        elif deadline_exceeded and report.status == "completed":
            collector.invalid("completion", "deadline.deadline_exceeded", "completed 且 deadline_exceeded=true")

    # 基础终态证据：run_attempted 必须显式声明；completed 必须为 True。
    run_attempted = completion.get("run_attempted")
    if not isinstance(run_attempted, bool):
        collector.missing(
            "completion", "completion.run_attempted", "completion.run_attempted 缺失或非布尔"
        )
    elif report.status == "completed" and not run_attempted:
        collector.invalid(
            "completion", "completion.run_attempted", "completed 的 completion.run_attempted 必须为 True"
        )
    # 基础终态证据：failure_reason 与状态语义一致（completed 为空，失败态给出原因）。
    failure_reason = completion.get("failure_reason")
    if report.status == "completed":
        if failure_reason is not None:
            collector.invalid(
                "completion", "completion.failure_reason", "completed 的 completion.failure_reason 必须为 null"
            )
    elif not _is_text(failure_reason):
        collector.missing(
            "completion", "completion.failure_reason", "失败态缺少 completion.failure_reason"
        )
    # 失败态专属证据：error 终态必须有错误描述；timeout 必须由截止超时解释。
    if report.status == "error":
        error_value = completion.get("error")
        if error_value is None:
            collector.missing("completion", "completion.error", "error 终态缺少 completion.error")
        elif not isinstance(error_value, (str, Mapping)):
            collector.invalid("completion", "completion.error", "completion.error 类型非法")
    elif report.status == "timeout":
        timeout_deadline = completion.get("deadline")
        if isinstance(timeout_deadline, Mapping) and (
            _strict_bool(timeout_deadline.get("deadline_exceeded")) is not True
        ):
            collector.missing(
                "completion",
                "deadline.deadline_exceeded",
                "timeout 终态必须由 deadline.deadline_exceeded=true 解释",
            )

    served = _strict_bool(completion.get("served"))
    if served is not None:
        report.completion_served = served


def _evaluate_process(report: EvidenceReport, collector: _Collector) -> None:
    """校验 process.json 终态事实（缺失记 unknown；明确矛盾记 invalid/conflict）。"""
    document = report.documents.process
    if document.state == "absent":
        collector.missing("process", "process", "缺少 process.json")
        return
    if document.state == "bad":
        collector.invalid("process", "process", f"process.json 不可用：{report.process_error}")
        return
    process = report.process
    if not isinstance(process, Mapping):
        collector.invalid("process", "process", "process.json 顶层不是对象")
        return
    schema = process.get("schema")
    if not _is_text(schema):
        collector.missing("process", "process.schema", "process.schema 缺失")
    elif schema != contract.PROCESS_SCHEMA:
        collector.invalid("process", "process.schema", f"process.schema 非冻结值：{schema!r}")
    else:
        report.process_schema = str(schema)
    state = process.get("state")
    if not _is_text(state):
        collector.missing("process", "process.state", "process.state 缺失")
    elif state != contract.PROCESS_FINISHED_STATE:
        if state == "running":
            collector.issue("process", "conflict", "process.state", "process.state=running，进程未结束")
        else:
            collector.invalid("process", "process.state", f"process.state 非 finished：{state!r}")
    else:
        report.process_state_value = str(state)
    finished = process.get("finished_utc")
    if not _is_text(finished):
        collector.missing("process", "process.finished_utc", "process.finished_utc 缺失")
    else:
        report.process_finished_utc = str(finished)
    exit_code = process.get("exit_code")
    if "exit_code" not in process:
        collector.missing("process", "process.exit_code", "process.exit_code 缺失")
    elif not _is_int(exit_code):
        collector.invalid("process", "process.exit_code", "process.exit_code 不是整数")
    for name in ("timed_out", "interrupted"):
        if _strict_bool(process.get(name)) is None:
            collector.missing("process", f"process.{name}", f"process.{name} 缺失或非布尔")
    if "error" in process:
        error = process.get("error")
        if not (error is None or isinstance(error, str)):
            collector.invalid("process", "process.error", "process.error 类型非法")
        elif error is not None:
            report.process_error_text = str(error)
    else:
        collector.missing("process", "process.error", "process.error 键缺失")
    if "cleanup_error" in process:
        cleanup_error = process.get("cleanup_error")
        if cleanup_error is not None:
            if not isinstance(cleanup_error, str):
                collector.invalid("process", "process.cleanup_error", "process.cleanup_error 类型非法")
            report.process_cleanup_error = str(cleanup_error) if isinstance(cleanup_error, str) else ""
            collector.issue(
                "process",
                "conflict",
                "process.cleanup_error",
                "process.finished 但 cleanup_error 非空（父进程未确认清理）",
            )
            report.process_cleanup_ok = False
        elif report.process_state_value == contract.PROCESS_FINISHED_STATE:
            report.process_cleanup_ok = True
    elif report.process_state_value == contract.PROCESS_FINISHED_STATE:
        # 真实 producer 在 finished 终态不写 cleanup_error；缺失即清理已确认。
        report.process_cleanup_ok = True

    if report.status == "completed":
        if report.process_state_value != contract.PROCESS_FINISHED_STATE:
            collector.invalid("process", "process.completed_state", "completed 但父进程未 finished")
        if _is_int(exit_code) and exit_code != 0:
            collector.invalid("process", "process.completed_exit_code", "completed 但父进程退出码非 0")
        if _strict_bool(process.get("timed_out")) is True:
            collector.invalid("process", "process.completed_timed_out", "completed 但父进程超时")
        if _strict_bool(process.get("interrupted")) is True:
            collector.invalid("process", "process.completed_interrupted", "completed 但父进程被中断")


def _evaluate_artifacts(report: EvidenceReport, collector: _Collector) -> None:
    """核验 completion 工件声明与 attempt 内实际文件（角色/路径/摘要/大小）。"""
    completion = report.completion
    if not isinstance(completion, Mapping):
        return
    artifacts = completion.get("artifacts")
    if not isinstance(artifacts, (list, tuple)):
        collector.missing("artifacts", "completion.artifacts", "completion.artifacts 缺失或不是列表")
        if report.status == "completed":
            collector.missing("artifacts", "completion.artifacts", "completed 缺少工件声明")
        return
    attempt_dir = report.attempt_dir
    role_entries: dict[str, Mapping[str, Any]] = {}
    seen_paths: dict[str, str] = {}
    verification: list[tuple[str, bool]] = []
    for index, entry in enumerate(artifacts):
        if not isinstance(entry, Mapping):
            collector.invalid("artifacts", "completion.artifacts.entry", f"artifacts[{index}] 不是对象")
            continue
        role = entry.get("role")
        path_text = entry.get("path")
        sha_value = entry.get("sha256")
        size_value = entry.get("size_bytes")
        if not _is_text(role) or role not in contract.ARTIFACT_ROLES:
            collector.invalid("artifacts", "completion.artifacts.role", f"未知工件角色：{role!r}")
            continue
        role_text = str(role)
        if role_text in role_entries:
            collector.invalid("artifacts", "completion.artifacts.role", f"工件角色重复：{role_text}")
            verification.append((role_text, False))
            continue
        role_entries[role_text] = entry
        expected_path = contract.ARTIFACT_ROLES[role_text]
        if not _is_text(path_text):
            collector.missing("artifacts", f"artifacts.{role_text}.path", f"artifacts.{role_text}.path 缺失")
            verification.append((role_text, False))
            continue
        path_str = str(path_text)
        if path_str != expected_path:
            collector.invalid(
                "artifacts",
                f"artifacts.{role_text}.path",
                f"artifacts.{role_text}.path 不是规范路径：{path_str!r} != {expected_path!r}",
            )
            verification.append((role_text, False))
            continue
        if path_str in seen_paths:
            collector.invalid("artifacts", "completion.artifacts.path", f"工件路径重复：{path_str}")
            verification.append((role_text, False))
            continue
        seen_paths[path_str] = role_text
        if not _is_digest_text(sha_value):
            collector.missing("artifacts", f"artifacts.{role_text}.sha256", f"artifacts.{role_text}.sha256 缺失")
            verification.append((role_text, False))
            continue
        if not _is_int(size_value) or size_value < 0:
            collector.missing("artifacts", f"artifacts.{role_text}.size", f"artifacts.{role_text}.size_bytes 缺失")
            verification.append((role_text, False))
            continue
        relative = Path(path_str)
        if relative.is_absolute() or ".." in relative.parts:
            collector.invalid("artifacts", f"artifacts.{role_text}.path", "工件路径越出 attempt 目录")
            verification.append((role_text, False))
            continue
        file_path = attempt_dir / relative
        try:
            if not file_path.is_file():
                raise FileNotFoundError(path_str)
            data = file_path.read_bytes()
        except OSError as exc:
            collector.invalid(
                "artifacts",
                f"artifacts.{role_text}.file",
                f"工件不可读：{path_str}（{type(exc).__name__}: {exc}）",
            )
            verification.append((role_text, False))
            continue
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != sha_value:
            collector.invalid(
                "artifacts",
                f"artifacts.{role_text}.sha256",
                f"工件摘要不一致：{role_text}",
            )
            verification.append((role_text, False))
            continue
        if len(data) != size_value:
            collector.invalid(
                "artifacts",
                f"artifacts.{role_text}.size",
                f"工件大小不一致：{role_text}",
            )
            verification.append((role_text, False))
            continue
        verification.append((role_text, True))
        if role_text == "payload":
            payload_document = report.documents.payload
            report.payload_artifact_bound = (
                payload_document.state == "ok"
                and payload_document.sha256() == sha_value
                and len(data) == size_value
            )
    report.artifact_roles = list(role_entries)
    if report.status == "completed":
        for role in contract.COMPLETED_ARTIFACT_ROLES:
            if role not in role_entries:
                collector.missing("artifacts", f"completion.artifacts.{role}", f"completed 缺少工件角色：{role}")
    values = [ok for _role, ok in verification]
    if not verification:
        report.artifact_digest_match = None
    elif report.status == "completed" and set(contract.COMPLETED_ARTIFACT_ROLES) - set(
        role_entries
    ):
        # completed 缺必需角色：剩余条目摘要一致也不能判“工件完整”。
        report.artifact_digest_match = None
    else:
        report.artifact_digest_match = all(values) if values else None
    # payload 角色登记且实际文件核对通过，才算 payload 与工件绑定。
    if "payload" not in role_entries:
        report.payload_artifact_bound = False


def _evaluate_payload(report: EvidenceReport, collector: _Collector) -> None:
    """校验 v12 payload 的结构、评价与可复算事实（不重跑模型）。"""
    document = report.documents.payload
    if document.state == "absent":
        collector.missing("payload", "payload", "缺少 v12_episode.json")
        return
    if document.state == "bad":
        collector.invalid("payload", "payload", f"payload 不可用：{report.payload_error}")
        return
    payload = report.payload
    if not isinstance(payload, Mapping):
        collector.invalid("payload", "payload", "payload 顶层不是对象")
        return
    report.payload_sha256 = document.sha256()

    schema = payload.get("schema")
    report.payload_schema = str(schema) if isinstance(schema, str) else ""
    if schema is None:
        collector.missing("payload", "payload.schema", "payload.schema 缺失")
    elif schema != contract.PAYLOAD_SCHEMA:
        collector.invalid("payload", "payload.schema", f"payload.schema 非冻结值：{schema!r}")
        report.payload_schema_match = False
    else:
        report.payload_schema_match = True

    status_value = payload.get("status")
    if not isinstance(status_value, str):
        collector.missing("payload", "payload.status", "payload.status 缺失或非字符串")
    else:
        report.payload_status = status_value
        if report.status == "completed" and status_value != "ok":
            collector.invalid("payload", "payload.status", f"completed 但 payload.status={status_value!r}")
    outcome_value = payload.get("execution_outcome")
    if not isinstance(outcome_value, str):
        collector.missing("payload", "payload.execution_outcome", "payload.execution_outcome 缺失或非字符串")
    else:
        report.payload_execution_outcome = outcome_value
        if report.status == "completed" and outcome_value != "completed":
            collector.invalid(
                "payload", "payload.execution_outcome", f"completed 但 execution_outcome={outcome_value!r}"
            )

    timing_report = payload.get("timing_report")
    if not isinstance(timing_report, Mapping):
        collector.invalid("payload", "payload.timing_report", "payload.timing_report 缺失或不是对象")
        timing_report = None
    else:
        report.timing = dict(timing_report)

    if timing_report is not None:
        timing_schema = timing_report.get("schema")
        report.payload_timing_schema = str(timing_schema) if isinstance(timing_schema, str) else ""
        if timing_schema is None:
            collector.missing("payload", "payload.timing_report.schema", "timing_report.schema 缺失")
        elif timing_schema != contract.TIMING_REPORT_SCHEMA:
            collector.invalid(
                "payload",
                "payload.timing_report.schema",
                f"timing_report.schema 非冻结值：{timing_schema!r}",
            )
        spec = timing_report.get("spec")
        condition_timing = report.case.condition.get("timing") if report.case.condition else None
        if not isinstance(spec, Mapping):
            collector.missing("payload", "timing_report.spec", "timing_report.spec 缺失或不是对象")
            report.timing_spec_match = None
        elif not isinstance(condition_timing, Mapping):
            report.timing_spec_match = None
        else:
            missing_keys = [key for key in contract.TIMING_SPEC_KEYS if key not in spec]
            extra_keys = [key for key in spec if key not in contract.TIMING_SPEC_KEYS]
            if missing_keys:
                collector.missing(
                    "payload", "timing_report.spec", f"timing_report.spec 缺少键：{missing_keys!r}"
                )
            if extra_keys:
                collector.invalid(
                    "payload", "timing_report.spec", f"timing_report.spec 出现未知键：{extra_keys!r}"
                )
            report.timing_spec_match = (
                not missing_keys
                and not extra_keys
                and contract.deep_equal(spec, condition_timing)
            )
            if report.timing_spec_match is False:
                collector.invalid("payload", "timing_report.spec", "timing_report.spec 与科学条件 timing 不一致")

        evaluation = timing_report.get("evaluation")
        if evaluation is None:
            if report.status == "completed":
                collector.missing("payload", "payload.timing_report.evaluation", "completed 缺少评价对象")
        elif not isinstance(evaluation, Mapping):
            collector.invalid("payload", "payload.timing_report.evaluation", "timing_report.evaluation 不是对象")
        else:
            safe_value = evaluation.get("safe_complete_success")
            if not isinstance(safe_value, bool):
                collector.missing(
                    "payload", "evaluation.safe_complete_success", "evaluation.safe_complete_success 不是真实布尔"
                )
            elif report.status == "completed" and safe_value is False:
                collector.anomaly("completed 但 evaluation.safe_complete_success=false（科学失败可保留为 completed）")

        served_value = timing_report.get("served")
        served = _strict_bool(served_value)
        if served is None:
            if "served" in timing_report:
                collector.invalid("payload", "served", "timing_report.served 非布尔")
            else:
                collector.missing("payload", "served", "timing_report.served 缺失")
        else:
            report.payload_served = served
        contact_outcome = timing_report.get("contact_outcome")
        if contact_outcome is None:
            collector.missing("payload", "contact_outcome", "timing_report.contact_outcome 缺失")
        elif not isinstance(contact_outcome, str):
            collector.invalid("payload", "contact_outcome", "contact_outcome 非字符串")

    # 后端四键。
    backend = payload.get("backend")
    if not isinstance(backend, Mapping):
        collector.missing("payload", "payload.backend", "payload.backend 缺失或不是对象")
    else:
        values: list[bool | None] = []
        for key in contract.BACKEND_SHARED_KEYS:
            value = backend.get(key)
            if value is None:
                collector.missing("payload", f"payload.backend.{key}", f"payload.backend.{key} 缺失")
                values.append(None)
            elif value != contract.EXPECTED_BACKEND.get(key):
                collector.invalid(
                    "payload",
                    f"payload.backend.{key}",
                    f"payload.backend.{key}={value!r} 不是冻结期望",
                )
                values.append(False)
            else:
                values.append(True)
        report.backend_match = _tri_and(values)

    # 八类输入摘要 + 四类执行输入与条件互证。
    input_sha256 = payload.get("input_sha256")
    condition_inputs = (
        report.case.condition.get("inputs")
        if report.case.condition and isinstance(report.case.condition.get("inputs"), Mapping)
        else {}
    )
    if not isinstance(input_sha256, Mapping):
        collector.missing("payload", "payload.input_sha256", "payload.input_sha256 缺失或不是对象")
    else:
        values = []
        for role in sorted(contract.PAYLOAD_INPUT_ROLES):
            value = input_sha256.get(role)
            if not _is_digest_text(value):
                collector.missing("payload", f"payload.input_sha256.{role}", f"payload.input_sha256.{role} 缺失")
                values.append(None)
                continue
            if (
                role in contract.EXECUTION_INPUT_ROLES
                and _condition_input_digest(condition_inputs, role)
                and value != _condition_input_digest(condition_inputs, role)
            ):
                collector.invalid(
                    "payload",
                    f"payload.input_sha256.{role}",
                    f"payload.input_sha256.{role} 与科学条件输入摘要不一致",
                )
                values.append(False)
            else:
                values.append(True)
        report.input_sha256_match = _tri_and(values)
        report.model_sha256 = _text(input_sha256.get("model"))
        report.assets_sha256 = _text(input_sha256.get("assets"))
        report.scene_snapshot_sha256 = _text(input_sha256.get("scene_snapshot"))
        report.effective_physics_sha256 = _text(input_sha256.get("effective_physics"))

    physics = payload.get("physics_identity")
    if not isinstance(physics, Mapping):
        collector.missing("payload", "payload.physics_identity", "payload.physics_identity 缺失")
    else:
        report.physics_identity_hash = _text(physics.get("hash"))
        available = _strict_bool(physics.get("available"))
        report.physics_identity_available = _text(available)
        report.physics_identity_version = _text(physics.get("version"))
        if available is not True:
            collector.missing("payload", "payload.physics_identity.available", "physics_identity.available 非 true")

    assets = payload.get("assets")
    if not isinstance(assets, Mapping):
        collector.missing("payload", "payload.assets", "payload.assets 缺失")
    else:
        report.payload_asset_status = _text(assets.get("status"))
        report.payload_asset_digest = _text(assets.get("digest"))

    ball_initial = payload.get("ball_initial")
    if not isinstance(ball_initial, Mapping):
        collector.missing("payload", "payload.ball_initial", "payload.ball_initial 缺失")
    else:
        for name in ("position", "velocity"):
            vector = ball_initial.get(name)
            if not (
                isinstance(vector, (list, tuple))
                and len(vector) == 3
                and all(_is_number(value) for value in vector)
            ):
                collector.missing("payload", f"payload.ball_initial.{name}", f"ball_initial.{name} 不是三元素有限向量")
            else:
                digest = contract.sha256_text(contract.canonical_json(list(vector)))
                if name == "position":
                    report.ball_initial_position_sha256 = digest
                else:
                    report.ball_initial_velocity_sha256 = digest
        if report.ball_initial_position_sha256 and report.ball_initial_velocity_sha256:
            report.ball_initial_sha256 = contract.sha256_text(
                contract.canonical_json(
                    {
                        "position": list(ball_initial.get("position") or []),
                        "velocity": list(ball_initial.get("velocity") or []),
                    }
                )
            )

    # 七项可复算/可绑定事实（复用合同规则；缺失保持 missing）。
    snapshot_manifest = report.snapshot_manifest if isinstance(report.snapshot_manifest, Mapping) else None
    facts = contract.payload_fact_evidence(
        payload, condition=report.case.condition, snapshot_manifest=snapshot_manifest
    )
    report.payload_fact_evidence = facts
    fact_values: list[bool | None] = []
    for name in contract.PAYLOAD_FACT_NAMES:
        item = facts.get(name) if isinstance(facts, Mapping) else None
        state = item.get("status") if isinstance(item, Mapping) else None
        detail = item.get("detail") if isinstance(item, Mapping) else ""
        if state == "match":
            fact_values.append(True)
        elif state == "mismatch":
            collector.invalid("payload", f"payload_fact.{name}", str(detail or "payload 事实不符"))
            fact_values.append(False)
        else:
            collector.missing("payload", f"payload_fact.{name}", str(detail or "payload 事实缺失"))
            fact_values.append(None)
    report.payload_physics_facts_match = _tri_and(fact_values)
    report.payload_actual_facts = {
        "physics_identity_hash": report.physics_identity_hash,
        "assets_digest": report.payload_asset_digest,
        "model_sha256": report.model_sha256,
        "scene_snapshot_sha256": report.scene_snapshot_sha256,
        "ball_initial_position_sha256": report.ball_initial_position_sha256,
        "ball_initial_velocity_sha256": report.ball_initial_velocity_sha256,
    }


def _timing_value(report: EvidenceReport, *path: str) -> Any:
    """读取 timing_report 的嵌套值，缺失返回缺失哨兵。"""
    if report.timing is None:
        return _ABSENT
    return _nested(report.timing, *path)


def _timing_tri_bool(report: EvidenceReport, *path: str) -> bool | None:
    """读取 timing_report 布尔值；缺失/非法返回 None。"""
    value = _timing_value(report, *path)
    if value is _ABSENT:
        return None
    return _strict_bool(value)


def _deep_diff_paths(
    left: Any,
    right: Any,
    *,
    prefix: str,
    limit: int = 8,
) -> list[str]:
    """返回两棵 JSON 结构的前若干处差异路径（仅用于冲突详情，不参与判定）。"""
    paths: list[str] = []

    def walk(a: Any, b: Any, path: str) -> None:
        if len(paths) >= limit:
            return
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            for key in sorted(set(a) | set(b), key=str):
                if len(paths) >= limit:
                    return
                child = f"{path}.{key}"
                if key not in a or key not in b:
                    paths.append(child)
                else:
                    walk(a[key], b[key], child)
            return
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                paths.append(f"{path}.length")
                return
            for index, (item_a, item_b) in enumerate(zip(a, b)):
                if len(paths) >= limit:
                    return
                walk(item_a, item_b, f"{path}[{index}]")
            return
        if a != b:
            paths.append(path)

    walk(left, right, prefix)
    return paths


def _check_evaluation_consistency(report: EvidenceReport, collector: _Collector) -> None:
    """completion.evaluation 与 payload 评价整份互证（R3-03 收敛）。"""
    if not isinstance(report.completion_evaluation, Mapping) or not isinstance(
        report.timing, Mapping
    ):
        return
    payload_evaluation = report.timing.get("evaluation")
    if not isinstance(payload_evaluation, Mapping):
        return
    if not contract.deep_equal(report.completion_evaluation, payload_evaluation):
        differing = _deep_diff_paths(
            report.completion_evaluation, payload_evaluation, prefix="completion.evaluation"
        )
        detail = "completion.evaluation 与 payload.timing_report.evaluation 不一致（含嵌套字段）"
        if differing:
            detail += "：" + ", ".join(differing[:5])
        collector.conflict("completion", "completion.evaluation", detail)


def _check_declarations_consistency(report: EvidenceReport, collector: _Collector) -> None:
    """互证 completion/payload 的 served、contact_outcome、后端与输入摘要声明。"""
    completion = report.completion
    if not isinstance(completion, Mapping) or not isinstance(report.payload, Mapping):
        return
    payload = report.payload
    timing = report.timing

    # served：只认 completion 与 payload 的明确布尔声明。
    served_declarations: list[tuple[str, bool]] = []
    if report.completion_served is not None:
        served_declarations.append(("completion.served", report.completion_served))
    if report.payload_served is not None:
        served_declarations.append(("timing_report.served", report.payload_served))
    if len(served_declarations) > 1:
        values = {value for _name, value in served_declarations}
        if len(values) > 1:
            collector.conflict("consistency", "served", "completion 与 payload 的 served 声明不一致")
        else:
            report.release_served = served_declarations[0][1]
    elif served_declarations:
        report.release_served = served_declarations[0][1]

    # contact_outcome：completion/payload 顶层/timing_report 三处声明必须一致。
    outcomes: list[tuple[str, str]] = []
    completion_outcome = completion.get("contact_outcome")
    if isinstance(completion_outcome, str):
        outcomes.append(("completion.contact_outcome", completion_outcome))
    payload_outcome = payload.get("contact_outcome")
    if isinstance(payload_outcome, str):
        outcomes.append(("payload.contact_outcome", payload_outcome))
    timing_outcome = timing.get("contact_outcome") if timing else None
    if isinstance(timing_outcome, str):
        outcomes.append(("timing_report.contact_outcome", timing_outcome))
    if len({value for _name, value in outcomes}) > 1:
        collector.conflict("consistency", "contact_outcome", "contact_outcome 声明不一致")
    elif outcomes:
        report.release_contact_outcome = outcomes[0][1]

    # 后端四键：completion 与 payload 都必须与冻结期望一致（各自维度已记缺失/不符），
    # 两侧同时存在时再互证，避免单侧缺省被当作冲突。
    payload_backend = payload.get("backend")
    if isinstance(payload_backend, Mapping) and report.completion_backend_core:
        for key in contract.BACKEND_SHARED_KEYS:
            left = report.completion_backend_core.get(key)
            right = payload_backend.get(key)
            if left is not None and right is not None and left != right:
                collector.conflict(
                    "consistency",
                    f"completion.backend.{key}",
                    f"completion.backend.{key}={left!r} 与 payload.backend.{key}={right!r} 冲突",
                )

    # 执行输入摘要：completion 与 payload 的四角色互证。
    completion_inputs = completion.get("input_sha256")
    payload_inputs = payload.get("input_sha256")
    if isinstance(completion_inputs, Mapping) and isinstance(payload_inputs, Mapping):
        for role in contract.EXECUTION_INPUT_ROLES:
            left = completion_inputs.get(role)
            right = payload_inputs.get(role)
            if _is_text(left) and _is_text(right) and left != right:
                collector.conflict(
                    "consistency",
                    f"completion.input_sha256.{role}",
                    f"completion 与 payload 的 {role} 输入摘要冲突",
                )


def _identity_components(report: EvidenceReport) -> list[tuple[str, bool | None]]:
    """身份判定组件（与既有提取器口径一致：任何 false→false，任何 unknown→unknown）。"""
    components: list[tuple[str, bool | None]] = [
        ("case_identity", report.case.identity_match),
        ("completion_identity", report.completion_identity_match),
        ("completion_case_key", report.completion_case_key_match),
        ("payload_schema", report.payload_schema_match),
        ("input_sha256", report.input_sha256_match),
        ("artifacts", report.artifact_digest_match),
        ("timing_spec", report.timing_spec_match),
        ("tool_closure", report.case.tool_closure_match),
        ("science_closure", report.case.science_closure_match),
        ("run_completion_sha256", report.run_completion_sha256_match),
        ("payload_physics_facts", report.payload_physics_facts_match),
    ]
    for name in contract.PAYLOAD_FACT_NAMES:
        item = report.payload_fact_evidence.get(name)
        state = item.get("status") if isinstance(item, Mapping) else None
        components.append((f"payload_fact.{name}", _fact_tri(state)))
    return components


def _fact_tri(state: str | None) -> bool | None:
    """把事实状态映射为三态值。"""
    if state == "match":
        return True
    if state == "mismatch":
        return False
    return None


def _evaluate_identity(report: EvidenceReport, collector: _Collector) -> None:
    """计算 identity_verified 与证据串；legacy 只可能 legacy_unprovable/unknown/false。"""
    case = report.case
    if case.kind == "legacy":
        if case.validation == "ok":
            report.identity_verified = "legacy_unprovable"
            report.identity_evidence = (
                "case_schema=legacy;identity=legacy_unprovable（无工具/科学闭包证据）"
            )
        elif report.case_state == "ok":
            report.identity_verified = "false"
            report.identity_evidence = "case_validation=invalid"
        else:
            report.identity_verified = "unknown"
            report.identity_evidence = "case.json 缺失或不可用"
        if report.identity_verified == "false":
            collector.invalid("identity", "case_validation", "legacy case.json 未通过合同校验")
        return
    if report.case_state == "bad":
        report.identity_verified = "unknown"
        report.identity_evidence = "case.json 不可用"
        return
    if report.case_state == "absent":
        report.identity_verified = "unknown"
        report.identity_evidence = "case.json 缺失"
        return
    if case.validation != "ok":
        report.identity_verified = "false"
        report.identity_evidence = "case_validation=invalid"
        return
    components = _identity_components(report)
    any_false = any(value is False for _name, value in components)
    any_unknown = any(value is None for _name, value in components)
    evidence = [f"{name}={_evidence_text(value)}" for name, value in components]
    if case.science_code_dirty is True:
        evidence.append("science_dirty=true")
        any_unknown = True
    elif case.science_code_dirty is None:
        any_unknown = True
    report.identity_evidence = ";".join(evidence)
    if any_false:
        report.identity_verified = "false"
        for name, value in components:
            if value is False:
                collector.invalid("identity", name, f"身份组件 {name}=false")
    elif any_unknown:
        report.identity_verified = "unknown"
        for name, value in components:
            if value is None:
                collector.missing("identity", name, f"身份组件 {name} 不可知")
    else:
        report.identity_verified = "true"


def _evidence_text(value: bool | None) -> str:
    """身份组件摘要文本。"""
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "unknown"


def _combine_checks(
    checks: Sequence[tuple[str, bool | None]],
) -> tuple[str, list[str], list[str]]:
    """三态合并：全部 True→"1"，任一 False→"0"，否则""。

    Returns:
        (文本, 未知检查名, 明确失败检查名)
    """
    unknown = [name for name, value in checks if value is None]
    failed = [name for name, value in checks if value is False]
    if failed:
        return "0", unknown, failed
    if unknown:
        return "", unknown, failed
    return "1", unknown, failed


def _process_gate_checks(report: EvidenceReport) -> list[tuple[str, bool | None]]:
    """进程合同的三态门禁（按终态语义解释 exit/timed_out/interrupted）。

    - ``completed``：exit_code==0、未超时、未中断；
    - ``error``：exit_code 非 0；
    - ``timeout``：允许 timed_out=True，退出码不做要求；
    - 其他/未知状态：只要求字段存在且类型合法（由调用方补充语义）。
    """
    process = report.process
    if process is not None and not isinstance(process, Mapping):
        return [
            ("process", False),
            ("process.schema", False),
            ("process.state", False),
            ("process.finished_utc", False),
            ("process.exit_code", False),
            ("process.timed_out", False),
            ("process.interrupted", False),
            ("process.error", False),
            ("process.cleanup", False),
        ]
    if process is None:
        return [
            ("process", False if report.process_state == "bad" else None),
            ("process.schema", None),
            ("process.state", None),
            ("process.finished_utc", None),
            ("process.exit_code", None),
            ("process.timed_out", None),
            ("process.interrupted", None),
            ("process.error", None),
            ("process.cleanup", None),
        ]
    status = report.status
    checks: list[tuple[str, bool | None]] = [("process", True)]
    schema = process.get("schema")
    checks.append(("process.schema", (schema == contract.PROCESS_SCHEMA) if _is_text(schema) else None))
    state = process.get("state")
    checks.append(("process.state", (state == contract.PROCESS_FINISHED_STATE) if _is_text(state) else None))
    finished = process.get("finished_utc")
    checks.append(("process.finished_utc", bool(finished.strip()) if isinstance(finished, str) else None))
    exit_code = process.get("exit_code")
    exit_ok: bool | None = None
    if _is_int(exit_code):
        if status == "completed":
            exit_ok = exit_code == 0
        elif status == "error":
            exit_ok = exit_code != 0
        else:
            exit_ok = True
    checks.append(("process.exit_code", exit_ok))
    timed_out = _strict_bool(process.get("timed_out"))
    interrupted = _strict_bool(process.get("interrupted"))
    checks.append(
        (
            "process.timed_out",
            None
            if timed_out is None
            else (True if status == "timeout" else not timed_out),
        )
    )
    checks.append(
        (
            "process.interrupted",
            None
            if interrupted is None
            else (True if status == "interrupted" else not interrupted),
        )
    )
    if "error" in process:
        error_value = process.get("error")
        if status == "completed":
            error_ok: bool | None = error_value is None
        else:
            error_ok = isinstance(error_value, str) or error_value is None
    else:
        error_ok = None
    checks.append(("process.error", error_ok))
    checks.append(("process.cleanup", report.process_cleanup_ok))
    return checks


def _payload_gate_checks(report: EvidenceReport) -> list[tuple[str, bool | None]]:
    """payload 成功门禁的三态检查（缺失→None，明确不符→False）。"""
    checks: list[tuple[str, bool | None]] = []
    if report.payload_state == "bad":
        checks.append(("payload", False))
    else:
        checks.append(("payload", True if report.payload is not None else None))
    checks.append(("payload.schema", report.payload_schema_match))
    if report.payload is None:
        checks.extend(
            [
                ("payload.status", None),
                ("payload.execution_outcome", None),
                ("payload.timing_report", None),
                ("payload.timing_report.schema", None),
                ("payload.evaluation", None),
            ]
        )
        checks.extend(_payload_fact_checks(report))
        return checks
    payload = report.payload
    status_value = payload.get("status")
    checks.append(
        (
            "payload.status",
            (status_value == "ok") if isinstance(status_value, str) else None,
        )
    )
    outcome_value = payload.get("execution_outcome")
    checks.append(
        (
            "payload.execution_outcome",
            (outcome_value == "completed") if isinstance(outcome_value, str) else None,
        )
    )
    schema_value = report.payload_timing_schema
    if schema_value == contract.TIMING_REPORT_SCHEMA:
        schema_check: bool | None = True
    elif schema_value:
        schema_check = False
    else:
        schema_check = None
    checks.append(("payload.timing_report", True if report.timing is not None else None))
    checks.append(("payload.timing_report.schema", schema_check))
    evaluation = report.timing.get("evaluation") if report.timing else None
    checks.append(("payload.evaluation", True if isinstance(evaluation, Mapping) else None))
    checks.append(("payload.timing_report.spec", report.timing_spec_match))
    checks.extend(_payload_fact_checks(report))
    return checks


def _payload_fact_checks(report: EvidenceReport) -> list[tuple[str, bool | None]]:
    """七项 payload 合同事实的三态检查。"""
    checks: list[tuple[str, bool | None]] = []
    for name in contract.PAYLOAD_FACT_NAMES:
        item = report.payload_fact_evidence.get(name)
        state = item.get("status") if isinstance(item, Mapping) else None
        checks.append((f"payload_fact.{name}", _fact_tri(state)))
    return checks


def _utc_epoch(text: str) -> float | None:
    """解析 UTC ISO 时间戳为 epoch 秒；无法解析返回 None。"""
    value = str(text or "").strip()
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _parse_float(value: Any) -> float | None:
    """可选有限浮点（接受数字或数字字符串；拒绝 bool/NaN/Inf）。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _optional_int(value: Any) -> int | None:
    """可选整数（排除 bool）。"""
    return int(value) if _is_int(value) else None


def expected_resource_complete(evidence: RunAttemptEvidence) -> bool | None:
    """按生产 producer 定义计算资源完整性期望（父进程事实 + 预算内完成）。

    真实协调器规则：``exit_code == 0``、未超时、未中断，且包装器在
    ``t0 + budget_s`` 前完成（等价于 ``wrapper_wall_s <= budget_s``）。
    任一事实缺失时返回 None（不可知），不允许把 unknown 当通过。
    """
    if (
        evidence.worker_exit_code is None
        or evidence.worker_timed_out is None
        or evidence.worker_interrupted is None
        or evidence.budget_s is None
        or evidence.budget_s <= 0
    ):
        return None
    wall_time = _parse_float(evidence.wrapper_wall_s)
    if wall_time is None:
        return None
    return (
        evidence.worker_exit_code == 0
        and not evidence.worker_timed_out
        and not evidence.worker_interrupted
        and wall_time <= evidence.budget_s
    )


def _resource_verified(report: EvidenceReport) -> bool | None:
    """资源完整性三态：声明与父进程/超时/截止事实一致才算通过。"""
    if report.resource_consistency is False:
        return False
    if report.resource_complete is False:
        return False
    if report.resource_complete is True and report.resource_expected is True:
        return True
    return None


def _process_run_consistency(
    report: EvidenceReport, run_evidence: RunAttemptEvidence
) -> bool | None:
    """process.json 与 run.json 执行记录的互证（双方都知道才比较）。"""
    process = report.process
    if not isinstance(process, Mapping):
        return None
    checks: list[bool] = []
    process_exit = process.get("exit_code")
    if _is_int(process_exit) and run_evidence.worker_exit_code is not None:
        checks.append(process_exit == run_evidence.worker_exit_code)
    for name, run_value in (
        ("timed_out", run_evidence.worker_timed_out),
        ("interrupted", run_evidence.worker_interrupted),
    ):
        parsed = _strict_bool(process.get(name))
        expected = _strict_bool(run_value)
        if parsed is None or expected is None:
            continue
        checks.append(parsed is expected)
    if not checks:
        return None
    return all(checks)


def _process_effect_checks(report: EvidenceReport) -> list[tuple[str, bool | None]]:
    """effect 资格所需的父进程完整性/错误证据检查。"""
    if report.process is None:
        return [
            ("process", False if report.process_state == "bad" else None),
            ("process.schema", None),
            ("process.state", None),
            ("process.finished_utc", None),
            ("process.cleanup", None),
            ("process.exit_code", None),
            ("process.timed_out", None),
            ("process.interrupted", None),
            ("process.error", None),
        ]
    process = report.process
    completed = report.status == "completed"
    checks: list[tuple[str, bool | None]] = [("process", True)]
    schema = process.get("schema")
    checks.append(("process.schema", (schema == contract.PROCESS_SCHEMA) if _is_text(schema) else None))
    finished = process.get("finished_utc")
    checks.append(("process.finished_utc", True if _is_text(finished) else None))
    state = process.get("state")
    if not _is_text(state):
        checks.append(("process.state", None))
    elif state == contract.PROCESS_FINISHED_STATE:
        checks.append(("process.state", True))
    elif completed:
        checks.append(("process.state", False))
    else:
        checks.append(("process.state", None))
    checks.append(("process.cleanup", report.process_cleanup_ok))
    exit_code = process.get("exit_code")
    if not _is_int(exit_code):
        checks.append(("process.exit_code", None))
    elif completed:
        checks.append(("process.exit_code", exit_code == 0))
    else:
        checks.append(("process.exit_code", True))
    for name in ("timed_out", "interrupted"):
        parsed = _strict_bool(process.get(name))
        if parsed is None:
            checks.append((f"process.{name}", None))
        elif completed:
            checks.append((f"process.{name}", not parsed))
        else:
            checks.append((f"process.{name}", True))
    checks.append(
        ("process.error", (process.get("error") is None) if "error" in process else None)
    )
    if report.status == "timeout":
        timeout_flag = _strict_bool(process.get("timed_out"))
        timing_timeout = _timing_tri_bool(report, "stop", "timed_out")
        checks.append(
            (
                "timeout_evidence",
                (timeout_flag is True or timing_timeout is True)
                if (timeout_flag is not None and timing_timeout is not None)
                else (True if (timeout_flag is True or timing_timeout is True) else None),
            )
        )
    elif report.status == "error":
        error_evidence: bool | None
        if report.process_error_text:
            error_evidence = True
        elif _is_int(exit_code):
            error_evidence = exit_code != 0
        else:
            error_evidence = None
        checks.append(("error_evidence", error_evidence))
    elif report.status == "interrupted":
        checks.append(("interrupted_evidence", _strict_bool(process.get("interrupted"))))
    return checks


def _effect_evidence_checks(report: EvidenceReport) -> list[tuple[str, bool | None]]:
    """主分析 attempt 的 effect 可观察性检查（科学失败仍可观察）。"""
    completed = report.status == "completed"
    checks: list[tuple[str, bool | None]] = []
    checks.append(
        (
            "completion",
            True if report.completion is not None else (False if report.completion_state == "bad" else None),
        )
    )
    checks.append(("payload", True if report.payload is not None else None))
    checks.append(("payload.artifacts", True if report.payload_artifact_bound else None))
    checks.append(("payload.schema", report.payload_schema_match))
    checks.append(("payload.status", True if report.payload_status else None))
    checks.append(("payload.execution_outcome", True if report.payload_execution_outcome else None))
    if completed:
        checks.append(("artifacts", report.artifact_digest_match))
    checks.append(("sampling_complete", _timing_tri_bool(report, "sampling_complete")))
    checks.append(("stop.observation_complete", _timing_tri_bool(report, "stop", "observation_complete")))
    checks.extend(_process_effect_checks(report))
    checks.append(("resource_complete", report.resource_verified))
    checks.append(("run.resource_consistent", report.resource_consistency))
    checks.append(("wrapper_wall_s", True if report.wrapper_wall_s else None))
    checks.append(("run.completion_sha256_match", report.run_completion_sha256_match))
    return checks


def _overall_checks(report: EvidenceReport) -> list[tuple[str, bool | None]]:
    """整体成功检查清单（名称与既有提取器一致，便于适配）。"""
    checks: list[tuple[str, bool | None]] = []
    if report.identity_verified == "true":
        checks.append(("identity_verified", True))
    elif report.identity_verified == "false":
        checks.append(("identity_verified", False))
    elif report.case.kind == "legacy":
        checks.append(("identity_verified(legacy_unprovable)", None))
    else:
        checks.append(("identity_verified", None))
    checks.append(("served", report.release_served))
    checks.append(("stop.observation_complete", _timing_tri_bool(report, "stop", "observation_complete")))
    checks.append(("sampling_complete", _timing_tri_bool(report, "sampling_complete")))
    for flag in ("timed_out", "cancelled", "unsafe"):
        flag_value = _timing_tri_bool(report, "stop", flag)
        checks.append((f"stop.{flag}", (flag_value is False) if flag_value is not None else None))
    evaluation = report.timing.get("evaluation") if report.timing else None
    checks.append(("evaluation", bool(evaluation) if isinstance(evaluation, Mapping) else None))
    checks.append(
        ("evaluation.safe_complete_success", _timing_tri_bool(report, "evaluation", "safe_complete_success"))
    )
    checks.extend(_payload_gate_checks(report))
    completion = report.completion
    if isinstance(completion, Mapping):
        deadline = completion.get("deadline")
        if isinstance(deadline, Mapping):
            deadline_value = _strict_bool(deadline.get("deadline_exceeded"))
            checks.append(("deadline_exceeded", (deadline_value is False) if deadline_value is not None else None))
        else:
            checks.append(("deadline_exceeded", None))
        if "error" in completion:
            checks.append(("completion.error", completion.get("error") is None))
        else:
            checks.append(("completion.error", None))
    else:
        checks.append(("deadline_exceeded", None))
        checks.append(("completion.error", None))
    timed_stop = report.timing.get("timed_stop") if report.timing else None
    if isinstance(timed_stop, Mapping):
        planning_failed = _strict_bool(timed_stop.get("planning_failed"))
        checks.append(
            ("timed_stop.planning_failed", (planning_failed is False) if planning_failed is not None else None)
        )
        checks.append(
            (
                "timed_stop.planner_error",
                (timed_stop.get("planner_error") is None) if "planner_error" in timed_stop else None,
            )
        )
    else:
        checks.append(("timed_stop.planning_failed", None))
        checks.append(("timed_stop.planner_error", None))
    record_errors = report.timing.get("record_errors") if report.timing else None
    checks.append(
        (
            "timing_report.record_errors",
            (len(record_errors) == 0) if isinstance(record_errors, (list, tuple)) else None,
        )
    )
    checks.extend(_process_gate_checks(report))
    missing_roles = sorted(
        set(contract.COMPLETED_ARTIFACT_ROLES) - set(report.artifact_roles)
    )
    if report.status == "completed" and missing_roles:
        checks.append(("artifacts", None))
    elif report.artifact_digest_match is False:
        checks.append(("artifacts", False))
    else:
        checks.append(("artifacts", report.artifact_digest_match))
    checks.append(("payload.physics_facts", report.payload_physics_facts_match))
    checks.append(("run.completion_sha256_match", report.run_completion_sha256_match))
    checks.append(("resource_complete", report.resource_verified))
    checks.append(("run.resource_consistent", report.resource_consistency))
    # 完整终态验证所需的完成证据同样进入整体成功三态：缺失完成身份/后端/输入/
    # 完整评价副本时必须保持 unknown，而不是默认成功。
    if report.status == "completed":
        checks.extend(_completion_gate_checks(report, status="completed"))
    checks.append(("completion_payload_conflict", None if report.conflicts else True))
    return checks


def _compute_overall(report: EvidenceReport, collector: _Collector) -> None:
    """计算整体成功三态；legacy 永不写 1，缺失/completed 未证不伪造失败。"""
    trial_status = report.status
    if trial_status in set(contract.FAILED_ATTEMPT_STATUSES):
        report.computed_overall_success = "0"
        return
    if trial_status in set(contract.MISSING_ATTEMPT_STATUSES):
        collector.missing("overall", "completion", "缺少 completion，整体成功不可知")
        report.computed_overall_success = ""
        return
    if trial_status != "completed":
        report.computed_overall_success = ""
        return
    if report.invalid_reasons or report.conflicts:
        report.computed_overall_success = "0"
        return
    checks = _overall_checks(report)
    report.overall_checks = checks
    text, unknown, failed = _combine_checks(checks)
    report.explicit_failure_fields = list(failed)
    for name in unknown:
        collector.missing("overall", name, f"整体成功检查 {name} 不可知")
    if report.case.kind == "legacy":
        collector.missing("overall", "identity_verified(legacy_unprovable)", "legacy 身份不可证")
        report.computed_overall_success = ""
        return
    report.computed_overall_success = text


@dataclass
class RunAttemptEvidence:
    """生产 run.json 中一次 attempt 的记录事实（扁平/嵌套两种历史形状均可）。"""

    case_id: str = ""
    attempt_id: int = 0
    status: str = ""
    completion_sha256: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    worker_exit_code: int | None = None
    worker_timed_out: bool | None = None
    worker_interrupted: bool | None = None
    budget_s: float | None = None
    resource_complete: bool | None = None
    resource_expected: bool | None = None
    resource_consistent: bool | None = None
    wrapper_wall_s: str = ""
    wrapper_finished_utc: str = ""
    skipped: bool = False
    record_count: int = 0
    problem: str = ""
    completion_sha256_match: bool | None = None


def _run_entries(run_record: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    """把 run.json 的 cases 展开成记录列表（兼容扁平与嵌套 attempts 两种形状）。"""
    if not isinstance(run_record, Mapping):
        return []
    cases = run_record.get("cases")
    if not isinstance(cases, (list, tuple)):
        return []
    entries: list[Mapping[str, Any]] = []
    for item in cases:
        if not isinstance(item, Mapping):
            continue
        attempts = item.get("attempts")
        if isinstance(attempts, (list, tuple)):
            case_id = item.get("case_id")
            for attempt in attempts:
                if not isinstance(attempt, Mapping):
                    continue
                merged = dict(attempt)
                if "case_id" not in merged and isinstance(case_id, str):
                    merged["case_id"] = case_id
                entries.append(merged)
        else:
            entries.append(item)
    return entries


def evaluate_run_record_evidence(
    run_record: Mapping[str, Any] | None,
    *,
    completion_sha256_by_key: Mapping[tuple[str, int], str] | None = None,
) -> dict[tuple[str, int], RunAttemptEvidence]:
    """把 run.json 记录按 (case_id, attempt_id) 汇总为执行证据。

    扁平记录（生产 v2）与嵌套记录（历史 v1）都接受；``skipped_resumed``
    不是执行证据，只保留是否跳过；同一 attempt 的重复执行记录若互相
    冲突，取第一条并标记 problem（提取器要求不覆盖首次失败）。

    Args:
        run_record: run.json 内容（可为 None）。
        completion_sha256_by_key: 可选的“attempt 实际 completion 摘要”，用于
            核对 run 记录里的完成摘要。（缺失时不判 mismatch）

    Returns:
        (case_id, attempt_id) → RunAttemptEvidence。
    """
    actual = dict(completion_sha256_by_key or {})
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for entry in _run_entries(run_record):
        case_id = entry.get("case_id")
        attempt_id = entry.get("attempt_id")
        if not isinstance(case_id, str) or not _is_int(attempt_id):
            continue
        grouped.setdefault((case_id, attempt_id), []).append(entry)
    result: dict[tuple[str, int], RunAttemptEvidence] = {}
    for key, records in grouped.items():
        execution = [
            record
            for record in records
            if not (
                record.get("status") == contract.RUN_SKIPPED_STATUS
                or record.get("skipped") is True
            )
        ]
        selected = execution[0] if execution else records[0]
        evidence = RunAttemptEvidence(
            case_id=key[0],
            attempt_id=key[1],
            status=str(selected.get("status") or ""),
            completion_sha256=str(selected.get("completion_sha256") or ""),
            started_utc=str(selected.get("started_utc") or ""),
            finished_utc=str(selected.get("finished_utc") or ""),
            worker_exit_code=_optional_int(selected.get("worker_exit_code")),
            worker_timed_out=_strict_bool(selected.get("worker_timed_out")),
            worker_interrupted=_strict_bool(selected.get("worker_interrupted")),
            budget_s=_parse_float(selected.get("budget_s")),
            resource_complete=_strict_bool(selected.get("resource_complete")),
            wrapper_wall_s=str(selected.get("wrapper_wall_s") or ""),
            wrapper_finished_utc=str(selected.get("wrapper_finished_utc") or ""),
            skipped=not execution,
            record_count=len(records),
        )
        evidence.resource_expected = expected_resource_complete(evidence)
        if evidence.resource_complete is None or evidence.resource_expected is None:
            evidence.resource_consistent = None
        else:
            evidence.resource_consistent = (
                evidence.resource_complete is evidence.resource_expected
            )
        if evidence.resource_consistent is False:
            suffix = "run.resource_complete 与父进程/超时/截止事实矛盾"
            evidence.problem = (
                f"{evidence.problem}；{suffix}" if evidence.problem else suffix
            )
        if not execution:
            evidence.problem = "run.skipped_resumed"
        else:
            # 冲突只看执行记录：skipped_resumed 是恢复占位，不是执行证据。
            if len({str(record.get("status") or "") for record in execution}) > 1:
                evidence.problem = "run.attempt_record 冲突（同一 attempt 存在状态不一致的记录）"
            if len({str(record.get("completion_sha256") or "") for record in execution}) > 1:
                evidence.problem = "run.attempt_record 冲突（同一 attempt 存在完成摘要不一致的记录）"
        expected_sha = actual.get(key, "")
        if expected_sha and evidence.completion_sha256:
            if evidence.completion_sha256 != expected_sha:
                evidence.problem = "run.completion_sha256 与 attempt 实际完成摘要不一致"
            evidence.completion_sha256_match = evidence.completion_sha256 == expected_sha
        result[key] = evidence
    return result


def evaluate_attempt_evidence(
    attempt_dir: Path,
    *,
    attempt_id: int = 0,
    case_id: str = "",
    expectation: CaseExpectation | None = None,
    run_evidence: RunAttemptEvidence | None = None,
    project_root: Path | None = None,
    closure_cache: dict[str, dict[str, Any]] | None = None,
    verify_closures: bool = False,
) -> EvidenceReport:
    """统一评估一个 attempt 目录的全部证据（唯一判定入口）。

    调用方只做策略映射：协调器据 ``invalid_reasons``/``conflicts``/缺失事项
    决定停批与退出码；提取器据同一结论填充原始行与统计，不再重复判定。

    Args:
        attempt_dir: attempt 目录（含 case/completion/process/payload/快照）。
        attempt_id: attempt 编号（尝试目录名同源）。
        case_id: 期望 case 标识（空串表示不核对 completion.case_id）。
        expectation: 权威 case 期望；缺省按 attempt 本地自洽处理。
        run_evidence: run.json 中该 attempt 的执行记录事实。
        project_root: 仓库根（闭包核对用）。
        closure_cache: 闭包核对缓存。
        verify_closures: 是否核对工具/科学代码闭包（协调器执行路径无需）。

    Returns:
        ``EvidenceReport``。
    """
    documents = load_attempt_documents(attempt_dir)
    expectation = expectation or CaseExpectation()
    report = EvidenceReport(
        attempt_id=attempt_id,
        attempt_dir=Path(attempt_dir),
        expected_case_id=case_id,
        documents=documents,
        case=CaseFacts(),
        case_state=documents.case.state,
        case_error=documents.case.error,
        completion_state=documents.completion.state,
        completion_error=documents.completion.error,
        process_state=documents.process.state,
        process_error=documents.process.error,
        attempt_error_state=documents.attempt_error.state,
        payload_state=documents.payload.state,
        payload_error=documents.payload.error,
        snapshot_manifest_state=documents.snapshot_manifest.state,
    )
    if documents.case.state == "ok" and isinstance(documents.case.value, Mapping):
        report.case_json = documents.case.value
    report.completion = documents.completion.value if documents.completion.state == "ok" else None
    report.process = documents.process.value if documents.process.state == "ok" else None
    report.attempt_error = (
        documents.attempt_error.value if documents.attempt_error.state == "ok" else None
    )
    report.payload = documents.payload.value if documents.payload.state == "ok" else None
    report.snapshot_manifest = (
        documents.snapshot_manifest.value
        if documents.snapshot_manifest.state == "ok" and isinstance(documents.snapshot_manifest.value, Mapping)
        else None
    )
    collector = _Collector(report)

    case_facts, case_issues = evaluate_case_document(
        documents.case,
        expectation=expectation,
        project_root=project_root or Path("."),
        closure_cache=closure_cache,
        verify_closures=verify_closures and documents.case.state == "ok",
    )
    report.case = case_facts
    for issue in case_issues:
        collector.issue(issue.dimension, issue.kind, issue.code, issue.detail)
    # case.json 身份核对本身失败时，ensure 状态可见。
    if documents.case.state == "bad":
        report.status = "invalid"

    _evaluate_status(report, collector)
    _evaluate_completion(report, collector, expectation=expectation, case_id=case_id)
    _evaluate_process(report, collector)
    _evaluate_artifacts(report, collector)
    _evaluate_payload(report, collector)
    _check_evaluation_consistency(report, collector)
    _check_declarations_consistency(report, collector)

    # 运行记录事实（若调用方提供）：只看执行记录，不覆盖 attempt 本地事实。
    if run_evidence is not None:
        report.run_attempt_status = run_evidence.status
        report.resource_complete = run_evidence.resource_complete
        report.resource_expected = run_evidence.resource_expected
        report.resource_consistency = run_evidence.resource_consistent
        report.run_process_consistency = _process_run_consistency(
            report, run_evidence
        )
        report.wrapper_wall_s = run_evidence.wrapper_wall_s
        if run_evidence.resource_consistent is False:
            collector.conflict(
                "run",
                "run.resource_complete",
                "run.resource_complete 与父进程/超时/截止事实矛盾",
            )
        if report.run_process_consistency is False:
            collector.conflict(
                "run",
                "process.run_record",
                "process.json 与 run.json 执行记录矛盾",
            )
        if (
            report.completion_state == "ok"
            and run_evidence.completion_sha256
            and report.completion is not None
        ):
            report.run_completion_sha256_match = (
                run_evidence.completion_sha256 == documents.completion.sha256()
            )
        if run_evidence.problem:
            kind = "invalid" if run_evidence.problem.startswith("run.completion_sha256") else "conflict"
            collector.issue("run", kind, run_evidence.problem, run_evidence.problem)

    if report.resource_verified is None:
        report.resource_verified = _resource_verified(report)

    _evaluate_identity(report, collector)
    _compute_overall(report, collector)
    effect_checks = _effect_evidence_checks(report)
    report.effect_checks = effect_checks
    effect_text, _unknown, _failed = _combine_checks(effect_checks)
    report.computed_effect_observable = effect_text
    return report


def case_identity_problem(report: EvidenceReport) -> str | None:
    """恢复/续跑用的 case 身份问题；``None`` 表示身份可核对且一致。

    覆盖 case.json 缺失/损坏、合同校验失败、identity_sha256/scenario_sha256
    与清单期望不一致、v2 case_key 重算不一致；工作树闭包差异不属于身份漂移。
    """
    if report.case_state == "absent":
        return "attempt 目录缺少 case.json"
    if report.case_state == "bad":
        return f"case.json 不可读（{report.case_error}）"
    if report.case.validation != "ok":
        return "case.json 未通过合同校验"
    if report.case.identity_match is False:
        return "case.json identity_sha256 与展开期望不一致"
    if report.case.kind == "v2":
        if report.case.case_key_match is False:
            return "case.json case_key 与科学条件重算不一致"
        if report.case.scenario_sha256_match is False:
            return "case.json scenario_sha256 与展开期望不一致"
    return None


def process_gate_problems(report: EvidenceReport) -> list[str]:
    """进程合同门禁：返回所有非 ``True`` 检查（恢复决策必须严格全真）。"""
    return [
        f"process.{name.split('.', 1)[1] if name.startswith('process.') else name}"
        for name, value in _process_gate_checks(report)
        if value is not True
    ]


def process_terminal_problem(
    process_record: Mapping[str, Any] | None,
    *,
    status: str | None = None,
) -> str | None:
    """只读核对 process.json 严格终态；返回问题描述或 ``None``。

    与执行路径的门禁同源：schema/state/finished_utc/exit_code/timed_out/
    interrupted/error/cleanup 任一缺失或矛盾都视为不可核验；``status`` 为
    ``completed`` 时额外要求 exit_code==0 且未超时/中断。
    """
    if not isinstance(process_record, Mapping):
        return "缺少 process.json 或顶层不是对象"
    placeholder = Path("<process.json>")
    documents = AttemptDocuments(
        attempt_dir=placeholder,
        case=JsonDocument(path=placeholder),
        completion=JsonDocument(path=placeholder),
        process=JsonDocument(
            path=placeholder, state="ok", raw=b"", value=dict(process_record)
        ),
        attempt_error=JsonDocument(path=placeholder),
        payload=JsonDocument(path=placeholder),
        snapshot_manifest=JsonDocument(path=placeholder),
    )
    report = EvidenceReport(
        attempt_id=0,
        attempt_dir=placeholder,
        documents=documents,
        case=CaseFacts(),
        status=status or "",
    )
    report.process = dict(process_record)
    collector = _Collector(report)
    _evaluate_process(report, collector)
    problems = [issue.detail for issue in report.issues]
    problems.extend(
        f"process 终态检查未通过：{name}"
        for name, value in _process_gate_checks(report)
        if value is not True
    )
    return "; ".join(dict.fromkeys(problems)) or None


def _completion_gate_checks(
    report: EvidenceReport, *, status: str
) -> list[tuple[str, bool | None]]:
    """completion 完成证据检查（缺失→None，明确不符→False）。

    这里的检查集就是“完整终态验证所需的证据清单”：缺失证据是否阻止完整
    终态验证，与事实定义在同一处维护，不再在门禁处另列白名单。
    ``status`` 决定哪些字段是必需的：任何由 completion 声明的终态都要求
    完成身份、后端与执行输入可核对；``completed`` 另外要求完整评价副本、
    无 error、未超软截止。
    """
    completion = report.completion
    if not isinstance(completion, Mapping):
        return [
            ("completion", False if report.completion_state == "bad" else None)
        ]
    produced_required = status == "completed"
    checks: list[tuple[str, bool | None]] = [("completion", True)]
    expected_schema = (
        contract.LEGACY_COMPLETION_SCHEMA
        if report.case.kind == "legacy"
        else contract.COMPLETION_SCHEMA
    )
    schema = completion.get("schema")
    checks.append(
        (
            "completion.schema",
            True if schema == expected_schema else (None if schema is None else False),
        )
    )
    raw_status = completion.get("status")
    checks.append(
        (
            "completion.status",
            True
            if raw_status in contract.COMPLETION_STATUSES
            else (None if raw_status is None else False),
        )
    )
    attempt_value = completion.get("attempt_id")
    checks.append(
        (
            "completion.attempt_id",
            True
            if _is_int(attempt_value) and attempt_value == report.attempt_id
            else (None if attempt_value is None else False),
        )
    )
    case_value = completion.get("case_id")
    if report.expected_case_id:
        checks.append(
            (
                "completion.case_id",
                True
                if case_value == report.expected_case_id
                else (None if case_value is None else False),
            )
        )
    else:
        checks.append(("completion.case_id", True if _is_text(case_value) else None))
    identity_value = completion.get("identity_sha256")
    checks.append(
        (
            "completion.identity_sha256",
            True
            if _is_digest_text(identity_value)
            else (None if identity_value is None else False),
        )
    )
    if report.case.kind == "v2":
        case_key = completion.get("case_key")
        checks.append(
            (
                "completion.case_key",
                True
                if _is_text(case_key)
                else (None if case_key is None else False),
            )
        )
    backend = completion.get("backend")
    if isinstance(backend, Mapping):
        missing_backend = [
            name for name in contract.BACKEND_SHARED_KEYS if name not in backend
        ]
        mismatch_backend = [
            name
            for name in contract.BACKEND_SHARED_KEYS
            if name in backend and backend.get(name) != contract.EXPECTED_BACKEND[name]
        ]
        if mismatch_backend:
            checks.append(("completion.backend", False))
        elif missing_backend:
            checks.append(("completion.backend", None))
        else:
            checks.append(("completion.backend", True))
    elif backend is None and not produced_required:
        # 合法早停：未执行回合时后端证据允许不存在（不伪造）。
        pass
    else:
        checks.append(("completion.backend", None if backend is None else False))
    inputs = completion.get("input_sha256")
    if isinstance(inputs, Mapping):
        missing_inputs = [
            role
            for role in contract.EXECUTION_INPUT_ROLES
            if not _is_digest_text(inputs.get(role))
        ]
        checks.append(
            ("completion.input_sha256", True if not missing_inputs else None)
        )
    elif inputs is None and not produced_required:
        pass
    else:
        checks.append(("completion.input_sha256", None if inputs is None else False))
    evaluation = completion.get("evaluation")
    if isinstance(evaluation, Mapping):
        checks.append(("completion.evaluation", True))
    elif evaluation is None and not produced_required:
        # 合法早停没有科学评价；不把不存在的科学事实当成工程缺失。
        pass
    else:
        checks.append(("completion.evaluation", None if evaluation is None else False))
    run_attempted = completion.get("run_attempted")
    if not isinstance(run_attempted, bool):
        checks.append(("completion.run_attempted", None))
    else:
        checks.append(
            ("completion.run_attempted", run_attempted if status == "completed" else True)
        )
    failure_reason = completion.get("failure_reason")
    if status == "completed":
        checks.append(("completion.failure_reason", failure_reason is None))
    else:
        checks.append(("completion.failure_reason", True if _is_text(failure_reason) else None))
    if status == "completed":
        if "error" in completion:
            checks.append(("completion.error", completion.get("error") is None))
        else:
            checks.append(("completion.error", None))
        deadline = completion.get("deadline")
        if isinstance(deadline, Mapping) and "deadline_exceeded" in deadline:
            deadline_value = _strict_bool(deadline.get("deadline_exceeded"))
            checks.append(
                (
                    "deadline.deadline_exceeded",
                    (deadline_value is False) if deadline_value is not None else None,
                )
            )
        else:
            checks.append(("deadline.deadline_exceeded", None))
    elif status == "error":
        error_value = completion.get("error")
        checks.append(
            (
                "completion.error",
                True
                if isinstance(error_value, (str, Mapping))
                else (None if error_value is None else False),
            )
        )
    elif status == "timeout":
        deadline = completion.get("deadline")
        if isinstance(deadline, Mapping) and "deadline_exceeded" in deadline:
            checks.append(
                ("deadline.deadline_exceeded", _strict_bool(deadline.get("deadline_exceeded")))
            )
        else:
            checks.append(("deadline.deadline_exceeded", None))
    return checks


def completion_gate_problems(report: EvidenceReport) -> list[str]:
    """协调器用的完整终态证据门禁：返回必须停批的问题（工程/证据缺陷）。

    科学失败（timeout/error/interrupted 且证据可复核）不是问题；但任何终态
    都必须能核验“进程终态 + 完成身份/后端/输入”这些共享证据。完整终态所需
    的检查项与事实定义同处维护（``_completion_gate_checks``），不再另列白名单。
    """
    problems: list[str] = []
    problems.extend(report.invalid_reasons)
    problems.extend(report.conflicts)
    for issue in report.issues:
        if issue.kind not in {"invalid", "conflict"} or not issue.detail:
            continue
        text = f"{issue.code}: {issue.detail}"
        if text not in problems:
            problems.append(text)
    status = report.status
    terminal = {"completed", "timeout", "error", "interrupted"}
    if status == "invalid":
        problems.append("status=invalid（attempt 证据无效）")
    elif status not in terminal:
        problems.append(f"status={status}（缺少可复核的终态证据）")
    if report.identity_verified == "false":
        problems.append("identity_verified=false")
    if status in terminal:
        checks: list[tuple[str, bool | None]] = []
        checks.extend(_process_gate_checks(report))
        if isinstance(report.completion, Mapping) or status == "completed":
            checks.extend(_completion_gate_checks(report, status=status))
        if status == "completed":
            checks.extend(_payload_gate_checks(report))
            checks.append(("artifacts.digest", report.artifact_digest_match))
            checks.append(
                (
                    "payload.artifact_bound",
                    True if report.payload_artifact_bound else None,
                )
            )
        for name, value in checks:
            if value is True:
                continue
            problems.append(
                f"missing:{name}" if value is None else f"invalid:{name}"
            )
        if report.resource_consistency is False:
            problems.append(
                "conflict:run.resource_complete 与父进程/超时/截止事实矛盾"
            )
        if report.run_process_consistency is False:
            problems.append("conflict:process.json 与 run.json 执行记录矛盾")
    return list(dict.fromkeys(problems))
