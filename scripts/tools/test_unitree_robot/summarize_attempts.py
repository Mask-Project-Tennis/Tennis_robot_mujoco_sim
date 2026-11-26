"""R1D 分级验收只读汇总：列出全部 attempt 并报告关系是否成立。

本工具只读取既有 attempt 目录下的 ``r1d_acceptance_summary.json``、可选的
``attempt_meta.json``（fake/离线标记）与白名单原始产物（send/publish/samples/
raw/sdk_call_events），**不写任何文件、不覆盖原件、不筛选“最好结果”**：每个
attempt 都按目录原样列出，失败/中止/无效/重复/混合一律显式报告。

A9 要求“全部尝试可追溯”，因此一个目录只要有 ``r1d_acceptance_summary.json``
**或**至少一个白名单原始产物，就视为可归属于一次 attempt（无关空目录/缓存目录
不算）。进程在连接或运动后中断、已落盘原始产物但尚未写 summary 的目录，会被
计为 ``invalid``/``incomplete``（疑似未完成），绝不因为缺 summary 而静默消失。
摘要内的必要来源身份（case/side、模板与硬件配置 sha256、code_sha、sdk_version、
evidence_kind）任一项缺失或非法，也一律标为 invalid 并逐项列出原因。

每个 attempt 按证据来源分三态：

- ``real``：``provenance.evidence_kind == "real_sdk"``，且 summary 内 SDK 证据
  自洽可用（``evidence_available``/``sdk_evidence_available`` 为 true，且
  ``provenance.sdk_observation`` 与 ``evidence.sdk_events`` 的事件/负载计数一致、
  事件数 > 0）；
- ``fake``：``attempt_meta.json`` 显式 fake/离线标记，或
  ``provenance.evidence_kind == "fake"``（兼容旧的
  ``provenance.sdk_observation`` 同名字段标记）；
- ``unclassified``：其余一切情况（字段缺失、``unknown``、证据不可用/不一致、
  attempt 自身无效）；**缺失字段一律按 unknown 处理，绝不当成真实**。

判定为“合格关系成立”（退出码 0）需要同时满足：

- 至少发现 1 个 attempt，且全部可解析、``verdict=pass``；
- 每个 attempt 都带有完整的必要来源身份（``attempt.case`` 为已知用例、
  ``attempt.side`` 为 left/right、模板/硬件配置 sha256 非空且长度合理、
  ``provenance.code_sha``/``sdk_version`` 非空、``evidence_kind`` 为合法三态）；
  缺失或非法即记为 invalid；
- attempt id 不重复；
- 每个 attempt 都必须被证认为 ``real``（fake 与 unclassified 都阻止合格）；
- 同一 case 内冻结模板 sha256、硬件配置 sha256、机体 side 一致；不同 case 允许
  使用不同模板/硬件（02–07 逐 case 各用一份模板），逐 case 在 ``cases`` 中列出；
  代码树 ``code_sha`` 与 SDK 版本仍须全局一致；
- 必须显式给出 ``--expected-attempts``，且实际尝试数不少于计划次数；
  **未提供计划次数时无法判定次数是否满足计划，不得汇总为合格**
  （报告显式给出“未提供计划次数”，``qualified=false``，退出码 1）。

退出码：0 = 全部合格关系成立；1 = 存在不足/混合/失败/中止/无效/未证认记录；
2 = 参数错误（例如汇总根目录不存在）。``--help`` 退出码 0。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 说明：先注入同目录路径，故本导入位于路径设置之后（导入块顺序规则不适用）。
import _common

from src.real.r1d.diagnostics.acceptance_config import (
    R1D_ACCEPTANCE_CASES,
    R1D_ACCEPTANCE_SIDES,
)

_SUMMARY_JSON_NAME = "r1d_acceptance_summary.json"
_META_JSON_NAME = "attempt_meta.json"
_REPORT_SCHEMA = "r1d_acceptance_attempts_summary_v1"
_KNOWN_VERDICTS = ("pass", "fail", "aborted")
# 已知验收用例/机体侧取值域：唯一事实来源是库层 acceptance_config，汇总侧
# 只消费不复制常量（该模块只做 YAML 纯校验，导入无模型加载/连接/写盘副作用）。
_KNOWN_CASES = R1D_ACCEPTANCE_CASES
_KNOWN_SIDES = R1D_ACCEPTANCE_SIDES
# A9：可归属于一次 attempt 的白名单原始产物。目录内只要有其中之一（或 summary
# 本身），就不得因缺 summary 被汇总静默漏掉；不在白名单且无 summary 的目录
# （缓存/日志/任意空目录）不算 attempt。
_ATTEMPT_ARTIFACT_NAMES = (
    "diagnostic_send_log.csv",
    "diagnostic_publish_records.csv",
    "diagnostic_samples.csv",
    "diagnostic_raw.npz",
    "sdk_call_events.csv",
    _SUMMARY_JSON_NAME,
)
# 配置来源 sha256 的完整性下限：真实值为 64 位十六进制，这里只拒绝空值/明显
# 截断的占位值（完整性检查，不做密码学校验）。
_MIN_SHA256_TEXT_LENGTH = 32
_FAKE_HINTS = ("fake", "sim", "simulated", "offline", "loopback", "mock")
_FAKE_FLAG_KEYS = ("fake", "fake_transport", "offline", "simulated")
_FAKE_TEXT_KEYS = ("environment", "transport")
# 证据来源三态（冻结接口：provenance.evidence_kind 取值域）。
_EVIDENCE_KIND_REAL = "real_sdk"
_EVIDENCE_KIND_FAKE = "fake"
_EVIDENCE_KIND_UNKNOWN = "unknown"
_KNOWN_EVIDENCE_KINDS = (
    _EVIDENCE_KIND_REAL,
    _EVIDENCE_KIND_FAKE,
    _EVIDENCE_KIND_UNKNOWN,
)
# attempt 分类三态：real/fake/unclassified（仅 real 允许聚合为实机合格）。
_CLASSIFICATION_REAL = "real"
_CLASSIFICATION_FAKE = "fake"
_CLASSIFICATION_UNCLASSIFIED = "unclassified"
_CASE_UNKNOWN = "(未标注 case)"


@dataclass
class _AttemptRecord:
    """单个 attempt 目录的只读摘要（原样记录，不做筛选）。"""

    directory: str
    attempt_id: str
    case: str | None = None
    side: str | None = None
    verdict: str | None = None
    reasons: list[str] = field(default_factory=list)
    invalid: bool = False
    invalid_reason: str | None = None
    fake: bool = False
    fake_sources: list[str] = field(default_factory=list)
    evidence_kind: str = _EVIDENCE_KIND_UNKNOWN
    classification: str = _CLASSIFICATION_UNCLASSIFIED
    classification_reason: str | None = None
    template_sha256: str | None = None
    hardware_sha256: str | None = None
    hardware_path: str | None = None
    sdk_version: str | None = None
    code_sha: str | None = None
    # append-only（C1-R01）：目录有原始产物但缺 summary 时 incomplete=True，
    # 并记录已落盘的白名单产物，便于人读/机器读报告定位中断发生在哪一步之后。
    incomplete: bool = False
    observed_artifacts: list[str] = field(default_factory=list)


def _load_json(path: Path) -> dict[str, Any] | None:
    """读取 JSON 对象；文件不存在或不是对象时返回 None。"""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _status_dict(container: Any, key: str) -> dict[str, Any]:
    """从容器里取一个 dict 字段；非 dict 时返回空字典。"""
    if isinstance(container, dict):
        value = container.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _text(value: Any) -> str | None:
    """把可选文本字段规范成 str | None。"""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def _looks_fake(value: Any) -> bool:
    """判断一个文本/布尔字段是否表示 fake/离线。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        return any(hint in lowered for hint in _FAKE_HINTS)
    return False


def _detect_fake(
    directory: Path, summary: dict[str, Any]
) -> tuple[bool, list[str]]:
    """从 attempt_meta.json 与旧版 sdk_observation 字段识别显式 fake/离线标记。

    说明：``provenance.evidence_kind`` 是主判据（见 :func:`_classify_attempt`）；
    本函数保留对 ``attempt_meta.json`` 与
    ``provenance.sdk_observation`` 同名字段的兼容识别，用于旧 attempt 与显式
    注入 transport 的离线标记，避免旧证据被误当真实。
    """
    sources: list[str] = []
    meta = _load_json(directory / _META_JSON_NAME)
    if meta is not None:
        for key in _FAKE_FLAG_KEYS:
            if meta.get(key) is True:
                sources.append(f"attempt_meta.json:{key}")
        for key in _FAKE_TEXT_KEYS:
            value = meta.get(key)
            if _looks_fake(value):
                sources.append(f"attempt_meta.json:{key}={value}")
    observation = _status_dict(_status_dict(summary, "provenance"), "sdk_observation")
    for key in _FAKE_FLAG_KEYS:
        if observation.get(key) is True:
            sources.append(f"provenance.sdk_observation:{key}")
    for key in _FAKE_TEXT_KEYS:
        value = observation.get(key)
        if _looks_fake(value):
            sources.append(f"provenance.sdk_observation:{key}={value}")
    return bool(sources), sources


def _int_value(value: Any) -> int | None:
    """把可选计数字段规范成 int | None（排除 bool 与字符串）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _normalize_evidence_kind(value: Any) -> str:
    """把 provenance.evidence_kind 规范到冻结取值域；缺失/非法一律 unknown。"""
    text = _text(value)
    if text is None:
        return _EVIDENCE_KIND_UNKNOWN
    lowered = text.strip().lower()
    if lowered in _KNOWN_EVIDENCE_KINDS:
        return lowered
    return _EVIDENCE_KIND_UNKNOWN


def _sdk_evidence_verdict(summary: dict[str, Any]) -> tuple[bool, str]:
    """校验 summary 内 SDK 证据是否可用且自洽（真实传输事件链的必要条件）。

    判定所需：至少一个 ``evidence_available``/``sdk_evidence_available`` 标记且
    全为 true；``provenance.sdk_observation`` 与 ``evidence.sdk_events`` 同时给出
    事件/负载计数时必须相等；事件总数须为正整数（真实驱动安装 observer 后必然
    产生 SDK 调用事件）；``provenance.installed_sdk_version`` 必须存在（真实传输
    层只可能在 SDK 可导入时存在，缺失即证据链不完整）。任一条件不满足都返回
    ``False`` 与中文原因，调用方据此把 attempt 归为 unclassified（不得当 real）。

    Returns:
        ``(可证认, 原因)``；可证认时原因为空字符串。
    """
    provenance = _status_dict(summary, "provenance")
    observation = _status_dict(provenance, "sdk_observation")
    evidence_block = _status_dict(summary, "evidence")
    events_block = _status_dict(evidence_block, "sdk_events")

    availability: list[str] = []
    if "evidence_available" in observation:
        availability.append(
            "provenance.sdk_observation.evidence_available"
            if observation.get("evidence_available") is True
            else "provenance.sdk_observation.evidence_available!=true"
        )
    if "sdk_evidence_available" in evidence_block:
        availability.append(
            "evidence.sdk_evidence_available"
            if evidence_block.get("sdk_evidence_available") is True
            else "evidence.sdk_evidence_available!=true"
        )
    if not availability:
        return False, "缺少 SDK 证据可用标记（evidence_available/sdk_evidence_available）"
    unavailable = [item for item in availability if item.endswith("!=true")]
    if unavailable:
        return False, f"SDK 证据标记为不可用：{', '.join(unavailable)}"

    observed_events = _int_value(observation.get("events_total"))
    evidenced_events = _int_value(events_block.get("events_total"))
    observed_payloads = _int_value(observation.get("payloads_total"))
    evidenced_payloads = _int_value(events_block.get("payloads_total"))
    if observed_events is None and evidenced_events is None:
        return False, "缺少 SDK 事件计数 events_total"
    if (
        observed_events is not None
        and evidenced_events is not None
        and observed_events != evidenced_events
    ):
        return False, (
            "provenance.sdk_observation 与 evidence.sdk_events 的 events_total "
            f"不一致（{observed_events} != {evidenced_events}）"
        )
    if (
        observed_payloads is not None
        and evidenced_payloads is not None
        and observed_payloads != evidenced_payloads
    ):
        return False, (
            "provenance.sdk_observation 与 evidence.sdk_events 的 payloads_total "
            f"不一致（{observed_payloads} != {evidenced_payloads}）"
        )
    events_total = evidenced_events if evidenced_events is not None else observed_events
    if events_total is None or events_total <= 0:
        return False, "SDK 事件数为 0 或非法，无法证认真实调用链"
    # A4：真实链还必须有「已安装 SDK 版本」证据。真实传输层只有在 SDK 可导入
    # 时才存在，因此部署主机上该字段应有值；缺失说明证据链不完整（例如测试
    # 替身谎报 evidence_kind=real_sdk），一律降级为 unclassified，不得当实机合格。
    installed_sdk_version = _text(provenance.get("installed_sdk_version"))
    if installed_sdk_version is None:
        return False, (
            "缺少已安装 SDK 版本证据（provenance.installed_sdk_version），"
            "无法确认本次尝试来自真实 SDK 调用链"
        )
    return True, ""


def _classify_attempt(
    directory: Path, summary: dict[str, Any]
) -> tuple[str, str | None, list[str], str]:
    """把 attempt 分为 real/fake/unclassified 三态并给出中文原因。

    判据（任一条件不满足即降级，绝不把未知当真实）：

    - fake：attempt_meta/旧观测字段显式离线标记，或
      ``provenance.evidence_kind == "fake"``；
    - real：仅当 ``provenance.evidence_kind == "real_sdk"`` 且
      :func:`_sdk_evidence_verdict` 证明 SDK 证据可用自洽；
    - unclassified：其余（缺失/unknown/证据不可用或不一致）。

    Returns:
        ``(classification, 原因, fake 来源, evidence_kind)``。
    """
    provenance = _status_dict(summary, "provenance")
    has_evidence_kind = "evidence_kind" in provenance
    evidence_kind = _normalize_evidence_kind(provenance.get("evidence_kind"))
    fake_marked, fake_sources = _detect_fake(directory, summary)
    if fake_marked:
        return (
            _CLASSIFICATION_FAKE,
            "attempt_meta/旧观测字段显式标记 fake/离线",
            fake_sources,
            evidence_kind,
        )
    if evidence_kind == _EVIDENCE_KIND_FAKE:
        return (
            _CLASSIFICATION_FAKE,
            "provenance.evidence_kind=fake（显式声明非真实 SDK 传输）",
            [*fake_sources, "provenance.evidence_kind=fake"],
            evidence_kind,
        )
    if evidence_kind == _EVIDENCE_KIND_REAL:
        evidence_ok, evidence_reason = _sdk_evidence_verdict(summary)
        if evidence_ok:
            return _CLASSIFICATION_REAL, None, fake_sources, evidence_kind
        return (
            _CLASSIFICATION_UNCLASSIFIED,
            f"evidence_kind=real_sdk 但 SDK 证据不足：{evidence_reason}",
            fake_sources,
            evidence_kind,
        )
    if not has_evidence_kind:
        return (
            _CLASSIFICATION_UNCLASSIFIED,
            "缺少 provenance.evidence_kind（按 unknown 处理，不得算实机合格）",
            fake_sources,
            evidence_kind,
        )
    return (
        _CLASSIFICATION_UNCLASSIFIED,
        "provenance.evidence_kind=unknown（未声明真实 SDK 传输来源）",
        fake_sources,
        evidence_kind,
    )


def _observed_artifacts(directory: Path) -> list[str]:
    """列出目录内可归属于一次 attempt 的白名单产物文件名（固定顺序）。

    Args:
        directory: 候选 attempt 目录。

    Returns:
        命中白名单且真实存在的文件名列表；空列表表示目录不可归属 attempt。
    """
    return [
        name for name in _ATTEMPT_ARTIFACT_NAMES if (directory / name).is_file()
    ]


def _is_attempt_dir(directory: Path) -> bool:
    """判断目录是否可归属于一次 attempt（有 summary 或至少一个原始产物）。"""
    return bool(_observed_artifacts(directory))


def _is_reasonable_sha256(value: str | None) -> bool:
    """判断配置来源 sha256 是否非空且长度合理（仅完整性检查，非密码学校验）。"""
    if value is None:
        return False
    return len(value.strip()) >= _MIN_SHA256_TEXT_LENGTH


def _is_non_empty_text(value: str | None) -> bool:
    """判断文本字段是否非空（仅空白也视为缺失）。"""
    return value is not None and bool(value.strip())


def _required_identity_issues(
    attempt: dict[str, Any],
    config: dict[str, Any],
    provenance: dict[str, Any],
) -> list[str]:
    """校验 A9 可追溯所需的最小来源身份集合，逐项返回缺失/非法原因。

    缺失任何一项都意味着该 attempt 无法被归属到“哪一次冻结配置、哪一棵代码树、
    哪一套 SDK 身份”，后续的模板/硬件/side/code_sha 集合推导会直接忽略它，
    因此必须在加载阶段标成 invalid，而不是当作真实记录参与聚合。

    Args:
        attempt: summary 的 ``attempt`` 节。
        config: summary 的 ``config`` 节。
        provenance: summary 的 ``provenance`` 节。

    Returns:
        中文原因列表；空列表表示必要来源身份完整。
    """
    issues: list[str] = []
    case_text = _text(attempt.get("case"))
    if not _is_non_empty_text(case_text):
        issues.append("缺少 attempt.case（无法归属验收用例）")
    elif case_text is not None and case_text.strip() not in _KNOWN_CASES:
        issues.append(
            f"attempt.case 非法：{case_text.strip()!r}，"
            f"允许 {', '.join(_KNOWN_CASES)}"
        )
    side_text = _text(attempt.get("side"))
    if not _is_non_empty_text(side_text):
        issues.append("缺少 attempt.side（应为 left/right）")
    elif side_text is not None and side_text.strip() not in _KNOWN_SIDES:
        issues.append(
            f"attempt.side 非法：{side_text.strip()!r}，"
            f"允许 {', '.join(_KNOWN_SIDES)}"
        )
    if not _is_reasonable_sha256(_text(config.get("source_template_sha256"))):
        issues.append(
            "缺少 config.source_template_sha256（或长度不足，无法归属冻结模板）"
        )
    if not _is_reasonable_sha256(
        _text(config.get("source_hardware_config_sha256"))
    ):
        issues.append(
            "缺少 config.source_hardware_config_sha256"
            "（或长度不足，无法归属冻结硬件配置）"
        )
    if not _is_non_empty_text(_text(provenance.get("code_sha"))):
        issues.append(
            "缺少 provenance.code_sha（无法归属代码树；"
            "仅有 code_sha_error 不算完整）"
        )
    if not _is_non_empty_text(_text(provenance.get("sdk_version"))):
        issues.append("缺少 provenance.sdk_version（无法归属 SDK 身份）")
    raw_kind = _text(provenance.get("evidence_kind"))
    if "evidence_kind" not in provenance:
        issues.append(
            "缺少 provenance.evidence_kind（应为 real_sdk/fake/unknown）"
        )
    elif not _is_non_empty_text(raw_kind) or (
        raw_kind is not None
        and raw_kind.strip().lower() not in _KNOWN_EVIDENCE_KINDS
    ):
        issues.append(
            f"provenance.evidence_kind 非法：{raw_kind!r}"
            "（允许 real_sdk/fake/unknown）"
        )
    return issues


def _load_attempt(directory: Path) -> _AttemptRecord:
    """读取一个 attempt 目录；解析失败或来源身份不全标记为 invalid 而不跳过。"""
    record = _AttemptRecord(directory=directory.name, attempt_id=directory.name)
    record.observed_artifacts = _observed_artifacts(directory)
    summary_path = directory / _SUMMARY_JSON_NAME
    summary = _load_json(summary_path)
    if summary is None:
        record.invalid = True
        record.classification = _CLASSIFICATION_UNCLASSIFIED
        if summary_path.is_file():
            record.invalid_reason = (
                f"无法解析 {_SUMMARY_JSON_NAME}"
                "（文件存在但不是合法 JSON 对象）"
            )
        else:
            # C1-R01：进程在写 summary 前中断时原始产物已落盘；此类目录必须
            # 计为未完成/无效尝试并进入 problems，不得因缺 summary 而消失。
            record.incomplete = True
            artifacts = [
                name
                for name in record.observed_artifacts
                if name != _SUMMARY_JSON_NAME
            ]
            artifact_text = "、".join(artifacts) if artifacts else "无"
            record.invalid_reason = (
                f"缺少 {_SUMMARY_JSON_NAME}，疑似未完成/中断尝试"
                f"（存在原始产物：{artifact_text}）"
            )
        record.classification_reason = f"无效 attempt：{record.invalid_reason}"
        return record
    attempt = _status_dict(summary, "attempt")
    config = _status_dict(summary, "config")
    provenance = _status_dict(summary, "provenance")
    record.attempt_id = _text(attempt.get("attempt_id")) or directory.name
    record.case = _text(attempt.get("case"))
    record.side = _text(attempt.get("side"))
    record.verdict = _text(summary.get("verdict"))
    raw_reasons = summary.get("reasons")
    if isinstance(raw_reasons, list):
        record.reasons = [str(reason) for reason in raw_reasons]
    record.template_sha256 = _text(config.get("source_template_sha256"))
    record.hardware_sha256 = _text(config.get("source_hardware_config_sha256"))
    record.hardware_path = _text(config.get("source_hardware_config_path"))
    record.sdk_version = _text(provenance.get("sdk_version"))
    record.code_sha = _text(provenance.get("code_sha"))
    (
        record.classification,
        record.classification_reason,
        record.fake_sources,
        record.evidence_kind,
    ) = _classify_attempt(directory, summary)
    record.fake = record.classification == _CLASSIFICATION_FAKE
    invalid_reasons: list[str] = []
    if record.verdict is None:
        invalid_reasons.append("summary 缺少 verdict")
    elif record.verdict not in _KNOWN_VERDICTS:
        invalid_reasons.append(f"未知 verdict：{record.verdict}")
    # C1-R02：必要来源身份缺失/非法 → invalid，不得计入 real、不得参与合格聚合。
    invalid_reasons.extend(_required_identity_issues(attempt, config, provenance))
    if invalid_reasons:
        record.invalid = True
        record.invalid_reason = "；".join(invalid_reasons)
        # 无效 attempt 不参与任何“真实”计数：统一降级为 unclassified。
        record.classification = _CLASSIFICATION_UNCLASSIFIED
        record.classification_reason = (
            f"无效 attempt：{record.invalid_reason}"
        )
    return record


def _iter_attempt_dirs(root: Path) -> list[Path]:
    """列出汇总根下（含根本身）可归属于 attempt 的一层目录。

    可归属 = 目录内有 ``r1d_acceptance_summary.json`` **或**至少一个白名单原始
    产物（C1-R01：中断尝试的 raw/send 记录不得漏报）；无上述内容的无关空目录/
    缓存目录不算 attempt。根本身按同一规则判定。
    """
    candidates: list[Path] = []
    if _is_attempt_dir(root):
        candidates.append(root)
    for child in sorted(root.iterdir()):
        if child.is_dir() and _is_attempt_dir(child):
            candidates.append(child)
    return candidates


def _duplicates(values: list[str]) -> list[str]:
    """返回重复出现的值（保持首次出现顺序）。"""
    seen: set[str] = set()
    repeated: list[str] = []
    for value in values:
        if value in seen and value not in repeated:
            repeated.append(value)
        seen.add(value)
    return repeated


def _collect_roots(paths: list[Path]) -> list[Path]:
    """校验并去重汇总根目录（不存在即视为参数错误）。"""
    roots: list[Path] = []
    for path in paths:
        root = Path(path)
        if not root.is_dir():
            raise _common.UsageError(f"汇总根目录不存在或不是目录：{root}")
        if root not in roots:
            roots.append(root)
    return roots


def build_report(roots: list[Path], *, expected_attempts: int | None) -> dict[str, Any]:
    """构建只读汇总报告字典（不写盘、不筛选结果）。"""
    attempts: list[_AttemptRecord] = []
    for root in roots:
        for directory in _iter_attempt_dirs(root):
            attempts.append(_load_attempt(directory))

    problems: list[str] = []
    if not attempts:
        problems.append("未发现任何 attempt 目录（缺失）")

    invalid = [record for record in attempts if record.invalid]
    incomplete = [record for record in attempts if record.incomplete]
    for record in invalid:
        if record.incomplete:
            problems.append(
                "无效 attempt（未完成/中断，缺少 summary）："
                f"{record.directory}（{record.invalid_reason or '未知原因'}）"
            )
        else:
            problems.append(
                f"无效 attempt：{record.directory}"
                f"（{record.invalid_reason or '未知原因'}）"
            )

    verdicts = [record.verdict or "invalid" for record in attempts]
    failed = [
        record
        for record in attempts
        if not record.invalid and record.verdict in ("fail", "aborted")
    ]
    for record in failed:
        reason_text = "；".join(record.reasons) if record.reasons else "无原因记录"
        problems.append(
            f"存在失败/中止记录：{record.directory}"
            f"（verdict={record.verdict}；{reason_text}）"
        )

    duplicate_ids = _duplicates([record.attempt_id for record in attempts])
    for attempt_id in duplicate_ids:
        problems.append(f"重复 attempt id：{attempt_id}")

    sides = sorted({record.side for record in attempts if record.side})
    template_shas = sorted(
        {record.template_sha256 for record in attempts if record.template_sha256}
    )
    hardware_shas = sorted(
        {record.hardware_sha256 for record in attempts if record.hardware_sha256}
    )
    sdk_versions = sorted(
        {record.sdk_version for record in attempts if record.sdk_version}
    )
    code_shas = sorted({record.code_sha for record in attempts if record.code_sha})

    # M7：模板/硬件/side 按 case 分组检查。02–07 逐 case 各用一份模板，跨 case 的
    # 模板/硬件差异是预期事实（不再判为混合）；同一 case 内仍须一致。
    case_groups: dict[str, list[_AttemptRecord]] = {}
    for record in attempts:
        case_groups.setdefault(record.case or _CASE_UNKNOWN, []).append(record)
    cases: dict[str, dict[str, Any]] = {}
    for case_name in sorted(case_groups):
        group = case_groups[case_name]
        case_template_shas = sorted(
            {record.template_sha256 for record in group if record.template_sha256}
        )
        case_hardware_shas = sorted(
            {record.hardware_sha256 for record in group if record.hardware_sha256}
        )
        case_sides = sorted({record.side for record in group if record.side})
        cases[case_name] = {
            "template_sha": case_template_shas,
            "hardware_sha": case_hardware_shas,
            "side": case_sides,
            "attempts": len(group),
            "verdicts": [record.verdict or "invalid" for record in group],
        }
        if len(case_template_shas) > 1:
            problems.append(
                f"同一 case 内混合模板 sha256：{case_name} → "
                + ", ".join(case_template_shas)
            )
        if len(case_hardware_shas) > 1:
            problems.append(
                f"同一 case 内混合硬件配置 sha256：{case_name} → "
                + ", ".join(case_hardware_shas)
            )
        if len(case_sides) > 1:
            problems.append(
                f"同一 case 内混合机体 side：{case_name} → "
                + ", ".join(case_sides)
            )
    if len(sdk_versions) > 1:
        problems.append(f"混合 SDK 版本：{', '.join(sdk_versions)}")
    if len(code_shas) > 1:
        problems.append(f"混合 code_sha：{', '.join(code_shas)}")

    # B1：fake 与 unclassified 都阻止合格；只有 real 才允许聚合为实机合格。
    fake_attempts = [
        record
        for record in attempts
        if record.classification == _CLASSIFICATION_FAKE
    ]
    real_attempts = [
        record
        for record in attempts
        if record.classification == _CLASSIFICATION_REAL
    ]
    unclassified_attempts = [
        record
        for record in attempts
        if record.classification == _CLASSIFICATION_UNCLASSIFIED
    ]
    for record in fake_attempts:
        sources = "；".join(record.fake_sources) if record.fake_sources else "未标注来源"
        problems.append(
            f"fake/离线 attempt 不得算实机合格：{record.directory}（{sources}）"
        )
    for record in unclassified_attempts:
        problems.append(
            "来源无法证认为真实 SDK 的 attempt（unclassified）不得算实机合格："
            f"{record.directory}（{record.classification_reason or '未给出原因'}）"
        )
    non_fake_attempts = [
        record
        for record in attempts
        if record.classification != _CLASSIFICATION_FAKE
    ]
    if fake_attempts and non_fake_attempts:
        problems.append(
            "fake/离线记录与其他记录混用："
            + "、".join(record.directory for record in fake_attempts)
        )
    if attempts and len(fake_attempts) == len(attempts):
        problems.append("全部 attempt 均标记为 fake/离线：不得聚合为实机通过")
    if attempts and not real_attempts and not fake_attempts:
        problems.append("全部 attempt 均无法证认为真实 SDK 记录：不得聚合为实机通过")

    missing_attempts: int | None = None
    if expected_attempts is None:
        # A9：没有计划次数就无法判定“次数是否足够”，部分次数不得汇总为通过。
        problems.append(
            "未提供计划次数（--expected-attempts）：无法判定尝试次数是否满足计划，"
            "不得汇总为合格（qualified=false）"
        )
    else:
        missing_attempts = max(0, expected_attempts - len(attempts))
        if missing_attempts > 0:
            problems.append(
                f"次数不足：计划 {expected_attempts} 次，实际 {len(attempts)} 次，"
                f"缺失 {missing_attempts} 次"
            )

    qualified = bool(attempts) and not problems
    exit_code = _common.EXIT_PASS if qualified else _common.EXIT_FAIL
    summary = {
        "planned_attempts": expected_attempts,
        "expected_attempts_provided": expected_attempts is not None,
        "actual_attempts": len(attempts),
        "pass_attempts": sum(1 for v in verdicts if v == "pass"),
        "fail_attempts": sum(1 for v in verdicts if v == "fail"),
        "aborted_attempts": sum(1 for v in verdicts if v == "aborted"),
        "invalid_attempts": len(invalid),
        "incomplete_attempts": len(incomplete),
        "missing_attempts": missing_attempts,
        "real_attempts": len(real_attempts),
        "fake_attempts": len(fake_attempts),
        "unclassified_attempts": len(unclassified_attempts),
        "duplicate_attempt_ids": duplicate_ids,
        "sides": sides,
        "template_sha256": template_shas,
        "hardware_sha256": hardware_shas,
        "cases": cases,
        "sdk_versions": sdk_versions,
        "code_shas": code_shas,
    }
    return {
        "schema": _REPORT_SCHEMA,
        "roots": [str(root) for root in roots],
        "attempts": [asdict(record) for record in attempts],
        "summary": summary,
        "problems": problems,
        "qualified": qualified,
        "exit_code": exit_code,
        "note": (
            "只读汇总：列出全部 attempt，不筛选最好结果、不覆盖原件；"
            "有原始产物但缺 summary 的目录按未完成/中断尝试计为 invalid，不得漏报；"
            "必要来源身份（case/side、模板与硬件 sha256、code_sha、sdk_version、"
            "evidence_kind）缺失或非法即 invalid，不得计入 real；"
            "仅 provenance.evidence_kind=real_sdk 且 SDK 证据自洽的 attempt 才算 real，"
            "fake 与 unclassified 均不得聚合为实机通过结论；"
            "未提供 --expected-attempts 时报告“未提供计划次数”并判不合格。"
        ),
    }


def _print_report(report: dict[str, Any]) -> None:
    """打印人读报告（CLI 界面输出）。"""
    summary = report["summary"]
    print("==== R1D 分级验收 attempt 只读汇总 ====")
    print("根目录: " + ", ".join(report["roots"]))
    print(
        "计划/实际: "
        f"{summary['planned_attempts'] if summary['planned_attempts'] is not None else '未指定'}"
        f" / {summary['actual_attempts']}"
    )
    if not summary["expected_attempts_provided"]:
        print(
            "计划次数: 未提供（--expected-attempts）"
            " — 无法判定尝试次数是否满足计划，本次不得汇总为合格"
        )
    print(
        "通过/失败/中止/无效: "
        f"{summary['pass_attempts']} / {summary['fail_attempts']} / "
        f"{summary['aborted_attempts']} / {summary['invalid_attempts']}"
    )
    print(f"未完成/中断（缺 summary）: {summary['incomplete_attempts']}")
    print(
        "real/fake/unclassified: "
        f"{summary['real_attempts']} / {summary['fake_attempts']} / "
        f"{summary['unclassified_attempts']}"
    )
    for case_name, case_info in summary["cases"].items():
        print(
            f"  case={case_name} | attempts={case_info['attempts']} | "
            f"side={case_info['side']} | template_sha256={case_info['template_sha']} | "
            f"hardware_sha256={case_info['hardware_sha']} | "
            f"verdicts={case_info['verdicts']}"
        )
    print("---- 全部 attempt（按发现顺序，不筛选） ----")
    for record in report["attempts"]:
        print(
            f"- {record['directory']} | case={record['case']} | side={record['side']} | "
            f"verdict={record['verdict']} | 分类={record['classification']} | "
            f"evidence_kind={record['evidence_kind']} | "
            f"template_sha256={record['template_sha256']}"
        )
        if record["classification_reason"]:
            print(f"    分类原因: {record['classification_reason']}")
        if record["incomplete"]:
            print(
                "    未完成: 缺少 r1d_acceptance_summary.json"
                f"（存在原始产物：{', '.join(record['observed_artifacts'])}）"
            )
        for reason in record["reasons"]:
            print(f"    原因: {reason}")
        for source in record["fake_sources"]:
            print(f"    fake 来源: {source}")
    if report["problems"]:
        print("---- 不合格关系 ----")
        for problem in report["problems"]:
            print(f"! {problem}")
    else:
        print("全部合格关系成立（仅指证据链关系，不代表实机能力已验收）。")


def _build_parser() -> argparse.ArgumentParser:
    """构造只读汇总工具参数解析器。"""
    parser = argparse.ArgumentParser(
        description=(
            "R1D 分级验收只读汇总：列出全部 attempt，按证据来源分为 real/fake/"
            "unclassified，报告计划/实际/失败/中止/无效/未完成/缺失、重复 id、"
            "同一 case 内混合 template/hardware/side、全局混合 SDK 版本/code_sha 与"
            "失败记录；有原始产物但缺 summary 的目录按未完成/中断尝试计为 invalid，"
            "必要来源身份缺失或非法即 invalid；只有全部 attempt 均 real、pass 且身份"
            "完整时才算合格关系成立；不筛选最好结果、不覆盖原件。"
        )
    )
    parser.add_argument(
        "--output-root",
        action="append",
        dest="output_roots",
        metavar="DIR",
        help=(
            "attempt 根目录（可多次给出；默认 results/unitree_acceptance）。"
            "根目录本身或其一层的子目录包含 r1d_acceptance_summary.json 或至少一个"
            "白名单原始产物（diagnostic_send_log.csv 等）即视为 attempt。"
        ),
    )
    parser.add_argument(
        "--expected-attempts",
        type=int,
        default=None,
        metavar="N",
        help=(
            "计划尝试次数（必填才有合格判定：给出时报告次数不足/缺失；"
            "未提供时报告“未提供计划次数”并判不合格）"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="输出机器可读 JSON（默认输出人读报告）",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="WARNING",
        help="日志级别（默认 WARNING）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行只读汇总并映射退出码（0/1 为关系判定，2 为参数错误）。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    _common.configure_logging(args.log_level)
    expected = args.expected_attempts
    if expected is not None and expected < 1:
        parser.error("--expected-attempts 必须是 ≥1 的整数")
    roots_arg = args.output_roots or ["results/unitree_acceptance"]
    try:
        roots = _collect_roots([Path(item) for item in roots_arg])
    except _common.UsageError as error:
        print(f"[用法错误] {error}", file=sys.stderr)
        return _common.EXIT_USAGE
    report = build_report(roots, expected_attempts=expected)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False))
    else:
        _print_report(report)
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
