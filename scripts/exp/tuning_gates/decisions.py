"""阶段决策 v2 的写与读校验（``write_phase_decision`` /
``validate_phase_decision``）。

决策文件一旦写入同内容幂等、不同内容拒绝覆盖（不可变历史）；未闭合阶段
写决策抛 :class:`PhaseNotClosedError`，读校验源重算未闭合仍抛 ``GateError``。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    MODES,
    TaskSpec,
    atomic_write_json,
    load_json,
    sha256_payload,
)
from scripts.exp.tuning_gates.closure import phase_completion_status
from scripts.exp.tuning_gates.constants import (
    _DECISION_LIMITS,
    _DECISION_PHASES,
    PHASE_DECISION_SCHEMA,
)
from scripts.exp.tuning_gates.digests import (
    _canonical_task_payload,
    _existing_same,
    _jsonable,
    _payload_digest,
    _require_non_empty_str,
    _require_sha256,
    _selected_digest,
    _source_tasks_sha256,
    _utc_now,
)
from scripts.exp.tuning_gates.errors import (
    GateError,
    PhaseNotClosedError,
)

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
