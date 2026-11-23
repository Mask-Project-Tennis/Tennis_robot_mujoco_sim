"""启动编排门禁（``validate_phase_start``）：运行器启动前校验阶段前置条件。

分支顺序与 F 完全一致：任务清单校验 → campaign root 存在 → P0 代码身份 →
P1 冻结/P0 摘要 → P2–P4 先冻结校验再消费前序决策 → P4 锁参。runner 通过
``gates.validate_phase_start`` 模块属性调用并做 ``inspect.signature`` 探测，
迁移后由旧 facade 转发，签名/异常传播不变。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    MODES,
    PHASES,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    TaskSpec,
    code_identity_digest,
    load_json,
    normalize_p4_selection,
    read_tasks,
    sha256_file,
)
from scripts.exp.tuning_gates import seams
from scripts.exp.tuning_gates.constants import (
    _DEFAULT_REPO_ROOT,
    _PREVIOUS_PHASE,
    FREEZE_CHECKS,
)
from scripts.exp.tuning_gates.decisions import (
    _decision_selected_list,
    validate_phase_decision,
)
from scripts.exp.tuning_gates.digests import (
    _is_sha256,
    _require_non_empty_str,
    _require_positive_int,
    _require_positive_number,
)
from scripts.exp.tuning_gates.errors import GateError
from scripts.exp.tuning_gates.identity import (
    _config_path,
    validate_freeze,
    validate_physics_source_copies,
)

# ---------------------------------------------------------------------------
# 5) 阶段启动校验
# ---------------------------------------------------------------------------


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
        if task.schema_version not in (
            TASK_SCHEMA_VERSION_V2,
            TASK_SCHEMA_VERSION_V3,
        ):
            raise GateError(
                f"{phase} 任务不是 v2/v3 可执行任务：{task.task_id}"
                f"（schema={task.schema_version!r}）"
            )
        if not task.is_executable:
            raise GateError(f"{phase} 任务缺少载荷摘要：{task.task_id}")
    return worker_count, timeout, campaign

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
        current = seams.collect_code_identity(Path(repo_root))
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
    # v3 campaign 启动前校验“物理副本”：物化时冻结的 physics_estimates 必须
    # 与执行时真正注入的生效物理参数逐项相等；v2 旧 campaign 完全跳过，保持
    # 旧启动行为与结果键逐字节不变。
    if getattr(config, "task_schema_version", None) == TASK_SCHEMA_VERSION_V3:
        result.update(validate_physics_source_copies(config))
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
