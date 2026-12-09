"""V12 回合的阶段编排（prepare → assemble → run → post_hit → result）。

本模块是 ``src.sim.v12_episode.run_v12_episode`` facade 的唯一实现体。它
**只**做五件事：

1. 校验配置类型（保持旧 ``TypeError`` 文案）；
2. 调用 :func:`~src.sim.episode.preparation.prepare_episode` 得到准备快照，
   并在其返回边界立即按同一绝对 deadline/取消令牌锁存超时或取消终态
   （R3-05；命中时不再进入不可达早退/组装/首次规划）；
3. 球不可达时直接转交 ``build_unreachable_result``（不进入组装/运行）；
4. 调用 :func:`~src.sim.episode.assembly.assemble_episode` 组装并运行
   ``EpisodeRunner``；
5. 调用击打后阶段与结果构造，返回 ``V12EpisodeResult``。

阶段实现不在这里：任何一行准备/组装/指标逻辑都不应复制进本文件。阶段之间
通过 ``EpisodePreparation`` / ``EpisodeAssembly`` 两个不可变(outcome)对象与
``run_metrics`` 显式传递状态；本模块是这些对象生命周期的唯一持有者。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.mpc_controller import MPCController
from src.ilqt.plan_timing import TimingExperimentSpec
from src.ilqt.run_control import cancellation_requested, deadline_reached
from src.robot.robot_profile import load_robot_profile
from src.sim.configuration.types import ResolvedV12Config
from src.sim.episode.assembly import (
    EpisodeAssembly,
    _default_timed_controller_factory,
    assemble_episode,
    assemble_timed_world,
    build_episode_contact_observer,
    build_episode_perception,
    prepare_initial_response,
)
from src.sim.episode.assessment import evidence as evidence_module
from src.sim.episode.assessment import scoring as scoring_module
from src.sim.episode.assessment.records import RecoveryOutcome
from src.sim.episode.assessment.recovery import (
    RECOVERY_TIMED_OUT_REASON,
    run_recovery_hold,
)
from src.sim.episode.assessment.scoring import (
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    EVALUATION_CONTRACT_VERSION_V3,
    evaluate_unreachable,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol
from src.sim.episode.physics import PhysicsOverride
from src.sim.episode.post_hit import run_post_hit
from src.sim.episode.preparation import (
    _legacy_unreachable_preparation,
    compose_episode_preparation,
    prepare_ball_state_unavailable,
    prepare_episode,
    prepare_episode_target,
    prepare_episode_world,
)
from src.sim.episode.results import (
    _aggregate_safety_stop_count,
    build_ball_state_unavailable_result,
    build_early_stop_result,
    build_result,
    build_unreachable_result,
)
from src.sim.episode.types import V12EpisodeResult
from src.sim.episode_runtime import (
    UNSET,
    UnsetType,
    resolve_requested_execution_cap,
    resolve_runtime_options,
)
from src.sim.v12_robot_adapter import V12RobotBundle, build_v12_robot

if TYPE_CHECKING:  # 仅类型检查期导入，运行时零额外依赖
    from src.ilqt.run_control import CancellationToken
    from src.sim.episode.assessment.records import EvaluationEvidence
    from src.sim.episode.preparation import EpisodePreparation


logger = logging.getLogger(__name__)


# B5/S12：R1D 评价路径默认使用的评分合同版本（与 scoring 常量同值）。
# v3 完整继承 v2 的安全否决，命中合格性改由权威拍面 geom 名 + 原始真实
# 拍面接触证据判定；worker/测试可用环境变量
# ``R1D_EVALUATION_CONTRACT_VERSION`` 显式覆盖（历史 v2 重评分必须显式
# 覆盖为 ``r1d_execution_safety_v2``）。
DEFAULT_EVALUATION_CONTRACT_VERSION = EVALUATION_CONTRACT_VERSION_V3
#: 评分合同版本覆盖环境变量（仅 worker/测试进程设置）。
_RECOVERY_CANCELLED_REASON = "cancelled"
_EVALUATION_CONTRACT_VERSION_ENV = "R1D_EVALUATION_CONTRACT_VERSION"
#: 支持的评分合同版本白名单（与 scoring 层保持同一集合）。
_SUPPORTED_EVALUATION_CONTRACT_VERSIONS: tuple[str, ...] = (
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    EVALUATION_CONTRACT_VERSION_V3,
)


def _finalize_unreachable_safety_evidence(
    prep: Any,
) -> dict[str, Any] | None:
    """为不可达早退构建初始位形安全证据（S2/S3）。

    真实 R1D 准备阶段提供 ``bundle``/``execution``：解析保护对、构建观察器
    并立即检查初始位形；本路径不执行任何物理步，因此 ``physical_step`` 为
    0、`initial` 违例也会被如实记录。RM65 或测试替身缺必要事实时返回
    ``None``（保留 legacy 口径，不伪造安全通过）。

    Args:
        prep: 准备阶段结果。

    Returns:
        S3 安全证据字典或 ``None``（不适用/缺准备事实）。
    """
    if getattr(prep, "robot_id", "rm65") == "rm65":
        return None
    execution = getattr(prep, "execution", None)
    if execution is None or getattr(prep, "bundle", None) is None:
        return None
    observer = build_episode_contact_observer(prep)
    if observer is None:
        return None
    # 早退路径没有组装阶段：这里补做与装配相同的“挂接 + 绑定 live data”，
    # 让证据的 sampling_complete 如实反映“已检查初始位形、零执行物理步”，
    # 而不是因为从未挂接被误判为不可观测（该 env 在本路径不会再被步进）。
    binder = getattr(execution, "set_contact_observer", None)
    if callable(binder):
        binder(observer)
    else:
        bind_live_data = getattr(observer, "bind_live_data", None)
        live_data = getattr(execution, "data", None)
        if callable(bind_live_data) and live_data is not None:
            bind_live_data(live_data)
    observer.check_initial(np.array(execution.data.qpos, copy=True))
    reason = getattr(observer, "stop_reason", None)
    return observer.finalize(
        safety_stop_count=1 if reason is not None else 0,
        emergency_stop_count=0,
    )


def _finalize_safety_evidence(
    observer: Any,
    run_metrics: Mapping[str, Any],
    recovery: Any = None,
    *,
    emergency_stop_count: int | None = None,
) -> dict[str, Any] | None:
    """把观察器状态固化为单源安全证据快照（S2/S3）。

    ``safety_stop_count`` 由本回合实际发生的安全终止派生：安全滤波拒绝
    （``unsafe``）、观测到的禁止接触/观察器故障（``execution_stop_reason``）、
    或 recovery 安全类失败。每个回合最多锁存 1 次，不按报错字符串累加。
    ``emergency_stop_count`` 沿用预测安全滤波器已有的制动触发计数（同一对象
    别名，不双算）。fake assembly/旧 executor 无观察器时返回 ``None``。

    Args:
        observer: 禁止接触观察器或 ``None``。
        run_metrics: 运行指标。
        recovery: recovery 结果或 ``None``（非评价分支）。
        emergency_stop_count: 预测器紧急制动累计计数或 ``None``。

    Returns:
        S3 安全证据字典或 ``None``。
    """
    if observer is None:
        return None
    safety_stop = bool(run_metrics.get("unsafe", False))
    stop_reason = run_metrics.get("execution_stop_reason")
    if stop_reason in {"observed_forbidden_contact", "observation_error"}:
        safety_stop = True
    # R1-06：post_hit（以及其他执行阶段）里观察器已锁存的停止原因是真实发生
    # 的安全终止事实，必须让 safety_stop_count 与 observed_forbidden_contact_steps
    # 同源；不能只看 run_metrics 上的 execution_stop_reason（该键可能尚未回填）。
    # ContactObservation 的 stop_reason 只会取 observed_forbidden_contact /
    # observation_error，非 None 即代表本回合锁存过一次安全停止。
    if getattr(observer, "stop_reason", None) is not None:
        safety_stop = True
    if (
        recovery is not None
        and bool(getattr(recovery, "failed", False))
        and getattr(recovery, "safety_stop_reason", None) is not None
    ):
        safety_stop = True
    return observer.finalize(
        safety_stop_count=1 if safety_stop else 0,
        emergency_stop_count=emergency_stop_count,
    )


def _finalize_phase_safety(
    assembly: Any,
    run_metrics: Mapping[str, Any],
    recovery: Any = None,
) -> tuple[int | None, dict[str, Any] | None]:
    """阶段结束后从同一 ``assembly.safety`` 读终值并固化安全证据（R1-06）。

    评价分支（恢复保持后）与非评价分支（击打后保持后）都必须调用本 helper：
    紧急制动计数取同一安全对象终值（未知保持 None，不补 0），观察器在
    击打后/恢复阶段锁存的停止原因由 :func:`_finalize_safety_evidence` 计入。

    Args:
        assembly: 回合装配（读取 ``safety`` 与 ``contact_observer``）。
        run_metrics: 主段运行指标（读 unsafe/execution_stop_reason 等事实）。
        recovery: 恢复保持结果（非评价分支为 None）。

    Returns:
        ``(emergency_stop_count, safety_evidence)``；安全证据在无观察器时为
        None（legacy/RM65 旧路径）。
    """
    emergency_stop_count = _emergency_stop_count(assembly)
    if isinstance(run_metrics, dict):
        run_metrics["emergency_stop_count"] = emergency_stop_count
    safety_evidence = _finalize_safety_evidence(
        getattr(assembly, "contact_observer", None),
        run_metrics,
        recovery,
        emergency_stop_count=emergency_stop_count,
    )
    # MC-11：把同源安全停止次数聚合回 run_metrics（运行指标与观察器证据是
    # 同一事实的两个来源别名，取「存在即 1 / max」，不累加、不伪造 0），
    # 由结果层投影到 V12EpisodeResult.metrics 顶层供产物/worker 消费。
    if isinstance(run_metrics, dict):
        safety_stop_count = _aggregate_safety_stop_count(
            run_metrics, safety_evidence
        )
        if safety_stop_count is not None:
            run_metrics["safety_stop_count"] = safety_stop_count
    return emergency_stop_count, safety_evidence


def _emergency_stop_count(assembly: Any) -> int | None:
    """读取装配对象上预测安全滤波器的紧急制动计数（缺失返回 None）。"""
    safety = getattr(assembly, "safety", None)
    return getattr(safety, "emergency_stop_count", None)


def _resolve_deadline_monotonic(
    soft_deadline_s: float | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> float | None:
    """把软 deadline 秒数折算为绝对 monotonic 截止时刻（None 表示不设期限）。

    显式 ``soft_deadline_s`` 优先；facade ``run_v12_episode`` 的冻结签名里
    ``soft_deadline_s`` 仍不是公开参数（只追加了 ``ball_initial_state``/
    ``evaluation_protocol``/``physics_override``/``cancellation`` 四个可选参数），
    因此调参 worker 通过环境变量 ``R1D_SOFT_DEADLINE_S``（秒）注入协作式软
    截止时间（调度器按 ``max(1.0, 0.9 × timeout)`` 写入子进程环境）。环境变量缺失或空串保持 None；非正数、NaN/inf 或非法文本抛
    ``ValueError``（不静默忽略，避免误以为已启用超时）。

    Args:
        soft_deadline_s: 调用方显式给定的软 deadline 秒数。
        environ: 环境变量映射（默认 ``os.environ``，测试可注入）。

    Returns:
        绝对 ``time.monotonic()`` 截止时刻；None 表示不设期限。

    Raises:
        ValueError: 秒数非法或非正数。
    """
    source = os.environ if environ is None else environ
    if soft_deadline_s is not None:
        resolved = float(soft_deadline_s)
    else:
        raw = source.get("R1D_SOFT_DEADLINE_S", "").strip()
        if not raw:
            return None
        try:
            resolved = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"环境变量 R1D_SOFT_DEADLINE_S 必须是浮点秒数，实际为 {raw!r}"
            ) from exc
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(
            f"软 deadline 必须是有限正数（单位：秒），实际为 {resolved!r}"
        )
    return time.monotonic() + resolved


def _resolve_prepare_early_stop(
    deadline_monotonic: float | None,
    cancellation: CancellationToken | None,
) -> str | None:
    """判定 prepare 返回边界是否已出现协作终态（取消优先于超时，R3-05）。

    复用 :mod:`src.ilqt.run_control` 的共享原语：先检查取消令牌，再检查
    prepare 之前折算出的绝对 monotonic deadline。时钟显式传入
    ``execution.time.monotonic``，保证与 deadline 折算使用同一时间源
    （测试可整体替换模块 ``time``，与既有确定性时钟模式一致）。

    Args:
        deadline_monotonic: prepare 之前折算的绝对截止时刻；None 不设期限。
        cancellation: 可选取消令牌；None 表示不启用取消。

    Returns:
        ``"cancelled"``（取消）或 ``"timed_out"``（超时）；均未命中返回 None。
    """
    if cancellation_requested(cancellation):
        return "cancelled"
    if deadline_reached(deadline_monotonic, clock=time.monotonic):
        return "timed_out"
    return None


def _resolve_contract_version(
    config: ResolvedV12Config,
    evaluation_protocol: EvaluationProtocol | None,
) -> str | None:
    """在 prepare 之前解析评分合同版本（无评价协议则不解析）。"""
    if evaluation_protocol is None:
        return None
    return _resolve_run_contract_version(
        evaluation_protocol,
        # 兼容测试/旧入口用 object.__new__ 构造的局部配置 stub；
        # 真实 ResolvedV12Config 始终带 robot_id。
        robot_id=getattr(config, "robot_id", None),
    )


def _resolve_run_contract_version(
    protocol: EvaluationProtocol,
    *,
    robot_id: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """按机器人作用域确定本次评价运行使用的评分合同版本（B5/S12 + R1-07）。

    评分合同版本是**机器人作用域**事实，而不是全局默认：

    * ``rm65``：固定 :data:`EVALUATION_CONTRACT_VERSION_LEGACY`（``legacy_v1``）。
      RM65 本就不产生 R1D safety_evidence，若被 v3 评分会被判
      ``safety_evidence_missing`` 直接否决；环境变量只允许显式重申
      ``legacy_v1``，选择任何 R1D 专用版本（v2/v3）都抛 ``ValueError``。
    * ``unitree_r1d``：默认 :data:`DEFAULT_EVALUATION_CONTRACT_VERSION`
      （``r1d_protocol_scoring_v3``）；环境变量
      ``R1D_EVALUATION_CONTRACT_VERSION`` 可显式覆盖为白名单内版本
      （历史 v2 重评分必须显式设置 ``r1d_execution_safety_v2``）。
    * ``robot_id is None``（旧调用形态/未来机器人）：保持 R1D 默认推断逻辑，
      即环境变量优先、缺失时用默认 v3，避免破坏既有调用方。

    环境变量取值不在白名单内一律 ``ValueError``（不静默回退默认值）。

    Args:
        protocol: 调参评价协议；版本选择只由机器人作用域与环境变量决定，
            保留该参数以便与评价路径的调用形态一致（未来可按协议定制）。
        robot_id: 机器人标识（``"rm65"`` / ``"unitree_r1d"``）；``None`` 表示
            按旧调用形态处理（等同 R1D 默认推断）。
        environ: 环境变量映射（默认 ``os.environ``，测试可注入）。

    Returns:
        白名单内的评分合同版本字符串。

    Raises:
        ValueError: RM65 被要求使用 R1D 专用版本，或环境变量取值非法。
    """
    source = os.environ if environ is None else environ
    raw = source.get(_EVALUATION_CONTRACT_VERSION_ENV, "").strip()
    if robot_id == "rm65":
        if raw and raw != EVALUATION_CONTRACT_VERSION_LEGACY:
            supported = EVALUATION_CONTRACT_VERSION_LEGACY
            raise ValueError(
                f"RM65 只能使用评分合同版本 {supported!r}，"
                f"环境变量 {_EVALUATION_CONTRACT_VERSION_ENV} 不允许选择 "
                f"R1D 专用版本：{raw!r}"
            )
        return EVALUATION_CONTRACT_VERSION_LEGACY
    if not raw:
        return DEFAULT_EVALUATION_CONTRACT_VERSION
    if raw not in _SUPPORTED_EVALUATION_CONTRACT_VERSIONS:
        supported = ", ".join(_SUPPORTED_EVALUATION_CONTRACT_VERSIONS)
        raise ValueError(
            f"环境变量 {_EVALUATION_CONTRACT_VERSION_ENV} 的评分合同版本非法："
            f"{raw!r}（支持：{supported}）"
        )
    return raw


def _apply_recovery_terminal_facts(
    run_metrics: Any,
    recovery: Any,
) -> None:
    """把恢复段最终事实映射回原运行指标终态通道（F-01，新旧流程共用）。

    旧流程（``_run_after_main_phase``）早已把恢复段的安全停止桥接到
    ``run_metrics["execution_stop_reason"]``，使 ``finalize_execution_status``
    归一为 failed；timed 流程此前漏接，导致恢复段安全失败后回合仍报
    ok/completed。本 helper 是唯一实现，两条路径都必须调用，不得在编排层
    各自复制。

    映射规则（窄、只写既有字段）：
    - 恢复段超时/取消：写 ``run_metrics["timed_out"]/["cancelled"]``，保留
      独立终态事实（不覆盖安全停止原因）；
    - 恢复段失败且观测到安全停止原因：仅在
      ``run_metrics["execution_stop_reason"]`` 仍空缺时补写（首个停止原因
      优先，硬安全事实不被后续普通失败覆盖）；
    - 恢复段成功或不安全失败：不写任何终态键（不伪造）。

    Args:
        run_metrics: 主段运行指标（可变 dict）。
        recovery: ``RecoveryOutcome`` 或同字段替身；``None`` 不动作。
    """
    if recovery is None or not isinstance(run_metrics, dict):
        return
    failed = bool(getattr(recovery, "failed", False))
    failure_reason = getattr(recovery, "failure_reason", None)
    if failed and failure_reason == RECOVERY_TIMED_OUT_REASON:
        run_metrics["timed_out"] = True
    elif failed and failure_reason == _RECOVERY_CANCELLED_REASON:
        run_metrics["cancelled"] = True
    safety_reason = getattr(recovery, "safety_stop_reason", None)
    if (
        failed
        and safety_reason is not None
        and run_metrics.get("execution_stop_reason") is None
    ):
        run_metrics["execution_stop_reason"] = str(safety_reason)


def _run_after_main_phase(
    *,
    prep: EpisodePreparation,
    assembly: EpisodeAssembly,
    evaluation_protocol: EvaluationProtocol | None,
    run_metrics: dict[str, Any],
    deadline_monotonic: float | None,
    cancellation: Any,
    run_contract_version: str | None,
    t_total_start: float,
) -> tuple[int, str | None, dict[str, Any] | None, Any, dict[str, Any] | None]:
    """执行主段之后的击打后/恢复/证据阶段（只编排，不复制阶段实现）。

    R2-04/R2-05：恢复与击打后阶段共用同一绝对 monotonic deadline 与协作取消
    令牌；取消优先于超时，评价口径不成立时跳过证据采集/评分但仍固化已发生
    安全证据。把原内联逻辑保持逐字语义抽到编排器之外，使
    ``run_v12_episode_impl`` 继续满足“只编排、不复制阶段”的结构约束。

    Args:
        prep: 准备阶段结果。
        assembly: 组装阶段结果。
        evaluation_protocol: 评价协议或 ``None``（非评价路径）。
        run_metrics: 主段运行指标（原地补充超时/取消/安全事实）。
        deadline_monotonic: 主段折算出的绝对 deadline（无则 ``None``）。
        cancellation: 协作取消令牌（``None`` 表示不启用）。
        run_contract_version: 本次评价评分合同版本（非评价为 ``None``）。
        t_total_start: 主运行段起点 ``perf_counter``。

    Returns:
        ``(post_hit_steps, post_hit_skipped_reason, evaluation,
        evaluation_evidence, safety_evidence)``。
    """
    timed_out = bool(run_metrics.get("timed_out", False))
    cancelled = bool(run_metrics.get("cancelled", False))
    evaluation: dict[str, Any] | None = None
    evaluation_evidence: EvaluationEvidence | None = None
    safety_evidence: dict[str, Any] | None = None
    # 击打后阶段结果；评价分支（超时/正常）与普通分支分别赋值，显式声明为
    # 可空类型以容纳 ``run_post_hit`` 的 ``str | None`` 跳过原因。
    post_hit_skipped_reason: str | None = None
    if evaluation_protocol is not None:
        recovery: Any = None
        if not timed_out and not cancelled:
            # R2-05：取消后不再进入恢复保持段；取消令牌仅在显式提供时透传。
            recovery_kwargs: dict[str, Any] = {
                "prep": prep,
                "assembly": assembly,
                "protocol": evaluation_protocol,
                "run_metrics": run_metrics,
                # R1-08：恢复保持段与主段共用同一个绝对 monotonic deadline；
                # 到期时恢复段返回 failed/``timed_out``，预算不重置。
                "deadline_monotonic": deadline_monotonic,
            }
            if cancellation is not None:
                recovery_kwargs["cancellation"] = cancellation
            recovery = run_recovery_hold(**recovery_kwargs)
            # S11/C-002 + R1-08 + F-01/S8：恢复段终态（超时/取消/安全停止）
            # 由共享 helper 映射回原运行指标终态通道——旧流程与 timed 流程
            # 必须走同一实现，timed 流程漏接会让恢复安全失败退化为 ok。
            _apply_recovery_terminal_facts(run_metrics, recovery)
            timed_out = bool(run_metrics.get("timed_out", timed_out))
            cancelled = bool(run_metrics.get("cancelled", cancelled))
            # C2-01：恢复段的安全失败（滤波拒绝/执行侧安全停止）可以与同一
            # 边界发生的取消/超时并存。recovery 已把独立终态事实锁存到既有
            # run_metrics 通道（安全原因仍由 failure_reason/execution_stop_reason
            # 保留）；编排层必须读取这些事实并以 cancelled/timed_out 跳过恢复后
            # 评价，而不是只看 recovery.failure_reason 的固定终态字符串。
            if bool(getattr(recovery, "failed", False)) and isinstance(
                run_metrics, Mapping
            ):
                if bool(run_metrics.get("cancelled", False)):
                    cancelled = True
                if bool(run_metrics.get("timed_out", False)):
                    timed_out = True
        # R1-06：恢复保持段完成后，从同一 assembly.safety 读取终值并固化
        # 安全证据（恢复期间 safety.filter 可能新增紧急制动；未知保持 None）。
        _, safety_evidence = _finalize_phase_safety(
            assembly, run_metrics, recovery
        )
        if timed_out or cancelled:
            # S11/C-002 + R2-05：软 deadline 到期（主段或恢复段）或协作取消时
            # 评价口径不成立：跳过恢复后证据采集/评分与后续阶段；仍固化已发生
            # 安全证据并让结果层记录 timed_out/cancelled，由上层监督判定处置。
            run_metrics["evaluation_skipped_reason"] = (
                "cancelled" if cancelled else "wall_timeout"
            )
            post_hit_steps = 0
            post_hit_skipped_reason = "cancelled" if cancelled else "timeout"
        else:
            # 证据完整性（E2d）：只在此处捕获一次证据，并对**同一对象**同步
            # 评分。恢复保持/评价完成后继续持有 ``assembly`` 的 history 数组，
            # 因此这里不复制、不延迟；worker 必须在返回前同步序列化后释放。
            # 通过模块属性调用，测试可替换 assessment.evidence/scoring 的采集
            # 与评分入口（兼容契约要求模块属性延迟解析，不在 import 期绑定）。
            evaluation_evidence = evidence_module.capture_evaluation_evidence(
                prep=prep,
                assembly=assembly,
                run_metrics=run_metrics,
                recovery=recovery,
                wall_time_s=time.perf_counter() - t_total_start,
                safety_evidence=safety_evidence,
                # B5/S12：权威拍面 geom 名随证据透传（fake 装配缺属性时为
                # None，评分层 fail-closed）。
                face_geom_name=getattr(
                    assembly, "contact_face_geom_name", None
                ),
            )
            evaluation = scoring_module.evaluate_evidence(
                evaluation_evidence,
                evaluation_protocol,
                evaluation_contract_version=run_contract_version,
            )
            post_hit_steps = 0
            post_hit_skipped_reason = "evaluation_protocol"
    else:
        # R2-05：取消令牌只在显式提供时透传给击打后阶段。
        post_hit_kwargs: dict[str, Any] = {
            "prep": prep,
            "assembly": assembly,
            "run_metrics": run_metrics,
            # R1-08：post_hit 阶段沿用同一绝对 monotonic deadline；到期时提前
            # 返回实际完成步数并把 timed_out 事实写入 run_metrics（预算不重置）。
            "deadline_monotonic": deadline_monotonic,
        }
        if cancellation is not None:
            post_hit_kwargs["cancellation"] = cancellation
        post_hit_steps, post_hit_skipped_reason = run_post_hit(**post_hit_kwargs)
        # R1-06：非评价分支在击打后阶段结束后读取同一 assembly.safety 对象
        # 终值（与评价分支同源同口径），未知 None 不补 0。
        _, safety_evidence = _finalize_phase_safety(assembly, run_metrics)
        # 把安全证据注入 run_metrics（结果层由 build_result 提升到 metrics 顶层）。
        if isinstance(run_metrics, dict):
            run_metrics["safety_evidence"] = safety_evidence
    return (
        post_hit_steps,
        post_hit_skipped_reason,
        evaluation,
        evaluation_evidence,
        safety_evidence,
    )


def _create_objective_evidence() -> Any | None:
    """为未显式传入记录器的调用创建本回合目标证据记录器。

    目标证据模块（``src.ilqt.objectives.reporting``）由目标证据切片并行
    落地；模块尚未就绪或构造失败时返回 ``None``，回合照常运行，不阻塞也
    不改变既有结果（B3/T8）。

    Returns:
        新建的 ``ObjectiveEvidenceRecorder``；不可用时为 None。
    """
    try:
        from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder
    except ImportError:
        logger.debug(
            "目标证据记录器尚未实现，跳过 objective_evidence：import 失败"
        )
        return None
    try:
        return ObjectiveEvidenceRecorder()
    except Exception:
        logger.exception("创建目标证据记录器失败，跳过 objective_evidence")
        return None


def _objective_evidence_snapshot(
    recorder: Any | None,
) -> dict[str, Any] | None:
    """读取记录器的中性快照（JSON-safe mapping）；不可用时返回 None。

    结果层（``build_*_result``）负责把该快照冻结为 ``metrics["objective"]``
    的 ``{"schema_version": 1, "evidence": ...}`` 段。证据是次级职责：记录器
    缺失、无 ``snapshot`` 或读取失败都只记日志并返回 None，不得改变执行/
    结果语义。

    Args:
        recorder: 目标证据记录器；可为 None。

    Returns:
        中性快照 dict；不可用时为 None（结果不写 objective 段）。
    """
    if recorder is None:
        return None
    snapshot = getattr(recorder, "snapshot", None)
    if snapshot is None:
        return None
    try:
        payload = snapshot()
    except Exception:
        logger.exception(
            "读取目标证据快照失败，结果不携带 objective 段"
        )
        return None
    if not isinstance(payload, dict):
        logger.warning(
            "目标证据快照不是 dict（%r），结果不携带 objective 段",
            type(payload),
        )
        return None
    return payload


def _record_prepare_failure_attempt(
    recorder: Any | None,
    config: Any,
    exc: BaseException,
) -> None:
    """准备阶段失败时写入一条独立 failed plan attempt（R1-E7）。

    准备阶段（如缺 reference 输入、目标配置校验失败）在形成任何 plan 之前
    抛错；由持有记录器的回合入口补写一条独立的失败 attempt，使失败可审计。
    记录是次级职责：记录器缺失/不满足接口/自身抛错都只记日志，绝不覆盖
    正在传播的原异常对象与 traceback。

    未形成的字段一律写 ``"unknown"``（或 None），不伪造输入、公式、规划策略
    或目标报告；未接受的计划保持空，留给失败入口自行判定。

    Args:
        recorder: 目标证据记录器；可为 None 或缺 ``record_plan_attempt``。
        config: 回合配置，用于读取请求的目标 spec（可为 Any stub）。
        exc: 触发准备失败的原始异常。
    """
    if recorder is None:
        return
    record_plan_attempt = getattr(recorder, "record_plan_attempt", None)
    if record_plan_attempt is None:
        return
    spec = getattr(config, "objective_spec", None)
    objective_id = getattr(spec, "id", None) or "unknown"
    spec_version = getattr(spec, "spec_version", None)
    error_message = str(exc)
    record: dict[str, object] = {
        "plan_id": None,
        "request_step": None,
        "accepted_step": None,
        "generation": None,
        "outcome": "error",
        "status": "failed",
        "stage": "prepare",
        "failure_reason": f"{type(exc).__name__}: {error_message}",
        "error_type": type(exc).__name__,
        "error_message": error_message,
        "control_origin": "unknown",
        "objective_id": objective_id,
        "spec_version": spec_version,
        "formula_version": "unknown",
        "far_plan_policy": "unknown",
        "solver_step_policy": "unknown",
        # 失败入口（CLI 旁路记录）会读取首个 attempt 的 objective_report 以
        # 取 parameter_identity_hash；准备阶段未形成报告，显式写 None。
        "objective_report": None,
        "inputs": "unknown",
    }
    try:
        record_plan_attempt(record)
    except BaseException:
        logger.exception("准备阶段失败 attempt 记录失败（保留原异常与退出语义）")


def _perception_mode_enabled(config: ResolvedV12Config) -> bool:
    """判断本回合是否启用带门控的感知输入。

    与 ``assembly._build_obs_gate`` 使用同一配置事实：``obs_freq_effective``
    大于 0 时才构造观测门控；其余（缺键/0/非法值）保持真值直通旧路径。

    Args:
        config: 解析后的唯一配置来源。

    Returns:
        是否启用感知模式。
    """
    perception_config = getattr(config, "perception_config", None) or {}
    try:
        return float(perception_config.get("obs_freq_effective", 0.0)) > 0.0
    except (TypeError, ValueError):
        return False


def _prepare_perception_episode(
    config: ResolvedV12Config,
    *,
    always_collision: bool | UnsetType,
    ball_speed_perturb_pct: float | UnsetType,
    fixed_direction: bool | UnsetType,
    hit_direction: tuple[float, float, float] | None | UnsetType,
    limits_config: Path | None | UnsetType,
    max_tcp: float | None | UnsetType,
    terminal_exempt_steps: int | None | UnsetType,
    dq_max_fraction: float | None | UnsetType,
    ball_initial_state: tuple[np.ndarray, np.ndarray] | None,
    physics_override: PhysicsOverride | None,
    deadline_monotonic: float | None,
    cancellation: CancellationToken | None,
    evaluation_protocol: EvaluationProtocol | None,
    robot_builder: Callable[[ResolvedV12Config], V12RobotBundle],
) -> tuple[EpisodePreparation, Any | None, Any | None, V12EpisodeResult | None]:
    """感知模式准备回合：一次接纳首帧，再用同一快照准备目标/首请求。

    只对 live 世界做一次 ``reset`` 并接纳首帧（``observe(0, now=0.0)``）；
    ``compose_episode_preparation(reset_env=False)`` 跳过旧路径的第二次
    ``reset``，避免把已接纳样本的物理时刻与 ``live data.time`` 清零。
    首帧只有位置、尚不足形成完整估计时，不建目标、不启动求解，沿既有
    ``no_ball``/``ball_state_unavailable`` 零执行口径返回；不伪造
    ``ball_unreachable`` 或安全证据。

    ``evaluation_protocol`` 只作为预算事实流入：未就绪的零执行/早退结果与
    正常评价回合使用同一个 :func:`_resolve_unassembled_main_budget`，因此
    评价回合记录 ``min(B, T)`` 实际主段预算，而不是未生效的请求 B。无评价
    协议、无显式 cap 时仍返回 ``None``，结果层保持旧 ``H+F`` 公式。

    Returns:
        ``(prep, perception, initial_ball_estimate, unready_result)``：
        ``unready_result`` 非 None 表示应直接返回的早退结果；此时 ``prep``
        为 legacy 物理快照准备，其余字段保留可读取事实。
    """
    world = prepare_episode_world(
        config,
        always_collision=always_collision,
        ball_speed_perturb_pct=ball_speed_perturb_pct,
        fixed_direction=fixed_direction,
        hit_direction=hit_direction,
        limits_config=limits_config,
        max_tcp=max_tcp,
        terminal_exempt_steps=terminal_exempt_steps,
        dq_max_fraction=dq_max_fraction,
        ball_initial_state=ball_initial_state,
        physics_override=physics_override,
        robot_builder=robot_builder,
    )
    perception = build_episode_perception(world)
    perception.reset()
    perception.observe(0, now=0.0)
    initial_ball_estimate = perception.get_ball_estimate(0, state_at=0.0)
    if initial_ball_estimate is None:
        # R1-02：球状态未就绪保留真实初态/安全事实，输出 no_ball 零执行与
        # ball_state_unavailable 原因；不伪造“球不可达”，也不建目标/求解。
        unavailable_prep = prepare_ball_state_unavailable(world)
        early_stop_unready = _resolve_prepare_early_stop(
            deadline_monotonic, cancellation
        )
        if early_stop_unready is not None:
            return (
                unavailable_prep,
                perception,
                None,
                build_early_stop_result(
                    unavailable_prep,
                    cause=early_stop_unready,
                    physics_snapshot=unavailable_prep.physics_snapshot,
                    safety_evidence=None,
                    evaluation_skipped_reason=(
                        "wall_timeout"
                        if early_stop_unready == "timed_out"
                        else "cancelled"
                    ),
                    main_budget=_resolve_unassembled_main_budget(
                        unavailable_prep, evaluation_protocol
                    ),
                ),
            )
        # R2-02/R3-04：零执行未就绪回合同样保留真实初态安全事实。安全流程
        # 属于编排——观察器挂接、live 数据绑定与初始位形检查都在这里发生；
        # 结果层只消费显式传入的证据快照，不再反向 import 执行模块。
        unavailable_safety = _finalize_unreachable_safety_evidence(unavailable_prep)
        return (
            unavailable_prep,
            perception,
            None,
            build_ball_state_unavailable_result(
                unavailable_prep,
                safety_evidence=unavailable_safety,
                run_metrics={
                    "total_steps": 0,
                    "safe_steps": 0,
                    "error": "no_ball",
                    "stop_reason": "no_ball",
                    "unsafe": False,
                },
                main_budget=_resolve_unassembled_main_budget(
                    unavailable_prep, evaluation_protocol
                ),
            ),
        )
    target = prepare_episode_target(
        world,
        ball_estimate=initial_ball_estimate,
        origin_step=0,
    )
    prep = compose_episode_preparation(world, target, reset_env=False)
    return prep, perception, initial_ball_estimate, None


def _prepare_episode_inputs(
    config: ResolvedV12Config,
    *,
    always_collision: bool | UnsetType,
    ball_speed_perturb_pct: float | UnsetType,
    fixed_direction: bool | UnsetType,
    hit_direction: tuple[float, float, float] | None | UnsetType,
    limits_config: Path | None | UnsetType,
    max_tcp: float | None | UnsetType,
    terminal_exempt_steps: int | None | UnsetType,
    dq_max_fraction: float | None | UnsetType,
    ball_initial_state: tuple[np.ndarray, np.ndarray] | None,
    physics_override: PhysicsOverride | None,
    deadline_monotonic: float | None,
    cancellation: CancellationToken | None,
    evaluation_protocol: EvaluationProtocol | None,
    robot_builder: Callable[[ResolvedV12Config], V12RobotBundle],
) -> tuple[EpisodePreparation, Any | None, Any | None, V12EpisodeResult | None]:
    """按配置选择感知/真值准备路径并返回统一回合输入。

    感知模式由 :func:`_prepare_perception_episode` 完成一次接纳与同快照
    准备；真值模式保持旧 :func:`prepare_episode` 顺序逐位不变。

    ``evaluation_protocol`` 作为纯预算事实显式透传给感知准备：感知首帧
    未就绪的两条早退/零执行路径必须与正常评价回合使用同一 ``min(B, T)``
    解析，不能在外层拿到结果后再改写字段。

    Returns:
        ``(prep, perception, initial_ball_estimate, unready_result)``；真值
        路径后三项为 ``None``。
    """
    if _perception_mode_enabled(config):
        return _prepare_perception_episode(
            config,
            always_collision=always_collision,
            ball_speed_perturb_pct=ball_speed_perturb_pct,
            fixed_direction=fixed_direction,
            hit_direction=hit_direction,
            limits_config=limits_config,
            max_tcp=max_tcp,
            terminal_exempt_steps=terminal_exempt_steps,
            dq_max_fraction=dq_max_fraction,
            ball_initial_state=ball_initial_state,
            physics_override=physics_override,
            deadline_monotonic=deadline_monotonic,
            cancellation=cancellation,
            evaluation_protocol=evaluation_protocol,
            robot_builder=robot_builder,
        )
    prep = prepare_episode(
        config,
        always_collision=always_collision,
        ball_speed_perturb_pct=ball_speed_perturb_pct,
        fixed_direction=fixed_direction,
        hit_direction=hit_direction,
        limits_config=limits_config,
        max_tcp=max_tcp,
        terminal_exempt_steps=terminal_exempt_steps,
        dq_max_fraction=dq_max_fraction,
        ball_initial_state=ball_initial_state,
        physics_override=physics_override,
        robot_builder=robot_builder,
    )
    return prep, None, None, None


def _resolve_main_budget(
    prep: EpisodePreparation,
    evaluation_protocol: EvaluationProtocol | None,
    assembly: EpisodeAssembly,
) -> int:
    """解析本回合主段步数预算（评价模式禁用终段豁免）。

    评价模式：主段预算沿用准备阶段已算好的
    ``total_steps = total_horizon + follow_through_steps``，只与协议总步数
    取较小者。不能把主段扩成协议总步数：禁用随挥时真实 MPC 在规划时域结束
    后只会走 fallback，扩预算会让它一直 fallback 到总预算耗尽（E0/F01）；
    剩余预算由 ``run_recovery_hold`` 填到协议总步数。D-002：评价协议必须
    真实生效——``k_hit_remaining`` 不再被 ``99`` 硬编码下限静默掩盖；评价
    全程禁止终段豁免，因此它必须严格大于准备阶段的终段豁免步数，否则协议
    约束与执行语义互相矛盾，直接拒绝。

    Args:
        prep: 准备快照（提供主段预算、终段豁免与限位事实）。
        evaluation_protocol: 评价协议；None 时走普通路径。
        assembly: 已装配对象（评价模式写入 ``safety.k_hit_remaining``）。

    Returns:
        主段最大物理步数。
    """
    if evaluation_protocol is None:
        return int(prep.total_steps)
    k_hit = int(evaluation_protocol.k_hit_remaining)
    terminal_exempt = int(prep.limits.terminal_exempt_steps)
    if k_hit <= terminal_exempt:
        raise ValueError(
            "评价协议 k_hit_remaining"
            f"({k_hit}) 必须大于 terminal_exempt_steps"
            f"({terminal_exempt})，评价全程禁止终段豁免"
        )
    assembly.safety.k_hit_remaining = k_hit
    return min(int(prep.total_steps), int(evaluation_protocol.total_steps))


def _resolve_unassembled_main_budget(
    prep: EpisodePreparation,
    evaluation_protocol: EvaluationProtocol | None,
) -> int | None:
    """在装配/运行之前解析本回合实际主段预算（早退与零执行结果共用）。

    规则与 :func:`_resolve_main_budget` 相同：显式 ``execution.max_steps``
    优先，否则沿用旧 ``H + 有效随挥步数``；评价回合再取 ``min(B, T)``。
    未显式给 cap 且无评价协议时返回 ``None``，让结果层沿用旧 ``H+F``
    字面量，保证旧产物字节不变。

    Args:
        prep: 准备快照（优先读取其已解析 runtime；测试替身可缺字段）。
        evaluation_protocol: 评价协议；None 表示普通路径。

    Returns:
        实际主段预算；``None`` 表示保留旧结果层公式。
    """
    runtime = getattr(prep, "runtime", None)
    cap = resolve_requested_execution_cap(
        runtime if isinstance(runtime, Mapping) else None
    )
    if cap is None and evaluation_protocol is None:
        return None
    if cap is not None:
        budget = int(cap)
    else:
        # 配置存在时按 H+有效F 计算；测试替身只提供 total_steps 时直接沿用。
        config = getattr(prep, "config", None)
        mpc_cfg = (
            dict(getattr(config, "mpc_config", None) or {})
            if config is not None
            else {}
        )
        if mpc_cfg:
            follow = (
                0
                if bool(mpc_cfg.get("no_follow_through", False))
                else int(mpc_cfg.get("follow_through_steps", 0) or 0)
            )
            budget = int(mpc_cfg.get("total_horizon", 200)) + follow
        else:
            budget = int(getattr(prep, "total_steps", 0) or 0)
    # 早退测试可能用非协议占位对象（不读取任何协议字段）；只有协议确实
    # 提供 total_steps 时才取 min(B,T)。
    protocol_total = getattr(evaluation_protocol, "total_steps", None)
    if protocol_total is not None:
        budget = min(budget, int(protocol_total))
    return int(budget)


def run_v12_episode_impl(
    config: ResolvedV12Config,
    *,
    dump_trajectory: Path | None = None,
    always_collision: bool | UnsetType = UNSET,
    ball_speed_perturb_pct: float | UnsetType = UNSET,
    fixed_direction: bool | UnsetType = UNSET,
    hit_direction: tuple[float, float, float] | None | UnsetType = UNSET,
    post_exec_hooks: tuple[Callable[[object], None], ...] = (),
    limits_config: Path | None | UnsetType = UNSET,
    max_tcp: float | None | UnsetType = UNSET,
    terminal_exempt_steps: int | None | UnsetType = UNSET,
    dq_max_fraction: float | None | UnsetType = UNSET,
    ball_initial_state: tuple[np.ndarray, np.ndarray] | None = None,
    evaluation_protocol: EvaluationProtocol | None = None,
    physics_override: PhysicsOverride | None = None,
    soft_deadline_s: float | None = None,
    robot_builder: Callable[[ResolvedV12Config], V12RobotBundle] = build_v12_robot,
    mpc_controller_cls: Callable[..., Any] = MPCController,
    sim_component_cls: Callable[..., Any] = SimComponent,
    cancellation: CancellationToken | None = None,
    objective_evidence: Any | None = None,
    timing: TimingExperimentSpec | None = None,
) -> V12EpisodeResult:
    """执行一次 V12 共享闭环回合（阶段编排版）。

    参数与 :func:`src.sim.v12_episode.run_v12_episode` 完全一致；额外的
    ``robot_builder`` / ``mpc_controller_cls`` / ``sim_component_cls`` 是
    facade 注入点，用于让旧路径上的 monkeypatch 仍然生效（调用时读取模块
    属性，而不是绑定本模块的 import）。

    Args:
        config: 解析后的唯一配置来源。
        dump_trajectory: 轨迹 npz 落盘路径（None 不记录/不落盘）。
        always_collision: 击球前球-拍碰撞常开。
        ball_speed_perturb_pct: 球速耦合扰动百分比。
        fixed_direction: 随挥方向是否用配置固定方向。
        hit_direction: 固定击打方向覆盖。
        post_exec_hooks: 额外 post_exec hook。
        limits_config: 显式限位文件覆盖。
        max_tcp: TCP 速度上限覆盖。
        terminal_exempt_steps: 终段豁免步数覆盖。
        dq_max_fraction: 关节位置增量上限分数覆盖。
        ball_initial_state: 显式来球初态 ``(p0, v0)``；提供时跳过发球抽样。
        evaluation_protocol: 调参评价协议；提供时启用评价流程。主段预算取
            ``min(prep.total_steps, protocol.total_steps)``（准备阶段预算优先，
            不能把主段扩成协议总步数），正常结束（``mpc_done`` / ``max_steps``）
            后由恢复保持填到协议总步数。
        physics_override: P3 执行侧物理覆盖；规划模型保持标称。
        soft_deadline_s: 主段软 deadline（秒）；``None`` 时读 worker 专用环境
            变量 ``R1D_SOFT_DEADLINE_S``。折算为绝对 ``time.monotonic()``
            截止时刻传给 runner；到期后 runner 协作退出
            （``stop_reason="timeout"``），评价分支跳过恢复/证据采集/评分。
            prepare 返回后也会立即用同一绝对截止时刻判定（R3-05）：已到期则
            在不可达早退/组装/首次规划之前返回 ``timed_out`` 终态结果。
            非法值/非正数抛 ``ValueError``；卡在原生求解器内部的调用由上层
            进程监督硬超时兜底。
        robot_builder: 机器人构建函数（facade 注入，默认真实实现）。
        mpc_controller_cls: MPC 控制器类（facade 注入）。
        sim_component_cls: SimComponent 类（facade 注入）。
        cancellation: 可选协作取消令牌（R2-05）；非 None 时透传给 runner 与
            击打后/恢复阶段，取消优先于软 deadline。prepare 返回边界也会先检查
            该令牌（R3-05）：已取消则在组装/首次规划之前返回 ``cancelled``
            终态结果。为 None 时不向既有调用追加关键字参数（保持冻结的调用
            快照不变）。
        objective_evidence: 可选目标/执行证据记录器（B3/T8）。非 None 时同一
            实例交给 assembly 的 MPC 与 runner；None 时本函数尝试创建本回合
            实例（``src.ilqt.objectives.reporting`` 未就绪时静默跳过）。正常
            结果在与结果层边界读取一次中性快照，经 ``build_*_result`` 冻结为
            ``metrics["objective"]``（``schema_version=1``）段。
        timing: 显式 timing 实验规格（S5）。``None`` 时完全走旧路径、旧产物
            字节不变；非 None 时走专用编排（右臂 R1D + 原完整评价协议），
            在准备/组装/模型推进之前拒绝不支持的组合。

    Returns:
        :class:`V12EpisodeResult`。

    Raises:
        TypeError: 传入的配置不是 :class:`ResolvedV12Config`。
        ValueError: 机器人/配置组合不受支持，固定击打方向非法；评价协议
            ``k_hit_remaining`` 不大于终段豁免步数（D-002，评价全程禁止
            终段豁免）；或环境变量 ``R1D_EVALUATION_CONTRACT_VERSION``
            取值不在支持白名单内。
    """
    if not isinstance(config, ResolvedV12Config):
        raise TypeError(
            "run_v12_episode 只接受 ResolvedV12Config（请用 "
            "resolve_v12_config 解析），收到 "
            f"{type(config).__name__}"
        )

    # B5/S12 + S5：评分合同版本必须在 prepare/模型推进之前确定为机器人作用域
    # 事实（RM65 → legacy_v1；R1D → 默认 v3，环境变量仅 R1D 可覆盖）。
    run_contract_version = _resolve_contract_version(config, evaluation_protocol)

    # S11/C-002：软 deadline（显式参数或 worker 环境变量注入）一次性折算为
    # 绝对 monotonic 时刻，覆盖 prepare/assemble/runner 的墙钟。
    deadline_monotonic = _resolve_deadline_monotonic(soft_deadline_s)
    # B3/T8：未显式传入记录器时创建本回合实例；目标证据模块未就绪时为
    # None（不阻塞、不改变旧调用语义）。
    if objective_evidence is None:
        objective_evidence = _create_objective_evidence()

    if timing is not None:
        return _run_timed_v12_episode(
            config,
            timing=timing,
            dump_trajectory=dump_trajectory,
            always_collision=always_collision,
            ball_speed_perturb_pct=ball_speed_perturb_pct,
            fixed_direction=fixed_direction,
            hit_direction=hit_direction,
            post_exec_hooks=post_exec_hooks,
            limits_config=limits_config,
            max_tcp=max_tcp,
            terminal_exempt_steps=terminal_exempt_steps,
            dq_max_fraction=dq_max_fraction,
            ball_initial_state=ball_initial_state,
            evaluation_protocol=evaluation_protocol,
            physics_override=physics_override,
            deadline_monotonic=deadline_monotonic,
            robot_builder=robot_builder,
            mpc_controller_cls=mpc_controller_cls,
            sim_component_cls=sim_component_cls,
            cancellation=cancellation,
            objective_evidence=objective_evidence,
            run_contract_version=run_contract_version,
        )
    try:
        prep, perception, initial_ball_estimate, unready_result = (
            _prepare_episode_inputs(
                config,
                always_collision=always_collision,
                ball_speed_perturb_pct=ball_speed_perturb_pct,
                fixed_direction=fixed_direction,
                hit_direction=hit_direction,
                limits_config=limits_config,
                max_tcp=max_tcp,
                terminal_exempt_steps=terminal_exempt_steps,
                dq_max_fraction=dq_max_fraction,
                ball_initial_state=ball_initial_state,
                physics_override=physics_override,
                deadline_monotonic=deadline_monotonic,
                cancellation=cancellation,
                # S2/A2 返修：评价协议作为准备事实流入感知未就绪早退，
                # 使零执行结果与正常评价回合记录同一 min(B,T) 实际预算。
                evaluation_protocol=evaluation_protocol,
                robot_builder=robot_builder,
            )
        )
    except BaseException as exc:
        # R1-E7：准备阶段失败（如缺 reference 输入导致 FileNotFoundError）在
        # 形成任何 plan 前抛出，同样要留下独立 failed attempt 供审计；该记录
        # 只作为次级职责，原异常对象/traceback 与既有退出语义保持不变。
        _record_prepare_failure_attempt(objective_evidence, config, exc)
        raise
    if unready_result is not None:
        return unready_result
    # R3-05：prepare 返回后立即用同一个绝对 deadline 与取消令牌判定终态
    # （取消优先于超时）。命中则在不可达早退、组装与首次规划之前返回锁存
    # 结果：不构造 assembly/MPC/runner/post_hit，不伪造轨迹与停止次数；保留
    # prepare 已形成的初始事实（位姿/来球/物理快照/初始安全证据）。
    early_stop_cause = _resolve_prepare_early_stop(
        deadline_monotonic, cancellation
    )
    if early_stop_cause is not None:
        evaluation_skipped_reason = None
        if evaluation_protocol is not None:
            # 评价协议存在时早退同样跳过评分/证据采集（与正常超时/取消同口径）。
            if early_stop_cause == "timed_out":
                evaluation_skipped_reason = "wall_timeout"
            else:
                evaluation_skipped_reason = "cancelled"
        return build_early_stop_result(
            prep,
            cause=early_stop_cause,
            physics_snapshot=prep.physics_snapshot,
            safety_evidence=_finalize_unreachable_safety_evidence(prep),
            evaluation_skipped_reason=evaluation_skipped_reason,
            objective_evidence=_objective_evidence_snapshot(objective_evidence),
            main_budget=_resolve_unassembled_main_budget(
                prep, evaluation_protocol
            ),
        )
    if prep.hit_info is None:
        unreachable_eval = (
            evaluate_unreachable(
                evaluation_protocol,
                evaluation_contract_version=run_contract_version,
            )
            if evaluation_protocol is not None else None
        )
        # S2/S3：不可达早退也要带上初始位形安全证据（R1D 真实准备阶段），
        # 在 build_unreachable_result 里注入 metrics 顶层；fake 准备替身
        # 缺 bundle/execution 时 helper 返回 None，legacy 调用不变。
        unreachable_safety = _finalize_unreachable_safety_evidence(prep)
        return build_unreachable_result(
            prep,
            evaluation=unreachable_eval,
            physics_snapshot=prep.physics_snapshot,
            safety_evidence=unreachable_safety,
            objective_evidence=_objective_evidence_snapshot(objective_evidence),
            main_budget=_resolve_unassembled_main_budget(
                prep, evaluation_protocol
            ),
        )

    # 感知模式复用准备阶段已构造的同一感知组件（同一门控/RNG 相位），
    # 组装阶段不再重复创建，避免观测历史分裂成两份；真值路径传 None。
    assembly: EpisodeAssembly = assemble_episode(
        prep,
        mpc_controller_cls=mpc_controller_cls,
        sim_component_cls=sim_component_cls,
        dump_trajectory=dump_trajectory,
        post_exec_hooks=post_exec_hooks,
        # B3/T8：同一证据记录器交给 MPC（目标生效点/消费）与 runner（执行
        # 调用 started/completed/raised）。
        objective_evidence=objective_evidence,
        perception=perception,
    )

    # ── 9. 运行回合（旧 L984-998）──────────────────────────────────────
    max_steps = _resolve_main_budget(prep, evaluation_protocol, assembly)

    # T5：把本回合真正生效的主段预算写入装配的有限恢复窗口状态；主段 hook
    # 每步据此生成剩余的 main+post_hit 预算（不在组件层复制 270/20 常量）。
    window_state = getattr(assembly, "recovery_window_state", None)
    if isinstance(window_state, dict):
        window_state["max_steps"] = int(max_steps)
    t_total_start = time.perf_counter()
    # R2-05：取消令牌与感知快照只在显式提供时透传，避免改变既有调用
    # 参数快照；runner 内部的协作边界由 run_control 原语统一判定。
    runner_kwargs: dict[str, Any] = {}
    if initial_ball_estimate is not None:
        # 感知模式向主循环交付准备阶段同一快照，runner 不再第二次 reset/采样，
        # 首请求与目标使用同一份输入；真值路径不传该参数（保留原调用快照）。
        runner_kwargs["initial_ball_estimate"] = initial_ball_estimate
    if cancellation is not None:
        runner_kwargs["cancellation"] = cancellation
    run_metrics = assembly.runner.run(
        max_steps=max_steps,
        deadline_monotonic=deadline_monotonic,
        # S1：显式声明既有执行环境的物理步长（不重新配置环境），供普通 run
        # 的球读取时域换算；不再由 runner 反查环境/MPC 私有字段。
        simulation_dt=float(prep.execution.dt),
        **runner_kwargs,
    )
    t_mpc_end = time.perf_counter()
    # B5/S12：合同版本写入运行指标，供结果层/产物记录本次真实评价口径
    # （结果层会将其提升到结果顶层；非评价路径不写）。
    if run_contract_version is not None:
        run_metrics["evaluation_contract_version"] = run_contract_version
    # R2-04/R2-05：击打后/恢复/证据阶段统一走共享编排 helper（同一 deadline
    # 与取消令牌；取消优先于超时）。
    (
        post_hit_steps,
        post_hit_skipped_reason,
        evaluation,
        evaluation_evidence,
        safety_evidence,
    ) = _run_after_main_phase(
        prep=prep,
        assembly=assembly,
        evaluation_protocol=evaluation_protocol,
        run_metrics=run_metrics,
        deadline_monotonic=deadline_monotonic,
        cancellation=cancellation,
        run_contract_version=run_contract_version,
        t_total_start=t_total_start,
    )

    objective_snapshot = _objective_evidence_snapshot(objective_evidence)
    x_current = np.asarray(prep.execution.get_arm_state(), dtype=np.float64).copy()

    return build_result(
        prep=prep,
        assembly=assembly,
        run_metrics=run_metrics,
        x_current=x_current,
        t_total_start=t_total_start,
        t_mpc_end=t_mpc_end,
        post_hit_steps=post_hit_steps,
        post_hit_skipped_reason=post_hit_skipped_reason,
        dump_trajectory=dump_trajectory,
        evaluation=evaluation,
        physics_snapshot=prep.physics_snapshot,
        evaluation_evidence=evaluation_evidence,
        safety_evidence=safety_evidence,
        objective_evidence=objective_snapshot,
        main_budget=int(max_steps),
    )


# ---------------------------------------------------------------------------
# 显式 timing 回合编排（S5，规范 plan §3.2/§3.4）
# ---------------------------------------------------------------------------


def _timed_explicit_overrides(
    *,
    always_collision: bool | UnsetType,
    ball_speed_perturb_pct: float | UnsetType,
    fixed_direction: bool | UnsetType,
    hit_direction: tuple[float, float, float] | None | UnsetType,
    limits_config: Path | None | UnsetType,
    max_tcp: float | None | UnsetType,
    terminal_exempt_steps: int | None | UnsetType,
    dq_max_fraction: float | None | UnsetType,
) -> dict[str, Any]:
    """收集 timed 编排真正传入的运行时覆盖键（与旧路径同口径）。"""
    explicit: dict[str, Any] = {}
    for key, value in (
        ("always_collision", always_collision),
        ("ball_speed_perturb_pct", ball_speed_perturb_pct),
        ("fixed_direction", fixed_direction),
        ("hit_direction", hit_direction),
        ("limits_config", limits_config),
        ("max_tcp", max_tcp),
        ("terminal_exempt_steps", terminal_exempt_steps),
        ("dq_max_fraction", dq_max_fraction),
    ):
        if value is not UNSET:
            explicit[key] = value
    return explicit


def _validate_timed_options(
    config: ResolvedV12Config,
    *,
    timing: TimingExperimentSpec,
    dump_trajectory: Path | None,
    physics_override: PhysicsOverride | None,
    evaluation_protocol: EvaluationProtocol | None,
    always_collision: bool | UnsetType,
    ball_speed_perturb_pct: float | UnsetType,
    fixed_direction: bool | UnsetType,
    hit_direction: tuple[float, float, float] | None | UnsetType,
    limits_config: Path | None | UnsetType,
    max_tcp: float | None | UnsetType,
    terminal_exempt_steps: int | None | UnsetType,
    dq_max_fraction: float | None | UnsetType,
) -> None:
    """在准备/模型推进前拒绝 timed 不支持组合（fail-closed，不静默降级）。"""
    if not isinstance(timing, TimingExperimentSpec):
        raise TypeError(
            "timing 必须是 TimingExperimentSpec（或 None），收到 "
            f"{type(timing).__name__}"
        )
    if dump_trajectory is not None:
        raise ValueError("显式 timing 模式不支持 dump_trajectory")
    if physics_override is not None:
        raise ValueError("显式 timing 模式不允许 physics_override")
    if evaluation_protocol is None:
        raise ValueError("显式 timing 模式必须提供原 evaluation_protocol")
    if getattr(config, "robot_id", None) != "unitree_r1d":
        raise ValueError(
            "显式 timing 模式仅支持 Unitree R1D 右臂，机器人="
            f"{getattr(config, 'robot_id', None)!r}"
        )
    # R1-12：显式 timing 只支持右臂；左臂击球不恢复兼容，不静默降级。
    profile_path = getattr(config, "robot_profile_path", None)
    if profile_path is not None:
        profile = load_robot_profile(Path(profile_path))
        names = tuple(str(name) for name in profile.active_joint_names)
        if names and all(name.startswith("left_") for name in names):
            raise ValueError(
                "显式 timing 模式仅支持 R1D 右臂；左臂击球不恢复兼容"
            )
    mpc_config = getattr(config, "mpc_config", {}) or {}
    if bool(mpc_config.get("async_mode", False)):
        raise ValueError("显式 timing 模式不支持 async_mode=True")
    # B2/S6：首规划飞行退休后该解析只用于让非法运行时覆盖尽早报错（与旧路径
    # 同口径）；结果不再参与首飞判定。
    resolve_runtime_options(
        config,
        _timed_explicit_overrides(
            always_collision=always_collision,
            ball_speed_perturb_pct=ball_speed_perturb_pct,
            fixed_direction=fixed_direction,
            hit_direction=hit_direction,
            limits_config=limits_config,
            max_tcp=max_tcp,
            terminal_exempt_steps=terminal_exempt_steps,
            dq_max_fraction=dq_max_fraction,
        ),
    )


def _build_timed_episode_assembly(
    *,
    world: Any,
    timed_assembly: Any,
    runner: Any,
    mpc: Any,
    objective_evidence: Any | None,
) -> EpisodeAssembly:
    """把 timed 运行后的对象集合包装成既有 ``EpisodeAssembly``（证据/评分复用）。"""
    geometry = dict(getattr(timed_assembly, "geometry", {}) or {})
    bound_config = getattr(mpc, "_config", None)
    if bound_config is None:
        raise RuntimeError("timed 编排缺少候选控制器的 MPCConfig，无法构造证据装配")
    return EpisodeAssembly(
        mpc=mpc,
        mpc_config=bound_config,
        perception=timed_assembly.perception,
        safety=timed_assembly.safety,
        sim_component=timed_assembly.sim_component,
        runner=runner,
        recorder=None,
        on_executed_hooks=[],
        backend=dict(getattr(timed_assembly, "backend", {}) or {}),
        hard_x_body_ids=list(getattr(timed_assembly, "hard_x_body_ids", ()) or ()),
        ball_radius=float(geometry.get("ball_radius", 0.033)),
        racket_radius=float(geometry.get("racket_radius", 0.12)),
        proximity_margin=float(geometry.get("proximity_margin", 0.03)),
        contact_ball_geom_id=geometry.get("contact_ball_geom_id"),
        contact_racket_geom_ids=geometry.get("contact_racket_geom_ids"),
        obs_gate=getattr(timed_assembly, "obs_gate", None),
        contact_observer=getattr(timed_assembly, "contact_observer", None),
        contact_face_geom_name=getattr(timed_assembly, "contact_face_geom_name", None),
        recovery_window_state=None,
    )


def _ensure_timing_report_facts(
    metrics: dict[str, Any], result: V12EpisodeResult
) -> None:
    """在报告投影前补齐最终 metrics 的唯一事实来源（C3）。

    - 请求：回合结束只调用一次 :func:`_timing_request_facts`，把规范记录
      写入 ``metrics["timing_request_facts"]``；报告不再自行归并。
    - 评价：原评价对象以 ``timing_evaluation`` 随最终 metrics 进入报告。
    - 发球/释放：``served`` 是运行层唯一事实，缺失时按未发球记录。
    """
    metrics.setdefault("served", False)
    if metrics.get("planning_stop_reason") is None:
        # 未进入恢复的回合：当前 stop_reason 即主段/准备阶段最终原因。
        metrics["planning_stop_reason"] = metrics.get("stop_reason")
    if "timing_request_facts" not in metrics:
        metrics["timing_request_facts"] = _timing_request_facts(
            list(metrics.get("timing_request_log") or ()),
            metrics.get("timing_diagnostics"),
            initial_response=metrics.get("timing_initial_response"),
            delivery=metrics.get("timing_first_response_delivery"),
        )
    if "timing_evaluation" not in metrics:
        metrics["timing_evaluation"] = getattr(result, "evaluation", None)


_TIMED_EVIDENCE_METRIC_KEYS = (
    # 首响应交付/释放与发球事实（served/serve_runtime 由结果层持有终态）。
    "served",
    "serve_runtime_s",
    "planning_stop_reason",
    "release_runtime_s",
    "release_outcome",
    "release_physical_step",
    # 执行/请求/事件证据。
    "timed_control_trace",
    "timing_request_log",
    "timing_request_facts",
    "timing_events",
    "timing_diagnostics",
    "timing_initial_response",
    "timing_first_response_delivery",
    "timing_evaluation",
    "timed_final_state",
    "timed_final_ball",
    "timed_evidence_source",
    "timed_contact_outcome",
    "timed_evaluation_skipped_reason",
    "timed_record_errors",
    "timed_hook_errors",
    "completed_execute_calls",
    # 恢复/观察/终态证据：仅在 build_result 已归一字段缺失时回填，
    # 已存在的终态事实不会被覆盖。
    "recovery_start_step",
    "recovery_end_step",
    "recovery_hold_steps",
    "recovery_terminal_fact",
    "recovery_attempted",
    "recovery_failed",
    "recovery_steps",
    "recovery_safe_steps",
    "recovery_violation_steps",
    "recovery_executed_physical_steps",
    "recovery_failure_reason",
    "recovery_safety_stop_reason",
    "recovery_zero_step_failure",
    "recovery_hold_completed",
    "observation_complete",
    "timed_out",
    "cancelled",
    "planning_failed",
    "planner_error",
    "execution_stop_reason",
    "safety_stop_count",
    "sampling_complete",
    "contact_outcome",
)


def _merge_timed_metrics(result: V12EpisodeResult, metrics: Mapping[str, Any]) -> None:
    """把 timed 证据一次性投影进最终结果 metrics（C3）。

    只补充证据键；``build_result``/``_unreachable_result`` 经
    ``finalize_execution_status`` 归一出的 ``status``/``execution_outcome``/
    ``execution_stop_reason``/``unsafe``/采样与接触结论等终态事实不在本
    函数覆盖范围内，因此不存在“raw 字段覆盖归一终态”的路径。

    Args:
        result: 已构造的回合结果（metrics 为普通 dict）。
        metrics: 回合结束时的 timed 证据 metrics。
    """
    merged = result.metrics
    for key in _TIMED_EVIDENCE_METRIC_KEYS:
        if key in merged:
            continue
        if key not in metrics:
            continue
        value = metrics[key]
        if value is None and key not in (
            "release_outcome",
            "timing_evaluation",
            "recovery_terminal_fact",
        ):
            continue
        merged[key] = value


def _merge_timed_recovery_metrics(
    metrics: dict[str, Any],
    *,
    recovery: RecoveryOutcome,
    observation_steps: int,
    dt: float,
) -> None:
    """把恢复保持段的真实事实并入 timed 运行指标（观测窗口口径 T）。

    R3-03：恢复失败不得抹掉此前已确认安全步，零步失败也必须成为独立
    终态事实；恢复段的真实执行步号/安全步/控制输入来自共同 ledger
    （R2-09），这里只读这些权威事实，不伪造完成。

    Args:
        metrics: timed 运行指标（与恢复段共享同一 dict）。
        recovery: 恢复保持最终结果。
        observation_steps: 原协议总观察步数 T。
        dt: 物理步长（秒）。
    """
    # F-01/R3-07：恢复安全终态必须在原结果归一链（merge → finalize_phase_safety
    # → finalize_execution_status）中生效，而不是只在 metrics 多放一个字段。
    _apply_recovery_terminal_facts(metrics, recovery)
    steps = int(getattr(recovery, "steps", 0) or 0)
    failed = bool(getattr(recovery, "failed", False))
    failure_reason = getattr(recovery, "failure_reason", None)
    start_step = int(getattr(recovery, "start_step", 0) or 0)
    end_step = int(getattr(recovery, "end_step", start_step) or start_step)
    recorded = metrics.get("recovery_executed_physical_steps")
    if isinstance(recorded, (list, tuple)) and recorded:
        physical_steps = [int(step) for step in recorded]
    elif steps > 0:
        physical_steps = list(range(start_step, start_step + steps))
    else:
        physical_steps = []
    # R3-03：零步失败（门禁拒绝/控制生成失败等）同样必须反映到回合终态，
    # 不能因为 recovery=None 分支只看到“零步”就当作正常规划终态。
    if not physical_steps:
        if failed:
            # F-01/S8：零步失败时观察窗口是否完整仍按真实结束步判断；
            # 恢复成功事实恒为 False（未完成保持，不是缺失）。
            metrics["observation_complete"] = bool(
                end_step >= int(observation_steps)
            )
            metrics["recovery_hold_completed"] = False
            metrics["recovery_failed"] = True
            metrics["recovery_zero_step_failure"] = True
            metrics["recovery_failure_reason"] = (
                None if failure_reason is None else str(failure_reason)
            )
        return
    recorded_safe = metrics.get("recovery_safe_steps")
    safe_steps = (
        int(recorded_safe)
        if isinstance(recorded_safe, int) and not isinstance(recorded_safe, bool)
        else (0 if failed else len(physical_steps))
    )
    metrics["total_steps"] = end_step
    # R3-03：恢复段已确认的安全步必须保留，即便随后失败/违规；恢复失败只
    # 作为独立失败事实，不改写主段 stop_reason 与 controller_done。
    if safe_steps > 0:
        metrics["safe_steps"] = int(metrics.get("safe_steps", 0)) + int(
            safe_steps
        )
    metrics["recovery_failed"] = bool(failed)
    if failure_reason is not None:
        metrics["recovery_failure_reason"] = str(failure_reason)
    metrics["completed_execute_calls"] = (
        int(metrics.get("completed_execute_calls", 0)) + len(physical_steps)
    )
    trace = list(metrics.get("timed_control_trace") or ())
    serve_runtime = metrics.get("serve_runtime_s")
    for physical_step in physical_steps:
        runtime_s: float | None = None
        if serve_runtime is not None:
            runtime_s = float(serve_runtime) + physical_step * float(dt)
        trace.append(
            {
                "physical_step": int(physical_step),
                "phase": "recovery",
                "control_source": "recovery_hold",
                "plan_id": None,
                "accepted_buffer_index": None,
                "runtime_s": runtime_s,
            }
        )
    metrics["timed_control_trace"] = trace
    # F-01/S8：观察完整（真实执行到窗口末）与恢复成功是独立事实。恢复
    # 末步已到 T 时，即使该步观测到安全停止（恢复失败），观察窗口仍完整；
    # 不得因 ``failed`` 抹掉 observation_complete。recovery_hold_completed
    # 只在恢复成功时为 True（失败明确为 False，不是缺失）。
    if end_step >= int(observation_steps):
        metrics["observation_complete"] = True
    metrics["recovery_hold_completed"] = not failed


def _timing_request_facts(
    requests: Sequence[Mapping[str, Any]],
    diagnostics: Mapping[str, Any] | None,
    *,
    initial_response: Mapping[str, Any] | None = None,
    delivery: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """按请求号汇总提交/可见/安装/拒绝事实（R2-05，单一权威视图）。

    合并三个权威来源：

    * ``DelayedReplanMode.request_log``：提交/消费事件（含真实
      ``perf_counter`` 求解/处理耗时与请求身份哈希）；
    * 控制器逐请求账本（``timed_request_ledger`` 或旧
      ``timed_request_outcomes``）：接纳/拒绝/旧代/安装归属与物理步；
    * S9/F-03：首响应 0 号来源（``InitialResponse.timing_snapshot`` 的准备链
      事实 + 宿主 runner 记录的真实交付边界）。三者按 ``request_id`` 合并，
      0 号只出现一次；接受/拒绝统计仍只来自控制器账本，不因额外来源重复
      累加。已交付（released）的首响应 error/unreachable 记录真实终态，未交付
      路径保留 disposition（visible/apply/plan_id 为空）。

    Args:
        requests: 事件日志（submit/consumed）。
        diagnostics: 控制器 ``diagnostic_snapshot``。
        initial_response: 首响应 0 号准备链快照（只读映射，可为 None）。
        delivery: 宿主首响应交付事实（released/served/visible 边界，可为 None）。

    Returns:
        含 ``requests``（按 request_id 从 0 连续）与接受/拒收统计的映射。
    """
    def _plain(value: Any) -> Any:
        """把只读快照递归转成 JSON-safe 普通结构。"""
        if isinstance(value, Mapping):
            return {str(key): _plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_plain(item) for item in value]
        return value

    facts: dict[int, dict[str, Any]] = {}
    defaults: dict[str, Any] = {
        "request_id": 0,
        "submit_events": 0,
        "consumed_events": 0,
        "request_step": None,
        "submit_step": None,
        "submitted_runtime_s": None,
        "submit_runtime_s": None,
        "ready_runtime_s": None,
        "visible_runtime_s": None,
        "visible_physical_step": None,
        "apply_runtime_s": None,
        "apply_step": None,
        "origin_step": None,
        "origin_runtime_s": None,
        "decision": "pending",
        "apply_decision": "pending",
        "reject_reason": None,
        "generation": None,
        "plan_id": None,
        "install_offset": None,
        "accepted_prefix_len": None,
        "source_prefix_sha256": None,
        "solver_control_hash": None,
        "installed_source_hash": None,
        "solver_wall_s": None,
        "preparation_wall_s": None,
        "wall_time_s": None,
        "wall_source": None,
        "identity_sha256": None,
        "identity_hash": None,
        "is_first_plan": None,
        "status": "pending",
    }

    def _ensure(rid: int) -> dict[str, Any]:
        item = facts.get(rid)
        if item is None:
            item = dict(defaults)
            item["request_id"] = int(rid)
            facts[rid] = item
        return item

    def _int_id(raw: object) -> int | None:
        if isinstance(raw, (bool, int)):
            return int(raw)
        try:
            return int(cast(Any, raw))
        except (TypeError, ValueError):
            return None

    for event in requests:
        rid = _int_id(event.get("request_id"))
        if rid is None:
            continue
        item = _ensure(rid)
        name = str(event.get("event", ""))
        if name == "submit":
            item["submit_events"] = int(item["submit_events"]) + 1
            for key in (
                "submitted_runtime_s",
                "submit_runtime_s",
                "submit_step",
                "request_step",
                "ready_runtime_s",
                "visible_runtime_s",
                "origin_step",
                "origin_runtime_s",
                "generation",
                "is_first_plan",
                "identity_sha256",
                "identity_hash",
                "solver_wall_s",
                "wall_time_s",
                "wall_source",
            ):
                if event.get(key) is not None and item.get(key) is None:
                    item[key] = event.get(key)
            if str(item.get("status")) in ("pending", "consumed"):
                item["status"] = "submitted"
        elif name == "consumed":
            item["consumed_events"] = int(item["consumed_events"]) + 1
            if event.get("consumed_runtime_s") is not None:
                item["visible_runtime_s"] = event.get("consumed_runtime_s")
            if str(item.get("status")) in ("pending", "submitted"):
                item["status"] = "consumed"

    controller: dict[str, Any] = {}
    if isinstance(diagnostics, Mapping):
        controller = dict(diagnostics.get("controller") or {})
    ledger = controller.get("timed_request_ledger")
    if not isinstance(ledger, Mapping) or not ledger:
        ledger = controller.get("timed_request_outcomes")
    ledger_ids: set[int] = set()
    if isinstance(ledger, Mapping):
        for raw_id, raw in ledger.items():
            rid = _int_id(raw_id)
            if rid is None or not isinstance(raw, Mapping):
                continue
            ledger_ids.add(rid)
            item = _ensure(rid)
            for key, value in raw.items():
                if value is None:
                    continue
                if key == "decision":
                    item["decision"] = str(value)
                    item["apply_decision"] = str(value)
                elif key == "physical_step":
                    item["apply_step"] = value
                elif key == "visible_runtime_s":
                    item["visible_runtime_s"] = value
                else:
                    item[key] = value
            decision = str(item.get("decision") or "pending")
            item["status"] = {
                "applied": "applied",
                "ignored": "ignored",
                "rejected": "rejected",
            }.get(decision, decision)

    # S9/F-03：合并首响应 0 号来源（准备链快照 + 宿主交付边界）。
    # 该来源只补控制器账本不知道的准备阶段事实；decision/安装事实仍以
    # 控制器账本为准（无账本时按真实交付 outcome 记录终态）。
    initial = initial_response if isinstance(initial_response, Mapping) else None
    delivery_facts = delivery if isinstance(delivery, Mapping) else None
    if initial is not None or delivery_facts is not None:
        item = _ensure(0)
        if initial is not None:
            snap = cast(dict[str, Any], _plain(initial))
            for key in (
                "submitted_runtime_s",
                "submit_runtime_s",
                "request_step",
                "submit_step",
                "ready_runtime_s",
                "origin_step",
                "origin_runtime_s",
                "generation",
            ):
                if item.get(key) is None and snap.get(key) is not None:
                    item[key] = snap[key]
            if (
                item.get("solver_wall_s") is None
                and snap.get("solver_wall_s") is not None
            ):
                item["solver_wall_s"] = snap["solver_wall_s"]
                item["wall_source"] = (
                    snap.get("wall_source") or "perf_counter"
                )
            item["is_first_plan"] = True
            # 0 号准备链事实（只读语义副本；不含私有对象）。
            item["preparation"] = snap
            item["preparation_outcome"] = snap.get("outcome")
            item["preparation_error"] = snap.get("error")
            item["preparation_wall_s"] = snap.get("preparation_wall_s")
            item["solver_called"] = snap.get("solver_called")
            item["failed_phase"] = snap.get("failed_phase")
            item["phases"] = snap.get("phases")
        if delivery_facts is not None:
            delivered = cast(dict[str, Any], _plain(delivery_facts))
            item["delivery"] = delivered
            released_flag = bool(delivered.get("released"))
            visible = delivered.get("visible_runtime_s")
            visible_step = delivered.get("visible_physical_step")
            if visible is None and released_flag:
                # R1-02：已交付但未发球（W=None 的 error/unreachable）同样
                # 有真实可见边界，不得因未发球被抹掉。
                visible = delivered.get("release_runtime_s")
                visible_step = delivered.get("release_physical_step")
            outcome = str(delivered.get("release_outcome") or "")
            if released_flag and visible is not None:
                # 真实消费时刻覆盖“规定 ready 时刻”的任何推测。
                item["visible_runtime_s"] = visible
                if visible_step is not None:
                    # R1-03：同步真实可见物理步（非网格 D0=.012/dt=.005 → 3）。
                    item["visible_physical_step"] = int(visible_step)
                if 0 not in ledger_ids and outcome in ("error", "unreachable"):
                    # F-03/R1-02：已交付 error/unreachable 保留 visible 与
                    # 真实拒绝语义（即使尚未发球）；但从未安装前缀，
                    # apply/plan_id/安装哈希必须为空。
                    item["decision"] = "rejected"
                    item["apply_decision"] = "rejected"
                    item["reject_reason"] = (
                        "ball_unreachable"
                        if outcome == "unreachable"
                        else "planner_error"
                    )
                    item["status"] = "rejected"
                    for key in (
                        "apply_runtime_s",
                        "apply_step",
                        "plan_id",
                        "install_offset",
                        "accepted_prefix_len",
                        "source_prefix_sha256",
                        "solver_control_hash",
                        "installed_source_hash",
                    ):
                        item[key] = None
                elif 0 not in ledger_ids:
                    # R1-03：没有真实 MPC 账本（Target 准备异常/无 controller）
                    # 时只保留可见边界，绝不用 visible 伪造 apply/安装事实。
                    for key in (
                        "apply_runtime_s",
                        "apply_step",
                        "plan_id",
                        "install_offset",
                        "accepted_prefix_len",
                        "source_prefix_sha256",
                        "solver_control_hash",
                        "installed_source_hash",
                    ):
                        item[key] = None
            else:
                # 未交付（发球前结束，或已开始发球但首响应始终不可见，例如
                # D0=None）：visible/apply/plan_id 必须
                # 为空，不把私有计算错误提前锁存为公开执行事实。
                for key in (
                    "visible_runtime_s",
                    "visible_physical_step",
                    "apply_runtime_s",
                    "apply_step",
                    "plan_id",
                    "install_offset",
                    "accepted_prefix_len",
                    "source_prefix_sha256",
                    "solver_control_hash",
                    "installed_source_hash",
                ):
                    item[key] = None
                # F-03/Codex 反例：未交付时 0 号来源只保留准备链与交付
                # disposition，不得声称任何决策/安装边界（decision 也保持空）。
                item["decision"] = None
                item["apply_decision"] = None
                item["status"] = "ignored"
                disposition = str(delivered.get("disposition") or "")
                if disposition == "never_visible":
                    item["reject_reason"] = "first_response_never_visible"
                elif disposition == "ended_before_visible":
                    item["reject_reason"] = "run_ended_before_visible"
                else:
                    item["reject_reason"] = (
                        "first_response_released_not_served"
                    )

    for item in facts.values():
        if item["request_step"] is None:
            item["request_step"] = item["submit_step"]
        if item["submit_step"] is None:
            item["submit_step"] = item["request_step"]
        if item["submit_runtime_s"] is None:
            item["submit_runtime_s"] = item["submitted_runtime_s"]
        if item["submitted_runtime_s"] is None:
            item["submitted_runtime_s"] = item["submit_runtime_s"]
        if item["wall_time_s"] is None and item["solver_wall_s"] is not None:
            item["wall_time_s"] = item["solver_wall_s"]
            item["wall_source"] = item.get("wall_source") or "perf_counter"
        if item["identity_sha256"] is None:
            item["identity_sha256"] = item.get("identity_hash")
        if item["identity_hash"] is None:
            item["identity_hash"] = item.get("identity_sha256")
        # R2-05：发球后虚拟时钟 clock=L+n·dt，提交边界即规划起点；事件
        # 日志缺 origin 时按请求 step 回填，避免 pending 请求无法核对
        # 规划 horizon 与 H 边界。
        if item["origin_step"] is None and item["request_step"] is not None:
            item["origin_step"] = item["request_step"]
        if item["origin_runtime_s"] is None:
            item["origin_runtime_s"] = item["submitted_runtime_s"]
        # R2-05：回合结束时仍在途的请求必须落为终态 disposition，
        # 不得留 ``pending`` 冒充完成状态（其从未安装过控制）。
        decision = str(item.get("decision") or "pending")
        # F-03/Codex 反例：只有真正提交过的在途请求才落终态 disposition；
        # 未提交的首响应（submit_events=0）保持 decision/apply_decision 为空。
        if int(item.get("submit_events") or 0) > 0 and decision in (
            "pending",
            "submitted",
            "consumed",
        ):
            item["decision"] = "ignored"
            item["apply_decision"] = "ignored"
            item["reject_reason"] = "run_ended_before_visible"
            item["status"] = "ignored"
        if str(item.get("decision")) != "applied":
            item["plan_id"] = None
    ordered = [facts[key] for key in sorted(facts)]
    rejected_by_reason = dict(controller.get("rejected_by_reason") or {})
    return {
        "requests": ordered,
        "accepted_plans": int(controller.get("accepted_plans", 0) or 0),
        "rejected_total": int(controller.get("rejected", 0) or 0),
        "rejected_by_reason": {
            str(reason): int(count)
            for reason, count in rejected_by_reason.items()
        },
    }


def _timing_report_hashes(
    trace: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """计算控制序列与请求记录的内容哈希（R1-10 可复核安装序列）。"""

    def _digest(payload: Any) -> str:
        encoded = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, default=str
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    return {
        "controls_sha256": _digest([dict(item) for item in trace]),
        "requests_sha256": _digest([dict(item) for item in requests]),
    }


def _build_timing_report(
    *,
    metrics: Mapping[str, Any],
    timing: TimingExperimentSpec,
    world: Any,
    observation_steps: int,
    main_cutoff_step: int,
    wall_time_s: float,
) -> dict[str, Any]:
    """构造 ``r1d_timing_v1`` 时序报告（纯投影，不参与门禁）。

    C3：报告只读取回合结束时的最终 ``result.metrics``：其中已包含首响应
    快照/交付、唯一的规范请求记录 ``timing_request_facts``、归一后的终态、
    接触三态与末状态。报告不再接收 raw/result 双源，也不再重新归并请求、
    读取 live 控制器或重判评价优先级；需要追溯时可读同一 metrics 中的
    ``timing_request_log`` 来源快照。

    Args:
        metrics: 最终结果 metrics（唯一事实来源）。
        timing: 实验时序规格。
        world: World 快照（dt/total_horizon/follow 等参数事实）。
        observation_steps: 原协议总观察步数 T。
        main_cutoff_step: 主控制段绝对截止步。
        wall_time_s: 回合墙钟耗时（秒）。

    Returns:
        ``r1d_timing_v1`` 报告字典（JSON-safe）。
    """
    request_facts = metrics.get("timing_request_facts")
    if not isinstance(request_facts, Mapping):
        raise KeyError(
            "timing_report 需要回合结束时的规范请求记录 "
            "metrics['timing_request_facts']"
        )
    evaluation = metrics.get("timing_evaluation")
    served = bool(metrics.get("served", False))
    serve_runtime_s = metrics.get("serve_runtime_s")
    release_runtime = metrics.get("release_runtime_s")
    release_outcome = metrics.get("release_outcome")
    final_state_raw = metrics.get("timed_final_state")
    final_state: np.ndarray | None = (
        np.asarray(final_state_raw, dtype=float)
        if final_state_raw is not None
        else None
    )
    trace = list(metrics.get("timed_control_trace") or ())
    jt_steps = sum(
        1
        for item in trace
        if item.get("control_source") in ("jt", "buffer_fallback")
    )
    policy_steps = sum(
        1 for item in trace if item.get("control_source") == "policy_stop"
    )
    jt_longest = 0
    current = 0
    for item in trace:
        if item.get("control_source") in ("jt", "buffer_fallback"):
            current += 1
            jt_longest = max(jt_longest, current)
        else:
            current = 0
    events = dict(metrics.get("timing_events") or {})
    # R2-05：timing_events 不得携带与 report.controls 冲突的控制序列
    # 副本；控制序列唯一权威为 report.controls。
    events.pop("control_trace", None)
    requests = list(request_facts.get("requests") or ())
    hashes = _timing_report_hashes(trace, requests)
    stop_reason_value = metrics.get("stop_reason")
    # F-02/S8：整体执行停止优先取最终归一原因（planner_error/安全停止/
    # 超时/取消），否则退回 runner 原始 stop_reason（正常/不可达语义）。
    normalized_stop = metrics.get("execution_stop_reason")
    mpc_done_value = bool(metrics.get("mpc_done", False))
    # F-02/S8：恢复是否尝试只取实际调用事实，缺失即 False；不再用
    # ``recovery_not_run`` 反推（早退/未发球分支没有该键会被误判为尝试过）。
    recovery_attempted = bool(metrics.get("recovery_attempted", False))
    recovery_facts = {
        "attempted": recovery_attempted,
        "start_step": metrics.get("recovery_start_step"),
        "end_step": metrics.get("recovery_end_step"),
        "steps": metrics.get("recovery_steps"),
        "executed_physical_steps": metrics.get(
            "recovery_executed_physical_steps"
        ),
        "safe_steps": metrics.get("recovery_safe_steps"),
        "violation_steps": metrics.get("recovery_violation_steps"),
        "failed": metrics.get("recovery_failed"),
        "failure_reason": metrics.get("recovery_failure_reason"),
        "terminal_fact": metrics.get("recovery_terminal_fact"),
        "hold_steps": metrics.get("recovery_hold_steps"),
    }
    record_errors = list(metrics.get("timed_record_errors") or ())
    # R1-10：采样完整性（是否完整覆盖观察窗口）与接触结论分开；接触
    # 结论只来自既有评价/物理接触事实，截断且无接触时为 unknown。
    total_steps = int(metrics.get("total_steps", 0) or 0)
    # R1-02/R2-03：采样完整性与接触三态由既有最终事实装配一次生成并写入
    # 最终 metrics（评价采集前同步采样、_export_timed_contact_facts 生成
    # 接触三态），报告只做纯投影；这里禁止再从嵌套原评价/其它来源二次裁决，
    # 避免输入不变性被破坏。
    sampling_complete = bool(metrics.get("sampling_complete", False))
    contact_outcome = str(metrics.get("contact_outcome") or "unknown")
    if contact_outcome not in ("qualified", "not_qualified", "unknown"):
        raise ValueError(
            f"最终 metrics 的 contact_outcome 非法：{contact_outcome!r}"
        )
    # R2-11：规划/控制器终态与观察完整性分栏；controller_done 来自
    # runner 真实终态事实（phase=="done"），不是 observation_complete 代理。
    controller_done = bool(
        metrics.get("controller_terminal", mpc_done_value)
    )
    # R1-01：规划终态（恢复前主段原因）来自预恢复快照，避免恢复取消/
    # 超时 latch 覆写；最终执行停止原因由归一后 execution_stop_reason 单独表达。
    planning_stop_reason = metrics.get("planning_stop_reason")
    if planning_stop_reason is None:
        planning_stop_reason = stop_reason_value
    planning_terminal = {
        "reached": planning_stop_reason is not None,
        "reason": planning_stop_reason,
        "controller_done": controller_done,
        "mpc_done": mpc_done_value,
        "source": "pre_recovery_stop_reason",
    }
    # R2-02：随挥事实（原 FollowThroughPolicy：触发步 + 配置步数个控制）。
    follow_entries = [
        item
        for item in trace
        if "follow" in str(item.get("control_source", "")).lower()
    ]
    follow_steps_config = int(
        getattr(world, "follow_through_steps", 0) or 0
    )
    follow_reason: str | None = None
    if follow_steps_config > 0 and not follow_entries:
        follow_reason = f"not_triggered_before_stop:{stop_reason_value}"
    follow_through = {
        "configured_steps": follow_steps_config,
        "triggered": bool(follow_entries),
        "control_count": len(follow_entries),
        "trigger_step": (
            int(follow_entries[0].get("physical_step", -1))
            if follow_entries
            else None
        ),
        "trigger_control_semantics": (
            "trigger_step_plus_configured_steps"
        ),
        "reason": follow_reason,
    }
    # R2-05：timing_events 的观察/停止/采样事实同步为最终权威值。
    events["stop_reason"] = stop_reason_value
    events["observation_complete"] = bool(
        metrics.get("observation_complete", False)
    )
    events["sampling_complete"] = bool(sampling_complete)
    effective_parameters = {
        "dt": float(getattr(world, "dt", 0.0)),
        "total_horizon": int(getattr(world, "total_horizon", 0) or 0),
        "follow_through_steps": int(
            getattr(world, "follow_through_steps", 0) or 0
        ),
        "observation_steps": int(observation_steps),
        "main_cutoff_step": int(main_cutoff_step),
        "total_steps": total_steps,
    }
    timing_events_facts = metrics.get("timing_events")
    preparation_wall = 0.0
    if isinstance(timing_events_facts, Mapping):
        preparation_wall = float(
            timing_events_facts.get("preparation_wall_s") or 0.0
        )
    final_q = None
    final_qdot = None
    if final_state is not None and np.size(final_state) > 0:
        arr = np.asarray(final_state, dtype=float)
        final_q = arr[: max(0, arr.size // 2)]
        final_qdot = arr[arr.size // 2 :]
    return {
        "schema": "r1d_timing_v1",
        "dt": float(getattr(world, "dt", 0.0)),
        "spec": {
            "prepare_wait_s": timing.prepare_wait_s,
            "first_response_delay_s": timing.first_response_delay_s,
            "replan_delay_cycle_s": list(timing.replan_delay_cycle_s),
            "exhaustion_policy": timing.exhaustion_policy,
        },
        "served": bool(served),
        "serve_runtime_s": serve_runtime_s,
        "release": {
            "runtime_s": release_runtime,
            "outcome": release_outcome,
            "physical_step": metrics.get("release_physical_step"),
            "preparation_wall_s": preparation_wall,
        },
        "observation_steps": int(observation_steps),
        "main_cutoff_step": int(main_cutoff_step),
        "stop": {
            # R1-01：`reason` 优先最终归一执行停止原因（如恢复首步
            # tcp_speed 拒绝），未发生执行停止时回退主段规划终态；
            # planning_terminal 独立保留恢复前主段原因。
            "reason": normalized_stop or stop_reason_value,
            "execution_stop_reason": normalized_stop,
            "planning_stop_reason": planning_stop_reason,
            "observation_complete": bool(metrics.get("observation_complete", False)),
            "mpc_done": mpc_done_value,
            "timed_out": bool(metrics.get("timed_out", False)),
            "cancelled": bool(metrics.get("cancelled", False)),
            "unsafe": bool(metrics.get("unsafe", False)),
            "recovery_attempted": recovery_attempted,
        },
        # R2-04/R2-11：策略停止/规划失败/执行停止与规划终态分栏记录，
        # 不再用失败的恢复结果伪装安全停。
        "timed_stop": {
            "reason": normalized_stop or stop_reason_value,
            "mpc_done": mpc_done_value,
            "recovery_attempted": recovery_attempted,
            "planning_failed": bool(metrics.get("planning_failed", False)),
            "planner_error": metrics.get("planner_error"),
            "execution_stop_reason": metrics.get("execution_stop_reason"),
            "safety_stop_count": metrics.get("safety_stop_count"),
        },
        "recovery": recovery_facts,
        "record_errors": record_errors,
        "execution": {
            "total_steps": int(metrics.get("total_steps", 0)),
            "safe_steps": int(metrics.get("safe_steps", 0)),
            "completed_execute_calls": int(
                metrics.get("completed_execute_calls", 0)
            ),
            "recovery_hold_steps": sum(
                1
                for item in trace
                if item.get("control_source") == "recovery_hold"
            ),
        },
        "requests": requests,
        "request_ledger": requests,
        "request_events": list(metrics.get("timing_request_log") or ()),
        "controls": trace,
        "jt": {
            "cumulative_steps": int(jt_steps),
            "longest_run": int(jt_longest),
        },
        "policy_stop_steps": int(policy_steps),
        "timing_events": events,
        "wall_time_s": float(wall_time_s),
        "evaluation": evaluation,
        "final_state": {
            "q": final_q,
            "qdot": final_qdot,
        },
        "effective_parameters": effective_parameters,
        "preview": {
            # 预告首轨迹来自 scheduled_serve 目标准备，不等于传感器观测。
            "mode": "scheduled_serve",
            "source": "target_preparation",
            "release_physical_step": metrics.get("release_physical_step"),
        },
        "sampling_complete": bool(sampling_complete),
        "mpc_done": mpc_done_value,
        "controller_done": controller_done,
        "controller_terminal": {
            "reached": controller_done,
            "reason": stop_reason_value,
        },
        "planning_terminal": planning_terminal,
        "follow_through": follow_through,
        "contact_outcome": contact_outcome,
        "recovery_hold_completed": bool(
            metrics.get("recovery_hold_completed", False)
        ),
        "request_facts": request_facts,
        "hashes": hashes,
    }


def _attach_timed_execution_trajectories(
    result: V12EpisodeResult,
    *,
    sim_component: Any,
    serve_runtime_s: float,
    dt: float,
) -> V12EpisodeResult:
    """把真实执行器 history 投影到不可达终态结果（R1-08）。

    不可达/未绑定终态此前用空轨迹重建结果，丢弃了已执行的 WAIT/制动
    U/X/球状态。这里只读执行器公开 history（与 history 首帧同帧对齐的
    X/ball_pos/ball_vel 与 U），通过 ``replace`` 写回，不重算任何物理量。

    Args:
        result: 旧结果对象（其余字段保持不变）。
        sim_component: 已真实执行的 :class:`SimComponent`（或同接口替身）。
        serve_runtime_s: 发球虚拟时刻 L（time 轴起点）。
        dt: 物理步长（秒）。

    Returns:
        带真实轨迹的结果；history 不可用/不同帧时原样返回。
    """
    try:
        X = np.asarray(
            getattr(sim_component, "X_history", []) or [], dtype=float,
        )
        U = np.asarray(
            getattr(sim_component, "U_history", []) or [], dtype=float,
        )
    except Exception:  # pragma: no cover - history 异常时保留旧事实
        logger.exception("读取 timed 执行轨迹失败，保留既有证据")
        return result
    if U.ndim != 2 or X.ndim != 2 or U.shape[0] == 0:
        return result
    n_steps = int(U.shape[0])
    if X.shape[0] != n_steps + 1:
        return result
    ball_pos = np.asarray(
        getattr(sim_component, "ball_pos_history", []) or [], dtype=float,
    )
    ball_vel = np.asarray(
        getattr(sim_component, "ball_vel_history", []) or [], dtype=float,
    )
    if ball_pos.ndim != 2 or ball_pos.shape[0] != n_steps + 1:
        ball_pos = np.repeat(
            np.asarray(result.ball_pos[-1], dtype=float).reshape(1, -1),
            n_steps + 1,
            axis=0,
        )
    if ball_vel.ndim != 2 or ball_vel.shape[0] != n_steps + 1:
        ball_vel = np.repeat(
            np.asarray(result.ball_vel[-1], dtype=float).reshape(1, -1),
            n_steps + 1,
            axis=0,
        )
    time_axis = float(serve_runtime_s) + np.arange(
        n_steps + 1, dtype=float,
    ) * float(dt)
    return replace(
        result,
        X=X.copy(),
        U=U.copy(),
        ball_pos=ball_pos.copy(),
        ball_vel=ball_vel.copy(),
        time=time_axis,
    )


def _export_timed_contact_facts(
    metrics: dict[str, Any],
    *,
    evaluation: Any,
) -> None:
    """在既有最终事实装配处一次生成接触三态（R1-02/R2-03）。

    R2-03：采样完整性的唯一同步点在评价采集之前（由最终安全证据写入
    ``metrics["sampling_complete"]`` 一次），本函数只消费该最终事实，不再
    接收第二份安全证据、也不重复写采样键。接触三态取原评价
    ``contact_success`` 与最终 ``sampling_complete``/``observation_complete``
    的组合，写入最终 metrics 供结果层与报告层唯一消费；报告不再从嵌套
    评价二次推导。

    Args:
        metrics: 回合最终可变 metrics（读 ``sampling_complete``/
            ``observation_complete``，写入 ``contact_outcome``）。
        evaluation: 原评价对象（可为 None/被超时取消跳过）。
    """
    sampling_complete = bool(metrics.get("sampling_complete", False))
    observation_complete = bool(metrics.get("observation_complete", False))
    contact_success: bool | None = None
    if isinstance(evaluation, Mapping):
        raw_success = evaluation.get("contact_success")
        if raw_success is None:
            contact = evaluation.get("contact")
            if isinstance(contact, Mapping):
                raw_success = contact.get("contact_success")
        if isinstance(raw_success, bool):
            contact_success = raw_success
    if contact_success is True:
        contact_outcome = "qualified"
    elif contact_success is False:
        contact_outcome = (
            "not_qualified"
            if (sampling_complete and observation_complete)
            else "unknown"
        )
    else:
        contact_outcome = "unknown"
    metrics["contact_outcome"] = contact_outcome


def _run_timed_v12_episode(
    config: ResolvedV12Config,
    *,
    timing: TimingExperimentSpec,
    dump_trajectory: Path | None,
    always_collision: bool | UnsetType,
    ball_speed_perturb_pct: float | UnsetType,
    fixed_direction: bool | UnsetType,
    hit_direction: tuple[float, float, float] | None | UnsetType,
    post_exec_hooks: tuple[Callable[[object], None], ...],
    limits_config: Path | None | UnsetType,
    max_tcp: float | None | UnsetType,
    terminal_exempt_steps: int | None | UnsetType,
    dq_max_fraction: float | None | UnsetType,
    ball_initial_state: tuple[np.ndarray, np.ndarray] | None,
    evaluation_protocol: EvaluationProtocol | None,
    physics_override: PhysicsOverride | None,
    deadline_monotonic: float | None,
    robot_builder: Callable[[ResolvedV12Config], V12RobotBundle],
    mpc_controller_cls: Callable[..., Any],
    sim_component_cls: Callable[..., Any],
    cancellation: CancellationToken | None,
    objective_evidence: Any | None,
    run_contract_version: str | None,
) -> V12EpisodeResult:
    """执行一次显式 timing 回合（S5）：准备→延迟首响应→发球→受检执行→证据。"""
    # 延迟导入避免 execution ↔ runner/assembly 的模块级循环。
    from src.ilqt.episode_runner import EpisodeRunner

    _validate_timed_options(
        config,
        timing=timing,
        dump_trajectory=dump_trajectory,
        physics_override=physics_override,
        evaluation_protocol=evaluation_protocol,
        always_collision=always_collision,
        ball_speed_perturb_pct=ball_speed_perturb_pct,
        fixed_direction=fixed_direction,
        hit_direction=hit_direction,
        limits_config=limits_config,
        max_tcp=max_tcp,
        terminal_exempt_steps=terminal_exempt_steps,
        dq_max_fraction=dq_max_fraction,
    )
    assert evaluation_protocol is not None  # _validate_timed_options 已保证
    # R1-09：timed 回合与旧路径共用同一个目标/执行证据记录器，占位/计划尝试
    # 与逐执行 begin/complete 都由该记录器承载（8 产物不得为空）。
    if objective_evidence is None:
        objective_evidence = _create_objective_evidence()
    t_start = time.perf_counter()
    world = prepare_episode_world(
        config,
        always_collision=always_collision,
        ball_speed_perturb_pct=ball_speed_perturb_pct,
        fixed_direction=fixed_direction,
        hit_direction=hit_direction,
        limits_config=limits_config,
        max_tcp=max_tcp,
        terminal_exempt_steps=terminal_exempt_steps,
        dq_max_fraction=dq_max_fraction,
        ball_initial_state=ball_initial_state,
        physics_override=None,
        robot_builder=robot_builder,
    )
    observation_steps = int(evaluation_protocol.total_steps)
    # S2/A2：显式执行上限时 timed 主段截止取 min(B,T)，否则保持旧 H+F；
    # 规划期限 H 与观察窗口 T 不在本行改变（plan_deadline_step 仍传 H）。
    requested_execution_cap = resolve_requested_execution_cap(world.runtime)
    if requested_execution_cap is not None:
        main_cutoff_step = min(
            int(requested_execution_cap), observation_steps
        )
    else:
        main_cutoff_step = int(
            world.total_horizon + world.follow_through_steps
        )
    early_stop = _resolve_prepare_early_stop(deadline_monotonic, cancellation)
    if early_stop is not None:
        legacy_prep = _legacy_unreachable_preparation(world)
        result = build_early_stop_result(
            legacy_prep,
            cause=early_stop,
            safety_evidence=None,
            evaluation_skipped_reason=(
                "wall_timeout" if early_stop == "timed_out" else "cancelled"
            ),
            # S2/A2：零执行 timed 结果记录同一 min(B,T) 实际主段预算。
            main_budget=int(main_cutoff_step),
        )
        metrics: dict[str, Any] = {
            "stop_reason": early_stop,
            "served": False,
            "timed_out": early_stop == "timed_out",
            "cancelled": early_stop == "cancelled",
            "total_steps": 0,
            "safe_steps": 0,
            "unsafe": False,
            "completed_execute_calls": 0,
            "timed_control_trace": [],
            # F-02/S8：prepare 边界早退不是不可达、也未尝试恢复。
            "ball_unreachable": False,
            "recovery_attempted": False,
        }
        _ensure_timing_report_facts(metrics, result)
        _merge_timed_metrics(result, metrics)
        timing_report = _build_timing_report(
            metrics=dict(result.metrics),
            timing=timing,
            world=world,
            observation_steps=observation_steps,
            main_cutoff_step=main_cutoff_step,
            wall_time_s=time.perf_counter() - t_start,
        )
        return replace(result, timing_report=timing_report)

    timed_assembly = assemble_timed_world(
        world, sim_component_cls=sim_component_cls
    )
    runner = EpisodeRunner(
        # timed 模式下候选控制器由首响应准备链构造，执行端不持有控制器对象；
        # 首响应被接纳后经 install_initial_hitting_tube 交付初始候选窗口数据。
        # 构造期显式传 None 是规范 §3.2 允许的唯一入口。
        mpc=None,  # type: ignore[arg-type]
        perception=timed_assembly.perception,
        safety=timed_assembly.safety,
        executor=timed_assembly.sim_component,
        post_exec_hooks=list(post_exec_hooks),
        objective_evidence=objective_evidence,
    )

    # R1-06/D-002：评价协议必须真实生效——timed 相位不以真实窗口倒计时作
    # 豁免预算，但安全器仍需协议 k_hit 事实；它必须严格大于终段豁免步数，
    # 否则协议约束与执行语义矛盾，直接拒绝（不改 RobotLimits/阈值）。
    if evaluation_protocol is not None:
        protocol_k_hit = getattr(evaluation_protocol, "k_hit_remaining", None)
        if protocol_k_hit is not None:
            k_hit_value = int(protocol_k_hit)
            terminal_exempt = int(world.limits.terminal_exempt_steps)
            if k_hit_value <= terminal_exempt:
                raise ValueError(
                    "评价协议 k_hit_remaining"
                    f"({k_hit_value}) 必须大于 terminal_exempt_steps"
                    f"({terminal_exempt})，timed 回合禁止终段豁免"
                )
            timed_assembly.safety.k_hit_remaining = k_hit_value
    timed_controller_factory = lambda w, tgt: _default_timed_controller_factory(
        w,
        tgt,
        timing=timing,
        execution_safety=timed_assembly.execution_safety,
        mpc_controller_cls=mpc_controller_cls,
        objective_evidence=objective_evidence,
    )
    timed_perception_mode = getattr(timed_assembly, "obs_gate", None) is not None
    response_kwargs: dict[str, Any]
    if timed_perception_mode:
        # 感知模式：首响应等首个合法完整估计就绪后再构造（一次性工厂），
        # 目标/首请求/执行初态共用同一份 BallEstimate；D0 从真正就绪时刻
        # 起算，发球/主段/观察截止仍按原固定时间合同。
        def _first_response_factory(
            estimate: Any,
            arm_state: np.ndarray,
            physical_step: int,
            runtime_s: float,
        ) -> Any:
            """用首个完整估计构造首响应（timed 感知模式一次性工厂）。

            Args:
                estimate: 首个合法完整球估计快照。
                arm_state: 触发时刻的真实臂状态。
                physical_step: 触发时刻已完成的发球后物理步数 n。
                runtime_s: 触发时刻的虚拟运行时刻（发球后 ``L+n*dt``）。

            Returns:
                带 timing 的 :class:`InitialResponse`。
            """
            return prepare_initial_response(
                world,
                controller_factory=timed_controller_factory,
                delay_s=timing.first_response_delay_s,
                start_runtime_s=float(runtime_s),
                arm_state=arm_state,
                ball_estimate=estimate,
                origin_step=int(physical_step),
            )

        response: Any | None = None
        response_kwargs = {
            "first_response_factory": _first_response_factory,
        }
    else:
        response = prepare_initial_response(
            world,
            controller_factory=timed_controller_factory,
            delay_s=timing.first_response_delay_s,
            start_runtime_s=0.0,
            # R1-01：规划输入、执行器 live 球态与 history 首帧必须同源——
            # 使用 World 阶段真实安装并记录的 p0_real/v0_real，而不是名义
            # p0/v0（球速扰动时二者不同）。
            ball_pos=world.p0_real,
            ball_vel=world.v0_real,
        )
        response_kwargs = {"response": response}
    dt = float(world.dt)
    metrics = runner.run_timed(
        **response_kwargs,
        timing=timing,
        serve_runtime_s=timing.prepare_wait_s,
        observation_steps=observation_steps,
        main_cutoff_step=main_cutoff_step,
        dt=dt,
        max_steps=observation_steps,
        plan_deadline_step=int(world.total_horizon),
        deadline_monotonic=deadline_monotonic,
        cancellation=cancellation,
    )
    wall_time_s = time.perf_counter() - t_start
    served = bool(metrics.get("served", False))
    package = getattr(runner, "_timed_released_package", None)
    target = getattr(package, "target", None)
    mpc = getattr(runner, "_mpc", None)
    # 注意：此处必须跳过旧路径的第二次 ``bundle.reset()``。timed 分支的安全
    # 观察证据以 live ``data.time`` 为权威物理步来源（严格时间合同），运行
    # 结束后若复位世界时钟，会把已执行 500 步的权威值归零并被判
    # sample_count_mismatch；恢复保持与结果构造都不依赖本次复位。
    if target is not None:
        prep = compose_episode_preparation(world, target, reset_env=False)
    else:
        prep = _legacy_unreachable_preparation(world)
    final_state: np.ndarray | None = None
    served_with_target = bool(
        served
        and mpc is not None
        and target is not None
        and target.hit_info is not None
    )
    assembly: Any = None
    eval_assembly: Any = None
    recovery: RecoveryOutcome
    if served_with_target:
        assembly = _build_timed_episode_assembly(
            world=world,
            timed_assembly=timed_assembly,
            runner=runner,
            mpc=mpc,
            objective_evidence=objective_evidence,
        )
        stop_reason = str(metrics.get("stop_reason") or "")
        # R2-04/R2-11：只有控制器到达规划终态（mpc_done）才进入既有
        # 正常完成恢复；观察窗口步数耗尽（max_steps）或策略/执行停止
        # 都不是正常完成，不得再借恢复段伪装成功。
        metrics["planning_stop_reason"] = stop_reason or None
        normal_completion = (
            stop_reason == "mpc_done"
            and not bool(metrics.get("unsafe", False))
            and not bool(metrics.get("timed_out", False))
            and not bool(metrics.get("cancelled", False))
        )
        total_steps = int(metrics.get("total_steps", 0))
        if normal_completion:
            recovery = run_recovery_hold(
                prep=prep,
                assembly=assembly,
                protocol=evaluation_protocol,
                run_metrics=metrics,
                start_step=total_steps,
                deadline_monotonic=deadline_monotonic,
                cancellation=cancellation,
                step_contract="timed_braking",
                objective_evidence=objective_evidence,
                post_exec_hooks=post_exec_hooks,
            )
        else:
            # R2-04：策略停止/规划失败/执行停止不得伪造 ``failed=True``
            # 的恢复结果；恢复段未执行是独立状态，由 timed_stop/recovery
            # 分栏记录真实停止来源，原评价仍照常采集。
            recovery = RecoveryOutcome(
                start_step=total_steps,
                end_step=total_steps,
                steps=0,
                failed=False,
                failure_reason=None,
            )
        _merge_timed_recovery_metrics(
            metrics,
            recovery=recovery,
            observation_steps=observation_steps,
            dt=dt,
        )
        # F-01/S8：恢复段安全失败进入原结果归一的桥接已下沉到 merge；
        # 是否尝试恢复按实际调用记录。
        metrics["recovery_attempted"] = bool(normal_completion)
        eval_assembly = assembly
    else:
        metrics = dict(metrics)
        # R3-02：不可达/错误按真实计算终态归一，不因早退构造器一律
        # 写 ok/completed/ball_unreachable；只有真实 unreachable 才标来球
        # 不可达，规划错误（含 Target 准备异常）保留 planner_error。
        # F-02/S8/R2-02：所有 timed 早退分支都必须显式给出真实不可达事实。
        _delivery = metrics.get("timing_first_response_delivery")
        _released = bool(
            isinstance(_delivery, Mapping) and _delivery.get("released")
        )
        _outcome = (
            str(_delivery.get("release_outcome") or "")
            if isinstance(_delivery, Mapping)
            else ""
        )
        metrics["ball_unreachable"] = bool(
            (served and str(metrics.get("stop_reason")) == "unreachable")
            or (not served and _released and _outcome == "unreachable")
        )
        metrics.setdefault("planning_stop_reason", metrics.get("stop_reason"))
        metrics["recovery_attempted"] = False
        total_steps = int(metrics.get("total_steps", 0) or 0)
        recovery = RecoveryOutcome(
            start_step=total_steps,
            end_step=total_steps,
            steps=0,
            failed=False,
            failure_reason=None,
        )
        if served:
            # R1-08/R2-04：served 但无可执行目标时，保留真实等待/制动
            # 执行事实与失败来源；评价仍按同一尾部归一。
            metrics.setdefault("timed_evidence_source", "served_runtime")
            eval_assembly = types.SimpleNamespace(
                sim_component=timed_assembly.sim_component,
                safety=timed_assembly.safety,
                contact_observer=getattr(
                    timed_assembly, "contact_observer", None
                ),
                contact_face_geom_name=getattr(
                    timed_assembly, "contact_face_geom_name", None
                ),
            )
        else:
            metrics.setdefault("timed_evaluation_skipped_reason", "never_served")
    # C3：两条 served 分支共用一次安全归一、采样权威同步与评价采集。
    safety_evidence: Any | None = None
    evaluation: Any | None = None
    evaluation_evidence: Any | None = None
    if eval_assembly is not None:
        _, safety_evidence = _finalize_phase_safety(
            eval_assembly, metrics, recovery
        )
        # R3-04.1：采样完整性以恢复后最终原安全证据为准，不得沿用恢复前
        # runner 的中间值；该事实与 observation_complete 分栏。
        if isinstance(safety_evidence, Mapping):
            final_sampling = safety_evidence.get("sampling_complete")
            if isinstance(final_sampling, bool):
                metrics["sampling_complete"] = final_sampling
        if not bool(metrics.get("timed_out", False)) and not bool(
            metrics.get("cancelled", False)
        ):
            # R3-02：评分异常必须按 assessment 原合同向上传播（不得吞成
            # status=ok）；超时/取消仍不采集（真实未执行事实）。
            evaluation_evidence = evidence_module.capture_evaluation_evidence(
                prep=prep,
                assembly=eval_assembly,
                run_metrics=metrics,
                recovery=recovery,
                wall_time_s=wall_time_s,
                safety_evidence=safety_evidence,
                face_geom_name=getattr(
                    eval_assembly, "contact_face_geom_name", None
                ),
            )
            evaluation = scoring_module.evaluate_evidence(
                evaluation_evidence,
                evaluation_protocol,
                evaluation_contract_version=run_contract_version,
            )
        else:
            metrics["timed_evaluation_skipped_reason"] = (
                "wall_timeout"
                if bool(metrics.get("timed_out", False))
                else "cancelled"
            )
    # R1-02/R2-03：采样完整性已在评价采集前由最终安全证据同步一次；
    # 接触三态在此消费最终 metrics 一次生成，结果层与报告层只读。
    _export_timed_contact_facts(metrics, evaluation=evaluation)
    if served_with_target:
        final_state = np.asarray(
            timed_assembly.sim_component.get_arm_state(), dtype=float
        ).copy()
        result = build_result(
            prep=prep,
            assembly=assembly,
            run_metrics=metrics,
            x_current=final_state,
            t_total_start=t_start,
            t_mpc_end=time.perf_counter(),
            post_hit_steps=0,
            post_hit_skipped_reason="evaluation_protocol",
            dump_trajectory=None,
            evaluation=evaluation,
            physics_snapshot=world.physics_snapshot,
            evaluation_evidence=evaluation_evidence,
            safety_evidence=safety_evidence,
            objective_evidence=_objective_evidence_snapshot(objective_evidence),
            # S2/A2：timed 实际主段预算与 runner 截止同源（min(B,T)）。
            main_budget=int(main_cutoff_step),
        )
    else:
        result = build_unreachable_result(
            prep,
            evaluation=evaluation,
            physics_snapshot=world.physics_snapshot,
            evaluation_evidence=evaluation_evidence,
            safety_evidence=safety_evidence,
            objective_evidence=_objective_evidence_snapshot(objective_evidence),
            # R3-02：把真实运行终态透传给不可达结果层归一。
            run_metrics=metrics,
            # S2/A2：不可达 timed 结果同样记录实际主段预算。
            main_budget=int(main_cutoff_step),
        )
        # R1-02：真实不可达事实必须进入最终 metrics（结果层的
        # ``unreachable`` 只表达“未进入主段”，不区分目标不可达/规划错误）。
        if "ball_unreachable" not in result.metrics:
            result.metrics["ball_unreachable"] = bool(
                metrics.get("ball_unreachable")
            )
        # R1-08：终态不可达也不得丢弃已真实执行的 WAIT/制动轨迹。
        result = _attach_timed_execution_trajectories(
            result,
            sim_component=timed_assembly.sim_component,
            serve_runtime_s=(
                float(metrics["serve_runtime_s"])
                if metrics.get("serve_runtime_s") is not None
                else 0.0
            ),
            dt=float(world.dt),
        )

    # R1-08：无论是否构造评价，都保留真实执行器末状态/球态/停止来源；
    # 不可达终态不得丢弃已执行的 WAIT/制动轨迹（trace 已由 runner 记录）。
    metrics = dict(metrics)
    metrics.setdefault(
        "timed_evidence_source",
        "served_runtime" if served else "pre_serve",
    )
    if final_state is None:
        try:
            final_state = np.asarray(
                timed_assembly.sim_component.get_arm_state(), dtype=float
            ).copy()
        except Exception:  # pragma: no cover - 执行器异常时保留既有事实
            logger.exception("读取 timed 终态手臂状态失败，保留既有证据")
    if final_state is not None:
        metrics.setdefault(
            "timed_final_state",
            np.asarray(final_state, dtype=float).tolist(),
        )
        metrics.setdefault(
            "timed_evidence_source", "served_runtime" if served else "pre_serve"
        )
    # C3：回合结束只归并一次——规范请求记录/评价随最终 metrics 进入报告；
    # 证据投影只补证据键，不覆盖 build_result 已归一终态。
    _ensure_timing_report_facts(metrics, result)
    _merge_timed_metrics(result, metrics)
    report = _build_timing_report(
        metrics=dict(result.metrics),
        timing=timing,
        world=world,
        observation_steps=observation_steps,
        main_cutoff_step=main_cutoff_step,
        wall_time_s=wall_time_s,
    )
    # V12EpisodeResult 为冻结 dataclass：timing_report 通过 replace 写入，
    # 保持旧字段顺序与旧产物键集不变。
    return replace(result, timing_report=report)
