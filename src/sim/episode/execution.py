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

import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.mpc_controller import MPCController
from src.ilqt.run_control import cancellation_requested, deadline_reached
from src.sim.configuration.types import ResolvedV12Config
from src.sim.episode.assembly import (
    EpisodeAssembly,
    assemble_episode,
    build_episode_contact_observer,
)
from src.sim.episode.assessment import evidence as evidence_module
from src.sim.episode.assessment import scoring as scoring_module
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
from src.sim.episode.preparation import prepare_episode
from src.sim.episode.results import (
    _aggregate_safety_stop_count,
    build_early_stop_result,
    build_result,
    build_unreachable_result,
)
from src.sim.episode.types import V12EpisodeResult
from src.sim.episode_runtime import UNSET, UnsetType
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
            # S11/C-002 + R1-08：恢复段命中 deadline 时把事实回写到 run_metrics，
            # 结果层/上层监督看到同一份 timed_out；随后跳过恢复后证据/评分
            # （评价口径不成立），但仍固化已发生安全证据。
            recovery_failure_reason = getattr(recovery, "failure_reason", None)
            if (
                bool(getattr(recovery, "failed", False))
                and recovery_failure_reason == RECOVERY_TIMED_OUT_REASON
            ):
                timed_out = True
                if isinstance(run_metrics, dict):
                    run_metrics["timed_out"] = True
            # R2-05：恢复段因协作取消而失败时，把取消事实回写到同一份
            # run_metrics（评价口径不成立，交由结果层记录 cancelled/error）。
            elif (
                bool(getattr(recovery, "failed", False))
                and recovery_failure_reason == _RECOVERY_CANCELLED_REASON
            ):
                cancelled = True
                if isinstance(run_metrics, dict):
                    run_metrics["cancelled"] = True
            # S3/S5：recovery 期间观测到的安全停止也要让结果层判 failed；runner
            # 不覆盖已有原因（首个停止原因优先），这里只在空缺时补写。
            recovery_stop = getattr(recovery, "safety_stop_reason", None)
            if (
                bool(getattr(recovery, "failed", False))
                and recovery_stop is not None
                and run_metrics.get("execution_stop_reason") is None
            ):
                run_metrics["execution_stop_reason"] = str(recovery_stop)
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


def run_v12_episode_impl(
    config: ResolvedV12Config,
    *,
    dump_trajectory: Path | None = None,
    first_plan_flight: bool | UnsetType = UNSET,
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
) -> V12EpisodeResult:
    """执行一次 V12 共享闭环回合（阶段编排版）。

    参数与 :func:`src.sim.v12_episode.run_v12_episode` 完全一致；额外的
    ``robot_builder`` / ``mpc_controller_cls`` / ``sim_component_cls`` 是
    facade 注入点，用于让旧路径上的 monkeypatch 仍然生效（调用时读取模块
    属性，而不是绑定本模块的 import）。

    Args:
        config: 解析后的唯一配置来源。
        dump_trajectory: 轨迹 npz 落盘路径（None 不记录/不落盘）。
        first_plan_flight: 首个规划期间是否让球飞行。评价协议下解析为 True
            会被拒绝（见 Raises），无评价协议时行为完全保留。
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

    Returns:
        :class:`V12EpisodeResult`。

    Raises:
        TypeError: 传入的配置不是 :class:`ResolvedV12Config`。
        ValueError: 机器人/配置组合不受支持，固定击打方向非法，评价协议下
            ``first_plan_flight`` 解析为 True（评价口径不支持首个规划期间飞球，
            在组装/MPC/恢复/评价之前拒绝）；评价协议 ``k_hit_remaining`` 不大于
            终段豁免步数（D-002，评价全程禁止终段豁免）；或环境变量
            ``R1D_EVALUATION_CONTRACT_VERSION`` 取值不在支持白名单内。
    """
    if not isinstance(config, ResolvedV12Config):
        raise TypeError(
            "run_v12_episode 只接受 ResolvedV12Config（请用 "
            "resolve_v12_config 解析），收到 "
            f"{type(config).__name__}"
        )

    # B5/S12：评价路径的评分合同版本在 prepare 之前确定（环境变量显式覆盖
    # 优先，未设置默认 v3）；非法版本必须尽早失败，不留下半初始化执行状态。
    # R1-07：评分合同版本是机器人作用域事实（RM65 → legacy_v1；R1D → 默认
    # v3，环境变量仅对 R1D 可覆盖），必须在 prepare 之前解析并尽早失败。
    run_contract_version = (
        _resolve_run_contract_version(
            evaluation_protocol,
            # 兼容测试/旧入口用 object.__new__ 构造的局部配置 stub；
            # 真实 ResolvedV12Config 始终带 robot_id。
            robot_id=getattr(config, "robot_id", None),
        )
        if evaluation_protocol is not None
        else None
    )

    # S11/C-002：软 deadline（显式参数或 worker 环境变量注入）一次性折算为
    # 绝对 monotonic 时刻，覆盖 prepare/assemble/runner 的墙钟。
    deadline_monotonic = _resolve_deadline_monotonic(soft_deadline_s)

    # B3/T8：未显式传入记录器时创建本回合实例；目标证据模块未就绪时为
    # None（不阻塞、不改变旧调用语义）。
    if objective_evidence is None:
        objective_evidence = _create_objective_evidence()

    try:
        prep = prepare_episode(
            config,
            first_plan_flight=first_plan_flight,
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
    except BaseException as exc:
        # R1-E7：准备阶段失败（如缺 reference 输入导致 FileNotFoundError）在
        # 形成任何 plan 前抛出，同样要留下独立 failed attempt 供审计；该记录
        # 只作为次级职责，原异常对象/traceback 与既有退出语义保持不变。
        _record_prepare_failure_attempt(objective_evidence, config, exc)
        raise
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
        )
    # 评价协议不支持“首个规划期间让球飞行”：评价与恢复从规划完成后的真实球状态
    # 起算，飞球会挪动起算点且没有对应的预算/恢复口径。拒绝必须发生在这里——
    # 组装、MPC start、Runner、advance_ball、恢复和评价之前，且先于不可达早退，
    # 避免留下半初始化的执行状态；无评价协议时该参数行为完全保留。
    if evaluation_protocol is not None and prep.first_plan_flight_value:
        raise ValueError("evaluation_protocol 不支持 first_plan_flight=True")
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
        )

    assembly: EpisodeAssembly = assemble_episode(
        prep,
        mpc_controller_cls=mpc_controller_cls,
        sim_component_cls=sim_component_cls,
        dump_trajectory=dump_trajectory,
        post_exec_hooks=post_exec_hooks,
        # B3/T8：同一证据记录器交给 MPC（目标生效点/消费）与 runner（执行
        # 调用 started/completed/raised）。
        objective_evidence=objective_evidence,
    )

    # ── 9. 运行回合（旧 L984-998）──────────────────────────────────────
    if evaluation_protocol is not None:
        # 评价模式：显式禁用终段豁免（不改 MPC 内部 _k_hit）；主段预算沿用
        # 准备阶段已算好的 total_steps = total_horizon + follow_through_steps，
        # 只与协议总步数取较小者。不能把主段扩成协议总步数：禁用随挥时真实
        # MPC 在规划时域结束后只会走 fallback，扩预算会让它一直 fallback 到
        # 总预算耗尽（E0/F01）；剩余预算由 run_recovery_hold 填到协议总步数。
        # D-002：评价协议必须真实生效——``k_hit_remaining`` 不再被 ``99``
        # 硬编码下限静默掩盖；评价全程禁止终段豁免，因此它必须严格大于准备
        # 阶段的终段豁免步数，否则协议约束与执行语义互相矛盾，直接拒绝。
        k_hit = int(evaluation_protocol.k_hit_remaining)
        terminal_exempt = int(prep.limits.terminal_exempt_steps)
        if k_hit <= terminal_exempt:
            raise ValueError(
                "评价协议 k_hit_remaining"
                f"({k_hit}) 必须大于 terminal_exempt_steps"
                f"({terminal_exempt})，评价全程禁止终段豁免"
            )
        assembly.safety.k_hit_remaining = k_hit
        max_steps = min(
            int(prep.total_steps), int(evaluation_protocol.total_steps)
        )
    else:
        max_steps = int(prep.total_steps)
    # T5：把本回合真正生效的主段预算写入装配的有限恢复窗口状态；主段 hook
    # 每步据此生成剩余的 main+post_hit 预算（不在组件层复制 270/20 常量）。
    window_state = getattr(assembly, "recovery_window_state", None)
    if isinstance(window_state, dict):
        window_state["max_steps"] = int(max_steps)
    t_total_start = time.perf_counter()
    # R2-05：取消令牌只在显式提供时透传，避免改变既有调用参数快照；
    # runner 内部的协作边界由 run_control 原语统一判定。
    runner_kwargs: dict[str, Any] = {}
    if cancellation is not None:
        runner_kwargs["cancellation"] = cancellation
    run_metrics = assembly.runner.run(
        max_steps=max_steps,
        first_plan_flight=prep.first_plan_flight_value,
        deadline_monotonic=deadline_monotonic,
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
    )
