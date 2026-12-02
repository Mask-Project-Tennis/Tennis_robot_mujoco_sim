"""恢复保持段实现（从 ``src.sim.episode.evaluation`` 原样搬出）。

E1 拆分（S3）把评价相关实现按关注点拆到 :mod:`src.sim.episode.assessment`：

- :mod:`src.sim.episode.assessment.records`：冻结记录类型（``RecoveryOutcome``
  在此唯一定义）；
- :mod:`src.sim.episode.assessment.scoring`：纯评分与协议门禁
  （``_require_evaluation_protocol`` 唯一定义）；
- :mod:`src.sim.episode.assessment.evidence`：证据采集与组合入口；
- 本模块：恢复保持控制生成与恢复保持步进（``_hold_control`` /
  ``run_recovery_hold``），逐行保持父实现逻辑与日志文本。

依赖方向为 ``recovery → records/scoring``（借用门禁），不 import
evidence/execution/preparation/assembly；除历史 logger 名外不产生副作用。
导入本模块会加载 ``mujoco``（力矩模式前馈需要 ``mj_rne``），与父
``evaluation.py`` 顶层 ``import mujoco`` 的副作用等级一致。

logger 使用历史兼容名 ``src.sim.episode.evaluation``：父实现在该 logger 下
记录恢复段日志，既有测试通过
``caplog.set_level(..., logger="src.sim.episode.evaluation")`` 捕获；迁移
实现模块后必须保持同一底层 logger 才能不破坏该契约，因此日志文本也逐字保留。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, MutableMapping
from typing import Any

import mujoco
import numpy as np

from src.ilqt.run_control import (
    CancellationToken,
    cancellation_requested,
    deadline_reached,
)
from src.sim.episode.assessment.records import RecoveryOutcome
from src.sim.episode.assessment.scoring import _require_evaluation_protocol
from src.sim.episode.evaluation_protocol import EvaluationProtocol

_LOGGER: logging.Logger = logging.getLogger("src.sim.episode.evaluation")
"""历史兼容 logger（父 evaluation.py 的 logger 名，日志文本逐字保留）。"""

logger: logging.Logger = _LOGGER
"""搬运段内 ``logger.exception`` 使用的模块级别名（与 ``_LOGGER`` 同一对象）。"""

RECOVERY_TIMED_OUT_REASON: str = "timed_out"
"""恢复保持段命中绝对软 deadline 时的固定失败原因（R1-08）。

``RecoveryOutcome`` 是冻结记录契约（字段集合被既有测试锁死），因此超时事实
用固定 ``failure_reason`` 表达，而不是新增 dataclass 字段；编排层据此把
``run_metrics["timed_out"]`` 置为 True 并跳过恢复后证据/评分。
"""

RECOVERY_CANCELLED_REASON: str = "cancelled"
"""恢复保持段被协作取消时的固定失败原因（R2-05）。

与超时同理，``RecoveryOutcome`` 字段冻结，取消事实用固定 ``failure_reason``
表达；编排层（``execution.run_v12_episode_impl``）据此把
``run_metrics["cancelled"]`` 置为 True 并跳过恢复后证据/评分。
"""

_TIMEOUT_STOP_REASON: str = "timeout"
"""阶段终态回写的规范化停止原因（与 ``results.TIMED_OUT_STOP_REASON`` 一致）。"""


def _latch_terminal_fact(
    run_metrics: Mapping[str, Any], *, cancelled: bool
) -> None:
    """把恢复段终态事实（超时/取消）写回运行指标（R2-04/R2-05）。

    ``run_metrics`` 正常为 runner 返回的可变 dict；只读映射替身无法回写时仅
    记录警告，不得静默丢弃终态事实。写入 ``stop_reason`` 是为了让旧结果层
    ``_resolve_failure_reason`` 也能得到一致结论（``timeout``/``cancelled``）。

    Args:
        run_metrics: 主控制段指标映射（可变时写入）。
        cancelled: True 写 ``cancelled`` 事实，False 写 ``timed_out`` 事实。
    """
    if not isinstance(run_metrics, MutableMapping):
        logger.warning(
            "run_metrics 不可写，无法记录 recovery 阶段 %s 事实",
            "cancelled" if cancelled else "timed_out",
        )
        return
    if cancelled:
        run_metrics["cancelled"] = True
        run_metrics["stop_reason"] = RECOVERY_CANCELLED_REASON
    else:
        run_metrics["timed_out"] = True
        run_metrics["stop_reason"] = _TIMEOUT_STOP_REASON


def _terminal_fact(
    deadline_monotonic: float | None,
    clock: Callable[[], float],
    cancellation: CancellationToken | None,
) -> str | None:
    """返回当前协作边界的终态事实；取消优先于超时（R2-04/R2-05）。

    Args:
        deadline_monotonic: 绝对 monotonic 截止时刻；None 表示不设期限。
        clock: 单调时钟（默认 ``time.monotonic``，测试可注入）。
        cancellation: 取消令牌；None 表示不接收取消信号。

    Returns:
        ``"cancelled"`` / ``"timed_out"`` / ``None``。
    """
    if cancellation_requested(cancellation):
        return "cancelled"
    if deadline_reached(deadline_monotonic, clock=clock):
        return "timed_out"
    return None


def _terminal_outcome(
    start: int,
    end: int,
    steps: int,
    *,
    fact: str,
) -> RecoveryOutcome:
    """构造恢复段终态失败结果（取消/超时均为固定原因，不新增字段）。

    Args:
        start: 恢复起始步。
        end: 已完成的真实结束步。
        steps: 真实完成步数。
        fact: ``"cancelled"`` 或 ``"timed_out"``。

    Returns:
        对应固定 ``failure_reason`` 的 ``failed=True`` 结果；超时/取消都不是
        安全停止，``safety_stop_reason`` 保持 None。
    """
    failure_reason = (
        RECOVERY_CANCELLED_REASON
        if fact == "cancelled"
        else RECOVERY_TIMED_OUT_REASON
    )
    return RecoveryOutcome(
        start_step=start,
        end_step=end,
        steps=steps,
        failed=True,
        failure_reason=failure_reason,
    )


def _require_active_dof_indices(
    prep: Any,
    *,
    model: Any,
    nu: int,
) -> np.ndarray:
    """读取并校验恢复保持前馈使用的主动关节 dof 地址。

    地址是冻结在 ``bundle.active_dof_indices`` 上的绑定事实（PT-R1-01）：
    torque 评价模式的 ``mj_rne`` 偏置必须按该地址索引，禁止 ``[:nu]``
    前缀切片（R1D 执行模型球自由关节 dof 0..5 在前）。缺失时明确报错，
    不得静默前缀回退。

    Args:
        prep: ``EpisodePreparation``（提供 bundle 冻结事实）。
        model: MuJoCo 执行模型（提供 ``nv`` 范围）。
        nu: 执行环境控制维数。

    Returns:
        主动关节 dof 地址（``(nu,)`` int 数组，绑定顺序）。

    Raises:
        ValueError: bundle 未提供地址、长度/重复/范围不合法。
    """
    active_dof_indices = getattr(prep.bundle, "active_dof_indices", None)
    if active_dof_indices is None:
        raise ValueError(
            "torque 评价模式需要 bundle.active_dof_indices（冻结主动关节 "
            "dof 地址），当前 bundle 未提供"
        )
    indices = np.asarray(active_dof_indices, dtype=np.int64).reshape(-1)
    if indices.shape != (nu,):
        raise ValueError(
            f"active_dof_indices 形状必须为 ({nu},)，收到 {indices.shape}"
        )
    if np.unique(indices).size != indices.size:
        raise ValueError(f"active_dof_indices 存在重复地址：{indices.tolist()}")
    nv = int(model.nv)
    if np.any((indices < 0) | (indices >= nv)):
        raise ValueError(
            f"active_dof_indices 超出执行模型 dof 范围 nv={nv}："
            f"{indices.tolist()}"
        )
    return indices


def _hold_control(
    *,
    prep: Any,
    q_ref: np.ndarray,
    arm_state: np.ndarray,
    nq: int,
    nu: int,
) -> np.ndarray:
    """按模式生成恢复保持控制（position 直接给目标角，torque 用 PD+前馈）。"""
    q = np.asarray(arm_state[:nq], dtype=np.float64)
    qdot = np.asarray(arm_state[nq:], dtype=np.float64)
    if bool(prep.is_position_mode):
        return q_ref.copy()

    hold_kp = getattr(prep.bundle, "hold_kp", None)
    hold_kd = getattr(prep.bundle, "hold_kd", None)
    if hold_kp is None or hold_kd is None:
        raise ValueError(
            "torque 评价模式需要 bundle.hold_kp/hold_kd（冻结 runtime 增益），"
            "当前 bundle 未提供"
        )
    kp = np.asarray(hold_kp, dtype=np.float64).reshape(-1)
    kd = np.asarray(hold_kd, dtype=np.float64).reshape(-1)
    if kp.shape != (nu,) or kd.shape != (nu,):
        raise ValueError(
            f"hold_kp/hold_kd 形状必须为 ({nu},)，收到 {kp.shape}/{kd.shape}"
        )

    execution = prep.execution
    model = execution.model
    data = execution.data
    active_dof_indices = _require_active_dof_indices(prep, model=model, nu=nu)
    data.qacc[:] = 0.0
    tau_bias = np.zeros(int(model.nv), dtype=np.float64)
    mujoco.mj_rne(model, data, 0, tau_bias)
    # PT-R1-01：前馈偏置按绑定主动 dof 地址取，禁止 `[:nu]` 前缀切片
    # （R1D 执行模型球自由关节 dof 0..5 在前、主动关节 dof 6..12）。
    control = (
        kp * (q_ref - q)
        - kd * qdot
        + tau_bias[active_dof_indices]
    )
    ctrl_range = np.asarray(model.actuator_ctrlrange[:nu], dtype=np.float64)
    return np.clip(control, ctrl_range[:, 0], ctrl_range[:, 1])


def run_recovery_hold(
    *,
    prep: Any,
    assembly: Any,
    protocol: EvaluationProtocol,
    run_metrics: Mapping[str, Any],
    start_step: int | None = None,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
    cancellation: CancellationToken | None = None,
) -> RecoveryOutcome:
    """在主控制正常结束后执行逐步安全过滤的恢复保持。

    门禁顺序固定为：

    1. 主段拒绝：``run_metrics["unsafe"] is True`` 或 ``stop_reason`` 不在
       ``{"mpc_done", "max_steps"}`` 中；unsafe 优先返回
       ``main_stop_unsafe``，非正常停止返回 ``main_stop_<stop_reason>``
       （原因为空时 ``main_stop_unknown``）；unsafe 是硬安全事实，先于取消；
    2. 入口即事实：``run_metrics["cancelled"] is True`` 或取消令牌已置位时
       直接返回零步 ``failed=True`` 与固定 ``RECOVERY_CANCELLED_REASON``，
       不依赖旧 ``stop_reason`` 是否被改写（R2-05）；
    3. 入口 deadline 已到期：零步 ``failed=True`` 与
       ``RECOVERY_TIMED_OUT_REASON``，并锁存 ``timed_out`` 事实（R2-04）；
    4. MPC 不可达拒绝：``assembly.mpc.ball_unreachable`` 为 True 时返回零步
       ``failed=True`` 与 ``ball_unreachable``；该判断必须位于“预算已满零步
       成功”之前，旧轻量测试替身没有 ``mpc`` 属性时按 False 处理；
    5. 总预算已满（``start >= protocol.total_steps``）：零步成功；
    6. 恢复开关关闭（``recovery_hold=False``）：``recovery_disabled`` 失败；
    7. 逐步恢复：生成控制 → ``safety.filter`` → ``sim_component.execute``，
       不得先推进物理步再检查。

    R1-08：``deadline_monotonic`` 与主控制段共用同一个**绝对**
    ``time.monotonic()`` 截止时刻；恢复循环在入口、每个物理步循环顶、
    ``_hold_control`` 后、``safety.filter`` 后与 ``execute`` 后检查，到期
    立即停止并返回 ``failed=True``、``failure_reason=RECOVERY_TIMED_OUT_REASON``
    的结果（``steps`` 为真实完成步数，不补步、不重置预算）。超时不是安全
    停止，不写 ``safety_stop_reason``。

    R2-05：``cancellation`` 令牌在每个可协作边界检查；取消返回
    ``failed=True`` 与固定 ``RECOVERY_CANCELLED_REASON``，已完成步保留。
    取消优先于超时。

    C2-01：安全失败（``safety.filter`` 拒绝或执行侧安全停止）与取消/超时
    可以在同一边界同现。此时安全原因保持主失败原因（``failure_reason``/
    ``safety_stop_reason``），独立终态事实仍锁存到 ``run_metrics`` 的
    ``cancelled``/``timed_out`` 通道，由编排层读取并跳过恢复后评价；滤波
    拒绝步不执行，执行侧安全停止步完整执行并恰记录一次，均不补步。

    恢复段 ``execute`` 抛异常时不补造步数或失败结果：记录“确认完整返回的
    execute 次数”后原异常对象重抛；异常 execute 可能已推进部分物理，真实
    物理步数未知。``_hold_control`` 异常保持 ``recovery_control_error:...``
    结构化失败（此时尚未执行）；``get_arm_state``/``safety.filter`` 异常原样
    传播。``run_metrics`` 只读主段事实，但阶段终态（超时/取消）会回写到
    ``run_metrics["timed_out"]``/``["cancelled"]`` 与 ``stop_reason``。

    Args:
        prep: ``EpisodePreparation``（提供 execution/bundle/limits）。
        assembly: ``EpisodeAssembly``（提供 safety/sim_component/mpc）。
        protocol: 评价协议。
        run_metrics: 主控制段指标（读 ``stop_reason``/``total_steps``/
            ``unsafe``/``cancelled``，可变时回写终态事实）。
        start_step: 恢复起始步；默认取 ``run_metrics["total_steps"]``。
        deadline_monotonic: 绝对 monotonic 截止时刻；None 表示不设期限。
        clock: 单调时钟注入（默认 ``time.monotonic``，测试可替换）。
        cancellation: 协作取消令牌；None 表示不接收取消信号。

    Returns:
        :class:`RecoveryOutcome`。
    """
    # 恢复执行同样只接受唯一协议对象：伪协议不得进入控制/清理路径（R1-03）。
    _require_evaluation_protocol(protocol)
    effective_clock = time.monotonic if clock is None else clock
    start = int(run_metrics.get("total_steps", 0)) if start_step is None else int(start_step)
    stop_reason = str(run_metrics.get("stop_reason") or "")
    # 门禁 1：主段 unsafe 或非正常停止拒绝；unsafe=True 优先，即使 stop_reason 正常。
    if run_metrics.get("unsafe") is True:
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason="main_stop_unsafe",
        )
    # R2-05：取消是既成事实，不依赖旧 stop_reason 是否被改写；入口直接零步失败。
    if bool(run_metrics.get("cancelled", False)) or cancellation_requested(
        cancellation
    ):
        logger.warning("恢复保持段入口已取消：返回 0 步")
        _latch_terminal_fact(run_metrics, cancelled=True)
        return _terminal_outcome(start, start, 0, fact="cancelled")
    # R2-04：入口绝对 deadline 已到期同样零步失败并锁存超时事实。
    if deadline_reached(deadline_monotonic, clock=effective_clock):
        logger.warning("恢复保持段入口命中软 deadline：返回 0 步")
        _latch_terminal_fact(run_metrics, cancelled=False)
        return _terminal_outcome(start, start, 0, fact="timed_out")
    if stop_reason not in {"mpc_done", "max_steps"}:
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason=f"main_stop_{stop_reason or 'unknown'}",
        )
    # 门禁 2：MPC 不可达拒绝先于“预算已满零步成功”；旧轻量替身无 mpc 按 False。
    assembly_mpc = getattr(assembly, "mpc", None)
    if bool(getattr(assembly_mpc, "ball_unreachable", False)):
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason="ball_unreachable",
        )
    # 门禁 3：总预算已满，无需恢复。
    if start >= int(protocol.total_steps):
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=False,
        )
    # 门禁 4：恢复开关关闭且仍有剩余预算。
    if not bool(protocol.recovery_hold):
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason="recovery_disabled",
        )

    execution = prep.execution
    sim_component = assembly.sim_component
    safety = assembly.safety
    nq = int(execution.NQ)
    nu = int(execution.NU)
    q_ref = np.asarray(execution.get_arm_state()[:nq], dtype=np.float64).copy()
    # B3/S2：恢复保持段同样由真实 ``step_full`` 物理步组成，进入循环前声明
    # ``recovery`` 相位（``begin_phase`` 幂等且只能向前；无观察器的 RM65/
    # 测试替身走宽容 no-op）。否则该段事件会被误记为上一相位，相位证据不全。
    recovery_observer = getattr(execution, "contact_observer", None)
    if recovery_observer is not None:
        begin_recovery_phase = getattr(recovery_observer, "begin_phase", None)
        if callable(begin_recovery_phase):
            begin_recovery_phase("recovery")
    steps = 0
    end = start

    for _step in range(start, int(protocol.total_steps)):
        # R1-08/R2-04/R2-05：每个物理步（控制生成/安全滤波/执行）前检查绝对
        # deadline 与取消令牌；命中立即返回真实已完成步数，不重置预算、不补步。
        fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
        if fact is not None:
            logger.warning(
                "恢复保持段在第 %d 步前命中 %s，提前返回",
                steps,
                "取消" if fact == "cancelled" else "软 deadline",
            )
            _latch_terminal_fact(run_metrics, cancelled=(fact == "cancelled"))
            return _terminal_outcome(start, end, steps, fact=fact)
        arm_state = np.asarray(execution.get_arm_state(), dtype=np.float64)
        try:
            control = _hold_control(
                prep=prep,
                q_ref=q_ref,
                arm_state=arm_state,
                nq=nq,
                nu=nu,
            )
        except Exception as exc:
            logger.exception("恢复保持控制生成失败")
            return RecoveryOutcome(
                start_step=start,
                end_step=end,
                steps=steps,
                failed=True,
                failure_reason=f"recovery_control_error:{type(exc).__name__}:{exc}",
            )
        # R2-04/R2-05：控制生成是慢协作边界，返回后立即补查终态事实；
        # 命中时尚未 filter/execute，因此不新增普通步。
        fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
        if fact is not None:
            logger.warning(
                "恢复保持段控制生成后命中 %s，停止新增步",
                "取消" if fact == "cancelled" else "软 deadline",
            )
            _latch_terminal_fact(run_metrics, cancelled=(fact == "cancelled"))
            return _terminal_outcome(start, end, steps, fact=fact)

        # T5/I3：恢复保持段同样向真实安全滤波提供本步有限恢复窗口；
        # 主段预算已结束（remaining_main=0），剩余恢复步作为尾段预算。
        # 窗口构造由 assembly 提供（本模块不反向依赖具体安全实现）。
        set_window = getattr(assembly, "set_recovery_window", None)
        if callable(set_window):
            set_window(
                physical_step=int(_step),
                remaining_main_steps=0,
                remaining_post_hit_steps=max(
                    0, int(protocol.total_steps) - int(_step)
                ),
            )
        safe_u, is_safe = safety.filter(control, arm_state)
        if not is_safe:
            reason = getattr(safety, "last_stop_reason", None) or "safety_filter_stop"
            # C2-01：安全滤波拒绝与取消/超时可以在同一边界同现。拒绝步没有
            # 执行（不多算物理步），但协作终态事实必须写入既有 run_metrics
            # 通道，由编排层读取后跳过恢复后评价；安全原因仍是主失败原因。
            fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
            if fact is not None:
                logger.warning(
                    "恢复保持段安全滤波拒绝与 %s 同现，保留独立终态事实"
                    "（拒绝步未执行）",
                    "取消" if fact == "cancelled" else "软 deadline",
                )
                _latch_terminal_fact(
                    run_metrics, cancelled=(fact == "cancelled")
                )
            return RecoveryOutcome(
                start_step=start,
                end_step=end,
                steps=steps,
                failed=True,
                failure_reason=reason,
                safety_stop_reason=reason,
            )
        # R2-04/R2-05：安全滤波也是慢协作边界，返回后立即补查终态事实；
        # 命中时不再 execute，该步不计入真实完成步数。
        fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
        if fact is not None:
            logger.warning(
                "恢复保持段安全滤波后命中 %s，不再执行物理步",
                "取消" if fact == "cancelled" else "软 deadline",
            )
            _latch_terminal_fact(run_metrics, cancelled=(fact == "cancelled"))
            return _terminal_outcome(start, end, steps, fact=fact)
        try:
            sim_component.execute(safe_u)
        except Exception:
            # 恢复段 ``steps`` 只在 execute 完整返回后递增，因此它就是
            # “确认完整返回的 execute 次数”；异常 execute 可能已推进部分物理。
            logger.exception(
                "恢复保持物理步异常：确认完整返回的 execute 次数=%d；"
                "异常 execute 可能已推进部分物理，真实物理步数未知，"
                "不足以证明该次物理零步",
                steps,
            )
            raise
        steps += 1
        end += 1
        # S4：execute 内部真实物理步可能观测到禁止接触（或观察器故障）并
        # 锁存停止原因；该步已完整执行，因此先完成计数，再停止恢复段。
        # 旧 executor/测试替身没有该属性（getattr → None），路径不变。
        execution_stop = getattr(sim_component, "execution_stop_reason", None)
        if execution_stop is not None:
            reason = str(execution_stop)
            # C2-01：该物理步已完整执行并计数（恰记录一次）；若同一边界同时
            # 发生取消/超时，独立终态事实仍须锁存到既有 run_metrics 通道，
            # 由编排层读取后跳过恢复后评价。安全原因保持主失败原因。
            fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
            if fact is not None:
                logger.warning(
                    "恢复保持步 %d 安全停止与 %s 同现，保留独立终态事实"
                    "（该物理步已完整执行并计数）",
                    steps,
                    "取消" if fact == "cancelled" else "软 deadline",
                )
                _latch_terminal_fact(
                    run_metrics, cancelled=(fact == "cancelled")
                )
            logger.warning(
                "恢复保持步 %d 观测到安全停止原因 %s，停止恢复段",
                steps,
                reason,
            )
            return RecoveryOutcome(
                start_step=start,
                end_step=end,
                steps=steps,
                failed=True,
                failure_reason=reason,
                safety_stop_reason=reason,
            )
        # R2-04/R2-05：本次物理步已完整返回并计数，立即在返回边界补查终态
        # 事实——末步返回时恰好到期/取消也必须锁存，不能等下一轮循环头。
        fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
        if fact is not None:
            logger.warning(
                "恢复保持段完成 %d 步后命中 %s，提前返回",
                steps,
                "取消" if fact == "cancelled" else "软 deadline",
            )
            _latch_terminal_fact(run_metrics, cancelled=(fact == "cancelled"))
            return _terminal_outcome(start, end, steps, fact=fact)

    return RecoveryOutcome(
        start_step=start,
        end_step=end,
        steps=steps,
        failed=False,
    )
