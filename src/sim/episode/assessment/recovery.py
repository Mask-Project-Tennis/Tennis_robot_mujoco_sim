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
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Any

import mujoco
import numpy as np

from src.ilqt.run_control import (
    CancellationToken,
    cancellation_requested,
    deadline_reached,
)
from src.ilqt.step_context import StepContext
from src.sim.episode.assessment.records import RecoveryOutcome
from src.sim.episode.assessment.scoring import _require_evaluation_protocol


def _record_recovery_facts(
    run_metrics: Mapping[str, Any],
    *,
    start: int,
    end: int,
    steps: int,
    executed_steps: Sequence[int],
    safe_steps: int,
    failed: bool,
    failure_reason: str | None,
    safety_stop_reason: str | None,
    terminal_fact: str | None,
) -> None:
    """把恢复段逐步事实写回共同 ``run_metrics``（R2-09）。

    ``RecoveryOutcome`` 字段被既有契约冻结，不能新增字段；编排层又必须知道
    “恢复段真实完整执行了几步、其中几步安全、具体哪些物理步”，以及零步
    失败/取消/超时是否真的发生。本函数只写事实键（不参与评分门禁），
    ``run_metrics`` 不可写时仅记录警告，绝不臆造事实。

    Args:
        run_metrics: 主控制段指标映射（正常为 runner 返回的可变 dict）。
        start: 恢复段起始物理步。
        end: 当前已完成的结束物理步。
        steps: 确认完整返回的 execute 次数。
        executed_steps: 已完整执行的真实物理步号列表。
        safe_steps: 其中通过安全滤波且执行后未观测到安全停止的步数。
        failed: 恢复段是否以失败结束。
        failure_reason: 恢复段失败原因。
        safety_stop_reason: 安全停止原因（若有）。
        terminal_fact: 取消/超时终态事实（若有）。
    """
    if not isinstance(run_metrics, MutableMapping):
        logger.warning("run_metrics 不可写，无法记录恢复段逐步事实")
        return
    executed = [int(item) for item in executed_steps]
    run_metrics["recovery_start_step"] = int(start)
    run_metrics["recovery_end_step"] = int(end)
    run_metrics["recovery_steps"] = int(steps)
    run_metrics["recovery_executed_physical_steps"] = executed
    run_metrics["recovery_safe_steps"] = int(safe_steps)
    run_metrics["recovery_violation_steps"] = int(steps) - int(safe_steps)
    run_metrics["recovery_failed"] = bool(failed)
    run_metrics["recovery_failure_reason"] = failure_reason
    run_metrics["recovery_safety_stop_reason"] = safety_stop_reason
    run_metrics["recovery_terminal_fact"] = terminal_fact
    run_metrics["recovery_hold_steps"] = int(steps)


def _build_recovery_context(
    *,
    assembly: Any,
    step: int,
    arm_state: np.ndarray,
    u_cmd: np.ndarray,
    run_metrics: Mapping[str, Any],
) -> StepContext:
    """构造恢复段单步共享上下文（与 WAIT/ACTIVE 受检执行边界同语义）。

    既有 ``on_executed_hooks`` 合同使用 :class:`StepContext`（``arm_state``/
    ``u_cmd``/球态可读），恢复段此前只提供 ``(step_count, metrics)``，hooks
    读不到这些真实事实。本函数按 runner 同一语义补齐；球观测读取失败时不
    改变恢复控制语义，球态留空。

    Args:
        assembly: 当前 ``EpisodeAssembly``（提供 perception）。
        step: 真实物理步号。
        arm_state: 该步执行前的机械臂状态（与 runner 同源）。
        u_cmd: 该步实际下发的控制向量。
        run_metrics: 恢复段运行指标（hook 可追加自定义指标）。

    Returns:
        :class:`StepContext`。
    """
    ball_pos: np.ndarray | None = None
    ball_vel: np.ndarray | None = None
    perception = getattr(assembly, "perception", None)
    observe = getattr(perception, "observe", None)
    get_estimate = getattr(perception, "get_ball_estimate", None)
    mpc_config = getattr(assembly, "mpc_config", None)
    dt = getattr(mpc_config, "dt", None)
    if callable(observe) and callable(get_estimate) and dt is not None:
        # 恢复段球态读取也必须显式给出物理时刻：步号→物理秒（重置后虚拟 0）
        state_at = float(int(step)) * float(dt)
        try:
            observe(int(step), now=state_at)
            estimate = get_estimate(int(step), state_at=state_at)
        except Exception:  # pragma: no cover - 感知故障不改变恢复语义
            logger.exception("恢复保持段读取球观测失败，hook 球态留空")
            estimate = None
        if estimate is not None:
            ball_pos = np.asarray(estimate.position, dtype=float).copy()
            ball_vel = np.asarray(estimate.velocity, dtype=float).copy()
    # R2-09：hooks 的 ``metrics`` 必须与主段同对象（既有 on_executed_hooks
    # 合同直接持有 ``run_metrics`` 引用），恢复段不得改为拷贝；仅在调用方
    # 传入非 dict 的 MutableMapping 时退化为同内容副本，避免 hook 追加的
    # 指标丢失。
    context_metrics: dict[str, Any]
    if isinstance(run_metrics, dict):
        context_metrics = run_metrics
    elif isinstance(run_metrics, MutableMapping):
        context_metrics = dict(run_metrics)
    else:
        context_metrics = {}
    return StepContext(
        step_count=int(step),
        arm_state=np.asarray(arm_state, dtype=float).copy(),
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        u_cmd=np.asarray(u_cmd, dtype=float).copy(),
        is_safe=True,
        metrics=context_metrics,
    )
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
    step_contract: str | None = None,
    objective_evidence: Any | None = None,
    on_executed_hooks: tuple[Callable[[Any], None], ...] | None = None,
    post_exec_hooks: tuple[Callable[[Any], None], ...] | None = None,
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
    if step_contract is None:
        step_contract = "legacy"
    if on_executed_hooks is None:
        on_executed_hooks = ()
    if post_exec_hooks is None:
        post_exec_hooks = ()
    effective_clock = time.monotonic if clock is None else clock
    start = int(run_metrics.get("total_steps", 0)) if start_step is None else int(start_step)
    stop_reason = str(run_metrics.get("stop_reason") or "")
    # R2-09：恢复段完成事实与门禁结果分离；以下容器只记录真实完成步，
    # 失败/取消/超时都不会抹掉此前已完整执行并确认安全的步数。
    executed_steps: list[int] = []
    safe_completed = 0

    def _finish(
        outcome: RecoveryOutcome, *, terminal_fact: str | None = None
    ) -> RecoveryOutcome:
        """统一写回恢复段逐步事实后返回结果（R2-09）。

        旧契约要求“未真正开始恢复的门禁拒绝不得回填主段指标”
        （``test_recovery_rejects_unreachable_before_budget_success`` 显式断言
        ``run_metrics`` 不变），因此纯门禁零步结果不回写；一旦进入恢复段
        （含滤波拒绝/控制异常/执行失败/超时/取消/正常完成）都保留真实完成
        步数、安全步数与失败事实。
        """
        reason = outcome.failure_reason
        gate_refusal = int(outcome.steps) == 0 and (
            reason is None
            or reason == "main_stop_unsafe"
            or reason.startswith("main_stop_")
            or reason == "ball_unreachable"
            or reason == "recovery_disabled"
        )
        if gate_refusal:
            return outcome
        _record_recovery_facts(
            run_metrics,
            start=start,
            end=int(outcome.end_step),
            steps=int(outcome.steps),
            executed_steps=executed_steps,
            safe_steps=safe_completed,
            failed=bool(outcome.failed),
            failure_reason=outcome.failure_reason,
            safety_stop_reason=outcome.safety_stop_reason,
            terminal_fact=terminal_fact,
        )
        return outcome
    # 门禁 1：主段 unsafe 或非正常停止拒绝；unsafe=True 优先，即使 stop_reason 正常。
    if run_metrics.get("unsafe") is True:
        return _finish(
            RecoveryOutcome(
                start_step=start,
                end_step=start,
                steps=0,
                failed=True,
                failure_reason="main_stop_unsafe",
            )
        )
    # R2-05：取消是既成事实，不依赖旧 stop_reason 是否被改写；入口直接零步失败。
    if bool(run_metrics.get("cancelled", False)) or cancellation_requested(
        cancellation
    ):
        logger.warning("恢复保持段入口已取消：返回 0 步")
        _latch_terminal_fact(run_metrics, cancelled=True)
        return _finish(
            _terminal_outcome(start, start, 0, fact="cancelled"),
            terminal_fact="cancelled",
        )
    # R2-04：入口绝对 deadline 已到期同样零步失败并锁存超时事实。
    if deadline_reached(deadline_monotonic, clock=effective_clock):
        logger.warning("恢复保持段入口命中软 deadline：返回 0 步")
        _latch_terminal_fact(run_metrics, cancelled=False)
        return _finish(
            _terminal_outcome(start, start, 0, fact="timed_out"),
            terminal_fact="timed_out",
        )
    if stop_reason not in {"mpc_done", "max_steps"}:
        return _finish(
            RecoveryOutcome(
                start_step=start,
                end_step=start,
                steps=0,
                failed=True,
                failure_reason=f"main_stop_{stop_reason or 'unknown'}",
            )
        )
    # 门禁 2：MPC 不可达拒绝先于“预算已满零步成功”；旧轻量替身无 mpc 按 False。
    assembly_mpc = getattr(assembly, "mpc", None)
    if bool(getattr(assembly_mpc, "ball_unreachable", False)):
        return _finish(
            RecoveryOutcome(
                start_step=start,
                end_step=start,
                steps=0,
                failed=True,
                failure_reason="ball_unreachable",
            )
        )
    # 门禁 3：总预算已满，无需恢复。
    if start >= int(protocol.total_steps):
        return _finish(
            RecoveryOutcome(
                start_step=start,
                end_step=start,
                steps=0,
                failed=False,
            )
        )
    # 门禁 4：恢复开关关闭且仍有剩余预算。
    if not bool(protocol.recovery_hold):
        return _finish(
            RecoveryOutcome(
                start_step=start,
                end_step=start,
                steps=0,
                failed=True,
                failure_reason="recovery_disabled",
            )
        )

    execution = prep.execution
    sim_component = assembly.sim_component
    safety = assembly.safety
    # S2：执行端准备能力（真实 SimComponent 提供；旧轻量替身没有时保持
    # 原“直调 execute”路径，不新增旧签名兼容层）。
    prepare_execution_step = getattr(
        sim_component, "prepare_execution_step", None
    )
    legacy_execution_target: Any | None = None
    if step_contract == "legacy" and callable(prepare_execution_step):
        # 旧（非 timed）路径：规划已停止，但已接纳目标仍保留在执行控制器上，
        # 经公有只读快照在既有门禁之后取一次；每步滤波前重新交付同一步目标。
        # 快照是正式公开接口，不探测方法是否存在：缺 assembly mpc 本身也由
        # 同一属性访问暴露 AttributeError，不得静默跳过恢复目标交付。
        legacy_execution_target = assembly_mpc.execution_target_snapshot()  # type: ignore[union-attr]
    nq = int(execution.NQ)
    nu = int(execution.NU)
    q_ref = np.asarray(execution.get_arm_state()[:nq], dtype=np.float64).copy()
    # B3/S2：恢复保持段同样由真实 ``step_full`` 物理步组成，进入循环前声明
    # ``recovery`` 相位（``begin_phase`` 幂等且只能向前；无观察器的 RM65/
    # 测试替身走宽容 no-op）。否则该段事件会被误记为上一相位，相位证据不全。
    # R2-07：优先走执行组件的相位推进入口（幂等且只向前：
    # first_plan_flight → execution → recovery），不绕过组件直接改观察器；
    # 旧测试替身/未接组件的环境回退到观察器 ``begin_phase``（无观察器
    # 或方法缺失时为安全 no-op）。
    begin_component_phase = getattr(sim_component, "begin_recovery_phase", None)
    if callable(begin_component_phase):
        begin_component_phase()
    else:
        recovery_observer = getattr(assembly, "contact_observer", None)
        if recovery_observer is None:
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
            return _finish(
                _terminal_outcome(start, end, steps, fact=fact),
                terminal_fact=fact,
            )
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
            return _finish(
                RecoveryOutcome(
                    start_step=start,
                    end_step=end,
                    steps=steps,
                    failed=True,
                    failure_reason=(
                        f"recovery_control_error:{type(exc).__name__}:{exc}"
                    ),
                )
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
            return _finish(
                _terminal_outcome(start, end, steps, fact=fact),
                terminal_fact=fact,
            )

        # T5/I3：恢复保持段同样向真实安全滤波提供本步有限恢复窗口；
        # 主段预算已结束（remaining_main=0），剩余恢复步作为尾段预算。
        # 窗口构造由 assembly 提供（本模块不反向依赖具体安全实现）。
        if step_contract not in ("legacy", "timed_braking"):
            raise ValueError(
                f"非法 step_contract={step_contract!r}"
                "（只允许 legacy/timed_braking）"
            )
        set_window = getattr(assembly, "set_recovery_window", None)
        # S2：每步滤波前的执行目标准备是正式合同，独立于可选的
        # ``set_recovery_window`` 能力；窗口设置缺失不得阻断准备。
        if step_contract == "timed_braking":
            # R1-06：正常恢复候选仍是固定 q_ref/runtime kp/kd（控制律不换），
            # 但窗口改为 (n, T−n, 0)：其后每一步必须按既有制动律在有限预算
            # 内验证；滤波前交付本步执行事实（恢复相位无击球窗口，显式
            # None），保证“滤波看到的窗口”与执行端实际使用的事实同源。
            if callable(prepare_execution_step):
                prepare_execution_step(
                    None, phase="recovery", physical_step=int(_step)
                )
            if callable(set_window):
                set_window(
                    physical_step=int(_step),
                    remaining_main_steps=max(
                        0, int(protocol.total_steps) - int(_step)
                    ),
                    remaining_post_hit_steps=0,
                )
        else:
            # S2：legacy 恢复在每步滤波前重交付门禁后取得的保留只读目标
            # （不重新规划、不私造状态）；无 set_recovery_window 能力也执行。
            if callable(prepare_execution_step):
                prepare_execution_step(legacy_execution_target)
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
            return _finish(
                RecoveryOutcome(
                    start_step=start,
                    end_step=end,
                    steps=steps,
                    failed=True,
                    failure_reason=reason,
                    safety_stop_reason=reason,
                )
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
            return _finish(
                _terminal_outcome(start, end, steps, fact=fact),
                terminal_fact=fact,
            )
        # R1-09：恢复段与 WAIT/ACTIVE/停止共用受检执行记录边界——每次
        # execute 恰有一条 begin/complete 证据，on_executed/post_exec hook
        # 按同一物理步边界触发（未知物理结果不伪造完成）。
        evidence_call_id: int | None = None
        if objective_evidence is not None:
            begin_execute = getattr(objective_evidence, "begin_execute", None)
            if callable(begin_execute):
                try:
                    call_id = begin_execute(
                        {
                            "physical_step": int(_step),
                            "phase": "recovery_hold",
                            "control_source": "recovery_hold",
                            # R3-03：原 ledger 必须携带真实控制输入与臂状态，
                            # 供事后核对“实际执行的是什么”，不允许只记步号。
                            "u_cmd": np.asarray(safe_u, dtype=np.float64).copy(),
                            "arm_state": np.asarray(
                                arm_state, dtype=np.float64
                            ).copy(),
                        }
                    )
                    evidence_call_id = int(call_id)
                except (TypeError, ValueError):
                    logger.exception(
                        "恢复保持段 begin_execute 失败，本次调用不记录完成"
                    )
                    evidence_call_id = None
        try:
            sim_component.execute(safe_u)
        except Exception as exc:
            if evidence_call_id is not None and objective_evidence is not None:
                fail_execute = getattr(
                    objective_evidence, "fail_execute", None
                )
                if callable(fail_execute):
                    try:
                        fail_execute(
                            evidence_call_id,
                            type(exc).__name__,
                            str(exc),
                        )
                    except Exception:  # pragma: no cover - 记录失败不改变主异常
                        logger.exception("恢复保持段 fail_execute 记录失败")
            # 恢复段 ``steps`` 只在 execute 完整返回后递增，因此它就是
            # “确认完整返回的 execute 次数”；异常 execute 可能已推进部分物理。
            logger.exception(
                "恢复保持物理步异常：确认完整返回的 execute 次数=%d；"
                "异常 execute 可能已推进部分物理，真实物理步数未知，"
                "不足以证明该次物理零步",
                steps,
            )
            raise
        if evidence_call_id is not None and objective_evidence is not None:
            complete_execute = getattr(
                objective_evidence, "complete_execute", None
            )
            if callable(complete_execute):
                try:
                    complete_execute(evidence_call_id)
                except Exception:  # pragma: no cover - 记录失败不改变执行语义
                    logger.exception("恢复保持段 complete_execute 记录失败")
            # R3-03：恢复段的真实控制输入必须进入原 ledger 的 consumed 通道
            # （与主段 runner 同一语义），仅 begin/complete 不足以核对输入。
            record_consumed = getattr(
                objective_evidence, "record_consumed", None
            )
            if callable(record_consumed):
                try:
                    record_consumed(
                        {
                            "physical_step": int(_step),
                            "phase": "recovery_hold",
                            "control_source": "recovery_hold",
                            "u_cmd": np.asarray(
                                safe_u, dtype=np.float64
                            ).copy(),
                            "arm_state": np.asarray(
                                arm_state, dtype=np.float64
                            ).copy(),
                            "call_status": "called",
                        }
                    )
                except Exception:  # pragma: no cover - 记录失败不改变执行语义
                    logger.exception("恢复保持段 record_consumed 记录失败")
        # R2-09：完整返回的物理步事实先固定——即使随后 on_executed hook
        # 抛错，本次已完成步（execute 次数/安全步/物理步号）也不丢失；违规
        # 帧只计入真实执行步数，不计入安全步数。
        execution_stop = getattr(sim_component, "execution_stop_reason", None)
        steps += 1
        end += 1
        executed_steps.append(int(_step))
        if execution_stop is None:
            safe_completed += 1
        _record_recovery_facts(
            run_metrics,
            start=start,
            end=end,
            steps=steps,
            executed_steps=executed_steps,
            safe_steps=safe_completed,
            failed=False,
            failure_reason=None,
            safety_stop_reason=None,
            terminal_fact=None,
        )
        # R2-04/R2-07：既有 hooks 合同是共享 StepContext（arm_state/u_cmd
        # 可读），恢复段按 runner 同一语义构造，不再只给 (step_count, metrics)。
        hook_ctx = _build_recovery_context(
            assembly=assembly,
            step=_step,
            arm_state=arm_state,
            u_cmd=safe_u,
            run_metrics=run_metrics,
        )
        try:
            for hook in on_executed_hooks:
                hook(hook_ctx)
        except Exception as exc:
            # R2-09/R2-04：hook 失败按原合同向上抛出，但本次已完成步事实
            # 与失败事实先落账，避免“异常路径丢证据”或误示正常完成。
            _record_recovery_facts(
                run_metrics,
                start=start,
                end=end,
                steps=steps,
                executed_steps=executed_steps,
                safe_steps=safe_completed,
                failed=True,
                failure_reason=f"hook_error:{type(exc).__name__}:{exc}",
                safety_stop_reason=None,
                terminal_fact=None,
            )
            raise
        # S4：execute 内部真实物理步可能观测到禁止接触（或观察器故障）并
        # 锁存停止原因；该步已完整执行，因此先完成计数，再停止恢复段。
        # 旧 executor/测试替身没有该属性（getattr → None），路径不变。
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
            return _finish(
                RecoveryOutcome(
                    start_step=start,
                    end_step=end,
                    steps=steps,
                    failed=True,
                    failure_reason=reason,
                    safety_stop_reason=reason,
                )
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
            return _finish(
                _terminal_outcome(start, end, steps, fact=fact),
                terminal_fact=fact,
            )
        # 完整通过停止判定的一步才触发外部副作用 hook（旧 run 语义）。
        try:
            for hook in post_exec_hooks:
                hook(hook_ctx)
        except Exception as exc:
            # R3-03：post hook 失败先落失败事实（不抹掉此前完成/安全步），
            # 再按原合同向上抛出。
            _record_recovery_facts(
                run_metrics,
                start=start,
                end=end,
                steps=steps,
                executed_steps=executed_steps,
                safe_steps=safe_completed,
                failed=True,
                failure_reason=f"post_hook_error:{type(exc).__name__}:{exc}",
                safety_stop_reason=None,
                terminal_fact=None,
            )
            raise

    return _finish(
        RecoveryOutcome(
            start_step=start,
            end_step=end,
            steps=steps,
            failed=False,
        )
    )
