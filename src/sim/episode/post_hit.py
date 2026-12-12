"""V12 回合的击打后保持阶段（R01）。

本模块只负责「主评估段结束之后是否继续推进仿真、以及如何推进」这一
单一职责：

* :data:`_POST_HIT_STEPS` / :data:`_POST_HIT_ALLOWED_STOP_REASONS` 是
  该阶段仅有的两个事实常量；
* :func:`_apply_post_hit_phase` 按 ``stop_reason`` 门控，只有 MPC 正常
  完成或达到步数上限才允许进入保持控制（每步经 ``assembly.safety`` 过滤）；
* :func:`_execute_post_hit_hold` 以位置/力矩两种模式保持当前臂形，并逐帧
  调用 ``SimComponent`` 的尾段公开窄接口：物理推进、权威 ``physical_step``
  递增、运动学刷新、X 墙锁存与六类 history 追加的唯一宿主都在
  :meth:`SimComponent.execute_post_hit_step`；本模块只消费其返回的
  :class:`PostHitStepResult` 并追加 ``TrajectoryRecorder`` 记录；
* :func:`_run_post_hit_hold` 是保持段的兼容薄入口，返回实际完成步数；
* :func:`run_post_hit` 是阶段编排入口，显式接收准备阶段/组装阶段的
  结果，不读取任何模块级可变状态。

状态所有权：``sim_component``（尾段执行/记录唯一宿主）与 ``execution``
（物理执行环境，本模块只读其维度/初态/重力策略）都由调用方
（``execution.run_v12_episode_impl``）持有，本模块不创建也不释放这两个
对象；``recorder`` 由 ``assembly`` 阶段创建并同样由调用方持有，这里只
调用其 ``record`` 方法。

协作控制：阶段入口与每个可协作边界（循环头、``safety.filter`` 返回后、
``execute_post_hit_step`` 返回后）都经
:func:`src.ilqt.run_control.cooperative_stop_fact` 检查绝对 deadline 与
取消令牌（取消优先于超时）；命中后立即停止新增普通步，已完成步的
history / recorder 记录保留，不补步、不重置预算，终态事实经
:func:`src.ilqt.run_control.latch_cooperative_stop` 统一锁存。

尾段 ``TrajectoryRecorder`` 的 ``tcp_pos`` 取 ``PostHitStepResult.tcp_pos``：
它由 ``SimComponent.execute_post_hit_step`` 在运动学刷新后的同一物理步内
读取，因此是当步最新值，而不是上一步的陈旧几何缓存。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.components.predictive_safety import RecoveryWindow
from src.ilqt.components.sim_component import SimComponent
from src.ilqt.run_control import (
    CancellationToken,
    cancellation_requested,
    cooperative_stop_fact,
    latch_cooperative_stop,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查使用，避免运行期循环导入
    from src.sim.episode.assembly import EpisodeAssembly
    from src.sim.episode.preparation import EpisodePreparation

logger = logging.getLogger(__name__)

# 击打后继续仿真步数（旧脚本 L1003，V11 语义）
_POST_HIT_STEPS = 20

# 击打后保持段的连续时间阻尼增益（历史 T4 公式的 -10*qdot 项；不新增参数）。
# 真实模型下由 execution_physics.discrete_damping_control 保持同一阻尼系数做隐式 Euler 稳定离散。
_POST_HIT_DAMPING_RATE: float = 10.0

# 允许执行击打后保持段的终止原因（R01）：只有 MPC 正常完成或达到步数上限
# 才继续推进仿真；安全拒绝/球状态不可用时立即截断，不再执行未经滤波的控制。
_POST_HIT_ALLOWED_STOP_REASONS = frozenset({"mpc_done", "max_steps"})


def post_hit_hold_control(
    arm_state: np.ndarray,
    *,
    is_position_mode: bool,
    nq: int,
    control_bounds: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    env: Any | None = None,
    scratch: Any | None = None,
) -> np.ndarray:
    """计算击打后保持段的原始控制量（滤波前候选）。

    本函数是 T4 抽出的唯一实现：位置模式保持当前关节角；力矩模式使用
    与原内联循环逐字一致的 ``100*(q_hold-q) - 10*qdot``（q_hold 即当前
    关节角，故等价于原阻尼项），并按执行控制盒裁剪。T5 有限恢复后续
    通过 assembly 依赖注入复用同一函数，避免复制公式或阈值；执行层必须
    先经 ``assembly.safety`` 两参数过滤，再落 ``step_full``。传入真实
    模型 ``env`` 时，阻尼项改由同一阻尼系数 10 的隐式 Euler 稳定离散（见
    :func:`execution_physics.discrete_damping_control`），并把调用方已计算的
    控制空间 ``gravity`` 交给该离散实现（同时进入速度解与输出力矩；``None``
    时使用内部模型重力，即默认 ``f=g(q)``）；未绑定真实模型的替身环境保留原
    显式公式。真实模型且选定补偿 ``f=g(q)``（``gravity`` 为 ``None`` 的默认
    路径，或注入的 ``g_ctrl`` 恰等于模型重力对应的控制空间补偿）时，静止
    ``qdot=0`` 保持原静止性质；任意注入值使 ``f≠g(q)`` 时，该离散律一般给出
    非零目标速度，不保证静止。

    Args:
        arm_state: 当前完整臂状态，形状 ``(NX,)``。
        is_position_mode: 位置模式为 True，力矩模式为 False。
        nq: 位置维数（取状态前 ``nq`` 个分量）。
        control_bounds: 执行控制盒，形状 ``(NU, 2)``；None 表示不裁剪。
        gravity: 控制空间重力补偿 ``g_ctrl(q)``（真实模型分支消费）；None 表示
            使用内部模型重力。
        env: 可选真实执行/预测环境；提供时走隐式 Euler 离散实现。
        scratch: 可选复用的 ``MjData``（隐式离散实现用）。

    Returns:
        原始控制量，形状 ``(NU,)``。
    """
    x = np.asarray(arm_state, dtype=np.float64)
    q_hold = x[: int(nq)].copy()
    if is_position_mode:
        u = q_hold.copy()
    else:
        model = getattr(env, "model", None) if env is not None else None
        if model is not None and hasattr(model, "nq"):
            # 真实模型：同一阻尼系数 10 的隐式 Euler 稳定离散。q_hold 恒等于当前
            # 关节角（本函数每拍以当前状态重建），故 100*(q_hold-q) 恒零；
            # 阻尼项按连续律的离散衰减实现，避免低惯量腕关节显式阻尼失稳、
            # 扭矩饱和极限环与漂移。仅当选定补偿 f=g(q)（gravity=None 的内部
            # 模型重力默认路径，或注入的 g_ctrl 恰等于模型重力对应的控制空间
            # 补偿）时，静止 qdot=0 才退化为重力补偿、与原行为一致；任意注入
            # 值使 f≠g(q) 时，该离散律一般给出非零目标速度，不保证静止保持。
            # 预测尾段与实际击打后保持段共用此唯一实现。
            from src.ilqt.components.execution_physics import (
                discrete_damping_control,
            )

            u = discrete_damping_control(
                env,
                x,
                damping_rate=_POST_HIT_DAMPING_RATE,
                scratch=scratch,
                gravity_control=gravity,
            )
        else:
            u = 100.0 * (q_hold - x[: int(nq)]) - 10.0 * x[int(nq) :]
            if gravity is not None:
                u = u + np.asarray(gravity, dtype=np.float64)
        if control_bounds is not None:
            bounds = np.asarray(control_bounds, dtype=np.float64)
            nu = int(u.shape[0])
            u = np.clip(u, bounds[:nu, 0], bounds[:nu, 1])
    return np.asarray(u, dtype=np.float64)


def _execution_stop_reason_of(sim_component: Any) -> str | None:
    """读取执行组件锁存的执行侧停止原因（R3-04）。

    与 ``EpisodeRunner`` 读取同一属性：``SimComponent.execution_stop_reason``
    在观察器原因（禁止接触/观测故障）优先、其次返回执行层锁存值（如
    ``x_wall_violation``）；旧测试替身没有该属性时视为未锁存（返回 None），
    不改变既有行为。

    Args:
        sim_component: 尾段执行组件（真实 ``SimComponent`` 或测试替身）。

    Returns:
        非空停止原因字符串；未锁存/属性缺失时为 ``None``。
    """
    if sim_component is None:
        return None
    reason = getattr(sim_component, "execution_stop_reason", None)
    return None if reason is None else str(reason)


def _latch_execution_stop_fact(run_metrics: Mapping[str, Any], reason: str) -> None:
    """锁存执行侧安全停止事实（终止原因 + 安全停止计数）。

    结果层以 ``run_metrics["execution_stop_reason"]`` 作为 hard-safety 事实，
    因此即使同一步同时命中取消/超时，也必须先锁存安全原因，避免击打后阶段
    的观测停止被归一成 completed。``run_metrics`` 只读时仅记录警告。

    ``safety_stop_count`` 与 ``execution.py`` 的安全证据同口径：每个回合最多
    锁存 1 次安全停止，因此这里**赋值 1**而不是 ``+= 1``（主循环执行停止由
    ``EpisodeRunner`` 写同一个键，两处互斥不叠加）。MC-11 要求该计数经
    runner、击打后段、结果与 payload 保留。

    Args:
        run_metrics: 运行指标映射（可变时写入）。
        reason: 执行侧停止原因（如 ``observation_error`` / ``x_wall_violation``）。
    """
    if not isinstance(run_metrics, MutableMapping):
        logger.warning(
            "run_metrics 不可写，无法记录 post_hit 阶段 execution_stop_reason=%s",
            reason,
        )
        return
    is_observation = "observation" in reason
    if is_observation:
        # R5-04：观察故障与硬安全事实独立持久化；不得覆盖已锁存的墙/禁碰
        # 原因（同一步 wall + observation 时墙优先，观察信息仍保留）。
        # 保留更具体的原始观察故障字符串（如 step_full 后 get_ball_vel 异常）。
        detail = run_metrics.get("observation_error")
        if not detail or "observation" in str(detail).lower() and len(str(detail)) <= len(reason):
            run_metrics["observation_error"] = reason
        else:
            run_metrics["observation_error"] = detail
        if run_metrics.get("execution_stop_reason") is None:
            run_metrics["execution_stop_reason"] = reason
        return
    existing = run_metrics.get("execution_stop_reason")
    if existing is not None and "observation" in str(existing):
        # 观察故障先锁存、随后命中硬安全：硬安全覆盖主原因，观察侧保留。
        run_metrics["observation_error"] = str(existing)
    run_metrics["execution_stop_reason"] = reason
    # 单回合最多 1 次安全停止：覆盖写而非累加，避免与主循环产生侧重复计数。
    run_metrics["safety_stop_count"] = 1


def _mark_safety_filter_stop(
    run_metrics: Mapping[str, Any], reason: str,
) -> None:
    """锁存尾段安全滤波拒绝事实（不写 execution_stop_reason）。

    T4 合同：尾段预测/滤波拒绝属于安全失败，但它是“预测侧”事实而不是
    执行侧观测停止；结果层通过 ``run_metrics["unsafe"]`` 归一为
    ``safety_filter_stop``，因此这里不写 ``execution_stop_reason``，避免
    伪装成 X 墙/禁止接触/观察器错误。

    Args:
        run_metrics: 可变运行指标；非可变映射时静默跳过（只读调用）。
        reason: 安全滤波给出的拒绝原因（如关节越限/TCP 超速）。
    """
    if not isinstance(run_metrics, dict):
        return
    # unsafe 是结果层唯一认可的安全停止事实；execution_stop_reason 属于
    # 执行侧观测（X 墙/禁止接触/观测故障），预测拒绝不得冒充它。
    run_metrics["unsafe"] = True
    run_metrics["stop_reason"] = "unsafe"
    run_metrics["safety_filter_rejection_reason"] = str(reason)


@dataclass(frozen=True)
class _PostHitHoldOutcome:
    """击打后保持段单次执行的终态事实（S3：替代外部可变标志列表）。

    保持段只做一次“最多 ``_POST_HIT_STEPS`` 步”的执行，所有截断事实在
    返回边界一次性固化为本结果；编排层据此按既有优先级写回 ``run_metrics``，
    不再通过五个 ``*_flag`` 列表在函数间传递可变状态。

    Attributes:
        completed_steps: 实际完整返回的物理步数（不含被拒绝/异常/未执行步）。
        timed_out: 是否命中绝对 monotonic 软 deadline。
        cancelled: 是否命中协作取消令牌/既成取消事实。
        execution_stop_reason: 执行组件锁存的执行侧停止原因（如 X 墙）。
        safety_stop_reason: 安全滤波拒绝或尾段执行异常的原因。
        observation_error: 已执行步后的观测故障描述（该帧仍保留）。
    """

    completed_steps: int
    timed_out: bool = False
    cancelled: bool = False
    execution_stop_reason: str | None = None
    safety_stop_reason: str | None = None
    observation_error: str | None = None


def _set_optional_recovery_window(
    safety: object, window: RecoveryWindow | None
) -> None:
    """向声明了有限恢复窗口能力的组件传递本步窗口（R2-S02）。

    公共 ``SafetyComponent`` 协议只有 ``filter(u, x)``；窗口是
    ``PredictiveSafetyFilter`` 的窄能力，仅对它调用 setter。仅 filter 的
    合法组件不实现该能力，调用方不得强制扩张协议或依赖测试替身补方法。
    """
    setter = getattr(safety, "set_recovery_window", None)
    if callable(setter):
        setter(window)


def _execute_post_hit_hold(
    *,
    execution: Any,
    sim_component: SimComponent,
    is_position_mode: bool,
    dt: float,
    total_horizon: int,
    follow_through_steps: int,
    recorder: Any,
    safety: Any,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
    cancellation: CancellationToken | None = None,
) -> _PostHitHoldOutcome:
    """击打后保持段：PD 保持当前臂形并推进 ``_POST_HIT_STEPS`` 步（R01）。

    调用方必须先按 ``stop_reason`` 门控：只有 MPC 正常完成/达到步数上限
    才允许进入本函数；安全拒绝与球状态不可用时不得补未滤波制动。控制量
    计算与旧内联循环逐字一致；物理推进、权威物理步递增、运动学刷新、
    X 墙锁存与六类 history 追加统一由 ``sim_component.execute_post_hit_step``
    完成（S3：尾段单步唯一宿主），本函数只消费其结果。

    B3/S4：进入前经执行组件公开入口声明 ``post_hit`` 相位；每步经
    ``safety.filter`` 过滤后调用尾段执行入口，再追加 recorder 记录，最后
    读取执行组件公开的 ``execution_stop_reason``（已合并禁止接触/观测故障
    等观察停止原因）；非 ``None`` 立即终止并保留已完成步证据（不补测）。

    R1-08/R2-04：``deadline_monotonic`` 是**绝对 monotonic 截止时刻**；每个
    物理步之前与返回之后都检查 ``clock() >= deadline_monotonic``，到期立即
    停止并返回实际完成步数（不补步、不重置预算）。

    R2-05：``cancellation`` 令牌在循环头与物理步返回后检查；已取消时停止
    新增普通步，已完成步保留。取消优先于超时。

    R3-04：每个物理步记录完成后读取 ``sim_component.execution_stop_reason``；
    非空（观察器故障/禁止接触/X 墙锁存等）时记录原因、保留已完成步证据并
    立即停止；同一边界的取消/超时事实仍会补查并保留（结果层按安全优先归因）。

    S3：``set_recovery_window`` 的 ``physical_step`` 取执行组件当步权威物理步
    （``sim_component.physical_step``，在 ``execute_post_hit_step`` 内递增），
    因此与安全器绑定的同一 ``SimComponent`` 物理事实始终一致；窗口清理放在
    ``finally``，即使循环内抛出 ``KeyboardInterrupt`` 也不会残留。

    Args:
        execution: 执行环境（需 ``NQ``/``NU``/``model``/``get_arm_state``；
            其 ``step_full``/``get_ball_vel``/``get_ee_pos`` 只由
            ``sim_component.execute_post_hit_step`` 访问）。
        sim_component: 尾段执行/记录唯一宿主（真实 ``SimComponent`` 或实现
            同一公开窄接口的标准替身）。
        is_position_mode: 位置模式用关节角保持，否则用力矩 PD。
        dt: 控制周期（秒）。
        total_horizon: 主评估段步数（用于 recorder 时间戳）。
        follow_through_steps: 随挥步数（用于 recorder 时间戳）。
        recorder: 轨迹记录器或 ``None``。
        safety: 执行安全滤波器（协议只有 ``filter``；窗口为可选窄能力）。
        deadline_monotonic: 绝对 monotonic 截止时刻；None 表示不设期限。
        clock: 单调时钟注入（默认 ``time.monotonic``，测试可替换）。
        cancellation: 协作取消令牌；None 表示不接收取消信号。

    Returns:
        保真终态事实（实际步数与各类截断原因）。
    """
    nq = int(execution.NQ)
    nu = int(execution.NU)
    ctrl_range = execution.model.actuator_ctrlrange[:nu]
    x_current = np.asarray(execution.get_arm_state(), dtype=np.float64).copy()

    # B3/S4：击打后保持段同样属于真实执行物理步，进入前先声明 post_hit 相位
    # （begin_phase 幂等且只能向前；recovery 相位由 recovery 侧另行设置）。
    # 观察器是执行组件的可选能力，基本执行器/历史替身没有该公开入口时安全 no-op。
    begin_post_hit_phase = getattr(sim_component, "begin_post_hit_phase", None)
    if callable(begin_post_hit_phase):
        begin_post_hit_phase()

    effective_clock = time.monotonic if clock is None else clock
    completed_steps = 0
    timed_out = False
    cancelled = False
    execution_stop_reason: str | None = None
    safety_stop_reason: str | None = None
    observation_error: str | None = None
    gravity_policy = getattr(safety, "gravity_control_for", None)

    def _capture_terminal_fact() -> bool:
        """在同一协作边界补查取消/超时事实；命中时记录并返回 True。"""
        nonlocal cancelled, timed_out
        fact = cooperative_stop_fact(
            deadline_monotonic,
            clock=effective_clock,
            cancellation=cancellation,
        )
        if fact is None:
            return False
        if fact == "cancelled":
            cancelled = True
            logger.warning(
                "击打后保持段已完成 %d 步后取消，提前返回", completed_steps
            )
        else:
            timed_out = True
            logger.warning(
                "击打后保持段已完成 %d 步后命中软 deadline，提前返回",
                completed_steps,
            )
        return True

    try:
        for i in range(_POST_HIT_STEPS):
            # 每个物理步前检查绝对 deadline 与取消令牌；命中即提前返回，
            # 已完成步证据保留，不补步、不重置预算。
            if _capture_terminal_fact():
                break
            q_hold = x_current[:nq].copy()
            gravity_now = (
                None
                if is_position_mode
                or not callable(gravity_policy)
                else gravity_policy(execution, x_current)
            )
            u_hold = post_hit_hold_control(
                x_current,
                is_position_mode=is_position_mode,
                nq=nq,
                control_bounds=ctrl_range,
                gravity=gravity_now,
                env=execution,
            )
            # R2-S02：有限恢复窗口是**可选窄能力**，不能假设所有合法
            # SafetyComponent（协议只有 filter）都实现 set_recovery_window。
            # 窗口物理步取执行组件当步权威物理步（本步执行前尚未递增），
            # 与安全器绑定的同一 SimComponent 物理事实一致。
            _set_optional_recovery_window(
                safety,
                RecoveryWindow(
                    physical_step=int(sim_component.physical_step),
                    remaining_main_steps=0,
                    remaining_post_hit_steps=_POST_HIT_STEPS - i,
                ),
            )
            # T4：尾段控制与主段共用同一 SafetyComponent.filter 两参数协议；
            # 拒绝时本步不执行、不记录、不补步，保留此前已完成帧。
            emergency_before = int(
                getattr(safety, "emergency_stop_count", 0) or 0
            )
            safe_u, is_safe = safety.filter(u_hold, x_current)
            emergency_after = int(
                getattr(safety, "emergency_stop_count", 0) or 0
            )
            if (
                not bool(is_safe)
                or emergency_after > emergency_before
                or getattr(safety, "last_stop_reason", None) is not None
            ):
                safety_stop_reason = str(
                    getattr(safety, "last_stop_reason", None)
                    or "safety_filter_rejected"
                )
                logger.warning(
                    "击打后保持段已执行 %d 步后安全滤波拒绝（%s），停止",
                    completed_steps,
                    safety_stop_reason,
                )
                # 同一边界补查终态事实（允许安全事实与取消/超时并存）。
                _capture_terminal_fact()
                break
            u_hold = np.asarray(safe_u, dtype=np.float64).copy()
            # R1-P03：filter 通过后、真正推进物理步之前重新检查协作终态；
            # filter 可能耗时较长，期间 deadline/取消生效时不得多执行一步。
            if _capture_terminal_fact():
                break
            try:
                step_result = sim_component.execute_post_hit_step(u_hold)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:  # noqa: BLE001 - 尾段执行异常必须 fail-closed
                safety_stop_reason = (
                    "post-hit execution failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                logger.error(
                    "击打后保持段执行异常（%s），停止且不记录本步",
                    safety_stop_reason,
                )
                _capture_terminal_fact()
                break
            x_current = np.asarray(step_result.arm_state, dtype=np.float64)
            completed_steps += 1
            if recorder is not None:
                step_idx = total_horizon + follow_through_steps + i
                # S3：tcp_pos 取 execute_post_hit_step 在运动学刷新后读取的当步
                # 最新值，不再调用 execution.get_ee_pos()（旧值为上一步缓存）。
                recorder.record(
                    q_desired=q_hold.copy() if is_position_mode else None,
                    q_actual=x_current[:nq].copy(),
                    timestamp=step_idx * dt,
                    tcp_pos=np.asarray(
                        step_result.tcp_pos, dtype=np.float64
                    ).copy(),
                    ball_pos=np.asarray(
                        step_result.ball_pos, dtype=np.float64
                    ).copy(),
                    u=np.asarray(u_hold, dtype=np.float64).copy(),
                )
            if step_result.observation_error is not None:
                # 已执行帧保留；缺失观测用结构化 incomplete 标记。recorder 与
                # X 墙/执行停止锁存仍按同一步完成，记录后立即停止新增步。
                observation_error = step_result.observation_error
                logger.warning(
                    "击打后保持段第 %d 步已执行但观测不完整：%s",
                    completed_steps,
                    observation_error,
                )
            # 已完成步的 history/recorder 记录保留；执行组件公开的
            # ``execution_stop_reason`` 一旦锁存（已合并禁止接触/观测故障等
            # 观察停止原因），立即截断后续未滤波控制步进。
            execution_stop_reason = _execution_stop_reason_of(sim_component)
            if execution_stop_reason is not None:
                logger.warning(
                    "击打后保持段已完成 %d 步后命中执行侧停止原因（%s），提前返回",
                    completed_steps,
                    execution_stop_reason,
                )
                _capture_terminal_fact()
                break
            if observation_error is not None:
                # 观测失败：本步已完成 recorder/history/X 墙锁存，停止新增步。
                _capture_terminal_fact()
                break
            # 本次物理步已完整返回并记录，立即在返回边界补查终态事实——
            # 末步返回时恰好到期/取消也必须锁存，不能等下一轮循环头。
            if _capture_terminal_fact():
                break
        return _PostHitHoldOutcome(
            completed_steps=completed_steps,
            timed_out=timed_out,
            cancelled=cancelled,
            execution_stop_reason=execution_stop_reason,
            safety_stop_reason=safety_stop_reason,
            observation_error=observation_error,
        )
    finally:
        # 任何退出路径（含 KeyboardInterrupt）都清除尾段窗口，避免安全器
        # 残留未消费窗口影响后续阶段。
        _set_optional_recovery_window(safety, None)


def _run_post_hit_hold(
    *,
    execution: Any,
    sim_component: SimComponent,
    is_position_mode: bool,
    dt: float,
    total_horizon: int,
    follow_through_steps: int,
    recorder: Any,
    safety: Any,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
    cancellation: CancellationToken | None = None,
) -> int:
    """击打后保持段薄入口：返回实际完成步数（S3 后的兼容公开形状）。

    完整终态事实（执行侧停止原因/安全拒绝/观测故障/取消/超时）由
    :func:`_execute_post_hit_hold` 返回的 :class:`_PostHitHoldOutcome` 承载，
    生产编排 :func:`_apply_post_hit_phase` 直接消费该结果；本函数只返回
    实际完成步数，供 ``src/sim/v12_episode.py`` 同对象重导出与既有调用方使用。

    Args:
        execution: 执行环境（维度/初态/重力策略来源）。
        sim_component: 尾段执行/记录唯一宿主。
        is_position_mode: 位置模式/力矩模式。
        dt: 控制周期（秒）。
        total_horizon: 主评估段步数（recorder 时间戳）。
        follow_through_steps: 随挥步数（recorder 时间戳）。
        recorder: 轨迹记录器或 ``None``。
        safety: 执行安全滤波器。
        deadline_monotonic: 绝对 monotonic 截止时刻；None 表示不设期限。
        clock: 单调时钟注入（默认 ``time.monotonic``）。
        cancellation: 协作取消令牌；None 表示不接收取消信号。

    Returns:
        实际执行步数（0..``_POST_HIT_STEPS``）。
    """
    outcome = _execute_post_hit_hold(
        execution=execution,
        sim_component=sim_component,
        is_position_mode=is_position_mode,
        dt=dt,
        total_horizon=total_horizon,
        follow_through_steps=follow_through_steps,
        recorder=recorder,
        safety=safety,
        deadline_monotonic=deadline_monotonic,
        clock=clock,
        cancellation=cancellation,
    )
    return outcome.completed_steps


def _apply_post_hit_phase(
    *,
    run_metrics: Mapping[str, Any],
    execution: Any,
    sim_component: SimComponent,
    is_position_mode: bool,
    dt: float,
    total_horizon: int,
    follow_through_steps: int,
    recorder: Any,
    ball_unreachable: bool,
    safety: Any,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
    cancellation: CancellationToken | None = None,
) -> tuple[int, str | None]:
    """按 ``stop_reason`` 门控击打后保持段（R01 + R1-08 + R2-04/R2-05）。

    只有 ``mpc_done``/``max_steps`` 且非 ``ball_unreachable`` 才执行保持控制
    （每步经 ``assembly.safety`` 滤波）；``unsafe``/``no_ball``/不可达（及未来任何非正常终止）直接截断，
    返回 0 步与跳过原因。不可达时即使 ``mpc_done`` 为 True 也不得继续甩动。

    R1-08：除正常停止原因外，以下终止事实也必须拒绝未滤波控制：

    * ``timed_out=True``（主段已命中软 deadline，预算不可信）；
    * ``planning_failed=True`` 或 ``planner_error`` 非空（规划已失败，
      继续未滤波保持只会放大风险）。

    R2-05：``run_metrics["cancelled"] is True`` 或取消令牌已置位时，入口直接
    跳过（0 步、返回 ``"cancelled"``），不依赖旧 ``stop_reason`` 是否被改写；
    阶段内取消会在下一个可协作边界停止，并回写 ``cancelled`` 事实。

    R2-04：``deadline_monotonic`` 为绝对 ``time.monotonic()`` 截止时刻；入口
    或阶段内到期时立即停止，返回实际完成步数并锁存 ``timed_out`` 事实
    （不重置预算、不补步）。

    R3-04：执行组件锁存执行侧停止原因（``execution_stop_reason`` 非空，
    例如观察器故障/禁止接触/X 墙越界）时，入口直接跳过并把该原因写入
    ``run_metrics["execution_stop_reason"]``；阶段内锁存时在下一个可协作
    边界停止，先锁存安全事实再回写取消/超时事实（允许并存，结果层安全
    优先），返回实际完成步数与 ``"execution_stop"``。

    检查顺序：执行侧停止原因（入口先锁存）→ 取消（入口即事实）→
    ``ball_unreachable`` → ``timed_out`` → planning 失败 → 非正常
    ``stop_reason`` → 入口 deadline → 保持循环。
    取消优先于超时；安全停止事实优先于取消/超时归因。

    S3：保持循环的终态事实由 :func:`_execute_post_hit_hold` 返回的冻结
    :class:`_PostHitHoldOutcome` 承载，本函数只负责按既有优先级写回
    ``run_metrics`` 并计算跳过原因，不再持有五个可变 ``*_flag`` 列表。

    Args:
        run_metrics: ``EpisodeRunner.run`` 返回的指标（读 ``stop_reason`` /
            ``timed_out`` / ``cancelled`` / ``planning_failed`` / ``planner_error``，
            可变时回写终态事实）。
        execution: 执行环境。
        sim_component: 尾段执行/记录唯一宿主。
        is_position_mode: 位置模式/力矩模式。
        dt: 控制周期（秒）。
        total_horizon: 主评估段步数。
        follow_through_steps: 随挥步数。
        recorder: 轨迹记录器或 ``None``。
        ball_unreachable: 规划侧是否判定来球不可达（``mpc.ball_unreachable``）。
        safety: 执行安全滤波器。
        deadline_monotonic: 绝对 monotonic 截止时刻；None 表示不设期限。
        clock: 单调时钟注入（默认 ``time.monotonic``，测试可替换）。
        cancellation: 协作取消令牌；None 表示不接收取消信号。

    Returns:
        ``(post_hit_steps, post_hit_skipped_reason)``；执行时为
        ``(实际完成步数, None)``（观测停止、执行侧安全停止或 deadline 到期时
        可能少于 ``_POST_HIT_STEPS``），取消时为 ``(实际完成步数, "cancelled")``，
        执行侧安全停止时为 ``(实际完成步数, "execution_stop")``，
        门控截断时为 ``(0, 跳过原因)``。
    """
    # R1-P04/R2：入口先把已锁存的执行侧硬安全事实读全并锁存，再按原
    # 优先级（execution_stop > safety_filter_stop > cancelled > timed_out）
    # 返回；不得让取消早返回遮蔽 forbidden_contact/x_wall 等硬安全原因。
    entry_execution_stop = _execution_stop_reason_of(sim_component)
    if entry_execution_stop is not None:
        logger.warning(
            "击打后保持段跳过（execution_stop_reason=%s，入口先锁存）：不执行未滤波控制",
            entry_execution_stop,
        )
        _latch_execution_stop_fact(run_metrics, entry_execution_stop)
        # 取消事实也一并记录（供上层审计），但返回值优先执行侧安全停止。
        if bool(run_metrics.get("cancelled", False)) or cancellation_requested(
            cancellation
        ):
            latch_cooperative_stop(
                run_metrics, fact="cancelled", phase="post_hit", logger=logger
            )
        return 0, "execution_stop"
    # R2-05：取消是既成事实，即使旧 stop_reason 仍为正常值（例如 mpc_done）
    # 也不得再新增普通步；入口直接跳过并回写取消事实。
    if bool(run_metrics.get("cancelled", False)) or cancellation_requested(
        cancellation
    ):
        logger.warning("击打后保持段跳过（已取消）：不执行未滤波控制")
        latch_cooperative_stop(
            run_metrics, fact="cancelled", phase="post_hit", logger=logger
        )
        return 0, "cancelled"
    stop_reason = str(run_metrics.get("stop_reason") or "")
    if ball_unreachable:
        logger.warning("击打后保持段跳过（ball_unreachable=True）：不执行未滤波控制")
        return 0, "ball_unreachable"
    # R1-08：已命中软 deadline 时预算不可信，禁止再用未滤波控制继续推进。
    if bool(run_metrics.get("timed_out", False)):
        logger.warning("击打后保持段跳过（timed_out=True）：预算不可信，不执行未滤波控制")
        return 0, "timed_out"
    # R1-08/R6：规划失败是终止事实，不得进入未滤波保持段。
    if bool(run_metrics.get("planning_failed", False)) or (
        run_metrics.get("planner_error") is not None
    ):
        logger.warning(
            "击打后保持段跳过（planning_failed/planner_error）：不执行未滤波控制"
        )
        return 0, "planning_failed"
    if stop_reason not in _POST_HIT_ALLOWED_STOP_REASONS:
        skipped_reason = stop_reason or "unknown"
        logger.warning(
            "击打后保持段跳过（stop_reason=%s）：不执行未滤波控制",
            skipped_reason,
        )
        return 0, skipped_reason
    effective_clock = time.monotonic if clock is None else clock
    # R2-04：门控通过但入口即到期：0 步返回，仍锁存 timed_out 事实
    # （保持段预算不可信，不再推进任何普通步）。
    if cooperative_stop_fact(
        deadline_monotonic,
        clock=effective_clock,
        cancellation=None,
    ) == "timed_out":
        logger.warning("击打后保持段入口命中软 deadline，返回 0 步")
        latch_cooperative_stop(
            run_metrics, fact="timed_out", phase="post_hit", logger=logger
        )
        return 0, None
    outcome = _execute_post_hit_hold(
        execution=execution,
        sim_component=sim_component,
        is_position_mode=is_position_mode,
        dt=dt,
        total_horizon=total_horizon,
        follow_through_steps=follow_through_steps,
        recorder=recorder,
        safety=safety,
        deadline_monotonic=deadline_monotonic,
        clock=effective_clock,
        cancellation=cancellation,
    )
    # R3-04：先锁存执行侧安全停止事实（结果层 hard-safety 优先），否则它会被
    # 同一边界的取消/超时归一成协作终态、丢失安全失败原因。
    # R1-P04：先锁存全部事实（不因早 return 丢失安全原因），再按原优先级
    # execution_stop > safety_filter_stop > cancelled > timed_out 归因返回。
    if outcome.execution_stop_reason is not None:
        _latch_execution_stop_fact(run_metrics, outcome.execution_stop_reason)
    if outcome.cancelled:
        latch_cooperative_stop(
            run_metrics, fact="cancelled", phase="post_hit", logger=logger
        )
    if outcome.timed_out:
        latch_cooperative_stop(
            run_metrics, fact="timed_out", phase="post_hit", logger=logger
        )
    if outcome.safety_stop_reason is not None:
        _mark_safety_filter_stop(run_metrics, outcome.safety_stop_reason)
    if outcome.observation_error is not None:
        # R2-P01/R4-01：观测故障不是预测侧 unsafe（不污染 unsafe），但它是
        # 执行侧观察终止事实，必须锁存到 execution_stop_reason，供结果层
        # 归因为 failed/stop_reason=observation_error 而不是 completed。
        # 已执行帧/控制/物理状态已保留，缺失观测以 NaN 标记为 incomplete。
        if isinstance(run_metrics, MutableMapping):
            run_metrics["observation_error"] = outcome.observation_error
        # R5-04：若同一步已有硬安全事实（墙/禁碰），不得用 observation_error
        # 覆盖主 execution_stop_reason；观察信息已独立留在 run_metrics。
        if outcome.execution_stop_reason is None:
            _latch_execution_stop_fact(run_metrics, "observation_error")
    steps = outcome.completed_steps
    if outcome.execution_stop_reason is not None:
        return steps, "execution_stop"
    if outcome.safety_stop_reason is not None:
        return steps, "safety_filter_stop"
    if outcome.observation_error is not None:
        return steps, "observation_error"
    if outcome.cancelled:
        return steps, "cancelled"
    return steps, None


def run_post_hit(
    *,
    prep: EpisodePreparation,
    assembly: EpisodeAssembly,
    run_metrics: Mapping[str, Any],
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
    cancellation: CancellationToken | None = None,
) -> tuple[int, str | None]:
    """击打后阶段编排入口：从准备/组装结果中取出门控所需事实。

    本函数不改变 ``_apply_post_hit_phase`` 的任何语义，只负责把阶段对象
    中的单一所有者字段显式摊开，使 ``execution.run_v12_episode_impl`` 的
    调用顺序可被单测替换（patch 本函数）而不触达具体实现。

    R1-08：``deadline_monotonic``/``clock`` 原样透传到保持段；到期时保持段
    提前返回实际步数，并把 ``run_metrics["timed_out"]`` 置为 True。

    R2-05：``cancellation`` 原样透传；入口或阶段内取消时停止新增普通步，
    返回 ``(实际完成步数, "cancelled")`` 并回写 ``run_metrics["cancelled"]``。

    Args:
        prep: 准备阶段结果（提供执行环境/时间步/段长度等事实）。
        assembly: 组装阶段结果（提供 SimComponent/recorder/MPC）。
        run_metrics: ``EpisodeRunner.run`` 的返回指标。
        deadline_monotonic: 绝对 monotonic 截止时刻；None 表示不设期限。
        clock: 单调时钟注入（默认 ``time.monotonic``）。
        cancellation: 协作取消令牌；None 表示不接收取消信号。

    Returns:
        ``(post_hit_steps, post_hit_skipped_reason)``。
    """
    safety = getattr(assembly, "safety", None)
    if safety is None:
        raise ValueError(
            "post_hit 阶段缺少 assembly.safety：生产路径禁止默认放行未滤波尾段控制"
        )
    return _apply_post_hit_phase(
        run_metrics=run_metrics,
        execution=prep.execution,
        sim_component=assembly.sim_component,
        is_position_mode=prep.is_position_mode,
        dt=prep.dt,
        total_horizon=prep.total_horizon,
        follow_through_steps=prep.follow_through_steps,
        recorder=assembly.recorder,
        ball_unreachable=bool(assembly.mpc.ball_unreachable),
        safety=safety,
        deadline_monotonic=deadline_monotonic,
        clock=clock,
        cancellation=cancellation,
    )
