"""V12 回合的击打后保持阶段（R01）。

本模块只负责「主评估段结束之后是否继续推进仿真、以及如何推进」这一
单一职责：

* :data:`_POST_HIT_STEPS` / :data:`_POST_HIT_ALLOWED_STOP_REASONS` 是
  该阶段仅有的两个事实常量；
* :func:`_apply_post_hit_phase` 按 ``stop_reason`` 门控，只有 MPC 正常
  完成或达到步数上限才允许进入未滤波的保持控制；
* :func:`_run_post_hit_hold` 以位置/力矩两种模式保持当前臂形，并逐帧
  追加 ``SimComponent`` 的 history 与 ``TrajectoryRecorder`` 记录；
* :func:`run_post_hit` 是阶段编排入口，显式接收准备阶段/组装阶段的
  结果，不读取任何模块级可变状态。

状态所有权：``sim_component``（history 宿主）与 ``execution``（物理执行
环境）都由调用方（``execution.run_v12_episode_impl``）持有，本模块只原地
追加数据，不创建也不释放这两个对象；``recorder`` 由 ``assembly`` 阶段
创建并同样由调用方持有，这里只调用其 ``record`` 方法。

R2-04/R2-05：阶段入口与每个可协作边界（循环头、``step_full`` 返回后）
都检查绝对 deadline 与取消令牌；到期/取消后立即锁存事实（``timed_out`` /
``cancelled`` + ``stop_reason``）并停止新增普通步，已完成步的 history /
recorder 记录保留，不补步、不重置预算。取消优先于超时。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, MutableMapping
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.run_control import (
    CancellationToken,
    cancellation_requested,
    deadline_reached,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查使用，避免运行期循环导入
    from src.sim.episode.assembly import EpisodeAssembly
    from src.sim.episode.preparation import EpisodePreparation

logger = logging.getLogger(__name__)

# 击打后继续仿真步数（旧脚本 L1003，V11 语义）
_POST_HIT_STEPS = 20

# 允许执行击打后保持段的终止原因（R01）：只有 MPC 正常完成或达到步数上限
# 才继续推进仿真；安全拒绝/球状态不可用时立即截断，不再执行未滤波控制。
_POST_HIT_ALLOWED_STOP_REASONS = frozenset({"mpc_done", "max_steps"})

# R2-04/R2-05：阶段终态回写的规范化停止原因。取值与
# ``src.sim.episode.results`` 的 TIMED_OUT_STOP_REASON / CANCELLED_STOP_REASON
# 语义一致；此处不 import 结果层，避免 post_hit -> results 的反向依赖。
_TIMEOUT_STOP_REASON = "timeout"
_CANCELLED_STOP_REASON = "cancelled"


def _latch_terminal_fact(
    run_metrics: Mapping[str, Any], *, cancelled: bool
) -> None:
    """把阶段终态事实（超时/取消）连同规范化停止原因写回运行指标。

    ``run_metrics`` 正常为 runner 返回的可变 dict；只读映射替身无法回写时
    仅记录警告，不得静默丢弃终态事实。

    Args:
        run_metrics: 运行指标映射（可变时写入）。
        cancelled: True 写 ``cancelled`` 事实，False 写 ``timed_out`` 事实。
    """
    if not isinstance(run_metrics, MutableMapping):
        logger.warning(
            "run_metrics 不可写，无法记录 post_hit 阶段 %s 事实",
            "cancelled" if cancelled else "timed_out",
        )
        return
    if cancelled:
        run_metrics["cancelled"] = True
        run_metrics["stop_reason"] = _CANCELLED_STOP_REASON
    else:
        run_metrics["timed_out"] = True
        run_metrics["stop_reason"] = _TIMEOUT_STOP_REASON


def _mark_timed_out(run_metrics: Mapping[str, Any]) -> None:
    """把击打后阶段命中软 deadline 的事实写回运行指标（R1-08）。"""
    _latch_terminal_fact(run_metrics, cancelled=False)


def _mark_cancelled(run_metrics: Mapping[str, Any]) -> None:
    """把击打后阶段已取消的事实写回运行指标（R2-05）。"""
    _latch_terminal_fact(run_metrics, cancelled=True)


def _execution_stop_reason_of(sim_component: Any) -> str | None:
    """读取执行组件锁存的执行侧停止原因（R3-04）。

    与 ``EpisodeRunner`` 读取同一属性：``SimComponent.execution_stop_reason``
    在观察器原因（禁止接触/观测故障）优先、其次返回执行层锁存值（如
    ``x_wall_violation``）；旧测试替身没有该属性时视为未锁存（返回 None），
    不改变既有行为。

    Args:
        sim_component: 轨迹 history 宿主（真实 ``SimComponent`` 或测试替身）。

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
    run_metrics["execution_stop_reason"] = reason
    # 单回合最多 1 次安全停止：覆盖写而非累加，避免与主循环产生侧重复计数。
    run_metrics["safety_stop_count"] = 1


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


def _flag_terminal_fact(
    fact: str,
    timed_out_flag: list[bool] | None,
    cancelled_flag: list[bool] | None,
    completed_steps: int,
) -> None:
    """把协作边界命中的终态事实写入可变标志，并记录截断日志。"""
    if fact == "cancelled":
        if cancelled_flag is not None:
            cancelled_flag.append(True)
        logger.warning(
            "击打后保持段已完成 %d 步后取消，提前返回", completed_steps
        )
    else:
        if timed_out_flag is not None:
            timed_out_flag.append(True)
        logger.warning(
            "击打后保持段已完成 %d 步后命中软 deadline，提前返回",
            completed_steps,
        )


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
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
    cancellation: CancellationToken | None = None,
) -> tuple[int, str | None]:
    """按 ``stop_reason`` 门控击打后保持段（R01 + R1-08 + R2-04/R2-05）。

    只有 ``mpc_done``/``max_steps`` 且非 ``ball_unreachable`` 才执行未滤波的
    保持控制；``unsafe``/``no_ball``/不可达（及未来任何非正常终止）直接截断，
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

    检查顺序：取消（入口即事实）→ ``ball_unreachable`` → ``timed_out`` →
    planning 失败 → 非正常 ``stop_reason`` → 执行侧安全停止原因 →
    入口 deadline → 保持循环。
    取消优先于超时；安全停止事实优先于取消/超时归因。

    Args:
        run_metrics: ``EpisodeRunner.run`` 返回的指标（读 ``stop_reason`` /
            ``timed_out`` / ``cancelled`` / ``planning_failed`` / ``planner_error``，
            可变时回写终态事实）。
        execution: 执行环境。
        sim_component: 轨迹 history 宿主。
        is_position_mode: 位置模式/力矩模式。
        dt: 控制周期（秒）。
        total_horizon: 主评估段步数。
        follow_through_steps: 随挥步数。
        recorder: 轨迹记录器或 ``None``。
        ball_unreachable: 规划侧是否判定来球不可达（``mpc.ball_unreachable``）。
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
    # R2-05：取消是既成事实，即使旧 stop_reason 仍为正常值（例如 mpc_done）
    # 也不得再新增普通步；入口直接跳过并回写取消事实。
    if bool(run_metrics.get("cancelled", False)) or cancellation_requested(
        cancellation
    ):
        logger.warning("击打后保持段跳过（已取消）：不执行未滤波控制")
        _mark_cancelled(run_metrics)
        return 0, _CANCELLED_STOP_REASON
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
    # R3-04：门控通过但执行组件已锁存执行侧停止原因（观察器故障/禁止接触/
    # X 墙越界等）时，不得再用未滤波控制补步；立即写 run_metrics 并停止，
    # 已完成步证据保留（此处尚无新增步）。
    execution_stop_reason = _execution_stop_reason_of(sim_component)
    if execution_stop_reason is not None:
        logger.warning(
            "击打后保持段跳过（execution_stop_reason=%s）：不执行未滤波控制",
            execution_stop_reason,
        )
        _latch_execution_stop_fact(run_metrics, execution_stop_reason)
        return 0, "execution_stop"
    effective_clock = time.monotonic if clock is None else clock
    # R2-04：门控通过但入口即到期：0 步返回，仍锁存 timed_out 事实
    # （保持段预算不可信，不再推进任何普通步）。
    if deadline_reached(deadline_monotonic, clock=effective_clock):
        logger.warning("击打后保持段入口命中软 deadline，返回 0 步")
        _mark_timed_out(run_metrics)
        return 0, None
    timed_out_flag: list[bool] = []
    cancelled_flag: list[bool] = []
    execution_stop_flag: list[str] = []
    steps = _run_post_hit_hold(
        execution=execution,
        sim_component=sim_component,
        is_position_mode=is_position_mode,
        dt=dt,
        total_horizon=total_horizon,
        follow_through_steps=follow_through_steps,
        recorder=recorder,
        deadline_monotonic=deadline_monotonic,
        clock=effective_clock,
        timed_out_flag=timed_out_flag,
        cancellation=cancellation,
        cancelled_flag=cancelled_flag,
        execution_stop_flag=execution_stop_flag,
    )
    # R3-04：先锁存执行侧安全停止事实（结果层 hard-safety 优先），否则它会被
    # 同一边界的取消/超时归一成协作终态、丢失安全失败原因。
    if execution_stop_flag:
        _latch_execution_stop_fact(run_metrics, execution_stop_flag[-1])
    if cancelled_flag:
        # R2-05：阶段内取消在可协作边界停止；已完成步的 history/recorder 记录
        # 保留，回写 cancelled 事实供结果层归一（取消优先于超时）。
        _mark_cancelled(run_metrics)
        if execution_stop_flag:
            return steps, "execution_stop"
        return steps, _CANCELLED_STOP_REASON
    if timed_out_flag:
        # R1-08：把 deadline 到期事实回写 run_metrics，结果层据此判 timed_out；
        # 已完成步的 history/recorder 记录保留，不补步、不重置预算。
        _mark_timed_out(run_metrics)
    if execution_stop_flag:
        return steps, "execution_stop"
    return steps, None


def _run_post_hit_hold(
    *,
    execution: Any,
    sim_component: SimComponent,
    is_position_mode: bool,
    dt: float,
    total_horizon: int,
    follow_through_steps: int,
    recorder: Any,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] | None = None,
    timed_out_flag: list[bool] | None = None,
    cancellation: CancellationToken | None = None,
    cancelled_flag: list[bool] | None = None,
    execution_stop_flag: list[str] | None = None,
) -> int:
    """击打后保持段：PD 保持当前臂形并推进 ``_POST_HIT_STEPS`` 步（R01）。

    调用方必须先按 ``stop_reason`` 门控：只有 MPC 正常完成/达到步数上限
    才允许进入本函数；安全拒绝与球状态不可用时不得用 ``step_full``
    补未滤波制动。控制量计算与旧内联循环逐字一致；history 追加统一走
    ``SimComponent._record_step_histories``（C-004：六类同序），只有四类
    legacy history 的测试替身保持旧 append 顺序。

    B3/S4：进入前声明 ``post_hit`` 相位；每步 ``step_full`` 后按原顺序
    append history/recorder，再检查执行环境 ``contact_observer.stop_reason``，
    非 ``None`` 立即 break 并返回实际完成步数（已完成步证据保留，不补测）。

    R1-08/R2-04：``deadline_monotonic`` 是**绝对 monotonic 截止时刻**；每个
    物理步（``step_full``）之前与返回之后都检查 ``clock() >= deadline_monotonic``，
    到期立即停止并返回实际完成步数（不补步、不重置预算），同时通过
    ``timed_out_flag`` 向编排层传递超时事实。

    R2-05：``cancellation`` 令牌在循环头与 ``step_full`` 返回后检查；已取消
    时停止新增普通步，已完成步保留，并通过 ``cancelled_flag`` 传递取消事实。
    取消优先于超时。

    R3-04：每个物理步记录完成后读取 ``sim_component.execution_stop_reason``；
    非空（观察器故障/禁止接触/X 墙锁存等）时把原因追加到
    ``execution_stop_flag``、保留已完成步证据并立即停止；同一边界的取消/
    超时事实仍会补查并保留（结果层按安全优先归因）。

    Args:
        execution: 执行环境（需 ``NQ``/``NU``/``step_full``/``get_arm_state``）。
        sim_component: 轨迹 history 宿主（六类：X/U/ball_pos/ball_vel/
            tcp_speed/tau；旧四类替身回退）。
        is_position_mode: 位置模式用关节角保持，否则用力矩 PD。
        dt: 控制周期（秒）。
        total_horizon: 主评估段步数（用于 recorder 时间戳）。
        follow_through_steps: 随挥步数（用于 recorder 时间戳）。
        recorder: 轨迹记录器或 ``None``。
        deadline_monotonic: 绝对 monotonic 截止时刻；None 表示不设期限。
        clock: 单调时钟注入（默认 ``time.monotonic``，测试可替换）。
        timed_out_flag: 可变单元素列表；deadline 到期时追加 ``True``。
        cancellation: 协作取消令牌；None 表示不接收取消信号。
        cancelled_flag: 可变单元素列表；取消生效时追加 ``True``。
        execution_stop_flag: 可变列表；执行组件锁存安全停止原因时追加该原因
            （R3-04，供编排层写回 ``run_metrics["execution_stop_reason"]``）。

    Returns:
        实际执行步数（无观测停止/未到期/未取消时为 ``_POST_HIT_STEPS``；观测
        停止、deadline 到期或取消时为已完成步数，可能为 0）。
    """
    nq = int(execution.NQ)
    nu = int(execution.NU)
    ctrl_range = execution.model.actuator_ctrlrange
    x_current = np.asarray(execution.get_arm_state(), dtype=np.float64).copy()

    # B3/S4：击打后保持段同样属于真实执行物理步，进入前先声明 post_hit 相位
    # （begin_phase 幂等且只能向前；recovery 相位由 recovery 侧另行设置）。
    observer = getattr(execution, "contact_observer", None)
    if observer is not None:
        begin_phase = getattr(observer, "begin_phase", None)
        if callable(begin_phase):
            begin_phase("post_hit")

    effective_clock = time.monotonic if clock is None else clock
    completed_steps = 0
    for i in range(_POST_HIT_STEPS):
        # R1-08/R2-04/R2-05：每个物理步前检查绝对 deadline 与取消令牌；
        # 到期/取消立即提前返回，已完成步证据保留，不补步、不重置预算。
        fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
        if fact is not None:
            _flag_terminal_fact(
                fact, timed_out_flag, cancelled_flag, completed_steps
            )
            break
        q_hold = x_current[:nq].copy()
        if is_position_mode:
            u_hold = q_hold.copy()
        else:
            u_hold = 100.0 * (q_hold - x_current[:nq]) \
                - 10.0 * x_current[nq:]
            u_hold = np.clip(
                u_hold,
                ctrl_range[:nu, 0],
                ctrl_range[:nu, 1],
            )
        x_current, ball_pos_post, _ = execution.step_full(u_hold)
        x_current = np.asarray(x_current, dtype=np.float64)
        ball_vel_post = np.asarray(execution.get_ball_vel(), dtype=np.float64)
        # C-004：真实 SimComponent 走统一六类记录（与 execute/advance_ball
        # 同口径同顺序，含 tcp_speed/tau）；历史测试替身只维护四类 legacy
        # history 时保持旧 append 顺序，不新增历史宿主的必须方法。
        record_histories = getattr(
            sim_component, "_record_step_histories", None,
        )
        if callable(record_histories):
            record_histories(x_current, u_hold, ball_pos_post, ball_vel_post)
        else:
            sim_component.X_history.append(x_current.copy())
            sim_component.U_history.append(
                np.asarray(u_hold, dtype=np.float64).copy()
            )
            sim_component.ball_pos_history.append(
                np.asarray(ball_pos_post, dtype=np.float64).copy()
            )
            sim_component.ball_vel_history.append(ball_vel_post.copy())
        completed_steps += 1
        if recorder is not None:
            step_idx = total_horizon + follow_through_steps + i
            recorder.record(
                q_desired=q_hold.copy() if is_position_mode else None,
                q_actual=x_current[:nq].copy(),
                timestamp=step_idx * dt,
                tcp_pos=np.asarray(execution.get_ee_pos(), dtype=np.float64),
                ball_pos=np.asarray(ball_pos_post, dtype=np.float64),
                u=np.asarray(u_hold, dtype=np.float64).copy(),
            )
        # MC-06/11：击打后保持段也是真实物理步进，在本步 history/recorder 记录
        # 完成后运行与 SimComponent.execute 相同的 X 墙 POST-step 判定（同一
        # 实现 ``check_x_wall_stop``，不复制墙参数/比较式）。判定必须放在记录
        # 之后：其内部会刷新执行组件运动学，提前调用会把 recorder 写入的
        # tcp_pos 由“陈旧一步”改为“新鲜”，破坏 T0 逐位不变（S4 定位的回归）。
        # 锁存只写结构化停止原因，本步记录仍恰写一次，不推回、不补步；下方
        # 统一停止检查在本步记录完成后退出。
        check_x_wall_stop = getattr(sim_component, "check_x_wall_stop", None)
        if callable(check_x_wall_stop):
            check_x_wall_stop()
        # B3/S4：已完成步的 history/recorder 记录保留；观测器一旦锁存停止原因
        # 立即截断后续未滤波控制步进，并把实际完成步数返回给编排层。
        # R3-04：执行组件锁存的执行侧安全停止原因优先于 observor 检查：先记录
        # 安全事实并补查同一边界的取消/超时事实（允许并存），再立即停止。
        execution_stop_reason = _execution_stop_reason_of(sim_component)
        if execution_stop_reason is not None:
            if execution_stop_flag is not None:
                execution_stop_flag.append(execution_stop_reason)
            logger.warning(
                "击打后保持段已完成 %d 步后命中执行侧停止原因（%s），提前返回",
                completed_steps,
                execution_stop_reason,
            )
            fact = _terminal_fact(
                deadline_monotonic, effective_clock, cancellation
            )
            if fact is not None:
                _flag_terminal_fact(
                    fact, timed_out_flag, cancelled_flag, completed_steps
                )
            break
        if observer is not None and getattr(observer, "stop_reason", None) is not None:
            break
        # R2-04/R2-05：本次物理步已完整返回并记录，立即在返回边界补查终态
        # 事实——末步返回时恰好到期/取消也必须锁存，不能等下一轮循环头。
        fact = _terminal_fact(deadline_monotonic, effective_clock, cancellation)
        if fact is not None:
            _flag_terminal_fact(
                fact, timed_out_flag, cancelled_flag, completed_steps
            )
            break
    return completed_steps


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
        deadline_monotonic=deadline_monotonic,
        clock=clock,
        cancellation=cancellation,
    )
