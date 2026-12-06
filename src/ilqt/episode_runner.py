"""通用管线编排器 — 组合感知/规划/安全/执行组件。

仿真和真机共用此类，差异仅在注入的组件不同。
支持 6 个可选 hook 槽（``pre_plan``/``post_plan``/``post_exec``/
``on_unsafe``/``on_done``/``on_executed``），允许在不动管线代码的情况下插入
自定义逻辑；``on_executed`` 在 ``execute`` 完整返回后、执行侧停止/取消/超时
判定之前运行，用于每物理步记录。
"""
from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src.ilqt.run_control import cancellation_requested, deadline_reached

#: timed 模式中不经控制器计划、必须走 execute_unplanned 的控制来源。
_UNPLANNED_CONTROL_SOURCES = frozenset(
    {"startup_hold", "policy_stop", "planner_failure"}
)
# R2-03：这些来源代表真实的已接纳/计划控制，必须按 ACTIVE 相位准备事实；
# 仅 startup_hold/hold/waiting 属于 WAIT 相位。
_ACTIVE_CONTROL_SOURCES = frozenset(
    {
        "accepted_plan",
        "planned",
        "jt",
        "buffer_fallback",
        "follow_through",
        "degraded_plan",
    }
)

if TYPE_CHECKING:
    from src.ilqt.components.protocols import (
        ExecutorComponent,
        PerceptionComponent,
        SafetyComponent,
        TimedExecutorComponent,
    )
    from src.ilqt.mpc_controller import MPCController
    from src.ilqt.run_control import CancellationToken
    from src.perception.types import BallEstimate

logger = logging.getLogger(__name__)


def _advance_ball_with_deadline(
    advance: Callable[..., int],
    elapsed_s: float,
    deadline_monotonic: float | None,
    cancellation: CancellationToken | None = None,
) -> int:
    """调用执行器 ``advance_ball``；实现支持时透传绝对 deadline 与取消令牌。

    首飞推进是执行链内部的多步循环（``SimComponent.advance_ball`` 会逐物理步
    推进），必须让该内部循环共享调用方折算一次的绝对截止时刻，并接收同一
    协作取消令牌，否则只能在整段推进返回后才观测超时/取消。旧执行器/测试
    替身只接受 ``elapsed_s`` 一个位置参数，因此仅在签名支持对应关键字
    （或 ``**kwargs``）时以关键字透传，保持既有调用面逐字兼容；未提供
    deadline/取消令牌时与原调用完全一致。

    Args:
        advance: 执行器 ``advance_ball`` 可调用对象。
        elapsed_s: 需要推进的墙钟时长（秒）。
        deadline_monotonic: 绝对 ``time.monotonic()`` 截止时刻；``None``
            表示不设期限。
        cancellation: 协作取消令牌；``None`` 表示不接收取消信号。

    Returns:
        ``advance_ball`` 返回的实际完成物理步数。
    """
    parameters: Mapping[str, inspect.Parameter]
    try:
        parameters = inspect.signature(advance).parameters
    except (TypeError, ValueError):  # pragma: no cover - 防御式兜底
        parameters = {}
    accepts_var_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    accepts_deadline = "deadline_monotonic" in parameters or accepts_var_keyword
    accepts_cancellation = "cancellation" in parameters or accepts_var_keyword
    kwargs: dict[str, object] = {}
    if accepts_deadline and deadline_monotonic is not None:
        kwargs["deadline_monotonic"] = deadline_monotonic
    if accepts_cancellation and cancellation is not None:
        kwargs["cancellation"] = cancellation
    if kwargs:
        return advance(elapsed_s, **kwargs)
    return advance(elapsed_s)


def _build_control_record(
    *,
    step_count: int,
    result: Any,
    controller_u: Any,
    executor_input_u: Any,
    call_status: str,
    reason: str | None = None,
) -> dict[str, object]:
    """构造单步控制/执行证据记录（中性 dict，不含 actuator 力矩口径）。

    ``controller_u`` 是 ``MPCStepResult.u_cmd`` 原样（规划器输出）；
    ``executor_input_u`` 是安全滤波/后处理后真正交给 ``execute`` 的数组。
    两者差异表示执行前发生过改写，不得把 ``executor_input_u`` 称作最终
    actuator ctrl 或实际力矩（环境内仍可能裁剪/转 PD 力矩）。

    ``control_source`` / ``plan_id`` / ``accepted_buffer_index`` 由
    ``MPCStepResult`` 正式提供（B3/T8 合同）；这里用 ``getattr`` 兼容既有
    测试替身，缺失时记 ``unknown``/None 而不伪造来源。

    Args:
        step_count: 当前 episode 步号（与 ``StepContext.step_count`` 同源）。
        result: 本步 ``MPCStepResult``。
        controller_u: 规划器输出的控制指令（原样引用）。
        executor_input_u: 真正交给执行器的控制数组（原样引用）。
        call_status: ``called`` / ``not_called`` / ``started``。
        reason: 未发起执行时的阻挡原因（``unsafe`` / ``cancelled`` /
            ``timeout``）；其余情况为 None。

    Returns:
        可交给证据记录器的中性记录（记录器负责复制与深拷贝）。
    """
    record: dict[str, object] = {
        "episode_step": int(step_count),
        "phase": getattr(result, "phase", None),
        "plan_id": getattr(result, "plan_id", None),
        "accepted_buffer_index": getattr(result, "accepted_buffer_index", None),
        "control_source": getattr(result, "control_source", "unknown"),
        "controller_u": controller_u,
        "executor_input_u": executor_input_u,
        "call_status": call_status,
    }
    if reason is not None:
        record["reason"] = reason
    return record


class _TimedStepView:
    """轻量属性视图：把映射字段暴露为属性（WAIT 步证据/on_done 兼容）。

    timed 模式中部分“无控制器”的等待步没有 ``MPCStepResult``；证据构造与
    ``on_done`` hook 只按属性读取字段，因此用本视图承载同一组字段，避免
    伪造控制器结果，也不改变 hook 的既有访问面。
    """

    def __init__(self, fields: Mapping[str, object]) -> None:
        self.__dict__.update(fields)


class EpisodeRunner:
    """通用管线编排器 — 组合 4 个组件 + 6 个可选 hook。

    管线流程（每步）:
        1. perception.observe(step, now=时间) → 本边界唯一一次采样接纳；
           perception.get_ball_estimate(step, state_at=时间) → (pos, vel)
           （查询纯只读，重复查询不推进/不改写估计器后验）
        2. executor.get_arm_state() → arm_state
        → [pre_plan_hooks]         ← 可插入在线估计/自适应参数
        3. mpc.step(ball_pos, ball_vel, arm_state) → MPCStepResult
        → [post_plan_hooks]        ← 可修改 u_cmd / 插入外部扰动
        4. safety.filter(u_cmd, arm_state) → (safe_u, is_safe)
        → if not is_safe: [on_unsafe_hooks]; break
        5. executor.execute(safe_u) 完整返回后立即:
        → [on_executed_hooks]      ← 记录类职责（轨迹/球速），先于停止判定

    B3/T8：``objective_evidence`` 非空时，execute 前写 ``started``、完整返回后
    立即写 ``completed``（先于 ``on_executed_hooks``）；只有 execute 自身抛
    ``BaseException`` 才写 ``raised`` 后原样重抛，hook 抛错仍保持 completed。
        6. 判定执行侧停止 / execute 后取消 / execute 后超时
        → [post_exec_hooks]        ← 仅“完整通过上述判定”的步，保持旧语义

    每个可协作返回的边界还会检查协作式取消（优先）/绝对软 deadline，
    命中即锁存终止事实并停止新增普通步（见 :meth:`EpisodeRunner.run`）。

    episode 结束时:
        → [on_done_hooks]
    """

    def __init__(
        self,
        mpc: MPCController,
        perception: PerceptionComponent,
        safety: SafetyComponent,
        executor: ExecutorComponent,
        pre_plan_hooks: list[Callable] | None = None,
        post_plan_hooks: list[Callable] | None = None,
        post_exec_hooks: list[Callable] | None = None,
        on_unsafe_hooks: list[Callable] | None = None,
        on_done_hooks: list[Callable] | None = None,
        on_executed_hooks: list[Callable] | None = None,
        objective_evidence: Any | None = None,
    ) -> None:
        """注入 4 个组件 + 6 个可选 hook 列表。

        Args:
            mpc: MPC 规划控制器。
            perception: 球感知组件。
            safety: 安全滤波组件。
            executor: 执行组件（含指标汇总）。
            pre_plan_hooks: 规划前调用（感知后），可读取/修改臂状态和球状态。
            post_plan_hooks: 规划后调用（安全前），可修改 u_cmd。
            post_exec_hooks: 执行后调用，可追加自定义指标到 ctx.metrics；
                仅在既非执行侧停止、也未命中 execute 后取消/超时的步运行
                （旧语义逐字保留）。
            on_unsafe_hooks: 安全检查失败时调用。
            on_done_hooks: episode 结束时调用。
            on_executed_hooks: ``execute`` 确认完整返回后立即调用（执行侧
                停止/取消/超时判定之前）。用于“每个真实物理步恰好一条记录”
                的记录类职责（轨迹 recorder、球速 history），保证停止步也
                落帧；hook 不得追加物理步，也不得改变停止原因优先级。
            objective_evidence: 可选执行证据记录器，必须满足
                :class:`~src.ilqt.components.protocols.ExecutionCallEvidence`
                的 ``begin_execute``/``complete_execute``/``fail_execute``，
                并可选提供 ``record_consumed``。``None``（默认）时完全保持
                旧行为；记录器自身抛错只记日志，不改变执行/异常语义。
        """
        self._mpc = mpc
        self._perception = perception
        self._safety = safety
        self._executor = executor
        self._pre_plan_hooks = pre_plan_hooks or []
        self._post_plan_hooks = post_plan_hooks or []
        self._post_exec_hooks = post_exec_hooks or []
        self._on_unsafe_hooks = on_unsafe_hooks or []
        self._on_done_hooks = on_done_hooks or []
        self._on_executed_hooks = on_executed_hooks or []
        # B3/T8：目标/执行证据记录器（窄协议 duck typing；None 时零开销）。
        self._objective_evidence = objective_evidence
        # S11/C-002：协作式 soft deadline 命中标志；每次 run 开始时复位。
        self._timed_out = False
        # R2-05：协作式取消命中标志（与超时互斥、取消优先）；每次 run 复位。
        self._cancelled = False
        # R1-08：控制器可见的规划失败锁存（outcome=error）；每次 run 开始时复位。
        # 与“不可达”（ball_unreachable）区分：后者不是规划失败。
        self._planning_failed = False
        self._planner_error: str | None = None
        # R3-03：真实调用边界的“本次读取时刻”提供者；None 时按物理步时域
        # （``offset + step·dt``）换算，仿真/真值路径保持原语义。
        self._ball_now_provider: Callable[[], float] | None = None

    @property
    def timed_out(self) -> bool:
        """最近一次 ``run`` 是否因协作式软 deadline 到期而停止。"""
        return self._timed_out

    @property
    def _stop_latched(self) -> bool:
        """是否已锁存协作式终止事实（取消或超时）。"""
        return self._cancelled or self._timed_out

    def _stop_requested(
        self,
        deadline_monotonic: float | None,
        cancellation: CancellationToken | None,
    ) -> str | None:
        """返回本协作边界命中的终止原因，未命中返回 ``None``。

        检查顺序固定为取消优先于超时（与
        :func:`src.sim.episode.results.finalize_execution_status` 的
        ``cancelled > timed_out`` 优先级一致）；未设置 deadline 时不会读取
        单调时钟（保持“无 deadline 不调用 clock”的既有合同）。

        Args:
            deadline_monotonic: 绝对 ``time.monotonic()`` 截止时刻；``None``
                表示未设置预算。
            cancellation: 可选协作式取消令牌；``None`` 表示不可取消。

        Returns:
            ``"cancelled"``（取消已置位）、``"timeout"``（绝对 deadline 已到期）
            或 ``None``（继续执行）。
        """
        if cancellation_requested(cancellation):
            return "cancelled"
        if deadline_reached(deadline_monotonic, clock=time.monotonic):
            return "timeout"
        return None

    def _latch_stop(self, stop_reason: str) -> None:
        """锁存协作式终止事实（``cancelled``/``timeout`` 互斥且取消优先）。

        Args:
            stop_reason: :meth:`_stop_requested` 命中的终止原因。
        """
        if stop_reason == "cancelled":
            self._cancelled = True
        elif stop_reason == "timeout":
            self._timed_out = True

    def _timed_record_cooperative_fact(
        self,
        deadline_monotonic: float | None,
        cancellation: CancellationToken | None,
    ) -> None:
        """保留与硬安全停止并存的取消/超时事实（R1-07）。

        硬安全停止优先于取消/超时归因，但取消/超时事实不得被覆盖删除；
        metrics 中的 ``cancelled``/``timed_out`` 需与其并存。

        Args:
            deadline_monotonic: 绝对软 deadline。
            cancellation: 协作取消令牌。
        """
        if cancellation_requested(cancellation):
            self._cancelled = True
        elif deadline_reached(deadline_monotonic, clock=time.monotonic):
            self._timed_out = True

    def _planning_failure_text(self, mpc: Any = None) -> str | None:
        """返回控制器可见的规划失败文本；未失败或仅“不可达”时返回 ``None``。

        真实 ``MPCController`` 在 ``outcome="error"`` 时置 ``planning_failed=True``
        且 ``done=True``，并把 ``planner_error`` 设为错误文本；而
        ``outcome="unreachable"``（``ball_unreachable=True``）只是正常语义的
        终止原因，不算规划失败，不得归一为 ``planner_error``。

        兼容旧控制器/测试替身：若未暴露 ``planning_failed`` 属性，则退化为
        ``planner_error``（或 ``planning_error``）非空判定。
        """
        source = self._mpc if mpc is None else mpc
        # 不可达优先排除，避免把正常终止误判为规划失败。
        if bool(getattr(source, "ball_unreachable", False)):
            return None
        planning_failed = getattr(source, "planning_failed", None)
        if planning_failed is not None:
            if not bool(planning_failed):
                return None
            error = getattr(source, "planner_error", None)
            if error is None:
                error = getattr(source, "planning_error", None)
            return str(error) if error is not None else "planner_error"
        # 旧式控制器没有 planning_failed 属性，只能看错误文本是否存在。
        error = getattr(source, "planner_error", None)
        if error is None:
            error = getattr(source, "planning_error", None)
        return None if error is None else str(error)

    def _latch_planning_failure(self, mpc: Any = None) -> bool:
        """检查并锁存规划失败，返回本回合是否已处于（新锁存或既有）失败态。

        Returns:
            已锁存或本次新锁存规划失败时为 True；否则 False。
        """
        if self._planning_failed:
            return True
        failure = self._planning_failure_text(mpc)
        if failure is None:
            return False
        self._planning_failed = True
        self._planner_error = failure
        logger.error(
            "EpisodeRunner: 检测到规划失败，停止执行（stop_reason=planner_error）：%s",
            failure,
        )
        return True

    # ── B3/T8：执行调用证据写入（窄协议；记录器缺失/抛错时静默跳过）──

    def _call_evidence(
        self,
        method_name: str,
        *args: object,
        suppress_base_exceptions: bool = False,
    ) -> Any | None:
        """调用证据记录器方法，返回其返回值。

        记录器缺失、未实现该方法或自身抛错时返回 ``None`` 并记日志：证据
        记录是次级职责，绝不能改变执行/停止/异常语义（尤其不能覆盖原异常）。

        默认只吞掉 ``Exception``：正常路径上证据层抛出的 ``BaseException``
        （如用户 ``KeyboardInterrupt``）语义不变、照常传播。仅当调用方正在
        处理一个“原异常”、调用证据写入属于异常清理动作时，才传
        ``suppress_base_exceptions=True``：此时任何证据层次级异常（含
        ``KeyboardInterrupt``）都只记日志，原异常对象与 traceback 保持。

        Args:
            method_name: 证据记录器方法名。
            *args: 原样透传的位置参数。
            suppress_base_exceptions: 为 True 时证据层 ``BaseException`` 也
                不再传播（仅用于保留原异常的清理路径）。

        Returns:
            方法返回值；跳过或失败时为 None。
        """
        recorder = self._objective_evidence
        if recorder is None:
            return None
        method = getattr(recorder, method_name, None)
        if method is None:
            return None
        try:
            return method(*args)
        except Exception:
            logger.exception(
                "EpisodeRunner: 目标证据记录失败（method=%s），不影响执行语义",
                method_name,
            )
            return None
        except BaseException:
            if not suppress_base_exceptions:
                raise
            logger.exception(
                "EpisodeRunner: 异常清理期间证据层抛次级异常（method=%s），"
                "保留原异常",
                method_name,
            )
            return None

    def _record_consumed_evidence(self, record: Mapping[str, object]) -> None:
        """登记“控制已消费”事实（MPC 输出已进入安全/执行链路）。"""
        self._call_evidence("record_consumed", record)

    def _record_step_consumption(
        self,
        *,
        step_count: int,
        result: Any,
        call_status: str,
        executor_input_u: Any = None,
        reason: str | None = None,
        suppress_base_exceptions: bool = False,
    ) -> None:
        """登记“本步控制已产生”的消费事实（每个已返回结果的步恰一条）。

        ``mpc.step`` 已返回即代表该步控制已产生；此后任何退出边界（取消/
        超时/规划失败/hook 抛错/安全滤波抛错）都必须保留消费事实，但不制造
        execute 调用：未形成执行输入时 ``executor_input_u=None``，
        ``call_status="not_called"`` 并给出真实 ``reason``。

        Args:
            step_count: 当前步序号（0 基数）。
            result: ``MPC.step`` 返回值（提供 phase/plan_id/控制来源等）。
            call_status: ``"called"`` 或 ``"not_called"``。
            executor_input_u: 安全滤波后实际下发数组；尚未形成时为 None。
            reason: ``not_called`` 的真实原因（取消/超时/不安全/异常等）。
            suppress_base_exceptions: 异常清理路径上吞掉证据层 BaseException。
        """
        self._call_evidence(
            "record_consumed",
            _build_control_record(
                step_count=step_count,
                result=result,
                controller_u=result.u_cmd,
                executor_input_u=executor_input_u,
                call_status=call_status,
                reason=reason,
            ),
            suppress_base_exceptions=suppress_base_exceptions,
        )

    def _begin_execute_evidence(
        self, record: Mapping[str, object],
    ) -> int | None:
        """在 ``execute`` 之前登记调用，返回调用 id；记录失败时返回 None。"""
        call_id = self._call_evidence("begin_execute", record)
        if call_id is None:
            return None
        try:
            return int(call_id)
        except (TypeError, ValueError):
            logger.exception(
                "EpisodeRunner: begin_execute 返回非整数 id=%r，本次调用不记录完成",
                call_id,
            )
            return None

    def _complete_execute_evidence(self, call_id: int | None) -> None:
        """在 ``execute`` 完整返回后立即标记完成（先于 on_executed hooks）。"""
        if call_id is None:
            return
        self._call_evidence("complete_execute", call_id)

    def _fail_execute_evidence(
        self, call_id: int | None, exc: BaseException,
    ) -> None:
        """标记 ``execute`` 自身抛出异常（物理结果未知），随后由调用方重抛。

        该调用发生在异常清理路径上：证据层任何次级异常（含 ``BaseException``）
        都不得覆盖或替换正在传播的原异常对象/traceback。
        """
        if call_id is None:
            return
        self._call_evidence(
            "fail_execute",
            call_id,
            type(exc).__name__,
            str(exc),
            suppress_base_exceptions=True,
        )

    # ── S5：显式 timing 回合驱动（虚拟延迟、有限发送、停止策略）──

    def _bind_timed_controller(self, package: Any) -> None:
        """在首响应可见后把候选控制器绑定到执行器（同回合仅一次）。

        Args:
            package: ``InitialResponse.release`` 返回的首响应整包。

        Raises:
            RuntimeError: 整包缺少控制器、执行器不支持绑定，或重复绑定不同
                控制器。
        """
        mpc = getattr(package, "mpc", None)
        if mpc is None:
            raise RuntimeError("首响应包缺少候选控制器，无法绑定执行器")
        current = getattr(self, "_mpc", None)
        if current is not None:
            if current is not mpc:
                raise RuntimeError("timed 回合只允许绑定同一候选控制器")
            return
        target = getattr(package, "target", None)
        tube = getattr(target, "initial_hitting_tube", None)
        bind = getattr(self._executor, "bind_controller", None)
        if not callable(bind):
            raise RuntimeError(  # noqa: TRY004 - 缺少能力属于装配错误
                "执行器缺少 bind_controller，无法接入候选控制器"
            )
        bind(mpc, initial_hitting_tube=tube)
        self._mpc = mpc

    def _first_candidate_controller(self, response: object | None) -> Any | None:
        """返回首响应携带的候选控制器（新感知工厂路径；旧路径 None）。"""
        if response is None:
            return None
        controller = getattr(response, "_mpc", None)
        if controller is None:
            controller = getattr(response, "mpc", None)
        if controller is None:
            # 兼容整包尚未 release 的响应（候选挂在包内 ``mpc`` 字段）。
            package = getattr(response, "_package", None)
            controller = getattr(package, "mpc", None)
        return controller

    def _stop_uninstalled_candidate(self, response: object | None) -> None:
        """清理未安装到 runner 的首响应候选控制器（R2-04，恰一次）。

        候选只在 InitialResponse 内、尚未绑定 ``self._mpc`` 时由本方法清理；
        已安装候选由既有 ``self._mpc.stop()`` 负责，不重复停止。按对象身份
        记账，取消/超时/异常/重复调用都只停止一次；清理异常只记日志，不覆盖
        原始异常。
        """
        candidate = self._first_candidate_controller(response)
        if candidate is None or candidate is self._mpc:
            return
        stopped = getattr(self, "_timed_uninstalled_stopped", None)
        if stopped is None:
            stopped = set()
            self._timed_uninstalled_stopped = stopped
        identity = id(candidate)
        if identity in stopped:
            return
        stopped.add(identity)
        stop = getattr(candidate, "stop", None)
        if not callable(stop):
            return
        try:
            stop()
        except BaseException:
            logger.exception("EpisodeRunner: 清理首响应候选控制器异常")

    def _initial_estimate_unavailable_reason(self) -> str | None:
        """返回首估计不可用的真实原因（R2-01：沿源记录，不统一改写）。

        provider 未声明原因时返回 ``None``，由各调用点按自身语义给出兜底
        （位置-only W=None 合同用 ``initial_estimate_requires_serving``，
        其余路径用 ``initial_estimate_not_ready``）。
        """
        reason = getattr(self._perception, "unavailable_reason", None)
        if reason:
            return str(reason)
        return None

    def _serving_unavailable_reason(self) -> str:
        """W=None 未发球终态的首估计不可用原因（R3-03）。

        本计划限定的位置-only 组合（无后验/速度预热中）仍归为
        ``initial_estimate_requires_serving``；已知的传感器未运行、时间映射
        未知等真实原因沿适配边界原样透传，不伪装成可由发球解决。

        Returns:
            供 ``timing_initial_estimate.unavailable_reason`` 记录的原因。
        """
        reason = self._initial_estimate_unavailable_reason()
        if reason in (None, "no_observation", "velocity_warming_up"):
            return "initial_estimate_requires_serving"
        return reason

    def _accepts_ball_estimate(self, method: Any) -> bool:
        """判断控制器方法是否接受 ``ball_estimate`` 关键字（fake 兼容）。"""
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            return False
        return any(
            name == "ball_estimate"
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for name, parameter in parameters.items()
        )

    def _provider_estimates_from_observations(self) -> bool:
        """判断 provider 是否由观测派生球估计（R2-03a）。

        真值 provider（如无门控的 ``SimPerception``）显式声明
        ``estimates_from_observations=False``，其快照按既有真值读值路径处理；
        其余 provider（门控仿真、真机适配、直接显式构造）默认按快照进入估计
        模式，保证直接构造路径也不丢同一快照。

        Returns:
            True 表示按观测估计快照贯穿 start/step 与记录。
        """
        marker = getattr(self._perception, "estimates_from_observations", None)
        if marker is None:
            return True
        return bool(marker)

    def _timed_release(
        self, response: Any, *, physical_step: int, runtime_s: float
    ) -> str:
        """消费一次首响应整包，返回 ``applied``/``ignored``/``error``/``unreachable``。

        R1-02 顺序固定：先让控制器接纳结果，只有 ``applied`` 才绑定执行器；
        普通过期/空前缀的 ``ignored`` 保留未绑定控制器作规划服务，由宿主在
        绝对物理步边界从当前观测重提，拒绝结果不得被当作目标使用。

        Args:
            response: ``InitialResponse`` 实例。
            physical_step: 释放边界对应的发球后物理步数。
            runtime_s: 释放边界的虚拟运行时间（秒）。

        Returns:
            分类状态字符串。
        """
        advance = getattr(response, "advance_to", None)
        if callable(advance):
            advance(float(runtime_s))
        package = response.release()
        if package is None:
            return "ignored"
        outcome = str(getattr(package, "outcome", "ok"))
        # S9/F-03：记录真实交付边界（package 实际交给宿主的时刻）。
        # 报告的 visible 事实随实际交付（release）产生，与是否发球（served）
        # 无关：已交付未发球的路径同样保留 visible；未交付路径仍由 metrics
        # 导出 disposition，不提前泄漏私有错误。
        self._timed_release_boundary_runtime_s = float(runtime_s)
        self._timed_release_boundary_physical_step = int(physical_step)
        self._timed_release_boundary_outcome = outcome
        self._timed_released_package = package
        package_mpc = getattr(package, "mpc", None)
        if package_mpc is not None:
            self._planning_ledger_mpc = package_mpc
        if outcome == "unreachable":
            return "unreachable"
        if outcome == "error":
            self._planning_failed = True
            self._planner_error = str(
                getattr(package, "error", "timed_first_response_error")
            )
            return "error"
        mpc = getattr(package, "mpc", None)
        if mpc is None:
            self._planning_failed = True
            self._planner_error = "timed_first_response_missing_controller"
            return "error"
        self._planning_ledger_mpc = mpc
        status = str(
            mpc.accept_timed_result(
                package.result,
                physical_step=int(physical_step),
                host_runtime_s=float(runtime_s),
            )
        )
        if status == "applied":
            self._timed_attach_controller(mpc, package)
            return "applied"
        if status in ("error", "unreachable"):
            # R2-08：此处尚未绑定 self._mpc，必须显式传入来源控制器，
            # 否则首求解错误只会终止而不留下 planning_failed/planner_error。
            self._latch_planning_failure(mpc)
            return status
        self._mpc = mpc
        return "ignored"

    def _sync_completed_execute_calls(self) -> None:
        """把执行器权威“完整返回 execute 次数”同步到 runner 内部计数。

        R3-03：on_executed/post hook 或 history 记录抛错时，runner 的局部
        计数不能落后于执行器已真实完成的事实；异常日志与证据必须使用该
        权威值。
        """
        completed = getattr(self._executor, "completed_execute_count", None)
        if isinstance(completed, int) and not isinstance(completed, bool):
            self._timed_completed_execute_calls = int(completed)

    def _timed_set_window(self, physical_step: int, total_steps: int) -> None:
        """为当前物理步设置有限恢复窗口（剩余主预算 T−n、尾段 0）。"""
        from src.ilqt.components.predictive_safety import RecoveryWindow

        set_window = getattr(self._safety, "set_recovery_window", None)
        if not callable(set_window):
            return
        if physical_step >= total_steps:
            set_window(None)
            return
        set_window(
            RecoveryWindow.for_braking_continuation(
                physical_step=int(physical_step),
                total_steps=int(total_steps),
            )
        )

    def _timed_executor(self) -> TimedExecutorComponent:
        """把执行器视图收紧为 timed 扩展接口（仅 run_timed 内部使用）。"""
        return cast("TimedExecutorComponent", self._executor)

    def _timed_begin_observation_phases(self) -> None:
        """把接触观测器从 ``initial`` 推进到执行相位。

        旧路径由 ``SimComponent.execute`` / ``advance_ball`` 自动推进相位；
        timed 分支用 ``execute_unplanned`` 执行无计划物理步，不会触发相位推进，
        若不显式推进，观察器会因“只有 initial 相位却已有执行物理步”判为
        证据不完整（fail-closed）。本 helper 允许同相重复调用。
        """
        env = getattr(self._executor, "_env", None)
        observer = getattr(env, "contact_observer", None)
        begin_phase = getattr(observer, "begin_phase", None)
        if not callable(begin_phase):
            return
        try:
            begin_phase("first_plan_flight")
            begin_phase("execution")
        except ValueError:
            # 相位只允许向前推进；已处于 execution 之后时保持现状。
            logger.debug("timed 回合观测相位推进跳过（已处于执行相位之后）")

    def _timed_safety_stop(self) -> str | None:
        """读取执行侧硬安全锁存（含装配阶段已经确定的初始禁止接触）。

        旧 ``run`` 的每步执行后都会查 ``executor.execution_stop_reason``；
        timed 模式在 WAIT/ACTIVE/制动三条路径都必须以同一事实为先（R1-07）：
        初始禁止接触在执行器装配时已写入观察器，不得因为“还没有执行步”
        而被忽略。

        Returns:
            结构化停止原因；无停止事实返回 ``None``。
        """
        reason = getattr(self._executor, "execution_stop_reason", None)
        if reason is not None:
            return str(reason)
        env = getattr(self._executor, "_env", None)
        observer = getattr(env, "contact_observer", None)
        initial = getattr(observer, "initial_forbidden_contact", None)
        if initial is True:
            return "observed_forbidden_contact"
        return None

    def _timed_attach_controller(self, mpc: Any, package: Any = None) -> None:
        """把候选控制器接入执行器（仅在首响应已接纳后才允许绑定）。

        R1-02：受理前不得绑定；普通拒绝只保留未绑定的规划服务。本方法
        幂等——同一控制器重复调用不重复绑定。

        Args:
            mpc: 候选控制器对象。
            package: 可选首响应整包（提供 target 的初始 Tube）。
        """
        self._mpc = mpc
        # R2-04：候选已安装到 runner，后续由 self._mpc.stop() 统一负责。
        self._timed_uninstalled_candidate = None
        if getattr(self, "_timed_executor_bound", False):
            return
        tube = None
        target = getattr(package, "target", None) if package is not None else None
        if target is not None:
            tube = getattr(target, "initial_hitting_tube", None)
        if tube is None and getattr(self, "_timed_released_package", None) is not None:
            fallback_target = getattr(
                self._timed_released_package, "target", None,
            )
            tube = getattr(fallback_target, "initial_hitting_tube", None)
        bind = getattr(self._executor, "bind_controller", None)
        if callable(bind):
            bind(mpc, initial_hitting_tube=tube)
            self._timed_executor_bound = True
        enable_contract = getattr(
            self._executor, "enable_timed_phase_contract", None
        )
        if callable(enable_contract):
            # R1-06：绑定后启用滤波/执行同源事实契约（旧路径不启用）。
            enable_contract()

    @staticmethod
    def _timed_phase_for_source(control_source: str) -> str:
        """把控制来源映射为 ``prepare_execution_phase`` 四阶段相位名。

        Args:
            control_source: 控制来源（``planned``/``startup_hold`` 等）。

        Returns:
            ``waiting`` / ``active`` / ``policy_stop`` / ``planner_failure``。
        """
        if control_source in _ACTIVE_CONTROL_SOURCES:
            return "active"
        if control_source == "policy_stop":
            return "policy_stop"
        if control_source == "planner_failure":
            return "planner_failure"
        return "waiting"

    def _timed_execute_checked_step(
        self,
        *,
        step_count: int,
        total_steps: int,
        arm_state: Any,
        ball_pos: Any,
        ball_vel: Any,
        raw_control: Any,
        result: Any,
        phase: str,
        control_source: str,
        trace: list[dict[str, object]],
        serve_runtime_s: float,
        dt: float,
        hook_metrics: dict[str, object],
        deadline_monotonic: float | None,
        cancellation: CancellationToken | None,
    ) -> tuple[bool, str | None]:
        """执行一个受检 timed 物理步（WAIT/ACTIVE/策略停止共用同一边界）。

        顺序与旧 ``run`` 主循环一致：固定恢复窗口 → 安全滤波 → 停止复查 →
        consumed 证据 → begin_execute → 真实执行（计划来源用 ``execute``，
        无计划来源用 ``execute_unplanned``）→ complete → ``on_executed``
        hooks → 执行锁存检查。R1-09：等待/停止/恢复不再绕开证据与 hook。

        Args:
            step_count: 当前发球后绝对物理步 n（0 基数）。
            total_steps: 原评价协议总观察步数 T。
            arm_state: 当前臂状态 [q, qdot]。
            ball_pos: 当前球位置（未知时 None）。
            ball_vel: 当前球速度（未知时 None）。
            raw_control: 控制器/保持律输出（尚未过滤）。
            result: 本步结果对象（提供 phase/控制来源等证据字段）。
            phase: 本步 phase 标记。
            control_source: 控制来源（启动保持/策略停止/规划失败/已接纳计划）。
            trace: 控制来源追溯列表（原地追加）。
            serve_runtime_s: 发球虚拟时刻 L。
            dt: 物理步长（秒）。
            hook_metrics: 回合级自定义指标（hooks 可写）。
            deadline_monotonic: 绝对软 deadline。
            cancellation: 协作取消令牌。

        Returns:
            ``(executed, stop_reason)``：``executed`` 表示是否真实完成一次
            execute；``stop_reason`` 非 None 表示本步后必须终止
            （``unsafe``/``cancelled``/``timeout``/``execution_stop``）。
        """
        from src.ilqt.step_context import StepContext

        self._timed_set_window(step_count, total_steps)
        prepare_phase = getattr(self._executor, "prepare_execution_phase", None)
        if callable(prepare_phase):
            prepare_phase(
                self._timed_phase_for_source(control_source),
                physical_step=int(step_count),
            )
        safe_u, is_safe = self._safety.filter(raw_control, arm_state)
        if not is_safe:
            self._record_step_consumption(
                step_count=step_count, result=result,
                call_status="not_called", reason="unsafe",
            )
            return False, "unsafe"
        stop_request = self._stop_requested(deadline_monotonic, cancellation)
        if stop_request is not None:
            self._latch_stop(stop_request)
            self._record_step_consumption(
                step_count=step_count, result=result,
                call_status="not_called", reason=stop_request,
            )
            return False, stop_request
        ctx = StepContext(
            step_count=step_count,
            arm_state=arm_state,
            ball_pos=ball_pos,
            ball_vel=ball_vel,
            metrics=hook_metrics,
        )
        ctx.mpc_result = result
        ctx.u_cmd = safe_u
        ctx.is_safe = True
        controller_u = getattr(result, "u_cmd", raw_control)
        start_record = _build_control_record(
            step_count=step_count,
            result=result,
            controller_u=controller_u,
            executor_input_u=safe_u,
            call_status="started",
        )
        consumed_record = _build_control_record(
            step_count=step_count,
            result=result,
            controller_u=controller_u,
            executor_input_u=safe_u,
            call_status="called",
        )
        self._record_consumed_evidence(consumed_record)
        call_id = self._begin_execute_evidence(start_record)
        use_unplanned = (
            control_source in _UNPLANNED_CONTROL_SOURCES
            or not getattr(self, "_timed_executor_bound", False)
        )
        try:
            if use_unplanned:
                source = (
                    control_source
                    if control_source in _UNPLANNED_CONTROL_SOURCES
                    else "startup_hold"
                )
                self._timed_executor().execute_unplanned(
                    safe_u,
                    control_source=cast("Any", source),
                    physical_step=step_count,
                )
            else:
                self._executor.execute(safe_u)
        except BaseException as exc:
            self._fail_execute_evidence(call_id, exc)
            # R3-03：即使 execute 抛错，也先同步执行器已真实完成的返回次数。
            self._sync_completed_execute_calls()
            raise
        self._complete_execute_evidence(call_id)
        # R3-03：先固定“完整返回/已真实推进 + trace”事实，再运行可能抛错的
        # on_executed hooks；hook 故障不得抹掉这些证据。
        self._sync_completed_execute_calls()
        # R2-07/R2-09：半帧记录故障（物理已推进但 post-step 记录抛错）的
        # 证据由执行器锁存；runner 按物理步去重后落账，不伪造成功控制。
        record_error = getattr(self._executor, "record_error", None)
        if isinstance(record_error, dict):
            observed_step = record_error.get("physical_step_index")
            known = {
                item.get("physical_step_index")
                for item in self._timed_record_errors
            }
            if observed_step not in known:
                self._timed_record_errors.append(dict(record_error))
        trace.append(
            {
                "physical_step": int(step_count),
                "phase": str(phase),
                "control_source": str(control_source),
                "plan_id": getattr(result, "plan_id", None),
                "accepted_buffer_index": getattr(
                    result, "accepted_buffer_index", None
                ),
                "runtime_s": float(serve_runtime_s)
                + int(step_count) * float(dt),
            }
        )
        try:
            for hook in self._on_executed_hooks:
                hook(ctx)
        except BaseException as exc:
            self._timed_hook_errors.append(
                {
                    "hook": "on_executed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "physical_step": int(step_count),
                }
            )
            raise
        # R1-09：执行侧停止优先于同一边界的取消/超时（安全事实主因）。
        if self._timed_safety_stop() is not None:
            if not self._stop_latched:
                stop_request = self._stop_requested(
                    deadline_monotonic, cancellation
                )
                if stop_request is not None:
                    self._latch_stop(stop_request)
            return True, "execution_stop"
        # 协作终止（取消/超时）在执行后仍然成立时，本步已真实执行并计数，
        # 但不是安全步；返回终止原因供主循环按总步数计入。
        stop_request = self._stop_requested(deadline_monotonic, cancellation)
        if stop_request is not None:
            self._latch_stop(stop_request)
            return True, stop_request
        # 完整通过停止判定的一步才运行外部副作用 hook；hook 后再次以安全
        # 事实优先收尾（hook 可能触发执行侧锁存）。
        try:
            for hook in self._post_exec_hooks:
                hook(ctx)
        except BaseException as exc:
            self._timed_hook_errors.append(
                {
                    "hook": "post_exec",
                    "error": f"{type(exc).__name__}: {exc}",
                    "physical_step": int(step_count),
                }
            )
            raise
        if self._timed_safety_stop() is not None:
            return True, "execution_stop"
        return True, None

    def _ball_query_dt(self) -> float:
        """读取物理步长，用于把步号换算成显式球查询时刻。

        Returns:
            执行世界（或 MPC 配置）的物理步长秒数。

        Raises:
            RuntimeError: 无法从执行器环境/MPC 配置确定步长时抛出，
                避免用猜测的时间语义查询感知。
        """
        env = getattr(self._executor, "_env", None)
        dt = getattr(env, "dt", None)
        if dt is None:
            # R1-14：真实 MPC 只暴露窄只读时间步 config_dt；测试替身仍可
            # 提供 config 快照（fake MPC 的 dt 来源）。
            dt = getattr(self._mpc, "config_dt", None)
        if dt is None:
            config = getattr(self._mpc, "config", None)
            dt = getattr(config, "dt", None)
        if dt is None:
            raise RuntimeError(
                "EpisodeRunner 无法确定物理步长 dt，不能构造球查询时刻"
            )
        return float(dt)

    def _ball_read_time(self, step_count: int) -> float:
        """返回本次球读取应使用的显式时刻（秒，物理/单调时域）。

        R3-03：真实调用边界由 ``now_provider`` 提供“本次读取”的实际时刻，
        每个物理边界的 observe/query 都使用同一次读数；仿真/真值路径
        ``now_provider`` 为 ``None``，沿用发球基准 + 物理步号的时域换算。

        Args:
            step_count: 当前物理步号。

        Returns:
            本次读取时刻（秒）。

        Raises:
            ValueError: provider 返回非有限时刻，拒绝用脏时间查询感知。
        """
        provider = self._ball_now_provider
        if provider is not None:
            value = float(provider())
            if not bool(np.isfinite(value)):
                raise ValueError(
                    f"EpisodeRunner: now_provider 返回非有限时刻 {value!r}"
                )
            return value
        # 首边界等价于发球基准时刻本身，不需要物理步长；这样伪执行器/取消
        # 早退用例（无 dt 来源）仍能先完成首读再走既有终态，不因时域换算
        # 报错改变既有异常/取消语义（R3-03 兼容）。
        if int(step_count) == 0:
            return float(self._ball_state_at_offset)
        return float(self._ball_state_at_offset) + (
            int(step_count) * self._ball_query_dt()
        )

    def _perception_state_at(self, runtime_s: float) -> float:
        """把回合虚拟运行时刻换算为感知/物理执行的明确时域（R1-01）。

        显式 timing 模式的 ``runtime_s`` 是回合虚拟运行时间（发球前不推进
        物理，发球后 ``r = W + n·dt``）；感知 observe/query 只能使用物理执行
        时域（发球前 0、发球后 ``n·dt``）。可见性、D0/截止等调度事实仍用
        ``runtime_s``，两种时间语义不混用。

        Args:
            runtime_s: 回合虚拟运行时间（秒）。

        Returns:
            感知物理时域时刻（秒）。
        """
        serve_runtime = getattr(self, "_serve_runtime", None)
        if serve_runtime is None:
            return 0.0
        return max(0.0, float(runtime_s) - float(serve_runtime))

    def _read_ball_state(
        self, step_count: int, state_at: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """在显式物理时刻接纳一次球样本，并只读查询该时刻估计。

        同一物理边界内 ``observe`` 只调用一次：重复查询不重复加噪/滤波，
        也不推进估计器后验。

        Args:
            step_count: 当前物理步号（供感知组件判定观测/采样身份）。
            state_at: 查询目标时刻（秒），与场景时间语义一致。

        Returns:
            ``(position, velocity)`` 元组；无可用球状态时为 None。
        """
        self._perception.observe(int(step_count), now=float(state_at))
        estimate = self._perception.get_ball_estimate(
            int(step_count), state_at=float(state_at)
        )
        if estimate is None:
            return None
        return (
            np.asarray(estimate.position, dtype=float),
            np.asarray(estimate.velocity, dtype=float),
        )

    def _read_ball_estimate(
        self, step_count: int, state_at: float
    ) -> tuple[BallEstimate | None, tuple[np.ndarray, np.ndarray] | None]:
        """在显式时刻接纳一次样本，返回带溯源信息的只读估计与兼容读值。

        同一物理边界内 ``observe`` 只调用一次：重复的样本身份由门控去重，
        查询不推进后验、不重复加噪。感知模式用本方法拿到首输入快照，交给
        一次性首响应工厂；真值/旧路径用 :meth:`_read_ball_state` 读值。

        Args:
            step_count: 当前物理步号（供感知组件判定采样身份）。
            state_at: 查询目标时刻（秒）。

        Returns:
            ``(estimate, (position, velocity))``；无估计时两者都为 ``None``。
        """
        self._perception.observe(int(step_count), now=float(state_at))
        estimate = self._perception.get_ball_estimate(
            int(step_count), state_at=float(state_at)
        )
        if estimate is None:
            return None, None
        ball = (
            np.asarray(estimate.position, dtype=float),
            np.asarray(estimate.velocity, dtype=float),
        )
        return estimate, ball

    def _timed_braking_observation(
        self,
        *,
        start_step: int,
        total_steps: int,
        dt: float,
        control_source: str,
        deadline_monotonic: float | None,
        cancellation: CancellationToken | None,
        trace: list[dict[str, object]],
        serve_runtime_s: float,
        hook_metrics: dict[str, object] | None = None,
    ) -> tuple[int, int, bool, str | None, str | None]:
        """策略停止/规划失败后的受检制动观察（原制动律、不补步）。

        与主循环共用 ``_timed_execute_checked_step``：每步真实臂状态 →
        执行器侧原 ``braking_control``（含重力前馈与裁剪）→ 本步有限恢复
        窗口（``RecoveryWindow(n, T−n, 0)``）→ 安全滤波 → 仅当安全通过才
        执行；滤波拒绝时不执行未验证制动并立即返回 ``unsafe``。

        Returns:
            ``(step_count, safe_steps, unsafe, execution_stop_reason,
            stop_reason)``。
        """
        from types import SimpleNamespace

        self._timed_begin_observation_phases()
        # R2-07：优先走执行器暴露的单调相位入口，避免从
        # first_plan_flight 直接跨相到 recovery；旧执行器回退到观察器入口。
        advance_recovery = getattr(
            self._executor, "begin_recovery_phase", None
        )
        if callable(advance_recovery):
            advance_recovery()
        else:
            env = getattr(self._executor, "_env", None)
            observer = getattr(env, "contact_observer", None)
            begin_phase = getattr(observer, "begin_phase", None)
            if callable(begin_phase):
                try:
                    begin_phase("recovery")
                except ValueError:
                    logger.debug(
                        "timed 制动观察进入 recovery 相位跳过（相位已在前）"
                    )
        metrics = hook_metrics if hook_metrics is not None else {}
        step_count = int(start_step)
        safe_steps = 0
        unsafe = False
        execution_stop_reason: str | None = None
        stop_reason: str | None = None
        while step_count < int(total_steps):
            safety_reason = self._timed_safety_stop()
            if safety_reason is not None:
                execution_stop_reason = safety_reason
                break
            arm_state = self._executor.get_arm_state()
            runtime_now = float(serve_runtime_s) + step_count * float(dt)
            ball = self._read_ball_state(
                step_count, self._perception_state_at(runtime_now)
            )
            ball_pos = ball[0] if ball is not None else None
            ball_vel = ball[1] if ball is not None else None
            control = self._timed_executor().stop_braking_control(arm_state)
            result = SimpleNamespace(
                phase="policy_stop",
                control_source=control_source,
                plan_id=None,
                accepted_buffer_index=None,
                u_cmd=control,
            )
            executed, step_stop = self._timed_execute_checked_step(
                step_count=step_count,
                total_steps=total_steps,
                arm_state=arm_state,
                ball_pos=ball_pos,
                ball_vel=ball_vel,
                raw_control=control,
                result=result,
                phase="policy_stop",
                control_source=control_source,
                trace=trace,
                serve_runtime_s=serve_runtime_s,
                dt=dt,
                hook_metrics=metrics,
                deadline_monotonic=deadline_monotonic,
                cancellation=cancellation,
            )
            if executed:
                step_count += 1
                if step_stop is None:
                    safe_steps += 1
            if step_stop == "execution_stop":
                execution_stop_reason = self._timed_safety_stop() or (
                    "execution_stop"
                )
                self._timed_record_cooperative_fact(
                    deadline_monotonic, cancellation
                )
                break
            if step_stop is not None:
                if step_stop == "unsafe":
                    unsafe = True
                else:
                    stop_reason = step_stop
                break
        return (
            step_count,
            safe_steps,
            unsafe,
            execution_stop_reason,
            stop_reason,
        )

    def _timed_controller_ready(self) -> bool:
        """timed 控制器是否已进入 ACTIVE（接纳过可行首计划）。

        真实 :class:`MPCController` 暴露 ``timed_has_accepted_plan``；
        旧/替身控制器没有该属性时，以“已由发球/交付边界绑定”为就绪
        依据（绑定发生在 accept 之后，不能先绑定再等待），保持 fail-safe。

        Returns:
            已可提取计划控制时为 True。
        """
        if self._mpc is None:
            return False
        accepted = getattr(self._mpc, "timed_has_accepted_plan", None)
        if accepted is None:
            return True
        return bool(accepted)

    def run_timed(
        self,
        *,
        response: Any | None = None,
        timing: Any,
        serve_runtime_s: float | None,
        observation_steps: int,
        main_cutoff_step: int,
        dt: float,
        max_steps: int = 500,
        plan_deadline_step: int | None = None,
        deadline_monotonic: float | None = None,
        cancellation: CancellationToken | None = None,
        first_response_factory: (
            Callable[[BallEstimate, np.ndarray, int, float], Any] | None
        ) = None,
    ) -> dict[str, Any]:
        """显式 timing 回合主驱动（虚拟延迟、有限发送、停止策略）。

        语义（规范 plan.md §2.2/§3.2/§3.3，R1 修复后）：发球前只推进虚拟
        时钟不推进物理；有限 ``W`` 精确在 ``W`` 发球，``W=None`` 只在有效首
        结果就绪时发球；整包 D0 到时释放，先接纳后绑定，普通拒绝保留未绑定
        规划服务并在绝对边界重提（R1-02）；发球后 ``n`` 为已完成物理步数，
        每步先消费本边界可见结果再判耗尽（R1-04）；安全/执行停止优先于
        取消/超时，违规帧计 total 不计 safe（R1-07）；策略停止/规划失败后
        用原 ``braking_control`` 受检观察到 ``T``（R1-08/09）。

        Args:
            response: 首响应对象（含 ``release_runtime_s``/``release``/
                ``preparation_wall_s``/``timing_snapshot``）；感知模式传
                ``None`` 并用 ``first_response_factory`` 晚构造。
            first_response_factory: 一次性首响应工厂
                ``(estimate, arm_state, physical_step, runtime_s) -> response``。
                仅在拿到合法完整球估计、且尚未发球/发球后观测边界调用一次；
                与 ``response`` 互斥。
            timing: :class:`TimingExperimentSpec`。
            serve_runtime_s: 发球虚拟时刻 ``W``；``None`` 表示等首结果就绪。
            observation_steps: 原评价协议总观察步数 ``T``。
            main_cutoff_step: 主控制截止步数（原 total_horizon + 随挥）。
            dt: 物理步长（秒）。
            max_steps: 旧接口位置参数；timed 模式真实上限是 ``T``。
            plan_deadline_step: 原规划截止步数（原 total_horizon）。
            deadline_monotonic: 绝对软 deadline（墙钟协作边界）。
            cancellation: 协作取消令牌。

        Returns:
            与 :meth:`run` 同形的指标字典，另含 timed 事实键。
        """
        from src.ilqt.plan_timing import TimingExperimentSpec, validate_runtime_s

        if not isinstance(timing, TimingExperimentSpec):
            raise TypeError("timing 必须是 TimingExperimentSpec")
        total_steps = int(observation_steps)
        if total_steps <= 0:
            raise ValueError(
                f"observation_steps 必须为正，收到 {observation_steps!r}"
            )
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0.0:
            raise ValueError(f"dt 必须是有限正数，收到 {dt!r}")
        if serve_runtime_s is not None:
            serve_runtime_s = validate_runtime_s(serve_runtime_s)
        if response is None and first_response_factory is None:
            raise ValueError("run_timed 需要首响应或首响应工厂")
        if response is not None and first_response_factory is not None:
            raise ValueError("run_timed 首响应与首响应工厂不能同时提供")
        release_runtime = None
        if response is not None:
            release_runtime = getattr(response, "release_runtime_s", None)
            if release_runtime is not None:
                release_runtime = validate_runtime_s(
                    release_runtime, name="release_runtime_s"
                )
            if serve_runtime_s is None and release_runtime is None:
                raise ValueError("W=None 时 D0 必须有限（规范 §2.2）")
        if int(main_cutoff_step) <= 0:
            raise ValueError(
                f"main_cutoff_step 必须为正，收到 {main_cutoff_step!r}"
            )
        plan_deadline = (
            int(main_cutoff_step)
            if plan_deadline_step is None
            else int(plan_deadline_step)
        )
        if plan_deadline <= 0:
            raise ValueError(
                f"plan_deadline_step 必须为正，收到 {plan_deadline_step!r}"
            )

        self._timed_out = False
        self._cancelled = False
        self._planning_failed = False
        self._planner_error = None
        self._timed_released_package = None
        self._timed_record_errors: list[dict[str, object]] = []
        self._timed_hook_errors: list[dict[str, object]] = []
        self._timed_executor_bound = False
        # R3-03：完整返回的 execute 次数在 hook 之前固定。
        self._timed_completed_execute_calls = 0
        # R3-04.3：首响应可能未绑定执行控制器（error/未交付），其权威账本
        # 仍要从已可见整包/规划服务导出，不能因未绑定而丢失 request0。
        self._planning_ledger_mpc = None
        if hasattr(self._perception, "reset"):
            self._perception.reset()

        perception_mode = first_response_factory is not None
        t_start = time.perf_counter()
        arm_state = self._executor.get_arm_state()
        initial_estimate: BallEstimate | None = None
        if perception_mode:
            # 感知模式：首帧只接纳一次；位置-only 首帧不构成 no_ball 终态，
            # 交给有限 W / 规划截止分支按原等待安全路径处理。
            initial_estimate, ball = self._read_ball_estimate(0, 0.0)
        else:
            ball = self._read_ball_state(0, 0.0)
        if ball is None and not perception_mode:
            logger.error("EpisodeRunner: 初始球状态不可用")
            # R1-04：no_ball 早退发生在首响应准备链已开始之后，必须仍保留
            # 0 号来源与“未交付”disposition（不伪造 visible/apply/plan_id）。
            metrics_no_ball: dict[str, Any] = {
                "total_steps": 0,
                "safe_steps": 0,
                "error": "no_ball",
                "stop_reason": "no_ball",
                "unsafe": False,
                "timing_first_response_delivery": {
                    "released": False,
                    "release_runtime_s": None,
                    "release_physical_step": None,
                    "release_outcome": None,
                    "served": False,
                    "serve_runtime_s": None,
                    "visible_runtime_s": None,
                    "visible_physical_step": None,
                    # R2-02：有限 D0 但提前结束属于“可见前结束”；
                    # 只有 D0=None（永不交付）才是 never_visible。
                    "disposition": (
                        "ended_before_visible"
                        if getattr(response, "release_runtime_s", None)
                        is not None
                        else "never_visible"
                    ),
                },
            }
            snapshot_fn = getattr(response, "timing_snapshot", None)
            if callable(snapshot_fn):
                try:
                    metrics_no_ball["timing_initial_response"] = (
                        snapshot_fn()
                    )
                except Exception:
                    logger.exception(
                        "EpisodeRunner: 首响应 0 号时序快照失败"
                    )
            return metrics_no_ball

        hook_metrics: dict[str, object] = {}
        trace: list[dict[str, object]] = []
        served = False
        serve_at: float | None = None
        step_count = 0
        safe_steps = 0
        unsafe = False
        execution_stop_reason: str | None = None
        stop_reason: str | None = None
        release_done = False
        release_outcome: str | None = None
        release_physical_step: int | None = None
        first_plan_applied = False
        first_plan_s = 0.0
        observation_complete = False
        controller_terminal = False
        completed_execute_calls = 0
        timed_activated = False
        hold_target = getattr(self._executor, "hold_target", None)
        q_hold = (
            np.asarray(hold_target(arm_state), dtype=float).copy()
            if callable(hold_target)
            else np.array(arm_state[: len(arm_state) // 2], copy=True)
        )

        initial_stop = self._timed_safety_stop()
        if initial_stop is not None:
            execution_stop_reason = initial_stop
            stop_reason = "execution_stop"
            self._timed_record_cooperative_fact(
                deadline_monotonic, cancellation
            )

        if stop_reason is None:
            pre_stop = self._stop_requested(deadline_monotonic, cancellation)
            if pre_stop is not None:
                self._latch_stop(pre_stop)
                stop_reason = pre_stop

        no_usable_initial_reason: str | None = None
        pending_factory = first_response_factory
        self._timed_first_estimate = None
        self._timed_first_estimate_step = None
        # R2-01：首次估计的实际就绪边界（虚拟 runtime 与物理步）——由
        # 工厂调用点直接记录，不从 serve_at 反推。
        self._timed_first_estimate_ready_runtime_s: float | None = None
        self._timed_first_estimate_ready_physical_step: int | None = None
        # R2-01：首估计不可用事件（物理步、真实原因）。
        self._timed_initial_unavailable_events: list[tuple[int, str, int]] = []
        # R1-01：发球前感知时域为 0；发球后由 serve_runtime 换算 n·dt。
        self._serve_runtime: float | None = None
        if (
            stop_reason is None
            and pending_factory is not None
            and initial_estimate is not None
        ):
            # 首帧即完整估计：与真值路径同刻构造首响应，D0 从 0 计。
            try:
                response = pending_factory(initial_estimate, arm_state, 0, 0.0)
            except BaseException:
                # R2-04：首工厂位于主 try 之前，异常边界必须覆盖并原样重抛。
                logger.exception("EpisodeRunner: 首响应工厂（首帧）抛出异常")
                raise
            pending_factory = None
            self._timed_first_estimate = initial_estimate
            self._timed_first_estimate_step = 0
            # R2-01：首帧就绪事件发生在 0 号物理步 / runtime=0.0。
            self._timed_first_estimate_ready_runtime_s = 0.0
            self._timed_first_estimate_ready_physical_step = 0
            self._timed_uninstalled_candidate = response
            release_runtime = getattr(response, "release_runtime_s", None)
            if release_runtime is not None:
                release_runtime = validate_runtime_s(
                    release_runtime, name="release_runtime_s"
                )
            if serve_runtime_s is None and release_runtime is None:
                raise ValueError("W=None 时 D0 必须有限（规范 §2.2）")
            factory_stop = self._stop_requested(
                deadline_monotonic, cancellation
            )
            if factory_stop is not None:
                # R1-04：工厂返回后先复查协作边界；命中取消/绝对截止只
                # 锁存事实，不新增 release/apply 规划或执行事件。
                self._latch_stop(factory_stop)
                stop_reason = factory_stop
                self._stop_uninstalled_candidate(
                    self._timed_uninstalled_candidate
                )
                self._timed_uninstalled_candidate = None
        first_terminal: str | None = None
        if stop_reason is None:
            if serve_runtime_s is not None:
                serve_at = float(serve_runtime_s)
                if (
                    response is not None
                    and release_runtime is not None
                    and release_runtime <= serve_at
                ):
                    # C2：D0 是虚拟可见事件，不按准备墙钟 sleep；准备墙钟
                    # 只作为证据保留。真实 deadline/cancel 已在进入本分支
                    # 前检查，释放后仍由主循环逐步检查。
                    release_outcome = self._timed_release(
                        response,
                        physical_step=0,
                        runtime_s=float(release_runtime),
                    )
                    release_done = True
                    release_physical_step = 0
                    first_plan_s = time.perf_counter() - t_start
                    if release_outcome == "applied":
                        first_plan_applied = True
                    elif release_outcome in ("error", "unreachable"):
                        first_terminal = (
                            "planner_error"
                            if release_outcome == "error"
                            else "unreachable"
                        )
            elif response is not None:
                if release_runtime is None:
                    raise ValueError("首响应缺少 release_runtime_s，无法释放")
                release_value = float(release_runtime)
                # C2：W=None 的释放同样是虚拟事件，不等待准备墙钟。
                release_outcome = self._timed_release(
                    response,
                    physical_step=0,
                    runtime_s=release_value,
                )
                release_done = True
                release_physical_step = 0
                first_plan_s = time.perf_counter() - t_start
                if release_outcome == "applied":
                    serve_at = release_value
                    first_plan_applied = True
                elif release_outcome == "error":
                    stop_reason = "planner_error"
                elif release_outcome == "unreachable":
                    stop_reason = "unreachable"
                else:
                    # R1-02（plan.md §3.2 情况②/④）：W=None 且首响应
                    # 仅普通拒绝时没有物理步可重提，也不能借用隐藏
                    # 目标继续规划；未发球结束并记录 no_usable_initial_plan。
                    stop_reason = "no_usable_initial_plan"
            else:
                # W=None 且首输入尚未就绪：发球前不推进物理，样本不会更新，
                # 无法在不伪造速度/不隐藏预演的前提下得到可发球首计划。
                stop_reason = "no_usable_initial_plan"
                # R2-01：只对计划限定的位置-only 组合保留 requires_serving；
                # 其余停止/未知/映射缺失沿 provider 真实原因记录。
                # R3-03：门控预热/no_observation 属位置-only 组合，归为
                # requires_serving；传感器未运行/映射未知等真实原因透传。
                no_usable_initial_reason = self._serving_unavailable_reason()

        # R1-04：release/accept 已完成但尚未 serve/activate 之间，协作
        # 取消或真实截止仍必须生效；已发生的交付事实（released/visible/
        # release_outcome）保留，served 保持 False，不启动未真实发球的
        # timed 激活与主段执行。
        if stop_reason is None:
            post_release_stop = self._stop_requested(
                deadline_monotonic, cancellation
            )
            if post_release_stop is not None:
                self._latch_stop(post_release_stop)
                stop_reason = post_release_stop

        if stop_reason is None and serve_at is not None:
            served = True
            self._timed_begin_observation_phases()
            if timed_activated is False and self._mpc is not None:
                activate = getattr(self._mpc, "activate_timed_serving", None)
                if not callable(activate):
                    raise RuntimeError(
                        "控制器缺少 activate_timed_serving，无法进入 timed 模式"
                    )
                if first_plan_applied:
                    self._timed_attach_controller(
                        self._mpc,
                        getattr(self, "_timed_released_package", None),
                    )
                activate(
                    float(serve_at),
                    physical_step=0,
                    main_cutoff_step=int(main_cutoff_step),
                    # R2-01：首响应已交付（applied 或普通拒绝）即结束等待；
                    # 只有尚未交付（W>D0 发球时）才等待首个整包。
                    first_response_pending=not release_done,
                )
                timed_activated = True
            if first_terminal is not None:
                stop_reason = first_terminal
        serve_runtime_value: float = (
            float(serve_at) if serve_at is not None else 0.0
        )
        # R1-01：感知/查询统一使用物理执行时域（发球后 n·dt）；runtime 仅
        # 用于可见性/D0/截止调度。发球时刻即物理 0。
        self._serve_runtime = (
            float(serve_runtime_value) if served else None
        )

        try:
            while (
                served
                and step_count < total_steps
                and stop_reason is None
            ):
                stop_request = self._stop_requested(
                    deadline_monotonic, cancellation
                )
                if stop_request is not None:
                    self._latch_stop(stop_request)
                    stop_reason = stop_request
                    break
                safety_reason = self._timed_safety_stop()
                if safety_reason is not None:
                    execution_stop_reason = safety_reason
                    stop_reason = "execution_stop"
                    self._timed_record_cooperative_fact(
                        deadline_monotonic, cancellation
                    )
                    break
                if (
                    response is None
                    and pending_factory is not None
                    and (
                        plan_deadline_step is None
                        or step_count < int(plan_deadline_step)
                    )
                ):
                    # n >= H 时不再启动新的首准备（固定时间合同：首计划
                    # 只有在规划截止前就绪才有意义）。
                    estimate_runtime = (
                        serve_runtime_value + step_count * dt_value
                    )
                    estimate_now, _ = self._read_ball_estimate(
                        step_count,
                        self._perception_state_at(estimate_runtime),
                    )
                    if estimate_now is None:
                        # R2-01：逐步记录首估计不可用的真实原因（终态兜底）。
                        self._timed_initial_unavailable_events.append(
                            (
                                int(step_count),
                                self._initial_estimate_unavailable_reason()
                                or "initial_estimate_not_ready",
                                int(step_count),
                            )
                        )
                    if estimate_now is not None:
                        try:
                            response = pending_factory(
                                estimate_now,
                                self._executor.get_arm_state(),
                                int(step_count),
                                float(estimate_runtime),
                            )
                        except BaseException:
                            logger.exception(
                                "EpisodeRunner: 首响应工厂（晚就绪）抛出异常"
                            )
                            raise
                        pending_factory = None
                        self._timed_first_estimate = estimate_now
                        self._timed_first_estimate_step = int(step_count)
                        # R2-01：记录真实就绪（factory 返回）运行时与物理步，
                        # 不用发球时刻反推。
                        self._timed_first_estimate_ready_runtime_s = float(
                            estimate_runtime
                        )
                        self._timed_first_estimate_ready_physical_step = int(
                            step_count
                        )
                        # R2-04：未安装候选在取消/超时/异常路径恰好清理一次。
                        self._timed_uninstalled_candidate = response
                        release_runtime = getattr(
                            response, "release_runtime_s", None
                        )
                        if release_runtime is not None:
                            release_runtime = validate_runtime_s(
                                release_runtime, name="release_runtime_s"
                            )
                        factory_stop = self._stop_requested(
                            deadline_monotonic, cancellation
                        )
                        if factory_stop is not None:
                            # R1-04：工厂返回后先复查协作边界；命中时不
                            # 进入本迭代的 release/apply 分支（R2-04 清理候选）。
                            self._latch_stop(factory_stop)
                            stop_reason = factory_stop
                            self._stop_uninstalled_candidate(
                                self._timed_uninstalled_candidate
                            )
                            self._timed_uninstalled_candidate = None
                            break
                if (
                    not release_done
                    and release_runtime is not None
                    and serve_at is not None
                ):
                    runtime_now = serve_runtime_value + step_count * dt_value
                    if runtime_now + 1e-12 >= float(release_runtime):
                        release_outcome = self._timed_release(
                            response,
                            physical_step=step_count,
                            runtime_s=runtime_now,
                        )
                        release_done = True
                        release_physical_step = step_count
                        first_plan_s = time.perf_counter() - t_start
                        if release_outcome in ("error", "unreachable"):
                            stop_reason = (
                                "planner_error"
                                if release_outcome == "error"
                                else "unreachable"
                            )
                            break
                        if self._mpc is not None:
                            activate = getattr(
                                self._mpc, "activate_timed_serving", None
                            )
                            if not callable(activate):
                                raise RuntimeError(
                                    "控制器缺少 activate_timed_serving，"
                                    "无法进入 timed 模式"
                                )
                            activate(
                                serve_runtime_value,
                                physical_step=int(step_count),
                                main_cutoff_step=int(main_cutoff_step),
                                # 释放边界刚消费过响应：不再等待首响应。
                                first_response_pending=False,
                            )
                            timed_activated = True
                        continue
                if self._planning_failed:
                    stop_reason = "planner_error"
                    break
                controller_ready = self._timed_controller_ready()
                service_result: Any | None = None
                if not controller_ready:
                    # R1-02/R2-01：D0 尚未交付 / 普通拒绝后等待——统一以原
                    # 规划截止结束尝试（等待不重置期限），随后受检停止观察。
                    if step_count >= plan_deadline:
                        stop_reason = "no_usable_initial_plan"
                        no_usable_initial_reason = (
                            self._initial_estimate_unavailable_reason()
                            or "initial_estimate_not_ready"
                        )
                        break
                    # 已交付但仅普通拒绝：保留未绑定规划服务，在真实控制
                    # 边界（宿主按 r = L + n·dt 推进）从当前观测重提；每个
                    # 边界至多一次提交/消费，禁止把虚拟时钟快进到 future
                    # ready（R2-01），也不在发球前阻塞等待。
                    service_mpc = self._mpc
                    if release_done and service_mpc is not None:
                        runtime_service = (
                            serve_runtime_value + step_count * dt_value
                        )
                        service_estimate: BallEstimate | None = None
                        if perception_mode:
                            service_estimate, ball_service = (
                                self._read_ball_estimate(
                                    step_count,
                                    self._perception_state_at(
                                        runtime_service
                                    ),
                                )
                            )
                        else:
                            ball_service = self._read_ball_state(
                                step_count,
                                self._perception_state_at(runtime_service),
                            )
                        arm_service = self._executor.get_arm_state()
                        if ball_service is not None:
                            if service_estimate is not None:
                                service_result = service_mpc.step(
                                    ball_service[0],
                                    ball_service[1],
                                    arm_service,
                                    physical_step=int(step_count),
                                    ball_estimate=service_estimate,
                                )
                            else:
                                service_result = service_mpc.step(
                                    ball_service[0],
                                    ball_service[1],
                                    arm_service,
                                    physical_step=int(step_count),
                                )
                            self._latch_planning_failure(service_mpc)
                            if self._planning_failed:
                                stop_reason = "planner_error"
                                break
                            if bool(
                                getattr(
                                    service_mpc,
                                    "ball_unreachable",
                                    False,
                                )
                            ):
                                stop_reason = "unreachable"
                                break
                            controller_ready = bool(
                                getattr(
                                    service_mpc,
                                    "timed_has_accepted_plan",
                                    True,
                                )
                            )
                            if controller_ready:
                                self._timed_attach_controller(
                                    service_mpc,
                                    getattr(
                                        self,
                                        "_timed_released_package",
                                        None,
                                    ),
                                )
                if not controller_ready:
                    arm_state = self._executor.get_arm_state()
                    runtime_wait = (
                        serve_runtime_value + step_count * dt_value
                    )
                    ball_now = self._read_ball_state(
                        step_count, self._perception_state_at(runtime_wait)
                    )
                    wait_control = self._timed_executor().wait_hold_control(
                        arm_state, q_hold=q_hold
                    )
                    wait_view = _TimedStepView(
                        {
                            "phase": "waiting",
                            "control_source": "startup_hold",
                            "plan_id": None,
                            "accepted_buffer_index": None,
                            "u_cmd": wait_control,
                        }
                    )
                    executed, step_stop = self._timed_execute_checked_step(
                        step_count=step_count,
                        total_steps=total_steps,
                        arm_state=arm_state,
                        ball_pos=(
                            ball_now[0] if ball_now is not None else None
                        ),
                        ball_vel=(
                            ball_now[1] if ball_now is not None else None
                        ),
                        raw_control=wait_control,
                        result=wait_view,
                        phase="waiting",
                        control_source="startup_hold",
                        trace=trace,
                        serve_runtime_s=serve_runtime_value,
                        dt=dt_value,
                        hook_metrics=hook_metrics,
                        deadline_monotonic=deadline_monotonic,
                        cancellation=cancellation,
                    )
                    if executed:
                        step_count += 1
                        completed_execute_calls += 1
                        if step_stop is None:
                            safe_steps += 1
                    if step_stop == "execution_stop":
                        execution_stop_reason = (
                            self._timed_safety_stop() or "execution_stop"
                        )
                        self._timed_record_cooperative_fact(
                            deadline_monotonic, cancellation
                        )
                    if step_stop is not None:
                        if step_stop == "unsafe":
                            unsafe = True
                        else:
                            stop_reason = step_stop
                        break
                    continue
                runtime_step = (
                    serve_runtime_value + step_count * dt_value
                )
                step_state_at = self._perception_state_at(runtime_step)
                step_estimate: BallEstimate | None = None
                if perception_mode:
                    step_estimate, ball = self._read_ball_estimate(
                        step_count, step_state_at
                    )
                else:
                    ball = self._read_ball_state(step_count, step_state_at)
                arm_state = self._executor.get_arm_state()
                if ball is None:
                    stop_reason = "no_ball"
                    break
                if service_result is not None:
                    # R2-01：等待期服务步在同一真实边界接纳后，当边界
                    # 直接使用其控制（不再重复 step/重提）。
                    result = service_result
                elif step_estimate is not None:
                    result = self._mpc.step(
                        ball[0], ball[1], arm_state,
                        physical_step=step_count,
                        ball_estimate=step_estimate,
                    )
                else:
                    result = self._mpc.step(
                        ball[0], ball[1], arm_state,
                        physical_step=step_count,
                    )
                self._latch_planning_failure()
                phase = str(getattr(result, "phase", ""))
                control_source = str(
                    getattr(result, "control_source", "unknown")
                )
                latched_stop = getattr(self._mpc, "timed_stop_reason", None)
                if self._planning_failed:
                    stop_reason = "planner_error"
                    self._record_step_consumption(
                        step_count=step_count,
                        result=result,
                        call_status="not_called",
                        reason="planner_error",
                    )
                    break
                if latched_stop is not None or phase == "policy_stop":
                    stop_reason = str(latched_stop or "plan_exhausted")
                    self._record_step_consumption(
                        step_count=step_count,
                        result=result,
                        call_status="not_called",
                        reason=str(stop_reason),
                    )
                    break
                if phase == "done":
                    terminal_outcome = str(
                        (getattr(result, "info", None) or {}).get(
                            "plan_outcome", ""
                        )
                        or ""
                    )
                    if terminal_outcome == "unreachable" or bool(
                        getattr(self._mpc, "ball_unreachable", False)
                    ):
                        stop_reason = "unreachable"
                        self._record_step_consumption(
                            step_count=step_count,
                            result=result,
                            call_status="not_called",
                            reason="unreachable",
                        )
                        break
                    if terminal_outcome == "error":
                        stop_reason = "planner_error"
                        self._record_step_consumption(
                            step_count=step_count,
                            result=result,
                            call_status="not_called",
                            reason="planner_error",
                        )
                        break
                    # R2-11：控制器正常终态与观察完整性分开记录；
                    # 提前 done（如随挥完成）也是真实 mpc_done。
                    controller_terminal = True
                    stop_reason = "mpc_done"
                    break
                if control_source == "startup_hold" or phase == "waiting":
                    raw_control = self._timed_executor().wait_hold_control(
                        arm_state, q_hold=q_hold
                    )
                    effective_source = "startup_hold"
                else:
                    raw_control = result.u_cmd
                    effective_source = control_source
                executed, step_stop = self._timed_execute_checked_step(
                    step_count=step_count,
                    total_steps=total_steps,
                    arm_state=arm_state,
                    ball_pos=ball[0],
                    ball_vel=ball[1],
                    raw_control=raw_control,
                    result=result,
                    phase=phase,
                    control_source=effective_source,
                    trace=trace,
                    serve_runtime_s=serve_runtime_value,
                    dt=dt_value,
                    hook_metrics=hook_metrics,
                    deadline_monotonic=deadline_monotonic,
                    cancellation=cancellation,
                )
                if executed:
                    step_count += 1
                    completed_execute_calls += 1
                    if step_stop is None:
                        safe_steps += 1
                if step_stop == "execution_stop":
                    execution_stop_reason = (
                        self._timed_safety_stop() or "execution_stop"
                    )
                    self._timed_record_cooperative_fact(
                        deadline_monotonic, cancellation
                    )
                if step_stop is not None:
                    if step_stop == "unsafe":
                        unsafe = True
                    else:
                        stop_reason = step_stop
                    break

            if (
                served
                and step_count < total_steps
                and not self._cancelled
                and not self._timed_out
                and stop_reason
                in {
                    "plan_exhausted",
                    "no_usable_initial_plan",
                    "planner_error",
                    "unreachable",
                    "main_cutoff",
                }
            ):
                brake_source = (
                    "planner_failure"
                    if stop_reason in ("planner_error", "unreachable")
                    else "policy_stop"
                )
                brake_start_step = step_count
                (
                    step_count,
                    brake_safe,
                    brake_unsafe,
                    execution_stop_reason,
                    cut_stop,
                ) = self._timed_braking_observation(
                    start_step=step_count,
                    total_steps=total_steps,
                    dt=dt_value,
                    control_source=brake_source,
                    deadline_monotonic=deadline_monotonic,
                    cancellation=cancellation,
                    trace=trace,
                    serve_runtime_s=serve_runtime_value,
                    hook_metrics=hook_metrics,
                )
                safe_steps += brake_safe
                completed_execute_calls += max(
                    0, step_count - brake_start_step,
                )
                if brake_unsafe:
                    unsafe = True
                # R1-07：硬安全停止是主因，取消/超时只作为并存事实保留，
                # 不得覆盖末帧执行锁存。
                if execution_stop_reason is not None:
                    stop_reason = "execution_stop"
                elif cut_stop is not None:
                    stop_reason = cut_stop
            if served and step_count >= total_steps:
                observation_complete = True
        except BaseException:
            logger.exception(
                "EpisodeRunner.run_timed: 回合执行异常（确认完整返回的 execute "
                "次数=%d），清理控制器后原样重抛",
                self._timed_completed_execute_calls,
            )
            self._stop_uninstalled_candidate(
                getattr(self, "_timed_uninstalled_candidate", None)
            )
            self._timed_uninstalled_candidate = None
            if self._mpc is not None:
                try:
                    self._mpc.stop()
                except BaseException:
                    logger.exception("EpisodeRunner: 异常清理时 mpc.stop 失败")
            raise
        else:
            if self._mpc is not None:
                self._mpc.stop()
            else:
                # R3-01：首响应携带的错误/超期候选若从未 attach，正常终态
                # 也必须闭合所有权；未安装候选与已绑定控制器互斥，不重复 stop。
                uninstalled_candidate = getattr(
                    self, "_timed_uninstalled_candidate", None
                )
                if uninstalled_candidate is not None:
                    self._stop_uninstalled_candidate(uninstalled_candidate)
                    self._timed_uninstalled_candidate = None
            for hook in self._on_done_hooks:
                hook(
                    _TimedStepView(
                        {
                            "step_count": step_count,
                            "arm_state": self._executor.get_arm_state(),
                            "metrics": hook_metrics,
                        }
                    )
                )

        if execution_stop_reason is not None:
            final_stop_reason = "execution_stop"
        elif unsafe:
            final_stop_reason = "unsafe"
        elif self._cancelled:
            final_stop_reason = "cancelled"
        elif self._timed_out:
            final_stop_reason = "timeout"
        elif self._planning_failed:
            final_stop_reason = "planner_error"
        elif controller_terminal and stop_reason in (None, "mpc_done"):
            final_stop_reason = "mpc_done"
        elif stop_reason is None:
            final_stop_reason = (
                "no_usable_initial_plan" if not served else "max_steps"
            )
        else:
            final_stop_reason = str(stop_reason)

        metrics: dict[str, Any] = {
            "total_steps": int(step_count),
            "safe_steps": int(safe_steps),
            "mpc_done": bool(controller_terminal),
            # R2-11：规划/控制器终态与 observation_complete 显式分开。
            "controller_terminal": bool(controller_terminal),
            "first_plan_ms": round(first_plan_s * 1000.0, 1),
            "stop_reason": final_stop_reason,
            "unsafe": bool(unsafe),
            "served": bool(served),
            "serve_runtime_s": serve_at,
            "release_runtime_s": release_runtime,
            "release_outcome": release_outcome,
            "release_physical_step": release_physical_step,
            "observation_complete": bool(observation_complete),
            "timed_out": bool(self._timed_out),
            "cancelled": bool(self._cancelled),
            "planning_failed": bool(self._planning_failed),
            "completed_execute_calls": int(completed_execute_calls),
            "timed_control_trace": trace,
        }
        if self._planner_error is not None:
            metrics["planner_error"] = str(self._planner_error)
        if perception_mode:
            first_estimate = getattr(self, "_timed_first_estimate", None)
            first_estimate_step = getattr(
                self, "_timed_first_estimate_step", None
            )
            estimate_facts: dict[str, object] = {
                "perception_mode": True,
                "first_estimate_available": first_estimate is not None,
                "first_estimate_physical_step": first_estimate_step,
                # R2-01：记录首估计真正就绪（工厂返回）的运行时/物理步；
                # W=None 时就绪可能早于发球，不能用发球时刻反推。
                "first_estimate_ready_runtime_s": getattr(
                    self, "_timed_first_estimate_ready_runtime_s", None
                ),
                "first_estimate_ready_physical_step": getattr(
                    self, "_timed_first_estimate_ready_physical_step", None
                ),
                "initial_unavailable_steps": [
                    {"physical_step": int(step), "reason": str(reason)}
                    for step, reason, _physical_step in getattr(
                        self, "_timed_initial_unavailable_events", []
                    )
                ],
            }
            if first_estimate is not None:
                estimate_facts.update(
                    {
                        "sample_id": tuple(
                            int(value) for value in first_estimate.sample_id
                        ),
                        "observed_at": float(first_estimate.observed_at),
                        "state_at": float(first_estimate.state_at),
                        "source": str(first_estimate.source),
                    }
                )
            if no_usable_initial_reason is not None:
                estimate_facts["unavailable_reason"] = (
                    no_usable_initial_reason
                )
            elif not estimate_facts["first_estimate_available"]:
                estimate_facts["unavailable_reason"] = (
                    self._initial_estimate_unavailable_reason()
                    or "initial_estimate_not_ready"
                )
            metrics["timing_initial_estimate"] = estimate_facts
        if execution_stop_reason is not None:
            metrics["execution_stop_reason"] = str(execution_stop_reason)
        observer = getattr(
            getattr(self._executor, "_env", None), "contact_observer", None,
        )
        sampling_complete = getattr(observer, "sampling_complete", None)
        if sampling_complete is not None:
            metrics["sampling_complete"] = bool(sampling_complete)
        initial_contact = getattr(observer, "initial_forbidden_contact", None)
        if initial_contact is not None:
            metrics["initial_forbidden_contact"] = bool(initial_contact)
        timed_events: dict[str, object] = {
            "schema": "r1d_timing_v1",
            "spec": {
                "prepare_wait_s": timing.prepare_wait_s,
                "first_response_delay_s": timing.first_response_delay_s,
                "replan_delay_cycle_s": tuple(timing.replan_delay_cycle_s),
                "exhaustion_policy": str(timing.exhaustion_policy),
            },
            "served": bool(served),
            "serve_runtime_s": serve_at,
            "release_runtime_s": release_runtime,
            "preparation_wall_s": float(
                getattr(response, "preparation_wall_s", 0.0) or 0.0
            ),
            "first_response_outcome": release_outcome,
            "first_response_physical_step": release_physical_step,
            "observation_steps": total_steps,
            "main_cutoff_step": int(main_cutoff_step),
            "dt": dt_value,
        }
        # C3：事件字典只保留边界事实（spec/发球/释放/准备墙钟/首响应对
        # 象/观察与截止参数），不再携带 control_trace 或 stop/观察/采样
        # 终态副本；报告层按最终事实一次投影这些别名。
        metrics["timing_events"] = timed_events
        # S9/F-03：首响应 0 号来源 = InitialResponse 准备链快照 + 宿主真实
        # 交付边界。ready 只在快照里（D0 资格时刻）；visible 是 package
        # 实际交付给宿主的时刻（release 边界，不要求已发球；serve 独立）；
        # 未交付路径保留 disposition。
        release_boundary_runtime = getattr(
            self, "_timed_release_boundary_runtime_s", None
        )
        release_boundary_step = getattr(
            self, "_timed_release_boundary_physical_step", None
        )
        if not release_done:
            first_disposition = (
                "ended_before_visible"
                if release_runtime is not None
                else "never_visible"
            )
        elif served:
            first_disposition = "served"
        else:
            first_disposition = "released_not_served"
        metrics["timing_first_response_delivery"] = {
            "released": bool(release_done),
            "release_runtime_s": release_boundary_runtime,
            "release_physical_step": release_boundary_step,
            "release_outcome": release_outcome,
            "served": bool(served),
            "serve_runtime_s": None if serve_at is None else float(serve_at),
            # R2-02：released 即有真实交付/可见边界；是否发球（served）
            # 与 serve_runtime_s 独立，不能用 served 抹掉 visible 事实。
            "visible_runtime_s": release_boundary_runtime,
            "visible_physical_step": release_boundary_step,
            "disposition": first_disposition,
        }
        snapshot_fn = getattr(response, "timing_snapshot", None)
        if callable(snapshot_fn):
            try:
                metrics["timing_initial_response"] = snapshot_fn()
            except Exception:
                logger.exception(
                    "EpisodeRunner: 首响应 0 号时序快照失败"
                )
        get_metrics = getattr(self._executor, "get_metrics", None)
        if callable(get_metrics):
            try:
                executor_metrics = get_metrics()
            except Exception:
                logger.exception("EpisodeRunner: executor.get_metrics 失败")
                executor_metrics = {}
            if isinstance(executor_metrics, dict):
                for key, value in executor_metrics.items():
                    if key in ("total_steps", "safe_steps"):
                        continue
                    metrics[key] = value
        # R2-09：完整返回的 execute 次数以执行器只读事实为权威（hook 故障
        # 不掩盖真实完成证据）；同时落最近一次半帧记录故障证据。
        executor_completed = getattr(
            self._executor, "completed_execute_count", None
        )
        if isinstance(executor_completed, int) and not isinstance(
            executor_completed, bool
        ):
            self._timed_completed_execute_calls = int(executor_completed)
        metrics["completed_execute_calls"] = int(
            self._timed_completed_execute_calls
        )
        if self._timed_record_errors:
            metrics["timed_record_errors"] = list(self._timed_record_errors)
        if self._timed_hook_errors:
            metrics["timed_hook_errors"] = list(self._timed_hook_errors)
        metrics.update(hook_metrics)
        # R3-04.3：请求账本来源用“已交付首整包的权威控制器”（可能未绑定到
        # 执行器，例如首求解 error），不能因为未绑定而丢 request0。
        ledger_mpc = getattr(self, "_planning_ledger_mpc", None) or self._mpc
        mode = getattr(ledger_mpc, "_replan_mode", None)
        request_log = getattr(mode, "request_log", None)
        if request_log is not None:
            metrics["timing_request_log"] = list(request_log)
        snapshot = getattr(ledger_mpc, "diagnostic_snapshot", None)
        if callable(snapshot):
            try:
                metrics["timing_diagnostics"] = snapshot()
            except Exception:
                logger.exception("EpisodeRunner: 诊断快照失败")
        logger.info(
            "EpisodeRunner(timed): served=%s W=%s steps=%d/%d safe_steps=%d "
            "stop_reason=%s unsafe=%s observe_complete=%s",
            served,
            serve_at,
            step_count,
            total_steps,
            safe_steps,
            final_stop_reason,
            unsafe,
            observation_complete,
        )
        return metrics

    def run(
        self,
        max_steps: int = 500,
        first_plan_flight: bool = False,
        *,
        deadline_monotonic: float | None = None,
        cancellation: CancellationToken | None = None,
        initial_ball_estimate: BallEstimate | None = None,
        ball_state_at_offset: float = 0.0,
        now_provider: Callable[[], float] | None = None,
    ) -> dict:
        """运行完整 episode。

        Args:
            max_steps: 最大运行步数。
            first_plan_flight: True 时首次规划期间球物理继续飞行（不冻结仿真时间，
                chat12 审稿 C1 实验）。规划完成后按首次规划实际墙钟耗时推进球物理，
                再进入主循环 —— 计算延迟被计入任务时间。
            deadline_monotonic: 绝对 ``time.monotonic()`` 截止时刻；``None``
                （默认）表示不设软期限。该值由调用方折算一次后原样透传，本方法
                不重置、不重新计算预算；设置后还会透传给签名支持
                ``deadline_monotonic`` 的 ``advance_ball``，使首飞推进的多步
                内部循环逐物理步协作退出。
            cancellation: 可选协作式取消令牌（``CancellationToken``）；
                ``None``（默认）表示不可取消。取消优先于超时：同一边界同时
                到期/取消时只锁存取消事实；该令牌同样透传给签名支持
                ``cancellation`` 的 ``advance_ball``（R3-03），使首飞推进的
                内部物理步循环可在取消后立即停止。
            initial_ball_estimate: 感知模式由准备阶段提供的首输入快照。
                非 ``None`` 时本方法不再重置感知、不再重复首次采样/读默认
                球态，并把同一快照交给 ``mpc.start``（同回合 reset 只发生
                一次于准备阶段）；``None``（默认）保持原真值读取路径。
            now_provider: 可选“本次球读取的真实当前时刻”提供者（秒，单调
                时域）。真实入口传入 ``time.monotonic``，使每个物理边界的
                ``observe``/查询使用调用边界实际时刻，避免用
                ``offset + step·dt`` 伪匀步时钟代替真实读数；``None``
                （默认）保持仿真物理步时域。

        协作检查点（每处先查取消、再查绝对 deadline；命中即锁存并立即停止新增
        普通步，不依赖下一轮循环顶）：

            0. ``self._mpc.start(...)`` **调用之前**（MC-12）：预取消/预到期
               时完全不启动规划（零规划、零物理步），``mpc.stop()`` 清理、
               on_done hooks 与 metrics 汇总照常执行，``first_plan_ms`` 记为
               ``0.0``；执行侧已锁存的安全停止原因仍优先归因为
               ``"execution_stop"``。运行中的同步规划不可抢占边界不变；
            1. 首规划返回后；
            2. ``first_plan_flight`` 的 ``advance_ball`` 调用前与返回后；
            3. 主循环顶；
            4. 感知/臂状态读取后；
            5. ``pre_plan`` hook 后；
            6. ``mpc.step`` 返回后（post_plan hook/安全滤波/执行之前）；
            7. ``post_plan`` hook 后（安全滤波之前）；
            8. ``safety.filter`` 返回后（执行之前）；
            9. ``execute`` 返回后（post_exec hook 之前）；
            10. ``post_exec`` hook 后。

            命中语义：当步未到达的后续推进一律不执行；``execute`` 已完整返回
            的当步保留 ``step_count`` 与 ``safe_steps`` 真实计数（检查点 9/10
            命中时同样保留），随后本轮退出；``stop_reason`` 取 ``"timeout"``
            （软 deadline 到期）或 ``"cancelled"``（取消已置位）；``mpc.stop()``
            仍只调用一次；异常路径仍按 E2a 原样重抛（取消/超时不会吞异常）。
            规划失败门控同样让位于已锁存的取消/超时（互斥）。

            R3-04 安全事实保留：``safety.filter`` 返回 ``is_safe=False`` 时先
            记录 ``stopped_unsafe`` 并执行 ``on_unsafe`` hooks，再判定检查点 8
            的协作终态；同一步同时命中 unsafe 与 cancel/timeout 时两类事实都
            保留，终止原因取安全事件（``"unsafe"``）。``execute`` 返回后与
            ``post_exec`` hook 后都先读取 ``executor.execution_stop_reason``：
            非空时该步计入 ``step_count`` 但**不计** ``safe_steps`` 并立即退出
            （违例步真实轨迹保留），不再让同一边界的 cancel/timeout 覆盖安全
            事实；否则再按检查点 9/10 的既有计数规则判定协作终态。

            终止原因优先级（高→低）：``"execution_stop"`` > ``"unsafe"`` >
            ``"cancelled"`` > ``"timeout"`` > ``"planner_error"`` >
            ``"mpc_done"`` > ``"max_steps"`` > ``"no_ball"``；``metrics`` 中
            ``timed_out``/``cancelled`` 事实可与安全原因并存（结果层按
            hard-safety 优先归因，安全失败不被覆盖）。

        Returns:
            metrics dict，含 total_steps/safe_steps/mpc_done/stop_reason/unsafe
            + executor 指标 + hook 追加。未提供 ``deadline_monotonic`` 且未取消时
            ``stop_reason`` 只取以下六种：``"mpc_done"``（MPC 正常完成）、
            ``"planner_error"``（控制器可见规划失败，``outcome=error``；
            不可达 ``ball_unreachable`` 不算）、``"max_steps"``（达到步数
            上限）、``"no_ball"``（球状态不可用）、``"unsafe"``（安全滤波
            拒绝）、``"execution_stop"``（执行侧接触观测结构化停止：真实
            禁止接触、观测故障或执行层 X 墙越界锁存）；提供 deadline 或取消
            令牌时另可能出现 ``"timeout"``（软 deadline 到期）与
            ``"cancelled"``（取消已置位）。仅 ``execution_stop`` 分支额外追加
            ``execution_stop_reason``（``observed_forbidden_contact`` /
            ``observation_error`` / ``x_wall_violation``）与
            ``safety_stop_count=1`` 两个键；仅超时分支额外追加
            ``timed_out=True``；仅取消分支额外追加 ``cancelled=True``（供
            ``results.finalize_execution_status`` 与 phase 归因，取消优先于
            超时）；仅规划失败分支额外追加 ``planning_failed=True`` 与
            ``planner_error=<str>``；正常路径返回键集合保持不变（``unsafe``
            仍仅为既有布尔语义）。

        Raises:
            运行期间（自尝试 ``self._mpc.start(...)`` 起）的异常按原对象与
            traceback 向上传播，不转换为成功/普通失败 metrics。

        异常清理契约（E2a）：
            从尝试调用 ``self._mpc.start(...)`` 起，到终止原因判定完成，整段
            用 ``try/except/else`` 包裹（首次飞行 ``advance_ball``、主循环与
            ``stop_reason`` 判定均在内）。该区间任一步抛出 ``BaseException``
            （含 ``KeyboardInterrupt``）时：

            1. 只尝试一次 ``self._mpc.stop()``；若 stop 本身再抛错，仅用
               ``logging`` 记录清理异常，不覆盖原异常、不重试；
            2. 随后以裸 ``raise`` 重抛原异常对象与 traceback；
            3. 不调用 on_done hooks、不汇总/返回 metrics、不进入恢复或评分。

            该边界之外（``perception.reset``、初始 ``get_arm_state``/
            ``get_ball_estimate``、初始球不可用的 ``no_ball`` 早退）不新增 stop，
            行为保持原样；``no_ball`` 返回字典逐字不变。取消/超时只改变正常
            协作收敛路径，不改变异常清理合同（stop 仍只尝试一次）。

            B3/S4：执行侧观测停止（``execution_stop_reason`` 非 ``None``）
            同样落在该 try/else 区间内，只是把终止原因改为
            ``"execution_stop"`` 并按正常路径 ``mpc.stop()``；不做额外 stop、
            不改变 BaseException 清理合同（stop 仍只尝试一次）。

            正常路径（``else`` 分支）保持原顺序：``self._mpc.stop()`` →
            on_done hooks → executor/hook 指标汇总。正常 stop 抛错时该异常
            直接传播：不执行 on_done、不汇总指标、不第二次 stop；on_done 或
            ``get_metrics`` 抛错时 MPC 已停止，同样不再次 stop，原异常传播。

            仅新增局部计数 ``completed_execute_calls``：每次
            ``executor.execute(...)`` 正常返回后立即 +1，只用于异常日志报告
            “确认完整返回的 execute 次数”。它不替换既有
            step_count/safe_steps、不进入公共返回字典，也不用于从
            ``mpc._step_count``、history 长度或仿真时间反推物理步数——抛出
            异常的 execute 可能已推进部分物理，真实物理步数未知，不足以证明
            物理零步。
        """
        from src.ilqt.step_context import StepContext

        # S11/C-002 + R2-05：每次 run 复位协作式终止锁存（复用 runner 不留旧状态）
        self._timed_out = False
        self._cancelled = False
        # R1-08：每次 run 复位规划失败锁存（复用 runner 不留旧状态）
        self._planning_failed = False
        self._planner_error = None

        # R1-01：普通 run 没有 timed 虚拟发球，感知时刻即物理步时域；
        # 显式清空发球基准，避免同一 runner 复用上一回合的虚拟时钟。
        self._serve_runtime = None
        self._ball_state_at_offset = float(ball_state_at_offset)
        initial_estimate: BallEstimate | None = initial_ball_estimate
        # R2-03a：估计模式由实际 provider 能力与真实快照决定，不能只凭参数；
        # 直接 provider 也要把同一快照贯穿 start/step 与记录，真值路径不变。
        estimate_mode = initial_ball_estimate is not None and (
            self._accepts_ball_estimate(self._mpc.start)
        )
        self._ball_now_provider = now_provider
        # 1. 读取初始状态（显式时刻；同一时刻只接纳一次）。
        #    R3-02：普通回合的首个物理边界只 observe/query 一次——同一结果
        #    既用于估计能力判定，也直接作为初始球状态/首快照；探测失败不再
        #    触发第二次采样，避免同一回合出现两次 step0 读取。
        arm_state = self._executor.get_arm_state()
        ball: tuple[np.ndarray, np.ndarray] | None
        if initial_ball_estimate is not None:
            ball = (
                np.asarray(initial_ball_estimate.position, dtype=float),
                np.asarray(initial_ball_estimate.velocity, dtype=float),
            )
        else:
            # 0. 感知初始化：普通真值路径由 runner 复位；感知模式沿用准备阶段
            #    已完成的一次 reset/首采样，不再重置（同一回合只 reset 一次）。
            if hasattr(self._perception, "reset"):
                self._perception.reset()
            read_time = self._ball_read_time(0)
            ball = None
            if self._accepts_ball_estimate(self._mpc.start):
                probe_estimate: BallEstimate | None = None
                probe_ball: tuple[np.ndarray, np.ndarray] | None = None
                try:
                    probe_estimate, probe_ball = self._read_ball_estimate(
                        0, read_time
                    )
                except (AttributeError, TypeError):
                    probe_estimate, probe_ball = None, None
                # R2-03a：真值 provider 显式声明不由观测派生估计；其余能返回
                # 快照的 provider（直接构造/适配层）一律按同一快照进入估计模式，
                # 不以 source 文本猜测能力。
                if probe_estimate is not None and (
                    self._provider_estimates_from_observations()
                ):
                    estimate_mode = True
                    initial_estimate = probe_estimate
                # 同一次读取的读值直接复用；provider 无可用估计时保持 None，
                # 由下方 no_ball 早退，不进行二次探测采样。
                ball = probe_ball
            else:
                ball = self._read_ball_state(0, read_time)
        if ball is None:
            logger.error("EpisodeRunner: 初始球状态不可用")
            return {
                "total_steps": 0,
                "safe_steps": 0,
                "error": "no_ball",
                "stop_reason": "no_ball",
                "unsafe": False,
            }

        # 异常清理边界自“尝试 start”开始：此后任一步抛错都只清理一次 MPC。
        # 仅新增局部计数：execute 正常返回后 +1，供异常日志说明“确认完整返回”
        # 的 execute 次数；不进入公共返回字典，也不反推物理步数。
        completed_execute_calls = 0
        # B3/S4：执行侧观测停止原因（只读可选字段；旧 executor 无该属性视为 None）。
        execution_stop_reason: str | None = None
        try:
            # 2.0 MC-12：启动 MPC 之前先检查“已有取消/超时”。预取消/预到期
            # 回合不调用 ``mpc.start``（零规划），也不会进入首次飞行推进或
            # 主循环（零物理步）；仍复用下面的正常收尾路径（``mpc.stop``
            # 清理、on_done hooks、metrics），并让执行侧已锁存的安全事实
            # 继续优先归因为 ``execution_stop``。运行中的同步规划不可抢占
            # 边界不变——检查点只落在规划开始之前。
            pre_start_stop = self._stop_requested(deadline_monotonic, cancellation)
            if pre_start_stop is not None:
                self._latch_stop(pre_start_stop)
                logger.info(
                    "EpisodeRunner: 启动 MPC 前已命中 %s，跳过首次规划与全部物理步",
                    pre_start_stop,
                )
                # 未发生首次规划，耗时事实如实记为 0（不伪造规划耗时）。
                first_plan_s = 0.0
            else:
                # 2. 启动 MPC（首次同步规划；计时供不冻结模式折算球飞行步数）
                t_first_plan = time.perf_counter()
                if estimate_mode:
                    self._mpc.start(
                        ball[0], ball[1], arm_state,
                        ball_estimate=initial_estimate,
                    )
                else:
                    self._mpc.start(ball[0], ball[1], arm_state)
                first_plan_s = time.perf_counter() - t_first_plan

            # 2.1 协作检查点 1：首规划返回后。取消优先于超时；命中时锁存并
            # 跳过 first_plan_flight 推进（主循环同样不会再进入），因此不执行
            # 任何控制步、也不推进首次飞行球物理。启动前已锁存（检查点 0）
            # 时不再重复判定：同一绝对事实已经成立，避免重复消耗时钟读数。
            stop_request = None
            if not self._stop_latched:
                stop_request = self._stop_requested(
                    deadline_monotonic, cancellation
                )
            if stop_request is not None:
                self._latch_stop(stop_request)

            # 2.1b R1-08 首规划失败门控：控制器 outcome=error 时可能同时置
            # done=True，必须在推进首次飞行球与进入主循环之前停止，避免把失败
            # 回合归为 mpc_done 或继续执行。取消/超时已锁存时让位（互斥）。
            if not self._stop_latched:
                self._latch_planning_failure()

            # 2.4 B3/S4 循环前停止检查：initial 位形违例/观测故障时不得执行
            # 第一步，也不得推进首次飞行球物理；MPC 已启动，走正常 stop 收尾。
            execution_stop_reason = getattr(
                self._executor, "execution_stop_reason", None
            )

            # 2.5 不冻结时间：首次规划墙钟期间球继续飞行（PD 保持臂位形）
            if (
                first_plan_flight
                and execution_stop_reason is None
                and not self._stop_latched
                and not self._planning_failed
            ):
                advance = getattr(self._executor, "advance_ball", None)
                if advance is not None:
                    # 推进前复查取消/超时（取消优先），命中不推进球物理。
                    stop_request = self._stop_requested(
                        deadline_monotonic, cancellation
                    )
                    if stop_request is not None:
                        self._latch_stop(stop_request)
                    else:
                        # 同一绝对 deadline 与取消令牌透传给支持它的实现：内部
                        # 多步循环逐物理步协作退出，保留已完成步、不重置预算。
                        _advance_ball_with_deadline(
                            advance, first_plan_s, deadline_monotonic, cancellation
                        )
                        # 推进返回后立即复查（内部可能已越过绝对截止时刻或
                        # 期间收到取消），命中不再执行控制步。
                        stop_request = self._stop_requested(
                            deadline_monotonic, cancellation
                        )
                        if stop_request is not None:
                            self._latch_stop(stop_request)
                else:
                    logger.warning("executor 未实现 advance_ball，first_plan_flight 不生效")
                # B3/S4：首次等待/推进完成后同样检查观测停止，已锁存则跳过主循环。
                execution_stop_reason = getattr(
                    self._executor, "execution_stop_reason", None
                )

            # 3. 主循环
            safe_steps = 0
            step_count = 0
            hook_metrics: dict = {}  # hook 追加的持久化指标
            # 广播式终止原因（R01）：安全拒绝不得被后续逻辑当成正常完成
            stopped_unsafe = False
            ball_unavailable = False

            while (
                execution_stop_reason is None
                and not self._mpc.done
                and not self._planning_failed
                and not self._stop_latched
                and step_count < max_steps
            ):
                # 检查点 3：主循环顶。命中即退出，不读取本步感知/状态，也不
                # 执行任何一步。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._latch_stop(stop_request)
                    break

                # 感知（step 透传给观测门控做观测间隔判定）
                # R2-06：活动入口已声明同一回合时域的首状态时刻，可加偏移；
                # 默认 0（旧路径逐字节不变）。
                step_time = self._ball_read_time(step_count)
                step_estimate: BallEstimate | None = None
                if estimate_mode:
                    step_estimate, ball = self._read_ball_estimate(
                        step_count, step_time
                    )
                else:
                    ball = self._read_ball_state(step_count, step_time)
                arm_state = self._executor.get_arm_state()

                if ball is None:
                    logger.warning(f"步 {step_count}: 球状态不可用，退出")
                    ball_unavailable = True
                    break

                # 检查点 4：感知/臂状态读取后。慢感知也必须在构建上下文与
                # pre_plan hook 之前收敛，避免半步规划。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._latch_stop(stop_request)
                    break

                # 构建上下文（metrics 指向持久化 dict，跨步累积）
                ctx = StepContext(
                    step_count=step_count,
                    arm_state=arm_state,
                    ball_pos=ball[0],
                    ball_vel=ball[1],
                    metrics=hook_metrics,
                )

                # pre_plan hooks
                for hook in self._pre_plan_hooks:
                    hook(ctx)

                # 检查点 5：pre_plan hook 后、``mpc.step`` 之前。慢 hook 也能
                # 收敛；命中时不产生“半个步”的规划/控制/执行。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._latch_stop(stop_request)
                    break

                # 规划（ball 已确认非 None，arm_state 可被 hook 修改）
                if step_estimate is None:
                    result = self._mpc.step(ball[0], ball[1], ctx.arm_state)
                else:
                    result = self._mpc.step(
                        ball[0], ball[1], ctx.arm_state,
                        ball_estimate=step_estimate,
                    )
                ctx.mpc_result = result

                # 检查点 6：``mpc.step`` 返回后、任何 post_plan hook/安全滤波/
                # execute 之前。慢求解器或 done=True 的最后一步都不能绕开该
                # 检查：命中则当步零执行、不计 safe_steps；但控制已由
                # ``mpc.step`` 产生，必须保留该步消费事实（R1-E5）。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._record_step_consumption(
                        step_count=step_count,
                        result=result,
                        call_status="not_called",
                        reason=stop_request,
                    )
                    self._latch_stop(stop_request)
                    break

                # R1-08 规划失败门控：控制器 outcome=error 时不得继续 post_plan
                # hook/安全滤波/execute，也不得归为 mpc_done；控制同样已产生，
                # 保留消费事实后退出（R1-E5）。
                if self._latch_planning_failure():
                    self._record_step_consumption(
                        step_count=step_count,
                        result=result,
                        call_status="not_called",
                        reason="planner_error",
                    )
                    break

                # post_plan hooks。hook 抛错也属于“step 已产生控制后的退出
                # 边界”：异常清理路径先登记消费事实（吞掉证据层次级异常），
                # 再原样重抛原异常（R1-E5/R1-E6）。
                try:
                    for hook in self._post_plan_hooks:
                        hook(ctx)
                except BaseException:
                    self._record_step_consumption(
                        step_count=step_count,
                        result=result,
                        call_status="not_called",
                        reason="post_plan_error",
                        suppress_base_exceptions=True,
                    )
                    raise

                # 检查点 7：post_plan hook 后、安全滤波之前。慢 hook 修改完
                # u_cmd 也要在滤波前收敛，命中时当步零执行；消费事实保留。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._record_step_consumption(
                        step_count=step_count,
                        result=result,
                        call_status="not_called",
                        reason=stop_request,
                    )
                    self._latch_stop(stop_request)
                    break

                # 安全滤波。滤波抛错同样发生在 step 已产生控制之后：异常清理
                # 路径保留消费事实，且不覆盖原异常（R1-E5/R1-E6）。
                u_for_safety = ctx.u_cmd if ctx.u_cmd is not None else result.u_cmd
                try:
                    safe_u, is_safe = self._safety.filter(
                        u_for_safety, ctx.arm_state
                    )
                except BaseException:
                    self._record_step_consumption(
                        step_count=step_count,
                        result=result,
                        call_status="not_called",
                        reason="safety_error",
                        suppress_base_exceptions=True,
                    )
                    raise
                ctx.u_cmd = safe_u
                ctx.is_safe = is_safe

                # R3-04：先记录安全事实（is_safe=False 是已发生的安全事件），
                # 再判定协作终态；同一步同时命中 unsafe 与 cancel/timeout 时
                # 两类事实都保留，终止原因由安全事件优先（见终止判定）。
                if not is_safe:
                    logger.warning(f"步 {step_count}: 安全检查失败，停止 episode")
                    stopped_unsafe = True
                    # hook 抛错同样属于“step 已产生控制后的退出边界”：异常
                    # 清理路径先登记本步消费事实（not_called+unsafe），再原样
                    # 重抛原异常，证据层次级异常不覆盖原异常（R1-E5/R1-E6）。
                    try:
                        for hook in self._on_unsafe_hooks:
                            hook(ctx)
                    except BaseException:
                        self._record_step_consumption(
                            step_count=step_count,
                            result=result,
                            call_status="not_called",
                            executor_input_u=safe_u,
                            reason="unsafe",
                            suppress_base_exceptions=True,
                        )
                        raise

                # 检查点 8：safety.filter 返回后、execute 之前。慢滤波同样
                # 不得在到期/取消后推进物理（与 unsafe 事实并存时两者都保留）。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._latch_stop(stop_request)

                # B3/T8：记录“控制已消费”事实（每个完成规划步恰一条）。安全
                # 滤波拒绝或检查点 8 命中的取消/超时按 not_called+reason 记录，
                # 不制造执行调用；否则记 called，随后才发起唯一 execute。
                not_called_reason: str | None = None
                if not is_safe:
                    not_called_reason = "unsafe"
                elif stop_request is not None:
                    not_called_reason = stop_request
                if not_called_reason is not None:
                    self._record_consumed_evidence(
                        _build_control_record(
                            step_count=step_count,
                            result=result,
                            controller_u=result.u_cmd,
                            executor_input_u=safe_u,
                            call_status="not_called",
                            reason=not_called_reason,
                        )
                    )
                else:
                    self._record_consumed_evidence(
                        _build_control_record(
                            step_count=step_count,
                            result=result,
                            controller_u=result.u_cmd,
                            executor_input_u=safe_u,
                            call_status="called",
                        )
                    )

                if stop_request is not None:
                    break
                if not is_safe:
                    break

                # 执行 + 执行调用证据（B3/T8）：本方法唯一 execute 调用点。
                # started 在调用前登记；complete 在 execute 完整返回后立即写入，
                # 先于既有 on_executed hooks（hook 抛错时保持 completed，不得
                # 改 raised）；仅 execute 自身抛 BaseException 记 raised 后裸重抛。
                evidence_call_id = self._begin_execute_evidence(
                    _build_control_record(
                        step_count=step_count,
                        result=result,
                        controller_u=result.u_cmd,
                        executor_input_u=safe_u,
                        call_status="started",
                    )
                )
                try:
                    self._executor.execute(safe_u)
                except BaseException as exc:
                    self._fail_execute_evidence(evidence_call_id, exc)
                    raise
                self._complete_execute_evidence(evidence_call_id)
                # 仅记录“确认完整返回”的 execute 次数；异常 execute 不在此列
                completed_execute_calls += 1

                # MC-10：execute 确认完整返回后立即运行记录类 hook（轨迹
                # recorder、球速 history）。该槽位先于执行侧停止/取消/超时
                # 判定：每个真实执行的物理步都有且只有一条记录，停止步也不
                # 漏帧；hook 不追加物理步，也不改变终止原因优先级。这里的
                # 记录职责与 post_exec_hooks 的外部副作用回调分离。
                for hook in self._on_executed_hooks:
                    hook(ctx)

                # R3-04：先读执行侧观测停止，再判定协作终态。该步已真实执行
                # 且真实 X/U/球状态已记录，故 step_count 计入该步；但它不是
                # 安全步，safe_steps 不增加，随后立即退出主循环。违例步不得
                # 被同一步的 cancel/timeout 覆盖成协作终态（安全事实优先）。
                execution_stop_reason = getattr(
                    self._executor, "execution_stop_reason", None
                )
                if execution_stop_reason is not None:
                    step_count += 1
                    # R6-C：执行侧安全/观测停止成立时，同一步的协作终止事实
                    # 仍是独立事实；先锁存再退出，由结果层按原优先级归因。
                    if not self._stop_latched:
                        stop_request = self._stop_requested(
                            deadline_monotonic, cancellation
                        )
                        if stop_request is not None:
                            self._latch_stop(stop_request)
                    break

                # 检查点 9：execute 返回后（post_exec hook 之前）。该步已真实
                # 执行并记录轨迹，保留 step_count/safe_steps 真实计数后立即
                # 锁存退出；post_exec hook 不再运行。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._latch_stop(stop_request)
                    safe_steps += 1
                    step_count += 1
                    break

                # post_exec hooks
                for hook in self._post_exec_hooks:
                    hook(ctx)

                # R3-04：post_exec hook 之后仍先读执行侧观测停止，再判定协作
                # 终态（hook 可能触发执行侧锁存，安全事实同样不得被覆盖）。
                execution_stop_reason = getattr(
                    self._executor, "execution_stop_reason", None
                )
                if execution_stop_reason is not None:
                    step_count += 1
                    if not self._stop_latched:
                        stop_request = self._stop_requested(
                            deadline_monotonic, cancellation
                        )
                        if stop_request is not None:
                            self._latch_stop(stop_request)
                    break

                # 检查点 10：post_exec hook 后。该步完整执行，计数保留后退出。
                stop_request = self._stop_requested(deadline_monotonic, cancellation)
                if stop_request is not None:
                    self._latch_stop(stop_request)
                    safe_steps += 1
                    step_count += 1
                    break

                safe_steps += 1
                step_count += 1

            # 3.5 判定终止原因（R3-04 优先级）：执行侧观测停止最高优先（其证据
            # 已锁存，不得被 unsafe/mpc_done 掩盖）；其次安全滤波拒绝（unsafe
            # 是既成安全事件，优先于同一步的取消/超时）；再次取消优先于超时
            # （与 finalize_execution_status 的 cancelled > timed_out 一致）；
            # 再其次规划失败；最后正常完成/上限/球不可用。安全失败不得被协作
            # 终态覆盖（metrics 中 timeout/cancel 事实可并存，结果层安全优先）。
            if execution_stop_reason is not None:
                stop_reason = "execution_stop"
            elif stopped_unsafe:
                stop_reason = "unsafe"
            elif self._cancelled:
                # R2-05：取消是终止性未完成，优先于超时/规划失败/mpc_done。
                stop_reason = "cancelled"
            elif self._timed_out:
                # S11/C-002：软 deadline 到期属于终止性未完成，优先于
                # planner_error/mpc_done；超时不在同一步内与安全事件并存。
                stop_reason = "timeout"
            elif self._planning_failed:
                # R1-08：控制器可见规划失败（outcome=error）不得归为 mpc_done；
                # 不可达由 mpc_done 覆盖，不写 planner_error。
                stop_reason = "planner_error"
            elif self._mpc.done:
                stop_reason = "mpc_done"
            elif step_count >= max_steps:
                stop_reason = "max_steps"
            elif ball_unavailable:
                stop_reason = "no_ball"
            else:
                # 理论不可达（循环只能通过上述条件退出），防御性兜底
                stop_reason = "mpc_done"
        except BaseException:
            # 异常路径：只清理自己启动的 MPC 一次；不调用正常完成 hooks，
            # 不汇总/返回 metrics，也不进入恢复或评分。取消/超时不得吞掉异常。
            logger.error(
                "EpisodeRunner 异常退出：确认完整返回的 execute 次数=%s；"
                "若异常发生在 execute 内部，该次 execute 可能已推进部分物理，"
                "真实物理步数未知（不足以证明物理零步）",
                completed_execute_calls,
            )
            try:
                self._mpc.stop()
            except BaseException:
                # 清理异常只记日志：不覆盖原异常，也不重试 stop
                logger.exception(
                    "EpisodeRunner: 异常清理时 mpc.stop() 抛错；"
                    "已记录清理异常，保留原始异常，不再重试 stop"
                )
            raise
        else:
            # 4. 清理：正常路径保持原 stop → on_done hooks → 指标汇总顺序。
            # stop 抛错时不执行 on_done、不汇总指标、不第二次 stop（异常直接传播）。
            self._mpc.stop()

            # on_done hooks
            final_ctx = StepContext(step_count=step_count, arm_state=arm_state, metrics=hook_metrics)
            for hook in self._on_done_hooks:
                hook(final_ctx)

            # 5. 汇总指标（从 executor 获取 + hook 追加）
            metrics: dict = {
                "total_steps": step_count,
                "safe_steps": safe_steps,
                "mpc_done": self._mpc.done,
                "first_plan_ms": round(first_plan_s * 1000.0, 1),
                "stop_reason": stop_reason,
                "unsafe": bool(stop_reason == "unsafe"),
            }
            if hasattr(self._executor, "get_metrics"):
                metrics.update(self._executor.get_metrics())
            if hook_metrics:
                metrics.update(hook_metrics)

            # B3/S4：只有观测停止分支追加 execution_stop_reason/safety_stop_count
            # 两个键（stop_reason="execution_stop"，unsafe 仍为 False）；正常路径
            # 返回键集合逐字不变（见 no_ball 早退与既有测试断言）。
            if execution_stop_reason is not None:
                metrics["execution_stop_reason"] = execution_stop_reason
                metrics["safety_stop_count"] = 1
                # R6-C：主循环观测器停止没有异常对象，必须把原始原因字符串
                # 独立暴露给结果/产物；安全停止原因本身不再兼任详情字段。
                if execution_stop_reason == "observation_error":
                    metrics.setdefault(
                        "observation_error",
                        "contact observer reported observation_error",
                    )
            # S11/C-002：仅软 deadline 超时分支追加 timed_out 键；超时不是安全
            # 事件，不写 execution_stop_reason/safety_stop_count。
            if self._timed_out:
                metrics["timed_out"] = True
            # R2-05：仅取消分支追加 cancelled 键（与超时互斥），供
            # results.finalize_execution_status 与 phase/CLI 归因消费。
            if self._cancelled:
                metrics["cancelled"] = True
            # R1-08：仅规划失败分支追加 planning_failed/planner_error 两个键；
            # 不可达（ball_unreachable）不写 planner_error，避免破坏结果归一。
            if self._planning_failed:
                metrics["planning_failed"] = True
                metrics["planner_error"] = self._planner_error or "planner_error"

            if estimate_mode and initial_estimate is not None:
                metrics["initial_ball_estimate"] = {
                    "sample_id": tuple(
                        int(value) for value in initial_estimate.sample_id
                    ),
                    "observed_at": float(initial_estimate.observed_at),
                    "state_at": float(initial_estimate.state_at),
                    "source": str(initial_estimate.source),
                }
            logger.info(
                "EpisodeRunner 完成: total_steps=%s safe_steps=%s mpc_done=%s stop_reason=%s",
                metrics.get("total_steps"),
                metrics.get("safe_steps"),
                metrics.get("mpc_done"),
                metrics.get("stop_reason"),
            )
            logger.debug("EpisodeRunner metrics 详情: %s", metrics)
            return metrics
