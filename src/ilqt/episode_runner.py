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
from typing import TYPE_CHECKING, Any

from src.ilqt.run_control import cancellation_requested, deadline_reached

if TYPE_CHECKING:
    from src.ilqt.components.protocols import (
        ExecutorComponent,
        PerceptionComponent,
        SafetyComponent,
    )
    from src.ilqt.mpc_controller import MPCController
    from src.ilqt.run_control import CancellationToken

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


class EpisodeRunner:
    """通用管线编排器 — 组合 4 个组件 + 6 个可选 hook。

    管线流程（每步）:
        1. perception.get_ball_state() → (ball_pos, ball_vel)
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

    def _planning_failure_text(self) -> str | None:
        """返回控制器可见的规划失败文本；未失败或仅“不可达”时返回 ``None``。

        真实 ``MPCController`` 在 ``outcome="error"`` 时置 ``planning_failed=True``
        且 ``done=True``，并把 ``planner_error`` 设为错误文本；而
        ``outcome="unreachable"``（``ball_unreachable=True``）只是正常语义的
        终止原因，不算规划失败，不得归一为 ``planner_error``。

        兼容旧控制器/测试替身：若未暴露 ``planning_failed`` 属性，则退化为
        ``planner_error``（或 ``planning_error``）非空判定。
        """
        mpc = self._mpc
        # 不可达优先排除，避免把正常终止误判为规划失败。
        if bool(getattr(mpc, "ball_unreachable", False)):
            return None
        planning_failed = getattr(mpc, "planning_failed", None)
        if planning_failed is not None:
            if not bool(planning_failed):
                return None
            error = getattr(mpc, "planner_error", None)
            if error is None:
                error = getattr(mpc, "planning_error", None)
            return str(error) if error is not None else "planner_error"
        # 旧式控制器没有 planning_failed 属性，只能看错误文本是否存在。
        error = getattr(mpc, "planner_error", None)
        if error is None:
            error = getattr(mpc, "planning_error", None)
        return None if error is None else str(error)

    def _latch_planning_failure(self) -> bool:
        """检查并锁存规划失败，返回本回合是否已处于（新锁存或既有）失败态。

        Returns:
            已锁存或本次新锁存规划失败时为 True；否则 False。
        """
        if self._planning_failed:
            return True
        failure = self._planning_failure_text()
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

    def run(
        self,
        max_steps: int = 500,
        first_plan_flight: bool = False,
        *,
        deadline_monotonic: float | None = None,
        cancellation: CancellationToken | None = None,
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
            ``get_ball_state``、初始球不可用的 ``no_ball`` 早退）不新增 stop，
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

        # 0. 重置门控状态（BallObservationGate 的 last_obs 等跨 episode 残留）
        if hasattr(self._perception, "reset"):
            self._perception.reset()

        # 1. 读取初始状态
        arm_state = self._executor.get_arm_state()
        ball = self._perception.get_ball_state(step=0)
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
                ball = self._perception.get_ball_state(step=step_count)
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
                result = self._mpc.step(ball[0], ball[1], ctx.arm_state)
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

            logger.info(
                "EpisodeRunner 完成: total_steps=%s safe_steps=%s mpc_done=%s stop_reason=%s",
                metrics.get("total_steps"),
                metrics.get("safe_steps"),
                metrics.get("mpc_done"),
                metrics.get("stop_reason"),
            )
            logger.debug("EpisodeRunner metrics 详情: %s", metrics)
            return metrics
