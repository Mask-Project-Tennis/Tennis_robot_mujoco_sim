"""通用管线编排器 — 组合感知/规划/安全/执行组件。

仿真和真机共用此类，差异仅在注入的组件不同。
支持 5 个 hook 插入点，允许在不动管线代码的情况下插入自定义逻辑。
"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from src.ilqt.mpc_controller import MPCController
    from src.ilqt.components.protocols import (
        PerceptionComponent,
        ExecutorComponent,
        SafetyComponent,
    )

logger = logging.getLogger(__name__)


class EpisodeRunner:
    """通用管线编排器 — 组合 4 个组件 + 5 个可选 hook。

    管线流程（每步）:
        1. perception.get_ball_state() → (ball_pos, ball_vel)
        2. executor.get_arm_state() → arm_state
        → [pre_plan_hooks]         ← 可插入在线估计/自适应参数
        3. mpc.step(ball_pos, ball_vel, arm_state) → MPCStepResult
        → [post_plan_hooks]        ← 可修改 u_cmd / 插入外部扰动
        4. safety.filter(u_cmd, arm_state) → (safe_u, is_safe)
        → if not is_safe: [on_unsafe_hooks]; break
        5. executor.execute(safe_u)
        → [post_exec_hooks]        ← 可插入自定义诊断/数据收集

    episode 结束时:
        → [on_done_hooks]
    """

    def __init__(
        self,
        mpc: "MPCController",
        perception: "PerceptionComponent",
        safety: "SafetyComponent",
        executor: "ExecutorComponent",
        pre_plan_hooks: list[Callable] | None = None,
        post_plan_hooks: list[Callable] | None = None,
        post_exec_hooks: list[Callable] | None = None,
        on_unsafe_hooks: list[Callable] | None = None,
        on_done_hooks: list[Callable] | None = None,
    ) -> None:
        """注入 4 个组件 + 5 个可选 hook 列表。

        Args:
            mpc: MPC 规划控制器。
            perception: 球感知组件。
            safety: 安全滤波组件。
            executor: 执行组件（含指标汇总）。
            pre_plan_hooks: 规划前调用（感知后），可读取/修改臂状态和球状态。
            post_plan_hooks: 规划后调用（安全前），可修改 u_cmd。
            post_exec_hooks: 执行后调用，可追加自定义指标到 ctx.metrics。
            on_unsafe_hooks: 安全检查失败时调用。
            on_done_hooks: episode 结束时调用。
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

    def run(self, max_steps: int = 500, first_plan_flight: bool = False) -> dict:
        """运行完整 episode。

        Args:
            max_steps: 最大运行步数。
            first_plan_flight: True 时首次规划期间球物理继续飞行（不冻结仿真时间，
                chat12 审稿 C1 实验）。规划完成后按首次规划实际墙钟耗时推进球物理，
                再进入主循环 —— 计算延迟被计入任务时间。

        Returns:
            metrics dict，含 total_steps/safe_steps/mpc_done/stop_reason/unsafe
            + executor 指标 + hook 追加。``stop_reason`` 只取以下四种：
            ``"mpc_done"``（MPC 正常完成）、``"max_steps"``（达到步数上限）、
            ``"no_ball"``（球状态不可用）、``"unsafe"``（安全滤波拒绝）。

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
            行为保持原样；``no_ball`` 返回字典逐字不变。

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
        try:
            # 2. 启动 MPC（首次同步规划；计时供不冻结模式折算球飞行步数）
            t_first_plan = time.perf_counter()
            self._mpc.start(ball[0], ball[1], arm_state)
            first_plan_s = time.perf_counter() - t_first_plan

            # 2.5 不冻结时间：首次规划墙钟期间球继续飞行（PD 保持臂位形）
            if first_plan_flight:
                advance = getattr(self._executor, "advance_ball", None)
                if advance is not None:
                    advance(first_plan_s)
                else:
                    logger.warning("executor 未实现 advance_ball，first_plan_flight 不生效")

            # 3. 主循环
            safe_steps = 0
            step_count = 0
            hook_metrics: dict = {}  # hook 追加的持久化指标
            # 广播式终止原因（R01）：安全拒绝不得被后续逻辑当成正常完成
            stopped_unsafe = False
            ball_unavailable = False

            while not self._mpc.done and step_count < max_steps:
                # 感知（step 透传给观测门控做观测间隔判定）
                ball = self._perception.get_ball_state(step=step_count)
                arm_state = self._executor.get_arm_state()

                if ball is None:
                    logger.warning(f"步 {step_count}: 球状态不可用，退出")
                    ball_unavailable = True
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

                # 规划（ball 已确认非 None，arm_state 可被 hook 修改）
                result = self._mpc.step(ball[0], ball[1], ctx.arm_state)
                ctx.mpc_result = result

                # post_plan hooks
                for hook in self._post_plan_hooks:
                    hook(ctx)

                # 安全滤波
                u_for_safety = ctx.u_cmd if ctx.u_cmd is not None else result.u_cmd
                safe_u, is_safe = self._safety.filter(u_for_safety, ctx.arm_state)
                ctx.u_cmd = safe_u
                ctx.is_safe = is_safe

                if not is_safe:
                    logger.warning(f"步 {step_count}: 安全检查失败，停止 episode")
                    stopped_unsafe = True
                    for hook in self._on_unsafe_hooks:
                        hook(ctx)
                    break

                # 执行
                self._executor.execute(safe_u)
                # 仅记录“确认完整返回”的 execute 次数；异常 execute 不在此列
                completed_execute_calls += 1

                # post_exec hooks
                for hook in self._post_exec_hooks:
                    hook(ctx)

                safe_steps += 1
                step_count += 1

            # 3.5 判定终止原因（R01）：unsafe 优先于 mpc_done，避免击球步安全拒绝
            # 被后续 post-hit 逻辑当成正常完成；其余按循环退出条件归类
            if stopped_unsafe:
                stop_reason = "unsafe"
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
            # 不汇总/返回 metrics，也不进入恢复或评分。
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

            logger.info(
                "EpisodeRunner 完成: total_steps=%s safe_steps=%s mpc_done=%s stop_reason=%s",
                metrics.get("total_steps"),
                metrics.get("safe_steps"),
                metrics.get("mpc_done"),
                metrics.get("stop_reason"),
            )
            logger.debug("EpisodeRunner metrics 详情: %s", metrics)
            return metrics
