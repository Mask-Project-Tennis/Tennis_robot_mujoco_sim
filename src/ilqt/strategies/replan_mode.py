"""重规划模式策略 — 同步/异步统一接口。

将同步（do_replan 直接调用）和异步（AsyncReplanner 后台线程）两条路径
统一为 ReplanMode 接口，消除 MPCController 中 ~50 行重复的后处理逻辑。

三种模式的核心差异：
- SyncReplanMode: submit() 立即执行 do_replan，结果即时可用
- AsyncReplanMode: submit() 提交到后台线程，结果异步轮询
- DelayedReplanMode: 显式 timing 实验专用，同步完成候选求解但结果只在
  虚拟时钟到达 ready 时刻后才可见（确定性虚拟延迟，不是真实并发）
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np

from src.ilqt.async_replanner import (
    PlanRequest,
    PlanResult,
    carry_ball_provenance,
)
from src.ilqt.plan_timing import (
    PlanTiming,
    normalize_delay_cycle_s,
    resolve_ready_runtime_s,
    validate_request_id,
    validate_runtime_s,
)

logger = logging.getLogger(__name__)


def _provenance_log_fields(request: PlanRequest) -> dict[str, object]:
    """提取球输入溯源四标量（R2-03c，只沿既有 request_log 出口记录）。

    Args:
        request: 规划请求。

    Returns:
        四字段字典：sample_id 为元组、时刻为 float、来源为 str；缺失为 None。
    """
    sample_id = getattr(request, "ball_sample_id", None)
    return {
        "ball_sample_id": (
            None if sample_id is None else tuple(int(v) for v in sample_id)
        ),
        "ball_observed_at": getattr(request, "ball_observed_at", None),
        "ball_state_at": getattr(request, "ball_state_at", None),
        "ball_source": getattr(request, "ball_source", None),
    }


def _request_identity_sha256(request: PlanRequest) -> str:
    """计算一次规划请求的内容哈希（R1-10 安装/拒收序列可复核）。

    Args:
        request: 规划请求（提交时刻快照）。

    Returns:
        规范化 JSON 的 sha256 十六进制摘要。
    """
    payload = {
        "step": int(request.step),
        "generation": int(getattr(request, "generation", 0)),
        "is_first_plan": bool(getattr(request, "is_first_plan", False)),
        "k_hit_current": int(getattr(request, "k_hit_current", 0)),
        "ball_pos": [float(x) for x in request.ball_pos],
        "x_current": [float(x) for x in request.x_current],
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


@runtime_checkable
class ReplanMode(Protocol):
    """重规划模式接口 — 统一同步/异步调度。"""

    def submit(self, request: PlanRequest) -> None:
        """提交规划请求。

        Args:
            request: 规划请求（球状态/臂状态/当前击球点等）。
        """
        ...

    def has_result(self) -> bool:
        """是否有可用的新规划结果。

        Returns:
            True 表示 get_result() 可返回非 None 结果。
        """
        ...

    def get_result(self) -> PlanResult | None:
        """获取并消费规划结果（一次性）。

        Returns:
            PlanResult 或 None（无结果时）。
        """
        ...

    def is_busy(self) -> bool:
        """是否正在规划（不可重复提交）。

        Returns:
            True 表示后台正在规划，应跳过本次 submit。
        """
        ...


class SyncReplanMode:
    """同步重规划模式 — submit 时立即调用 do_replan。

    replan_fn 在 submit() 内同步执行，完成后结果立即可用。
    is_busy() 始终返回 False（同步无等待期）。
    """

    def __init__(self, replan_fn: Callable[[PlanRequest], PlanResult]) -> None:
        """初始化同步模式。

        Args:
            replan_fn: 规划函数 (PlanRequest) → PlanResult。
                       调用方负责绑定 env_plan/replan_state/config/robot_limits/solver。
        """
        self._replan_fn: Callable[[PlanRequest], PlanResult] = replan_fn
        self._result: PlanResult | None = None

    def submit(self, request: PlanRequest) -> None:
        """同步执行 do_replan 并存储结果。

        Args:
            request: 规划请求。
        """
        self._result = self._replan_fn(request)

    def has_result(self) -> bool:
        """是否有结果（submit 后 True，get_result 后 False）。"""
        return self._result is not None

    def get_result(self) -> PlanResult | None:
        """获取并清空结果。

        Returns:
            PlanResult（或 None）。
        """
        result = self._result
        self._result = None
        return result

    def is_busy(self) -> bool:
        """同步模式永不忙。"""
        return False


class AsyncReplanMode:
    """异步重规划模式 — 通过 AsyncReplanner 后台线程。

    submit() 提交请求到后台线程，get_result() 轮询结果。
    is_busy() 在规划期间返回 True，防止重复提交。
    """

    def __init__(self, replanner: Any) -> None:
        """初始化异步模式。

        Args:
            replanner: AsyncReplanner 实例（鸭子类型：
                       submit/has_new_plan/apply_new_plan/is_planning）。
        """
        self._replanner: Any = replanner
        self._submitted: bool = False

    def submit(self, request: PlanRequest) -> None:
        """提交请求到后台线程（busy 时不重复提交）。

        Args:
            request: 规划请求。
        """
        if self._submitted or self._replanner.is_planning():
            return
        if self._replanner.submit(request):
            self._submitted = True

    def has_result(self) -> bool:
        """后台是否有新结果。"""
        return self._replanner.has_new_plan()

    def get_result(self) -> PlanResult | None:
        """获取并消费新结果（清空 submitted 标志）。

        Returns:
            PlanResult（或 None）。
        """
        result = self._replanner.apply_new_plan()
        if result is not None:
            self._submitted = False
        return result

    def is_busy(self) -> bool:
        """是否正在规划（已提交且未完成）。"""
        return self._submitted or self._replanner.is_planning()


def _infer_request_nu(request: PlanRequest) -> int:
    """从请求快照推断控制维度（用于构造异常收敛结果）。

    优先使用非空 ``U_prev`` 的列数，其次 ``n_des_current`` 长度；两者都不
    可用时回退到 RM65 的 6 维。只读、不修改请求。

    Args:
        request: 已深拷贝的规划请求快照。

    Returns:
        推断出的控制维度（至少 1）。
    """
    u_prev = getattr(request, "U_prev", None)
    if isinstance(u_prev, np.ndarray) and u_prev.ndim == 2 and u_prev.shape[1] > 0:
        return int(u_prev.shape[1])
    n_des = getattr(request, "n_des_current", None)
    if isinstance(n_des, np.ndarray) and n_des.size > 0:
        return int(n_des.size)
    return 6


class DelayedReplanMode:
    """延迟可见的重规划模式（显式 timing 实验专用）。

    ``submit()`` 在调用时同步完成候选求解；虚拟延迟只延迟**可见时刻**，
    不实现真实并发，也不启动后台线程。结果在 ``advance_to(r)`` 把虚拟时钟
    推进到 ``submitted_runtime_s + delay`` 之后才对调用方可见；未到可见时刻
    时 ``has_result()`` 为 False、``is_busy()`` 为 True，调用方只能继续沿旧
    有效计划/首等待/停止策略积分，不能提前拿结果影响活动计划。

    合同：
    - 单在途：未消费结果存在时再次 ``submit`` 被拒绝，且不占用请求序号；
    - ``get_result()`` 一次消费，交付后 ``has_result()``/``is_busy()`` 复位；
    - ``close()`` 清除未交付结果，迟到结果不得复活；
    - 虚拟时钟只能有限非负且单调前进，负值/NaN/Inf/倒退在入口拒绝。

    Args:
        replan_fn: 同步规划函数 ``(PlanRequest) -> PlanResult``；调用方负责
            绑定独立规划环境/状态/配置/求解器（与 ``do_replan`` 同一算法）。
        replan_delay_cycle_s: 逐次成功重规划的虚拟延迟周期（秒），非空。
        start_runtime_s: 虚拟时钟初值（发球后应为发球时刻 ``L``）。
        next_request_id: 首个成功提交使用的请求序号；首响应若由回合宿主
            单独管理（占用 0 号），此处应传 1。
    """

    def __init__(
        self,
        replan_fn: Callable[[PlanRequest], PlanResult],
        replan_delay_cycle_s: tuple[float, ...] | list[float],
        *,
        start_runtime_s: float = 0.0,
        next_request_id: int = 0,
    ) -> None:
        """初始化延迟可见模式（校验延迟周期、时钟初值与起始请求序号）。"""
        if not callable(replan_fn):
            raise TypeError("replan_fn 必须可调用")
        self._replan_fn: Callable[[PlanRequest], PlanResult] = replan_fn
        self._delay_cycle: tuple[float, ...] = normalize_delay_cycle_s(
            replan_delay_cycle_s
        )
        self._clock: float = validate_runtime_s(
            start_runtime_s, name="start_runtime_s"
        )
        self._next_request_id: int = validate_request_id(
            next_request_id, name="next_request_id"
        )
        self._delay_index: int = 0
        self._pending: PlanResult | None = None
        # 发球是否已发生：发球前的首请求 origin_step=0（相对发球），
        # 发球后的首发/重提请求 origin_step=其提交的绝对物理步（§2.2）。
        self._served: bool = False
        self._closed: bool = False
        # S5：显式 timing 请求事实日志（submit/consumed；只追加不可变事件，
        # 供 timing_report 追溯，不参与控制决策）。
        self.request_log: list[dict[str, object]] = []
        # R2-03c：在途请求的溯源四标量，供 consumed 事件沿同一事实记录。
        self._pending_provenance: dict[str, object] | None = None

    @property
    def clock(self) -> float:
        """当前虚拟运行时间（秒）。"""
        return self._clock

    @property
    def pending_ready_runtime_s(self) -> float | None:
        """未交付结果的可见时刻；无在途结果时为 ``None``。"""
        pending = self._pending
        if pending is None or pending.timing is None:
            return None
        return pending.timing.ready_runtime_s

    def advance_to(self, runtime_s: float) -> None:
        """把虚拟时钟推进到 ``runtime_s``（只允许单调前进）。

        Args:
            runtime_s: 新的虚拟运行时间（秒）。

        Raises:
            TypeError: 传入 bool/非数值。
            ValueError: 传入负值/NaN/Inf，或早于当前虚拟时钟（时间倒退）。
        """
        value = validate_runtime_s(runtime_s)
        if value < self._clock:
            raise ValueError(
                f"虚拟运行时间不得倒退：{value!r} < 当前 {self._clock!r}"
            )
        self._clock = value

    def mark_served(self) -> None:
        """标记回合已发球：之后的首发/重提请求按提交绝对物理步记录 origin。

        发球前提交的首请求 ``origin_step=0`` 表示“相对发球预告”；发球后
        迟到/过期再重提的请求，其 k_hit 以提交时刻物理步为原点，因此
        ``origin_step`` 必须等于 ``request.step``。本方法只影响后续提交。
        """
        self._served = True

    def submit(self, request: PlanRequest) -> None:
        """提交并同步求解一次规划请求（结果延迟可见）。

        未到可见时刻或结果未消费前为单在途状态：再次调用会被拒绝，且不
        触发求解、不占用请求序号。请求在求解前被深拷贝，并把本次请求的
        :class:`PlanTiming` 写入请求与结果（同一份事实）。

        Args:
            request: 规划请求；发球前首请求的 ``origin_step`` 为 0，
                发球后（``mark_served``）提交的请求等于其绝对物理步
                ``step``。
        """
        if self._closed:
            logger.debug("DelayedReplanMode 已关闭，拒绝新的规划提交")
            return
        if self._pending is not None:
            logger.debug("DelayedReplanMode 单在途：拒绝重复提交 step=%d", request.step)
            return
        delay_s = self._delay_cycle[self._delay_index % len(self._delay_cycle)]
        self._delay_index += 1
        request_id = self._next_request_id
        self._next_request_id += 1
        submitted_runtime_s = self._clock
        timing = PlanTiming(
            request_id=request_id,
            submitted_runtime_s=submitted_runtime_s,
            ready_runtime_s=resolve_ready_runtime_s(submitted_runtime_s, delay_s),
            origin_step=0 if not self._served else int(request.step),
        )
        # 深拷贝隔离：调用方提交后可能改写数组；候选求解只读提交时刻快照。
        staged = copy.deepcopy(request)
        staged.timing = timing
        # R2-05：请求 wall 时长必须来自真实 perf_counter 求解测量，
        # 不能用“ready − submitted”这一虚拟延迟冒充。
        solve_start = time.perf_counter()
        try:
            result = self._replan_fn(staged)
        except Exception as exc:
            # 与 AsyncReplanner 一致：求解异常不向上抛，而是收敛成
            # ``outcome="error"`` 的 PlanResult，并延迟到 ready 时刻才可见，
            # 避免提前泄漏失败事实（规范 §2.2：求解错误在可见时刻公开）。
            logger.exception(
                "DelayedReplanMode 求解抛出异常，收敛为延迟可见的 error 结果"
            )
            result = PlanResult(
                nu=max(1, _infer_request_nu(staged)),
                solver_ok=False,
                outcome="error",
                failure_reason="planner_exception",
                error=f"{type(exc).__name__}: {exc}",
                request_step=int(staged.step),
                generation=int(staged.generation),
            )
            # R3-02：异常结果同样携带暂存请求的球输入溯源事实。
            carry_ball_provenance(staged, result)
        solve_wall_s = max(0.0, time.perf_counter() - solve_start)
        result.timing = timing
        result.solve_wall_s = solve_wall_s
        result.request_delay_s = float(delay_s)
        self._pending = result
        # R2-03c：先保存同一快照的溯源标量，供 consumed 事件复用（不改控制）。
        self._pending_provenance = _provenance_log_fields(staged)
        self.request_log.append(
            {
                "event": "submit",
                "request_id": int(timing.request_id),
                "request_step": int(staged.step),
                "is_first_plan": bool(staged.is_first_plan),
                "generation": int(getattr(staged, "generation", 0)),
                "identity_sha256": _request_identity_sha256(staged),
                "identity_hash": _request_identity_sha256(staged),
                "submitted_runtime_s": float(timing.submitted_runtime_s),
                "ready_runtime_s": timing.ready_runtime_s,
                "request_delay_s": float(delay_s),
                "solve_wall_s": float(solve_wall_s),
                "wall_time_s": float(solve_wall_s),
                **(self._pending_provenance or {}),
            }
        )

    def has_result(self) -> bool:
        """虚拟时钟到达 ready 时刻且结果未被消费时为 True。"""
        return self._visible_result() is not None

    def get_result(self) -> PlanResult | None:
        """消费可见结果（一次性；未到可见时刻返回 ``None``）。"""
        result = self._visible_result()
        if result is None:
            return None
        self._pending = None
        provenance = self._pending_provenance or {}
        self._pending_provenance = None
        timing = result.timing
        if timing is not None:
            request_step = int(getattr(result, "request_step", -1))
            generation = int(getattr(result, "generation", 0))
            self.request_log.append(
                {
                    "event": "consumed",
                    "request_id": int(timing.request_id),
                    "request_step": request_step,
                    "generation": generation,
                    "identity_sha256": hashlib.sha256(
                        json.dumps(
                            {
                                "request_id": int(timing.request_id),
                                "request_step": request_step,
                                "generation": generation,
                            },
                            sort_keys=True,
                        ).encode("utf-8")
                    ).hexdigest(),
                    "identity_hash": hashlib.sha256(
                        json.dumps(
                            {
                                "request_id": int(timing.request_id),
                                "request_step": request_step,
                                "generation": generation,
                            },
                            sort_keys=True,
                        ).encode("utf-8")
                    ).hexdigest(),
                    "submitted_runtime_s": float(timing.submitted_runtime_s),
                    "ready_runtime_s": timing.ready_runtime_s,
                    "consumed_runtime_s": float(self._clock),
                    "solve_wall_s": getattr(result, "solve_wall_s", None),
                    "request_delay_s": getattr(
                        result, "request_delay_s", None
                    ),
                    "wall_time_s": getattr(result, "solve_wall_s", None),
                    **provenance,
                }
            )
        return result

    def reserve_request_id(self, next_request_id: int) -> None:
        """预留后续请求号下界（R1-05：首响应占 0，重规划从 1 起）。

        Args:
            next_request_id: 下一请求应使用的最小请求号；只增不减。

        Raises:
            ValueError: 传入负数。
        """
        value = int(next_request_id)
        if value < 0:
            raise ValueError(
                f"next_request_id 必须非负，收到 {next_request_id!r}"
            )
        self._next_request_id = max(int(self._next_request_id), value)

    def is_busy(self) -> bool:
        """是否存在未交付的在途结果（含已就绪但未消费）。"""
        return self._pending is not None

    def close(self) -> None:
        """关闭模式并清除未交付结果（迟到结果不得复活）。"""
        self._closed = True
        self._pending = None

    def _visible_result(self) -> PlanResult | None:
        """返回当前虚拟时刻可见的在途结果（不消费）。"""
        pending = self._pending
        if pending is None or pending.timing is None:
            return None
        if pending.timing.is_ready_at(self._clock):
            return pending
        return None
