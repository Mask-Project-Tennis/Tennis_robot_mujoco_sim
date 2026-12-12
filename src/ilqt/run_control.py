"""R2-04/R2-05：协作式绝对 deadline 与取消信号的共享原语。

执行链（runner、首飞推进、post_hit、recovery）必须共用**同一个**绝对
``time.monotonic()`` 截止时刻，并且在每个可协作返回的边界检查取消/超时；
本模块只提供最小组件，不持有执行状态：

- :func:`deadline_reached`：判断绝对 deadline 是否已到期（可注入单调时钟，
  供测试构造确定性时序）；
- :class:`CancellationToken`：只读取消协议（``is_cancelled()``）；
- :class:`CancelToken`：``threading.Event`` 包装的默认实现，便于调度器/测试
  在阶段内部置位取消；
- :func:`cancellation_requested`：安全读取可选 token（``None`` → False）；
- :func:`cooperative_stop_fact`：把“取消优先于超时”的判定收敛为单一事实
  （``"cancelled"`` / ``"timed_out"`` / ``None``），供各阶段共用；
- :func:`latch_cooperative_stop`：把终态事实锁存到 ``run_metrics``；只读映射
  无法回写时按 ``phase``/``fact`` 告警，不静默丢弃事实；非法 ``fact`` 显式
  抛 ``ValueError``（不静默按超时/取消处理）。

约定：取消优先于超时（与 :func:`src.sim.episode.results.finalize_execution_status`
的 ``cancelled > timed_out`` 优先级一致）；调用方发现到期/取消后立即锁存
终态事实并停止新增普通步，已完成物理步的真实轨迹/计数保留。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, MutableMapping
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "CancelToken",
    "CancellationToken",
    "CooperativeStopFact",
    "cancellation_requested",
    "cooperative_stop_fact",
    "deadline_reached",
    "latch_cooperative_stop",
]

CooperativeStopFact = Literal["cancelled", "timed_out"]
"""协作式终态事实：取消优先于超时；``None`` 由调用方返回类型表达“未命中”。"""


@runtime_checkable
class CancellationToken(Protocol):
    """协作式取消信号的只读协议。"""

    def is_cancelled(self) -> bool:
        """返回是否已请求取消（必须幂等、线程安全）。"""
        ...


class CancelToken:
    """``threading.Event`` 包装的取消令牌。

    调度器/测试可以在任意阶段内部调用 :meth:`cancel`，执行链会在下一个
    协作边界停止，不要求底层物理步本身可抢占。
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """置位取消请求（幂等、线程安全）。"""
        self._event.set()

    def is_cancelled(self) -> bool:
        """返回是否已请求取消。"""
        return self._event.is_set()


def deadline_reached(
    deadline_monotonic: float | None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """判断绝对 ``monotonic`` 截止时刻是否已到期。

    Args:
        deadline_monotonic: 绝对 ``time.monotonic()`` 秒级截止时刻；``None``
            表示未设置预算，恒为 False。
        clock: 单调时钟（测试可注入）；默认 ``time.monotonic``。

    Returns:
        已设置 deadline 且 ``clock() >= deadline`` 时为 True。
    """
    return deadline_monotonic is not None and clock() >= deadline_monotonic


def cancellation_requested(
    cancellation: CancellationToken | None,
) -> bool:
    """返回是否已请求取消（``None`` 视为未请求）。"""
    if cancellation is None:
        return False
    return bool(cancellation.is_cancelled())


def cooperative_stop_fact(
    deadline_monotonic: float | None,
    *,
    clock: Callable[[], float] = time.monotonic,
    cancellation: CancellationToken | None = None,
) -> CooperativeStopFact | None:
    """返回当前协作边界的终态事实；取消优先于超时。

    Args:
        deadline_monotonic: 绝对 ``time.monotonic()`` 秒级截止时刻；``None``
            表示未设置预算，不会返回 ``"timed_out"``。
        clock: 单调时钟（测试可注入）；默认 ``time.monotonic``。
        cancellation: 协作取消令牌；``None`` 表示不接收取消信号。

    Returns:
        ``"cancelled"``（已请求取消，优先）、``"timed_out"``（deadline 已
        到期）或 ``None``（两者都未命中）。
    """
    if cancellation_requested(cancellation):
        return "cancelled"
    if deadline_reached(deadline_monotonic, clock=clock):
        return "timed_out"
    return None


def latch_cooperative_stop(
    run_metrics: Mapping[str, Any],
    *,
    fact: CooperativeStopFact,
    phase: str,
    logger: logging.Logger,
) -> None:
    """把协作式终态事实（取消/超时）锁存到运行指标。

    ``run_metrics`` 正常为编排层持有的可变映射：``"cancelled"`` 写
    ``cancelled=True`` 与 ``stop_reason="cancelled"``；``"timed_out"`` 写
    ``timed_out=True`` 与 ``stop_reason="timeout"``（与结果层
    ``finalize_execution_status`` 的规范停止原因一致）。只读映射无法回写时
    仅通过调用方传入的 ``logger`` 告警：告警文本同时包含 ``phase`` 与
    ``fact``，不静默丢弃事实、不臆造事实、不抛异常。

    Args:
        run_metrics: 编排层运行指标映射（可变时写入）。
        fact: 本次协作边界命中的终态事实。
        phase: 调用阶段名（如 ``"recovery"``/``"post_hit"``），用于告警定位。
        logger: 调用阶段既有 logger（保持各阶段历史 logger 名不变）。

    Raises:
        ValueError: ``fact`` 不是 ``"cancelled"``/``"timed_out"`` 之一
            （调用方拼写错误不应被静默当成超时处理）。
    """
    if fact not in ("cancelled", "timed_out"):
        raise ValueError(
            "latch_cooperative_stop fact 非法: "
            f"{fact!r}，仅允许 'cancelled'/'timed_out'"
        )
    if not isinstance(run_metrics, MutableMapping):
        logger.warning(
            "run_metrics 不可写，无法记录 %s 阶段 %s 事实",
            phase,
            fact,
        )
        return
    if fact == "cancelled":
        run_metrics["cancelled"] = True
        run_metrics["stop_reason"] = "cancelled"
    else:
        run_metrics["timed_out"] = True
        run_metrics["stop_reason"] = "timeout"
