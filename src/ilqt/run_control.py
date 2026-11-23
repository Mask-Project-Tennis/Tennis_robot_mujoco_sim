"""R2-04/R2-05：协作式绝对 deadline 与取消信号的共享原语。

执行链（runner、首飞推进、post_hit、recovery）必须共用**同一个**绝对
``time.monotonic()`` 截止时刻，并且在每个可协作返回的边界检查取消/超时；
本模块只提供最小组件，不持有执行状态：

- :func:`deadline_reached`：判断绝对 deadline 是否已到期（可注入单调时钟，
  供测试构造确定性时序）；
- :class:`CancellationToken`：只读取消协议（``is_cancelled()``）；
- :class:`CancelToken`：``threading.Event`` 包装的默认实现，便于调度器/测试
  在阶段内部置位取消；
- :func:`cancellation_requested`：安全读取可选 token（``None`` → False）。

约定：取消优先于超时（与 :func:`src.sim.episode.results.finalize_execution_status`
的 ``cancelled > timed_out`` 优先级一致）；调用方发现到期/取消后立即锁存
终态事实并停止新增普通步，已完成物理步的真实轨迹/计数保留。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable

__all__ = [
    "CancelToken",
    "CancellationToken",
    "cancellation_requested",
    "deadline_reached",
]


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
