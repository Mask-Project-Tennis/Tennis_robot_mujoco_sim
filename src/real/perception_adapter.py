"""BallPerceiver → PerceptionComponent（可组合管线）适配器。

把 :class:`~src.real.ball_perceiver.BallPerceiver` 包装为
:class:`~src.ilqt.components.protocols.PerceptionComponent` Protocol 实现，
统一仿真/真机编排。适配器只做**纯转发**（不做时钟/坐标推断或换算）：

- ``observe(step, *, now)`` → ``BallPerceiver.observe(now=now)``；
- ``get_ball_estimate(step, *, state_at)`` → ``BallPerceiver.estimate_at(state_at)``；
- ``unavailable_reason`` → ``BallPerceiver.unavailable_reason``（只读，原样转发
  传感器未运行、时间映射未知、查询早于最新样本等真实原因）；
- ``reset()`` → ``BallPerceiver.reset()``。

设备时域→本回合时域的偏移与位置坐标系必须在构造 ``BallPerceiver`` 时**显式
声明**（``device_time_offset`` / ``position_frame``）；适配器不建立、不推断、
不代填任何映射。映射未知时 ``estimate_at`` 返回 ``None``，适配器原样转发该
不可用事实，不缓存交付。

适配器不保存球状态、不做缓存交付、不读取时钟：采样由 ``observe`` 显式驱动，
查询只读。
"""

from __future__ import annotations

from src.perception.types import BallEstimate
from src.real.ball_perceiver import BallPerceiver


class PerceptionAdapter:
    """BallPerceiver → PerceptionComponent Protocol 适配器。

    Args:
        perceiver: 球感知器（设备采样边界 → 观测门控）。
    """

    def __init__(self, perceiver: BallPerceiver) -> None:
        """初始化适配器。

        Args:
            perceiver: BallPerceiver 实例。
        """
        self._perceiver = perceiver

    def observe(self, step: int, *, now: float) -> None:
        """在采样边界接纳一次球观测（重复/旧样本由感知器内部去重）。

        Args:
            step: 当前物理步数（真机采样按设备数据到达节奏，参数仅保持
                Protocol 兼容，不参与时间推算）。
            now: 主机当前时刻（s）；仅作为映射未知时的接收依据，采样时刻
                始终取自设备时间戳。
        """
        del step  # Protocol 兼容参数；真机采样节奏由传感器数据到达决定
        self._perceiver.observe(now=now)

    def get_ball_estimate(
        self, step: int, *, state_at: float
    ) -> BallEstimate | None:
        """只读查询 ``state_at`` 时刻的球估计（不触发观测）。

        Args:
            step: 当前物理步数（仅保持 Protocol 兼容，不参与时间推算）。
            state_at: 本回合时域的查询时刻（s）。

        Returns:
            估计快照；当前不可用（时钟/坐标映射未知、传感器停止、无后验）
            时为 ``None``。
        """
        del step  # Protocol 兼容参数
        return self._perceiver.estimate_at(state_at)

    def reset(self) -> None:
        """重置感知器（新 episode 时调用）。"""
        self._perceiver.reset()

    @property
    def unavailable_reason(self) -> str | None:
        """当前估计不可用的真实原因（只读转发感知器事实）。

        R3-03：真实适配边界不把来源原因改写成统一文本；传感器未运行、时间
        映射未知、坐标映射未知等事实原样交给编排层记录。

        Returns:
            原因字符串；存在可用后验或尚无不可用事实时为 ``None``。
        """
        return self._perceiver.unavailable_reason
