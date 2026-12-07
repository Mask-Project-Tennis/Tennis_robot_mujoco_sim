"""球态感知测试替身（S1：多个测试共用的固定球态替身）。

只提供“固定球态 → ``BallEstimate``”这一种最小行为，与生产
``PerceptionComponent`` 的现行窄接口一致（``observe`` 接纳、查询纯读）。
晚就绪、抛错、计数、脚本传感器等专用行为留在各自测试文件内，本模块不建立
万能 fake。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.perception.types import BallEstimate

_DEFAULT_POSITION: np.ndarray = np.zeros(3, dtype=np.float64)
_DEFAULT_VELOCITY: np.ndarray = np.zeros(3, dtype=np.float64)


class FixedBallPerception:
    """固定球态感知替身：把固定位置/速度映射为只读球估计。

    ``observe(step, *, now)`` 只记录一次接纳，不消费噪声/不做滤波；
    ``get_ball_estimate(step, *, state_at)`` 是纯查询，不推进后验。
    子类可覆写 ``get_ball_state``/``get_ball_estimate`` 注入专用行为
    （计数、晚就绪、抛错等留在各自测试文件）。

    Args:
        position: 固定球位置（m，世界系），缺省零向量。
        velocity: 固定球速度（m/s，世界系），缺省零向量。
        source: 估计来源标记，缺省 ``"truth"``（真值路径）。
        sample_id_prefix: ``BallEstimate.sample_id`` 的来源代次前缀；
            样本身份为 ``(sample_id_prefix, step)``。
    """

    def __init__(
        self,
        *,
        position: Any = None,
        velocity: Any = None,
        source: str = "truth",
        sample_id_prefix: int = 0,
    ) -> None:
        self._position = (
            _DEFAULT_POSITION.copy()
            if position is None
            else np.array(position, dtype=np.float64)
        )
        self._velocity = (
            _DEFAULT_VELOCITY.copy()
            if velocity is None
            else np.array(velocity, dtype=np.float64)
        )
        self._source = str(source)
        self._sample_id_prefix = int(sample_id_prefix)

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """返回固定球态的位置/速度副本（不暴露内部数组）。

        Args:
            step: 当前物理步号（本替身不区分步号，保留接口形状）。

        Returns:
            ``(position, velocity)`` 两个独立副本。
        """
        del step
        return self._position.copy(), self._velocity.copy()

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        """接纳本步观测（测试替身：无滤波，只保留接口形状）。

        Args:
            step: 当前物理步号。
            now: 本次观测时刻（秒）。
        """
        del step, now

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """返回纯读球估计（把固定球态包装为 ``BallEstimate``）。

        Args:
            step: 当前物理步号，参与样本身份。
            state_at: 查询目标时刻（秒）。

        Returns:
            固定球态对应的 ``BallEstimate``；本替身总有可用估计。
        """
        position, velocity = self.get_ball_state(step=step)
        return BallEstimate(
            sample_id=(self._sample_id_prefix, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.asarray(position, dtype=np.float64).copy(),
            velocity=np.asarray(velocity, dtype=np.float64).copy(),
            source=self._source,
        )

    def reset(self) -> None:
        """复位感知（测试替身：无内部状态）。"""
