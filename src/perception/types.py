"""感知层跨层数据定义：球观测样本与估计快照。

本模块只放轻量数据合同，不包含融合/预测算法，也不读写传感器或时钟。
样本身份（``sample_id``）与观测时刻（``observed_at``）由采样边界显式给出，
查询时刻（``state_at``）由消费者显式传入；内部依赖已验证合同，只在适配
边界对时间、维度、有限值做一次校验。

这些类型只是数据边界，不拥有状态：后验、计划与执行事实分别由估计器、
规划与回合编排维护。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

#: 速度来源标记：实测 / 位置差分 / 已知初态 / 不可用。
VelocitySource = Literal["measured", "difference", "known_initial", "unavailable"]

#: 估计来源标记：真值 / 观测 / 滤波后验 / 只读外推。
EstimateSource = Literal["truth", "observed", "filtered", "extrapolated"]


@dataclass(frozen=True)
class BallObservation:
    """一次球观测样本。

    Attributes:
        sample_id: ``(reset 代次, 来源采样序号)`` 二元组；同一代次内由采样
            边界给出且应单调增长，用于一处身份去重（重复样本不得二次融合）。
        observed_at: 观测的物理时刻（s），属于该感知源初始化时声明的时域。
        position: 观测位置 ``(3,)``，单位米。
        velocity: 观测速度 ``(3,)``，单位米/秒；``None`` 表示仅位置样本，
            需要由门控用差分或已知初态补全速度。
        velocity_source: 速度来源标记（见 :data:`VelocitySource`）。
    """

    sample_id: tuple[int, int]
    observed_at: float
    position: NDArray[np.floating]
    velocity: NDArray[np.floating] | None
    velocity_source: VelocitySource

    def __post_init__(self) -> None:
        """构造时复制数组并校验一次数据合同（边界不依赖隐式假设）。

        Raises:
            ValueError: 样本身份、时刻、来源标记或维度/有限值非法。
        """
        sample_id = self.sample_id
        if not isinstance(sample_id, tuple) or len(sample_id) != 2:
            raise ValueError(
                f"sample_id 必须是 (代次, 序号) 二元组，实际 {sample_id!r}"
            )
        object.__setattr__(
            self, "sample_id", (int(sample_id[0]), int(sample_id[1]))
        )
        observed_at = float(self.observed_at)
        if not np.isfinite(observed_at):
            raise ValueError(
                f"observed_at 必须为有限值，实际 {self.observed_at!r}"
            )
        object.__setattr__(self, "observed_at", observed_at)
        object.__setattr__(
            self, "position", _check_vector(self.position, "BallObservation.position")
        )
        if self.velocity is not None:
            object.__setattr__(
                self,
                "velocity",
                _check_vector(self.velocity, "BallObservation.velocity"),
            )
        if self.velocity_source not in (
            "measured",
            "difference",
            "known_initial",
            "unavailable",
        ):
            raise ValueError(f"未知速度来源标记: {self.velocity_source!r}")


@dataclass(frozen=True)
class BallEstimate:
    """某一物理时刻的球状态估计快照。

    Attributes:
        sample_id: 该估计依据的最新样本身份；真值模式使用 ``(代次, 物理步)``。
        observed_at: 该估计所依据的最新观测的物理时刻（s）。
        state_at: 该估计对应的物理时刻（查询时刻，s）。
        position: 估计位置 ``(3,)``，单位米。
        velocity: 估计速度 ``(3,)``，单位米/秒。
        source: 该估计的来源标记（见 :data:`EstimateSource`）。
    """

    sample_id: tuple[int, int]
    observed_at: float
    state_at: float
    position: NDArray[np.floating]
    velocity: NDArray[np.floating]
    source: EstimateSource

    def __post_init__(self) -> None:
        """构造时复制数组并校验一次数据合同。

        Raises:
            ValueError: 样本身份、时刻顺序、来源标记或维度/有限值非法。
        """
        sample_id = self.sample_id
        if not isinstance(sample_id, tuple) or len(sample_id) != 2:
            raise ValueError(
                f"sample_id 必须是 (代次, 序号) 二元组，实际 {sample_id!r}"
            )
        object.__setattr__(
            self, "sample_id", (int(sample_id[0]), int(sample_id[1]))
        )
        observed_at = float(self.observed_at)
        state_at = float(self.state_at)
        for name, value in (("observed_at", observed_at), ("state_at", state_at)):
            if not np.isfinite(value):
                raise ValueError(f"{name} 必须为有限值，实际 {value!r}")
        if observed_at > state_at:
            raise ValueError(
                "observed_at 不得晚于 state_at："
                f"observed_at={observed_at!r} state_at={state_at!r}"
            )
        object.__setattr__(self, "observed_at", observed_at)
        object.__setattr__(self, "state_at", state_at)
        object.__setattr__(
            self, "position", _check_vector(self.position, "BallEstimate.position")
        )
        object.__setattr__(
            self, "velocity", _check_vector(self.velocity, "BallEstimate.velocity")
        )
        if self.source not in ("truth", "observed", "filtered", "extrapolated"):
            raise ValueError(f"未知估计来源标记: {self.source!r}")


def _check_vector(value: object, name: str) -> NDArray[np.floating]:
    """校验一维三分量有限向量并返回构造期独立副本（非只读数组）。

    Args:
        value: 待校验对象。
        name: 出错信息中使用的字段名。

    Returns:
        ``(3,)`` 的只读浮点数组副本。

    Raises:
        ValueError: 维度不是 ``(3,)``、含非有限值或不是数值数组。
    """
    array = np.asarray(value, dtype=float)
    if array.shape != (3,):
        raise ValueError(f"{name} 必须是 (3,) 向量，实际形状 {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含非有限值: {array!r}")
    return array.copy()


def validate_ball_observation(observation: BallObservation) -> None:
    """在适配边界校验一次观测样本的维度与有限性。

    Args:
        observation: 待校验的观测样本。

    Raises:
        ValueError: 观测时刻非有限值、速度来源标记非法或位置/速度维度错误。
    """
    if not np.isfinite(observation.observed_at):
        raise ValueError(f"observed_at 必须为有限值，实际 {observation.observed_at!r}")
    if observation.velocity_source not in (
        "measured",
        "difference",
        "known_initial",
        "unavailable",
    ):
        raise ValueError(f"未知速度来源标记: {observation.velocity_source!r}")
    _check_vector(observation.position, "BallObservation.position")
    if observation.velocity is not None:
        _check_vector(observation.velocity, "BallObservation.velocity")


def validate_ball_estimate(estimate: BallEstimate) -> None:
    """在适配边界校验一次估计快照的维度与有限性。

    Args:
        estimate: 待校验的估计快照。

    Raises:
        ValueError: 时刻非有限值或位置/速度维度错误。
    """
    for name, value in (
        ("observed_at", estimate.observed_at),
        ("state_at", estimate.state_at),
    ):
        if not np.isfinite(value):
            raise ValueError(f"{name} 必须为有限值，实际 {value!r}")
    _check_vector(estimate.position, "BallEstimate.position")
    _check_vector(estimate.velocity, "BallEstimate.velocity")
    if estimate.observed_at > estimate.state_at:
        raise ValueError(
            "observed_at 不得晚于 state_at："
            f"observed_at={estimate.observed_at!r} "
            f"state_at={estimate.state_at!r}"
        )
