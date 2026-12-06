"""仿真感知组件 — 在采样边界读球真值，在查询边界只读投影。

实现 ``PerceptionComponent`` Protocol：``observe(step, *, now)`` 在物理步边界
把当前球真值作为一个带时刻的样本交给门控（可选加噪/融合）；``get_ball_estimate``
只读地返回目标时刻的 :class:`~src.perception.types.BallEstimate`，不读传感器、
不推进物理，也不重复融合。

无门控时 ``get_ball_estimate`` 直接读环境真值并标记 ``source="truth"``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.perception.types import BallEstimate, BallObservation

if TYPE_CHECKING:
    from src.perception.ball_obs_gate import BallObservationGate


class SimPerception:
    """仿真感知组件：从 MuJoCo 环境读球状态并按显式时间查询。

    Args:
        env: 含球状态接口的环境实例（RM65Env / ProfileSimEnv 等，按
            ``get_ball_state`` / ``get_ball_pos`` / ``get_ball_vel`` 接口消费，
            不绑定具体类型）。
        obs_gate: 可选观测门控（``BallObservationGate``）；``None`` 时直接读真值。
    """

    def __init__(
        self,
        env: object,
        obs_gate: BallObservationGate | None = None,
    ) -> None:
        """初始化感知组件。

        Args:
            env: 含球状态接口的环境实例。
            obs_gate: 可选观测门控。
        """
        self._env = env
        self._obs_gate = obs_gate
        self._generation = 0

    @property
    def unavailable_reason(self) -> str | None:
        """返回当前不可用原因；有可用估计时返回 ``None``。"""
        if self._obs_gate is None:
            return None
        return self._obs_gate.unavailable_reason

    def observe(self, step: int, *, now: float) -> None:
        """在物理步边界采样一次球真值并交给门控。

        Args:
            step: 当前物理步数（同一 reset 代次内用于样本身份）。
            now: 当前物理时刻（s），作为该样本的观测时刻。
        """
        if self._obs_gate is None:
            return
        pos = self._env.get_ball_pos()  # type: ignore[attr-defined]
        if pos is None:
            return
        # 仿真只提供「真值 + 观测噪声」的等效传感器：位置与速度都在同一
        # 采样时刻加噪后接纳，速度标为 measured（仿真观测模型本身可测速，
        # 与仅位置的真实传感器差分路径区分）。门控负责加噪与去重。
        truth = self._env.get_ball_truth_state()  # type: ignore[attr-defined]
        if truth is None:
            return
        self._obs_gate.observe(
            BallObservation(
                sample_id=(self._generation, int(step)),
                observed_at=float(now),
                position=np.array(pos, dtype=float, copy=True),
                velocity=np.array(truth[1], dtype=float, copy=True),
                velocity_source="measured",
            )
        )

    @property
    def estimates_from_observations(self) -> bool:
        """是否由观测派生球估计（R2-03a 能力声明）。

        ``obs_gate`` 存在表示估计由观测/门控派生；``obs_gate=None`` 为真值
        直读模式，按既有真值路径处理（不把真值快照当作估计模式输入）。

        Returns:
            True 表示估计来自观测；False 表示纯真值直读。
        """
        return self._obs_gate is not None

    def get_ball_estimate(
        self, step: int, *, state_at: float
    ) -> BallEstimate | None:
        """只读查询目标物理时刻的球估计。

        Args:
            step: 当前物理步数（无门控真值模式用于样本身份）。
            state_at: 目标物理时刻（s）。

        Returns:
            球估计快照；未就绪或环境无球状态时返回 ``None``。
        """
        if self._obs_gate is not None:
            return self._obs_gate.estimate_at(float(state_at))
        state = self._env.get_ball_state()  # type: ignore[attr-defined]
        if state is None:
            return None
        pos, vel = state
        return BallEstimate(
            sample_id=(self._generation, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.array(pos, dtype=float, copy=True),
            velocity=np.array(vel, dtype=float, copy=True),
            source="truth",
        )

    def reset(self) -> None:
        """重置门控状态并推进样本代次（新 episode 时调用）。"""
        self._generation += 1
        if self._obs_gate is not None:
            self._obs_gate.reset()
