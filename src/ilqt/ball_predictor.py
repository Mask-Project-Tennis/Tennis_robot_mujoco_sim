"""球轨迹预测器 — 解析抛物线 + 地面弹跳。

纯数学单元，不依赖 MuJoCo。与 ``RM65Env._handle_ball_bounce`` /
``ProfileSimEnv._handle_ball_bounce`` 行为一致。

球物理参数（半径/恢复系数/切向摩擦）默认取共享常量
``src.robot.constants``，但允许按任务解析出的 ``BallPhysicsConfig`` 显式
覆盖（R1-09）：执行环境预测器、主规划环境预测器与独立 planning factory
必须使用同一份解析值，缺省时行为与改动前逐位一致。
"""

from __future__ import annotations

import math

import numpy as np

from src.robot.constants import BALL_RADIUS as _BALL_RADIUS
from src.robot.constants import BOUNCE_RESTITUTION as _BR
from src.robot.constants import BOUNCE_TANGENTIAL_FRICTION as _BTF


class BallPredictor:
    """球轨迹预测器 — 解析抛物线 + 地面弹跳。

    纯数学单元，不依赖 MuJoCo。与执行环境解析弹跳 handler 行为一致。

    Attributes:
        BALL_RADIUS: 类级默认球半径 (m)，来自 ``src.robot.constants``。
        BOUNCE_RESTITUTION: 类级默认恢复系数，来自 ``src.robot.constants``。
        BOUNCE_TANGENTIAL_FRICTION: 类级默认切向摩擦系数，来自常量。
        ball_radius: 本预测器实际使用的球半径 (m)。
        bounce_restitution: 本预测器实际使用的恢复系数。
        bounce_friction: 本预测器实际使用的切向摩擦系数。
    """

    BALL_RADIUS: float = _BALL_RADIUS
    BOUNCE_RESTITUTION: float = _BR
    BOUNCE_TANGENTIAL_FRICTION: float = _BTF

    def __init__(
        self,
        dt: float,
        g: float = 9.81,
        *,
        ball_radius: float | None = None,
        bounce_restitution: float | None = None,
        bounce_friction: float | None = None,
    ) -> None:
        """初始化球轨迹预测器。

        Args:
            dt: 仿真时间步长 (s)。
            g: 重力加速度 (m/s²)，向下为正。
            ball_radius: 球半径 (m)；None 时取类级默认常量（缺省行为不变）。
            bounce_restitution: 地面弹跳恢复系数；None 时取类级默认常量。
            bounce_friction: 落地切向摩擦系数；None 时取类级默认常量。

        Raises:
            ValueError: dt/g 非正或非有限、半径非正、恢复系数/摩擦系数为负
                或非有限。
        """
        self._dt = float(dt)
        self._g = float(g)
        if not math.isfinite(self._dt) or self._dt <= 0.0:
            raise ValueError(f"dt 必须为正有限值，收到 {dt!r}")
        if not math.isfinite(self._g) or self._g <= 0.0:
            raise ValueError(f"g 必须为正有限值，收到 {g!r}")
        # 球物理参数：显式解析值优先，缺省回落到类级常量（行为与改动前一致）。
        self.ball_radius = self._resolve_value(
            "ball_radius",
            ball_radius,
            self.BALL_RADIUS,
            positive=True,
        )
        self.bounce_restitution = self._resolve_value(
            "bounce_restitution",
            bounce_restitution,
            self.BOUNCE_RESTITUTION,
        )
        self.bounce_friction = self._resolve_value(
            "bounce_friction",
            bounce_friction,
            self.BOUNCE_TANGENTIAL_FRICTION,
        )
        # 默认状态：原点静止
        self._pos = np.zeros(3)
        self._vel = np.zeros(3)

    @staticmethod
    def _resolve_value(
        name: str,
        value: float | None,
        default: float,
        *,
        positive: bool = False,
    ) -> float:
        """解析并校验一个球物理参数（None 回落到默认值）。

        Args:
            name: 字段名（用于错误信息）。
            value: 显式解析值；None 时使用 ``default``。
            default: 缺省值（来自 ``src.robot.constants``）。
            positive: True 时要求严格大于 0（半径）；False 时允许 0。

        Returns:
            校验后的 float 参数值。

        Raises:
            ValueError: 非有限、越界（半径非正或系数为负）。
        """
        resolved = float(default if value is None else value)
        if not math.isfinite(resolved):
            raise ValueError(f"{name} 必须为有限值，收到 {resolved!r}")
        if positive:
            if resolved <= 0.0:
                raise ValueError(f"{name} 必须为正数，收到 {resolved!r}")
        elif resolved < 0.0:
            raise ValueError(f"{name} 必须为非负数，收到 {resolved!r}")
        return resolved

    def set_state(self, pos: np.ndarray, vel: np.ndarray) -> None:
        """设置球状态（位置 + 速度）。

        Args:
            pos: 球的当前位置，形状 (3,)。
            vel: 球的当前速度，形状 (3,)。
        """
        self._pos = np.asarray(pos, dtype=float).copy()
        self._vel = np.asarray(vel, dtype=float).copy()

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """返回当前球状态。

        Returns:
            (pos, vel) 元组，均为 (3,) 数组的拷贝。
        """
        return self._pos.copy(), self._vel.copy()

    def predict(self, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        """从当前状态预测 n_steps 步轨迹。

        使用 set_state 设置的状态。
        Returns: (positions (n,3), velocities (n,3))。
        """
        return self._simulate(self._pos, self._vel, n_steps)

    def predict_from(
        self, p0: np.ndarray, v0: np.ndarray, n_steps: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """从指定初始状态预测（不依赖 set_state）。

        供 PlanningEnv.predict_ball_trajectory(p0, v0, n) 委托调用。

        Args:
            p0: 初始位置 (3,)。
            v0: 初始速度 (3,)。
            n_steps: 预测步数。

        Returns:
            (positions (n,3), velocities (n,3))。
        """
        return self._simulate(p0, v0, n_steps)

    def _simulate(
        self, p0: np.ndarray, v0: np.ndarray, n_steps: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """从指定初始状态解析积分 n_steps 步。

        每步用解析运动学公式（单步精确）更新：
          v_new = v + a*dt
          p_new = p + v*dt + 0.5*a*dt^2
        其中 a = [0,0,-g]。该更新在多步上严格等价于解析抛物线
        p(t) = p0 + v0*t + 0.5*a*t^2。途中检测地面弹跳（半径/恢复系数/
        切向摩擦取本实例解析值，缺省即共享常量）。

        Args:
            p0: 初始位置 (3,)。
            v0: 初始速度 (3,)。
            n_steps: 预测步数。

        Returns:
            (positions (n,3), velocities (n,3))。
        """
        dt = self._dt
        # 加速度向量（仅 z 方向，向下）
        a = np.array([0.0, 0.0, -self._g])

        positions = np.empty((n_steps, 3))
        velocities = np.empty((n_steps, 3))

        pos = np.asarray(p0, dtype=float).copy()
        vel = np.asarray(v0, dtype=float).copy()

        for k in range(n_steps):
            # 解析抛物线：用当前速度 + 半加速度积分位置，随后更新速度
            pos = pos + vel * dt + 0.5 * a * (dt ** 2)
            vel = vel + a * dt

            # 弹跳检测：与执行环境 _handle_ball_bounce 一致
            if pos[2] < self.ball_radius and vel[2] < 0:
                pos[2] = self.ball_radius
                vel[2] = -vel[2] * self.bounce_restitution
                vel[0] *= self.bounce_friction
                vel[1] *= self.bounce_friction

            positions[k] = pos
            velocities[k] = vel

        return positions, velocities
