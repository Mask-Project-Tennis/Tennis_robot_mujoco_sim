"""ProfilePlanningEnv — 规划副本环境 + 球预测适配层（阶段 3 · Task 3.4）。

职责（施工计划 §共享接口契约 RobotEnvironments 条目）：
- 仅封装 ``BoundRobotEnv``（3.3 冻结接口）+ ``BallPredictor``：规划计算
  环境继承 3.3 的全部状态/推进/FK/IK/执行器模式行为，**新增的只有球
  预测绑定**；
- 虚拟球（解析预测存储）：``set_ball_state`` / ``get_ball_state`` /
  ``get_ball_pos`` / ``get_ball_vel`` / ``set_ball_vel`` 与
  ``predict_ball_trajectory``，与 ``PlanningEnv`` 的球状态委托完全同构
  （鸭子兼容，供 do_replan / 3.8 规划链复用）；
- **球预测与物理球存储分离**：本类持有的球状态是 ``BallPredictor``
  的纯内存状态，与执行环境（ProfileSimEnv）的 MuJoCo 物理球无任何
  共享；调用本类球接口不触碰任何 MjData。

球物理（R1-09）：构造时可选传入任务解析出的 ``BallPhysicsConfig``，
使本环境的 ``BallPredictor`` 与执行环境预测器、独立 planning factory
使用同一份半径/恢复系数/切向摩擦；不传时回落共享常量，行为与改动前
逐位一致。

规划路径的碰撞语义：工厂交付的 ``ProfilePlanningEnv`` 基于裸模型
（无球 free joint、无显式 pair、几何掩码全 0）—— 禁用球接触、不承担
真实碰撞判定（碰撞保护由执行路径与 3.7 保护对检查负责）。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.ilqt.ball_predictor import BallPredictor
from src.robot.model_factory import RobotModelBundle
from src.sim.bound_robot_env import BoundRobotEnv

logger = logging.getLogger(__name__)

Array = NDArray[np.float64]


def _ball_predictor_kwargs(ball_physics: Any | None) -> dict[str, float]:
    """把解析出的球物理配置转换为 ``BallPredictor`` 关键字参数。

    Args:
        ball_physics: 任务解析出的 ``BallPhysicsConfig``（或带同名属性的
            等价对象）；``None`` 表示未解析，返回空字典以使用预测器类级
            默认常量（缺省行为不变）。

    Returns:
        ``BallPredictor`` 的球物理关键字参数；未解析时为空字典。
    """
    if ball_physics is None:
        return {}
    return {
        "ball_radius": float(ball_physics.ball_radius),
        "bounce_restitution": float(ball_physics.bounce_restitution),
        "bounce_friction": float(ball_physics.bounce_friction),
    }


class ProfilePlanningEnv(BoundRobotEnv):
    """MPC 规划副本环境 — BoundRobotEnv + BallPredictor 虚拟球绑定。

    用法::

        planning = ProfilePlanningEnv(bare_bundle)
        planning.set_ball_state(pos, vel)      # 虚拟球（解析预测存储）
        traj = planning.predict_ball_trajectory(pos, vel, n)

    Attributes:
        NQ/NX/NU: 主动臂维数（实例属性）。
        model: 裸模型（无球；由工厂交付时几何碰撞掩码全 0）。
        data: live MuJoCo 数据（仅臂状态/运动学计算）。
    """

    def __init__(
        self,
        bundle: RobotModelBundle,
        *,
        ball_physics: Any | None = None,
    ) -> None:
        """初始化规划副本环境并绑定球预测器。

        Args:
            bundle: 裸模型同源组装结果（load_robot_model 产物；
                无球 free joint，规划不承担球物理）。
            ball_physics: 任务解析出的球物理配置（``BallPhysicsConfig``）；
                ``None`` 时预测器回落共享常量（缺省行为与改动前一致）。
        """
        # —— reset 基准先于 super().__init__ 就绪（基类构造末尾调用 reset，
        # 覆写版 reset 会把虚拟球恢复到该基准）——
        self._initial_ball_pos = np.zeros(3, dtype=np.float64)
        self._initial_ball_vel = np.zeros(3, dtype=np.float64)
        super().__init__(bundle)
        # 球轨迹预测器（解析抛物线；与执行环境物理球分离）；构造期基类
        # reset 尚无预测器，此处显式对齐到初始基准。R1-09：预测器的球
        # 物理参数取任务解析值（未解析时回落类级常量）。
        self._ball = BallPredictor(
            dt=self.dt, **_ball_predictor_kwargs(ball_physics)
        )
        self._ball.set_state(self._initial_ball_pos, self._initial_ball_vel)
        logger.debug(
            "ProfilePlanningEnv 初始化: n=%d dt=%.6f 球半径=%.4f "
            "恢复系数=%.3f 切向摩擦=%.3f（robot_id: %s）",
            self.NQ,
            self.dt,
            self._ball.ball_radius,
            self._ball.bounce_restitution,
            self._ball.bounce_friction,
            bundle.parameters.robot_id,
        )

    # ------------------------------------------------------------ 只读属性

    @property
    def ball_predictor(self) -> BallPredictor:
        """解析球轨迹预测器（只读复用；预测不触碰任何 MjData）。"""
        return self._ball

    # ------------------------------------------------------------ reset 基准

    def set_initial_ball_state(self, pos: Array, vel: Array) -> None:
        """设置虚拟球 reset 基准并同步写入当前虚拟球状态（工厂消费）。

        工厂（``build_r1d_env_pair`` / ``build_r1d_environments``）用 task 的
        球初位/初速调用本方法，使规划侧虚拟球初态与执行侧物理球初态一致；
        ``reset`` 将恢复到这里记录的基准。

        Args:
            pos: (3,) reset 基准球位置（世界系，m）。
            vel: (3,) reset 基准球速度（世界系，m/s）。

        Raises:
            ValueError: shape 不符或含非有限值（写入前拒绝）。
        """
        pos_arr = self._validate_ball_vector(pos, "pos")
        vel_arr = self._validate_ball_vector(vel, "vel")
        self._initial_ball_pos = pos_arr.copy()
        self._initial_ball_vel = vel_arr.copy()
        self._ball.set_state(pos_arr, vel_arr)

    def reset(self, q0: Array | None = None) -> np.ndarray:
        """重置臂状态到初始位形，并把虚拟球恢复到 reset 基准。

        Args:
            q0: (n,) 初始关节角；None 时用 parameters.init_q。

        Returns:
            初始主动臂状态 (2n,)。

        Raises:
            ValueError: q0 shape 不符或含非有限值。
        """
        state = super().reset(q0)
        # 基类构造期会调用本覆写，此时预测器尚未创建（构造末尾再对齐）
        ball = getattr(self, "_ball", None)
        if ball is not None:
            ball.set_state(self._initial_ball_pos, self._initial_ball_vel)
        return state

    @staticmethod
    def _validate_ball_vector(value: Array, name: str) -> np.ndarray:
        """校验球向量为 (3,) 有限 float64（返回新数组副本）。

        Raises:
            ValueError: shape 不是 (3,) 或含非有限值。
        """
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"虚拟球 {name} 形状必须为 (3,)，收到 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"虚拟球 {name} 含非有限值")
        return np.array(arr, dtype=np.float64, copy=True)

    # ------------------------------------------------------------ 虚拟球委托

    def set_ball_state(self, pos: Array, vel: Array) -> None:
        """设置虚拟球状态（解析预测用，不触碰任何 MjData）。

        Args:
            pos: 球的当前位置 (3,)。
            vel: 球的当前速度 (3,)。
        """
        self._ball.set_state(pos, vel)

    def get_ball_state(self) -> tuple[np.ndarray, np.ndarray]:
        """返回虚拟球 (pos, vel)（新数组副本）。"""
        return self._ball.get_state()

    def get_ball_pos(self) -> np.ndarray:
        """返回虚拟球位置 (3,)。"""
        return self._ball.get_state()[0]

    def get_ball_vel(self) -> np.ndarray:
        """返回虚拟球速度 (3,)。"""
        return self._ball.get_state()[1]

    def set_ball_vel(self, vel: Array) -> None:
        """仅设置虚拟球速度（不改变位置）。

        Args:
            vel: 球的新速度 (3,)。
        """
        pos, _ = self._ball.get_state()
        self._ball.set_state(pos, vel)

    def predict_ball_trajectory(
        self, ball_pos: Array, ball_vel: Array, n_steps: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """解析抛物线预测球轨迹（含地面弹跳），不改规划环境 MuJoCo 状态。

        委托给 ``BallPredictor.predict_from``。

        Args:
            ball_pos: 初始位置 (3,)。
            ball_vel: 初始速度 (3,)。
            n_steps: 预测步数。

        Returns:
            (positions (n,3), velocities (n,3))。
        """
        return self._ball.predict_from(ball_pos, ball_vel, n_steps)
