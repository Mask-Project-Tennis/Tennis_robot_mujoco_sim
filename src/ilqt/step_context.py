"""管线步骤上下文 — hook 回调的数据载体。

每个 hook 接收一个 StepContext 实例，可读取当前步的状态数据，
也可向 metrics 字典追加自定义指标。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class StepContext:
    """每步上下文 — hook 可读写。

    字段在管线各阶段逐步填充：
        初始: step_count, arm_state, ball_pos, ball_vel
        规划后: mpc_result
        安全后: u_cmd, is_safe
    """

    step_count: int
    arm_state: np.ndarray
    ball_pos: np.ndarray | None = None
    ball_vel: np.ndarray | None = None
    mpc_result: Any = None
    u_cmd: np.ndarray | None = None
    is_safe: bool = True
    metrics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionTarget:
    """MPC 已接纳执行窗口的单步只读目标快照。

    这份快照只描述执行链路口径，不是有效性账本，也不是相位标记。字段都是
    规划器拥有的回合事实，跨层交接时必须按以下约定解读：

    - ``p_hit``：期望击球点，即末端的 ``racket_center`` site 在击球时刻的
      目标位置；坐标系为 MuJoCo 世界坐标系（回合内冻结，不做机体变换），
      单位为米；
    - ``n_des``：期望拍面法向，世界坐标系下的单位向量（无量纲），与
      ``PlanningEnv.get_ee_normal`` 返回的实际拍面法向 ``n_rack`` 在同一世界
      坐标系比较；方向约定由规划目标构造（期望击球时刻球速反向，可配置翻转）；
    - ``k_hit``：从该结果返回边界起算的剩余 MPC 控制步数（整步，本身不带
      时间单位）。正常消费分支在该步控制已递减后发布快照，初始/随挥/恢复等
      分支保留当前执行窗口，因此不能把 ``k_hit`` 一律理解成“每步都已递减”的
      倒计时，也不能当作安全速度豁免预算；
    - ``p_hit``/``n_des`` 与 MPC 自有只读存储共享内存（只读 view），
      后续递减、重规划或 reset 不会改写已发布的旧快照；
    - 未接纳任何计划时由 ``MPCController.execution_target_snapshot`` 返回 ``None``。

    Attributes:
        k_hit: 返回边界处的剩余执行窗口（整步）；不是相位标记/安全速度预算。
        p_hit: 世界坐标系（米）期望击球点（球拍中心目标），与 MPC 自有只读
            数组共享内存的只读 view。
        n_des: 世界坐标系单位向量（期望拍面法向，无量纲），与 MPC 自有只读
            数组共享内存的只读 view。
    """

    k_hit: int
    p_hit: np.ndarray
    n_des: np.ndarray
