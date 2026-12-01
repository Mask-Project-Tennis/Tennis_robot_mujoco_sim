"""统一规划目标包（objectives）。

本包提供与求解器解耦的「纯计值/导数」目标合同：

- :mod:`src.ilqt.objectives.types`：不可变数据合同与公开 Protocol；
- :mod:`src.ilqt.objectives.penalties`：控制差分等跨步惩罚；
- :mod:`src.ilqt.objectives.core`：组合目标、能力声明与求解问题准备。

其中 :mod:`src.ilqt.objectives.tennis` 提供网球任务的生产击球组合装配
（四消融模式：``none``/``tube_only``/``softmin_only``/``full``）；该模块
只做显式组合，重型的 ``cost``/``tube_cost`` 依赖在装配函数内部延迟导入，
以保持 ``cost ↔ objectives`` 无导入期循环。
"""

from src.ilqt.objectives.core import LegacyRunningCostAdapter, PlanningObjective
from src.ilqt.objectives.penalties import (
    ControlDifferencePenalty,
    DiscreteAccelerationPenalty,
)
from src.ilqt.objectives.tennis import ABLATION_MODES, assemble_tennis_local_cost
from src.ilqt.objectives.types import (
    F64,
    CurvatureContract,
    LocalCost,
    ObjectiveRequirements,
    SolverReadyProblem,
    StageD,
    TermDescriptor,
    TerminalD,
    TermRole,
    TransitionPenalty,
    validate_trajectory,
)

__all__ = [
    "ABLATION_MODES",
    "F64",
    "ControlDifferencePenalty",
    "CurvatureContract",
    "DiscreteAccelerationPenalty",
    "LegacyRunningCostAdapter",
    "LocalCost",
    "ObjectiveRequirements",
    "PlanningObjective",
    "SolverReadyProblem",
    "StageD",
    "TermDescriptor",
    "TermRole",
    "TerminalD",
    "TransitionPenalty",
    "assemble_tennis_local_cost",
    "validate_trajectory",
]
