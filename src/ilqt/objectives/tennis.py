"""网球任务的局部目标装配（T3）。

本模块把「运行项集合 + 候选化击球终端 + 额外终端项 + Tube 走廊/softmin」
按消融模式组合成 :class:`~src.ilqt.objectives.types.LocalCost`，是生产击球
目标组合的唯一入口：**显式声明击球项角色**（``hit_term``），禁止用
``hasattr(term, "p_hit")`` 之类的方式猜测。

循环导入约束
============

本模块不得在模块顶层导入 ``src.ilqt.cost`` 或 ``src.ilqt.tube_cost``：
``cost`` 导入期会经 ``src.ilqt.objectives.types`` 触发 ``objectives`` 包初始化，
若此处再反向导入 ``cost`` 会形成 import 环。因此重型依赖全部在
:func:`assemble_tennis_local_cost` 内部延迟导入。

四消融模式
==========

================  ================  ==================
ablation_mode     走廊运行代价      softmin 击球终端
================  ================  ==================
``none``          否                否
``tube_only``     是                否
``softmin_only``  否                是
``full``          是                是
================  ================  ==================

四种模式都保留 ``extra_terminal_terms``（例如二次关节终端项）；``Q_du``
等跨步惩罚由统一目标外层 ``PlanningObjective.control_difference`` 承担，
不在本函数装配的局部运行项内；本模块不重建、不复制。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.ilqt.objectives.types import LocalCost
from src.ilqt.tube_types import HittingTube, TubeConfig

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.ilqt.components.protocols import RunningTerm, TerminalTerm
    from src.ilqt.robot_env_protocol import RobotEnv


#: 支持的消融模式（顺序即报告/表格展示顺序）。
ABLATION_MODES: tuple[str, ...] = ("none", "tube_only", "softmin_only", "full")

#: 需要空间走廊运行代价的模式。
_CORRIDOR_MODES: frozenset[str] = frozenset({"tube_only", "full"})

#: 需要候选化 softmin 击球终端的模式。
_SOFTMIN_MODES: frozenset[str] = frozenset({"softmin_only", "full"})


def _infer_horizon(tube: HittingTube) -> int:
    """按候选步推断规划地平线。

    ``assemble_tennis_local_cost`` 的 ``horizon`` 缺省为 None（生产目标工厂
    已显式传入 ``context.horizon``）；缺省时用 ``max(k_candidates) + 1`` 推断，
    保证走廊步集合的 ``0 <= k < horizon`` 过滤不会把全部候选裁掉。空候选返回 0。

    Args:
        tube: 候选化击球管道。

    Returns:
        推断出的地平线步数（>= 0）。
    """
    if len(tube.k_candidates) == 0:
        return 0
    max_k = int(np.max(np.asarray(tube.k_candidates)))
    return max(0, max_k + 1)


def assemble_tennis_local_cost(
    env: RobotEnv,
    running_terms: Sequence[RunningTerm],
    hit_term: TerminalTerm,
    extra_terminal_terms: Sequence[TerminalTerm],
    tube: HittingTube | None,
    tube_config: TubeConfig,
    ablation_mode: str,
    *,
    horizon: int | None = None,
) -> LocalCost:
    """按消融模式装配网球局部目标（显式组合，禁止角色猜测）。

    装配规则：

    - 基础组合恒为
      ``CompositeCost(env, running_terms, [hit_term, *extras], hit_term=hit_term)``，
      显式声明候选化击球终端角色；
    - ``tube_only``/``full`` 追加空间走廊运行代价；
    - ``softmin_only``/``full`` 把击球终端替换为候选化 softmin 聚合；
    - 额外终端项在四种模式下全部保留；
    - ``none`` 直接返回 ``CompositeCost``（无 wrapper 额外开销）。

    Args:
        env: 规划环境（满足 RobotEnv 协议）。
        running_terms: 局部运行项集合（生产由目标工厂装配；本函数不重建、
            不新增跨步惩罚）。
        hit_term: 候选化击球终端项（``TerminalHitTerm``），必须显式传入。
        extra_terminal_terms: 额外终端项集合；不得包含 ``hit_term``（避免双计）。
        tube: 候选化击球管道；``none`` 模式可为 None。
        tube_config: Tube 参数（走廊半宽/权重、softmin β 等）。
        ablation_mode: 消融模式，须在 :data:`ABLATION_MODES` 中。
        horizon: 规划地平线步数（keyword-only）；None 时按 :func:`_infer_horizon`
            从候选步推断。

    Returns:
        满足 :class:`LocalCost` 协议的目标对象（``CompositeCost`` 或 Tube 包装器）。

    Raises:
        ValueError: 非法 ``ablation_mode``；需要 Tube 但 ``tube``/配置为 None；
            额外终端项包含 ``hit_term``；``horizon`` 为负。
    """
    if ablation_mode not in ABLATION_MODES:
        raise ValueError(
            f"非法 ablation_mode={ablation_mode!r}；可选值为 {ABLATION_MODES}"
        )
    if tube_config is None:
        raise ValueError("tube_config 不得为 None：Tube 走廊/softmin 参数必须显式提供")
    if hit_term is None:
        raise ValueError("hit_term 不得为 None：候选化击球终端必须显式声明")
    extras = tuple(extra_terminal_terms or ())
    if any(term is hit_term for term in extras):
        raise ValueError(
            "extra_terminal_terms 不得包含 hit_term：击球终端只由 hit_term 承担，"
            "否则 softmin 替换后会重复计入击球项"
        )
    if horizon is not None and int(horizon) < 0:
        raise ValueError(f"horizon 必须为非负整数，实际为 {horizon!r}")

    enable_corridor = ablation_mode in _CORRIDOR_MODES
    enable_softmin = ablation_mode in _SOFTMIN_MODES

    # 延迟导入：避免 cost ↔ objectives 的导入期循环（见模块 docstring）。
    from src.ilqt.cost import CompositeCost

    base_cost = CompositeCost(
        env,
        list(running_terms),
        [hit_term, *extras],
        hit_term=hit_term,
    )

    # none：不叠加走廊与 softmin，直接返回基础组合（击球 + 额外终端项都保留）。
    if not enable_corridor and not enable_softmin:
        return base_cost

    if tube is None:
        raise ValueError(
            f"ablation_mode={ablation_mode!r} 需要候选化击球管道 tube，但实际为 None"
        )
    resolved_horizon = int(horizon) if horizon is not None else _infer_horizon(tube)

    from src.ilqt.tube_cost import TubeHittingCostWrapper

    return TubeHittingCostWrapper(
        env,
        base_cost,
        tube,
        resolved_horizon,
        tube_config,
        enable_corridor=enable_corridor,
        enable_softmin=enable_softmin,
    )


__all__ = ["ABLATION_MODES", "assemble_tennis_local_cost"]
