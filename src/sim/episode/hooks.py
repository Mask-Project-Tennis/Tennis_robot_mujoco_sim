"""V12 回合的 hook / 轨迹记录装配辅助。

本模块只做两件事：按需构造 :class:`TrajectoryRecorder` 并生成其
``on_executed`` hook；把记录 hook 与调用方额外传入的 ``post_exec`` hook
分槽返回（两者语义不同，见 :func:`build_execution_hooks`）。另外保留 R07
要求的球 history 首帧播种函数（``_seed_ball_history``）。

状态所有权：``recorder`` 由本模块创建后交给 ``EpisodeAssembly``，之后只由
``execution.run_v12_episode_impl`` 在击打后阶段/落盘阶段使用；本模块不缓存
也不释放它。``sim_component`` 由 ``assembly`` 创建，本模块只覆盖其 history
首帧。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.components.sim_component import SimComponent
from src.robot.constants import INIT_Q_LEFT

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查使用，避免运行期循环导入
    from src.sim.episode.preparation import EpisodePreparation

logger = logging.getLogger(__name__)


def _seed_ball_history(
    sim_component: SimComponent,
    *,
    ball_pos: np.ndarray,
    ball_vel: np.ndarray,
) -> None:
    """把球位置/速度 history 的首帧设为环境初态（R07）。

    调用方必须传入写入 ``execution.set_ball_state`` 的同一对初态
    （``p0_real``/``v0_real``，已含 ``ball_speed_perturb_pct`` 扰动），
    保证产物 ``ball_initial`` 与轨迹首帧同源。

    Args:
        sim_component: 轨迹 history 宿主。
        ball_pos: 环境实际初态位置（3,）。
        ball_vel: 环境实际初态速度（3,）。
    """
    sim_component.ball_pos_history = [
        np.asarray(ball_pos, dtype=np.float64).copy()
    ]
    sim_component.ball_vel_history = [
        np.asarray(ball_vel, dtype=np.float64).copy()
    ]


def build_execution_hooks(
    prep: EpisodePreparation,
    *,
    dump_trajectory: Path | None,
    post_exec_hooks: tuple[Callable[[object], None], ...],
) -> tuple[
    Any,
    list[Callable[[object], None]],
    list[Callable[[object], None]],
]:
    """构造轨迹记录器并分槽返回执行边界 hook。

    仅当 ``dump_trajectory`` 非 ``None`` 时创建 :class:`TrajectoryRecorder`
    （与旧实现一致：不落盘就不记录）。记录器 metadata 的键集合逐字保持
    ``p0``/``v0``/``ball_speed``/``is_position_mode``，避免改变 T0 逐位
    基线产物。

    职责分槽（MC-10）：

    * ``on_executed_hooks``：记录类职责，在 ``execute`` 确认完整返回后立即
      调用（执行侧停止/取消/超时判定之前）；每个真实物理步恰好一帧，停止
      步也不漏帧。
    * ``post_exec_hooks``：调用方传入的外部诊断回调，保持旧语义（仅在既非
      执行侧停止、也未命中 execute 后取消/超时的步运行）。

    Args:
        prep: 准备阶段结果（提供执行环境/初始关节角/初态/机器人事实）。
        dump_trajectory: 轨迹 npz 落盘路径；``None`` 表示不记录。
        post_exec_hooks: 调用方额外 hook，原样作为 post_exec 槽返回。

    Returns:
        ``(recorder_or_none, on_executed_hooks, post_exec_hooks)``；两个 hook
        列表分别可直接传入 ``EpisodeRunner`` 的对应参数。
    """
    recorder: Any = None
    executed_hooks: list[Callable[[object], None]] = []
    if dump_trajectory is not None:
        from src.real.rm65.trajectory_recorder import TrajectoryRecorder

        recorder = TrajectoryRecorder(
            env=prep.execution,
            init_q=prep.init_q,
            init_q_left=(
                np.asarray(INIT_Q_LEFT, dtype=np.float64)
                if prep.robot_id == "rm65" else np.zeros(0, dtype=np.float64)
            ),
            dt=prep.dt,
            metadata={
                "p0": prep.p0_real.tolist(),
                "v0": prep.v0_real.tolist(),
                "ball_speed": prep.serve_cfg.get("ball_speed"),
                "is_position_mode": prep.is_position_mode,
            },
            is_position_mode=prep.is_position_mode,
        )
        executed_hooks.append(recorder.make_hook())
    return recorder, executed_hooks, list(post_exec_hooks)
