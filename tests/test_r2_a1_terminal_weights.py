"""R2-A1：同一解析 V12 配置经 episode prepare 与 MPCConfig 直接构建的终端权重必须一致。

背景（review R2-A1）：
    同一份真实 ``ResolvedV12Config``，正常 episode 准备（
    :func:`~src.sim.episode.objective_wiring.prepare_episode_objective`）得到
    ``Q_p_base=100000 / Q_v_base=400``；而经 ``assembly._build_mpc_config``
    构造 ``MPCConfig`` 后由控制器自行 prepare 时，因子工厂优先读取
    ``cost_config.Q_p/Q_v``（V12 兼容镜像，尚未 ×2）而得到 50000/200。

修复边界：
    V12→MPCConfig 的显式转换边界（``assembly._build_mpc_config``）不得把
    已被 ``configuration.resolution._finalize`` 派生基底吸收的兼容镜像
    ``Q_p/Q_v`` 下传；否则同一解析配置在两条链路上分叉。

本文件覆盖：
    * 两台机器人（RM65 / R1D）× 两种控制模式（torque / position）：
      episode prepare 与 assembly→factory 的 Q_p_base/Q_v_base 一致；
    * 相同 context 下 TerminalHitTerm 有效终端权重矩阵一致；
    * R1D 原生 stage3（task.cost_config 透传，不经 assembly）仍为 50000/200。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.ilqt.mpc_controller import MPCConfig
from src.ilqt.objectives import PlanningObjective
from src.ilqt.objectives.factory import (
    DefaultObjectiveFactory,
    build_objective,
    objective_settings_from_config,
)
from src.ilqt.objectives.types import (
    F64,
    ObjectiveBuildContext,
    ObjectiveSpec,
)
from src.sim.episode.assembly import _build_mpc_config
from src.sim.episode.objective_wiring import prepare_episode_objective
from src.sim.episode.preparation import _build_tube_config
from src.sim.v12_config import resolve_v12_config

ROOT = Path(__file__).resolve().parents[1]

#: V12 每种机器人主动关节数（RM65 6 / R1D 7）；仅用于 prepare 的关节名维度。
_JOINT_NAMES: dict[str, tuple[str, ...]] = {
    "rm65": ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
    "unitree_r1d": (
        "right_joint1",
        "right_joint2",
        "right_joint3",
        "right_joint4",
        "right_joint5",
        "right_joint6",
        "right_joint7",
    ),
}

#: 两种控制模式（V12 解析层的 actuator_mode）。
_MODES: tuple[str, ...] = ("torque", "position")

#: 真实 R1D 原生 stage3 task YAML（task.cost_config 透传路径）。
_R1D_STAGE3: dict[str, tuple[Path, Path]] = {
    "right": (
        ROOT / "configs" / "robots" / "r1d_right.yaml",
        ROOT / "configs" / "r1d_sim_right.yaml",
    ),
    "left": (
        ROOT / "configs" / "robots" / "r1d_left.yaml",
        ROOT / "configs" / "r1d_sim_left.yaml",
    ),
}

#: 期望的 V12 派生终端基底（default.yaml cost Q_p=50000/Q_v=200，resolution ×2）。
_V12_Q_P_BASE = np.array([100000.0, 100000.0, 100000.0])
_V12_Q_V_BASE = np.array([400.0, 400.0, 400.0])

_NQ = 6
_NX = 12
_NU = 6
_DT = 0.005


# ---------------------------------------------------------------------------
# 解析与两条链路
# ---------------------------------------------------------------------------
def _resolve(robot: str, mode: str) -> Any:
    """按机器人与控制模式解析真实 V12 配置（与生产 CLI 同入口）。"""
    position = mode == "position"
    if robot == "rm65":
        overrides: dict[str, Any] = {
            "serve_box": True,
            "ball_speed": 7.0,
            "seed": 42,
            "no_plot": True,
        }
        explicit = ["--serve-box", "--ball-speed", "--seed", "--no-plot"]
    else:
        overrides = {
            "robot_config": str(ROOT / "configs" / "robots" / "r1d_right.yaml"),
            "seed": 42,
            "no_plot": True,
        }
        explicit = ["--robot-config", "--seed", "--no-plot"]
    if position:
        overrides["position_mode"] = True
        explicit.append("--position-mode")
    resolved = resolve_v12_config(argparse.Namespace(**overrides), frozenset(explicit))
    assert resolved.robot_id == robot
    assert str(resolved.actuator_mode) == mode
    return resolved


def _episode_settings(resolved: Any) -> dict[str, object]:
    """走正常 episode 准备链路（与 preparation.py 的调用同参）。"""
    tube_cfg = _build_tube_config(dict(resolved.cost_config))
    _, inputs = prepare_episode_objective(
        config=resolved,
        mpc_config=dict(resolved.mpc_config),
        cost_config=dict(resolved.cost_config),
        tube_config=tube_cfg,
        dt=float(resolved.dt),
        joint_names=_JOINT_NAMES[str(resolved.robot_id)],
        actuator_mode=str(resolved.actuator_mode),
    )
    return dict(inputs.settings)


def _controller_style_settings(resolved: Any) -> tuple[MPCConfig, dict[str, object]]:
    """走 assembly→MPCConfig→控制器自行 prepare 链路（MPCController.__init__ 同参）。"""
    tube_cfg = _build_tube_config(dict(resolved.cost_config))
    mpc_config = _build_mpc_config(
        resolved,
        near_threshold=50,
        shoulder_pos=np.zeros(3, dtype=np.float64),
        workspace_center=None,
        workspace_radius=float(resolved.workspace_radius),
        tube_cfg=tube_cfg,
        async_mode=False,
        joint_names=_JOINT_NAMES[str(resolved.robot_id)],
    )
    settings = objective_settings_from_config(
        mpc_config, tube_config=mpc_config.tube_cfg
    )
    return mpc_config, dict(settings)


# ---------------------------------------------------------------------------
# 测试内最小规划环境/上下文（只验证终端权重，不触真实 MuJoCo 环境）
# ---------------------------------------------------------------------------
class _EnvStub:
    """最小规划环境桩：工厂构建期读取 FK 末端位置。"""

    NQ = _NQ
    NX = _NX
    NU = _NU

    def __init__(self, *, ee_pos: tuple[float, float, float]) -> None:
        self._ee_pos = np.asarray(ee_pos, dtype=np.float64)
        self._arm_state = np.zeros(_NX, dtype=np.float64)

    @property
    def dt(self) -> float:
        return _DT

    def get_arm_state(self) -> F64:
        return self._arm_state.copy()

    def set_arm_state(self, x: np.ndarray) -> None:
        self._arm_state = np.array(x, dtype=np.float64, copy=True)

    def update_kinematics(self) -> None:
        """桩无需真实运动学刷新。"""

    def get_ee_pos(self) -> F64:
        return self._ee_pos + self._arm_state[:3].copy()

    def get_ee_vel(self) -> F64:
        return np.zeros(3, dtype=np.float64)

    def get_ee_jacp(self) -> F64:
        return np.zeros((3, _NQ), dtype=np.float64)

    def get_ee_jacr(self) -> F64:
        return np.zeros((3, _NQ), dtype=np.float64)

    def get_ee_normal(self) -> F64:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _make_context(*, actuator_mode: str) -> ObjectiveBuildContext:
    """构造远段调度上下文（FK 末端远离 p_schedule → 取 far 缩放）。"""
    return ObjectiveBuildContext(
        request_step=4,
        dt=_DT,
        horizon=6,
        horizon_full=10,
        nq=_NQ,
        nx=_NX,
        nu=_NU,
        joint_names=_JOINT_NAMES["rm65"],
        actuator_mode=actuator_mode,
        k_hit=5,
        x_current=np.zeros(_NX, dtype=np.float64),
        p_hit=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        v_hit=np.array([-1.8, 0.0, 0.0], dtype=np.float64),
        n_des=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        p_schedule=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        tube=None,
        ablation_mode="none",
        limits={},
    )


def _build_far_objective(
    settings: dict[str, object], *, actuator_mode: str
) -> PlanningObjective:
    """用给定 settings 构建远段目标实例（FK 末端 (20,0,0) → far 缩放 5.0/3.0）。

    ``inputs.settings`` 里含 prepare 注入的保留键（``robot``/``input_bindings``），
    再次喂给 ``prepare`` 前必须剔除（保留键只能由工厂注入）。
    """
    clean = {
        key: value
        for key, value in settings.items()
        if key not in ("robot", "input_bindings")
    }
    factory = DefaultObjectiveFactory()
    inputs = factory.prepare(
        ObjectiveSpec(id="tennis_hit", params={}),
        dt=_DT,
        joint_names=_JOINT_NAMES["rm65"],
        actuator_mode=actuator_mode,
        settings=clean,
        base_dir=Path("."),
    )
    return build_objective(
        inputs,
        _make_context(actuator_mode=actuator_mode),
        _EnvStub(ee_pos=(20.0, 0.0, 0.0)),
    )


def _terminal_weights(objective: PlanningObjective) -> tuple[np.ndarray, np.ndarray]:
    """读取终端击打项的有效权重矩阵（Q_p、Q_v）。"""
    q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
    q_v = np.asarray(objective.local_cost.Q_v)  # type: ignore[attr-defined]
    return q_p, q_v


# ---------------------------------------------------------------------------
# A. 两条链路有效终端基底一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("robot", ["rm65", "unitree_r1d"])
@pytest.mark.parametrize("mode", _MODES)
def test_r2_a1_episode_and_controller_terminal_base_agree(robot: str, mode: str) -> None:
    """同一解析配置：episode prepare 与 assembly→factory 的 Q_p_base/Q_v_base 一致。"""
    resolved = _resolve(robot, mode)

    episode = _episode_settings(resolved)
    mpc_config, controller = _controller_style_settings(resolved)

    # 1) episode 链路保持 V12 派生基底（Q_p=50000×2 / Q_v=200×2）。
    assert np.allclose(np.asarray(episode["Q_p_base"], dtype=np.float64), _V12_Q_P_BASE)
    assert np.allclose(np.asarray(episode["Q_v_base"], dtype=np.float64), _V12_Q_V_BASE)
    # 2) assembly→控制器自行 prepare 链路不得回落到未 ×2 的兼容镜像。
    assert np.allclose(
        np.asarray(controller["Q_p_base"], dtype=np.float64), _V12_Q_P_BASE
    )
    assert np.allclose(
        np.asarray(controller["Q_v_base"], dtype=np.float64), _V12_Q_V_BASE
    )
    # 3) 两条链路逐位一致（同一解析配置的期望语义）。
    assert np.array_equal(
        np.asarray(controller["Q_p_base"], dtype=np.float64),
        np.asarray(episode["Q_p_base"], dtype=np.float64),
    )
    assert np.array_equal(
        np.asarray(controller["Q_v_base"], dtype=np.float64),
        np.asarray(episode["Q_v_base"], dtype=np.float64),
    )
    # 4) 转换边界的来源约束：已被派生基底吸收的兼容镜像不得下传。
    forwarded = dict(mpc_config.cost_config or {})
    assert "Q_p" not in forwarded
    assert "Q_v" not in forwarded
    # 其余工厂可消费键（R / tube / 运动权重快照）保持不变。
    assert "R" in forwarded
    assert "tube" in forwarded


# ---------------------------------------------------------------------------
# B. 同一 context 下 TerminalHitTerm 有效终端权重一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("robot", ["rm65", "unitree_r1d"])
@pytest.mark.parametrize("mode", _MODES)
def test_r2_a1_terminal_hit_weights_agree(robot: str, mode: str) -> None:
    """episode 与控制器两条链路构建的终端权重矩阵逐位一致（far 调度）。"""
    resolved = _resolve(robot, mode)
    episode_settings = _episode_settings(resolved)
    _, controller_settings = _controller_style_settings(resolved)

    episode_qp, episode_qv = _terminal_weights(
        _build_far_objective(episode_settings, actuator_mode=mode)
    )
    controller_qp, controller_qv = _terminal_weights(
        _build_far_objective(controller_settings, actuator_mode=mode)
    )

    # 远段缩放：Q_p_scale_far=5.0、Q_v_scale_far=3.0（与 terminal_schedule 一致）。
    expected_qp = 5.0 * np.diag(_V12_Q_P_BASE)
    expected_qv = 3.0 * np.diag(_V12_Q_V_BASE)
    assert np.allclose(episode_qp, expected_qp, rtol=0.0, atol=0.0)
    assert np.allclose(episode_qv, expected_qv, rtol=0.0, atol=0.0)
    # 同一 context 下两条链路有效终端权重必须一致（R2-A1 验收判据）。
    assert np.array_equal(controller_qp, episode_qp)
    assert np.array_equal(controller_qv, episode_qv)


# ---------------------------------------------------------------------------
# C. 原生 stage3 覆盖不得回归：task.cost_config Q_p=50000/Q_v=200 仍生效
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["right", "left"])
def test_r1d_stage3_task_cost_config_override_kept(side: str) -> None:
    """R1D 原生 stage3：task.cost_config 经 r1d builder 后仍为 50000/200。"""
    from src.robot.robot_profile import load_robot_profile
    from src.sim.r1d_runner import _build_mpc_config as _build_r1d_mpc_config
    from src.sim.sim_config import load_sim_task_config

    profile_path, task_path = _R1D_STAGE3[side]
    task = load_sim_task_config(task_path, load_robot_profile(profile_path))
    dt = float(task.mpc_config.get("dt", _DT))
    mpc_config, _ = _build_r1d_mpc_config(task, dt)

    # 原生路径仍把 task.cost_config 原样透传给控制器自行 prepare。
    assert dict(mpc_config.cost_config or {})["Q_p"] == pytest.approx(50000.0)
    assert dict(mpc_config.cost_config or {})["Q_v"] == pytest.approx(200.0)

    settings = objective_settings_from_config(
        mpc_config, tube_config=mpc_config.tube_cfg
    )
    assert np.allclose(
        np.asarray(settings["Q_p_base"], dtype=np.float64), 50000.0
    )
    assert np.allclose(
        np.asarray(settings["Q_v_base"], dtype=np.float64), 200.0
    )

    # 远段有效终端权重 = far 缩放 × task 覆盖值（不得回落到 V12 的 100000/400）。
    q_p, q_v = _terminal_weights(
        _build_far_objective(dict(settings), actuator_mode="torque")
    )
    assert np.allclose(q_p, 5.0 * 50000.0 * np.eye(3), rtol=0.0, atol=0.0)
    assert np.allclose(q_v, 3.0 * 200.0 * np.eye(3), rtol=0.0, atol=0.0)
