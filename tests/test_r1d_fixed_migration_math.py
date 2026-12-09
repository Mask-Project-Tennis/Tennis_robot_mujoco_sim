"""S3/A3：阶段 3 右固定案例迁入 V12 的独立数学 oracle（不复制旧工厂）。

本文件只验证“旧配方 → V12 原生表达”的有效数学对应，期望值全部由测试内
手写公式/常量给出，不调用生产迁移函数生成期望值：

- 旧运动平滑配方（Q_qdot=0.001、Q_qddot=0.0005、Q_du=0.001 与三阶段
  倍率 far/mid/near）代入 ``Q_velocity = Q_qdot*m_dot + Q_qddot*m_ddot/dt²``
  与 ``Q_control_difference = Q_du*m_du`` 的完整浮点值；
- 旧直接终端系数 50000/200 与 V12 ``_finalize`` ×2 语义：直接照抄会翻倍；
- 旧 R=1e-4、use_r_decay=false 与 V12 默认（use_r_decay=true、不同平滑
  权重、100000/400 基底）不同；
- 终端阶段矩阵 = 手写基底 × 手写阶段倍率（far 250000/600、near
  400000/24000）。

真实 MuJoCo 物理/几何对应在 ``tests/test_r1d_v12_scene.py`` 与
``tests/test_v12_config.py`` 中验证；本文件不重复环境装配。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.sim.configuration.objectives import select_motion_phase
from src.sim.episode.objective_wiring import prepare_episode_objective
from src.sim.episode.preparation import _build_tube_config
from src.sim.v12_config import ResolvedV12Config, resolve_v12_config

ROOT = Path(__file__).resolve().parents[1]
ROBOTS_DIR = ROOT / "configs" / "robots"
_R1D_RIGHT_PROFILE = ROBOTS_DIR / "r1d_right.yaml"
_R1D_OLD_RUNTIME = ROBOTS_DIR / "r1d_sim_runtime_right.yaml"
_R1D_FIXED_RECIPE = ROOT / "configs" / "r1d_v12_fixed_right.yaml"

_FIXED_EXPLICIT = frozenset(
    {"--robot-config", "--runtime-config", "--task-config"}
)
_R1D_JOINT_NAMES = (
    "right_joint1",
    "right_joint2",
    "right_joint3",
    "right_joint4",
    "right_joint5",
    "right_joint6",
    "right_joint7",
)

#: 旧 STAGE3 右固定案例的运动平滑原值（固定基点 configs/r1d_sim_right.yaml
#: 与 MPCConfig 缺省；全精度期望由下方手写公式现场计算）。
_OLD_DT = 0.005
_OLD_Q_QDOT = 0.001
_OLD_Q_QDDOT = 0.0005
_OLD_Q_DU = 0.001
_OLD_SMOOTH_MULTIPLIERS: dict[str, tuple[float, float, float]] = {
    # (Q_qdot 阶段倍率, Q_qddot 阶段倍率, Q_du 阶段倍率)
    "far": (0.01, 0.01, 0.1),
    "mid": (0.1, 0.1, 0.2),
    "near": (1.0, 1.0, 0.5),
}

#: 旧有效终端基底（旧 builder 直接作为 cost_config.Q_p/Q_v 传入）。
_OLD_Q_P_BASE = 50000.0
_OLD_Q_V_BASE = 200.0


def _resolve_fixed() -> ResolvedV12Config:
    """按固定案例真实来源解析原生配方（显式旧 runtime + 原生任务文件）。"""
    return resolve_v12_config(
        argparse.Namespace(
            robot_config=_R1D_RIGHT_PROFILE,
            runtime_config=_R1D_OLD_RUNTIME,
            task_config=_R1D_FIXED_RECIPE,
        ),
        _FIXED_EXPLICIT,
    )


def _effective_settings(resolved: ResolvedV12Config) -> dict[str, Any]:
    """走正常 episode 目标准备链路得到有效 objective settings。"""
    tube = _build_tube_config(dict(resolved.cost_config))
    _, inputs = prepare_episode_objective(
        config=resolved,
        mpc_config=dict(resolved.mpc_config),
        cost_config=dict(resolved.cost_config),
        tube_config=tube,
        dt=float(resolved.dt),
        joint_names=_R1D_JOINT_NAMES,
        actuator_mode=str(resolved.actuator_mode),
    )
    return dict(inputs.settings)


def _hand_motion_weights() -> dict[str, dict[str, float]]:
    """由手写旧配方常量按迁移公式现场计算三阶段运动权重。"""
    expected: dict[str, dict[str, float]] = {}
    for stage, (m_dot, m_ddot, m_du) in _OLD_SMOOTH_MULTIPLIERS.items():
        expected[stage] = {
            "Q_velocity": _OLD_Q_QDOT * m_dot
            + _OLD_Q_QDDOT * m_ddot / (_OLD_DT**2),
            "Q_control_difference": _OLD_Q_DU * m_du,
            "Q_acceleration": 0.0,
        }
    return expected


def test_fixed_recipe_motion_weights_match_hand_formula() -> None:
    """新配方的三阶段×三运动权重逐位等于手写旧配方公式值。"""
    settings = _effective_settings(_resolve_fixed())
    expected = _hand_motion_weights()
    phases = dict(settings["phases"])
    assert set(phases) == {"far", "mid", "near"}
    for stage, weights in expected.items():
        assert phases[stage] == weights
    # 固定案例关键全精度值（手写公式即得，不来自生产迁移函数）。
    assert expected["far"]["Q_velocity"] == 0.20001000000000002
    assert expected["mid"]["Q_velocity"] == 2.0001
    assert expected["near"]["Q_velocity"] == 20.001
    assert expected["far"]["Q_control_difference"] == 0.0001
    assert expected["mid"]["Q_control_difference"] == 0.0002
    assert expected["near"]["Q_control_difference"] == 0.0005
    # 阶段边界与旧配方一致：k_hit>50 far、>20 mid、否则 near。
    assert select_motion_phase(51) == "far"
    assert select_motion_phase(50) == "mid"
    assert select_motion_phase(21) == "mid"
    assert select_motion_phase(20) == "near"


def test_fixed_recipe_terminal_weights_hand_oracle() -> None:
    """terminal Q_p/Q_v 基底与阶段矩阵等于手写常量（far/near 独立核对）。"""
    settings = _effective_settings(_resolve_fixed())
    q_p_base = np.asarray(settings["Q_p_base"], dtype=np.float64)
    q_v_base = np.asarray(settings["Q_v_base"], dtype=np.float64)
    np.testing.assert_array_equal(q_p_base, np.full(3, _OLD_Q_P_BASE))
    np.testing.assert_array_equal(q_v_base, np.full(3, _OLD_Q_V_BASE))
    schedule = dict(settings["terminal_schedule"])
    assert schedule["Q_p_scale_far"] == 5.0
    assert schedule["Q_v_scale_far"] == 3.0
    assert schedule["Q_p_scale_near"] == 8.0
    assert schedule["Q_v_scale_near"] == 120.0
    # 真实阶段矩阵 = 手写基底 × 手写倍率（far 250000/600、near 400000/24000）。
    far_q_p = np.eye(3) * (_OLD_Q_P_BASE * 5.0)
    far_q_v = np.eye(3) * (_OLD_Q_V_BASE * 3.0)
    near_q_p = np.eye(3) * (_OLD_Q_P_BASE * 8.0)
    near_q_v = np.eye(3) * (_OLD_Q_V_BASE * 120.0)
    np.testing.assert_array_equal(far_q_p, np.eye(3) * 250000.0)
    np.testing.assert_array_equal(far_q_v, np.eye(3) * 600.0)
    np.testing.assert_array_equal(near_q_p, np.eye(3) * 400000.0)
    np.testing.assert_array_equal(near_q_v, np.eye(3) * 24000.0)
    # 与有效配置推导值一致（基底 × 调度倍率，不含旧 builder 特例）。
    np.testing.assert_array_equal(
        np.eye(3) * (q_p_base[0] * schedule["Q_p_scale_far"]), far_q_p
    )
    np.testing.assert_array_equal(
        np.eye(3) * (q_v_base[0] * schedule["Q_v_scale_far"]), far_q_v
    )
    np.testing.assert_array_equal(
        np.eye(3) * (q_p_base[0] * schedule["Q_p_scale_near"]), near_q_p
    )
    np.testing.assert_array_equal(
        np.eye(3) * (q_v_base[0] * schedule["Q_v_scale_near"]), near_q_v
    )


def test_default_v12_mapping_differs_from_old_recipe() -> None:
    """默认 V12 的 R 衰减/平滑权重/终端基底与旧固定配方不同（负向对照）。"""
    fixed = _resolve_fixed()
    fixed_settings = _effective_settings(fixed)
    default = resolve_v12_config(
        argparse.Namespace(robot_config=_R1D_RIGHT_PROFILE),
        frozenset({"--robot-config"}),
    )
    default_settings = _effective_settings(default)
    # R：旧固定配方 1e-4 且不衰减；V12 默认 use_r_decay=true。
    assert fixed_settings["R"] == pytest.approx(1.0e-4)
    assert fixed_settings["r_decay"]["use_r_decay"] is False
    assert default_settings["r_decay"]["use_r_decay"] is True
    # 运动平滑：默认权重与旧配方逐阶段不同（far 20.001 vs 0.20001）。
    default_phases = dict(default_settings["phases"])
    fixed_phases = dict(fixed_settings["phases"])
    assert default_phases["far"]["Q_velocity"] == 20.001
    assert fixed_phases["far"]["Q_velocity"] == 0.20001000000000002
    assert default_phases["near"]["Q_velocity"] == 0.0
    assert fixed_phases["near"]["Q_velocity"] == 20.001
    # 终端基底：默认 100000/400，旧有效 50000/200。
    np.testing.assert_array_equal(
        np.asarray(default_settings["Q_p_base"]), np.full(3, 100000.0)
    )
    np.testing.assert_array_equal(
        np.asarray(default_settings["Q_v_base"]), np.full(3, 400.0)
    )
    np.testing.assert_array_equal(
        np.asarray(fixed_settings["Q_p_base"]), np.full(3, 50000.0)
    )
    np.testing.assert_array_equal(
        np.asarray(fixed_settings["Q_v_base"]), np.full(3, 200.0)
    )


def test_old_direct_coefficients_passthrough_would_double() -> None:
    """把旧直接系数 50000/200 填进原生 cost.Q_p/Q_v 会翻倍成 100000/400。"""
    naive = resolve_v12_config(
        argparse.Namespace(
            robot_config=_R1D_RIGHT_PROFILE,
            task_overrides={
                "cost.Q_p": [_OLD_Q_P_BASE] * 3,
                "cost.Q_v": [_OLD_Q_V_BASE] * 3,
            },
        ),
        frozenset({"--robot-config"}),
    )
    naive_settings = _effective_settings(naive)
    np.testing.assert_array_equal(
        np.asarray(naive_settings["Q_p_base"]),
        np.full(3, _OLD_Q_P_BASE * 2.0),
    )
    np.testing.assert_array_equal(
        np.asarray(naive_settings["Q_v_base"]),
        np.full(3, _OLD_Q_V_BASE * 2.0),
    )
    np.testing.assert_array_equal(
        np.asarray(naive_settings["Q_p_base"]), np.full(3, 100000.0)
    )
    np.testing.assert_array_equal(
        np.asarray(naive_settings["Q_v_base"]), np.full(3, 400.0)
    )
    # 新原生配方（半值）才是旧有效 50000/200。
    fixed_settings = _effective_settings(_resolve_fixed())
    np.testing.assert_array_equal(
        np.asarray(fixed_settings["Q_p_base"]), np.full(3, 50000.0)
    )
    np.testing.assert_array_equal(
        np.asarray(fixed_settings["Q_v_base"]), np.full(3, 200.0)
    )
