"""runner_factory config 消费测试。

验证 build_robot_limits 从 RealRobotConfig 读取参数，
而非使用硬编码值。YAML 为唯一真相源。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ilqt.mpc_controller import MPCConfig
from src.ilqt.planning_env import PlanningEnv
from src.real.config import RealRobotConfig
from src.real.rm65.runner_factory import build_real_robot_mpc_config
from src.real.runner_factory import (
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_robot_limits,
)
from src.sim.configuration.objectives import (
    MOTION_WEIGHTS_VERSION,
    resolve_mpc_config_motion_weights,
)


def _build_env() -> PlanningEnv:
    """构建位置模式 PlanningEnv。"""
    from src.real.runner_factory import DT

    env = PlanningEnv(dt=DT)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left
    return env


class TestBuildRobotLimitsFromConfig:
    """build_robot_limits 应从 RealRobotConfig 读取限位参数。"""

    def test_custom_joint_limits_flow_through(self):
        """config 关节限位应反映到 RobotLimits（含 margin 内缩）。"""
        env = _build_env()
        cfg = RealRobotConfig()
        cfg.q_lower = np.radians([-90] * 6)
        cfg.q_upper = np.radians([90] * 6)

        rl = build_robot_limits(env, cfg)

        # q_margin_deg = [2, 1, 3, 3, 3, 3]
        # q_lower = q_min + margin, q_upper = q_max - margin
        expected_lower_deg = np.array([-88, -89, -87, -87, -87, -87])
        expected_upper_deg = np.array([88, 89, 87, 87, 87, 87])
        np.testing.assert_allclose(np.degrees(rl.q_lower), expected_lower_deg, atol=0.1)
        np.testing.assert_allclose(np.degrees(rl.q_upper), expected_upper_deg, atol=0.1)

    def test_custom_tcp_speed_flows_through(self):
        """config TCP 速度应反映到 RobotLimits。"""
        env = _build_env()
        cfg = RealRobotConfig()
        cfg.max_tcp_speed = 0.5

        rl = build_robot_limits(env, cfg)

        assert rl.max_tcp_speed == 0.5

    def test_custom_qdot_flows_through(self):
        """config 关节速度限制应反映到 RobotLimits。"""
        env = _build_env()
        cfg = RealRobotConfig()
        cfg.max_qdot = np.array([2.0] * 6)

        rl = build_robot_limits(env, cfg)

        np.testing.assert_allclose(rl.qdot_max, np.array([2.0] * 6), atol=0.01)

    def test_custom_dt_flows_through(self):
        """config dt 应反映到 RobotLimits 的 dq_max（dq_max = qdot_max * dt * fraction）。"""
        env = _build_env()
        cfg_default = RealRobotConfig()
        cfg_custom = RealRobotConfig()
        cfg_custom.dt = 0.01

        rl_default = build_robot_limits(env, cfg_default)
        rl_custom = build_robot_limits(env, cfg_custom)

        # dt 翻倍 → dq_max 翻倍
        np.testing.assert_allclose(rl_custom.dq_max, rl_default.dq_max * 2, rtol=0.01)


class TestMotionWeightsFromMpcConfig:
    """直接 MPCConfig / 旧工厂调用者共用 configuration 包的迁移入口。

    夹具数值是测试输入（dt=0.005、Q_qdot=0.001、Q_qddot=0.0005、倍率 1/2/0），
    与生产默认无关；手算 W_velocity = [20.001, 40.002, 0]。
    """

    def test_adapter_reads_direct_mpc_config_fields(self) -> None:
        """适配器从 MPCConfig 的旧平滑字段派生同一份三阶段权重。"""
        cfg = MPCConfig(
            dt=0.005,
            Q_qdot_base=0.001,
            Q_qddot_base=0.0005,
            Q_du_base=0.001,
            smooth_far={"Q_qdot_mult": 1.0, "Q_qddot_mult": 1.0, "Q_du_mult": 1.0},
            smooth_mid={"Q_qdot_mult": 2.0, "Q_qddot_mult": 2.0, "Q_du_mult": 2.0},
            smooth_near={"Q_qdot_mult": 0.0, "Q_qddot_mult": 0.0, "Q_du_mult": 0.0},
        )
        weights, report = resolve_mpc_config_motion_weights(cfg, None, dt=cfg.dt)

        assert weights.far.Q_velocity == pytest.approx(20.001)
        assert weights.mid.Q_velocity == pytest.approx(40.002)
        assert weights.near.Q_velocity == pytest.approx(0.0)
        assert weights.far.Q_control_difference == pytest.approx(0.001)
        assert weights.mid.Q_control_difference == pytest.approx(0.002)
        assert report.migration_version == MOTION_WEIGHTS_VERSION
        assert report.dt == pytest.approx(0.005)

    def test_cost_config_overrides_beat_mpc_config_bases(self) -> None:
        """cost_config 覆盖（MPCConfig 字段名）优先于 config.Q_*_base。"""
        cfg = MPCConfig(
            dt=0.005,
            Q_qdot_base=0.001,
            Q_qddot_base=0.0005,
            Q_du_base=0.001,
            smooth_far={"Q_qdot_mult": 1.0, "Q_qddot_mult": 1.0, "Q_du_mult": 1.0},
            smooth_mid={"Q_qdot_mult": 2.0, "Q_qddot_mult": 2.0, "Q_du_mult": 2.0},
            smooth_near={"Q_qdot_mult": 0.0, "Q_qddot_mult": 0.0, "Q_du_mult": 0.0},
        )
        weights, _ = resolve_mpc_config_motion_weights(
            cfg, {"Q_du_base": 0.002}, dt=cfg.dt
        )
        assert weights.far.Q_control_difference == pytest.approx(0.002)
        assert weights.mid.Q_control_difference == pytest.approx(0.004)

    def test_real_robot_mpc_config_zero_smoothness_base_stays_zero(self) -> None:
        """真机旧路径平滑基底显式置 0：迁移后权重保持 0（行为保留）。"""
        cfg = build_real_robot_mpc_config(RealRobotConfig())
        weights, _ = resolve_mpc_config_motion_weights(cfg, None, dt=cfg.dt)
        for phase in ("far", "mid", "near"):
            phase_weights = getattr(weights, phase)
            assert phase_weights.Q_velocity == 0.0
            assert phase_weights.Q_control_difference == 0.0
            assert phase_weights.Q_acceleration == 0.0
