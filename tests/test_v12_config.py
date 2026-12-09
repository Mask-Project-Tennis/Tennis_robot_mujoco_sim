"""R1D-V12 parity T3：V12 唯一任务配置解析层测试。

测试对象：`src/sim/v12_config.py` 的 `resolve_v12_config`。
设计目标（与 T3 brief 对齐）：

1. RM65 旧路径数值快照必须与 T0 冻结基线逐字段一致（default→v5→mpc 合并
   + 显式 CLI/服务箱自动值 + `src/robot/constants.py` 仓库常量）。
2. 显式 CLI 覆盖不得被服务箱自动值吞掉。
3. R1D 只经显式注册表解析 runtime/task/racket 路径，不按文件名猜左右侧。
4. 未知 robot、错配 runtime、非法任务覆盖、6/7 维向量冲突必须在运行前失败。
5. 两种机器人依次解析互不污染，返回的字典/数组为独立深拷贝。

测试全部纯 Python（不加载 MuJoCo），使用 `argparse.Namespace` 局部字段 +
resolver 内建缺省，避免复制整份 parser。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.ilqt.tube_types import TubeConfig
from src.sim.artifacts.config_codec import config_from_dict, config_to_dict
from src.sim.configuration.objectives import (
    MOTION_WEIGHTS_VERSION,
    MotionWeights,
    PhaseMotionWeights,
    resolve_motion_weights,
)
from src.sim.episode.assembly import _build_mpc_config
from src.sim.v12_config import (
    R1D_V12_REGISTRY,
    R1DConfigRegistry,
    ResolvedV12Config,
    normalize_explicit_options,
    resolve_v12_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOTS_DIR = REPO_ROOT / "configs" / "robots"


def _args(**overrides: object) -> argparse.Namespace:
    """构造只含所需字段的局部 argparse.Namespace（其余走 resolver 缺省）。"""
    return argparse.Namespace(**overrides)


# ---------------------------------------------------------------------------
# RM65 基线快照
# ---------------------------------------------------------------------------


def _resolve_rm65_snapshot() -> ResolvedV12Config:
    """解析 T0 基线命令对应的配置（serve-box / 7 m/s / seed 42 / torque）。"""
    return resolve_v12_config(
        _args(serve_box=True, ball_speed=7.0, seed=42, no_plot=True),
        frozenset({"--serve-box", "--ball-speed", "--seed", "--no-plot"}),
    )


def test_rm65_serve_box_snapshot_matches_t0() -> None:
    """RM65 serve-box 7 m/s 快照与 T0 冻结基线一致。"""
    r = _resolve_rm65_snapshot()
    assert r.robot_id == "rm65"
    assert r.task_mode == "legacy_cli"
    assert r.robot_profile_path is None
    assert r.runtime_path is None
    assert r.task_path is None
    assert r.racket_path is None

    assert r.dt == pytest.approx(0.005)
    assert r.seed == 42
    assert r.actuator_mode == "torque"
    assert r.feedforward is None
    assert r.kp is None and r.kd is None
    assert r.ablation_mode == "full"
    assert r.solver_backend == "auto"

    m = r.mpc_config
    assert m["total_horizon"] == 250
    assert m["fixed_horizon"] == 120
    assert m["replan_interval"] == 20
    assert m["max_iter_per_plan"] == 10
    assert m["first_plan_iters"] == 30
    assert m["near_plan_iters"] == 5
    assert m["near_threshold"] is None  # 运行时由 k_hit 推导
    assert m["Q_p_scale_far"] == pytest.approx(5.0)
    assert m["Q_v_scale_far"] == pytest.approx(3.0)
    assert m["Q_p_scale_near"] == pytest.approx(8.0)
    assert m["Q_v_scale_near"] == pytest.approx(120.0)
    assert m["normal_weight"] == pytest.approx(5.0e5)
    assert m["racket_speed"] == pytest.approx(1.8)
    assert m["target_speed"] == pytest.approx(1.8)
    assert m["follow_through_length"] == pytest.approx(0.0)
    assert m["follow_through_steps"] == 60
    assert m["follow_through_v_terminal"] == pytest.approx(0.3)
    assert m["use_r_decay"] is True
    assert m["r_decay_ratio"] == pytest.approx(0.40)
    assert m["far_threshold"] == 50
    assert m["follow_kp"] == pytest.approx(200.0)
    assert m["follow_kd"] == pytest.approx(20.0)
    assert m["hit_lock_threshold"] == 60
    assert m["hard_margin_deg"] == pytest.approx(2.0)
    assert m["warn_margin_deg"] == pytest.approx(5.0)
    assert m["j1_warn_margin_deg"] == pytest.approx(8.0)
    assert m["refiner_window_half"] == 15
    assert m["fix_joint5_angle"] is None

    assert list(r.cost_config["Q_p"]) == [50000.0, 50000.0, 50000.0]
    assert list(r.cost_config["Q_v"]) == [200.0, 200.0, 200.0]
    assert list(m["Q_p_base"]) == [100000.0, 100000.0, 100000.0]
    assert list(m["Q_v_base"]) == [400.0, 400.0, 400.0]
    assert r.cost_config["R"] == pytest.approx(1e-4)
    assert r.cost_config["Q_qdot"] == pytest.approx(0.001)
    assert r.cost_config["Q_qddot"] == pytest.approx(0.0005)
    assert r.cost_config["Q_du"] == pytest.approx(0.001)

    tube = r.cost_config["tube"]
    assert tube["window_half_ms"] == pytest.approx(50.0)
    assert tube["Q_p_tube"] == pytest.approx(500.0)
    assert tube["Q_v_tube"] == pytest.approx(0.0)
    assert tube["Q_n_tube"] == pytest.approx(0.0)
    assert tube["tube_cost_ratio"] == pytest.approx(1.0)
    assert tube["softmin_beta"] == pytest.approx(5.0)
    assert tube["corridor_radius"] == pytest.approx(0.12)
    assert tube["use_softmin_terminal"] is True

    assert r.cost_config["stage_weights"]["far"] == {
        "Q_qdot_mult": 1.0,
        "Q_qddot_mult": 1.0,
        "Q_du_mult": 1.0,
    }
    assert r.cost_config["stage_weights"]["mid"] == {
        "Q_qdot_mult": 2.0,
        "Q_qddot_mult": 2.0,
        "Q_du_mult": 2.0,
    }
    assert r.cost_config["stage_weights"]["near"] == {
        "Q_qdot_mult": 0.0,
        "Q_qddot_mult": 0.0,
        "Q_du_mult": 0.0,
    }

    assert np.allclose(r.target_center, [-0.82765693, -0.47411682, 0.86947444])
    assert r.target_offset == pytest.approx(0.10)
    assert r.workspace_radius == pytest.approx(0.90)
    assert np.allclose(r.scene_config["shoulder_pos"], [-0.1, -0.22693, 1.302645])
    assert r.scene_config["use_bounce"] is True
    assert r.scene_config["bounce_restitution"] == pytest.approx(0.75)
    assert np.allclose(r.scene_config["ball_gravity"], [0.0, 0.0, -9.81])
    assert r.scene_config["ball_radius"] == pytest.approx(0.033)
    assert r.scene_config["ball_mass"] == pytest.approx(0.058)

    assert r.serve_config["mode"] == "serve_box"
    assert r.serve_config["ball_speed"] == pytest.approx(7.0)
    assert tuple(r.serve_config["serve_box_center"]) == (0.0, -8.0, 1.2)
    assert tuple(r.serve_config["serve_box_halfsize"]) == (4.0, 0.1, 0.15)
    assert r.serve_config["speed_range"] == (8.0, 18.0)

    assert np.allclose(r.hitting_config["hit_direction"], [0.0, -1.0, 0.3])
    assert r.hitting_config["racket_speed"] == pytest.approx(1.8)

    assert r.output_dir == (REPO_ROOT / "results").resolve()
    assert r.viewer is False
    assert r.no_plot is True


def test_rm65_snapshot_sources() -> None:
    """来源表记录文件/常量/自动值/CLI 的可追溯标签。"""
    r = _resolve_rm65_snapshot()
    s = r.sources
    assert s["dt"] == "default.yaml"
    assert s["cost.Q_p"] == "v5_active_hit.yaml"
    assert s["hitting.racket_speed"] == "v5_active_hit.yaml"
    assert s["mpc.total_horizon"] == "serve_box_auto"
    assert s["mpc.fixed_horizon"] == "serve_box_auto"
    assert s["mpc.first_plan_iters"] == "serve_box_auto"
    assert s["mpc.Q_p_base"] == "v5_active_hit.yaml"
    assert s["target.center"] == "V12 字面量"
    assert s["target.shoulder_pos"] == "src/robot/constants.py"
    assert s["serve.mode"] == "cli:--serve-box"
    assert s["serve.ball_speed"] == "cli:--ball-speed"
    assert s["seed"] == "cli:--seed"
    assert s["mpc.near_threshold"] == "deferred(k_hit)"


def test_serve_box_auto_does_not_swallow_explicit_cli() -> None:
    """显式 CLI 覆盖不得被 serve-box 自动参数吞掉。"""
    r = resolve_v12_config(
        _args(
            serve_box=True,
            horizon=90,
            iter=7,
            replan_interval=11,
            near_iters=3,
            first_plan_iters=5,
        ),
        frozenset(
            {
                "--serve-box",
                "--horizon",
                "--iter",
                "--replan-interval",
                "--near-iters",
                "--first-plan-iters",
            }
        ),
    )
    m = r.mpc_config
    assert m["fixed_horizon"] == 90
    assert m["max_iter_per_plan"] == 7
    assert m["replan_interval"] == 11
    assert m["near_plan_iters"] == 3
    assert m["first_plan_iters"] == 5
    assert m["total_horizon"] == 250
    assert r.sources["mpc.fixed_horizon"] == "cli:--horizon"
    assert r.sources["mpc.max_iter_per_plan"] == "cli:--iter"


def test_target_box_mode_defaults() -> None:
    """非 serve-box 模式沿用 V12 字面量默认时间参数。"""
    r = resolve_v12_config(_args(), frozenset())
    m = r.mpc_config
    assert m["total_horizon"] == 200
    assert m["fixed_horizon"] == 40
    assert m["replan_interval"] == 30
    assert m["max_iter_per_plan"] == 5
    assert m["first_plan_iters"] == 15
    assert m["near_plan_iters"] == 20
    assert r.serve_config["mode"] == "target_box"
    assert r.serve_config["ball_start_y_range"] == (-5.5, -4.5)
    assert r.serve_config["ball_start_z_range"] == (1.4, 1.8)
    assert r.serve_config["ball_direction"] == "y"
    assert r.serve_config["hit_time_uniform"] == (0.3, 0.4)


# ---------------------------------------------------------------------------
# 执行器 / 观测 / 消融 / 扰动
# ---------------------------------------------------------------------------


def test_position_mode_rm65_uses_config_gains_and_disables_r_decay() -> None:
    r = resolve_v12_config(
        _args(position_mode=True),
        frozenset({"--position-mode"}),
    )
    assert r.actuator_mode == "position"
    assert r.feedforward is True
    assert np.allclose(r.kp, [25.0] * 6)
    assert np.allclose(r.kd, [2.0] * 6)
    assert r.mpc_config["use_r_decay"] is False
    assert r.sources["mpc.use_r_decay"] == "position_mode_rule"


def test_position_mode_no_feedforward_and_gain_broadcast() -> None:
    r = resolve_v12_config(
        _args(position_mode=True, no_feedforward=True, kp=[3.5], kd=[0.5]),
        frozenset({"--position-mode", "--no-feedforward", "--kp", "--kd"}),
    )
    assert r.feedforward is False
    assert np.allclose(r.kp, [3.5] * 6)
    assert np.allclose(r.kd, [0.5] * 6)
    assert r.sources["kp"] == "cli:--kp"


def test_ablation_and_observation_passthrough() -> None:
    r = resolve_v12_config(
        _args(
            no_tube=True,
            obs_noise_pos=0.01,
            obs_noise_vel=0.1,
            obs_use_kf=True,
        ),
        frozenset({"--no-tube", "--obs-noise-pos", "--obs-noise-vel", "--obs-use-kf"}),
    )
    assert r.ablation_mode == "softmin_only"
    assert r.cost_config["tube"]["use_softmin_terminal"] is True
    p = r.perception_config
    assert p["obs_freq_effective"] == pytest.approx(200.0)
    assert p["obs_use_kf"] is True
    assert p["use_kf"] is True
    assert p["noise_enabled"] is True

    r2 = resolve_v12_config(
        _args(no_tube=True, no_softmin=True),
        frozenset({"--no-tube", "--no-softmin"}),
    )
    assert r2.ablation_mode == "none"
    assert r2.cost_config["tube"]["use_softmin_terminal"] is False


def test_perturbation_passthrough() -> None:
    r = resolve_v12_config(
        _args(time_perturb_ms=10.0, space_perturb_m=0.02, perturb_alpha_min=0.5),
        frozenset({"--time-perturb-ms", "--space-perturb-m", "--perturb-alpha-min"}),
    )
    m = r.mpc_config
    assert m["time_perturb_s"] == pytest.approx(0.01)
    assert m["space_perturb_m"] == pytest.approx(0.02)
    assert m["perturb_alpha_min"] == pytest.approx(0.5)
    assert m["spatial_perturb_target"] == "hitpoint"


def test_follow_through_disable_zeroes_all_fields() -> None:
    r = resolve_v12_config(
        _args(no_follow_through=True),
        frozenset({"--no-follow-through"}),
    )
    m = r.mpc_config
    assert m["follow_through_length"] == 0.0
    assert m["follow_through_steps"] == 0
    assert m["follow_through_v_terminal"] == 0.0
    assert r.hitting_config["follow_through_steps"] == 0


# ---------------------------------------------------------------------------
# R1D 注册表
# ---------------------------------------------------------------------------


def test_r1d_registry_resolves_three_paths_without_sidecar_guess() -> None:
    """仅传 r1d_right profile 时由显式注册表给出 runtime/task/racket。"""
    r = resolve_v12_config(
        _args(robot_config=ROBOTS_DIR / "r1d_right.yaml"),
        frozenset({"--robot-config"}),
    )
    assert r.robot_id == "unitree_r1d"
    assert r.task_mode == "r1d_overlay"
    assert r.robot_profile_path == (ROBOTS_DIR / "r1d_right.yaml").resolve()
    assert r.runtime_path == (
        REPO_ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
    ).resolve()
    assert r.task_path == (REPO_ROOT / "configs" / "r1d_v12.yaml").resolve()
    assert r.racket_path == (
        REPO_ROOT / "configs" / "rackets" / "blade100_v9_reference.yaml"
    ).resolve()
    assert r.sources["runtime_path"] == "registry:r1d_right"
    assert r.sources["racket_path"] == "registry:r1d_right"

    assert r.actuator_mode == "torque"
    assert r.kp is None and r.kd is None
    assert r.scene_config["shoulder_pos"] is None
    assert r.workspace_radius == pytest.approx(0.80)
    assert np.allclose(r.target_center, [-11.75, -0.9, 1.25])
    assert r.target_offset == pytest.approx(0.10)
    assert r.sources["target.center"] == "r1d_v12.yaml"
    assert r.sources["target.workspace_radius"] == "r1d_v12.yaml"
    # 未显式加载 runtime 前，6 维 RM65 PD 增益不得泄漏给 7 维 R1D
    assert r.kp is None
    # 新路径以 RacketProfile 为球拍几何唯一来源：旧 runtime 的球拍字段标记 legacy-unused
    assert (
        r.sources["runtime.scene.racket_position"]
        == "legacy-unused(racket_profile)"
    )
    assert (
        r.sources["runtime.scene.racket_radius"]
        == "legacy-unused(racket_profile)"
    )


def test_r1d_registry_metadata_is_complete() -> None:
    """注册表条目必须给全 runtime/task/racket 三路径与侧别。"""
    right_key = (ROBOTS_DIR / "r1d_right.yaml").resolve()
    entry = R1D_V12_REGISTRY[right_key]
    assert isinstance(entry, R1DConfigRegistry)
    assert entry.side == "right"
    assert entry.runtime_path.is_absolute()
    assert entry.task_path.is_absolute()
    assert entry.racket_path.is_absolute()
    left_key = (ROBOTS_DIR / "r1d_left.yaml").resolve()
    assert left_key not in R1D_V12_REGISTRY


def test_r1d_explicit_runtime_wins_and_runtime_vectors_used() -> None:
    """显式 runtime 优先于注册表缺省，7 维 PD 增益取自 runtime。"""
    runtime_path = (ROBOTS_DIR / "r1d_sim_runtime_right.yaml").resolve()
    r = resolve_v12_config(
        _args(
            robot_config=ROBOTS_DIR / "r1d_right.yaml",
            runtime_config=runtime_path,
            position_mode=True,
        ),
        frozenset({"--robot-config", "--runtime-config", "--position-mode"}),
    )
    assert r.runtime_path == runtime_path
    assert r.sources["runtime_path"] == "cli:--runtime-config"
    assert r.actuator_mode == "position"
    assert r.kp is not None and r.kp.shape == (7,)
    assert np.allclose(r.kp, [400.0, 400.0, 250.0, 120.0, 60.0, 40.0, 40.0])
    assert np.allclose(r.kd, [12.0, 12.0, 8.0, 5.0, 2.5, 1.5, 1.5])
    # position 模式对 R1D 同样强制禁用 R 退火
    assert r.mpc_config["use_r_decay"] is False


def test_r1d_position_mode_kp_length_conflict_fails() -> None:
    """R1D 七维下给 6 元 kp 必须运行前失败（不得静默按 6 维使用）。"""
    runtime_path = (ROBOTS_DIR / "r1d_sim_runtime_right.yaml").resolve()
    with pytest.raises(ValueError, match="kp 长度"):
        resolve_v12_config(
            _args(
                robot_config=ROBOTS_DIR / "r1d_right.yaml",
                runtime_config=runtime_path,
                position_mode=True,
                kp=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            ),
            frozenset({"--robot-config", "--runtime-config", "--position-mode", "--kp"}),
        )


def test_rm65_kp_length_seven_fails() -> None:
    """RM65 六维下给 7 元 kp 必须运行前失败。"""
    with pytest.raises(ValueError, match="kp 长度"):
        resolve_v12_config(
            _args(position_mode=True, kp=[1.0] * 7),
            frozenset({"--position-mode", "--kp"}),
        )


def test_r1d_runtime_side_mismatch_fails() -> None:
    """右臂 profile 配左臂 runtime 必须运行前失败。"""
    left_runtime = (ROBOTS_DIR / "r1d_sim_runtime_left.yaml").resolve()
    with pytest.raises(ValueError, match="显式 runtime"):
        resolve_v12_config(
            _args(
                robot_config=ROBOTS_DIR / "r1d_right.yaml",
                runtime_config=left_runtime,
            ),
            frozenset({"--robot-config", "--runtime-config"}),
        )


def test_r1d_unregistered_profile_requires_explicit_paths() -> None:
    """未注册的 R1D profile（左臂）不得偷偷找 sidecar。"""
    with pytest.raises(ValueError, match="注册表"):
        resolve_v12_config(
            _args(robot_config=ROBOTS_DIR / "r1d_left.yaml"),
            frozenset({"--robot-config"}),
        )


def test_r1d_forbidden_rm65_flags_fail() -> None:
    """R1D 明确拒绝 RM65 专属旗标，不能接受后忽略。"""
    for kwargs, flag in (
        ({"limits_config": Path("configs/real_robot.yaml")}, "--limits-config"),
        ({"fix_joint5": True}, "--fix-joint5"),
    ):
        with pytest.raises(ValueError, match=flag):
            resolve_v12_config(
                _args(robot_config=ROBOTS_DIR / "r1d_right.yaml", **kwargs),
                frozenset({"--robot-config", flag}),
            )


def test_r1d_registry_accepts_async_replan() -> None:
    """R1D 异步重规划（计时实验必需）由 T4/T5 消费，T3 只解析不拒绝。"""
    r = resolve_v12_config(
        _args(robot_config=ROBOTS_DIR / "r1d_right.yaml", async_replan=True),
        frozenset({"--robot-config", "--async-replan"}),
    )
    assert r.task_mode == "r1d_overlay"
    assert r.mpc_config["async_mode"] is True
    assert r.sources["mpc.async_mode"] == "cli:--async-replan"


def test_rm65_rejects_r1d_only_configs() -> None:
    """RM65 旧路径不接受 R1D 专属 runtime 配置（不能接受后忽略）。"""
    with pytest.raises(ValueError, match="RM65"):
        resolve_v12_config(
            _args(runtime_config=Path("configs/robots/r1d_sim_runtime_right.yaml")),
            frozenset({"--runtime-config"}),
        )


# ---------------------------------------------------------------------------
# 非法 robot / 覆盖
# ---------------------------------------------------------------------------


def _write_unknown_profile(tmp_path: Path) -> Path:
    """写一个 robot_id 未知但结构合法的临时 profile。"""
    model = tmp_path / "dummy_model.xml"
    model.write_text("<mujoco/>", encoding="utf-8")
    payload = {
        "schema_version": 1,
        "robot_id": "ghost_robot",
        "model_path": "dummy_model.xml",
        "active_joint_names": ["joint1"],
        "actuator_names": ["actuator1"],
        "held_joint_names": [],
        "tcp_site_name": "tcp",
    }
    path = tmp_path / "ghost.yaml"
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def test_unknown_robot_id_fails_before_runtime(tmp_path: Path) -> None:
    profile_path = _write_unknown_profile(tmp_path)
    with pytest.raises(ValueError, match="未知"):
        resolve_v12_config(
            _args(robot_config=profile_path),
            frozenset({"--robot-config"}),
        )


def test_illegal_task_overrides_fail() -> None:
    with pytest.raises(ValueError, match="非法任务覆盖键"):
        resolve_v12_config(
            _args(task_overrides={"mpc.not_a_real_key": 1}),
            frozenset({"--task-overrides"}),
        )
    with pytest.raises(ValueError, match="任务覆盖值类型"):
        resolve_v12_config(
            _args(task_overrides={"serve.ball_speed": "fast"}),
            frozenset({"--task-overrides"}),
        )


def test_task_overrides_apply_with_cli_highest_precedence() -> None:
    """task_overrides 生效，但专用 CLI 旗标仍最高优先。"""
    r = resolve_v12_config(
        _args(
            serve_box=True,
            horizon=77,
            task_overrides={
                "mpc.total_horizon": 333,
                "mpc.fixed_horizon": 44,
                "cost.Q_p": [1000.0, 2000.0, 3000.0],
                "target.center": [1.0, 2.0, 3.0],
            },
        ),
        frozenset({"--serve-box", "--horizon", "--task-overrides"}),
    )
    assert r.mpc_config["total_horizon"] == 333
    assert r.mpc_config["fixed_horizon"] == 77  # 专用 CLI 旗标优先
    assert list(r.mpc_config["Q_p_base"]) == [2000.0, 4000.0, 6000.0]
    assert np.allclose(r.target_center, [1.0, 2.0, 3.0])
    assert r.sources["mpc.total_horizon"] == "task_overrides"
    assert r.sources["mpc.fixed_horizon"] == "cli:--horizon"


def test_explicit_rm65_profile_keeps_legacy_values() -> None:
    """显式 rm65.yaml 等价旧缺省路径（数值快照不变）。"""
    baseline = _resolve_rm65_snapshot()
    explicit = resolve_v12_config(
        _args(
            robot_config=ROBOTS_DIR / "rm65.yaml",
            serve_box=True,
            ball_speed=7.0,
            seed=42,
            no_plot=True,
        ),
        frozenset({"--robot-config", "--serve-box", "--ball-speed", "--seed", "--no-plot"}),
    )
    assert explicit.robot_id == "rm65"
    assert explicit.robot_profile_path == (ROBOTS_DIR / "rm65.yaml").resolve()
    assert explicit.mpc_config == baseline.mpc_config
    assert explicit.serve_config["ball_speed"] == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# 隔离与深拷贝
# ---------------------------------------------------------------------------


def test_resolution_is_isolated_and_deep_copied() -> None:
    r1 = _resolve_rm65_snapshot()
    r1.cost_config["Q_p"][0] = 123.0
    r1.sources["dt"] = "tampered"
    r1.mpc_config["version"] = "tampered"
    r1.solver_config["backend"] = "tampered"
    r2 = _resolve_rm65_snapshot()
    assert r2.cost_config["Q_p"][0] == pytest.approx(50000.0)
    assert r2.sources["dt"] == "default.yaml"
    # dict 容器本身可变，但每个解析结果持有独立副本（不是全局单例）
    assert r2.mpc_config["version"] == "v12"
    assert r2.solver_config["backend"] == "auto"
    with pytest.raises(ValueError):
        r2.mpc_config["Q_p_base"][0] = 1.0  # numpy 数组只读


def test_rm65_and_r1d_resolutions_do_not_cross_contaminate() -> None:
    before = _resolve_rm65_snapshot()
    resolve_v12_config(
        _args(robot_config=ROBOTS_DIR / "r1d_right.yaml"),
        frozenset({"--robot-config"}),
    )
    after = _resolve_rm65_snapshot()
    assert after.mpc_config == before.mpc_config
    assert after.cost_config == before.cost_config
    assert np.allclose(after.target_center, before.target_center)


def test_normalize_explicit_options_accepts_flags_and_dests() -> None:
    normalized = normalize_explicit_options(
        ["--serve-box", "ball_speed", "--Q-tcp-soft", "--no-follow-through"]
    )
    assert normalized == frozenset(
        {"serve_box", "ball_speed", "q_tcp_soft", "no_follow_through"}
    )


def test_normalize_explicit_options_accepts_argparse_actions() -> None:
    """T5 的 _explicit_cli_actions() 返回 Action 列表；归一化必须兼容。"""
    action = argparse.Action(
        option_strings=["--Q-tcp-soft"], dest="q_tcp_soft"
    )
    normalized = normalize_explicit_options([action, "--serve-box"])
    assert normalized == frozenset({"q_tcp_soft", "serve_box"})


# ---------------------------------------------------------------------------
# 复审修正：双源收敛 / 覆盖别名 / 相等性 / 固定球 runtime
# ---------------------------------------------------------------------------


def test_softmin_beta_syncs_tube_single_consumer() -> None:
    """softmin_beta 唯一消费者是 TubeConfig；CLI 后 tube 与 mpc 必须同值。"""
    r = resolve_v12_config(
        _args(serve_box=True, softmin_beta=7.5),
        frozenset({"--serve-box", "--softmin-beta"}),
    )
    assert r.cost_config["tube"]["softmin_beta"] == pytest.approx(7.5)
    assert r.mpc_config["softmin_beta"] == pytest.approx(7.5)
    assert TubeConfig(**r.cost_config["tube"]).softmin_beta == pytest.approx(7.5)
    assert r.sources["cost.tube.softmin_beta"] == "cli:--softmin-beta"
    assert r.sources["mpc.softmin_beta"] == "cli:--softmin-beta"

    overridden = resolve_v12_config(
        _args(serve_box=True, task_overrides={"cost.tube.softmin_beta": 3.0}),
        frozenset({"--serve-box", "--task-overrides"}),
    )
    assert overridden.cost_config["tube"]["softmin_beta"] == pytest.approx(3.0)
    assert overridden.mpc_config["softmin_beta"] == pytest.approx(3.0)
    assert overridden.sources["cost.tube.softmin_beta"] == "task_overrides"

    # 只覆盖 mpc.softmin_beta 时也要收敛到 tube（避免 mpc 独有值被丢弃）
    mpc_only = resolve_v12_config(
        _args(serve_box=True, task_overrides={"mpc.softmin_beta": 4.0}),
        frozenset({"--serve-box", "--task-overrides"}),
    )
    assert mpc_only.cost_config["tube"]["softmin_beta"] == pytest.approx(4.0)
    assert mpc_only.mpc_config["softmin_beta"] == pytest.approx(4.0)
    assert mpc_only.sources["cost.tube.softmin_beta"] == "task_overrides"


def test_serve_bounce_overrides_alias_to_scene() -> None:
    """serve.use_bounce / serve.bounce_restitution 必须落到 scene 真实字段。"""
    r = resolve_v12_config(
        _args(
            task_overrides={
                "serve.use_bounce": False,
                "serve.bounce_restitution": 0.5,
            }
        ),
        frozenset({"--task-overrides"}),
    )
    assert r.scene_config["use_bounce"] is False
    assert r.scene_config["bounce_restitution"] == pytest.approx(0.5)
    # 不得留下永远不生效的 stray serve 键
    assert "use_bounce" not in r.serve_config
    assert "bounce_restitution" not in r.serve_config
    assert r.sources["scene.use_bounce"] == "task_overrides"
    assert r.sources["scene.bounce_restitution"] == "task_overrides"

    with pytest.raises(ValueError, match="任务覆盖值类型"):
        resolve_v12_config(
            _args(task_overrides={"serve.use_bounce": "yes"}),
            frozenset({"--task-overrides"}),
        )


def test_tube_softmin_terminal_override_applied_after_ablation() -> None:
    """cost.tube.use_softmin_terminal 覆盖必须晚于消融推导才不会被吞掉。"""
    r = resolve_v12_config(
        _args(task_overrides={"cost.tube.use_softmin_terminal": False}),
        frozenset({"--task-overrides"}),
    )
    assert r.cost_config["tube"]["use_softmin_terminal"] is False
    assert r.sources["cost.tube.use_softmin_terminal"] == "task_overrides"

    r2 = resolve_v12_config(
        _args(
            no_tube=True,
            task_overrides={"cost.tube.use_softmin_terminal": False},
        ),
        frozenset({"--no-tube", "--task-overrides"}),
    )
    # --no-tube 派生 softmin_only 会启用 softmin，但显式覆盖更高优先
    assert r2.ablation_mode == "softmin_only"
    assert r2.cost_config["tube"]["use_softmin_terminal"] is False
    assert r2.sources["cost.tube.use_softmin_terminal"] == "task_overrides"

    baseline = resolve_v12_config(
        _args(serve_box=True), frozenset({"--serve-box"})
    )
    assert baseline.cost_config["tube"]["use_softmin_terminal"] is True
    assert (
        baseline.sources["cost.tube.use_softmin_terminal"]
        == "派生(ablation_mode)"
    )


def test_resolved_config_equality_handles_arrays() -> None:
    """ResolvedV12Config 相等性按字段递归比较，不因 ndarray 抛歧义异常。"""
    first = _resolve_rm65_snapshot()
    second = _resolve_rm65_snapshot()
    assert first == second
    different_seed = resolve_v12_config(
        _args(seed=7), frozenset({"--seed"})
    )
    assert first != different_seed
    assert (first == object()) is False


def test_hitting_config_mirrors_mpc_authoritative_fields() -> None:
    """mpc_config 是击球权威来源；hitting_config 必须同步为同值镜像。"""
    r = resolve_v12_config(
        _args(
            serve_box=True,
            hit_shift=0.2,
            task_overrides={
                "mpc.racket_speed": 2.5,
                "mpc.follow_through_steps": 12,
            },
        ),
        frozenset({"--serve-box", "--hit-shift", "--task-overrides"}),
    )
    assert r.mpc_config["follow_through_length"] == pytest.approx(0.2)
    assert r.mpc_config["racket_speed"] == pytest.approx(2.5)
    assert r.hitting_config["racket_speed"] == pytest.approx(2.5)
    assert r.hitting_config["follow_through_length"] == pytest.approx(0.2)
    assert r.hitting_config["follow_through_steps"] == 12
    assert r.sources["hitting.racket_speed"] == "task_overrides"
    assert r.sources["hitting.follow_through_length"] == "cli:--hit-shift"


def test_serve_box_derived_sources_track_cli_overrides() -> None:
    """--serve-distance 改变 center 时，派生来源标签也要跟着变。"""
    r = resolve_v12_config(
        _args(serve_box=True, serve_distance=6.0),
        frozenset({"--serve-box", "--serve-distance"}),
    )
    assert np.allclose(r.serve_config["serve_box_center"], [0.0, -6.0, 1.2])
    assert "cli:--serve-distance" in r.sources["serve.serve_box_center"]
    assert r.sources["serve.serve_box_halfsize"] == "V12 字面量"

    baseline = resolve_v12_config(
        _args(serve_box=True), frozenset({"--serve-box"})
    )
    assert baseline.sources["serve.serve_box_center"] == "V12 字面量"


# ---------------------------------------------------------------------------
# B2/T4：resolved cost_config 携带规范化阶段运动权重（motion weights）
# ---------------------------------------------------------------------------
#
# RM65 基线输入（configs/default.yaml + v5_active_hit.yaml）：
#   dt=0.005, Q_qdot=0.001, Q_qddot=0.0005, stage_weights far/mid/near = 1/2/0
# 手算：W_velocity = Q_qdot*m_dot + Q_qddot*m_ddot/dt²
#   far = 20.001, mid = 40.002, near = 0.0
#   W_control_difference = 0.001 / 0.002 / 0.0，W_acceleration = 0


def test_cost_config_has_frozen_motion_weights_snapshot() -> None:
    """解析后 cost_config 含有版本标记的规范化三阶段权重快照。"""
    r = _resolve_rm65_snapshot()

    assert r.cost_config["motion_weights_version"] == MOTION_WEIGHTS_VERSION
    motion = r.cost_config["motion_weights"]
    assert set(motion) == {"far", "mid", "near"}
    assert motion["far"]["Q_velocity"] == pytest.approx(20.001)
    assert motion["mid"]["Q_velocity"] == pytest.approx(40.002)
    assert motion["near"]["Q_velocity"] == pytest.approx(0.0)
    assert motion["far"]["Q_control_difference"] == pytest.approx(0.001)
    assert motion["mid"]["Q_control_difference"] == pytest.approx(0.002)
    assert motion["near"]["Q_control_difference"] == pytest.approx(0.0)
    for phase in ("far", "mid", "near"):
        assert motion[phase]["Q_acceleration"] == 0.0
    # 旧键本批保留为兼容镜像（T5 消费端切换后删除；现有断言仍依赖）
    assert r.cost_config["Q_qdot"] == pytest.approx(0.001)
    assert r.cost_config["stage_weights"]["mid"]["Q_qddot_mult"] == 2.0
    assert r.sources["cost.motion_weights"] == "V12 迁移"
    assert r.sources["cost.motion_weights_version"] == "V12 迁移"


def test_motion_weights_snapshot_reads_back_without_remigration() -> None:
    """二次解析读取快照、不再迁移（幂等且与首次结果逐值一致）。"""
    r = _resolve_rm65_snapshot()
    replay, report = resolve_motion_weights(r.cost_config, {}, r.dt)

    assert report.already_normalized is True
    assert report.legacy_keys == ()
    assert replay.to_dict() == {
        phase: dict(values)
        for phase, values in r.cost_config["motion_weights"].items()
    }


def test_task_overrides_apply_new_motion_weights_definition() -> None:
    """task_overrides 可直接给新定义三阶段权重，迁移读取新值。"""
    new_weights = {
        "far": {
            "Q_velocity": 1.5,
            "Q_control_difference": 0.2,
            "Q_acceleration": 0.0,
        },
        "mid": {
            "Q_velocity": 2.5,
            "Q_control_difference": 0.3,
            "Q_acceleration": 0.0,
        },
        "near": {
            "Q_velocity": 3.5,
            "Q_control_difference": 0.4,
            "Q_acceleration": 0.0,
        },
    }
    r = resolve_v12_config(
        _args(serve_box=True, task_overrides={"cost.motion_weights": new_weights}),
        frozenset({"--serve-box", "--task-overrides"}),
    )

    assert r.cost_config["motion_weights"]["mid"]["Q_velocity"] == pytest.approx(2.5)
    assert r.cost_config["motion_weights"]["near"]["Q_velocity"] == pytest.approx(3.5)
    assert r.cost_config["motion_weights"]["far"]["Q_control_difference"] == (
        pytest.approx(0.2)
    )
    assert r.sources["cost.motion_weights"] == "V12 迁移"
    # 旧默认值来自 YAML，不算显式冲突；旧键保留为镜像
    assert r.cost_config["Q_qdot"] == pytest.approx(0.001)


def test_task_overrides_reject_partial_motion_weights() -> None:
    """新定义必须三阶段完整；未知权重键走覆盖白名单早失败。"""
    with pytest.raises(ValueError, match="缺少|完整"):
        resolve_v12_config(
            _args(
                serve_box=True,
                task_overrides={"cost.motion_weights.far.Q_velocity": 1.0},
            ),
            frozenset({"--serve-box", "--task-overrides"}),
        )

    with pytest.raises(ValueError, match="非法任务覆盖键"):
        resolve_v12_config(
            _args(
                serve_box=True,
                task_overrides={"cost.motion_weights.far.Q_jerk": 1.0},
            ),
            frozenset({"--serve-box", "--task-overrides"}),
        )


def test_task_overrides_accept_nonzero_acceleration_weight() -> None:
    """Q_acceleration 允许显式非负有限值（生产默认仍为 0）。"""
    new_weights = {
        phase: {
            "Q_velocity": 1.0,
            "Q_control_difference": 0.0,
            "Q_acceleration": 0.5,
        }
        for phase in ("far", "mid", "near")
    }
    r = resolve_v12_config(
        _args(
            serve_box=True,
            task_overrides={"cost.motion_weights": new_weights},
        ),
        frozenset({"--serve-box", "--task-overrides"}),
    )
    weights = MotionWeights(
        **{
            phase: PhaseMotionWeights(**r.cost_config["motion_weights"][phase])
            for phase in ("far", "mid", "near")
        }
    )
    assert weights.far.Q_acceleration == pytest.approx(0.5)
    assert weights.near.Q_acceleration == pytest.approx(0.5)

    negative = {phase: dict(value) for phase, value in new_weights.items()}
    negative["near"]["Q_acceleration"] = -0.5
    with pytest.raises(ValueError, match="Q_acceleration"):
        resolve_v12_config(
            _args(
                serve_box=True,
                task_overrides={"cost.motion_weights": negative},
            ),
            frozenset({"--serve-box", "--task-overrides"}),
        )


def test_task_overrides_reject_mixed_legacy_and_new_motion_weights() -> None:
    """新定义与显式旧平滑键同时提供时拒绝（避免双源）。"""
    new_weights = {
        phase: {
            "Q_velocity": 1.0,
            "Q_control_difference": 0.0,
            "Q_acceleration": 0.0,
        }
        for phase in ("far", "mid", "near")
    }
    with pytest.raises(ValueError, match="同时"):
        resolve_v12_config(
            _args(
                serve_box=True,
                task_overrides={
                    "cost.motion_weights": new_weights,
                    "cost.Q_du": 0.002,
                },
            ),
            frozenset({"--serve-box", "--task-overrides"}),
        )


# ---------------------------------------------------------------------------
# A-P4：Task 6 两项规划策略必须能从 V12 配置选择并贯通到 MPCConfig
# ---------------------------------------------------------------------------

_POLICY_OVERRIDES = {
    "mpc": {
        "far_plan_policy": "optimize",
        "solver_step_policy": "fixed",
    }
}


def test_policy_defaults_are_v12_literals_and_recorded_in_sources() -> None:
    """缺省 far_plan_policy=jt、solver_step_policy=line_search，来源入快照。"""
    resolved = resolve_v12_config(_args(), frozenset())
    assert resolved.mpc_config["far_plan_policy"] == "jt"
    assert resolved.mpc_config["solver_step_policy"] == "line_search"
    assert resolved.sources["mpc.far_plan_policy"] == "V12 字面量"
    assert resolved.sources["mpc.solver_step_policy"] == "V12 字面量"


def test_task_overrides_accept_nested_policy_enums() -> None:
    """task_overrides 嵌套写法可以选择两项枚举并记录来源。"""
    resolved = resolve_v12_config(
        _args(task_overrides=_POLICY_OVERRIDES),
        frozenset({"task_overrides"}),
    )
    assert resolved.mpc_config["far_plan_policy"] == "optimize"
    assert resolved.mpc_config["solver_step_policy"] == "fixed"
    assert resolved.sources["mpc.far_plan_policy"] == "task_overrides"
    assert resolved.sources["mpc.solver_step_policy"] == "task_overrides"


def test_task_overrides_accept_dotted_policy_enum_keys() -> None:
    """task_overrides 点分写法与 YAML overrides 段一致，同样生效。"""
    resolved = resolve_v12_config(
        _args(
            task_overrides={
                "mpc.far_plan_policy": "optimize",
                "mpc.solver_step_policy": "line_search",
            }
        ),
        frozenset({"task_overrides"}),
    )
    assert resolved.mpc_config["far_plan_policy"] == "optimize"
    assert resolved.mpc_config["solver_step_policy"] == "line_search"
    assert resolved.sources["mpc.far_plan_policy"] == "task_overrides"


@pytest.mark.parametrize(
    ("key", "value", "allowed"),
    (
        ("mpc.far_plan_policy", "optimise", "jt, optimize"),
        ("mpc.solver_step_policy", "newton", "line_search, fixed"),
    ),
)
def test_illegal_policy_values_rejected_before_runtime(
    key: str, value: str, allowed: str
) -> None:
    """错拼/非法枚举值必须在配置解析阶段失败，并列出允许值。"""
    with pytest.raises(ValueError, match=f"必须是 {allowed} 之一"):
        resolve_v12_config(
            _args(task_overrides={key: value}),
            frozenset({"task_overrides"}),
        )


def test_unknown_policy_like_override_key_rejected() -> None:
    """策略字段附近拼错的键仍按未知覆盖键拒绝。"""
    with pytest.raises(ValueError, match="非法任务覆盖键"):
        resolve_v12_config(
            _args(task_overrides={"mpc.far_plan_policyy": "jt"}),
            frozenset({"task_overrides"}),
        )


def test_r1d_overlay_yaml_accepts_policy_enum_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1D V12 YAML 的 overrides 段（点分键）可声明两项规划策略。"""
    from src.sim.configuration import selection as selection_module

    task_path = tmp_path / "r1d_v12_policy_overlay.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "robot_id": "unitree_r1d",
                "overrides": {
                    "mpc.far_plan_policy": "optimize",
                    "mpc.solver_step_policy": "fixed",
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    right_profile = (ROBOTS_DIR / "r1d_right.yaml").resolve()
    base = selection_module.R1D_V12_REGISTRY[right_profile]
    monkeypatch.setattr(
        selection_module,
        "R1D_V12_REGISTRY",
        {
            **selection_module.R1D_V12_REGISTRY,
            right_profile: R1DConfigRegistry(
                side=base.side,
                runtime_path=base.runtime_path,
                task_path=task_path.resolve(),
                racket_path=base.racket_path,
            ),
        },
    )
    resolved = resolve_v12_config(
        _args(robot_config=ROBOTS_DIR / "r1d_right.yaml"),
        frozenset({"--robot-config"}),
    )
    assert resolved.task_mode == "r1d_overlay"
    assert resolved.mpc_config["far_plan_policy"] == "optimize"
    assert resolved.mpc_config["solver_step_policy"] == "fixed"
    # 来源记录任务覆盖文件名，可追溯到具体 YAML。
    assert resolved.sources["mpc.far_plan_policy"] == task_path.name
    assert resolved.sources["mpc.solver_step_policy"] == task_path.name


def test_policy_fields_reach_mpc_config_without_manual_edits() -> None:
    """解析结果经 assembly 原样贯通到 MPCConfig（不手改 MPCConfig 才生效）。"""
    resolved = resolve_v12_config(
        _args(task_overrides=_POLICY_OVERRIDES),
        frozenset({"task_overrides"}),
    )
    mpc_config = _build_mpc_config(
        resolved,
        near_threshold=50,
        shoulder_pos=np.zeros(3, dtype=np.float64),
        workspace_center=None,
        workspace_radius=float(resolved.workspace_radius),
        tube_cfg=TubeConfig(),
        async_mode=False,
    )
    assert mpc_config.far_plan_policy == "optimize"
    assert mpc_config.solver_step_policy == "fixed"


def test_policy_fields_parse_snapshot_roundtrip_is_idempotent() -> None:
    """解析快照：两次解析逐字段一致，config_to_dict/from_dict 往返保真。"""
    first = resolve_v12_config(
        _args(task_overrides=_POLICY_OVERRIDES),
        frozenset({"task_overrides"}),
    )
    second = resolve_v12_config(
        _args(task_overrides=_POLICY_OVERRIDES),
        frozenset({"task_overrides"}),
    )
    first_payload = config_to_dict(first)
    second_payload = config_to_dict(second)
    # 逐字段解析快照一致（含数组字段，故经 JSON 化快照比较）。
    assert first_payload == second_payload
    assert first.mpc_config["far_plan_policy"] == second.mpc_config["far_plan_policy"]
    assert first.sources["mpc.solver_step_policy"] == "task_overrides"

    payload = first_payload
    assert payload["mpc_config"]["far_plan_policy"] == "optimize"
    assert payload["mpc_config"]["solver_step_policy"] == "fixed"
    assert payload["sources"]["mpc.far_plan_policy"] == "task_overrides"
    rebuilt = config_from_dict(payload)
    assert rebuilt.mpc_config["far_plan_policy"] == "optimize"
    assert rebuilt.mpc_config["solver_step_policy"] == "fixed"
    assert rebuilt.sources["mpc.far_plan_policy"] == "task_overrides"
    assert config_to_dict(rebuilt) == payload


# ---------------------------------------------------------------------------
# S1/A1：原生 --task-config 与固定来球输入（唯一来源）
# ---------------------------------------------------------------------------

_R1D_RIGHT_PROFILE = ROBOTS_DIR / "r1d_right.yaml"

# 默认 serve 字面量键集（旧快照/字节口径）：新增固定输入只能经显式覆盖出现。
_DEFAULT_SERVE_KEYS = {
    "approach_angle",
    "ball_direction",
    "ball_distance",
    "ball_speed",
    "ball_start_y_range",
    "ball_start_z_range",
    "hit_time_uniform",
    "mode",
    "serve_box_center",
    "serve_box_halfsize",
    "serve_distance",
    "serve_height",
    "serve_x_size",
    "serve_y_size",
    "serve_z_size",
    "speed_range",
}

_FIXED_SERVE_OVERRIDES: dict[str, object] = {
    "serve": {
        "mode": "fixed",
        "initial_position": [0.3, -0.6, 2.2],
        "initial_velocity": [-11.5, -0.3, 4.25],
    }
}


def _write_native_task_overlay(
    tmp_path: Path,
    overrides: dict[str, object] | None = None,
    *,
    name: str = "native_task.yaml",
    robot_id: str = "unitree_r1d",
    extra: dict[str, object] | None = None,
) -> Path:
    """写最小原生任务覆盖文件（五顶层 schema）供 ``--task-config`` 使用。"""
    payload: dict[str, object] = {
        "schema_version": 1,
        "robot_id": robot_id,
        "overrides": {} if overrides is None else overrides,
    }
    if extra:
        payload.update(extra)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def test_native_task_config_precedence(tmp_path: Path) -> None:
    """--task-config 文件优先注册表；task-overrides 优先文件；显式 CLI 最高。"""
    task_path = _write_native_task_overlay(
        tmp_path,
        {
            "target.center": [-1.0, -2.0, 3.0],
            "cost.tube.softmin_beta": 6.0,
        },
    )
    resolved = resolve_v12_config(
        _args(robot_config=_R1D_RIGHT_PROFILE, task_config=task_path),
        frozenset({"--robot-config", "--task-config"}),
    )
    # 复用既有 overlay 模式：不新增 task_mode 字符串，也不新增回合执行分支。
    assert resolved.task_mode == "r1d_overlay"
    assert resolved.task_path == task_path.resolve()
    assert resolved.sources["task_path"] == "cli:--task-config"
    # 文件覆盖优先于注册表任务文件（注册表 center 为 [-11.75,-0.9,1.25]）。
    assert np.allclose(resolved.target_center, [-1.0, -2.0, 3.0])
    assert resolved.sources["target.center"] == task_path.name
    # 文件未声明的字段继续来自 V12/注册表基线，不被清空。
    assert resolved.workspace_radius == pytest.approx(0.80)
    assert resolved.cost_config["tube"]["softmin_beta"] == pytest.approx(6.0)

    # --task-overrides 覆盖任务文件。
    overridden = resolve_v12_config(
        _args(
            robot_config=_R1D_RIGHT_PROFILE,
            task_config=task_path,
            task_overrides={
                "target.center": [4.0, 5.0, 6.0],
                "cost.tube.softmin_beta": 7.0,
            },
        ),
        frozenset({"--robot-config", "--task-config"}),
    )
    assert np.allclose(overridden.target_center, [4.0, 5.0, 6.0])
    assert overridden.sources["target.center"] == "task_overrides"
    assert overridden.cost_config["tube"]["softmin_beta"] == pytest.approx(7.0)

    # 显式专用 CLI 仍高于 task-overrides / 任务文件。
    cli = resolve_v12_config(
        _args(
            robot_config=_R1D_RIGHT_PROFILE,
            task_config=task_path,
            task_overrides={"cost.tube.softmin_beta": 7.0},
            softmin_beta=8.0,
        ),
        frozenset(
            {"--robot-config", "--task-config", "--softmin-beta"}
        ),
    )
    assert cli.cost_config["tube"]["softmin_beta"] == pytest.approx(8.0)
    assert cli.mpc_config["softmin_beta"] == pytest.approx(8.0)
    assert cli.sources["cost.tube.softmin_beta"] == "cli:--softmin-beta"


def test_native_task_config_early_rejections(tmp_path: Path) -> None:
    """文件缺失/robot_id 不匹配/非法 schema/RM65/缺 robot-config 都必须早拒绝。"""
    valid = _write_native_task_overlay(tmp_path, {"target.offset": 0.2})
    # 1) 文件不存在。
    with pytest.raises(FileNotFoundError, match="--task-config"):
        resolve_v12_config(
            _args(
                robot_config=_R1D_RIGHT_PROFILE,
                task_config=tmp_path / "missing_task.yaml",
            ),
            frozenset({"--robot-config", "--task-config"}),
        )
    # 2) robot_id 不匹配。
    wrong_robot = _write_native_task_overlay(
        tmp_path, {}, robot_id="rm65", name="wrong_robot.yaml"
    )
    with pytest.raises(ValueError, match="robot_id"):
        resolve_v12_config(
            _args(robot_config=_R1D_RIGHT_PROFILE, task_config=wrong_robot),
            frozenset({"--robot-config", "--task-config"}),
        )
    # 3) 非法顶层 schema（旧专属/未批准字段不能被接受后忽略）。
    bad_schema = _write_native_task_overlay(
        tmp_path, {}, extra={"stage3_mode": True}, name="bad_schema.yaml"
    )
    with pytest.raises(ValueError, match="未知顶层键"):
        resolve_v12_config(
            _args(robot_config=_R1D_RIGHT_PROFILE, task_config=bad_schema),
            frozenset({"--robot-config", "--task-config"}),
        )
    # 4) RM65 不接受 R1D 原生任务文件。
    with pytest.raises(ValueError, match="RM65"):
        resolve_v12_config(
            _args(robot_config=ROBOTS_DIR / "rm65.yaml", task_config=valid),
            frozenset({"--robot-config", "--task-config"}),
        )
    # 5) 未给 --robot-config 时同样早拒绝（必须与 --robot-config 同给）。
    with pytest.raises(ValueError, match="同时提供"):
        resolve_v12_config(
            _args(task_config=valid),
            frozenset({"--task-config"}),
        )


def test_native_fixed_serve_single_source(tmp_path: Path) -> None:
    """fixed 三字段经原生文件解析；默认快照不多键，配置快照往返保真。"""
    task_path = _write_native_task_overlay(tmp_path, dict(_FIXED_SERVE_OVERRIDES))
    resolved = resolve_v12_config(
        _args(robot_config=_R1D_RIGHT_PROFILE, task_config=task_path),
        frozenset({"--robot-config", "--task-config"}),
    )
    serve = resolved.serve_config
    assert serve["mode"] == "fixed"
    assert isinstance(serve["initial_position"], np.ndarray)
    np.testing.assert_allclose(serve["initial_position"], [0.3, -0.6, 2.2])
    np.testing.assert_allclose(serve["initial_velocity"], [-11.5, -0.3, 4.25])
    assert resolved.sources["serve.mode"] == task_path.name
    assert resolved.sources["serve.initial_position"] == task_path.name
    assert resolved.sources["serve.initial_velocity"] == task_path.name

    # 配置/产物快照往返保持同一来源值（单一事实来源可追溯）。
    rebuilt = config_from_dict(config_to_dict(resolved))
    assert rebuilt.serve_config["mode"] == "fixed"
    np.testing.assert_allclose(
        np.asarray(rebuilt.serve_config["initial_position"], dtype=float),
        [0.3, -0.6, 2.2],
    )
    np.testing.assert_allclose(
        np.asarray(rebuilt.serve_config["initial_velocity"], dtype=float),
        [-11.5, -0.3, 4.25],
    )

    # 默认 serve 字面量绝不新增 None 键：旧快照键集/字节语义不变。
    default = resolve_v12_config(
        _args(robot_config=_R1D_RIGHT_PROFILE),
        frozenset({"--robot-config"}),
    )
    assert set(default.serve_config) == _DEFAULT_SERVE_KEYS
    assert "initial_position" not in default.serve_config
    assert "initial_velocity" not in default.serve_config


@pytest.mark.parametrize(
    ("serve_overrides", "match"),
    (
        # fixed 必须同时给出两个向量。
        ({"mode": "fixed", "initial_position": [0.3, -0.6, 2.2]}, "initial_velocity"),
        ({"mode": "fixed", "initial_velocity": [-11.5, -0.3, 4.25]}, "initial_position"),
        # 有限性、长度、类型必须早失败。
        (
            {
                "mode": "fixed",
                "initial_position": [float("nan"), 0.0, 0.0],
                "initial_velocity": [0.0, 0.0, 0.0],
            },
            "有限",
        ),
        (
            {
                "mode": "fixed",
                "initial_position": [0.0, 0.0, 0.0],
                "initial_velocity": [0.0, 0.0, float("inf")],
            },
            "有限",
        ),
        (
            {
                "mode": "fixed",
                "initial_position": [0.0, 0.0, 0.0],
                "initial_velocity": [0.0, 0.0],
            },
            "长度为 3",
        ),
        # 非 fixed 模式出现任一固定向量即拒绝（不接受后静默忽略）。
        ({"initial_position": [0.3, -0.6, 2.2]}, "fixed"),
        ({"initial_velocity": [-11.5, -0.3, 4.25]}, "fixed"),
    ),
)
def test_native_fixed_serve_rejects_invalid_inputs(
    serve_overrides: dict[str, object], match: str
) -> None:
    """fixed 缺值/NaN/Inf/错误长度/非 fixed 给向量都必须早拒绝。"""
    with pytest.raises(ValueError, match=match):
        resolve_v12_config(
            _args(
                robot_config=_R1D_RIGHT_PROFILE,
                task_overrides={"serve": serve_overrides},
            ),
            frozenset({"--robot-config"}),
        )


def test_native_fixed_serve_rejects_conflicting_sampling_cli() -> None:
    """fixed 来球与显式发球采样 CLI 冲突时拒绝；不冲突的显式 CLI 仍最高。"""
    for kwargs, flag in (
        ({"serve_box": True}, "--serve-box"),
        ({"ball_speed": 7.0}, "--ball-speed"),
        ({"no_bounce": True}, "--no-bounce"),
        ({"serve_distance": 6.0}, "--serve-distance"),
    ):
        with pytest.raises(ValueError, match="fixed"):
            resolve_v12_config(
                _args(
                    robot_config=_R1D_RIGHT_PROFILE,
                    task_overrides=dict(_FIXED_SERVE_OVERRIDES),
                    **kwargs,
                ),
                frozenset({"--robot-config", flag}),
            )
    # 与固定来球不冲突的显式专用 CLI（执行器模式）语义仍最高。
    resolved = resolve_v12_config(
        _args(
            robot_config=_R1D_RIGHT_PROFILE,
            task_overrides=dict(_FIXED_SERVE_OVERRIDES),
            position_mode=True,
        ),
        frozenset({"--robot-config", "--position-mode"}),
    )
    assert resolved.serve_config["mode"] == "fixed"
    assert resolved.actuator_mode == "position"


# ---------------------------------------------------------------------------
# S3/A3：原生固定实验配方（configs/r1d_v12_fixed_right.yaml）有效值
# ---------------------------------------------------------------------------

#: 旧固定案例运行参数文件（显式 legacy runtime；scene 含旧圆盘五项）。
_R1D_OLD_RUNTIME = ROBOTS_DIR / "r1d_sim_runtime_right.yaml"
#: 阶段 3 右固定案例的原生 V12 配方。
_R1D_FIXED_RECIPE = REPO_ROOT / "configs" / "r1d_v12_fixed_right.yaml"
_FIXED_EXPLICIT = frozenset(
    {"--robot-config", "--runtime-config", "--task-config"}
)


def _resolve_fixed_recipe(**overrides: object) -> ResolvedV12Config:
    """按固定案例真实来源解析原生配方（显式旧 runtime + 原生任务文件）。"""
    args: dict[str, object] = {
        "robot_config": _R1D_RIGHT_PROFILE,
        "runtime_config": _R1D_OLD_RUNTIME,
        "task_config": _R1D_FIXED_RECIPE,
    }
    args.update(overrides)
    return resolve_v12_config(_args(**args), _FIXED_EXPLICIT)


def test_native_fixed_recipe_effective_values() -> None:
    """原生固定配方解析出旧右案例的有效条件；球拍取 runtime 旧圆盘。"""
    resolved = _resolve_fixed_recipe()
    assert resolved.robot_id == "unitree_r1d"
    assert resolved.task_mode == "r1d_overlay"
    assert resolved.task_path == _R1D_FIXED_RECIPE.resolve()
    assert resolved.sources["task_path"] == "cli:--task-config"
    assert resolved.sources["runtime_path"] == "cli:--runtime-config"
    # S3/A3：显式旧 runtime 的 scene 五项完整且未给 --racket-config →
    # 消费 runtime 旧圆盘，不注入注册表 Blade（来源不得仍写注册表档案）。
    assert resolved.racket_path is None
    assert "racket_path" not in resolved.sources
    assert resolved.sources["racket_source"] == "runtime-legacy-racket"
    # 固定来球（世界系 m / m/s，逐位等于旧任务值）。
    serve = resolved.serve_config
    assert serve["mode"] == "fixed"
    np.testing.assert_array_equal(
        np.asarray(serve["initial_position"], dtype=np.float64),
        np.array([0.3, -0.6, 2.2]),
    )
    np.testing.assert_array_equal(
        np.asarray(serve["initial_velocity"], dtype=np.float64),
        np.array([-11.5, -0.3, 4.25]),
    )
    assert resolved.seed == 42
    # 规划期限 H / 单计划固定段 / solver horizon 各自独立。
    mpc = dict(resolved.mpc_config)
    assert mpc["total_horizon"] == 270
    assert mpc["fixed_horizon"] == 260
    assert mpc["replan_interval"] == 20
    assert mpc["max_iter_per_plan"] == 10
    assert mpc["first_plan_iters"] == 30
    assert mpc["near_plan_iters"] == 5
    assert mpc["near_threshold"] == 80
    assert mpc["racket_speed"] == pytest.approx(3.0)
    assert mpc["target_speed"] == pytest.approx(3.0)
    assert mpc["normal_weight"] == pytest.approx(0.0)
    assert mpc["no_follow_through"] is True
    assert mpc["follow_through_steps"] == 0
    assert mpc["use_r_decay"] is False
    assert mpc["Q_p_scale_far"] == pytest.approx(5.0)
    assert mpc["Q_v_scale_far"] == pytest.approx(3.0)
    assert mpc["Q_p_scale_near"] == pytest.approx(8.0)
    assert mpc["Q_v_scale_near"] == pytest.approx(120.0)
    # 终端权重：原生填半值，经 _finalize ×2 后有效基底=旧直接系数 50000/200。
    np.testing.assert_array_equal(
        np.asarray(mpc["Q_p_base"], dtype=np.float64),
        np.full(3, 50000.0),
    )
    np.testing.assert_array_equal(
        np.asarray(mpc["Q_v_base"], dtype=np.float64),
        np.full(3, 200.0),
    )
    np.testing.assert_array_equal(
        np.asarray(resolved.cost_config["Q_p"], dtype=np.float64),
        np.full(3, 25000.0),
    )
    np.testing.assert_array_equal(
        np.asarray(resolved.cost_config["Q_v"], dtype=np.float64),
        np.full(3, 100.0),
    )
    assert resolved.cost_config["R"] == pytest.approx(1.0e-4)
    # 运动平滑权重：旧配方经唯一换算后的完整浮点值（逐位相等）。
    phases = resolved.cost_config["motion_weights"]
    assert phases["far"] == {
        "Q_velocity": 0.20001000000000002,
        "Q_control_difference": 0.0001,
        "Q_acceleration": 0.0,
    }
    assert phases["mid"] == {
        "Q_velocity": 2.0001,
        "Q_control_difference": 0.0002,
        "Q_acceleration": 0.0,
    }
    assert phases["near"] == {
        "Q_velocity": 20.001,
        "Q_control_difference": 0.0005,
        "Q_acceleration": 0.0,
    }
    # Tube 保留旧原值（不参与上面的 ×2）；contact_offset/mode 取 TubeConfig 缺省。
    from src.sim.episode.preparation import _build_tube_config

    tube = _build_tube_config(dict(resolved.cost_config))
    assert tube.window_half_ms == pytest.approx(50.0)
    assert tube.Q_p_tube == pytest.approx(50000.0)
    assert tube.Q_v_tube == pytest.approx(200.0)
    assert tube.Q_n_tube == pytest.approx(100000.0)
    assert tube.tube_cost_ratio == pytest.approx(1.0)
    assert tube.softmin_beta == pytest.approx(5.0)
    assert tube.use_softmin_terminal is True
    assert tube.contact_offset == pytest.approx(0.0)
    assert tube.tube_cost_mode == "weighted_sum"
    assert tube.corridor_radius == pytest.approx(0.12)
    # 求解器：旧显式 python 后端、max_iter=10、horizon=80。
    assert resolved.solver_backend == "python"
    assert resolved.solver_config["max_iter"] == 10
    assert resolved.solver_config["horizon"] == 80
    # S2/A2：900 只进入执行上限，不进入 MPC/规划时域。
    assert dict(resolved.runtime_overrides) == {"max_steps": 900}
    assert "max_steps" not in mpc
    # 工作区、球物理、真值观测/零扰动。
    np.testing.assert_array_equal(
        np.asarray(resolved.target_center, dtype=np.float64),
        np.array([-11.75, -0.9, 1.25]),
    )
    assert resolved.workspace_radius == pytest.approx(0.80)
    physics = resolved.ball_physics
    assert physics is not None
    assert physics.ball_radius == pytest.approx(0.033)
    assert physics.bounce_restitution == pytest.approx(0.75)
    assert physics.bounce_friction == pytest.approx(0.95)
    assert physics.ball_mass == pytest.approx(0.058)
    perception = dict(resolved.perception_config)
    assert perception["obs_freq"] == pytest.approx(0.0)
    assert perception["obs_noise_pos"] == pytest.approx(0.0)
    assert perception["obs_noise_vel"] == pytest.approx(0.0)
    assert perception["obs_use_kf"] is False
    # 配置快照往返保留固定输入与执行上限（供 artifact 追溯请求值）。
    payload = config_to_dict(resolved)
    assert payload["serve_config"]["mode"] == "fixed"
    assert payload["runtime_overrides"] == {"max_steps": 900}
    restored = config_from_dict(payload)
    assert restored.racket_path is None
    assert dict(restored.runtime_overrides) == {"max_steps": 900}
    np.testing.assert_array_equal(
        np.asarray(restored.serve_config["initial_position"]), [0.3, -0.6, 2.2]
    )


def test_native_fixed_recipe_naive_weight_passthrough_doubles() -> None:
    """证明“把旧直接系数 50000/200 原样填进 cost.Q_p/Q_v 会翻倍”。

    旧 STAGE3 的 cost_config.Q_p/Q_v 是最终基础矩阵系数；V12 对原生
    ``cost.Q_p/Q_v`` 在 ``_finalize`` 中再 ×2，故直接照抄会得到 100000/400。
    本用例同时锁定新配方的半值表达得到 50000/200，以及 V12 默认仍是
    100000/400（不因迁移改变默认）。
    """
    default = resolve_v12_config(
        _args(robot_config=_R1D_RIGHT_PROFILE),
        frozenset({"--robot-config"}),
    )
    default_mpc = dict(default.mpc_config)
    np.testing.assert_array_equal(
        np.asarray(default_mpc["Q_p_base"]), np.full(3, 100000.0)
    )
    np.testing.assert_array_equal(
        np.asarray(default_mpc["Q_v_base"]), np.full(3, 400.0)
    )
    # 照抄旧直接系数：有效值翻倍为 100000/400（与旧有效 50000/200 不同）。
    naive = resolve_v12_config(
        _args(
            robot_config=_R1D_RIGHT_PROFILE,
            task_overrides={
                "cost.Q_p": [50000.0, 50000.0, 50000.0],
                "cost.Q_v": [200.0, 200.0, 200.0],
            },
        ),
        frozenset({"--robot-config"}),
    )
    naive_mpc = dict(naive.mpc_config)
    np.testing.assert_array_equal(
        np.asarray(naive_mpc["Q_p_base"]), np.full(3, 100000.0)
    )
    np.testing.assert_array_equal(
        np.asarray(naive_mpc["Q_v_base"]), np.full(3, 400.0)
    )
    assert not np.array_equal(
        np.asarray(naive_mpc["Q_p_base"]), np.full(3, 50000.0)
    )
    # 新配方：半值原生 + ×2 = 旧有效 50000/200。
    fixed = _resolve_fixed_recipe()
    np.testing.assert_array_equal(
        np.asarray(fixed.mpc_config["Q_p_base"]), np.full(3, 50000.0)
    )
    np.testing.assert_array_equal(
        np.asarray(fixed.mpc_config["Q_v_base"]), np.full(3, 200.0)
    )


def test_native_fixed_recipe_task_overrides_still_above_file() -> None:
    """显式 --task-overrides 仍高于原生固定配方文件（优先级链不反转）。"""
    overridden = _resolve_fixed_recipe(
        task_overrides={"execution.max_steps": 901, "target.offset": 0.05}
    )
    assert dict(overridden.runtime_overrides) == {"max_steps": 901}
    assert overridden.sources["execution.max_steps"] == "task_overrides"
    assert overridden.target_offset == pytest.approx(0.05)
    assert overridden.sources["target.offset"] == "task_overrides"
