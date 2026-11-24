"""R1D 旧固定案例（stage3）安全性与确定性回归 + 左臂短回合 + RM65 兼容回归。

验收口径（2026-11-24 acceptance-repair-v2 WP4 起）：**active 命中验收已迁至
V12**，见 ``tests/test_r1d_v12_acceptance.py`` 的两模式严格验收
（``configs/scenarios/r1d_v12_active.yaml``：真实拍面物理接触、同物理步拍速
> 0.3 m/s、``failure_reason=null``，冻结值 1e-12 判据）。本文件不再断言旧案例
active 命中。

本文件内容：

1. 固定案例契约：``configs/scenarios/r1d_stage3_reachable.yaml`` 冻结
   右臂可达来球 + 固定 seed 42，且案例引用的生产 task 保留 3.11 调参值；
   案例冻结的期望物理结果是 ``expected_hit_type: miss``（未触球的安全停止），
   active 命中不再是本案例的预期。
2. 右固定案例：用真实 ``run_r1d_episode`` 驱动生产调用链（解析输入 →
   构建带球执行/规划环境 → MPCController（iLQR/Tube）→ PredictiveSafetyFilter
   → SimComponent 接触判定），只守**安全性与确定性**：产物结构有效、
   安全停止如实记录（``failure_reason`` 非 null；不得把安全停止写成命中或
   伪造正常收尾）、无禁止机身接触、已执行 TCP 速度不越过 runtime 硬限、
   同 seed/同配置连续 3 次逐位一致。
   注意：旧案例当前在第 12 步因远段规划抢跑使 TCP 速度超过 runtime 硬限
   （1.8 m/s）触发规划侧安全滤波停止（``failure_reason="safety_filter_stop"``，
   ``hit.type="miss"``），这是安全停止，不是命中，也不是执行侧禁止接触紧急停止。
3. 左固定环境短回合：左生产配置真实跑通（环境/求解器/安全链被调用），
   期望值直接读自生产单源 ``configs/r1d_sim_left.yaml``；左臂仅作渲染侧
   验证，允许未命中。
4. RM65 seed 42 兼容回归：与历史 3.0 基线 NPZ 逐键/逐形状/逐 dtype/逐位对照
   （基线缺失时 skip 并注明“历史基线缺失/未核实”；不伪造基线，是否退役
   留待 Codex/用户决定——results/ 为 git-ignored 产物目录）。

本测试不做任何 mock 替身：不使用手写挥拍轨迹，不 teleport 球，不修改
接触判定阈值；安全停止与未命中只按生产 ``run_r1d_episode`` 的真实产物如实断言。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.collision_checks import ForbiddenContactChecker
from src.sim.env_factory import build_r1d_environments
from src.sim.r1d_runner import run_r1d_episode
from src.sim.sim_config import load_sim_task_config

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "configs" / "scenarios" / "r1d_stage3_reachable.yaml"

# 左臂生产配置（固定案例已改为右臂；左侧做同等级环境/求解器/短回合验证）
LEFT_PROFILE_PATH = ROOT / "configs" / "robots" / "r1d_left.yaml"
LEFT_RUNTIME_PATH = ROOT / "configs" / "robots" / "r1d_sim_runtime_left.yaml"
LEFT_TASK_PATH = ROOT / "configs" / "r1d_sim_left.yaml"

# RM65 seed 42 兼容回归（3.0 历史基线位于 git-ignored results/，本机缺失）
RM65_BASELINE_PATH = ROOT / "results" / "unitree_stage3" / "rm65_seed42.npz"


# ---------------------------------------------------------------------------
# 场景/配置读取
# ---------------------------------------------------------------------------


def _load_scenario() -> dict[str, Any]:
    """读取固定案例 scenario，并把相对路径解析为绝对路径。

    Returns:
        含 schema_version / profile_path / runtime_path / task_path / seed /
        expected_hit_type 的字典；路径为相对 scenario 文件解析后的 Path。

    Raises:
        AssertionError: 字段缺失或路径不存在（固定案例必须是可执行的冻结输入）。
    """
    assert SCENARIO_PATH.is_file(), f"固定案例缺失: {SCENARIO_PATH}"
    raw = yaml.safe_load(SCENARIO_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), "scenario 应为 YAML 映射"
    expected_keys = {
        "schema_version",
        "profile_path",
        "runtime_path",
        "task_path",
        "seed",
        "expected_hit_type",
    }
    assert set(raw) == expected_keys, (
        f"scenario 字段必须恰为 6 键（不多不少），实际: {sorted(raw)}"
    )
    scenario = {
        "schema_version": int(raw["schema_version"]),
        "profile_path": (SCENARIO_PATH.parent / raw["profile_path"]).resolve(),
        "runtime_path": (SCENARIO_PATH.parent / raw["runtime_path"]).resolve(),
        "task_path": (SCENARIO_PATH.parent / raw["task_path"]).resolve(),
        "seed": int(raw["seed"]),
        "expected_hit_type": str(raw["expected_hit_type"]),
    }
    for key in ("profile_path", "runtime_path", "task_path"):
        assert scenario[key].is_file(), f"scenario 引用的 {key} 不存在: {scenario[key]}"
    return scenario


def _run_episode(
    profile_path: Path,
    runtime_path: Path,
    task_path: Path,
    output_dir: Path,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """用生产入口跑一个回合，并读回 NPZ 轨迹数组与磁盘 JSON 产物。

    Args:
        profile_path: 机器人描述 YAML 路径。
        runtime_path: 运行参数 YAML 路径。
        task_path: 仿真任务 YAML 路径。
        output_dir: 产物目录（JSON + NPZ）。
        seed: 固定随机种子。

    Returns:
        (回合摘要 dict, {键: 轨迹数组 dict}, 磁盘 JSON 产物 dict)。
        摘要应等于磁盘 JSON（同一 result 对象落盘），供结构/确定性断言使用。
    """
    summary = run_r1d_episode(
        profile_path, runtime_path, task_path, output_dir, seed=seed
    )
    json_path = output_dir / "r1d_episode.json"
    npz_path = output_dir / "r1d_episode.npz"
    assert json_path.is_file(), "缺少产物 r1d_episode.json"
    assert npz_path.is_file(), "缺少产物 r1d_episode.npz"
    with json_path.open("r", encoding="utf-8") as fh:
        on_disk = json.load(fh)
    assert on_disk["schema"] == "r1d_sim_episode_v1"
    assert on_disk["hit"]["type"] == summary["hit"]["type"]
    with np.load(npz_path) as data:
        arrays = {
            key: np.asarray(data[key])
            for key in ("X", "U", "ball_pos", "ball_vel", "t")
        }
    return summary, arrays, on_disk


def _assert_arrays_valid(summary: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """断言轨迹数组形状/有限性正确（与 nq=14, nu=7 契约一致）。

    Args:
        summary: 回合摘要（用于读取 total_steps）。
        arrays: NPZ 数组字典。

    Raises:
        AssertionError: 形状/有限性不符合契约。
    """
    total_steps = int(summary["episode"]["total_steps"])
    assert total_steps > 0, "回合未执行任何控制步"
    X = arrays["X"]
    U = arrays["U"]
    ball_pos = arrays["ball_pos"]
    ball_vel = arrays["ball_vel"]
    t = arrays["t"]
    assert X.ndim == 2 and X.shape == (total_steps + 1, 14), (
        f"X 形状应为 (N+1, 14)，实际 {X.shape}"
    )
    assert U.ndim == 2 and U.shape == (total_steps, 7), (
        f"U 形状应为 (N, 7)，实际 {U.shape}"
    )
    assert ball_pos.shape == (total_steps + 1, 3), f"ball_pos 形状异常: {ball_pos.shape}"
    assert ball_vel.shape == (total_steps + 1, 3), f"ball_vel 形状异常: {ball_vel.shape}"
    assert t.shape == (total_steps + 1,), f"t 形状异常: {t.shape}"
    for name, arr in (
        ("X", X),
        ("U", U),
        ("ball_pos", ball_pos),
        ("ball_vel", ball_vel),
        ("t", t),
    ):
        assert bool(np.all(np.isfinite(arr))), f"{name} 含非有限值"
    assert float(summary["dt"]) == pytest.approx(0.005, abs=1e-12)


def _assert_no_forbidden_contact(
    profile_path: Path,
    runtime_path: Path,
    task_path: Path,
    npz_path: Path,
) -> int:
    """用生产场景的 ForbiddenContactChecker 逐帧检查禁止机身接触。

    检查器在独立 MjData 上按臂关节角重建位形（live 环境不受影响），
    被查对象是回合产物 NPZ 的 X 逐帧主动臂 7 维关节角。

    Args:
        profile_path: 机器人描述 YAML 路径。
        runtime_path: 运行参数 YAML 路径。
        task_path: 仿真任务 YAML 路径。
        npz_path: 回合 NPZ 产物路径。

    Returns:
        禁止接触对数量（供断言场景保护配置非空）。

    Raises:
        AssertionError: 任一帧出现禁止对接触，或保护对为空。
    """
    profile = load_robot_profile(profile_path)
    parameters = load_runtime_parameters(runtime_path, profile)
    task = load_sim_task_config(task_path, profile)
    envs = build_r1d_environments(profile, parameters, task)
    execution = envs.execution
    scene = execution.scene
    n_arm = int(execution.NQ)
    assert len(scene.protected_geom_pairs) > 0, "保护对为空不得冒充机身保护"
    checker = ForbiddenContactChecker.from_env(execution, scene.protected_geom_pairs)
    with np.load(npz_path) as data:
        X = np.asarray(data["X"], dtype=np.float64)
    bad_frames = [
        step
        for step in range(X.shape[0])
        if checker.has_contact_at_q(np.asarray(X[step, :n_arm], dtype=np.float64))
    ]
    assert not bad_frames, f"出现禁止机身接触的帧: {bad_frames[:5]}"
    return len(scene.protected_geom_pairs)


# v1 产物（r1d_episode.json）必备字段：顶层 + episode/hit/metrics 子段。
# 只断言“必要字段存在”（子集），允许后续版本追加字段（v1 为兼容产物）。
_ARTIFACT_REQUIRED_TOP_KEYS = frozenset(
    {
        "schema",
        "simulation_only",
        "robot_id",
        "side",
        "joint_names",
        "dt",
        "mode",
        "backend",
        "input_sha256",
        "provisional_fields",
        "fixed_scene_params",
        "workspace",
        "ball_initial",
        "seed",
        "episode",
        "hit",
        "metrics",
    }
)
_ARTIFACT_REQUIRED_EPISODE_KEYS = frozenset(
    {
        "max_steps",
        "total_steps",
        "safe_steps",
        "mpc_done",
        "first_plan_ms",
        "wall_time_s",
        "failure_reason",
    }
)
_ARTIFACT_REQUIRED_HIT_KEYS = frozenset(
    {
        "type",
        "step",
        "time_s",
        "racket_face_speed",
        "p_ee_at_hit",
        "ball_pos_at_hit",
        "ball_out_speed",
        "message",
    }
)
_ARTIFACT_REQUIRED_METRICS_KEYS = frozenset(
    {
        "n_mpc_steps",
        "min_dist",
        "max_qdot_ratio",
        "max_tcp_speed",
        "max_racket_face_speed",
        "active_contact",
        "passive_contact",
    }
)
# 产物中的性能计时字段随进程调度波动，不参与确定性对照。
_NONDETERMINISTIC_EPISODE_FIELDS = ("first_plan_ms", "wall_time_s")


def _assert_artifact_structure(
    summary: dict[str, Any],
    on_disk: dict[str, Any],
    *,
    expected_side: str,
) -> None:
    """断言 v1 产物结构有效，且磁盘 JSON 与生产入口返回值逐字段自洽。

    Args:
        summary: ``run_r1d_episode`` 返回值。
        on_disk: 读回的 ``r1d_episode.json`` payload。
        expected_side: 期望的机械臂侧（"right"/"left"）。

    Raises:
        AssertionError: 必要字段缺失、JSON 与返回值不一致或侧别不符。
    """
    assert _ARTIFACT_REQUIRED_TOP_KEYS <= set(on_disk), (
        "产物缺顶层字段: " f"{sorted(_ARTIFACT_REQUIRED_TOP_KEYS - set(on_disk))}"
    )
    assert set(on_disk["input_sha256"]) == {
        "profile_yaml",
        "runtime_yaml",
        "task_yaml",
        "model_template",
    }, f"input_sha256 键集漂移: {sorted(on_disk['input_sha256'])}"
    missing = _ARTIFACT_REQUIRED_EPISODE_KEYS - set(on_disk["episode"])
    assert not missing, f"产物 episode 段缺字段: {sorted(missing)}"
    missing = _ARTIFACT_REQUIRED_HIT_KEYS - set(on_disk["hit"])
    assert not missing, f"产物 hit 段缺字段: {sorted(missing)}"
    missing = _ARTIFACT_REQUIRED_METRICS_KEYS - set(on_disk["metrics"])
    assert not missing, f"产物 metrics 段缺字段: {sorted(missing)}"
    # 落盘 JSON 必须就是返回摘要的序列化结果（无丢字段/无额外改写）
    round_tripped = json.loads(json.dumps(summary, ensure_ascii=False))
    assert round_tripped == on_disk, "磁盘 JSON 与 run_r1d_episode 返回值不一致"
    assert on_disk["side"] == expected_side
    assert on_disk["simulation_only"] is True


def _strip_nondeterministic(payload: dict[str, Any]) -> dict[str, Any]:
    """深拷贝产物 JSON 并剔除性能计时字段，供多次重跑确定性对照。

    Args:
        payload: 产物 JSON payload（不会被修改）。

    Returns:
        剔除 ``first_plan_ms`` / ``wall_time_s`` 后的新 payload。
    """
    stripped = json.loads(json.dumps(payload, ensure_ascii=False))
    for field in _NONDETERMINISTIC_EPISODE_FIELDS:
        stripped["episode"].pop(field, None)
    return stripped


# ---------------------------------------------------------------------------
# 1. 固定案例契约
# ---------------------------------------------------------------------------


def test_fixed_scenario_contract() -> None:
    """固定案例冻结正确：schema/seed/期望物理结果/生产配置调参值。

    旧案例的期望物理结果已从 ``active`` 改为 ``miss``：该输入在当前 3.11
    参数下会在第 12 步因远段规划抢跑触发 TCP 速度安全停止，球拍并未触球。
    把安全停止当真机命中是伪造验收，因此这里冻结“如实记录为未命中”的约定；
    active 命中验收已迁至 V12 严格验收（tests/test_r1d_v12_acceptance.py）。

    Raises:
        AssertionError: 案例字段或生产 task 配置与 3.11 冻结值不一致。
    """
    scenario = _load_scenario()
    raw = yaml.safe_load(SCENARIO_PATH.read_text(encoding="utf-8"))
    assert set(raw) == {
        "schema_version",
        "profile_path",
        "runtime_path",
        "task_path",
        "seed",
        "expected_hit_type",
    }, f"固定案例字段必须恰为 6 键（不多不少），实际: {sorted(raw)}"
    assert scenario["schema_version"] == 1
    assert scenario["seed"] == 42, "固定案例必须固定 seed=42（不扫描/不挑选）"
    # 旧案例（stage3 可达案例）的预期真实物理结果是未触球的安全停止：
    # 当前生产参数下第 12 步远段 JT 抢跑使 TCP 速度越过 runtime 硬限
    # （1.8 m/s），规划侧安全滤波停止、球拍到达规划点但球不在该位置。
    # 本案例不再承诺 active 命中（active 验收见 V12 两模式严格验收）。
    assert scenario["expected_hit_type"] == "miss", (
        "旧固定案例预期应为 miss（安全停止、未触球）；active 命中验收已迁至 "
        "tests/test_r1d_v12_acceptance.py 的 V12 两模式严格验收"
    )
    assert scenario["profile_path"].name == "r1d_right.yaml", (
        "固定案例必须指向右臂 profile（右臂验收契约）"
    )
    assert scenario["runtime_path"].name == "r1d_sim_runtime_right.yaml"
    assert scenario["task_path"].name == "r1d_sim_right.yaml"

    task_raw = yaml.safe_load(scenario["task_path"].read_text(encoding="utf-8"))
    mpc_cfg = task_raw["mpc_config"]
    cost_cfg = task_raw["cost_config"]
    # 冻结当前生产配置（全尺寸拍 + 底座外移至近端底线后重标定的 3.11 参数）
    assert int(mpc_cfg["total_horizon"]) == 320, "3.11 调参：total_horizon=320"
    assert int(mpc_cfg["fixed_horizon"]) == 260, "3.11 调参：fixed_horizon=260"
    assert int(mpc_cfg["follow_through_steps"]) == 20, "3.11 调参：随挥 20 步"
    assert float(cost_cfg["Q_p"]) == 50000.0, "3.11 调参：Q_p=50000"
    assert float(cost_cfg["Q_v"]) == 200.0, "3.11 调参：Q_v=200"

    # 来球几何与固定重力抛物线一致：p0=[0.3,-0.6,2.2]、v0=[-11.5,-0.3,4.25]、
    # g=9.81（纯重力，无空气阻力），t=1.05s 到达 [-11.775,-0.915,1.2547] m。
    p0 = np.asarray(task_raw["initial_ball_position"], dtype=np.float64)
    v0 = np.asarray(task_raw["initial_ball_velocity"], dtype=np.float64)
    center = np.asarray(task_raw["workspace_center"], dtype=np.float64)
    radius = float(task_raw["workspace_radius"])
    t_hit = 1.05
    p_analytic = np.array(
        [
            p0[0] + v0[0] * t_hit,
            p0[1] + v0[1] * t_hit,
            p0[2] + v0[2] * t_hit - 0.5 * 9.81 * t_hit * t_hit,
        ]
    )
    assert np.allclose(p_analytic, [-11.775, -0.915, 1.2547375], atol=2e-3), (
        "固定案例来球在 t=1.05s 应到达 [-11.775,-0.915,1.2547]±2mm，"
        f"实际 {p_analytic}"
    )
    offset = float(np.linalg.norm(p_analytic - center))
    assert offset < radius, (
        "固定案例的解析击球点必须落在 task 击球工作区内（偏离中心 "
        f"{offset:.4f} m >= 半径 {radius} m）"
    )

    # 解析击球时刻（案例标称击球时刻，非当前实际命中）必须落在冻结视野内
    # （t=1.05s → 210 步 @ dt=0.005）：replan_core 的
    # horizon_plan = min(k_hit, fixed_horizon)，首次规划要看到该时刻就不能被
    # fixed_horizon 截断；k_hit 还须落在 total_horizon（MPC 视野预算）与
    # max_steps（回合步数上限）之内。
    # 注：几何可达性由 task 的 workspace_center/radius 声明表达。旧版
    # 「肩—击球点 < 0.89m」断言绑定底座在原点时的肩点常数
    # [0.059,-0.086,1.358]；底座已外移至 [-12.5,-0.8,0.155]
    # （configs/robots/r1d_sim_runtime_right.yaml），该常数不再成立，
    # 故此处不复制模型 FK 常数，只校验 task YAML 可自证的时序契约。
    hit_steps = t_hit / float(mpc_cfg["dt"])
    fixed_horizon = int(mpc_cfg["fixed_horizon"])
    total_horizon = int(mpc_cfg["total_horizon"])
    max_steps = int(task_raw["max_steps"])
    assert hit_steps <= fixed_horizon, (
        f"解析击球时刻 {hit_steps:.1f} 步超过规划视野上限 "
        f"fixed_horizon={fixed_horizon}，首次规划会在击球前被截断"
    )
    assert hit_steps <= total_horizon and hit_steps <= max_steps, (
        f"解析击球时刻 {hit_steps:.1f} 步须同时落在 total_horizon={total_horizon} "
        f"与 max_steps={max_steps} 之内"
    )


# ---------------------------------------------------------------------------
# 2. 右固定案例：安全性与确定性回归（active 命中验收已迁至 V12）
# ---------------------------------------------------------------------------


def test_right_fixed_case_safety_and_deterministic(tmp_path: Path) -> None:
    """旧右固定案例：安全停止如实记录 + 无禁止接触 + 3 次逐位一致。

    **命中验收已迁至 ``tests/test_r1d_v12_acceptance.py`` 的 V12 两模式严格
    验收（``configs/scenarios/r1d_v12_active.yaml``：真实拍面物理接触、同物理
    步拍速 >0.3 m/s、``failure_reason=null``）；本测试只守安全性/确定性，
    不再断言 active 命中，也不把安全停止写成命中。**

    旧案例当前在第 12 步因远段规划抢跑让 TCP 速度越过 runtime 硬限
    （``max_tcp_speed=1.8 m/s``）触发规划侧安全滤波停止：
    ``failure_reason="safety_filter_stop"``、``mpc_done=False``、
    ``hit.type="miss"``（无球—拍接触）。这是“安全停止”，不是“命中”，
    也不是执行侧禁止机身接触的紧急停止；测试如实断言该语义，并核对
    已执行 TCP 速度不越过硬限、禁止机身接触 0 帧。

    Args:
        tmp_path: pytest 提供的临时产物目录（不提交任何结果文件）。
    """
    scenario = _load_scenario()
    task_raw = yaml.safe_load(scenario["task_path"].read_text(encoding="utf-8"))
    runtime_raw = yaml.safe_load(
        scenario["runtime_path"].read_text(encoding="utf-8")
    )
    max_tcp_speed = float(runtime_raw["max_tcp_speed"])

    runs: list[tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]] = []
    for index in range(3):
        output_dir = tmp_path / f"right_run{index + 1}"
        summary, arrays, on_disk = _run_episode(
            scenario["profile_path"],
            scenario["runtime_path"],
            scenario["task_path"],
            output_dir,
            scenario["seed"],
        )
        _assert_arrays_valid(summary, arrays)
        _assert_artifact_structure(summary, on_disk, expected_side="right")
        assert summary["robot_id"] == "unitree_r1d"
        assert summary["simulation_only"] is True
        assert summary["backend"]["effective"] == "python-fd", (
            "固定案例必须走真实 Python FD iLQR 求解器（非 mock/非 C++ 兼容路径）"
        )
        assert summary["seed"] == scenario["seed"]

        hit = summary["hit"]
        metrics = summary["metrics"]
        episode = summary["episode"]

        # ── 安全停止必须如实记录：不得写成正常收尾、不得伪造 failure_reason=null ──
        assert episode["failure_reason"] == "safety_filter_stop", (
            "旧案例必须如实记录规划侧安全停止（failure_reason 不得为 None/"
            f"其它值），实际 {episode['failure_reason']!r}"
        )
        assert episode["mpc_done"] is False, "安全停止的回合不得标记为正常收尾"
        assert not epilogue_ok(episode), (
            "安全停止不得伪装成正常收尾（不得伪造 failure_reason=null）"
        )
        assert 0 < int(episode["total_steps"]) < int(episode["max_steps"]), (
            "安全停止应在 max_steps 之前提前终止，实际 "
            f"total_steps={episode['total_steps']}, max_steps={episode['max_steps']}"
        )
        assert int(episode["max_steps"]) == int(task_raw["max_steps"]), (
            "产物 max_steps 与生产 task 单源不一致"
        )
        assert 0 < int(episode["safe_steps"]) <= int(episode["total_steps"])
        # 回合确实执行了多步控制（当前第 12 步停止，小于 replan_interval=20，
        # 故不再像旧 active 案例那样断言“命中步远大于重规划间隔”）。
        assert int(episode["total_steps"]) >= 2, "回合未真实执行多步控制"
        assert int(metrics["n_mpc_steps"]) == int(episode["total_steps"])

        # ── 安全停止不得写成命中：未触球 → miss、step=-1、接触字段如实 None ──
        assert hit["type"] == scenario["expected_hit_type"] == "miss", (
            f"旧案例应按 scenario 约定为 miss，实际 {hit}"
        )
        assert int(hit["step"]) == -1, (
            f"未触球时 hit.step 必须为 -1，实际 {hit['step']}"
        )
        for field in (
            "time_s",
            "racket_face_speed",
            "p_ee_at_hit",
            "ball_pos_at_hit",
            "ball_out_speed",
        ):
            assert hit[field] is None, (
                f"未触球时 hit.{field} 必须如实为 None，实际 {hit[field]!r}"
            )
        assert metrics["active_contact"] is False
        assert metrics["passive_contact"] is False

        # ── 硬安全约束保留：已执行步 TCP 速度不得越过 runtime 硬限 ──
        # 注：v1 产物没有 safety_stop_count 字段；本案例的 1 次停止是规划侧
        # 安全滤波停止（已在 failure_reason 如实记录），不是执行侧禁止接触
        # 紧急停止，因此这里守住的是“已执行速度不越限 + 禁止机身接触 0 帧”。
        assert float(metrics["max_tcp_speed"]) <= max_tcp_speed + 1e-9, (
            f"已执行最大 TCP 速度 {metrics['max_tcp_speed']} 越过 runtime 硬限 "
            f"{max_tcp_speed} m/s"
        )

        # 禁止机身接触：用生产场景检查器逐帧复核（真实检查，非形状断言）
        pairs = _assert_no_forbidden_contact(
            scenario["profile_path"],
            scenario["runtime_path"],
            scenario["task_path"],
            output_dir / "r1d_episode.npz",
        )
        assert pairs == 8, f"右生产场景保护对应为 8，实际 {pairs}"
        runs.append((summary, arrays, on_disk))

    # ── 同配置 + 同 seed 的确定性：JSON 产物（剔除性能计时）与 NPZ 逐位一致 ──
    reference_payload = _strip_nondeterministic(runs[0][2])
    for summary, _arrays, on_disk in runs[1:]:
        assert _strip_nondeterministic(on_disk) == reference_payload, (
            "多次重跑 JSON 产物（剔除 first_plan_ms/wall_time_s）不一致（非确定性）"
        )
        for field in (
            "schema",
            "simulation_only",
            "robot_id",
            "side",
            "joint_names",
            "dt",
            "mode",
            "backend",
            "input_sha256",
            "provisional_fields",
            "fixed_scene_params",
            "workspace",
            "ball_initial",
            "seed",
            "hit",
            "metrics",
        ):
            assert summary[field] == runs[0][0][field], (
                f"多次重跑摘要字段 {field} 不一致（非确定性）"
            )
    for key in ("X", "U", "ball_pos", "ball_vel", "t"):
        reference = runs[0][1][key]
        for _summary, arrays, _on_disk in runs[1:]:
            assert np.array_equal(reference, arrays[key]), (
                f"多次重跑轨迹数组 {key} 未逐位一致（非确定性）"
            )


def epilogue_ok(episode: dict[str, Any]) -> bool:
    """判断回合是否按计划收尾（未命中安全停止/未提前失败）。

    Args:
        episode: 回合摘要的 ``episode`` 段。

    Returns:
        True 表示 mpc_done 且 failure_reason 为空。
    """
    return bool(episode["mpc_done"]) and episode["failure_reason"] is None


# ---------------------------------------------------------------------------
# 3. 左侧生产配置：同等级环境/求解器/短回合（允许 miss，不宣称命中）
# ---------------------------------------------------------------------------


def test_left_production_short_episode(tmp_path: Path) -> None:
    """左生产配置真实跑通：环境构建、iLQR 规划、安全滤波、接触判定均被调用。

    左侧仅作渲染侧验证：固定案例在右臂，本测试只要求链路真实运行并产出
    合法产物（允许 miss / passive / safety_filter_stop）。期望值一律读自
    生产单源 ``configs/r1d_sim_left.yaml``（不在此复制旧中心/旧产物数值），
    避免生产配置更新后测试与配置各说各话。

    Args:
        tmp_path: pytest 提供的临时产物目录。
    """
    assert LEFT_PROFILE_PATH.is_file()
    assert LEFT_RUNTIME_PATH.is_file()
    assert LEFT_TASK_PATH.is_file()
    task_raw = yaml.safe_load(LEFT_TASK_PATH.read_text(encoding="utf-8"))
    output_dir = tmp_path / "left_run"
    summary, arrays, on_disk = _run_episode(
        LEFT_PROFILE_PATH,
        LEFT_RUNTIME_PATH,
        LEFT_TASK_PATH,
        output_dir,
        seed=42,
    )
    _assert_arrays_valid(summary, arrays)
    _assert_artifact_structure(summary, on_disk, expected_side="left")
    assert summary["backend"]["effective"] == "python-fd"
    # 产物冻结的场景字段必须与生产 task 单源一致（生产配置更新后自证）
    assert summary["workspace"]["center"] == [
        float(value) for value in task_raw["workspace_center"]
    ], "产物工作区中心与生产 task 单源不一致"
    assert float(summary["workspace"]["radius"]) == float(
        task_raw["workspace_radius"]
    ), "产物工作区半径与生产 task 单源不一致"
    assert summary["ball_initial"]["position"] == [
        float(value) for value in task_raw["initial_ball_position"]
    ], "产物来球初位置与生产 task 单源不一致"
    assert summary["ball_initial"]["velocity"] == [
        float(value) for value in task_raw["initial_ball_velocity"]
    ], "产物来球初速度与生产 task 单源不一致"
    assert summary["mode"] == str(task_raw["actuator_mode"]), "执行器模式与生产 task 不一致"
    assert int(summary["episode"]["max_steps"]) == int(task_raw["max_steps"])
    assert int(summary["episode"]["total_steps"]) > 0
    assert int(summary["metrics"]["n_mpc_steps"]) > 0
    assert summary["hit"]["type"] in ("active", "passive", "miss")
    # 左侧链路的合法终止原因（不允许异常/NaN 逃逸）
    assert summary["episode"]["failure_reason"] in (
        None,
        "safety_filter_stop",
        "ball_unreachable",
    ), f"左侧回合意外终止原因: {summary['episode']['failure_reason']}"
    _assert_no_forbidden_contact(
        LEFT_PROFILE_PATH,
        LEFT_RUNTIME_PATH,
        LEFT_TASK_PATH,
        output_dir / "r1d_episode.npz",
    )


# ---------------------------------------------------------------------------
# 4. RM65 seed 42 兼容回归（基线在 results/，git-ignored → 缺失即 skip）
# ---------------------------------------------------------------------------


def _compare_npz_bitwise(baseline_path: Path, candidate_path: Path) -> None:
    """逐键/逐形状/逐 dtype/逐位对照两个 NPZ（不做 zip 文件级 SHA 比较）。

    Args:
        baseline_path: 3.0 基线 NPZ 路径。
        candidate_path: 3.11 重跑 NPZ 路径。

    Raises:
        AssertionError: 键集合、形状、dtype 或数值不一致（附首个差异）。
    """
    with np.load(baseline_path) as base, np.load(candidate_path) as cand:
        assert set(base.files) == set(cand.files), (
            f"NPZ 键集合漂移: 仅基线={sorted(set(base.files) - set(cand.files))}, "
            f"仅新跑={sorted(set(cand.files) - set(base.files))}"
        )
        for key in sorted(base.files):
            a = np.asarray(base[key])
            b = np.asarray(cand[key])
            assert a.shape == b.shape, f"{key}: 形状 {a.shape} != {b.shape}"
            assert a.dtype == b.dtype, f"{key}: dtype {a.dtype} != {b.dtype}"
            if a.dtype.kind in "fc":
                assert np.array_equal(a, b), (
                    f"{key}: 数值未逐位一致，max|Δ|="
                    f"{float(np.max(np.abs(a.astype(np.float64) - b)))!r}"
                )
            else:
                assert np.array_equal(a, b), f"{key}: 值不一致"


def test_rm65_seed42_regression(tmp_path: Path) -> None:
    """RM65 seed 42 与历史 3.0 基线逐位一致（默认权重/模型/时间步无授权变化）。

    本条是 2026-11-16 迁移期的一次性兼容回归：历史 3.0 基线 NPZ 位于
    git-ignored 的 ``results/`` 目录，本机不存在、也无从核实，属于
    “历史基线缺失/未核实”。按 acceptance-repair-v2 口径：**不伪造基线、
    不删除测试、不改成 xfail**；基线缺失时 skip 并注明原因，是否退役该测试
    留待 Codex/用户决定。

    Args:
        tmp_path: pytest 提供的临时产物目录。
    """
    if not RM65_BASELINE_PATH.is_file():
        pytest.skip(
            "历史基线缺失/未核实：RM65 3.0 基线 NPZ 不在本机 git-ignored "
            f"results/ 目录（{RM65_BASELINE_PATH}）。不伪造基线；是否退役该"
            "测试留待 Codex/用户决定"
        )
    candidate_path = tmp_path / "rm65_seed42_stage3.npz"
    out_dir = tmp_path / "rm65_out"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "rm65_mpc_v12.py"),
        "--serve-box",
        "--ball-speed",
        "7",
        "--seed",
        "42",
        "--no-plot",
        # 基线 NPZ 在 C++ 扩展不可用时由 Python FD 生成；显式钉住同一后端，
        # 避免本机编译 C++ 后 auto 切到 C++ 导致逐位回归失真。
        "--solver-backend",
        "python",
        "--dump-trajectory",
        str(candidate_path),
        # 产物输出也钉到 tmp_path，避免历史基线将来恢复后写仓库 results/
        "--output",
        str(out_dir),
    ]
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert completed.returncode == 0, (
        f"RM65 seed42 重跑失败（rc={completed.returncode}）:\n"
        f"stdout 尾部:\n{completed.stdout[-2000:]}\n"
        f"stderr 尾部:\n{completed.stderr[-2000:]}"
    )
    assert candidate_path.is_file(), "RM65 重跑未产出轨迹 NPZ"
    _compare_npz_bitwise(RM65_BASELINE_PATH, candidate_path)
