"""R1D 固定案例（stage3）current-geometry active 验收 + 确定性回归（左/右）。

验收口径（2026-11-25 B2/WP4 S5 起）：右固定案例恢复 **active 物理命中硬验收**；
2026-11-25 B2/WP5 S6 起：左固定案例同样恢复 **active 物理命中硬验收**
（此前左侧只有"允许 miss"的弱断言，MC-38 左项）。
2026-11-24 曾因该案例规划抢跑触发 TCP 速度安全停止（``safety_filter_stop`` /
``miss``）而把 active 验收迁至 V12；S5 按 lead 诊断把 stage3 右臂 runtime
准备姿态与 task mpc 参数对齐到 V12 T7 已验证参数（不改任何硬安全限、不关安全
滤波、不动 V12 冻结值），使该案例在本机（Linux x86_64 / Python FD）真实命中：

- 同物理步拍面接触速度 > 0.3 m/s（``hit.type == "active"``）；
- ``mpc_done=True``、``failure_reason=None``、``safe_steps == total_steps``；
- 无禁止机身接触、已执行 TCP 速度不越过 runtime 硬限（右 1.8 / 左 1.2 m/s）；
- 同 seed/同配置连续 3 次逐位一致（JSON 剔除性能计时 + NPZ 全数组）。

注意：``expected_hit_type: active`` 与冻结数值（右 ``hit.step=209``、左
``hit.step=93`` 等）是 **Linux x86_64 / Python FD 本机**记录；其它平台不得
代填，Windows 原生验证由 S8 pending-native 单独处理。

本文件内容：

1. 固定案例契约：``configs/scenarios/r1d_stage3_reachable.yaml`` 冻结
   右臂可达来球 + 固定 seed 42，且案例引用的生产 task 保留 S5 标定值；
   案例冻结的期望物理结果是 ``expected_hit_type: active``（真实拍面物理接触）。
2. 右固定案例：用真实 ``run_r1d_episode`` 驱动生产调用链（解析输入 →
   构建带球执行/规划环境 → MPCController（iLQR/Tube）→ PredictiveSafetyFilter
   → SimComponent 接触判定），做 active 命中硬验收 + 安全约束 + 三次确定性。
3. 左固定案例：``configs/scenarios/r1d_stage3_left_reachable.yaml`` 冻结左臂
   可达来球 + S6 标定准备姿态/权重，固定 seed 42；同样做 active 命中硬验收 +
   安全约束 + 三次确定性（左臂 TCP 硬限保持 1.2 m/s，未改）。

历史沿革：2026-11-18 阶段 3 曾以另一套参数记录 active 口径（step 89、
face 0.574 等，**未核实**，不代表当前复测）；2026-11-24 acceptance-repair-v2
把该旧案例改为 miss（安全停止回归）；2026-11-25 S5 按 current geometry
重新标定右臂并恢复 active 硬验收；2026-11-25 S6 按同一方法论重新标定左臂
（来球/工作区未改，准备姿态与终端权重/阈值重定值）并恢复左臂 active 硬验收。

本测试不做任何 mock 替身：不使用手写挥拍轨迹，不 teleport 球，不修改
接触判定阈值；命中/安全停止只按生产 ``run_r1d_episode`` 的真实产物如实断言。
"""

from __future__ import annotations

import json
import math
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
LEFT_SCENARIO_PATH = ROOT / "configs" / "scenarios" / "r1d_stage3_left_reachable.yaml"

# 左臂生产配置（S6 起同为固定案例：active 命中硬验收 + 三次确定性）
LEFT_PROFILE_PATH = ROOT / "configs" / "robots" / "r1d_left.yaml"
LEFT_RUNTIME_PATH = ROOT / "configs" / "robots" / "r1d_sim_runtime_left.yaml"
LEFT_TASK_PATH = ROOT / "configs" / "r1d_sim_left.yaml"

# ── 左臂 S6 冻结命中事实（Linux x86_64 / Python FD 本机记录，勿跨平台外推）──
# 由 S6 真实 run_r1d_episode（seed=42）三次同机复现得到；见
# reports/S6-left-calibration.md 与 evidence/S6-final/。
_FROZEN_LEFT_HIT_STEP = 93
_FROZEN_LEFT_HIT_TIME_S = 0.465
_FROZEN_LEFT_RACKET_FACE_SPEED = 0.6901880178604857
_FROZEN_LEFT_TOTAL_STEPS = 101
_FROZEN_LEFT_P_EE_AT_HIT = (
    0.38661833377045296,
    0.2574249516383632,
    1.1673527167685693,
)
_FROZEN_LEFT_BALL_POS_AT_HIT = (
    0.40053684109699683,
    0.26058281624517476,
    1.1851865878137193,
)
_FROZEN_LEFT_BALL_OUT_SPEED = 7.447936840845154
# S6 冻结准备姿态（准备点 = 解析击球点沿来球方向后撤 0.30 m 的 IK 解，弧度）
_FROZEN_LEFT_INIT_Q = (
    1.6265297794832498,
    0.16532674205653303,
    1.1305694681841376,
    -0.15900801598257056,
    0.4384717053481972,
    -0.152696643088371,
    0.47111006923636617,
)
# 左臂 runtime 硬限（不得放宽；S6 未改）
LEFT_MAX_TCP_SPEED = 1.2
# active 命中的物理门槛：同物理步拍面接触速度下限（m/s）
_MIN_ACTIVE_FACE_SPEED = 0.3


# ---------------------------------------------------------------------------
# 场景/配置读取
# ---------------------------------------------------------------------------


def _load_scenario_file(scenario_path: Path) -> dict[str, Any]:
    """读取指定固定案例 scenario，并把相对路径解析为绝对路径。

    Args:
        scenario_path: scenario YAML 路径（固定案例契约文件）。

    Returns:
        含 schema_version / profile_path / runtime_path / task_path / seed /
        expected_hit_type 的字典；路径为相对 scenario 文件解析后的 Path。

    Raises:
        AssertionError: 字段缺失或路径不存在（固定案例必须是可执行的冻结输入）。
    """
    assert scenario_path.is_file(), f"固定案例缺失: {scenario_path}"
    raw = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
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
        "profile_path": (scenario_path.parent / raw["profile_path"]).resolve(),
        "runtime_path": (scenario_path.parent / raw["runtime_path"]).resolve(),
        "task_path": (scenario_path.parent / raw["task_path"]).resolve(),
        "seed": int(raw["seed"]),
        "expected_hit_type": str(raw["expected_hit_type"]),
    }
    for key in ("profile_path", "runtime_path", "task_path"):
        assert scenario[key].is_file(), f"scenario 引用的 {key} 不存在: {scenario[key]}"
    return scenario


def _load_scenario() -> dict[str, Any]:
    """读取右臂固定案例 scenario（向后兼容入口）。

    Returns:
        同 :func:`_load_scenario_file`，固定读取 ``SCENARIO_PATH``。
    """
    return _load_scenario_file(SCENARIO_PATH)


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
    """固定案例冻结正确：schema/seed/期望物理结果/生产配置 S5 标定值。

    案例冻结的期望物理结果是 ``active``：右臂 runtime 准备姿态与 task mpc
    参数已按 V12 T7 已验证参数对齐（2026-11-25 S5 标定），该案例在本机
    Linux x86_64 / Python FD 真实命中（见下一测试的冻结数值）。

    Raises:
        AssertionError: 案例字段或生产 task 配置与 S5 冻结值不一致。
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
    # 2026-11-25 S5：本案例按 current geometry 重新标定为 active 硬验收；
    # 2026-11-24「迁移到 V12、本案例只守 safety/miss」的口径已成为历史沿革。
    assert scenario["expected_hit_type"] == "active", (
        "右固定案例预期应为 active（真实拍面物理接触）；"
        f"实际 {scenario['expected_hit_type']!r}"
    )
    assert scenario["profile_path"].name == "r1d_right.yaml", (
        "固定案例必须指向右臂 profile（右臂验收契约）"
    )
    assert scenario["runtime_path"].name == "r1d_sim_runtime_right.yaml"
    assert scenario["task_path"].name == "r1d_sim_right.yaml"

    task_raw = yaml.safe_load(scenario["task_path"].read_text(encoding="utf-8"))
    mpc_cfg = task_raw["mpc_config"]
    cost_cfg = task_raw["cost_config"]
    # 冻结 S5 标定值（current geometry + V12 T7 已验证参数对齐，provisional）
    assert int(mpc_cfg["total_horizon"]) == 270, "S5 标定：total_horizon=270"
    assert int(mpc_cfg["fixed_horizon"]) == 260, "S5 标定：fixed_horizon=260"
    assert int(mpc_cfg["follow_through_steps"]) == 20, "S5 标定：随挥 20 步"
    assert float(mpc_cfg["racket_speed"]) == 3.0, "S5 标定：racket_speed=3.0"
    assert float(mpc_cfg["target_speed"]) == 3.0, "S5 标定：target_speed=3.0"
    assert float(mpc_cfg["normal_weight"]) == 0.0, "S5 标定：normal_weight=0"
    assert mpc_cfg["no_follow_through"] is True, (
        "S5 标定：no_follow_through=true（命中后不驱动随挥，避免安全停止）"
    )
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
# 2. 右固定案例：active 物理命中硬验收 + 安全约束 + 确定性回归
# ---------------------------------------------------------------------------

#: Linux x86_64 / Python FD 本机冻结命中值（S5 2026-11-25 实测，provisional）。
#: 其它平台不得代填；Windows 原生验证由 S8 pending-native 单独处理。
_FROZEN_HIT_STEP = 209
_FROZEN_HIT_TIME_S = 1.045
_FROZEN_RACKET_FACE_SPEED = 1.1019603124783244
_FROZEN_TOTAL_STEPS = 222
_FROZEN_P_EE_AT_HIT = (
    -11.813112362516117,
    -0.914565351265678,
    1.2040888104348393,
)
_FROZEN_BALL_POS_AT_HIT = (
    -11.769446598235342,
    -0.9149070208729816,
    1.2321605044969177,
)
_FROZEN_BALL_OUT_SPEED = 12.97057977679186


@pytest.mark.acceptance
@pytest.mark.slow
def test_right_fixed_case_safety_and_deterministic(tmp_path: Path) -> None:
    """右固定案例（current geometry）：active 命中硬验收 + 三次逐位一致。

    生产调用链真实执行（解析输入 → 构建带球执行/规划环境 → MPCController
    （iLQR/Tube）→ PredictiveSafetyFilter → SimComponent 接触判定），断言：

    - 真实 active 物理命中：``hit.type=="active"``、``active_contact is True``、
      ``passive_contact is False``（同物理步拍面速度 > 0.3 m/s）；
    - 正常收尾：``failure_reason is None``、``mpc_done is True``、
      ``safe_steps == total_steps``（命中后球飞离工作区导致的
      ``ball_unreachable`` latch 不得被汇总层误报为失败）；
    - Linux x86_64 冻结值：``hit.step==209``、``hit.racket_face_speed``、
      ``hit.p_ee_at_hit`` / ``ball_pos_at_hit`` / ``ball_out_speed``
      （1e-9 或更严）、``total_steps==222``；
    - 硬安全约束：已执行 TCP 速度不越过 runtime 硬限、禁止机身接触 0 帧；
    - 同 seed/同配置连续 3 次：JSON（剔除 ``first_plan_ms``/``wall_time_s``）
      与 NPZ 全数组逐位一致。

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

        # ── active 物理命中硬验收：不得写成 miss/被动接触/无接触 ──
        assert hit["type"] == scenario["expected_hit_type"] == "active", (
            "右固定案例必须真实主动命中（scenario expected_hit_type=active），"
            f"实际 hit={hit!r}"
        )
        assert metrics["active_contact"] is True, "必须发生 active 物理接触"
        assert metrics["passive_contact"] is False, (
            "active 命中不得同时被分类为被动接触"
        )

        # ── 正常收尾：命中后正常结束，不得因球飞离工作区被误报为失败 ──
        assert episode["failure_reason"] is None, (
            "active 命中且控制器正常结束时 failure_reason 必须为 None，实际 "
            f"{episode['failure_reason']!r}"
        )
        assert episode["mpc_done"] is True, "active 命中案例应正常收尾（mpc_done=True）"
        assert epilogue_ok(episode), (
            "active 命中案例必须按计划正常收尾（mpc_done 且 failure_reason 为空）"
        )
        assert int(episode["safe_steps"]) == int(episode["total_steps"]), (
            "正常收尾案例的安全完成步数必须等于总步数，实际 "
            f"safe_steps={episode['safe_steps']}, total_steps={episode['total_steps']}"
        )
        assert int(episode["total_steps"]) == _FROZEN_TOTAL_STEPS, (
            f"Linux 冻结总步数应为 {_FROZEN_TOTAL_STEPS}，"
            f"实际 {episode['total_steps']}"
        )
        assert int(episode["max_steps"]) == int(task_raw["max_steps"]), (
            "产物 max_steps 与生产 task 单源不一致"
        )
        assert int(metrics["n_mpc_steps"]) == int(episode["total_steps"])

        # ── Linux x86_64 冻结命中时刻/拍速/接触几何（1e-9 或更严）──
        assert int(hit["step"]) == _FROZEN_HIT_STEP, (
            f"Linux 冻结命中步应为 {_FROZEN_HIT_STEP}，实际 {hit['step']}"
        )
        assert abs(float(hit["time_s"]) - _FROZEN_HIT_TIME_S) <= 1e-12, (
            f"Linux 冻结命中时刻应为 {_FROZEN_HIT_TIME_S}s，实际 {hit['time_s']}"
        )
        assert (
            abs(float(hit["racket_face_speed"]) - _FROZEN_RACKET_FACE_SPEED) <= 1e-9
        ), (
            "Linux 冻结拍面接触速度应为 "
            f"{_FROZEN_RACKET_FACE_SPEED} m/s，实际 {hit['racket_face_speed']}"
        )
        assert np.allclose(
            np.asarray(hit["p_ee_at_hit"], dtype=np.float64),
            _FROZEN_P_EE_AT_HIT,
            rtol=0.0,
            atol=1e-9,
        ), f"Linux 冻结 p_ee_at_hit 不一致，实际 {hit['p_ee_at_hit']}"
        assert np.allclose(
            np.asarray(hit["ball_pos_at_hit"], dtype=np.float64),
            _FROZEN_BALL_POS_AT_HIT,
            rtol=0.0,
            atol=1e-9,
        ), f"Linux 冻结 ball_pos_at_hit 不一致，实际 {hit['ball_pos_at_hit']}"
        assert abs(float(hit["ball_out_speed"]) - _FROZEN_BALL_OUT_SPEED) <= 1e-9, (
            f"Linux 冻结出球速度应为 {_FROZEN_BALL_OUT_SPEED} m/s，"
            f"实际 {hit['ball_out_speed']}"
        )

        # ── 硬安全约束保留：已执行步 TCP 速度不得越过 runtime 硬限 ──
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
# 3. 左固定案例：active 命中硬验收 + 安全约束 + 三次确定性（S6 标定）
# ---------------------------------------------------------------------------


def test_left_fixed_scenario_contract() -> None:
    """左固定案例契约（S6）：6 键 scenario + 冻结生产配置单源一致 + 时序自洽。

    只读配置、不跑回合：把「scenario 指向哪三份生产配置、生产配置里哪些值
    是 S6 冻结点」固化成断言，避免 scenario 与生产配置漂移后案例悄悄变成
    另一组输入。
    """
    scenario = _load_scenario_file(LEFT_SCENARIO_PATH)
    assert scenario["schema_version"] == 1
    assert scenario["seed"] == 42
    assert scenario["expected_hit_type"] == "active"
    assert scenario["profile_path"] == LEFT_PROFILE_PATH.resolve()
    assert scenario["runtime_path"] == LEFT_RUNTIME_PATH.resolve()
    assert scenario["task_path"] == LEFT_TASK_PATH.resolve()

    task_raw = yaml.safe_load(LEFT_TASK_PATH.read_text(encoding="utf-8"))
    runtime_raw = yaml.safe_load(LEFT_RUNTIME_PATH.read_text(encoding="utf-8"))
    mpc = task_raw["mpc_config"]

    # 冻结准备姿态（可达 IK 解）与左臂硬限：不得放宽
    init_q = np.asarray(runtime_raw["init_q"], dtype=np.float64)
    assert init_q.shape == (7,)
    assert np.array_equal(init_q, np.asarray(_FROZEN_LEFT_INIT_Q, dtype=np.float64))
    assert float(runtime_raw["max_tcp_speed"]) == LEFT_MAX_TCP_SPEED
    assert int(task_raw["max_steps"]) == 600

    # 冻结终端权重/阈值：normal_weight=0、速度目标 0.7、禁用远段 JT 抢跑、禁随挥
    assert float(mpc["normal_weight"]) == 0.0
    assert float(mpc["target_speed"]) == 0.7
    assert float(mpc["racket_speed"]) == 0.7
    assert int(mpc["far_threshold"]) == 300
    assert mpc["no_follow_through"] is True
    # 视野不改：命中步必须落在 fixed/total 视野与回合长度内
    assert int(mpc["total_horizon"]) == 200
    assert int(mpc["fixed_horizon"]) == 160
    assert float(mpc["dt"]) == pytest.approx(0.005, abs=1e-12)

    # 来球/工作区未随 S6 改动（provisional 值保持，S6 只重定值姿态/权重）
    center = np.asarray(task_raw["workspace_center"], dtype=np.float64)
    assert np.array_equal(center, np.array([0.55, 0.25, 1.35]))
    assert float(task_raw["workspace_radius"]) == pytest.approx(0.45, abs=1e-12)
    p0 = np.asarray(task_raw["initial_ball_position"], dtype=np.float64)
    v0 = np.asarray(task_raw["initial_ball_velocity"], dtype=np.float64)
    assert np.array_equal(p0, np.array([2.75, 0.40, 2.75]))
    assert np.array_equal(v0, np.array([-5.0, -0.3, -1.0]))

    # 解析来球：t_hit 只由 z 向决定（g=-9.81），落点必须在声明工作区内
    g = np.array([0.0, 0.0, -9.81])
    a = 0.5 * float(g[2])
    b = float(v0[2])
    c = float(p0[2] - center[2])
    disc = b * b - 4.0 * a * c
    assert disc > 0.0
    t_hit = (-b - math.sqrt(disc)) / (2.0 * a)
    assert t_hit == pytest.approx(0.442, abs=5e-3)
    p_hit = p0 + v0 * t_hit + 0.5 * g * t_hit * t_hit
    assert float(np.linalg.norm(p_hit - center)) <= float(task_raw["workspace_radius"])
    hit_steps = t_hit / float(mpc["dt"])
    assert hit_steps <= float(mpc["fixed_horizon"])
    assert hit_steps <= float(mpc["total_horizon"])
    assert hit_steps <= float(task_raw["max_steps"])


@pytest.mark.acceptance
@pytest.mark.slow
def test_left_fixed_case_safety_and_deterministic(tmp_path: Path) -> None:
    """左固定案例：真实 active 命中硬验收 + 安全约束 + 三次逐位确定性（S6）。

    用真实 ``run_r1d_episode`` 驱动左臂生产调用链（解析输入 → 构建带球执行/
    规划环境 → MPCController（iLQR/Tube）→ PredictiveSafetyFilter →
    SimComponent 接触判定），断言 S6 冻结命中事实与安全门槛。
    """
    scenario = _load_scenario_file(LEFT_SCENARIO_PATH)
    assert scenario["expected_hit_type"] == "active"
    task_raw = yaml.safe_load(scenario["task_path"].read_text(encoding="utf-8"))
    runtime_raw = yaml.safe_load(scenario["runtime_path"].read_text(encoding="utf-8"))
    dt = float(task_raw["mpc_config"]["dt"])
    max_tcp_limit = float(runtime_raw["max_tcp_speed"])
    assert max_tcp_limit == LEFT_MAX_TCP_SPEED, (
        "左臂 TCP 硬限在案例中被改动（不得放宽）"
    )

    runs: list[tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]] = []
    for index in range(3):
        output_dir = tmp_path / f"left_run_{index + 1}"
        summary, arrays, on_disk = _run_episode(
            scenario["profile_path"],
            scenario["runtime_path"],
            scenario["task_path"],
            output_dir,
            seed=scenario["seed"],
        )
        hit = summary["hit"]
        episode = summary["episode"]
        metrics = summary["metrics"]

        # ── 后端与回合正常收尾（安全/收尾硬门槛）──
        assert summary["backend"]["effective"] == "python-fd", (
            "必须走真实 Python 有限差分路径"
        )
        assert bool(summary["simulation_only"]) is True
        assert hit["type"] == "active", (
            f"左固定案例必须真实 active 命中，实际 {hit['type']}: {hit.get('message')}"
        )
        assert bool(metrics["active_contact"]) is True, "active 命中必须同时有主动拍面接触"
        assert bool(metrics["passive_contact"]) is False, "active 命中不得标记为被动接触"
        assert episode["failure_reason"] is None, (
            f"回合失败原因非空: {episode['failure_reason']}"
        )
        assert bool(episode["mpc_done"]) is True, "MPC 未正常收尾"
        assert int(episode["safe_steps"]) == int(episode["total_steps"]), (
            "回合含未通过安全检查的步"
        )
        assert int(episode["safe_steps"]) > 0
        assert int(episode["total_steps"]) == _FROZEN_LEFT_TOTAL_STEPS
        assert int(metrics["n_mpc_steps"]) == int(episode["total_steps"])
        assert int(episode["max_steps"]) == int(task_raw["max_steps"])

        # ── 命中时刻/几何/接触速度（同物理步拍面速度 > 0.3 m/s 硬门）──
        assert int(hit["step"]) == _FROZEN_LEFT_HIT_STEP
        assert float(hit["time_s"]) == pytest.approx(_FROZEN_LEFT_HIT_TIME_S, abs=1e-12)
        assert float(hit["step"]) * dt == pytest.approx(
            float(hit["time_s"]), abs=1e-12
        ), "hit.step*dt 与 hit.time_s 不自洽"
        face_speed = float(hit["racket_face_speed"])
        assert face_speed > _MIN_ACTIVE_FACE_SPEED, (
            f"拍面接触速度 {face_speed} m/s 未过 active 下限 0.3 m/s"
        )
        assert face_speed == pytest.approx(
            _FROZEN_LEFT_RACKET_FACE_SPEED, abs=1e-9
        )
        assert np.asarray(hit["p_ee_at_hit"], dtype=np.float64) == pytest.approx(
            _FROZEN_LEFT_P_EE_AT_HIT, abs=1e-9
        )
        assert np.asarray(hit["ball_pos_at_hit"], dtype=np.float64) == pytest.approx(
            _FROZEN_LEFT_BALL_POS_AT_HIT, abs=1e-9
        )
        assert float(hit["ball_out_speed"]) == pytest.approx(
            _FROZEN_LEFT_BALL_OUT_SPEED, abs=1e-9
        )
        assert 0 <= int(hit["step"]) <= int(episode["total_steps"])
        assert int(hit["step"]) <= int(task_raw["mpc_config"]["fixed_horizon"])
        assert int(hit["step"]) <= int(task_raw["mpc_config"]["total_horizon"])
        assert int(hit["step"]) <= int(task_raw["max_steps"])

        # ── 已执行 TCP 速度不越硬限 + 轨迹有限 + 无禁止机身接触 ──
        executed_max = float(metrics["max_tcp_speed"])
        assert executed_max <= max_tcp_limit + 1e-9, (
            f"已执行 TCP 速度 {executed_max} 越过硬限 {max_tcp_limit}"
        )
        assert float(metrics["max_racket_face_speed"]) <= max_tcp_limit + 1e-9
        _assert_arrays_valid(summary, arrays)
        _assert_artifact_structure(summary, on_disk, expected_side="left")
        pairs = _assert_no_forbidden_contact(
            scenario["profile_path"],
            scenario["runtime_path"],
            scenario["task_path"],
            output_dir / "r1d_episode.npz",
        )
        assert pairs == 8, f"左生产场景保护对应为 8，实际 {pairs}"
        runs.append((summary, arrays, on_disk))

    # ── 同配置 + 同 seed 的确定性：JSON（剔除性能计时）与 NPZ 全数组逐位一致 ──
    reference_payload = _strip_nondeterministic(runs[0][2])
    for _summary, _arrays, on_disk in runs[1:]:
        assert _strip_nondeterministic(on_disk) == reference_payload, (
            "左固定案例 JSON 产物非确定性（剔除 first_plan_ms/wall_time_s 后仍不同）"
        )
    for summary, _arrays, _on_disk in runs[1:]:
        for field in (
            "backend",
            "input_sha256",
            "workspace",
            "ball_initial",
            "seed",
            "hit",
            "metrics",
        ):
            assert summary[field] == runs[0][0][field], (
                f"左固定案例多次重跑摘要字段 {field} 不一致（非确定性）"
            )
    for key in ("X", "U", "ball_pos", "ball_vel", "t"):
        reference = runs[0][1][key]
        for _summary, arrays, _on_disk in runs[1:]:
            assert np.array_equal(reference, arrays[key]), (
                f"左固定案例多次重跑轨迹数组 {key} 未逐位一致（非确定性）"
            )


# ---------------------------------------------------------------------------
# 4. 左生产配置短回合链路/产物构造（**非命中验收**）
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_left_production_short_episode_constructs_artifacts(tmp_path: Path) -> None:
    """左生产配置短回合真实跑通：环境构建、规划、安全滤波、产物写出均被调用。

    本测试**不是命中验收**（MC-38 左项的严格 active 验收由第 3 节
    ``test_left_fixed_case_safety_and_deterministic`` 独占）：只证明左臂生产
    链路在短预算下能真实运行并产出结构合法、数值有限、与生产 task 单源一致
    的产物；允许 miss / passive / safety_filter_stop，不作任何命中断言。
    缩短 total_horizon/fixed_horizon/max_steps 只是为了让该构造性测试快速且
    与验收案例解耦，不改变生产配置本身。

    Args:
        tmp_path: pytest 提供的临时产物目录。
    """
    assert LEFT_PROFILE_PATH.is_file()
    assert LEFT_RUNTIME_PATH.is_file()
    assert LEFT_TASK_PATH.is_file()
    task_raw = yaml.safe_load(LEFT_TASK_PATH.read_text(encoding="utf-8"))
    # 深拷贝后只缩短期视野/回合长度：本测试只验证链路构造，不验证命中
    short_task = json.loads(json.dumps(task_raw))
    short_task["mpc_config"]["total_horizon"] = 100
    short_task["mpc_config"]["fixed_horizon"] = 80
    short_task["mpc_config"]["first_plan_iters"] = 10
    short_task["max_steps"] = 60
    short_task_path = tmp_path / "left_short_task.yaml"
    short_task_path.write_text(
        yaml.safe_dump(short_task, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    output_dir = tmp_path / "left_short_run"
    summary, arrays, on_disk = _run_episode(
        LEFT_PROFILE_PATH,
        LEFT_RUNTIME_PATH,
        short_task_path,
        output_dir,
        seed=42,
    )
    _assert_arrays_valid(summary, arrays)
    _assert_artifact_structure(summary, on_disk, expected_side="left")
    assert summary["backend"]["effective"] == "python-fd"
    # 产物冻结的场景字段必须与（缩短后的）生产 task 单源一致
    assert summary["workspace"]["center"] == [
        float(value) for value in short_task["workspace_center"]
    ], "产物工作区中心与生产 task 单源不一致"
    assert float(summary["workspace"]["radius"]) == float(
        short_task["workspace_radius"]
    ), "产物工作区半径与生产 task 单源不一致"
    assert summary["ball_initial"]["position"] == [
        float(value) for value in short_task["initial_ball_position"]
    ], "产物来球初位置与生产 task 单源不一致"
    assert summary["ball_initial"]["velocity"] == [
        float(value) for value in short_task["initial_ball_velocity"]
    ], "产物来球初速度与生产 task 单源不一致"
    assert summary["mode"] == str(short_task["actuator_mode"]), "执行器模式与生产 task 不一致"
    assert int(summary["episode"]["max_steps"]) == int(short_task["max_steps"])
    assert int(summary["episode"]["total_steps"]) > 0
    assert int(summary["metrics"]["n_mpc_steps"]) > 0
    # 非验收：命中类型只要求是三种合法物理判定之一
    assert summary["hit"]["type"] in ("active", "passive", "miss")
    # 左侧链路的合法终止原因（不允许异常/NaN 逃逸；非验收不要求正常收尾）
    assert summary["episode"]["failure_reason"] in (
        None,
        "safety_filter_stop",
        "ball_unreachable",
    ), f"左侧短回合意外终止原因: {summary['episode']['failure_reason']}"
    pairs = _assert_no_forbidden_contact(
        LEFT_PROFILE_PATH,
        LEFT_RUNTIME_PATH,
        short_task_path,
        output_dir / "r1d_episode.npz",
    )
    assert pairs > 0, "保护接触对数量应为正（禁止接触检查自身可运行）"
