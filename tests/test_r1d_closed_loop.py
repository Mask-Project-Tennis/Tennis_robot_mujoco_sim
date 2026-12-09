"""R1D 固定案例（V12 原生入口）右臂 active 验收 + 确定性回归。

验收范围（2026-12-02 起）：右固定案例保持 **active 物理命中硬验收** 与三次
逐位一致性。左臂击球兼容验收已由用户决策退出（日期决策、范围与恢复基点
72cdbda 见 ``docs/r1d_v12_usage.md`` §5.1）；本文件不再包含左臂固定案例。
左侧模型、配置、渲染、坐标/关节映射、硬件边界与通用安全实现仍保留，但不再
承诺左侧击球结果兼容。

入口迁移（B2/S6，2026-12-09）：
    本文件原驱动 ``src/sim/r1d_runner.py::run_r1d_episode``（旧 SimTaskConfig
    固定任务入口）。该入口已按已批准迁移退出；测试改为驱动**现行生产入口**
    ``scripts/rm65_mpc_v12.py`` 的 R1D 原生固定案例：

        --robot-config   configs/robots/r1d_right.yaml
        --runtime-config configs/robots/r1d_sim_runtime_right.yaml
        --task-config    configs/r1d_v12_fixed_right.yaml

    并读取同一个工件事务发布的 v2 规范产物（``v12_episode.json`` /
    ``v12_episode.npz``）与旧 ``r1d_sim_episode_v1`` 兼容投影
    （``r1d_episode.json`` / ``r1d_episode.npz``）。冻结数值与容差**逐项保留**
    自阶段 3 合同（见 ``_FROZEN_*``）；旧配方到原生有效值的换算证据见
    ``configs/r1d_v12_fixed_right.yaml`` 与任务记录 T/work/S3-investigation.md。

已知冻结差异（不得在本文件放宽或更新）：
    阶段 3 冻结命中步为 209；迁移后同一物理条件下 V12 入口实际首个物理接触
    为 210（B1/B1R/B1R2 已单列：数组在前 213/212 行与旧基点逐位一致，差异从
    尾段接触帧开始）。本文件按原合同保留 209 断言，因此该节点会在该断言处
    失败；原 209 及其下游冻结差异全部单列，不用迁移结果改写常量，也不
    skip/xfail。

右臂案例口径（2026-11-25 B2/WP4 S5 起）：stage3 右臂 runtime 准备姿态与
task mpc 参数已对齐 V12 T7 已验证参数（不改硬安全限、不关安全滤波、不动
V12 冻结值），使该案例在本机（Linux x86_64 / Python FD）真实命中：

- 同物理步拍面接触速度 > 0.3 m/s（V12 ``hit.physical_hit_type == "active"``）；
- ``mpc_done=True``、``failure_reason=None``、``safe_steps == total_steps``；
- 无禁止机身接触、已执行 TCP 速度不越过 runtime 硬限（1.8 m/s）；
- 同 seed/同配置连续 3 次逐位一致（NPZ 全数组 + JSON 确定字段）。

注意：``expected_hit_type: active`` 与冻结数值（如 ``hit.step=209``）是
**Linux x86_64 / Python FD 本机**记录；其它平台不得代填，Windows 原生验证由
S8 pending-native 单独处理。

本测试不做任何 mock 替身：不使用手写挥拍轨迹，不 teleport 球，不修改
接触判定阈值；命中/安全停止只按生产入口的真实产物如实断言。
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
SCENARIO_PATH = ROOT / "configs" / "scenarios" / "r1d_stage3_reachable.yaml"

if str(ROOT) not in sys.path:  # 生产入口模块在 scripts/ 下，按项目约定仅测试侧加路径
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.sim.collision_checks import ForbiddenContactChecker
from src.sim.v12_robot_adapter import build_v12_robot

#: 子进程统一 UTF-8（Windows 默认 cp936 会把中文日志写成 GBK）。
_UTF8_ENV = {
    **os.environ,
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
}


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
    """读取右臂固定案例 scenario（向后兼容入口）。"""
    return _load_scenario_file(SCENARIO_PATH)


def _load_native_config_yaml(task_path: Path) -> dict[str, Any]:
    """读取 V12 原生固定案例任务 YAML（五顶层 overlay schema）。

    Args:
        task_path: ``configs/r1d_v12_fixed_right.yaml`` 路径。

    Returns:
        原生任务配置字典（schema_version/robot_id/overrides/physics/metadata）。

    Raises:
        AssertionError: 顶层键集或必填段缺失/类型不符。
    """
    raw = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), "原生任务配置应为 YAML 映射"
    assert set(raw) == {
        "schema_version",
        "robot_id",
        "overrides",
        "physics",
        "metadata",
    }, f"原生任务配置顶层键集漂移: {sorted(raw)}"
    overrides = raw["overrides"]
    assert isinstance(overrides, dict) and overrides, "overrides 必须为非空映射"
    assert isinstance(raw["physics"], dict), "physics 必须是映射"
    assert isinstance(raw["metadata"], dict), "metadata 必须是映射"
    return raw


def _scenario_argv(scenario: dict[str, Any], output_dir: Path) -> list[str]:
    """构造现行生产入口的 R1D 原生固定案例 argv（不含解释器）。"""
    return [
        "--robot-config",
        str(scenario["profile_path"]),
        "--runtime-config",
        str(scenario["runtime_path"]),
        "--task-config",
        str(scenario["task_path"]),
        "--output",
        str(output_dir),
        "--seed",
        str(scenario["seed"]),
        "--log-level",
        "INFO",
    ]


def _resolve_run_config(argv: list[str]) -> Any:
    """用真实 CLI 解析器 + 配置解析层构造 ``ResolvedV12Config``。

    Args:
        argv: 与子进程生产入口一致的参数（含 --output）。

    Returns:
        解析后的 ``ResolvedV12Config``。

    Raises:
        ValueError: 参数/配置解析失败（与生产入口同一错误路径）。
    """
    import rm65_mpc_v12 as v12

    parser = v12._build_parser()
    args = parser.parse_args(argv)
    explicit = v12._explicit_cli_actions(parser, argv)
    return v12.resolve_v12_config(args, explicit)


# ---------------------------------------------------------------------------
# 生产入口运行与产物读取
# ---------------------------------------------------------------------------


def _run_episode(
    scenario: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]:
    """用现行生产 CLI 跑一个回合，并读回 V12 规范产物与 v1 兼容投影。

    Args:
        scenario: 固定案例（5 个路径/seed 字段）。
        output_dir: 产物目录（V12 事务直接写入该目录，不存在则创建）。

    Returns:
        (v12 payload, {键: v12 数组}, 兼容投影 payload, {键: 兼容投影数组})。
        兼容投影是同一工件事务发布、登记在 ``artifact_commit.json`` 的旧
        ``r1d_sim_episode_v1`` 合同产物，用于原阶段 3 冻结数值/字段语义的
        逐项断言；V12 规范产物用于正式事实与数组。

    Raises:
        AssertionError: 生产入口退出码非 0 或必需产物缺失。
    """
    argv = _scenario_argv(scenario, output_dir)
    command = [sys.executable, str(SCRIPTS_DIR / "rm65_mpc_v12.py"), *argv]
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        env=_UTF8_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "生产入口非零退出："
        f"code={completed.returncode}\n"
        f"stdout(尾部)={completed.stdout[-4000:]}\n"
        f"stderr(尾部)={completed.stderr[-4000:]}"
    )
    json_path = output_dir / "v12_episode.json"
    npz_path = output_dir / "v12_episode.npz"
    compat_json = output_dir / "r1d_episode.json"
    compat_npz = output_dir / "r1d_episode.npz"
    for path in (json_path, npz_path, compat_json, compat_npz):
        assert path.is_file(), f"缺少产物: {path}"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        arrays = {
            key: np.asarray(data[key])
            for key in ("X", "U", "ball_pos", "ball_vel", "time")
        }
    compat_payload = json.loads(compat_json.read_text(encoding="utf-8"))
    with np.load(compat_npz) as data:
        compat_arrays = {
            key: np.asarray(data[key])
            for key in ("X", "U", "ball_pos", "ball_vel", "t")
        }
    return payload, arrays, compat_payload, compat_arrays


# ---------------------------------------------------------------------------
# 断言辅助
# ---------------------------------------------------------------------------


def _assert_arrays_valid(
    payload: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> None:
    """断言 V12 轨迹数组形状/有限性正确（与 nq=14, nu=7 契约一致）。"""
    total_steps = int(payload["episode"]["total_steps"])
    assert total_steps > 0, "回合未执行任何控制步"
    X = arrays["X"]
    U = arrays["U"]
    ball_pos = arrays["ball_pos"]
    ball_vel = arrays["ball_vel"]
    t = arrays["time"]
    assert X.ndim == 2 and X.shape == (total_steps + 1, 14), (
        f"X 形状应为 (N+1, 14)，实际 {X.shape}"
    )
    assert U.ndim == 2 and U.shape == (total_steps, 7), (
        f"U 形状应为 (N, 7)，实际 {U.shape}"
    )
    assert ball_pos.shape == (total_steps + 1, 3), f"ball_pos 形状异常: {ball_pos.shape}"
    assert ball_vel.shape == (total_steps + 1, 3), f"ball_vel 形状异常: {ball_vel.shape}"
    assert t.shape == (total_steps + 1,), f"time 形状异常: {t.shape}"
    for name, arr in (
        ("X", X),
        ("U", U),
        ("ball_pos", ball_pos),
        ("ball_vel", ball_vel),
        ("time", t),
    ):
        assert bool(np.all(np.isfinite(arr))), f"{name} 含非有限值"
    assert float(payload["dt"]) == pytest.approx(0.005, abs=1e-12)
    # 兼容投影数组与规范产物的全回合数组逐位一致（同一执行事实，非第二套积分）
    compat = _CURRENT_COMPAT_ARRAYS
    assert np.array_equal(compat["X"], X), "兼容投影 X 与 v2 规范数组不一致"
    assert np.array_equal(compat["U"], U), "兼容投影 U 与 v2 规范数组不一致"
    assert np.array_equal(compat["ball_pos"], ball_pos), "兼容投影 ball_pos 不一致"
    assert np.array_equal(compat["ball_vel"], ball_vel), "兼容投影 ball_vel 不一致"
    assert np.array_equal(compat["t"], t), "兼容投影 t 与 v2 time 不一致"


# 兼容投影数组由 _assert_artifact_structure 的一次性缓存注入（避免重复读盘）。
_CURRENT_COMPAT_ARRAYS: dict[str, np.ndarray] = {}


# v1 兼容投影（r1d_episode.json）原阶段 3 合同必需字段。
_COMPAT_REQUIRED_TOP_KEYS = frozenset(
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
_COMPAT_REQUIRED_EPISODE_KEYS = frozenset(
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
_COMPAT_REQUIRED_HIT_KEYS = frozenset(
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
_COMPAT_REQUIRED_METRICS_KEYS = frozenset(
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
#: V12 规范产物（v12_episode_v2）必需顶层/子段键（子集断言，允许后续追加）。
_V12_REQUIRED_TOP_KEYS = frozenset(
    {
        "schema",
        "simulation_only",
        "robot_id",
        "joint_names",
        "dt",
        "seed",
        "mode",
        "backend",
        "episode",
        "hit",
        "safety_evidence",
        "execution_outcome",
        "target",
        "workspace_radius",
        "ball_initial",
        "config",
        "artifact_commit_version",
        "generation_id",
    }
)
_V12_REQUIRED_EPISODE_KEYS = frozenset(
    {
        "total_steps",
        "safe_steps",
        "mpc_done",
        "first_plan_ms",
        "wall_time_s",
        "failure_reason",
    }
)
_V12_REQUIRED_HIT_KEYS = frozenset(
    {
        "physical_hit",
        "physical_hit_type",
        "physical_hit_step",
        "legacy_hit_type",
        "contact_events",
    }
)
_V12_REQUIRED_SAFETY_KEYS = frozenset(
    {
        "version",
        "applicability",
        "sampling_complete",
        "executed_physical_steps",
        "observed_forbidden_contact_steps",
        "initial_forbidden_contact",
    }
)
#: 性能计时/存储代字段的**完整 JSON 路径**（不做任何单位后缀通配）。
#: 仅排除真实产物中随进程调度/存储代波动的已知路径：顶层
#: ``generation_id``/``wall_time_s``/``first_plan_ms``/``phase_timings``，以及
#: ``episode.first_plan_ms``/``episode.wall_time_s``。科学配置
#: （如 ``config.cost_config.tube.window_half_ms``）与 ``config.sources``
#: 来源字段一律严格比较，不得按 ``*_ms`` 后缀批量剔除（R2-STD-01）。
#: 注意：``config.output_dir`` 不属于此类计时字段，而是「输出存储位置」，
#: 由 ``_NORMALIZED_OUTPUT_DIR`` 哨兵单独规范化（见下），仍保留键本身。
_NONDETERMINISTIC_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("generation_id",),
        ("wall_time_s",),
        ("first_plan_ms",),
        ("phase_timings",),
        ("episode", "first_plan_ms"),
        ("episode", "wall_time_s"),
    }
)
#: 运行产物写入目录的固定哨兵值；每次 runN 的 artifacts 目录必然不同。
_NORMALIZED_OUTPUT_DIR = "<normalized-output-dir>"


def _normalize_output_location(payload: Any) -> Any:
    """深拷贝 payload，并把 V12 产物的 ``config.output_dir`` 替换为固定哨兵。

    仅规范化运行产物写入目录这一**输出存储位置**字段（每次运行
    ``right_runN/artifacts`` 必然不同），保留键本身。物理/命中/配置决定字段
    （``mpc_config``、``serve_config``、``runtime_overrides``、``sources``、
    ``episode``/``hit``/``metrics`` 等）不在此处触碰，仍由确定性对照严格比较。
    兼容投影 ``r1d_episode.json`` 不含 ``config`` 段，本函数对其无影响。

    Args:
        payload: 读回的 V12 规范产物（JSON 反序列化结果）或兼容投影。

    Returns:
        深拷贝后的结构；仅当输入是映射且含 ``config`` 映射与 ``output_dir``
        键时替换该键的值，其余内容逐位保留。
    """
    normalized = copy.deepcopy(payload)
    if isinstance(normalized, dict):
        config = normalized.get("config")
        if isinstance(config, dict) and "output_dir" in config:
            config["output_dir"] = _NORMALIZED_OUTPUT_DIR
    return normalized


def _strip_nondeterministic(payload: Any) -> Any:
    """规范化输出存储位置并递归剔除性能计时/存储代字段，供确定性对照。"""
    return _strip_nondeterministic_fields(_normalize_output_location(payload))


def _strip_nondeterministic_fields(
    payload: Any,
    *,
    path: tuple[str, ...] = (),
) -> Any:
    """``_strip_nondeterministic`` 的递归实现：仅按已知完整路径剔除计时字段。

    只删除 ``_NONDETERMINISTIC_PATHS`` 精确命中的键，**不按任何单位后缀通配**
    （旧实现 ``key.endswith("_ms")`` 会把 ``config.cost_config.tube.window_half_ms``
    这类科学毫秒配置及以其命名的 ``sources`` 来源键一并剔除，导致配置变化被
    确定性对照掩盖）。列表元素不改变当前键路径。

    Args:
        payload: 任意 JSON 反序列化结构（dict/list/标量）。
        path: 当前节点相对 payload 根的键路径（递归内部使用，列表不追加索引）。

    Returns:
        深拷贝后的结构；仅剔除完整路径精确属于性能计时/存储代字段的键。
    """
    if isinstance(payload, dict):
        return {
            key: _strip_nondeterministic_fields(value, path=path + (key,))
            for key, value in payload.items()
            if path + (key,) not in _NONDETERMINISTIC_PATHS
        }
    if isinstance(payload, list):
        return [_strip_nondeterministic_fields(item, path=path) for item in payload]
    return copy.deepcopy(payload)


def _determinism_probe_payload(*, output_dir: str) -> dict[str, Any]:
    """构造贴近 V12 产物的最小确定性对照样本（不运行真实 episode）。

    Args:
        output_dir: 该次运行的产物写入目录（存储位置，每次运行不同）。

    Returns:
        含 ``config``/``episode``/``hit``/``metrics`` 代表字段、可用于
        规范化与严格对照测试的最小 JSON 结构。
    """
    return {
        "schema": "v12_episode_v2",
        "simulation_only": True,
        "dt": 0.005,
        "seed": 42,
        "config": {
            "output_dir": output_dir,
            "runtime_path": "configs/robots/r1d_sim_runtime_right.yaml",
            "mpc_config": {"total_horizon": 60, "replan_interval": 2},
            "serve_config": {"mode": "fixed", "ball_speed": 9.0},
            "runtime_overrides": {"ctrl": [0.1, 0.2]},
            # 科学配置：``window_half_ms`` 以 ``_ms`` 结尾但属于科学参数，
            # 不得被旧 ``*_ms`` 通配当作性能计时剔除（R2-STD-01）。
            "cost_config": {
                "Q_p": [25000.0, 25000.0, 25000.0],
                "tube": {
                    "window_half_ms": 50.0,
                    "Q_p_tube": 50000.0,
                    "use_softmin_terminal": True,
                },
            },
            # 来源表：前两个来源键价值决定科学配置，变化必须判不等。
            "sources": {
                "dt": "default.yaml",
                "cost.tube.window_half_ms": "r1d_v12_fixed_right.yaml",
                "cost.Q_p": "r1d_v12_fixed_right.yaml",
                "execution.max_steps": "r1d_v12_fixed_right.yaml",
            },
        },
        "episode": {
            "total_steps": 222,
            "safe_steps": 222,
            "mpc_done": True,
            "first_plan_ms": 111.0,
            "wall_time_s": 12.0,
            "failure_reason": None,
        },
        "hit": {"step": 209, "time_s": 1.045, "physical_hit": True},
        "metrics": {"max_tcp_speed": 1.786},
        "generation_id": "probe-generation",
        "first_plan_ms": 111.0,
        "wall_time_s": 12.0,
        "phase_timings": {"total_s": 12.0, "mpc_s": 11.5},
    }


def test_strip_nondeterministic_normalizes_output_dir_only() -> None:
    """同数据仅 ``config.output_dir`` 不同时，确定性对照结果必须相等。"""
    payload_a = _determinism_probe_payload(output_dir="/tmp/right_run1/artifacts")
    payload_b = _determinism_probe_payload(output_dir="/tmp/right_run2/artifacts")
    stripped_a = _strip_nondeterministic(payload_a)
    stripped_b = _strip_nondeterministic(payload_b)
    assert stripped_a == stripped_b, "仅输出存储目录不同不应被判为非确定性"
    # 键必须保留，值替换为固定哨兵；原 payload 不被就地改写。
    assert stripped_a["config"]["output_dir"] == _NORMALIZED_OUTPUT_DIR
    assert payload_a["config"]["output_dir"] == "/tmp/right_run1/artifacts"


@pytest.mark.parametrize(
    ("mutate_path", "other_value"),
    [
        (("episode", "total_steps"), 223),
        (("config", "mpc_config", "total_horizon"), 61),
        (("config", "runtime_path"), "configs/robots/other_runtime.yaml"),
        (("config", "serve_config", "ball_speed"), 9.5),
    ],
    ids=[
        "episode-total-steps",
        "mpc-total-horizon",
        "runtime-path",
        "serve-ball-speed",
    ],
)
def test_strip_nondeterministic_keeps_decision_fields_strict(
    mutate_path: tuple[str, ...], other_value: Any
) -> None:
    """物理/配置决定字段不同时，确定性对照结果必须不相等（不得放宽）。"""
    base = _strip_nondeterministic(
        _determinism_probe_payload(output_dir="/tmp/right_run1/artifacts")
    )
    payload = _determinism_probe_payload(output_dir="/tmp/right_run2/artifacts")
    target: Any = payload
    for key in mutate_path[:-1]:
        target = target[key]
    target[mutate_path[-1]] = other_value
    assert _strip_nondeterministic(payload) != base, (
        f"决定字段 {'.'.join(mutate_path)} 不同时必须判为不确定，不得被规范化掩盖"
    )


def test_strip_nondeterministic_rejects_scientific_ms_config_change() -> None:
    """科学毫秒配置 ``cost_config.tube.window_half_ms`` 50→100 必须判不等。

    回归 R2-STD-01：旧实现按 ``key.endswith("_ms")`` 递归剔除全部 ``*_ms`` 键，
    会把该科学配置当作性能计时丢弃，导致 50→100 的配置变化被确定性对照掩盖。
    新实现只按已知计时完整路径剔除，科学配置键必须保留并严格比较。
    """
    base = _strip_nondeterministic(
        _determinism_probe_payload(output_dir="/tmp/right_run1/artifacts")
    )
    payload = _determinism_probe_payload(output_dir="/tmp/right_run2/artifacts")
    payload["config"]["cost_config"]["tube"]["window_half_ms"] = 100.0
    stripped = _strip_nondeterministic(payload)
    assert stripped != base, "科学配置 tube.window_half_ms 变化不得被规范化掩盖"
    # 键本身必须保留（不得整键剔除），且值按原样参与比较。
    assert stripped["config"]["cost_config"]["tube"]["window_half_ms"] == 100.0, (
        "科学配置 window_half_ms 键必须保留在规范化结果中"
    )


@pytest.mark.parametrize(
    "source_key",
    [
        "cost.tube.window_half_ms",
        "cost.Q_p",
        "execution.max_steps",
    ],
    ids=["tube-window-half-ms", "cost-Qp", "execution-max-steps"],
)
def test_strip_nondeterministic_rejects_config_source_change(source_key: str) -> None:
    """``config.sources`` 来源字段变化必须判不等（来源跨文件变化是科学差异）。

    旧实现按 ``*_ms`` 通配会把 ``cost.tube.window_half_ms`` 这一来源键整体剔除，
    使来源文件变化无从检出；新实现只按已知计时路径剔除，来源表完整保留。
    """
    base = _strip_nondeterministic(
        _determinism_probe_payload(output_dir="/tmp/right_run1/artifacts")
    )
    payload = _determinism_probe_payload(output_dir="/tmp/right_run2/artifacts")
    payload["config"]["sources"][source_key] = "perturbed-source.yaml"
    stripped = _strip_nondeterministic(payload)
    assert stripped != base, (
        f"来源字段 config.sources[{source_key!r}] 变化不得被规范化掩盖"
    )
    assert source_key in stripped["config"]["sources"], "来源表不得被整体剔除"


@pytest.mark.parametrize(
    ("mutate_path", "other_value"),
    [
        (("episode", "first_plan_ms"), 222.2),
        (("episode", "wall_time_s"), 33.0),
        (("phase_timings", "mpc_s"), 33.0),
        (("phase_timings", "total_s"), 33.0),
        (("generation_id",), "other-generation"),
        (("first_plan_ms",), 222.2),
        (("wall_time_s",), 33.0),
    ],
    ids=[
        "episode-first-plan-ms",
        "episode-wall-time-s",
        "phase-timings-mpc-s",
        "phase-timings-total-s",
        "generation-id",
        "top-first-plan-ms",
        "top-wall-time-s",
    ],
)
def test_strip_nondeterministic_ignores_known_timing_paths(
    mutate_path: tuple[str, ...], other_value: Any
) -> None:
    """已知性能计时/存储代路径变化仍判相等（确定性只放宽这些已知路径）。"""
    base = _strip_nondeterministic(
        _determinism_probe_payload(output_dir="/tmp/right_run1/artifacts")
    )
    payload = _determinism_probe_payload(output_dir="/tmp/right_run2/artifacts")
    target: Any = payload
    for key in mutate_path[:-1]:
        target = target[key]
    target[mutate_path[-1]] = other_value
    assert _strip_nondeterministic(payload) == base, (
        f"已知性能计时路径 {'.'.join(mutate_path)} 不应被判为不确定"
    )


def _assert_artifact_structure(
    payload: dict[str, Any],
    compat: dict[str, Any],
    arrays: dict[str, np.ndarray],
    compat_arrays: dict[str, np.ndarray],
    *,
    expected_side: str,
) -> None:
    """断言 V12 规范产物与 v1 兼容投影结构有效且逐字段自洽。

    Args:
        payload: 读回的 ``v12_episode.json``。
        compat: 读回的 ``r1d_episode.json``（旧合同投影）。
        arrays: V12 NPZ 数组。
        compat_arrays: 兼容投影 NPZ 数组。
        expected_side: 期望的机械臂侧（"right"/"left"）。

    Raises:
        AssertionError: 必要字段缺失、两份产物不自洽或侧别不符。
    """
    global _CURRENT_COMPAT_ARRAYS
    _CURRENT_COMPAT_ARRAYS = compat_arrays
    assert _V12_REQUIRED_TOP_KEYS <= set(payload), (
        f"v2 产物缺顶层字段: {sorted(_V12_REQUIRED_TOP_KEYS - set(payload))}"
    )
    assert payload["schema"] == "v12_episode_v2"
    assert int(payload["artifact_commit_version"]) == 1
    assert _V12_REQUIRED_EPISODE_KEYS <= set(payload["episode"]), (
        f"v2 产物 episode 段缺字段: "
        f"{sorted(_V12_REQUIRED_EPISODE_KEYS - set(payload['episode']))}"
    )
    assert _V12_REQUIRED_HIT_KEYS <= set(payload["hit"]), (
        f"v2 产物 hit 段缺字段: "
        f"{sorted(_V12_REQUIRED_HIT_KEYS - set(payload['hit']))}"
    )
    assert _V12_REQUIRED_SAFETY_KEYS <= set(payload["safety_evidence"]), (
        f"v2 产物 safety_evidence 段缺字段: "
        f"{sorted(_V12_REQUIRED_SAFETY_KEYS - set(payload['safety_evidence']))}"
    )

    assert _COMPAT_REQUIRED_TOP_KEYS <= set(compat), (
        "兼容投影缺顶层字段: "
        f"{sorted(_COMPAT_REQUIRED_TOP_KEYS - set(compat))}"
    )
    assert set(compat["input_sha256"]) == {
        "profile_yaml",
        "runtime_yaml",
        "task_yaml",
        "model_template",
    }, f"兼容投影 input_sha256 键集漂移: {sorted(compat['input_sha256'])}"
    missing = _COMPAT_REQUIRED_EPISODE_KEYS - set(compat["episode"])
    assert not missing, f"兼容投影 episode 段缺字段: {sorted(missing)}"
    missing = _COMPAT_REQUIRED_HIT_KEYS - set(compat["hit"])
    assert not missing, f"兼容投影 hit 段缺字段: {sorted(missing)}"
    missing = _COMPAT_REQUIRED_METRICS_KEYS - set(compat["metrics"])
    assert not missing, f"兼容投影 metrics 段缺字段: {sorted(missing)}"
    assert compat["schema"] == "r1d_sim_episode_v1"
    assert compat["side"] == expected_side
    assert compat["simulation_only"] is True
    # 两份产物描述同一执行事实：步数与命中步一致（不引入第二套积分）
    assert int(compat["episode"]["total_steps"]) == int(payload["episode"]["total_steps"])
    assert int(compat["hit"]["step"]) == int(payload["hit"]["physical_hit_step"])


def _assert_no_forbidden_contact(
    config: Any,
    arrays: dict[str, np.ndarray],
) -> int:
    """用 V12 生产装配的 ForbiddenContactChecker 逐帧检查禁止机身接触。

    检查器在独立 MjData 上按臂关节角重建位形（live 环境不受影响），被查对象
    是 v2 产物 NPZ 的 X 逐帧主动臂关节角（R1D nq=14：前 7 维为臂）。

    Args:
        config: 生产入口解析得到的 ``ResolvedV12Config``。
        arrays: V12 NPZ 数组（须含 X）。

    Returns:
        禁止接触对数量（供断言场景保护配置非空）。

    Raises:
        AssertionError: 任一帧出现禁止对接触，或保护对为空。
    """
    bundle = build_v12_robot(config)
    execution = bundle.execution
    scene = execution.scene
    n_arm = int(execution.NQ)
    pairs = tuple(scene.protected_geom_pairs)
    assert len(pairs) > 0, "保护对为空不得冒充机身保护"
    checker = ForbiddenContactChecker.from_env(execution, pairs)
    X = np.asarray(arrays["X"], dtype=np.float64)
    bad_frames = [
        step
        for step in range(X.shape[0])
        if checker.has_contact_at_q(np.asarray(X[step, :n_arm], dtype=np.float64))
    ]
    assert not bad_frames, f"出现禁止机身接触的帧: {bad_frames[:5]}"
    return len(pairs)


# ---------------------------------------------------------------------------
# 1. 固定案例契约
# ---------------------------------------------------------------------------


def test_fixed_scenario_contract() -> None:
    """固定案例冻结正确：schema/seed/期望结果/native 配置与 S5 标定值。

    案例冻结的期望物理结果是 ``active``：右臂 runtime 准备姿态与 task mpc
    参数已按 V12 T7 已验证参数对齐（2026-11-25 S5 标定），该案例在本机
    Linux x86_64 / Python FD 真实命中（见下一测试的冻结数值）。
    旧 SimTaskConfig 命令已退出；本契约改为读取 V12 原生任务配置
    （``configs/r1d_v12_fixed_right.yaml`` 的 overrides/physics/metadata）。

    Raises:
        AssertionError: 案例字段或生产配置与 S5 冻结值不一致。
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
    assert scenario["task_path"].name == "r1d_v12_fixed_right.yaml", (
        "固定案例 task 必须指向 V12 原生固定任务配置（旧 SimTaskConfig 已退休）"
    )

    native = _load_native_config_yaml(scenario["task_path"])
    overrides = native["overrides"]
    assert int(native["schema_version"]) == 1
    assert native["robot_id"] == "unitree_r1d"

    # 固定来球 / 执行上限 / 目标区域（S1/S2 切片语义）
    assert overrides["serve.mode"] == "fixed"
    assert np.allclose(
        np.asarray(overrides["serve.initial_position"], dtype=np.float64),
        [0.3, -0.6, 2.2],
        rtol=0.0,
        atol=0.0,
    )
    assert np.allclose(
        np.asarray(overrides["serve.initial_velocity"], dtype=np.float64),
        [-11.5, -0.3, 4.25],
        rtol=0.0,
        atol=0.0,
    )
    assert int(overrides["execution.max_steps"]) == 900
    assert np.allclose(
        np.asarray(overrides["target.center"], dtype=np.float64),
        [-11.75, -0.9, 1.25],
        rtol=0.0,
        atol=0.0,
    )
    assert float(overrides["target.workspace_radius"]) == pytest.approx(0.80)

    # 冻结 S5 标定值（current geometry + V12 T7 已验证参数对齐，provisional）
    assert int(overrides["mpc.total_horizon"]) == 270, "值应经 ×2 折算后仍为 50000/200"
    assert int(overrides["mpc.fixed_horizon"]) == 260, "S5 标定：fixed_horizon=260"
    assert int(overrides["mpc.replan_interval"]) == 20
    assert int(overrides["mpc.near_threshold"]) == 80
    assert float(overrides["mpc.racket_speed"]) == 3.0, "S5 标定：racket_speed=3.0"
    assert float(overrides["mpc.target_speed"]) == 3.0, "S5 标定：target_speed=3.0"
    assert float(overrides["mpc.normal_weight"]) == 0.0, "S5 标定：normal_weight=0"
    assert overrides["mpc.no_follow_through"] is True, (
        "S5 标定：no_follow_through=true（命中后不驱动随挥，避免安全停止）"
    )
    # 终端基础权重：旧 task cost_config.Q_p/Q_v=50000/200 是直接基底；
    # V12 语义为 ×2 派生，故原生配置必须填半值 25000/100（有效基底不变）。
    assert np.allclose(
        np.asarray(overrides["cost.Q_p"], dtype=np.float64),
        [25000.0, 25000.0, 25000.0],
        rtol=0.0,
        atol=0.0,
    ), "3.11 调参：Q_p 有效基底 50000（原生半值 25000）"
    assert np.allclose(
        np.asarray(overrides["cost.Q_v"], dtype=np.float64),
        [100.0, 100.0, 100.0],
        rtol=0.0,
        atol=0.0,
    ), "3.11 调参：Q_v 有效基底 200（原生半值 100）"
    assert float(overrides["cost.R"]) == pytest.approx(1.0e-4)
    assert overrides["solver.backend"] == "python"
    assert int(overrides["solver.horizon"]) == 80
    assert int(overrides["solver.max_iter"]) == 10
    assert int(overrides["seed"]) == 42

    # 来球几何与固定重力抛物线一致：p0=[0.3,-0.6,2.2]、v0=[-11.5,-0.3,4.25]、
    # g=9.81（纯重力，无空气阻力），t=1.05s 到达 [-11.775,-0.915,1.2547] m。
    p0 = np.asarray(overrides["serve.initial_position"], dtype=np.float64)
    v0 = np.asarray(overrides["serve.initial_velocity"], dtype=np.float64)
    center = np.asarray(overrides["target.center"], dtype=np.float64)
    radius = float(overrides["target.workspace_radius"])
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
    # max_steps（回合步数上限）之内。几何可达性由 target.center/radius 声明
    # 表达；本文件不复制模型 FK 常数或底座世界系常数。
    hit_steps = t_hit / 0.005
    fixed_horizon = int(overrides["mpc.fixed_horizon"])
    total_horizon = int(overrides["mpc.total_horizon"])
    max_steps = int(overrides["execution.max_steps"])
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
#: B2/S6：以下常量逐项保留自阶段 3 合同，不随迁移结果更新（209→210 已知差异）。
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
    """右固定案例（V12 原生入口）：active 命中硬验收 + 三次逐位一致。

    生产调用链真实执行（CLI 解析 → V12 配置解析 → 带球执行/规划环境 →
    MPCController（iLQR/Tube）→ PredictiveSafetyFilter → SimComponent 接触判定
    → artifacts 工件事务写出 v2 + v1 兼容投影），断言：

    - 真实 active 物理命中：``hit.physical_hit_type=="active"``、
      ``hit.physical_hit is True``、兼容投影 active/passive 标志正确；
    - 正常收尾：``failure_reason is None``、``mpc_done is True``、
      ``safe_steps == total_steps``；
    - Linux x86_64 冻结值（原合同逐项保留）：``hit.step==209``、
      ``hit.racket_face_speed``、``hit.p_ee_at_hit`` / ``ball_pos_at_hit`` /
      ``ball_out_speed``（1e-9 或更严）、``total_steps==222``；
    - 硬安全约束：已执行 TCP 速度不越过 runtime 硬限、禁止机身接触 0 帧
      （V12 ``safety_evidence`` 事实 + 独立逐帧检查器）；
    - 同 seed/同配置连续 3 次：v2 数组逐位一致，v2/兼容 JSON 剔除性能计时与
      存储代字段、并把 ``config.output_dir`` 这一输出存储位置规范化为固定哨兵后
      逐字段一致（其余配置决定字段仍严格比较）。

    Args:
        tmp_path: pytest 提供的临时产物目录（不提交任何结果文件）。
    """
    scenario = _load_scenario()
    native = _load_native_config_yaml(scenario["task_path"])
    overrides = native["overrides"]
    max_tcp_limit = 1.8  # runtime 硬限（configs/robots/r1d_sim_runtime_right.yaml）

    runs: list[
        tuple[
            dict[str, Any],
            dict[str, np.ndarray],
            dict[str, Any],
            dict[str, np.ndarray],
        ]
    ] = []
    for index in range(3):
        output_dir = tmp_path / f"right_run{index + 1}" / "artifacts"
        payload, arrays, compat, compat_arrays = _run_episode(
            scenario, output_dir
        )
        _assert_artifact_structure(
            payload,
            compat,
            arrays,
            compat_arrays,
            expected_side="right",
        )
        _assert_arrays_valid(payload, arrays)

        config = _resolve_run_config(_scenario_argv(scenario, output_dir))
        assert payload["robot_id"] == "unitree_r1d"
        assert payload["simulation_only"] is True
        assert payload["mode"] == "torque"
        assert len(payload["joint_names"]) == 7
        assert payload["backend"]["effective"] == "python-fd", (
            "固定案例必须走真实 Python FD iLQR 求解器（非 mock/非 C++ 兼容路径）"
        )
        assert int(payload["seed"]) == scenario["seed"]
        assert payload["execution_outcome"] == "completed"
        assert payload["execution_stop_reason"] is None
        assert int(payload["safety_evidence"]["observed_forbidden_contact_steps"]) == 0
        assert bool(payload["safety_evidence"]["initial_forbidden_contact"]) is False
        assert payload["safety_evidence"]["applicability"] == "applicable"

        hit = payload["hit"]
        episode = payload["episode"]
        compat_hit = compat["hit"]
        compat_metrics = compat["metrics"]

        # ── active 物理命中硬验收：不得写成 miss/被动接触/无接触 ──
        assert hit["physical_hit"] is True, "必须发生真实拍面物理接触"
        assert hit["physical_hit_type"] == scenario["expected_hit_type"] == "active", (
            "右固定案例必须真实主动命中（scenario expected_hit_type=active），"
            f"实际 hit={hit!r}"
        )
        assert compat_hit["type"] == "active"
        assert compat_metrics["active_contact"] is True, "必须发生 active 物理接触"
        assert compat_metrics["passive_contact"] is False, (
            "active 命中不得同时被分类为被动接触"
        )
        # 接触事件与命中步同源（真实接触帧，不是形状断言）
        assert len(hit["contact_events"]) >= 1
        assert int(hit["contact_events"][0]["step"]) == int(hit["physical_hit_step"])
        assert hit["contact_events"][0]["physical_contact"] is True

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
        # 执行上限来自解析后配置（900 只约束主段；规划期限 H=270 独立）
        resolved_max_steps = int(payload["config"]["runtime_overrides"]["max_steps"])
        assert resolved_max_steps == int(overrides["execution.max_steps"]) == 900
        assert int(compat["episode"]["max_steps"]) == resolved_max_steps
        assert int(payload["config"]["mpc_config"]["total_horizon"]) == 270
        assert int(episode["total_steps"]) == _FROZEN_TOTAL_STEPS, (
            f"Linux 冻结总步数应为 {_FROZEN_TOTAL_STEPS}，"
            f"实际 {episode['total_steps']}"
        )
        assert int(compat_metrics["n_mpc_steps"]) == int(episode["total_steps"])

        # ── Linux x86_64 冻结命中时刻/拍速/接触几何（1e-9 或更严）──
        assert int(compat_hit["step"]) == _FROZEN_HIT_STEP, (
            f"Linux 冻结命中步应为 {_FROZEN_HIT_STEP}，实际 {compat_hit['step']}"
        )
        assert abs(float(compat_hit["time_s"]) - _FROZEN_HIT_TIME_S) <= 1e-12, (
            f"Linux 冻结命中时刻应为 {_FROZEN_HIT_TIME_S}s，实际 {compat_hit['time_s']}"
        )
        assert (
            abs(float(compat_hit["racket_face_speed"]) - _FROZEN_RACKET_FACE_SPEED)
            <= 1e-9
        ), (
            "Linux 冻结拍面接触速度应为 "
            f"{_FROZEN_RACKET_FACE_SPEED} m/s，实际 {compat_hit['racket_face_speed']}"
        )
        assert np.allclose(
            np.asarray(compat_hit["p_ee_at_hit"], dtype=np.float64),
            _FROZEN_P_EE_AT_HIT,
            rtol=0.0,
            atol=1e-9,
        ), f"Linux 冻结 p_ee_at_hit 不一致，实际 {compat_hit['p_ee_at_hit']}"
        assert np.allclose(
            np.asarray(compat_hit["ball_pos_at_hit"], dtype=np.float64),
            _FROZEN_BALL_POS_AT_HIT,
            rtol=0.0,
            atol=1e-9,
        ), f"Linux 冻结 ball_pos_at_hit 不一致，实际 {compat_hit['ball_pos_at_hit']}"
        assert abs(
            float(compat_hit["ball_out_speed"]) - _FROZEN_BALL_OUT_SPEED
        ) <= 1e-9, (
            f"Linux 冻结出球速度应为 {_FROZEN_BALL_OUT_SPEED} m/s，"
            f"实际 {compat_hit['ball_out_speed']}"
        )

        # ── 硬安全约束保留：已执行步 TCP 速度不得越过 runtime 硬限 ──
        assert float(compat_metrics["max_tcp_speed"]) <= max_tcp_limit + 1e-9, (
            f"已执行最大 TCP 速度 {compat_metrics['max_tcp_speed']} 越过 runtime "
            f"硬限 {max_tcp_limit} m/s"
        )

        # 禁止机身接触：用 V12 生产装配检查器逐帧复核（真实检查，非形状断言）
        pairs = _assert_no_forbidden_contact(config, arrays)
        assert pairs == 8, f"右生产场景保护对应为 8，实际 {pairs}"
        runs.append((payload, arrays, compat, compat_arrays))

    # ── 同配置 + 同 seed 的确定性：数组逐位 + JSON 确定字段逐字段 ──
    # config.output_dir 是输出存储位置（每次 runN 的 artifacts 目录不同），
    # 由 _strip_nondeterministic 规范化为固定哨兵；其余决定字段不规范化。
    reference_payload = _strip_nondeterministic(runs[0][0])
    reference_compat = _strip_nondeterministic(runs[0][2])
    for payload, _arrays, compat, _compat_arrays in runs[1:]:
        assert _strip_nondeterministic(payload) == reference_payload, (
            "多次重跑 v2 产物（剔除性能计时/generation_id，规范化 "
            "config.output_dir 存储位置）不一致（非确定性）"
        )
        assert _strip_nondeterministic(compat) == reference_compat, (
            "多次重跑兼容投影（剔除 first_plan_ms/wall_time_s）不一致（非确定性）"
        )
    for key in ("X", "U", "ball_pos", "ball_vel", "time"):
        reference = runs[0][1][key]
        for _payload, arrays, _compat, _compat_arrays in runs[1:]:
            assert np.array_equal(reference, arrays[key]), (
                f"多次重跑 v2 轨迹数组 {key} 未逐位一致（非确定性）"
            )


def epilogue_ok(episode: dict[str, Any]) -> bool:
    """判断回合是否按计划收尾（未命中安全停止/未提前失败）。

    Args:
        episode: 回合摘要的 ``episode`` 段。

    Returns:
        True 表示 mpc_done 且 failure_reason 为空。
    """
    return bool(episode["mpc_done"]) and episode["failure_reason"] is None
