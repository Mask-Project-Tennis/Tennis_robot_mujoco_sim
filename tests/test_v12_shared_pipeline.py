"""V12 共享闭环管线测试（Task 5）。

覆盖 brief §5 要求：

* RM65 共享管线冒烟（n=6、X/U 形状、hit_type 集合、不依赖 active）；
* R1D overlay 冒烟（n=7、joint_names 7、球自由关节地址不截断、允许 miss）；
* RM65 输出保真（``__RESULT__``/打印块 + 本平台 T0 基线 NPZ 逐位对照）；
* 场景 JSON 化 mappingproxy 回归（旧 ``run_r1d_episode`` 入口已退休；helper
  唯一现行定义在 ``src.sim.episode.results``：``fixed_scene_params`` 可 JSON
  序列化且 ``fixed_joint_poses`` 键值保留）；
* ``SimComponent`` 接近半径参数化（RM65 缺省 0.033/0.12/0.03；R1D 由
  bundle 球拍给出）；
* 发球 RNG 顺序与机器人分支无关（同 seed 直接重算 == 管线结果）；
* ``MPCConfig`` 未知键早失败。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
# 子进程统一 UTF-8：Windows 默认 cp936 会把中文日志写成 GBK，
# 父进程按 UTF-8 解码时会得到替换字符，导致对旧中文打印块的断言假失败。
_UTF8_ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

pytest.importorskip("mujoco")

import rm65_mpc_v12 as v12

from src.ilqt.components import sim_component as sim_component_module
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim import v12_episode as v12_episode_module

# S6：场景 JSON 化 helper 的唯一现行定义在 episode/results（旧 r1d_runner 的
# 旧阶段 3 副本随旧入口退休删除；兼容 facade v12_episode 仍同对象重导出）。
from src.sim.episode.results import _scene_to_jsonable
from src.sim.v12_episode import run_v12_episode
from src.sim.v12_robot_adapter import build_v12_robot
from src.utils.platform_tag import platform_tag

_R1D_RIGHT_PROFILE = ROOT / "configs" / "robots" / "r1d_right.yaml"
_R1D_RIGHT_RUNTIME = ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
# T0 逐位基线按平台存放：MSVC 与 g++ 的浮点归约顺序不同，
# 同一命令在不同平台会有 1e-6~1e-5 级差异（见 baseline/cross_platform_*.json）。
# 基线 fixture 已随仓库入库（tests/fixtures/t0_baselines/<platform_tag()>/，见该目录
# README.md 与 manifest.json），干净检出即可运行；仅在 fixture 缺当前平台时回退到
# results/ 下的本地产物（results/ 被 gitignore，正常 clone 没有这些文件）。
_T0_FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "t0_baselines"
_T0_FIXTURE_MANIFEST = _T0_FIXTURE_ROOT / "manifest.json"
_T0_FIXTURE_BASELINE_DIR = _T0_FIXTURE_ROOT / platform_tag()
_LEGACY_PLATFORM_BASELINE_DIR = (
    ROOT / "results" / "r1d_v12_parity" / "baseline" / "platforms" / platform_tag()
)
_T0_TORQUE_BASELINE_NAME = "rm65_torque_a.npz"
_T0_POSITION_BASELINE_NAME = "rm65_position_a.npz"
_T0_TORQUE_BASELINE = _T0_FIXTURE_BASELINE_DIR / _T0_TORQUE_BASELINE_NAME
_T0_POSITION_BASELINE = _T0_FIXTURE_BASELINE_DIR / _T0_POSITION_BASELINE_NAME

_RM65_SHORT_ARGV = [
    "--serve-box",
    "--ball-speed", "7",
    "--seed", "42",
    "--no-plot",
    "--horizon", "60",
    "--iter", "2",
    "--near-iters", "2",
    "--first-plan-iters", "2",
    "--near-threshold", "30",
    "--replan-interval", "20",
]


def _parse_and_resolve(argv: list[str]) -> tuple[argparse.Namespace, object]:
    """用真实 CLI 解析器 + T3 解析层构造配置。

    Args:
        argv: 命令行参数（不含程序名）。

    Returns:
        ``(args, ResolvedV12Config)``。
    """
    parser = v12._build_parser()
    args = parser.parse_args(argv)
    explicit = v12._explicit_cli_actions(parser, argv)
    config = v12.resolve_v12_config(args, explicit)
    return args, config


def _assert_arm_shapes(result: object, n: int) -> None:
    """断言 X/U/ball_pos/ball_vel/time 形状与有限性。"""
    x = result.X
    u = result.U
    assert x.shape[1] == 2 * n
    assert u.shape[1] == n
    assert x.shape[0] == u.shape[0] + 1
    assert result.ball_pos.shape[0] == x.shape[0]
    assert result.ball_vel.shape[0] == x.shape[0]
    assert result.time.shape[0] == x.shape[0]
    for arr in (x, u, result.ball_pos, result.ball_vel, result.time):
        assert np.all(np.isfinite(arr))


# ── 1. RM65 共享管线冒烟 ───────────────────────────────────────────────
def test_v12_episode_rm65_smoke() -> None:
    """RM65（n=6）共享管线可跑通，且不依赖命中 active。"""
    _, config = _parse_and_resolve(_RM65_SHORT_ARGV)
    result = run_v12_episode(config)

    assert result.robot_id == "rm65"
    assert result.mode == "torque"
    assert len(result.joint_names) == 6
    assert result.racket_id is None
    _assert_arm_shapes(result, 6)
    assert result.hit_type in {"active", "passive", "miss"}
    # 不要求 active：本测试仅校验形状/字段/失败原因集合
    assert result.metrics["total_steps"] > 0
    assert result.metrics["failure_reason"] in {
        None, "safety_filter_stop", "ball_state_unavailable", "ball_unreachable",
    }
    # RM65 保持 V12 旧接近半径缺省
    proximity = result.metrics["proximity"]
    assert proximity["ball_radius"] == pytest.approx(0.033)
    assert proximity["racket_radius"] == pytest.approx(0.12)
    assert proximity["proximity_margin"] == pytest.approx(0.03)
    assert proximity["ball_near_threshold"] == pytest.approx(0.033 + 0.12 + 0.03)
    # RM65 shoulder_pos 仍取 V12 常量（T0 事实），不是模型派生
    from src.robot.constants import SHOULDER_POS

    assert result.metrics["shoulder_pos_source"] == "cli/scene.shoulder_pos"
    assert np.allclose(
        np.asarray(result.metrics["shoulder_pos"], dtype=np.float64),
        np.asarray(SHOULDER_POS, dtype=np.float64),
        atol=0.0, rtol=0.0,
    )


# ── 2. R1D overlay 冒烟（七维、按名映射、允许 miss）───────────────────
def test_v12_episode_r1d_overlay_smoke(tmp_path: Path) -> None:
    """R1D 右臂 overlay（n=7）进入共享闭环；球自由关节地址不截断。"""
    overrides = v12._parse_task_overrides(
        [
            "mpc.total_horizon=80",
            "mpc.fixed_horizon=40",
            "mpc.first_plan_iters=2",
            "mpc.max_iter_per_plan=2",
            "mpc.near_plan_iters=2",
        ]
    )
    assert overrides is not None
    parser = v12._build_parser()
    argv = [
        "--robot-config", str(_R1D_RIGHT_PROFILE),
        "--seed", "42",
        "--no-plot",
        "--output", str(tmp_path),
    ]
    args = parser.parse_args(argv)
    args.task_overrides = overrides
    explicit = v12._explicit_cli_actions(parser, argv)
    config = v12.resolve_v12_config(args, explicit)

    result = run_v12_episode(config)

    assert result.robot_id == "unitree_r1d"
    assert len(result.joint_names) == 7
    assert all(name.startswith("right_") for name in result.joint_names)
    _assert_arm_shapes(result, 7)
    # 球自由关节地址来自 bundle（R1D 为 qpos 0-6 / qvel 0-5），不得截断为 RM65 布局
    assert result.metrics["ball_qpos_start"] == 0
    assert result.metrics["ball_qvel_start"] == 0
    assert result.hit_type in {"active", "passive", "miss"}
    # R1D 接近半径来自 bundle 球拍档案（blade100 横向半宽 0.123）
    proximity = result.metrics["proximity"]
    assert proximity["racket_radius"] == pytest.approx(0.123)
    assert proximity["ball_near_threshold"] == pytest.approx(
        0.033 + 0.123 + 0.03,
    )
    # 肩点必须是模型事实（right_shoulder_pitch_Link 的 world xpos），
    # 不得再用 target_center 顶替，也不得复用 RM65 常量。
    expected_shoulder = v12_episode_module._model_shoulder_pos(build_v12_robot(config))
    reported = np.asarray(result.metrics["shoulder_pos"], dtype=np.float64)
    assert np.allclose(reported, expected_shoulder, atol=1e-9, rtol=0.0)
    assert result.metrics["shoulder_pos_source"] == (
        "model:right_shoulder_pitch_Link"
    )
    assert not np.allclose(
        reported, np.asarray(config.target_center, dtype=np.float64), atol=1e-6,
    )


# ── 2b. R1D overlay 接受 V12 共享 CLI 旗标且真正进入配置 ────────────────
def test_r1d_overlay_shared_cli_flags_enter_config() -> None:
    """serve-box/ball-speed/no-bounce/position-mode 进入 ResolvedV12Config。"""
    _, torque_cfg = _parse_and_resolve(
        [
            "--robot-config", str(_R1D_RIGHT_PROFILE),
            "--seed", "42",
            "--no-plot",
            "--serve-box",
            "--ball-speed", "7",
            "--no-bounce",
        ]
    )
    assert torque_cfg.robot_id == "unitree_r1d"
    # 缺省仍为 torque；serve-box/ball-speed/no-bounce 必须真正生效
    assert torque_cfg.actuator_mode == "torque"
    assert torque_cfg.mpc_config["is_position_mode"] is False
    assert torque_cfg.serve_config["mode"] == "serve_box"
    assert torque_cfg.serve_config["ball_speed"] == pytest.approx(7.0)
    assert torque_cfg.scene_config["use_bounce"] is False

    _, position_cfg = _parse_and_resolve(
        [
            "--robot-config", str(_R1D_RIGHT_PROFILE),
            "--seed", "42",
            "--no-plot",
            "--position-mode",
        ]
    )
    # 显式 position 优先；R1D 的 kp/kd 由 bundle 从 runtime 参数派生（T3 约定）
    assert position_cfg.actuator_mode == "position"
    assert position_cfg.mpc_config["is_position_mode"] is True


def test_r1d_shared_flags_not_in_rejected_set() -> None:
    """共享旗标不再被 _collect_rejected_rm65_flags 当作 RM65 专属参数。"""
    parser = v12._build_parser()
    argv = [
        "--robot-config", str(_R1D_RIGHT_PROFILE),
        "--runtime-config", str(_R1D_RIGHT_RUNTIME),
        "--serve-box",
        "--ball-speed", "7",
        "--no-bounce",
        "--position-mode",
        "--async-replan",
        "--seed", "42",
    ]
    rejected = v12._collect_rejected_rm65_flags(parser, argv)
    for option in (
        "--serve-box", "--ball-speed", "--no-bounce", "--position-mode",
        "--async-replan",
    ):
        assert option not in rejected


def test_r1d_async_replan_is_shared_capability() -> None:
    """R1D 异步重规划是共享能力（T4/T5 实现），CLI 不得当作 RM65 专属参数拒绝。"""
    assert "async_replan" in v12._R1D_SHARED_FLAGS
    parser = v12._build_parser()
    argv = [
        "--robot-config", str(_R1D_RIGHT_PROFILE),
        "--runtime-config", str(_R1D_RIGHT_RUNTIME),
        "--serve-box",
        "--ball-speed", "7",
        "--async-replan",
        "--seed", "42",
    ]
    assert "--async-replan" not in v12._collect_rejected_rm65_flags(parser, argv)


def test_r1d_overlay_cli_two_modes_write_legacy_artifacts(tmp_path: Path) -> None:
    """R1D overlay CLI 两模式各跑一个短回合并写旧 r1d_sim_episode_v1 产物。"""
    script = SCRIPTS_DIR / "rm65_mpc_v12.py"
    base_argv = [
        "--robot-config", str(_R1D_RIGHT_PROFILE),
        "--seed", "42",
        "--no-plot",
        "--task-overrides", "mpc.total_horizon=80",
        "--task-overrides", "mpc.fixed_horizon=40",
        "--task-overrides", "mpc.first_plan_iters=2",
        "--task-overrides", "mpc.max_iter_per_plan=2",
        "--task-overrides", "mpc.near_plan_iters=2",
    ]
    for mode, extra, expected_nu in (
        ("torque", [], 7),
        ("position", ["--position-mode"], 7),
    ):
        out_dir = tmp_path / f"r1d_{mode}"
        cmd = [
            sys.executable, str(script), *base_argv,
            *extra, "--output", str(out_dir),
        ]
        proc = subprocess.run(
            cmd, cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=False, env=_UTF8_ENV,
        )
        assert proc.returncode == 0, proc.stderr[-4000:]
        assert "__R1D_RESULT__:" in proc.stdout
        payload = json.loads(
            (out_dir / "r1d_episode.json").read_text(encoding="utf-8")
        )
        assert payload["schema"] == "r1d_sim_episode_v1"
        assert payload["mode"] == mode
        assert len(payload["joint_names"]) == 7
        assert payload["hit"]["type"] in {"active", "passive", "miss"}
        assert payload["episode"]["failure_reason"] in {
            None, "safety_filter_stop", "ball_unreachable",
        }
        with np.load(out_dir / "r1d_episode.npz") as npz:
            assert npz["X"].shape[1] == 14
            assert npz["U"].shape[1] == expected_nu
            assert npz["U"].shape[0] == npz["X"].shape[0] - 1


# ── 3. RM65 输出保真 + T0 基线逐位对照 ────────────────────────────────
def _compare_npz_bitwise(left: Path, right: Path) -> None:
    """逐键比较两个轨迹 NPZ（键集合/形状/dtype/数值完全一致）。"""
    with np.load(left) as a, np.load(right) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            assert a[key].shape == b[key].shape, f"{key} 形状不一致"
            assert a[key].dtype == b[key].dtype, f"{key} dtype 不一致"
            assert np.array_equal(a[key], b[key]), f"{key} 数值不一致"


def _sha256_of_file(path: Path) -> str:
    """计算文件的 sha256 十六进制摘要（分块读取，避免整文件进内存）。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_t0_fixture_manifest() -> None:
    """校验 T0 fixture 与 manifest.json 记录的字节数/sha256 完全一致。

    不一致时直接断言失败（不 skip）：fixture 被破坏或被替换时，逐位对照本身已经
    失去意义，必须显式暴露，不能静默跳过。
    """
    manifest_path = _T0_FIXTURE_MANIFEST
    assert manifest_path.is_file(), (
        f"T0 基线 fixture manifest 缺失: {manifest_path}；"
        "fixture 目录存在时必须随附 manifest.json 才能校验完整性"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("schema") == "t0_baselines_fixture_manifest_v1", (
        f"T0 fixture manifest schema 不符: {manifest.get('schema')!r}"
    )
    platform_entry = manifest.get("platforms", {}).get(platform_tag())
    assert platform_entry is not None, (
        f"T0 fixture manifest 未记录当前平台 {platform_tag()}"
    )
    files = platform_entry.get("files", {})
    assert files, f"T0 fixture manifest 平台 {platform_tag()} 未记录任何文件"
    for name, entry in files.items():
        file_path = _T0_FIXTURE_BASELINE_DIR / name
        assert file_path.is_file(), f"T0 fixture 文件缺失: {file_path}"
        actual_bytes = file_path.stat().st_size
        assert actual_bytes == entry["bytes"], (
            f"T0 fixture {name} 字节数与 manifest 不一致: "
            f"实际 {actual_bytes} != manifest {entry['bytes']}"
        )
        actual_sha = _sha256_of_file(file_path)
        assert actual_sha == entry["sha256"], (
            f"T0 fixture {name} sha256 与 manifest 不一致: "
            f"实际 {actual_sha} != manifest {entry['sha256']}"
        )


def _require_t0_baseline(fixture_path: Path) -> Path:
    """返回可用的 T0 基线路径（fixture 优先，其次 results/ 本地产物）。

    Args:
        fixture_path: 期望的 fixture 基线路径（如 ``.../rm65_torque_a.npz``）。

    Returns:
        实际用于逐位比对的基线 NPZ 路径。

    Raises:
        pytest.skip.Exception: 当前平台没有 fixture，且 results/ 中也没有本地产物。
    """
    if _T0_FIXTURE_BASELINE_DIR.is_dir():
        # fixture 目录存在即视为“该平台已入库”：先校验 manifest，再要求目标文件存在，
        # 不允许用 skip 掩盖 fixture 缺失/损坏。
        _verify_t0_fixture_manifest()
        assert fixture_path.is_file(), f"T0 fixture 基线文件缺失: {fixture_path}"
        return fixture_path
    legacy = _LEGACY_PLATFORM_BASELINE_DIR / fixture_path.name
    if legacy.is_file():
        return legacy
    pytest.skip(
        f"T0 基线 fixture 未入库平台 {platform_tag()}，"
        f"且 results/ 下无本地产物: {legacy}"
    )


def _require_t0_cpp_backend() -> None:
    """确认 C++ 后端可用；缺失时显式失败而非静默 skip。

    T0 基线由 C++ 后端生成，本用例是 C++ 专项语义用例：当前工作树未构建
    扩展时属“明确的环境前置失败”，必须报错并给出构建提示（AGENTS.md 与
    MC-30/32 合同），不得用 skip 掩盖；纯 Python 回退用例不受影响。
    也不能用 Python 后端结果与 C++ 基线做逐位比较。
    """
    from src import cpp

    if not cpp.is_available():
        pytest.fail(
            "T0 基线由 C++ 后端生成，当前 C++ 扩展不可用"
            "（src.cpp.iLQR_Core 导入失败；请先在当前工作树执行 "
            "`python setup.py build_ext --inplace`）"
        )
    try:
        from src.cpp.solver_cpp import (
            ILQTSolver as _CppILQTSolver,  # noqa: F401
        )
    except ImportError as exc:  # pragma: no cover - 依赖构建环境
        pytest.fail(
            "T0 基线由 C++ 后端生成，当前 C++ 扩展不可用"
            f"（src.cpp.solver_cpp 导入失败: {exc}；请先在当前工作树执行 "
            "`python setup.py build_ext --inplace`）"
        )


def test_require_t0_cpp_backend_fails_instead_of_skipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C++ 专项前置缺失必须显式失败：禁止 skip 冒充“未运行即通过”。"""
    from src import cpp

    monkeypatch.setattr(cpp, "is_available", lambda: False)
    with pytest.raises(pytest.fail.Exception, match="build_ext"):
        _require_t0_cpp_backend()


@pytest.mark.acceptance
@pytest.mark.slow
def test_rm65_torque_matches_t0_baseline(tmp_path: Path) -> None:
    """T0 基线命令（torque seed42）经新管线复跑后逐位一致。"""
    baseline = _require_t0_baseline(_T0_TORQUE_BASELINE)
    _require_t0_cpp_backend()
    out = tmp_path / "rm65_torque_new.npz"
    out_dir = tmp_path / "rm65_torque_out"
    cmd = [
        sys.executable, str(SCRIPTS_DIR / "rm65_mpc_v12.py"),
        "--serve-box", "--ball-speed", "7", "--seed", "42",
        "--no-plot", "--output", str(out_dir), "--dump-trajectory", str(out),
    ]
    proc = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", check=False, env=_UTF8_ENV,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    stdout = proc.stdout
    # 旧打印块与 __RESULT__ 语义保持不变
    assert "========================================" in stdout
    assert "MPC 总步数:" in stdout
    assert "__RESULT__:" in stdout
    result_line = stdout.split("__RESULT__:", 1)[1].strip().splitlines()[0]
    parsed = dict(part.split("=", 1) for part in result_line.split())
    expected_keys = {
        "pos_error", "vel_error", "min_dist", "ball_near_ms", "tube_ready_ms",
        "max_tcp", "max_qdot", "max_face", "hit_type", "hit_time_error_ms",
        "hit_pos_error", "v_racket_at_hit", "first_plan_ms",
        "ball_out_speed", "ball_out_vy",
    }
    assert expected_keys.issubset(parsed.keys())
    assert out.is_file()
    _compare_npz_bitwise(baseline, out)


@pytest.mark.acceptance
@pytest.mark.slow
def test_rm65_position_matches_t0_baseline(tmp_path: Path) -> None:
    """T0 基线命令（position seed42）经新管线复跑后逐位一致。"""
    baseline = _require_t0_baseline(_T0_POSITION_BASELINE)
    _require_t0_cpp_backend()
    out = tmp_path / "rm65_position_new.npz"
    out_dir = tmp_path / "rm65_position_out"
    cmd = [
        sys.executable, str(SCRIPTS_DIR / "rm65_mpc_v12.py"),
        "--serve-box", "--ball-speed", "7", "--seed", "42",
        "--no-plot", "--position-mode", "--output", str(out_dir),
        "--dump-trajectory", str(out),
    ]
    proc = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", check=False, env=_UTF8_ENV,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert "__RESULT__:" in proc.stdout
    assert out.is_file()
    _compare_npz_bitwise(baseline, out)


# ── 4. 场景 JSON 化 mappingproxy 回归（旧入口已退休，helper 归 results）─
def test_r1d_legacy_scene_params_json_serializable() -> None:
    """R1 回归：fixed_scene_params 可 JSON 序列化且 fixed_joint_poses 保留。"""
    profile = load_robot_profile(_R1D_RIGHT_PROFILE)
    runtime = load_runtime_parameters(_R1D_RIGHT_RUNTIME, profile)
    scene = runtime.scene
    # 构造非空固定关节位姿：T2 用 MappingProxyType 表达只读，
    # dataclasses.asdict 会因 deepcopy 抛 TypeError（T4 报告 R1）。
    scene_with_poses = replace(
        scene,
        fixed_joint_poses={
            "right_shoulder_pitch_joint": 0.123,
            "right_shoulder_roll_joint": -0.25,
        },
    )
    assert type(scene_with_poses.fixed_joint_poses).__name__ == "mappingproxy"

    payload = _scene_to_jsonable(scene_with_poses)
    dumped = json.dumps(payload, ensure_ascii=False)
    assert isinstance(dumped, str)
    # R1D 仿真运行参数的 racket_radius 允许暂缺（T2 未知限值显式 null），
    # 但键必须存在且 JSON 化后为 None/float（不得出现 MappingProxyType）
    assert "racket_radius" in payload
    assert payload["racket_radius"] is None or isinstance(
        payload["racket_radius"], float
    )
    poses = payload["fixed_joint_poses"]
    assert isinstance(poses, dict)
    # 键值必须保留（T2 用 MappingProxyType 表达只读，不得丢失/变成字符串）
    assert poses == {
        "right_shoulder_pitch_joint": pytest.approx(0.123),
        "right_shoulder_roll_joint": pytest.approx(-0.25),
    }
    for key, value in poses.items():
        assert isinstance(key, str)
        assert isinstance(value, float)


# ── 5. SimComponent 接近半径参数化（缺省表达式逐位保留）─────────────
def test_sim_component_proximity_defaults() -> None:
    """RM65 缺省半径与旧硬编码表达式一致；参数化入口存在且新值生效。"""
    import inspect

    sig = inspect.signature(sim_component_module.SimComponent.__init__)
    assert sig.parameters["ball_radius"].default == pytest.approx(0.033)
    assert sig.parameters["racket_radius"].default == pytest.approx(0.12)
    assert sig.parameters["proximity_margin"].default == pytest.approx(0.03)
    # 旧执行判据 dist < 0.033 + 0.12 + 0.03（相加次序不变）
    assert sim_component_module.DEFAULT_BALL_RADIUS == pytest.approx(0.033)
    assert sim_component_module.DEFAULT_RACKET_RADIUS == pytest.approx(0.12)
    assert sim_component_module.DEFAULT_PROXIMITY_MARGIN == pytest.approx(0.03)


# ── 6. 发球 RNG 顺序与机器人分支无关 ─────────────────────────────────
def test_serve_rng_order_robot_independent() -> None:
    """同 seed 下直接按配置重算的发球初态与管线结果完全一致。"""
    from src.tennis.ball import generate_ball_from_serve_box

    _, config = _parse_and_resolve(_RM65_SHORT_ARGV)
    result = run_v12_episode(config)

    scene = dict(config.scene_config)
    serve = dict(config.serve_config)
    shoulder = np.asarray(scene["shoulder_pos"], dtype=np.float64)
    rng = np.random.default_rng(int(config.seed))
    p0, v0, _ = generate_ball_from_serve_box(
        serve_box_center=tuple(float(x) for x in serve["serve_box_center"]),
        serve_box_halfsize=tuple(float(x) for x in serve["serve_box_halfsize"]),
        target_center=np.asarray(config.target_center, dtype=np.float64),
        target_offset=float(config.target_offset),
        shoulder_pos=shoulder,
        workspace_radius=float(config.workspace_radius),
        g=scene.get("ball_gravity"),
        ball_speed=serve.get("ball_speed"),
        speed_range=tuple(float(x) for x in serve["speed_range"]),
        use_bounce=bool(scene.get("use_bounce", True)),
        bounce_restitution=float(scene.get("bounce_restitution", 0.75)),
        rng=rng,
    )
    served = result.metrics["serve"]
    assert np.array_equal(np.asarray(served["p0"]), np.asarray(p0))
    assert np.array_equal(np.asarray(served["v0"]), np.asarray(v0))
    # RM65 的发球框位置/尺寸必须是 V12 常量（T0 逐位不变）
    assert v12_episode_module._resolve_serve_box_center(
        "rm65", serve, np.asarray(config.target_center, dtype=np.float64),
    ) == tuple(float(x) for x in serve["serve_box_center"])
    assert v12_episode_module._resolve_serve_box_halfsize("rm65", serve) == (
        tuple(float(x) for x in serve["serve_box_halfsize"])
    )


# ── 6b. R1D 发球几何：球从 +X 侧沿 -X 飞向目标（朝向 +X）─────────────
def test_r1d_serve_box_geometry_points_along_negative_x() -> None:
    """R1D 发球区旋转 90°：p0.x > target.x、v0.x < 0，目标仍在 target 附近。"""
    from src.tennis.ball import generate_ball_from_serve_box

    _, config = _parse_and_resolve(
        [
            "--robot-config", str(_R1D_RIGHT_PROFILE),
            "--seed", "42",
            "--no-plot",
            "--serve-box",
            "--ball-speed", "7",
        ]
    )
    serve = dict(config.serve_config)
    target = np.asarray(config.target_center, dtype=np.float64)
    box_center = v12_episode_module._resolve_serve_box_center(
        "unitree_r1d", serve, target,
    )
    box_halfsize = v12_episode_module._resolve_serve_box_halfsize(
        "unitree_r1d", serve,
    )
    assert box_center == pytest.approx(
        (target[0] + float(serve["serve_distance"]), target[1], float(serve["serve_height"]))
    )
    # 8m 长轴随来球方向旋转到 Y；RM65 的 X 长轴值不得被原地改写
    assert box_halfsize == pytest.approx((0.1, 4.0, 0.15))
    assert tuple(float(x) for x in serve["serve_box_halfsize"]) == pytest.approx(
        (4.0, 0.1, 0.15)
    )

    bundle = build_v12_robot(config)
    bundle.reset()
    shoulder = v12_episode_module._model_shoulder_pos(bundle)
    rng = np.random.default_rng(int(config.seed))
    p0, v0, p_hit = generate_ball_from_serve_box(
        serve_box_center=box_center,
        serve_box_halfsize=box_halfsize,
        target_center=target,
        target_offset=float(config.target_offset),
        shoulder_pos=shoulder,
        workspace_radius=float(config.workspace_radius),
        g=dict(config.scene_config).get("ball_gravity"),
        ball_speed=serve.get("ball_speed"),
        speed_range=tuple(float(x) for x in serve["speed_range"]),
        use_bounce=bool(dict(config.scene_config).get("use_bounce", True)),
        bounce_restitution=float(dict(config.scene_config).get("bounce_restitution", 0.75)),
        rng=rng,
    )
    p0 = np.asarray(p0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    p_hit = np.asarray(p_hit, dtype=np.float64)
    # 球从 +X 侧出发、沿 -X 飞向目标，而不是沿 -Y 侧向掠过
    assert p0[0] > target[0]
    assert v0[0] < 0.0
    assert abs(v0[0]) > abs(v0[1]), f"R1D 来球应以 -X 为主方向，实得 v0={v0}"
    assert np.linalg.norm(p_hit - target) < 1.0


# ── 7. MPCConfig 未知键早失败 ─────────────────────────────────────────
def test_mpc_config_unknown_key_fails() -> None:
    """``mpc_config`` 出现未知键时在构造控制器前早失败。"""
    _, config = _parse_and_resolve(_RM65_SHORT_ARGV)
    bad_mpc = dict(config.mpc_config)
    bad_mpc["totally_unknown_key"] = 1
    bad_config = replace(config, mpc_config=bad_mpc)

    with pytest.raises(ValueError, match="totally_unknown_key"):
        run_v12_episode(bad_config)


def test_v12_episode_config_type_guard() -> None:
    """run_v12_episode 只接受 ResolvedV12Config。"""
    with pytest.raises(TypeError, match="ResolvedV12Config"):
        run_v12_episode(object())  # type: ignore[arg-type]
