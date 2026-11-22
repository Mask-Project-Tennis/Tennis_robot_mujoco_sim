"""J2b S3 验收：真实 CLI 产物矩阵（A2）、CLI 失败语义（A4）、共享运行目录注入（A6）。

本文件只写测试，不修改实现。所有 CLI 用例都是 ``scripts/tools/joint_tracking_test.py``
的真实子进程，统一使用 ``--backend fake``、``MPLBACKEND=Agg`` 与 ``tmp_path`` 输出根，
不写仓库 ``results/``，不连接真机。A6 通过直接构造 FakeRobot/指标分析器/绘图器并注入
``RunContext`` 来验证共享运行目录语义（不经过 CLI）。真机 R6.2 用例在进程内伪造
``_connect``/``SafetyMonitor``/``RobotAdapter``/``TrackingExperiment``，只验证
“首次运动前持久化运行配置、失败时零运动并断开、成功时 completed”，绝不连接硬件。

覆盖映射：
- ``test_single_cli_save_switch_matrix``：A2（single 八组保存开关）
- ``test_sweep_cli_save_switch_matrix``：A2（sweep 八组保存开关 + 汇总 bode.png）
- ``test_invalid_cli_arguments_exit_nonzero_without_completed``：A4（非法参数）
- ``test_blocked_output_dir_exit_nonzero_without_completed``：A4（输出根不可用）
- ``test_keyboard_interrupt_keeps_manifest_not_completed``：A4（真实子进程 SIGINT）
- ``test_shared_context_two_sweeps_share_single_run_directory``：A6（共享 context 合并）
- ``test_required_artifact_missing_rejects_finish_completed``：A6（未登记汇总产物拒绝完成）
- ``test_r62_real_cli_persists_run_config_before_first_home``：R6.2（首个 home 前 create_run）
- ``test_r62_real_cli_unwritable_output_fails_before_motion``：R6.2（不可写时零运动+断开）
- ``test_r62_real_cli_user_cancel_marks_aborted``：R6.2（取消不遗留伪 completed）
- ``test_r62_real_cli_exception_after_create_run_marks_failed``：R6.2（异常尽力 finish(failed)）
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import scripts.tools.joint_tracking_test as jt
import src.real.safety_monitor as safety_monitor_module
from scripts.tools.test_real_robot import _connect
from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.artifacts import (
    CONFIG_FILE_NAME,
    MANIFEST_FILE_NAME,
    MANIFEST_SCHEMA,
    METRICS_FILE_NAME,
    RunContext,
    build_point_plan_entry,
    create_run,
)
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.parameters import build_sweep_plan
from src.joint_test.plotter import ResultPlotter
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    TrackingResult,
    WaveformType,
)
from src.real.fake_robot import FakeRobot
from src.robot.constants import DT, INIT_Q

WORKTREE_ROOT: Path = Path(__file__).resolve().parents[1]
CLI_SCRIPT: Path = WORKTREE_ROOT / "scripts" / "tools" / "joint_tracking_test.py"

# ── s0-contract 冻结契约常量（§2 运行期输出、§3 点文件命名）──
NPZ_KEYS: frozenset[str] = frozenset({
    "time",
    "q_desired",
    "q_actual",
    "qdot_actual",
    "tracking_error",
    "wall_time",
    "dt",
    "joint_idx",
    "waveform",
    "frequency_hz",
    "amplitude_rad",
    "backend",
})
CSV_HEADER: tuple[str, ...] = (
    "time_s",
    "q_desired_rad",
    "q_actual_rad",
    "qdot_actual_rad",
    "tracking_error_rad",
    "wall_time_s",
)
POINT_NPZ: str = "tracking.npz"
POINT_CSV: str = "tracking.csv"
POINT_PNG: str = "tracking.png"
SWEEP_PNG: str = "bode.png"

# ── 短时序固定参数（保证测试快，同时覆盖八组开关）──
JOINT_IDX: int = 2
DURATION_S: float = 0.2
AMPLITUDE_RAD: float = 0.1
SINGLE_FREQ_HZ: float = 1.0
SWEEP_FREQS: tuple[float, ...] = (1.0, 2.0)
EXPECTED_SAMPLES: int = int(DURATION_S / DT)

SAVE_COMBOS: list[tuple[bool, bool, bool]] = list(
    itertools.product([True, False], repeat=3)
)
SAVE_COMBO_IDS: list[str] = [
    f"npz={int(save_npz)}-csv={int(save_csv)}-png={int(save_png)}"
    for save_npz, save_csv, save_png in SAVE_COMBOS
]

DEFAULT_OUTPUT_OPTIONS: dict[str, bool] = {
    "save_npz": True,
    "save_csv": False,
    "save_png": True,
    "print_metrics": True,
    "realtime_plot": False,
}


# ── CLI 子进程工具 ──


def _cli_environment() -> dict[str, str]:
    """构造 CLI 子进程环境：强制无头 matplotlib 后端。"""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env.setdefault("MUJOCO_GL", "egl")
    return env


def _run_cli(
    args: Sequence[str],
    *,
    timeout_s: float = 240.0,
) -> subprocess.CompletedProcess[str]:
    """运行真实 CLI 子进程（cwd 固定为工作树根，输出根由 tmp_path 提供）。"""
    return subprocess.run(
        [sys.executable, str(CLI_SCRIPT), *args],
        cwd=str(WORKTREE_ROOT),
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def _save_flags(save_npz: bool, save_csv: bool, save_png: bool) -> list[str]:
    """把三组保存开关翻译为 CLI 参数（False 显式关闭，避免依赖默认值）。"""
    flags: list[str] = []
    if not save_npz:
        flags.append("--no-save-npz")
    if save_csv:
        flags.append("--save-csv")
    if not save_png:
        flags.append("--no-save-png")
    return flags


def _manifest_run_dirs(output_root: Path) -> list[Path]:
    """枚举输出根下所有运行目录（以是否含 manifest.json 判定）。"""
    if not output_root.is_dir():
        return []
    return sorted({path.parent for path in output_root.rglob(MANIFEST_FILE_NAME)})


def _single_run_dir(output_root: Path) -> Path:
    """断言输出根下恰好一个运行目录并返回。"""
    run_dirs = _manifest_run_dirs(output_root)
    assert len(run_dirs) == 1, (
        f"期望输出根下恰好 1 个运行目录，实际 {len(run_dirs)} 个："
        f"{[str(path) for path in run_dirs]}"
    )
    return run_dirs[0]


def _manifest_statuses(output_root: Path) -> list[str]:
    """读取输出根下所有运行清单的 status（用于断言不出现伪完成）。"""
    statuses: list[str] = []
    for run_dir in _manifest_run_dirs(output_root):
        manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
        statuses.append(str(manifest.get("status")))
    return statuses


def _load_json(path: Path) -> Any:
    """读取严格 JSON 文件。"""
    assert path.is_file(), f"JSON 文件不存在: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# ── 文件内容断言工具（检查内容而非仅仅存在）──


def _assert_png_magic(path: Path) -> None:
    """检查 PNG 文件头 magic。"""
    assert path.is_file(), f"PNG 不存在: {path}"
    with path.open("rb") as handle:
        header = handle.read(8)
    assert header.startswith(b"\x89PNG"), f"不是 PNG 文件: {path} header={header!r}"


def _assert_npz_content(
    path: Path,
    *,
    joint_idx: int,
    frequency_hz: float,
    expected_samples: int = EXPECTED_SAMPLES,
) -> None:
    """检查 NPZ 键集合、数组长度一致性、形状与元数据。"""
    assert path.is_file(), f"NPZ 不存在: {path}"
    with np.load(path) as loaded:
        keys = set(loaded.files)
        assert keys == set(NPZ_KEYS), (
            f"NPZ 键集合不符：缺少 {sorted(set(NPZ_KEYS) - keys)}，"
            f"多出 {sorted(keys - set(NPZ_KEYS))}"
        )
        time_arr = np.asarray(loaded["time"])
        n_samples = int(time_arr.shape[0])
        assert n_samples == expected_samples, (
            f"NPZ 样本数 {n_samples} != 期望 {expected_samples}"
        )
        for name in ("time", "tracking_error", "wall_time"):
            assert np.asarray(loaded[name]).shape == (n_samples,), (
                f"NPZ 数组 {name} 长度与 time 不一致"
            )
        for name in ("q_desired", "q_actual", "qdot_actual"):
            assert np.asarray(loaded[name]).shape == (n_samples, 6), (
                f"NPZ 数组 {name} 形状不是 ({n_samples}, 6)"
            )
        assert np.all(np.diff(time_arr) > 0.0), "NPZ time 不是严格单调递增"
        assert float(np.asarray(loaded["dt"]).item()) == pytest.approx(DT)
        assert int(np.asarray(loaded["joint_idx"]).item()) == joint_idx
        assert str(np.asarray(loaded["waveform"]).item()) == "sine"
        assert float(np.asarray(loaded["frequency_hz"]).item()) == pytest.approx(
            frequency_hz
        )
        assert float(np.asarray(loaded["amplitude_rad"]).item()) == pytest.approx(
            AMPLITUDE_RAD
        )
        assert str(np.asarray(loaded["backend"]).item()) == "fake"


def _assert_csv_content(
    path: Path,
    *,
    expected_rows: int = EXPECTED_SAMPLES,
) -> None:
    """检查 CSV 表头、数据行数与 time 列单调性。"""
    assert path.is_file(), f"CSV 不存在: {path}"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows, "CSV 为空（缺少表头）"
    assert tuple(rows[0]) == CSV_HEADER, f"CSV 表头不符: {rows[0]}"
    data_rows = rows[1:]
    assert len(data_rows) == expected_rows, (
        f"CSV 数据行数 {len(data_rows)} != 期望 {expected_rows}"
    )
    for row in data_rows:
        assert len(row) == len(CSV_HEADER), f"CSV 行列数不符: {row}"
    times = [float(row[0]) for row in data_rows]
    assert all(
        later > earlier for earlier, later in itertools.pairwise(times)
    ), "CSV time_s 列不是严格单调递增"


def _expected_point_files(
    *,
    point_id: str,
    save_npz: bool,
    save_csv: bool,
    save_png: bool,
) -> dict[str, str]:
    """按保存开关给出点在清单中的 relative_files 期望映射。"""
    files: dict[str, str] = {"metrics": f"points/{point_id}/{METRICS_FILE_NAME}"}
    if save_npz:
        files["npz"] = f"points/{point_id}/{POINT_NPZ}"
    if save_csv:
        files["csv"] = f"points/{point_id}/{POINT_CSV}"
    if save_png:
        files["png"] = f"points/{point_id}/{POINT_PNG}"
    return files


def _assert_point_artifacts(
    run_dir: Path,
    point: Mapping[str, Any],
    *,
    save_npz: bool,
    save_csv: bool,
    save_png: bool,
    joint_idx: int,
    frequency_hz: float,
) -> None:
    """核对单个点的清单登记、目录内容与文件内容。"""
    point_id = str(point["id"])
    expected = _expected_point_files(
        point_id=point_id,
        save_npz=save_npz,
        save_csv=save_csv,
        save_png=save_png,
    )
    assert dict(point["relative_files"]) == expected, (
        f"点 {point_id} relative_files 与保存开关不一致: "
        f"{point['relative_files']} != {expected}"
    )
    point_dir = run_dir / "points" / point_id
    assert point_dir.is_dir(), f"点目录不存在: {point_dir}"
    expected_names = {METRICS_FILE_NAME}
    if save_npz:
        expected_names.add(POINT_NPZ)
    if save_csv:
        expected_names.add(POINT_CSV)
    if save_png:
        expected_names.add(POINT_PNG)
    actual_names = {path.name for path in point_dir.iterdir() if path.is_file()}
    assert actual_names == expected_names, (
        f"点 {point_id} 目录内容与保存开关不一致: "
        f"实际 {sorted(actual_names)} 期望 {sorted(expected_names)}"
    )
    assert (run_dir / expected["metrics"]).is_file()
    if save_npz:
        _assert_npz_content(
            run_dir / expected["npz"],
            joint_idx=joint_idx,
            frequency_hz=frequency_hz,
        )
    if save_csv:
        _assert_csv_content(run_dir / expected["csv"])
    if save_png:
        _assert_png_magic(run_dir / expected["png"])


# ── A2：single 八组保存开关 ──


@pytest.mark.parametrize(
    "save_npz, save_csv, save_png",
    SAVE_COMBOS,
    ids=SAVE_COMBO_IDS,
)
def test_single_cli_save_switch_matrix(
    tmp_path: Path,
    save_npz: bool,
    save_csv: bool,
    save_png: bool,
) -> None:
    """A2：single 模式八组保存开关下，运行目录与点文件内容符合契约。"""
    output_root = tmp_path / "runs"
    proc = _run_cli([
        "--backend", "fake", "--no-plot",
        "--waveform", "sine",
        "--joint", str(JOINT_IDX),
        "--freq", str(SINGLE_FREQ_HZ),
        "--amplitude", str(AMPLITUDE_RAD),
        "--duration", str(DURATION_S),
        "--output-dir", str(output_root),
        *_save_flags(save_npz, save_csv, save_png),
    ])
    assert proc.returncode == 0, (
        f"CLI 退出码 {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    run_dir = _single_run_dir(output_root)
    config = _load_json(run_dir / CONFIG_FILE_NAME)
    assert config["run_mode"] == "single"
    assert config["output_options"] == {
        **DEFAULT_OUTPUT_OPTIONS,
        "save_npz": save_npz,
        "save_csv": save_csv,
        "save_png": save_png,
    }
    plan = config["plan"]
    assert isinstance(plan, list) and len(plan) == 1, f"计划长度应为 1: {plan}"
    entry = plan[0]
    effective = entry["effective_config"]
    assert effective["waveform"] == "sine"
    assert effective["joint_idx"] == JOINT_IDX
    assert effective["frequency_hz"] == pytest.approx(SINGLE_FREQ_HZ)
    assert effective["amplitude_rad"] == pytest.approx(AMPLITUDE_RAD)
    assert effective["duration_s"] == pytest.approx(DURATION_S)
    # 未显式 --offset 时 CLI 偏置取 base_q[joint]（既有语义，见 _resolve_offset）
    assert effective["offset_rad"] == pytest.approx(float(INIT_Q[JOINT_IDX]))
    assert effective["end_frequency_hz"] is None
    assert effective["step_target_rad"] is None
    assert entry["backend"] == "fake"
    assert entry["dt"] == pytest.approx(DT)
    assert entry["speed_ratio"] == pytest.approx(1.0)

    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    assert manifest["schema"] == MANIFEST_SCHEMA
    assert manifest["status"] == "completed"
    points = manifest["points"]
    assert isinstance(points, list) and len(points) == 1
    point = points[0]
    assert point["id"] == "000001"
    assert point["status"] == "completed"
    assert point["sweep_id"] is None
    _assert_point_artifacts(
        run_dir,
        point,
        save_npz=save_npz,
        save_csv=save_csv,
        save_png=save_png,
        joint_idx=JOINT_IDX,
        frequency_hz=SINGLE_FREQ_HZ,
    )
    # 全关保存时仍须存在运行级清单与配置快照（A3 的轻量元数据要求）
    assert (run_dir / MANIFEST_FILE_NAME).is_file()
    assert (run_dir / CONFIG_FILE_NAME).is_file()


# ── A2：sweep 八组保存开关 ──


@pytest.mark.parametrize(
    "save_npz, save_csv, save_png",
    SAVE_COMBOS,
    ids=SAVE_COMBO_IDS,
)
def test_sweep_cli_save_switch_matrix(
    tmp_path: Path,
    save_npz: bool,
    save_csv: bool,
    save_png: bool,
) -> None:
    """A2：sweep 模式八组保存开关下，点文件与 sweep 级 bode.png 登记正确。"""
    output_root = tmp_path / "runs"
    proc = _run_cli([
        "--backend", "fake", "--no-plot", "--sweep",
        "--sweep-freqs", ",".join(str(freq) for freq in SWEEP_FREQS),
        "--joint", str(JOINT_IDX),
        "--amplitude", str(AMPLITUDE_RAD),
        "--duration", str(DURATION_S),
        "--output-dir", str(output_root),
        *_save_flags(save_npz, save_csv, save_png),
    ])
    assert proc.returncode == 0, (
        f"CLI 退出码 {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    run_dir = _single_run_dir(output_root)
    config = _load_json(run_dir / CONFIG_FILE_NAME)
    assert config["run_mode"] == "sweep"
    assert config["output_options"] == {
        **DEFAULT_OUTPUT_OPTIONS,
        "save_npz": save_npz,
        "save_csv": save_csv,
        "save_png": save_png,
    }
    plan = config["plan"]
    assert isinstance(plan, list) and len(plan) == len(SWEEP_FREQS)
    planned_freqs = [
        float(entry["effective_config"]["frequency_hz"]) for entry in plan
    ]
    assert planned_freqs == pytest.approx(list(SWEEP_FREQS))

    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    assert manifest["schema"] == MANIFEST_SCHEMA
    assert manifest["status"] == "completed"
    points = manifest["points"]
    assert isinstance(points, list) and len(points) == len(SWEEP_FREQS)
    assert [point["id"] for point in points] == [
        f"{index + 1:06d}" for index in range(len(SWEEP_FREQS))
    ]
    for point, frequency_hz in zip(points, SWEEP_FREQS, strict=True):
        assert point["status"] == "completed"
        assert point["sweep_id"] == "000001"
        _assert_point_artifacts(
            run_dir,
            point,
            save_npz=save_npz,
            save_csv=save_csv,
            save_png=save_png,
            joint_idx=JOINT_IDX,
            frequency_hz=frequency_hz,
        )

    sweeps = manifest["sweeps"]
    assert isinstance(sweeps, list) and len(sweeps) == 1
    assert sweeps[0]["id"] == "000001"
    assert sweeps[0]["joint_idx"] == JOINT_IDX
    assert sweeps[0]["relative_dir"] == "sweeps/000001"

    sweep_dir = run_dir / "sweeps" / "000001"
    bode_path = sweep_dir / SWEEP_PNG
    bode_artifacts = [
        item for item in manifest["artifacts"] if item["name"] == "bode"
    ]
    if save_png:
        _assert_png_magic(bode_path)
        assert {path.name for path in sweep_dir.iterdir()} == {SWEEP_PNG}
        assert len(bode_artifacts) == 1, "save_png=True 时 bode 产物应恰好登记一次"
        artifact = bode_artifacts[0]
        assert artifact["relative_path"] == "sweeps/000001/bode.png"
        assert artifact["sweep_id"] == "000001"
        assert (run_dir / artifact["relative_path"]).is_file()
    else:
        assert not bode_path.exists(), "save_png=False 时不得写 sweep 级 bode.png"
        assert bode_artifacts == [], "save_png=False 时不得登记 bode 产物"


# ── A4：CLI 失败语义（非法参数 / 输出根不可用 / 真实 SIGINT）──


def test_invalid_cli_arguments_exit_nonzero_without_completed(
    tmp_path: Path,
) -> None:
    """A4：非法参数（时长过短 / 关节越界）非零退出，且不产生 completed 运行。"""
    output_root = tmp_path / "runs"
    cases: list[list[str]] = [
        # 时长过短：resolve_waveform_config 在运动前拒绝（样本数 < 2）
        [
            "--backend", "fake", "--no-plot",
            "--waveform", "sine", "--joint", str(JOINT_IDX),
            "--freq", str(SINGLE_FREQ_HZ),
            "--duration", "0.001",
            "--output-dir", str(output_root),
        ],
        # 关节越界：argparse 取值校验拒绝
        [
            "--backend", "fake", "--no-plot",
            "--joint", "99", "--freq", str(SINGLE_FREQ_HZ),
            "--duration", str(DURATION_S),
            "--output-dir", str(output_root),
        ],
    ]
    for args in cases:
        proc = _run_cli(args)
        assert proc.returncode != 0, (
            f"非法参数未被拒绝（退出码 0）: {args}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    assert "completed" not in _manifest_statuses(output_root), (
        "非法参数调用出现了 completed 运行，疑似错误被伪装成功"
    )


def test_blocked_output_dir_exit_nonzero_without_completed(
    tmp_path: Path,
) -> None:
    """A4：输出根被普通文件占位（无法建目录）时非零退出，且不伪装 completed。"""
    blocked = tmp_path / "blocked_output"
    blocked.write_text("普通文件占位，不能作为输出根目录", encoding="utf-8")
    proc = _run_cli([
        "--backend", "fake", "--no-plot",
        "--waveform", "sine", "--joint", str(JOINT_IDX),
        "--freq", str(SINGLE_FREQ_HZ),
        "--amplitude", str(AMPLITUDE_RAD),
        "--duration", str(DURATION_S),
        "--output-dir", str(blocked),
    ])
    assert proc.returncode != 0, (
        f"输出根不可用时 CLI 却成功退出\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "completed" not in _manifest_statuses(tmp_path), (
        "输出根不可用时出现了 completed 运行"
    )


def _wait_for_first_manifest(
    output_root: Path,
    process: subprocess.Popen[str],
    *,
    timeout_s: float,
) -> Path | None:
    """等待 CLI 子进程创建运行目录；进程提前退出或超时返回 None。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return None
        run_dirs = _manifest_run_dirs(output_root)
        if run_dirs:
            return run_dirs[0]
        time.sleep(0.02)
    return None


def test_keyboard_interrupt_keeps_manifest_not_completed(tmp_path: Path) -> None:
    """A4：真实子进程收到 SIGINT 后保留运行目录，清单标 aborted 而非 completed。"""
    output_root = tmp_path / "runs"
    process = subprocess.Popen(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend", "fake", "--no-plot",
            "--waveform", "sine",
            "--joint", str(JOINT_IDX),
            "--freq", str(SINGLE_FREQ_HZ),
            "--amplitude", str(AMPLITUDE_RAD),
            # 慢放把运行拉长到约 4 s，保证 SIGINT 落在运动循环内
            "--duration", "2.0",
            "--speed", "0.5",
            "--output-dir", str(output_root),
        ],
        cwd=str(WORKTREE_ROOT),
        env=_cli_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout = ""
    stderr = ""
    try:
        run_dir = _wait_for_first_manifest(output_root, process, timeout_s=60.0)
        assert run_dir is not None, (
            "CLI 在超时内未创建运行目录（运行目录/运行上下文语义未就绪）"
        )
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=180.0)
    finally:
        if process.poll() is None:
            process.kill()
            stdout, stderr = process.communicate()

    assert process.returncode != 0, (
        f"SIGINT 后 CLI 仍以 0 退出（中断被吞掉）\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )
    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    assert manifest["status"] != "completed", (
        "KeyboardInterrupt 后清单不得标记 completed（合同要求 aborted）"
    )
    assert manifest["status"] == "aborted", (
        f"合同 §5 要求中断运行标记 aborted，实际 {manifest['status']!r}"
    )


# ── A6：注入共享 RunContext ──


def _plan_entries(
    joint_idx: int,
    frequencies_hz: Sequence[float],
) -> list[dict[str, Any]]:
    """按 sweep 计划构造与 create_run 声明一致的完整点计划。"""
    configs = build_sweep_plan(
        joint_idx=joint_idx,
        frequencies_hz=list(frequencies_hz),
        amplitude_rad=AMPLITUDE_RAD,
        waveform=WaveformType.SINE,
        duration_s=DURATION_S,
        # 与 run_sweep(offset_rad=None) 的既有默认一致：偏置取 base_q[joint]
        offset_rad=float(INIT_Q[joint_idx]),
        dt=DT,
    )
    return [
        build_point_plan_entry(config, BackendType.FAKE, DT, 1.0)
        for config in configs
    ]


def _run_metadata(
    *,
    mode: str,
    plan: Sequence[Mapping[str, Any]],
    analysis_config: AnalysisConfig,
    output_options: Mapping[str, bool] | None = None,
    required_artifacts: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """构造 create_run 运行级元数据（注入 context 时由调用者负责）。"""
    metadata: dict[str, Any] = {
        "mode": mode,
        "plan": [dict(entry) for entry in plan],
        "output_options": (
            dict(output_options)
            if output_options is not None
            else dict(DEFAULT_OUTPUT_OPTIONS)
        ),
        "base_q": [float(value) for value in INIT_Q],
        "analysis_config": asdict(analysis_config),
    }
    if required_artifacts is not None:
        metadata["required_artifacts"] = [dict(item) for item in required_artifacts]
    return metadata


def _build_injected_experiment(
    *,
    run_root: Path,
    plotter_dir: Path,
    metadata: Mapping[str, Any],
    analysis_config: AnalysisConfig,
) -> tuple[TrackingExperiment, RunContext, MetricsAnalyzer]:
    """构造注入共享 RunContext 的 FakeRobot 实验（不经过 CLI）。"""
    run_context = create_run(run_root, metadata)
    analyzer = MetricsAnalyzer(config=analysis_config)
    plotter = ResultPlotter(plotter_dir)
    adapter = RobotAdapter(
        FakeRobot(INIT_Q.copy(), dt=DT),
        BackendType.FAKE,
    )
    experiment = TrackingExperiment(
        adapter,
        analyzer,
        plotter,
        DT,
        INIT_Q,
        speed_ratio=1.0,
        backend=BackendType.FAKE,
        run_context=run_context,
    )
    return experiment, run_context, analyzer


def test_shared_context_two_sweeps_share_single_run_directory(
    tmp_path: Path,
) -> None:
    """A6：注入同一 RunContext 连跑两个 sweep，全部点合并进一份运行目录。"""
    # 自定义分析配置（不同于默认 YAML），用于验证逐点与运行级落盘准确
    analysis_config = replace(
        AnalysisConfig.from_yaml(),
        sine_min_cycles=4.0,
        sine_min_samples=40,
    )
    plan = _plan_entries(2, SWEEP_FREQS) + _plan_entries(3, SWEEP_FREQS)
    run_root = tmp_path / "run_root"
    experiment, run_context, analyzer = _build_injected_experiment(
        run_root=run_root,
        plotter_dir=tmp_path / "plots",
        metadata=_run_metadata(
            mode="batch",
            plan=plan,
            analysis_config=analysis_config,
            # 两轮 sweep 都在 save_png=True 下真实运行；共享 context 的
            # required_artifacts 必须在运动前冻结声明（R6-06/A02）。
            required_artifacts=[
                {"name": "results_csv", "sweep_index": None},
                {"name": "bode", "sweep_index": 1},
                {"name": "bode", "sweep_index": 2},
            ],
        ),
        analysis_config=analysis_config,
    )

    for joint_idx in (2, 3):
        experiment.run_sweep(
            joint_idx=joint_idx,
            frequencies_hz=list(SWEEP_FREQS),
            amplitude_rad=AMPLITUDE_RAD,
            waveform=WaveformType.SINE,
            duration_s=DURATION_S,
            save_npz=True,
            save_csv=False,
            save_png=True,
            # 与运行声明（DEFAULT_OUTPUT_OPTIONS）一致：R1 起注入/共享 context
            # 在逐点运动前校验实际输出开关，不一致会被拒绝。
            print_metrics=True,
        )

    # 一份运行目录、一份 manifest、一份 config.json
    run_dirs = sorted(path for path in run_root.iterdir() if path.is_dir())
    assert run_dirs == [run_context.path], (
        f"共享 context 应只有一个运行目录，实际 {[str(path) for path in run_dirs]}"
    )
    assert len(list(run_root.rglob(MANIFEST_FILE_NAME))) == 1
    assert len(list(run_root.rglob(CONFIG_FILE_NAME))) == 1
    # 注入 context 时由调用者负责 finish，实验不得提前完成
    assert run_context.status == "running"

    manifest = _load_json(run_context.path / MANIFEST_FILE_NAME)
    config = _load_json(run_context.path / CONFIG_FILE_NAME)
    points = manifest["points"]
    sweeps = manifest["sweeps"]
    assert isinstance(points, list) and len(points) == len(plan)
    assert isinstance(sweeps, list) and len(sweeps) == 2
    assert [point["sweep_id"] for point in points] == [
        "000001",
        "000001",
        "000002",
        "000002",
    ]
    assert all(point["status"] == "completed" for point in points)
    expected_analysis = asdict(analysis_config)
    assert config["analysis_config"] == expected_analysis, "运行级分析配置落盘不准确"
    for point in points:
        assert point["analysis_config"] == expected_analysis, (
            f"点 {point['id']} 分析配置未来自注入的 AnalysisConfig"
        )
        for relative_path in point["relative_files"].values():
            assert (run_context.path / relative_path).is_file(), (
                f"点 {point['id']} 登记文件不存在: {relative_path}"
            )
    assert analyzer.config == analysis_config
    # 两轮 sweep 的 bode.png 均登记为 sweep 级产物
    bode_artifacts = [
        item for item in manifest["artifacts"] if item["name"] == "bode"
    ]
    assert {item["sweep_id"] for item in bode_artifacts} == {"000001", "000002"}
    for item in bode_artifacts:
        assert (run_context.path / item["relative_path"]).is_file()


def test_required_artifact_missing_rejects_finish_completed(tmp_path: Path) -> None:
    """A6：required_artifacts 声明的汇总产物未登记时，finish(completed) 拒绝。"""
    analysis_config = AnalysisConfig.from_yaml()
    plan = _plan_entries(JOINT_IDX, SWEEP_FREQS)
    metadata = _run_metadata(
        mode="sweep",
        plan=plan,
        analysis_config=analysis_config,
        output_options={
            "save_npz": False,
            "save_csv": False,
            "save_png": False,
            "print_metrics": False,
            "realtime_plot": False,
        },
        required_artifacts=[{"name": "bode", "sweep_index": 1}],
    )
    experiment, run_context, _ = _build_injected_experiment(
        run_root=tmp_path / "run_root",
        plotter_dir=tmp_path / "plots",
        metadata=metadata,
        analysis_config=analysis_config,
    )
    # save_png=False 时不写 bode.png、也不登记 bode 产物
    experiment.run_sweep(
        joint_idx=JOINT_IDX,
        frequencies_hz=list(SWEEP_FREQS),
        amplitude_rad=AMPLITUDE_RAD,
        waveform=WaveformType.SINE,
        duration_s=DURATION_S,
        save_npz=False,
        save_csv=False,
        save_png=False,
    )
    assert run_context.status == "running"
    with pytest.raises(ValueError, match="未登记"):
        run_context.finish(status="completed")
    # 拒绝完成不得改变运行状态
    assert run_context.status == "running"


# ── R6.2：真机单次 CLI 必须先持久化运行配置再运动（全 mock，不连硬件） ──


class _R62CLIRecorder:
    """R6.2 进程内 CLI 替身调用记录器。"""

    def __init__(self, output_root: Path) -> None:
        """初始化空记录器。"""
        self.output_root = output_root
        self.load_and_connect = 0
        self.init_algo = 0
        self.home_to_pose = 0
        self.safe_disconnect = 0
        self.adapter_resets = 0
        self.adapter_steps = 0
        self.inputs: list[str] = []
        # 每次 home_to_pose 调用瞬间磁盘上已存在的 config.json 快照
        self.home_snapshots: list[list[dict[str, Any]]] = []
        self.experiments: list[Any] = []


class _R62FakeRobotInterface:
    """最小假真机接口：只提供 R6.2 路径需要的只读状态。"""

    def get_arm_state(self) -> np.ndarray:
        """返回 12 维零位状态（q(6), qdot(6)）。"""
        return np.zeros(12, dtype=float)


def _install_real_cli_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    output_root: Path,
    answers: Sequence[str] = ("YES", "YES"),
    home_error: BaseException | None = None,
) -> _R62CLIRecorder:
    """安装 R6.2 真机 CLI 所需全部替身（不接触硬件/不实际绘图）。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        output_root: 记录器扫描 config.json 的根目录。
        answers: 依次返回给 ``input()`` 的答复。
        home_error: 非 None 时首次 ``home_to_pose`` 抛出该异常（异常路径用例）。

    Returns:
        调用记录器（含 fake experiment 实例列表与 home 时配置快照）。
    """
    recorder = _R62CLIRecorder(output_root)

    def fake_load_and_connect(config_path: object = None) -> tuple[Any, Any]:
        """伪造连接：返回假接口与最小真机配置。"""
        recorder.load_and_connect += 1
        cfg = SimpleNamespace(
            q_lower=np.full(6, -3.0, dtype=float),
            q_upper=np.full(6, 3.0, dtype=float),
            max_qdot=np.full(6, 10.0, dtype=float),
            max_tcp_speed=1.0,
            robot_ip="192.0.2.10",
            robot_port=8080,
        )
        return _R62FakeRobotInterface(), cfg

    def fake_init_algo() -> object:
        """伪造 Algo 初始化。"""
        recorder.init_algo += 1
        return object()

    def fake_home_to_pose(*args: object, **kwargs: object) -> None:
        """伪造归位；在“运动”前快照磁盘上已持久化的运行配置。"""
        recorder.home_to_pose += 1
        snapshot: list[dict[str, Any]] = []
        if recorder.output_root.exists():
            for config_path in sorted(
                recorder.output_root.rglob(CONFIG_FILE_NAME)
            ):
                snapshot.append(json.loads(config_path.read_text("utf-8")))
        recorder.home_snapshots.append(snapshot)
        if home_error is not None:
            raise home_error

    def fake_safe_disconnect(robot: object) -> None:
        """伪造安全断开。"""
        recorder.safe_disconnect += 1

    def fake_input(prompt: str = "") -> str:
        """伪造人工确认输入。"""
        recorder.inputs.append(prompt)
        index = min(len(recorder.inputs) - 1, len(answers) - 1)
        return answers[index]

    class _R62SafetyMonitor:
        """伪造 SafetyMonitor：只保存构造参数。"""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """接收并忽略参数。"""
            self.args = args
            self.kwargs = kwargs

    class _R62AdapterStub:
        """伪造 RobotAdapter：记录 reset/step（正常路径应为 0 次）。"""

        def __init__(
            self,
            robot: object,
            backend: BackendType,
            safety_guard: object | None = None,
        ) -> None:
            """保存构造参数。"""
            self.robot = robot
            self.backend = backend
            self.safety_guard = safety_guard

        def reset(self, q: object) -> None:
            """记录一次 reset。"""
            recorder.adapter_resets += 1

        def step(self, q: object) -> object:
            """记录一次 step（R6.2 正常路径不应被调用）。"""
            recorder.adapter_steps += 1
            raise AssertionError("R6.2 用例不应触发真实 adapter.step")

    class _R62FakeExperiment:
        """伪造 TrackingExperiment：消费注入 RunContext 登记单点并返回结果。"""

        def __init__(
            self,
            adapter: object,
            analyzer: object,
            plotter: object,
            dt: float,
            base_q: object,
            *,
            speed_ratio: float = 1.0,
            backend: BackendType = BackendType.SIM,
            run_context: RunContext | None = None,
        ) -> None:
            """保存构造参数并登记实例。"""
            self.adapter = adapter
            self.analyzer = analyzer
            self.plotter = plotter
            self.dt = float(dt)
            self.base_q = np.asarray(base_q, dtype=float).reshape(-1)
            self.speed_ratio = float(speed_ratio)
            self.backend = backend
            self.run_context = run_context
            self.single_calls: list[Any] = []
            recorder.experiments.append(self)

        def run_single(self, config: object) -> tuple[TrackingResult, Metrics]:
            """在注入 context 上登记并完成该计划点，返回最小假结果。"""
            self.single_calls.append(config)
            context = self.run_context
            assert context is not None, "R6.2 必须向 experiment 注入 RunContext"
            waveform_cfg = config.waveform_cfg
            point = context.allocate_point(
                waveform_cfg, config.backend, self.dt, self.speed_ratio
            )
            metrics = Metrics(
                waveform=waveform_cfg.waveform,
                target_joint=waveform_cfg.joint_idx,
                rmse_rad=0.0,
                max_error_rad=0.0,
                mean_error_rad=0.0,
            )
            context.complete_point(point, metrics, {})
            result = TrackingResult(
                config=waveform_cfg,
                backend=config.backend,
                dt=self.dt,
                time=np.arange(2, dtype=float) * self.dt,
                q_desired=np.zeros((2, 6), dtype=float),
                q_actual=np.zeros((2, 6), dtype=float),
                qdot_actual=np.zeros((2, 6), dtype=float),
                wall_time=None,
            )
            return result, metrics

    for module in (_connect, jt):
        monkeypatch.setattr(
            module, "load_and_connect", fake_load_and_connect, raising=False
        )
        monkeypatch.setattr(module, "init_algo", fake_init_algo, raising=False)
        monkeypatch.setattr(
            module, "home_to_pose", fake_home_to_pose, raising=False
        )
        monkeypatch.setattr(
            module, "safe_disconnect", fake_safe_disconnect, raising=False
        )
    monkeypatch.setattr(
        safety_monitor_module, "SafetyMonitor", _R62SafetyMonitor
    )
    monkeypatch.setattr(jt, "RobotAdapter", _R62AdapterStub)
    monkeypatch.setattr(jt, "TrackingExperiment", _R62FakeExperiment)
    monkeypatch.setattr("builtins.input", fake_input)
    return recorder


def _invoke_cli_in_process(
    monkeypatch: pytest.MonkeyPatch,
    argv: Sequence[str],
) -> int:
    """进程内以真实 ``sys.argv`` 调用单次 CLI 主入口。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        argv: 除脚本路径外的命令行参数。

    Returns:
        退出码（正常返回/SystemExit(None) 记 0；字符串退出码记 1）。
    """
    monkeypatch.setattr(sys, "argv", [str(CLI_SCRIPT), *argv])
    try:
        jt.main()
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        return 1
    return 0


def _real_single_cli_args(output_root: Path) -> list[str]:
    """构造真实单次（非 sweep）最小 CLI 参数（输出到 tmp，不落仓库 results/）。"""
    return [
        "--backend",
        "real",
        "--i-understand-real-risk",
        "--waveform",
        "sine",
        "--joint",
        "2",
        "--freq",
        "1.0",
        "--amplitude",
        "0.02",
        "--duration",
        "0.06",
        "--no-plot",
        "--no-metrics",
        "--no-save-npz",
        "--no-save-png",
        "--output-dir",
        str(output_root),
    ]


def test_r62_real_cli_persists_run_config_before_first_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R6.2：首个 home_to_pose 之前必须已成功持久化完整运行配置；成功后 completed。"""
    output_root = tmp_path / "out"
    recorder = _install_real_cli_mocks(monkeypatch, output_root=output_root)
    code = _invoke_cli_in_process(
        monkeypatch, _real_single_cli_args(output_root)
    )
    assert code == 0, f"正常真机单次流程应成功，实际退出码 {code}"
    # 连接/确认/断开语义保持：一次连接、一次归位、两次人工确认、finally 断开
    assert recorder.load_and_connect == 1
    assert recorder.home_to_pose == 1
    assert [prompt.strip() for prompt in recorder.inputs]  # 至少两次确认
    assert len(recorder.inputs) == 2
    assert recorder.safe_disconnect == 1
    # 首次运动前磁盘上必须已有且仅有一次运行的 config.json，且内容完整
    assert recorder.home_snapshots, "home_to_pose 至少应被调用一次"
    before_home = recorder.home_snapshots[0]
    assert len(before_home) == 1, (
        "首个 home 之前应恰好存在一个已持久化的运行配置，"
        f"实际 {before_home!r}"
    )
    config = before_home[0]
    assert config["run_mode"] == "single"
    assert len(config["plan"]) == 1, "单次运行的计划必须只包含本次一个点"
    plan_entry = config["plan"][0]
    assert plan_entry["backend"] == "real"
    assert plan_entry["effective_config"]["joint_idx"] == 2
    assert plan_entry["effective_config"]["frequency_hz"] == pytest.approx(1.0)
    assert plan_entry["effective_config"]["amplitude_rad"] == pytest.approx(0.02)
    assert plan_entry["effective_config"]["duration_s"] == pytest.approx(0.06)
    assert config["output_options"]["save_npz"] is False
    assert config["output_options"]["save_png"] is False
    assert set(config["output_options"]) >= {
        "save_npz",
        "save_csv",
        "save_png",
        "print_metrics",
        "realtime_plot",
    }
    assert len(config["base_q"]) == 6
    assert isinstance(config["analysis_config"], Mapping)
    assert "required_artifacts" in config, "完整运行配置必须包含必需产物声明"
    assert config["required_artifacts"] == [], "单次运行无扫频 bode 必需产物"
    # 实验确实拿到注入的 RunContext（且只运行一次）
    assert len(recorder.experiments) == 1
    experiment = recorder.experiments[0]
    assert experiment.run_context is not None
    assert len(experiment.single_calls) == 1
    # 运动前尚未 home 时没有 reset/step（fake experiment 也从不 reset/step）
    assert recorder.adapter_resets == 0
    assert recorder.adapter_steps == 0
    # 成功路径：唯一 manifest completed、点 completed、无伪失败/伪取消
    manifests = list(output_root.rglob(MANIFEST_FILE_NAME))
    assert len(manifests) == 1, f"应只有一个运行清单，实际 {manifests!r}"
    manifest = json.loads(manifests[0].read_text("utf-8"))
    assert manifest["status"] == "completed", manifest.get("error")
    assert len(manifest["points"]) == 1
    assert manifest["points"][0]["status"] == "completed"
    assert manifest["sweeps"] == []
    assert manifest["error"] is None
    # config.json 是运动前冻结快照：运行结束后内容不变
    final_config = json.loads(manifests[0].with_name(CONFIG_FILE_NAME).read_text("utf-8"))
    assert final_config == config
    assert "实验完成" in capsys.readouterr().out


def test_r62_real_cli_unwritable_output_fails_before_motion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R6.2：输出目录不可写时必须在首个 home 前失败（home/reset/step 均 0）且断开。"""
    blocked = tmp_path / "blocked"
    blocked.write_text("占位文件：模拟输出目录不可用", encoding="utf-8")
    recorder = _install_real_cli_mocks(monkeypatch, output_root=blocked)
    code = _invoke_cli_in_process(monkeypatch, _real_single_cli_args(blocked))
    assert code != 0, "输出目录不可写时 CLI 必须以非零码退出"
    assert recorder.load_and_connect == 1
    assert recorder.home_to_pose == 0, "持久化失败时不得先归位/运动"
    assert recorder.adapter_resets == 0
    assert recorder.adapter_steps == 0
    assert recorder.safe_disconnect == 1, "连接后任何失败都必须安全断开"
    assert recorder.home_snapshots == []
    # 不得遗留伪 completed 的运行记录
    for manifest_path in tmp_path.rglob(MANIFEST_FILE_NAME):
        manifest = json.loads(manifest_path.read_text("utf-8"))
        assert manifest["status"] != "completed", "不可写路径不得产生 completed 运行"
    captured = capsys.readouterr()
    assert "失败" in (captured.out + captured.err)


def test_r62_real_cli_user_cancel_marks_aborted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R6.2：首次归位确认取消 → 不运动、运行记录 aborted、仍安全断开。"""
    output_root = tmp_path / "out"
    recorder = _install_real_cli_mocks(
        monkeypatch, output_root=output_root, answers=("NO",)
    )
    code = _invoke_cli_in_process(
        monkeypatch, _real_single_cli_args(output_root)
    )
    assert code == 0, "人工取消不是错误，CLI 应正常返回 0"
    assert recorder.load_and_connect == 1
    assert recorder.home_to_pose == 0, "用户拒绝归位时不得运动"
    assert recorder.adapter_resets == 0
    assert recorder.adapter_steps == 0
    assert recorder.safe_disconnect == 1
    manifests = list(output_root.rglob(MANIFEST_FILE_NAME))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text("utf-8"))
    assert manifest["status"] == "aborted"
    assert manifest["error"], "取消原因必须记录到清单"
    assert "取消" in str(manifest["error"])
    # single 运行在 create_run 时已声明 1 个计划点；取消发生在任何点分配前，
    # 该点必须是 not_run（未执行），既不伪装 completed，也不误记为失败/中止。
    assert len(manifest["points"]) == 1, "single 运行应保留 1 个预声明计划点"
    assert [point["status"] for point in manifest["points"]] == ["not_run"]
    assert all(point["error"] is None for point in manifest["points"])


def test_r62_real_cli_exception_after_create_run_marks_failed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R6.2：配置已持久化后归位异常 → 运行记录 failed（不遗留伪 completed）且断开。"""
    output_root = tmp_path / "out"
    recorder = _install_real_cli_mocks(
        monkeypatch,
        output_root=output_root,
        home_error=RuntimeError("模拟归位失败"),
    )
    code = _invoke_cli_in_process(
        monkeypatch, _real_single_cli_args(output_root)
    )
    assert code != 0, "归位异常必须转为非零退出"
    assert recorder.load_and_connect == 1
    assert recorder.home_to_pose == 1
    assert recorder.safe_disconnect == 1
    assert recorder.adapter_resets == 0
    assert recorder.adapter_steps == 0
    manifests = list(output_root.rglob(MANIFEST_FILE_NAME))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text("utf-8"))
    assert manifest["status"] == "failed"
    assert "模拟归位失败" in str(manifest["error"])


# ── R6.8：人工取消的 aborted 落盘失败必须上抛为 CLI 非零退出 ──


class _FailingAbortContext:
    """包装真实 RunContext：aborted 落盘时抛 OSError，其余调用原样转发。"""

    def __init__(self, inner: RunContext) -> None:
        """保存被包装的真实运行上下文。"""
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        """未显式定义的方法/属性转发给真实上下文。"""
        return getattr(self._inner, name)

    def finish(self, *, status: str, error: str | None = None) -> None:
        """aborted 终态故意写盘失败，验证 CLI 不得吞错。"""
        if status == "aborted":
            raise OSError("manifest 写入失败（测试注入）")
        self._inner.finish(status=status, error=error)


def test_r68_cancel_abort_persist_failure_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R6.8：取消收尾写盘失败 → 非零退出、保留错误，且不得伪造终态。"""
    output_root = tmp_path / "out"
    recorder = _install_real_cli_mocks(
        monkeypatch,
        output_root=output_root,
        answers=("NO",),
    )
    real_create_run = jt.create_run

    def _create_run_with_failing_abort(
        root: Path, metadata: Mapping[str, Any]
    ) -> _FailingAbortContext:
        """用包装上下文替换 create_run 返回值，使 aborted finish 失败。"""
        return _FailingAbortContext(real_create_run(root, metadata))

    monkeypatch.setattr(jt, "create_run", _create_run_with_failing_abort)
    code = _invoke_cli_in_process(
        monkeypatch, _real_single_cli_args(output_root)
    )
    assert code == 1, f"aborted 落盘失败必须非零退出，实际退出码 {code}"
    assert recorder.home_to_pose == 0, "取消路径不得归位/运动"
    assert recorder.adapter_resets == 0
    assert recorder.adapter_steps == 0
    assert recorder.safe_disconnect == 1
    stdout = capsys.readouterr().out
    assert "实验执行失败" in stdout, stdout
    assert "manifest 写入失败" in stdout, stdout
    manifests = list(output_root.rglob(MANIFEST_FILE_NAME))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text("utf-8"))
    assert manifest["status"] == "running", (
        "aborted 写盘失败时不得在磁盘上伪造其他终态"
    )


# ── R6.11：扫频完成提示必须与实际 PNG 保存一致 ──


def test_r611_sweep_completion_message_only_claims_saved_bode() -> None:
    """提示helper：--no-save-png 时不得声称 Bode 图已保存。"""
    assert "Bode 图已保存" in jt._sweep_completion_message(2, save_png=True)
    assert "Bode 图已保存" not in jt._sweep_completion_message(
        2, save_png=False
    )
    assert "扫频完成: 2 个频率点" in jt._sweep_completion_message(
        2, save_png=False
    )


@pytest.mark.parametrize(
    "save_png", [True, False], ids=["save_png", "no_save_png"]
)
def test_r611_sweep_completion_message_matches_saved_png(
    tmp_path: Path,
    save_png: bool,
) -> None:
    """R6.11：CLI stdout 声称保存 Bode 图必须有对应 PNG 与清单登记。"""
    output_root = tmp_path / "runs"
    proc = _run_cli([
        "--backend", "fake", "--no-plot", "--sweep",
        "--sweep-freqs", str(SINGLE_FREQ_HZ),
        "--joint", str(JOINT_IDX),
        "--amplitude", str(AMPLITUDE_RAD),
        "--duration", str(DURATION_S),
        "--no-save-npz", "--no-save-csv",
        "--save-png" if save_png else "--no-save-png",
        "--output-dir", str(output_root),
    ])
    assert proc.returncode == 0, (
        f"CLI 退出码 {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "扫频完成: 1 个频率点" in proc.stdout
    claimed = "Bode 图已保存" in proc.stdout
    assert claimed is save_png, proc.stdout
    run_dir = _single_run_dir(output_root)
    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    assert manifest["status"] == "completed"
    artifact_names = {str(item["name"]) for item in manifest["artifacts"]}
    assert ("bode" in artifact_names) is save_png
    png_files = sorted(run_dir.rglob("*.png"))
    assert bool(png_files) is save_png


def test_r611_sweep_save_failure_does_not_claim_bode_saved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R6.11：Bode 保存失败（run_sweep 抛 OSError）时不得打印“已保存”。"""
    output_root = tmp_path / "runs"

    class _FailingSweepExperiment:
        """run_sweep 直接抛 OSError 的伪实验。"""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """忽略构造参数。"""

        def run_sweep(self, **kwargs: object) -> object:
            """模拟绘图/保存失败。"""
            raise OSError("Bode 图保存失败（测试注入）")

    monkeypatch.setattr(jt, "TrackingExperiment", _FailingSweepExperiment)
    code = _invoke_cli_in_process(
        monkeypatch,
        [
            "--backend", "fake", "--no-plot", "--sweep",
            "--sweep-freqs", str(SINGLE_FREQ_HZ),
            "--joint", str(JOINT_IDX),
            "--amplitude", str(AMPLITUDE_RAD),
            "--duration", str(DURATION_S),
            "--no-save-npz",
            "--output-dir", str(output_root),
        ],
    )
    assert code == 1
    stdout = capsys.readouterr().out
    assert "Bode 图已保存" not in stdout, stdout
    assert "实验执行失败" in stdout, stdout
