"""S1 运行产物（artifacts）与实验集成的验收测试。

覆盖 s0-contract §6 中由 S1 承接的落点：
- A1 运行身份/点/扫频编号：同秒并发运行独立、编号递增且与频率显示精度无关、
  重复频点各自目录、同关节多轮扫频独立、显式 run_id 冲突与路径穿越拒绝。
- A3 产物内容：严格 JSON（None→null、禁止 NaN/Infinity）、清单字段/状态、
  metrics.json 全字段、NPZ 键与 CSV 列保持不变。
- A4 失败语义：点级/运行级写盘失败不掩盖原始异常、KeyboardInterrupt 标记
  aborted、已完成点保留、未执行点 not_run、git 来源失败置空并记录原因。
- A5 配置快照：config.json 的完整计划可重建，运行期间状态更新不改写初始配置。
- A6 共享运行上下文：注入 RunContext 时全部点写入同一运行目录且不提前 finish、
  自定义 AnalysisConfig 从 analyzer.config 记录、required_artifacts 未登记时
  finish(completed) 拒绝、初始 config.json 保留 required_artifacts 声明。
- A7 执行声明校验（R2/R6）：共享/注入上下文在运动前校验分析配置、基础关节角、
  输出开关与计划点；扫频在任何 pre_sweep_home 之前完成整组预检，矛盾上下文
  与跨运行分裂被拒绝。
- A8 文件账本与终态持久化（R1/R3/R8）：失败路径保留已成功文件、清理失败不
  掩盖原始异常；finish 只在清单写盘成功后提交状态且可重试；非有限指标在 JSON
  边界拒绝。
- A9 绘图与路径收尾（非阻塞建议）：create_run 返回绝对路径、Figure 保存失败
  仍关闭、show_realtime 先切 backend 后建 Figure。

全部测试使用 ``tmp_path``，不写仓库内 results/experiment_data。
"""
from __future__ import annotations

import datetime as _datetime
import json
import logging
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from src.joint_test import artifacts
from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.artifacts import (
    ANALYSIS_CONTRACT_VERSION,
    CONFIG_FILE_NAME,
    MANIFEST_FILE_NAME,
    METRICS_FILE_NAME,
    PointContext,
    RunContext,
    build_point_plan_entry,
    create_run,
)
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.parameters import (
    build_sweep_plan,
    resolve_waveform_config,
)
from src.joint_test.plotter import ResultPlotter
from src.joint_test.recorder import TrackingRecorder
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    SweepResult,
    TestConfig,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)
from src.real.fake_robot import FakeRobot

# 测试用基础关节角（弧度）与控制周期
BASE_Q = np.zeros(6)
DT = 0.01

# 点级产物的固定文件名（合同冻结）
_POINT_NPZ_NAME = "tracking.npz"
_POINT_CSV_NAME = "tracking.csv"
_POINT_PNG_NAME = "tracking.png"
_BODE_NAME = "bode.png"

# NPZ 键与 CSV 列的冻结契约
_NPZ_KEYS = {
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
}
_CSV_HEADER = (
    "time_s,q_desired_rad,q_actual_rad,qdot_actual_rad,"
    "tracking_error_rad,wall_time_s"
)


def _current_code_source() -> tuple[str, bool]:
    """从本仓库只读读取 HEAD SHA 与 dirty 状态，用于清单一致性断言。

    清单的 code_sha/code_dirty 来自实际工作树，其 dirty 值随测试执行时工作树
    是否干净而变化（提交前/提交后不同），因此不能硬编码为 True；这里读取同一
    git 状态并与清单对比，既验证来源真实又不依赖本地未提交改动。

    Returns:
        ``(head_sha, dirty)``。

    Raises:
        pytest.skip.Exception: 当前环境无法读取 git 状态时跳过本断言。
    """
    project_root = Path(__file__).resolve().parents[1]
    head = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    if head.returncode != 0:
        pytest.skip(f"无法读取 git HEAD: {head.stderr.strip()[:200]}")
    status = subprocess.run(
        [
            "git", "-C", str(project_root), "status", "--porcelain",
            "--untracked-files=normal",
        ],
        capture_output=True, text=True, check=False,
    )
    if status.returncode != 0:
        pytest.skip(f"无法读取 git status: {status.stderr.strip()[:200]}")
    dirty = bool([line for line in status.stdout.splitlines() if line.strip()])
    return head.stdout.strip(), dirty


# ── 通用夹具与辅助函数 ──


def _waveform_config(
    *,
    joint_idx: int = 2,
    frequency_hz: float = 2.0,
    amplitude_rad: float = 0.1,
    duration_s: float = 0.2,
    waveform: WaveformType = WaveformType.SINE,
    offset_rad: float = 0.0,
) -> WaveformConfig:
    """构造测试用波形配置（默认 SINE J2 2Hz A=0.1rad 0.2s）。"""
    return WaveformConfig(
        waveform=waveform,
        joint_idx=joint_idx,
        frequency_hz=frequency_hz,
        amplitude_rad=amplitude_rad,
        offset_rad=offset_rad,
        duration_s=duration_s,
    )


def _test_config(**overrides: Any) -> TestConfig:
    """构造测试用 TestConfig；默认关闭全部输出开关以保证无副作用。

    便捷覆盖项：``duration_s`` 会写入波形配置（TestConfig 本身没有该字段）。
    """
    waveform_overrides: dict[str, float] = {}
    if "duration_s" in overrides:
        waveform_overrides["duration_s"] = float(overrides.pop("duration_s"))
    if "frequency_hz" in overrides:
        waveform_overrides["frequency_hz"] = float(overrides.pop("frequency_hz"))
    params: dict[str, Any] = {
        "waveform_cfg": _waveform_config(**waveform_overrides),
        "backend": BackendType.SIM,
        "realtime_plot": False,
        "save_npz": False,
        "save_csv": False,
        "save_png": False,
        "print_metrics": False,
        "compare_fake": False,
    }
    params.update(overrides)
    return TestConfig(**params)


def _make_result(
    *,
    n: int = 100,
    joint_idx: int = 2,
    dt: float = DT,
    frequency_hz: float = 2.0,
) -> TrackingResult:
    """构造测试用 TrackingResult（期望/实际存在固定相位滞后）。"""
    time = np.arange(n) * dt
    q_desired = np.zeros((n, 6))
    q_actual = np.zeros((n, 6))
    q_desired[:, joint_idx] = 0.5 * np.sin(2.0 * np.pi * frequency_hz * time)
    q_actual[:, joint_idx] = 0.45 * np.sin(
        2.0 * np.pi * frequency_hz * time - 0.3
    )
    config = WaveformConfig(
        waveform=WaveformType.SINE,
        joint_idx=joint_idx,
        frequency_hz=frequency_hz,
        amplitude_rad=0.5,
        offset_rad=0.0,
        duration_s=float(n * dt),
    )
    return TrackingResult(
        config=config,
        backend=BackendType.SIM,
        dt=dt,
        time=time,
        q_desired=q_desired,
        q_actual=q_actual,
        qdot_actual=np.zeros((n, 6)),
        wall_time=time.copy(),
    )


def _analyze(result: TrackingResult) -> Metrics:
    """用真实分析器计算指标（保持分析版本/状态/原因齐全）。"""
    return MetricsAnalyzer().analyze(result)


def _make_experiment(
    tmp_path: Path,
    *,
    backend: BackendType = BackendType.SIM,
    dt: float = DT,
    run_context: RunContext | None = None,
    analyzer: MetricsAnalyzer | None = None,
    output_subdir: str = "artifacts_output",
    base_q: np.ndarray | None = None,
) -> tuple[TrackingExperiment, ResultPlotter, RobotAdapter]:
    """构造真实 Plotter + FakeRobot 适配器的实验实例。"""
    base_q_array = BASE_Q if base_q is None else np.asarray(base_q, dtype=float)
    fake = FakeRobot(base_q_array.copy(), dt=dt)
    if backend == BackendType.SIM:
        # FakeRobot 无 step()，用 send_joint_command 等价代偿仿真 step 语义
        fake.step = fake.send_joint_command  # type: ignore[attr-defined]
    adapter = RobotAdapter(fake, backend=backend)
    plotter = ResultPlotter(tmp_path / output_subdir, backend="Agg")
    experiment = TrackingExperiment(
        adapter,
        analyzer if analyzer is not None else MetricsAnalyzer(),
        plotter,
        dt,
        base_q_array,
        speed_ratio=1.0,
        backend=backend,
        run_context=run_context,
    )
    return experiment, plotter, adapter


def _run_dirs(root: Path) -> list[Path]:
    """返回输出根下的运行目录（按名称=创建顺序排序）。"""
    return sorted(path for path in root.iterdir() if path.is_dir())


def _only_run_dir(root: Path) -> Path:
    """断言输出根下恰有一个运行目录并返回。"""
    runs = _run_dirs(root)
    assert len(runs) == 1, f"应恰有一个运行目录，实际 {runs}"
    return runs[0]


def _strict_load(path: Path) -> Any:
    """以严格 JSON 模式加载文件：NaN/Infinity 字面量直接判定失败。"""

    def _reject(token: str) -> Any:
        raise AssertionError(f"{path} 出现非严格 JSON 常量 {token!r}")

    text = path.read_text(encoding="utf-8")
    for literal in ("NaN", "Infinity", "-Infinity"):
        assert literal not in text, f"{path} 出现非严格 JSON 字面量 {literal}"
    return json.loads(text, parse_constant=_reject)


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    """严格加载运行清单。"""
    return _strict_load(run_dir / MANIFEST_FILE_NAME)


def _load_config(run_dir: Path) -> dict[str, Any]:
    """严格加载运行配置快照。"""
    return _strict_load(run_dir / CONFIG_FILE_NAME)


def _default_output_options() -> dict[str, bool]:
    """返回五项输出开关的默认全关映射。"""
    return {
        "save_npz": False,
        "save_csv": False,
        "save_png": False,
        "print_metrics": False,
        "realtime_plot": False,
    }


def _make_metadata(
    plan: list[dict[str, Any]],
    *,
    mode: str = "single",
    output_options: dict[str, bool] | None = None,
    required_artifacts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """构造 create_run 所需的运行级元数据。"""
    options = _default_output_options()
    if output_options is not None:
        options.update(output_options)
    return {
        "mode": mode,
        "plan": list(plan),
        "output_options": options,
        "base_q": BASE_Q.tolist(),
        "analysis_config": asdict(AnalysisConfig.from_yaml()),
        "required_artifacts": list(required_artifacts or []),
    }


def _plan_entries(
    configs: list[WaveformConfig],
    *,
    backend: BackendType = BackendType.SIM,
    dt: float = DT,
    speed_ratio: float = 1.0,
) -> list[dict[str, Any]]:
    """把波形配置序列转换为计划条目序列。"""
    return [
        build_point_plan_entry(config, backend, dt, speed_ratio)
        for config in configs
    ]


class _PassingGuard:
    """REAL 安全预检桩：始终通过，用于验证拒绝发生在任何运动之前。"""

    def check_preconditions(
        self, config: WaveformConfig, *, dt: float,
    ) -> list[str]:
        """返回空原因列表（预检通过）。"""
        return []

    def check_runtime_state(
        self, *args: Any, **kwargs: Any,
    ) -> tuple[bool, str]:
        """运行期状态检查桩：始终通过（返回执行器消费的 (ok, reason)）。"""
        return True, ""


class _RealStubAdapter:
    """REAL 后端运动桩：只统计 reset/step，不产生真实运动。"""

    def __init__(self) -> None:
        """初始化后端声明、安全桩与运动计数器。"""
        self.backend = BackendType.REAL
        self.safety_guard = _PassingGuard()
        self.reset_calls = 0
        self.step_calls = 0

    def reset(self, q0: np.ndarray) -> None:
        """记录一次复位调用（正常路径不应发生）。"""
        self.reset_calls += 1

    def step(self, q_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """记录一次步进并回显指令（完美跟踪桩，不产生真实运动）。"""
        self.step_calls += 1
        return np.asarray(q_des, dtype=float).copy(), np.zeros(6), 0.0

    def emergency_stop(self) -> None:
        """急停桩（无副作用）。"""


def _make_real_stub_experiment(
    tmp_path: Path,
    *,
    run_context: RunContext | None = None,
) -> tuple[TrackingExperiment, ResultPlotter, _RealStubAdapter]:
    """构造 REAL 纯运动桩实验实例（不连接硬件/SDK/DDS）。"""
    adapter = _RealStubAdapter()
    plotter = ResultPlotter(tmp_path / "real_output", backend="Agg")
    experiment = TrackingExperiment(
        adapter,
        MetricsAnalyzer(),
        plotter,
        DT,
        BASE_Q,
        speed_ratio=1.0,
        backend=BackendType.REAL,
        run_context=run_context,
    )
    return experiment, plotter, adapter


def _make_context(
    tmp_path: Path,
    plan: list[dict[str, Any]],
    *,
    mode: str = "single",
    output_options: dict[str, bool] | None = None,
    required_artifacts: list[dict[str, Any]] | None = None,
    subdir: str = "runs",
) -> RunContext:
    """按计划条目创建独立运行上下文（供注入共享运行测试使用）。"""
    return create_run(
        tmp_path / subdir,
        _make_metadata(
            plan,
            mode=mode,
            output_options=output_options,
            required_artifacts=required_artifacts,
        ),
    )


def _count_adapter_calls(
    monkeypatch: pytest.MonkeyPatch, adapter: RobotAdapter,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """包装 adapter.reset/step 并返回调用记录（验证运动前拒绝）。"""
    reset_calls: list[np.ndarray] = []
    step_calls: list[np.ndarray] = []
    original_reset = adapter.reset
    original_step = adapter.step

    def _reset(q0: np.ndarray) -> None:
        reset_calls.append(np.array(q0, dtype=float))
        original_reset(q0)

    def _step(q_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        step_calls.append(np.array(q_des, dtype=float))
        return original_step(q_des)

    monkeypatch.setattr(adapter, "reset", _reset)
    monkeypatch.setattr(adapter, "step", _step)
    return reset_calls, step_calls


def _make_completed_point_context(
    tmp_path: Path, *, subdir: str = "finish_runs",
) -> tuple[RunContext, PointContext]:
    """创建一个已完成单点（metrics.json 已写）的运行上下文。"""
    context = _make_context(
        tmp_path, _plan_entries([_waveform_config()]), subdir=subdir,
    )
    point = context.allocate_point(
        _waveform_config(), BackendType.SIM, DT, 1.0,
    )
    context.complete_point(point, _analyze(_make_result()), {})
    return context, point


class _InterruptingAdapter(RobotAdapter):
    """在累计指定步数后抛出 KeyboardInterrupt 的适配器（模拟 Ctrl+C）。"""

    def __init__(
        self,
        robot: Any,
        backend: BackendType,
        *,
        interrupt_after_steps: int,
    ) -> None:
        """初始化适配器并记录中断阈值与急停次数。"""
        super().__init__(robot, backend)
        self._remaining_steps = interrupt_after_steps
        self.emergency_stop_count = 0

    def step(self, q_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """达到阈值后抛 KeyboardInterrupt，否则正常步进。"""
        if self._remaining_steps <= 0:
            raise KeyboardInterrupt("模拟 Ctrl+C")
        self._remaining_steps -= 1
        return super().step(q_des)

    def emergency_stop(self) -> None:
        """记录急停次数后转发给父类。"""
        self.emergency_stop_count += 1
        super().emergency_stop()


class _FixedDatetime(_datetime.datetime):
    """固定 UTC 时间的 datetime 替身，用于验证同秒并发运行仍互相独立。"""

    @classmethod
    def now(cls, tz: _datetime.tzinfo | None = None) -> _FixedDatetime:
        """返回固定秒级时间（保留调用方传入的时区）。"""
        return cls(2026, 11, 22, 12, 0, 0, tzinfo=tz)


# ── A1：运行身份与编号 ──


class TestRunIdentity:
    """A1：运行身份、点/扫频编号递增与目录排他。"""

    def test_same_second_runs_are_independent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """同一秒内并发创建两个运行：目录与 run_id 必须互相独立。"""
        monkeypatch.setattr(artifacts, "datetime", _FixedDatetime)
        root = tmp_path / "runs"
        entry = _plan_entries([_waveform_config()])
        metadata = _make_metadata(entry)
        first = create_run(root, metadata)
        second = create_run(root, metadata)
        assert first.run_id != second.run_id
        assert first.path != second.path
        assert first.path.is_dir() and second.path.is_dir()
        first_manifest = _load_manifest(first.path)
        second_manifest = _load_manifest(second.path)
        assert first_manifest["created_at_utc"] == second_manifest["created_at_utc"]
        assert first_manifest["run_id"] == first.run_id
        assert second_manifest["run_id"] == second.run_id
        assert (first.path / CONFIG_FILE_NAME).is_file()
        assert (second.path / CONFIG_FILE_NAME).is_file()

    def test_point_ids_increment_independent_of_display_precision(
        self, tmp_path: Path,
    ) -> None:
        """1.001Hz 与 1.004Hz 显示精度相同，但点目录仍按执行顺序递增区分。"""
        configs = [
            _waveform_config(frequency_hz=1.001),
            _waveform_config(frequency_hz=1.004),
        ]
        assert f"{1.001:.2f}" == f"{1.004:.2f}"  # 显示精度确实相同
        context = create_run(
            tmp_path / "runs", _make_metadata(_plan_entries(configs)),
        )
        first = context.allocate_point(configs[0], BackendType.SIM, DT, 1.0)
        second = context.allocate_point(configs[1], BackendType.SIM, DT, 1.0)
        assert first.point_id == "000001"
        assert second.point_id == "000002"
        assert first.path != second.path
        assert first.path.is_dir() and second.path.is_dir()

    def test_repeated_frequency_gets_distinct_point_dirs(
        self, tmp_path: Path,
    ) -> None:
        """重复频点必须各自排他目录，不得复用/覆盖。"""
        config = _waveform_config(frequency_hz=1.0)
        context = create_run(
            tmp_path / "runs",
            _make_metadata(_plan_entries([config, config])),
        )
        first = context.allocate_point(config, BackendType.SIM, DT, 1.0)
        second = context.allocate_point(config, BackendType.SIM, DT, 1.0)
        assert first.path != second.path
        assert first.point_id == "000001" and second.point_id == "000002"

    def test_same_joint_sweeps_get_distinct_ids(self, tmp_path: Path) -> None:
        """同一关节连续两轮扫频必须得到递增且不同的 sweep_id/目录。"""
        context = create_run(
            tmp_path / "runs", _make_metadata([], mode="sweep"),
        )
        first_id, first_dir = context.allocate_sweep(2)
        second_id, second_dir = context.allocate_sweep(2)
        assert first_id == "000001" and second_id == "000002"
        assert first_dir != second_dir
        assert first_dir.is_dir() and second_dir.is_dir()
        manifest = _load_manifest(context.path)
        assert [item["id"] for item in manifest["sweeps"]] == [
            "000001", "000002",
        ]
        assert manifest["sweeps"][0]["relative_dir"] == "sweeps/000001"

    def test_explicit_run_id_conflict_rejected(self, tmp_path: Path) -> None:
        """显式 run_id 已存在时必须抛 FileExistsError，绝不覆盖。"""
        root = tmp_path / "runs"
        entry = _plan_entries([_waveform_config()])
        metadata = _make_metadata(entry)
        create_run(root, metadata, run_id="run_fixed")
        with pytest.raises(FileExistsError):
            create_run(root, metadata, run_id="run_fixed")

    def test_run_id_path_traversal_rejected(self, tmp_path: Path) -> None:
        """显式 run_id 含路径穿越/分隔符时必须拒绝。"""
        root = tmp_path / "runs"
        metadata = _make_metadata(_plan_entries([_waveform_config()]))
        for bad_id in ("../escaped", "sub/child"):
            with pytest.raises(ValueError):
                create_run(root, metadata, run_id=bad_id)


# ── A3：产物内容与严格 JSON ──


class TestArtifactContent:
    """A3：严格 JSON、清单字段、metrics 全字段、NPZ/CSV 内容契约。"""

    def _run_single_with_outputs(self, tmp_path: Path) -> tuple[
        Path, TrackingResult, Metrics,
    ]:
        """运行一次带 npz/csv/png/metrics 输出的单点实验并返回运行目录。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        config = _test_config(
            save_npz=True, save_csv=True, save_png=True,
        )
        result, metrics = experiment.run_single(config)
        return _only_run_dir(plotter.output_dir), result, metrics

    def test_all_json_files_are_strict(self, tmp_path: Path) -> None:
        """manifest/config/metrics 三类 JSON 均为严格 JSON（None→null）。"""
        run_dir, _, _ = self._run_single_with_outputs(tmp_path)
        manifest = _load_manifest(run_dir)
        config = _load_config(run_dir)
        metrics_payload = _strict_load(
            run_dir / "points" / "000001" / METRICS_FILE_NAME,
        )
        assert manifest["schema"] == "joint_tracking_run_v1"
        assert config["run_mode"] == "single"
        assert metrics_payload["analysis_version"]
        manifest_text = (run_dir / MANIFEST_FILE_NAME).read_text(encoding="utf-8")
        assert "null" in manifest_text  # finished 前为 null 的概念在字段语义中保持
        assert manifest["finished_at_utc"] is not None
        assert manifest["error"] is None

    def test_manifest_records_completed_run_and_point(
        self, tmp_path: Path,
    ) -> None:
        """成功运行后清单状态为 completed，点记录完整且文件映射齐全。"""
        run_dir, result, _ = self._run_single_with_outputs(tmp_path)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "completed"
        assert manifest["run_id"] == run_dir.name
        assert manifest["schema"] == "joint_tracking_run_v1"
        assert len(manifest["points"]) == 1
        point = manifest["points"][0]
        assert point["id"] == "000001"
        assert point["status"] == "completed"
        assert point["backend"] == BackendType.SIM.value
        assert point["dt"] == pytest.approx(DT)
        assert point["speed_ratio"] == pytest.approx(1.0)
        assert point["sweep_id"] is None
        assert point["error"] is None
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
            "csv": "points/000001/tracking.csv",
            "png": "points/000001/tracking.png",
            "metrics": "points/000001/metrics.json",
        }
        for relative in point["relative_files"].values():
            assert (run_dir / relative).is_file()
        # code 来源真实来自当前 worktree：与 git 实际状态一致（dirty 随工作树
        # 提交状态变化，不能硬编码 True，否则提交后测试必然失败）。
        assert isinstance(manifest["code_dirty"], bool)
        assert isinstance(manifest["code_sha"], str)
        assert len(manifest["code_sha"]) in (40, 64)
        assert manifest["code_source_error"] is None
        expected_sha, expected_dirty = _current_code_source()
        assert manifest["code_sha"] == expected_sha
        assert manifest["code_dirty"] is expected_dirty
        assert point["effective_config"]["waveform"] == "sine"
        assert point["effective_config"]["joint_idx"] == 2
        assert point["analysis_config"]["sine_min_cycles"] >= 1.0
        assert isinstance(result.time, np.ndarray)

    def test_metrics_json_contains_all_fields(self, tmp_path: Path) -> None:
        """metrics.json 必须包含指标全部字段与分析元信息。"""
        run_dir, _, metrics = self._run_single_with_outputs(tmp_path)
        payload = _strict_load(
            run_dir / "points" / "000001" / METRICS_FILE_NAME,
        )
        expected_keys = {
            "waveform",
            "target_joint",
            "rmse_rad",
            "max_error_rad",
            "mean_error_rad",
            "amplitude_ratio",
            "phase_lag_deg",
            "rise_time_s",
            "settling_time_s",
            "overshoot_pct",
            "steady_state_error_rad",
            "analysis_version",
            "analysis_method",
            "analysis_timebase",
            "analysis_window_s",
            "metric_status",
            "metric_reasons",
        }
        assert set(payload) == expected_keys
        assert payload["waveform"] == metrics.waveform.value
        assert payload["target_joint"] == metrics.target_joint
        assert payload["rmse_rad"] == pytest.approx(metrics.rmse_rad)
        assert payload["metric_status"] == metrics.metric_status
        assert payload["metric_reasons"] == metrics.metric_reasons
        assert payload["analysis_version"] == metrics.analysis_version
        assert payload["analysis_method"] == metrics.analysis_method
        assert payload["analysis_timebase"] == metrics.analysis_timebase
        if metrics.amplitude_ratio is None:
            assert payload["amplitude_ratio"] is None
        else:
            assert payload["amplitude_ratio"] == pytest.approx(
                metrics.amplitude_ratio
            )

    def test_npz_keys_and_arrays_unchanged(self, tmp_path: Path) -> None:
        """tracking.npz 键集合与数组内容保持历史契约。"""
        run_dir, result, _ = self._run_single_with_outputs(tmp_path)
        npz_path = run_dir / "points" / "000001" / _POINT_NPZ_NAME
        with np.load(npz_path, allow_pickle=False) as data:
            assert set(data.files) == _NPZ_KEYS
            np.testing.assert_allclose(data["time"], result.time)
            np.testing.assert_allclose(data["q_desired"], result.q_desired)
            np.testing.assert_allclose(data["q_actual"], result.q_actual)
            np.testing.assert_allclose(data["tracking_error"], result.tracking_error)
            assert float(data["dt"]) == pytest.approx(result.dt)
            assert int(data["joint_idx"]) == result.config.joint_idx
            assert str(data["waveform"]) == result.config.waveform.value
            assert str(data["backend"]) == result.backend.value

    def test_csv_columns_and_values_unchanged(self, tmp_path: Path) -> None:
        """tracking.csv 表头/列序/目标关节列保持历史契约。"""
        run_dir, result, _ = self._run_single_with_outputs(tmp_path)
        csv_path = run_dir / "points" / "000001" / _POINT_CSV_NAME
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == _CSV_HEADER
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        j = result.config.joint_idx
        np.testing.assert_allclose(data[:, 0], result.time)
        np.testing.assert_allclose(data[:, 1], result.q_desired[:, j])
        np.testing.assert_allclose(data[:, 2], result.q_actual[:, j])
        np.testing.assert_allclose(data[:, 4], result.tracking_error)

    def test_outputs_live_under_run_dir_not_output_root(
        self, tmp_path: Path,
    ) -> None:
        """点级产物位于运行目录 points/ 下，不落回 plotter.output_dir 根。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        experiment.run_single(
            _test_config(save_npz=True, save_csv=True, save_png=True),
        )
        run_dir = _only_run_dir(plotter.output_dir)
        assert list(plotter.output_dir.glob("*.npz")) == []
        assert list(plotter.output_dir.glob("*.csv")) == []
        assert list(plotter.output_dir.glob("*.png")) == []
        assert list((run_dir / "points" / "000001").glob("tracking.*"))

    def test_all_outputs_off_still_writes_metadata(self, tmp_path: Path) -> None:
        """输出开关全关时仍写 manifest/config/metrics，且不产生数据图文件。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        experiment.run_single(_test_config())
        run_dir = _only_run_dir(plotter.output_dir)
        assert (run_dir / MANIFEST_FILE_NAME).is_file()
        assert (run_dir / CONFIG_FILE_NAME).is_file()
        assert (run_dir / "points" / "000001" / METRICS_FILE_NAME).is_file()
        assert list(run_dir.rglob("*.npz")) == []
        assert list(run_dir.rglob("*.csv")) == []
        assert list(run_dir.rglob("*.png")) == []
        assert _load_manifest(run_dir)["status"] == "completed"


# ── 扫频产物与编号 ──


class TestSweepArtifacts:
    """扫频级目录、Bode 登记与开关语义。"""

    def test_sweep_layout_and_bode_registration(self, tmp_path: Path) -> None:
        """多频扫频：点目录递增、Bode 图落在 sweeps/<id>/ 并登记产物。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        sweep = experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0, 2.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_csv=True,
            save_png=True,
        )
        assert isinstance(sweep, SweepResult)
        assert len(sweep.frequencies_hz) == 2
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "completed"
        assert [point["id"] for point in manifest["points"]] == [
            "000001", "000002",
        ]
        assert [point["sweep_id"] for point in manifest["points"]] == [
            "000001", "000001",
        ]
        for point_id in ("000001", "000002"):
            point_dir = run_dir / "points" / point_id
            assert (point_dir / _POINT_CSV_NAME).is_file()
            assert (point_dir / _POINT_PNG_NAME).is_file()
            assert (point_dir / METRICS_FILE_NAME).is_file()
            assert not (point_dir / _POINT_NPZ_NAME).exists()  # 默认不写 npz
        bode_path = run_dir / "sweeps" / "000001" / _BODE_NAME
        assert bode_path.is_file()
        assert manifest["artifacts"] == [
            {
                "name": "bode",
                "relative_path": "sweeps/000001/bode.png",
                "sweep_id": "000001",
            }
        ]
        assert manifest["sweeps"] == [
            {
                "id": "000001",
                "joint_idx": 2,
                "relative_dir": "sweeps/000001",
            }
        ]

    def test_sweep_save_png_false_writes_no_png(self, tmp_path: Path) -> None:
        """save_png=False 同时关闭点级与汇总 PNG，且不要求 bode 产物。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        run_dir = _only_run_dir(plotter.output_dir)
        assert list(run_dir.rglob("*.png")) == []
        manifest = _load_manifest(run_dir)
        assert manifest["artifacts"] == []
        assert manifest["status"] == "completed"

    def test_empty_sweep_finishes_completed(self, tmp_path: Path) -> None:
        """空频率列表：返回空 SweepResult，仍创建空 sweep 目录并成功完成。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        sweep = experiment.run_sweep(
            joint_idx=2, frequencies_hz=[], amplitude_rad=0.1,
        )
        assert len(sweep.frequencies_hz) == 0
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "completed"
        assert manifest["points"] == []
        assert manifest["sweeps"] == [
            {
                "id": "000001",
                "joint_idx": 2,
                "relative_dir": "sweeps/000001",
            }
        ]
        assert (run_dir / "sweeps" / "000001").is_dir()

    def test_two_top_level_sweeps_are_independent_runs(
        self, tmp_path: Path,
    ) -> None:
        """未注入上下文时每次顶层 run_sweep 建独立运行，编号各自从 1 开始。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        for _ in range(2):
            experiment.run_sweep(
                joint_idx=2,
                frequencies_hz=[1.0],
                amplitude_rad=0.1,
                duration_s=0.1,
            )
        runs = _run_dirs(plotter.output_dir)
        assert len(runs) == 2
        for run_dir in runs:
            manifest = _load_manifest(run_dir)
            assert manifest["status"] == "completed"
            assert [point["id"] for point in manifest["points"]] == ["000001"]
            assert (run_dir / "sweeps" / "000001" / _BODE_NAME).is_file()


# ── A4：失败与中断语义 ──


class TestFailureSemantics:
    """A4：写盘失败、KeyboardInterrupt、git 来源失败的清理与状态。"""

    def test_manifest_write_failure_preserves_original_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """清单原子写失败时：原异常不被掩盖，状态停在 running 而非 completed。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        original = artifacts._write_json_atomic
        calls = {"count": 0}

        def _failing_write(path: Path, payload: Any) -> None:
            calls["count"] += 1
            # 允许 create_run(config+manifest)、allocate_point、metrics.json 写入
            if calls["count"] > 4:
                raise OSError("模拟磁盘写满")
            original(path, payload)

        monkeypatch.setattr(artifacts, "_write_json_atomic", _failing_write)
        caplog.set_level(logging.WARNING)
        with pytest.raises(OSError, match="模拟磁盘写满"):
            experiment.run_single(_test_config())
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "running"
        assert manifest["finished_at_utc"] is None
        assert manifest["points"][0]["status"] == "running"
        # metrics.json 已成功写出，但点未完成；清单未声称完成
        assert (run_dir / "points" / "000001" / METRICS_FILE_NAME).is_file()
        assert manifest["points"][0]["relative_files"] == {}
        assert any("收尾" in record.getMessage() for record in caplog.records)

    def test_keyboard_interrupt_marks_point_aborted(
        self, tmp_path: Path,
    ) -> None:
        """单点 KeyboardInterrupt：急停、点 aborted、运行 aborted，原异常重抛。"""
        fake = FakeRobot(BASE_Q.copy(), dt=DT)
        adapter = _InterruptingAdapter(
            fake, BackendType.FAKE, interrupt_after_steps=5,
        )
        plotter = ResultPlotter(tmp_path / "out", backend="Agg")
        experiment = TrackingExperiment(
            adapter, MetricsAnalyzer(), plotter, DT, BASE_Q,
            backend=BackendType.FAKE,
        )
        with pytest.raises(KeyboardInterrupt):
            experiment.run_single(
                _test_config(backend=BackendType.FAKE, duration_s=0.2),
            )
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "aborted"
        assert manifest["finished_at_utc"] is not None
        assert manifest["error"]
        point = manifest["points"][0]
        assert point["status"] == "aborted"
        assert point["error"]
        assert adapter.emergency_stop_count >= 1

    def test_run_sweep_keyboard_interrupt_keeps_completed_points(
        self, tmp_path: Path,
    ) -> None:
        """扫频中途中断：已完成点保留 completed，当前点 aborted，后续点 not_run。"""
        fake = FakeRobot(BASE_Q.copy(), dt=DT)
        # 每点 10 步：第 15 步中断 → 第 1 点完成、第 2 点中断、第 3 点未执行
        adapter = _InterruptingAdapter(
            fake, BackendType.FAKE, interrupt_after_steps=15,
        )
        plotter = ResultPlotter(tmp_path / "out", backend="Agg")
        experiment = TrackingExperiment(
            adapter, MetricsAnalyzer(), plotter, DT, BASE_Q,
            backend=BackendType.FAKE,
        )
        with pytest.raises(KeyboardInterrupt):
            experiment.run_sweep(
                joint_idx=2,
                frequencies_hz=[1.0, 2.0, 3.0],
                amplitude_rad=0.1,
                duration_s=0.1,
                save_png=True,
            )
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "aborted"
        statuses = [point["status"] for point in manifest["points"]]
        assert statuses == ["completed", "aborted", "not_run"]
        # 已完成点产物保留，未执行点不得伪造产物
        first_point = run_dir / "points" / "000001"
        assert (first_point / _POINT_PNG_NAME).is_file()
        assert (first_point / METRICS_FILE_NAME).is_file()
        assert not (run_dir / "points" / "000003").exists()
        assert manifest["artifacts"] == []  # 中断后不再写 Bode 汇总图

    def test_code_source_failure_records_null_and_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """git 来源采集失败：code_sha/code_dirty 置 null，原因写入清单。"""
        def _failing_git(*args: Any, **kwargs: Any) -> Any:
            raise OSError("git 不可用")

        monkeypatch.setattr(artifacts.subprocess, "run", _failing_git)
        context = create_run(
            tmp_path / "runs",
            _make_metadata(_plan_entries([_waveform_config()])),
        )
        manifest = _load_manifest(context.path)
        assert manifest["code_sha"] is None
        assert manifest["code_dirty"] is None
        assert manifest["code_source_error"]
        # 不得伪造 clean 状态：null + 错误原因是唯一合法表达
        assert "git" in manifest["code_source_error"]


# ── A5：配置快照 ──


class TestConfigSnapshot:
    """A5：config.json 保存完整计划且运行期间状态更新不改写初始配置。"""

    def test_single_config_plan_rebuildable(self, tmp_path: Path) -> None:
        """单点运行：config.json 计划条目与规范化配置重建结果一致。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        experiment.run_single(_test_config(duration_s=0.2))
        run_dir = _only_run_dir(plotter.output_dir)
        config = _load_config(run_dir)
        resolved = resolve_waveform_config(_waveform_config(duration_s=0.2), DT)
        expected = build_point_plan_entry(resolved, BackendType.SIM, DT, 1.0)
        assert config["plan"] == [expected]
        manifest = _load_manifest(run_dir)
        assert manifest["points"][0]["effective_config"] == (
            expected["effective_config"]
        )

    def test_sweep_config_plan_rebuildable(self, tmp_path: Path) -> None:
        """扫频运行：config.json 中计划与 build_sweep_plan 全点一一对应。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        frequencies = [0.5, 1.0, 2.0]
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=frequencies,
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        run_dir = _only_run_dir(plotter.output_dir)
        config = _load_config(run_dir)
        planned = build_sweep_plan(
            joint_idx=2,
            frequencies_hz=frequencies,
            amplitude_rad=0.1,
            waveform=WaveformType.SINE,
            duration_s=0.1,
            offset_rad=0.0,
            dt=DT,
        )
        expected = _plan_entries(list(planned))
        assert config["plan"] == expected
        manifest = _load_manifest(run_dir)
        for point, expected_entry in zip(manifest["points"], expected):
            assert point["effective_config"] == expected_entry["effective_config"]

    def test_status_updates_do_not_rewrite_config(self, tmp_path: Path) -> None:
        """运行期间的点/状态更新只写清单，config.json 字节保持不变。"""
        configs = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[1.0, 2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        context = create_run(
            tmp_path / "runs",
            _make_metadata(_plan_entries(configs), mode="sweep"),
        )
        initial_bytes = (context.path / CONFIG_FILE_NAME).read_bytes()
        experiment, _, _ = _make_experiment(
            tmp_path, run_context=context,
        )
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0, 2.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        # 运行期间状态多次更新后配置快照仍逐字节一致
        assert (context.path / CONFIG_FILE_NAME).read_bytes() == initial_bytes
        context.finish(status="completed")
        assert (context.path / CONFIG_FILE_NAME).read_bytes() == initial_bytes
        assert context.status == "completed"


# ── A6：共享运行上下文 ──


class TestSharedRunContext:
    """A6：注入共享 RunContext 的目录/完成语义与 required_artifacts。"""

    def test_shared_context_keeps_all_points_in_one_run_and_not_finished(
        self, tmp_path: Path,
    ) -> None:
        """注入共享上下文：单点全部写入同一运行目录，且不提前 finish。"""
        entry = _plan_entries([_waveform_config()])[0]
        context = create_run(
            tmp_path / "runs", _make_metadata([entry]),
        )
        experiment, _, _ = _make_experiment(tmp_path, run_context=context)
        experiment.run_single(_test_config())
        assert context.status == "running"
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "running"
        assert [point["id"] for point in manifest["points"]] == ["000001"]
        assert (context.path / "points" / "000001" / METRICS_FILE_NAME).is_file()
        context.finish(status="completed")
        assert _load_manifest(context.path)["status"] == "completed"

    def test_shared_context_does_not_create_extra_run(
        self, tmp_path: Path,
    ) -> None:
        """注入上下文时不额外在 plotter.output_dir 下创建自动运行目录。"""
        entry = _plan_entries([_waveform_config()])[0]
        context = create_run(tmp_path / "runs", _make_metadata([entry]))
        experiment, plotter, _ = _make_experiment(
            tmp_path, run_context=context,
        )
        experiment.run_single(_test_config())
        assert _run_dirs(plotter.output_dir) == []

    def test_custom_analysis_config_from_analyzer_recorded(
        self, tmp_path: Path,
    ) -> None:
        """自定义 AnalysisConfig 必须从 analyzer.config 导出并写入产物。"""
        base = AnalysisConfig.from_yaml()
        custom = replace(
            base, sine_min_cycles=4.0, step_confirmation_s=0.05,
        )
        experiment, plotter, _ = _make_experiment(
            tmp_path, analyzer=MetricsAnalyzer(custom),
        )
        experiment.run_single(_test_config())
        run_dir = _only_run_dir(plotter.output_dir)
        config = _load_config(run_dir)
        assert config["analysis_config"] == asdict(custom)
        manifest = _load_manifest(run_dir)
        assert manifest["points"][0]["analysis_config"] == asdict(custom)

    def test_two_sweeps_in_shared_context_distinct_sweep_ids(
        self, tmp_path: Path,
    ) -> None:
        """共享上下文内同关节两轮扫频：sweep_id 递增且各自登记 Bode。"""
        first_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[1.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        second_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        entries = _plan_entries(first_plan + second_plan)
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                entries,
                mode="sweep",
                output_options={"save_png": True},
                # A02：每轮扫频的 Bode 必须在首次运动前冻结声明。
                required_artifacts=[
                    {"name": "bode", "sweep_index": 1},
                    {"name": "bode", "sweep_index": 2},
                ],
            ),
        )
        experiment, plotter, _ = _make_experiment(
            tmp_path, run_context=context,
        )
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=True,
        )
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[2.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=True,
        )
        assert _run_dirs(plotter.output_dir) == []
        assert context.status == "running"  # 实验不得提前 finish
        manifest = _load_manifest(context.path)
        assert [point["sweep_id"] for point in manifest["points"]] == [
            "000001", "000002",
        ]
        assert [item["sweep_id"] for item in manifest["artifacts"]] == [
            "000001", "000002",
        ]
        for sweep_id in ("000001", "000002"):
            assert (
                context.path / "sweeps" / sweep_id / _BODE_NAME
            ).is_file()
        context.finish(status="completed")
        assert context.status == "completed"

    def test_finish_completed_rejects_missing_required_artifact(
        self, tmp_path: Path,
    ) -> None:
        """required_artifacts 未登记时 finish(completed) 必须拒绝。"""
        config = _waveform_config()
        entry = _plan_entries([config])[0]
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                [entry],
                required_artifacts=[{"name": "bode", "sweep_index": None}],
            ),
        )
        point = context.allocate_point(config, BackendType.SIM, DT, 1.0)
        context.complete_point(point, _analyze(_make_result()), {})
        with pytest.raises(ValueError, match="产物"):
            context.finish(status="completed")

    def test_finish_completed_accepts_registered_required_artifact(
        self, tmp_path: Path,
    ) -> None:
        """登记 required_artifacts 后 finish(completed) 成功。"""
        config = _waveform_config()
        entry = _plan_entries([config])[0]
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                [entry],
                required_artifacts=[{"name": "bode", "sweep_index": None}],
            ),
        )
        artifact_path = context.path / "summary.png"
        artifact_path.write_bytes(b"fake")
        point = context.allocate_point(config, BackendType.SIM, DT, 1.0)
        context.complete_point(point, _analyze(_make_result()), {})
        context.register_artifact("bode", "summary.png")
        context.finish(status="completed")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "completed"
        assert manifest["artifacts"] == [
            {"name": "bode", "relative_path": "summary.png", "sweep_id": None}
        ]

    def test_return_contracts_unchanged(self, tmp_path: Path) -> None:
        """注入上下文不改变 run_single/run_sweep 的返回值契约。"""
        single_entry = _plan_entries([_waveform_config()])[0]
        single_context = create_run(
            tmp_path / "single_runs", _make_metadata([single_entry]),
        )
        experiment, _, _ = _make_experiment(
            tmp_path, run_context=single_context,
        )
        result, metrics = experiment.run_single(_test_config())
        assert isinstance(result, TrackingResult)
        assert isinstance(metrics, Metrics)
        assert result.q_desired.shape[1] == 6
        assert np.isfinite(metrics.rmse_rad)
        single_context.finish(status="completed")

        sweep_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[1.0, 2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        sweep_context = create_run(
            tmp_path / "sweep_runs",
            _make_metadata(
                _plan_entries(sweep_plan), mode="sweep",
            ),
        )
        sweep_experiment, _, _ = _make_experiment(
            tmp_path, run_context=sweep_context,
        )
        sweep = sweep_experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0, 2.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        assert isinstance(sweep, SweepResult)
        assert sweep.frequencies_hz.tolist() == [1.0, 2.0]
        assert len(sweep.individual_metrics) == 2
        sweep_context.finish(status="completed")


# ── recorder / plotter 契约 ──


class TestRecorderContracts:
    """recorder 排他写入与格式契约。"""

    def test_save_npz_existing_file_raises(self, tmp_path: Path) -> None:
        """save_npz 目标已存在时抛 FileExistsError，不覆盖原文件。"""
        path = tmp_path / "tracking.npz"
        path.write_bytes(b"existing")
        with pytest.raises(FileExistsError):
            TrackingRecorder.save_npz(_make_result(), path)
        assert path.read_bytes() == b"existing"

    def test_save_csv_existing_file_raises(self, tmp_path: Path) -> None:
        """save_csv 目标已存在时抛 FileExistsError，不覆盖原文件。"""
        path = tmp_path / "tracking.csv"
        path.write_text("existing", encoding="utf-8")
        with pytest.raises(FileExistsError):
            TrackingRecorder.save_csv(_make_result(), path)
        assert path.read_text(encoding="utf-8") == "existing"

    def test_save_creates_parent_directories(self, tmp_path: Path) -> None:
        """父目录不存在时自动创建（保持历史契约）。"""
        path = tmp_path / "nested" / "deep" / "tracking.csv"
        TrackingRecorder.save_csv(_make_result(), path)
        assert path.is_file()


class TestPlotterContracts:
    """plotter 默认位置与 output_path 覆盖语义。"""

    def test_plot_single_default_location(self, tmp_path: Path) -> None:
        """无 output_path 时仍写入 output_dir 根并返回 Path（历史位置）。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        output = plotter.plot_single(_make_result(), _analyze(_make_result()))
        assert isinstance(output, Path)
        assert output == plotter.output_dir / output.name
        assert output.is_file()

    def test_plot_single_output_path_override(self, tmp_path: Path) -> None:
        """显式 output_path 覆盖默认位置，父目录自动创建。"""
        plotter = ResultPlotter(tmp_path / "root", backend="Agg")
        target = tmp_path / "custom" / "point.png"
        output = plotter.plot_single(
            _make_result(), _analyze(_make_result()), output_path=target,
        )
        assert output == target
        assert target.is_file()
        assert list(plotter.output_dir.glob("*.png")) == []

    def test_plot_bode_default_location(self, tmp_path: Path) -> None:
        """无 output_path 时 Bode 图仍写入 output_dir 根（历史位置）。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        sweep = SweepResult(
            joint_idx=2,
            waveform=WaveformType.SINE,
            amplitude_rad=0.1,
            frequencies_hz=np.array([0.5, 1.0, 2.0]),
            amplitude_ratios=np.array([1.0, 0.9, 0.6]),
            phase_lags_deg=np.array([0.0, -10.0, -40.0]),
            rmses_rad=np.array([0.001, 0.01, 0.05]),
            individual_metrics=[],
        )
        output = plotter.plot_bode(sweep)
        assert output.is_file()
        assert "bode" in output.name

    def test_plot_bode_output_path_override(self, tmp_path: Path) -> None:
        """显式 output_path 覆盖 Bode 图默认位置。"""
        plotter = ResultPlotter(tmp_path / "root", backend="Agg")
        sweep = SweepResult(
            joint_idx=2,
            waveform=WaveformType.SINE,
            amplitude_rad=0.1,
            frequencies_hz=np.array([1.0]),
            amplitude_ratios=np.array([0.9]),
            phase_lags_deg=np.array([-10.0]),
            rmses_rad=np.array([0.01]),
            individual_metrics=[],
        )
        target = tmp_path / "custom" / "bode.png"
        output = plotter.plot_bode(sweep, output_path=target)
        assert output == target
        assert target.is_file()

    def test_show_realtime_display_only_writes_no_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """show_realtime 仅显示：不产生文件且返回 None。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        monkeypatch.setattr(
            "src.joint_test.plotter.plt.show", lambda *args, **kwargs: None,
        )
        result = _make_result()
        output = plotter.show_realtime(result, _analyze(result))
        assert output is None
        assert list(plotter.output_dir.glob("*.png")) == []

    def test_run_single_realtime_popup_creates_no_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """run_single 的 realtime_plot 弹窗不得额外落盘。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        monkeypatch.setattr(
            "src.joint_test.plotter.plt.show", lambda *args, **kwargs: None,
        )
        experiment.run_single(
            _test_config(realtime_plot=True, save_png=False),
        )
        run_dir = _only_run_dir(plotter.output_dir)
        assert list(run_dir.rglob("*.png")) == []
        assert _load_manifest(run_dir)["status"] == "completed"


# ── 编号/时间与频率精度在 run_sweep 层的落点 ──


class TestSweepIdPrecision:
    """run_sweep 层：显示精度相同/重复频点仍得到不同目录。"""

    def test_display_precision_collision_yields_distinct_dirs(
        self, tmp_path: Path,
    ) -> None:
        """1.001Hz/1.004Hz 显示精度碰撞，但点目录必须递增区分。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.001, 1.004],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert [point["id"] for point in manifest["points"]] == [
            "000001", "000002",
        ]
        frequencies = [
            point["effective_config"]["frequency_hz"]
            for point in manifest["points"]
        ]
        assert frequencies == [pytest.approx(1.001), pytest.approx(1.004)]
        assert (run_dir / "points" / "000001").is_dir()
        assert (run_dir / "points" / "000002").is_dir()

    def test_duplicate_frequencies_get_distinct_dirs(
        self, tmp_path: Path,
    ) -> None:
        """重复频率点各自目录，保证不覆盖。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0, 1.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        run_dir = _only_run_dir(plotter.output_dir)
        assert (run_dir / "points" / "000001").is_dir()
        assert (run_dir / "points" / "000002").is_dir()
        assert _load_manifest(run_dir)["status"] == "completed"


# ── A7：执行声明校验（R2/R6） ──


class TestExecutionValidation:
    """A7：共享/注入运行上下文在运动前拒绝配置漂移（review R2/R6）。"""

    def test_analysis_config_mismatch_rejected_before_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """分析配置漂移：在 reset/step 之前 ValueError，快照与清单不变。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config(frequency_hz=1.0)]),
        )
        analyzer = MetricsAnalyzer(
            replace(AnalysisConfig.from_yaml(), sine_min_cycles=7.0),
        )
        experiment, plotter, adapter = _make_experiment(
            tmp_path, run_context=context, analyzer=analyzer,
        )
        reset_calls, step_calls = _count_adapter_calls(monkeypatch, adapter)
        config_path = context.path / CONFIG_FILE_NAME
        config_before = config_path.read_bytes()
        with pytest.raises(ValueError, match="分析配置"):
            experiment.run_single(_test_config(frequency_hz=1.0))
        assert reset_calls == []
        assert step_calls == []
        assert context.status == "running"
        assert config_path.read_bytes() == config_before
        assert _load_manifest(context.path)["points"] == []
        assert not (context.path / "points" / "000001").exists()
        # 拒绝路径不得在构造上下文外另建运行目录（不通过改初始配置迁就）
        assert _run_dirs(plotter.output_dir) == []

    def test_output_option_mismatch_rejected_before_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """输出开关漂移：声明全关而实际要保存时，在任何运动前拒绝。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config()]),
        )
        experiment, _, adapter = _make_experiment(
            tmp_path, run_context=context,
        )
        reset_calls, step_calls = _count_adapter_calls(monkeypatch, adapter)
        with pytest.raises(ValueError, match="输出开关"):
            experiment.run_single(_test_config(save_npz=True))
        assert reset_calls == []
        assert step_calls == []
        assert _load_manifest(context.path)["points"] == []

    def test_base_q_mismatch_rejected_before_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """基础关节角漂移：实际执行 base_q 与运行声明不一致时拒绝。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config()]),
        )
        experiment, _, adapter = _make_experiment(
            tmp_path, run_context=context, base_q=np.ones(6),
        )
        reset_calls, step_calls = _count_adapter_calls(monkeypatch, adapter)
        with pytest.raises(ValueError, match="基础关节角"):
            experiment.run_single(_test_config())
        assert reset_calls == []
        assert step_calls == []
        assert _load_manifest(context.path)["points"] == []

    def test_plan_mismatch_rejected_before_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """计划点配置漂移：在运动前按第 1 个点差异字段拒绝。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config(frequency_hz=1.0)]),
        )
        experiment, _, adapter = _make_experiment(
            tmp_path, run_context=context,
        )
        reset_calls, step_calls = _count_adapter_calls(monkeypatch, adapter)
        with pytest.raises(ValueError, match="第 1 个点"):
            experiment.run_single(_test_config(frequency_hz=2.0))
        assert reset_calls == []
        assert step_calls == []
        assert _load_manifest(context.path)["points"] == []

    def test_matching_declared_context_is_legal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """同配置合法：声明与实际一致时正常执行且不提前 finish。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config(frequency_hz=1.0)]),
        )
        experiment, _, adapter = _make_experiment(
            tmp_path, run_context=context,
        )
        _, step_calls = _count_adapter_calls(monkeypatch, adapter)
        _, metrics = experiment.run_single(_test_config(frequency_hz=1.0))
        assert step_calls  # 合法路径确实运动
        assert metrics.target_joint == 2
        manifest = _load_manifest(context.path)
        assert manifest["points"][0]["status"] == "completed"
        assert context.status == "running"  # 共享上下文不提前结束

    def test_validate_execution_unit_contract(
        self, tmp_path: Path,
    ) -> None:
        """validate_execution 直接契约：一致通过、各字段漂移各自拒绝。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config()]),
        )
        context.validate_execution(
            analysis_config=AnalysisConfig.from_yaml(),
            base_q=BASE_Q,
            output_options=_default_output_options(),
            waveform=_waveform_config(),
            backend=BackendType.SIM,
            dt=DT,
            speed_ratio=1.0,
        )
        with pytest.raises(ValueError, match="基础关节角"):
            context.validate_execution(
                analysis_config=AnalysisConfig.from_yaml(),
                base_q=np.ones(6),
                output_options=_default_output_options(),
            )
        with pytest.raises(ValueError, match="输出开关"):
            context.validate_execution(
                analysis_config=AnalysisConfig.from_yaml(),
                base_q=BASE_Q,
                output_options={**_default_output_options(), "save_npz": True},
            )
        with pytest.raises(ValueError, match="已消费完全部声明计划点"):
            context.validate_execution(
                analysis_config=AnalysisConfig.from_yaml(),
                base_q=BASE_Q,
                output_options=_default_output_options(),
                waveform=_waveform_config(),
                backend=BackendType.SIM,
                dt=DT,
                speed_ratio=1.0,
                point_offset=1,
            )
        context.finish(status="failed", error="测试收尾")
        with pytest.raises(ValueError, match="不能再修改"):
            context.validate_execution(
                analysis_config=AnalysisConfig.from_yaml(),
                base_q=BASE_Q,
                output_options=_default_output_options(),
            )

    def test_run_sweep_output_option_mismatch_rejected_before_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """扫频输出开关漂移：在任何 sweep 分配/运动前拒绝。"""
        context = _make_context(
            tmp_path,
            _plan_entries([_waveform_config(frequency_hz=2.0)]),
            mode="sweep",
            output_options={"save_png": True},
        )
        experiment, _, adapter = _make_experiment(
            tmp_path, run_context=context,
        )
        reset_calls, step_calls = _count_adapter_calls(monkeypatch, adapter)
        with pytest.raises(ValueError, match="输出开关"):
            experiment.run_sweep(
                2, [2.0], 0.1, duration_s=0.2, save_png=False,
            )
        assert reset_calls == []
        assert step_calls == []
        manifest = _load_manifest(context.path)
        assert manifest["sweeps"] == []
        assert manifest["points"] == []

    def test_run_sweep_conflicting_context_rejected_before_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """构造上下文 A 却注入 B：拒绝把一次扫频分裂到两个运行。"""
        plan = _plan_entries([_waveform_config()])
        context_a = _make_context(tmp_path, plan, subdir="runs_a")
        context_b = _make_context(tmp_path, plan, subdir="runs_b")
        experiment, plotter, adapter = _make_experiment(
            tmp_path, run_context=context_a,
        )
        reset_calls, step_calls = _count_adapter_calls(monkeypatch, adapter)
        with pytest.raises(ValueError, match="不一致|分裂"):
            experiment.run_sweep(
                2, [2.0], 0.1, duration_s=0.2, save_png=False,
                run_context=context_b,
            )
        assert reset_calls == []
        assert step_calls == []
        for context in (context_a, context_b):
            manifest = _load_manifest(context.path)
            assert manifest["points"] == []
            assert manifest["sweeps"] == []
        assert _run_dirs(plotter.output_dir) == []

    def test_run_sweep_explicit_context_keeps_single_run(
        self, tmp_path: Path,
    ) -> None:
        """显式 run_context 时全部点写入同一运行，不再自建第二个运行。"""
        context = _make_context(
            tmp_path,
            _plan_entries([_waveform_config(frequency_hz=1.0)]),
            mode="sweep",
            subdir="explicit",
        )
        experiment, plotter, _ = _make_experiment(tmp_path)
        sweep = experiment.run_sweep(
            2, [1.0], 0.1, duration_s=0.2, save_png=False,
            run_context=context,
        )
        assert len(sweep.frequencies_hz) == 1
        manifest = _load_manifest(context.path)
        assert len(manifest["sweeps"]) == 1
        assert manifest["sweeps"][0]["joint_idx"] == 2
        assert len(manifest["points"]) == 1
        assert manifest["points"][0]["sweep_id"] == "000001"
        assert manifest["points"][0]["status"] == "completed"
        assert context.status == "running"
        assert _run_dirs(plotter.output_dir) == []  # 未另建运行目录
        context.finish(status="completed")
        assert _load_manifest(context.path)["status"] == "completed"

    def test_run_sweep_rejects_plan_mismatch_before_home(
        self, tmp_path: Path,
    ) -> None:
        """REAL 扫频：计划不匹配时必须在任何 pre_sweep_home 之前拒绝。"""
        context = _make_context(
            tmp_path,
            _plan_entries([
                _waveform_config(joint_idx=0, frequency_hz=1.0),
            ]),
            mode="sweep",
        )
        adapter = _RealStubAdapter()
        plotter = ResultPlotter(tmp_path / "real_unused", backend="Agg")
        experiment = TrackingExperiment(
            adapter,
            MetricsAnalyzer(),
            plotter,
            DT,
            BASE_Q,
            speed_ratio=1.0,
            backend=BackendType.REAL,
            run_context=context,
        )
        homes: list[str] = []
        with pytest.raises(ValueError, match="第 1 个点"):
            experiment.run_sweep(
                0, [2.0], 0.1, duration_s=0.05, save_png=False,
                pre_sweep_home=lambda: homes.append("motion"),
            )
        assert homes == []
        assert adapter.reset_calls == 0
        assert adapter.step_calls == 0
        manifest = _load_manifest(context.path)
        assert manifest["sweeps"] == []
        assert manifest["points"] == []


    def test_sweep_second_point_allocate_failure_skips_its_home(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """REAL 扫频第 2 点分配失败：该点 home 为 0，第 1 点已完成且运行 failed。"""
        experiment, plotter, adapter = _make_real_stub_experiment(tmp_path)
        homes: list[str] = []
        original_allocate = RunContext.allocate_point
        calls = {"n": 0}

        def _flaky_allocate(
            self: RunContext, *args: Any, **kwargs: Any,
        ) -> PointContext:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("allocate-fail")
            return original_allocate(self, *args, **kwargs)

        monkeypatch.setattr(RunContext, "allocate_point", _flaky_allocate)
        with pytest.raises(OSError, match="allocate-fail"):
            experiment.run_sweep(
                2, [1.0, 2.0], 0.1, duration_s=0.2, save_png=False,
                pre_sweep_home=lambda: homes.append("home"),
            )
        assert homes == ["home"]  # 只有第 1 点（分配成功）回过零
        assert adapter.step_calls > 0  # 第 1 点经真实 stub 执行了运动步
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "failed"
        assert manifest["finished_at_utc"] is not None
        assert [point["status"] for point in manifest["points"]] == [
            "completed", "not_run",
        ]
        assert len(manifest["sweeps"]) == 1
        point1_dir = run_dir / "points" / "000001"
        assert (point1_dir / METRICS_FILE_NAME).is_file()
        assert not (run_dir / "points" / "000002").exists()

    def test_sweep_per_point_order_is_allocate_home_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """REAL 扫频每个点的顺序必须是 allocate_point → home → 运动（R6.1）。"""
        experiment, plotter, adapter = _make_real_stub_experiment(tmp_path)
        events: list[str] = []
        original_allocate = RunContext.allocate_point

        def _traced_allocate(
            self: RunContext, *args: Any, **kwargs: Any,
        ) -> PointContext:
            point = original_allocate(self, *args, **kwargs)
            events.append(f"allocate:{point.point_id}")
            return point

        original_capture = experiment._execute_capture

        def _traced_capture(
            config: TestConfig,
        ) -> tuple[TrackingResult, Metrics, TrackingResult | None]:
            events.append("motion")
            return original_capture(config)

        monkeypatch.setattr(RunContext, "allocate_point", _traced_allocate)
        monkeypatch.setattr(experiment, "_execute_capture", _traced_capture)
        experiment.run_sweep(
            2, [1.0, 2.0], 0.1, duration_s=0.1, save_png=False,
            pre_sweep_home=lambda: events.append("home"),
        )
        assert events == [
            "allocate:000001", "home", "motion",
            "allocate:000002", "home", "motion",
        ]
        assert adapter.step_calls > 0  # 运动步经 REAL 纯桩真实执行
        # A2 输出矩阵：save_png=False 时点级 PNG 与扫频 bode 都不落盘。
        run_dir = _only_run_dir(plotter.output_dir)
        assert not (run_dir / "sweeps" / "000001" / _BODE_NAME).exists()
        assert not list(run_dir.glob("points/*/tracking.png"))
        manifest = _load_manifest(run_dir)
        assert manifest["artifacts"] == []
        assert manifest["status"] == "completed"

    @pytest.mark.parametrize("backend", [BackendType.SIM, BackendType.FAKE])
    def test_sim_and_fake_sweep_ignore_pre_sweep_home(
        self, tmp_path: Path, backend: BackendType,
    ) -> None:
        """SIM/FAKE 后端即使传入 pre_sweep_home 也绝不能调用（R6 回归）。"""
        experiment, plotter, _ = _make_experiment(tmp_path, backend=backend)
        homes: list[str] = []
        sweep = experiment.run_sweep(
            2, [1.0], 0.1, duration_s=0.1, save_png=False,
            pre_sweep_home=lambda: homes.append("unexpected"),
        )
        assert homes == []
        assert sweep.frequencies_hz.tolist() == [1.0]
        manifest = _load_manifest(_only_run_dir(plotter.output_dir))
        assert manifest["status"] == "completed"
        assert manifest["points"][0]["status"] == "completed"


# ── A8：文件账本、终态持久化与严格 JSON（R1/R3/R8） ──


def _patch_manifest_once(
    monkeypatch: pytest.MonkeyPatch,
    *,
    point_status: str,
    message: str,
) -> list[str]:
    """让下一次目标点状态的 manifest 原子写失败一次（其余写正常）。"""
    original_write = artifacts._write_json_atomic
    fired: list[str] = []

    def _once(path: Path, payload: dict[str, Any]) -> None:
        points = payload.get("points") or []
        if (
            path.name == MANIFEST_FILE_NAME
            and payload.get("status") == "running"
            and points
            and points[0].get("status") == point_status
            and not fired
        ):
            fired.append(message)
            raise OSError(message)
        original_write(path, payload)

    monkeypatch.setattr(artifacts, "_write_json_atomic", _once)
    return fired


def _patch_manifest_terminal_writes_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """让所有点/运行终态的 manifest 原子写持续失败（模拟持续不可写）。"""
    original_write = artifacts._write_json_atomic
    failures: list[str] = []

    def _blocked(path: Path, payload: dict[str, Any]) -> None:
        points = payload.get("points") or []
        terminal_point = any(
            point.get("status") in {"completed", "failed", "aborted"}
            for point in points
        )
        if path.name == MANIFEST_FILE_NAME and (
            payload.get("status") in {"completed", "failed", "aborted"}
            or terminal_point
        ):
            failures.append(str(payload.get("status")))
            raise OSError("manifest-blocked")
        original_write(path, payload)

    monkeypatch.setattr(artifacts, "_write_json_atomic", _blocked)
    return failures


class TestArtifactLedger:
    """A8：点级产物唯一账本（R1）。"""

    def test_csv_failure_keeps_npz_in_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """NPZ 已成功、CSV 保存失败：失败清单仍记录已成功 NPZ。"""
        experiment, plotter, _ = _make_experiment(tmp_path)

        def _fail_csv(result: TrackingResult, path: Path) -> None:
            raise OSError("csv-write-fail")

        monkeypatch.setattr(
            TrackingRecorder, "save_csv", staticmethod(_fail_csv),
        )
        with pytest.raises(OSError, match="csv-write-fail"):
            experiment.run_single(
                _test_config(save_npz=True, save_csv=True),
            )
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "failed"
        assert manifest["finished_at_utc"] is not None
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
        }
        assert (run_dir / "points" / "000001" / _POINT_NPZ_NAME).is_file()
        assert not (run_dir / "points" / "000001" / _POINT_CSV_NAME).exists()
        assert "csv-write-fail" in (manifest["error"] or "")

    def test_png_failure_keeps_npz_and_csv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """PNG 绘制失败：账本保留此前已成功的 NPZ 与 CSV。"""
        experiment, plotter, _ = _make_experiment(tmp_path)

        def _fail_png(*args: Any, **kwargs: Any) -> Path:
            raise OSError("png-write-fail")

        monkeypatch.setattr(plotter, "plot_single", _fail_png)
        with pytest.raises(OSError, match="png-write-fail"):
            experiment.run_single(
                _test_config(save_npz=True, save_csv=True, save_png=True),
            )
        run_dir = _only_run_dir(plotter.output_dir)
        point = _load_manifest(run_dir)["points"][0]
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
            "csv": "points/000001/tracking.csv",
        }
        assert (run_dir / "points" / "000001" / _POINT_NPZ_NAME).is_file()
        assert (run_dir / "points" / "000001" / _POINT_CSV_NAME).is_file()
        assert not (run_dir / "points" / "000001" / _POINT_PNG_NAME).exists()

    def test_keyboard_interrupt_keeps_saved_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """保存阶段 KeyboardInterrupt：aborted 点仍记录已成功文件。"""
        experiment, plotter, _ = _make_experiment(tmp_path)

        def _interrupt_csv(result: TrackingResult, path: Path) -> None:
            raise KeyboardInterrupt("保存阶段中断")

        monkeypatch.setattr(
            TrackingRecorder, "save_csv", staticmethod(_interrupt_csv),
        )
        with pytest.raises(KeyboardInterrupt, match="保存阶段中断"):
            experiment.run_single(
                _test_config(save_npz=True, save_csv=True),
            )
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "aborted"
        point = manifest["points"][0]
        assert point["status"] == "aborted"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
        }
        assert (run_dir / "points" / "000001" / _POINT_NPZ_NAME).is_file()

    @pytest.mark.parametrize(
        ("method_name", "writer_path", "suffix"),
        [
            ("save_npz", "src.joint_test.recorder.np.savez_compressed", "npz"),
            ("save_csv", "src.joint_test.recorder.np.savetxt", "csv"),
        ],
    )
    def test_recorder_cleanup_failure_does_not_mask_save_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        method_name: str,
        writer_path: str,
        suffix: str,
    ) -> None:
        """清理未完成文件失败只记录警告，原始保存异常必须原样抛出。"""
        target = tmp_path / f"tracking.{suffix}"

        def _fail_writer(*args: Any, **kwargs: Any) -> None:
            raise OSError("原保存失败")

        def _fail_unlink(self: Path, missing_ok: bool = False) -> None:
            raise OSError("清理失败")

        monkeypatch.setattr(writer_path, _fail_writer)
        monkeypatch.setattr(Path, "unlink", _fail_unlink)
        with (
            caplog.at_level(
                logging.WARNING, logger="src.joint_test.recorder",
            ),
            pytest.raises(OSError, match="原保存失败"),
        ):
            getattr(TrackingRecorder, method_name)(_make_result(), target)
        assert "清理未完成写入的产物失败" in caplog.text
        assert target.exists()  # 清理失败时半成品残留，但原始异常未被掩盖


    def test_complete_manifest_transient_failure_keeps_metrics_ledger(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """场景 A：metrics 写成功、complete manifest 一次失败后仍登记 metrics。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        fired = _patch_manifest_once(
            monkeypatch,
            point_status="completed",
            message="manifest-once-completed",
        )
        with pytest.raises(OSError, match="manifest-once-completed"):
            experiment.run_single(_test_config())
        assert fired == ["manifest-once-completed"]
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "failed"
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "metrics": "points/000001/metrics.json",
        }
        point_dir = run_dir / "points" / "000001"
        assert (point_dir / METRICS_FILE_NAME).is_file()
        assert not (point_dir / _POINT_NPZ_NAME).exists()
        assert not (point_dir / _POINT_CSV_NAME).exists()

    def test_fail_manifest_transient_failure_keeps_npz_ledger(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """场景 B：NPZ 成功、CSV 失败，fail manifest 一次失败后仍登记 npz。"""
        experiment, plotter, _ = _make_experiment(tmp_path)

        def _fail_csv(result: TrackingResult, path: Path) -> None:
            raise OSError("csv-write-fail")

        monkeypatch.setattr(
            TrackingRecorder, "save_csv", staticmethod(_fail_csv),
        )
        fired = _patch_manifest_once(
            monkeypatch,
            point_status="failed",
            message="manifest-once-failed",
        )
        with pytest.raises(OSError, match="csv-write-fail"):
            experiment.run_single(
                _test_config(save_npz=True, save_csv=True),
            )
        assert fired == ["manifest-once-failed"]
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "failed"
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
        }
        point_dir = run_dir / "points" / "000001"
        assert (point_dir / _POINT_NPZ_NAME).is_file()
        assert not (point_dir / _POINT_CSV_NAME).exists()
        assert not (point_dir / METRICS_FILE_NAME).exists()

    def test_shared_complete_manifest_transient_failure_keeps_metrics_ledger(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """共享 context 场景 A：调用方 finish(failed) 仍能落盘已确认 metrics。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config()]),
        )
        experiment, plotter, _ = _make_experiment(
            tmp_path, run_context=context,
        )
        fired = _patch_manifest_once(
            monkeypatch,
            point_status="completed",
            message="manifest-once-completed",
        )
        with pytest.raises(OSError, match="manifest-once-completed"):
            experiment.run_single(_test_config())
        assert fired == ["manifest-once-completed"]
        assert context.status == "running"  # 共享运行不自行 finished
        assert _run_dirs(plotter.output_dir) == []
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "running"
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "metrics": "points/000001/metrics.json",
        }
        context.finish(status="failed", error="manifest-once-completed")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "failed"
        assert manifest["points"][0]["relative_files"] == {
            "metrics": "points/000001/metrics.json",
        }

    def test_shared_fail_manifest_transient_failure_keeps_npz_ledger(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """共享 context 场景 B：后续 finish(failed) 消费已确认 npz。"""
        context = _make_context(
            tmp_path,
            _plan_entries([_waveform_config()]),
            output_options={
                **_default_output_options(),
                "save_npz": True,
                "save_csv": True,
            },
        )
        experiment, plotter, _ = _make_experiment(
            tmp_path, run_context=context,
        )

        def _fail_csv(result: TrackingResult, path: Path) -> None:
            raise OSError("csv-write-fail")

        monkeypatch.setattr(
            TrackingRecorder, "save_csv", staticmethod(_fail_csv),
        )
        fired = _patch_manifest_once(
            monkeypatch,
            point_status="failed",
            message="manifest-once-failed",
        )
        with pytest.raises(OSError, match="csv-write-fail"):
            experiment.run_single(
                _test_config(save_npz=True, save_csv=True),
            )
        assert fired == ["manifest-once-failed"]
        assert context.status == "running"
        assert _run_dirs(plotter.output_dir) == []
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "running"
        point = manifest["points"][0]
        assert point["status"] == "running"  # 点终态写未成功，不得伪装
        assert point["relative_files"] == {}
        context.finish(status="failed", error="csv-write-fail")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "failed"
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
        }
        point_dir = context.path / "points" / "000001"
        assert (point_dir / _POINT_NPZ_NAME).is_file()
        assert not (point_dir / _POINT_CSV_NAME).exists()

    def test_metrics_write_failure_not_registered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """metrics.json 本身写失败：不登记 metrics，原异常抛出且点 failed。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        original_write = artifacts._write_json_atomic

        def _fail_metrics(path: Path, payload: dict[str, Any]) -> None:
            if path.name == METRICS_FILE_NAME:
                raise OSError("metrics-write-fail")
            original_write(path, payload)

        monkeypatch.setattr(
            artifacts, "_write_json_atomic", _fail_metrics,
        )
        with pytest.raises(OSError, match="metrics-write-fail"):
            experiment.run_single(_test_config(save_npz=True))
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "failed"
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
        }
        assert "metrics" not in point["relative_files"]
        point_dir = run_dir / "points" / "000001"
        assert (point_dir / _POINT_NPZ_NAME).is_file()
        assert not (point_dir / METRICS_FILE_NAME).exists()

    def test_direct_api_completed_manifest_failure_keeps_validated_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """直接 API：complete_point 已验证 NPZ 在 completed manifest 一次失败
        后由 finish(failed) 保留，并与已写成功的 metrics 一并落盘（R1-final）。"""
        config = _waveform_config()
        context = _make_context(tmp_path, _plan_entries([config]))
        point = context.allocate_point(config, BackendType.SIM, DT, 1.0)
        npz_path = point.path / _POINT_NPZ_NAME
        npz_path.write_bytes(b"npz-success")  # 模拟调用者已成功写入
        npz_rel = f"points/{point.point_id}/{_POINT_NPZ_NAME}"
        fired = _patch_manifest_once(
            monkeypatch,
            point_status="completed",
            message="manifest-once-completed",
        )
        with pytest.raises(OSError, match="manifest-once-completed"):
            context.complete_point(
                point, _analyze(_make_result()), {"npz": npz_rel},
            )
        assert fired == ["manifest-once-completed"]
        assert point.status == "running"  # 终态未持久化，不得伪装完成
        context.finish(status="failed", error="manifest-once-completed")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "failed"
        entry = manifest["points"][0]
        assert entry["status"] == "failed"
        assert entry["relative_files"] == {
            "npz": npz_rel,
            "metrics": f"points/{point.point_id}/{METRICS_FILE_NAME}",
        }
        assert npz_path.is_file()
        assert (point.path / METRICS_FILE_NAME).is_file()

    def test_direct_api_metrics_failure_keeps_validated_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """直接 API：metrics 原子写失败时已验证 NPZ 仍登记，finish 不登记 metrics。"""
        config = _waveform_config()
        context = _make_context(tmp_path, _plan_entries([config]))
        point = context.allocate_point(config, BackendType.SIM, DT, 1.0)
        npz_path = point.path / _POINT_NPZ_NAME
        npz_path.write_bytes(b"npz-success")  # 模拟调用者已成功写入
        npz_rel = f"points/{point.point_id}/{_POINT_NPZ_NAME}"
        original_write = artifacts._write_json_atomic

        def _fail_metrics(path: Path, payload: dict[str, Any]) -> None:
            if path.name == METRICS_FILE_NAME:
                raise OSError("metrics-write-fail")
            original_write(path, payload)

        monkeypatch.setattr(artifacts, "_write_json_atomic", _fail_metrics)
        with pytest.raises(OSError, match="metrics-write-fail"):
            context.complete_point(
                point, _analyze(_make_result()), {"npz": npz_rel},
            )
        assert point.status == "running"
        context.finish(status="failed", error="metrics-write-fail")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "failed"
        entry = manifest["points"][0]
        assert entry["status"] == "failed"
        assert entry["relative_files"] == {"npz": npz_rel}
        assert npz_path.is_file()
        assert not (point.path / METRICS_FILE_NAME).exists()

    def test_direct_api_invalid_files_not_registered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """直接 API：非法 files 校验失败时 confirmed 账本不登记任何文件。"""
        config = _waveform_config()
        context = _make_context(tmp_path, _plan_entries([config]))
        point = context.allocate_point(config, BackendType.SIM, DT, 1.0)
        missing_rel = f"points/{point.point_id}/missing.npz"
        with pytest.raises(ValueError, match="文件不存在"):
            context.complete_point(
                point, _analyze(_make_result()), {"npz": missing_rel},
            )
        assert point.status == "running"
        context.finish(status="failed", error="files-invalid")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "failed"
        entry = manifest["points"][0]
        assert entry["status"] == "failed"
        assert entry["relative_files"] == {}
        assert not (point.path / METRICS_FILE_NAME).exists()

    def test_persistent_manifest_failure_keeps_running_and_original_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """持续不可写：跑动/点保持 running，csv 原始异常不被 manifest 错误覆盖。"""
        experiment, plotter, _ = _make_experiment(tmp_path)

        def _fail_csv(result: TrackingResult, path: Path) -> None:
            raise OSError("csv-write-fail")

        monkeypatch.setattr(
            TrackingRecorder, "save_csv", staticmethod(_fail_csv),
        )
        failures = _patch_manifest_terminal_writes_failing(monkeypatch)
        with (
            caplog.at_level(
                logging.WARNING, logger="src.joint_test.experiment",
            ),
            pytest.raises(OSError, match="csv-write-fail"),
        ):
            experiment.run_single(
                _test_config(save_npz=True, save_csv=True),
            )
        assert len(failures) >= 2  # 点收尾与运行收尾的 manifest 写均被阻断
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "running"
        assert manifest["finished_at_utc"] is None
        point = manifest["points"][0]
        assert point["status"] == "running"
        assert point["relative_files"] == {}
        assert "写入运行清单失败" in caplog.text
        assert (run_dir / "points" / "000001" / _POINT_NPZ_NAME).is_file()

    def test_shared_persistent_manifest_failure_then_finish_recovers_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """共享运行持续写失败后仍 running；恢复写盘后 finish 落盘已确认 npz。"""
        context = _make_context(
            tmp_path,
            _plan_entries([_waveform_config()]),
            output_options={
                **_default_output_options(),
                "save_npz": True,
                "save_csv": True,
            },
        )
        experiment, _, _ = _make_experiment(
            tmp_path, run_context=context,
        )
        with monkeypatch.context() as patcher:

            def _fail_csv(result: TrackingResult, path: Path) -> None:
                raise OSError("csv-write-fail")

            patcher.setattr(
                TrackingRecorder, "save_csv", staticmethod(_fail_csv),
            )
            failures = _patch_manifest_terminal_writes_failing(patcher)
            with pytest.raises(OSError, match="csv-write-fail"):
                experiment.run_single(
                    _test_config(save_npz=True, save_csv=True),
                )
            assert failures  # 至少一次终态 manifest 写被阻断
        assert context.status == "running"
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "running"
        assert manifest["points"][0]["status"] == "running"
        assert manifest["points"][0]["relative_files"] == {}
        context.finish(status="failed", error="csv-write-fail")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "failed"
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
        }
        point_dir = context.path / "points" / "000001"
        assert (point_dir / _POINT_NPZ_NAME).is_file()
        assert not (point_dir / _POINT_CSV_NAME).exists()

    def test_normal_completion_path_still_completed(
        self, tmp_path: Path,
    ) -> None:
        """正常完成路径回归：run/点 completed，relative_files 含 npz+metrics。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        experiment.run_single(_test_config(save_npz=True))
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "completed"
        point = manifest["points"][0]
        assert point["status"] == "completed"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
            "metrics": "points/000001/metrics.json",
        }


class TestFinishPersistence:
    """A8：finish 只有在清单写盘成功后才提交状态（R3）。"""

    def test_transient_finish_failure_retryable_to_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """completed 写盘一次性失败：内存/磁盘保持 running，可重试 failed。"""
        context, point = _make_completed_point_context(tmp_path)
        original = artifacts._write_json_atomic
        fired = {"done": False}

        def _flaky_write(path: Path, payload: Any) -> None:
            if (
                not fired["done"]
                and isinstance(payload, dict)
                and payload.get("status") == "completed"
            ):
                fired["done"] = True
                raise OSError("transient-final-write")
            original(path, payload)

        monkeypatch.setattr(artifacts, "_write_json_atomic", _flaky_write)
        with pytest.raises(OSError, match="transient-final-write"):
            context.finish(status="completed")
        assert context.status == "running"
        assert _load_manifest(context.path)["status"] == "running"
        assert point.status == "completed"
        context.finish(status="failed", error="transient-final-write")
        assert context.status == "failed"
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "failed"
        assert manifest["error"] == "transient-final-write"
        assert manifest["finished_at_utc"] is not None
        assert manifest["points"][0]["status"] == "completed"
        with pytest.raises(ValueError, match="不能再修改"):
            context.finish(status="failed", error="再次收尾")

    def test_persistent_finish_failure_keeps_running_until_retry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """持续写失败：保持最后成功持久化的 running，恢复后可重试。"""
        context, point = _make_completed_point_context(tmp_path)
        calls = {"n": 0}

        def _always_fail(path: Path, payload: Any) -> None:
            calls["n"] += 1
            raise OSError("disk-full")

        monkeypatch.setattr(artifacts, "_write_json_atomic", _always_fail)
        with pytest.raises(OSError, match="disk-full"):
            context.finish(status="failed", error="disk-full")
        assert calls["n"] == 1
        assert context.status == "running"
        assert point.status == "completed"
        assert _load_manifest(context.path)["status"] == "running"
        monkeypatch.undo()
        context.finish(status="failed", error="disk-full")
        assert context.status == "failed"
        assert _load_manifest(context.path)["status"] == "failed"

    def test_aborted_finish_persists_after_transient_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """aborted 写盘一次性失败后，重试仍可持久化为 aborted。"""
        context, _ = _make_completed_point_context(tmp_path)
        original = artifacts._write_json_atomic
        fired = {"done": False}

        def _flaky_write(path: Path, payload: Any) -> None:
            if (
                not fired["done"]
                and isinstance(payload, dict)
                and payload.get("status") == "aborted"
            ):
                fired["done"] = True
                raise OSError("transient-aborted-write")
            original(path, payload)

        monkeypatch.setattr(artifacts, "_write_json_atomic", _flaky_write)
        with pytest.raises(OSError, match="transient-aborted-write"):
            context.finish(status="aborted", error="Ctrl+C")
        assert context.status == "running"
        assert _load_manifest(context.path)["status"] == "running"
        context.finish(status="aborted", error="Ctrl+C")
        manifest = _load_manifest(context.path)
        assert manifest["status"] == "aborted"
        assert manifest["error"] == "Ctrl+C"
        assert manifest["finished_at_utc"] is not None

    def test_finish_completed_retry_after_transient_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """completed 写盘一次性失败后重试 completed 必须成功。"""
        context, _ = _make_completed_point_context(tmp_path)
        original = artifacts._write_json_atomic
        fired = {"done": False}

        def _flaky_write(path: Path, payload: Any) -> None:
            if (
                not fired["done"]
                and isinstance(payload, dict)
                and payload.get("status") == "completed"
            ):
                fired["done"] = True
                raise OSError("transient-final-write")
            original(path, payload)

        monkeypatch.setattr(artifacts, "_write_json_atomic", _flaky_write)
        with pytest.raises(OSError, match="transient-final-write"):
            context.finish(status="completed")
        context.finish(status="completed")
        assert context.status == "completed"
        assert _load_manifest(context.path)["status"] == "completed"

    def test_sweep_own_run_transient_finish_failure_persists_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """自建扫频运行：completed 收尾一次性失败时磁盘必须落为 failed。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        original = artifacts._write_json_atomic
        fired = {"done": False}

        def _flaky_write(path: Path, payload: Any) -> None:
            if (
                not fired["done"]
                and isinstance(payload, dict)
                and payload.get("status") == "completed"
            ):
                fired["done"] = True
                raise OSError("transient-final-write")
            original(path, payload)

        monkeypatch.setattr(artifacts, "_write_json_atomic", _flaky_write)
        with pytest.raises(OSError, match="transient-final-write"):
            experiment.run_sweep(
                2, [1.0], 0.1, duration_s=0.1, save_png=False,
            )
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "failed"
        assert manifest["finished_at_utc"] is not None
        assert manifest["points"][0]["status"] == "completed"

    def test_sweep_own_run_blocked_finish_keeps_running(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """自建扫频运行：终态写持续失败时磁盘保留最后成功 running。"""
        experiment, plotter, _ = _make_experiment(tmp_path)
        original = artifacts._write_json_atomic

        def _block_final_write(path: Path, payload: Any) -> None:
            if (
                isinstance(payload, dict)
                and payload.get("status") in {"completed", "failed"}
            ):
                raise OSError("final-write-blocked")
            original(path, payload)

        monkeypatch.setattr(
            artifacts, "_write_json_atomic", _block_final_write,
        )
        with pytest.raises(OSError, match="final-write-blocked"):
            experiment.run_sweep(
                2, [1.0], 0.1, duration_s=0.1, save_png=False,
            )
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "running"
        assert manifest["finished_at_utc"] is None
        assert manifest["points"][0]["status"] == "completed"


class TestStrictJson:
    """A8：JSON 序列化边界拒绝非有限指标（R8）。"""

    @pytest.mark.parametrize(
        "value",
        [float("nan"), float("inf"), float("-inf"), np.float32("nan")],
    )
    def test_json_safe_rejects_non_finite(self, value: Any) -> None:
        """NaN/±Inf 在序列化边界直接拒绝，不再静默转 null。"""
        with pytest.raises(ValueError, match="非有限浮点"):
            artifacts._json_safe(value)

    def test_json_safe_keeps_none_and_finite(self) -> None:
        """合法 None 仍为 null，有限浮点原样通过。"""
        assert artifacts._json_safe(None) is None
        assert artifacts._json_safe(1.5) == 1.5

    @pytest.mark.parametrize(
        ("field_name", "bad_value"),
        [("rmse_rad", float("nan")), ("amplitude_ratio", float("inf"))],
    )
    def test_complete_point_rejects_non_finite_metrics(
        self,
        tmp_path: Path,
        field_name: str,
        bad_value: float,
    ) -> None:
        """直接 complete_point：非有限指标写盘拒绝且点保持 running。"""
        context = _make_context(
            tmp_path, _plan_entries([_waveform_config()]),
        )
        point = context.allocate_point(
            _waveform_config(), BackendType.SIM, DT, 1.0,
        )
        metrics = replace(_analyze(_make_result()), **{field_name: bad_value})
        with pytest.raises(ValueError, match="非有限浮点"):
            context.complete_point(point, metrics, {})
        assert point.status == "running"
        assert _load_manifest(context.path)["points"][0]["status"] == "running"
        assert not (point.path / METRICS_FILE_NAME).exists()
        # 点未被破坏：合法指标仍可完成
        context.complete_point(point, _analyze(_make_result()), {})
        assert point.status == "completed"
        assert (point.path / METRICS_FILE_NAME).is_file()

    def test_run_single_nonfinite_metric_marks_point_failed(
        self, tmp_path: Path,
    ) -> None:
        """注入返回损坏指标的分析器：点走失败路径且保留已成功 NPZ。"""
        class _CorruptingAnalyzer(MetricsAnalyzer):
            """返回 NaN rmse 的分析器替身（用于验证序列化边界拒绝）。"""

            def analyze(self, result: TrackingResult) -> Metrics:
                return replace(
                    super().analyze(result), rmse_rad=float("nan"),
                )

        experiment, plotter, _ = _make_experiment(
            tmp_path, analyzer=_CorruptingAnalyzer(),
        )
        with pytest.raises(ValueError, match="非有限浮点"):
            experiment.run_single(_test_config(save_npz=True))
        run_dir = _only_run_dir(plotter.output_dir)
        manifest = _load_manifest(run_dir)
        assert manifest["status"] == "failed"
        point = manifest["points"][0]
        assert point["status"] == "failed"
        assert point["relative_files"] == {
            "npz": "points/000001/tracking.npz",
        }
        assert (run_dir / "points" / "000001" / _POINT_NPZ_NAME).is_file()
        assert not (run_dir / "points" / "000001" / METRICS_FILE_NAME).exists()
        assert "非有限浮点" in (manifest["error"] or "")


# ── A9：绝对路径、Figure 生命周期与非阻塞建议 ──


class TestCreateRunAbsolutePath:
    """A9：create_run 返回绝对运行路径（非阻塞建议 §4）。"""

    def test_relative_output_root_yields_absolute_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """相对 output_root 时 ctx.path 仍为绝对路径且指向同一目录。"""
        monkeypatch.chdir(tmp_path)
        context = create_run(
            Path("relative_runs"),
            _make_metadata(_plan_entries([_waveform_config()])),
        )
        assert context.path.is_absolute()
        assert context.path.parent == (tmp_path / "relative_runs").resolve()
        assert (context.path / CONFIG_FILE_NAME).is_file()


class TestPlotterFigureLifetime:
    """A9：Figure 不泄漏且 show_realtime 先切 backend（非阻塞建议）。"""

    def test_save_figure_closes_on_write_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Figure 保存失败时仍必须关闭画布，不泄漏。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")

        def _fail_save(
            self: Figure, *args: Any, **kwargs: Any,
        ) -> None:
            raise OSError("save-fail")

        monkeypatch.setattr(Figure, "savefig", _fail_save)
        baseline = len(plt.get_fignums())
        with pytest.raises(OSError, match="save-fail"):
            plotter.plot_single(
                _make_result(), _analyze(_make_result()),
                output_path=tmp_path / "point.png",
            )
        assert len(plt.get_fignums()) == baseline
        assert not (tmp_path / "point.png").exists()

    def test_show_realtime_switches_backend_before_render(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """show_realtime 必须先切 backend，再创建 Figure。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        order: list[str] = []
        monkeypatch.setattr(
            "src.joint_test.plotter.matplotlib.get_backend",
            lambda: "agg",
        )
        monkeypatch.setattr(
            "src.joint_test.plotter.plt.switch_backend",
            lambda backend: order.append(f"switch:{backend}"),
        )

        def _render(
            self: ResultPlotter,
            result: TrackingResult,
            metrics: Metrics,
            fake_result: TrackingResult | None = None,
        ) -> Figure:
            order.append("render")
            return Figure()

        monkeypatch.setattr(ResultPlotter, "_render_single_figure", _render)
        monkeypatch.setattr(
            "src.joint_test.plotter.plt.show",
            lambda: order.append("show"),
        )
        result = _make_result()
        assert plotter.show_realtime(result, _analyze(result)) is None
        assert order == ["switch:Agg", "render", "show"]

    def test_show_realtime_closes_on_save_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """show_realtime 保存失败时仍关闭 Figure，异常原样抛出。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")

        def _fail_save(
            self: Figure, *args: Any, **kwargs: Any,
        ) -> None:
            raise OSError("save-fail")

        monkeypatch.setattr(Figure, "savefig", _fail_save)
        monkeypatch.setattr("src.joint_test.plotter.plt.show", lambda: None)
        baseline = len(plt.get_fignums())
        result = _make_result()
        with pytest.raises(OSError, match="save-fail"):
            plotter.show_realtime(
                result, _analyze(result),
                output_path=tmp_path / "realtime.png",
            )
        assert len(plt.get_fignums()) == baseline
        assert not (tmp_path / "realtime.png").exists()


class TestConfigSnapshotRequiredArtifacts:
    """A6/R7：初始 config.json 必须保留 required_artifacts 声明。"""

    def test_config_snapshot_keeps_required_artifacts(
        self, tmp_path: Path,
    ) -> None:
        """含每 sweep bode 的声明写入快照，且后续操作不改写。"""
        required = [
            {"name": "bode", "sweep_index": 1},
            {"name": "bode", "sweep_index": 2},
        ]
        context = _make_context(
            tmp_path,
            _plan_entries([_waveform_config()]),
            mode="sweep",
            required_artifacts=required,
        )
        config = _load_config(context.path)
        assert config["required_artifacts"] == required
        config_path = context.path / CONFIG_FILE_NAME
        before = config_path.read_bytes()
        context.allocate_sweep(2)
        assert config_path.read_bytes() == before


# ── 供调试：确认本机 git 可用（失败时跳过来源断言不适用） ──


@pytest.fixture(scope="module")
def _git_head() -> str:
    """返回当前 worktree HEAD（仅用于确认来源字段可采集）。"""
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parent.parent,
    )
    if completed.returncode != 0:
        pytest.skip("当前环境无法执行 git rev-parse")
    return completed.stdout.strip()


def test_manifest_code_sha_matches_worktree_head(
    tmp_path: Path, _git_head: str,
) -> None:
    """正常环境：清单 code_sha 必须等于当前 worktree HEAD。"""
    context = create_run(
        tmp_path / "runs",
        _make_metadata(_plan_entries([_waveform_config()])),
    )
    manifest = _load_manifest(context.path)
    assert manifest["code_sha"] == _git_head
    assert manifest["code_source_error"] is None
    assert isinstance(manifest["code_dirty"], bool)


# 保留对 AnalysisConfig 的显式引用，避免静态检查误判未使用导入
_ = ANALYSIS_CONTRACT_VERSION
_ = PointContext
_ = sys


class TestBuildRunMetadata:
    """R6/M01：build_run_metadata 是运行级元数据的单点构造入口。"""

    @staticmethod
    def _output_options(*, save_png: bool = False) -> dict[str, bool]:
        """五项输出开关（仅 save_png 可覆盖）。"""
        options = _default_output_options()
        options["save_png"] = save_png
        return options

    def test_single_mode_contract_is_bitwise_stable(self) -> None:
        """single：返回结构与既有 experiment 手工构造逐位一致。"""
        entry = _plan_entries([_waveform_config()])[0]
        metadata = artifacts.build_run_metadata(
            mode="single",
            plan=[entry],
            output_options=self._output_options(),
            base_q=BASE_Q,
            analysis_config=AnalysisConfig.from_yaml(),
        )
        assert list(metadata) == [
            "mode",
            "plan",
            "output_options",
            "base_q",
            "analysis_config",
            "required_artifacts",
        ]
        assert metadata == {
            "mode": "single",
            "plan": [entry],
            "output_options": self._output_options(),
            "base_q": BASE_Q.tolist(),
            "analysis_config": asdict(AnalysisConfig.from_yaml()),
            "required_artifacts": [],
        }

    def test_sweep_mode_declares_bode_only_when_png_and_points(
        self,
    ) -> None:
        """sweep：PNG 开且有点数才要求 sweep_index=1 的 Bode。"""
        entries = _plan_entries(
            [_waveform_config(frequency_hz=2.0), _waveform_config(frequency_hz=3.0)]
        )
        declared = artifacts.build_run_metadata(
            mode="sweep",
            plan=entries,
            output_options=self._output_options(save_png=True),
            base_q=BASE_Q.tolist(),
            analysis_config=asdict(AnalysisConfig.from_yaml()),
            sweep_point_counts=(2,),
        )
        assert declared["required_artifacts"] == [
            {"name": "bode", "sweep_index": 1},
        ]
        off = artifacts.build_run_metadata(
            mode="sweep",
            plan=entries,
            output_options=self._output_options(save_png=False),
            base_q=BASE_Q.tolist(),
            analysis_config=asdict(AnalysisConfig.from_yaml()),
            sweep_point_counts=(2,),
        )
        assert off["required_artifacts"] == []
        empty = artifacts.build_run_metadata(
            mode="sweep",
            plan=[],
            output_options=self._output_options(save_png=True),
            base_q=BASE_Q,
            analysis_config=AnalysisConfig.from_yaml(),
        )
        assert empty["required_artifacts"] == []

    def test_batch_mode_uses_existing_artifact_names(self) -> None:
        """batch：results_csv + 两张汇总图 + 每个非空 sweep 的 Bode。"""
        entries = _plan_entries(
            [
                _waveform_config(joint_idx=2, frequency_hz=1.0),
                _waveform_config(joint_idx=2, frequency_hz=2.0),
                _waveform_config(joint_idx=3, frequency_hz=1.0),
            ]
        )
        metadata = artifacts.build_run_metadata(
            mode="batch",
            plan=entries,
            output_options=self._output_options(save_png=True),
            base_q=BASE_Q,
            analysis_config=AnalysisConfig.from_yaml(),
            sweep_point_counts=(2, 0, 1),
            batch_config_source={
                "path": "configs/batch.yaml",
                "overrides": {"duration_s": 0.1},
            },
        )
        assert list(metadata) == [
            "mode",
            "plan",
            "output_options",
            "base_q",
            "analysis_config",
            "batch_config_source",
            "required_artifacts",
        ]
        assert metadata["required_artifacts"] == [
            {"name": "results_csv", "sweep_index": None},
            {"name": "all_joints_bode", "sweep_index": None},
            {"name": "bandwidth_summary", "sweep_index": None},
            {"name": "bode", "sweep_index": 1},
            {"name": "bode", "sweep_index": 3},
        ]
        no_png = artifacts.build_run_metadata(
            mode="batch",
            plan=entries,
            output_options=self._output_options(save_png=False),
            base_q=BASE_Q,
            analysis_config=AnalysisConfig.from_yaml(),
            sweep_point_counts=(2, 0, 1),
        )
        assert no_png["required_artifacts"] == [
            {"name": "results_csv", "sweep_index": None},
        ]

    def test_plan_copy_does_not_alias_caller(self) -> None:
        """builder 深复制计划条目，调用方后续修改不会污染 metadata。"""
        entry = _plan_entries([_waveform_config()])[0]
        metadata = artifacts.build_run_metadata(
            mode="single",
            plan=[entry],
            output_options=self._output_options(),
            base_q=BASE_Q,
            analysis_config=AnalysisConfig.from_yaml(),
        )
        assert metadata["plan"] is not entry
        entry["effective_config"]["joint_idx"] = 5
        entry["speed_ratio"] = 2.0
        assert metadata["plan"][0]["effective_config"]["joint_idx"] == 2
        assert metadata["plan"][0]["speed_ratio"] == 1.0

    def test_invalid_mode_counts_and_batch_source_rejected(self) -> None:
        """非法 mode/点数/非 batch 的 batch_config_source 必须拒绝。"""
        entries = _plan_entries([_waveform_config()])
        with pytest.raises(ValueError, match="mode"):
            artifacts.build_run_metadata(
                mode="unsupported",
                plan=entries,
                output_options=self._output_options(),
                base_q=BASE_Q,
                analysis_config=AnalysisConfig.from_yaml(),
            )
        with pytest.raises(ValueError, match="sweep_point_counts"):
            artifacts.build_run_metadata(
                mode="single",
                plan=entries,
                output_options=self._output_options(),
                base_q=BASE_Q,
                analysis_config=AnalysisConfig.from_yaml(),
                sweep_point_counts=(2,),
            )
        with pytest.raises(ValueError, match="batch"):
            artifacts.build_run_metadata(
                mode="batch",
                plan=entries,
                output_options=self._output_options(),
                base_q=BASE_Q,
                analysis_config=AnalysisConfig.from_yaml(),
            )
        with pytest.raises(ValueError, match="batch_config_source"):
            artifacts.build_run_metadata(
                mode="single",
                plan=entries,
                output_options=self._output_options(),
                base_q=BASE_Q,
                analysis_config=AnalysisConfig.from_yaml(),
                batch_config_source={"path": "x.yaml"},
            )
        with pytest.raises(ValueError):
            artifacts.build_run_metadata(
                mode="sweep",
                plan=entries,
                output_options=self._output_options(),
                base_q=BASE_Q,
                analysis_config=AnalysisConfig.from_yaml(),
                sweep_point_counts=(-1,),
            )

    def test_builder_output_is_accepted_by_create_run(
        self, tmp_path: Path,
    ) -> None:
        """builder 输出可被 create_run 直接消费并冻结到 config.json。"""
        entries = _plan_entries(
            [_waveform_config(frequency_hz=2.0), _waveform_config(frequency_hz=3.0)]
        )
        metadata = artifacts.build_run_metadata(
            mode="sweep",
            plan=entries,
            output_options=self._output_options(save_png=True),
            base_q=BASE_Q,
            analysis_config=AnalysisConfig.from_yaml(),
            sweep_point_counts=(2,),
        )
        context = create_run(tmp_path / "runs", metadata)
        config = _load_config(context.path)
        assert config["required_artifacts"] == [
            {"name": "bode", "sweep_index": 1},
        ]
        assert config["output_options"]["save_png"] is True

    def test_experiment_delegates_to_shared_builder(
        self, tmp_path: Path,
    ) -> None:
        """experiment._build_run_metadata 委托共享 builder，不再二次推导。"""
        entries = _plan_entries(
            [_waveform_config(frequency_hz=2.0), _waveform_config(frequency_hz=3.0)]
        )
        experiment, _, _ = _make_experiment(tmp_path)
        delegated = experiment._build_run_metadata(
            mode="sweep",
            plan=entries,
            output_options=self._output_options(save_png=True),
            sweep_point_counts=(2,),
        )
        expected = artifacts.build_run_metadata(
            mode="sweep",
            plan=entries,
            output_options=self._output_options(save_png=True),
            base_q=BASE_Q,
            analysis_config=asdict(experiment._analyzer.config),
            sweep_point_counts=(2,),
        )
        assert delegated == expected
        assert delegated["required_artifacts"] == [
            {"name": "bode", "sweep_index": 1},
        ]
