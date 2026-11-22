"""J2a 消费者集成测试：sweep 聚合、绘图缺失值、exp17 截止/CSV/报告。

约束：
- 仅使用 fake/spy 与 tmp_path，不加载 MuJoCo 模型、不启动 RM65Env。
- 不从被测实现内部构造期望值（截止阈值与插值期望由用例手算）。
- 图中断点通过 ``matplotlib.figure.Figure.savefig`` 捕获，plotter 关闭图后仍可断言。
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.figure
import numpy as np
import pytest

from scripts.exp import run_exp17_joint_bandwidth as exp17
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.plotter import ResultPlotter, describe_metric
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.types import (
    BackendType,
    Metrics,
    SweepResult,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)

# 六个可选指标名（冻结契约，顺序无关）
_METRIC_NAMES = (
    "amplitude_ratio",
    "phase_lag_deg",
    "rise_time_s",
    "settling_time_s",
    "overshoot_pct",
    "steady_state_error_rad",
)

# 新 CSV 必须追加的列（顺序冻结：旧列之后按此顺序）
_NEW_CSV_COLS = [
    "analysis_version",
    "analysis_method",
    "analysis_timebase",
    "amplitude_ratio_status",
    "amplitude_ratio_reason",
    "phase_lag_deg_status",
    "phase_lag_deg_reason",
]

_OLD_CSV_COLS = [
    "joint",
    "joint_name",
    "freq_hz",
    "rmse_rad",
    "max_error_rad",
    "mean_error_rad",
    "amplitude_ratio",
    "phase_lag_deg",
]


# ──────────────────────────────── 构造工具 ────────────────────────────────


def _v2_metric(
    *,
    amplitude: tuple[float | None, str, str] = (
        None,
        "unavailable",
        "insufficient_cycles",
    ),
    phase: tuple[float | None, str, str] = (
        None,
        "unavailable",
        "insufficient_cycles",
    ),
    rise: tuple[float | None, str, str] = (
        None,
        "not_applicable",
        "waveform_not_supported",
    ),
    settling: tuple[float | None, str, str] = (
        None,
        "not_applicable",
        "waveform_not_supported",
    ),
    overshoot: tuple[float | None, str, str] = (
        None,
        "not_applicable",
        "waveform_not_supported",
    ),
    sse: tuple[float | None, str, str] = (
        None,
        "not_applicable",
        "waveform_not_supported",
    ),
    waveform: WaveformType = WaveformType.SINE,
    method: str = "sine_lstsq_offset",
    timebase: str = "simulation_time",
    window: tuple[float, float] | None = (1.0, 3.0),
    analysis_version: str | None = "joint_tracking_v2",
    status_map: dict[str, str] | None = None,
    reason_map: dict[str, str] | None = None,
) -> SimpleNamespace:
    """构造 v2 契约的 Metrics 替身（六指标状态全覆盖）。"""
    triples = dict(
        zip(
            _METRIC_NAMES,
            (amplitude, phase, rise, settling, overshoot, sse),
        )
    )
    values = {name: triple[0] for name, triple in triples.items()}
    status = {name: triple[1] for name, triple in triples.items()}
    reasons = {name: triple[2] for name, triple in triples.items()}
    return SimpleNamespace(
        waveform=waveform,
        target_joint=2,
        rmse_rad=0.01,
        max_error_rad=0.02,
        mean_error_rad=0.0,
        rise_time_s=values["rise_time_s"],
        settling_time_s=values["settling_time_s"],
        overshoot_pct=values["overshoot_pct"],
        steady_state_error_rad=values["steady_state_error_rad"],
        amplitude_ratio=values["amplitude_ratio"],
        phase_lag_deg=values["phase_lag_deg"],
        analysis_version=analysis_version,
        analysis_method=method,
        analysis_timebase=timebase,
        analysis_window_s=window,
        metric_status=dict(status) if status_map is None else dict(status_map),
        metric_reasons=(
            dict(reasons) if reason_map is None else dict(reason_map)
        ),
    )


def _legacy_metric(
    *,
    amplitude_ratio: float | None = 0.9,
    phase_lag_deg: float | None = -10.0,
    waveform: WaveformType = WaveformType.SINE,
    analysis_version: str | None = None,
) -> SimpleNamespace:
    """构造旧契约 Metrics 替身（无 v2 状态字典，模拟历史对象）。

    analysis_version=None 表示对象完全没有该属性（真正 legacy）；传入
    字符串可构造“声明了版本但没有状态字典”的历史对象。
    """
    metrics = SimpleNamespace(
        waveform=waveform,
        target_joint=2,
        rmse_rad=0.01,
        max_error_rad=0.02,
        mean_error_rad=0.0,
        amplitude_ratio=amplitude_ratio,
        phase_lag_deg=phase_lag_deg,
        rise_time_s=None,
        settling_time_s=None,
        overshoot_pct=None,
        steady_state_error_rad=None,
    )
    if analysis_version is not None:
        metrics.analysis_version = analysis_version
    return metrics


def _sweep(
    *,
    joint_idx: int = 2,
    frequencies_hz: tuple[float, ...] = (1.0, 2.0),
    amplitude_ratios: tuple[float, ...] | None = None,
    phase_lags_deg: tuple[float, ...] | None = None,
    individual_metrics: list[object] | None = None,
    waveform: WaveformType = WaveformType.SINE,
) -> SweepResult:
    """构造扫频结果，默认全 1 幅值/零相位。"""
    freqs = np.asarray(frequencies_hz, dtype=float)
    amps = (
        np.ones_like(freqs)
        if amplitude_ratios is None
        else np.asarray(amplitude_ratios, dtype=float)
    )
    phases = (
        np.zeros_like(freqs)
        if phase_lags_deg is None
        else np.asarray(phase_lags_deg, dtype=float)
    )
    return SweepResult(
        joint_idx=joint_idx,
        waveform=waveform,
        amplitude_rad=0.1,
        frequencies_hz=freqs,
        amplitude_ratios=amps,
        phase_lags_deg=phases,
        rmses_rad=np.zeros_like(freqs),
        individual_metrics=list(individual_metrics or []),
    )


def _capture_figure(
    monkeypatch: pytest.MonkeyPatch,
    func: Callable[..., object],
    *args: object,
    **kwargs: object,
) -> matplotlib.figure.Figure:
    """调用绘图函数并截获 savefig 的 Figure（plotter 之后会 close）。"""
    captured: list[matplotlib.figure.Figure] = []
    original_savefig = matplotlib.figure.Figure.savefig

    def _spy_savefig(
        self: matplotlib.figure.Figure, *a: object, **k: object
    ) -> object:
        captured.append(self)
        return original_savefig(self, *a, **k)

    monkeypatch.setattr(
        matplotlib.figure.Figure, "savefig", _spy_savefig
    )
    func(*args, **kwargs)
    assert captured, "绘图函数未调用 savefig，无法捕获 Figure"
    return captured[-1]


def _figure_texts(fig: matplotlib.figure.Figure) -> str:
    """拼接 Figure 级文本，便于断言注释/标签。"""
    return " | ".join(text.get_text() for text in fig.texts)


class _StubRobot:
    """RobotAdapter 所需的最小机器人桩（不涉及 MuJoCo）。"""

    def __init__(self) -> None:
        """初始化零位状态。"""
        self.q = np.zeros(6)

    def reset(self, q0: np.ndarray) -> None:
        """记录重置目标位姿。"""
        self.q = np.asarray(q0, dtype=float).copy()

    def step(self, q_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """完美跟踪一步，返回 (q, qdot, wall_time)。"""
        self.q = np.asarray(q_des, dtype=float).copy()
        return self.q, np.zeros(6), 0.0


class _SpyPlotter:
    """记录 plot_bode 收到的 sweep，不写图。"""

    def __init__(self) -> None:
        """初始化空记录。"""
        self.sweeps: list[SweepResult] = []

    def plot_bode(self, sweep: SweepResult) -> Path:
        """记录 sweep 并返回伪路径。"""
        self.sweeps.append(sweep)
        return Path("unused.png")


def _make_sweep_experiment() -> tuple[TrackingExperiment, _SpyPlotter]:
    """构造使用 FAKE 后端且不实际执行的 TrackingExperiment。"""
    adapter = RobotAdapter(_StubRobot(), BackendType.FAKE)
    spy_plotter = _SpyPlotter()
    experiment = TrackingExperiment(
        adapter,
        SimpleNamespace(),
        spy_plotter,
        dt=0.005,
        base_q=np.zeros(6),
        backend=BackendType.FAKE,
    )
    return experiment, spy_plotter


# ─────────────────────────── run_sweep 聚合（NaN） ───────────────────────────


class TestSweepAggregation:
    """run_sweep 必须把 None 映射为 np.nan，并保留真实 0.0。"""

    def test_none_becomes_nan_and_real_zero_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """幅值 0.0/None/0.5 → 0.0/nan/0.5；长度一致。"""
        experiment, spy = _make_sweep_experiment()
        metrics = [
            _legacy_metric(amplitude_ratio=0.0, phase_lag_deg=None),
            _legacy_metric(amplitude_ratio=None, phase_lag_deg=12.0),
            _legacy_metric(amplitude_ratio=0.5, phase_lag_deg=None),
        ]
        calls: list[float] = []

        def _fake_run_single(
            config: TestConfigLike,
        ) -> tuple[object, object]:
            calls.append(config.waveform_cfg.frequency_hz)
            return object(), metrics[len(calls) - 1]

        monkeypatch.setattr(experiment, "run_single", _fake_run_single)
        sweep = experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0, 2.0, 3.0],
            amplitude_rad=0.1,
            duration_s=1.0,
        )

        # 调用顺序与频率保序
        assert calls == [1.0, 2.0, 3.0]
        assert sweep.frequencies_hz.tolist() == [1.0, 2.0, 3.0]
        # None → NaN，真实零保留 0.0
        amps = sweep.amplitude_ratios
        assert amps[0] == 0.0
        assert np.isnan(amps[1])
        assert amps[2] == 0.5
        # 相位同样逐点处理
        phases = sweep.phase_lags_deg
        assert np.isnan(phases[0])
        assert phases[1] == 12.0
        assert np.isnan(phases[2])
        # 长度始终一致
        assert len(sweep.amplitude_ratios) == 3
        assert len(sweep.phase_lags_deg) == 3
        assert len(sweep.rmses_rad) == 3
        assert len(sweep.individual_metrics) == 3
        # 绘图拿到同一 sweep（含 NaN，不把缺失连成线）
        assert spy.sweeps and spy.sweeps[-1] is sweep

    def test_individual_metrics_is_fact_source(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """individual_metrics 原样保留（含状态/原因），不在聚合时丢失。"""
        experiment, _ = _make_sweep_experiment()
        first = _v2_metric(
            amplitude=(0.9, "valid", ""),
            phase=(None, "unavailable", "insufficient_cycles"),
        )
        metrics = [first, _v2_metric()]
        monkeypatch.setattr(
            experiment,
            "run_single",
            lambda config: (object(), metrics[0] if len(metrics) else None),
        )
        sweep = experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[1.0, 2.0],
            amplitude_rad=0.1,
            duration_s=1.0,
        )
        assert sweep.individual_metrics[0] is first
        assert first.metric_reasons["phase_lag_deg"] == "insufficient_cycles"

    def test_empty_sweep_lengths(self) -> None:
        """空频点列表：各数组长度为 0，individual_metrics 为空。"""
        experiment, spy = _make_sweep_experiment()
        sweep = experiment.run_sweep(
            joint_idx=0,
            frequencies_hz=[],
            amplitude_rad=0.1,
            duration_s=1.0,
        )
        assert sweep.amplitude_ratios.shape == (0,)
        assert sweep.phase_lags_deg.shape == (0,)
        assert sweep.individual_metrics == []
        assert spy.sweeps == []

    def test_single_point_length(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """单频点：数组长度 1，None 仍为 NaN。"""
        experiment, _ = _make_sweep_experiment()
        monkeypatch.setattr(
            experiment,
            "run_single",
            lambda config: (
                object(),
                _legacy_metric(amplitude_ratio=None, phase_lag_deg=None),
            ),
        )
        sweep = experiment.run_sweep(
            joint_idx=0,
            frequencies_hz=[0.5],
            amplitude_rad=0.1,
            duration_s=1.0,
        )
        assert sweep.amplitude_ratios.shape == (1,)
        assert np.isnan(sweep.amplitude_ratios[0])
        assert np.isnan(sweep.phase_lags_deg[0])

    def test_real_metrics_contract_roundtrip(self) -> None:
        """真实 Metrics 新字段可被消费者完整读取（契约接线校验）。"""
        metrics = Metrics(
            waveform=WaveformType.SINE,
            target_joint=2,
            rmse_rad=0.01,
            max_error_rad=0.02,
            mean_error_rad=0.0,
            amplitude_ratio=0.9,
            phase_lag_deg=17.0,
            analysis_version="joint_tracking_v2",
            analysis_method="sine_lstsq_offset",
            analysis_timebase="simulation_time",
            analysis_window_s=(1.0, 3.0),
            metric_status={
                "amplitude_ratio": "valid",
                "phase_lag_deg": "valid",
                "rise_time_s": "not_applicable",
                "settling_time_s": "not_applicable",
                "overshoot_pct": "not_applicable",
                "steady_state_error_rad": "not_applicable",
            },
            metric_reasons={
                "amplitude_ratio": "",
                "phase_lag_deg": "",
                "rise_time_s": "waveform_not_supported",
                "settling_time_s": "waveform_not_supported",
                "overshoot_pct": "waveform_not_supported",
                "steady_state_error_rad": "waveform_not_supported",
            },
        )
        assert metrics.analysis_version == "joint_tracking_v2"
        assert set(metrics.metric_status) == set(_METRIC_NAMES)
        row = exp17._metric_csv_row(2, "J2", 2.0, metrics)
        assert row["amplitude_ratio"] == "0.9000"
        assert row["phase_lag_deg"] == "17.00"
        assert row["analysis_version"] == "joint_tracking_v2"


# 仅用于 typing 的轻量别名（测试内部 fake 参数）
TestConfigLike = object


# ─────────────────────── _summarize_cutoff / _find_cutoff ───────────────────────


class TestCutoffEstimate:
    """截止估计纯函数：状态精确边界、不跨缺失插值、相位包裹断点。"""

    def test_estimate_is_immutable_dataclass(self) -> None:
        """CutoffEstimate 不可变，字段与冻结契约一致。"""
        assert dataclasses.is_dataclass(exp17.CutoffEstimate)
        estimate = exp17.CutoffEstimate(
            value_hz=1.5,
            status=exp17.CUTOFF_CROSSED,
            observed_range_hz=(1.0, 2.0),
        )
        assert estimate.value_hz == 1.5
        assert estimate.status == "crossed"
        assert estimate.observed_range_hz == (1.0, 2.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            estimate.value_hz = 2.0  # type: ignore[misc]

    def test_falling_interpolation(self) -> None:
        """幅值下降穿越 0.75：线性插值到 1.5 Hz（冻结用例）。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([1.0, 0.5]),
            0.75,
            direction="falling",
        )
        assert estimate.status == "crossed"
        assert estimate.value_hz == pytest.approx(1.5)
        assert estimate.observed_range_hz == (1.0, 2.0)

    def test_rising_phase_positive_threshold(self) -> None:
        """相位上升穿越 +45°：0°→90° 插值到 1.5 Hz。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([0.0, 90.0]),
            45.0,
            direction="rising",
        )
        assert estimate.status == "crossed"
        assert estimate.value_hz == pytest.approx(1.5)

    def test_negative_phase_does_not_cross_positive_threshold(self) -> None:
        """全负相位滞后不会穿越 +45°（旧 -45° 语义不得复用）。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.0, -90.0, -120.0]),
            45.0,
            direction="rising",
        )
        assert estimate.status == "no_crossing_in_observed_range"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz == (1.0, 3.0)

    def test_missing_between_valid_points_blocks_interpolation(self) -> None:
        """缺失点两侧的相邻有效点不得跨点插值。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, np.nan, 0.5]),
            1.0 / math.sqrt(2.0),
            direction="falling",
        )
        assert estimate.status == "insufficient_data"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz == (1.0, 3.0)

    def test_all_missing(self) -> None:
        """全部缺失：insufficient_data，无观测范围。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([np.nan, np.nan]),
            0.75,
            direction="either",
        )
        assert estimate.status == "insufficient_data"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz is None

    def test_single_valid_point(self) -> None:
        """有效点不足 2：insufficient_data，仍记录观测范围。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([0.75, np.nan]),
            0.75,
            direction="falling",
        )
        assert estimate.status == "insufficient_data"
        assert estimate.observed_range_hz == (1.0, 1.0)

    def test_inf_values_treated_as_missing(self) -> None:
        """Inf 与 NaN 一样视为缺失并保留位置，不得跨段插值。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, np.inf, 0.5]),
            0.75,
            direction="falling",
        )
        assert estimate.status == "insufficient_data"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz == (1.0, 3.0)

    def test_inputs_not_mutated(self) -> None:
        """纯函数：不得修改输入数组（含 NaN 位置）。"""
        freqs = np.array([1.0, 2.0, 3.0])
        values = np.array([1.0, np.nan, 0.5])
        freqs_before = freqs.copy()
        values_before = values.copy()
        exp17._summarize_cutoff(
            freqs, values, 0.75, direction="falling"
        )
        assert np.array_equal(freqs, freqs_before)
        assert np.array_equal(values, values_before, equal_nan=True)

    def test_empty_inputs(self) -> None:
        """空数组合法输入：insufficient_data，无观测范围。"""
        estimate = exp17._summarize_cutoff(
            np.array([]),
            np.array([]),
            0.75,
            direction="either",
        )
        assert estimate.status == "insufficient_data"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz is None

    def test_no_crossing_all_valid(self) -> None:
        """全部有效且未穿越：no_crossing_in_observed_range + 范围。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 0.9, 0.8]),
            0.75,
            direction="falling",
        )
        assert estimate.status == "no_crossing_in_observed_range"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz == (1.0, 3.0)

    def test_starts_beyond_threshold_falling(self) -> None:
        """起点幅值已低于阈值：starts_beyond_threshold，不外推上限。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([0.5, 0.4]),
            1.0 / math.sqrt(2.0),
            direction="falling",
        )
        assert estimate.status == "starts_beyond_threshold"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz == (1.0, 2.0)

    def test_starts_beyond_threshold_rising(self) -> None:
        """相位起点已高于阈值：starts_beyond_threshold。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([60.0, 70.0]),
            45.0,
            direction="rising",
        )
        assert estimate.status == "starts_beyond_threshold"
        assert estimate.value_hz is None

    def test_endpoint_equal_threshold(self) -> None:
        """端点恰等阈值：有相邻有效点才报告，取该端点频率。"""
        # 下降方向：左端恰等阈值 → 1.0 Hz
        left = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([0.75, 0.5]),
            0.75,
            direction="falling",
        )
        assert left.status == "crossed"
        assert left.value_hz == pytest.approx(1.0)

        # 下降方向：右端恰等阈值 → 2.0 Hz
        right = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([1.0, 0.75]),
            0.75,
            direction="falling",
        )
        assert right.status == "crossed"
        assert right.value_hz == pytest.approx(2.0)

        # 两端同值：报左端且不除零
        tied = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([0.75, 0.75]),
            0.75,
            direction="falling",
        )
        assert tied.status == "crossed"
        assert tied.value_hz == pytest.approx(1.0)

    def test_rising_endpoint_equal_threshold(self) -> None:
        """上升方向：[45, 60] 在左端恰等阈值 → 1.0 Hz。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([45.0, 60.0]),
            45.0,
            direction="rising",
        )
        assert estimate.status == "crossed"
        assert estimate.value_hz == pytest.approx(1.0)

    def test_phase_wrapped_boundary_not_interpolated(self) -> None:
        """相位相邻差 ≥180° 视为包裹断点，不插值。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([170.0, -170.0]),
            45.0,
            direction="either",
            phase_wrapped=True,
        )
        assert estimate.status == "insufficient_data"
        assert estimate.value_hz is None
        assert estimate.observed_range_hz == (1.0, 2.0)

    def test_phase_wrapped_false_interpolates_like_plain_series(self) -> None:
        """phase_wrapped=False 时 170→-170 普通插值（不猜测值域）。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([170.0, -170.0]),
            45.0,
            direction="either",
            phase_wrapped=False,
        )
        assert estimate.status == "crossed"
        assert estimate.value_hz == pytest.approx(
            1.0 + (45.0 - 170.0) / (-170.0 - 170.0)
        )

    def test_large_gain_jump_still_interpolated(self) -> None:
        """幅值 200→0.5 的 180° 规则不适用于幅值，仍可插值。"""
        estimate = exp17._summarize_cutoff(
            np.array([1.0, 2.0]),
            np.array([200.0, 0.5]),
            0.75,
            direction="falling",
            phase_wrapped=False,
        )
        assert estimate.status == "crossed"
        # 线性插值：1 + (0.75-200)/(0.5-200) * (2-1)
        expected = 1.0 + (0.75 - 200.0) / (0.5 - 200.0)
        assert estimate.value_hz == pytest.approx(expected)

    def test_observed_range_excludes_missing_edges(self) -> None:
        """观测范围取有效样本 Min/Max 频率。"""
        estimate = exp17._summarize_cutoff(
            np.array([0.5, 1.0, 2.0, 3.0]),
            np.array([np.nan, 1.0, np.nan, 0.5]),
            1.0 / math.sqrt(2.0),
            direction="falling",
        )
        assert estimate.status == "insufficient_data"
        assert estimate.observed_range_hz == (1.0, 3.0)

    def test_find_cutoff_compat_signature(self) -> None:
        """_find_cutoff 保留旧签名：任一方向穿越 + 仅返回值。"""
        assert exp17._find_cutoff(
            np.array([1.0, 2.0]), np.array([1.0, 0.5]), 0.75
        ) == pytest.approx(1.5)
        # 上升亦可（either 语义）
        assert exp17._find_cutoff(
            np.array([1.0, 2.0]), np.array([0.0, 90.0]), 45.0
        ) == pytest.approx(1.5)
        # 缺失点 / 单点 / 无穿越 → None
        assert (
            exp17._find_cutoff(
                np.array([1.0, 2.0, 3.0]),
                np.array([1.0, np.nan, 0.5]),
                0.75,
            )
            is None
        )
        assert (
            exp17._find_cutoff(np.array([1.0]), np.array([1.0]), 0.5) is None
        )
        assert (
            exp17._find_cutoff(
                np.array([1.0, 2.0]), np.array([1.0, 0.9]), 0.75
            )
            is None
        )

    @pytest.mark.parametrize(
        "freqs",
        [
            [2.0, 1.0],  # 逆序
            [1.0, 1.0],  # 重复
            [0.0, 1.0],  # 非正
            [-1.0, 1.0],
            [1.0, np.inf],
            [1.0, np.nan],
            [[1.0, 2.0]],  # 二维
        ],
    )
    def test_invalid_frequencies_raise(self, freqs: object) -> None:
        """频率必须一维、有限、正、严格升序。"""
        values = np.ones(len(freqs))
        with pytest.raises(ValueError):
            exp17._summarize_cutoff(
                np.asarray(freqs, dtype=float),
                values,
                0.75,
                direction="falling",
            )

    @pytest.mark.parametrize(
        "values",
        [
            [1.0],  # 长度不一致
            [[1.0, 2.0], [3.0, 4.0]],  # 二维
        ],
    )
    def test_invalid_values_raise(self, values: object) -> None:
        """values 必须一维且与 freqs 等长。"""
        with pytest.raises(ValueError):
            exp17._summarize_cutoff(
                np.array([1.0, 2.0]),
                np.asarray(values, dtype=float),
                0.75,
                direction="falling",
            )

    @pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
    def test_invalid_threshold_raise(self, threshold: float) -> None:
        """阈值必须有限。"""
        with pytest.raises(ValueError):
            exp17._summarize_cutoff(
                np.array([1.0, 2.0]),
                np.array([1.0, 0.5]),
                threshold,
                direction="falling",
            )

    def test_invalid_direction_raise(self) -> None:
        """direction 仅接受 rising/falling/either。"""
        with pytest.raises(ValueError):
            exp17._summarize_cutoff(
                np.array([1.0, 2.0]),
                np.array([1.0, 0.5]),
                0.75,
                direction="up",  # type: ignore[arg-type]
            )


# ───────────────────────────── _metric_csv_row ─────────────────────────────


class TestMetricCsvRow:
    """CSV 行必须保留旧列、追加元数据列、区分 None 与真实 0。"""

    def test_row_has_old_and_new_columns_in_order(self) -> None:
        """行键顺序 = 旧列 + 新增 7 列（冻结顺序）。"""
        row = exp17._metric_csv_row(2, "J2", 2.0, _legacy_metric())
        assert list(row) == _OLD_CSV_COLS + _NEW_CSV_COLS
        assert exp17.CSV_COLS == list(row)

    def test_none_empty_and_real_zero_written(self) -> None:
        """None → 空字符串；真实 0.0 必须写 0。"""
        row = exp17._metric_csv_row(
            0,
            "J0",
            0.2,
            _legacy_metric(amplitude_ratio=0.0, phase_lag_deg=None),
        )
        assert row["amplitude_ratio"] == "0.0000"
        assert row["phase_lag_deg"] == ""

    def test_metadata_never_empty_for_legacy(self) -> None:
        """旧数据元数据不可为空，统一写 legacy_unspecified/unspecified。"""
        row = exp17._metric_csv_row(1, "J1", 1.0, _legacy_metric())
        assert row["analysis_version"] == "legacy_unspecified"
        assert row["analysis_method"] == "legacy_unspecified"
        assert row["analysis_timebase"] == "unspecified"

    def test_v2_status_and_reason_written(self) -> None:
        """v2 状态与原因原样写入对应列。"""
        metrics = _v2_metric(
            amplitude=(0.9, "valid", ""),
            phase=(None, "unavailable", "insufficient_cycles"),
        )
        row = exp17._metric_csv_row(2, "J2 肘", 2.0, metrics)
        assert row["amplitude_ratio"] == "0.9000"
        assert row["amplitude_ratio_status"] == "valid"
        assert row["amplitude_ratio_reason"] == ""
        assert row["phase_lag_deg"] == ""
        assert row["phase_lag_deg_status"] == "unavailable"
        assert row["phase_lag_deg_reason"] == "insufficient_cycles"
        assert row["analysis_version"] == "joint_tracking_v2"
        assert row["analysis_method"] == "sine_lstsq_offset"
        assert row["analysis_timebase"] == "simulation_time"

    def test_conflicting_status_value_masked(self) -> None:
        """状态 valid 但值缺失 → 保守遮罩为 unavailable。"""
        metrics = _v2_metric(
            amplitude=(None, "valid", ""),
            phase=(0.5, "unavailable", "insufficient_cycles"),
        )
        row = exp17._metric_csv_row(2, "J2", 2.0, metrics)
        assert row["amplitude_ratio"] == ""
        assert row["amplitude_ratio_status"] == "unavailable"
        assert row["phase_lag_deg"] == ""
        assert row["phase_lag_deg_status"] == "unavailable"
        assert row["phase_lag_deg_reason"] == "insufficient_cycles"

    def test_joint_int_and_freq_format(self) -> None:
        """joint 写整数、频率固定 3 位小数。"""
        row = exp17._metric_csv_row(3, "J3", 2.0, _legacy_metric())
        assert row["joint"] == 3
        assert isinstance(row["joint"], int)
        assert row["freq_hz"] == "2.000"


# ───────────────────────────── plot_bode 缺失值 ─────────────────────────────


class TestPlotterBode:
    """Bode 图：NaN 断点保留、状态遮罩、正相位参考线、时间轴注明。"""

    def test_nan_gap_preserved(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """NaN 频点保留为断点（不插成 0，也不连线）。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        sweep = _sweep(
            frequencies_hz=(0.2, 0.5, 1.0, 2.0),
            amplitude_ratios=(1.0, np.nan, 0.85, 0.6),
            phase_lags_deg=(0.0, np.nan, -10.0, -20.0),
            individual_metrics=[],
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        amp_line = fig.axes[0].lines[0]
        phase_line = fig.axes[1].lines[0]
        assert amp_line.get_xdata().tolist() == [0.2, 0.5, 1.0, 2.0]
        assert np.isnan(amp_line.get_ydata()[1])
        assert amp_line.get_ydata()[0] == 1.0
        assert np.isnan(phase_line.get_ydata()[1])
        # NaN 位置绝不写成 0
        assert amp_line.get_ydata()[1] != 0.0

    def test_individual_metrics_mask_wins(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """individual_metrics 为事实来源：状态 unavailable 时遮罩对应点。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        metrics = [
            _v2_metric(amplitude=(0.9, "valid", ""), phase=(0.0, "valid", "")),
            _v2_metric(),
        ]
        sweep = _sweep(
            frequencies_hz=(1.0, 2.0),
            amplitude_ratios=(0.9, 0.8),
            phase_lags_deg=(0.0, -10.0),
            individual_metrics=metrics,
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        amp = fig.axes[0].lines[0].get_ydata()
        assert amp[0] == pytest.approx(0.9)
        assert np.isnan(amp[1])

    def test_conflicting_status_value_masked(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """状态 valid 但值为 None：保守遮罩，不显示扫描数组里的数字。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        metrics = [_v2_metric(amplitude=(None, "valid", ""))]
        sweep = _sweep(
            frequencies_hz=(1.0,),
            amplitude_ratios=(0.9,),
            phase_lags_deg=(0.0,),
            individual_metrics=metrics,
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        assert np.isnan(fig.axes[0].lines[0].get_ydata()[0])

    def test_legacy_values_shown_and_tagged(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """旧有限值可显示，但标注 legacy_unspecified。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        sweep = _sweep(
            frequencies_hz=(1.0, 2.0),
            amplitude_ratios=(0.9, 0.7),
            phase_lags_deg=(-5.0, -20.0),
            individual_metrics=[
                _legacy_metric(),
                _legacy_metric(amplitude_ratio=0.7, phase_lag_deg=-20.0),
            ],
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        assert fig.axes[0].lines[0].get_ydata().tolist() == [0.9, 0.7]
        assert "legacy_unspecified" in _figure_texts(fig)

    def test_phase_reference_lines_positive(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """相位参考线为 +45°/+90°（不再是 -45°/-90°）。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        sweep = _sweep(
            frequencies_hz=(1.0, 2.0),
            individual_metrics=[],
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        ref_y = {
            float(line.get_ydata()[0])
            for line in fig.axes[1].lines[1:]
            if len(line.get_ydata()) == 2
        }
        assert 45.0 in ref_y
        assert 90.0 in ref_y
        assert -45.0 not in ref_y
        assert -90.0 not in ref_y

    def test_axis_label_simulation_timebase(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """仿真时间基准：横轴注明 simulation frequency。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        sweep = _sweep(
            frequencies_hz=(1.0, 2.0),
            individual_metrics=[
                _v2_metric(amplitude=(0.9, "valid", "")),
                _v2_metric(amplitude=(0.8, "valid", "")),
            ],
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        xlabel = fig.axes[1].get_xlabel().lower()
        assert "simulation" in xlabel

    def test_axis_label_real_command_frequency(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """真机时间基准：横轴为 command frequency，并注明响应不可得。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        real_metric = _v2_metric(
            amplitude=(None, "unavailable", "physical_timebase_unverified"),
            phase=(None, "unavailable", "physical_timebase_unverified"),
            timebase="sample_paired_only",
        )
        sweep = _sweep(
            frequencies_hz=(1.0, 2.0),
            amplitude_ratios=(np.nan, np.nan),
            phase_lags_deg=(np.nan, np.nan),
            individual_metrics=[real_metric, real_metric],
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        xlabel = fig.axes[1].get_xlabel().lower()
        assert "command" in xlabel
        texts = _figure_texts(fig).lower()
        assert "unavailable" in texts or "不可得" in texts

    def test_returns_png_path(self, tmp_path: Path) -> None:
        """正常返回保存路径且文件存在。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        sweep = _sweep(individual_metrics=[])
        out = plotter.plot_bode(sweep)
        assert out.exists()
        assert out.name == "bode_j2.png"


# ─────────────────────────── plot_single STEP 时间标签 ───────────────────────────


def _make_tracking_result(
    waveform: WaveformType = WaveformType.STEP,
    *,
    step_target_rad: float = 0.2,
) -> TrackingResult:
    """构造 STEP 跟踪结果（2 s，dt=0.01）。"""
    dt = 0.01
    time = np.arange(0.0, 2.0, dt)
    q_desired = np.zeros((time.size, 6))
    q_actual = np.zeros((time.size, 6))
    q_desired[:, 2] = np.where(time >= 0.5, step_target_rad, 0.0)
    q_actual[:, 2] = q_desired[:, 2]
    qdot_actual = np.zeros((time.size, 6))
    config = WaveformConfig(
        waveform=waveform,
        joint_idx=2,
        frequency_hz=0.0,
        amplitude_rad=0.0,
        offset_rad=0.0,
        duration_s=2.0,
        step_target_rad=step_target_rad,
    )
    return TrackingResult(
        config=config,
        backend=BackendType.SIM,
        dt=dt,
        time=time,
        q_desired=q_desired,
        q_actual=q_actual,
        qdot_actual=qdot_actual,
    )


class TestPlotterSingleStepTimebase:
    """STEP 图时间标签必须依据分析元信息，不混淆命令/仿真时间。"""

    def test_step_simulation_time_label(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """仿真时间基准：图中标注 simulation time。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        result = _make_tracking_result()
        metrics = _v2_metric(
            method="step_observed_response",
            timebase="simulation_time",
            rise=(0.1, "valid", ""),
            settling=(0.3, "valid", ""),
            overshoot=(0.0, "valid", ""),
            sse=(0.0, "valid", ""),
            waveform=WaveformType.STEP,
        )
        fig = _capture_figure(monkeypatch, plotter.plot_single, result, metrics)
        assert "simulation" in _figure_texts(fig).lower()

    def test_step_command_time_label_unavailable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """真机命令时间基准：标注 command time 且响应不可得。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        result = _make_tracking_result()
        metrics = _v2_metric(
            method="time_error_only",
            timebase="sample_paired_only",
            rise=(None, "unavailable", "physical_timebase_unverified"),
            settling=(None, "unavailable", "physical_timebase_unverified"),
            overshoot=(None, "unavailable", "physical_timebase_unverified"),
            sse=(None, "unavailable", "physical_timebase_unverified"),
            waveform=WaveformType.STEP,
        )
        fig = _capture_figure(monkeypatch, plotter.plot_single, result, metrics)
        texts = _figure_texts(fig).lower()
        assert "command" in texts
        assert "unavailable" in texts or "不可得" in texts


# ───────────────────────────── print_metrics ─────────────────────────────


class TestPrintMetrics:
    """终端打印：保留旧标签，显示原因，不伪造数值。"""

    def test_unavailable_reason_printed_not_guessed(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """不可得指标打印状态与原因代码，不显示猜测数值。"""
        metrics = _v2_metric(
            amplitude=(None, "unavailable", "insufficient_cycles"),
            phase=(None, "not_applicable", "waveform_not_supported"),
        )
        ResultPlotter.print_metrics(metrics)
        out = capsys.readouterr().out
        assert "RMSE" in out
        assert "幅值比" in out
        assert "相位滞后" in out
        assert "insufficient_cycles" in out
        assert "waveform_not_supported" in out
        assert "不可得" in out or "不适用" in out
        assert ">12" not in out

    def test_legacy_value_tagged_and_zero_shown(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """旧数据：有限值显示并标 legacy_unspecified；真实 0 显示为 0。"""
        metrics = _legacy_metric(amplitude_ratio=0.0, phase_lag_deg=None)
        ResultPlotter.print_metrics(metrics)
        out = capsys.readouterr().out
        assert "0.0000" in out
        assert "legacy_unspecified" in out
        assert ">12" not in out


# ───────────────────────────── exp17 图表与报告 ─────────────────────────────


# 汇总图来源标注场景（PT-R6-02）：纯 legacy / 纯 v2 / 跨 sweep 混合 /
# 同 sweep 混合 / 未知版本 / 无逐点元数据。
_SOURCE_SCENARIOS = (
    "pure_legacy",
    "pure_v2",
    "cross_mixed",
    "within_mixed",
    "unknown_version",
    "no_individual_metrics",
)


def _source_scenario_sweeps(scenario: str) -> list[SweepResult]:
    """按场景构造扫频结果（幅值 1.0→0.5、相位 0→90，保证两柱均有穿越）。"""
    freqs = (1.0, 2.0)

    def v2_point(analysis_version: str = "joint_tracking_v2") -> SimpleNamespace:
        return _v2_metric(
            amplitude=(1.0, "valid", ""),
            phase=(0.0, "valid", ""),
            analysis_version=analysis_version,
        )

    v2_metrics = [
        _v2_metric(amplitude=(1.0, "valid", ""), phase=(0.0, "valid", "")),
        _v2_metric(amplitude=(0.5, "valid", ""), phase=(90.0, "valid", "")),
    ]
    legacy_metrics = [
        _legacy_metric(amplitude_ratio=1.0, phase_lag_deg=0.0),
        _legacy_metric(amplitude_ratio=0.5, phase_lag_deg=90.0),
    ]
    unknown_metrics = [
        v2_point("joint_tracking_v99"),
        _v2_metric(
            amplitude=(0.5, "valid", ""),
            phase=(90.0, "valid", ""),
            analysis_version="joint_tracking_v99",
        ),
    ]

    def sweep(joint_idx: int, metrics: list[object]) -> SweepResult:
        return _sweep(
            joint_idx=joint_idx,
            frequencies_hz=freqs,
            amplitude_ratios=(1.0, 0.5),
            phase_lags_deg=(0.0, 90.0),
            individual_metrics=metrics,
        )

    if scenario == "pure_legacy":
        return [sweep(1, legacy_metrics)]
    if scenario == "pure_v2":
        return [sweep(0, v2_metrics)]
    if scenario == "cross_mixed":
        return [sweep(0, v2_metrics), sweep(1, legacy_metrics)]
    if scenario == "within_mixed":
        return [sweep(2, [v2_metrics[0], legacy_metrics[1]])]
    if scenario == "unknown_version":
        return [sweep(3, unknown_metrics)]
    if scenario == "no_individual_metrics":
        return [sweep(4, [])]
    raise AssertionError(f"未知场景: {scenario}")


def _joint_legend_labels(fig: matplotlib.figure.Figure) -> list[str]:
    """提取 legend 中按关节命名的标签（排除参考线标签）。"""
    legend = fig.axes[0].get_legend()
    assert legend is not None
    return [
        text.get_text()
        for text in legend.get_texts()
        if text.get_text().startswith("J")
    ]


class TestExp17Figures:
    """exp17 叠加图/柱图：NaN 断点、正相位参考线、无效柱留空。"""

    def test_all_joints_bode_nan_break_and_positive_refs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """叠图保留 NaN 断点，参考线为 +45/+90。"""
        sweeps = [
            _sweep(
                joint_idx=0,
                frequencies_hz=(1.0, 2.0, 3.0),
                amplitude_ratios=(1.0, np.nan, 0.4),
                phase_lags_deg=(0.0, np.nan, 80.0),
                individual_metrics=[
                    _v2_metric(
                        amplitude=(1.0, "valid", ""),
                        phase=(0.0, "valid", ""),
                    ),
                    _v2_metric(),
                    _v2_metric(
                        amplitude=(0.4, "valid", ""),
                        phase=(80.0, "valid", ""),
                    ),
                ],
            ),
            _sweep(
                joint_idx=1,
                frequencies_hz=(1.0, 2.0, 3.0),
                amplitude_ratios=(1.0, 0.9, 0.5),
                phase_lags_deg=(0.0, 20.0, 60.0),
                individual_metrics=[
                    _v2_metric(
                        amplitude=(1.0, "valid", ""),
                        phase=(0.0, "valid", ""),
                    ),
                    _v2_metric(
                        amplitude=(0.9, "valid", ""),
                        phase=(20.0, "valid", ""),
                    ),
                    _v2_metric(
                        amplitude=(0.5, "valid", ""),
                        phase=(60.0, "valid", ""),
                    ),
                ],
            ),
        ]
        out = tmp_path / "bode_all.png"
        fig = _capture_figure(
            monkeypatch, exp17._plot_all_joints_bode, sweeps, out
        )
        assert out.exists()
        amp_lines = [
            line for line in fig.axes[0].lines if len(line.get_ydata()) == 3
        ]
        assert amp_lines, "未绘制幅值折线"
        assert np.isnan(amp_lines[0].get_ydata()[1])
        ref_y = {
            float(line.get_ydata()[0])
            for line in fig.axes[1].lines
            if len(line.get_ydata()) == 2
        }
        assert 45.0 in ref_y
        assert 90.0 in ref_y
        assert -45.0 not in ref_y
        assert "simulation" in fig.axes[1].get_xlabel().lower()

    def test_bandwidth_summary_no_zero_bars_and_status_text(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """缺截止点的柱留空（非 0 高），并附 status 文本。"""
        sweeps = [
            _sweep(
                joint_idx=0,
                frequencies_hz=(1.0, 2.0),
                amplitude_ratios=(1.0, 0.5),
                phase_lags_deg=(0.0, 90.0),
            ),
            _sweep(
                joint_idx=1,
                frequencies_hz=(1.0, 2.0),
                amplitude_ratios=(1.0, 0.9),
                phase_lags_deg=(0.0, 10.0),
            ),
            _sweep(
                joint_idx=2,
                frequencies_hz=(1.0, 2.0, 3.0),
                amplitude_ratios=(1.0, np.nan, 0.5),
                phase_lags_deg=(0.0, np.nan, 90.0),
            ),
            _sweep(
                joint_idx=3,
                frequencies_hz=(1.0, 2.0),
                amplitude_ratios=(np.nan, np.nan),
                phase_lags_deg=(np.nan, np.nan),
            ),
            _sweep(
                joint_idx=4,
                frequencies_hz=(1.0, 2.0),
                amplitude_ratios=(0.5, 0.4),
                phase_lags_deg=(60.0, 70.0),
            ),
            _sweep(
                joint_idx=5,
                frequencies_hz=(1.0, 2.0),
                amplitude_ratios=(1.0, 0.75),
                phase_lags_deg=(0.0, 45.0),
            ),
        ]
        out = tmp_path / "bandwidth.png"
        fig = _capture_figure(
            monkeypatch, exp17._plot_bandwidth_summary, sweeps, out
        )
        assert out.exists()
        heights = [
            patch.get_height() for patch in fig.axes[0].patches
        ]
        assert heights
        # 无效柱必须留空（NaN 高度），绝不能画成 0 柱
        for height in heights:
            assert math.isnan(height) or height > 0.0
        ax_text = " | ".join(
            text.get_text() for text in fig.axes[0].texts
        )
        assert "no_crossing_in_observed_range" in ax_text
        assert "insufficient_data" in ax_text
        assert "starts_beyond_threshold" in ax_text
        assert ">12" not in ax_text

    @pytest.mark.parametrize("scenario", _SOURCE_SCENARIOS)
    def test_all_joints_bode_source_labels(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        scenario: str,
    ) -> None:
        """叠图按逐点分析版本标注来源：纯 v2 不误标、混合/未知保留原标签。"""
        sweeps = _source_scenario_sweeps(scenario)
        out = tmp_path / f"bode_{scenario}.png"
        fig = _capture_figure(
            monkeypatch, exp17._plot_all_joints_bode, sweeps, out
        )
        assert out.exists()
        labels = _joint_legend_labels(fig)
        figure_text = _figure_texts(fig)

        if scenario == "pure_legacy":
            assert all("legacy_unspecified" in label for label in labels)
            assert "legacy_unspecified" in figure_text
        elif scenario == "pure_v2":
            # 纯 v2 不标注来源、不误标 legacy
            assert labels == [f"J{sweep.joint_idx}" for sweep in sweeps]
            assert "legacy" not in figure_text
            assert "joint_tracking_v2" not in figure_text
        elif scenario == "cross_mixed":
            assert labels[0] == "J0"
            assert "legacy_unspecified" in labels[1]
            assert "J1=legacy_unspecified" in figure_text
            assert "J0=" not in figure_text
        elif scenario == "within_mixed":
            # 同一 sweep 内混合：标签同时含两个实际版本
            assert "joint_tracking_v2" in labels[0]
            assert "legacy_unspecified" in labels[0]
            assert "J2=joint_tracking_v2 / legacy_unspecified" in figure_text
        elif scenario == "unknown_version":
            # 未知版本保留实际标签，不洗成 legacy
            assert "joint_tracking_v99" in labels[0]
            assert "legacy_unspecified" not in labels[0]
        else:  # no_individual_metrics：无逐点元数据按 legacy 标注
            assert "legacy_unspecified" in labels[0]
            assert "legacy_unspecified" in figure_text

        # 数值/断点语义不变：幅值折线仍取聚合数组
        amp_line = fig.axes[0].lines[0]
        assert np.allclose(amp_line.get_ydata(), [1.0, 0.5], equal_nan=True)

    @pytest.mark.parametrize("scenario", _SOURCE_SCENARIOS)
    def test_bandwidth_summary_source_labels(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        scenario: str,
    ) -> None:
        """柱图 tick/图注标注来源，且截止数值与柱高语义不变。"""
        sweeps = _source_scenario_sweeps(scenario)
        out = tmp_path / f"bandwidth_{scenario}.png"
        fig = _capture_figure(
            monkeypatch, exp17._plot_bandwidth_summary, sweeps, out
        )
        assert out.exists()
        tick_labels = [
            text.get_text() for text in fig.axes[0].get_xticklabels()
        ]
        figure_text = _figure_texts(fig)
        joined = " | ".join(tick_labels) + " || " + figure_text

        if scenario == "pure_legacy":
            assert all("legacy_unspecified" in label for label in tick_labels)
        elif scenario == "pure_v2":
            assert tick_labels == [f"J{sweep.joint_idx}" for sweep in sweeps]
            assert "legacy" not in joined
            assert "joint_tracking_v2" not in joined
        elif scenario == "cross_mixed":
            assert tick_labels[0] == "J0"
            assert "legacy_unspecified" in tick_labels[1]
            assert "J1=legacy_unspecified" in figure_text
            assert "J0=" not in figure_text
        elif scenario == "within_mixed":
            assert "joint_tracking_v2" in tick_labels[0]
            assert "legacy_unspecified" in tick_labels[0]
            assert "J2=joint_tracking_v2 / legacy_unspecified" in figure_text
        elif scenario == "unknown_version":
            assert "joint_tracking_v99" in tick_labels[0]
            assert "legacy_unspecified" not in tick_labels[0]
        else:
            assert "legacy_unspecified" in tick_labels[0]

        # 截止数值/柱高语义不变：所有柱均有限且与 _sweep_cutoffs 估计一致
        heights = [patch.get_height() for patch in fig.axes[0].patches]
        assert all(math.isfinite(height) and height > 0.0 for height in heights)
        expected: list[float] = []
        for sweep in sweeps:
            amplitude, phase = exp17._sweep_cutoffs(sweep)
            expected.extend([float(amplitude.value_hz), float(phase.value_hz)])
        assert sorted(heights) == pytest.approx(sorted(expected))

    def test_format_cutoff_no_overrange(self) -> None:
        """报告文本：不出现 >12 Hz 外推，无穿越时附有效范围。"""
        crossed = exp17.CutoffEstimate(
            value_hz=1.5,
            status="crossed",
            observed_range_hz=(1.0, 2.0),
        )
        assert exp17._format_cutoff(crossed) == "1.50 Hz"

        no_cross = exp17.CutoffEstimate(
            value_hz=None,
            status="no_crossing_in_observed_range",
            observed_range_hz=(0.2, 12.0),
        )
        text = exp17._format_cutoff(no_cross)
        assert "有效观测范围内未越阈" in text
        assert "0.20" in text and "12.00" in text

        insufficient = exp17.CutoffEstimate(
            value_hz=None,
            status="insufficient_data",
            observed_range_hz=(0.5, 8.0),
        )
        assert "数据不足" in exp17._format_cutoff(insufficient)

        starts = exp17.CutoffEstimate(
            value_hz=None,
            status="starts_beyond_threshold",
            observed_range_hz=(1.0, 2.0),
        )
        text = exp17._format_cutoff(starts)
        assert "起点已越阈" in text
        assert ">12" not in text

    def test_sweep_cutoffs_not_applicable_for_non_sine(self) -> None:
        """非 SINE 或真机时间基准：输出 not_applicable，不调用阈值估计。"""
        chirp = _sweep(
            frequencies_hz=(1.0, 2.0),
            amplitude_ratios=(np.nan, np.nan),
            phase_lags_deg=(np.nan, np.nan),
            waveform=WaveformType.CHIRP,
            individual_metrics=[],
        )
        amp, phase = exp17._sweep_cutoffs(chirp)
        assert amp.status == "not_applicable"
        assert phase.status == "not_applicable"

        # 频率非法但非 SINE/真机：不得触发 ValueError
        real = _sweep(
            frequencies_hz=(2.0, 1.0),
            amplitude_ratios=(1.0, 0.5),
            phase_lags_deg=(0.0, 90.0),
            individual_metrics=[
                _v2_metric(timebase="sample_paired_only"),
                _v2_metric(timebase="sample_paired_only"),
            ],
        )
        amp, phase = exp17._sweep_cutoffs(real)
        assert amp.status == "not_applicable"
        assert phase.status == "not_applicable"


# ───────────────────────────── exp17 main 轻量集成 ─────────────────────────────


class _FakeEnv:
    """RM65Env 替身：记录配置调用，不加载模型。"""

    def __init__(self, **kwargs: object) -> None:
        """接受与真实 RM65Env 相同的关键字参数。"""
        self.kwargs = kwargs
        self.init_q_left: np.ndarray | None = None
        self.calls: list[str] = []

    def configure_actuator_mode(
        self, *args: object, **kwargs: object
    ) -> None:
        """记录执行器模式配置。"""
        self.calls.append("configure_actuator_mode")

    def configure_feedforward(self, enabled: bool) -> None:
        """记录前馈配置。"""
        self.calls.append(f"configure_feedforward:{enabled}")

    def reset(self, q0: np.ndarray) -> None:
        """记录重置。"""
        self.calls.append("reset")


# v2 点指标六状态/原因（自洽，避免被 describe_metric 保守遮罩）
_V2_POINT_STATUS: dict[str, str] = {
    "amplitude_ratio": "valid",
    "phase_lag_deg": "unavailable",
    "rise_time_s": "not_applicable",
    "settling_time_s": "not_applicable",
    "overshoot_pct": "not_applicable",
    "steady_state_error_rad": "not_applicable",
}
_V2_POINT_REASONS: dict[str, str] = {
    "amplitude_ratio": "",
    "phase_lag_deg": "insufficient_cycles",
    "rise_time_s": "waveform_not_supported",
    "settling_time_s": "waveform_not_supported",
    "overshoot_pct": "waveform_not_supported",
    "steady_state_error_rad": "waveform_not_supported",
}


def _fake_amplitude_ratios(joint_idx: int, count: int) -> tuple[float, ...]:
    """按旧 fake 语义给出各频点幅值（数量与频率列表一致）。

    joint0 保持 legacy 真实 0 幅值；joint5 全程高于 -3 dB 阈值（观测范
    围内未越阈）；其余关节由 1.0 降到 0.5 以穿越阈值。
    """
    if joint_idx == 0:
        return tuple(0.0 for _ in range(count))
    pattern = (1.0, 0.9) if joint_idx == 5 else (1.0, 0.5)
    return tuple(pattern[index % len(pattern)] for index in range(count))


def _legacy_point_metrics(joint_idx: int, amplitude_ratio: float) -> Metrics:
    """构造与点有效配置一致的真实 legacy Metrics（无 v2 状态元数据）。"""
    return Metrics(
        waveform=WaveformType.SINE,
        target_joint=joint_idx,
        rmse_rad=0.01,
        max_error_rad=0.02,
        mean_error_rad=0.0,
        amplitude_ratio=amplitude_ratio,
        phase_lag_deg=None,
    )


def _v2_point_metrics(joint_idx: int, amplitude_ratio: float) -> Metrics:
    """构造与点有效配置一致的真实 v2 Metrics（六指标状态自洽）。"""
    return Metrics(
        waveform=WaveformType.SINE,
        target_joint=joint_idx,
        rmse_rad=0.01,
        max_error_rad=0.02,
        mean_error_rad=0.0,
        amplitude_ratio=amplitude_ratio,
        phase_lag_deg=None,
        analysis_version="joint_tracking_v2",
        analysis_method="sine_lstsq_offset",
        analysis_timebase="simulation_time",
        analysis_window_s=(1.0, 3.0),
        metric_status=dict(_V2_POINT_STATUS),
        metric_reasons=dict(_V2_POINT_REASONS),
    )


class _FakeExperiment:
    """TrackingExperiment 替身：消费共享 RunContext 并登记真实 Metrics。"""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """接受真实构造签名，保存 run_context 与本次运行的有效参数。"""
        self.args = args
        # 位置参数第 4 项为 dt；关键字参数携带 base_q/backend/speed_ratio
        self._dt = float(args[3])
        self._base_q = np.asarray(kwargs["base_q"], dtype=float).reshape(-1)
        self._run_context = kwargs["run_context"]
        self._backend = kwargs["backend"]
        self._speed_ratio = float(kwargs["speed_ratio"])

    def run_sweep(self, **kwargs: object) -> SweepResult:
        """按 joint_idx 登记 sweep/点/每 sweep bode 并返回预置 sweep 结果。

        与批量入口声明的计划逐点一致：先 allocate_sweep，再按频率顺序用
        与计划相同的 WaveformConfig 调用 allocate_point，最后用波形/关节
        一致的真实 Metrics 调用 complete_point（files 为空映射，metrics.json
        由 RunContext 自动写盘登记）。R7 之后批量入口要求 ``save_png`` 时
        每个 sweep 的 bode 产物都被登记，因此替身也必须写入并登记
        ``sweeps/<sweep_id>/bode.png``（与真实实验相同的相对路径约定）。
        """
        joint_idx = int(kwargs["joint_idx"])
        frequencies = np.asarray(kwargs["frequencies_hz"], dtype=float)
        amplitude_rad = float(kwargs["amplitude_rad"])
        duration_s = float(kwargs["duration_s"])
        waveform = kwargs["waveform"]
        if not isinstance(waveform, WaveformType):
            waveform = WaveformType(str(waveform))
        amplitudes = _fake_amplitude_ratios(
            joint_idx, int(frequencies.size)
        )

        context = self._run_context
        sweep_id, sweep_dir = context.allocate_sweep(joint_idx)
        metrics: list[Metrics] = []
        for frequency_hz, amplitude_ratio in zip(frequencies, amplitudes):
            config = WaveformConfig(
                waveform=waveform,
                joint_idx=joint_idx,
                frequency_hz=float(frequency_hz),
                amplitude_rad=amplitude_rad,
                offset_rad=float(self._base_q[joint_idx]),
                duration_s=duration_s,
            )
            point = context.allocate_point(
                config, self._backend, self._dt, self._speed_ratio
            )
            metric = (
                _legacy_point_metrics(joint_idx, amplitude_ratio)
                if joint_idx == 0
                else _v2_point_metrics(joint_idx, amplitude_ratio)
            )
            context.complete_point(point, metric, {})
            metrics.append(metric)
        if bool(kwargs.get("save_png", False)) and frequencies.size > 0:
            bode_path = sweep_dir / "bode.png"
            bode_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
            context.register_artifact(
                "bode",
                f"sweeps/{sweep_id}/bode.png",
                sweep_id=sweep_id,
            )
        return _sweep(
            joint_idx=joint_idx,
            frequencies_hz=tuple(float(value) for value in frequencies),
            amplitude_ratios=amplitudes,
            phase_lags_deg=tuple(float("nan") for _ in frequencies),
            individual_metrics=metrics,
        )


class TestExp17Main:
    """main 轻量集成：运行目录/清单/CSV/汇总图/报告一次验证。"""

    def test_main_fake_integration(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """不跑 RM65Env 的 main：新运行目录布局与报告一次验证。"""
        frequency_list = [0.5, 1.0]
        monkeypatch.setattr(exp17, "OUTPUT_DIR", tmp_path)
        monkeypatch.setattr(exp17, "RM65Env", _FakeEnv)
        monkeypatch.setattr(exp17, "TrackingExperiment", _FakeExperiment)
        monkeypatch.setattr(exp17, "FREQUENCIES_HZ", frequency_list)

        run_dir = exp17.main()
        out = capsys.readouterr().out
        expected_points = len(exp17.JOINTS) * len(frequency_list)

        # 运行目录：output_root 下唯一子目录，main 打印绝对路径
        assert run_dir.is_dir()
        assert run_dir.parent == tmp_path
        child_dirs = sorted(
            path for path in tmp_path.iterdir() if path.is_dir()
        )
        assert child_dirs == [run_dir]
        assert f"运行目录: {run_dir.resolve()}" in out

        # config.json：batch 模式与逐点可重建的完整执行计划
        config = json.loads(
            (run_dir / "config.json").read_text(encoding="utf-8")
        )
        assert config["run_mode"] == "batch"
        assert len(config["plan"]) == expected_points
        assert config["output_options"]["save_png"] is True

        # manifest.json：完成状态、点/sweep/产物登记（顶层无 mode 键）
        manifest = json.loads(
            (run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["run_id"] == run_dir.name
        assert "mode" not in manifest
        assert manifest["status"] == "completed"
        assert manifest["error"] is None
        assert len(manifest["points"]) == expected_points
        assert [point["status"] for point in manifest["points"]] == [
            "completed"
        ] * expected_points
        assert len(manifest["sweeps"]) == len(exp17.JOINTS)
        assert [sweep["joint_idx"] for sweep in manifest["sweeps"]] == list(
            exp17.JOINTS
        )
        artifact_paths = {
            (item["name"], item["sweep_id"]): item["relative_path"]
            for item in manifest["artifacts"]
        }
        assert artifact_paths[("results_csv", None)] == "results.csv"
        assert (
            artifact_paths[("all_joints_bode", None)]
            == "figures/all_joints_bode.png"
        )
        assert (
            artifact_paths[("bandwidth_summary", None)]
            == "figures/bandwidth_summary.png"
        )
        # 计划与已分配点逐项一致（12 点可重建）
        assert [
            (
                point["effective_config"],
                point["backend"],
                point["dt"],
                point["speed_ratio"],
            )
            for point in manifest["points"]
        ] == [
            (
                entry["effective_config"],
                entry["backend"],
                entry["dt"],
                entry["speed_ratio"],
            )
            for entry in config["plan"]
        ]
        # 每点 metrics.json 自动登记且真实落盘
        for point in manifest["points"]:
            relative = point["relative_files"]["metrics"]
            assert relative == f"points/{point['id']}/metrics.json"
            assert (run_dir / relative).is_file()
        # 每点/每 sweep 映射：点按关节顺序分配、频点保持输入顺序
        sweep_joint_by_id = {
            entry["id"]: entry["joint_idx"]
            for entry in manifest["sweeps"]
        }
        assert [
            point["effective_config"]["frequency_hz"]
            for point in manifest["points"]
        ] == [
            frequency
            for _ in exp17.JOINTS
            for frequency in frequency_list
        ]
        for index, point in enumerate(manifest["points"]):
            expected_joint = exp17.JOINTS[
                index // len(frequency_list)
            ]
            assert point["id"] == f"{index + 1:06d}"
            assert point["effective_config"]["joint_idx"] == expected_joint
            assert sweep_joint_by_id[point["sweep_id"]] == expected_joint
        # 目录映射：每点一个目录、每 sweep 一个目录
        point_dirs = [
            path
            for path in (run_dir / "points").iterdir()
            if path.is_dir()
        ]
        sweep_dirs = [
            path
            for path in (run_dir / "sweeps").iterdir()
            if path.is_dir()
        ]
        assert len(point_dirs) == expected_points
        assert len(sweep_dirs) == len(exp17.JOINTS)

        # results.csv 位于运行目录，结构与内容保持旧语义
        csv_path = run_dir / "results.csv"
        assert csv_path.is_file()
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == expected_points
        assert list(rows[0]) == _OLD_CSV_COLS + _NEW_CSV_COLS
        # 旧列保持
        assert rows[0]["joint"] == "0"
        assert rows[0]["freq_hz"] == "0.500"
        # 真实 0 写 0，缺失相位留空
        assert rows[0]["amplitude_ratio"] == "0.0000"
        assert rows[0]["phase_lag_deg"] == ""
        assert rows[0]["amplitude_ratio_status"] == "legacy_unspecified"
        # 元数据不可为空
        for row in rows:
            assert row["analysis_version"]
            assert row["analysis_method"]
            assert row["analysis_timebase"]
        # v2 行原因代码保留，幅值随频点真实下降
        v2_row = rows[2]
        assert v2_row["joint"] == "1"
        assert v2_row["amplitude_ratio"] == "1.0000"
        assert v2_row["amplitude_ratio_status"] == "valid"
        assert v2_row["amplitude_ratio_reason"] == ""
        assert v2_row["phase_lag_deg_status"] == "unavailable"
        assert v2_row["phase_lag_deg_reason"] == "insufficient_cycles"
        assert v2_row["analysis_version"] == "joint_tracking_v2"
        assert v2_row["analysis_method"] == "sine_lstsq_offset"
        assert v2_row["analysis_timebase"] == "simulation_time"
        assert rows[3]["amplitude_ratio"] == "0.5000"

        # 汇总图在运行目录 figures/ 下；旧 raw/ 与逐 sweep bode 图不再产生
        assert (run_dir / "figures" / "all_joints_bode.png").is_file()
        assert (run_dir / "figures" / "bandwidth_summary.png").is_file()
        assert not (run_dir / "raw").exists()
        assert not (run_dir / "figures" / "bode_j0.png").exists()
        # 旧布局（产物直接落 OUTPUT_DIR 根）不再出现
        assert not (tmp_path / "results.csv").exists()
        assert not (tmp_path / "figures").exists()
        assert not (tmp_path / "raw").exists()

        # 报告：按状态文本给出观测结论，不含 >12 Hz 外推
        assert "有效观测范围内未越阈" in out
        assert "数据不足" in out
        assert ">12" not in out


# ─────────── Review1/Review2 R1：describe_metric 冲突遮罩（含 R1-remainder） ───────────


_REASON_CASE_VALUES: dict[str, object] = {
    "empty": "",
    "none": None,
    "zero": 0,
    "false": False,
    "bad": "bad",
}


def _v2_field_metric(
    *,
    status: object,
    raw: object,
    reason_case: str,
    metric_name: str = "amplitude_ratio",
) -> SimpleNamespace:
    """构造单字段 v2 替身：status/raw 任意，reason 键按 reason_case 写入或删除。

    ``reason_case="missing"`` 表示状态字典有该指标但原因字典缺键；其余取值见
    ``_REASON_CASE_VALUES``（空串/None/0/False/非空字符串）。
    """
    metrics = _v2_metric()
    metrics.metric_status[metric_name] = status
    setattr(metrics, metric_name, raw)
    if reason_case == "missing":
        del metrics.metric_reasons[metric_name]
    else:
        metrics.metric_reasons[metric_name] = _REASON_CASE_VALUES[reason_case]
    return metrics


# (case_id, status, raw, reason_case, expected_value, expected_status, expected_reason)
_R1_REMAINDER_CASES: list[
    tuple[str, object, object, str, float | None, str, str]
] = [
    # valid：仅“有限 raw + 原因键存在且为空字符串”才合法
    ("valid-finite-empty-reason", "valid", 0.5, "empty", 0.5, "valid", ""),
    ("valid-finite-missing-reason", "valid", 0.5, "missing", None,
     "unavailable", "inconsistent_metric_status"),
    ("valid-finite-none-reason", "valid", 0.5, "none", None,
     "unavailable", "inconsistent_metric_status"),
    ("valid-finite-zero-reason", "valid", 0.5, "zero", None,
     "unavailable", "inconsistent_metric_status"),
    ("valid-finite-false-reason", "valid", 0.5, "false", None,
     "unavailable", "inconsistent_metric_status"),
    ("valid-finite-bad-reason", "valid", 0.5, "bad", None,
     "unavailable", "bad"),
    ("valid-nan-raw", "valid", float("nan"), "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("valid-nan-raw-bad-reason", "valid", float("nan"), "bad", None,
     "unavailable", "bad"),
    ("valid-inf-raw", "valid", float("inf"), "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("valid-none-raw", "valid", None, "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("valid-string-raw", "valid", "bad", "empty", None,
     "unavailable", "inconsistent_metric_status"),
    # 非 valid + raw is None：原因键必须是字符串；空串/具体原因均合法
    ("unavailable-none-specific-reason", "unavailable", None, "bad", None,
     "unavailable", "bad"),
    ("unavailable-none-empty-reason", "unavailable", None, "empty", None,
     "unavailable", ""),
    ("not-applicable-none-empty-reason", "not_applicable", None, "empty", None,
     "not_applicable", ""),
    ("not-applicable-none-missing-reason", "not_applicable", None, "missing",
     None, "unavailable", "inconsistent_metric_status"),
    ("not-applicable-none-none-reason", "not_applicable", None, "none", None,
     "unavailable", "inconsistent_metric_status"),
    ("not-applicable-none-zero-reason", "not_applicable", None, "zero", None,
     "unavailable", "inconsistent_metric_status"),
    ("not-applicable-none-false-reason", "not_applicable", None, "false",
     None, "unavailable", "inconsistent_metric_status"),
    # 非 valid + raw is not None（含 NaN/Inf/字符串）：一律冲突 → unavailable
    ("not-applicable-finite-with-reason", "not_applicable", 0.5, "bad", None,
     "unavailable", "bad"),
    ("not-applicable-finite-no-reason", "not_applicable", 0.5, "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("not-applicable-nan-with-reason", "not_applicable", float("nan"), "bad",
     None, "unavailable", "bad"),
    ("not-applicable-nan-no-reason", "not_applicable", float("nan"), "empty",
     None, "unavailable", "inconsistent_metric_status"),
    ("not-applicable-inf-with-reason", "not_applicable", float("inf"), "bad",
     None, "unavailable", "bad"),
    ("not-applicable-string-raw-none-reason", "not_applicable", "bad", "none",
     None, "unavailable", "inconsistent_metric_status"),
    ("unavailable-finite-raw", "unavailable", -3.5, "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("unavailable-nan-raw-specific", "unavailable", float("nan"), "bad", None,
     "unavailable", "bad"),
    # 状态元数据破损：缺键/非法字符串/非字符串 → 保守 unavailable；
    # 具体字符串原因按 R1“冲突时优先保留具体原因”约定保留。
    ("unknown-status-finite-raw", "VALID?", 0.5, "bad", None,
     "unavailable", "bad"),
    ("unknown-status-none-raw", "VALID?", None, "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("empty-status-none-raw", "", None, "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("nonstring-status-none-raw", 1, None, "empty", None,
     "unavailable", "inconsistent_metric_status"),
    ("none-status-finite-raw", None, 0.5, "empty", None,
     "unavailable", "inconsistent_metric_status"),
]


class TestDescribeMetricMasking:
    """R1：describe_metric 是唯一事实来源，冲突遮罩必须贯穿全部消费链路。"""

    def test_valid_with_nonempty_reason_masked(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """valid 但带非空 reason：不显示数值，保留具体原因。"""
        metrics = _v2_metric(amplitude=(0.5, "valid", "poor_sine_fit"))

        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "poor_sine_fit",
        )
        row = exp17._metric_csv_row(0, "J0", 1.0, metrics)
        assert row["amplitude_ratio"] == ""
        assert row["amplitude_ratio_status"] == "unavailable"
        assert row["amplitude_ratio_reason"] == "poor_sine_fit"

        ResultPlotter.print_metrics(metrics)
        out = capsys.readouterr().out
        assert "poor_sine_fit" in out
        assert "0.5000" not in out

    def test_valid_with_nonempty_reason_masked_in_plot(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Bode 图不得画冲突点：valid+reason 的点遮罩为 NaN。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        sweep = _sweep(
            frequencies_hz=(1.0,),
            amplitude_ratios=(0.5,),
            phase_lags_deg=(0.0,),
            individual_metrics=[
                _v2_metric(amplitude=(0.5, "valid", "poor_sine_fit"))
            ],
        )
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        assert np.isnan(fig.axes[0].lines[0].get_ydata()[0])

    def test_valid_with_nonempty_reason_excluded_from_cutoff(self) -> None:
        """截止估计：冲突点视为缺失，不得跨点插值。"""
        metrics = [
            _v2_metric(amplitude=(1.0, "valid", ""), phase=(0.0, "valid", "")),
            _v2_metric(
                amplitude=(0.5, "valid", "poor_sine_fit"),
                phase=(0.0, "valid", ""),
            ),
            _v2_metric(amplitude=(0.2, "valid", ""), phase=(0.0, "valid", "")),
        ]
        sweep = _sweep(
            frequencies_hz=(1.0, 2.0, 3.0),
            amplitude_ratios=(1.0, 0.5, 0.2),
            phase_lags_deg=(0.0, 0.0, 0.0),
            individual_metrics=metrics,
        )
        amplitude, _ = exp17._sweep_cutoffs(sweep)
        assert amplitude.status == "insufficient_data"
        assert amplitude.value_hz is None
        assert amplitude.observed_range_hz == (1.0, 3.0)

    def test_v2_empty_status_maps_not_legacy(self) -> None:
        """v2 但状态字典为空：不得回退 legacy 显示，必须判 inconsistent。"""
        metrics = _v2_metric(
            amplitude=(0.5, "valid", ""),
            phase=(None, "unavailable", "insufficient_cycles"),
            status_map={},
            reason_map={},
        )
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "inconsistent_metric_status",
        )
        row = exp17._metric_csv_row(0, "J0", 1.0, metrics)
        assert row["analysis_version"] == "joint_tracking_v2"
        assert row["amplitude_ratio"] == ""
        assert row["amplitude_ratio_status"] == "unavailable"
        assert row["amplitude_ratio_reason"] == "inconsistent_metric_status"

    def test_not_applicable_with_finite_value_masked(self) -> None:
        """not_applicable 却携带有限值：不可信，遮罩并保留原因。"""
        metrics = _v2_metric(
            amplitude=(0.5, "not_applicable", "waveform_not_supported")
        )
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "waveform_not_supported",
        )
        row = exp17._metric_csv_row(0, "J0", 1.0, metrics)
        assert row["amplitude_ratio"] == ""
        assert row["amplitude_ratio_status"] == "unavailable"
        assert row["amplitude_ratio_reason"] == "waveform_not_supported"

    def test_missing_status_key_masked(self) -> None:
        """缺少状态条目：保守判 inconsistent，不显示数值。"""
        base = _v2_metric(amplitude=(0.5, "valid", ""))
        status_map = dict(base.metric_status)
        del status_map["amplitude_ratio"]
        metrics = _v2_metric(
            amplitude=(0.5, "valid", ""), status_map=status_map
        )
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "inconsistent_metric_status",
        )

    def test_valid_missing_reason_key_masked(self) -> None:
        """valid 但缺原因条目：协议不完整，保守判 inconsistent。"""
        base = _v2_metric(amplitude=(0.5, "valid", ""))
        reason_map = dict(base.metric_reasons)
        del reason_map["amplitude_ratio"]
        metrics = _v2_metric(
            amplitude=(0.5, "valid", ""), reason_map=reason_map
        )
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "inconsistent_metric_status",
        )

    def test_not_applicable_none_keeps_empty_reason(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """v2 not_applicable + None + 空原因：保留状态与空原因，不标 legacy。"""
        metrics = _v2_metric(amplitude=(None, "not_applicable", ""))
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "not_applicable",
            "",
        )
        row = exp17._metric_csv_row(0, "J0", 1.0, metrics)
        assert row["amplitude_ratio_status"] == "not_applicable"
        assert row["amplitude_ratio_reason"] == ""

        ResultPlotter.print_metrics(metrics)
        out = capsys.readouterr().out
        assert "legacy_unspecified" not in out

    def test_unknown_status_masked(self) -> None:
        """未知状态值：保守判 inconsistent。"""
        base = _v2_metric(amplitude=(0.5, "valid", ""))
        status_map = dict(base.metric_status)
        status_map["amplitude_ratio"] = "VALID?"
        metrics = _v2_metric(
            amplitude=(0.5, "valid", ""), status_map=status_map
        )
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "inconsistent_metric_status",
        )

    @pytest.mark.parametrize("version", [None, "", "legacy_unspecified"])
    def test_truly_legacy_zero_and_missing_kept(
        self, version: str | None
    ) -> None:
        """真正 legacy（无属性/空串/legacy_unspecified）：有限值可显示、0 保留。"""
        metrics = _legacy_metric(
            amplitude_ratio=0.0,
            phase_lag_deg=None,
            analysis_version=version,
        )
        assert describe_metric(metrics, "amplitude_ratio") == (
            0.0,
            "legacy_unspecified",
            "legacy_unspecified",
        )
        assert describe_metric(metrics, "phase_lag_deg") == (
            None,
            "unavailable",
            "legacy_unspecified",
        )
        row = exp17._metric_csv_row(0, "J0", 1.0, metrics)
        assert row["amplitude_ratio"] == "0.0000"
        assert row["amplitude_ratio_status"] == "legacy_unspecified"
        assert row["phase_lag_deg"] == ""

    def test_v2_valid_zero_written_as_zero(self) -> None:
        """v2 valid 真实 0.0：显示 0，不能当缺失。"""
        metrics = _v2_metric(amplitude=(0.0, "valid", ""))
        assert describe_metric(metrics, "amplitude_ratio") == (
            0.0,
            "valid",
            "",
        )
        row = exp17._metric_csv_row(0, "J0", 1.0, metrics)
        assert row["amplitude_ratio"] == "0.0000"
        assert row["amplitude_ratio_status"] == "valid"
        assert row["amplitude_ratio_reason"] == ""

    @pytest.mark.parametrize(
        (
            "status",
            "raw",
            "reason_case",
            "expected_value",
            "expected_status",
            "expected_reason",
        ),
        [case[1:] for case in _R1_REMAINDER_CASES],
        ids=[case[0] for case in _R1_REMAINDER_CASES],
    )
    def test_v2_conflict_matrix(
        self,
        status: object,
        raw: object,
        reason_case: str,
        expected_value: float | None,
        expected_status: str,
        expected_reason: str,
    ) -> None:
        """R1-rest：v2 状态/原值/原因任意组合的完整冲突矩阵。

        判定锚点：raw is not None 即视为“存在原值”；valid 仅在有限原值且原因键存在
        且为空字符串时保留，其余一律遮罩为 unavailable（具体原因优先，否则
        inconsistent_metric_status）。非 valid 且原值存在同理；原值缺失时原因键必须
        是字符串（None/0/False/非 str 视为协议破损）。状态值非法时按冲突处理：
        保守遮罩为 unavailable，且具体字符串原因优先保留。
        """
        metrics = _v2_field_metric(
            status=status, raw=raw, reason_case=reason_case
        )
        value, actual_status, actual_reason = describe_metric(
            metrics, "amplitude_ratio"
        )
        assert actual_status == expected_status, (
            f"status={status!r} raw={raw!r} reason_case={reason_case!r} "
            f"应得状态 {expected_status!r}，实际 {actual_status!r}"
        )
        assert actual_reason == expected_reason, (
            f"status={status!r} raw={raw!r} reason_case={reason_case!r} "
            f"应得原因 {expected_reason!r}，实际 {actual_reason!r}"
        )
        if expected_value is None:
            assert value is None
        else:
            assert value is not None
            assert math.isclose(
                value, expected_value, rel_tol=0.0, abs_tol=1e-12
            )

    def test_not_applicable_nan_conflict_propagation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """not_applicable + NaN 原值：遮罩结果必须贯穿 CSV/绘图/打印/截止四个消费者。

        选择 NaN 而非有限值作代表：证明冲突判定基于 ``raw is not None``，不会因
        NaN 被当成“缺失”而漏遮罩。
        """
        metrics = _v2_metric(
            amplitude=(float("nan"), "not_applicable", "waveform_not_supported")
        )
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "waveform_not_supported",
        )

        row = exp17._metric_csv_row(0, "J0", 1.0, metrics)
        assert row["amplitude_ratio"] == ""
        assert row["amplitude_ratio_status"] == "unavailable"
        assert row["amplitude_ratio_reason"] == "waveform_not_supported"

        sweep = _sweep(
            frequencies_hz=(1.0,),
            amplitude_ratios=(0.5,),
            phase_lags_deg=(0.0,),
            individual_metrics=[metrics],
        )
        plotter = ResultPlotter(tmp_path, backend="Agg")
        fig = _capture_figure(monkeypatch, plotter.plot_bode, sweep)
        assert np.isnan(fig.axes[0].lines[0].get_ydata()[0])

        ResultPlotter.print_metrics(metrics)
        out = capsys.readouterr().out
        assert "waveform_not_supported" in out
        assert "0.5000" not in out

        mixed = _sweep(
            frequencies_hz=(1.0, 2.0, 3.0),
            amplitude_ratios=(1.0, 0.5, 0.2),
            phase_lags_deg=(0.0, 0.0, 0.0),
            individual_metrics=[
                _v2_metric(amplitude=(1.0, "valid", "")),
                metrics,
                _v2_metric(amplitude=(0.2, "valid", "")),
            ],
        )
        amplitude, _phase = exp17._sweep_cutoffs(mixed)
        assert amplitude.status == "insufficient_data"
        assert amplitude.value_hz is None

    @pytest.mark.parametrize(
        "raw",
        [float("nan"), float("inf"), float("-inf")],
        ids=["nan", "inf", "-inf"],
    )
    def test_truly_legacy_nonfinite_raw_keeps_legacy_branch(
        self, raw: float
    ) -> None:
        """真正 legacy 的非有限原值：走 legacy 分支，不按 v2 冲突判 inconsistent。"""
        metrics = _legacy_metric(amplitude_ratio=raw, phase_lag_deg=None)
        assert describe_metric(metrics, "amplitude_ratio") == (
            None,
            "unavailable",
            "legacy_unspecified",
        )


# ─────────────────── Review1 R5：误差线缓存与打印标签 ───────────────────


class TestPlotterErrorLineUsesCurrentArrays:
    """R5：误差线必须用当前 q_desired−q_actual，不得读取过期缓存。"""

    def test_error_line_uses_current_arrays_not_stale_cache(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """构造后修改 q_actual：缓存 tracking_error 仍是旧 0，误差线须反映当前差。"""
        plotter = ResultPlotter(tmp_path, backend="Agg")
        result = _make_tracking_result()
        # 构造后改动实际轨迹；TrackingResult.tracking_error 缓存不会自动更新
        result.q_actual[:, 2] += 0.01
        metrics = _v2_metric(
            method="step_observed_response",
            timebase="simulation_time",
            rise=(0.1, "valid", ""),
            settling=(0.3, "valid", ""),
            overshoot=(0.0, "valid", ""),
            sse=(0.0, "valid", ""),
            waveform=WaveformType.STEP,
        )
        fig = _capture_figure(
            monkeypatch, plotter.plot_single, result, metrics
        )
        error_line = fig.axes[1].lines[0]
        paired_error = result.q_desired[:, 2] - result.q_actual[:, 2]
        assert np.allclose(error_line.get_ydata(), paired_error)
        assert not np.allclose(error_line.get_ydata(), result.tracking_error)


class TestPrintMetricsSignLabels:
    """R5：打印不得声称固定 ±2% 稳定带，并明确 actual-target / des-act。"""

    def test_no_fixed_percent_settling_band_and_sign_labels(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """STEP 指标打印：无固定百分比带，稳定误差/平均误差标注符号方向。"""
        metrics = _v2_metric(
            method="step_observed_response",
            timebase="simulation_time",
            rise=(0.1, "valid", ""),
            settling=(0.3, "valid", ""),
            overshoot=(0.0, "valid", ""),
            sse=(-0.005, "valid", ""),
            waveform=WaveformType.STEP,
        )
        ResultPlotter.print_metrics(metrics)
        out = capsys.readouterr().out

        assert "±2%" not in out
        settling_lines = [
            line
            for line in out.splitlines()
            if "Settling time" in line or "稳定时间" in line
        ]
        assert settling_lines
        assert all("%" not in line for line in settling_lines)
        assert "(actual-target)" in out
        assert "(des-act)" in out
