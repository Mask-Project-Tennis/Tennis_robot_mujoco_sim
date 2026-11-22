"""exp17: 单关节跟踪带宽表征 — 6 关节 × 8 频率正弦扫频。

调用 TrackingExperiment API 逐关节运行扫频，收集 SweepResult 指标，
写 results.csv + 生成对比汇总图（6 关节叠加 Bode + 观测截止频率柱状图）。

J2a 消费者契约：
- 截止频率由纯函数 ``_summarize_cutoff`` 给出不可变 ``CutoffEstimate``；
  仅连续相邻有效点之间插值，缺失点不跨段连线。
- 幅值方向 falling、阈值 1/√2（-3 dB）；相位方向 rising、阈值 +45°。
- 缺失值由 NaN 承载，图中断开；绝不能把缺失点画成 0 或外推超量程。
- 指标有效性统一经 ``plotter.describe_metric`` 判定：v2 状态/原因/数值冲突、
  缺状态等情况保守遮罩为 unavailable，再进入 CSV、绘图断点与截止计算
  （CSV 列与截止算法契约不变）。
- CSV 保留旧列，追加分析版本/方法/时间基准与幅值/相位状态和原因代码。
"""
from __future__ import annotations

import csv
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

# sys.path 注入（脚本位于 scripts/exp/）
_PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT))

from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.plotter import (
    ResultPlotter,
    analysis_metadata,
    configure_frequency_axis,
    describe_metric,
    frequency_axis_label,
    metric_text,
    sweep_metric_array,
    sweep_timebase,
)
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.types import (
    BackendType,
    Metrics,
    SweepResult,
    WaveformType,
)
from src.robot.constants import DT, INIT_Q, KD, KP
from src.sim.rm65_env import RM65Env

logger = logging.getLogger(__name__)

# ─── 常量 ──────────────────────────────────────────────────
OUTPUT_DIR = _PROJECT / "experiment_data" / "exp17_joint_bandwidth"
JOINTS = [0, 1, 2, 3, 4, 5]
JOINT_NAMES = ["J0 肩偏航", "J1 肩俯仰", "J2 肘", "J3 腕1", "J4 腕2", "J5 腕3"]
FREQUENCIES_HZ = [0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
AMPLITUDE_RAD = 0.1
DURATION_S = 3.0

# 截止判定阈值（冻结契约：幅值 -3 dB，相位 +45°）
AMPLITUDE_CUTOFF_THRESHOLD = 1.0 / math.sqrt(2.0)
PHASE_CUTOFF_THRESHOLD_DEG = 45.0
# 相位包裹断点：相邻差绝对值达到 180° 视为跨越 ±180° 边界，不插值
PHASE_WRAP_BREAK_DEG = 180.0

# 截止估计状态（冻结枚举字符串）
CUTOFF_CROSSED = "crossed"
CUTOFF_NO_CROSSING = "no_crossing_in_observed_range"
CUTOFF_INSUFFICIENT = "insufficient_data"
CUTOFF_STARTS_BEYOND = "starts_beyond_threshold"
CUTOFF_NOT_APPLICABLE = "not_applicable"

# CSV 旧列（顺序不得改）
OLD_CSV_COLS = [
    "joint",
    "joint_name",
    "freq_hz",
    "rmse_rad",
    "max_error_rad",
    "mean_error_rad",
    "amplitude_ratio",
    "phase_lag_deg",
]
# CSV 追加列（顺序冻结）
METADATA_CSV_COLS = [
    "analysis_version",
    "analysis_method",
    "analysis_timebase",
    "amplitude_ratio_status",
    "amplitude_ratio_reason",
    "phase_lag_deg_status",
    "phase_lag_deg_reason",
]
CSV_COLS = OLD_CSV_COLS + METADATA_CSV_COLS


@dataclass(frozen=True)
class CutoffEstimate:
    """截止频率估计的不可变结果。

    Attributes:
        value_hz: 插值得到的穿越频率 (Hz)；未穿越/数据不足/不适用时为 None。
        status: 状态字符串，取值 crossed/no_crossing_in_observed_range/
            insufficient_data/starts_beyond_threshold/not_applicable。
        observed_range_hz: 有效样本覆盖的频率范围 (min, max)；无有效样本时为
            None。缺失点不参与范围，也不允许跨缺失段插值。
    """

    value_hz: float | None
    status: str
    observed_range_hz: tuple[float, float] | None


def _as_float_vector(values: np.ndarray, name: str) -> np.ndarray:
    """把输入转换为浮点一维数组并校验维度。

    Args:
        values: 待转换的数组/序列。
        name: 字段名（用于错误消息）。

    Returns:
        转换后的一维浮点数组。

    Raises:
        ValueError: 无法转换为数值或不是一维数组。
    """
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数值数组，得到 {values!r}") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组，得到 ndim={array.ndim}")
    return array


def _validate_cutoff_inputs(
    freqs: np.ndarray,
    values: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """校验截止估计输入：频率正且严格升序、长度一致、阈值有限。

    Args:
        freqs: 频率序列。
        values: 指标值序列（可含 NaN/Inf 表示缺失）。
        threshold: 目标阈值。

    Returns:
        (freqs, values, threshold) 的规范浮点形式。

    Raises:
        ValueError: 维度、长度、频率单调性/正性/有限性或阈值非法。
    """
    freq_array = _as_float_vector(freqs, "freqs")
    value_array = _as_float_vector(values, "values")
    if freq_array.size != value_array.size:
        raise ValueError(
            "freqs 与 values 长度必须一致: "
            f"{freq_array.size} vs {value_array.size}"
        )
    if freq_array.size:
        if not np.all(np.isfinite(freq_array)):
            raise ValueError("freqs 含 NaN/Inf，频率必须有限")
        if not np.all(freq_array > 0.0):
            raise ValueError("freqs 必须全部为正频率")
        if freq_array.size > 1 and not np.all(np.diff(freq_array) > 0.0):
            raise ValueError(
                "freqs 必须是严格升序（不自动排序、不合并重复频率）"
            )
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"threshold 必须是实数，得到 {threshold!r}") from exc
    if not np.isfinite(threshold_value):
        raise ValueError(f"threshold 必须是有限值，得到 {threshold_value!r}")
    return freq_array, value_array, threshold_value


def _has_direction_crossing(
    left_value: float,
    right_value: float,
    threshold: float,
    direction: Literal["rising", "falling", "either"],
) -> bool:
    """判断相邻两点是否按指定方向穿越阈值（端点恰等阈值视为穿越）。

    Args:
        left_value: 左侧有效值。
        right_value: 右侧有效值。
        threshold: 目标阈值。
        direction: rising/falling/either。

    Returns:
        是否穿越。
    """
    if direction == "falling":
        return left_value >= threshold >= right_value
    if direction == "rising":
        return left_value <= threshold <= right_value
    return (left_value - threshold) * (right_value - threshold) <= 0.0


def _interpolate_crossing(
    left_freq: float,
    right_freq: float,
    left_value: float,
    right_value: float,
    threshold: float,
) -> float:
    """在相邻有效点之间线性插值穿越频率（两端同值时取左端，避免除零）。

    Args:
        left_freq: 左端点频率。
        right_freq: 右端点频率。
        left_value: 左端点值。
        right_value: 右端点值。
        threshold: 目标阈值。

    Returns:
        插值频率 (Hz)。
    """
    if right_value == left_value:
        return float(left_freq)
    fraction = (threshold - left_value) / (right_value - left_value)
    fraction = min(max(fraction, 0.0), 1.0)
    return float(left_freq + fraction * (right_freq - left_freq))


def _summarize_cutoff(
    freqs: np.ndarray,
    values: np.ndarray,
    threshold: float,
    *,
    direction: Literal["rising", "falling", "either"],
    phase_wrapped: bool = False,
) -> CutoffEstimate:
    """从频率响应序列估计截止频率（纯函数，不修改输入）。

    仅连续相邻的两个有效点之间允许插值；NaN/Inf 视为缺失并保留原位置。
    ``phase_wrapped=True`` 时，相邻差绝对值 ≥180° 视为相位包裹边界，不插值。

    Args:
        freqs: 频率序列 (M,)，必须有限、正、严格升序。
        values: 指标值序列 (M,)，与 freqs 等长；NaN/Inf 表示缺失。
        threshold: 目标阈值（有限）。
        direction: 穿越方向；rising/falling 对起点越阈给出
            starts_beyond_threshold，either 只做区间穿越判定。
        phase_wrapped: 是否对相位相邻差应用 180° 包裹断点规则；默认 False。

    Returns:
        CutoffEstimate：value_hz 为插值频率或 None；status 为冻结状态字符串；
        observed_range_hz 为有效样本频率范围或 None。

    Raises:
        ValueError: 输入维度/长度/频率单调性/阈值/方向非法。
    """
    if direction not in ("rising", "falling", "either"):
        raise ValueError(f"direction 必须是 rising/falling/either，得到 {direction!r}")
    freq_array, value_array, threshold_value = _validate_cutoff_inputs(
        freqs, values, threshold
    )

    valid = np.isfinite(value_array)
    valid_indices = np.flatnonzero(valid)
    observed_range: tuple[float, float] | None = None
    if valid_indices.size:
        observed_range = (
            float(freq_array[valid_indices[0]]),
            float(freq_array[valid_indices[-1]]),
        )

    # 1) 连续相邻有效点穿越（最早一段）
    wrap_break = False
    for index in range(freq_array.size - 1):
        if not (valid[index] and valid[index + 1]):
            continue
        left_value = float(value_array[index])
        right_value = float(value_array[index + 1])
        if phase_wrapped and abs(right_value - left_value) >= PHASE_WRAP_BREAK_DEG:
            wrap_break = True
            continue
        if _has_direction_crossing(
            left_value, right_value, threshold_value, direction
        ):
            value_hz = _interpolate_crossing(
                float(freq_array[index]),
                float(freq_array[index + 1]),
                left_value,
                right_value,
                threshold_value,
            )
            return CutoffEstimate(value_hz, CUTOFF_CROSSED, observed_range)

    # 2) 有效点不足 2：数据不足
    if valid_indices.size < 2:
        return CutoffEstimate(None, CUTOFF_INSUFFICIENT, observed_range)

    # 3) 存在缺失/包裹歧义：不允许跨缺失插值，数据不足（不猜测穿越）
    if not bool(valid.all()) or wrap_break:
        return CutoffEstimate(None, CUTOFF_INSUFFICIENT, observed_range)

    # 4) 起点已在目标方向阈值之外：观测范围从越阈之后开始，不做上限外推
    if direction == "falling" and float(value_array[0]) < threshold_value:
        return CutoffEstimate(None, CUTOFF_STARTS_BEYOND, observed_range)
    if direction == "rising" and float(value_array[0]) > threshold_value:
        return CutoffEstimate(None, CUTOFF_STARTS_BEYOND, observed_range)

    # 5) 全部有效且未穿越
    return CutoffEstimate(None, CUTOFF_NO_CROSSING, observed_range)


def _find_cutoff(
    freqs: np.ndarray,
    values: np.ndarray,
    threshold: float,
) -> float | None:
    """兼容旧接口：线性插值找到首次穿越 threshold 的频率。

    Args:
        freqs: 频率序列 (M,)，升序。
        values: 对应值序列 (M,)。
        threshold: 目标阈值。

    Returns:
        插值截止频率 (Hz)；未穿越/数据不足返回 None。
    """
    estimate = _summarize_cutoff(
        freqs, values, threshold, direction="either"
    )
    return estimate.value_hz


def _sweep_cutoffs(
    sweep: SweepResult,
) -> tuple[CutoffEstimate, CutoffEstimate]:
    """计算一次扫频的（幅值截止, 相位截止）估计。

    非 SINE 波形或真机命令时间基准（sample_paired_only）不计算阈值穿越，
    直接返回 not_applicable，避免把命令时间上的样本当作物理频响。

    Args:
        sweep: 扫频结果。

    Returns:
        (幅值 CutoffEstimate, 相位 CutoffEstimate)。
    """
    if sweep.waveform != WaveformType.SINE:
        estimate = CutoffEstimate(None, CUTOFF_NOT_APPLICABLE, None)
        return estimate, estimate
    if sweep_timebase(sweep) == "sample_paired_only":
        estimate = CutoffEstimate(None, CUTOFF_NOT_APPLICABLE, None)
        return estimate, estimate

    amplitudes = sweep_metric_array(sweep, "amplitude_ratio")
    phases = sweep_metric_array(sweep, "phase_lag_deg")
    amplitude_estimate = _summarize_cutoff(
        sweep.frequencies_hz,
        amplitudes,
        AMPLITUDE_CUTOFF_THRESHOLD,
        direction="falling",
    )
    phase_estimate = _summarize_cutoff(
        sweep.frequencies_hz,
        phases,
        PHASE_CUTOFF_THRESHOLD_DEG,
        direction="rising",
        phase_wrapped=True,
    )
    return amplitude_estimate, phase_estimate


def _format_cutoff(estimate: CutoffEstimate) -> str:
    """把截止估计格式化为终端报告文本（不做超量程外推）。

    Args:
        estimate: 截止估计。

    Returns:
        人类可读文本；crossed 时形如 "1.50 Hz"。
    """
    status = estimate.status
    observed = estimate.observed_range_hz
    if status == CUTOFF_CROSSED and estimate.value_hz is not None:
        return f"{estimate.value_hz:.2f} Hz"
    if status == CUTOFF_NOT_APPLICABLE:
        return "不适用（非 SINE 或真机时间基准，响应不可得）"
    if status == CUTOFF_NO_CROSSING:
        if observed is None:
            return "有效观测范围内未越阈（无有效频点）"
        return (
            f"有效观测范围内未越阈（{observed[0]:.2f}–{observed[1]:.2f} Hz）"
        )
    if status == CUTOFF_STARTS_BEYOND:
        if observed is None:
            return "起点已越阈（无有效频点）"
        return (
            f"起点已越阈（{observed[0]:.2f}–{observed[1]:.2f} Hz，"
            "观测起点已在阈值之外，无法给出上限）"
        )
    if observed is None:
        return "数据不足（无有效频点，无法判断是否穿越）"
    return (
        f"数据不足（有效观测范围 {observed[0]:.2f}–{observed[1]:.2f} Hz，"
        "存在缺失点，不跨缺失插值）"
    )


def _metric_csv_row(
    joint_idx: int,
    joint_name: str,
    frequency_hz: float,
    metrics: Metrics,
) -> dict[str, str | int]:
    """构造 results.csv 的一行（旧列 + v2 元数据列）。

    None 数值写空字符串、真实 0 写 "0"；分析元数据不可为空，旧数据统一写
    legacy_unspecified/unspecified；状态与原因经 ``describe_metric`` 判定：
    自洽时保留 analyzer 原始代码，状态/值冲突时保守写 unavailable 并尽量
    保留具体原因。

    Args:
        joint_idx: 关节索引。
        joint_name: 关节中文名。
        frequency_hz: 该行频率 (Hz)。
        metrics: 该频点的指标对象。

    Returns:
        列名到单元格值的字典，键顺序与 CSV_COLS 一致。
    """
    amplitude_value, amplitude_status, amplitude_reason = describe_metric(
        metrics, "amplitude_ratio"
    )
    phase_value, phase_status, phase_reason = describe_metric(
        metrics, "phase_lag_deg"
    )
    version, method, timebase = analysis_metadata(metrics)
    return {
        "joint": int(joint_idx),
        "joint_name": str(joint_name),
        "freq_hz": f"{float(frequency_hz):.3f}",
        "rmse_rad": f"{float(metrics.rmse_rad):.6f}",
        "max_error_rad": f"{float(metrics.max_error_rad):.6f}",
        "mean_error_rad": f"{float(metrics.mean_error_rad):.6f}",
        "amplitude_ratio": metric_text(amplitude_value, 4),
        "phase_lag_deg": metric_text(phase_value, 2),
        "analysis_version": version,
        "analysis_method": method,
        "analysis_timebase": timebase,
        "amplitude_ratio_status": amplitude_status,
        "amplitude_ratio_reason": amplitude_reason,
        "phase_lag_deg_status": phase_status,
        "phase_lag_deg_reason": phase_reason,
    }


def _combined_timebase(sweeps: list[SweepResult]) -> str:
    """聚合多个扫频的时间基准用于横轴标签。

    Args:
        sweeps: 扫频结果列表。

    Returns:
        单一时间基准；混合时为 mixed，空列表为 unspecified。
    """
    values = [sweep_timebase(sweep) for sweep in sweeps]
    if not values:
        return "unspecified"
    unique = sorted(set(values))
    if len(unique) == 1:
        return unique[0]
    if "sample_paired_only" in unique:
        return "sample_paired_only"
    return "mixed"


def _plot_all_joints_bode(
    sweeps: list[SweepResult], out_path: Path
) -> Path:
    """绘制 6 关节叠加 Bode 图（缺失值保留 NaN 断点）。

    Args:
        sweeps: 各关节扫频结果。
        out_path: 输出 PNG 路径。

    Returns:
        输出路径。
    """
    timebase = _combined_timebase(sweeps)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    colors = plt.get_cmap("tab10")

    for index, sweep in enumerate(sweeps):
        color = colors(index % 10)
        label = f"J{sweep.joint_idx}"
        amplitudes = sweep_metric_array(sweep, "amplitude_ratio")
        phases = sweep_metric_array(sweep, "phase_lag_deg")
        ax1.plot(
            sweep.frequencies_hz, amplitudes, "o-", color=color,
            lw=1.3, ms=4, label=label,
        )
        ax2.plot(
            sweep.frequencies_hz, phases, "o-", color=color,
            lw=1.3, ms=4, label=label,
        )

    ax1.axhline(
        AMPLITUDE_CUTOFF_THRESHOLD, color="k", ls="--", lw=0.8,
        label="-3 dB (0.707)",
    )
    ax2.axhline(
        PHASE_CUTOFF_THRESHOLD_DEG, color="k", ls="--", lw=0.8,
        label="+45°",
    )
    ax2.axhline(90.0, color="k", ls=":", lw=0.8, label="+90°")

    ax1.set_ylabel("Amplitude ratio A_act/A_des")
    ax1.set_title("Frequency response — all joints (sine sweep)")
    ax1.legend(ncol=2, fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel(frequency_axis_label(timebase))
    ax2.set_ylabel("Phase shift (deg)")
    ax2.legend(ncol=2, fontsize=8)
    ax2.grid(True, alpha=0.3)

    all_freqs = np.concatenate(
        [np.asarray(sweep.frequencies_hz, dtype=float) for sweep in sweeps]
    ) if sweeps else np.asarray([], dtype=float)
    configure_frequency_axis(ax1, all_freqs)
    configure_frequency_axis(ax2, all_freqs)

    notes = ["仅绘制观测穿越点；缺失/不可得频点已断开，不视为 0"]
    if timebase == "sample_paired_only":
        notes.append(
            "Command frequency axis: physical response unavailable "
            "(timebase unverified)"
        )
    for index, note in enumerate(notes):
        fig.text(0.5, 0.012 + 0.022 * index, note, ha="center", fontsize=8)

    plt.tight_layout(rect=(0.0, 0.03 + 0.03 * len(notes), 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_bandwidth_summary(
    sweeps: list[SweepResult], out_path: Path
) -> Path:
    """绘制各关节观测截止频率柱状图（缺失柱留空并标注状态）。

    Args:
        sweeps: 各关节扫频结果。
        out_path: 输出 PNG 路径。

    Returns:
        输出路径。
    """
    labels: list[str] = []
    amplitude_heights: list[float] = []
    phase_heights: list[float] = []
    amplitude_status: list[str] = []
    phase_status: list[str] = []
    for sweep in sweeps:
        amplitude_estimate, phase_estimate = _sweep_cutoffs(sweep)
        labels.append(f"J{sweep.joint_idx}")
        amplitude_heights.append(
            np.nan
            if amplitude_estimate.status != CUTOFF_CROSSED
            else float(amplitude_estimate.value_hz)
        )
        phase_heights.append(
            np.nan
            if phase_estimate.status != CUTOFF_CROSSED
            else float(phase_estimate.value_hz)
        )
        amplitude_status.append(amplitude_estimate.status)
        phase_status.append(phase_estimate.status)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(labels), dtype=float)
    width = 0.38
    ax.bar(
        x - width / 2, np.asarray(amplitude_heights, dtype=float),
        width, label="-3 dB amplitude crossing",
    )
    ax.bar(
        x + width / 2, np.asarray(phase_heights, dtype=float),
        width, label="+45° phase crossing",
    )

    for index, height in enumerate(amplitude_heights):
        if np.isfinite(height):
            ax.text(
                x[index] - width / 2, height + 0.05, f"{height:.2f}",
                ha="center", va="bottom", fontsize=8,
            )
        else:
            ax.text(
                x[index] - width / 2, 0.05, amplitude_status[index],
                rotation=90, ha="center", va="bottom", fontsize=6,
                color="tab:gray",
            )
    for index, height in enumerate(phase_heights):
        if np.isfinite(height):
            ax.text(
                x[index] + width / 2, height + 0.05, f"{height:.2f}",
                ha="center", va="bottom", fontsize=8,
            )
        else:
            ax.text(
                x[index] + width / 2, 0.05, phase_status[index],
                rotation=90, ha="center", va="bottom", fontsize=6,
                color="tab:gray",
            )

    finite_heights = [
        height
        for height in amplitude_heights + phase_heights
        if np.isfinite(height)
    ]
    top = max(finite_heights, default=1.0) * 1.3
    ax.set_ylim(0.0, max(top, 0.5))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Observed crossing frequency (Hz)")
    ax.set_title(
        "Joint tracking — observed cutoff crossings "
        "(observed only, not full physical bandwidth)"
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.text(
        0.5, 0.01,
        "缺失/不适用柱留空并标注状态；单侧穿越频率不代表完整物理带宽",
        ha="center", fontsize=8,
    )
    plt.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    """主入口：逐关节扫频 → 写 CSV → 绘汇总图 → 打印观测截止报告。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # 1. 创建 sim 后端
    model_path = _PROJECT / "src" / "robot" / "rm65_model.xml"
    env = RM65Env(
        model_path=model_path,
        dt=DT,
    )
    env.init_q_left = INIT_Q.copy()
    # 仅右臂（前 6 关节）为测试对象；左臂保持零位
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    logger.info("RM65Env 初始化完成（位置模式）")

    adapter = RobotAdapter(env, BackendType.SIM)
    analyzer = MetricsAnalyzer()
    # Plotter 指向 raw/ 作为主输出目录（NPZ 数据保存处）
    plotter = ResultPlotter(
        OUTPUT_DIR / "raw",
        backend="Agg",
    )

    # 确保 figures 目录存在（Bode 图手动保存到 figures/）
    (OUTPUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    # 2. 逐关节扫频
    sweeps: list[SweepResult] = []
    all_rows: list[dict[str, str | int]] = []

    for j_idx, j_name in zip(JOINTS, JOINT_NAMES):
        logger.info("━━ 扫频 J%d (%s) ━━", j_idx, j_name)

        experiment = TrackingExperiment(
            adapter, analyzer, plotter, DT,
            base_q=INIT_Q.copy(),
            speed_ratio=1.0,
            backend=BackendType.SIM,
        )

        sweep = experiment.run_sweep(
            joint_idx=j_idx,
            frequencies_hz=FREQUENCIES_HZ,
            amplitude_rad=AMPLITUDE_RAD,
            waveform=WaveformType.SINE,
            duration_s=DURATION_S,
            save_npz=True,    # 扫频实验需保存原始数据
            print_metrics=False,
        )
        sweeps.append(sweep)

        # 将 sweep 自动生成的 Bode 图从 raw/ 移到 figures/
        bode_src = OUTPUT_DIR / "raw" / f"bode_j{j_idx}.png"
        if bode_src.exists():
            bode_dst = OUTPUT_DIR / "figures" / f"bode_j{j_idx}.png"
            bode_dst.unlink(missing_ok=True)
            bode_src.rename(bode_dst)

        # 收集指标行（旧列 + v2 元数据列，None 与真实 0 严格区分）
        for freq, metric in zip(sweep.frequencies_hz, sweep.individual_metrics):
            all_rows.append(
                _metric_csv_row(j_idx, j_name, float(freq), metric)
            )

    # 3. 写 CSV
    csv_path = OUTPUT_DIR / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLS)
        writer.writeheader()
        writer.writerows(all_rows)
    logger.info("results.csv 已写入 (%d 行)", len(all_rows))

    # 4. 汇总图
    logger.info("生成汇总图表...")
    _plot_all_joints_bode(sweeps, OUTPUT_DIR / "figures" / "bode_all_joints.png")
    _plot_bandwidth_summary(
        sweeps, OUTPUT_DIR / "figures" / "bandwidth_summary.png"
    )

    # 5. 打印观测截止报告（只报告观测范围内事实，不打印超量程外推）
    print("\n" + "=" * 72)
    print("  各关节观测截止频率（-3 dB 幅值 / +45° 相位；仅观测穿越）")
    print("=" * 72)
    print(f"{'关节':<6} {'名称':<10} {'-3dB Amp':>34} {'+45° Phase':>34}")
    print("-" * 84)
    for j_idx, j_name, sweep in zip(JOINTS, JOINT_NAMES, sweeps):
        amplitude_estimate, phase_estimate = _sweep_cutoffs(sweep)
        amplitude_text = _format_cutoff(amplitude_estimate)
        phase_text = _format_cutoff(phase_estimate)
        print(
            f"  J{j_idx:<5} {j_name:<10} "
            f"{amplitude_text:>34} {phase_text:>34}"
        )
    print("=" * 72)
    print(
        "  注：以上为观测范围内首次穿越频率；未穿越/数据不足不作超量程外推。"
    )

    # 6. 关闭 env（RM65Env 无 close 方法；让 GC 自动回收）
    logger.info("exp17 完成。")


if __name__ == "__main__":
    main()
