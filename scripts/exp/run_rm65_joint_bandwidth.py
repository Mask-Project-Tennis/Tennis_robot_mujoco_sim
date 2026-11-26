"""RM65 单关节跟踪带宽正式批量入口（J2b）。

本模块是“6 关节 × 8 频率正弦扫频”批量实验的唯一正式实现：
- 从 ``configs/experiments/rm65_joint_bandwidth.yaml``（或命令行指定配置）与
  显式 CLI 覆盖解析批量参数（委托 ``src.joint_test.batch_config``）；
- 用 J1 ``build_sweep_plan`` 构建“各关节 sweep 串接”的完整执行计划；
- 创建**一份** ``mode="batch"`` 的共享 :class:`RunContext` 并注入每个
  :class:`TrackingExperiment`，全部点落在同一运行目录；
- 全部成功后写 ``results.csv``、汇总图与运行级 ``manifest`` 登记，再
  ``finish(completed)``；任一点失败/中断尽力 ``finish(failed|aborted)`` 并
  以非零退出码结束 CLI。

J2a 消费者契约（与历史 exp17 一致，不重写语义）：
- 截止频率由纯函数 ``_summarize_cutoff`` 给出不可变 ``CutoffEstimate``；
  仅连续相邻有效点之间插值，缺失点不跨段连线。
- 幅值方向 falling、阈值 1/√2（-3 dB）；相位方向 rising、阈值 +45°。
- 缺失值由 NaN 承载，图中断开；绝不能把缺失点画成 0 或外推超量程。
- 指标有效性统一经 ``plotter.describe_metric`` 判定：v2 状态/原因/数值冲突、
  缺状态等情况保守遮罩为 unavailable，再进入 CSV、绘图断点与截止计算。
- CSV 保留旧列，追加分析版本/方法/时间基准与幅值/相位状态和原因代码。

旧入口 ``scripts/exp/run_exp17_joint_bandwidth.py`` 只做同对象转发与旧参数集
委托，禁止第二份实现。输出只写配置的 ``output_root``（默认
``results/rm65_joint_bandwidth``）下的新运行目录，绝不写历史
``experiment_data/exp17_joint_bandwidth``。
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import matplotlib

matplotlib.use("Agg")  # 批量实验非交互，必须在 pyplot 导入前固定 Agg

import matplotlib.pyplot as plt
import numpy as np

# sys.path 注入（脚本位于 scripts/exp/）
_PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT))

from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.artifacts import (
    RunContext,
    build_point_plan_entry,
    build_run_metadata,
    create_run,
)
from src.joint_test.batch_config import (
    DEFAULT_AMPLITUDE_RAD,
    DEFAULT_DURATION_S,
    DEFAULT_FREQUENCIES_HZ,
    DEFAULT_JOINTS,
    load_batch_config,
)
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.parameters import build_sweep_plan, normalize_joint_idx
from src.joint_test.plotter import (
    ResultPlotter,
    analysis_metadata,
    configure_frequency_axis,
    describe_metric,
    frequency_axis_label,
    metric_text,
    sweep_analysis_versions,
    sweep_metric_array,
    sweep_timebase,
)
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    SweepResult,
    WaveformConfig,
    WaveformType,
)
from src.robot.constants import DT, INIT_Q, KD, KP
from src.sim.rm65_env import RM65Env

logger = logging.getLogger(__name__)

# ─── 常量（旧入口 re-export 同一对象，名称与语义冻结） ──────────────────
JOINTS: Final[list[int]] = list(DEFAULT_JOINTS)
JOINT_NAMES: Final[list[str]] = [
    "J0 肩偏航",
    "J1 肩俯仰",
    "J2 肘",
    "J3 腕1",
    "J4 腕2",
    "J5 腕3",
]
FREQUENCIES_HZ: Final[list[float]] = list(DEFAULT_FREQUENCIES_HZ)
AMPLITUDE_RAD: Final[float] = DEFAULT_AMPLITUDE_RAD
DURATION_S: Final[float] = DEFAULT_DURATION_S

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
# 频率序列不满足截止估计前提（非严格递增：含重复或逆序）时的保守状态。
# 该状态只出现在批量汇总边界：不排序、不合并、不平均，也不修改 J2a 纯
# 函数 _summarize_cutoff 的“严格升序”合同。
CUTOFF_NON_MONOTONIC = "non_monotonic_frequencies"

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

# 正式入口默认实验配置（YAML 只写相对输出根；运行时相对 cwd 解析）
DEFAULT_EXPERIMENT_CONFIG: Final[Path] = (
    _PROJECT / "configs" / "experiments" / "rm65_joint_bandwidth.yaml"
)
# sim 后端模型唯一事实来源
_MODEL_PATH: Final[Path] = _PROJECT / "src" / "robot" / "rm65_model.xml"
# 批量汇总产物逻辑名（与 config.json 的 required_artifacts 对应）
_RESULTS_CSV_ARTIFACT: Final[str] = "results_csv"
_ALL_JOINTS_BODE_ARTIFACT: Final[str] = "all_joints_bode"
_BANDWIDTH_SUMMARY_ARTIFACT: Final[str] = "bandwidth_summary"

# CLI 参数名 → 批量配置键（显式覆盖映射）
_CLI_OVERRIDE_MAP: Final[dict[str, str]] = {
    "backend": "backend",
    "joints": "joints",
    "frequencies": "frequencies_hz",
    "amplitude": "amplitude_rad",
    "duration": "duration_s",
    "dt": "dt",
    "speed": "speed_ratio",
    "output_dir": "output_root",
    "save_npz": "save_npz",
    "save_csv": "save_csv",
    "save_png": "save_png",
}


@dataclass(frozen=True)
class CutoffEstimate:
    """截止频率估计的不可变结果。

    Attributes:
        value_hz: 插值得到的穿越频率 (Hz)；未穿越/数据不足/不适用时为 None。
        status: 状态字符串，取值 crossed/no_crossing_in_observed_range/
            insufficient_data/starts_beyond_threshold/not_applicable/
            non_monotonic_frequencies。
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


def _is_strictly_increasing(frequencies: np.ndarray) -> bool:
    """判断频率序列是否严格递增（重复或逆序均不满足截止估计前提）。

    J2a 截止纯函数要求频率严格升序；批量入口允许用户保持输入顺序与重复
    频点，因此在汇总边界先做本判定：不满足时保守报告“不可估计”，而不是
    运行时异常或静默排序/合并。

    Args:
        frequencies: 频率序列（一维）。

    Returns:
        True 表示严格递增（0/1 个点视为满足）；否则 False。
    """
    freq_array = np.asarray(frequencies, dtype=float).reshape(-1)
    if freq_array.size < 2:
        return True
    return bool(np.all(np.diff(freq_array) > 0.0))


def _observed_range_hz(
    frequencies: np.ndarray,
    values: np.ndarray,
) -> tuple[float, float] | None:
    """计算有效样本（指标值为有限数）覆盖的频率范围。

    与 ``_summarize_cutoff`` 的 ``observed_range_hz`` 语义一致：只统计有效
    样本点，缺失点不参与范围；无有效样本时返回 None。

    Args:
        frequencies: 频率序列。
        values: 指标值序列（可含 NaN/Inf 表示缺失）。

    Returns:
        (最小频率, 最大频率)；无有效样本时为 None。
    """
    freq_array = np.asarray(frequencies, dtype=float).reshape(-1)
    value_array = np.asarray(values, dtype=float).reshape(-1)
    valid = np.isfinite(value_array)
    if not np.any(valid):
        return None
    valid_freqs = freq_array[valid]
    return (float(np.min(valid_freqs)), float(np.max(valid_freqs)))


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

    批量入口允许频率按用户输入顺序并保留重复项；若频率序列非严格递增
    （重复或逆序），截止估计前提不成立，此时幅值/相位均保守返回
    ``CUTOFF_NON_MONOTONIC``（只给出有效观测范围），不排序、不合并、
    不平均，也不调用要求严格升序的 J2a 纯函数。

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
    if not _is_strictly_increasing(sweep.frequencies_hz):
        # 保守状态：频率非严格递增（含重复/逆序）时无法定义截止估计；
        # 保留原始频率顺序与重复项，不做任何排序/合并/平均。
        amplitude_estimate = CutoffEstimate(
            None,
            CUTOFF_NON_MONOTONIC,
            _observed_range_hz(sweep.frequencies_hz, amplitudes),
        )
        phase_estimate = CutoffEstimate(
            None,
            CUTOFF_NON_MONOTONIC,
            _observed_range_hz(sweep.frequencies_hz, phases),
        )
        return amplitude_estimate, phase_estimate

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
        人类可读文本；crossed 时形如 "1.50 Hz"；non_monotonic_frequencies
        明确说明“不可估计”的原因与“不排序、不合并”。
    """
    status = estimate.status
    observed = estimate.observed_range_hz
    if status == CUTOFF_CROSSED and estimate.value_hz is not None:
        return f"{estimate.value_hz:.2f} Hz"
    if status == CUTOFF_NOT_APPLICABLE:
        return "不适用（非 SINE 或真机时间基准，响应不可得）"
    if status == CUTOFF_NON_MONOTONIC:
        if observed is None:
            return (
                "不可估计（频率序列非严格递增（含重复或逆序），"
                "无法定义截止估计；不排序、不合并；无有效频点）"
            )
        return (
            f"不可估计（频率序列非严格递增（含重复或逆序），"
            f"无法定义截止估计；有效观测范围 {observed[0]:.2f}–"
            f"{observed[1]:.2f} Hz；不排序、不合并）"
        )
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


# 当前分析契约版本；纯该版本的汇总图不附加来源标签，避免误标。
_V2_ANALYSIS_VERSION = "joint_tracking_v2"


def _sweep_source_label(sweep: SweepResult) -> str:
    """返回扫频的指标来源标注文本（纯 v2 返回空串）。

    纯 ``joint_tracking_v2`` 不标注（不能把新数据误标成旧数据）；纯 legacy、
    未知版本或同一 sweep 内混合版本时返回实际版本标签（去重排序，以
    ``" / "`` 连接），便于在 legend/tick 上定位来源。

    Args:
        sweep: 单个关节的扫频结果。

    Returns:
        来源标注文本；纯 v2 时为空字符串。
    """
    versions = sweep_analysis_versions(sweep)
    if versions == (_V2_ANALYSIS_VERSION,):
        return ""
    return " / ".join(versions)


def _source_notes(sweeps: list[SweepResult]) -> list[str]:
    """生成汇总图的图级指标来源说明（无异常来源时返回空列表）。

    Args:
        sweeps: 各关节扫频结果。

    Returns:
        需要追加到 Figure 的说明文本行。
    """
    parts = [
        f"J{sweep.joint_idx}={label}"
        for sweep in sweeps
        if (label := _sweep_source_label(sweep))
    ]
    if not parts:
        return []
    return ["指标来源（analysis_version）: " + "; ".join(parts)]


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
        source = _sweep_source_label(sweep)
        label = f"J{sweep.joint_idx}" + (f" [{source}]" if source else "")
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

    all_freqs = (
        np.concatenate(
            [np.asarray(sweep.frequencies_hz, dtype=float) for sweep in sweeps]
        )
        if sweeps
        else np.asarray([], dtype=float)
    )
    configure_frequency_axis(ax1, all_freqs)
    configure_frequency_axis(ax2, all_freqs)

    notes = ["仅绘制观测穿越点；缺失/不可得频点已断开，不视为 0"]
    notes.extend(_source_notes(sweeps))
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
        source = _sweep_source_label(sweep)
        labels.append(
            f"J{sweep.joint_idx}" + (f"\n{source}" if source else "")
        )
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
    notes = [
        "缺失/不适用柱留空并标注状态；单侧穿越频率不代表完整物理带宽",
        *_source_notes(sweeps),
    ]
    for index, note in enumerate(notes):
        fig.text(0.5, 0.01 + 0.022 * index, note, ha="center", fontsize=8)
    plt.tight_layout(rect=(0.0, 0.03 + 0.03 * len(notes), 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _print_cutoff_report(
    joint_indices: Sequence[int],
    joint_names: Sequence[str],
    sweeps: Sequence[SweepResult],
) -> None:
    """打印观测截止频率报告（只报告观测事实，不做超量程外推）。

    旧 exp17 入口的终端报告文本保持不变，供人工与既有测试核对语义。

    Args:
        joint_indices: 关节索引序列（按执行顺序）。
        joint_names: 关节中文名序列（与索引等长）。
        sweeps: 各关节扫频结果（与索引等长）。
    """
    print("\n" + "=" * 72)
    print("  各关节观测截止频率（-3 dB 幅值 / +45° 相位；仅观测穿越）")
    print("=" * 72)
    print(f"{'关节':<6} {'名称':<10} {'-3dB Amp':>34} {'+45° Phase':>34}")
    print("-" * 84)
    for joint_idx, joint_name, sweep in zip(joint_indices, joint_names, sweeps):
        amplitude_estimate, phase_estimate = _sweep_cutoffs(sweep)
        amplitude_text = _format_cutoff(amplitude_estimate)
        phase_text = _format_cutoff(phase_estimate)
        print(
            f"  J{joint_idx:<5} {joint_name:<10} "
            f"{amplitude_text:>34} {phase_text:>34}"
        )
    print("=" * 72)
    print(
        "  注：以上为观测范围内首次穿越频率；未穿越/数据不足不作超量程外推。"
    )


def _validate_batch_backend(backend: BackendType) -> None:
    """校验批量后端仅允许 sim/fake。

    Args:
        backend: 执行后端枚举。

    Raises:
        ValueError: 后端为 real 或未知类型。
    """
    if backend not in (BackendType.SIM, BackendType.FAKE):
        raise ValueError(
            f"批量入口只支持 sim/fake，拒绝后端 {backend!r}；"
            "真机实验请使用单次 CLI"
        )


def _build_adapter(
    backend: BackendType,
    *,
    dt: float,
    base_q: np.ndarray,
    env_cls: type | None,
    model_path: Path,
) -> RobotAdapter:
    """按后端构造 RobotAdapter（批量入口唯一的后端装配点）。

    sim 后端复用旧 exp17 的 RM65Env 配置（左臂零位、位置模式、前馈、
    重置到 base_q）；fake 后端使用完美跟踪 FakeRobot。``env_cls`` 允许
    测试替身注入（旧入口 monkeypatch 接缝）。

    Args:
        backend: SIM 或 FAKE。
        dt: 控制步长 (s)。
        base_q: 基础关节角 (6,)。
        env_cls: sim 环境类；None 时使用 ``RM65Env``。
        model_path: sim 模型路径。

    Returns:
        包装好的 RobotAdapter。
    """
    if backend == BackendType.FAKE:
        from src.real.rm65.fake_robot import FakeRobot

        return RobotAdapter(
            FakeRobot(base_q.copy(), dt=dt), BackendType.FAKE, safety_guard=None
        )
    sim_env_cls = RM65Env if env_cls is None else env_cls
    env = sim_env_cls(model_path=model_path, dt=dt)
    env.init_q_left = base_q.copy()
    # 仅右臂（前 6 关节）为测试对象；左臂保持零位
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(base_q)
    return RobotAdapter(env, BackendType.SIM, safety_guard=None)


def _finish_best_effort(
    ctx: RunContext, status: str, error: str
) -> None:
    """尽力收尾运行状态，绝不掩盖原始异常。

    若清单也不可写（磁盘/权限问题），只在 stderr 记录收尾失败，
    保留清单最后状态，不声称完成。

    Args:
        ctx: 共享运行上下文。
        status: failed 或 aborted。
        error: 原始错误摘要（写入 manifest）。
    """
    try:
        ctx.finish(status=status, error=error)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("尽力收尾失败（保留原始异常）: %s", exc)


def run_bandwidth_batch(
    *,
    output_root: Path,
    joint_names: Sequence[str],
    frequencies_hz: Sequence[float],
    amplitude_rad: float,
    duration_s: float,
    dt: float,
    speed_ratio: float,
    backend: BackendType,
    joints: Sequence[int] | None = None,
    save_npz: bool = True,
    save_csv: bool = False,
    save_png: bool = True,
    print_metrics: bool = False,
    analysis_config: AnalysisConfig | None = None,
    batch_config_source: Mapping[str, Any] | None = None,
    base_q: Sequence[float] | None = None,
    env_cls: type | None = None,
    experiment_cls: type | None = None,
    model_path: Path | None = None,
) -> Path:
    """执行一轮批量带宽实验（共享一份 RunContext 的公共实现）。

    调用顺序：构建完整执行计划（J1 校验）→ ``create_run`` → 逐关节注入共享
    context 运行 sweep（实验内部登记每 sweep 的 bode 图）→ 写 ``results.csv``
    与汇总图并登记运行级产物 → ``finish(completed)``。任一点失败/中断时尽力
    把运行标记为 failed/aborted 后重新抛出原始异常。

    Args:
        output_root: 运行目录的输出根（新运行目录在其下自动创建）。
        joint_names: 关节中文名（用于 CSV 与终端报告）。
        frequencies_hz: 扫频频率列表（顺序与重复项保留；J1 校验）。
        amplitude_rad: 正弦幅值 (rad)。
        duration_s: 每频点持续时间 (s)。
        dt: 控制步长 (s)。
        speed_ratio: 速度比例 (0, 1.0]。
        backend: SIM 或 FAKE。
        joints: 关节索引序列；None 表示默认 6 关节。
        save_npz: 是否保存每点 NPZ。
        save_csv: 是否保存每点 CSV。
        save_png: 是否保存每点/每 sweep 及运行级汇总 PNG。
        print_metrics: 是否打印每点指标（批量默认关闭）。
        analysis_config: 分析配置；None 时读取 J2a 默认配置文件。
        batch_config_source: 批量配置来源记录（path/overrides）。
        base_q: 基础关节角 (6,)；None 时使用 ``INIT_Q``。
        env_cls: sim 环境类（测试替身注入接缝）；None 时使用 ``RM65Env``。
        experiment_cls: 实验类；None 时使用 ``TrackingExperiment``。
        model_path: sim 模型路径；None 时使用项目仓库模型。

    Returns:
        本次运行的运行目录路径。

    Raises:
        ValueError: 后端非法、关节/频率/参数非法或计划校验失败。
        OSError: 文件写入失败。
        Exception: 实验执行期间的原始异常（收尾后重新抛出）。
    """
    _validate_batch_backend(backend)
    joint_list = [
        normalize_joint_idx(item)
        for item in (JOINTS if joints is None else joints)
    ]
    name_list = [str(name) for name in joint_names]
    if len(joint_list) != len(name_list):
        raise ValueError(
            "joints 与 joint_names 长度必须一致: "
            f"{len(joint_list)} vs {len(name_list)}"
        )
    base_q_array = np.asarray(
        INIT_Q if base_q is None else base_q, dtype=float
    ).reshape(-1)
    if base_q_array.shape != (6,):
        raise ValueError(
            f"base_q 必须是长度 6 的关节角向量，得到 shape={base_q_array.shape}"
        )
    frequency_list = [float(value) for value in frequencies_hz]

    # 1) 完整执行计划：各关节 build_sweep_plan 串接（J1 校验全部频点）
    plan_waveforms: list[WaveformConfig] = []
    for joint_idx in joint_list:
        plan_waveforms.extend(
            build_sweep_plan(
                joint_idx=joint_idx,
                frequencies_hz=frequency_list,
                amplitude_rad=amplitude_rad,
                waveform=WaveformType.SINE,
                duration_s=duration_s,
                offset_rad=float(base_q_array[joint_idx]),
                dt=dt,
            )
        )
    plan_entries = [
        build_point_plan_entry(wave_cfg, backend, dt, speed_ratio)
        for wave_cfg in plan_waveforms
    ]

    resolved_analysis = (
        AnalysisConfig.from_yaml()
        if analysis_config is None
        else analysis_config
    )
    output_options = {
        "save_npz": bool(save_npz),
        "save_csv": bool(save_csv),
        "save_png": bool(save_png),
        "print_metrics": bool(print_metrics),
        "realtime_plot": False,
    }
    # 运行级元数据（含必需产物声明）统一由共享 builder 推导：
    # results.csv 恒必需；save_png 时两张汇总图 + 每个非空 sweep 的 bode。
    # 每个关节对应一个独立 sweep，点数按频率列表给出（R6-12/M01 单点实现）。
    metadata = build_run_metadata(
        mode="batch",
        plan=plan_entries,
        output_options=output_options,
        base_q=base_q_array,
        analysis_config=resolved_analysis,
        sweep_point_counts=[len(frequency_list) for _ in joint_list],
        batch_config_source=batch_config_source,
    )

    ctx = create_run(Path(output_root), metadata)

    # create_run 成功后，后续所有初始化也必须在异常保护内完成：plotter/analyzer
    # 构造或 KeyboardInterrupt 都不得让 manifest 停留在 running（R6-09）。
    sweeps: list[SweepResult] = []
    rows: list[dict[str, str | int]] = []
    try:
        experiment_type = (
            TrackingExperiment if experiment_cls is None else experiment_cls
        )
        analyzer = MetricsAnalyzer(resolved_analysis)
        plotter = ResultPlotter(Path(output_root), backend="Agg")
        resolved_model_path = _MODEL_PATH if model_path is None else model_path
        adapter = _build_adapter(
            backend,
            dt=dt,
            base_q=base_q_array,
            env_cls=env_cls,
            model_path=resolved_model_path,
        )
        for joint_idx, joint_name in zip(joint_list, name_list):
            logger.info("━━ 扫频 J%d (%s) ━━", joint_idx, joint_name)
            experiment = experiment_type(
                adapter,
                analyzer,
                plotter,
                dt,
                base_q=base_q_array.copy(),
                speed_ratio=speed_ratio,
                backend=backend,
                run_context=ctx,
            )
            sweep = experiment.run_sweep(
                joint_idx=joint_idx,
                frequencies_hz=list(frequency_list),
                amplitude_rad=amplitude_rad,
                waveform=WaveformType.SINE,
                duration_s=duration_s,
                save_npz=save_npz,
                save_csv=save_csv,
                save_png=save_png,
                print_metrics=print_metrics,
            )
            sweeps.append(sweep)
            for freq, metric in zip(
                sweep.frequencies_hz, sweep.individual_metrics
            ):
                rows.append(
                    _metric_csv_row(
                        joint_idx, joint_name, float(freq), metric
                    )
                )

        # 2) 运行级 results.csv（总会写；不受单点 save_csv 开关影响）
        csv_path = ctx.path / "results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLS)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("results.csv 已写入 (%d 行)", len(rows))
        ctx.register_artifact(_RESULTS_CSV_ARTIFACT, "results.csv")

        # 3) 汇总图（save_png 时写并登记）
        if save_png:
            figures_dir = ctx.path / "figures"
            _plot_all_joints_bode(
                sweeps, figures_dir / "all_joints_bode.png"
            )
            ctx.register_artifact(
                _ALL_JOINTS_BODE_ARTIFACT, "figures/all_joints_bode.png"
            )
            _plot_bandwidth_summary(
                sweeps, figures_dir / "bandwidth_summary.png"
            )
            ctx.register_artifact(
                _BANDWIDTH_SUMMARY_ARTIFACT,
                "figures/bandwidth_summary.png",
            )

        # 4) 终端观测报告保持旧文本语义（不打印超量程外推）
        _print_cutoff_report(joint_list, name_list, sweeps)

        # 5) 全部必需产物登记后才标记 completed；finish 本身也置于同一异常
        # 保护内：最终 manifest 写失败走 failed 分支，不得留下“内存 completed、
        # 磁盘 running”的不一致状态（R3 批量侧保护）。
        ctx.finish(status="completed")
    except KeyboardInterrupt:
        _finish_best_effort(ctx, "aborted", "用户中断（KeyboardInterrupt）")
        raise
    except Exception as exc:
        _finish_best_effort(ctx, "failed", f"{type(exc).__name__}: {exc}")
        raise

    return ctx.path


def _json_safe_value(value: Any) -> Any:
    """把配置值转换为 JSON 可序列化形式（Path → str，递归容器）。

    Args:
        value: 任意配置值。

    Returns:
        JSON 可序列化的等价对象。
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    return value


def run_configured_batch(
    config: Mapping[str, Any],
    *,
    env_cls: type | None = None,
    experiment_cls: type | None = None,
    joint_names: Sequence[str] | None = None,
    base_q: Sequence[float] | None = None,
) -> Path:
    """按 ``load_batch_config`` 的规范化结果执行批量实验。

    新旧批量入口共用本函数：命令行直接使用默认组件；旧 exp17 入口在调用时
    从旧模块全局读取 ``RM65Env``/``TrackingExperiment`` 等替身并传入，
    以保持既有 monkeypatch 接缝有效。

    Args:
        config: ``load_batch_config`` 返回的规范化配置。
        env_cls: sim 环境类；None 表示使用默认 ``RM65Env``。
        experiment_cls: 实验类；None 表示使用默认 ``TrackingExperiment``。
        joint_names: 关节中文名；None 表示使用默认六关节名称。
        base_q: 基础关节角；None 表示使用 ``INIT_Q``。

    Returns:
        本次运行的运行目录路径。

    Raises:
        TypeError: ``config`` 缺少关键字段或类型不符。
        ValueError: 配置值非法或批量执行计划校验失败。
    """
    backend_name = config["backend"]
    if not isinstance(backend_name, str):
        raise TypeError(f"config['backend'] 必须是字符串，得到 {backend_name!r}")
    backend = BackendType(backend_name)
    analysis_config = config["analysis_config"]
    if not isinstance(analysis_config, AnalysisConfig):
        raise TypeError(
            "config['analysis_config'] 必须是 AnalysisConfig，"
            f"得到 {type(analysis_config).__name__}"
        )
    if joint_names is None:
        # 未显式给名称时按选中关节索引取默认中文名（支持关节子集）
        names = [JOINT_NAMES[int(index)] for index in config["joints"]]
    else:
        names = [str(name) for name in joint_names]
    source_path = config.get("experiment_config_path")
    raw_overrides = config.get("explicit_overrides")
    if raw_overrides is None:
        raw_overrides = config.get("overrides")
    batch_config_source = {
        "path": None if source_path is None else str(source_path),
        "overrides": _json_safe_value(
            {} if raw_overrides is None else raw_overrides
        ),
    }
    return run_bandwidth_batch(
        output_root=Path(config["output_root"]),
        joint_names=names,
        frequencies_hz=list(config["frequencies_hz"]),
        amplitude_rad=float(config["amplitude_rad"]),
        duration_s=float(config["duration_s"]),
        dt=float(config["dt"]),
        speed_ratio=float(config["speed_ratio"]),
        backend=backend,
        joints=list(config["joints"]),
        save_npz=bool(config["save_npz"]),
        save_csv=bool(config["save_csv"]),
        save_png=bool(config["save_png"]),
        print_metrics=False,
        analysis_config=analysis_config,
        batch_config_source=batch_config_source,
        base_q=base_q,
        env_cls=env_cls,
        experiment_cls=experiment_cls,
    )


# ─── 命令行入口 ────────────────────────────────────────────────────────


def _parse_joint_list(raw: str) -> list[int]:
    """解析 ``--joints``（逗号分隔的关节索引）。

    Args:
        raw: 逗号分隔字符串，如 ``"0,1,2"``。

    Returns:
        关节索引列表（保持输入顺序与重复项）。

    Raises:
        argparse.ArgumentTypeError: 含空项或非整数时。
    """
    items = [item.strip() for item in raw.split(",")]
    if not items or any(item == "" for item in items):
        raise argparse.ArgumentTypeError("--joints 不能为空且不能含空项")
    joints: list[int] = []
    for item in items:
        try:
            joints.append(int(item))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"--joints 含非法整数: {item!r}"
            ) from exc
    return joints


def _parse_frequency_list(raw: str) -> list[float]:
    """解析 ``--frequencies``（逗号分隔的频率 Hz）。

    Args:
        raw: 逗号分隔字符串，如 ``"0.5,1.0"``。

    Returns:
        频率列表（保持输入顺序与重复项）。

    Raises:
        argparse.ArgumentTypeError: 含空项或非数值时。
    """
    items = [item.strip() for item in raw.split(",")]
    if not items or any(item == "" for item in items):
        raise argparse.ArgumentTypeError("--frequencies 不能为空且不能含空项")
    frequencies: list[float] = []
    for item in items:
        try:
            frequencies.append(float(item))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"--frequencies 含非法数值: {item!r}"
            ) from exc
    return frequencies


def _speed_ratio_type(raw: str) -> float:
    """argparse 类型校验：``--speed`` 必须落在 (0, 1.0]。

    Args:
        raw: 命令行原始字符串。

    Returns:
        解析后的浮点速度比例。

    Raises:
        argparse.ArgumentTypeError: 当值不在 (0, 1.0] 时。
    """
    value = float(raw)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(
            f"--speed 必须在 (0, 1.0]，得到 {value}"
        )
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    """构造批量入口命令行解析器（显式项才覆盖 YAML）。

    本函数是旧的唯一解析器实现：``main()`` 与旧 exp17 兼容入口
    （``run_exp17_entry``）共用同一个解析器，禁止第二份参数定义。

    Returns:
        解析器实例；未显式提供的可覆盖项使用 ``None`` 或 ``SUPPRESS``，
        保证“默认 < YAML < 显式 CLI”的优先级。
    """
    parser = argparse.ArgumentParser(
        description="RM65 六关节跟踪带宽批量实验（正式入口）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=None,
        help=(
            "批量实验 YAML 配置路径（默认 "
            "configs/experiments/rm65_joint_bandwidth.yaml）"
        ),
    )
    parser.add_argument(
        "--backend",
        choices=["sim", "fake"],
        default=None,
        help="执行后端（仅 sim/fake；默认取配置）",
    )
    parser.add_argument(
        "--joints",
        type=_parse_joint_list,
        default=None,
        help="逗号分隔的关节索引，如 0,1,2（默认取配置）",
    )
    parser.add_argument(
        "--frequencies",
        type=_parse_frequency_list,
        default=None,
        help="逗号分隔的扫频频率 Hz，如 0.5,1.0（默认取配置）",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=None,
        help="正弦幅值 rad（默认取配置）",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="每频点持续时间 s（默认取配置，历史值为 3.0）",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="控制步长 s（默认取配置，历史值为 DT）",
    )
    parser.add_argument(
        "--speed",
        type=_speed_ratio_type,
        default=None,
        help="速度比例 (0, 1.0]（默认取配置）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出根目录（默认取配置 results/rm65_joint_bandwidth）",
    )
    parser.add_argument(
        "--save-npz",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="保存每点 NPZ（默认取配置，默认开启）",
    )
    parser.add_argument(
        "--save-csv",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="保存每点 CSV（默认取配置，默认关闭）",
    )
    parser.add_argument(
        "--save-png",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="保存每点/汇总 PNG（默认取配置，默认开启）",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="日志级别（默认 INFO）",
    )
    return parser


def collect_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """收集命令行显式覆盖项（未提供项不进入 overrides）。

    公开接缝：旧 exp17 兼容入口与 ``main()`` 使用同一实现，保证“只有显式
    CLI 项才覆盖旧默认/批量 YAML”的语义一致。

    Args:
        args: 解析后的命令行参数。

    Returns:
        批量配置键到显式值的映射；``SUPPRESS``/``None`` 项不出现。
    """
    overrides: dict[str, Any] = {}
    for arg_name, config_key in _CLI_OVERRIDE_MAP.items():
        if not hasattr(args, arg_name):
            continue
        value = getattr(args, arg_name)
        if value is None:
            continue
        overrides[config_key] = value
    return overrides


# 兼容旧私有名（无第二份实现，均为同一对象）
_build_arg_parser = build_arg_parser
_collect_overrides = collect_overrides


def main(argv: Sequence[str] | None = None) -> int:
    """批量入口主函数：解析配置 → 执行 → 打印运行目录/中文错误。

    Args:
        argv: 命令行参数（None 表示使用 ``sys.argv``）。

    Returns:
        进程退出码：成功 0，失败 1，用户中断 130。
    """
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    config_path = (
        DEFAULT_EXPERIMENT_CONFIG
        if args.experiment_config is None
        else Path(args.experiment_config)
    )
    try:
        config = load_batch_config(config_path, collect_overrides(args))
        run_dir = run_configured_batch(config)
    except KeyboardInterrupt:
        print(
            "\n⚠️ 批量实验被用户中断；运行状态已尽力标记为 aborted。",
            file=sys.stderr,
        )
        return 130
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"\n❌ 批量实验失败: {exc}", file=sys.stderr)
        return 1
    print(f"\n✅ 批量实验完成，运行目录: {run_dir.resolve()}")
    return 0


def _legacy_default_overrides() -> dict[str, Any]:
    """返回旧 exp17 入口的默认参数集（调用时读取模块全局，保持 monkeypatch 接缝）。

    该映射只作为 ``load_batch_config`` 的 ``defaults`` 默认层使用：可被 YAML
    文件与显式 CLI 覆盖，且不会进入 ``batch_config_source.overrides``。

    Returns:
        批量配置键到旧默认值的映射；列表字段为调用时全局值的副本。
    """
    return {
        "backend": "sim",
        "joints": list(JOINTS),
        "frequencies_hz": list(FREQUENCIES_HZ),
        "amplitude_rad": AMPLITUDE_RAD,
        "duration_s": DURATION_S,
        "dt": DT,
        "speed_ratio": 1.0,
        "save_npz": True,
        "save_csv": False,
        "save_png": True,
    }


def run_exp17_entry(
    argv: Sequence[str] | None,
    *,
    output_root: Path,
    env_cls: type | None = None,
    experiment_cls: type | None = None,
    joint_names: Sequence[str] | None = None,
    base_q: Sequence[float] | None = None,
    legacy_overrides: Mapping[str, Any] | None = None,
) -> Path:
    """旧 exp17 兼容入口：用正式批量 CLI 解析 argv 后按旧默认参数集执行。

    参数优先级（从低到高）：内置旧默认参数集 < ``legacy_overrides``（旧 facade
    在调用时读取的模块级 monkeypatch 对象）< ``--experiment-config`` 指向的
    YAML 文件 < 命令行显式项。因此旧脚本真实 ``sys.argv``、既有测试对旧模块
    全局的 monkeypatch 与 ``--experiment-config`` 均生效；旧默认参数集只作为
    ``defaults`` 默认层，不会压过 YAML，也不会被记录成显式覆盖。旧入口不复制
    任何批量编排实现（唯一实现在本模块 ``run_bandwidth_batch``）。

    Args:
        argv: 命令行参数；None 表示使用 ``sys.argv[1:]``。
        output_root: 旧入口默认输出根；未显式给 ``--output-dir`` 时若 YAML 提供
            ``output_root`` 则以 YAML 为准（文件 > 默认层），显式
            ``--output-dir`` 才覆盖文件。
        env_cls: sim 环境类替身；None 表示使用默认 ``RM65Env``。
        experiment_cls: 实验类替身；None 表示使用默认 ``TrackingExperiment``。
        joint_names: 关节中文名；None 表示使用默认六关节名称。
        base_q: 基础关节角；None 表示使用 ``INIT_Q``。
        legacy_overrides: 旧参数集的默认层覆盖（兼容 facade 接缝；不记为显式项）。

    Returns:
        本次运行的运行目录。

    Raises:
        SystemExit: ``--help``（退出码 0）或未知参数（非零）由 argparse 抛出。
        ValueError: 配置或执行计划校验失败。
        OSError: 运行产物写入失败。
    """
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    config_path = (
        None if args.experiment_config is None else Path(args.experiment_config)
    )
    # 旧默认参数集 + facade 全局只作为 defaults 层：不得压过 YAML，不得记 explicit
    defaults: dict[str, Any] = _legacy_default_overrides()
    defaults["output_root"] = Path(output_root)
    if legacy_overrides is not None:
        defaults.update(legacy_overrides)
    config = load_batch_config(
        config_path,
        collect_overrides(args),
        defaults=defaults,
    )
    # 旧 facade 传入的是旧默认名集（默认 6 个关节名）；一旦 CLI --joints 选中
    # 子集/重排，必须按选中关节索引重新映射名称（旧入口不得忽略 --joints）。
    # 保持 monkeypatch 的 JOINT_NAMES 接缝：名称仍取自调用方传入的序列。
    resolved_joint_names = joint_names
    if joint_names is not None:
        names = [str(name) for name in joint_names]
        selected_joints = [int(index) for index in config["joints"]]
        if len(names) == len(JOINT_NAMES):
            resolved_joint_names = [names[index] for index in selected_joints]
    return run_configured_batch(
        config,
        env_cls=env_cls,
        experiment_cls=experiment_cls,
        joint_names=resolved_joint_names,
        base_q=base_q,
    )


if __name__ == "__main__":
    sys.exit(main())
