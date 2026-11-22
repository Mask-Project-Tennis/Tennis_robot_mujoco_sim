"""跟踪性能可视化（matplotlib）。

提供单次跟踪曲线、Bode 频率响应图、终端指标打印三种输出。
实时弹窗模式（show_realtime）切换到交互 backend 后阻塞显示。

J2a 消费者契约（本模块为唯一绘图/打印消费者）：
- 指标有效性以 ``individual_metrics`` 为事实来源；缺失值以 NaN 断点显示，
  绝不把缺失点画成 0，也不跨缺失段连线。
- 旧数据（无 v2 元数据）的有限数值可显示，但统一标注 ``legacy_unspecified``；
  状态与数值冲突时保守遮罩为 ``unavailable``。
- 相位参考线为 +45°/+90°（相位差正值表示实际滞后于期望，旧 -45°/-90°
  超前语义不再使用）。
- 横轴频率的时间基准必须在轴标签中注明：simulation/synthetic frequency；
  真机只有 command frequency，物理响应不可得。
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.joint_test.types import (
    Metrics,
    SweepResult,
    TrackingResult,
    WaveformType,
)

logger = logging.getLogger(__name__)

# 旧数据/旧接口未记录分析元数据时的统一标签（冻结契约）
LEGACY_UNSPECIFIED = "legacy_unspecified"

# v2 指标状态（冻结枚举）
STATUS_VALID = "valid"
STATUS_UNAVAILABLE = "unavailable"
STATUS_NOT_APPLICABLE = "not_applicable"

# 状态中文说明
_STATUS_TEXT = {
    STATUS_VALID: "有效",
    STATUS_UNAVAILABLE: "不可得",
    STATUS_NOT_APPLICABLE: "不适用",
    LEGACY_UNSPECIFIED: "旧数据未标注",
}

# 消费者兜底原因：记录状态为 valid 但数值缺失/非有限，属于数据自相矛盾
REASON_INCONSISTENT = "inconsistent_metric_status"

# 六个可选指标名（冻结契约）
METRIC_NAMES: tuple[str, ...] = (
    "amplitude_ratio",
    "phase_lag_deg",
    "rise_time_s",
    "settling_time_s",
    "overshoot_pct",
    "steady_state_error_rad",
)

# 指标名 → SweepResult 数组字段
_SWEEP_ARRAY_ATTRS = {
    "amplitude_ratio": "amplitude_ratios",
    "phase_lag_deg": "phase_lags_deg",
}


def describe_metric(
    metrics: Metrics, metric_name: str
) -> tuple[float | None, str, str]:
    """解析单个指标的（显示值, 状态, 原因）。

    判定顺序（R2 收紧后的冻结口径）：

    1. 仅当 ``analysis_version`` 属于 {None, "", "legacy_unspecified"} 时视为
       真正 legacy 数据，走兼容分支：有限旧值可显示并标注
       ``legacy_unspecified``，缺失或非有限则标 ``unavailable``。
    2. 其余任何版本（典型 ``joint_tracking_v2``）严格以
       ``metric_status``/``metric_reasons`` 为事实来源：

       - 以原始值是否存在（``raw is not None``，含 NaN/Inf/字符串）判定
         是否“携带原值”，不能只看能否转成有限浮点；缺失状态键、状态非
         字符串、未知状态、valid 但原值缺失/非有限、valid 但原因键缺失或
         非字符串、valid 但原因非空、非 valid 却携带原值，均保守遮罩为
         ``unavailable``；
       - 遮罩时优先保留可用的非空字符串原因（如 ``poor_sine_fit``），
         原因缺键或为 None/0/False 等非字符串时不得按空串洗白，改用
         ``inconsistent_metric_status``；
       - 非 valid 状态且原值缺失时，原因键必须存在且为字符串（空串或
         枚举原因均可），此时保留原状态与原因原文；``not_applicable`` +
         None + ``""`` 属合法组合。

    Args:
        metrics: 指标对象（新契约 Metrics 或旧字段兼容对象）。
        metric_name: 指标名，取值见 ``METRIC_NAMES``。

    Returns:
        (value, status, reason)：value 为有限浮点数或 None；status 取值
        valid/unavailable/not_applicable/legacy_unspecified；reason 为原因代码，
        旧数据为 ``legacy_unspecified``。
    """
    raw = getattr(metrics, metric_name, None)

    value: float | None = None
    if raw is not None:
        try:
            candidate = float(raw)
        except (TypeError, ValueError):
            candidate = None
        if candidate is not None and np.isfinite(candidate):
            value = float(candidate)

    version = getattr(metrics, "analysis_version", None)
    version_text = "" if version is None else str(version)

    # 真正 legacy 数据：无 v2 元数据，有限旧值可显示但必须标注来源不确定
    if version_text in ("", LEGACY_UNSPECIFIED):
        if value is None:
            return None, STATUS_UNAVAILABLE, LEGACY_UNSPECIFIED
        return value, LEGACY_UNSPECIFIED, LEGACY_UNSPECIFIED

    # v2 严格分支：以原始值/状态/原因三者是否自洽判定，任何冲突保守遮罩
    status_map_raw = getattr(metrics, "metric_status", None)
    reason_map_raw = getattr(metrics, "metric_reasons", None)
    status_map = status_map_raw if isinstance(status_map_raw, dict) else {}
    reason_map = reason_map_raw if isinstance(reason_map_raw, dict) else {}

    # 原因元数据必须是字符串才可用：None/0/False 等不得被空串洗白
    raw_reason = reason_map.get(metric_name) if metric_name in reason_map else None
    usable_reason = raw_reason if isinstance(raw_reason, str) and raw_reason else ""

    # 缺状态键或状态非字符串：保守遮罩，尽量保留具体原因
    if metric_name not in status_map:
        return None, STATUS_UNAVAILABLE, usable_reason or REASON_INCONSISTENT
    recorded = status_map[metric_name]
    if not isinstance(recorded, str):
        return None, STATUS_UNAVAILABLE, usable_reason or REASON_INCONSISTENT
    status = recorded

    if status == STATUS_VALID:
        # valid 必须同时满足：原值可转有限浮点、原因键存在且为字符串空串
        if value is None or not isinstance(raw_reason, str):
            return None, STATUS_UNAVAILABLE, usable_reason or REASON_INCONSISTENT
        if raw_reason:
            # 声称 valid 却带原因：原因本身即冲突证据，优先保留具体原因
            return None, STATUS_UNAVAILABLE, raw_reason
        return value, STATUS_VALID, ""

    if status in (STATUS_UNAVAILABLE, STATUS_NOT_APPLICABLE):
        if raw is not None:
            # 非 valid 却携带任何非 None 原值（含 NaN/Inf/字符串）：不可信
            return None, STATUS_UNAVAILABLE, usable_reason or REASON_INCONSISTENT
        if not isinstance(raw_reason, str):
            # 原值缺失时原因键必须存在且为字符串，否则元数据不完整
            return None, STATUS_UNAVAILABLE, REASON_INCONSISTENT
        return None, status, raw_reason

    # 未知状态：保守遮罩并尽量保留原因
    return None, STATUS_UNAVAILABLE, usable_reason or REASON_INCONSISTENT


def metric_text(value: float | None, digits: int) -> str:
    """把指标值格式化为 CSV 单元格文本（None → 空字符串）。

    Args:
        value: 指标值或 None。
        digits: 小数位数。

    Returns:
        数值文本；None 返回空字符串（区分 None 与真实 0）。
    """
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def configure_frequency_axis(ax: Axes, freqs: np.ndarray) -> None:
    """配置频率横轴：log 刻度，并为单点/空数据给出合法范围。

    缺失值不能参与范围计算；当有效频点不足 2 个时，matplotlib 的 log
    自动缩放会退化为非正值范围并报错，因此显式设置可视范围。

    Args:
        ax: matplotlib 坐标轴。
        freqs: 频率数组（可含 NaN，但必须有限正值才参与范围）。
    """
    ax.set_xscale("log")
    values = np.asarray(freqs, dtype=float)
    positive = values[np.isfinite(values) & (values > 0.0)]
    if positive.size == 0:
        # 完全没有有效频率：给出占位范围，避免 log 轴崩溃
        ax.set_xlim(1.0, 10.0)
        return
    low = float(positive.min())
    high = float(positive.max())
    if low == high:
        ax.set_xlim(low / 2.0, high * 2.0)
    else:
        ax.set_xlim(low / 1.5, high * 1.5)


def analysis_metadata(metrics: Metrics) -> tuple[str, str, str]:
    """读取分析元数据（版本, 方法, 时间基准），旧数据回退到安全默认。

    Args:
        metrics: 指标对象。

    Returns:
        (analysis_version, analysis_method, analysis_timebase)；任何字段
        为空时回退为 legacy_unspecified/unspecified，保证 CSV 元数据非空。
    """
    version = str(
        getattr(metrics, "analysis_version", LEGACY_UNSPECIFIED)
        or LEGACY_UNSPECIFIED
    )
    method = str(
        getattr(metrics, "analysis_method", LEGACY_UNSPECIFIED)
        or LEGACY_UNSPECIFIED
    )
    timebase = str(
        getattr(metrics, "analysis_timebase", "unspecified") or "unspecified"
    )
    return version, method, timebase


def sweep_timebase(sweep: SweepResult) -> str:
    """提取一次扫频的时间基准（以 individual_metrics 为事实来源）。

    Args:
        sweep: 扫频结果。

    Returns:
        单一时间基准字符串；混合时为 ``mixed``，无记录时为 ``unspecified``。
    """
    values = [
        str(getattr(metric, "analysis_timebase", "unspecified") or "unspecified")
        for metric in (sweep.individual_metrics or [])
    ]
    if not values:
        return "unspecified"
    unique = sorted(set(values))
    if len(unique) == 1:
        return unique[0]
    if "sample_paired_only" in unique:
        return "sample_paired_only"
    return "mixed"


def frequency_axis_label(timebase: str) -> str:
    """按时间基准生成频率横轴标签（不得把命令频率说成物理频率）。

    Args:
        timebase: 分析时间基准字符串。

    Returns:
        matplotlib 横轴标签。
    """
    if timebase == "simulation_time":
        return "Simulation frequency (Hz)"
    if timebase == "synthetic_time":
        return "Synthetic frequency (Hz)"
    if timebase == "sample_paired_only":
        return "Command frequency (Hz)"
    if timebase == "mixed":
        return "Frequency (Hz) [mixed timebase]"
    return "Frequency (Hz) [timebase unspecified]"


def sweep_metric_array(sweep: SweepResult, metric_name: str) -> np.ndarray:
    """把扫频指标的聚合数组按 individual_metrics 事实来源遮罩为 NaN。

    缺失/不可得/不适用/状态冲突的频点一律变为 NaN，保证绘图断点而非 0 值。

    Args:
        sweep: 扫频结果。
        metric_name: 指标名（amplitude_ratio 或 phase_lag_deg）。

    Returns:
        一维浮点数组；不可得位置为 np.nan。
    """
    attr = _SWEEP_ARRAY_ATTRS[metric_name]
    values = np.asarray(getattr(sweep, attr), dtype=float).copy()
    metrics_list = list(sweep.individual_metrics or [])
    if not metrics_list:
        return values
    if len(metrics_list) != values.size:
        # 聚合数组与逐点指标长度不一致：保守全部遮罩并记录告警
        logger.warning(
            "扫频聚合数组与 individual_metrics 长度不一致: %d vs %d",
            values.size,
            len(metrics_list),
        )
        return np.full(values.shape, np.nan, dtype=float)
    for index, metric in enumerate(metrics_list):
        value, _status, _reason = describe_metric(metric, metric_name)
        values[index] = np.nan if value is None else value
    return values


def _any_legacy(sweep: SweepResult) -> bool:
    """判断扫频中是否含未标注的旧数据指标。"""
    metrics_list = list(sweep.individual_metrics or [])
    if not metrics_list:
        return False
    return any(
        analysis_metadata(metric)[0] == LEGACY_UNSPECIFIED
        for metric in metrics_list
    )


def _step_time_note(metrics: Metrics) -> str:
    """生成 STEP 图的时间基准说明（依据分析元信息）。

    Args:
        metrics: STEP 指标对象。

    Returns:
        Figure 级时间标注文本。
    """
    _version, method, timebase = analysis_metadata(metrics)
    if timebase == "simulation_time":
        return f"STEP time axis: simulation time (method={method})"
    if timebase == "synthetic_time":
        return f"STEP time axis: synthetic time (method={method})"
    if timebase == "sample_paired_only":
        return (
            "STEP time axis: command time — physical response unavailable "
            f"(method={method})"
        )
    return f"STEP time axis: timebase unspecified (method={method})"


class ResultPlotter:
    """绘图组件：单次曲线 + Bode 图 + 对比模式 + 终端打印。

    Args:
        output_dir: 输出目录，不存在自动创建。
        backend: matplotlib 后端（默认 TkAgg，用于实时弹窗）。
    """

    def __init__(
        self,
        output_dir: Path,
        backend: str = "TkAgg",
    ) -> None:
        """初始化绘图器。"""
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._backend = backend

    @property
    def output_dir(self) -> Path:
        """输出目录。"""
        return self._out

    def plot_single(
        self,
        result: TrackingResult,
        metrics: Metrics,
        fake_result: TrackingResult | None = None,
        *,
        output_path: Path | None = None,
    ) -> Path:
        """绘制单次测试图并保存为 PNG。

        Args:
            result: 跟踪结果。
            metrics: 指标。
            fake_result: 可选，FakeRobot 完美跟踪基准线。
            output_path: 可选显式输出路径；None 时沿用历史命名写入
                ``output_dir`` 根目录（兼容既有调用方）。

        Returns:
            保存的 PNG 文件路径。
        """
        if output_path is None:
            out_path = self._out / self._single_file_name(result)
        else:
            out_path = Path(output_path)
        figure = self._render_single_figure(result, metrics, fake_result)
        self._save_figure(figure, out_path)
        return out_path

    def _render_single_figure(
        self,
        result: TrackingResult,
        metrics: Metrics,
        fake_result: TrackingResult | None = None,
    ) -> Figure:
        """构建单次测试图：3 子图（指令vs实际、误差、Lissajous 相图）。

        只负责构建 Figure：不写盘、不弹窗（供 plot_single / show_realtime 复用）。

        Args:
            result: 跟踪结果。
            metrics: 指标。
            fake_result: 可选，FakeRobot 完美跟踪基准线。

        Returns:
            构建完成的 matplotlib Figure。
        """
        j = result.config.joint_idx
        wf = result.config.waveform

        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

        # 子图 1: 指令 vs 实际
        ax1 = axes[0]
        ax1.plot(result.time, result.q_desired[:, j], "b-", lw=1.5, label="q_desired")
        ax1.plot(result.time, result.q_actual[:, j], "r-", lw=1.5, label="q_actual")
        if fake_result is not None:
            ax1.plot(
                fake_result.time, fake_result.q_actual[:, j],
                "g--", lw=1.0, label="FakeRobot (perfect)",
            )
        ax1.set_ylabel("Joint angle (rad)")
        ax1.set_title(
            f"{wf.value.upper()} @ {result.config.frequency_hz:.2f} Hz, "
            f"A={result.config.amplitude_rad:.3f} rad, joint={j}, "
            f"backend={result.backend.value}"
        )
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)

        # 子图 2: 跟踪误差（用当前数组重算配对差，不读 result.tracking_error 缓存，
        # 避免外部更新 q_desired/q_actual 后轨迹与误差线自相矛盾）
        ax2 = axes[1]
        paired_error = result.q_desired[:, j] - result.q_actual[:, j]
        ax2.plot(
            result.time, paired_error, "k-", lw=1.0,
            label="error (q_des-q_act)",
        )
        ax2.axhline(
            y=metrics.rmse_rad, color="orange", ls="--", lw=0.8,
            label=f"±RMSE={metrics.rmse_rad:.4f}",
        )
        ax2.axhline(y=-metrics.rmse_rad, color="orange", ls="--", lw=0.8)
        ax2.set_ylabel("Tracking error (rad)")
        ax2.legend(loc="upper right")
        ax2.grid(True, alpha=0.3)

        # 子图 3: 相图 (Lissajous)
        ax3 = axes[2]
        ax3.plot(
            result.q_desired[:, j], result.q_actual[:, j],
            "purple", lw=1.0,
        )
        lim_lo = min(result.q_desired[:, j].min(), result.q_actual[:, j].min())
        lim_hi = max(result.q_desired[:, j].max(), result.q_actual[:, j].max())
        ax3.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=0.5, label="perfect")
        ax3.set_xlabel("q_desired (rad)")
        ax3.set_ylabel("q_actual (rad)")
        ax3.set_title("Phase plot (Lissajous)")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect("equal")

        # STEP：时间轴含义必须依据分析元信息标注
        notes: list[str] = []
        if wf == WaveformType.STEP:
            notes.append(_step_time_note(metrics))
        if analysis_metadata(metrics)[0] == LEGACY_UNSPECIFIED:
            notes.append(
                "legacy_unspecified: 旧数据未标注分析元数据，数值仅供参考"
            )
        for index, note in enumerate(notes):
            fig.text(0.5, 0.012 + 0.022 * index, note, ha="center", fontsize=8)

        plt.tight_layout(
            rect=(0.0, 0.03 + 0.03 * len(notes), 1.0, 1.0)
        )

        return fig

    def plot_bode(
        self,
        sweep: SweepResult,
        *,
        output_path: Path | None = None,
    ) -> Path:
        """绘制频率响应图并保存为 PNG。

        Args:
            sweep: 批量扫频结果。
            output_path: 可选显式输出路径；None 时沿用历史命名
                ``bode_j<joint>.png`` 写入 ``output_dir`` 根目录。

        Returns:
            保存的 PNG 文件路径。
        """
        if output_path is None:
            out_path = self._out / f"bode_j{sweep.joint_idx}.png"
        else:
            out_path = Path(output_path)
        figure = self._render_bode_figure(sweep)
        self._save_figure(figure, out_path)
        return out_path

    def _render_bode_figure(self, sweep: SweepResult) -> Figure:
        """构建 Bode 图（幅频 + 相频），不写盘。

        Args:
            sweep: 批量扫频结果。

        Returns:
            构建完成的 matplotlib Figure。
        """
        freqs = np.asarray(sweep.frequencies_hz, dtype=float)
        amplitudes = sweep_metric_array(sweep, "amplitude_ratio")
        phases = sweep_metric_array(sweep, "phase_lag_deg")
        timebase = sweep_timebase(sweep)
        legacy = _any_legacy(sweep)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

        # 幅频：NaN 自动保留断点
        ax1.plot(freqs, amplitudes, "bo-", lw=1.5, label="measured")
        ax1.axhline(
            y=1 / np.sqrt(2), color="r", ls="--", lw=0.8,
            label="-3dB (0.707)",
        )
        ax1.set_ylabel("Amplitude ratio A_act/A_des")
        ax1.set_title(
            f"Frequency Response — joint={sweep.joint_idx}, "
            f"A={sweep.amplitude_rad:.3f} rad, {sweep.waveform.value}"
        )
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        configure_frequency_axis(ax1, freqs)

        # 相频：相位差（正值表示实际滞后于期望），参考线 +45°/+90°
        ax2.plot(freqs, phases, "ro-", lw=1.5, label="measured")
        ax2.axhline(y=45.0, color="gray", ls="--", lw=0.8, label="+45°")
        ax2.axhline(y=90.0, color="gray", ls=":", lw=0.8, label="+90°")
        ax2.set_xlabel(frequency_axis_label(timebase))
        ax2.set_ylabel("Phase shift (deg)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        configure_frequency_axis(ax2, freqs)

        notes: list[str] = []
        if timebase == "sample_paired_only":
            notes.append(
                "Command frequency axis: physical response unavailable "
                "(timebase unverified)"
            )
        if legacy:
            notes.append(
                "legacy_unspecified: 旧数据未标注有效性，仅显示有限旧值"
            )
        if np.isnan(amplitudes).any() or np.isnan(phases).any():
            notes.append(
                "不可得/不适用频点已断开显示（不视为 0，不跨缺失连线）"
            )
        for index, note in enumerate(notes):
            fig.text(0.5, 0.012 + 0.022 * index, note, ha="center", fontsize=8)

        plt.tight_layout(
            rect=(0.0, 0.03 + 0.03 * len(notes), 1.0, 1.0)
        )
        return fig

    def _single_file_name(self, result: TrackingResult) -> str:
        """返回历史单点 PNG 文件名（保持旧命名契约）。"""
        j = result.config.joint_idx
        wf = result.config.waveform
        return (
            f"tracking_{result.backend.value}_{wf.value}_j{j}_"
            f"f{result.config.frequency_hz:.2f}_"
            f"A{result.config.amplitude_rad:.3f}.png"
        )

    def _save_figure(self, figure: Figure, path: Path) -> None:
        """保存 Figure 到指定路径并关闭，父目录不存在时自动创建。

        无论保存成功与否都在 ``finally`` 中关闭 Figure，避免保存失败时泄漏
        未关闭的画布。
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            figure.savefig(str(path), dpi=120, bbox_inches="tight")
        finally:
            plt.close(figure)

    def show_realtime(
        self,
        result: TrackingResult,
        metrics: Metrics,
        fake_result: TrackingResult | None = None,
        *,
        output_path: Path | None = None,
    ) -> Path | None:
        """实验后弹窗显示（阻塞）。

        默认仅显示、不落盘并返回 None；显式给出 ``output_path`` 时先保存
        PNG（父目录自动创建）再显示，返回保存路径。实验编排不应传
        ``output_path``，以保证 realtime 弹窗不产生额外文件。

        Args:
            result: 跟踪结果。
            metrics: 指标。
            fake_result: 可选，FakeRobot 完美跟踪基准线。
            output_path: 可选保存路径；None 表示仅显示。

        Returns:
            保存路径；仅显示时返回 None。
        """
        # 先切换 backend，再创建 Figure：Figure 必须由目标 backend 创建，
        # 否则 Agg 下的画布在切到交互 backend 后无法正常显示。
        if matplotlib.get_backend().lower() == "agg":
            try:
                plt.switch_backend(self._backend)
            except Exception as e:  # noqa: BLE001 - 切换失败仅回退为仅显示
                logger.warning("无法切换 matplotlib backend: %s", e)
        figure = self._render_single_figure(result, metrics, fake_result)
        saved_path: Path | None = None
        try:
            if output_path is not None:
                saved_path = Path(output_path)
                saved_path.parent.mkdir(parents=True, exist_ok=True)
                figure.savefig(
                    str(saved_path), dpi=120, bbox_inches="tight",
                )
            plt.show()  # 阻塞直到用户关闭窗口
        finally:
            # 保存或显示失败也必须关闭 Figure，避免泄漏画布
            plt.close(figure)
        return saved_path

    @staticmethod
    def _print_optional(
        metrics: Metrics,
        metric_name: str,
        label: str,
        digits: int,
        unit: str = "",
    ) -> None:
        """打印单个可选指标：有值显示数值，缺失显示状态与原因。

        Args:
            metrics: 指标对象。
            metric_name: 指标名。
            label: 中文标签。
            digits: 小数位数。
            unit: 数值单位后缀。
        """
        value, status, reason = describe_metric(metrics, metric_name)
        if value is not None:
            print(f"  {label}: {value:.{digits}f}{unit} [{status}]")
        else:
            status_text = _STATUS_TEXT.get(status, "不可得")
            print(
                f"  {label}: {status_text} "
                f"(status={status}, reason={reason})"
            )

    @staticmethod
    def print_metrics(metrics: Metrics) -> None:
        """格式化打印指标到 stdout（含 v2 状态/原因，旧数据标注 legacy）。

        参照 scan_joint_safety.py 的输出风格。

        Args:
            metrics: 指标对象。
        """
        version, method, timebase = analysis_metadata(metrics)
        print(f"\n{'=' * 60}")
        print(
            f"  跟踪性能指标 — {metrics.waveform.value.upper()} "
            f"@ joint {metrics.target_joint}"
        )
        print(f"{'=' * 60}")
        print(
            f"  分析契约: version={version}, method={method}, "
            f"timebase={timebase}"
        )
        window = getattr(metrics, "analysis_window_s", None)
        if window is not None:
            print(f"  分析窗口: [{window[0]:.3f}, {window[1]:.3f}] s")
        print(
            f"  RMSE:              {metrics.rmse_rad:.6f} rad "
            f"({np.degrees(metrics.rmse_rad):.4f}°)"
        )
        print(
            f"  最大误差:          {metrics.max_error_rad:.6f} rad "
            f"({np.degrees(metrics.max_error_rad):.4f}°)"
        )
        print(f"  平均误差 (des-act):  {metrics.mean_error_rad:.6f} rad")

        waveform = metrics.waveform
        if waveform in (
            WaveformType.SINE,
            WaveformType.TRIANGLE,
            WaveformType.SQUARE,
            WaveformType.CHIRP,
        ):
            ResultPlotter._print_optional(
                metrics, "amplitude_ratio", "幅值比 A_act/A_des", 4
            )
            ResultPlotter._print_optional(
                metrics, "phase_lag_deg", "相位滞后", 2, "°"
            )
        if waveform == WaveformType.STEP:
            ResultPlotter._print_optional(
                metrics, "rise_time_s", "上升时间 (10-90%)", 4, " s"
            )
            ResultPlotter._print_optional(
                metrics, "settling_time_s", "稳定时间 (Settling time)", 4, " s"
            )
            ResultPlotter._print_optional(
                metrics, "overshoot_pct", "超调量", 2, " %"
            )
            ResultPlotter._print_optional(
                metrics,
                "steady_state_error_rad",
                "稳态误差 (actual-target)",
                6,
                " rad",
            )
        print(f"{'=' * 60}\n")
