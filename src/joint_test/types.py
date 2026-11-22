"""单关节跟踪实验的数据结构定义。

包含波形/后端枚举与实验配置/结果 dataclass，所有后续组件
（waveform/safety/recorder/analyzer/plotter/experiment）均依赖本模块。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from typing import TypeGuard, cast

import numpy as np
import yaml  # type: ignore[import-untyped]  # PyYAML 无类型存根，精确抑制避免新增 mypy 基线失败项


class WaveformType(Enum):
    """波形类型枚举。"""

    SINE = "sine"
    TRIANGLE = "triangle"
    SQUARE = "square"
    CHIRP = "chirp"
    STEP = "step"


class BackendType(Enum):
    """执行后端类型枚举。"""

    SIM = "sim"      # RM65Env (MuJoCo)
    FAKE = "fake"    # FakeRobot (完美跟踪 Mock)
    REAL = "real"    # RobotInterface (真机 SDK)


@dataclass(frozen=True)
class WaveformConfig:
    """波形生成参数（不可变）。

    Attributes:
        waveform: 波形类型。
        joint_idx: 目标关节索引（0-5）。
        frequency_hz: 基础频率（Hz）。
        amplitude_rad: 幅值（弧度）。
        offset_rad: 直流偏置（默认 INIT_Q[joint_idx]）。
        duration_s: 实验时长（秒）。
        end_frequency_hz: Chirp 终止频率（Hz），仅 CHIRP 使用。
        step_target_rad: Step 目标角度（弧度），仅 STEP 使用。
    """

    waveform: WaveformType
    joint_idx: int                    # 0-5
    frequency_hz: float
    amplitude_rad: float
    offset_rad: float                 # 直流偏置（默认 INIT_Q[joint_idx]）
    duration_s: float
    end_frequency_hz: float | None = None  # Chirp 终止频率
    step_target_rad: float | None = None   # Step 目标角度


@dataclass
class TrackingResult:
    """单次跟踪实验的完整时序数据。

    Attributes:
        config: 波形配置。
        backend: 执行后端。
        dt: 控制周期（秒）。
        time: 时间序列 (N,)，仿真存 k*dt（合成世界时间）。
        q_desired: 指令关节角 (N, 6)。
        q_actual: 实际关节角 (N, 6)。
        qdot_actual: 实际关节速度 (N, 6)。
        tracking_error: 目标关节跟踪误差 (N,)，由 __post_init__ 自动计算。
        wall_time: 墙钟时间戳 (N,)。仿真存 k*dt（合成世界时间），真机存 perf_counter()（观测时刻）。默认 None 保持向后兼容。
    """

    config: WaveformConfig
    backend: BackendType
    dt: float
    time: np.ndarray                  # (N,)
    q_desired: np.ndarray             # (N, 6)
    q_actual: np.ndarray              # (N, 6)
    qdot_actual: np.ndarray           # (N, 6)
    tracking_error: np.ndarray = field(init=False)  # (N,) 自动计算
    wall_time: np.ndarray | None = None  # (N,) 墙钟时间戳，向后兼容

    def __post_init__(self) -> None:
        """自动计算 tracking_error = q_desired[:, joint_idx] - q_actual[:, joint_idx]。"""
        j = self.config.joint_idx
        self.tracking_error = self.q_desired[:, j] - self.q_actual[:, j]


@dataclass
class Metrics:
    """跟踪性能指标。

    旧数据（metric_status 为空字典）中 None 表示该指标对此波形不适用；J2a 新输出的
    状态与原因由 metric_status/metric_reasons 显式记录，不再用 None 兼任该语义。

    Attributes:
        waveform: 波形类型。
        target_joint: 目标关节索引。
        rmse_rad: 均方根误差（弧度）。
        max_error_rad: 最大绝对误差（弧度）。
        mean_error_rad: 平均误差（弧度）。
        amplitude_ratio: 输出/输入幅值比（仅周期波形适用）。
        phase_lag_deg: 相位滞后（度，仅周期波形适用）。
        rise_time_s: 上升时间（秒，仅 STEP 适用）。
        settling_time_s: 稳定时间（秒，仅 STEP 适用）。
        overshoot_pct: 超调百分比（仅 STEP 适用）。
        steady_state_error_rad: 稳态误差（弧度，仅 STEP 适用）。
        analysis_version: 分析契约版本；旧数据默认 "legacy_unspecified"，新 analyzer
            固定写 "joint_tracking_v2"。
        analysis_method: 分析算法标识；旧数据默认 "legacy_unspecified"，新值为
            "sine_lstsq_offset"（SINE）、"step_observed_response"（STEP）或
            "time_error_only"（仅通用误差）。
        analysis_timebase: 时间基准标识；旧数据默认 "unspecified"，新值为
            "simulation_time"（SIM）、"synthetic_time"（FAKE）或
            "sample_paired_only"（REAL）。
        analysis_window_s: 有效分析窗口 (start, end)（秒，相对 result.time[0]）；
            SINE 为实际参与拟合的首/末时间，STEP 为指令跳变至记录末尾；
            无有效窗口则为 None。
        metric_status: 六个可选指标名到状态的映射；键为 amplitude_ratio、
            phase_lag_deg、rise_time_s、settling_time_s、overshoot_pct、
            steady_state_error_rad，状态只允许 "valid"/"unavailable"/
            "not_applicable"，旧数据为空字典。"valid" 时对应指标值必须是有限
            浮点且 reason 为空串；"unavailable"/"not_applicable" 时对应指标值
            必须为 None；状态与值冲突的输入由消费者保守遮罩为 unavailable。
        metric_reasons: 与 metric_status 同键的原因代码映射，旧数据为空字典；
            原因只用固定枚举："waveform_not_supported"、
            "chirp_frequency_response_unsupported"、
            "physical_timebase_unverified"、"insufficient_cycles"、
            "insufficient_samples"、"undersampled"、"degenerate_fit"、
            "poor_sine_fit"、"constant_input"、
            "constant_output_phase_undefined"、"no_step"、
            "non_single_step_command"、"threshold_not_reached"、"not_settled"、
            "insufficient_confirmation"；"valid" 时 reason 为空串，
            "not_applicable" 允许空串。
    """

    waveform: WaveformType
    target_joint: int
    rmse_rad: float
    max_error_rad: float
    mean_error_rad: float
    amplitude_ratio: float | None = None
    phase_lag_deg: float | None = None
    rise_time_s: float | None = None
    settling_time_s: float | None = None
    overshoot_pct: float | None = None
    steady_state_error_rad: float | None = None
    # ── J2a：分析契约元数据（旧数据全取默认值，向后兼容）──
    analysis_version: str = "legacy_unspecified"
    analysis_method: str = "legacy_unspecified"
    analysis_timebase: str = "unspecified"
    analysis_window_s: tuple[float, float] | None = None
    metric_status: dict[str, str] = field(default_factory=dict)
    metric_reasons: dict[str, str] = field(default_factory=dict)


@dataclass
class SweepResult:
    """批量扫频聚合结果（用于 Bode 图）。

    Attributes:
        joint_idx: 扫频目标关节索引。
        waveform: 波形类型。
        amplitude_rad: 扫频激励幅值（弧度）。
        frequencies_hz: 扫频频率序列 (M,)。
        amplitude_ratios: 各频率下的幅值比 (M,)。
        phase_lags_deg: 各频率下的相位滞后（度）(M,)。
        rmses_rad: 各频率下的 RMSE（弧度）(M,)。
        individual_metrics: 各频率点对应的 Metrics 列表。
    """

    joint_idx: int
    waveform: WaveformType
    amplitude_rad: float
    frequencies_hz: np.ndarray        # (M,)
    amplitude_ratios: np.ndarray      # (M,)
    phase_lags_deg: np.ndarray        # (M,)
    rmses_rad: np.ndarray             # (M,)
    individual_metrics: list[Metrics]


@dataclass
class TestConfig:
    """单次测试的完整配置（传给编排器）。

    注：速度比例（speed_ratio）属于实验级配置，在 ``TrackingExperiment.__init__``
    设置，不应放在此处；否则会被静默忽略。

    Attributes:
        waveform_cfg: 波形配置。
        backend: 执行后端。
        realtime_plot: 是否实时绘图。
        save_npz: 是否保存 NPZ 数据。
        save_csv: 是否保存 CSV 数据。
        save_png: 是否保存 PNG 图表。
        print_metrics: 是否打印指标摘要。
        compare_fake: 是否同时跑 FakeRobot 作对照。
    """

    __test__ = False

    waveform_cfg: WaveformConfig
    backend: BackendType
    realtime_plot: bool = False
    save_npz: bool = True
    save_csv: bool = False
    save_png: bool = True
    print_metrics: bool = True
    compare_fake: bool = False


# ── J2a：分析策略配置（默认值唯一来源为 configs/joint_tracking_analysis.yaml）──

# 分析配置文件的完整字段集合（未知/缺失字段一律拒绝，防止拼写错误静默生效）
_ANALYSIS_CONFIG_FIELDS: tuple[str, ...] = (
    "sine_discard_cycles",
    "sine_min_cycles",
    "sine_min_samples",
    "sine_min_samples_per_cycle",
    "fit_condition_max",
    "fit_residual_rtol",
    "signal_atol_rad",
    "step_settling_band_fraction",
    "step_confirmation_s",
    "step_confirmation_samples",
    "time_atol_s",
)

# 默认分析配置文件路径：由本模块文件位置定位，不依赖当前工作目录；仅计算路径，
# 真正的读文件发生在 AnalysisConfig.from_yaml() 调用时。
_DEFAULT_ANALYSIS_CONFIG_PATH: Path = (
    Path(__file__).resolve().parents[2] / "configs" / "joint_tracking_analysis.yaml"
)


def _is_non_bool_real(value: object) -> TypeGuard[float | int]:
    """判断是否为非 bool 实数（含 NumPy 实数标量）。

    Args:
        value: 待判断值。

    Returns:
        是非 bool 实数类型时为 True。
    """
    return not isinstance(value, bool) and isinstance(value, Real)


def _is_non_bool_integral(value: object) -> TypeGuard[int]:
    """判断是否为非 bool 整数（含 NumPy 整数标量）。

    Args:
        value: 待判断值。

    Returns:
        是非 bool 整数类型时为 True。
    """
    return not isinstance(value, bool) and isinstance(value, Integral)


def _is_mapping(value: object) -> TypeGuard[dict[object, object]]:
    """判断 YAML 解析结果是否为映射结构。

    Args:
        value: 待判断值。

    Returns:
        是映射时为 True。
    """
    return isinstance(value, dict)


def _require_finite_float(value: object, field_name: str) -> float:
    """把字段值校验为非 bool 有限实数并规范化为 Python float。

    Args:
        value: 待校验的字段原始值。
        field_name: 字段名，用于错误消息定位。

    Returns:
        规范化后的 Python float。

    Raises:
        ValueError: 不是非 bool 实数或不是有限值时抛出，消息含字段名。
    """
    if not _is_non_bool_real(value):
        raise ValueError(f"字段 {field_name} 必须是实数，实际为 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"字段 {field_name} 必须是有限实数，实际为 {value!r}")
    return result


def _require_int(value: object, field_name: str) -> int:
    """把字段值校验为非 bool 整数并规范化为 Python int。

    Args:
        value: 待校验的字段原始值。
        field_name: 字段名，用于错误消息定位。

    Returns:
        规范化后的 Python int。

    Raises:
        ValueError: 不是非 bool 整数时抛出，消息含字段名。
    """
    if not _is_non_bool_integral(value):
        raise ValueError(f"字段 {field_name} 必须是整数，实际为 {value!r}")
    return int(value)


@dataclass(frozen=True)
class AnalysisConfig:
    """关节跟踪指标分析的不可变配置。

    默认数值的唯一事实来源是 ``configs/joint_tracking_analysis.yaml``：构造函数
    要求显式给出全部 11 个字段，不在 Python 侧保留第二份默认值，避免默认值漂移。
    默认值不代表科学普适标准，只是本计划的工程设计选择。

    Attributes:
        sine_discard_cycles: 分析时排除的起始周期数。
        sine_min_cycles: 分析窗口内要求的最少完整周期跨度。
        sine_min_samples: 分析窗口最少采样点数。
        sine_min_samples_per_cycle: 每周期最少采样数门槛（检查 f×max(Δt)）。
        fit_condition_max: 正余弦设计矩阵允许的最大条件数。
        fit_residual_rtol: 拟合残差 RMS 相对拟合幅值的容限。
        signal_atol_rad: 输入振荡/零阶跃/指令平台的绝对判定容限（弧度）。
        step_settling_band_fraction: 稳定带宽相对指令跳变量的比例。
        step_confirmation_s: 最终连续入带后要求的最短持续时间（秒）。
        step_confirmation_samples: 最终连续入带段要求的最少样本数。
        time_atol_s: 时间窗口端点浮点比较容限（不用于容忍重复时间）。
    """

    sine_discard_cycles: float
    sine_min_cycles: float
    sine_min_samples: int
    sine_min_samples_per_cycle: float
    fit_condition_max: float
    fit_residual_rtol: float
    signal_atol_rad: float
    step_settling_band_fraction: float
    step_confirmation_s: float
    step_confirmation_samples: int
    time_atol_s: float

    def __post_init__(self) -> None:
        """校验并规范化全部字段（所有参数约束的唯一入口）。

        Raises:
            ValueError: 任一字段类型、有限性或范围非法，消息含字段名。
        """
        discard = _require_finite_float(self.sine_discard_cycles, "sine_discard_cycles")
        if discard < 0.0:
            raise ValueError(f"字段 sine_discard_cycles 必须 ≥ 0，实际为 {discard!r}")
        min_cycles = _require_finite_float(self.sine_min_cycles, "sine_min_cycles")
        if min_cycles <= 0.0:
            raise ValueError(f"字段 sine_min_cycles 必须 > 0，实际为 {min_cycles!r}")
        min_samples = _require_int(self.sine_min_samples, "sine_min_samples")
        if min_samples < 3:
            raise ValueError(f"字段 sine_min_samples 必须 ≥ 3，实际为 {min_samples!r}")
        min_spc = _require_finite_float(
            self.sine_min_samples_per_cycle, "sine_min_samples_per_cycle"
        )
        if min_spc <= 2.0:
            raise ValueError(
                f"字段 sine_min_samples_per_cycle 必须 > 2，实际为 {min_spc!r}"
            )
        cond_max = _require_finite_float(self.fit_condition_max, "fit_condition_max")
        if cond_max < 1.0:
            raise ValueError(f"字段 fit_condition_max 必须 ≥ 1，实际为 {cond_max!r}")
        rtol = _require_finite_float(self.fit_residual_rtol, "fit_residual_rtol")
        if rtol <= 0.0:
            raise ValueError(f"字段 fit_residual_rtol 必须 > 0，实际为 {rtol!r}")
        atol = _require_finite_float(self.signal_atol_rad, "signal_atol_rad")
        if atol <= 0.0:
            raise ValueError(f"字段 signal_atol_rad 必须 > 0，实际为 {atol!r}")
        band = _require_finite_float(
            self.step_settling_band_fraction, "step_settling_band_fraction"
        )
        if band <= 0.0 or band >= 1.0:
            raise ValueError(
                "字段 step_settling_band_fraction 必须在 (0, 1) 内，"
                f"实际为 {band!r}"
            )
        confirm_s = _require_finite_float(self.step_confirmation_s, "step_confirmation_s")
        if confirm_s <= 0.0:
            raise ValueError(f"字段 step_confirmation_s 必须 > 0，实际为 {confirm_s!r}")
        confirm_samples = _require_int(
            self.step_confirmation_samples, "step_confirmation_samples"
        )
        if confirm_samples < 2:
            raise ValueError(
                f"字段 step_confirmation_samples 必须 ≥ 2，实际为 {confirm_samples!r}"
            )
        time_atol = _require_finite_float(self.time_atol_s, "time_atol_s")
        if time_atol <= 0.0:
            raise ValueError(f"字段 time_atol_s 必须 > 0，实际为 {time_atol!r}")

        # 规范化：即使调用方传入 NumPy 标量，实例内也只保存 Python 原生数值。
        object.__setattr__(self, "sine_discard_cycles", discard)
        object.__setattr__(self, "sine_min_cycles", min_cycles)
        object.__setattr__(self, "sine_min_samples", min_samples)
        object.__setattr__(self, "sine_min_samples_per_cycle", min_spc)
        object.__setattr__(self, "fit_condition_max", cond_max)
        object.__setattr__(self, "fit_residual_rtol", rtol)
        object.__setattr__(self, "signal_atol_rad", atol)
        object.__setattr__(self, "step_settling_band_fraction", band)
        object.__setattr__(self, "step_confirmation_s", confirm_s)
        object.__setattr__(self, "step_confirmation_samples", confirm_samples)
        object.__setattr__(self, "time_atol_s", time_atol)

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> AnalysisConfig:
        """从 YAML 文件加载完整分析配置。

        ``path=None`` 时定位项目内唯一的默认配置文件
        ``configs/joint_tracking_analysis.yaml``；默认文件只在调用本方法时读取，
        导入本模块不会读文件。

        Args:
            path: 显式 YAML 路径；None 表示使用项目默认配置文件。

        Returns:
            校验通过的不可变配置对象。

        Raises:
            FileNotFoundError: 配置文件不存在。
            ValueError: 顶层不是映射、存在未知字段、缺少字段或字段值非法；
                消息包含相关字段名。
        """
        config_path = _DEFAULT_ANALYSIS_CONFIG_PATH if path is None else Path(path)
        raw: object = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not _is_mapping(raw):
            raise ValueError(f"分析配置文件顶层必须是映射（文件: {config_path}）")
        unknown = sorted(map(str, set(raw) - set(_ANALYSIS_CONFIG_FIELDS)))
        if unknown:
            raise ValueError(f"未知分析配置字段 {unknown}（文件: {config_path}）")
        missing = [name for name in _ANALYSIS_CONFIG_FIELDS if name not in raw]
        if missing:
            raise ValueError(f"缺少分析配置字段 {missing}（文件: {config_path}）")
        # 字段级类型/范围校验统一由 __post_init__ 完成；此处只做类型标注转换。
        return cls(
            sine_discard_cycles=cast(float, raw["sine_discard_cycles"]),
            sine_min_cycles=cast(float, raw["sine_min_cycles"]),
            sine_min_samples=cast(int, raw["sine_min_samples"]),
            sine_min_samples_per_cycle=cast(
                float, raw["sine_min_samples_per_cycle"]
            ),
            fit_condition_max=cast(float, raw["fit_condition_max"]),
            fit_residual_rtol=cast(float, raw["fit_residual_rtol"]),
            signal_atol_rad=cast(float, raw["signal_atol_rad"]),
            step_settling_band_fraction=cast(
                float, raw["step_settling_band_fraction"]
            ),
            step_confirmation_s=cast(float, raw["step_confirmation_s"]),
            step_confirmation_samples=cast(int, raw["step_confirmation_samples"]),
            time_atol_s=cast(float, raw["time_atol_s"]),
        )
