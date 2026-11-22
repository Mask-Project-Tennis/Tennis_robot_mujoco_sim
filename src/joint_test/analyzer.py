"""跟踪性能指标计算（joint_tracking_v2 分析契约）。

从 :class:`TrackingResult` 计算通用误差与波形专用响应指标：

- 通用误差（所有波形）：RMSE、最大绝对误差、有符号平均误差，均由
  ``q_desired[:, j] - q_actual[:, j]`` 逐样本重新计算，不使用结果对象里
  可能被外部改写的 ``tracking_error`` 缓存。
- SINE：在实际分析窗口上对 ``[1, sin(2πft), cos(2πft)]`` 做带常数项最小二乘
  拟合，得到幅值比与相位滞后；不再取最近的 FFT bin，也不要求整周期。
- STEP：从 ``q_desired`` 本身识别唯一平台到平台的跳变，再计算观察响应指标。
- TRIANGLE/SQUARE/CHIRP：只保留通用误差，频响/阶跃指标显式标记不适用。

六项可选指标（amplitude_ratio/phase_lag_deg/rise_time_s/settling_time_s/
overshoot_pct/steady_state_error_rad）通过 ``metric_status`` 与
``metric_reasons`` 给出显式状态；状态只允许 ``valid``/``unavailable``/
``not_applicable``，非 valid 时数值恒为 None，避免把"不可用"误当成真实 0。

时间语义：SIM/FAKE 使用 ``result.time``（仿真/合成时间轴，``dt`` 只作为输入
元信息与验证项）；REAL 的命令时刻与反馈时刻未经验证同步，因此只返回通用
误差，适用指标显式标记 ``physical_timebase_unverified``，不做物理频率或
带宽推断。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)

# 关节数：q_* 数组第二维固定为 6（与 rm65_model.xml 的 DOF 数一致）。
_JOINT_COUNT = 6

# 分析契约版本：消费者据此区分新分析结果与旧数据（legacy_unspecified）。
_ANALYSIS_VERSION = "joint_tracking_v2"

# 六项可选指标名称（顺序与 Metrics 字段顺序一致）。
_METRIC_NAMES: tuple[str, ...] = (
    "amplitude_ratio",
    "phase_lag_deg",
    "rise_time_s",
    "settling_time_s",
    "overshoot_pct",
    "steady_state_error_rad",
)
# 频响两项 / STEP 响应四项的分组，用于批量填充状态。
_FREQUENCY_METRIC_NAMES: tuple[str, ...] = ("amplitude_ratio", "phase_lag_deg")
_STEP_METRIC_NAMES: tuple[str, ...] = (
    "rise_time_s",
    "settling_time_s",
    "overshoot_pct",
    "steady_state_error_rad",
)

# 状态取值（只允许这三种）。
_STATE_VALID = "valid"
_STATE_UNAVAILABLE = "unavailable"
_STATE_NOT_APPLICABLE = "not_applicable"

# 原因代码集合（由计划冻结，消费者原样展示/写入 CSV，不新增、不改写）。
_REASON_CODES: frozenset[str] = frozenset(
    {
        "waveform_not_supported",
        "chirp_frequency_response_unsupported",
        "physical_timebase_unverified",
        "insufficient_cycles",
        "insufficient_samples",
        "undersampled",
        "degenerate_fit",
        "poor_sine_fit",
        "constant_input",
        "constant_output_phase_undefined",
        "no_step",
        "non_single_step_command",
        "threshold_not_reached",
        "not_settled",
        "insufficient_confirmation",
    }
)

# 波形 → analysis_method；REAL 后端在 analyze() 中统一覆盖为 time_error_only。
_METHOD_BY_WAVEFORM: dict[WaveformType, str] = {
    WaveformType.SINE: "sine_lstsq_offset",
    WaveformType.STEP: "step_observed_response",
    WaveformType.CHIRP: "time_error_only",
    WaveformType.TRIANGLE: "time_error_only",
    WaveformType.SQUARE: "time_error_only",
}

# 后端 → analysis_timebase（时间基准，不代表已同步物理时间）。
_TIMEBASE_BY_BACKEND: dict[BackendType, str] = {
    BackendType.SIM: "simulation_time",
    BackendType.FAKE: "synthetic_time",
    BackendType.REAL: "sample_paired_only",
}

# 不做目标频率频响估计的波形 → not_applicable 原因。
_FREQUENCY_NOT_APPLICABLE_REASON: dict[WaveformType, str] = {
    WaveformType.CHIRP: "chirp_frequency_response_unsupported",
    WaveformType.TRIANGLE: "waveform_not_supported",
    WaveformType.SQUARE: "waveform_not_supported",
}

# 稳态误差取稳定确认通过后末尾该长度（秒，闭区间）的样本均值。
_STEADY_STATE_TAIL_S = 0.2


@dataclass(frozen=True)
class _ValidatedInput:
    """通过共通验证后的分析输入（只读，不复制、不改写原始数组）。

    Attributes:
        config: 原始波形配置（用于频率等元信息）。
        waveform: 波形类型。
        backend: 执行后端。
        joint_idx: 目标关节索引（已校验合法）。
        time: 时间序列 (N,)。
        q_desired: 指令关节角 (N, 6)。
        q_actual: 实际关节角 (N, 6)。
    """

    config: WaveformConfig
    waveform: WaveformType
    backend: BackendType
    joint_idx: int
    time: np.ndarray
    q_desired: np.ndarray
    q_actual: np.ndarray


class _MetricBuilder:
    """汇聚六项可选指标的状态、原因与数值（内部使用）。

    在写入时就校验状态/原因/数值的合法性，保证最终输出满足契约：
    valid 的值必须有限且原因为空串；unavailable/not_applicable 的值必须为 None。
    """

    def __init__(self) -> None:
        """初始化空的指标状态容器。"""
        self.status: dict[str, str] = {}
        self.reasons: dict[str, str] = {}
        self.values: dict[str, float | None] = {}

    def valid(self, name: str, value: float) -> None:
        """记录一项有效指标。

        Args:
            name: 指标名称（必须是六项可选指标之一）。
            value: 有限的指标数值。

        Raises:
            RuntimeError: 名称非法或数值非有限时抛出（内部实现错误）。
        """
        if name not in _METRIC_NAMES:
            raise RuntimeError(f"内部错误：未知指标名 {name!r}")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise RuntimeError(f"内部错误：指标 {name} 的 valid 值必须有限")
        self.status[name] = _STATE_VALID
        self.reasons[name] = ""
        self.values[name] = numeric

    def unavailable(self, name: str, reason: str) -> None:
        """记录一项不可用指标（数值为 None）。

        Args:
            name: 指标名称。
            reason: 不可用原因代码（必须来自冻结的原因集合）。

        Raises:
            RuntimeError: 名称或原因非法时抛出（内部实现错误）。
        """
        if name not in _METRIC_NAMES:
            raise RuntimeError(f"内部错误：未知指标名 {name!r}")
        if reason not in _REASON_CODES:
            raise RuntimeError(f"内部错误：未知不可用原因 {reason!r}")
        self.status[name] = _STATE_UNAVAILABLE
        self.reasons[name] = reason
        self.values[name] = None

    def not_applicable(self, name: str, reason: str = "") -> None:
        """记录一项不适用指标（数值为 None）。

        Args:
            name: 指标名称。
            reason: 可选原因代码；空串表示该波形本来就不适用且无需原因。

        Raises:
            RuntimeError: 名称或原因非法时抛出（内部实现错误）。
        """
        if name not in _METRIC_NAMES:
            raise RuntimeError(f"内部错误：未知指标名 {name!r}")
        if reason != "" and reason not in _REASON_CODES:
            raise RuntimeError(f"内部错误：未知不适用原因 {reason!r}")
        self.status[name] = _STATE_NOT_APPLICABLE
        self.reasons[name] = reason
        self.values[name] = None


def _require_finite_array(value: object, field: str, ndim: int) -> np.ndarray:
    """把输入转换为有限浮点数组并校验维数、非空与有限性。

    Args:
        value: 待校验的原始输入（通常为 NumPy 数组）。
        field: 字段名，用于错误消息定位（如 ``"result.time"``）。
        ndim: 要求的维数。

    Returns:
        转换后的浮点数组（不复制原始数组、不修改其内容）。

    Raises:
        ValueError: 无法转换为数值数组、维数不符、为空或含 NaN/Inf；
            消息包含字段名。
    """
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} 必须可以转换为数值数组") from exc
    if array.ndim != ndim:
        raise ValueError(f"{field} 必须是 {ndim} 维数组，实际为 {array.ndim} 维")
    if array.size == 0:
        raise ValueError(f"{field} 不能为空")
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{field} 必须全部有限（不允许 NaN/Inf）")
    return array


def _require_time(value: object) -> np.ndarray:
    """校验时间序列：一维、非空、有限且严格递增。

    Args:
        value: 待校验的时间序列。

    Returns:
        校验通过的时间序列数组。

    Raises:
        ValueError: 时间序列为空、非一维、含 NaN/Inf 或非严格递增，
            消息包含 ``result.time`` 字段名。
    """
    time = _require_finite_array(value, "result.time", ndim=1)
    if time.size > 1 and not bool(np.all(np.diff(time) > 0.0)):
        raise ValueError("result.time 必须严格递增（不允许重复或倒序时间）")
    return time


def _require_joint_array(value: object, field: str, n_samples: int) -> np.ndarray:
    """校验关节角/速度数组：形状必须为 (N, 6) 且全部有限。

    Args:
        value: 待校验的原始数组。
        field: 字段名，用于错误消息定位。
        n_samples: 与时间序列一致的样本数 N。

    Returns:
        校验通过的 (N, 6) 浮点数组。

    Raises:
        ValueError: 维数、形状或有限性不合法；消息包含字段名。
    """
    array = _require_finite_array(value, field, ndim=2)
    if array.shape != (n_samples, _JOINT_COUNT):
        raise ValueError(
            f"{field} 形状必须为 ({n_samples}, {_JOINT_COUNT})，实际为 {array.shape}"
        )
    return array


def _require_dt(value: object) -> float:
    """校验控制周期 dt：非 bool 实数、有限且大于 0。

    Args:
        value: 待校验的 dt 原始值。

    Returns:
        规范化后的 Python float。

    Raises:
        ValueError: 不是实数、非有限或非正；消息包含 ``result.dt``。
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        # 对外契约要求统一抛 ValueError（类型错误也如此），故不采用 TypeError。
        raise ValueError(f"result.dt 必须是实数，实际为 {value!r}")  # noqa: TRY004
    dt = float(value)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"result.dt 必须是有限正数，实际为 {value!r}")
    return dt


def _require_joint_index(config: WaveformConfig) -> int:
    """校验目标关节索引为 0..5 的整数（拒绝 bool）。

    Args:
        config: 波形配置。

    Returns:
        规范化后的 Python int 关节索引。

    Raises:
        ValueError: 不是整数或越界；消息包含 ``result.config.joint_idx``。
    """
    value = config.joint_idx
    if isinstance(value, bool) or not isinstance(value, Integral):
        # 对外契约要求统一抛 ValueError（类型错误也如此），故不采用 TypeError。
        raise ValueError(  # noqa: TRY004
            f"result.config.joint_idx 必须是整数，实际为 {value!r}"
        )
    joint_idx = int(value)
    if not 0 <= joint_idx < _JOINT_COUNT:
        raise ValueError(
            f"result.config.joint_idx 必须在 0..{_JOINT_COUNT - 1} 内，"
            f"实际为 {joint_idx}"
        )
    return joint_idx


def _require_sine_frequency(config: WaveformConfig) -> float:
    """校验 SINE 分析所需频率为有限正实数。

    Args:
        config: 波形配置。

    Returns:
        规范化后的频率（Hz）。

    Raises:
        ValueError: 不是实数、非有限或非正；消息包含
            ``result.config.frequency_hz``。
    """
    value = config.frequency_hz
    if isinstance(value, bool) or not isinstance(value, Real):
        # 对外契约要求统一抛 ValueError（类型错误也如此），故不采用 TypeError。
        raise ValueError(  # noqa: TRY004
            f"result.config.frequency_hz 必须是实数，实际为 {value!r}"
        )
    frequency = float(value)
    if not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError(
            f"result.config.frequency_hz 必须是有限正数，实际为 {value!r}"
        )
    return frequency


def _fit_residual_rms(
    design: np.ndarray,
    signal: np.ndarray,
    coefficients: np.ndarray,
) -> float:
    """计算拟合残差的均方根（RMS）。

    定义：``rms = sqrt(mean((y - A @ coefficients)²))``。plan 的残差判据为
    ``rms <= fit_residual_rtol * A_fit + signal_atol_rad``，其中 ``A_fit`` 是
    拟合出的目标频率幅值；残差 RMS 与拟合幅值同量纲，因此不再额外做归一化。

    Args:
        design: 设计矩阵 (M, 3)。
        signal: 被拟合信号 (M,)。
        coefficients: 最小二乘系数 (3,)。

    Returns:
        非负的残差 RMS；完全拟合时为 0。
    """
    residual = signal - design @ coefficients
    return float(np.sqrt(np.mean(np.square(residual))))


def _wrap_phase_lag_deg(phase_lag_deg: float) -> float:
    """把相位滞后包裹到 [-180, 180) 区间，180° 规范为 -180°。

    Args:
        phase_lag_deg: 未包裹的相位滞后（度）。

    Returns:
        ``[-180, 180)`` 内的相位滞后（度）。
    """
    wrapped = math.fmod(phase_lag_deg + 180.0, 360.0)
    if wrapped < 0.0:
        wrapped += 360.0
    return wrapped - 180.0


class MetricsAnalyzer:
    """从 TrackingResult 计算跟踪性能指标（joint_tracking_v2 契约）。

    分析策略按波形选择：
        - SINE：实际分析窗口上的带常数项正余弦最小二乘拟合，给出幅值比与
          相位滞后；窗口不足/采样不足/退化/非正弦输入时显式标记不可用。
        - STEP：从指令本身识别唯一平台跳变，给出上升时间、稳定时间、超调与
          稳态误差；仅分析跳变后记录。
        - TRIANGLE/SQUARE/CHIRP：只保留通用误差，频响指标标记不适用。
        - REAL 后端：任何波形都只返回通用误差；适用指标标记
          ``physical_timebase_unverified``。

    分析门限参数来自不可变的 :class:`AnalysisConfig`：无参构造在初始化时读取
    默认 YAML 配置文件，显式注入配置时不读文件（导入模块也不会读文件）。
    """

    def __init__(self, config: AnalysisConfig | None = None) -> None:
        """初始化分析器。

        Args:
            config: 分析配置；None 表示在本次初始化时加载默认 YAML 配置文件，
                显式传入配置对象时直接使用该对象且不读取 YAML。
        """
        self._config: AnalysisConfig = (
            AnalysisConfig.from_yaml() if config is None else config
        )

    @property
    def config(self) -> AnalysisConfig:
        """返回实例实际使用的不可变分析配置（只读属性）。"""
        return self._config

    def analyze(self, result: TrackingResult) -> Metrics:
        """分析跟踪结果，返回带状态/原因元数据的指标。

        Args:
            result: 跟踪实验结果。

        Returns:
            包含通用误差、可选指标取值与分析元数据的 Metrics 对象；六项
            可选指标在 ``metric_status``/``metric_reasons`` 中均有显式状态。

        Raises:
            ValueError: 输入结构、形状、有限性、时间单调性或配置字段非法；
                错误消息包含对应字段名。
        """
        validated = self._validate_result(result)
        error = (
            validated.q_desired[:, validated.joint_idx]
            - validated.q_actual[:, validated.joint_idx]
        )
        # 通用误差：完整记录的逐样本配对误差，不做时间加权、不减小样本。
        rmse = float(np.sqrt(np.mean(np.square(error))))
        max_error = float(np.max(np.abs(error)))
        mean_error = float(np.mean(error))
        if not (
            math.isfinite(rmse)
            and math.isfinite(max_error)
            and math.isfinite(mean_error)
        ):
            raise ValueError(
                "result.q_desired 与 result.q_actual 的逐样本误差计算溢出为非有限值"
            )

        builder = _MetricBuilder()
        window: tuple[float, float] | None
        waveform = validated.waveform
        if validated.backend is BackendType.REAL:
            # REAL 策略优先于波形专用估计：只保留通用误差与显式状态。
            method = "time_error_only"
            self._fill_real_states(builder, waveform)
            window = None
        elif waveform is WaveformType.SINE:
            method = _METHOD_BY_WAVEFORM[WaveformType.SINE]
            window, builder = self._analyze_sine(validated)
        elif waveform is WaveformType.STEP:
            method = _METHOD_BY_WAVEFORM[WaveformType.STEP]
            window, builder = self._analyze_step(validated)
        else:
            # CHIRP/TRIANGLE/SQUARE：不做频响/阶跃估计。
            method = "time_error_only"
            self._fill_frequency_states(builder, waveform)
            window = None

        missing = [name for name in _METRIC_NAMES if name not in builder.status]
        if missing:
            raise RuntimeError(f"内部错误：以下指标缺少状态 {missing}")
        return Metrics(
            waveform=waveform,
            target_joint=validated.joint_idx,
            rmse_rad=rmse,
            max_error_rad=max_error,
            mean_error_rad=mean_error,
            amplitude_ratio=builder.values["amplitude_ratio"],
            phase_lag_deg=builder.values["phase_lag_deg"],
            rise_time_s=builder.values["rise_time_s"],
            settling_time_s=builder.values["settling_time_s"],
            overshoot_pct=builder.values["overshoot_pct"],
            steady_state_error_rad=builder.values["steady_state_error_rad"],
            analysis_version=_ANALYSIS_VERSION,
            analysis_method=method,
            analysis_timebase=_TIMEBASE_BY_BACKEND[validated.backend],
            analysis_window_s=window,
            metric_status=dict(builder.status),
            metric_reasons=dict(builder.reasons),
        )

    def _validate_result(self, result: TrackingResult) -> _ValidatedInput:
        """执行共通验证并提取目标关节序列。

        Args:
            result: 跟踪实验结果。

        Returns:
            通过验证的分析输入。

        Raises:
            ValueError: time/q_desired/q_actual/qdot_actual/dt/joint_idx/
                waveform/backend 任一不合法；消息包含对应字段名。
        """
        config = result.config
        waveform = config.waveform
        if not isinstance(waveform, WaveformType):
            # 对外契约要求统一抛 ValueError（类型错误也如此），故不采用 TypeError。
            raise ValueError(  # noqa: TRY004
                f"result.config.waveform 必须是 WaveformType，实际为 {waveform!r}"
            )
        backend = result.backend
        if not isinstance(backend, BackendType):
            # 对外契约要求统一抛 ValueError（类型错误也如此），故不采用 TypeError。
            raise ValueError(  # noqa: TRY004
                f"result.backend 必须是 BackendType，实际为 {backend!r}"
            )
        joint_idx = _require_joint_index(config)
        time = _require_time(result.time)
        q_desired = _require_joint_array(
            result.q_desired, "result.q_desired", time.size
        )
        q_actual = _require_joint_array(result.q_actual, "result.q_actual", time.size)
        # qdot_actual 不直接参与指标计算，但同属被消费的时序数据，必须合法。
        _require_joint_array(result.qdot_actual, "result.qdot_actual", time.size)
        _require_dt(result.dt)
        return _ValidatedInput(
            config=config,
            waveform=waveform,
            backend=backend,
            joint_idx=joint_idx,
            time=time,
            q_desired=q_desired,
            q_actual=q_actual,
        )

    @staticmethod
    def _fill_real_states(builder: _MetricBuilder, waveform: WaveformType) -> None:
        """填充 REAL 后端的指标状态（只保留通用误差）。

        Args:
            builder: 指标状态容器。
            waveform: 波形类型。
        """
        if waveform is WaveformType.SINE:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "physical_timebase_unverified")
            for name in _STEP_METRIC_NAMES:
                builder.not_applicable(name)
        elif waveform is WaveformType.STEP:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.not_applicable(name)
            for name in _STEP_METRIC_NAMES:
                builder.unavailable(name, "physical_timebase_unverified")
        else:
            # CHIRP/TRIANGLE/SQUARE 本来就不支持频响/阶跃估计，REAL 不改变这一点。
            MetricsAnalyzer._fill_frequency_states(builder, waveform)

    @staticmethod
    def _fill_frequency_states(
        builder: _MetricBuilder, waveform: WaveformType
    ) -> None:
        """填充不支持目标频率频响估计的波形状态（CHIRP/TRIANGLE/SQUARE）。

        Args:
            builder: 指标状态容器。
            waveform: 波形类型（必须是 CHIRP/TRIANGLE/SQUARE 之一）。
        """
        reason = _FREQUENCY_NOT_APPLICABLE_REASON[waveform]
        for name in _FREQUENCY_METRIC_NAMES:
            builder.not_applicable(name, reason)
        for name in _STEP_METRIC_NAMES:
            builder.not_applicable(name)

    def _analyze_sine(
        self, validated: _ValidatedInput
    ) -> tuple[tuple[float, float] | None, _MetricBuilder]:
        """SINE 频响估计：窗口选择、最小二乘拟合与状态判定。

        Args:
            validated: 通过共通验证的分析输入。

        Returns:
            ``(analysis_window_s, builder)``；窗口为相对 ``result.time[0]`` 的
            二元组，窗口不足等前置失败时为 None。

        Raises:
            ValueError: ``result.config.frequency_hz`` 非法时抛出。
        """
        cfg = self._config
        frequency = _require_sine_frequency(validated.config)
        time = validated.time
        builder = _MetricBuilder()
        # SINE 不适用 STEP 的四项响应指标（本来就不适用，无需原因）。
        for name in _STEP_METRIC_NAMES:
            builder.not_applicable(name)

        # 1) 排除起始 discard_cycles 个周期（用现有样本，不补点）。
        time_relative = time - time[0]
        mask = time_relative >= (
            cfg.sine_discard_cycles / frequency - cfg.time_atol_s
        )
        window_time = time[mask]
        if window_time.size < cfg.sine_min_samples:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "insufficient_samples")
            return None, builder

        desired_series = validated.q_desired[:, validated.joint_idx]
        actual_series = validated.q_actual[:, validated.joint_idx]
        window_desired = desired_series[mask]
        window_actual = actual_series[mask]

        # 2) 周期跨度与采样间隔门槛（顺序固定：样本数 → 周期 → 采样）。
        span = float(window_time[-1] - window_time[0])
        # time_atol_s 是秒容限：换算成周期容限为 time_atol_s * frequency，
        # 即要求 span >= (min_cycles - time_atol_s * frequency) / frequency。
        if span * frequency < cfg.sine_min_cycles - cfg.time_atol_s * frequency:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "insufficient_cycles")
            return None, builder
        max_gap = float(np.max(np.diff(window_time)))
        # 采样间隔门槛同样按秒计：允许的最大相邻间隔为
        # 1 / (frequency * sine_min_samples_per_cycle) 秒，再加 time_atol_s 秒
        # 的端点容限（吸收 np.arange 等间隔序列的 1~2 ulp 抖动，例如 0.1 变成
        # 0.10000000000000009），不做无量纲相对化。
        sampling_limit_s = (
            1.0 / (frequency * cfg.sine_min_samples_per_cycle) + cfg.time_atol_s
        )
        if max_gap > sampling_limit_s:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "undersampled")
            return None, builder

        window = (
            float(window_time[0] - time[0]),
            float(window_time[-1] - time[0]),
        )

        # 3) 设计矩阵 [1, sin(2πft), cos(2πft)]，用真实窗口时间（不要求整周期）。
        omega = 2.0 * math.pi * frequency
        design = np.column_stack(
            (
                np.ones(window_time.size),
                np.sin(omega * window_time),
                np.cos(omega * window_time),
            )
        )
        coefficients_desired, _, rank, singular_values = np.linalg.lstsq(
            design, window_desired, rcond=None
        )
        if int(rank) != 3:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "degenerate_fit")
            return window, builder
        sigma = np.asarray(singular_values, dtype=float)
        if sigma.size < 3 or float(sigma[-1]) <= 0.0:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "degenerate_fit")
            return window, builder
        condition = float(sigma[0] / sigma[-1])
        if not math.isfinite(condition) or condition > cfg.fit_condition_max:
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "degenerate_fit")
            return window, builder
        coefficients_actual, _, _, _ = np.linalg.lstsq(
            design, window_actual, rcond=None
        )

        amplitude_desired = float(
            np.hypot(coefficients_desired[1], coefficients_desired[2])
        )
        amplitude_actual = float(
            np.hypot(coefficients_actual[1], coefficients_actual[2])
        )
        phase_desired = float(
            np.arctan2(coefficients_desired[2], coefficients_desired[1])
        )
        phase_actual = float(
            np.arctan2(coefficients_actual[2], coefficients_actual[1])
        )

        # 4) 常量输入与输入残差门槛：判据按 plan 原文，每条信号拟合残差
        # RMS <= rtol * 拟合幅值 + atol；残差 RMS 与拟合幅值同量纲，
        # 故不再做去均值范数归一化。
        desired_peak_to_peak = float(
            np.max(window_desired) - np.min(window_desired)
        )
        if (
            desired_peak_to_peak <= cfg.signal_atol_rad
            or amplitude_desired <= cfg.signal_atol_rad
        ):
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "constant_input")
            return window, builder
        residual_desired = _fit_residual_rms(
            design, window_desired, coefficients_desired
        )
        if (
            residual_desired
            > cfg.fit_residual_rtol * amplitude_desired + cfg.signal_atol_rad
        ):
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "poor_sine_fit")
            return window, builder

        # 5) 常量输出特殊语义：窗口/矩阵/秩/条件数/输入门槛均通过后，先判输出
        # 是否严格常量（ptp <= atol）。是则属于"真实零增益"，不能因输出拟合的
        # 舍入误差被误判 poor_sine_fit；相位无定义。
        actual_peak_to_peak = float(np.max(window_actual) - np.min(window_actual))
        if actual_peak_to_peak <= cfg.signal_atol_rad:
            builder.valid("amplitude_ratio", 0.0)
            builder.unavailable("phase_lag_deg", "constant_output_phase_undefined")
            return window, builder

        # 6) 非恒定输出（ptp > atol）仍须通过输出残差门槛：其他频率/失真信号
        # 不得被当作常量或零增益。
        residual_actual = _fit_residual_rms(
            design, window_actual, coefficients_actual
        )
        if (
            residual_actual
            > cfg.fit_residual_rtol * amplitude_actual + cfg.signal_atol_rad
        ):
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "poor_sine_fit")
            return window, builder

        # 7) 残差通过但拟合幅值不超过绝对容差：按 plan SINE 第 5 条仍视为零输出，
        # 相位无定义。判据必须用 lstsq 拟合幅值 A_actual，而不是 target 频率投影或
        # 单点值；残差失败的分支已在上一步拦截，零输出分支不会吞掉 poor_sine_fit。
        if amplitude_actual <= cfg.signal_atol_rad:
            builder.valid("amplitude_ratio", 0.0)
            builder.unavailable("phase_lag_deg", "constant_output_phase_undefined")
            return window, builder

        # 8) 幅值比与相位滞后；滞后为正，包裹到 [-180, 180)。
        gain = amplitude_actual / amplitude_desired
        phase_lag_deg = _wrap_phase_lag_deg(
            math.degrees(phase_desired - phase_actual)
        )
        if not (math.isfinite(gain) and math.isfinite(phase_lag_deg)):
            for name in _FREQUENCY_METRIC_NAMES:
                builder.unavailable(name, "poor_sine_fit")
            return window, builder
        builder.valid("amplitude_ratio", gain)
        builder.valid("phase_lag_deg", phase_lag_deg)
        return window, builder

    def _analyze_step(
        self, validated: _ValidatedInput
    ) -> tuple[tuple[float, float] | None, _MetricBuilder]:
        """STEP 观察响应：从指令识别唯一跳变并计算响应指标。

        Args:
            validated: 通过共通验证的分析输入。

        Returns:
            ``(analysis_window_s, builder)``；识别到唯一有效跳变时窗口为
            ``(t0 − time[0], time[-1] − time[0])``，否则为 None。
        """
        cfg = self._config
        time = validated.time
        desired = validated.q_desired[:, validated.joint_idx]
        actual = validated.q_actual[:, validated.joint_idx]
        builder = _MetricBuilder()
        # STEP 不适用频响两项指标（本来就不适用，无需原因）。
        for name in _FREQUENCY_METRIC_NAMES:
            builder.not_applicable(name)

        # 1) 从指令本身识别唯一"平台 → 平台"跳变。
        differences = np.diff(desired)
        positions = np.flatnonzero(
            np.abs(differences) > cfg.signal_atol_rad
        )
        if positions.size == 0:
            # 无超容限单步差分：仅当整段相对平台首值都落在容限内才是真正的
            # "无变化"；每步低于容限但累计漂移超限的缓坡必须视为非单阶跃指令。
            total_drift = float(np.max(np.abs(desired - desired[0])))
            reason = (
                "no_step"
                if total_drift <= cfg.signal_atol_rad
                else "non_single_step_command"
            )
            for name in _STEP_METRIC_NAMES:
                builder.unavailable(name, reason)
            return None, builder
        if positions.size > 1:
            for name in _STEP_METRIC_NAMES:
                builder.unavailable(name, "non_single_step_command")
            return None, builder
        transition = int(positions[0])
        initial = float(desired[transition])
        target = float(desired[transition + 1])
        step_size = target - initial
        before_platform_ok = bool(
            np.max(np.abs(desired[: transition + 1] - desired[0]))
            <= cfg.signal_atol_rad
        )
        after_platform_ok = bool(
            np.max(
                np.abs(desired[transition + 1 :] - desired[transition + 1])
            )
            <= cfg.signal_atol_rad
        )
        if not (
            before_platform_ok
            and after_platform_ok
            and abs(step_size) > cfg.signal_atol_rad
        ):
            for name in _STEP_METRIC_NAMES:
                builder.unavailable(name, "non_single_step_command")
            return None, builder

        # 2) 只分析跳变后的第一个指令样本及之后响应（阶跃前预响应不计入）。
        t0 = float(time[transition + 1])
        after_time = time[transition + 1 :]
        after_actual = actual[transition + 1 :]
        window = (
            float(t0 - time[0]),
            float(time[-1] - time[0]),
        )
        # 归一化响应自然支持负阶跃：z = (actual − initial) / (target − initial)。
        normalized = (after_actual - initial) / step_size

        # 3) 上升时间：首次 z≥0.1 与首次 z≥0.9 的采样时刻差，不插值。
        reached_10 = normalized >= 0.1
        reached_90 = normalized >= 0.9
        if bool(np.any(reached_10)) and bool(np.any(reached_90)):
            index_10 = int(np.argmax(reached_10))
            index_90 = int(np.argmax(reached_90))
            builder.valid(
                "rise_time_s", float(after_time[index_90] - after_time[index_10])
            )
        else:
            builder.unavailable("rise_time_s", "threshold_not_reached")

        # 4) 超调：已观察峰值，仅使用阶跃后记录。
        peak = float(np.max(normalized))
        builder.valid("overshoot_pct", max(0.0, peak - 1.0) * 100.0)

        # 5) 稳定时间：末尾连续入带后缀（NumPy 向量化，不逐元素循环）。
        band = cfg.step_settling_band_fraction * abs(step_size)
        in_band = np.abs(after_actual - target) <= band
        if not bool(in_band[-1]):
            builder.unavailable("settling_time_s", "not_settled")
            builder.unavailable("steady_state_error_rad", "not_settled")
            return window, builder
        out_of_band = np.flatnonzero(~in_band)
        suffix_start = int(out_of_band[-1]) + 1 if out_of_band.size else 0
        suffix_span = float(after_time[-1] - after_time[suffix_start])
        suffix_samples = int(after_time.size - suffix_start)
        if (
            suffix_span < cfg.step_confirmation_s - cfg.time_atol_s
            or suffix_samples < cfg.step_confirmation_samples
        ):
            builder.unavailable("settling_time_s", "insufficient_confirmation")
            builder.unavailable("steady_state_error_rad", "insufficient_confirmation")
            return window, builder
        builder.valid(
            "settling_time_s", float(after_time[suffix_start] - t0)
        )

        # 6) 稳态误差：仅稳定确认通过时给出；末尾 0.2s 闭区间，符号为
        #    actual − target（与 mean_error_rad 的 des − act 相反）。
        tail_mask = after_time >= (
            after_time[-1] - _STEADY_STATE_TAIL_S - cfg.time_atol_s
        )
        builder.valid(
            "steady_state_error_rad",
            float(np.mean(after_actual[tail_mask] - target)),
        )
        return window, builder
