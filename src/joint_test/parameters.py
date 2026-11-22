"""关节测试波形参数解析与扫频计划构建。

本模块把外部输入（命令行 / 实验配置）规范化成 :class:`WaveformConfig`，
并在唯一位置完成默认值补全与合法性校验，避免默认值规则在多处重复实现。
公开函数均为纯函数：不修改入参，非法输入统一抛 :class:`ValueError`。
:func:`normalize_joint_idx` 同时作为单点/扫频/实验编排共享的关节索引规范化入口。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from numbers import Integral, Real

from src.joint_test.types import WaveformConfig, WaveformType

__all__ = ["build_sweep_plan", "normalize_joint_idx", "resolve_waveform_config"]

# 关节索引合法闭区间（RM-65B 单臂 6 关节，0..5）
_JOINT_INDEX_MIN: int = 0
_JOINT_INDEX_MAX: int = 5
# CHIRP 缺省终频相对起始频率的倍数
_DEFAULT_CHIRP_END_RATIO: float = 10.0
# 生成轨迹所需的最少样本数
_MIN_SAMPLES: int = 2


def _require_real(value: object, field_name: str) -> float:
    """把数值字段转换为 float 并校验有限。

    Args:
        value: 待校验的原始字段值。
        field_name: 字段名，用于错误消息定位。

    Returns:
        转换后的有限 float 值。

    Raises:
        ValueError: 字段不是实数或不是有限值时抛出，消息含字段名与实际值。
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(  # noqa: TRY004 - J1 合同：非法输入统一 ValueError
            f"{field_name} 必须是实数，实际为 {value!r}"
        )
    try:
        result = float(value)
    except OverflowError:  # 超大整数值无法转为有限 float
        raise ValueError(
            f"{field_name} 必须是有限实数，实际为 {value!r}"
        ) from None
    if not math.isfinite(result):
        raise ValueError(f"{field_name} 必须是有限实数，实际为 {value!r}")
    return result


def normalize_joint_idx(value: object) -> int:
    """把关节索引规范化为 0..5 的 Python int（单点/扫频共享入口）。

    接受 :class:`numbers.Integral` 的整数类型（含 ``np.int64``/``np.int32``），
    拒绝 bool、浮点、字符串等非整数类型；越界（<0 或 >5）同样拒绝。
    返回 ``int(value)``，保证后续索引用的是 Python int。

    Args:
        value: 待规范化的关节索引（可为 Python int 或 NumPy 整数）。

    Returns:
        规范化后的 Python int 关节索引（0..5）。

    Raises:
        ValueError: 不是整数类型或超出 0..5 范围时抛出，消息含字段名与实际值。
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(  # noqa: TRY004 - J1 合同：非法输入统一 ValueError
            f"joint_idx 必须是整数，实际为 {value!r}"
        )
    joint_idx = int(value)
    if not _JOINT_INDEX_MIN <= joint_idx <= _JOINT_INDEX_MAX:
        raise ValueError(
            f"joint_idx 必须在 {_JOINT_INDEX_MIN}..{_JOINT_INDEX_MAX} 范围内，"
            f"实际为 {joint_idx}"
        )
    return joint_idx


def _require_waveform(value: object) -> WaveformType:
    """校验波形字段必须是 :class:`WaveformType` 枚举成员。

    Args:
        value: 待校验的波形类型。

    Returns:
        规范化后的波形枚举成员。

    Raises:
        ValueError: 不是 :class:`WaveformType` 成员时抛出，消息含字段名与实际值。
    """
    if not isinstance(value, WaveformType):
        raise ValueError(  # noqa: TRY004 - J1 合同：非法输入统一 ValueError
            f"waveform 必须是 WaveformType 枚举成员，实际为 {value!r}"
        )
    return value


def _require_positive(
    value: float, field_name: str, *, allow_zero: bool = False
) -> float:
    """校验实数必须为正（可选允许 0），否则抛 ValueError。

    Args:
        value: 已确认有限的实数值。
        field_name: 字段名，用于错误消息定位。
        allow_zero: 为 True 时允许 0（用于非负约束）。

    Returns:
        原值（便于链式调用）。

    Raises:
        ValueError: 值小于 0（或等于 0 且不允许 0）时抛出。
    """
    if allow_zero:
        if value < 0:
            raise ValueError(f"{field_name} 必须 >= 0，实际为 {value}")
    elif value <= 0:
        raise ValueError(f"{field_name} 必须 > 0，实际为 {value}")
    return value


def resolve_waveform_config(config: WaveformConfig, dt: float) -> WaveformConfig:
    """校验并规范化单个波形配置，返回新的 frozen 配置副本。

    规范化规则（其余字段保持原值）：

    - CHIRP 且 ``end_frequency_hz is None`` → ``10 * frequency_hz``；
    - STEP 且 ``step_target_rad is None`` → ``offset_rad + amplitude_rad``。

    校验规则：

    - ``dt`` 有限且 > 0，样本数 ``int(duration_s / dt)``（int 截断）>= 2；
    - ``joint_idx`` 是 0..5 的整数（排除 bool）；
    - ``waveform`` 是 :class:`WaveformType` 枚举成员；
    - ``amplitude_rad``/``offset_rad``/``duration_s`` 有限，且幅值 >= 0、时长 > 0；
    - SINE/TRIANGLE/SQUARE/CHIRP 的 ``frequency_hz`` 有限且 > 0；
      STEP 的 ``frequency_hz`` 只要求有限（0/负值合法，不参与运动）；
    - 显式 ``end_frequency_hz`` 有限且 > 0，仅 CHIRP 允许填写；
    - 显式 ``step_target_rad`` 有限，仅 STEP 允许填写。

    Args:
        config: 待校验的原始波形配置（不会被修改）。
        dt: 生成轨迹的时间步长，单位 s。

    Returns:
        规范化后的新 :class:`WaveformConfig`；对合法输入满足幂等性：
        ``resolve_waveform_config(resolve_waveform_config(c, dt), dt)``
        与 ``resolve_waveform_config(c, dt)`` 相等。

    Raises:
        ValueError: 任一字段非法时抛出，消息含字段名与实际值。
    """
    if not isinstance(config, WaveformConfig):
        raise ValueError(  # noqa: TRY004 - J1 合同：非法输入统一 ValueError
            f"config 必须是 WaveformConfig，实际为 {type(config).__name__}"
        )

    dt_value = _require_real(dt, "dt")
    _require_positive(dt_value, "dt")

    waveform = _require_waveform(config.waveform)
    joint_idx = normalize_joint_idx(config.joint_idx)
    frequency_hz = _require_real(config.frequency_hz, "frequency_hz")
    amplitude_rad = _require_real(config.amplitude_rad, "amplitude_rad")
    offset_rad = _require_real(config.offset_rad, "offset_rad")
    duration_s = _require_real(config.duration_s, "duration_s")

    _require_positive(amplitude_rad, "amplitude_rad", allow_zero=True)
    _require_positive(duration_s, "duration_s")

    n_steps_ratio = duration_s / dt_value
    n_steps = int(n_steps_ratio) if math.isfinite(n_steps_ratio) else -1
    if n_steps < _MIN_SAMPLES:
        raise ValueError(
            f"样本数必须 >= {_MIN_SAMPLES}（按 int(duration_s/dt) 截断），"
            f"实际为 {n_steps}（duration_s={duration_s}, dt={dt_value}）"
        )

    # 周期波形频率必须为正；STEP 的频率只要求有限（不参与运动）
    if waveform is not WaveformType.STEP:
        _require_positive(frequency_hz, "frequency_hz")

    end_frequency_hz: float | None
    if config.end_frequency_hz is not None:
        end_frequency_hz = _require_real(
            config.end_frequency_hz, "end_frequency_hz"
        )
        if waveform is not WaveformType.CHIRP:
            raise ValueError(
                f"end_frequency_hz 仅对 CHIRP 波形有效，"
                f"当前 waveform={waveform.value}，实际为 {config.end_frequency_hz!r}"
            )
        _require_positive(end_frequency_hz, "end_frequency_hz")
    elif waveform is WaveformType.CHIRP:
        end_frequency_hz = _DEFAULT_CHIRP_END_RATIO * frequency_hz
        if not math.isfinite(end_frequency_hz):
            raise ValueError(
                f"end_frequency_hz 缺省值 {_DEFAULT_CHIRP_END_RATIO} * "
                f"frequency_hz 溢出，实际为 {end_frequency_hz}"
            )
    else:
        end_frequency_hz = None

    step_target_rad: float | None
    if config.step_target_rad is not None:
        step_target_rad = _require_real(
            config.step_target_rad, "step_target_rad"
        )
        if waveform is not WaveformType.STEP:
            raise ValueError(
                f"step_target_rad 仅对 STEP 波形有效，"
                f"当前 waveform={waveform.value}，实际为 {config.step_target_rad!r}"
            )
    elif waveform is WaveformType.STEP:
        step_target_rad = offset_rad + amplitude_rad
        if not math.isfinite(step_target_rad):
            raise ValueError(
                f"step_target_rad 缺省值 offset_rad + amplitude_rad 溢出，"
                f"实际为 {step_target_rad}"
            )
    else:
        step_target_rad = None

    return replace(
        config,
        joint_idx=joint_idx,
        frequency_hz=frequency_hz,
        amplitude_rad=amplitude_rad,
        offset_rad=offset_rad,
        duration_s=duration_s,
        end_frequency_hz=end_frequency_hz,
        step_target_rad=step_target_rad,
    )


def build_sweep_plan(
    *,
    joint_idx: int,
    frequencies_hz: Sequence[float],
    amplitude_rad: float,
    waveform: WaveformType,
    duration_s: float,
    offset_rad: float,
    dt: float,
    end_frequency_hz: float | None = None,
    step_target_rad: float | None = None,
) -> tuple[WaveformConfig, ...]:
    """为扫频逐点构建规范化后的波形配置元组。

    频率顺序与重复项原样保留（不排序、不去重）；每个频点先构造
    :class:`WaveformConfig`，再交给 :func:`resolve_waveform_config`
    做默认值补全与合法性校验。任一频点非法则整个调用失败，不返回部分结果。

    Args:
        joint_idx: 目标关节索引（0..5）。
        frequencies_hz: 频率序列，单位 Hz；顺序与重复项保留。
        amplitude_rad: 幅值，单位 rad。
        waveform: 波形类型。
        duration_s: 单次轨迹时长，单位 s。
        offset_rad: 偏置，单位 rad。
        dt: 生成轨迹的时间步长，单位 s。
        end_frequency_hz: CHIRP 终频，None 表示用 10 * frequency_hz 缺省值。
        step_target_rad: STEP 目标位置，None 表示用 offset_rad + amplitude_rad。

    Returns:
        与 ``frequencies_hz`` 等长的规范化配置 tuple；空序列返回空 tuple。

    Raises:
        ValueError: 任一频点配置非法（含无关可选字段被显式填写）时抛出。
    """
    plan: list[WaveformConfig] = []
    for frequency_hz in frequencies_hz:
        config = WaveformConfig(
            waveform=waveform,
            joint_idx=joint_idx,
            frequency_hz=frequency_hz,
            amplitude_rad=amplitude_rad,
            offset_rad=offset_rad,
            duration_s=duration_s,
            end_frequency_hz=end_frequency_hz,
            step_target_rad=step_target_rad,
        )
        plan.append(resolve_waveform_config(config, dt))
    return tuple(plan)
