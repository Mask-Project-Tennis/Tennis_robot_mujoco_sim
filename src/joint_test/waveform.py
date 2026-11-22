"""5 种波形生成器：sine/triangle/square/chirp/step。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
from scipy.signal import chirp, sawtooth, square

from src.joint_test.parameters import resolve_waveform_config
from src.joint_test.types import WaveformConfig, WaveformType

# base_q 的关节数量（RM-65B 单臂 6 关节）
_BASE_Q_SIZE: int = 6


def _normalize_base_q(base_q: np.ndarray | Sequence[float]) -> np.ndarray:
    """校验并复制 base_q 为形状 (6,) 的有限 float 数组。

    构造期即完成校验，避免非法 base_q 推迟到 :meth:`generate` 才暴露
    （例如二维数组会在广播时报错、含 NaN/Inf 会生成非有限轨迹）。

    Args:
        base_q: 6 关节基础角度，ndarray 或数值序列。

    Returns:
        形状 (6,)、全部有限、与入参解耦的 float 数组副本。

    Raises:
        ValueError: 无法转换为数值、形状不是 (6,) 或含非有限值时抛出，
            消息含实际形状/值。
    """
    try:
        array = np.asarray(base_q, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"base_q 必须是可转换为 float 的数值序列，实际为 {base_q!r}"
        ) from error
    if array.shape != (_BASE_Q_SIZE,):
        raise ValueError(
            f"base_q 形状必须为 ({_BASE_Q_SIZE},)，实际形状为 {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"base_q 必须全部为有限数值，实际为 {array!r}")
    return array.copy()


class WaveformGenerator:
    """生成单个关节的 q_des 轨迹，其他关节保持 base_q。

    所有波形预生成为 (N, 6) 数组，向量化、可缓存。
    构造期会调用 :func:`resolve_waveform_config` 完成默认值补全
    （CHIRP 终频、STEP 目标）与合法性校验，因此非法参数不会推迟到
    :meth:`generate` 才暴露。

    Args:
        config: 波形配置。
        base_q: 6 关节基础角度，形状 (6,)、全部有限；ndarray 或数值序列均可，
            其他关节保持此值。
        dt: 时间步长 (s)，必须有限且 > 0。

    Raises:
        ValueError: 波形配置、dt 或 base_q 非法时抛出
            （消息含字段名/形状与实际值）。
    """

    def __init__(
        self,
        config: WaveformConfig,
        base_q: np.ndarray | Sequence[float],
        dt: float,
    ) -> None:
        """初始化波形生成器：先解析校验配置与 base_q，再预生成时间轴。"""
        resolved = resolve_waveform_config(config, dt)
        self._cfg = resolved
        # 在计算 _n_steps/_t 与轨迹分配之前完成 base_q 校验
        self._base_q = _normalize_base_q(base_q)
        self._dt = float(dt)
        self._n_steps = int(resolved.duration_s / self._dt)
        self._t = np.arange(self._n_steps) * self._dt

    def generate(self) -> np.ndarray:
        """生成 (N, 6) 期望轨迹数组。

        仅在 config.joint_idx 对应的列上叠加波形，
        其他列保持 base_q 不变。

        Returns:
            (N, 6) 关节角度轨迹，单位 rad。
        """
        traj = np.tile(self._base_q, (self._n_steps, 1))  # (N, 6) 初始为常量
        j = self._cfg.joint_idx
        offset = self._cfg.offset_rad
        A = self._cfg.amplitude_rad
        f = self._cfg.frequency_hz
        t = self._t

        if self._cfg.waveform == WaveformType.SINE:
            traj[:, j] = offset + A * np.sin(2 * np.pi * f * t)
        elif self._cfg.waveform == WaveformType.TRIANGLE:
            traj[:, j] = offset + A * sawtooth(2 * np.pi * f * t, width=0.5)
        elif self._cfg.waveform == WaveformType.SQUARE:
            traj[:, j] = offset + A * square(2 * np.pi * f * t)
        elif self._cfg.waveform == WaveformType.CHIRP:
            # resolve 保证 CHIRP 的 end_frequency_hz 非 None
            f1 = cast(float, self._cfg.end_frequency_hz)
            traj[:, j] = offset + A * chirp(
                t, f0=f, f1=f1, t1=t[-1], method="linear"
            )
        elif self._cfg.waveform == WaveformType.STEP:
            # resolve 保证 STEP 的 step_target_rad 非 None
            target = cast(float, self._cfg.step_target_rad)
            # n_steps 较小时确保 hold 阶段至少 1 步（避免空 hold）
            step_k = max(self._n_steps // 10, 1)
            traj[:step_k, j] = offset
            traj[step_k:, j] = target
        else:
            raise ValueError(f"未知波形类型: {self._cfg.waveform}")

        return traj

    @property
    def time_array(self) -> np.ndarray:
        """时间序列 (N,)，单位 s。"""
        return self._t.copy()
