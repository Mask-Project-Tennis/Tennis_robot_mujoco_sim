"""真机模式软件层安全防护。

与 src/real/safety_monitor.py 的 SafetyMonitor 分工：
  - SafetyMonitor：面向 MPC Pipeline 真机部署，含 TCP 速度检查 + slow_stop 委托
  - JointSafetyGuard：面向单关节跟踪实验，含幅值/频率预检 + 指令裁剪 + NaN/Inf 防护
"""
from __future__ import annotations

import logging
import math

import numpy as np

from src.joint_test.parameters import resolve_waveform_config
from src.joint_test.types import WaveformConfig, WaveformType
from src.robot.constants import DT

logger = logging.getLogger(__name__)

# STEP 等值边界只吸收同源浮点舍入误差（ulp 预算，~1e-16 rad 量级）。
# 这是机器舍入容差，不是用户可调的安全容差：任何真实超限（>=1e-10 rad）
# 仍会被拒绝，一般安全上限不放宽。
_STEP_ROUNDING_TERMS = 4


def _ulp_rounding_budget(*values: float) -> float:
    """计算同源浮点运算的 ulp 舍入预算（仅用于等值边界比较）。

    STEP 的 ``|target - offset|`` 由两个同源浮点值相减得到，非零 offset
    时真实的 0.01 幅值可能算出 0.010000000000000009；本函数按参与运算的
    值各取 4 个 ulp 之和作为预算，只吸收这类机器舍入误差。

    Args:
        *values: 参与同源运算的有限浮点值。

    Returns:
        舍入预算（>= 0）；Math.ulp 对 0.0 返回最小次正规数，不影响比较。
    """
    total = 0.0
    for value in values:
        total += math.ulp(float(value))
    return _STEP_ROUNDING_TERMS * total


def _step_velocity_reason(
    *,
    step_delta: float,
    dt: float,
    approx_qdot: float,
    velocity_budget: float,
    qdot_max: float,
    joint_idx: int,
) -> str | None:
    """判定 STEP 跳变速度预估是否超限，返回中文原因或 None。

    比较前必须先确认 ``approx_qdot`` 与 ``velocity_budget`` 有限：dt 极小时
    除法可能溢出为 inf，而 ``math.ulp(inf)`` 也是 inf，``inf > max + inf``
    为假会假放行。非有限派生量/预算无法证明速度安全，一律拒绝运行。
    有限时保持原语义：叠加 ulp 舍入预算后严格大于才判超限（等值放行）。

    Args:
        step_delta: STEP 真实跳变幅值 [rad]。
        dt: 实际控制步长 [s]。
        approx_qdot: 跳变幅值除以 dt 得到的预估速度 [rad/s]。
        velocity_budget: 传播到速度的 ulp 舍入预算 [rad/s]。
        qdot_max: 该关节速度上限 [rad/s]。
        joint_idx: 关节索引（用于消息）。

    Returns:
        超限或非法时的中文原因；安全时返回 None。
    """
    if not math.isfinite(approx_qdot) or not math.isfinite(velocity_budget):
        return (
            f"STEP 跳变 {step_delta:.3g} rad 在 dt={dt:.4g}s 下的速度预估 "
            f"~{approx_qdot:.3g} rad/s、舍入预算 {velocity_budget:.3g} rad/s "
            f"必须为有限值（非有限派生量无法证明安全），拒绝运行"
        )
    if approx_qdot > qdot_max + velocity_budget:
        return (
            f"STEP 跳变 {step_delta:.3f} rad 在 dt={dt:.4f}s 下产生 "
            f"~{approx_qdot:.1f} rad/s 速度，超关节 {joint_idx} 上限 "
            f"{qdot_max:.1f} rad/s"
        )
    return None


class JointSafetyGuard:
    """真机模式下的指令裁剪与预检。

    仿真模式不使用（传 None 即可）。

    三层职责:
        1. 预检查 (check_preconditions): 运行前返回警告列表
        2. 指令裁剪 (clip_command): 每步裁剪 q_des 到关节限位
        3. 默认参数保守: max_amplitude_rad=0.05, max_frequency_hz=1.0

    Args:
        q_lower: 关节角度下限 (6,) [rad]。
        q_upper: 关节角度上限 (6,) [rad]。
        qdot_max: 关节速度上限 (6,) [rad/s]。
        max_amplitude_rad: 单关节实验幅值硬上限 [rad]，默认 0.05（≈2.86°）。
        max_frequency_hz: 真机模式频率硬上限 [Hz]，默认 1.0。
    """

    def __init__(
        self,
        q_lower: np.ndarray,
        q_upper: np.ndarray,
        qdot_max: np.ndarray,
        max_amplitude_rad: float = 0.05,
        max_frequency_hz: float = 1.0,
    ) -> None:
        """初始化安全防护器（构造期完成全部边界参数校验）。"""
        q_lo = self._as_joint_vector("q_lower", q_lower)
        q_hi = self._as_joint_vector("q_upper", q_upper)
        qdot = self._as_joint_vector("qdot_max", qdot_max)

        if np.any(q_lo > q_hi):
            bad = int(np.where(q_lo > q_hi)[0][0])
            raise ValueError(
                f"q_lower 必须 <= q_upper，关节 {bad}: "
                f"{q_lo[bad]:.6f} > {q_hi[bad]:.6f}"
            )
        if np.any(qdot <= 0.0):
            bad = int(np.where(qdot <= 0.0)[0][0])
            raise ValueError(f"qdot_max 必须 > 0，关节 {bad}: {qdot[bad]:.6f}")

        max_a = self._as_finite_float("max_amplitude_rad", max_amplitude_rad)
        if max_a < 0.0:
            raise ValueError(f"max_amplitude_rad 必须 >= 0，得到 {max_a:.6f}")
        max_f = self._as_finite_float("max_frequency_hz", max_frequency_hz)
        if max_f <= 0.0:
            raise ValueError(f"max_frequency_hz 必须 > 0，得到 {max_f:.6f}")

        self._q_lo = q_lo
        self._q_hi = q_hi
        self._qdot_max = qdot
        self._max_A = max_a
        self._max_f = max_f

    @staticmethod
    def _as_finite_float(name: str, value: float) -> float:
        """把标量转换为有限 float，非法时抛中文 ValueError。"""
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 必须是实数，得到 {value!r}") from exc
        if not np.isfinite(result):
            raise ValueError(f"{name} 必须是有限实数，得到 {result!r}")
        return result

    @staticmethod
    def _as_joint_vector(name: str, value: np.ndarray) -> np.ndarray:
        """把输入转换为形状 (6,) 的有限 float 向量，非法时抛中文 ValueError。"""
        try:
            arr = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 必须是数值数组，得到 {value!r}") from exc
        if arr.shape != (6,):
            raise ValueError(f"{name} 形状必须为 (6,)，得到 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            bad = np.where(~np.isfinite(arr))[0].tolist()
            raise ValueError(f"{name} 含 NaN/Inf，关节 {bad}")
        return arr.astype(float, copy=True)

    def check_preconditions(
        self,
        config: WaveformConfig,
        *,
        dt: float = DT,
    ) -> list[str]:
        """运行前检查，返回原因列表（空列表=通过）。

        流程：先用 resolve_waveform_config 做规范化与合法性校验，
        非法配置直接转为原因列表返回（不抛异常）；随后基于规范化后的
        配置检查幅值、关节范围、频率与 STEP 跳变速度。

        检查项:
            1. 幅值：非 STEP 用 amplitude_rad；STEP 用真实 |target-offset|，
               仅对等值边界吸收同源浮点舍入（ulp 预算；max_A=0 时要求严格 0）
            2. 关节范围：非 STEP 用 offset±amplitude；STEP 用 min/max(offset, target)
            3. 频率：非 STEP 用 frequency_hz（CHIRP 取解析后 f0/f1 最大值）；
               STEP 的 frequency_hz 仅作标签，不做上限检查
            4. 速度：仅 STEP，用 |target-offset|/dt 与 qdot_max 比较；
               舍入预算按 dt 传播并叠加除法 ulp，不放宽真实上限

        Args:
            config: 波形配置（允许未规范化，内部先 resolve）。
            dt: 实验实际控制周期 [s]，默认取全局 DT。

        Returns:
            原因字符串列表，空列表表示全部通过。
        """
        try:
            resolved = resolve_waveform_config(config, dt)
        except (ValueError, TypeError) as exc:
            return [f"波形配置不合法: {exc}"]

        warnings: list[str] = []
        j = resolved.joint_idx
        offset = resolved.offset_rad
        step_target: float | None = None

        # 检查 1: 幅值（STEP 以真实跳变为准，避免 amplitude=0 绕过）
        if resolved.waveform == WaveformType.STEP:
            step_target = float(resolved.step_target_rad)
            amplitude = abs(step_target - offset)
            if self._max_A == 0.0:
                # 零上限不允许任何非零跳变（含机器舍入误差外的微小跳变）
                over_limit = amplitude != 0.0
            else:
                # 只吸收同源减法/比较的 ulp 舍入误差，真实超限仍拒绝
                over_limit = amplitude > self._max_A + _ulp_rounding_budget(
                    offset, step_target, self._max_A
                )
            if over_limit:
                warnings.append(
                    f"STEP 跳变幅值 {amplitude:.3f} rad "
                    f"(offset={offset:.3f}, target={step_target:.3f}) "
                    f"> 真机安全上限 {self._max_A:.3f} rad"
                )
        else:
            amplitude = resolved.amplitude_rad
            if amplitude > self._max_A:
                warnings.append(
                    f"幅值 {amplitude:.3f} rad > 真机安全上限 {self._max_A:.3f} rad"
                )

        # 检查 2: 频率（step 波形只需要标签，跳过频率上限）
        if resolved.waveform != WaveformType.STEP:
            if resolved.waveform == WaveformType.CHIRP:
                # resolve 后 CHIRP 的终频必非 None，取 f0/f1 最大值防绕过
                effective_freq = max(
                    resolved.frequency_hz,
                    resolved.end_frequency_hz or resolved.frequency_hz,
                )
            else:
                effective_freq = resolved.frequency_hz
            if effective_freq > self._max_f:
                warnings.append(
                    f"频率 {effective_freq:.2f} Hz > 真机安全上限 {self._max_f:.2f} Hz"
                )

        # 检查 3: 波形范围是否超关节限位（STEP 用 offset/target 区间）
        if resolved.waveform == WaveformType.STEP and step_target is not None:
            wave_lo = min(offset, step_target)
            wave_hi = max(offset, step_target)
        else:
            wave_lo = offset - resolved.amplitude_rad
            wave_hi = offset + resolved.amplitude_rad
        if wave_lo < self._q_lo[j] or wave_hi > self._q_hi[j]:
            warnings.append(
                f"波形范围 [{wave_lo:.3f}, {wave_hi:.3f}] rad "
                f"超出关节 {j} 限位 "
                f"[{self._q_lo[j]:.3f}, {self._q_hi[j]:.3f}] rad"
            )

        # 检查 4: STEP 跳变速度预估（使用实际 dt，等值允许；非有限量拒绝）
        if resolved.waveform == WaveformType.STEP and step_target is not None:
            step_delta = amplitude
            approx_qdot = step_delta / dt
            # 与幅值同源的机器舍入预算按 dt 传播到速度，再叠加除法结果的
            # 若干 ulp；只吸收机器舍入，不放宽真实速度上限。
            delta_budget = _ulp_rounding_budget(
                offset, step_target, self._max_A
            )
            velocity_budget = (
                delta_budget / dt
                + _STEP_ROUNDING_TERMS * math.ulp(approx_qdot)
            )
            reason = _step_velocity_reason(
                step_delta=step_delta,
                dt=dt,
                approx_qdot=approx_qdot,
                velocity_budget=velocity_budget,
                qdot_max=float(self._qdot_max[j]),
                joint_idx=j,
            )
            if reason is not None:
                warnings.append(reason)

        return warnings

    def check_runtime_state(
        self,
        q_current: np.ndarray,
        qdot_current: np.ndarray,
    ) -> tuple[bool, str]:
        """运行时逐关节状态检查（每步调用）。

        检查实际关节位置是否在 [q_lo, q_hi]、实际速度模是否在 qdot_max 以内。
        任一关节越界即返回 (False, reason)；全部通过返回 (True, "")。

        Args:
            q_current: 实际关节角度 (6,)，弧度。
            qdot_current: 实际关节速度 (6,)，弧度/秒。

        Returns:
            (is_safe, reason)，is_safe=False 时 reason 给出首个违规关节的描述。
        """
        q_current = np.asarray(q_current, dtype=float)
        qdot_current = np.asarray(qdot_current, dtype=float)

        # NaN/Inf 输入直接判违规
        if not np.all(np.isfinite(q_current)):
            bad = np.where(~np.isfinite(q_current))[0]
            return False, f"q_current 含 NaN/Inf，关节 {bad.tolist()}"
        if not np.all(np.isfinite(qdot_current)):
            bad = np.where(~np.isfinite(qdot_current))[0]
            return False, f"qdot_current 含 NaN/Inf，关节 {bad.tolist()}"

        # 关节位置超限检查
        too_high = np.where(q_current > self._q_hi)[0]
        if len(too_high) > 0:
            j = int(too_high[0])
            return False, (
                f"关节 {j} 位置 {q_current[j]:.3f} rad 超上限 "
                f"{self._q_hi[j]:.3f} rad"
            )
        too_low = np.where(q_current < self._q_lo)[0]
        if len(too_low) > 0:
            j = int(too_low[0])
            return False, (
                f"关节 {j} 位置 {q_current[j]:.3f} rad 超下限 "
                f"{self._q_lo[j]:.3f} rad"
            )

        # 关节速度超限检查
        overspeed = np.where(np.abs(qdot_current) > self._qdot_max)[0]
        if len(overspeed) > 0:
            j = int(overspeed[0])
            return False, (
                f"关节 {j} 速度 {abs(qdot_current[j]):.3f} rad/s 超上限 "
                f"{self._qdot_max[j]:.3f} rad/s"
            )

        return True, ""

    def clip_command(self, q_des: np.ndarray, q_current: np.ndarray) -> np.ndarray:
        """裁剪 q_des 到关节限位范围。

        处理 NaN：替换为 q_current 对应值（安全降级）。
        处理 Inf：同上。
        处理 q_current 中的 NaN/Inf：用零值兜底（防止降级时把 NaN 透传给 clip）。

        Args:
            q_des: 期望关节角度 (6,)。
            q_current: 当前关节角度 (6,)，用于 NaN/Inf 降级。

        Returns:
            裁剪后的关节角度 (6,)。
        """
        q_des = np.asarray(q_des, dtype=float).copy()
        q_current = np.asarray(q_current, dtype=float)

        # q_current NaN/Inf 兜底：替换为 0（防止降级时把 NaN 透传）
        if not np.all(np.isfinite(q_current)):
            logger.error(
                "q_current 含 NaN/Inf，已用 0 兜底: indices=%s",
                np.where(~np.isfinite(q_current))[0],
            )
            q_current = np.where(np.isfinite(q_current), q_current, 0.0)

        # NaN/Inf 安全降级：替换为当前值
        invalid_mask = ~np.isfinite(q_des)
        if np.any(invalid_mask):
            logger.warning(
                "q_des 含 NaN/Inf，已降级为 q_current: indices=%s",
                np.where(invalid_mask)[0],
            )
            q_des[invalid_mask] = q_current[invalid_mask]

        return np.clip(q_des, self._q_lo, self._q_hi)
