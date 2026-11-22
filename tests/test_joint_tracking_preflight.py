"""J1-B1 切片 S2：安全预检与实验编排合同测试。

覆盖：
- JointSafetyGuard 构造器参数校验；
- check_preconditions 对非法配置、STEP 真实跳变/速度、CHIRP 解析终频、
  非 STEP 幅值/范围/频率的判定；
- TrackingExperiment 构造器校验、run_single 的后端一致性与 guard 预检顺序；
- run_sweep 的整组预检、空列表/重复频率/显式参数传递语义。

全部用例只使用 FakeRobot 与轻量 spy adapter，不连接任何真实硬件。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.parameters import resolve_waveform_config
from src.joint_test.plotter import ResultPlotter
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.safety import JointSafetyGuard
from src.joint_test.types import (
    BackendType,
    SweepResult,
    TestConfig,
    WaveformConfig,
    WaveformType,
)
from src.real.fake_robot import FakeRobot
from src.robot.constants import DT, INIT_Q

# 基础关节角与默认安全边界（测试内独立定义，避免依赖 CLI 配置）
BASE_Q = INIT_Q.copy()
JOINT = 2
Q_LOWER = np.full(6, -1.0)
Q_UPPER = np.full(6, 1.0)
QDOT_MAX = np.full(6, 3.0)


def _make_guard(
    *,
    q_lower: np.ndarray | None = None,
    q_upper: np.ndarray | None = None,
    qdot_max: np.ndarray | None = None,
    max_amplitude_rad: float = 0.3,
    max_frequency_hz: float = 2.0,
) -> JointSafetyGuard:
    """构造测试用 JointSafetyGuard（默认边界较宽）。"""
    return JointSafetyGuard(
        q_lower=Q_LOWER.copy() if q_lower is None else q_lower,
        q_upper=Q_UPPER.copy() if q_upper is None else q_upper,
        qdot_max=QDOT_MAX.copy() if qdot_max is None else qdot_max,
        max_amplitude_rad=max_amplitude_rad,
        max_frequency_hz=max_frequency_hz,
    )


def _make_wide_guard(
    *,
    max_amplitude_rad: float = 0.3,
    max_frequency_hz: float = 2.0,
) -> JointSafetyGuard:
    """构造限位覆盖 INIT_Q 的 guard，用于需要真实执行 step 的用例。

    FakeRobot 首步会因初始位置与波形起点不同产生较大一阶差分，
    因此速度上限放宽到 1000 rad/s，避免运行时检查干扰被测预检逻辑。
    """
    return JointSafetyGuard(
        q_lower=np.full(6, -2.5),
        q_upper=np.full(6, 2.5),
        qdot_max=np.full(6, 1000.0),
        max_amplitude_rad=max_amplitude_rad,
        max_frequency_hz=max_frequency_hz,
    )


def _make_wcfg(**overrides: Any) -> WaveformConfig:
    """构造合法基准 WaveformConfig，并按关键字覆盖字段。"""
    params: dict[str, Any] = {
        "waveform": WaveformType.SINE,
        "joint_idx": JOINT,
        "frequency_hz": 1.0,
        "amplitude_rad": 0.1,
        "offset_rad": 0.0,
        "duration_s": 1.0,
    }
    params.update(overrides)
    return WaveformConfig(**params)


def _make_step_cfg(**overrides: Any) -> WaveformConfig:
    """构造 STEP 波形配置（默认零幅值、显式目标）。"""
    params: dict[str, Any] = {
        "waveform": WaveformType.STEP,
        "joint_idx": JOINT,
        "frequency_hz": 1.0,
        "amplitude_rad": 0.0,
        "offset_rad": 0.0,
        "duration_s": 1.0,
        "step_target_rad": 0.1,
    }
    params.update(overrides)
    return WaveformConfig(**params)


class _SpyAdapter(RobotAdapter):
    """记录 reset/step 调用次数的 RobotAdapter 测试替身。"""

    def __init__(
        self,
        robot: FakeRobot,
        backend: BackendType,
        safety_guard: JointSafetyGuard | None = None,
    ) -> None:
        super().__init__(robot, backend, safety_guard=safety_guard)
        self.reset_calls = 0
        self.step_calls = 0

    def reset(self, q0: np.ndarray) -> None:
        """计数后转发父类实现。"""
        self.reset_calls += 1
        super().reset(q0)

    def step(self, q_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """计数后转发父类实现。"""
        self.step_calls += 1
        return super().step(q_des)


def _make_adapter(
    backend: BackendType,
    *,
    guard: JointSafetyGuard | None = None,
    init_q: np.ndarray | None = None,
) -> _SpyAdapter:
    """构造带 FakeRobot 的 spy adapter。"""
    q0 = BASE_Q.copy() if init_q is None else np.asarray(init_q, dtype=float).copy()
    return _SpyAdapter(FakeRobot(q0, dt=DT), backend, safety_guard=guard)


def _make_experiment(
    adapter: _SpyAdapter,
    *,
    backend: BackendType,
    tmp_path: Path,
    dt: float = DT,
    base_q: np.ndarray | None = None,
    speed_ratio: float = 1.0,
) -> TrackingExperiment:
    """构造注入假绘图器的 TrackingExperiment。"""
    plotter = ResultPlotter(tmp_path / "joint_tracking_out", backend="Agg")
    q0 = BASE_Q.copy() if base_q is None else base_q
    return TrackingExperiment(
        adapter,
        MetricsAnalyzer(),
        plotter,
        dt,
        q0,
        speed_ratio=speed_ratio,
        backend=backend,
    )


def _single_config(backend: BackendType, wcfg: WaveformConfig) -> TestConfig:
    """构造不落盘的 TestConfig。"""
    return TestConfig(
        waveform_cfg=wcfg,
        backend=backend,
        realtime_plot=False,
        save_npz=False,
        save_csv=False,
        save_png=False,
        print_metrics=False,
        compare_fake=False,
    )


class _RecordingExperiment(TrackingExperiment):
    """记录每次 run_single 实际收到配置的 TrackingExperiment 子类。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.single_configs: list[WaveformConfig] = []

    def run_single(
        self, config: TestConfig,
    ) -> tuple[Any, Any]:
        """记录配置后执行父类逻辑。"""
        self.single_configs.append(config.waveform_cfg)
        return super().run_single(config)


# ---------------------------------------------------------------------------
# A. JointSafetyGuard 构造器校验
# ---------------------------------------------------------------------------


class TestGuardConstructor:
    """构造器必须拒绝形状/有限性/上下限/上限值非法。"""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"q_lower": np.zeros(5)},
            {"q_upper": np.zeros(5)},
            {"qdot_max": np.zeros(5)},
            {"qdot_max": np.zeros((6, 1))},
            {"q_lower": np.zeros((6, 2))},
        ],
    )
    def test_non_six_shape_raises(self, kwargs: dict[str, Any]) -> None:
        """关节数不是 (6,) 时必须抛 ValueError。"""
        params: dict[str, Any] = {
            "q_lower": Q_LOWER.copy(),
            "q_upper": Q_UPPER.copy(),
            "qdot_max": QDOT_MAX.copy(),
            "max_amplitude_rad": 0.3,
            "max_frequency_hz": 2.0,
        }
        params.update(kwargs)
        with pytest.raises(ValueError):
            JointSafetyGuard(**params)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"q_lower": np.array([0.0, 0.0, np.nan, 0.0, 0.0, 0.0])},
            {"q_upper": np.array([0.0, 0.0, np.inf, 0.0, 0.0, 0.0])},
            {"qdot_max": np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0])},
            {"qdot_max": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])},
            {"q_lower": np.full(6, 0.5), "q_upper": np.full(6, -0.5)},
            {"max_amplitude_rad": -0.1},
            {"max_amplitude_rad": float("nan")},
            {"max_amplitude_rad": float("inf")},
            {"max_frequency_hz": 0.0},
            {"max_frequency_hz": -1.0},
            {"max_frequency_hz": float("nan")},
            {"max_frequency_hz": float("inf")},
            {"max_amplitude_rad": "not-a-number"},
        ],
    )
    def test_invalid_values_raise(self, kwargs: dict[str, Any]) -> None:
        """NaN/Inf/负值/下限大于上限/非数值上限都必须抛 ValueError。"""
        params: dict[str, Any] = {
            "q_lower": Q_LOWER.copy(),
            "q_upper": Q_UPPER.copy(),
            "qdot_max": QDOT_MAX.copy(),
            "max_amplitude_rad": 0.3,
            "max_frequency_hz": 2.0,
        }
        params.update(kwargs)
        with pytest.raises(ValueError):
            JointSafetyGuard(**params)


# ---------------------------------------------------------------------------
# B. check_preconditions：非法配置转原因列表（不得泄漏异常）
# ---------------------------------------------------------------------------


class TestPreconditionsInvalidConfig:
    """非法 WaveformConfig 必须转成非空原因列表而不是抛异常。"""

    @pytest.mark.parametrize(
        ("cfg", "dt"),
        [
            (_make_wcfg(duration_s=0.0), DT),
            (_make_wcfg(duration_s=0.001), DT),
            (_make_wcfg(amplitude_rad=-1.0), DT),
            (_make_wcfg(amplitude_rad=float("nan")), DT),
            (_make_wcfg(waveform=WaveformType.CHIRP, end_frequency_hz=0.0), DT),
            (_make_wcfg(waveform=WaveformType.CHIRP, frequency_hz=0.0), DT),
            (_make_wcfg(waveform=WaveformType.SINE, end_frequency_hz=0.5), DT),
            (_make_wcfg(waveform=WaveformType.SINE, step_target_rad=0.2), DT),
            (_make_wcfg(joint_idx=9), DT),
            (_make_wcfg(waveform="sine"), DT),
            (_make_wcfg(), 0.0),
            (_make_wcfg(), -0.005),
            (_make_wcfg(), float("nan")),
        ],
    )
    def test_invalid_config_returns_non_empty_reasons(
        self, cfg: WaveformConfig, dt: float,
    ) -> None:
        """resolve 失败时必须返回非空 list，且不抛 IndexError/ZeroDivisionError。"""
        reasons = _make_guard().check_preconditions(cfg, dt=dt)
        assert isinstance(reasons, list)
        assert reasons, f"非法配置应返回非空原因列表: {cfg!r}, dt={dt}"

    def test_exception_message_is_included(self) -> None:
        """原因列表应包含 resolve 抛出的原始中文消息。"""
        cfg = _make_wcfg(duration_s=0.0)
        reasons = _make_guard().check_preconditions(cfg, dt=DT)
        assert any("duration" in r for r in reasons), reasons


# ---------------------------------------------------------------------------
# C. check_preconditions：STEP 真实跳变/限位/速度
# ---------------------------------------------------------------------------


class TestPreconditionsStep:
    """STEP 用真实 offset/target 判定幅值、范围与跳变速度。"""

    def test_zero_amplitude_large_jump_rejected(self) -> None:
        """A=0、target=1、offset=0 时真实跳变 1 rad 必须被拒绝。"""
        guard = _make_guard(max_amplitude_rad=0.2, max_frequency_hz=1.0)
        cfg = _make_step_cfg(amplitude_rad=0.0, offset_rad=0.0, step_target_rad=1.0)
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert reasons, "A=0 但真实跳变 1 rad 必须报错"
        assert any("跳变" in r for r in reasons), reasons
        # 真实跳变速度 1/0.005 = 200 rad/s 也必须被识别
        assert any("速度" in r for r in reasons), reasons

    def test_zero_jump_allowed(self) -> None:
        """target==offset（零跳变）且 A=0 时合法。"""
        guard = _make_guard(qdot_max=np.full(6, 100.0))
        cfg = _make_step_cfg(amplitude_rad=0.0, offset_rad=0.5, step_target_rad=0.5)
        assert guard.check_preconditions(cfg, dt=DT) == []

    @pytest.mark.parametrize("target", [0.15, -0.15])
    def test_positive_and_negative_direction_allowed(self, target: float) -> None:
        """正负方向跳变都按绝对值判定，均合法。"""
        guard = _make_guard(qdot_max=np.full(6, 100.0))
        cfg = _make_step_cfg(amplitude_rad=0.0, offset_rad=0.0, step_target_rad=target)
        assert guard.check_preconditions(cfg, dt=DT) == []

    def test_delta_equal_to_max_amplitude_allowed(self) -> None:
        """跳变等于幅值上限（等值）时允许。"""
        guard = _make_guard(max_amplitude_rad=0.2, qdot_max=np.full(6, 100.0))
        cfg = _make_step_cfg(amplitude_rad=0.0, offset_rad=0.0, step_target_rad=0.2)
        assert guard.check_preconditions(cfg, dt=DT) == []

    def test_delta_just_over_max_amplitude_rejected(self) -> None:
        """跳变刚超过幅值上限时拒绝。"""
        guard = _make_guard(max_amplitude_rad=0.2, qdot_max=np.full(6, 100.0))
        cfg = _make_step_cfg(amplitude_rad=0.0, offset_rad=0.0, step_target_rad=0.2001)
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert reasons
        assert any("跳变" in r for r in reasons), reasons

    def test_velocity_uses_passed_dt(self) -> None:
        """速度判定必须使用传入 dt：dt=.01 时 delta/dt 减半。"""
        guard = _make_guard(max_amplitude_rad=0.2, qdot_max=QDOT_MAX.copy())
        cfg = _make_step_cfg(amplitude_rad=0.0, offset_rad=0.0, step_target_rad=0.02)
        # 0.02/0.01 = 2 rad/s <= 3 rad/s
        assert guard.check_preconditions(cfg, dt=0.01) == []
        # 0.02/0.005 = 4 rad/s > 3 rad/s
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert any("速度" in r for r in reasons), reasons

    def test_velocity_equal_to_limit_allowed(self) -> None:
        """跳变速度等于速度上限（等值）时允许。"""
        guard = _make_guard(max_amplitude_rad=0.2, qdot_max=QDOT_MAX.copy())
        cfg = _make_step_cfg(amplitude_rad=0.0, offset_rad=0.0, step_target_rad=0.015)
        assert guard.check_preconditions(cfg, dt=DT) == []

    def test_velocity_just_over_limit_rejected(self) -> None:
        """跳变速度刚超上限时拒绝。"""
        guard = _make_guard(max_amplitude_rad=0.2, qdot_max=QDOT_MAX.copy())
        cfg = _make_step_cfg(
            amplitude_rad=0.0, offset_rad=0.0, step_target_rad=0.01501,
        )
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert any("速度" in r for r in reasons), reasons

    def test_both_boundaries_equal_allowed(self) -> None:
        """起点/终点恰好落在关节限位时允许。"""
        guard = _make_guard(
            q_lower=np.full(6, -0.1),
            q_upper=np.full(6, 0.1),
            max_amplitude_rad=0.2,
            qdot_max=np.full(6, 100.0),
        )
        cfg = _make_step_cfg(
            amplitude_rad=0.0, offset_rad=-0.1, step_target_rad=0.1,
        )
        assert guard.check_preconditions(cfg, dt=DT) == []

    def test_target_beyond_upper_limit_rejected(self) -> None:
        """目标刚超出关节上限时拒绝。"""
        guard = _make_guard(
            q_lower=np.full(6, -0.1),
            q_upper=np.full(6, 0.1),
            max_amplitude_rad=0.2,
            qdot_max=np.full(6, 100.0),
        )
        cfg = _make_step_cfg(
            amplitude_rad=0.0, offset_rad=0.0, step_target_rad=0.1001,
        )
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert any("范围" in r for r in reasons), reasons

    def test_step_frequency_not_capped(self) -> None:
        """STEP 的 frequency 仅为标签，不做频率上限检查。"""
        guard = _make_guard(max_frequency_hz=0.001, qdot_max=np.full(6, 100.0))
        cfg = _make_step_cfg(frequency_hz=999.0)
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert not any("频率" in r for r in reasons), reasons


# ---------------------------------------------------------------------------
# D. check_preconditions：CHIRP / 非 STEP 回归
# ---------------------------------------------------------------------------


class TestPreconditionsChirpAndNonStep:
    """CHIRP 使用解析后的终频；非 STEP 保持幅值/范围/频率语义。"""

    def test_chirp_default_end_is_ten_times_f0(self) -> None:
        """f0=1、end=None 解析为 10，超过 max_f=1 必须拒绝。"""
        guard = _make_guard(max_frequency_hz=1.0)
        cfg = _make_wcfg(waveform=WaveformType.CHIRP, frequency_hz=1.0)
        resolved = resolve_waveform_config(cfg, DT)
        assert resolved.end_frequency_hz == pytest.approx(10.0)
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert any("频率" in r and "10.00" in r for r in reasons), reasons

    def test_chirp_explicit_zero_end_rejected(self) -> None:
        """显式 end_frequency_hz=0 属于非法配置，返回原因而不是异常。"""
        cfg = _make_wcfg(
            waveform=WaveformType.CHIRP, frequency_hz=1.0, end_frequency_hz=0.0,
        )
        reasons = _make_guard().check_preconditions(cfg, dt=DT)
        assert reasons

    def test_chirp_downturn_within_cap_allowed(self) -> None:
        """降频 CHIRP（f0=5 → f1=1）在 max_f=6 下合法。"""
        guard = _make_guard(max_frequency_hz=6.0)
        cfg = _make_wcfg(
            waveform=WaveformType.CHIRP,
            frequency_hz=5.0,
            end_frequency_hz=1.0,
            amplitude_rad=0.1,
        )
        assert guard.check_preconditions(cfg, dt=DT) == []

    def test_chirp_end_cap_exceeded_even_if_f0_low(self) -> None:
        """即使 f0 低，解析后的 end 超上限也要拒绝。"""
        guard = _make_guard(max_frequency_hz=2.0)
        cfg = _make_wcfg(
            waveform=WaveformType.CHIRP,
            frequency_hz=0.5,
            end_frequency_hz=3.0,
        )
        reasons = guard.check_preconditions(cfg, dt=DT)
        assert any("频率" in r for r in reasons), reasons

    def test_sine_amplitude_equal_cap_allowed_and_over_rejected(self) -> None:
        """非 STEP 幅值等于上限允许、刚超限拒绝。"""
        guard = _make_guard(max_amplitude_rad=0.3)
        assert guard.check_preconditions(
            _make_wcfg(amplitude_rad=0.3), dt=DT,
        ) == []
        over = guard.check_preconditions(_make_wcfg(amplitude_rad=0.3001), dt=DT)
        assert any("幅值" in r for r in over), over

    def test_sine_frequency_equal_cap_allowed(self) -> None:
        """非 STEP 频率等于上限允许。"""
        guard = _make_guard(max_frequency_hz=2.0)
        assert guard.check_preconditions(
            _make_wcfg(frequency_hz=2.0, amplitude_rad=0.1), dt=DT,
        ) == []

    def test_sine_position_boundary_equal_allowed(self) -> None:
        """offset±amplitude 恰好等于关节限位时允许。"""
        guard = _make_guard()
        # offset=0.9、A=0.1 → 上限 1.0 等值
        assert guard.check_preconditions(
            _make_wcfg(offset_rad=0.9, amplitude_rad=0.1), dt=DT,
        ) == []

    def test_sine_position_just_outside_rejected(self) -> None:
        """offset±amplitude 刚超出关节限位时拒绝。"""
        guard = _make_guard()
        reasons = guard.check_preconditions(
            _make_wcfg(offset_rad=0.9001, amplitude_rad=0.1), dt=DT,
        )
        assert any("范围" in r for r in reasons), reasons


# ---------------------------------------------------------------------------
# E. TrackingExperiment 构造器校验
# ---------------------------------------------------------------------------


class TestExperimentConstructor:
    """构造器在 AdaptiveTimer 之前完成参数校验。"""

    @pytest.mark.parametrize("dt", [0.0, -0.005, float("nan"), float("inf")])
    def test_invalid_dt_raises_value_error(
        self, dt: float, tmp_path: Path,
    ) -> None:
        """dt 非有限或非正时必须 ValueError，不得 ZeroDivisionError。"""
        adapter = _make_adapter(BackendType.FAKE)
        with pytest.raises(ValueError):
            _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path, dt=dt)

    @pytest.mark.parametrize(
        "base_q",
        [
            np.zeros(5),
            np.zeros(7),
            np.zeros((6, 1)),
            np.array([0.0, 0.0, np.nan, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, np.inf, 0.0, 0.0, 0.0]),
        ],
    )
    def test_invalid_base_q_raises(self, base_q: np.ndarray, tmp_path: Path) -> None:
        """base_q 形状非 (6,) 或含 NaN/Inf 时必须 ValueError。"""
        adapter = _make_adapter(BackendType.FAKE)
        with pytest.raises(ValueError):
            _make_experiment(
                adapter,
                backend=BackendType.FAKE,
                tmp_path=tmp_path,
                base_q=base_q,
            )

    @pytest.mark.parametrize("speed_ratio", [0.0, -0.1, 1.1, float("nan")])
    def test_invalid_speed_ratio_raises(
        self, speed_ratio: float, tmp_path: Path,
    ) -> None:
        """speed_ratio 必须在 (0, 1]。"""
        adapter = _make_adapter(BackendType.FAKE)
        with pytest.raises(ValueError):
            _make_experiment(
                adapter,
                backend=BackendType.FAKE,
                tmp_path=tmp_path,
                speed_ratio=speed_ratio,
            )


# ---------------------------------------------------------------------------
# F. run_single：后端一致性与 guard 预检（A5）
# ---------------------------------------------------------------------------


class TestRunSinglePreflight:
    """run_single 必须在任何生成/step 前完成预检。"""

    def test_real_without_guard_rejected_before_any_step(
        self, tmp_path: Path,
    ) -> None:
        """REAL 后端缺少 guard 时必须拒绝且不 step。"""
        adapter = _make_adapter(BackendType.REAL, guard=None)
        exp = _make_experiment(adapter, backend=BackendType.REAL, tmp_path=tmp_path)
        cfg = _single_config(
            BackendType.REAL,
            _make_wcfg(amplitude_rad=0.05, duration_s=0.1),
        )
        with pytest.raises(ValueError):
            exp.run_single(cfg)
        assert adapter.step_calls == 0

    @pytest.mark.parametrize(
        ("exp_backend", "adapter_backend", "config_backend"),
        [
            (BackendType.SIM, BackendType.SIM, BackendType.FAKE),
            (BackendType.SIM, BackendType.FAKE, BackendType.SIM),
            (BackendType.FAKE, BackendType.FAKE, BackendType.SIM),
            (BackendType.REAL, BackendType.REAL, BackendType.FAKE),
        ],
    )
    def test_backend_mismatch_rejected_before_any_step(
        self,
        exp_backend: BackendType,
        adapter_backend: BackendType,
        config_backend: BackendType,
        tmp_path: Path,
    ) -> None:
        """config/experiment/adapter 后端任一不一致都必须拒绝且不 step。"""
        guard = _make_guard() if exp_backend == BackendType.REAL else None
        adapter = _make_adapter(adapter_backend, guard=guard)
        exp = _make_experiment(adapter, backend=exp_backend, tmp_path=tmp_path)
        cfg = _single_config(
            config_backend,
            _make_wcfg(amplitude_rad=0.05, duration_s=0.1),
        )
        with pytest.raises(ValueError):
            exp.run_single(cfg)
        assert adapter.step_calls == 0

    def test_sim_explicit_guard_rejects_invalid_config_before_step(
        self, tmp_path: Path,
    ) -> None:
        """SIM 显式提供 guard 时，非法幅值也要在 step 前拒绝。"""
        guard = _make_guard(max_amplitude_rad=0.05)
        adapter = _make_adapter(BackendType.SIM, guard=guard)
        exp = _make_experiment(adapter, backend=BackendType.SIM, tmp_path=tmp_path)
        cfg = _single_config(
            BackendType.SIM,
            _make_wcfg(amplitude_rad=0.2, duration_s=0.1),
        )
        with pytest.raises(ValueError):
            exp.run_single(cfg)
        assert adapter.step_calls == 0

    def test_fake_explicit_guard_rejects_invalid_config_before_step(
        self, tmp_path: Path,
    ) -> None:
        """FAKE 显式提供 guard 时，非法频率也要在 step 前拒绝。"""
        guard = _make_guard(max_frequency_hz=2.0)
        adapter = _make_adapter(BackendType.FAKE, guard=guard)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        cfg = _single_config(
            BackendType.FAKE,
            _make_wcfg(frequency_hz=5.0, amplitude_rad=0.05, duration_s=0.1),
        )
        with pytest.raises(ValueError):
            exp.run_single(cfg)
        assert adapter.step_calls == 0

    def test_fake_legal_single_uses_resolved_config(self, tmp_path: Path) -> None:
        """合法 FAKE 单次：结果配置为解析后配置（STEP 缺省 target=offset+A）。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        raw = _make_step_cfg(
            amplitude_rad=0.05, offset_rad=0.1, step_target_rad=None, duration_s=0.1,
        )
        cfg = _single_config(BackendType.FAKE, raw)
        result, metrics = exp.run_single(cfg)
        expected = resolve_waveform_config(raw, DT)
        assert result.config == expected
        assert result.config.step_target_rad == pytest.approx(0.15)
        assert metrics.rmse_rad < 1e-3
        assert adapter.step_calls == 20

    def test_fake_legal_single_passes_with_guard(self, tmp_path: Path) -> None:
        """FAKE 显式 guard 且配置合法时正常执行并逐步做运行时检查。"""
        guard = _make_wide_guard(max_amplitude_rad=0.2)
        adapter = _make_adapter(BackendType.FAKE, guard=guard)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        cfg = _single_config(
            BackendType.FAKE,
            _make_wcfg(amplitude_rad=0.05, offset_rad=0.5, duration_s=0.1),
        )
        result, _ = exp.run_single(cfg)
        assert result.config == resolve_waveform_config(cfg.waveform_cfg, DT)
        assert adapter.step_calls == 20

    @pytest.mark.parametrize("joint_idx", [0, np.int64(0), np.int32(0)])
    def test_numpy_integer_joint_idx_consistent_with_python_int(
        self, joint_idx: Any, tmp_path: Path,
    ) -> None:
        """单次运行接受 NumPy 整数索引，结果与 Python int 版本一致。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        raw = _make_wcfg(
            joint_idx=joint_idx, amplitude_rad=0.05, duration_s=0.1,
        )
        result, _ = exp.run_single(_single_config(BackendType.FAKE, raw))
        expected = resolve_waveform_config(
            _make_wcfg(joint_idx=0, amplitude_rad=0.05, duration_s=0.1), DT,
        )
        assert result.config == expected
        assert isinstance(result.config.joint_idx, int)
        assert adapter.step_calls == 20


# ---------------------------------------------------------------------------
# G. run_sweep：整组预检与显式参数（A5/A6 库层）
# ---------------------------------------------------------------------------


class TestRunSweepPreflight:
    """run_sweep 先整组校验，全部通过后才允许回零与执行。"""

    def test_empty_frequencies_returns_empty_without_side_effects(
        self, tmp_path: Path,
    ) -> None:
        """空频率列表返回空 SweepResult，不回调、不 step。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        home_calls: list[int] = []
        sweep = exp.run_sweep(
            joint_idx=JOINT,
            frequencies_hz=[],
            amplitude_rad=0.05,
            duration_s=0.5,
            pre_sweep_home=lambda: home_calls.append(1),
        )
        assert isinstance(sweep, SweepResult)
        assert len(sweep.frequencies_hz) == 0
        assert len(sweep.individual_metrics) == 0
        assert home_calls == []
        assert adapter.step_calls == 0

    def test_invalid_later_point_aborts_before_any_execution(
        self, tmp_path: Path,
    ) -> None:
        """后项频率非法时整体拒绝，前项也不执行。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        home_calls: list[int] = []

        def _home() -> None:
            home_calls.append(1)

        with pytest.raises(ValueError):
            exp.run_sweep(
                joint_idx=JOINT,
                frequencies_hz=[1.0, -1.0],
                amplitude_rad=0.05,
                duration_s=0.5,
                pre_sweep_home=_home,
            )
        assert home_calls == []
        assert adapter.step_calls == 0

    def test_guard_failure_on_later_point_aborts_before_any_execution(
        self, tmp_path: Path,
    ) -> None:
        """CHIRP 后项解析终频超 guard 上限时，前项也不执行。"""
        guard = _make_guard(max_frequency_hz=2.0)
        adapter = _make_adapter(BackendType.REAL, guard=guard)
        exp = _make_experiment(adapter, backend=BackendType.REAL, tmp_path=tmp_path)
        home_calls: list[int] = []

        def _home() -> None:
            home_calls.append(1)

        with pytest.raises(ValueError):
            exp.run_sweep(
                joint_idx=JOINT,
                frequencies_hz=[0.1, 0.5],
                amplitude_rad=0.05,
                waveform=WaveformType.CHIRP,
                duration_s=0.1,
                pre_sweep_home=_home,
            )
        assert home_calls == []
        assert adapter.step_calls == 0

    def test_real_without_guard_rejected_before_callbacks(
        self, tmp_path: Path,
    ) -> None:
        """REAL 扫频缺少 guard 时拒绝且 0 回调 0 step。"""
        adapter = _make_adapter(BackendType.REAL, guard=None)
        exp = _make_experiment(adapter, backend=BackendType.REAL, tmp_path=tmp_path)
        home_calls: list[int] = []

        def _home() -> None:
            home_calls.append(1)

        with pytest.raises(ValueError):
            exp.run_sweep(
                joint_idx=JOINT,
                frequencies_hz=[1.0],
                amplitude_rad=0.05,
                duration_s=0.1,
                pre_sweep_home=_home,
            )
        assert home_calls == []
        assert adapter.step_calls == 0

    @pytest.mark.parametrize("joint_idx", [9, -1, True, 2.0, np.float64(1.0)])
    def test_invalid_joint_idx_rejected_before_callbacks(
        self, joint_idx: Any, tmp_path: Path,
    ) -> None:
        """非法 joint_idx 必须 ValueError（不得 IndexError/TypeError）。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        home_calls: list[int] = []
        with pytest.raises(ValueError):
            exp.run_sweep(
                joint_idx=joint_idx,
                frequencies_hz=[1.0],
                amplitude_rad=0.05,
                duration_s=0.1,
                pre_sweep_home=lambda: home_calls.append(1),
            )
        assert home_calls == []
        assert adapter.step_calls == 0

    @pytest.mark.parametrize("joint_idx", [0, np.int64(0), np.int32(0)])
    def test_numpy_integer_joint_idx_matches_python_int(
        self, joint_idx: Any, tmp_path: Path,
    ) -> None:
        """扫频接受 NumPy 整数索引，规范化后与 Python int 行为一致。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _RecordingExperiment(
            adapter,
            MetricsAnalyzer(),
            ResultPlotter(tmp_path / "out", backend="Agg"),
            DT,
            BASE_Q.copy(),
            speed_ratio=1.0,
            backend=BackendType.FAKE,
        )
        sweep = exp.run_sweep(
            joint_idx=joint_idx,
            frequencies_hz=[1.0],
            amplitude_rad=0.05,
            duration_s=0.1,
        )
        assert sweep.joint_idx == 0
        assert isinstance(sweep.joint_idx, int)
        assert exp.single_configs[0].joint_idx == 0
        assert exp.single_configs[0].offset_rad == pytest.approx(BASE_Q[0])
        assert adapter.step_calls == 20

    def test_repeated_frequencies_preserved_and_executed_in_order(
        self, tmp_path: Path,
    ) -> None:
        """重复频率保留 2 个点且按输入顺序执行。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _RecordingExperiment(
            adapter,
            MetricsAnalyzer(),
            ResultPlotter(tmp_path / "out", backend="Agg"),
            DT,
            BASE_Q.copy(),
            speed_ratio=1.0,
            backend=BackendType.FAKE,
        )
        frequencies = [2.0, 1.0, 2.0]
        sweep = exp.run_sweep(
            joint_idx=JOINT,
            frequencies_hz=frequencies,
            amplitude_rad=0.05,
            duration_s=0.3,
        )
        assert len(sweep.individual_metrics) == 3
        assert list(sweep.frequencies_hz) == pytest.approx(frequencies)
        assert [c.frequency_hz for c in exp.single_configs] == pytest.approx(
            frequencies,
        )
        assert adapter.step_calls == 180

    def test_default_offset_uses_base_q(self, tmp_path: Path) -> None:
        """未显式传 offset_rad 时使用 base_q[joint_idx]。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _RecordingExperiment(
            adapter,
            MetricsAnalyzer(),
            ResultPlotter(tmp_path / "out", backend="Agg"),
            DT,
            BASE_Q.copy(),
            speed_ratio=1.0,
            backend=BackendType.FAKE,
        )
        exp.run_sweep(
            joint_idx=JOINT,
            frequencies_hz=[1.0],
            amplitude_rad=0.05,
            duration_s=0.1,
        )
        assert exp.single_configs[0].offset_rad == pytest.approx(BASE_Q[JOINT])

    def test_explicit_step_params_passed_to_plan(self, tmp_path: Path) -> None:
        """STEP 扫频的显式 offset/step_target 必须完整传入计划。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _RecordingExperiment(
            adapter,
            MetricsAnalyzer(),
            ResultPlotter(tmp_path / "out", backend="Agg"),
            DT,
            BASE_Q.copy(),
            speed_ratio=1.0,
            backend=BackendType.FAKE,
        )
        exp.run_sweep(
            joint_idx=JOINT,
            frequencies_hz=[1.0],
            amplitude_rad=0.05,
            waveform=WaveformType.STEP,
            duration_s=0.1,
            offset_rad=0.1,
            step_target_rad=0.15,
        )
        planned = exp.single_configs[0]
        assert planned.offset_rad == pytest.approx(0.1)
        assert planned.step_target_rad == pytest.approx(0.15)

    def test_explicit_chirp_end_frequency_passed_to_plan(
        self, tmp_path: Path,
    ) -> None:
        """CHIRP 扫频的显式 end_frequency_hz 必须完整传入计划。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _RecordingExperiment(
            adapter,
            MetricsAnalyzer(),
            ResultPlotter(tmp_path / "out", backend="Agg"),
            DT,
            BASE_Q.copy(),
            speed_ratio=1.0,
            backend=BackendType.FAKE,
        )
        exp.run_sweep(
            joint_idx=JOINT,
            frequencies_hz=[1.0],
            amplitude_rad=0.05,
            waveform=WaveformType.CHIRP,
            duration_s=0.1,
            offset_rad=0.0,
            end_frequency_hz=2.5,
        )
        assert exp.single_configs[0].end_frequency_hz == pytest.approx(2.5)

    def test_irrelevant_optional_field_rejected_before_execution(
        self, tmp_path: Path,
    ) -> None:
        """SINE 扫频显式给 step_target_rad 必须整体拒绝且不执行。"""
        adapter = _make_adapter(BackendType.FAKE)
        exp = _make_experiment(adapter, backend=BackendType.FAKE, tmp_path=tmp_path)
        with pytest.raises(ValueError):
            exp.run_sweep(
                joint_idx=JOINT,
                frequencies_hz=[1.0, 1.5],
                amplitude_rad=0.05,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                step_target_rad=0.1,
            )
        assert adapter.step_calls == 0

    def test_valid_real_sweep_homes_each_point(self, tmp_path: Path) -> None:
        """合法 REAL 扫频：每个频点前回零一次，并按点数执行。"""
        guard = _make_wide_guard()
        adapter = _make_adapter(BackendType.REAL, guard=guard)
        exp = _make_experiment(adapter, backend=BackendType.REAL, tmp_path=tmp_path)
        home_calls: list[int] = []

        def _home() -> None:
            home_calls.append(1)

        sweep = exp.run_sweep(
            joint_idx=JOINT,
            frequencies_hz=[1.0, 1.5],
            amplitude_rad=0.05,
            duration_s=0.1,
            pre_sweep_home=_home,
        )
        assert len(sweep.individual_metrics) == 2
        assert len(home_calls) == 2
        assert adapter.step_calls == 40
