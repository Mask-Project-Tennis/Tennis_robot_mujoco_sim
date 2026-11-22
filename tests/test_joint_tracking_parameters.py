"""波形参数解析（parameters.py）与生成器接线的表驱动测试。

覆盖 J1 接口合同 A（resolve_waveform_config）、B（build_sweep_plan）
与 C（WaveformGenerator 复用规范化配置）的参数部分：
默认值补全、一般合法性、可选字段适用性、幂等、纯函数性、
扫频计划保序保重复、生成数值语义与非法输入拒绝。
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.signal import chirp

from src.joint_test.parameters import (
    build_sweep_plan,
    normalize_joint_idx,
    resolve_waveform_config,
)
from src.joint_test.types import WaveformConfig, WaveformType
from src.joint_test.waveform import WaveformGenerator

# 测试默认时间步长（s）
DT = 0.01


def _make_config(**overrides: object) -> WaveformConfig:
    """构造测试用 WaveformConfig（默认是合法 SINE），overrides 覆盖单字段。"""
    params: dict[str, object] = {
        "waveform": WaveformType.SINE,
        "joint_idx": 2,
        "frequency_hz": 1.0,
        "amplitude_rad": 0.1,
        "offset_rad": 0.0,
        "duration_s": 1.0,
        "end_frequency_hz": None,
        "step_target_rad": None,
    }
    params.update(overrides)
    return WaveformConfig(**params)  # type: ignore[arg-type]


class TestResolveDefaults:
    """默认值补全与纯函数/幂等性质。"""

    def test_chirp_none_end_defaults_to_10x_f0(self) -> None:
        """CHIRP 缺省终频补为 10*f0，原对象不被修改。"""
        config = _make_config(waveform=WaveformType.CHIRP, frequency_hz=1.0)
        resolved = resolve_waveform_config(config, DT)

        assert isinstance(resolved, WaveformConfig)
        assert resolved.end_frequency_hz == pytest.approx(10.0)
        assert config.end_frequency_hz is None  # 入参未被修改

    def test_chirp_explicit_end_preserved_allow_downgrade(self) -> None:
        """CHIRP 显式终频（含降频）保持原值。"""
        config = _make_config(
            waveform=WaveformType.CHIRP,
            frequency_hz=5.0,
            end_frequency_hz=2.0,
        )
        resolved = resolve_waveform_config(config, DT)

        assert resolved.end_frequency_hz == pytest.approx(2.0)

    def test_step_none_target_defaults_to_offset_plus_amplitude(self) -> None:
        """STEP 缺省目标补为 offset + amplitude，原对象不被修改。"""
        config = _make_config(
            waveform=WaveformType.STEP,
            frequency_hz=0.0,
            amplitude_rad=0.4,
            offset_rad=0.1,
        )
        resolved = resolve_waveform_config(config, DT)

        assert resolved.step_target_rad == pytest.approx(0.5)
        assert config.step_target_rad is None

    def test_step_explicit_target_preserved(self) -> None:
        """STEP 显式目标（含负目标）保持原值。"""
        config = _make_config(
            waveform=WaveformType.STEP,
            frequency_hz=0.0,
            step_target_rad=-0.2,
        )
        resolved = resolve_waveform_config(config, DT)

        assert resolved.step_target_rad == pytest.approx(-0.2)

    def test_plain_sine_returns_equal_copy(self) -> None:
        """非默认值波形返回与入参等值的新对象（frozen dataclass 副本）。"""
        config = _make_config()
        resolved = resolve_waveform_config(config, DT)

        assert resolved == config
        assert resolved is not config

    def test_input_config_unchanged(self) -> None:
        """resolve 不修改入参对象（对比调用前后快照）。"""
        config = _make_config(waveform=WaveformType.STEP, frequency_hz=0.0)
        snapshot = _make_config(waveform=WaveformType.STEP, frequency_hz=0.0)

        resolve_waveform_config(config, DT)

        assert config == snapshot

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"waveform": WaveformType.SINE}, id="sine"),
            pytest.param({"waveform": WaveformType.TRIANGLE}, id="triangle"),
            pytest.param({"waveform": WaveformType.SQUARE}, id="square"),
            pytest.param({"waveform": WaveformType.CHIRP}, id="chirp-default-end"),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "end_frequency_hz": 3.0},
                id="chirp-explicit-end",
            ),
            pytest.param(
                {"waveform": WaveformType.STEP, "frequency_hz": 0.0},
                id="step-default-target",
            ),
            pytest.param(
                {
                    "waveform": WaveformType.STEP,
                    "frequency_hz": 0.0,
                    "step_target_rad": 0.4,
                },
                id="step-explicit-target",
            ),
        ],
    )
    def test_resolve_is_idempotent(self, overrides: dict[str, object]) -> None:
        """resolve(resolve(c)) 与 resolve(c) 相等。"""
        config = _make_config(**overrides)
        once = resolve_waveform_config(config, DT)
        twice = resolve_waveform_config(once, DT)

        assert twice == once

    def test_step_frequency_zero_and_negative_are_legal(self) -> None:
        """STEP 的 frequency 有限即可（0/负值合法），且原值保留。"""
        for frequency_hz in (0.0, -3.0):
            config = _make_config(
                waveform=WaveformType.STEP,
                frequency_hz=frequency_hz,
            )
            resolved = resolve_waveform_config(config, DT)
            assert resolved.frequency_hz == pytest.approx(frequency_hz)


class TestResolveGeneralValidation:
    """一般合法性：非法输入统一抛 ValueError 且消息含字段名。"""

    @pytest.mark.parametrize(
        ("overrides", "dt", "field"),
        [
            # joint_idx：必须是整数（排除 bool）、0..5
            pytest.param({"joint_idx": -1}, DT, "joint_idx", id="joint_idx-negative"),
            pytest.param({"joint_idx": 6}, DT, "joint_idx", id="joint_idx-too-large"),
            pytest.param({"joint_idx": 1.0}, DT, "joint_idx", id="joint_idx-float"),
            pytest.param({"joint_idx": "1"}, DT, "joint_idx", id="joint_idx-str"),
            pytest.param({"joint_idx": None}, DT, "joint_idx", id="joint_idx-none"),
            pytest.param({"joint_idx": True}, DT, "joint_idx", id="joint_idx-bool"),
            # waveform：必须是现有枚举成员
            pytest.param({"waveform": "sine"}, DT, "waveform", id="waveform-str"),
            pytest.param({"waveform": None}, DT, "waveform", id="waveform-none"),
            pytest.param({"waveform": 1}, DT, "waveform", id="waveform-int"),
            # amplitude_rad：有限且 >= 0
            pytest.param(
                {"amplitude_rad": -0.01}, DT, "amplitude_rad", id="amplitude-negative"
            ),
            pytest.param(
                {"amplitude_rad": float("nan")}, DT, "amplitude_rad", id="amplitude-nan"
            ),
            pytest.param(
                {"amplitude_rad": float("inf")}, DT, "amplitude_rad", id="amplitude-inf"
            ),
            pytest.param(
                {"amplitude_rad": float("-inf")}, DT, "amplitude_rad", id="amplitude-neg-inf"
            ),
            # offset_rad：有限
            pytest.param({"offset_rad": float("nan")}, DT, "offset_rad", id="offset-nan"),
            pytest.param({"offset_rad": float("inf")}, DT, "offset_rad", id="offset-inf"),
            # duration_s：有限且 > 0
            pytest.param({"duration_s": 0.0}, DT, "duration_s", id="duration-zero"),
            pytest.param({"duration_s": -1.0}, DT, "duration_s", id="duration-negative"),
            pytest.param(
                {"duration_s": float("nan")}, DT, "duration_s", id="duration-nan"
            ),
            pytest.param(
                {"duration_s": float("inf")}, DT, "duration_s", id="duration-inf"
            ),
            # 样本数 int(duration/dt) >= 2（int 截断：0.009/0.005 -> 1，round 会得 2）
            pytest.param(
                {"duration_s": 0.009}, 0.005, "duration", id="samples-truncated-to-one"
            ),
            pytest.param(
                {"duration_s": 0.005}, 0.005, "duration", id="samples-exactly-one"
            ),
        ],
    )
    def test_invalid_config_raises_value_error(
        self, overrides: dict[str, object], dt: float, field: str
    ) -> None:
        """非法配置抛 ValueError，消息含字段名。"""
        config = _make_config(**overrides)
        with pytest.raises(ValueError) as exc_info:
            resolve_waveform_config(config, dt)
        assert field in str(exc_info.value)

    @pytest.mark.parametrize(
        ("dt", "field"),
        [
            pytest.param(0.0, "dt", id="dt-zero"),
            pytest.param(-0.005, "dt", id="dt-negative"),
            pytest.param(float("nan"), "dt", id="dt-nan"),
            pytest.param(float("inf"), "dt", id="dt-inf"),
        ],
    )
    def test_invalid_dt_raises_value_error(self, dt: float, field: str) -> None:
        """dt 非有限或非正 → ValueError。"""
        config = _make_config()
        with pytest.raises(ValueError) as exc_info:
            resolve_waveform_config(config, dt)
        assert field in str(exc_info.value)

    def test_two_samples_is_legal_minimum(self) -> None:
        """样本数恰好为 2 属于合法边界。"""
        config = _make_config(duration_s=0.01)
        resolved = resolve_waveform_config(config, dt=0.005)

        assert resolved.duration_s == pytest.approx(0.01)


class TestResolveWaveformSpecificValidation:
    """周期波形频率、显式可选值有限性及可选字段适用性。"""

    @pytest.mark.parametrize(
        ("overrides", "dt", "field"),
        [
            # 周期波形（SINE/TRIANGLE/SQUARE/CHIRP）frequency_hz 必须有限且 > 0
            pytest.param({"frequency_hz": 0.0}, DT, "frequency_hz", id="sine-freq-zero"),
            pytest.param({"frequency_hz": -1.0}, DT, "frequency_hz", id="sine-freq-negative"),
            pytest.param(
                {"frequency_hz": float("nan")}, DT, "frequency_hz", id="sine-freq-nan"
            ),
            pytest.param(
                {"frequency_hz": float("inf")}, DT, "frequency_hz", id="sine-freq-inf"
            ),
            pytest.param(
                {"waveform": WaveformType.TRIANGLE, "frequency_hz": 0.0},
                DT,
                "frequency_hz",
                id="triangle-freq-zero",
            ),
            pytest.param(
                {"waveform": WaveformType.SQUARE, "frequency_hz": -2.0},
                DT,
                "frequency_hz",
                id="square-freq-negative",
            ),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "frequency_hz": 0.0},
                DT,
                "frequency_hz",
                id="chirp-freq-zero",
            ),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "frequency_hz": float("nan")},
                DT,
                "frequency_hz",
                id="chirp-freq-nan",
            ),
            # 显式 end_frequency_hz 必须有限且 > 0（None 才走默认值，0 不能被当作缺省）
            pytest.param(
                {"waveform": WaveformType.CHIRP, "end_frequency_hz": 0.0},
                DT,
                "end_frequency_hz",
                id="chirp-end-zero",
            ),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "end_frequency_hz": -3.0},
                DT,
                "end_frequency_hz",
                id="chirp-end-negative",
            ),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "end_frequency_hz": float("nan")},
                DT,
                "end_frequency_hz",
                id="chirp-end-nan",
            ),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "end_frequency_hz": float("inf")},
                DT,
                "end_frequency_hz",
                id="chirp-end-inf",
            ),
            # 显式 step_target_rad 必须有限
            pytest.param(
                {
                    "waveform": WaveformType.STEP,
                    "frequency_hz": 0.0,
                    "step_target_rad": float("nan"),
                },
                DT,
                "step_target_rad",
                id="step-target-nan",
            ),
            pytest.param(
                {
                    "waveform": WaveformType.STEP,
                    "frequency_hz": 0.0,
                    "step_target_rad": float("inf"),
                },
                DT,
                "step_target_rad",
                id="step-target-inf",
            ),
            # 可选字段仅对对应波形合法，无关波形显式填写必须拒绝
            pytest.param(
                {"end_frequency_hz": 2.0},
                DT,
                "end_frequency_hz",
                id="sine-with-end-freq",
            ),
            pytest.param(
                {"step_target_rad": 0.1}, DT, "step_target_rad", id="sine-with-step-target"
            ),
            pytest.param(
                {"waveform": WaveformType.TRIANGLE, "end_frequency_hz": 2.0},
                DT,
                "end_frequency_hz",
                id="triangle-with-end-freq",
            ),
            pytest.param(
                {"waveform": WaveformType.SQUARE, "step_target_rad": 0.1},
                DT,
                "step_target_rad",
                id="square-with-step-target",
            ),
            pytest.param(
                {"waveform": WaveformType.STEP, "frequency_hz": 0.0, "end_frequency_hz": 2.0},
                DT,
                "end_frequency_hz",
                id="step-with-end-freq",
            ),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "step_target_rad": 0.1},
                DT,
                "step_target_rad",
                id="chirp-with-step-target",
            ),
        ],
    )
    def test_waveform_specific_invalid_raises(
        self, overrides: dict[str, object], dt: float, field: str
    ) -> None:
        """波形相关非法输入抛 ValueError，消息含字段名。"""
        config = _make_config(**overrides)
        with pytest.raises(ValueError) as exc_info:
            resolve_waveform_config(config, dt)
        assert field in str(exc_info.value)


class TestBuildSweepPlan:
    """扫频计划构建：保序、保重复、逐点校验、空列表与关键字调用。"""

    def test_preserves_order_and_duplicates(self) -> None:
        """频率顺序与重复项原样保留，不排序不去重。"""
        plan = build_sweep_plan(
            joint_idx=3,
            frequencies_hz=[2.0, 1.0, 2.0, 0.5],
            amplitude_rad=0.2,
            waveform=WaveformType.SINE,
            duration_s=2.0,
            offset_rad=0.1,
            dt=0.01,
        )

        assert isinstance(plan, tuple)
        assert [cfg.frequency_hz for cfg in plan] == [2.0, 1.0, 2.0, 0.5]
        for cfg in plan:
            assert cfg.joint_idx == 3
            assert cfg.waveform is WaveformType.SINE
            assert cfg.amplitude_rad == pytest.approx(0.2)
            assert cfg.offset_rad == pytest.approx(0.1)
            assert cfg.duration_s == pytest.approx(2.0)

    def test_empty_sequence_returns_empty_tuple(self) -> None:
        """空频率序列返回空 tuple。"""
        plan = build_sweep_plan(
            joint_idx=2,
            frequencies_hz=[],
            amplitude_rad=0.1,
            waveform=WaveformType.SINE,
            duration_s=1.0,
            offset_rad=0.0,
            dt=DT,
        )

        assert plan == ()

    def test_returns_resolved_chirp_configs(self) -> None:
        """CHIRP 每个频点独立补全终频后返回规范化配置。"""
        plan = build_sweep_plan(
            joint_idx=0,
            frequencies_hz=[1.0, 2.0],
            amplitude_rad=0.1,
            waveform=WaveformType.CHIRP,
            duration_s=1.0,
            offset_rad=0.0,
            dt=0.005,
        )

        assert [cfg.end_frequency_hz for cfg in plan] == pytest.approx([10.0, 20.0])

    def test_explicit_end_frequency_passed_through(self) -> None:
        """显式终频传递到每个频点（不再按 10*f0 补全）。"""
        plan = build_sweep_plan(
            joint_idx=0,
            frequencies_hz=[1.0, 2.0],
            amplitude_rad=0.1,
            waveform=WaveformType.CHIRP,
            duration_s=1.0,
            offset_rad=0.0,
            dt=0.005,
            end_frequency_hz=5.0,
        )

        assert [cfg.end_frequency_hz for cfg in plan] == pytest.approx([5.0, 5.0])

    def test_step_plan_target_and_zero_frequency(self) -> None:
        """STEP 扫频允许 0/负频率标签，目标统一补为 offset+amplitude。"""
        plan = build_sweep_plan(
            joint_idx=1,
            frequencies_hz=[0.0, -3.0],
            amplitude_rad=0.2,
            waveform=WaveformType.STEP,
            duration_s=1.0,
            offset_rad=0.1,
            dt=0.005,
        )

        assert [cfg.frequency_hz for cfg in plan] == pytest.approx([0.0, -3.0])
        assert [cfg.step_target_rad for cfg in plan] == pytest.approx([0.3, 0.3])

    def test_invalid_middle_point_raises_whole_call(self) -> None:
        """中间点非法时整个调用抛 ValueError（不返回部分结果）。"""
        with pytest.raises(ValueError) as exc_info:
            build_sweep_plan(
                joint_idx=0,
                frequencies_hz=[1.0, 0.0, 2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=1.0,
                offset_rad=0.0,
                dt=DT,
            )
        assert "frequency_hz" in str(exc_info.value)

    def test_inapplicable_optional_raises_whole_call(self) -> None:
        """无关可选字段显式填写时整组拒绝。"""
        with pytest.raises(ValueError) as exc_info:
            build_sweep_plan(
                joint_idx=0,
                frequencies_hz=[1.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=1.0,
                offset_rad=0.0,
                dt=DT,
                end_frequency_hz=5.0,
            )
        assert "end_frequency_hz" in str(exc_info.value)

    def test_all_parameters_are_keyword_only(self) -> None:
        """build_sweep_plan 全部参数为 keyword-only。"""
        parameters = inspect.signature(build_sweep_plan).parameters
        assert parameters, "build_sweep_plan 不应无参数"
        assert all(
            parameter.kind is inspect.Parameter.KEYWORD_ONLY
            for parameter in parameters.values()
        )

    def test_positional_call_raises_type_error(self) -> None:
        """位置参数调用抛 TypeError。"""
        with pytest.raises(TypeError):
            build_sweep_plan(  # type: ignore[misc]
                0, [1.0], 0.1, WaveformType.SINE, 1.0, 0.0, DT
            )


class TestWaveformGeneratorIntegration:
    """WaveformGenerator 构造期解析、生成数值语义与非法输入拒绝。"""

    def test_generator_chirp_none_matches_explicit_10x(self) -> None:
        """CHIRP 缺省终频生成结果与显式 10*f0 完全一致。"""
        base_q = np.zeros(6)
        cfg_default = _make_config(
            waveform=WaveformType.CHIRP, frequency_hz=1.0, duration_s=1.0
        )
        cfg_explicit = _make_config(
            waveform=WaveformType.CHIRP,
            frequency_hz=1.0,
            duration_s=1.0,
            end_frequency_hz=10.0,
        )
        traj_default = WaveformGenerator(cfg_default, base_q, dt=0.001).generate()
        traj_explicit = WaveformGenerator(cfg_explicit, base_q, dt=0.001).generate()

        np.testing.assert_allclose(traj_default, traj_explicit)

    def test_generator_chirp_uses_resolved_end_frequency(self) -> None:
        """CHIRP 生成值等于解析后 f1=10*f0 的理论 chirp。"""
        cfg = _make_config(
            waveform=WaveformType.CHIRP,
            joint_idx=2,
            frequency_hz=1.0,
            amplitude_rad=0.1,
            offset_rad=0.2,
            duration_s=1.0,
        )
        generator = WaveformGenerator(cfg, np.zeros(6), dt=0.001)
        traj = generator.generate()
        t = generator.time_array
        expected = 0.2 + 0.1 * chirp(t, f0=1.0, f1=10.0, t1=t[-1], method="linear")

        np.testing.assert_allclose(traj[:, 2], expected, atol=1e-12)

    def test_generator_step_none_matches_explicit_offset_plus_amplitude(self) -> None:
        """STEP 缺省目标生成结果与显式 offset+A 一致。"""
        base_q = np.zeros(6)
        cfg_default = _make_config(
            waveform=WaveformType.STEP,
            frequency_hz=0.0,
            amplitude_rad=0.4,
            offset_rad=0.1,
            duration_s=1.0,
        )
        cfg_explicit = _make_config(
            waveform=WaveformType.STEP,
            frequency_hz=0.0,
            amplitude_rad=0.4,
            offset_rad=0.1,
            duration_s=1.0,
            step_target_rad=0.5,
        )
        traj_default = WaveformGenerator(cfg_default, base_q, dt=DT).generate()
        traj_explicit = WaveformGenerator(cfg_explicit, base_q, dt=DT).generate()

        np.testing.assert_allclose(traj_default, traj_explicit)

    def test_generator_step_frequency_zero_outputs_real_step(self) -> None:
        """STEP frequency=0 合法，输出仍体现前 10% hold 与随后阶跃。"""
        cfg = _make_config(
            waveform=WaveformType.STEP,
            joint_idx=0,
            frequency_hz=0.0,
            amplitude_rad=0.5,
            offset_rad=0.0,
            duration_s=1.0,
        )
        traj = WaveformGenerator(cfg, np.zeros(6), dt=DT).generate()

        assert traj.shape == (100, 6)
        np.testing.assert_allclose(traj[:10, 0], 0.0)
        np.testing.assert_allclose(traj[10:, 0], 0.5)

    def test_generator_step_negative_frequency_same_as_zero(self) -> None:
        """STEP 的频率不参与运动，负频率标签输出与 0 相同。"""
        base_q = np.zeros(6)
        cfg_zero = _make_config(
            waveform=WaveformType.STEP, frequency_hz=0.0, duration_s=0.5
        )
        cfg_negative = _make_config(
            waveform=WaveformType.STEP, frequency_hz=-3.0, duration_s=0.5
        )
        traj_zero = WaveformGenerator(cfg_zero, base_q, dt=DT).generate()
        traj_negative = WaveformGenerator(cfg_negative, base_q, dt=DT).generate()

        np.testing.assert_allclose(traj_zero, traj_negative)

    def test_generator_sine_matches_formula(self) -> None:
        """SINE 合法输入生成值与理论公式一致（语义未变）。"""
        cfg = _make_config(
            waveform=WaveformType.SINE,
            joint_idx=4,
            frequency_hz=1.5,
            amplitude_rad=0.3,
            offset_rad=-0.2,
            duration_s=1.0,
        )
        generator = WaveformGenerator(cfg, np.zeros(6), dt=0.002)
        traj = generator.generate()
        t = generator.time_array
        expected = -0.2 + 0.3 * np.sin(2 * np.pi * 1.5 * t)

        np.testing.assert_allclose(traj[:, 4], expected, atol=1e-12)

    def test_generator_only_target_joint_moves(self) -> None:
        """仅目标关节叠加波形，其余关节保持 base_q。"""
        base_q = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        cfg = _make_config(waveform=WaveformType.SQUARE, joint_idx=2, duration_s=0.5)
        generator = WaveformGenerator(cfg, base_q, dt=DT)

        traj = generator.generate()

        for j in (0, 1, 3, 4, 5):
            np.testing.assert_allclose(traj[:, j], base_q[j])

    def test_generator_two_sample_minimum_legal(self) -> None:
        """样本数恰为 2 时生成 (2, 6)。"""
        cfg = _make_config(duration_s=0.01)
        generator = WaveformGenerator(cfg, np.zeros(6), dt=0.005)

        traj = generator.generate()

        assert traj.shape == (2, 6)
        np.testing.assert_allclose(generator.time_array, [0.0, 0.005])

    def test_generator_time_array_property(self) -> None:
        """time_array 返回 k*dt 序列。"""
        cfg = _make_config(duration_s=0.5)
        generator = WaveformGenerator(cfg, np.zeros(6), dt=DT)

        np.testing.assert_allclose(generator.time_array, np.arange(50) * DT)

    @pytest.mark.parametrize(
        ("overrides", "dt"),
        [
            pytest.param({"amplitude_rad": -0.1}, DT, id="negative-amplitude"),
            pytest.param({"duration_s": 0.0}, DT, id="duration-zero"),
            pytest.param({"duration_s": 0.009}, 0.005, id="samples-too-few"),
            pytest.param({"frequency_hz": 0.0}, DT, id="sine-frequency-zero"),
            pytest.param(
                {"waveform": WaveformType.CHIRP, "end_frequency_hz": 0.0},
                DT,
                id="chirp-end-zero",
            ),
            pytest.param(
                {"waveform": WaveformType.STEP, "frequency_hz": 0.0, "end_frequency_hz": 2.0},
                DT,
                id="step-with-end-frequency",
            ),
            pytest.param({"joint_idx": 6}, DT, id="joint-index-out-of-range"),
        ],
    )
    def test_generator_rejects_invalid_config(self, overrides: dict[str, object], dt: float) -> None:
        """生成器构造期对非法配置抛 ValueError（替代旧 assert）。"""
        config = _make_config(**overrides)
        with pytest.raises(ValueError):
            WaveformGenerator(config, np.zeros(6), dt=dt)

    @pytest.mark.parametrize(
        "dt",
        [
            pytest.param(0.0, id="dt-zero"),
            pytest.param(float("nan"), id="dt-nan"),
        ],
    )
    def test_generator_rejects_invalid_dt(self, dt: float) -> None:
        """生成器构造期拒绝非法 dt。"""
        config = _make_config()
        with pytest.raises(ValueError):
            WaveformGenerator(config, np.zeros(6), dt=dt)


class TestNormalizeJointIdx:
    """R1-02：单点/扫频共享的关节索引规范化入口。"""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(0, 0, id="python-int-lower"),
            pytest.param(5, 5, id="python-int-upper"),
            pytest.param(np.int64(0), 0, id="numpy-int64"),
            pytest.param(np.int32(5), 5, id="numpy-int32"),
        ],
    )
    def test_accepts_integral_types(self, value: object, expected: int) -> None:
        """Python int 与 NumPy 整数均规范化为 Python int。"""
        result = normalize_joint_idx(value)

        assert result == expected
        assert isinstance(result, int)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(True, id="bool-true"),
            pytest.param(False, id="bool-false"),
            pytest.param(1.0, id="float"),
            pytest.param(9, id="too-large"),
            pytest.param(-1, id="negative"),
            pytest.param("1", id="str"),
            pytest.param(None, id="none"),
        ],
    )
    def test_rejects_invalid_values(self, value: object) -> None:
        """bool/浮点/越界等非法索引统一 ValueError。"""
        with pytest.raises(ValueError) as exc_info:
            normalize_joint_idx(value)
        assert "joint_idx" in str(exc_info.value)

    def test_resolve_uses_normalized_index_for_numpy_int(self) -> None:
        """resolve 对 np.int64/np.int32 与 Python int 结果一致。"""
        expected = resolve_waveform_config(_make_config(), DT)
        for raw in (np.int64(2), np.int32(2)):
            resolved = resolve_waveform_config(_make_config(joint_idx=raw), DT)

            assert resolved == expected
            assert isinstance(resolved.joint_idx, int)

    def test_build_sweep_plan_normalizes_numpy_int(self) -> None:
        """build_sweep_plan 对 NumPy 整数索引与 Python int 结果一致。"""
        common: dict[str, object] = {
            "frequencies_hz": [1.0, 2.0],
            "amplitude_rad": 0.1,
            "waveform": WaveformType.SINE,
            "duration_s": 1.0,
            "offset_rad": 0.0,
            "dt": DT,
        }
        expected = build_sweep_plan(joint_idx=2, **common)  # type: ignore[arg-type]
        for raw in (np.int64(2), np.int32(2)):
            plan = build_sweep_plan(joint_idx=raw, **common)  # type: ignore[arg-type]

            assert plan == expected
            assert all(isinstance(cfg.joint_idx, int) for cfg in plan)

    def test_generator_uses_normalized_index(self) -> None:
        """WaveformGenerator 接受 NumPy 整数索引并只动该关节列。"""
        config = _make_config(
            joint_idx=np.int64(2), waveform=WaveformType.SINE, duration_s=0.5
        )
        traj = WaveformGenerator(config, np.zeros(6), dt=DT).generate()

        assert np.any(traj[:, 2] != 0.0)
        np.testing.assert_allclose(traj[:, [0, 1, 3, 4, 5]], 0.0)


class TestWaveformGeneratorBaseQValidation:
    """R1-01：WaveformGenerator 构造期校验 base_q 形状与有限性。"""

    @pytest.mark.parametrize(
        "base_q",
        [
            pytest.param(0.0, id="scalar-float"),
            pytest.param(1, id="scalar-int"),
            pytest.param(np.zeros(5), id="too-short"),
            pytest.param(np.zeros(7), id="too-long"),
            pytest.param(np.zeros((2, 6)), id="two-dimensional"),
            pytest.param(
                np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0]), id="nan"
            ),
            pytest.param(
                np.array([0.0, 0.0, np.inf, 0.0, 0.0, 0.0]), id="inf"
            ),
            pytest.param(["a"] * 6, id="non-numeric-list"),
            pytest.param(None, id="none"),
        ],
    )
    def test_invalid_base_q_raises_at_construction(self, base_q: object) -> None:
        """非法 base_q 在构造期即抛 ValueError，消息含 base_q 提示。"""
        config = _make_config()
        with pytest.raises(ValueError) as exc_info:
            WaveformGenerator(config, base_q, dt=DT)  # type: ignore[arg-type]
        assert "base_q" in str(exc_info.value)

    def test_legal_ndarray_and_list_accepted(self) -> None:
        """合法 ndarray 与 Python list 的 base_q 均可构造并生成有限轨迹。"""
        config = _make_config(joint_idx=2, duration_s=0.5)
        values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

        traj_array = WaveformGenerator(config, np.array(values), dt=DT).generate()
        traj_list = WaveformGenerator(config, values, dt=DT).generate()

        assert traj_array.shape == (50, 6)
        assert np.all(np.isfinite(traj_array))
        np.testing.assert_allclose(traj_array, traj_list)

    def test_base_q_is_copied_at_construction(self) -> None:
        """base_q 在构造期复制，外部修改不影响生成结果。"""
        config = _make_config(duration_s=0.5)
        base_q = np.zeros(6)
        generator = WaveformGenerator(config, base_q, dt=DT)
        base_q[0] = 99.0

        traj = generator.generate()

        np.testing.assert_allclose(traj[:, 0], 0.0)
