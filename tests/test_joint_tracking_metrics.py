"""J2a 关节跟踪指标 Task1 冻结契约测试（独立测试者编写）。

覆盖 `.workflow/joint-tracking-metrics/plan.md` revision 1 的冻结接口：

1. 旧 ``Metrics`` / ``SweepResult`` / ``TrackingResult`` 构造方式与字段顺序保持兼容；
2. ``AnalysisConfig`` 11 字段默认值、不可变、YAML 默认/自定义路径加载与非法配置拒绝；
3. ``Metrics`` 新增兼容元数据默认值、字典实例隔离、``MetricsAnalyzer`` 无参/显式配置契约。

测试期望全部来自冻结契约文本，不调用生产拟合/波形生成函数计算期望值；
数值 oracle 由后续独立测试任务追加，本文件只锁定接口与校验语义。
"""
from __future__ import annotations

import builtins
import dataclasses
import importlib
import io
import pathlib
import subprocess
import sys
import textwrap
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    SweepResult,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)

# 仓库根目录（tests/ 的上一级）与默认分析配置文件路径（冻结契约）。
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ANALYSIS_CONFIG_PATH = (
    _PROJECT_ROOT / "configs" / "joint_tracking_analysis.yaml"
)

# AnalysisConfig 的 11 个字段与冻结默认值（plan.md 冻结接口表格）。
_ANALYSIS_CONFIG_DEFAULTS: dict[str, float | int] = {
    "sine_discard_cycles": 1.0,
    "sine_min_cycles": 3.0,
    "sine_min_samples": 32,
    "sine_min_samples_per_cycle": 10.0,
    "fit_condition_max": 1e6,
    "fit_residual_rtol": 0.1,
    "signal_atol_rad": 1e-9,
    "step_settling_band_fraction": 0.02,
    "step_confirmation_s": 0.2,
    "step_confirmation_samples": 5,
    "time_atol_s": 1e-9,
}

# 整数字段：不得接受 bool；其余 9 个字段为浮点。
_INT_CONFIG_FIELDS: tuple[str, ...] = (
    "sine_min_samples",
    "step_confirmation_samples",
)
_FLOAT_CONFIG_FIELDS: tuple[str, ...] = (
    "sine_discard_cycles",
    "sine_min_cycles",
    "sine_min_samples_per_cycle",
    "fit_condition_max",
    "fit_residual_rtol",
    "signal_atol_rad",
    "step_settling_band_fraction",
    "step_confirmation_s",
    "time_atol_s",
)

# 一组全部合法的自定义配置值，用于 from_yaml(path) 覆盖与显式构造。
_VALID_CUSTOM_VALUES: dict[str, float | int] = {
    "sine_discard_cycles": 2.5,
    "sine_min_cycles": 4.5,
    "sine_min_samples": 64,
    "sine_min_samples_per_cycle": 20.0,
    "fit_condition_max": 1.0e5,
    "fit_residual_rtol": 0.05,
    "signal_atol_rad": 1.0e-10,
    "step_settling_band_fraction": 0.05,
    "step_confirmation_s": 0.5,
    "step_confirmation_samples": 10,
    "time_atol_s": 1.0e-10,
}

# Metrics 旧字段顺序（冻结：修复正确性不得改变旧字段顺序/默认值）。
_METRICS_LEGACY_FIELD_NAMES: tuple[str, ...] = (
    "waveform",
    "target_joint",
    "rmse_rad",
    "max_error_rad",
    "mean_error_rad",
    "amplitude_ratio",
    "phase_lag_deg",
    "rise_time_s",
    "settling_time_s",
    "overshoot_pct",
    "steady_state_error_rad",
)
_METRICS_NEW_FIELD_NAMES: tuple[str, ...] = (
    "analysis_version",
    "analysis_method",
    "analysis_timebase",
    "analysis_window_s",
    "metric_status",
    "metric_reasons",
)
_METRICS_OPTIONAL_LEGACY_FIELDS: tuple[str, ...] = (
    "amplitude_ratio",
    "phase_lag_deg",
    "rise_time_s",
    "settling_time_s",
    "overshoot_pct",
    "steady_state_error_rad",
)

_SWEEP_FIELD_NAMES: tuple[str, ...] = (
    "joint_idx",
    "waveform",
    "amplitude_rad",
    "frequencies_hz",
    "amplitude_ratios",
    "phase_lags_deg",
    "rmses_rad",
    "individual_metrics",
)
_TRACKING_RESULT_FIELD_NAMES: tuple[str, ...] = (
    "config",
    "backend",
    "dt",
    "time",
    "q_desired",
    "q_actual",
    "qdot_actual",
    "tracking_error",
    "wall_time",
)

# 边界拒绝矩阵：合法但越界的构造值（dataclasses.replace 定制后必须拒绝）。
_BOUNDARY_REJECT_CASES: list[tuple[str, float | int]] = [
    ("sine_min_samples", 2),
    ("sine_min_samples", 0),
    ("sine_min_samples", -1),
    ("step_confirmation_samples", 1),
    ("step_confirmation_samples", 0),
    ("step_confirmation_samples", -1),
    ("sine_discard_cycles", -0.1),
    ("sine_min_cycles", 0.0),
    ("sine_min_cycles", -1.0),
    ("sine_min_samples_per_cycle", 2.0),
    ("sine_min_samples_per_cycle", -1.0),
    ("fit_condition_max", 0.0),
    ("fit_condition_max", 0.5),
    ("fit_condition_max", -1.0),
    ("fit_residual_rtol", 0.0),
    ("fit_residual_rtol", -0.1),
    ("signal_atol_rad", 0.0),
    ("signal_atol_rad", -1.0e-9),
    ("step_settling_band_fraction", 0.0),
    ("step_settling_band_fraction", 1.0),
    ("step_settling_band_fraction", 1.5),
    ("step_settling_band_fraction", -0.1),
    ("step_confirmation_s", 0.0),
    ("step_confirmation_s", -0.1),
    ("time_atol_s", 0.0),
    ("time_atol_s", -1.0e-9),
]
# 非有限值对所有浮点字段一律拒绝（plan.md：非有限值明确拒绝）。
_NON_FINITE_REJECT_CASES: list[tuple[str, float]] = [
    (field_name, bad_value)
    for field_name in _FLOAT_CONFIG_FIELDS
    for bad_value in (float("inf"), float("-inf"), float("nan"))
]

# 边界内可接受值：用于确认校验不是“全部拒绝”。
_BOUNDARY_ACCEPT_CASES: list[tuple[str, float | int]] = [
    ("sine_min_samples", 3),
    ("step_confirmation_samples", 2),
    ("sine_discard_cycles", 0.0),
    ("sine_discard_cycles", 2.5),
    ("sine_min_cycles", 3.0),
    ("sine_min_samples_per_cycle", 2.5),
    ("sine_min_samples_per_cycle", 10.0),
    ("fit_condition_max", 1.0),
    ("fit_residual_rtol", 0.0 + 1.0e-12),
    ("signal_atol_rad", 1.0e-12),
    ("step_settling_band_fraction", 0.99),
    ("step_confirmation_s", 1.0e-3),
    ("time_atol_s", 1.0e-12),
]

# 子进程脚本：把默认 YAML 的读取探针装在导入之前，验证“无 import 期读文件”。
_IMPORT_GUARD_SCRIPT = textwrap.dedent(
    """
    import builtins
    import io
    import pathlib

    target = (pathlib.Path.cwd() / "configs" / "joint_tracking_analysis.yaml")
    target = target.resolve()


    def check(source):
        try:
            candidate = pathlib.Path(source).resolve()
        except (TypeError, ValueError, OSError):
            return
        if candidate == target:
            raise RuntimeError("import 期读取默认分析配置: %s" % candidate)


    real_builtin_open = builtins.open


    def guarded_builtin_open(file, *args, **kwargs):
        check(file)
        return real_builtin_open(file, *args, **kwargs)


    builtins.open = guarded_builtin_open

    real_io_open = io.open


    def guarded_io_open(file, *args, **kwargs):
        check(file)
        return real_io_open(file, *args, **kwargs)


    io.open = guarded_io_open

    real_read_text = pathlib.Path.read_text


    def guarded_read_text(self, *args, **kwargs):
        check(self)
        return real_read_text(self, *args, **kwargs)


    pathlib.Path.read_text = guarded_read_text

    real_read_bytes = pathlib.Path.read_bytes


    def guarded_read_bytes(self, *args, **kwargs):
        check(self)
        return real_read_bytes(self, *args, **kwargs)


    pathlib.Path.read_bytes = guarded_read_bytes

    real_path_open = pathlib.Path.open


    def guarded_path_open(self, *args, **kwargs):
        check(self)
        return real_path_open(self, *args, **kwargs)


    pathlib.Path.open = guarded_path_open

    import src.joint_test.types  # noqa: F401

    print("IMPORT_OK")
    """
)


def _analysis_config_cls() -> type[AnalysisConfig]:
    """返回 ``AnalysisConfig`` 类型，供用例访问类级接口。"""
    return AnalysisConfig


def _default_analysis_config() -> Any:
    """按冻结契约从默认 YAML 读取 ``AnalysisConfig``。"""
    return _analysis_config_cls().from_yaml()


def _write_config_yaml(path: Path, values: dict[str, float | int]) -> Path:
    """把完整 11 键配置写成 YAML 文件（纯测试输入，不经过被测实现）。"""
    dumped = yaml.safe_dump(values, sort_keys=False, allow_unicode=True)
    path.write_text(dumped, encoding="utf-8")
    return path


def _guard_reads_of(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    """安装文件读取探针：一旦读取 target 立即失败（用于验证惰性读取）。"""
    target_resolved = target.resolve()

    def _check(source: object) -> None:
        """检查待读取路径是否为被禁止的默认配置文件。"""
        try:
            candidate = Path(source).resolve()  # type: ignore[arg-type]
        except (TypeError, ValueError, OSError):
            return
        if candidate == target_resolved:
            raise AssertionError(f"不应读取默认分析配置: {candidate}")

    real_builtins_open = builtins.open

    def _guarded_builtins_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        """拦截 builtins.open。"""
        _check(file)
        return real_builtins_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _guarded_builtins_open)

    real_io_open = io.open

    def _guarded_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        """拦截 io.open（pathlib.Path.open 的底层入口）。"""
        _check(file)
        return real_io_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", _guarded_io_open)

    real_read_text = pathlib.Path.read_text

    def _guarded_read_text(
        self: pathlib.Path, *args: Any, **kwargs: Any
    ) -> str:
        """拦截 Path.read_text。"""
        _check(self)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", _guarded_read_text)

    real_read_bytes = pathlib.Path.read_bytes

    def _guarded_read_bytes(
        self: pathlib.Path, *args: Any, **kwargs: Any
    ) -> bytes:
        """拦截 Path.read_bytes。"""
        _check(self)
        return real_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_bytes", _guarded_read_bytes)

    real_path_open = pathlib.Path.open

    def _guarded_path_open(
        self: pathlib.Path, *args: Any, **kwargs: Any
    ) -> Any:
        """拦截 Path.open。"""
        _check(self)
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", _guarded_path_open)


def test_legacy_constructors_remain_valid() -> None:
    """旧 Metrics/SweepResult/TrackingResult 构造签名与字段顺序保持兼容。"""
    # 旧 Metrics：11 个位置参数（含 6 个可选指标）仍可构造且值正确。
    metrics = Metrics(
        WaveformType.STEP,
        3,
        0.01,
        0.02,
        0.005,
        0.9,
        12.5,
        0.3,
        0.8,
        4.2,
        -0.001,
    )
    assert metrics.waveform is WaveformType.STEP
    assert metrics.target_joint == 3
    assert metrics.rmse_rad == 0.01
    assert metrics.max_error_rad == 0.02
    assert metrics.mean_error_rad == 0.005
    assert metrics.amplitude_ratio == 0.9
    assert metrics.phase_lag_deg == 12.5
    assert metrics.rise_time_s == 0.3
    assert metrics.settling_time_s == 0.8
    assert metrics.overshoot_pct == 4.2
    assert metrics.steady_state_error_rad == -0.001

    # 旧 Metrics 字段顺序不变（新增字段只能追加在末尾）。
    metrics_field_names = [item.name for item in dataclasses.fields(Metrics)]
    assert metrics_field_names[:11] == list(_METRICS_LEGACY_FIELD_NAMES)

    # 旧 Metrics 最小构造（仅 5 个必填参数）：6 个可选指标默认 None。
    default_metrics = Metrics(
        waveform=WaveformType.SINE,
        target_joint=0,
        rmse_rad=0.1,
        max_error_rad=0.2,
        mean_error_rad=0.05,
    )
    for field_name in _METRICS_OPTIONAL_LEGACY_FIELDS:
        assert getattr(default_metrics, field_name) is None

    # 旧 SweepResult：8 个位置参数构造签名不变、字段顺序不变。
    individual = [default_metrics]
    sweep = SweepResult(
        2,
        WaveformType.SINE,
        0.1,
        np.array([0.1, 1.0]),
        np.array([1.0, 0.5]),
        np.array([-1.0, -30.0]),
        np.array([0.001, 0.01]),
        individual,
    )
    assert sweep.joint_idx == 2
    assert sweep.waveform is WaveformType.SINE
    assert sweep.amplitude_rad == 0.1
    assert np.array_equal(sweep.frequencies_hz, np.array([0.1, 1.0]))
    assert np.array_equal(sweep.amplitude_ratios, np.array([1.0, 0.5]))
    assert np.array_equal(sweep.phase_lags_deg, np.array([-1.0, -30.0]))
    assert np.array_equal(sweep.rmses_rad, np.array([0.001, 0.01]))
    assert sweep.individual_metrics is individual
    sweep_field_names = [item.name for item in dataclasses.fields(SweepResult)]
    assert sweep_field_names == list(_SWEEP_FIELD_NAMES)

    # 旧 TrackingResult：7 个位置参数构造签名不变、tracking_error 自动计算。
    n = 5
    config = WaveformConfig(
        waveform=WaveformType.SINE,
        joint_idx=2,
        frequency_hz=1.0,
        amplitude_rad=0.1,
        offset_rad=0.0,
        duration_s=n * 0.1,
    )
    result = TrackingResult(
        config,
        BackendType.SIM,
        0.1,
        np.arange(n) * 0.1,
        np.zeros((n, 6)),
        np.full((n, 6), 0.2),
        np.zeros((n, 6)),
    )
    assert result.wall_time is None
    assert np.allclose(result.tracking_error, -0.2)
    result_field_names = [
        item.name for item in dataclasses.fields(TrackingResult)
    ]
    assert result_field_names == list(_TRACKING_RESULT_FIELD_NAMES)


def test_metrics_new_metadata_defaults_after_legacy_fields() -> None:
    """Metrics 新增兼容元数据默认值、追加在旧字段之后、字典实例互不共享。"""
    first = Metrics(
        waveform=WaveformType.SINE,
        target_joint=1,
        rmse_rad=0.01,
        max_error_rad=0.02,
        mean_error_rad=0.001,
    )
    second = Metrics(
        waveform=WaveformType.CHIRP,
        target_joint=2,
        rmse_rad=0.03,
        max_error_rad=0.04,
        mean_error_rad=0.002,
    )

    # 新增字段默认值（旧数据不伪造 v2 验证结果）。
    assert first.analysis_version == "legacy_unspecified"
    assert first.analysis_method == "legacy_unspecified"
    assert first.analysis_timebase == "unspecified"
    assert first.analysis_window_s is None
    assert first.metric_status == {}
    assert first.metric_reasons == {}

    # 可变字典字段必须使用独立实例，不能跨 Metrics 共享。
    assert first.metric_status is not second.metric_status
    assert first.metric_reasons is not second.metric_reasons
    first.metric_status["amplitude_ratio"] = "valid"
    first.metric_reasons["amplitude_ratio"] = ""
    assert second.metric_status == {}
    assert second.metric_reasons == {}

    # 新增字段位于全部旧字段之后，顺序与冻结契约一致。
    metrics_field_names = [item.name for item in dataclasses.fields(Metrics)]
    assert metrics_field_names == (
        list(_METRICS_LEGACY_FIELD_NAMES) + list(_METRICS_NEW_FIELD_NAMES)
    )

    # 新增字段必须有默认值，旧构造方式无需提供。
    field_by_name = {
        item.name: item for item in dataclasses.fields(Metrics)
    }
    for field_name in _METRICS_NEW_FIELD_NAMES:
        item = field_by_name[field_name]
        has_default = (
            item.default is not dataclasses.MISSING
            or item.default_factory is not dataclasses.MISSING
        )
        assert has_default, f"Metrics.{field_name} 必须带默认值"


def test_analysis_config_defaults_and_validation(tmp_path: Path) -> None:
    """AnalysisConfig 默认值精确、字段集合冻结、不可变且要求显式字段。"""
    config_cls = _analysis_config_cls()

    # 默认 YAML 必须存在于冻结路径（项目内单一事实来源）。
    assert _DEFAULT_ANALYSIS_CONFIG_PATH.is_file(), (
        f"缺少默认分析配置: {_DEFAULT_ANALYSIS_CONFIG_PATH}"
    )

    default = config_cls.from_yaml()

    # 字段集合恰为冻结契约的 11 个字段，不多不少。
    actual_field_names = {
        item.name for item in dataclasses.fields(default)
    }
    assert actual_field_names == set(_ANALYSIS_CONFIG_DEFAULTS)
    assert len(dataclasses.fields(default)) == 11

    # 11 个字段默认值精确符合冻结表格，且类型与字段声明一致。
    for field_name, expected in _ANALYSIS_CONFIG_DEFAULTS.items():
        actual = getattr(default, field_name)
        assert actual == expected, (
            f"AnalysisConfig.{field_name} 默认值应为 {expected!r}，"
            f"实际 {actual!r}"
        )
    for field_name in _INT_CONFIG_FIELDS:
        loaded = getattr(default, field_name)
        assert type(loaded) is int, (
            f"AnalysisConfig.{field_name} 必须为 int，实际 {type(loaded)!r}"
        )
    for field_name in _FLOAT_CONFIG_FIELDS:
        loaded = getattr(default, field_name)
        assert isinstance(loaded, float), (
            f"AnalysisConfig.{field_name} 必须为 float，实际 {type(loaded)!r}"
        )

    # 构造函数要求显式字段值：不在 Python 侧复制 YAML 默认数值。
    with pytest.raises(TypeError):
        config_cls()

    # frozen dataclass：赋值抛 FrozenInstanceError。
    with pytest.raises(FrozenInstanceError):
        default.sine_min_samples = 64

    # from_yaml(path) 覆盖：完整 11 键自定义文件被读取，且不依赖默认路径。
    custom_path = _write_config_yaml(
        tmp_path / "joint_tracking_analysis.yaml", _VALID_CUSTOM_VALUES
    )
    custom = config_cls.from_yaml(custom_path)
    assert dataclasses.asdict(custom) == dict(_VALID_CUSTOM_VALUES)

    # 显式构造与 from_yaml 结果一致，且校验覆盖显式构造路径。
    explicit = config_cls(**dict(_VALID_CUSTOM_VALUES))
    assert explicit == custom
    assert explicit is not custom
    with pytest.raises(ValueError):
        config_cls(**{**_VALID_CUSTOM_VALUES, "sine_min_samples": 2})


def test_from_yaml_default_path_equals_frozen_defaults() -> None:
    """from_yaml() 与 from_yaml(None) 从默认路径读到同一冻结默认配置。"""
    config_cls = _analysis_config_cls()
    assert config_cls.from_yaml() == config_cls.from_yaml(None)
    assert (
        dataclasses.asdict(_default_analysis_config())
        == _ANALYSIS_CONFIG_DEFAULTS
    )


def test_from_yaml_reads_file_at_call_time(tmp_path: Path) -> None:
    """每次 from_yaml(path) 调用都重新读文件，不回退到 import 期缓存。"""
    config_cls = _analysis_config_cls()
    config_path = _write_config_yaml(
        tmp_path / "custom_analysis.yaml", _VALID_CUSTOM_VALUES
    )

    first = config_cls.from_yaml(config_path)
    assert first.sine_min_samples == 64

    updated = dict(_VALID_CUSTOM_VALUES)
    updated["sine_min_samples"] = 48
    _write_config_yaml(config_path, updated)

    second = config_cls.from_yaml(config_path)
    assert second.sine_min_samples == 48
    # 先前返回的配置是不可变快照，不受文件改写影响。
    assert first.sine_min_samples == 64


def test_default_yaml_is_not_read_at_import_time() -> None:
    """导入 src.joint_test 不得读取默认 YAML；读取只发生在 from_yaml 调用时。"""
    completed = subprocess.run(
        [sys.executable, "-c", _IMPORT_GUARD_SCRIPT],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, (
        "导入期读取默认配置或导入失败：\n"
        f"stdout={completed.stdout}\nstderr={completed.stderr}"
    )
    assert "IMPORT_OK" in completed.stdout


@pytest.mark.parametrize(
    ("field_name", "accepted_value"), _BOUNDARY_ACCEPT_CASES
)
def test_analysis_config_boundary_accepts(
    field_name: str, accepted_value: float
) -> None:
    """边界内取值经 dataclasses.replace 构造成功且被保留。"""
    base = _default_analysis_config()
    customized = dataclasses.replace(base, **{field_name: accepted_value})
    assert getattr(customized, field_name) == accepted_value


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    _BOUNDARY_REJECT_CASES + _NON_FINITE_REJECT_CASES,
)
def test_analysis_config_boundary_rejects(
    field_name: str, bad_value: float
) -> None:
    """越界/非有限取值抛 ValueError，且错误信息指出字段名。"""
    base = _default_analysis_config()
    with pytest.raises(ValueError) as excinfo:
        dataclasses.replace(base, **{field_name: bad_value})
    assert field_name in str(excinfo.value)


@pytest.mark.parametrize("field_name", _INT_CONFIG_FIELDS)
@pytest.mark.parametrize("bad_value", [True, False])
def test_analysis_config_rejects_bool_for_int_fields(
    field_name: str, bad_value: bool
) -> None:
    """整数配置不得接受 bool（True/False 不是合法 int）。"""
    base = _default_analysis_config()
    with pytest.raises(ValueError) as excinfo:
        dataclasses.replace(base, **{field_name: bad_value})
    assert field_name in str(excinfo.value)


@pytest.mark.parametrize("field_name", _INT_CONFIG_FIELDS)
def test_from_yaml_rejects_bool_for_int_fields(
    tmp_path: Path, field_name: str
) -> None:
    """YAML 中的 true/false 不得被当作整数配置值接受。"""
    values = dict(_VALID_CUSTOM_VALUES)
    values[field_name] = True  # type: ignore[assignment]
    config_path = _write_config_yaml(tmp_path / "bool.yaml", values)
    with pytest.raises(ValueError) as excinfo:
        _analysis_config_cls().from_yaml(config_path)
    assert field_name in str(excinfo.value)


def test_from_yaml_rejects_unknown_field(tmp_path: Path) -> None:
    """未知配置键必须 ValueError，且错误信息指出该键名。"""
    values = dict(_VALID_CUSTOM_VALUES)
    values["unexpected_option"] = 1  # type: ignore[assignment]
    config_path = _write_config_yaml(tmp_path / "unknown.yaml", values)
    with pytest.raises(ValueError) as excinfo:
        _analysis_config_cls().from_yaml(config_path)
    assert "unexpected_option" in str(excinfo.value)


def test_from_yaml_rejects_missing_field(tmp_path: Path) -> None:
    """缺失配置键必须 ValueError，且错误信息指出缺失字段名。"""
    values = dict(_VALID_CUSTOM_VALUES)
    missing_field = "time_atol_s"
    del values[missing_field]
    config_path = _write_config_yaml(tmp_path / "missing.yaml", values)
    with pytest.raises(ValueError) as excinfo:
        _analysis_config_cls().from_yaml(config_path)
    assert missing_field in str(excinfo.value)


def test_from_yaml_rejects_illegal_value(tmp_path: Path) -> None:
    """非法配置值必须 ValueError，且错误信息指出字段名。"""
    values = dict(_VALID_CUSTOM_VALUES)
    values["sine_min_samples"] = 2
    config_path = _write_config_yaml(tmp_path / "illegal.yaml", values)
    with pytest.raises(ValueError) as excinfo:
        _analysis_config_cls().from_yaml(config_path)
    assert "sine_min_samples" in str(excinfo.value)


def test_metrics_analyzer_no_arg_and_explicit_config() -> None:
    """MetricsAnalyzer 无参可构造；显式配置被原样保留且 config 只读。"""
    config_cls = _analysis_config_cls()

    default_analyzer = MetricsAnalyzer()
    assert isinstance(default_analyzer.config, config_cls)
    assert default_analyzer.config == config_cls.from_yaml()

    customized = dataclasses.replace(
        default_analyzer.config, sine_min_samples=64
    )
    explicit_analyzer = MetricsAnalyzer(customized)
    assert explicit_analyzer.config is customized

    # 只读属性：不可赋值（也不可替换为另一配置对象）。
    with pytest.raises(AttributeError):
        explicit_analyzer.config = config_cls.from_yaml()


def test_metrics_analyzer_explicit_config_does_not_read_default_yaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """传入显式配置时不得读取默认 YAML。"""
    config_cls = _analysis_config_cls()
    customized = dataclasses.replace(
        config_cls.from_yaml(), sine_min_cycles=4.0
    )

    _guard_reads_of(monkeypatch, _DEFAULT_ANALYSIS_CONFIG_PATH)
    analyzer = MetricsAnalyzer(customized)
    assert analyzer.config is customized


def test_package_exports_add_analysis_config_without_removing_legacy() -> None:
    """src.joint_test 包顶层新增导出 AnalysisConfig，旧导出不删除。"""
    package = importlib.import_module("src.joint_test")
    types_module = importlib.import_module("src.joint_test.types")

    assert package.AnalysisConfig is types_module.AnalysisConfig

    legacy_export_names = (
        "BackendType",
        "WaveformType",
        "WaveformConfig",
        "TrackingResult",
        "Metrics",
        "SweepResult",
        "TestConfig",
        "WaveformGenerator",
        "build_sweep_plan",
        "resolve_waveform_config",
        "JointSafetyGuard",
        "TrackingRecorder",
        "MetricsAnalyzer",
        "ResultPlotter",
        "RobotAdapter",
        "TrackingExperiment",
    )
    for export_name in legacy_export_names:
        assert hasattr(package, export_name), (
            f"src.joint_test 旧导出被删除: {export_name}"
        )


# =============================================================================
# J2a Task5：独立的数值 oracle 测试（SINE 频响 + STEP 响应）
# =============================================================================
# 本段期望值全部由 plan.md 冻结语义与解析公式独立推导，不读取 analyzaer 实现、
# 不调用生产拟合/波形生成函数；容差按解析信号与 plan 冻结阈值取确定性上界。

_FREQUENCY_METRIC_NAMES: tuple[str, ...] = ("amplitude_ratio", "phase_lag_deg")
_STEP_METRIC_NAMES: tuple[str, ...] = (
    "rise_time_s",
    "settling_time_s",
    "overshoot_pct",
    "steady_state_error_rad",
)
_ALL_OPTIONAL_METRIC_NAMES: tuple[str, ...] = (
    _FREQUENCY_METRIC_NAMES + _STEP_METRIC_NAMES
)
_ALLOWED_METRIC_STATUSES: frozenset[str] = frozenset(
    {"valid", "unavailable", "not_applicable"}
)
_FROZEN_REASON_CODES: frozenset[str] = frozenset(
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


def _oracle_wrap_phase_lag_deg(angle_deg: float) -> float:
    """独立的角度归一化：结果落在 [-180, 180)，180° 规范为 -180°。"""
    return (angle_deg + 180.0) % 360.0 - 180.0


def _oracle_make_result(
    time: np.ndarray,
    desired_1d: np.ndarray,
    actual_1d: np.ndarray,
    *,
    joint_idx: int = 3,
    waveform: WaveformType = WaveformType.SINE,
    frequency_hz: float = 1.0,
    amplitude_rad: float = 0.1,
    offset_rad: float = 0.0,
    step_target_rad: float | None = None,
    end_frequency_hz: float | None = None,
    backend: BackendType = BackendType.SIM,
    dt: float | None = None,
    wall_time: np.ndarray | None = None,
) -> TrackingResult:
    """用单关节期望/实际序列构造完整 TrackingResult（其余关节恒为 0）。"""
    n_samples = int(time.size)
    q_desired = np.zeros((n_samples, 6), dtype=float)
    q_actual = np.zeros((n_samples, 6), dtype=float)
    qdot_actual = np.zeros((n_samples, 6), dtype=float)
    q_desired[:, joint_idx] = desired_1d
    q_actual[:, joint_idx] = actual_1d
    duration_s = float(time[-1] - time[0]) if n_samples > 0 else 0.0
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
    if dt is None:
        dt = float(time[1] - time[0]) if n_samples >= 2 else 1.0
    return TrackingResult(
        config=config,
        backend=backend,
        dt=dt,
        time=time,
        q_desired=q_desired,
        q_actual=q_actual,
        qdot_actual=qdot_actual,
        wall_time=wall_time,
    )


def _oracle_analyze(result: TrackingResult) -> Metrics:
    """用默认配置（读取唯一默认 YAML）分析并返回指标。"""
    return MetricsAnalyzer().analyze(result)


def _oracle_sine_benchmark_data(
    duration_s: float = 4.37,
    frequency_hz: float = 1.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """主基准数据：偏移 1.7/-0.8、幅值 0.2/0.1、初相 0.2、滞后 60° 的解析正弦对。"""
    time = np.arange(0.0, duration_s, 0.001)
    phase = 2.0 * np.pi * frequency_hz * time + 0.2
    desired = 1.7 + 0.2 * np.sin(phase)
    actual = -0.8 + 0.1 * np.sin(phase - np.pi / 3.0)
    return time, desired, actual


def _oracle_assert_window(
    metrics: Metrics,
    start_relative_s: float,
    end_relative_s: float,
    *,
    abs_tol: float = 1e-9,
) -> None:
    """断言有效分析窗口（相对 result.time[0]）。"""
    window = metrics.analysis_window_s
    assert window is not None, "期望存在有效分析窗口"
    assert window[0] == pytest.approx(start_relative_s, abs=abs_tol)
    assert window[1] == pytest.approx(end_relative_s, abs=abs_tol)


def _oracle_assert_metric(
    metrics: Metrics,
    name: str,
    *,
    status: str,
    expected: float | None = None,
    abs_tol: float = 0.0,
    reason: str | None = None,
) -> None:
    """断言单个可选指标的状态/取值（valid 时可给 oracle 期望值）。"""
    actual_status = metrics.metric_status.get(name)
    assert actual_status == status, f"指标 {name} 状态应为 {status}，实际为 {actual_status!r}"
    value = getattr(metrics, name)
    if status == "valid":
        assert value is not None, f"指标 {name} 为 valid 时取值不得为 None"
        assert np.isfinite(value), f"指标 {name} 为 valid 时取值必须有限，实际 {value!r}"
        if expected is not None:
            assert abs(value - expected) <= abs_tol, (
                f"指标 {name} 实测 {value!r} 与 oracle {expected!r} 偏差超过 {abs_tol!r}"
            )
    else:
        assert value is None, f"指标 {name} 非 valid 时取值必须为 None，实际 {value!r}"
        if reason is not None:
            actual_reason = metrics.metric_reasons.get(name)
            assert actual_reason == reason, (
                f"指标 {name} 原因应为 {reason!r}，实际为 {actual_reason!r}"
            )


def _oracle_assert_metadata_keys(metrics: Metrics) -> None:
    """断言六指标状态/原因完整覆盖且状态-取值一致。"""
    expected_names = set(_ALL_OPTIONAL_METRIC_NAMES)
    assert set(metrics.metric_status) == expected_names
    assert set(metrics.metric_reasons) == expected_names
    for name in _ALL_OPTIONAL_METRIC_NAMES:
        status = metrics.metric_status[name]
        value = getattr(metrics, name)
        assert status in _ALLOWED_METRIC_STATUSES
        if status == "valid":
            assert value is not None and np.isfinite(value)
            assert metrics.metric_reasons[name] == ""
        else:
            assert value is None
            reason = metrics.metric_reasons[name]
            assert isinstance(reason, str)
            assert reason == "" or reason in _FROZEN_REASON_CODES


def _oracle_assert_general_errors(
    metrics: Metrics,
    desired_1d: np.ndarray,
    actual_1d: np.ndarray,
) -> None:
    """断言三项通用误差等于从 q 数组独立重算的 des−act 统计量。"""
    error = desired_1d - actual_1d
    expected_rmse = float(np.sqrt(np.mean(np.square(error))))
    expected_max = float(np.max(np.abs(error)))
    expected_mean = float(np.mean(error))
    assert np.isfinite(metrics.rmse_rad)
    assert np.isfinite(metrics.max_error_rad)
    assert np.isfinite(metrics.mean_error_rad)
    assert metrics.rmse_rad == pytest.approx(expected_rmse, rel=1e-12, abs=1e-12)
    assert metrics.max_error_rad == pytest.approx(expected_max, rel=1e-12, abs=1e-12)
    assert metrics.mean_error_rad == pytest.approx(
        expected_mean, rel=1e-12, abs=1e-12
    )


def _oracle_assert_version_metadata(metrics: Metrics) -> None:
    """断言所有新输出统一写 joint_tracking_v2 版本。"""
    assert metrics.analysis_version == "joint_tracking_v2"


# ── SINE oracle ─────────────────────────────────────────────────────────────


def test_sine_offset_signal_gain_and_phase_oracle() -> None:
    """主基准：gain=0.5、phase_lag=60°，窗口从舍弃 1 周期后的 0.77s 起。"""
    time, desired, actual = _oracle_sine_benchmark_data()
    result = _oracle_make_result(
        time,
        desired,
        actual,
        joint_idx=3,
        frequency_hz=1.3,
        amplitude_rad=0.2,
        offset_rad=1.7,
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_version_metadata(metrics)
    assert metrics.analysis_method == "sine_lstsq_offset"
    assert metrics.analysis_timebase == "simulation_time"
    assert metrics.waveform is WaveformType.SINE
    assert metrics.target_joint == 3
    # discard_cycles(1.0)/f=0.7692307…，首个不早于该时刻的样本 t=0.77。
    _oracle_assert_window(metrics, 0.77, float(time[-1]))
    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


@pytest.mark.parametrize(
    ("phase_lag_deg", "expected_deg"),
    [
        (-45.0, -45.0),
        (0.0, 0.0),
        (60.0, 60.0),
        (180.0, -180.0),
        (200.0, -160.0),
    ],
)
def test_sine_phase_lag_wrap_oracle(
    phase_lag_deg: float,
    expected_deg: float,
) -> None:
    """相位参数化：-45/0/60/180/200° 经 [-180,180) 归一化后的期望值。"""
    time = np.arange(0.0, 4.37, 0.001)
    frequency_hz = 1.3
    phase = 2.0 * np.pi * frequency_hz * time + 0.2
    desired = 1.0 + 0.2 * np.sin(phase)
    actual = 0.5 + 0.2 * np.sin(phase - np.deg2rad(phase_lag_deg))
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    assert expected_deg == _oracle_wrap_phase_lag_deg(phase_lag_deg)
    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=1.0, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics,
        "phase_lag_deg",
        status="valid",
        expected=expected_deg,
        abs_tol=1e-6,
    )


def test_sine_low_frequency_noninteger_cycles_oracle() -> None:
    """0.2Hz、23.7s：窗口 3.74 个周期（非整数）仍可精确恢复 gain=1、phase=0。"""
    time = np.arange(0.0, 23.7, 0.001)
    frequency_hz = 0.2
    phase = 2.0 * np.pi * frequency_hz * time + 0.2
    desired = 1.7 + 0.2 * np.sin(phase)
    actual = 0.9 + 0.2 * np.sin(phase)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=1.0, abs_tol=1e-6
    )
    _oracle_assert_metric(
        metrics, "phase_lag_deg", status="valid", expected=0.0, abs_tol=1e-6
    )
    _oracle_assert_window(metrics, 5.0, float(time[-1]))
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_sine_default_short_low_frequency_is_unavailable() -> None:
    """默认 3s@0.2Hz：舍弃首周期后无样本，频响两项 unavailable 且取值 None。"""
    time = np.arange(0.0, 3.0, 0.001)
    phase = 2.0 * np.pi * 0.2 * time + 0.2
    desired = 1.0 + 0.2 * np.sin(phase)
    actual = 1.0 + 0.1 * np.sin(phase - np.pi / 3.0)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=0.2, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    # 舍弃首周期后窗口起点 5s 已超出 3s 记录 → 无可用样本。
    assert metrics.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="insufficient_samples"
        )
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_sine_insufficient_cycles_explicit_reason() -> None:
    """8s@0.2Hz：样本数充足但窗口仅 0.6 周期 → insufficient_cycles。"""
    time = np.arange(0.0, 8.0, 0.001)
    phase = 2.0 * np.pi * 0.2 * time
    desired = 1.0 + 0.2 * np.sin(phase)
    actual = 1.0 + 0.2 * np.sin(phase)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=0.2, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="insufficient_cycles"
        )
    _oracle_assert_metadata_keys(metrics)


def test_sine_min_sample_boundary_31_vs_32() -> None:
    """窗口 31 样本不足、32 样本刚好满足；刚好满足时 gain/phase 仍精确。"""
    frequency_hz = 2.0
    dt = 0.049

    def build(n_samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        time = np.arange(n_samples) * dt
        phase = 2.0 * np.pi * frequency_hz * time + 0.2
        desired = 1.0 + 0.2 * np.sin(phase)
        actual = 1.0 + 0.1 * np.sin(phase - np.pi / 3.0)
        return time, desired, actual

    time_31, desired_31, actual_31 = build(42)
    metrics_31 = _oracle_analyze(
        _oracle_make_result(
            time_31,
            desired_31,
            actual_31,
            frequency_hz=frequency_hz,
            amplitude_rad=0.2,
            dt=dt,
        )
    )
    # 舍弃 1 个周期（0.5s）后首样本 t=0.539，窗口样本数 = 42-11 = 31。
    assert metrics_31.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics_31, name, status="unavailable", reason="insufficient_samples"
        )

    time_32, desired_32, actual_32 = build(43)
    metrics_32 = _oracle_analyze(
        _oracle_make_result(
            time_32,
            desired_32,
            actual_32,
            frequency_hz=frequency_hz,
            amplitude_rad=0.2,
            dt=dt,
        )
    )
    _oracle_assert_window(metrics_32, float(time_32[11]), float(time_32[-1]))
    _oracle_assert_metric(
        metrics_32, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics_32, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )
    _oracle_assert_metadata_keys(metrics_32)
    _oracle_assert_general_errors(metrics_32, desired_32, actual_32)


def test_sine_undersampled_reason() -> None:
    """f=1Hz、dt=0.15s：每周期样本不足（f×max(Δt)>0.1）→ undersampled。"""
    dt = 0.15
    time = np.arange(39) * dt
    phase = 2.0 * np.pi * 1.0 * time + 0.2
    desired = 1.0 + 0.2 * np.sin(phase)
    actual = 1.0 + 0.1 * np.sin(phase - np.pi / 3.0)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=1.0, amplitude_rad=0.2, dt=dt
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="undersampled"
        )
    _oracle_assert_metadata_keys(metrics)


_INVALID_INPUT_CASES: tuple[str, ...] = (
    "empty_time",
    "repeated_time",
    "decreasing_time",
    "nan_time",
    "inf_time",
    "nan_desired",
    "inf_actual",
    "nan_qdot",
    "row_mismatch",
    "desired_short_columns",
    "actual_one_dim",
    "qdot_short_columns",
    "dt_zero",
    "dt_negative",
    "dt_nan",
    "dt_inf",
)
_INVALID_INPUT_FIELD_HINTS: dict[str, str] = {
    "nan_time": "time",
    "inf_time": "time",
    "nan_desired": "q_desired",
    "inf_actual": "q_actual",
    "nan_qdot": "qdot",
    "dt_zero": "dt",
    "dt_negative": "dt",
    "dt_nan": "dt",
    "dt_inf": "dt",
}


@pytest.mark.parametrize("case", _INVALID_INPUT_CASES)
def test_sine_invalid_inputs_raise_value_error(case: str) -> None:
    """共通验证拒绝：空/重复/倒序/NaN/Inf 时间、形状错误、dt 非法。"""
    n_samples = 200
    time = np.arange(n_samples) * 0.001
    desired = 0.3 + 0.1 * np.sin(2.0 * np.pi * 2.0 * time)
    actual = 0.3 + 0.1 * np.sin(2.0 * np.pi * 2.0 * time - np.pi / 3.0)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=2.0, dt=0.001
    )

    if case == "empty_time":
        result.time = np.array([], dtype=float)
        result.q_desired = np.zeros((0, 6))
        result.q_actual = np.zeros((0, 6))
        result.qdot_actual = np.zeros((0, 6))
    elif case == "repeated_time":
        result.time = result.time.copy()
        result.time[10] = result.time[9]
    elif case == "decreasing_time":
        result.time = result.time.copy()
        result.time[10], result.time[11] = result.time[11], result.time[10]
    elif case == "nan_time":
        result.time = result.time.copy()
        result.time[5] = np.nan
    elif case == "inf_time":
        result.time = result.time.copy()
        result.time[5] = np.inf
    elif case == "nan_desired":
        result.q_desired = result.q_desired.copy()
        result.q_desired[5, 3] = np.nan
    elif case == "inf_actual":
        result.q_actual = result.q_actual.copy()
        result.q_actual[5, 3] = np.inf
    elif case == "nan_qdot":
        result.qdot_actual = result.qdot_actual.copy()
        result.qdot_actual[5, 3] = np.nan
    elif case == "row_mismatch":
        result.q_actual = result.q_actual[:-1]
    elif case == "desired_short_columns":
        result.q_desired = np.zeros((n_samples, 5))
    elif case == "actual_one_dim":
        result.q_actual = np.zeros(n_samples)
    elif case == "qdot_short_columns":
        result.qdot_actual = np.zeros((n_samples, 5))
    elif case == "dt_zero":
        result.dt = 0.0
    elif case == "dt_negative":
        result.dt = -0.001
    elif case == "dt_nan":
        result.dt = float("nan")
    elif case == "dt_inf":
        result.dt = float("inf")
    else:  # pragma: no cover - 参数表与分支一一对应
        raise AssertionError(f"未知非法输入用例: {case}")

    with pytest.raises(ValueError) as excinfo:
        _oracle_analyze(result)
    field_hint = _INVALID_INPUT_FIELD_HINTS.get(case)
    if field_hint is not None:
        assert field_hint in str(excinfo.value)


@pytest.mark.parametrize("joint_idx", [6, -1])
def test_sine_target_joint_out_of_range_raises(joint_idx: int) -> None:
    """目标关节越界（6 或 -1）必须抛 ValueError 而不是 IndexError。"""
    n_samples = 200
    time = np.arange(n_samples) * 0.001
    config = WaveformConfig(
        waveform=WaveformType.SINE,
        joint_idx=joint_idx,
        frequency_hz=2.0,
        amplitude_rad=0.1,
        offset_rad=0.0,
        duration_s=float(time[-1]),
    )
    # 用 7 列数组保证 TrackingResult.__post_init__ 能计算缓存误差，把拒绝交给 analyzer。
    result = TrackingResult(
        config=config,
        backend=BackendType.SIM,
        dt=0.001,
        time=time,
        q_desired=np.zeros((n_samples, 7)),
        q_actual=np.zeros((n_samples, 7)),
        qdot_actual=np.zeros((n_samples, 7)),
    )
    with pytest.raises(ValueError):
        _oracle_analyze(result)


def test_sine_time_translation_invariance() -> None:
    """time 整体平移 123.456s：增益/相位不变，窗口仍相对 time[0]。"""
    time, desired, actual = _oracle_sine_benchmark_data()
    baseline_metrics = _oracle_analyze(
        _oracle_make_result(
            time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
        )
    )
    shifted_time = time + 123.456
    shifted_metrics = _oracle_analyze(
        _oracle_make_result(
            shifted_time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
        )
    )

    _oracle_assert_metric(
        shifted_metrics, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        shifted_metrics, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )
    _oracle_assert_window(shifted_metrics, 0.77, float(time[-1]))
    assert shifted_metrics.analysis_timebase == "simulation_time"
    assert shifted_metrics.amplitude_ratio == pytest.approx(
        baseline_metrics.amplitude_ratio, abs=1e-9
    )
    assert shifted_metrics.phase_lag_deg == pytest.approx(
        baseline_metrics.phase_lag_deg, abs=1e-6
    )


def test_sine_constant_input_reason() -> None:
    """输入幅值不超过 atol（常量指令）：两项频响 unavailable/constant_input。"""
    time = np.arange(0.0, 5.0, 0.001)
    desired = np.full(time.size, 0.3)
    actual = 0.3 + 0.15 * np.sin(2.0 * np.pi * time)
    result = _oracle_make_result(time, desired, actual, frequency_hz=1.0)
    metrics = _oracle_analyze(result)

    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="constant_input"
        )
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_sine_constant_output_zero_gain_is_valid() -> None:
    """有效窗口内输出恒定：amplitude_ratio=0.0 valid，相位不可定义。"""
    time = np.arange(0.0, 5.0, 0.001)
    desired = 0.3 + 0.15 * np.sin(2.0 * np.pi * time)
    actual = np.full(time.size, 0.7)
    result = _oracle_make_result(time, desired, actual, frequency_hz=1.0)
    metrics = _oracle_analyze(result)

    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.0, abs_tol=0.0
    )
    _oracle_assert_metric(
        metrics,
        "phase_lag_deg",
        status="unavailable",
        reason="constant_output_phase_undefined",
    )
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_sine_short_record_constant_output_not_valid_zero_gain() -> None:
    """短记录常量输出：周期数不足时不得给出有效零增益，必须先报窗口门槛。"""
    time = np.arange(0.0, 3.0, 0.001)
    phase = 2.0 * np.pi * 0.2 * time
    desired = 1.0 + 0.2 * np.sin(phase)
    actual = np.full(time.size, 0.5)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=0.2, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    assert metrics.amplitude_ratio is None
    assert metrics.metric_status["amplitude_ratio"] == "unavailable"
    assert metrics.metric_reasons["amplitude_ratio"] in {
        "insufficient_samples",
        "insufficient_cycles",
    }
    assert metrics.phase_lag_deg is None
    _oracle_assert_metadata_keys(metrics)


def test_sine_degenerate_condition_reason() -> None:
    """收紧 fit_condition_max=1.0：设计矩阵条件数必然超标 → degenerate_fit。"""
    forced_config = dataclasses.replace(
        _default_analysis_config(), fit_condition_max=1.0
    )
    analyzer = MetricsAnalyzer(forced_config)
    time, desired, actual = _oracle_sine_benchmark_data()
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
    )
    metrics = analyzer.analyze(result)

    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="degenerate_fit"
        )
    _oracle_assert_metadata_keys(metrics)


def test_sine_poor_sine_fit_reason() -> None:
    """输出含明显二倍频谐波：拟合残差超限 → 两项 poor_sine_fit。"""
    time = np.arange(0.0, 5.0, 0.001)
    theta = 2.0 * np.pi * time + 0.2
    desired = 0.3 + 0.2 * np.sin(theta)
    actual = (
        0.3
        + 0.1 * np.sin(theta - np.pi / 3.0)
        + 0.1 * np.sin(2.0 * theta)
    )
    result = _oracle_make_result(time, desired, actual, frequency_hz=1.0, amplitude_rad=0.2)
    metrics = _oracle_analyze(result)

    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="poor_sine_fit"
        )
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_chirp_keeps_only_general_errors() -> None:
    """CHIRP：频响两项 not_applicable/chirp_frequency_response_unsupported。"""
    duration_s = 5.0
    time = np.arange(0.0, duration_s, 0.001)
    freq_start, freq_end = 0.2, 1.2
    chirp_rate = (freq_end - freq_start) / duration_s
    theta = 2.0 * np.pi * (freq_start * time + 0.5 * chirp_rate * time**2)
    desired = 0.5 + 0.3 * np.sin(theta)
    actual = 0.5 + 0.15 * np.sin(theta - 0.1)
    result = _oracle_make_result(
        time,
        desired,
        actual,
        waveform=WaveformType.CHIRP,
        frequency_hz=freq_start,
        amplitude_rad=0.3,
        end_frequency_hz=freq_end,
    )
    frozen_desired = result.q_desired.copy()
    frozen_actual = result.q_actual.copy()
    metrics = _oracle_analyze(result)

    _oracle_assert_version_metadata(metrics)
    assert metrics.analysis_method == "time_error_only"
    assert metrics.analysis_timebase == "simulation_time"
    assert metrics.waveform is WaveformType.CHIRP
    assert metrics.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics,
            name,
            status="not_applicable",
            reason="chirp_frequency_response_unsupported",
        )
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)
    # 不适用波形也必须保留原始数据与通用误差。
    assert np.array_equal(result.q_desired, frozen_desired)
    assert np.array_equal(result.q_actual, frozen_actual)


@pytest.mark.parametrize(
    "waveform", [WaveformType.TRIANGLE, WaveformType.SQUARE]
)
def test_triangle_and_square_frequency_metrics_not_applicable(
    waveform: WaveformType,
) -> None:
    """TRIANGLE/SQUARE：频响两项 not_applicable/waveform_not_supported。"""
    time = np.arange(0.0, 2.0, 0.001)
    theta = 2.0 * np.pi * 1.0 * time + 0.2
    desired = 0.3 + 0.2 * np.sin(theta)
    actual = 0.3 + 0.1 * np.sin(theta - np.pi / 3.0)
    result = _oracle_make_result(
        time,
        desired,
        actual,
        waveform=waveform,
        frequency_hz=1.0,
        amplitude_rad=0.2,
    )
    metrics = _oracle_analyze(result)

    assert metrics.waveform is waveform
    assert metrics.analysis_method == "time_error_only"
    assert metrics.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics,
            name,
            status="not_applicable",
            reason="waveform_not_supported",
        )
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


_REAL_WALL_TIME_CASES: tuple[str, ...] = ("none", "synthetic", "jittered")


def _oracle_real_wall_time(case: str, n_samples: int, dt: float) -> np.ndarray | None:
    """构造 REAL 后端三种墙钟时间形态（含抖动），用于证明墙钟不参与估计。"""
    if case == "none":
        return None
    synthetic = np.arange(n_samples) * dt
    if case == "synthetic":
        return synthetic
    rng = np.random.default_rng(20261122)
    jitter = rng.uniform(0.0, 1e-3, size=n_samples)
    jitter[0] = 0.0
    return np.cumsum(jitter)


@pytest.mark.parametrize("wall_time_case", _REAL_WALL_TIME_CASES)
def test_real_sine_physical_timebase_unverified(wall_time_case: str) -> None:
    """REAL+SINE：适用频响指标 unavailable/physical_timebase_unverified。"""
    time, desired, actual = _oracle_sine_benchmark_data()
    wall_time = _oracle_real_wall_time(wall_time_case, time.size, 0.001)
    result = _oracle_make_result(
        time,
        desired,
        actual,
        frequency_hz=1.3,
        amplitude_rad=0.2,
        backend=BackendType.REAL,
        wall_time=wall_time,
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_version_metadata(metrics)
    assert metrics.analysis_method == "time_error_only"
    assert metrics.analysis_timebase == "sample_paired_only"
    assert metrics.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics,
            name,
            status="unavailable",
            reason="physical_timebase_unverified",
        )
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable", reason="")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_real_step_all_response_metrics_unavailable() -> None:
    """REAL+STEP：四项响应指标全部 unavailable/physical_timebase_unverified。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    tau = 0.1
    k0 = round(t0 / dt)
    desired = np.where(time >= t0, 1.0, 0.0)
    actual = np.where(
        time >= t0, 1.0 - np.exp(-(time - t0) / tau), 0.0
    )
    result = _oracle_make_result(
        time,
        desired,
        actual,
        waveform=WaveformType.STEP,
        frequency_hz=1.0,
        amplitude_rad=0.5,
        step_target_rad=1.0,
        backend=BackendType.REAL,
        dt=dt,
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_method == "time_error_only"
    assert metrics.analysis_timebase == "sample_paired_only"
    assert metrics.analysis_window_s is None
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(
            metrics,
            name,
            status="unavailable",
            reason="physical_timebase_unverified",
        )
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable", reason="")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)
    assert k0 == 500
    assert np.isfinite(metrics.rmse_rad)


def test_real_chirp_keeps_not_applicable_frequency_metrics() -> None:
    """REAL+CHIRP：频响指标仍 not_applicable，不被 REAL 规则改成 unavailable。"""
    duration_s = 2.0
    time = np.arange(0.0, duration_s, 0.001)
    chirp_rate = (1.0 - 0.2) / duration_s
    theta = 2.0 * np.pi * (0.2 * time + 0.5 * chirp_rate * time**2)
    desired = 0.5 + 0.3 * np.sin(theta)
    actual = 0.5 + 0.15 * np.sin(theta - 0.1)
    result = _oracle_make_result(
        time,
        desired,
        actual,
        waveform=WaveformType.CHIRP,
        frequency_hz=0.2,
        amplitude_rad=0.3,
        end_frequency_hz=1.0,
        backend=BackendType.REAL,
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_method == "time_error_only"
    assert metrics.analysis_timebase == "sample_paired_only"
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics,
            name,
            status="not_applicable",
            reason="chirp_frequency_response_unsupported",
        )
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable", reason="")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_fake_backend_uses_synthetic_timebase() -> None:
    """FAKE 后端：timebase=synthetic_time，SINE 数值语义与 SIM 相同。"""
    time, desired, actual = _oracle_sine_benchmark_data()
    result = _oracle_make_result(
        time,
        desired,
        actual,
        frequency_hz=1.3,
        amplitude_rad=0.2,
        backend=BackendType.FAKE,
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_version_metadata(metrics)
    assert metrics.analysis_method == "sine_lstsq_offset"
    assert metrics.analysis_timebase == "synthetic_time"
    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_general_errors_recomputed_from_q_arrays_not_cached() -> None:
    """通用误差必须从 q_desired−q_actual 重算，忽略过期的 tracking_error 缓存。"""
    n_samples = 500
    time = np.arange(n_samples) * 0.001
    base = np.sin(2.0 * np.pi * 2.0 * time)
    desired = base + 0.25
    actual = base - 0.05
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=2.0, dt=0.001
    )
    result.tracking_error = np.full(n_samples, 999.0)
    metrics = _oracle_analyze(result)

    # des−act 恒为 +0.30（解析已知常数差）。
    assert metrics.mean_error_rad == pytest.approx(0.30, abs=1e-12)
    assert metrics.rmse_rad == pytest.approx(0.30, abs=1e-12)
    assert metrics.max_error_rad == pytest.approx(0.30, abs=1e-12)


def test_general_errors_negative_mean_sign() -> None:
    """mean_error_rad 符号为 des−act：act 偏大时均值为负。"""
    n_samples = 400
    time = np.arange(n_samples) * 0.001
    base = 0.4 + 0.2 * np.sin(2.0 * np.pi * 3.0 * time)
    desired = base
    actual = base + 0.1
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=3.0, dt=0.001
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_general_errors(metrics, desired, actual)
    assert metrics.mean_error_rad == pytest.approx(-0.1, abs=1e-12)
    assert metrics.rmse_rad == pytest.approx(0.1, abs=1e-12)
    assert metrics.max_error_rad == pytest.approx(0.1, abs=1e-12)


def test_sim_backend_ignores_nonfinite_wall_time() -> None:
    """SIM 只消费 result.time：墙钟时间含 NaN/Inf 不影响 SINE 估计。"""
    time, desired, actual = _oracle_sine_benchmark_data()
    wall_time = np.arange(time.size) * 0.001
    wall_time[3] = np.nan
    wall_time[7] = np.inf
    result = _oracle_make_result(
        time,
        desired,
        actual,
        frequency_hz=1.3,
        amplitude_rad=0.2,
        wall_time=wall_time,
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_timebase == "simulation_time"
    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )
    _oracle_assert_metadata_keys(metrics)


def test_single_sample_keeps_general_errors_and_marks_sine_unavailable() -> None:
    """N=1：三项通用误差有限，SINE 频响因样本不足 unavailable。"""
    time = np.array([0.0])
    desired = np.array([0.3])
    actual = np.array([0.1])
    result = _oracle_make_result(time, desired, actual, frequency_hz=1.0)
    metrics = _oracle_analyze(result)

    assert metrics.rmse_rad == pytest.approx(0.2, abs=1e-12)
    assert metrics.max_error_rad == pytest.approx(0.2, abs=1e-12)
    assert metrics.mean_error_rad == pytest.approx(0.2, abs=1e-12)
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="insufficient_samples"
        )
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")
    _oracle_assert_metadata_keys(metrics)


# ── STEP oracle ─────────────────────────────────────────────────────────────


def _oracle_make_step_result(
    time: np.ndarray,
    desired: np.ndarray,
    actual: np.ndarray,
    *,
    initial: float,
    target: float,
    dt: float,
    backend: BackendType = BackendType.SIM,
) -> TrackingResult:
    """构造 STEP 波形结果（offset=initial，step_target=target 仅供元数据）。"""
    return _oracle_make_result(
        time,
        desired,
        actual,
        waveform=WaveformType.STEP,
        frequency_hz=1.0,
        amplitude_rad=abs(target - initial),
        offset_rad=initial,
        step_target_rad=target,
        backend=backend,
        dt=dt,
    )


def test_step_first_order_response_matches_analytic_oracle() -> None:
    """一阶响应 τ=0.1：rise≈τln9、settling≈−τln0.02、overshoot=0、SSE≈0。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    tau = 0.1
    initial, target = 0.0, 1.0
    k0 = round(t0 / dt)
    desired = np.full(time.size, initial)
    desired[k0:] = target
    actual = np.full(time.size, initial)
    actual[k0:] = target + (initial - target) * np.exp(-(time[k0:] - t0) / tau)
    result = _oracle_make_step_result(
        time, desired, actual, initial=initial, target=target, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_version_metadata(metrics)
    assert metrics.analysis_method == "step_observed_response"
    assert metrics.analysis_timebase == "simulation_time"
    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))

    theoretical_rise = tau * float(np.log(9.0))
    theoretical_settling = -tau * float(np.log(0.02))
    _oracle_assert_metric(
        metrics,
        "rise_time_s",
        status="valid",
        expected=theoretical_rise,
        abs_tol=2.0 * dt,
    )
    _oracle_assert_metric(
        metrics,
        "settling_time_s",
        status="valid",
        expected=theoretical_settling,
        abs_tol=dt + 1e-9,
    )
    _oracle_assert_metric(
        metrics, "overshoot_pct", status="valid", expected=0.0, abs_tol=1e-12
    )
    sse_mask = time >= time[-1] - 0.2
    expected_sse = float(np.mean(actual[sse_mask] - target))
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="valid",
        expected=expected_sse,
        abs_tol=1e-12,
    )
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_step_instantaneous_tracking_all_metrics_zero() -> None:
    """q_actual 与 q_desired 完全一致：rise/settling/overshoot/SSE 全为 0。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = desired.copy()
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    _oracle_assert_metric(
        metrics, "rise_time_s", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metric(
        metrics, "settling_time_s", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metric(
        metrics, "overshoot_pct", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="valid",
        expected=0.0,
        abs_tol=1e-12,
    )
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_step_last_sample_only_in_band_is_unconfirmed() -> None:
    """仅最后 1 个样本入带：settling/SSE unavailable/insufficient_confirmation。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:] = 1.05  # 全程超调 5%，不进入 ±2% 带
    actual[-1] = 1.0  # 仅末样本入带
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    for name in ("settling_time_s", "steady_state_error_rad"):
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="insufficient_confirmation"
        )
    _oracle_assert_metric(
        metrics, "rise_time_s", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metric(
        metrics, "overshoot_pct", status="valid", expected=5.0, abs_tol=1e-9
    )
    _oracle_assert_metadata_keys(metrics)


def test_step_few_confirmation_samples_is_unconfirmed() -> None:
    """入带后缀只有 3 个样本（跨度 0.2s 够）：样本数不足 → insufficient_confirmation。"""
    dt = 0.1
    time = np.arange(30) * dt
    t0 = 1.0
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:27] = 1.05
    actual[27:] = 1.0
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    for name in ("settling_time_s", "steady_state_error_rad"):
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="insufficient_confirmation"
        )
    _oracle_assert_metric(
        metrics, "rise_time_s", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metadata_keys(metrics)


def test_step_confirmation_span_too_short_is_unconfirmed() -> None:
    """入带后缀跨度为 0.09s（<0.2s）：即使样本数够也 → insufficient_confirmation。"""
    dt = 0.01
    time = np.arange(0.0, 2.0, dt)
    t0 = 0.5
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:190] = 1.05
    actual[190:] = 1.0
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    for name in ("settling_time_s", "steady_state_error_rad"):
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="insufficient_confirmation"
        )
    _oracle_assert_metadata_keys(metrics)


def test_step_exit_band_then_reenter_uses_final_suffix() -> None:
    """先入带、出带、再最终稳定：settling 取最终连续入带后缀起点。"""
    dt = 0.01
    time = np.arange(0.0, 2.0, dt)
    t0 = 0.5
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:100] = 1.0  # 第一次入带（0.5~1.0s）
    actual[100:150] = 1.05  # 出带（1.0~1.5s）
    actual[150:] = 1.0  # 最终稳定后缀从 1.5s 起
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    _oracle_assert_metric(
        metrics,
        "settling_time_s",
        status="valid",
        expected=float(time[150] - t0),
        abs_tol=1e-9,
    )
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="valid",
        expected=0.0,
        abs_tol=1e-12,
    )
    _oracle_assert_metric(
        metrics, "overshoot_pct", status="valid", expected=5.0, abs_tol=1e-9
    )
    _oracle_assert_metadata_keys(metrics)


def test_step_time_origin_shift_keeps_relative_metrics() -> None:
    """time 从 100s 开始：窗口与 rise/settling/SSE 都相对指令跳变时刻。"""
    dt = 0.001
    time = 100.0 + np.arange(0.0, 2.001, dt)
    t0 = 100.5
    tau = 0.1
    k0 = round((t0 - 100.0) / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:] = 1.0 - np.exp(-(time[k0:] - t0) / tau)
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    _oracle_assert_metric(
        metrics,
        "rise_time_s",
        status="valid",
        expected=tau * float(np.log(9.0)),
        abs_tol=2.0 * dt,
    )
    _oracle_assert_metric(
        metrics,
        "settling_time_s",
        status="valid",
        expected=-tau * float(np.log(0.02)),
        abs_tol=dt + 1e-9,
    )
    sse_mask = time >= time[-1] - 0.2
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="valid",
        expected=float(np.mean(actual[sse_mask] - 1.0)),
        abs_tol=1e-12,
    )
    _oracle_assert_metadata_keys(metrics)


def test_step_rise_threshold_not_reached() -> None:
    """act 只到目标的 50%：rise unavailable/threshold_not_reached。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:] = 0.5
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    _oracle_assert_metric(
        metrics, "rise_time_s", status="unavailable", reason="threshold_not_reached"
    )
    _oracle_assert_metric(
        metrics, "settling_time_s", status="unavailable", reason="not_settled"
    )
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="unavailable",
        reason="not_settled",
    )
    _oracle_assert_metric(
        metrics, "overshoot_pct", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metadata_keys(metrics)


def test_step_never_settles_returns_not_settled() -> None:
    """act 持续斜坡到记录末尾：settling/SSE unavailable/not_settled。"""
    dt = 0.001
    time = np.arange(0.0, 3.001, dt)
    t0 = 0.5
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = 0.6 * time
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    for name in ("settling_time_s", "steady_state_error_rad"):
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="not_settled"
        )
    # 首次 z≥0.1 发生在阶跃首样本（act=0.3），首次 z≥0.9 在 act=0.9 的样本。
    normalized = (actual - 0.0) / (1.0 - 0.0)
    expected_rise = float(time[int(np.argmax(normalized >= 0.9))] - t0)
    _oracle_assert_metric(
        metrics, "rise_time_s", status="valid", expected=expected_rise, abs_tol=1e-9
    )
    expected_overshoot = float(max(0.0, float(np.max(normalized)) - 1.0) * 100.0)
    _oracle_assert_metric(
        metrics,
        "overshoot_pct",
        status="valid",
        expected=expected_overshoot,
        abs_tol=1e-9,
    )
    _oracle_assert_metadata_keys(metrics)


def test_step_negative_step_sign_convention() -> None:
    """负阶跃 0.3→-0.2：rise/settling 为正，SSE 符号为 actual−target（正）。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    tau = 0.1
    initial, target = 0.3, -0.2
    k0 = round(t0 / dt)
    desired = np.full(time.size, initial)
    desired[k0:] = target
    actual = np.full(time.size, initial)
    actual[k0:] = target + (initial - target) * np.exp(-(time[k0:] - t0) / tau)
    result = _oracle_make_step_result(
        time, desired, actual, initial=initial, target=target, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    _oracle_assert_metric(
        metrics,
        "rise_time_s",
        status="valid",
        expected=tau * float(np.log(9.0)),
        abs_tol=2.0 * dt,
    )
    _oracle_assert_metric(
        metrics,
        "settling_time_s",
        status="valid",
        expected=-tau * float(np.log(0.02)),
        abs_tol=dt + 1e-9,
    )
    _oracle_assert_metric(
        metrics, "overshoot_pct", status="valid", expected=0.0, abs_tol=1e-12
    )
    sse_mask = time >= time[-1] - 0.2
    expected_sse = float(np.mean(actual[sse_mask] - target))
    assert expected_sse > 0.0
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="valid",
        expected=expected_sse,
        abs_tol=1e-12,
    )
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_step_constant_command_has_no_step() -> None:
    """q_desired 恒定（无差分超限）：四项 unavailable/no_step。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    desired = np.full(time.size, 0.3)
    actual = 0.3 + 0.05 * np.sin(2.0 * np.pi * 2.0 * time)
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.3, target=0.3, dt=dt
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_window_s is None
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="unavailable", reason="no_step")
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")
    _oracle_assert_metadata_keys(metrics)
    _oracle_assert_general_errors(metrics, desired, actual)


def test_step_two_platform_jumps_is_non_single_step() -> None:
    """指令含两个平台跳变：四项 unavailable/non_single_step_command。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    desired = np.zeros(time.size)
    desired[500:1000] = 0.5
    desired[1000:] = 1.0
    actual = desired.copy()
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_window_s is None
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="non_single_step_command"
        )
    _oracle_assert_metadata_keys(metrics)


def test_step_ramp_command_is_non_single_step() -> None:
    """指令含 200 个小台阶（缓坡）：四项 unavailable/non_single_step_command。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    desired = np.zeros(time.size)
    desired[500:701] = np.linspace(0.1, 1.0, 201)
    desired[701:] = 1.0
    actual = desired.copy()
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_window_s is None
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="non_single_step_command"
        )
    _oracle_assert_metadata_keys(metrics)


def test_step_pre_response_spike_ignored() -> None:
    """阶跃前 act 有 0.8 尖峰：不得计入 overshoot/rise（只看阶跃后）。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    tau = 0.1
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:] = 1.0 - np.exp(-(time[k0:] - t0) / tau)
    actual[200:206] = 0.8  # 阶跃前预响应尖峰（t=0.2~0.205s）
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_window(metrics, t0 - float(time[0]), float(time[-1] - time[0]))
    _oracle_assert_metric(
        metrics, "overshoot_pct", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metric(
        metrics,
        "rise_time_s",
        status="valid",
        expected=tau * float(np.log(9.0)),
        abs_tol=2.0 * dt,
    )
    _oracle_assert_metric(
        metrics,
        "settling_time_s",
        status="valid",
        expected=-tau * float(np.log(0.02)),
        abs_tol=dt + 1e-9,
    )
    sse_mask = time >= time[-1] - 0.2
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="valid",
        expected=float(np.mean(actual[sse_mask] - 1.0)),
        abs_tol=1e-12,
    )
    _oracle_assert_metadata_keys(metrics)


@pytest.mark.parametrize("sse_offset", [0.01, -0.01])
def test_step_steady_state_error_sign_and_mean_error_difference(
    sse_offset: float,
) -> None:
    """SSE 符号为 actual−target，与 mean_error_rad（des−act）符号相反。"""
    dt = 0.001
    time = np.arange(0.0, 2.001, dt)
    t0 = 0.5
    k0 = round(t0 / dt)
    desired = np.zeros(time.size)
    desired[k0:] = 1.0
    actual = np.zeros(time.size)
    actual[k0:] = 1.0 + sse_offset
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0, dt=dt
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_metric(
        metrics, "settling_time_s", status="valid", expected=0.0, abs_tol=1e-12
    )
    _oracle_assert_metric(
        metrics,
        "steady_state_error_rad",
        status="valid",
        expected=sse_offset,
        abs_tol=1e-12,
    )
    assert metrics.steady_state_error_rad is not None
    expected_overshoot = max(0.0, sse_offset) * 100.0
    _oracle_assert_metric(
        metrics,
        "overshoot_pct",
        status="valid",
        expected=expected_overshoot,
        abs_tol=1e-9,
    )
    # 两项误差符号相反：SSE=actual−target 为正（offset>0）时 mean_error=des−act 为负。
    _oracle_assert_general_errors(metrics, desired, actual)
    assert metrics.mean_error_rad * metrics.steady_state_error_rad < 0.0
    _oracle_assert_metadata_keys(metrics)


# ── SINE 残差判据（plan.md:81 的 RMS 口径）────────────────────────────


def _oracle_sine_with_harmonic(harmonic_ratio: float) -> Metrics:
    """构造“基波 + 指定比例二次谐波”的 SINE 结果并交给 analyzer 分析。

    参数说明：``harmonic_ratio`` 为二次谐波相对基波幅值的比例。基波
    频率 1.3Hz、记录 4.37s，排除首周期后有效窗口 3.6s（4.68 周期），
    满足 sin_min_cycles 门槛；基波幅值取 0.2rad、偏移 0。
    """
    time = np.arange(0.0, 4.37, 0.001)
    frequency_hz = 1.3
    amplitude_rad = 0.2
    theta = 2.0 * np.pi * frequency_hz * time
    desired = amplitude_rad * np.sin(theta)
    actual = amplitude_rad * np.sin(theta) + harmonic_ratio * amplitude_rad * np.sin(
        2.0 * theta
    )
    result = _oracle_make_result(
        time,
        desired,
        actual,
        waveform=WaveformType.SINE,
        frequency_hz=frequency_hz,
        amplitude_rad=amplitude_rad,
    )
    return _oracle_analyze(result)


def test_sine_residual_criterion_uses_rms_over_fitted_amplitude() -> None:
    """残差判据按 plan.md:81 的 RMS 口径：RMS ≤ 0.1×拟合幅值 + atol。

    独立解析预期：二次谐波与基波在整周期上正交，4.68 周期窗口的泄漏可
    忽略，故拟合残差 RMS ≈ h·A/√2（A 为基波幅值）。
      h=0.12 → 0.0849A ≤ 0.1A，两项应 valid；
      h=0.15 → 0.1061A > 0.1A，两项应 unavailable/poor_sine_fit。
    旧实现按 ||r||₂/||y−mean(y)||₂ 归一化会把 h=0.12 误判为 poor，本用例
    锁定 plan 的判据口径（0.12/√2 恰好落在旧口径 0.1005 阈值之上）。
    """
    accepted = _oracle_sine_with_harmonic(0.12)
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(accepted, name, status="valid")
    # 非整周期窗口导致极小投影泄漏：幅值比/相位不必等于 1/0，只需接近。
    assert accepted.amplitude_ratio is not None
    assert abs(accepted.amplitude_ratio - 1.0) < 0.01
    assert accepted.phase_lag_deg is not None
    assert abs(accepted.phase_lag_deg) < 1.0

    rejected = _oracle_sine_with_harmonic(0.15)
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            rejected, name, status="unavailable", reason="poor_sine_fit"
        )


# ─────────────── Review1 R2–R4：门槛秒容限 / 常量输出 / STEP 缓坡 ───────────────


def _oracle_analyze_with_config(
    result: TrackingResult, **overrides: float
) -> Metrics:
    """用默认配置逐字段覆盖后分析（仅用于门槛/容限回归测试）。"""
    config = dataclasses.replace(_default_analysis_config(), **overrides)
    return MetricsAnalyzer(config).analyze(result)


def _oracle_pure_sine_pair(
    time: np.ndarray,
    frequency_hz: float,
    *,
    gain: float = 0.5,
    phase_lag_deg: float = 60.0,
    amplitude_rad: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """解析构造无偏移正弦对：期望 A·sin(θ)，实际 A·gain·sin(θ−滞后)。"""
    theta = 2.0 * np.pi * frequency_hz * time
    desired = amplitude_rad * np.sin(theta)
    actual = amplitude_rad * gain * np.sin(
        theta - np.deg2rad(phase_lag_deg)
    )
    return desired, actual


# R2：周期/采样门槛的 time_atol_s 是“秒”容限，不得当作周期数或无量纲比值。


def test_sine_min_cycles_below_boundary_with_seconds_tolerance() -> None:
    """f=0.2、丢弃 0 周期、min_cycles=3：span×f=2.99994 比 3 少 6e-5 周期 → 不足。

    R2 冻结口径：周期门槛为 span×f ≥ min_cycles − time_atol_s×f，即
    time_atol_s 先换算成周期容限（1e-4×0.2=2e-5 周期）再比较。本例
    2.99994 < 2.99998（差 6e-5 > 2e-5，0.2Hz 下合 3e-4 秒）→ insufficient_cycles。
    """
    frequency_hz = 0.2
    time = np.linspace(0.0, 14.9997, 1501)
    desired, actual = _oracle_pure_sine_pair(time, frequency_hz)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze_with_config(
        result,
        sine_discard_cycles=0.0,
        sine_min_cycles=3.0,
        time_atol_s=1e-4,
    )

    assert metrics.analysis_window_s is None
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="insufficient_cycles"
        )


def test_sine_min_cycles_inside_boundary_with_seconds_tolerance() -> None:
    """f=0.2：span×f=2.99999 ≥ 3−2e-5 → 周期门槛放行，增益/相位可估计。"""
    frequency_hz = 0.2
    time = np.linspace(0.0, 14.99995, 1501)
    desired, actual = _oracle_pure_sine_pair(time, frequency_hz)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze_with_config(
        result,
        sine_discard_cycles=0.0,
        sine_min_cycles=3.0,
        time_atol_s=1e-4,
    )

    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )
    _oracle_assert_window(
        metrics,
        float(time[0] - time[0]),
        float(time[-1] - time[0]),
    )
    _oracle_assert_metadata_keys(metrics)


@pytest.mark.parametrize(
    ("duration_s", "expected_status"),
    [
        (1.4998, "unavailable"),  # span×f=2.9996 < 3−2e-4
        (1.49995, "valid"),  # span×f=2.9999 ≥ 3−2e-4
    ],
)
def test_sine_min_cycles_high_frequency_boundary(
    duration_s: float, expected_status: str
) -> None:
    """f=2Hz：周期门槛对高频率同样按秒容限换算（不是固定相对比例）。"""
    frequency_hz = 2.0
    time = np.linspace(0.0, duration_s, 1501)
    desired, actual = _oracle_pure_sine_pair(time, frequency_hz)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze_with_config(
        result,
        sine_discard_cycles=0.0,
        sine_min_cycles=3.0,
        time_atol_s=1e-4,
    )

    if expected_status == "unavailable":
        assert metrics.analysis_window_s is None
        for name in _FREQUENCY_METRIC_NAMES:
            _oracle_assert_metric(
                metrics,
                name,
                status="unavailable",
                reason="insufficient_cycles",
            )
        return
    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )


def test_sine_discard_window_start_includes_seconds_tolerance_sample() -> None:
    """discard/f=5.0s：4.99995s 样本落在 5−1e-4 内，必须作为窗口起点。

    如果实现误把 time_atol_s 当成周期数（5−1e-4 周期），该样本会被排除，
    窗口起点将变成 5.01s，本用例可区分两种口径。
    """
    frequency_hz = 0.2
    time = np.arange(0.0, 20.05, 0.01)
    assert time.size == 2005
    time[500] = 5.0 - 5.0e-5  # 4.99995，仅因秒容限被纳入
    desired, actual = _oracle_pure_sine_pair(time, frequency_hz)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze_with_config(
        result, sine_discard_cycles=1.0, time_atol_s=1e-4
    )

    _oracle_assert_window(
        metrics,
        float(time[500] - time[0]),
        float(time[-1] - time[0]),
    )
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="valid")


def test_sine_discard_window_start_excludes_sample_outside_tolerance() -> None:
    """4.9995s 样本超出 5−1e-4 秒容限 → 排除，窗口从下一个样本 5.01s 开始。"""
    frequency_hz = 0.2
    time = np.arange(0.0, 20.05, 0.01)
    time[500] = 5.0 - 5.0e-4  # 4.9995 < 5−1e-4 → 排除
    desired, actual = _oracle_pure_sine_pair(time, frequency_hz)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze_with_config(
        result, sine_discard_cycles=1.0, time_atol_s=1e-4
    )

    _oracle_assert_window(
        metrics,
        float(time[501] - time[0]),
        float(time[-1] - time[0]),
    )
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="valid")


@pytest.mark.parametrize(
    ("gap_s", "expected_status"),
    [
        (0.10005, "valid"),  # 0.10005 < 0.1001 秒端点门限 → 可估计
        (0.1002, "unavailable"),  # 0.1002 > 0.1001 秒端点门限 → undersampled
    ],
)
def test_sine_sampling_gap_seconds_tolerance(
    gap_s: float, expected_status: str
) -> None:
    """f=1Hz、每周期 10 点、atol=1e-4：最大间隔门限为 0.1+1e-4=0.1001 秒。

    R2 冻结口径禁止把 time_atol_s 当作无量纲相对容差：0.10005s 在 0.1001s
    （=0.1+1e-4 秒）门限内判可估计，0.1002s 超限判 undersampled。相对容差
    写法 0.1×(1+1e-4)=0.10001 与本口径不同——两种间隔都大于 0.10001，
    若误用相对容差会把 0.10005s 也判成 undersampled。
    """
    frequency_hz = 1.0
    time = np.arange(150.0) * gap_s
    desired, actual = _oracle_pure_sine_pair(time, frequency_hz)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=frequency_hz, amplitude_rad=0.2
    )
    metrics = _oracle_analyze_with_config(
        result, sine_min_samples_per_cycle=10.0, time_atol_s=1e-4
    )

    if expected_status == "unavailable":
        assert metrics.analysis_window_s is None
        for name in _FREQUENCY_METRIC_NAMES:
            _oracle_assert_metric(
                metrics, name, status="unavailable", reason="undersampled"
            )
        return
    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.5, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics, "phase_lag_deg", status="valid", expected=60.0, abs_tol=1e-6
    )
    _oracle_assert_window(
        metrics,
        float(time[10] - time[0]),
        float(time[-1] - time[0]),
    )


# R3：常量输出优先于输出残差判据；非零/异频输出不得被当成常量零增益。


def test_sine_constant_output_gain_zero_with_tiny_atol() -> None:
    """act 恒 1.0 且 atol=1e-16：输出严格常量 → 增益 0.0 valid，相位不可定义。"""
    time, desired, _ = _oracle_sine_benchmark_data()
    actual = np.ones_like(desired)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
    )
    metrics = _oracle_analyze_with_config(result, signal_atol_rad=1e-16)

    assert metrics.analysis_window_s is not None
    assert metrics.amplitude_ratio == 0.0
    assert metrics.metric_status["amplitude_ratio"] == "valid"
    assert metrics.metric_reasons["amplitude_ratio"] == ""
    _oracle_assert_metric(
        metrics,
        "phase_lag_deg",
        status="unavailable",
        reason="constant_output_phase_undefined",
    )


def test_sine_constant_output_large_offset_gain_zero() -> None:
    """act 恒 1e7：默认容限下同样是有效零增益，不被舍入误差判成 poor_sine_fit。"""
    time, desired, _ = _oracle_sine_benchmark_data()
    actual = np.full_like(desired, 1.0e7)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    assert metrics.amplitude_ratio == 0.0
    assert metrics.metric_status["amplitude_ratio"] == "valid"
    _oracle_assert_metric(
        metrics,
        "phase_lag_deg",
        status="unavailable",
        reason="constant_output_phase_undefined",
    )


def test_sine_small_nonzero_output_gain_finite() -> None:
    """act=0.05·sin(同频、滞后 0.5rad)：非零输出 → gain=0.25、相位 28.6479°。"""
    time, desired, _ = _oracle_sine_benchmark_data()
    theta = 2.0 * np.pi * 1.3 * time + 0.2
    actual = 0.05 * np.sin(theta - 0.5)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    _oracle_assert_metric(
        metrics, "amplitude_ratio", status="valid", expected=0.25, abs_tol=1e-8
    )
    _oracle_assert_metric(
        metrics,
        "phase_lag_deg",
        status="valid",
        expected=float(np.degrees(0.5)),
        abs_tol=1e-6,
    )


def test_sine_other_frequency_output_is_poor_fit_not_constant() -> None:
    """act 只含 2f 分量（非恒定）：必须判 poor_sine_fit，不得当作常量零增益。"""
    time, desired, _ = _oracle_sine_benchmark_data()
    theta = 2.0 * np.pi * 1.3 * time + 0.2
    actual = 0.5 + 0.1 * np.sin(2.0 * theta + 0.4)
    result = _oracle_make_result(
        time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
    )
    metrics = _oracle_analyze(result)

    # ptp=0.2 ≫ atol，不能走常量输出分支；目标频率拟合解释不了该输出。
    assert float(np.max(actual) - np.min(actual)) > 0.1
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="poor_sine_fit"
        )


# R4：STEP 指令“无超容限差分”时，须区分真正常量与累计漂移的缓坡。


def test_step_slow_ramp_within_atol_is_non_single_step_command() -> None:
    """每步差分 1e-10 ≤ atol 但累计漂移 1e-8 > atol → non_single_step_command。"""
    time = np.linspace(0.0, 1.0, 101)
    desired = np.linspace(0.0, 1.0e-8, 101)
    actual = np.zeros_like(desired)
    assert float(np.max(np.abs(np.diff(desired)))) < 1e-9
    assert float(np.max(np.abs(desired - desired[0]))) > 1e-9
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.0, target=1.0e-8, dt=0.01
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_window_s is None
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(
            metrics,
            name,
            status="unavailable",
            reason="non_single_step_command",
        )


def test_step_within_atol_perturbation_is_no_step() -> None:
    """指令在容限内微扰（漂移 ≤1e-9）：真正常量 → no_step。"""
    time = np.linspace(0.0, 1.0, 101)
    desired = 0.3 + 1.0e-10 * np.sin(2.0 * np.pi * 3.0 * time)
    actual = desired.copy()
    assert float(np.max(np.abs(desired - desired[0]))) <= 1e-9
    result = _oracle_make_step_result(
        time, desired, actual, initial=0.3, target=0.3, dt=0.01
    )
    metrics = _oracle_analyze(result)

    assert metrics.analysis_window_s is None
    for name in _STEP_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="no_step"
        )
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(metrics, name, status="not_applicable")


# ─────────── Review2 R3-remainder：低幅值零输出分支（残差门槛之后） ───────────


def _oracle_r3_sine_result(
    actual_amplitude_rad: float = 0.75e-9,
    harmonic_amplitude_rad: float = 0.0,
) -> TrackingResult:
    """R3：des=0.2·sin(2πft)、act=A_act·sin(2πft−0.5)（可叠加 2f 谐波）。

    低幅值输出的拟合幅值 A_act 与相位滞后 0.5rad 均由解析式手工给出，
    不调用被测拟合函数；2f 谐波用于制造输出残差超限的对照数据。
    """
    time = np.arange(0.0, 4.37, 0.001)
    theta = 2.0 * np.pi * 1.3 * time
    desired = 0.2 * np.sin(theta)
    actual = actual_amplitude_rad * np.sin(theta - 0.5)
    if harmonic_amplitude_rad != 0.0:
        actual = actual + harmonic_amplitude_rad * np.sin(2.0 * theta + 0.1)
    return _oracle_make_result(
        time, desired, actual, frequency_hz=1.3, amplitude_rad=0.2
    )


def test_sine_low_fitted_amplitude_output_is_valid_zero_gain() -> None:
    """复现 R3-remainder：ptp>atol 但拟合幅值≤atol 且残差通过 → 零增益 valid。

    计划 SINE 第 5 条：输出拟合幅值不超过 signal_atol_rad 时按零输出处理，
    相位无定义；虽然 ptp=2×0.75e-9=1.5e-9 > atol=1e-9，仍不得报 gain=3.75e-9。
    """
    actual_amplitude_rad = 0.75e-9
    result = _oracle_r3_sine_result(actual_amplitude_rad)
    metrics = _oracle_analyze(result)

    # 独立解析前提：ptp 容限外、拟合幅值容限内、残差为 0（纯净正弦）。
    assert 2.0 * actual_amplitude_rad > 1e-9
    assert actual_amplitude_rad <= 1e-9
    assert metrics.analysis_window_s is not None
    assert metrics.analysis_version == "joint_tracking_v2"
    assert metrics.analysis_method == "sine_lstsq_offset"
    assert metrics.amplitude_ratio == 0.0
    assert metrics.metric_status["amplitude_ratio"] == "valid"
    assert metrics.metric_reasons["amplitude_ratio"] == ""
    _oracle_assert_metric(
        metrics,
        "phase_lag_deg",
        status="unavailable",
        reason="constant_output_phase_undefined",
    )


def test_sine_fitted_amplitude_above_atol_recovers_gain_and_phase() -> None:
    """上侧对照：A_act=1.5e-9 > atol → 正常计算 gain=7.5e-9、phase=28.6479°。"""
    actual_amplitude_rad = 1.5e-9
    result = _oracle_r3_sine_result(actual_amplitude_rad)
    metrics = _oracle_analyze(result)

    assert actual_amplitude_rad > 1e-9
    _oracle_assert_metric(
        metrics,
        "amplitude_ratio",
        status="valid",
        expected=actual_amplitude_rad / 0.2,
        abs_tol=1e-15,
    )
    _oracle_assert_metric(
        metrics,
        "phase_lag_deg",
        status="valid",
        expected=float(np.degrees(0.5)),
        abs_tol=1e-6,
    )


def test_sine_low_amplitude_with_residual_is_poor_fit() -> None:
    """残差失败对照：A_act≤atol 但 2f 谐波使输出残差超限 → poor_sine_fit。

    语义顺序要求“输出残差门槛在低幅值零输出分支之前”，否则该例会被误判为
    零增益；谐波残差 RMS≈h/√2 由解析式独立给出，不依赖被测拟合残差。
    """
    harmonic_amplitude_rad = 1e-3
    result = _oracle_r3_sine_result(0.75e-9, harmonic_amplitude_rad)
    metrics = _oracle_analyze(result)

    # 独立解析：h/√2 ≫ fit_residual_rtol×A_act + signal_atol_rad（0.1×A_act+1e-9）。
    assert harmonic_amplitude_rad / np.sqrt(2.0) > 0.1 * 0.75e-9 + 1e-9
    for name in _FREQUENCY_METRIC_NAMES:
        _oracle_assert_metric(
            metrics, name, status="unavailable", reason="poor_sine_fit"
        )
    for name in _STEP_METRIC_NAMES:
        # SINE 波形下四项 STEP 指标固定 not_applicable，且原因必须为空字符串。
        _oracle_assert_metric(
            metrics, name, status="not_applicable", reason=""
        )
