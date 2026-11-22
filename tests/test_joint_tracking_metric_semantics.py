"""``src.joint_test.metric_semantics`` 纯语义层测试（PT-R6-04）。

覆盖：
- 旧路径（``plotter``）与新模块的函数/常量是同一对象（兼容 facade 不复制实现）；
- describe_metric 的行为矩阵（legacy / v2 valid 零值 / None / NaN / 缺状态 /
  非 valid 携带原值 / 未知版本 / 未知状态）；
- sweep_analysis_versions 对纯 v2、纯 legacy、混合、空逐点信息与未知版本的输出；
- 模块依赖方向：metric_semantics 不导入绘图/执行层，analyzer 不导入 plotter。
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import src.joint_test.analyzer as analyzer_module
import src.joint_test.plotter as plotter_module
from src.joint_test import metric_semantics
from src.joint_test.metric_semantics import (
    LEGACY_UNSPECIFIED,
    METRIC_NAMES,
    REASON_INCONSISTENT,
    STATUS_NOT_APPLICABLE,
    STATUS_UNAVAILABLE,
    STATUS_VALID,
    analysis_metadata,
    describe_metric,
    metric_text,
    sweep_analysis_versions,
    sweep_metric_array,
    sweep_timebase,
)
from src.joint_test.types import Metrics, SweepResult, WaveformType

ANALYSIS_VERSION_V2 = "joint_tracking_v2"


def _metrics(**overrides: object) -> Metrics:
    """构造一个默认有效的基础 Metrics，并按需覆盖字段。"""
    base: dict[str, object] = {
        "waveform": WaveformType.SINE,
        "target_joint": 2,
        "rmse_rad": 0.01,
        "max_error_rad": 0.02,
        "mean_error_rad": 0.001,
    }
    base.update(overrides)
    return Metrics(**base)  # type: ignore[arg-type]


def _v2_metric(metric_name: str, value: float | None, **overrides: object) -> Metrics:
    """构造一个 v2 指标，默认 status=valid、reason 为空串。"""
    base: dict[str, object] = {
        metric_name: value,
        "analysis_version": ANALYSIS_VERSION_V2,
        "analysis_method": "sine_lstsq_offset",
        "analysis_timebase": "simulation_time",
        "metric_status": {metric_name: STATUS_VALID},
        "metric_reasons": {metric_name: ""},
    }
    base.update(overrides)
    return _metrics(**base)


def _sweep(metrics_list: list[Metrics]) -> SweepResult:
    """构造与逐点指标等长的扫频结果。"""
    count = len(metrics_list)
    return SweepResult(
        joint_idx=2,
        waveform=WaveformType.SINE,
        amplitude_rad=0.01,
        frequencies_hz=np.linspace(0.1, 1.0, count) if count else np.array([]),
        amplitude_ratios=np.full(count, 0.5),
        phase_lags_deg=np.full(count, 10.0),
        rmses_rad=np.full(count, 0.01),
        individual_metrics=list(metrics_list),
    )


@pytest.mark.parametrize(
    "name",
    [
        "LEGACY_UNSPECIFIED",
        "STATUS_VALID",
        "STATUS_UNAVAILABLE",
        "STATUS_NOT_APPLICABLE",
        "REASON_INCONSISTENT",
        "METRIC_NAMES",
    ],
)
def test_plotter_reexports_same_constants(name: str) -> None:
    """plotter 旧路径常量与新模块是同一对象/等值。"""
    assert getattr(plotter_module, name) is getattr(metric_semantics, name)


@pytest.mark.parametrize(
    "name",
    [
        "describe_metric",
        "metric_text",
        "analysis_metadata",
        "sweep_timebase",
        "sweep_analysis_versions",
        "sweep_metric_array",
    ],
)
def test_plotter_reexports_same_functions(name: str) -> None:
    """plotter 旧路径函数与新模块是同一对象（禁止第二份实现）。"""
    assert getattr(plotter_module, name) is getattr(metric_semantics, name)


def test_describe_metric_legacy_finite_and_missing() -> None:
    """legacy 有限旧值可显示并标注来源；缺失/NaN 标 unavailable。"""
    assert describe_metric(_metrics(amplitude_ratio=0.5), "amplitude_ratio") == (
        0.5,
        LEGACY_UNSPECIFIED,
        LEGACY_UNSPECIFIED,
    )
    assert describe_metric(
        _metrics(amplitude_ratio=float("nan")), "amplitude_ratio"
    ) == (None, STATUS_UNAVAILABLE, LEGACY_UNSPECIFIED)
    assert describe_metric(_metrics(), "amplitude_ratio") == (
        None,
        STATUS_UNAVAILABLE,
        LEGACY_UNSPECIFIED,
    )


def test_describe_metric_v2_valid_zero_preserved() -> None:
    """v2 valid 的真实 0 值必须保留为 0.0，不能与 None 混淆。"""
    metrics = _v2_metric("amplitude_ratio", 0.0)
    assert describe_metric(metrics, "amplitude_ratio") == (0.0, STATUS_VALID, "")


@pytest.mark.parametrize(
    "metrics",
    [
        # valid 但原值为 None / NaN
        _v2_metric("amplitude_ratio", None),
        _v2_metric("amplitude_ratio", float("nan")),
        # 缺状态键
        _v2_metric("amplitude_ratio", 0.5, metric_status={}, metric_reasons={}),
        # 未知状态
        _v2_metric(
            "amplitude_ratio",
            0.5,
            metric_status={"amplitude_ratio": "weird"},
            metric_reasons={"amplitude_ratio": ""},
        ),
        # valid 但原因非空
        _v2_metric(
            "amplitude_ratio",
            0.5,
            metric_status={"amplitude_ratio": STATUS_VALID},
            metric_reasons={"amplitude_ratio": "poor_sine_fit"},
        ),
        # 非 valid 却携带原值
        _v2_metric(
            "amplitude_ratio",
            0.5,
            metric_status={"amplitude_ratio": STATUS_UNAVAILABLE},
            metric_reasons={"amplitude_ratio": "poor_sine_fit"},
        ),
    ],
)
def test_describe_metric_v2_inconsistent_masks_to_unavailable(
    metrics: Metrics,
) -> None:
    """v2 元数据与数值冲突时保守遮罩为 unavailable 并保留原因。"""
    value, status, reason = describe_metric(metrics, "amplitude_ratio")
    assert value is None
    assert status == STATUS_UNAVAILABLE
    assert reason in (
        REASON_INCONSISTENT,
        "poor_sine_fit",
    )


def test_describe_metric_v2_not_applicable_is_legal() -> None:
    """not_applicable + None + 空串是合法组合，原样透传。"""
    metrics = _v2_metric(
        "amplitude_ratio",
        None,
        metric_status={"amplitude_ratio": STATUS_NOT_APPLICABLE},
        metric_reasons={"amplitude_ratio": ""},
    )
    assert describe_metric(metrics, "amplitude_ratio") == (
        None,
        STATUS_NOT_APPLICABLE,
        "",
    )


def test_describe_metric_unknown_version_uses_strict_v2_rules() -> None:
    """未知版本不做 legacy 兜底，仍按 v2 严格规则判定。"""
    metrics = _v2_metric(
        "amplitude_ratio",
        0.5,
        analysis_version="joint_tracking_v99",
    )
    assert describe_metric(metrics, "amplitude_ratio") == (0.5, STATUS_VALID, "")
    masked = _v2_metric(
        "amplitude_ratio",
        None,
        analysis_version="joint_tracking_v99",
    )
    assert describe_metric(masked, "amplitude_ratio")[1] == STATUS_UNAVAILABLE


def test_analysis_metadata_and_metric_text_defaults() -> None:
    """旧数据元数据回退安全默认；metric_text 区分 None 与 0。"""
    assert analysis_metadata(_metrics()) == (
        LEGACY_UNSPECIFIED,
        LEGACY_UNSPECIFIED,
        "unspecified",
    )
    assert metric_text(None, 3) == ""
    assert metric_text(0.0, 3) == "0.000"


def test_sweep_analysis_versions_cases() -> None:
    """纯 v2/纯 legacy/混合/空/未知版本的去重排序输出。"""
    legacy = _metrics(amplitude_ratio=0.4)
    v2 = _v2_metric("amplitude_ratio", 0.5)
    unknown = _v2_metric(
        "amplitude_ratio", 0.6, analysis_version="joint_tracking_v99"
    )
    assert sweep_analysis_versions(_sweep([v2, v2])) == (ANALYSIS_VERSION_V2,)
    assert sweep_analysis_versions(_sweep([legacy])) == (LEGACY_UNSPECIFIED,)
    assert sweep_analysis_versions(_sweep([])) == (LEGACY_UNSPECIFIED,)
    mixed = sweep_analysis_versions(_sweep([v2, legacy, unknown]))
    assert mixed == tuple(sorted([ANALYSIS_VERSION_V2, LEGACY_UNSPECIFIED, "joint_tracking_v99"]))


def test_sweep_semantics_do_not_write_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """来源函数为纯计算：调用前后不产生任何文件。"""
    monkeypatch.chdir(tmp_path)
    v2 = _v2_metric("amplitude_ratio", 0.5)
    sweep = _sweep([v2, _metrics(amplitude_ratio=0.4)])
    describe_metric(v2, "amplitude_ratio")
    analysis_metadata(v2)
    sweep_timebase(sweep)
    sweep_analysis_versions(sweep)
    sweep_metric_array(sweep, "amplitude_ratio")
    assert list(tmp_path.iterdir()) == []


def test_sweep_metric_array_masks_missing_to_nan() -> None:
    """逐点缺失遮罩为 NaN；长度不一致保守全遮罩并告警。"""
    metrics = [
        _v2_metric("amplitude_ratio", 0.5),
        _v2_metric(
            "amplitude_ratio",
            None,
            metric_status={"amplitude_ratio": STATUS_UNAVAILABLE},
            metric_reasons={"amplitude_ratio": "poor_sine_fit"},
        ),
    ]
    sweep = _sweep(metrics)
    values = sweep_metric_array(sweep, "amplitude_ratio")
    assert values[0] == pytest.approx(0.5)
    assert np.isnan(values[1])

    mismatched = _sweep(metrics)
    mismatched.amplitude_ratios = np.array([0.5])
    masked = sweep_metric_array(mismatched, "amplitude_ratio")
    assert masked.shape == (1,)
    assert np.isnan(masked).all()


def _imported_module_roots(path: Path) -> set[str]:
    """用 AST 收集模块内所有 import 的模块名（含函数内 import）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def test_metric_semantics_dependency_direction() -> None:
    """metric_semantics 不依赖 matplotlib/plotter/analyzer/experiment/scripts。"""
    modules = _imported_module_roots(Path(metric_semantics.__file__))
    forbidden_prefixes = (
        "matplotlib",
        "src.joint_test.plotter",
        "src.joint_test.analyzer",
        "src.joint_test.experiment",
        "scripts",
    )
    for module in modules:
        assert not module.startswith(forbidden_prefixes), f"非法依赖: {module}"
    # 只依赖标准库/NumPy/types
    allowed = {"__future__", "logging", "numpy", "src.joint_test.types"}
    assert modules <= allowed, f"意外依赖: {sorted(modules - allowed)}"


def test_analyzer_does_not_import_plotter() -> None:
    """analyzer 只依赖 metric_semantics，不反向导入绘图模块。"""
    modules = _imported_module_roots(Path(analyzer_module.__file__))
    assert not any(module.startswith("src.joint_test.plotter") for module in modules)
    assert "src.joint_test.metric_semantics" in modules
    # 常量复用：analyzer 的私有指标名与公共契约一致
    assert analyzer_module._METRIC_NAMES is METRIC_NAMES
