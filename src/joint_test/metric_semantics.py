"""指标共同语义（不依赖 matplotlib 的纯逻辑层）。

本模块是 J2a 指标有效性规则的唯一事实来源，供绘图（``plotter``）、
``analyzer`` 与实验脚本共同复用，避免消费者从绘图模块反向获取语义：

- ``describe_metric``：逐指标（显示值, 状态, 原因）判定；
- ``analysis_metadata`` / ``sweep_timebase`` / ``sweep_analysis_versions``：
  分析版本与时间基准提取；
- ``sweep_metric_array``：把扫频聚合数组按逐点 ``individual_metrics``
  遮罩为 NaN；
- ``metric_text``：CSV 单元格文本格式化。

依赖方向：``types ← metric_semantics ← analyzer/消费者/plotter``。本模块只依赖
标准库与 NumPy，不导入 matplotlib、``plotter``、``analyzer``、``experiment``
或 ``scripts``。公共入口在 ``plotter`` 中保持同一对象重导出（旧路径兼容）。
"""
from __future__ import annotations

import logging

import numpy as np

from src.joint_test.types import (
    Metrics,
    SweepResult,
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


def sweep_analysis_versions(sweep: SweepResult) -> tuple[str, ...]:
    """提取一次扫频内出现过的分析版本（以逐点指标为事实来源）。

    Args:
        sweep: 扫频结果。

    Returns:
        去重并按字典序排序的版本标签元组；逐点指标缺失时返回
        ``(LEGACY_UNSPECIFIED,)``，表示来源未标注。
    """
    metrics_list = list(sweep.individual_metrics or [])
    if not metrics_list:
        return (LEGACY_UNSPECIFIED,)
    return tuple(sorted({analysis_metadata(metric)[0] for metric in metrics_list}))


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
