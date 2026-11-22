"""元数据构造层：计划点、运行级元数据与指标 JSON 载荷的纯数据构造。

不创建目录、不读取 Git/模型、不写盘；供 facade 与 ``context`` 复用。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from numbers import Integral
from typing import Any

import numpy as np

from src.joint_test.run_artifacts.contracts import (
    _ALL_JOINTS_BODE_ARTIFACT_NAME,
    _BANDWIDTH_SUMMARY_ARTIFACT_NAME,
    _BODE_ARTIFACT_NAME,
    _RESULTS_CSV_ARTIFACT_NAME,
    _RUN_MODES,
)
from src.joint_test.run_artifacts.normalization import (
    _make_plan_entry,
    _normalize_analysis_config,
    _normalize_base_q,
    _normalize_batch_config_source,
    _normalize_output_options,
    _normalize_plan_entry,
    _normalize_required_artifacts,
    _require_non_empty_str,
)
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    WaveformConfig,
)

# ── 公开工具函数 ──


def build_point_plan_entry(
    config: WaveformConfig,
    backend: BackendType,
    dt: float,
    speed_ratio: float,
) -> dict[str, Any]:
    """构造与 :func:`create_run` 计划声明一致的条目。

    调用方应在首次运动前用同一有效配置构造完整计划；``allocate_point`` 会
    逐项核对，保证运行中记录的配置不漂移。

    Args:
        config: 已由 J1 解析的波形配置。
        backend: 执行后端。
        dt: 实际控制周期（秒）。
        speed_ratio: 实际速度比例。

    Returns:
        可直接放入 ``metadata["plan"]`` 的字典。

    Raises:
        ValueError: 配置/后端/dt/speed_ratio 非法。
    """
    return _make_plan_entry(config, backend, dt, speed_ratio)


def build_run_metadata(
    *,
    mode: str,
    plan: Sequence[Mapping[str, Any]],
    output_options: Mapping[str, bool],
    base_q: Sequence[float] | np.ndarray,
    analysis_config: AnalysisConfig | Mapping[str, Any],
    sweep_point_counts: Sequence[int] = (),
    batch_config_source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 :func:`create_run` 需要的运行级元数据（三处入口共用的单点实现）。

    本函数是纯构造：不创建目录、不查询 Git、不加载模型、不读取实际产物；
    只按 ``create_run`` 相同的口径规范化 plan/输出开关/base_q/分析配置，并按
    运行模式推导 ``required_artifacts``。``experiment.py``、单点 CLI 与批量
    入口必须共用本函数，不允许各自维护第二份必需产物声明（M01/R6-12）。

    必需产物规则：

    - ``single``：无汇总产物要求（空列表）。
    - ``sweep``：``save_png=True`` 且本轮点数 > 0 时要求该 sweep 的 ``bode``。
    - ``batch``：始终要求 ``results_csv``；启用 PNG 时要求 ``all_joints_bode``
      与 ``bandwidth_summary`` 两张汇总图；启用 PNG 且某 sweep 有点时再要求该
      sweep 的 ``bode``。``sweep_point_counts`` 按计划中 sweep 的顺序给出
      （0 点 sweep 不产生 Bode）；其和小于计划点数时，剩余点按独立单点计划
      处理，不要求 Bode。

    Args:
        mode: ``single`` / ``sweep`` / ``batch``。
        plan: ``build_point_plan_entry`` 条目序列，顺序即执行顺序。
        output_options: 五项保存/打印开关的完整布尔映射。
        base_q: 形状 (6,) 的有限基础关节角（接受 ndarray 或序列）。
        analysis_config: 分析器配置对象或其映射。
        sweep_point_counts: 各 sweep 的点数（batch 非空计划必填）。
        batch_config_source: 批量配置来源与显式 CLI 覆盖；仅 batch 模式允许。

    Returns:
        可直接传给 :func:`create_run` 的 metadata 映射；字段与次序保持既有
        ``experiment._build_run_metadata`` / CLI 手工构造结果的契约一致。

    Raises:
        TypeError: 参数类型非法。
        ValueError: mode/plan/开关/点数非法，或缺少 batch 的 sweep 点数声明。
    """
    normalized_mode = _require_non_empty_str(mode, "mode")
    if normalized_mode not in _RUN_MODES:
        raise ValueError(
            f"mode 只能是 single/sweep/batch，得到 {normalized_mode!r}"
        )
    if isinstance(plan, (str, bytes)) or not isinstance(plan, Sequence):
        raise TypeError(f"plan 必须是计划条目序列，得到 {type(plan)!r}")
    plan_entries = [_normalize_plan_entry(item) for item in plan]
    normalized_options = _normalize_output_options(output_options)
    base_q_values: object
    if isinstance(base_q, np.ndarray):
        base_q_values = base_q.reshape(-1).tolist()
    else:
        base_q_values = base_q
    normalized_base_q = _normalize_base_q(base_q_values)
    analysis_mapping: object = analysis_config
    if isinstance(analysis_config, AnalysisConfig):
        analysis_mapping = asdict(analysis_config)
    normalized_analysis = _normalize_analysis_config(analysis_mapping)
    if batch_config_source is not None and not isinstance(
        batch_config_source, Mapping
    ):
        raise TypeError(
            "batch_config_source 必须是映射或 None，得到 "
            f"{type(batch_config_source)!r}"
        )
    normalized_batch_source = _normalize_batch_config_source(
        batch_config_source
    )
    if normalized_mode != "batch" and normalized_batch_source is not None:
        raise ValueError("batch_config_source 只能用于 batch 模式")

    if isinstance(sweep_point_counts, (str, bytes)) or not isinstance(
        sweep_point_counts, Sequence
    ):
        raise TypeError(
            "sweep_point_counts 必须是整数序列，得到 "
            f"{type(sweep_point_counts)!r}"
        )
    counts: list[int] = []
    for item in sweep_point_counts:
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise TypeError(
                f"sweep_point_counts 含非整数项 {type(item)!r}"
            )
        value = int(item)
        if value < 0:
            raise ValueError(f"sweep_point_counts 不允许负数，得到 {value}")
        counts.append(value)
    total_points = sum(counts)
    if total_points > len(plan_entries):
        raise ValueError(
            "sweep_point_counts 总数 "
            f"{total_points} 超过计划点数 {len(plan_entries)}"
        )
    if normalized_mode == "sweep" and not counts and plan_entries:
        # 单 sweep 运行未显式给出点数时，按整份计划属于同一 sweep 推断
        # （与 experiment.run_sweep 自建运行的历史声明一致）。
        counts = [len(plan_entries)]
    if normalized_mode == "batch" and plan_entries and not counts:
        raise ValueError(
            "batch 模式含非空计划时必须提供 sweep_point_counts，"
            "才能在运动前冻结每个 sweep 的 Bode 声明"
        )

    save_png = normalized_options["save_png"]
    required_artifacts: list[dict[str, Any]] = []
    if normalized_mode == "batch":
        required_artifacts.append(
            {"name": _RESULTS_CSV_ARTIFACT_NAME, "sweep_index": None}
        )
        if save_png:
            required_artifacts.extend(
                [
                    {
                        "name": _ALL_JOINTS_BODE_ARTIFACT_NAME,
                        "sweep_index": None,
                    },
                    {
                        "name": _BANDWIDTH_SUMMARY_ARTIFACT_NAME,
                        "sweep_index": None,
                    },
                ]
            )
            required_artifacts.extend(
                {
                    "name": _BODE_ARTIFACT_NAME,
                    "sweep_index": index + 1,
                }
                for index, count in enumerate(counts)
                if count > 0
            )
    elif normalized_mode == "sweep" and save_png and plan_entries:
        required_artifacts.append(
            {"name": _BODE_ARTIFACT_NAME, "sweep_index": 1}
        )

    metadata: dict[str, Any] = {
        "mode": normalized_mode,
        "plan": plan_entries,
        "output_options": normalized_options,
        "base_q": normalized_base_q,
        "analysis_config": normalized_analysis,
    }
    if normalized_mode == "batch":
        metadata["batch_config_source"] = normalized_batch_source
    metadata["required_artifacts"] = _normalize_required_artifacts(
        required_artifacts
    )
    return metadata


def _metrics_payload(metrics: Metrics) -> dict[str, Any]:
    """把 J2a Metrics 转为严格 JSON 指标载荷（None→null）。"""
    return {
        "waveform": metrics.waveform.value,
        "target_joint": metrics.target_joint,
        "rmse_rad": metrics.rmse_rad,
        "max_error_rad": metrics.max_error_rad,
        "mean_error_rad": metrics.mean_error_rad,
        "amplitude_ratio": metrics.amplitude_ratio,
        "phase_lag_deg": metrics.phase_lag_deg,
        "rise_time_s": metrics.rise_time_s,
        "settling_time_s": metrics.settling_time_s,
        "overshoot_pct": metrics.overshoot_pct,
        "steady_state_error_rad": metrics.steady_state_error_rad,
        "analysis_version": metrics.analysis_version,
        "analysis_method": metrics.analysis_method,
        "analysis_timebase": metrics.analysis_timebase,
        "analysis_window_s": (
            None
            if metrics.analysis_window_s is None
            else list(metrics.analysis_window_s)
        ),
        "metric_status": dict(metrics.metric_status),
        "metric_reasons": dict(metrics.metric_reasons),
    }
