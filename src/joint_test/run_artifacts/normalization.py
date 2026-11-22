"""输入归一化与校验层：计划点/配置/元数据/产物声明的规范化与拒绝路径。

只做纯数据转换与类型/取值校验，不触碰文件系统、Git 或运行状态；依赖
``contracts`` 契约常量与 ``parameters``/``types`` 数据模型。
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any

from src.joint_test.run_artifacts.contracts import (
    _ANALYSIS_FIELD_NAMES,
    _METADATA_KEYS,
    _OUTPUT_OPTION_KEYS,
    _PLAN_ENTRY_KEYS,
    _RUN_MODES,
    _SAFE_NAME_PATTERN,
    _WAVEFORM_FIELDS,
    ANALYSIS_CONTRACT_VERSION,
)
from src.joint_test.run_artifacts.json_codec import _json_safe
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    WaveformConfig,
    WaveformType,
)

# ── metadata / 计划规范化 ──


def _normalize_metadata(metadata: object) -> dict[str, Any]:
    """校验并规范化 create_run 的运行级元数据。"""
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata 必须是映射，得到 {type(metadata)!r}")
    unknown = sorted(
        str(key) for key in set(metadata) - _METADATA_KEYS
    )
    if unknown:
        raise ValueError(f"metadata 含未允许的键 {unknown}")
    required_keys = (
        "mode",
        "plan",
        "output_options",
        "base_q",
        "analysis_config",
    )
    missing = [name for name in required_keys if name not in metadata]
    if missing:
        raise ValueError(f"metadata 缺少必需键 {missing}")
    mode = _require_non_empty_str(metadata["mode"], "mode")
    if mode not in _RUN_MODES:
        raise ValueError(f"mode 只能是 single/sweep/batch，得到 {mode!r}")
    plan_raw = metadata["plan"]
    if isinstance(plan_raw, (str, bytes)) or not isinstance(
        plan_raw, Sequence
    ):
        raise TypeError(f"plan 必须是计划条目序列，得到 {type(plan_raw)!r}")
    plan = [_normalize_plan_entry(item) for item in plan_raw]
    output_options = _normalize_output_options(metadata["output_options"])
    base_q = _normalize_base_q(metadata["base_q"])
    analysis_config = _normalize_analysis_config(
        metadata["analysis_config"]
    )
    analysis_version = _require_non_empty_str(
        metadata.get("analysis_version", ANALYSIS_CONTRACT_VERSION),
        "analysis_version",
    )
    batch_config_source = _normalize_batch_config_source(
        metadata.get("batch_config_source")
    )
    required_artifacts = _normalize_required_artifacts(
        metadata.get("required_artifacts", [])
    )
    return {
        "mode": mode,
        "plan": plan,
        "output_options": output_options,
        "base_q": base_q,
        "analysis_config": analysis_config,
        "analysis_version": analysis_version,
        "batch_config_source": batch_config_source,
        "required_artifacts": required_artifacts,
    }


def _normalize_plan_entry(entry: object) -> dict[str, Any]:
    """校验单个执行点计划条目。"""
    if not isinstance(entry, Mapping):
        raise TypeError(f"计划条目必须是映射，得到 {type(entry)!r}")
    unknown = sorted(str(key) for key in set(entry) - _PLAN_ENTRY_KEYS)
    if unknown:
        raise ValueError(f"计划条目含未允许的键 {unknown}")
    missing = [
        name for name in _PLAN_ENTRY_KEYS if name not in entry
    ]
    if missing:
        raise ValueError(f"计划条目缺少字段 {missing}")
    effective = _normalize_effective_config(
        entry["effective_config"], label="计划条目 effective_config"
    )
    return _make_plan_entry(
        _mapping_to_waveform_config(effective),
        _require_backend(entry["backend"]),
        entry["dt"],
        entry["speed_ratio"],
    )


def _make_plan_entry(
    config: WaveformConfig,
    backend: object,
    dt: object,
    speed_ratio: object,
) -> dict[str, Any]:
    """把有效配置与运行参数规范化为计划条目。"""
    if not isinstance(config, WaveformConfig):
        raise TypeError(f"config 必须是 WaveformConfig，得到 {type(config)!r}")
    return {
        "effective_config": _config_to_mapping(config),
        "backend": _require_backend(backend).value,
        "dt": _require_positive_float(dt, "dt"),
        "speed_ratio": _require_speed_ratio(speed_ratio),
    }


def _normalize_effective_config(
    value: object, *, label: str
) -> dict[str, Any]:
    """校验并规范化有效波形配置映射（字段与 WaveformConfig 完全一致）。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} 必须是映射，得到 {type(value)!r}")
    unknown = sorted(
        str(key) for key in set(value) - set(_WAVEFORM_FIELDS)
    )
    if unknown:
        raise ValueError(f"{label} 含未允许的字段 {unknown}")
    missing = [name for name in _WAVEFORM_FIELDS if name not in value]
    if missing:
        raise ValueError(f"{label} 缺少字段 {missing}")
    waveform = _require_waveform(value["waveform"])
    joint_idx = _require_joint_index(value["joint_idx"], f"{label}.joint_idx")
    frequency = _require_finite_float(
        value["frequency_hz"], f"{label}.frequency_hz"
    )
    amplitude = _require_finite_float(
        value["amplitude_rad"], f"{label}.amplitude_rad"
    )
    if amplitude < 0.0:
        raise ValueError(f"{label}.amplitude_rad 必须 ≥ 0，得到 {amplitude!r}")
    offset = _require_finite_float(
        value["offset_rad"], f"{label}.offset_rad"
    )
    duration = _require_positive_float(
        value["duration_s"], f"{label}.duration_s"
    )
    end_frequency = _optional_finite_float(
        value["end_frequency_hz"], f"{label}.end_frequency_hz"
    )
    step_target = _optional_finite_float(
        value["step_target_rad"], f"{label}.step_target_rad"
    )
    if waveform == WaveformType.CHIRP.value:
        if end_frequency is None or end_frequency <= 0.0:
            raise ValueError(
                f"{label} 为 CHIRP 时必须给出有限 > 0 的终频"
            )
    elif end_frequency is not None:
        raise ValueError(
            f"{label} 非 CHIRP 时 end_frequency_hz 必须为 None"
        )
    if waveform == WaveformType.STEP.value:
        if step_target is None:
            raise ValueError(f"{label} 为 STEP 时必须给出 step_target_rad")
    elif step_target is not None:
        raise ValueError(f"{label} 非 STEP 时 step_target_rad 必须为 None")
    return {
        "waveform": waveform,
        "joint_idx": joint_idx,
        "frequency_hz": frequency,
        "amplitude_rad": amplitude,
        "offset_rad": offset,
        "duration_s": duration,
        "end_frequency_hz": end_frequency,
        "step_target_rad": step_target,
    }


def _config_to_mapping(config: WaveformConfig) -> dict[str, Any]:
    """把 WaveformConfig 转为规范化有效配置映射。"""
    return _normalize_effective_config(
        {
            "waveform": config.waveform,
            "joint_idx": config.joint_idx,
            "frequency_hz": config.frequency_hz,
            "amplitude_rad": config.amplitude_rad,
            "offset_rad": config.offset_rad,
            "duration_s": config.duration_s,
            "end_frequency_hz": config.end_frequency_hz,
            "step_target_rad": config.step_target_rad,
        },
        label="WaveformConfig",
    )


def _mapping_to_waveform_config(
    effective: Mapping[str, Any],
) -> WaveformConfig:
    """把规范化有效配置映射还原为 WaveformConfig。"""
    return WaveformConfig(
        waveform=WaveformType(str(effective["waveform"])),
        joint_idx=int(effective["joint_idx"]),
        frequency_hz=float(effective["frequency_hz"]),
        amplitude_rad=float(effective["amplitude_rad"]),
        offset_rad=float(effective["offset_rad"]),
        duration_s=float(effective["duration_s"]),
        end_frequency_hz=effective["end_frequency_hz"],
        step_target_rad=effective["step_target_rad"],
    )


def _copy_plan_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """深拷贝一份计划条目（避免调用方后续修改影响清单）。"""
    return {
        "effective_config": dict(entry["effective_config"]),
        "backend": entry["backend"],
        "dt": entry["dt"],
        "speed_ratio": entry["speed_ratio"],
    }


def _copy_required_artifact(entry: Mapping[str, Any]) -> dict[str, Any]:
    """拷贝必需汇总产物声明。"""
    return {"name": entry["name"], "sweep_index": entry["sweep_index"]}


def _require_plan_match(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    point_index: int,
) -> None:
    """核对 allocate_point 实际参数与预声明计划一致。"""
    expected_cfg = expected["effective_config"]
    actual_cfg = actual["effective_config"]
    if expected_cfg != actual_cfg:
        diffs = [
            name
            for name in _WAVEFORM_FIELDS
            if expected_cfg[name] != actual_cfg[name]
        ]
        raise ValueError(
            f"第 {point_index} 个点的有效配置与声明计划不一致（差异字段 "
            f"{diffs}），拒绝在未声明配置上运动"
        )
    for name in ("backend", "dt", "speed_ratio"):
        if expected[name] != actual[name]:
            raise ValueError(
                f"第 {point_index} 个点的 {name} 与声明计划不一致："
                f"声明 {expected[name]!r}，实际 {actual[name]!r}"
            )


# ── 输出选项 / 分析配置 / 批量来源 ──


def _normalize_output_options(value: object) -> dict[str, bool]:
    """校验运行级有效输出选项（五项开关完整且为 bool）。"""
    if not isinstance(value, Mapping):
        raise TypeError(
            f"output_options 必须是映射，得到 {type(value)!r}"
        )
    unknown = sorted(
        str(key) for key in set(value) - set(_OUTPUT_OPTION_KEYS)
    )
    if unknown:
        raise ValueError(f"output_options 含未允许的键 {unknown}")
    result: dict[str, bool] = {}
    for name in _OUTPUT_OPTION_KEYS:
        if name not in value:
            raise ValueError(f"output_options 缺少键 {name!r}")
        option = value[name]
        if not isinstance(option, bool):
            raise TypeError(
                f"output_options[{name!r}] 必须是 bool，得到 {option!r}"
            )
        result[name] = option
    return result


def _normalize_analysis_config(value: object) -> dict[str, Any]:
    """用 J2a AnalysisConfig 校验分析配置并导出规范化映射。"""
    if not isinstance(value, Mapping):
        raise TypeError(
            f"analysis_config 必须是映射，得到 {type(value)!r}"
        )
    unknown = sorted(
        str(key) for key in set(value) - set(_ANALYSIS_FIELD_NAMES)
    )
    if unknown:
        raise ValueError(f"analysis_config 含未知字段 {unknown}")
    missing = [name for name in _ANALYSIS_FIELD_NAMES if name not in value]
    if missing:
        raise ValueError(f"analysis_config 缺少字段 {missing}")
    kwargs = {
        name: value[name] for name in _ANALYSIS_FIELD_NAMES
    }
    try:
        analysis_config = AnalysisConfig(**kwargs)
    except TypeError as exc:
        raise ValueError(
            f"analysis_config 字段与 J2a AnalysisConfig 不匹配: {exc}"
        ) from exc
    return {
        name: getattr(analysis_config, name)
        for name in _ANALYSIS_FIELD_NAMES
    }


def _normalize_batch_config_source(
    value: object,
) -> dict[str, Any] | None:
    """校验批量配置来源与显式覆盖（可选）。"""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(
            f"batch_config_source 必须是映射或 None，得到 {type(value)!r}"
        )
    allowed = {"path", "overrides"}
    unknown = sorted(str(key) for key in set(value) - allowed)
    if unknown:
        raise ValueError(f"batch_config_source 含未允许的键 {unknown}")
    path_value = value.get("path")
    if path_value is not None:
        path_value = _require_non_empty_str(
            path_value, "batch_config_source.path"
        )
    overrides = value.get("overrides")
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping):
        raise TypeError(
            "batch_config_source.overrides 必须是映射，"
            f"得到 {type(overrides)!r}"
        )
    try:
        safe_overrides = _json_safe(dict(overrides))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"batch_config_source.overrides 必须是 JSON 可序列化映射: {exc}"
        ) from exc
    return {"path": path_value, "overrides": safe_overrides}


def _normalize_required_artifacts(value: object) -> list[dict[str, Any]]:
    """校验已启用汇总产物声明。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            f"required_artifacts 必须是序列，得到 {type(value)!r}"
        )
    result: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(
                f"required_artifacts[{index}] 必须是映射，"
                f"得到 {type(item)!r}"
            )
        unknown = sorted(
            str(key) for key in set(item) - {"name", "sweep_index"}
        )
        if unknown:
            raise ValueError(
                f"required_artifacts[{index}] 含未允许的键 {unknown}"
            )
        name = item.get("name")
        if not isinstance(name, str) or not _SAFE_NAME_PATTERN.fullmatch(
            name
        ):
            raise ValueError(
                f"required_artifacts[{index}].name 必须是单级安全名称，"
                f"得到 {name!r}"
            )
        sweep_index = item.get("sweep_index")
        if sweep_index is not None:
            if (
                isinstance(sweep_index, bool)
                or not isinstance(sweep_index, Integral)
            ):
                raise ValueError(
                    f"required_artifacts[{index}].sweep_index 必须是整数或 "
                    f"None，得到 {sweep_index!r}"
                )
            sweep_index = int(sweep_index)
            if sweep_index < 1:
                raise ValueError(
                    f"required_artifacts[{index}].sweep_index 必须 ≥ 1，"
                    f"得到 {sweep_index!r}"
                )
        result.append({"name": name, "sweep_index": sweep_index})
    return result


def _normalize_base_q(value: object) -> list[float]:
    """校验基础关节角为长度 6 的有限序列。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"base_q 必须是长度为 6 的序列，得到 {type(value)!r}")
    if len(value) != 6:
        raise ValueError(f"base_q 长度必须为 6，得到 {len(value)}")
    return [
        _require_finite_float(item, f"base_q[{index}]")
        for index, item in enumerate(value)
    ]


# ── 指标与文件索引 ──


def _copy_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """深拷贝内存清单，用于"先改候选、写盘成功再提交"的状态迁移。"""
    return copy.deepcopy(dict(manifest))


def _require_metrics_match(
    effective_config: Mapping[str, Any], metrics: object
) -> None:
    """校验 Metrics 的波形与目标关节和点有效配置一致。"""
    if not isinstance(metrics, Metrics):
        raise TypeError(f"metrics 必须是 Metrics，得到 {type(metrics)!r}")
    waveform = effective_config["waveform"]
    if metrics.waveform.value != waveform:
        raise ValueError(
            "metrics.waveform 与点有效配置不一致："
            f"{metrics.waveform.value!r} != {waveform!r}"
        )
    joint_idx = effective_config["joint_idx"]
    if metrics.target_joint != joint_idx:
        raise ValueError(
            "metrics.target_joint 与点有效配置不一致："
            f"{metrics.target_joint!r} != {joint_idx!r}"
        )


# ── 基础类型校验 ──


def _require_non_empty_str(value: object, field_name: str) -> str:
    """校验非空字符串。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 必须是非空字符串，得到 {value!r}")
    return value


def _require_finite_float(value: object, field_name: str) -> float:
    """校验非 bool 有限实数并返回 Python float。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} 必须是实数，得到 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} 必须是有限实数，得到 {value!r}")
    return result


def _require_positive_float(value: object, field_name: str) -> float:
    """校验有限正实数。"""
    result = _require_finite_float(value, field_name)
    if result <= 0.0:
        raise ValueError(f"{field_name} 必须是有限正数，得到 {result!r}")
    return result


def _optional_finite_float(
    value: object, field_name: str
) -> float | None:
    """校验可选有限实数（None 保持 None）。"""
    if value is None:
        return None
    return _require_finite_float(value, field_name)


def _require_speed_ratio(value: object) -> float:
    """校验速度比例在 (0, 1.0]。"""
    result = _require_finite_float(value, "speed_ratio")
    if not 0.0 < result <= 1.0:
        raise ValueError(
            f"speed_ratio 必须在 (0, 1.0]，得到 {result!r}"
        )
    return result


def _require_joint_index(value: object, field_name: str) -> int:
    """校验关节索引为 0–5 的非 bool 整数。"""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{field_name} 必须是整数，得到 {value!r}")
    result = int(value)
    if not 0 <= result <= 5:
        raise ValueError(f"{field_name} 必须在 0–5 内，得到 {result!r}")
    return result


def _require_waveform(value: object) -> str:
    """校验波形为 WaveformType 或其字符串值，统一返回字符串值。"""
    if isinstance(value, WaveformType):
        return value.value
    if isinstance(value, str):
        try:
            return WaveformType(value).value
        except ValueError as exc:
            raise ValueError(f"未知波形类型: {value!r}") from exc
    raise ValueError(f"波形必须是 WaveformType 或字符串，得到 {value!r}")


def _require_backend(value: object) -> BackendType:
    """校验后端为 BackendType 或其字符串值。"""
    if isinstance(value, BackendType):
        return value
    if isinstance(value, str):
        try:
            return BackendType(value)
        except ValueError as exc:
            raise ValueError(f"未知后端类型: {value!r}") from exc
    raise ValueError(
        f"backend 必须是 BackendType 或字符串，得到 {value!r}"
    )