"""批量关节跟踪带宽实验的配置加载与规范化。

职责边界：本模块只负责“批量运行参数”的解析与校验——
解析优先级为 **内置默认值 < 调用方默认层（``defaults``） < YAML 实验配置
< 显式 CLI 覆盖**，YAML 采用严格白名单（未知键直接报错），``overrides`` 只
包含调用方显式提供的项（``None`` 不覆盖文件值），``defaults`` 仅作为兜底
默认层、不进入来源记录。波形参数的深度校验委托 J1（``build_sweep_plan`` /
``normalize_joint_idx``，在批量脚本构建完整执行计划时执行），分析参数校验委托
J2a（``AnalysisConfig``，默认值唯一事实来源是
``configs/joint_tracking_analysis.yaml``），本模块不复制这些默认数字。

返回的规范化字典既作为批量脚本的输入，也用于在运行 ``config.json`` 中记录
批量配置来源（``experiment_config_path`` 与 ``explicit_overrides``）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, fields
from numbers import Real
from pathlib import Path
from typing import Any, Final

import yaml  # type: ignore[import-untyped]  # PyYAML 无类型存根，精确抑制避免新增 mypy 基线失败项

from src.joint_test.parameters import normalize_joint_idx
from src.joint_test.types import AnalysisConfig
from src.robot.constants import DT

# 批量配置允许的键（严格白名单；YAML 与显式覆盖出现未知键一律 ValueError）
BATCH_CONFIG_KEYS: Final[tuple[str, ...]] = (
    "backend",
    "joints",
    "frequencies_hz",
    "amplitude_rad",
    "duration_s",
    "dt",
    "speed_ratio",
    "analysis_config",
    "save_npz",
    "save_csv",
    "save_png",
    "output_root",
)
_BATCH_CONFIG_KEY_SET: Final[frozenset[str]] = frozenset(BATCH_CONFIG_KEYS)

# 批量配置支持的执行后端（真机必须走单次 CLI，不进入批量入口）
ALLOWED_BACKENDS: Final[tuple[str, ...]] = ("sim", "fake")
_ALLOWED_BACKEND_SET: Final[frozenset[str]] = frozenset(ALLOWED_BACKENDS)

# 默认值（与 configs/experiments/rm65_joint_bandwidth.yaml 保持同值）
DEFAULT_BACKEND: Final[str] = "sim"
DEFAULT_JOINTS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5)
DEFAULT_FREQUENCIES_HZ: Final[tuple[float, ...]] = (
    0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0,
)
DEFAULT_AMPLITUDE_RAD: Final[float] = 0.1
DEFAULT_DURATION_S: Final[float] = 3.0
DEFAULT_SPEED_RATIO: Final[float] = 1.0
DEFAULT_OUTPUT_ROOT: Final[Path] = Path("results/rm65_joint_bandwidth")

# 返回值中的固定键名（其余为配置项本身）
_OUTPUT_ROOT_KEY: Final[str] = "output_root"
_EXPERIMENT_CONFIG_PATH_KEY: Final[str] = "experiment_config_path"
_EXPLICIT_OVERRIDES_KEY: Final[str] = "explicit_overrides"
_OVERRIDES_ALIAS_KEY: Final[str] = "overrides"


def load_batch_config(
    path: Path | None,
    overrides: Mapping[str, Any],
    *,
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """加载并规范化批量实验配置。

    解析优先级：内置默认值 < ``defaults``（可选调用方默认层）< ``path`` 指向的
    YAML 文件 < ``overrides`` 中的显式项。``overrides`` 中值为 ``None`` 的键视为
    “未显式提供”，不覆盖文件值；``defaults`` 与 ``overrides`` 使用同一白名单
    校验（未知键抛 ``ValueError``，``None`` 跳过），但 ``defaults`` 只作为兜底
    默认层，不进入返回值的显式来源记录（``explicit_overrides``/``overrides``）。

    Args:
        path: 批量实验 YAML 配置路径；``None`` 表示只使用默认层 + 显式覆盖。
        overrides: 显式覆盖项（通常来自命令行；``argparse.SUPPRESS`` 的键不会
            出现在这里）。
        defaults: 可选调用方默认层（如旧 exp17 入口的旧默认参数集与 facade
            monkeypatch 全局）；``None`` 表示不额外提供默认层。

    Returns:
        规范化后的配置字典，包含：

        - ``backend``（``"sim"``/``"fake"``）、``joints``（``list[int]``）、
          ``frequencies_hz``（``list[float]``，保持输入顺序与重复项）、
          ``amplitude_rad``、``duration_s``、``dt``、``speed_ratio``、
          ``save_npz``、``save_csv``、``save_png``；
        - ``analysis_config``：叠加 J2a 默认值后的不可变 ``AnalysisConfig``；
        - ``output_root``：``Path`` 输出根；
        - ``experiment_config_path``：实际使用的 YAML 路径或 ``None``；
        - ``explicit_overrides``（别名 ``overrides``）：仅调用方显式覆盖记录，
          供 ``config.json`` 的 ``batch_config_source`` 使用（``defaults`` 不会
          混入）。

    Raises:
        TypeError: ``overrides`` 或 ``defaults`` 不是映射。
        ValueError: YAML 顶层结构/键非法、未知键、或任一配置值非法。
        FileNotFoundError: ``path`` 指定但文件不存在。
    """
    if not isinstance(overrides, Mapping):
        raise TypeError(
            f"overrides 必须是映射（Mapping），得到 {type(overrides).__name__}"
        )
    if defaults is not None and not isinstance(defaults, Mapping):
        raise TypeError(
            f"defaults 必须是映射（Mapping），得到 {type(defaults).__name__}"
        )

    file_values = (
        {} if path is None else _load_yaml_mapping(Path(path))
    )
    default_layer = (
        {}
        if defaults is None
        else _normalize_overrides(defaults, name="defaults")
    )
    explicit = _normalize_overrides(overrides)
    merged: dict[str, Any] = {
        **_default_values(),
        **default_layer,
        **file_values,
        **explicit,
    }

    resolved: dict[str, Any] = {
        "backend": _normalize_backend(merged["backend"]),
        "joints": _normalize_joint_sequence(merged["joints"], "joints"),
        "frequencies_hz": _normalize_frequency_sequence(
            merged["frequencies_hz"], "frequencies_hz"
        ),
        "amplitude_rad": _require_non_negative_real(
            merged["amplitude_rad"], "amplitude_rad"
        ),
        "duration_s": _require_positive_real(
            merged["duration_s"], "duration_s"
        ),
        "dt": _require_positive_real(merged["dt"], "dt"),
        "speed_ratio": _normalize_speed_ratio(merged["speed_ratio"]),
        "save_npz": _require_bool(merged["save_npz"], "save_npz"),
        "save_csv": _require_bool(merged["save_csv"], "save_csv"),
        "save_png": _require_bool(merged["save_png"], "save_png"),
        _OUTPUT_ROOT_KEY: _normalize_output_root(merged["output_root"]),
        "analysis_config": _resolve_analysis_config(merged["analysis_config"]),
        _EXPERIMENT_CONFIG_PATH_KEY: (
            None if path is None else Path(path)
        ),
        _EXPLICIT_OVERRIDES_KEY: dict(explicit),
        _OVERRIDES_ALIAS_KEY: dict(explicit),
    }
    return resolved


def _default_values() -> dict[str, Any]:
    """返回批量配置的默认值字典（每次新建，避免调用方共享可变对象）。

    Returns:
        含全部白名单键的默认值；``analysis_config`` 为空映射，表示沿用 J2a
        默认配置文件，不在此处复制任何默认数字。
    """
    return {
        "backend": DEFAULT_BACKEND,
        "joints": list(DEFAULT_JOINTS),
        "frequencies_hz": list(DEFAULT_FREQUENCIES_HZ),
        "amplitude_rad": DEFAULT_AMPLITUDE_RAD,
        "duration_s": DEFAULT_DURATION_S,
        "dt": DT,
        "speed_ratio": DEFAULT_SPEED_RATIO,
        "analysis_config": {},
        "save_npz": True,
        "save_csv": False,
        "save_png": True,
        "output_root": DEFAULT_OUTPUT_ROOT,
    }


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    """读取并校验批量实验 YAML（顶层必须是白名单映射）。

    Args:
        path: YAML 配置文件路径。

    Returns:
        顶层键值映射（空文件视为空映射）。

    Raises:
        TypeError: 顶层不是映射。
        ValueError: 存在未知键。
    """
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"批量配置 YAML 顶层必须是映射: {path}")
    unknown = sorted(
        str(key) for key in raw if key not in _BATCH_CONFIG_KEY_SET
    )
    if unknown:
        raise ValueError(
            f"批量配置 YAML 含未知键: {', '.join(unknown)}；"
            f"允许键: {', '.join(BATCH_CONFIG_KEYS)}"
        )
    return dict(raw)


def _normalize_overrides(
    overrides: Mapping[str, Any],
    *,
    name: str = "overrides",
) -> dict[str, Any]:
    """规范化覆盖/默认层映射：拒绝非字符串/未知键，跳过 ``None`` 值。

    Args:
        overrides: 待规范化的映射（显式覆盖或 ``defaults`` 默认层）。
        name: 映射名称（用于错误消息；默认 ``"overrides"``）。

    Returns:
        仅含实际生效的键值。

    Raises:
        TypeError: 键不是字符串。
        ValueError: 键不在白名单内。
    """
    explicit: dict[str, Any] = {}
    for key, value in overrides.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} 的键必须是字符串，得到 {key!r}")
        if key not in _BATCH_CONFIG_KEY_SET:
            raise ValueError(
                f"{name} 含未知键: {key}；"
                f"允许键: {', '.join(BATCH_CONFIG_KEYS)}"
            )
        if value is None:
            # 未显式提供的项（None 或 argparse.SUPPRESS）不得覆盖更低优先级
            continue
        explicit[key] = value
    return explicit


def _normalize_backend(value: Any) -> str:
    """校验并返回批量后端名称（仅 sim/fake，拒绝 real）。

    Args:
        value: 待校验的后端值。

    Returns:
        ``"sim"`` 或 ``"fake"``。

    Raises:
        TypeError: 后端不是字符串。
        ValueError: 后端不在允许范围内。
    """
    if not isinstance(value, str):
        raise TypeError(f"backend 必须是字符串，得到 {value!r}")
    if value not in _ALLOWED_BACKEND_SET:
        raise ValueError(
            f"backend 只允许 {', '.join(ALLOWED_BACKENDS)}（批量入口拒绝 "
            f"{value!r}）；真机实验请使用单次 CLI"
        )
    return value


def _normalize_joint_sequence(value: Any, name: str) -> list[int]:
    """把关节序列逐项经 J1 ``normalize_joint_idx`` 规范化。

    Args:
        value: 关节索引序列（``list``/``tuple``/``ndarray`` 等可迭代对象）。
        name: 字段名（用于错误消息）。

    Returns:
        规范化的 ``list[int]``（保持输入顺序与重复项）。

    Raises:
        ValueError: 不是可迭代序列，或含非法关节索引。
    """
    items = _as_sequence(value, name)
    return [normalize_joint_idx(item) for item in items]


def _normalize_frequency_sequence(value: Any, name: str) -> list[float]:
    """把频率序列规范化为浮点列表（保持顺序与重复项）。

    具体频率合法性（正有限、时长足够等）由 J1 ``build_sweep_plan`` 在构建
    执行计划时统一校验，本函数只做“是实数序列”这一层规范化。

    Args:
        value: 频率序列。
        name: 字段名（用于错误消息）。

    Returns:
        浮点频率列表。

    Raises:
        ValueError: 不是可迭代序列或含非实数项。
    """
    items = _as_sequence(value, name)
    frequencies: list[float] = []
    for item in items:
        frequencies.append(_require_finite_real(item, name))
    return frequencies


def _as_sequence(value: Any, name: str) -> list[Any]:
    """把输入转换为列表并拒绝字符串/映射等非序列对象。

    Args:
        value: 待转换对象。
        name: 字段名（用于错误消息）。

    Returns:
        元素列表。

    Raises:
        TypeError: 输入是字符串/字节/映射。
        ValueError: 输入不可迭代。
    """
    if isinstance(value, (str, bytes, Mapping)):
        raise TypeError(f"{name} 必须是序列，得到 {type(value).__name__}")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(
            f"{name} 必须是可迭代序列，得到 {type(value).__name__}"
        ) from exc


def _require_finite_real(value: Any, name: str) -> float:
    """校验数值为有限实数并返回浮点形式（拒绝 bool）。

    Args:
        value: 待校验值。
        name: 字段名（用于错误消息）。

    Returns:
        有限浮点数。

    Raises:
        TypeError: 不是实数。
        ValueError: 不是有限值。
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} 必须是实数，得到 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限值，得到 {number!r}")
    return number


def _require_positive_real(value: Any, name: str) -> float:
    """校验数值为有限正实数。

    Args:
        value: 待校验值。
        name: 字段名（用于错误消息）。

    Returns:
        有限正浮点数。

    Raises:
        ValueError: 不是实数、非有限或非正。
    """
    number = _require_finite_real(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} 必须 > 0，得到 {number!r}")
    return number


def _require_non_negative_real(value: Any, name: str) -> float:
    """校验数值为有限非负实数。

    Args:
        value: 待校验值。
        name: 字段名（用于错误消息）。

    Returns:
        有限非负浮点数。

    Raises:
        ValueError: 不是实数、非有限或为负。
    """
    number = _require_finite_real(value, name)
    if number < 0.0:
        raise ValueError(f"{name} 必须 ≥ 0，得到 {number!r}")
    return number


def _normalize_speed_ratio(value: Any) -> float:
    """校验速度比例落在 (0, 1.0]（与单次 CLI ``--speed`` 语义一致）。

    Args:
        value: 待校验值。

    Returns:
        有限速度比例。

    Raises:
        ValueError: 不在 (0, 1.0] 内。
    """
    number = _require_finite_real(value, "speed_ratio")
    if not 0.0 < number <= 1.0:
        raise ValueError(f"speed_ratio 必须在 (0, 1.0]，得到 {number!r}")
    return number


def _require_bool(value: Any, name: str) -> bool:
    """校验布尔开关字段。

    Args:
        value: 待校验值。
        name: 字段名（用于错误消息）。

    Returns:
        布尔值。

    Raises:
        TypeError: 不是 bool。
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} 必须是布尔值，得到 {value!r}")
    return value


def _normalize_output_root(value: Any) -> Path:
    """校验并转换输出根路径。

    Args:
        value: 输出根（字符串或 ``Path``）。

    Returns:
        ``Path`` 形式的输出根（保持相对/绝对语义，不做额外解析）。

    Raises:
        TypeError: 不是路径类型。
        ValueError: 为空字符串。
    """
    if isinstance(value, bool) or not isinstance(value, (str, Path)):
        raise TypeError(f"output_root 必须是路径字符串或 Path，得到 {value!r}")
    if isinstance(value, str) and not value.strip():
        raise ValueError("output_root 不能为空路径")
    return Path(value)


def _resolve_analysis_config(value: Any) -> AnalysisConfig:
    """叠加 J2a 默认值并重新校验分析配置。

    默认值来自 ``AnalysisConfig.from_yaml()``（唯一事实来源），YAML 中
    ``analysis_config`` 只写显式覆盖字段；合并后用 ``AnalysisConfig`` 重新构造，
    触发完整字段校验，绝不在 Python 侧复制第二套默认数字。

    Args:
        value: YAML/覆盖中的分析配置映射（空映射表示全部沿用默认值）。

    Returns:
        校验通过的不可变 ``AnalysisConfig``。

    Raises:
        TypeError: 不是映射。
        ValueError: 含未知字段或字段值非法。
    """
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise TypeError(
            f"analysis_config 必须是映射，得到 {type(value).__name__}"
        )
    valid_fields = {field.name for field in fields(AnalysisConfig)}
    explicit: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or key not in valid_fields:
            raise ValueError(f"analysis_config 含未知字段: {key!r}")
        explicit[key] = item
    merged = asdict(AnalysisConfig.from_yaml())
    merged.update(explicit)
    try:
        return AnalysisConfig(**merged)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"analysis_config 非法: {exc}") from exc
