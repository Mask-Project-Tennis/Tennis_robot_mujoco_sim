"""R1D 验收配置模板加载与纯校验（S4 切片）。

本模块只做两件事：读取验收 YAML 模板并做**纯校验**，产出
``R1DAcceptanceTemplateConfig``。它不 import 驱动/SDK/网络/时钟，不写盘，
也不读取 hardware 配置或 robot profile——控制周期与运动门槛的唯一事实
来源是现有 hardware 配置，由 ``acceptance.py`` 在构造 transport 之前把
模板与 hardware 配置合并成 ``R1DAcceptanceConfig`` 并再校验一次。

模板纪律：

- 所有硬件相关阈值与数值在仓库模板中一律 ``null``（未冻结），注释说明模板
  不是可直接上机的默认配置；
- 模板**不得**出现控制周期字段（``control_period_s`` 等）：控制周期唯一来源
  是 ``configs/robots/r1d_hardware_*.yaml`` 的 ``timing.control_period_s``；
- 未知字段一律拒绝（拼写错误不得静默变成“未冻结”）；
- ``null`` 表示“本次尝试未冻结该值”，加载阶段允许，运行前由
  ``acceptance.build_r1d_acceptance_config`` 按用例要求拒绝缺失项。

字段名/类型/失败语义在 ``reports/S4-contract.md`` 冻结，S5/S6 只消费同名字段。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]  # PyYAML 无类型存根，精确抑制避免新增 mypy 基线失败项

# 验收 schema 版本（与摘要 schema ``r1d_acceptance_v1`` 对应）。
R1D_ACCEPTANCE_SCHEMA_VERSION = 1

# 验收用例取值域（与 plan §4.2 冻结；S5/S6 逐用例实现，S4 只实现 read_only）。
R1D_ACCEPTANCE_CASES = (
    "read_only",
    "hold",
    "point_to_point",
    "stop",
    "single_joint",
    "multi_joint",
)

# 运动执行方式取值域（hold / point_to_point / wave 为 S5/S6 消费的冻结集合）。
R1D_ACCEPTANCE_MOTION_MODES = ("hold", "point_to_point", "wave")

# 用例 → 允许的 motion_mode 集合（GLM-005：显式校准 case→mode，避免
# `case: stop` + `mode: wave` 这类未实现组合被接受后假 pass；同时保留
# plan 已批准的能力：single_joint 支持连续正弦（wave）与既有升余弦 ramp
# （point_to_point）；multi_joint 只接受点对点增量 + sequential/simultaneous。
R1D_ACCEPTANCE_CASE_MOTION_MODES: dict[str, tuple[str, ...]] = {
    "read_only": (),
    "hold": ("hold",),
    "point_to_point": ("point_to_point",),
    "stop": ("hold",),
    "single_joint": ("point_to_point", "wave"),
    "multi_joint": ("point_to_point",),
}

# 机体侧取值域。
R1D_ACCEPTANCE_SIDES = ("left", "right")

# 模板顶层允许的键（未知键拒绝）。
_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "case",
        "side",
        "joint_names",
        "motion",
        "thresholds",
        "provenance",
        "notes",
    }
)

# ``motion`` 节允许的键。
_MOTION_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "duration_s",
        "sample_period_s",
        "target_rad",
        "deltas_rad",
        "amplitude_rad",
        "frequency_hz",
    }
)

# ``thresholds`` 节允许的键（顺序即契约文档顺序）。
_THRESHOLD_KEYS: tuple[str, ...] = (
    "position_reached_rad",
    "tracking_error_limit_rad",
    "stop_confirm_dq_rad_s",
    "stop_latency_limit_s",
    "publish_deadline_s",
)

# ``provenance`` 节允许的键。
_PROVENANCE_KEYS: frozenset[str] = frozenset({"frozen_at", "frozen_by"})

# 模板中禁止出现的控制周期类键（唯一来源是 hardware 配置）。
_FORBIDDEN_PERIOD_KEYS: frozenset[str] = frozenset(
    {"control_period_s", "control_period", "period_s", "send_period_s"}
)

# 单侧模型关节数（与 r1d_config.R1D_ARM_JOINT_COUNT 一致；本模块不 import
# 配置层，一致性由测试断言，避免 YAML 配置层成为纯校验模块的依赖）。
_ARM_JOINT_COUNT = 7


def file_sha256(path: Path) -> str:
    """计算文件的 SHA-256 十六进制摘要（配置来源可追溯）。

    Args:
        path: 待计算文件路径。

    Returns:
        小写十六进制摘要字符串。

    Raises:
        OSError: 文件无法读取。
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """要求值为映射（YAML 节）。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"验收模板字段 {name} 必须是映射（YAML 节）")
    return value


def _reject_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], name: str) -> None:
    """拒绝未知键，并显式拒绝控制周期类键（给出唯一来源提示）。"""
    unknown = sorted(set(mapping) - set(allowed))
    for key in unknown:
        if key in _FORBIDDEN_PERIOD_KEYS:
            raise ValueError(
                f"验收模板字段 {name}.{key} 非法：控制周期唯一来源是 hardware 配置"
                "（timing.control_period_s），验收模板不得设置控制周期"
            )
    if unknown:
        raise ValueError(
            f"验收模板字段 {name} 含未知键：{', '.join(unknown)}"
            f"（允许：{', '.join(sorted(allowed))}）"
        )


def _optional_number(value: Any, name: str, *, positive: bool) -> float | None:
    """解析可空数值：None 保留，其余必须是有限数且（按需）为正。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"验收模板字段 {name} 必须是数值或 null，实际 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"验收模板字段 {name} 必须是有限数值，实际 {value!r}")
    if positive and number <= 0.0:
        raise ValueError(f"验收模板字段 {name} 必须为正数，实际 {value!r}")
    return number


def _optional_vector(value: Any, name: str) -> tuple[float, ...] | None:
    """解析可空 7 维数值向量（模型关节顺序）。"""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"验收模板字段 {name} 必须是长度 {_ARM_JOINT_COUNT} 的数组或 null")
    if len(value) != _ARM_JOINT_COUNT:
        raise ValueError(
            f"验收模板字段 {name} 必须恰好 {_ARM_JOINT_COUNT} 项，实际 {len(value)} 项"
        )
    # 逐项解析为有限数值：整向量可为 null，但向量内部不允许出现 null
    # （向量字段的语义是“已冻结的 7 个数值”，内部 null 视为未冻结并显式拒绝）。
    entries: list[float] = []
    for index, item in enumerate(value):
        number = _optional_number(item, f"{name}[{index}]", positive=False)
        if number is None:
            raise TypeError(
                f"验收模板字段 {name}[{index}] 必须是有限数值，不允许为 null"
            )
        entries.append(number)
    return tuple(entries)


def _optional_text(value: Any, name: str) -> str | None:
    """解析可空非空字符串。"""
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"验收模板字段 {name} 必须是非空字符串或 null")
    return value


def _parse_joint_names(value: Any) -> tuple[str, ...] | None:
    """解析可空模型关节名列表（7 项、唯一、非空字符串）。"""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("验收模板字段 joint_names 必须是数组或 null")
    if len(value) != _ARM_JOINT_COUNT:
        raise ValueError(
            f"验收模板字段 joint_names 必须恰好 {_ARM_JOINT_COUNT} 项，实际 {len(value)} 项"
        )
    names: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"验收模板字段 joint_names[{index}] 必须是非空字符串"
            )
        names.append(item)
    if len(set(names)) != len(names):
        raise ValueError("验收模板字段 joint_names 不得包含重复关节名")
    return tuple(names)


@dataclass(frozen=True)
class R1DAcceptanceTemplateConfig:
    """验收模板的纯数据视图（未与 hardware 配置合并前的“本次尝试声明”）。

    全部硬件相关阈值/数值允许为 None（未冻结）；``source_path``/``source_sha256``
    记录模板来源与内容哈希，供摘要追溯。

    Args:
        source_path: 模板文件路径。
        source_sha256: 模板文件内容的 SHA-256。
        schema_version: 模板 schema 版本（必须为 1）。
        case: 验收用例名（None=未冻结）。
        side: 机体侧（None=未冻结）。
        joint_names: 模型关节名（None=未冻结）。
        motion_mode: 运动执行方式（None=未冻结/非运动用例）。
        duration_s: 用例时长（秒，None=未冻结）。
        sample_period_s: 采样周期（秒，None=未冻结）。
        target_rad: 目标位姿（模型序 7 关节，rad）。
        deltas_rad: 逐关节增量（模型序 7 关节，rad）。
        amplitude_rad: 单关节正弦幅值（rad）。
        frequency_hz: 单关节正弦频率（Hz）。
        position_reached_rad: 到位容差（rad）。
        tracking_error_limit_rad: 跟踪误差上限（rad）。
        stop_confirm_dq_rad_s: 停止确认速度阈值（rad/s）。
        stop_latency_limit_s: 停止确认延迟上限（秒）。
        publish_deadline_s: 发布间隔期限（秒）。
        frozen_at: 配置冻结时刻（ISO 文本，None=未冻结）。
        frozen_by: 冻结操作人/角色（None=未冻结）。
        notes: 模板说明（保持顺序）。
    """

    source_path: Path
    source_sha256: str
    schema_version: int
    case: str | None
    side: str | None
    joint_names: tuple[str, ...] | None
    motion_mode: str | None
    duration_s: float | None
    sample_period_s: float | None
    target_rad: tuple[float, ...] | None
    deltas_rad: tuple[float, ...] | None
    amplitude_rad: float | None
    frequency_hz: float | None
    position_reached_rad: float | None
    tracking_error_limit_rad: float | None
    stop_confirm_dq_rad_s: float | None
    stop_latency_limit_s: float | None
    publish_deadline_s: float | None
    frozen_at: str | None
    frozen_by: str | None
    notes: tuple[str, ...]


def load_r1d_acceptance_template(path: Path) -> R1DAcceptanceTemplateConfig:
    """加载并纯校验验收 YAML 模板（无 SDK/网络/写盘副作用）。

    校验内容：文件可读、YAML 可解析为映射、顶层/子节无未知键、控制周期类键
    显式拒绝、``schema_version`` 为 1、``case``/``side``/``motion.mode`` 取值域、
    关节名与向量长度、全部数值有限且（时长/周期/幅值/频率/阈值）为正、采样
    周期不超过时长。``null`` 表示未冻结，加载阶段允许——用例完整性由
    ``acceptance.build_r1d_acceptance_config`` 在构造 transport 之前拒绝。

    Args:
        path: 模板 YAML 路径。

    Returns:
        模板纯数据视图（含路径与 SHA-256）。

    Raises:
        OSError: 文件无法读取。
        ValueError: YAML 结构/字段/取值非法，或出现控制周期类键。
    """
    text = path.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"验收模板 YAML 解析失败（{path}）：{exc}") from exc
    if raw is None:
        raise ValueError(f"验收模板为空（{path}）")
    data = _require_mapping(raw, "<root>")
    _reject_unknown_keys(data, _TOP_LEVEL_KEYS, "<root>")

    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise TypeError("验收模板字段 schema_version 必须是整数")
    if schema_version != R1D_ACCEPTANCE_SCHEMA_VERSION:
        raise ValueError(
            f"验收模板 schema_version={schema_version} 不受支持："
            f"仅支持 {R1D_ACCEPTANCE_SCHEMA_VERSION}"
        )

    case = _optional_text(data.get("case"), "case")
    if case is not None and case not in R1D_ACCEPTANCE_CASES:
        raise ValueError(
            f"验收模板字段 case={case!r} 非法：允许 {', '.join(R1D_ACCEPTANCE_CASES)}"
        )
    side = _optional_text(data.get("side"), "side")
    if side is not None and side not in R1D_ACCEPTANCE_SIDES:
        raise ValueError(
            f"验收模板字段 side={side!r} 非法：允许 {', '.join(R1D_ACCEPTANCE_SIDES)}"
        )
    joint_names = _parse_joint_names(data.get("joint_names"))

    motion_raw = data.get("motion")
    motion: Mapping[str, Any] = {}
    if motion_raw is not None:
        motion = _require_mapping(motion_raw, "motion")
        _reject_unknown_keys(motion, _MOTION_KEYS, "motion")
    motion_mode = _optional_text(motion.get("mode"), "motion.mode")
    if motion_mode is not None and motion_mode not in R1D_ACCEPTANCE_MOTION_MODES:
        raise ValueError(
            f"验收模板字段 motion.mode={motion_mode!r} 非法："
            f"允许 {', '.join(R1D_ACCEPTANCE_MOTION_MODES)}"
        )
    if case is not None and motion_mode is not None:
        allowed_modes = R1D_ACCEPTANCE_CASE_MOTION_MODES[case]
        if motion_mode not in allowed_modes:
            raise ValueError(
                f"验收模板用例 {case} 不允许 motion.mode={motion_mode!r}："
                f"允许 {', '.join(allowed_modes) if allowed_modes else '（该用例不接受运动参数）'}"
            )
    duration_s = _optional_number(motion.get("duration_s"), "motion.duration_s", positive=True)
    sample_period_s = _optional_number(
        motion.get("sample_period_s"), "motion.sample_period_s", positive=True
    )
    target_rad = _optional_vector(motion.get("target_rad"), "motion.target_rad")
    deltas_rad = _optional_vector(motion.get("deltas_rad"), "motion.deltas_rad")
    amplitude_rad = _optional_number(
        motion.get("amplitude_rad"), "motion.amplitude_rad", positive=True
    )
    frequency_hz = _optional_number(
        motion.get("frequency_hz"), "motion.frequency_hz", positive=True
    )
    if (
        duration_s is not None
        and sample_period_s is not None
        and sample_period_s > duration_s
    ):
        raise ValueError(
            "验收模板字段 motion.sample_period_s 不得大于 motion.duration_s"
        )

    thresholds_raw = data.get("thresholds")
    thresholds: Mapping[str, Any] = {}
    if thresholds_raw is not None:
        thresholds = _require_mapping(thresholds_raw, "thresholds")
        _reject_unknown_keys(thresholds, frozenset(_THRESHOLD_KEYS), "thresholds")
    threshold_values = {
        key: _optional_number(thresholds.get(key), f"thresholds.{key}", positive=True)
        for key in _THRESHOLD_KEYS
    }

    provenance_raw = data.get("provenance")
    provenance: Mapping[str, Any] = {}
    if provenance_raw is not None:
        provenance = _require_mapping(provenance_raw, "provenance")
        _reject_unknown_keys(provenance, _PROVENANCE_KEYS, "provenance")
    frozen_at = _optional_text(provenance.get("frozen_at"), "provenance.frozen_at")
    frozen_by = _optional_text(provenance.get("frozen_by"), "provenance.frozen_by")

    notes_raw = data.get("notes")
    if notes_raw is None:
        notes: tuple[str, ...] = ()
    else:
        if not isinstance(notes_raw, (list, tuple)):
            raise ValueError("验收模板字段 notes 必须是字符串数组或 null")
        parsed_notes: list[str] = []
        for index, item in enumerate(notes_raw):
            if not isinstance(item, str):
                raise TypeError(
                    f"验收模板字段 notes[{index}] 必须是字符串"
                )
            parsed_notes.append(item)
        notes = tuple(parsed_notes)

    return R1DAcceptanceTemplateConfig(
        source_path=path,
        source_sha256=source_sha256,
        schema_version=schema_version,
        case=case,
        side=side,
        joint_names=joint_names,
        motion_mode=motion_mode,
        duration_s=duration_s,
        sample_period_s=sample_period_s,
        target_rad=target_rad,
        deltas_rad=deltas_rad,
        amplitude_rad=amplitude_rad,
        frequency_hz=frequency_hz,
        position_reached_rad=threshold_values["position_reached_rad"],
        tracking_error_limit_rad=threshold_values["tracking_error_limit_rad"],
        stop_confirm_dq_rad_s=threshold_values["stop_confirm_dq_rad_s"],
        stop_latency_limit_s=threshold_values["stop_latency_limit_s"],
        publish_deadline_s=threshold_values["publish_deadline_s"],
        frozen_at=frozen_at,
        frozen_by=frozen_by,
        notes=notes,
    )
