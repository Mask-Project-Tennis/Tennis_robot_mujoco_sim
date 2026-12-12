"""R1D 轨迹重演配置模板加载与纯校验（S2 切片）。

本模块只做两件事：读取重演 YAML 模板并做**纯校验**（``load_r1d_replay_template``），
以及在连接硬件之前把“已冻结模板 + hardware 配置 + robot profile”合并成只读的
``R1DTrajectoryReplayConfig``（``build_r1d_trajectory_replay_config``）。它不 import
驱动/SDK/DDS/MuJoCo/网络/时钟，不在 import 期读文件，也不写盘。

模板纪律：

- 所有硬件相关阈值与数值在仓库模板中一律 ``null``（未冻结），注释说明模板
  不是可直接上机的默认配置；
- 模板**不得**出现控制周期字段（``control_period_s`` 等）：控制周期唯一来源
  是 ``configs/robots/r1d_hardware_*.yaml`` 的 ``timing.control_period_s``，
  构造重演配置时只从 hardware 配置派生 ``control_period_s``；
- 未知字段一律拒绝（拼写错误不得静默变成“未冻结”）；
- ``null`` 表示“本次尝试未冻结该值”，加载阶段允许；构造重演配置前由
  ``build_r1d_trajectory_replay_config`` 要求 replay/thresholds/provenance 全部冻结，
  并复用 ``validate_r1d_hardware_config(purpose="motion")`` 拒绝未达运动门槛的硬件。

失败语义：模板结构/字段/取值非法与构造前置不满足统一抛 ``ValueError``（消息含
字段名），便于 CLI 与上层装配直接给出可操作的中文原因。``OSError`` 仅来自文件
不可读（与 ``acceptance_config`` 一致）。

字段名/类型/失败语义在 S2 契约中冻结，S3 只消费同名字段。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]  # PyYAML 无类型存根，精确抑制避免新增 mypy 基线失败项

from src.real.r1d.diagnostics.acceptance_config import file_sha256
from src.real.r1d.r1d_config import R1DHardwareConfig, validate_r1d_hardware_config
from src.robot.robot_profile import RobotProfile

# 重演模板 schema 版本（与摘要 schema ``r1d_trajectory_replay_v1`` 对应）。
R1D_REPLAY_SCHEMA_VERSION = 1

# 机体侧取值域。
R1D_REPLAY_SIDES = ("left", "right")

# 模板顶层允许的键（未知键拒绝）。
_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "side",
        "joint_names",
        "replay",
        "thresholds",
        "provenance",
        "notes",
    }
)

# ``replay`` 节允许的键（顺序即契约文档顺序）。
_REPLAY_KEYS: tuple[str, ...] = (
    "speed_factor",
    "sample_period_s",
    "max_initial_deviation_rad",
    "pre_motion_duration_s",
    "stop_hold_duration_s",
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
    {
        "control_period_s",
        "control_period",
        "period_s",
        "send_period_s",
        "dt",
        "dt_s",
        "control_dt",
        "control_dt_s",
        "time_step_s",
        "timestep_s",
    }
)

# 单侧模型关节数（与 r1d_config.R1D_ARM_JOINT_COUNT 一致；本模块不 import 配置层
# 之外的新事实来源，一致性由测试断言）。
_ARM_JOINT_COUNT = 7

# 重演模板字段的“未冻结”提示语（构造前置缺失时使用）。
_UNFROZEN_HINT = "构造重演配置前必须在模板中冻结该值（G4 现场冻结）"


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """要求值为映射（YAML 节），否则抛 ``ValueError``。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"重演模板字段 {name} 必须是映射（YAML 节），实际 {value!r}")
    return value


def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: Mapping[str, Any] | frozenset[str] | tuple[str, ...], name: str
) -> None:
    """拒绝未知键，并显式拒绝控制周期类键（给出唯一来源提示）。"""
    unknown = sorted(set(mapping) - set(allowed))
    for key in unknown:
        lowered = str(key).lower()
        if key in _FORBIDDEN_PERIOD_KEYS or "control_period" in lowered:
            raise ValueError(
                f"重演模板字段 {name}.{key} 非法：控制周期唯一来源是 hardware 配置"
                "（timing.control_period_s），重演模板不得设置控制周期"
            )
    if unknown:
        raise ValueError(
            f"重演模板字段 {name} 含未知键：{', '.join(unknown)}"
            f"（允许：{', '.join(sorted(allowed))}）"
        )


def _section(
    data: Mapping[str, Any],
    name: str,
    allowed: Mapping[str, Any] | frozenset[str] | tuple[str, ...],
) -> Mapping[str, Any]:
    """读取并校验顶层子节；缺失/``null`` 视为空节。"""
    raw = data.get(name)
    if raw is None:
        return {}
    mapping = _require_mapping(raw, name)
    _reject_unknown_keys(mapping, allowed, name)
    return mapping


def _optional_number(
    value: Any, name: str, *, positive: bool = True
) -> float | None:
    """解析可空数值：``None`` 保留；其余必须是有限数且（按需）为正。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"重演模板字段 {name} 必须是数值或 null，实际 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"重演模板字段 {name} 必须是有限数值，实际 {value!r}")
    if positive and number <= 0.0:
        raise ValueError(f"重演模板字段 {name} 必须为正数，实际 {value!r}")
    return number


def _optional_text(value: Any, name: str) -> str | None:
    """解析可空非空字符串。"""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"重演模板字段 {name} 必须是非空字符串或 null")
    return value


def _optional_side(value: Any) -> str | None:
    """解析可空机体侧（left/right）。"""
    side = _optional_text(value, "side")
    if side is not None and side not in R1D_REPLAY_SIDES:
        raise ValueError(
            f"重演模板字段 side={side!r} 非法：允许 {', '.join(R1D_REPLAY_SIDES)}"
        )
    return side


def _parse_joint_names(value: Any) -> tuple[str, ...] | None:
    """解析可空模型关节名列表（7 项、唯一、非空字符串）。"""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("重演模板字段 joint_names 必须是数组或 null")
    if len(value) != _ARM_JOINT_COUNT:
        raise ValueError(
            f"重演模板字段 joint_names 必须恰好 {_ARM_JOINT_COUNT} 项，"
            f"实际 {len(value)} 项"
        )
    names: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"重演模板字段 joint_names[{index}] 必须是非空字符串"
            )
        names.append(item)
    if len(set(names)) != len(names):
        raise ValueError("重演模板字段 joint_names 不得包含重复关节名")
    return tuple(names)


def _parse_notes(value: Any) -> tuple[str, ...]:
    """解析模板说明字符串数组（``None`` 视为空）。"""
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise TypeError("重演模板字段 notes 必须是字符串数组或 null")
    notes: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise TypeError(f"重演模板字段 notes[{index}] 必须是字符串")
        notes.append(item)
    return tuple(notes)


def _optional_speed_factor(value: Any) -> float | None:
    """解析可空时间拉伸倍率：必须落在 ``(0.0, 1.0]``（>1.0 拒绝）。"""
    speed_factor = _optional_number(value, "speed_factor", positive=True)
    if speed_factor is not None and speed_factor > 1.0:
        raise ValueError(
            f"重演模板字段 speed_factor 必须在 (0.0, 1.0] 内（不得快于录制），"
            f"实际 {speed_factor!r}"
        )
    return speed_factor


@dataclass(frozen=True)
class R1DReplayTemplateConfig:
    """重演模板的纯数据视图（未与 hardware 配置/robot profile 合并前的声明）。

    全部硬件相关阈值/数值允许为 ``None``（未冻结）；``notes`` 保持模板顺序。

    Args:
        schema_version: 模板 schema 版本（必须为 1）。
        side: 机体侧（None=未冻结）。
        joint_names: 模型关节名（None=未冻结）。
        speed_factor: 时间拉伸倍率（None=未冻结）。
        sample_period_s: 轨迹采样/发送周期（秒，None=未冻结）。
        max_initial_deviation_rad: 初始对齐允许偏差（rad，None=未冻结）。
        pre_motion_duration_s: 预运动时长（秒，None=未冻结）。
        stop_hold_duration_s: 停止后保持时长（秒，None=未冻结）。
        position_reached_rad: 末帧到位容差（rad，None=未冻结）。
        tracking_error_limit_rad: 主段逐关节跟踪 RMS 上限（rad，None=未冻结）。
        stop_confirm_dq_rad_s: 停止确认速度阈值（rad/s，None=未冻结）。
        stop_latency_limit_s: 停止确认反馈延迟上限（秒，None=未冻结）。
        publish_deadline_s: 发布间隔期限（秒，None=未冻结）。
        frozen_at: 配置冻结时刻（ISO 文本，None=未冻结）。
        frozen_by: 冻结操作人/角色（None=未冻结）。
        notes: 模板说明（保持顺序）。
    """

    schema_version: int
    side: str | None
    joint_names: tuple[str, ...] | None
    speed_factor: float | None
    sample_period_s: float | None
    max_initial_deviation_rad: float | None
    pre_motion_duration_s: float | None
    stop_hold_duration_s: float | None
    position_reached_rad: float | None
    tracking_error_limit_rad: float | None
    stop_confirm_dq_rad_s: float | None
    stop_latency_limit_s: float | None
    publish_deadline_s: float | None
    frozen_at: str | None
    frozen_by: str | None
    notes: tuple[str, ...] = ()


def load_r1d_replay_template(path: Path) -> R1DReplayTemplateConfig:
    """加载并纯校验重演 YAML 模板（无 SDK/网络/写盘副作用）。

    校验内容：文件可读、YAML 可解析为映射、顶层/子节无未知键、控制周期类键
    显式拒绝、``schema_version`` 为 1、``side`` 取值域、``joint_names`` 为 7 个
    非空唯一字符串、全部数值有限且为正、``speed_factor`` 落在 ``(0.0, 1.0]``。
    ``null`` 表示未冻结，加载阶段允许——构造重演配置前由
    ``build_r1d_trajectory_replay_config`` 拒绝缺失项。

    Args:
        path: 模板 YAML 路径。

    Returns:
        模板纯数据视图。

    Raises:
        OSError: 文件无法读取。
        TypeError: 字段类型非法（如 schema_version 非整数、节不是映射）。
        ValueError: YAML 结构/字段/取值非法，或出现控制周期类键。
    """
    text = path.read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"重演模板 YAML 解析失败（{path}）：{exc}") from exc
    if raw is None:
        raise ValueError(f"重演模板为空（{path}）")
    data = _require_mapping(raw, "<root>")
    _reject_unknown_keys(data, _TOP_LEVEL_KEYS, "<root>")

    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise TypeError(
            f"重演模板字段 schema_version 必须是整数 1，实际 {schema_version!r}"
        )
    if schema_version != R1D_REPLAY_SCHEMA_VERSION:
        raise ValueError(
            f"重演模板字段 schema_version={schema_version} 不受支持："
            f"仅支持 {R1D_REPLAY_SCHEMA_VERSION}"
        )

    replay = _section(data, "replay", _REPLAY_KEYS)
    thresholds = _section(data, "thresholds", _THRESHOLD_KEYS)
    provenance = _section(data, "provenance", _PROVENANCE_KEYS)

    return R1DReplayTemplateConfig(
        schema_version=schema_version,
        side=_optional_side(data.get("side")),
        joint_names=_parse_joint_names(data.get("joint_names")),
        speed_factor=_optional_speed_factor(replay.get("speed_factor")),
        sample_period_s=_optional_number(replay.get("sample_period_s"), "sample_period_s"),
        max_initial_deviation_rad=_optional_number(
            replay.get("max_initial_deviation_rad"), "max_initial_deviation_rad"
        ),
        pre_motion_duration_s=_optional_number(
            replay.get("pre_motion_duration_s"), "pre_motion_duration_s"
        ),
        stop_hold_duration_s=_optional_number(
            replay.get("stop_hold_duration_s"), "stop_hold_duration_s"
        ),
        position_reached_rad=_optional_number(
            thresholds.get("position_reached_rad"), "position_reached_rad"
        ),
        tracking_error_limit_rad=_optional_number(
            thresholds.get("tracking_error_limit_rad"), "tracking_error_limit_rad"
        ),
        stop_confirm_dq_rad_s=_optional_number(
            thresholds.get("stop_confirm_dq_rad_s"), "stop_confirm_dq_rad_s"
        ),
        stop_latency_limit_s=_optional_number(
            thresholds.get("stop_latency_limit_s"), "stop_latency_limit_s"
        ),
        publish_deadline_s=_optional_number(
            thresholds.get("publish_deadline_s"), "publish_deadline_s"
        ),
        frozen_at=_optional_text(provenance.get("frozen_at"), "frozen_at"),
        frozen_by=_optional_text(provenance.get("frozen_by"), "frozen_by"),
        notes=_parse_notes(data.get("notes")),
    )


@dataclass(frozen=True)
class R1DTrajectoryReplayConfig:
    """已冻结的轨迹重演只读配置（连接硬件之前一次性构造）。

    该视图与 ``diagnostics.evaluation.AcceptanceConfigView`` 的属性同名同语义，
    供纯评估模块复用既有指标函数；``control_period_s`` **只**来自 hardware 配置的
    ``timing.control_period_s``，模板不拥有控制周期。

    Args:
        robot_id: 机器人标识（来自 hardware 配置）。
        control_period_s: 控制周期（秒，唯一来源 hardware 配置）。
        side: 机体侧（left/right）。
        joint_names: 模型关节名（模型序，与 profile 主动关节一致）。
        joint_signs: SDK↔模型符号（模型序；构造时必非空）。
        joint_offsets_rad: SDK↔模型零位偏移（模型序，rad）。
        publish_deadline_s: 发布间隔期限（秒）。
        tracking_error_limit_rad: 主段逐关节跟踪 RMS 上限（rad）。
        position_reached_rad: 末帧到位容差（rad）。
        stop_confirm_dq_rad_s: 停止确认速度阈值（rad/s）。
        stop_latency_limit_s: 停止确认反馈延迟上限（秒）。
        speed_factor: 时间拉伸倍率，(0.0, 1.0]。
        sample_period_s: 轨迹采样/发送周期（秒）。
        max_initial_deviation_rad: 初始对齐允许偏差（rad）。
        pre_motion_duration_s: 预运动时长（秒）。
        stop_hold_duration_s: 停止后保持时长（秒）。
        source_template_path: 模板文件路径（字符串，便于摘要 JSON 序列化）。
        source_template_sha256: 模板文件内容 SHA-256。
        source_hardware_config_path: hardware 配置路径。
        source_hardware_config_sha256: hardware 配置文件内容 SHA-256。
        frozen_at: 配置冻结时刻（ISO 文本）。
        frozen_by: 冻结操作人/角色。
    """

    robot_id: str
    control_period_s: float
    side: str
    joint_names: tuple[str, ...]
    joint_signs: tuple[float, ...] | None
    joint_offsets_rad: tuple[float, ...] | None
    publish_deadline_s: float
    tracking_error_limit_rad: float
    position_reached_rad: float
    stop_confirm_dq_rad_s: float
    stop_latency_limit_s: float
    speed_factor: float
    sample_period_s: float
    max_initial_deviation_rad: float
    pre_motion_duration_s: float
    stop_hold_duration_s: float
    source_template_path: str
    source_template_sha256: str
    source_hardware_config_path: str
    source_hardware_config_sha256: str
    frozen_at: str
    frozen_by: str


def _required_number(value: float | None, name: str) -> float:
    """要求模板字段已冻结为正有限数（构造重演配置前的前置校验）。"""
    if value is None:
        raise ValueError(f"重演模板字段 {name} 未冻结（null）：{_UNFROZEN_HINT}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"重演模板字段 {name} 必须是有限数值，实际 {value!r}")
    if number <= 0.0:
        raise ValueError(f"重演模板字段 {name} 必须为正数，实际 {value!r}")
    return number


def _required_speed_factor(value: float | None) -> float:
    """要求 ``speed_factor`` 已冻结且落在 ``(0.0, 1.0]``。"""
    speed_factor = _required_number(value, "speed_factor")
    if speed_factor > 1.0:
        raise ValueError(
            f"重演模板字段 speed_factor 必须在 (0.0, 1.0] 内（不得快于录制），"
            f"实际 {speed_factor!r}"
        )
    return speed_factor


def _required_text(value: str | None, name: str) -> str:
    """要求模板字段已冻结为非空字符串。"""
    if value is None:
        raise ValueError(f"重演模板字段 {name} 未冻结（null）：{_UNFROZEN_HINT}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"重演模板字段 {name} 必须是非空字符串，实际 {value!r}")
    return value


def _required_joint_names(value: tuple[str, ...] | None) -> tuple[str, ...]:
    """要求模板 ``joint_names`` 已冻结（7 个非空唯一字符串）。"""
    if value is None:
        raise ValueError(f"重演模板字段 joint_names 未冻结（null）：{_UNFROZEN_HINT}")
    parsed = _parse_joint_names(list(value))
    assert parsed is not None  # 非 None 输入时 _parse_joint_names 只返回 tuple
    return parsed


def _hardware_joint_calibration(
    hardware: R1DHardwareConfig, joint_names: tuple[str, ...]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """按 profile 关节顺序取出 hardware 校准的符号与零位偏移。

    ``r1d_config`` 的加载器只校验校准映射的数量/取值域，不与 profile 名称比对；
    这里按 ``profile.active_joint_names`` 逐个取值并拒绝缺失，避免错误映射静默通过。

    Raises:
        ValueError: 校准缺失或符号/偏移不合法。
    """
    calibration = hardware.calibration
    signs_map = calibration.joint_signs
    offsets_map = calibration.joint_offsets_rad
    if signs_map is None or offsets_map is None:
        raise ValueError(
            "硬件配置字段 calibration.joint_signs/joint_offsets_rad 未冻结："
            "构造重演配置前必须在 hardware 配置中冻结关节校准"
        )
    missing = [
        name
        for name in joint_names
        if name not in signs_map or name not in offsets_map
    ]
    if missing:
        raise ValueError(
            f"硬件配置 calibration 缺少关节 {missing} 的 joint_signs/joint_offsets_rad"
        )
    signs: list[float] = []
    offsets: list[float] = []
    for name in joint_names:
        sign = signs_map[name]
        offset = offsets_map[name]
        if isinstance(sign, bool) or not isinstance(sign, int) or sign not in (-1, 1):
            raise ValueError(
                f"硬件配置字段 calibration.joint_signs[{name}] 必须是 ±1 整数，"
                f"实际 {sign!r}"
            )
        if isinstance(offset, bool) or not isinstance(offset, (int, float)):
            raise TypeError(
                f"硬件配置字段 calibration.joint_offsets_rad[{name}] 必须是有限数值，"
                f"实际 {offset!r}"
            )
        offset_value = float(offset)
        if not math.isfinite(offset_value):
            raise ValueError(
                f"硬件配置字段 calibration.joint_offsets_rad[{name}] 必须是有限数值，"
                f"实际 {offset!r}"
            )
        signs.append(float(sign))
        offsets.append(offset_value)
    return tuple(signs), tuple(offsets)


def build_r1d_trajectory_replay_config(
    template: R1DReplayTemplateConfig,
    *,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
    template_path: Path | str,
    hardware_path: Path | str,
) -> R1DTrajectoryReplayConfig:
    """把冻结模板 + hardware 配置 + robot profile 合并为只读重演配置。

    这是在**连接硬件之前**执行的一次性纯校验：先要求硬件达到
    ``purpose="motion"`` 门槛（复用 ``validate_r1d_hardware_config``），再要求模板
    ``side``/``joint_names`` 与 hardware/profile 一致、replay/thresholds/provenance
    全部冻结且合法，最后记录模板与 hardware 文件的真实 SHA-256 作为来源证据。
    ``control_period_s`` 只从 ``hardware.timing.control_period_s`` 派生。

    Args:
        template: 已加载的重演模板视图。
        hardware: 已加载的 R1D hardware 配置。
        profile: 对应机体的 robot profile。
        template_path: 模板文件路径（用于记录来源哈希）。
        hardware_path: hardware 配置文件路径（用于记录来源哈希）。

    Returns:
        只读重演配置。

    Raises:
        ValueError: 硬件未达运动门槛、模板字段未冻结/非法、side/joint_names 不一致，
            或来源文件不可读/不可哈希。
        OSError: 来源文件无法读取（``file_sha256`` 透传）。
    """
    if not isinstance(template, R1DReplayTemplateConfig):
        raise ValueError(  # noqa: TRY004 - 接口契约：构造重演配置失败统一 ValueError
            f"build_r1d_trajectory_replay_config 需要 R1DReplayTemplateConfig，"
            f"实际 {type(template).__name__}"
        )
    if template.schema_version != R1D_REPLAY_SCHEMA_VERSION:
        raise ValueError(
            f"重演模板字段 schema_version={template.schema_version} 不受支持："
            f"仅支持 {R1D_REPLAY_SCHEMA_VERSION}"
        )
    # ① 运动门槛（排除 null/provisional 硬件；异常原因文本保留）。
    try:
        validate_r1d_hardware_config(hardware, profile, purpose="motion")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"硬件配置不满足 motion 门槛（重演配置拒绝构造）：{exc}"
        ) from exc

    # ② 模板 side / joint_names 与 hardware/profile 一致。
    side = _required_text(template.side, "side")
    if side not in R1D_REPLAY_SIDES:
        raise ValueError(
            f"重演模板字段 side={side!r} 非法：允许 {', '.join(R1D_REPLAY_SIDES)}"
        )
    joint_names = _required_joint_names(template.joint_names)
    profile_joint_names = tuple(profile.active_joint_names)
    if joint_names != profile_joint_names:
        raise ValueError(
            "重演模板字段 joint_names 必须与 robot profile 的主动关节顺序完全一致："
            f"模板={list(joint_names)}，profile={list(profile_joint_names)}"
        )
    if side != hardware.side:
        raise ValueError(
            f"重演模板字段 side={side!r} 与硬件配置 side={hardware.side!r} 不一致"
        )
    calibration = _hardware_joint_calibration(hardware, joint_names)

    # ③ 控制周期只从 hardware 配置派生（模板不拥有控制周期）。
    control_period_raw = hardware.timing.control_period_s
    if (
        control_period_raw is None
        or isinstance(control_period_raw, bool)
        or not isinstance(control_period_raw, (int, float))
        or not math.isfinite(float(control_period_raw))
        or float(control_period_raw) <= 0.0
    ):
        raise ValueError(
            "硬件配置字段 timing.control_period_s 必须是正有限数"
            f"（重演控制周期唯一来源），实际 {control_period_raw!r}"
        )
    control_period_s = float(control_period_raw)

    # ④ replay / thresholds / provenance 全部冻结且合法。
    speed_factor = _required_speed_factor(template.speed_factor)
    sample_period_s = _required_number(template.sample_period_s, "sample_period_s")
    max_initial_deviation_rad = _required_number(
        template.max_initial_deviation_rad, "max_initial_deviation_rad"
    )
    pre_motion_duration_s = _required_number(
        template.pre_motion_duration_s, "pre_motion_duration_s"
    )
    stop_hold_duration_s = _required_number(
        template.stop_hold_duration_s, "stop_hold_duration_s"
    )
    position_reached_rad = _required_number(
        template.position_reached_rad, "position_reached_rad"
    )
    tracking_error_limit_rad = _required_number(
        template.tracking_error_limit_rad, "tracking_error_limit_rad"
    )
    stop_confirm_dq_rad_s = _required_number(
        template.stop_confirm_dq_rad_s, "stop_confirm_dq_rad_s"
    )
    stop_latency_limit_s = _required_number(
        template.stop_latency_limit_s, "stop_latency_limit_s"
    )
    publish_deadline_s = _required_number(
        template.publish_deadline_s, "publish_deadline_s"
    )
    frozen_at = _required_text(template.frozen_at, "frozen_at")
    frozen_by = _required_text(template.frozen_by, "frozen_by")

    # ⑤ 来源哈希（模板与 hardware 文件真实内容，供摘要追溯）。
    template_path_obj = Path(template_path)
    hardware_path_obj = Path(hardware_path)
    source_template_sha256 = file_sha256(template_path_obj)
    source_hardware_config_sha256 = file_sha256(hardware_path_obj)

    return R1DTrajectoryReplayConfig(
        robot_id=hardware.robot_id,
        control_period_s=control_period_s,
        side=side,
        joint_names=joint_names,
        joint_signs=calibration[0],
        joint_offsets_rad=calibration[1],
        publish_deadline_s=publish_deadline_s,
        tracking_error_limit_rad=tracking_error_limit_rad,
        position_reached_rad=position_reached_rad,
        stop_confirm_dq_rad_s=stop_confirm_dq_rad_s,
        stop_latency_limit_s=stop_latency_limit_s,
        speed_factor=speed_factor,
        sample_period_s=sample_period_s,
        max_initial_deviation_rad=max_initial_deviation_rad,
        pre_motion_duration_s=pre_motion_duration_s,
        stop_hold_duration_s=stop_hold_duration_s,
        source_template_path=str(template_path_obj),
        source_template_sha256=source_template_sha256,
        source_hardware_config_path=str(hardware_path_obj),
        source_hardware_config_sha256=source_hardware_config_sha256,
        frozen_at=frozen_at,
        frozen_by=frozen_by,
    )
