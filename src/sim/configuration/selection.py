"""V12 配置解析：机器人身份选择与 R1D 显式注册表。

从 ``src/sim/v12_config.py`` 迁入的 R1D 注册表、显式路径解析与 RM65/R1D
机器人选择。注册表在模块 import 时即需要绝对路径，因此本模块显式派生
仓库 ``configs/`` 目录（本文件位于 ``src/sim/configuration/``，向上三级为
仓库根），不依赖 CWD。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.robot.runtime_parameters import (
    RobotRuntimeParameters,
    load_runtime_parameters,
)
from src.sim.configuration.defaults import _arg, _is_explicit
from src.sim.configuration.validation import (
    _validate_ball_physics,
    _validate_overrides,
    _validate_target_metadata,
)

# 注册表需要的是仓库内 ``configs/`` 的绝对路径；显式派生而非读取 CWD。
_CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"
_R1D_TASK_CONFIG_PATH = _CONFIGS_DIR / "r1d_v12.yaml"
_R1D_RIGHT_PROFILE_PATH = _CONFIGS_DIR / "robots" / "r1d_right.yaml"




@dataclass(frozen=True)
class R1DConfigRegistry:
    """R1D 显式配置注册表条目。

    只登记“机器人描述 → runtime / 任务覆盖 / 球拍配置”的显式三元组，
    不做文件名推断。字段值均为绝对路径。

    Attributes:
        side: 侧别（``"right"`` / ``"left"``），用于校验关节名前缀。
        runtime_path: R1D V12 运行参数 YAML 路径。
        task_path: R1D V12 任务覆盖 YAML 路径。
        racket_path: 球拍配置 YAML 路径（由 T1 交付，本层只记录路径）。
    """

    side: str
    runtime_path: Path
    task_path: Path
    racket_path: Path


#: R1D 显式注册表：键为解析后的机器人描述绝对路径。
#:
#: 当前只登记右臂：右臂是 T5/T7 的验收臂；左臂尚未提供 V12 专用 runtime /
#: 球拍配置，因此不登记，必须由调用方显式传三个路径，避免“按文件名猜侧别”。
R1D_V12_REGISTRY: Mapping[Path, R1DConfigRegistry] = MappingProxyType(
    {
        _R1D_RIGHT_PROFILE_PATH.resolve(): R1DConfigRegistry(
            side="right",
            runtime_path=(
                _CONFIGS_DIR / "robots" / "r1d_v12_runtime_right.yaml"
            ).resolve(),
            task_path=_R1D_TASK_CONFIG_PATH.resolve(),
            racket_path=(
                _CONFIGS_DIR / "rackets" / "blade100_v9_reference.yaml"
            ).resolve(),
        )
    }
)

# ---------------------------------------------------------------------------
# 机器人选择：RM65 旧路径 / R1D 显式路径
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RobotSelection:
    """机器人选择结果（内部结构，不对外暴露）。"""

    robot_id: str
    ndof: int
    side: str | None
    profile: RobotProfile | None
    profile_path: Path | None
    runtime_path: Path | None
    runtime_params: RobotRuntimeParameters | None
    task_path: Path | None
    racket_path: Path | None
    task_mode: str
    overlay: dict[str, Any]
    overlay_origin: str | None
    path_sources: dict[str, str]
    # A-101/A-102：任务配置 physics 节（规范化字典；无该节为 None）
    task_physics: dict[str, Any] | None = None
    # A-004/F-007：任务配置 metadata 节（点路径 → 来源/临时性元数据）
    overlay_metadata: dict[str, Any] | None = None
    # S1/A1：显式 --task-config 叠加在注册表任务覆盖之上（低 → 高），
    # base_overlay 保存注册表基础层；显式文件层仍走 overlay/overlay_origin。
    base_overlay: dict[str, Any] = field(default_factory=dict)
    base_overlay_origin: str | None = None


def _resolve_explicit_path(raw: Any, label: str) -> Path:
    """解析并校验显式给出的文件路径（存在性检查）。"""
    path = Path(str(raw)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} 文件不存在: {path}")
    return path


def _resolve_racket_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    return _resolve_explicit_path(raw, "显式 --racket-config")


#: legacy 球拍物理五项（runtime ``scene`` 提供时即为旧圆盘唯一事实来源）。
_LEGACY_RACKET_SCENE_FIELDS: tuple[str, ...] = (
    "racket_position",
    "racket_quaternion",
    "racket_radius",
    "racket_half_thickness",
    "racket_mass",
)


def _runtime_has_complete_legacy_racket(
    runtime: RobotRuntimeParameters,
) -> bool:
    """判断显式 runtime 的 scene 是否给出完整五项 legacy 球拍物理字段。

    只有五个字段全部非 ``None`` 才算“完整旧圆盘来源”；缺任一项仍按注册表
    路径处理（fail-closed，避免只凭部分字段推测任意 runtime 球拍）。

    Args:
        runtime: 显式 ``--runtime-config`` 解析出的运行参数。

    Returns:
        五项是否全部非 ``None``。
    """
    scene = runtime.scene
    if scene is None:
        return False
    return all(
        getattr(scene, name) is not None
        for name in _LEGACY_RACKET_SCENE_FIELDS
    )


def _load_task_overlay(
    path: Path,
    profile: RobotProfile,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """加载并校验 R1D V12 任务覆盖 YAML。

    顶层允许键：``schema_version`` / ``robot_id`` / ``overrides``
    / ``physics``（球物理唯一来源）/ ``metadata``（目标区域来源元数据）。

    Args:
        path: 任务覆盖 YAML 路径。
        profile: 机器人描述（校验 robot_id）。

    Returns:
        ``(overrides, task_physics, overlay_metadata)``：已经白名单校验的
        覆盖映射；``physics`` 节规范化字典或 None；``metadata`` 规范化
        元数据映射或 None。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 顶层键未知、schema/robot_id 不匹配、physics/metadata
            结构非法。
    """
    if not path.is_file():
        raise FileNotFoundError(f"R1D V12 任务覆盖文件不存在: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"R1D V12 任务覆盖必须是映射: {path}")  # noqa: TRY004
    allowed = {"schema_version", "robot_id", "overrides", "physics", "metadata"}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise ValueError(
            f"R1D V12 任务覆盖存在未知顶层键 {sorted(unknown)}（允许 {sorted(allowed)}）"
        )
    if int(raw.get("schema_version", 0)) != 1:
        raise ValueError("R1D V12 任务覆盖 schema_version 必须为 1")
    if raw.get("robot_id") != profile.robot_id:
        raise ValueError(
            "R1D V12 任务覆盖 robot_id 与机器人描述不一致："
            f"{raw.get('robot_id')!r} != {profile.robot_id!r}"
        )
    overrides = raw.get("overrides") or {}
    physics_raw = raw.get("physics")
    task_physics = (
        None
        if physics_raw is None
        else _validate_ball_physics(physics_raw, origin=path.name)
    )
    metadata_raw = raw.get("metadata")
    overlay_metadata = (
        None
        if metadata_raw is None
        else _validate_target_metadata(metadata_raw, origin=path.name)
    )
    return (
        _validate_overrides(overrides, origin=path.name),
        task_physics,
        overlay_metadata,
    )


_R1D_FORBIDDEN_FLAGS: tuple[tuple[str, str], ...] = (
    ("limits_config", "--limits-config"),
    ("fix_joint5", "--fix-joint5"),
)


def _reject_r1d_rm65_flags(
    args: argparse.Namespace,
    explicit: frozenset[str],
) -> None:
    """R1D 明确拒绝 RM65 专属旗标（不能接受后忽略）。"""
    for dest, flag in _R1D_FORBIDDEN_FLAGS:
        if _is_explicit(args, dest, explicit):
            raise ValueError(
                f"R1D 不支持 {flag}：该旗标属于 RM65 旧路径，不能接受后忽略"
            )


def _select_robot(
    args: argparse.Namespace,
    explicit: frozenset[str],
) -> _RobotSelection:
    """解析机器人身份并确定 runtime/任务/球拍路径。"""
    robot_raw = _arg(args, "robot_config")
    runtime_raw = _arg(args, "runtime_config")
    # S1/A1：R1D 原生任务文件选择（旧 --sim-task-config 已在 S6 退休）。
    task_config_raw = _arg(args, "task_config")
    racket_raw = _arg(args, "racket_config")

    if robot_raw is None:
        if task_config_raw is not None:
            raise ValueError(
                "--task-config 必须与 --robot-config 同时提供："
                "R1D 原生任务文件不能脱离机器人描述单独使用"
            )
        if runtime_raw is not None:
            raise ValueError(
                "RM65 旧路径不接受 --runtime-config："
                "该参数只用于 R1D 显式配置"
            )
        racket_path = _resolve_racket_path(racket_raw)
        path_sources: dict[str, str] = {}
        if racket_path is not None:
            path_sources["racket_path"] = "cli:--racket-config"
        return _RobotSelection(
            robot_id="rm65",
            ndof=6,
            side=None,
            profile=None,
            profile_path=None,
            runtime_path=None,
            runtime_params=None,
            task_path=None,
            racket_path=racket_path,
            task_mode="legacy_cli",
            overlay={},
            overlay_origin=None,
            path_sources=path_sources,
        )

    profile_path = _resolve_explicit_path(robot_raw, "显式 --robot-config")
    profile = load_robot_profile(profile_path)

    if profile.robot_id == "rm65":
        if task_config_raw is not None:
            raise ValueError(
                "RM65 旧路径不接受 --task-config：R1D 原生任务文件不能用于 "
                "RM65（不能接受后忽略）"
            )
        if runtime_raw is not None:
            raise ValueError(
                "RM65 旧路径不接受 --runtime-config："
                "该参数只用于 R1D 显式配置"
            )
        if profile.ndof != 6:
            raise ValueError(
                f"rm65 机器人描述主动关节数应为 6，实际为 {profile.ndof}"
            )
        racket_path = _resolve_racket_path(racket_raw)
        path_sources = {"robot_profile_path": "cli:--robot-config"}
        if racket_path is not None:
            path_sources["racket_path"] = "cli:--racket-config"
        return _RobotSelection(
            robot_id="rm65",
            ndof=6,
            side=None,
            profile=profile,
            profile_path=profile_path,
            runtime_path=None,
            runtime_params=None,
            task_path=None,
            racket_path=racket_path,
            task_mode="legacy_cli",
            overlay={},
            overlay_origin=None,
            path_sources=path_sources,
        )

    if profile.robot_id != "unitree_r1d":
        raise ValueError(
            f"未知 robot_id={profile.robot_id!r}：当前只支持 'rm65' 与 "
            "'unitree_r1d'（R1D 需要显式注册表或显式 runtime/task 路径）"
        )

    return _select_r1d(
        profile=profile,
        profile_path=profile_path,
        runtime_raw=runtime_raw,
        task_config_raw=task_config_raw,
        racket_raw=racket_raw,
        args=args,
        explicit=explicit,
    )


def _select_r1d(
    profile: RobotProfile,
    profile_path: Path,
    runtime_raw: Any,
    task_config_raw: Any,
    racket_raw: Any,
    args: argparse.Namespace,
    explicit: frozenset[str],
) -> _RobotSelection:
    """解析 R1D 选择：显式 runtime/task 优先，其次显式注册表。"""
    if profile.ndof != 7:
        raise ValueError(
            f"unitree_r1d 机器人描述主动关节数应为 7，实际为 {profile.ndof}"
        )
    _reject_r1d_rm65_flags(args, explicit)

    registry = R1D_V12_REGISTRY.get(profile_path)
    if registry is not None:
        prefix = f"{registry.side}_"
        if not all(
            name.startswith(prefix) for name in profile.active_joint_names
        ):
            raise ValueError(
                "R1D 注册表侧别与机器人描述主动关节名前缀不一致："
                f"注册表侧别 {registry.side!r}，关节名 {profile.active_joint_names}"
            )

    path_sources: dict[str, str] = {"robot_profile_path": "cli:--robot-config"}

    # runtime：显式优先；否则取注册表；注册表未登记则留空（后续失败）
    if runtime_raw is not None:
        runtime_path = _resolve_explicit_path(runtime_raw, "显式 runtime")
        try:
            runtime_params = load_runtime_parameters(runtime_path, profile)
        except (TypeError, ValueError, FileNotFoundError) as exc:
            raise ValueError(
                "显式 runtime 校验失败：robot_id 或关节顺序与机器人描述不匹配"
                f"（{runtime_path.name}）：{exc}"
            ) from exc
        runtime_source = "cli:--runtime-config"
    elif registry is not None:
        runtime_path = registry.runtime_path
        runtime_params = None
        runtime_source = f"registry:r1d_{registry.side}"
    else:
        runtime_path = None
        runtime_params = None
        runtime_source = ""
    if runtime_source:
        path_sources["runtime_path"] = runtime_source

    # 任务：显式原生任务文件优先；否则注册表任务覆盖 → R1D overlay。
    # S6：旧固定球兼容入口（--sim-task-config / r1d_fixed_ball_compat）已退休。
    base_overlay: dict[str, Any] = {}
    base_overlay_origin: str | None = None
    if task_config_raw is not None:
        # 显式原生任务文件是最高任务层；未在该文件声明的字段仍取注册表
        # 基础层（机器人专用事实），避免“换文件即丢失 R1D 已知条件”。
        task_path = _resolve_explicit_path(
            task_config_raw, "显式 --task-config"
        )
        registry_task_physics: dict[str, Any] | None = None
        registry_metadata: dict[str, Any] | None = None
        if registry is not None:
            (
                base_overlay,
                registry_task_physics,
                registry_metadata,
            ) = _load_task_overlay(registry.task_path, profile)
            base_overlay_origin = registry.task_path.name
        (
            file_overlay,
            file_physics,
            file_metadata,
        ) = _load_task_overlay(task_path, profile)
        overlay = file_overlay
        overlay_origin = task_path.name
        # physics 节：显式文件给出即完整替换；未给出沿用注册表事实。
        task_physics = (
            file_physics
            if file_physics is not None
            else registry_task_physics
        )
        # metadata：按目标路径逐项合并，文件条目覆盖注册表条目。
        merged_metadata: dict[str, Any] = dict(registry_metadata or {})
        merged_metadata.update(file_metadata or {})
        overlay_metadata = merged_metadata or None
        path_sources["task_path"] = "cli:--task-config"
    else:
        if registry is None:
            raise ValueError(
                "该 R1D 机器人描述未在 R1D V12 注册表中登记：请显式提供 "
                "--runtime-config 与 --task-config，"
                "或使用已注册的 configs/robots/r1d_right.yaml"
            )
        task_path = registry.task_path
        overlay, task_physics, overlay_metadata = _load_task_overlay(
            task_path, profile
        )
        overlay_origin = task_path.name
        path_sources["task_path"] = f"registry:r1d_{registry.side}"
    task_mode = "r1d_overlay"

    # 原生 overlay（含显式 --task-config）同样必须有 runtime：模型/限位由
    # runtime 重建，不能在 resolve 阶段放过、留到环境构造才失败。
    if runtime_path is None:
        raise ValueError(
            "R1D 原生任务覆盖（--task-config）必须同时提供 --runtime-config："
            "overlay 入口依赖 runtime 重建模型与限位，不能留到环境构造才失败"
        )

    # 球拍来源（S3/A3）：显式 --racket-config 最高；否则若调用方显式给出
    # legacy runtime 且其 scene 五项球拍物理字段完整，则消费 runtime 旧圆盘，
    # 不注入注册表档案（避免“静默换 Blade”）。默认 V12 注册表 runtime 不含
    # 这五项，仍按注册表注入；双显式来源继续由环境组装的现有检查 fail-closed
    # 拒绝（不在此层放宽）。
    if racket_raw is not None:
        racket_path = _resolve_explicit_path(racket_raw, "显式 --racket-config")
        path_sources["racket_path"] = "cli:--racket-config"
    elif (
        runtime_raw is not None
        and runtime_params is not None
        and _runtime_has_complete_legacy_racket(runtime_params)
    ):
        racket_path = None
        path_sources["racket_source"] = "runtime-legacy-racket"
    elif registry is not None:
        racket_path = registry.racket_path
        path_sources["racket_path"] = f"registry:r1d_{registry.side}"
    else:
        racket_path = None

    return _RobotSelection(
        robot_id="unitree_r1d",
        ndof=7,
        side=registry.side if registry is not None else None,
        profile=profile,
        profile_path=profile_path,
        runtime_path=runtime_path,
        runtime_params=runtime_params,
        task_path=task_path,
        racket_path=racket_path,
        task_mode=task_mode,
        overlay=overlay,
        overlay_origin=overlay_origin,
        path_sources=path_sources,
        task_physics=task_physics,
        overlay_metadata=overlay_metadata,
        base_overlay=base_overlay,
        base_overlay_origin=base_overlay_origin,
    )
