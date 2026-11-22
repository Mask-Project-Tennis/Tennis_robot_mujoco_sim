# ruff: noqa: I001, PLC0414, UP035
# D1 契约 §6 要求显式 `import X as X` 重导出；生成器保留原文件 typing
# 导入与分组风格。BLE001/SIM102 为拆分前旧代码既有告警，行为不变，
# 仅在此保留（记入报告）；TRY004 随 :func:`_read_json` 迁至 encoding.py。

"""产物数组映射、场景/命中信息与完整 payload 组装（D1）。

保留高层组装职责：数组校验（:func:`_arrays_from_result`）、场景与命中
信息、``build_episode_payload``。基础能力（哈希/JSON 规范化、配置字典
往返、仓库根与角色路径解析）已迁至同级模块 :mod:`encoding`、
:mod:`config_codec`、:mod:`source_paths`；本模块以 ``as`` 显式重导出
同一对象，旧导入路径不复制实现。依赖图位置：``types ←
encoding/config_codec/source_paths ← serialization``；另有一条
``serialization → dependencies``（仅 ``build_episode_payload`` 函数内）
运行期边。

``build_episode_payload`` 需要资产快照段（由 :mod:`dependencies` 实现），
函数内保留迁移前的 import 位置（只为保持既有函数内引用形式，不承诺
首次加载时刻：包入口经 replay → materialization 已加载 dependencies），
不再用于规避模块级循环。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
    from src.sim.episode.types import V12EpisodeResult

from src.sim.artifacts.config_codec import (
    config_from_dict as config_from_dict,
    config_to_dict as config_to_dict,
)
from src.sim.artifacts.encoding import (
    _assets_digest as _assets_digest,
    _canonical_json as _canonical_json,
    _is_eol_normalized_role as _is_eol_normalized_role,
    _jsonable as _jsonable,
    _read_json as _read_json,
    _read_normalized_text as _read_normalized_text,
    _role_file_digest as _role_file_digest,
    _sha256_bytes as _sha256_bytes,
    _sha256_file as _sha256_file,
)
from src.sim.artifacts.source_paths import (
    _model_path_for_profile as _model_path_for_profile,
    _profile_path_for_config as _profile_path_for_config,
    _repo_root as _repo_root,
    _role_paths as _role_paths,
    _role_paths_from_payload as _role_paths_from_payload,
)
from src.sim.artifacts.types import (
    EPISODE_SCHEMA as EPISODE_SCHEMA,
    INPUT_SHA_ROLES as INPUT_SHA_ROLES,
    UNITS as UNITS,
    NonFiniteArtifactContentError as NonFiniteArtifactContentError,
)

def _arrays_from_result(result: V12EpisodeResult) -> dict[str, np.ndarray]:
    """从回合结果提取并校验产物的全部数组（形状/对齐）。"""
    joint_names = tuple(str(name) for name in result.joint_names)
    n = len(joint_names)
    X = np.asarray(result.X, dtype=float)
    U = np.asarray(result.U, dtype=float)
    ball_pos = np.asarray(result.ball_pos, dtype=float)
    ball_vel = np.asarray(result.ball_vel, dtype=float)
    time_arr = np.asarray(result.time, dtype=float)
    racket_pos = np.asarray(result.racket_pos, dtype=float)

    if X.ndim != 2 or X.shape[1] != 2 * n:
        raise ValueError(
            f"X 形状 {X.shape} 与 joint_names({n}) 不匹配，期望 (N+1, {2 * n})"
        )
    if U.ndim != 2 or U.shape[1] != n:
        raise ValueError(
            f"U 形状 {U.shape} 与 joint_names({n}) 不匹配，期望 (N, {n})"
        )
    n_steps = int(U.shape[0])
    if int(X.shape[0]) != n_steps + 1:
        raise ValueError(
            f"X 行数({X.shape[0]}) 必须等于 U 行数({n_steps}) + 1"
        )
    for name, arr in (
        ("ball_pos", ball_pos),
        ("ball_vel", ball_vel),
        ("time", time_arr),
        ("racket_pos", racket_pos),
    ):
        expected_rows = n_steps + 1
        if arr.shape[0] != expected_rows:
            raise ValueError(
                f"{name} 行数({arr.shape[0]}) 必须等于 N+1({expected_rows})"
            )
    if ball_pos.shape[1:] != (3,):
        raise ValueError(f"ball_pos 形状 {ball_pos.shape} 期望 (N+1, 3)")
    if ball_vel.shape[1:] != (3,):
        raise ValueError(f"ball_vel 形状 {ball_vel.shape} 期望 (N+1, 3)")
    if racket_pos.shape[1:] != (3,):
        raise ValueError(f"racket_pos 形状 {racket_pos.shape} 期望 (N+1, 3)")
    for name, arr in (
        ("X", X),
        ("U", U),
        ("ball_pos", ball_pos),
        ("ball_vel", ball_vel),
        ("time", time_arr),
        ("racket_pos", racket_pos),
    ):
        if not np.all(np.isfinite(arr)):
            # 非有限科学内容是“无法表示”而非产物损坏：用专用异常与完整性
            # 错误（普通 ValueError）区分，调用方可显式跳过 v2 写出。
            raise NonFiniteArtifactContentError(
                f"{name} 含非有限值（NaN/Inf），拒绝写入产物"
            )
    return {
        "X": X,
        "U": U,
        "ball_pos": ball_pos,
        "ball_vel": ball_vel,
        "time": time_arr,
        "racket_pos": racket_pos,
    }
def _scene_snapshot(result: V12EpisodeResult) -> dict[str, Any]:
    """构造统一场景快照（R1D 取 r1d_artifact.fixed_scene_params）。"""
    config = result.config
    metrics = result.metrics or {}
    r1d_artifact = metrics.get("r1d_artifact")
    source = "metrics.r1d_artifact.fixed_scene_params"
    if isinstance(r1d_artifact, Mapping) and "fixed_scene_params" in r1d_artifact:
        parameters = _jsonable(r1d_artifact["fixed_scene_params"])
    else:
        source = "config.scene_config"
        parameters = _jsonable(getattr(config, "scene_config", {}) or {})
    return {
        "source": source,
        "parameters": parameters,
        "target_center": _jsonable(getattr(config, "target_center", None)),
        "target_offset": _jsonable(getattr(config, "target_offset", None)),
        "workspace_radius": _jsonable(getattr(config, "workspace_radius", None)),
        "ball_initial": {
            "position": _jsonable(np.asarray(result.ball_pos[0], dtype=float)),
            "velocity": _jsonable(np.asarray(result.ball_vel[0], dtype=float)),
        },
        "shoulder_pos": _jsonable(metrics.get("shoulder_pos")),
        "shoulder_pos_source": metrics.get("shoulder_pos_source"),
        "proximity": _jsonable(metrics.get("proximity", {})),
        "dt": float(getattr(config, "dt", 0.0)),
        "seed": getattr(config, "seed", None),
    }
_ROBOT_DISPLAY_NAMES: dict[str, str] = {
    "rm65": "RM-65",
    "unitree_r1d": "R1-A7-D",
}
def _robot_display_name(robot_id: Any) -> str:
    """返回产物 ``hit.message`` 使用的机器人显示名（评审 N1 修复）。"""
    key = str(robot_id or "").strip()
    if key in _ROBOT_DISPLAY_NAMES:
        return _ROBOT_DISPLAY_NAMES[key]
    return key or "RM-65"
def _hit_section(result: V12EpisodeResult) -> dict[str, Any]:
    """构造 ``payload["hit"]``（legacy 与 physical 口径独立）。"""
    from src.sim.hit_detection import classify_hit_result

    metrics = result.metrics or {}
    legacy_hit = bool(metrics.get("legacy_hit", result.hit_type in ("active", "passive")))
    contact_events = _jsonable(metrics.get("contact_events", []))
    divergence = metrics.get("legacy_vs_physical_divergence")
    hit_step = result.hit_step
    if hit_step is None or int(hit_step) < 0:
        time_s = None
    else:
        time_s = float(int(hit_step)) * float(getattr(result.config, "dt", 0.0))
    pos_error = metrics.get("pos_error")
    message = metrics.get("hit_message")
    if message is None:
        try:
            message = classify_hit_result(
                bool(result.active_contact),
                bool(result.passive_contact),
                float(pos_error) if pos_error is not None else 0.0,
                robot_name=_robot_display_name(result.robot_id),
            )
        except (TypeError, ValueError):  # pragma: no cover - 防御异常值
            message = None
    return {
        "legacy_hit": legacy_hit,
        "legacy_hit_type": result.hit_type,
        "legacy_hit_rule": metrics.get(
            "legacy_hit_rule", "first_ball_racket_contact_in_collision_window"
        ),
        "physical_hit": bool(metrics.get("physical_hit", False)),
        "physical_hit_type": metrics.get("physical_hit_type", "miss"),
        "physical_hit_rule": metrics.get(
            "physical_hit_rule", "first_physical_face_contact_face_speed_0p3"
        ),
        "physical_hit_step": metrics.get("physical_hit_step", -1),
        "legacy_vs_physical_divergence": _jsonable(divergence),
        "contact_events": contact_events,
        "step": None if hit_step is None else int(hit_step),
        "time_s": time_s,
        "pos_error": _jsonable(metrics.get("pos_error")),
        "min_dist": _jsonable(metrics.get("min_dist")),
        "v_racket_at_hit": _jsonable(result.v_ee_at_hit),
        "ball_out_speed": _jsonable(result.ball_out_speed),
        "ball_out_vy": _jsonable(result.ball_out_vy),
        "message": message,
    }
def build_episode_payload(result: V12EpisodeResult) -> dict[str, Any]:
    """把回合结果构造成完整、JSON 可序列化的 v2 payload（不落盘）。

    Args:
        result: 任意来源的 :class:`V12EpisodeResult`（真实运行或测试构造）。

    Returns:
        ``v12_episode_v2`` payload 字典（含 ``input_sha256`` 与
        ``scene_snapshot``）。
    """
    # 保持原有函数内引用位置（不承诺首次加载时刻：
    # 包入口经 replay → materialization 已加载 dependencies）
    from src.sim.artifacts.dependencies import _assets_section

    metrics = result.metrics or {}
    config = result.config
    joint_names = [str(name) for name in result.joint_names]
    mode = str(result.mode)
    scene_snapshot = _scene_snapshot(result)
    role_paths = _role_paths(config)
    input_sha256 = {role: "" for role in INPUT_SHA_ROLES}
    for role in ("robot_profile", "runtime", "task", "racket", "model"):
        path = role_paths.get(role)
        if path is not None and Path(path).is_file():
            input_sha256[role] = _role_file_digest(Path(path), role)
    input_sha256["scene_snapshot"] = hashlib.sha256(
        _canonical_json(scene_snapshot).encode("utf-8")
    ).hexdigest()
    # 依赖资产（模型 XML 引用的 mesh/texture）逐文件哈希 + 聚合哈希；
    # 不复制资产文件，回放时按仓库路径重新校验，避免 mesh 被改而模型
    # 哈希不变导致回放几何悄悄变化（T6 追加，设计 §6）。
    assets = _assets_section(role_paths)
    input_sha256["assets"] = str(assets["digest"])

    backend = metrics.get("backend")
    if isinstance(backend, Mapping) and isinstance(backend.get("effective"), str):
        effective = str(backend["effective"])
        finite_difference = effective.endswith("fd")
    else:
        effective = None
        finite_difference = None

    return {
        "schema": EPISODE_SCHEMA,
        "simulation_only": True,
        "robot_id": result.robot_id,
        "mode": mode,
        "racket_id": result.racket_id,
        "joint_names": joint_names,
        "dt": float(getattr(config, "dt", 0.0)),
        "seed": getattr(config, "seed", None),
        "config": config_to_dict(config),
        "input_sha256": input_sha256,
        "scene_snapshot": scene_snapshot,
        "assets": assets,
        "target": _jsonable(getattr(config, "target_center", None)),
        "workspace_radius": _jsonable(getattr(config, "workspace_radius", None)),
        "ball_initial": {
            "position": _jsonable(np.asarray(result.ball_pos[0], dtype=float)),
            "velocity": _jsonable(np.asarray(result.ball_vel[0], dtype=float)),
        },
        "backend": {
            "requested": backend.get("requested") if isinstance(backend, Mapping) else None,
            "effective": effective,
            "solver_backend": getattr(config, "solver_backend", None),
            "solver_config": _jsonable(getattr(config, "solver_config", None)),
            "finite_difference": finite_difference,
        },
        "phase_timings": _jsonable(metrics.get("phase_timings", {})),
        "wall_time_s": _jsonable(metrics.get("wall_time_s")),
        "failure_reason": metrics.get("failure_reason"),
        "episode": {
            "total_steps": metrics.get("total_steps"),
            "safe_steps": metrics.get("safe_steps"),
            "mpc_done": metrics.get("mpc_done"),
            "first_plan_ms": metrics.get("first_plan_ms"),
            "wall_time_s": metrics.get("wall_time_s"),
            "failure_reason": metrics.get("failure_reason"),
        },
        "hit": _hit_section(result),
        "units": dict(UNITS),
        "control": {
            "mode": mode,
            "units": UNITS["control_torque"] if mode == "torque" else UNITS["control_position"],
        },
        "proximity": _jsonable(metrics.get("proximity", {})),
        "note": (
            "hit.legacy_* 为旧版第一接触口径（V11/RM65 行为保持）；hit.physical_* "
            "为 T6 新增的口径（首帧拍面真实接触 + 0.3 m/s 拍速阈值）。"
        ),
    }
