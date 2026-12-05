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
from dataclasses import asdict, is_dataclass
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
def _config_section(config: Any) -> dict[str, Any]:
    """构造 payload 的 ``config`` 段，并把冻结 dataclass 字段转成 JSON 原生值。

    背景（A-002/A-101）：``ResolvedV12Config`` 的 ``ball_physics`` 等字段可能
    是冻结 dataclass（``BallPhysicsConfig``）；``config_to_dict`` 内部的
    ``_jsonable`` 不展开 dataclass，直接写盘（快照 ``resolved_config.json`` /
    产物 JSON 的 ``json.dumps``）会抛 ``TypeError``。因此在 payload 边界统一
    展开为 dict，不改变 ``config_to_dict`` 自身的往返契约。

    Args:
        config: 解析后的 ``ResolvedV12Config``。

    Returns:
        JSON 可序列化的配置字典（字段集合与 ``config_to_dict`` 一致）。
    """
    payload = config_to_dict(config)
    for key, value in list(payload.items()):
        if is_dataclass(value) and not isinstance(value, type):
            payload[key] = _jsonable(asdict(value))
    return payload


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
def _physics_identity_section(
    result: V12EpisodeResult,
    metrics: Mapping[str, Any],
) -> dict[str, Any] | None:
    """取有效物理身份：metrics 优先，回退物理快照（P3 覆盖后的事实）。"""
    identity = metrics.get("physics_identity")
    if not isinstance(identity, Mapping):
        snapshot = getattr(result, "physics_snapshot", None)
        candidate = snapshot.get("physics_identity") if isinstance(snapshot, Mapping) else None
        identity = candidate if isinstance(candidate, Mapping) else None
    return dict(identity) if isinstance(identity, Mapping) else None


def _effective_physics_hash(
    result: V12EpisodeResult,
    metrics: Mapping[str, Any],
) -> str | None:
    """取参与输入身份的有效物理哈希（仅 available 且哈希非空时）。"""
    identity = _physics_identity_section(result, metrics)
    if identity is None or identity.get("available") is not True:
        return None
    digest = identity.get("hash")
    return str(digest) if isinstance(digest, str) and digest else None


def _target_metadata_section(
    result: V12EpisodeResult,
    metrics: Mapping[str, Any],
) -> dict[str, Any] | None:
    """取目标区域来源元数据：metrics 顶层优先，回退 R1D 产物元数据。"""
    metadata = metrics.get("target_metadata")
    if metadata is None:
        r1d_artifact = metrics.get("r1d_artifact")
        if isinstance(r1d_artifact, Mapping):
            metadata = r1d_artifact.get("target_metadata")
    return _jsonable(metadata) if metadata is not None else None


def _evaluation_contract_version(
    result: V12EpisodeResult,
    metrics: Mapping[str, Any],
) -> str | None:
    """取评价协议契约版本（A-105）：evaluation 优先，其次 metrics。"""
    evaluation = getattr(result, "evaluation", None)
    if isinstance(evaluation, Mapping):
        for key in ("evaluation_contract_version", "contract_version"):
            value = evaluation.get(key)
            if value is not None:
                return str(value)
    value = metrics.get("evaluation_contract_version")
    return None if value is None else str(value)


def build_episode_payload(
    result: V12EpisodeResult,
    *,
    generation_id: str | None = None,
    artifact_commit_version: int | None = None,
) -> dict[str, Any]:
    """把回合结果构造成完整、JSON 可序列化的 v2 payload（不落盘）。

    Args:
        result: 任意来源的 :class:`V12EpisodeResult`（真实运行或测试构造）。
        generation_id: 新协议存储代标识（T1）；为 ``None`` 时不写新协议
            字段，保持纯旧格式 payload（legacy 兼容）。
        artifact_commit_version: 提交清单版本；仅在传入 ``generation_id``
            时写入（默认 :data:`ARTIFACT_COMMIT_VERSION`）。

    Returns:
        ``v12_episode_v2`` payload 字典（含 ``input_sha256`` 与
        ``scene_snapshot``）；新协议额外含 ``artifact_commit_version`` 与
        ``generation_id``（只用于受控读取/跨代绑定，不参与科学身份）。
    """
    # 保持原有函数内引用位置（不承诺首次加载时刻：
    # 包入口经 replay → materialization 已加载 dependencies）
    from src.sim.artifacts.dependencies import _assets_section
    from src.sim.artifacts.types import ARTIFACT_COMMIT_VERSION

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
    # A-002：有效物理身份哈希参与输入身份（仅可用且哈希非空时写；旧构建
    # 无身份时保持旧键集，避免破坏旧产物 input_sha256 逐字兼容）。
    effective_physics_hash = _effective_physics_hash(result, metrics)
    if effective_physics_hash is not None:
        input_sha256["effective_physics"] = effective_physics_hash

    backend = metrics.get("backend")
    if isinstance(backend, Mapping) and isinstance(backend.get("effective"), str):
        effective = str(backend["effective"])
        finite_difference = effective.endswith("fd")
    else:
        effective = None
        finite_difference = None

    payload: dict[str, Any] = {
        "schema": EPISODE_SCHEMA,
        "simulation_only": True,
        "robot_id": result.robot_id,
        "mode": mode,
        "racket_id": result.racket_id,
        "joint_names": joint_names,
        "dt": float(getattr(config, "dt", 0.0)),
        "seed": getattr(config, "seed", None),
        "config": _config_section(config),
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
    # A-004/F-007：目标区域来源元数据（旧产物无该节时不写键，读取方按
    # unknown 处理，不回填权威值）。
    target_metadata = _target_metadata_section(result, metrics)
    if target_metadata is not None:
        payload["target_metadata"] = target_metadata
    # A-002：有效物理身份（版本/哈希/覆盖输入摘要）。旧构建缺失时整键不写，
    # 不写 available=False 占位，避免把“未采集”表述为“已核对”。
    physics_identity = _physics_identity_section(result, metrics)
    if physics_identity is not None:
        payload["physics_identity"] = _jsonable(physics_identity)
    # A-105：评价协议契约版本（evaluation 路径），缺失不写、不伪造。
    contract_version = _evaluation_contract_version(result, metrics)
    if contract_version is not None:
        payload["evaluation_contract_version"] = contract_version

    # B3/S8：执行安全/结局字段只**透传** metrics 中确实存在的键（缺失键不写、
    # 不伪造 None），值统一经 ``_jsonable`` 做 JSON 安全深拷贝（numpy→原生、
    # tuple→list、非有限 float→None）。这些字段只是新增顶层信息，不参与
    # ``input_sha256``/数组内容/旧键顺序，保持旧产物读取路径逐字兼容。
    #
    # B2/S9（用户协调事项①）：``safety_stop_count`` 与
    # ``evaluation_skipped_reason`` 也属于执行/评价终态事实，旧实现只在
    # metrics（及 safety_evidence 内层）可见、不落 v2 payload，导致同一回合
    # 的持久化产物无法独立核验“安全停止次数”与“评价被跳过原因”。这里与其余
    # 安全键同源透传：存在才写、缺失不写、不伪造 None。
    #
    # C1-01（Codex 第 1 轮）：``cancelled``/``timed_out`` 是**独立**的协作终止
    # 事实，安全原因优先时 ``failure_reason``/``execution_outcome`` 只保留安全
    # 归因，不能让“该回合发生过取消/超时”这一事实在落盘产物中消失（plan 第
    # 70、81 行要求安全与协作事实共存且持久化一致）。同样只在 metrics 中确实
    # 存在时透传，布尔 False 也保留，缺失不代填。
    for extra_key in (
        "safety_evidence",
        "execution_outcome",
        "status",
        "execution_stop_reason",
        "emergency_stop_count",
        "safety_stop_count",
        "evaluation_skipped_reason",
        "timed_out",
        "cancelled",
        "incomplete_reasons",
        "incomplete_frames",
        "observation_error",
    ):
        if extra_key in metrics:
            payload[extra_key] = _jsonable(metrics[extra_key])
    # T8：目标/recorder 证据是**可选**产物段，只在结果侧确实构造了
    # ``metrics["objective"]`` 时透传（缺失不写、不补填，旧产物字节不变）。
    # 冻结/JSON-safe 校验在 episode.results 的构造入口完成；这里只做
    # ``_jsonable`` 深拷贝以隔离 result 对象与 payload。
    if "objective" in metrics:
        payload["objective"] = _jsonable(metrics["objective"])
    if generation_id is not None:
        version = (
            ARTIFACT_COMMIT_VERSION
            if artifact_commit_version is None
            else int(artifact_commit_version)
        )
        if version != ARTIFACT_COMMIT_VERSION:
            raise ValueError(
                f"不支持的产物提交清单版本：{version} != {ARTIFACT_COMMIT_VERSION}"
            )
        payload["artifact_commit_version"] = version
        payload["generation_id"] = str(generation_id)
    # S5：显式 timing 时序报告只在该回合确实创建时透传；旧产物键集/顺序
    # 保持不变（缺失不写、不伪造 None）。
    timing_report = getattr(result, "timing_report", None)
    if timing_report is not None:
        payload["timing_report"] = _jsonable(timing_report)
    return payload
