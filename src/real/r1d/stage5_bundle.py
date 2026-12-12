"""R1D 阶段 5A：V12 位置模式轨迹转换与 SHA256 自证 bundle。

本模块只做**纯文件系统**层面的转换：把阶段 3/4 的 V12 ``position`` 模式仿真
产物（``v12_episode.json`` / ``v12_episode.npz`` 受控提交）转换为阶段 5B 重演
所需的 ``r1d_replay_bundle.json`` / ``r1d_replay_bundle.npz`` 自证 bundle，并
提供写盘/加载两侧的 SHA256 与结构自校验。不连接硬件、不加载 MuJoCo 模型、
不推进物理、不导入真机 SDK。

写入侧拒绝码（:class:`R1DStage5ConversionError.reason_code`，共 13 个）::

    not_a_directory、uncommitted_or_legacy_artifact、artifact_integrity_error、
    schema_mismatch、robot_id_mismatch、joint_layout_mismatch、
    unsupported_control_mode、incomplete_episode、failed_episode、
    non_active_hit、invalid_array_shape、non_finite_array、invalid_timeline

加载侧拒绝码（:class:`R1DStage5BundleError.reason_code`，共 4 个）::

    not_a_directory、unconverted_simulation_artifact、symlink_forbidden、
    bundle_integrity_error

设计约束：

* 导入期零副作用：不读写文件、不启动线程/子进程、不加载 MuJoCo/SDK；
* 源产物只经受控读取会话访问（``ArtifactReadSession``），转换不修改源目录；
* 所有注释/docstring 使用中文，所有函数（含私有）标注类型提示。
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from src.robot.robot_profile import RobotProfile
from src.sim.artifacts import (
    EPISODE_SCHEMA,
    ArtifactBusyError,
    ArtifactIntegrityError,
    ArtifactReadSession,
    IncompleteArtifactError,
    load_episode_artifacts,
)

__all__ = [
    "BUNDLE_JSON_NAME",
    "BUNDLE_NPZ_NAME",
    "R1D_STAGE5_BUNDLE_SCHEMA",
    "R1DReplayBundle",
    "R1DStage5BundleError",
    "R1DStage5ConversionError",
    "convert_v12_episode_to_bundle",
    "load_r1d_replay_bundle",
    "write_r1d_replay_bundle",
]

_LOGGER = logging.getLogger(__name__)

#: 阶段 5A bundle schema 标识（写入 JSON 与加载校验的冻结字面量）。
R1D_STAGE5_BUNDLE_SCHEMA = "r1d_stage5_replay_bundle_v1"
#: bundle 元数据文件名。
BUNDLE_JSON_NAME = "r1d_replay_bundle.json"
#: bundle 数组文件名。
BUNDLE_NPZ_NAME = "r1d_replay_bundle.npz"

#: R1D 唯一机器人标识。
_R1D_ROBOT_ID = "unitree_r1d"
#: R1D 单侧主动关节数。
_N_JOINTS = 7
#: V12 状态维度（q 与 qdot 拼接）。
_N_STATE = 2 * _N_JOINTS
#: 时间轴均匀性容差 [s]。
_DT_TOLERANCE_S = 1e-6
#: 未转换仿真产物的特征文件名（用于加载侧越权判定）。
_UNCONVERTED_NAMES = (
    "v12_episode.json",
    "v12_episode.npz",
    "r1d_episode.json",
    "r1d_episode.npz",
)
#: bundle NPZ 的数组键（v1 精确集合）。
_BUNDLE_ARRAY_KEYS = ("q_model_rad", "t_s", "dq_reference_rad_s")
#: ``source_hit_summary`` 从 V12 ``hit`` 段拷贝的关键字段。
_HIT_SUMMARY_KEYS = (
    "legacy_hit",
    "legacy_hit_type",
    "legacy_hit_rule",
    "physical_hit",
    "physical_hit_type",
    "physical_hit_rule",
    "physical_hit_step",
    "legacy_vs_physical_divergence",
    "step",
    "time_s",
    "pos_error",
    "min_dist",
    "ball_out_speed",
    "ball_out_vy",
)
#: conversion 拒绝码全集。
_CONVERSION_REASON_CODES = frozenset(
    {
        "not_a_directory",
        "uncommitted_or_legacy_artifact",
        "artifact_integrity_error",
        "schema_mismatch",
        "robot_id_mismatch",
        "joint_layout_mismatch",
        "unsupported_control_mode",
        "incomplete_episode",
        "failed_episode",
        "non_active_hit",
        "invalid_array_shape",
        "non_finite_array",
        "invalid_timeline",
    }
)
#: bundle 读取拒绝码全集。
_BUNDLE_REASON_CODES = frozenset(
    {
        "not_a_directory",
        "unconverted_simulation_artifact",
        "symlink_forbidden",
        "bundle_integrity_error",
    }
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_SHA1_PATTERN = re.compile(r"[0-9a-f]{40}")


# ---------------------------------------------------------------------------
# 拒绝异常
# ---------------------------------------------------------------------------


class R1DStage5ConversionError(ValueError):
    """V12 产物不满足阶段 5A 转换准入条件。

    Attributes:
        reason_code: 机器可判定的拒绝码（13 个之一，见模块 docstring）。
    """

    def __init__(self, reason_code: str, message: str = "") -> None:
        """构造带拒绝码的转换异常。

        Args:
            reason_code: 13 个 conversion 拒绝码之一。
            message: 人类可读补充说明（不参与调用方判定）。
        """
        if reason_code not in _CONVERSION_REASON_CODES:
            raise ValueError(f"未知的 stage5 conversion reason_code：{reason_code!r}")
        self.reason_code = reason_code
        detail = f"[{reason_code}] {message}" if message else f"[{reason_code}]"
        super().__init__(detail)


class R1DStage5BundleError(ValueError):
    """阶段 5A bundle 目录不满足自证加载条件。

    Attributes:
        reason_code: 机器可判定的拒绝码（4 个之一：``not_a_directory``、
            ``unconverted_simulation_artifact``、``symlink_forbidden``、
            ``bundle_integrity_error``）。
    """

    def __init__(self, reason_code: str, message: str = "") -> None:
        """构造带拒绝码的 bundle 加载异常。

        Args:
            reason_code: 4 个 bundle 拒绝码之一。
            message: 人类可读补充说明（不参与调用方判定）。
        """
        if reason_code not in _BUNDLE_REASON_CODES:
            raise ValueError(f"未知的 stage5 bundle reason_code：{reason_code!r}")
        self.reason_code = reason_code
        detail = f"[{reason_code}] {message}" if message else f"[{reason_code}]"
        super().__init__(detail)


def _conversion(reason_code: str, message: str) -> R1DStage5ConversionError:
    """构造 conversion 拒绝异常（便于 ``raise _conversion(...)``）。"""
    return R1DStage5ConversionError(reason_code, message)


def _bundle_error(reason_code: str, message: str) -> R1DStage5BundleError:
    """构造 bundle 读取拒绝异常。"""
    return R1DStage5BundleError(reason_code, message)


# ---------------------------------------------------------------------------
# bundle 数据类型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class R1DReplayBundle:
    """阶段 5A 自证重演 bundle 的只读数据视图。

    Attributes:
        schema: bundle schema 标识（``r1d_stage5_replay_bundle_v1``）。
        stage5_converted: 是否已经过阶段 5 转换（加载侧强制为 ``True``）。
        robot_id: 机器人标识（``unitree_r1d``）。
        side: 单侧关节所属侧别。
        joint_names: 主动关节名（长度 7，顺序与产物一致）。
        source_control_mode: 源产物控制模式（一期只支持 ``position``）。
        trajectory_source: 轨迹来源 ``actual``（状态前缀）或 ``desired``
            （首状态 + 控制前缀）。
        n_frames: 重演帧数（含首帧，等于 V12 的 ``N+1``）。
        original_dt_s: 源产物原始步长 [s]。
        original_duration_s: 源轨迹时长 [s]（``t_s[-1]``）。
        q_model_rad: 关节位置序列 ``(n_frames, 7)`` [rad]（模型系）。
        t_s: 相对时间轴 ``(n_frames,)`` [s]，首个元素为 0。
        dq_reference_rad_s: 参考关节速度序列 ``(n_frames, 7)`` [rad/s]
            （来自源状态后 7 列，仅供离线诊断，不写入 lowcmd）。
        provenance: 来源证据（代标识/源哈希/命中摘要等不可变映射）。
        kinematic_summary: 描述性运动学统计（不代表真机限值）。
        npz_sha256: 磁盘 NPZ 字节的真实 SHA256（写入/加载侧回填）。
        json_sha256: 磁盘 JSON 字节的真实 SHA256（无法自包含，由加载侧回填）。
    """

    schema: str
    stage5_converted: bool
    robot_id: str
    side: Literal["left", "right"]
    joint_names: tuple[str, ...]
    source_control_mode: Literal["position"]
    trajectory_source: Literal["actual", "desired"]
    n_frames: int
    original_dt_s: float
    original_duration_s: float
    q_model_rad: np.ndarray
    t_s: np.ndarray
    dq_reference_rad_s: np.ndarray
    provenance: Mapping[str, Any]
    kinematic_summary: Mapping[str, Any]
    npz_sha256: str | None = None
    json_sha256: str | None = None

    def __post_init__(self) -> None:
        """拷贝并冻结数组，浅冻结来源/统计映射。"""
        object.__setattr__(
            self, "joint_names", tuple(str(name) for name in self.joint_names)
        )
        for field_name in _BUNDLE_ARRAY_KEYS:
            array = np.array(getattr(self, field_name), dtype=np.float64, copy=True)
            array.flags.writeable = False
            object.__setattr__(self, field_name, array)
        for field_name in ("provenance", "kinematic_summary"):
            value = getattr(self, field_name)
            if not isinstance(value, Mapping):
                raise TypeError(f"bundle.{field_name} 必须是映射，实际 {type(value)!r}")
            object.__setattr__(
                self, field_name, MappingProxyType(dict(value))
            )


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _finite_array(value: Any) -> np.ndarray:
    """把任意可转换对象转成 float64 数组。"""
    return np.asarray(value, dtype=np.float64)


def _is_nonempty(value: Any) -> bool:
    """判定 payload 字段是否“存在且非空”（字符串/序列/映射/布尔）。"""
    if value is None:
        return False
    if isinstance(value, (str, bytes, Sequence, Mapping)):
        return len(value) > 0
    return bool(value)


def _manifest_file_sha256(manifest: Mapping[str, Any] | None, name: str) -> str:
    """从提交清单取出指定受控文件的已校验 SHA256。"""
    if manifest is None:
        raise _conversion("artifact_integrity_error", "新协议产物缺少提交清单")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise _conversion("artifact_integrity_error", "提交清单缺少 files 列表")
    for entry in files:
        if not isinstance(entry, Mapping) or entry.get("path") != name:
            continue
        digest = entry.get("sha256")
        if isinstance(digest, str) and _SHA256_PATTERN.fullmatch(digest):
            return digest
        raise _conversion(
            "artifact_integrity_error", f"提交清单中 {name} 的 sha256 非法规"
        )
    raise _conversion(
        "artifact_integrity_error", f"提交清单未登记必需文件：{name}"
    )


def _sha256_file(path: Path) -> str:
    """计算文件字节的 SHA256（十六进制小写）。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now_iso() -> str:
    """返回秒级 UTC ISO8601 时间戳（``...Z``）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_head_sha() -> str | None:
    """读取当前工作树 HEAD 提交 SHA；不可用时返回 ``None``（绝不伪造）。"""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    if not _SHA1_PATTERN.fullmatch(value):
        return None
    return value


def _json_safe(value: Any) -> Any:
    """把 NumPy 标量/数组与嵌套容器转成 JSON 可序列化结构。"""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _mapping_or_none(value: Any) -> Mapping[str, Any] | None:
    """值是非空/空映射时返回映射视图，否则返回 ``None``。"""
    return value if isinstance(value, Mapping) else None


# ---------------------------------------------------------------------------
# 转换：准入校验
# ---------------------------------------------------------------------------


def _require_episode_schema(payload: Mapping[str, Any], directory: Path) -> None:
    """校验源产物 schema 为 ``v12_episode_v2``。"""
    if payload.get("schema") != EPISODE_SCHEMA:
        raise _conversion(
            "schema_mismatch",
            f"源产物 schema 应为 {EPISODE_SCHEMA}，实际 {payload.get('schema')!r}"
            f"（目录 {directory}）",
        )


def _require_robot_id(payload: Mapping[str, Any], profile: RobotProfile) -> None:
    """校验 payload 与 profile 的机器人标识一致且为 R1D。"""
    if payload.get("robot_id") != profile.robot_id or profile.robot_id != _R1D_ROBOT_ID:
        raise _conversion(
            "robot_id_mismatch",
            f"robot_id 不匹配：payload={payload.get('robot_id')!r}，"
            f"profile={profile.robot_id!r}",
        )


def _derive_side(joint_names: Sequence[str]) -> Literal["left", "right"]:
    """从统一关节名前缀派生单侧侧别；前缀不一致时拒绝。"""
    prefixes = {name.split("_", 1)[0] for name in joint_names}
    if prefixes == {"right"}:
        return "right"
    if prefixes == {"left"}:
        return "left"
    raise _conversion(
        "joint_layout_mismatch", f"关节名缺少统一侧别前缀：{sorted(prefixes)}"
    )


def _require_joint_layout(
    payload: Mapping[str, Any], profile: RobotProfile
) -> tuple[Literal["left", "right"], tuple[str, ...]]:
    """校验 payload 关节布局与 profile 完全一致且为单侧 7 关节。"""
    profile_names = tuple(str(name) for name in profile.active_joint_names)
    if len(profile_names) != _N_JOINTS:
        raise _conversion(
            "joint_layout_mismatch",
            f"profile 主动关节数应为 {_N_JOINTS}，实际 {len(profile_names)}",
        )
    raw_names = payload.get("joint_names")
    if not isinstance(raw_names, (list, tuple)):
        raise _conversion("joint_layout_mismatch", "payload 缺少 joint_names 列表")
    payload_names = tuple(str(name) for name in raw_names)
    if payload_names != profile_names:
        raise _conversion(
            "joint_layout_mismatch",
            f"payload joint_names 与 profile 顺序不一致：{payload_names} != {profile_names}",
        )
    return _derive_side(profile_names), profile_names


def _require_control_mode(payload: Mapping[str, Any]) -> None:
    """校验 payload 顶层与 control 段的控制模式都是 ``position``。"""
    top_mode = payload.get("mode")
    control = _mapping_or_none(payload.get("control"))
    control_mode = None if control is None else control.get("mode")
    if top_mode != "position" or control_mode != "position":
        raise _conversion(
            "unsupported_control_mode",
            f"仅支持 position 模式：payload.mode={top_mode!r}，"
            f"payload.control.mode={control_mode!r}",
        )


def _require_complete_episode(payload: Mapping[str, Any]) -> None:
    """校验 payload 未标记不完整帧/原因/观测错误。"""
    for key in ("incomplete_frames", "incomplete_reasons", "observation_error"):
        if _is_nonempty(payload.get(key)):
            raise _conversion("incomplete_episode", f"payload 标记不完整：{key}")


def _require_clean_episode(payload: Mapping[str, Any]) -> None:
    """校验 payload 未携带失败/执行停止归因。"""
    if (
        payload.get("failure_reason") is not None
        or payload.get("execution_stop_reason") is not None
    ):
        raise _conversion(
            "failed_episode",
            f"源产物为失败回合：failure_reason="
            f"{payload.get('failure_reason')!r}，execution_stop_reason="
            f"{payload.get('execution_stop_reason')!r}",
        )


def _require_active_hit(payload: Mapping[str, Any]) -> None:
    """校验 payload 命中段是“首帧拍面真实接触 + 主动击球”。"""
    hit = _mapping_or_none(payload.get("hit"))
    physical = None if hit is None else hit.get("physical_hit")
    hit_type = None if hit is None else hit.get("physical_hit_type")
    if physical is not True or hit_type != "active":
        raise _conversion(
            "non_active_hit",
            f"源回合不是 active 物理命中：physical_hit={physical!r}，"
            f"physical_hit_type={hit_type!r}",
        )


def _payload_dt(payload: Mapping[str, Any]) -> float:
    """读取并校验 payload 的仿真步长（必须有限且为正）。"""
    raw_dt = payload.get("dt")
    if isinstance(raw_dt, bool) or not isinstance(raw_dt, (int, float)):
        raise _conversion("invalid_timeline", f"payload dt 非数值：{raw_dt!r}")
    dt = float(raw_dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise _conversion("invalid_timeline", f"payload dt 非正/非有限：{dt!r}")
    return dt


def _require_arrays(
    arrays: Mapping[str, np.ndarray], payload: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """校验 X/U/time 的形状、有限性与时间轴均匀单调性。

    Returns:
        ``(X, U, time, dt)``，均为 float64 数组/标量。

    Raises:
        R1DStage5ConversionError: ``invalid_array_shape`` / ``non_finite_array``
            / ``invalid_timeline``。
    """
    missing = [key for key in ("X", "U", "time") if key not in arrays]
    if missing:
        raise _conversion("invalid_array_shape", f"源产物缺少数组：{missing}")
    x = _finite_array(arrays["X"])
    u = _finite_array(arrays["U"])
    time = _finite_array(arrays["time"])
    if x.ndim != 2 or x.shape[1] != _N_STATE:
        raise _conversion(
            "invalid_array_shape",
            f"X 形状应为 (N+1, {_N_STATE})，实际 {x.shape}",
        )
    if u.ndim != 2 or u.shape[1] != _N_JOINTS:
        raise _conversion(
            "invalid_array_shape",
            f"U 形状应为 (N, {_N_JOINTS})，实际 {u.shape}",
        )
    if time.ndim != 1:
        raise _conversion(
            "invalid_array_shape", f"time 形状应为 (N+1,)，实际 {time.shape}"
        )
    if (
        x.shape[0] != u.shape[0] + 1
        or time.shape[0] != x.shape[0]
        or x.shape[0] < 2
        or u.shape[0] < 1
    ):
        raise _conversion(
            "invalid_array_shape",
            f"X/U/time 帧数不对齐：X={x.shape}，U={u.shape}，time={time.shape}",
        )
    if not (
        np.all(np.isfinite(x)) and np.all(np.isfinite(u)) and np.all(np.isfinite(time))
    ):
        raise _conversion("non_finite_array", "X/U/time 含 NaN 或 Inf")
    dt = _payload_dt(payload)
    steps = np.diff(time)
    if np.any(steps <= 0.0) or float(np.max(np.abs(steps - dt))) > _DT_TOLERANCE_S:
        raise _conversion(
            "invalid_timeline",
            f"时间轴非严格均匀递增：dt={dt!r}，"
            f"min_step={float(np.min(steps))!r}，max_step={float(np.max(steps))!r}",
        )
    return x, u, time, dt


def _racket_pos_array(
    arrays: Mapping[str, np.ndarray], n_frames: int
) -> np.ndarray | None:
    """取拍心位置数组（仅用于描述统计；形状/有限性不合格时返回 ``None``）。"""
    raw = arrays.get("racket_pos")
    if raw is None:
        return None
    racket = _finite_array(raw)
    if racket.ndim != 2 or racket.shape != (n_frames, 3):
        return None
    if not np.all(np.isfinite(racket)):
        return None
    return racket


# ---------------------------------------------------------------------------
# 转换：证据与统计
# ---------------------------------------------------------------------------


def _hit_summary(hit: Mapping[str, Any] | None) -> dict[str, Any]:
    """从 V12 ``hit`` 段拷贝关键字段（只保留存在键，不补填）。"""
    if hit is None:
        return {}
    return {
        key: _json_safe(hit[key]) for key in _HIT_SUMMARY_KEYS if key in hit
    }


def _build_provenance(
    *,
    payload: Mapping[str, Any],
    manifest: Mapping[str, Any] | None,
    generation_id: str,
    require_active_hit: bool,
) -> dict[str, Any]:
    """按设计规格 §4.2.3 组装来源证据映射。"""
    input_sha = _mapping_or_none(payload.get("input_sha256"))
    return {
        "source_generation_id": generation_id,
        "source_episode_schema": payload.get("schema"),
        "source_simulation_only": payload.get("simulation_only"),
        "source_json_sha256": _manifest_file_sha256(manifest, "v12_episode.json"),
        "source_npz_sha256": _manifest_file_sha256(manifest, "v12_episode.npz"),
        "source_input_sha256": (
            None if input_sha is None else _json_safe(dict(input_sha))
        ),
        "source_hit_summary": _hit_summary(_mapping_or_none(payload.get("hit"))),
        "allow_non_hit": not require_active_hit,
        "converted_at_utc": _utc_now_iso(),
        "code_sha": _git_head_sha(),
    }


def _build_kinematic_summary(
    q_model_rad: np.ndarray,
    t_s: np.ndarray,
    racket_pos: np.ndarray | None,
) -> dict[str, Any]:
    """基于重演轨迹计算描述性运动学统计（不代表真机限值）。"""
    steps = np.diff(t_s)
    q_speed = np.diff(q_model_rad, axis=0) / steps[:, None]
    peak_racket_speed: float | None = None
    if racket_pos is not None and racket_pos.shape[0] == q_model_rad.shape[0]:
        racket_speed = np.linalg.norm(np.diff(racket_pos, axis=0), axis=1) / steps
        peak_racket_speed = float(np.max(racket_speed))
    return {
        "q_min_rad": [float(item) for item in np.min(q_model_rad, axis=0)],
        "q_max_rad": [float(item) for item in np.max(q_model_rad, axis=0)],
        "max_abs_finite_diff_dq_rad_s": float(np.max(np.abs(q_speed))),
        "reference_peak_racket_speed_m_s": peak_racket_speed,
        "note": "纯描述性统计，不代表真机限值或验收判据。",
    }


def _extract_trajectory(
    x: np.ndarray,
    u: np.ndarray,
    trajectory_source: Literal["actual", "desired"],
) -> tuple[np.ndarray, np.ndarray]:
    """按轨迹来源提取重演位置序列与参考速度序列。"""
    q_actual = x[:, :_N_JOINTS]
    if trajectory_source == "desired":
        q_model = np.vstack([q_actual[0:1, :], u])
    else:
        q_model = q_actual
    return q_model, x[:, _N_JOINTS:_N_STATE]


# ---------------------------------------------------------------------------
# 转换：主入口
# ---------------------------------------------------------------------------


def convert_v12_episode_to_bundle(
    episode_dir: Path,
    profile: RobotProfile,
    *,
    trajectory_source: Literal["actual", "desired"] = "actual",
    require_clean_episode: bool = True,
    require_active_hit: bool = True,
) -> R1DReplayBundle:
    """把受控 V12 ``position`` 产物转换为阶段 5A 自证重演 bundle。

    读取全程在单个 :class:`ArtifactReadSession` 内完成，并通过
    :func:`load_episode_artifacts` 复用 E-002 场景快照校验；转换不修改源目录。

    Args:
        episode_dir: V12 产物目录（含 ``artifact_commit.json`` 的受控提交）。
        profile: R1D 机器人描述（``robot_id`` 与主动关节顺序的事实来源）。
        trajectory_source: ``"actual"`` 取状态前缀 ``X[:, :7]``；``"desired"``
            取 ``np.vstack([X[0:1, :7], U])``。
        require_clean_episode: 是否拒绝携带失败/执行停止归因的回合。
        require_active_hit: 是否拒绝非 active 物理命中回合（关闭时
            ``provenance["allow_non_hit"]`` 记为 ``True``）。

    Returns:
        校验通过、数组只读的 :class:`R1DReplayBundle`。

    Raises:
        ValueError: ``trajectory_source`` 不是合法字面量。
        R1DStage5ConversionError: 源产物不满足准入条件，拒绝码见模块 docstring。
    """
    if trajectory_source not in ("actual", "desired"):
        raise ValueError(f"trajectory_source 非法：{trajectory_source!r}")
    directory = Path(episode_dir)
    if not directory.is_dir():
        raise _conversion("not_a_directory", f"输入不是产物目录：{directory}")

    try:
        with ArtifactReadSession(directory) as session:
            view = session.load_view()
            if view.legacy:
                raise _conversion(
                    "uncommitted_or_legacy_artifact",
                    f"目录不是新协议受控产物（legacy 或未提交）：{directory}",
                )
            payload = dict(view.payload)
            _require_episode_schema(payload, directory)
            _require_artifact_evidence(directory, view.generation_id)
            _require_robot_id(payload, profile)
            side, joint_names = _require_joint_layout(payload, profile)
            _require_control_mode(payload)
            _require_complete_episode(payload)
            if require_clean_episode:
                _require_clean_episode(payload)
            if require_active_hit:
                _require_active_hit(payload)
            x, u, time, dt = _require_arrays(view.arrays, payload)
            q_model, dq_reference = _extract_trajectory(x, u, trajectory_source)
            racket_pos = _racket_pos_array(view.arrays, x.shape[0])
            t_s = time - time[0]
            provenance = _build_provenance(
                payload=payload,
                manifest=view.manifest,
                generation_id=str(view.generation_id),
                require_active_hit=require_active_hit,
            )
            kinematic = _build_kinematic_summary(q_model, t_s, racket_pos)
    except R1DStage5ConversionError:
        raise
    except ArtifactBusyError as exc:
        raise _conversion(
            "uncommitted_or_legacy_artifact", f"产物目录被占用：{directory}：{exc}"
        ) from exc
    except IncompleteArtifactError as exc:
        raise _conversion(
            "uncommitted_or_legacy_artifact",
            f"产物目录存在发布中断标记：{directory}：{exc}",
        ) from exc
    except ArtifactIntegrityError as exc:
        raise _conversion(
            "artifact_integrity_error", f"产物完整性校验失败：{directory}：{exc}"
        ) from exc
    except FileNotFoundError as exc:
        raise _conversion(
            "not_a_directory", f"产物目录缺少必需文件：{directory}：{exc}"
        ) from exc
    except ValueError as exc:
        raise _conversion(
            "artifact_integrity_error", f"产物内容无法解析：{directory}：{exc}"
        ) from exc

    return R1DReplayBundle(
        schema=R1D_STAGE5_BUNDLE_SCHEMA,
        stage5_converted=True,
        robot_id=_R1D_ROBOT_ID,
        side=side,
        joint_names=joint_names,
        source_control_mode="position",
        trajectory_source=trajectory_source,
        n_frames=int(q_model.shape[0]),
        original_dt_s=float(dt),
        original_duration_s=float(t_s[-1]),
        q_model_rad=q_model,
        t_s=t_s,
        dq_reference_rad_s=dq_reference,
        provenance=provenance,
        kinematic_summary=kinematic,
    )


def _require_artifact_evidence(directory: Path, generation_id: str | None) -> None:
    """复用 ``load_episode_artifacts`` 完成 E-002 场景快照校验并核对代标识。"""
    try:
        artifacts = load_episode_artifacts(directory)
    except R1DStage5ConversionError:
        raise
    except ArtifactIntegrityError as exc:
        raise _conversion(
            "artifact_integrity_error", f"E-002 产物证据校验失败：{directory}：{exc}"
        ) from exc
    except ValueError as exc:
        raise _conversion(
            "invalid_array_shape", f"产物数组/结构不可用：{directory}：{exc}"
        ) from exc
    if artifacts.generation_id is None or artifacts.generation_id != generation_id:
        raise _conversion(
            "artifact_integrity_error",
            f"代标识不一致：读视图={generation_id!r}，"
            f"独立读取={artifacts.generation_id!r}",
        )


# ---------------------------------------------------------------------------
# 写盘
# ---------------------------------------------------------------------------


def _validate_bundle_for_write(bundle: R1DReplayBundle) -> None:
    """写盘前校验 bundle 元数据与数组自洽性。

    Raises:
        ValueError: schema/标识/数组形状/时间轴等不满足 bundle v1 契约。
    """
    if bundle.schema != R1D_STAGE5_BUNDLE_SCHEMA:
        raise ValueError(f"bundle schema 非法：{bundle.schema!r}")
    if bundle.stage5_converted is not True:
        raise ValueError("bundle.stage5_converted 必须为 True")
    if bundle.robot_id != _R1D_ROBOT_ID:
        raise ValueError(f"bundle.robot_id 非法：{bundle.robot_id!r}")
    if bundle.side not in ("left", "right"):
        raise ValueError(f"bundle.side 非法：{bundle.side!r}")
    joint_names = tuple(bundle.joint_names)
    if len(joint_names) != _N_JOINTS:
        raise ValueError(f"bundle.joint_names 长度应为 {_N_JOINTS}")
    if any(not name.startswith(f"{bundle.side}_") for name in joint_names):
        raise ValueError("bundle.joint_names 与 side 前缀不一致")
    if bundle.source_control_mode != "position":
        raise ValueError("bundle.source_control_mode 一期只支持 position")
    if bundle.trajectory_source not in ("actual", "desired"):
        raise ValueError(f"bundle.trajectory_source 非法：{bundle.trajectory_source!r}")
    q_model = _finite_array(bundle.q_model_rad)
    t_s = _finite_array(bundle.t_s)
    dq_reference = _finite_array(bundle.dq_reference_rad_s)
    n_frames = int(bundle.n_frames)
    if n_frames < 2:
        raise ValueError(f"bundle.n_frames 至少为 2，实际 {n_frames}")
    if q_model.shape != (n_frames, _N_JOINTS):
        raise ValueError(f"q_model_rad 形状应为 {(n_frames, _N_JOINTS)}，实际 {q_model.shape}")
    if dq_reference.shape != (n_frames, _N_JOINTS):
        raise ValueError(
            f"dq_reference_rad_s 形状应为 {(n_frames, _N_JOINTS)}，实际 {dq_reference.shape}"
        )
    if t_s.shape != (n_frames,):
        raise ValueError(f"t_s 形状应为 {(n_frames,)}，实际 {t_s.shape}")
    if not (
        np.all(np.isfinite(q_model))
        and np.all(np.isfinite(t_s))
        and np.all(np.isfinite(dq_reference))
    ):
        raise ValueError("bundle 数组含 NaN/Inf")
    dt = float(bundle.original_dt_s)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"bundle.original_dt_s 非法：{dt!r}")
    steps = np.diff(t_s)
    if t_s[0] != 0.0 or np.any(steps <= 0.0) or float(
        np.max(np.abs(steps - dt))
    ) > _DT_TOLERANCE_S:
        raise ValueError("bundle 时间轴非严格均匀递增或未从 0 开始")
    if not np.isclose(
        float(bundle.original_duration_s), float(t_s[-1]), rtol=0.0, atol=1e-12
    ):
        raise ValueError("bundle.original_duration_s 与 t_s[-1] 不一致")
    if not isinstance(bundle.provenance, Mapping):
        raise TypeError("bundle.provenance 必须是映射")
    if not isinstance(bundle.kinematic_summary, Mapping):
        raise TypeError("bundle.kinematic_summary 必须是映射")


def _bundle_metadata(
    bundle: R1DReplayBundle, npz_sha256: str
) -> dict[str, Any]:
    """组装 bundle JSON 元数据（不含无法自包含的 ``json_sha256``）。"""
    return {
        "schema": bundle.schema,
        "stage5_converted": bool(bundle.stage5_converted),
        "robot_id": bundle.robot_id,
        "side": bundle.side,
        "joint_names": list(bundle.joint_names),
        "source_control_mode": bundle.source_control_mode,
        "trajectory_source": bundle.trajectory_source,
        "n_frames": int(bundle.n_frames),
        "original_dt_s": float(bundle.original_dt_s),
        "original_duration_s": float(bundle.original_duration_s),
        "npz_filename": BUNDLE_NPZ_NAME,
        "npz_sha256": npz_sha256,
        "provenance": dict(bundle.provenance),
        "kinematic_summary": dict(bundle.kinematic_summary),
    }


def _write_bundle_npz(path: Path, bundle: R1DReplayBundle) -> None:
    """把三个数组写入 NPZ（``allow_pickle=False`` 读取语义，无对象数组）。"""
    with path.open("wb") as handle:
        np.savez(
            handle,
            q_model_rad=_finite_array(bundle.q_model_rad),
            t_s=_finite_array(bundle.t_s),
            dq_reference_rad_s=_finite_array(bundle.dq_reference_rad_s),
        )


def _write_bundle_json(path: Path, metadata: Mapping[str, Any]) -> None:
    """把 bundle 元数据写成 UTF-8 JSON（缩进 2、禁 NaN、末尾换行）。"""
    text = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def write_r1d_replay_bundle(bundle: R1DReplayBundle, output_dir: Path) -> Path:
    """把 bundle 原子写入 ``output_dir`` 并返回该目录。

    先在目标同父目录创建临时暂存目录写完全部文件，复用
    :func:`load_r1d_replay_bundle` 对暂存内容做完整自校验（含 NPZ 字节 SHA256
    精确比对），最后用 ``os.replace`` 原子替换到目标路径；任何失败都会清理
    暂存目录，绝不留半成品。

    Args:
        bundle: 已转换的只读 bundle。
        output_dir: 目标 bundle 目录；已存在且非空时拒绝覆盖。

    Returns:
        实际发布成功的 bundle 目录（``Path(output_dir)``）。

    Raises:
        FileExistsError: 目标路径已存在（非空目录、普通文件或符号链接）。
        ValueError: bundle 元数据/数组不满足 v1 契约，或 JSON 无法安全序列化。
        OSError: 文件系统写入/替换失败。
    """
    target = Path(output_dir)
    if target.is_symlink() or target.exists():
        if target.is_symlink() or not target.is_dir():
            raise FileExistsError(f"bundle 目标已存在且不是可替换目录：{target}")
        if any(target.iterdir()):
            raise FileExistsError(f"bundle 目标目录已存在且非空：{target}")
    _validate_bundle_for_write(bundle)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=str(target.parent))
    )
    try:
        npz_path = staging / BUNDLE_NPZ_NAME
        json_path = staging / BUNDLE_JSON_NAME
        _write_bundle_npz(npz_path, bundle)
        npz_sha256 = _sha256_file(npz_path)
        _write_bundle_json(json_path, _bundle_metadata(bundle, npz_sha256))
        json_sha256 = _sha256_file(json_path)
        # 自校验：以加载器完整复核暂存目录（形状/有限性/时间轴/NPZ SHA256）。
        load_r1d_replay_bundle(staging)
        os.replace(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _LOGGER.info(
        "R1D 阶段 5A replay bundle 已发布：%s（npz_sha256=%s，json_sha256=%s）",
        target,
        npz_sha256,
        json_sha256,
    )
    return target


# ---------------------------------------------------------------------------
# 加载
# ---------------------------------------------------------------------------


def _load_bundle_arrays(data: bytes) -> dict[str, np.ndarray]:
    """从 NPZ 字节物化三个数组（``allow_pickle=False``）。"""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = {
                name: np.array(archive[name], copy=True) for name in archive.files
            }
    except (OSError, ValueError) as exc:
        raise _bundle_error(
            "bundle_integrity_error", f"bundle NPZ 无法解析：{exc}"
        ) from exc
    if set(arrays) != set(_BUNDLE_ARRAY_KEYS):
        raise _bundle_error(
            "bundle_integrity_error",
            f"bundle NPZ 数组键非法：{sorted(arrays)}",
        )
    return arrays


def _require_bundle_metadata_number(
    metadata: Mapping[str, Any], key: str
) -> float:
    """读取 bundle JSON 中的有限数值字段。"""
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _bundle_error("bundle_integrity_error", f"bundle.{key} 非数值：{value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise _bundle_error("bundle_integrity_error", f"bundle.{key} 非有限：{value!r}")
    return number


def _bundle_from_metadata(
    metadata: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    npz_sha256: str,
    json_sha256: str,
) -> R1DReplayBundle:
    """校验 bundle 元数据与数组后构造只读数据视图。

    Raises:
        R1DStage5BundleError: 任何字段/数组漂移均为 ``bundle_integrity_error``。
    """
    try:
        if metadata.get("schema") != R1D_STAGE5_BUNDLE_SCHEMA:
            raise _bundle_error(
                "bundle_integrity_error",
                f"bundle schema 非法：{metadata.get('schema')!r}",
            )
        if metadata.get("stage5_converted") is not True:
            raise _bundle_error(
                "bundle_integrity_error",
                "bundle.stage5_converted 必须为 True",
            )
        if metadata.get("robot_id") != _R1D_ROBOT_ID:
            raise _bundle_error(
                "bundle_integrity_error",
                f"bundle.robot_id 非法：{metadata.get('robot_id')!r}",
            )
        side = metadata.get("side")
        if side not in ("left", "right"):
            raise _bundle_error(
                "bundle_integrity_error", f"bundle.side 非法：{side!r}"
            )
        raw_names = metadata.get("joint_names")
        if not isinstance(raw_names, list) or not all(
            isinstance(name, str) for name in raw_names
        ):
            raise _bundle_error(
                "bundle_integrity_error", "bundle.joint_names 必须是字符串列表"
            )
        joint_names = tuple(str(name) for name in raw_names)
        if len(joint_names) != _N_JOINTS or any(
            not name.startswith(f"{side}_") for name in joint_names
        ):
            raise _bundle_error(
                "bundle_integrity_error",
                "bundle.joint_names 长度或侧别前缀非法",
            )
        if metadata.get("source_control_mode") != "position":
            raise _bundle_error(
                "bundle_integrity_error",
                f"bundle.source_control_mode 非法："
                f"{metadata.get('source_control_mode')!r}",
            )
        trajectory_source = metadata.get("trajectory_source")
        if trajectory_source not in ("actual", "desired"):
            raise _bundle_error(
                "bundle_integrity_error",
                f"bundle.trajectory_source 非法：{trajectory_source!r}",
            )
        n_frames_raw = metadata.get("n_frames")
        if isinstance(n_frames_raw, bool) or not isinstance(n_frames_raw, int):
            raise _bundle_error(
                "bundle_integrity_error", f"bundle.n_frames 非法：{n_frames_raw!r}"
            )
        n_frames = int(n_frames_raw)
        dt = _require_bundle_metadata_number(metadata, "original_dt_s")
        duration = _require_bundle_metadata_number(metadata, "original_duration_s")
        if dt <= 0.0:
            raise _bundle_error(
                "bundle_integrity_error", f"bundle.original_dt_s 非正：{dt!r}"
            )
        if metadata.get("npz_filename") != BUNDLE_NPZ_NAME:
            raise _bundle_error(
                "bundle_integrity_error",
                f"bundle.npz_filename 非法：{metadata.get('npz_filename')!r}",
            )
        recorded_npz_sha = metadata.get("npz_sha256")
        if not isinstance(recorded_npz_sha, str) or recorded_npz_sha != npz_sha256:
            raise _bundle_error(
                "bundle_integrity_error",
                "bundle NPZ SHA256 与磁盘字节不一致",
            )
        provenance = metadata.get("provenance")
        if not isinstance(provenance, Mapping):
            raise _bundle_error(
                "bundle_integrity_error", "bundle.provenance 必须是映射"
            )
        kinematic = metadata.get("kinematic_summary")
        if not isinstance(kinematic, Mapping):
            raise _bundle_error(
                "bundle_integrity_error", "bundle.kinematic_summary 必须是映射"
            )
        q_model = _finite_array(arrays["q_model_rad"])
        t_s = _finite_array(arrays["t_s"])
        dq_reference = _finite_array(arrays["dq_reference_rad_s"])
        if q_model.shape != (n_frames, _N_JOINTS):
            raise _bundle_error(
                "bundle_integrity_error",
                f"q_model_rad 形状应为 {(n_frames, _N_JOINTS)}，实际 {q_model.shape}",
            )
        if dq_reference.shape != (n_frames, _N_JOINTS):
            raise _bundle_error(
                "bundle_integrity_error",
                f"dq_reference_rad_s 形状应为 {(n_frames, _N_JOINTS)}，"
                f"实际 {dq_reference.shape}",
            )
        if t_s.shape != (n_frames,):
            raise _bundle_error(
                "bundle_integrity_error",
                f"t_s 形状应为 {(n_frames,)}，实际 {t_s.shape}",
            )
        if not (
            np.all(np.isfinite(q_model))
            and np.all(np.isfinite(t_s))
            and np.all(np.isfinite(dq_reference))
        ):
            raise _bundle_error(
                "bundle_integrity_error", "bundle 数组含 NaN/Inf"
            )
        steps = np.diff(t_s)
        if (
            t_s[0] != 0.0
            or np.any(steps <= 0.0)
            or float(np.max(np.abs(steps - dt))) > _DT_TOLERANCE_S
        ):
            raise _bundle_error(
                "bundle_integrity_error", "bundle 时间轴非严格均匀递增或未从 0 开始"
            )
        if not np.isclose(duration, float(t_s[-1]), rtol=0.0, atol=1e-12):
            raise _bundle_error(
                "bundle_integrity_error",
                "bundle.original_duration_s 与 t_s[-1] 不一致",
            )
        return R1DReplayBundle(
            schema=R1D_STAGE5_BUNDLE_SCHEMA,
            stage5_converted=True,
            robot_id=_R1D_ROBOT_ID,
            side=side,
            joint_names=joint_names,
            source_control_mode="position",
            trajectory_source=trajectory_source,
            n_frames=n_frames,
            original_dt_s=dt,
            original_duration_s=duration,
            q_model_rad=q_model,
            t_s=t_s,
            dq_reference_rad_s=dq_reference,
            provenance=provenance,
            kinematic_summary=kinematic,
            npz_sha256=npz_sha256,
            json_sha256=json_sha256,
        )
    except R1DStage5BundleError:
        raise
    except (TypeError, ValueError) as exc:
        raise _bundle_error(
            "bundle_integrity_error", f"bundle 内容无法校验：{exc}"
        ) from exc


def _contains_unconverted_artifact(directory: Path) -> bool:
    """判定目录是否含未转换的仿真产物特征文件。"""
    return any((directory / name).is_file() for name in _UNCONVERTED_NAMES)


def load_r1d_replay_bundle(bundle_dir: Path) -> R1DReplayBundle:
    """加载并完整自校验阶段 5A replay bundle。

    校验顺序：路径形态（目录/符号链接/未转换产物）→ 两文件符号链接 →
    JSON 结构 → NPZ 字节 SHA256 精确比对 → 数组形状/有限性/时间轴复核。
    任何结构或字节漂移都以 ``bundle_integrity_error`` 拒绝。

    Args:
        bundle_dir: bundle 目录。

    Returns:
        只读 :class:`R1DReplayBundle`（``npz_sha256``/``json_sha256`` 为磁盘
        字节真实 SHA256）。

    Raises:
        R1DStage5BundleError: 4 个拒绝码之一，见模块 docstring。
    """
    target = Path(bundle_dir)
    if not target.exists() and not target.is_symlink():
        raise _bundle_error("not_a_directory", f"bundle 目录不存在：{target}")
    if target.is_symlink():
        raise _bundle_error(
            "symlink_forbidden", f"bundle 目录不得为符号链接：{target}"
        )
    if not target.is_dir():
        if target.suffix == ".npz":
            raise _bundle_error(
                "unconverted_simulation_artifact",
                f"直接传入裸 NPZ 不是合法 bundle：{target}",
            )
        raise _bundle_error("not_a_directory", f"bundle 路径不是目录：{target}")
    json_path = target / BUNDLE_JSON_NAME
    npz_path = target / BUNDLE_NPZ_NAME
    if json_path.is_symlink() or npz_path.is_symlink():
        raise _bundle_error(
            "symlink_forbidden", f"bundle 受控文件不得为符号链接：{target}"
        )
    if not json_path.is_file():
        if _contains_unconverted_artifact(target):
            raise _bundle_error(
                "unconverted_simulation_artifact",
                f"目录是未转换的仿真产物（缺 {BUNDLE_JSON_NAME}）：{target}",
            )
        raise _bundle_error(
            "not_a_directory", f"目录缺少 bundle 元数据：{target}"
        )
    if not npz_path.is_file():
        raise _bundle_error(
            "bundle_integrity_error", f"bundle 缺少数组文件：{npz_path}"
        )
    try:
        json_bytes = json_path.read_bytes()
        npz_bytes = npz_path.read_bytes()
        metadata = json.loads(json_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise _bundle_error(
            "bundle_integrity_error", f"bundle 元数据无法读取/解析：{exc}"
        ) from exc
    if not isinstance(metadata, Mapping):
        raise _bundle_error(
            "bundle_integrity_error", "bundle JSON 顶层必须是对象"
        )
    arrays = _load_bundle_arrays(npz_bytes)
    return _bundle_from_metadata(
        metadata,
        arrays,
        npz_sha256=hashlib.sha256(npz_bytes).hexdigest(),
        json_sha256=hashlib.sha256(json_bytes).hexdigest(),
    )
