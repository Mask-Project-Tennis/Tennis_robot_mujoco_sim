"""R1D 阶段 5B 轨迹重演执行器（重采样预检 + 升余弦 pre_motion + 驱动安全重演）。

本模块是“阶段 5 转换后的重演 bundle → 单次真机位置重演尝试”的集成边界：
接收**已注入传输层**的 ``UnitreeR1DInterface``（驱动必须 CLOSED）、已冻结的
``R1DTrajectoryReplayConfig`` 与只读 ``R1DReplayBundle``，在**连接硬件之前**完成
重采样与整轨迹预检（越界/超速/槽位覆盖/身份不一致一律显式拒绝），随后执行
“连接 → 新鲜锚点 → 初始偏差检查 → pre_motion 合流预检 → activate → 按绝对
控制节拍发送 → 有限停止确认 → 清理”的完整生命周期，最后把证据快照交给既有
纯评估层（``diagnostics.replay_evaluation``）判定并写盘。

设计纪律（与 acceptance.py 同一套原语，不复制实现）：

- 连接前零副作用：预检拒绝时零目录、零连接、零激活、零发布；
- 发送节拍以注入时钟的绝对时刻为基准（不漂移），每帧记录真实调用开始/返回
  时刻（``SendRecord``）；
- 任一发送失败/状态离开 ACTIVE/异常/中断立即停止发送后续帧，只做**有限停止**
  （绝不回起始位/零位、不重试）；停止阈值判定留给评估层，本模块只记录事实；
- 写盘失败一律把 pass 降级 fail 并记录 ``artifact_write_error``（与既有验收
  语义一致），``aborted`` 优先于 ``fail``；
- import 期不加载 SDK/MuJoCo、不起线程、不读写文件。
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from src.real.r1d.acceptance import (
    _ACCEPTANCE_SEND_CODE_NAMES,
    _CYCLONEDDS_DISTRIBUTION,
    _INSTALLED_SDK_DISTRIBUTION,
    _MOTION_SETTLE_SAMPLES,
    R1D_ACCEPTANCE_SCHEMA_VERSION,
    R1D_ACCEPTANCE_SDK_IDENTITY,
    _activate_for_motion,
    _append_status_event,
    _CaseEvidence,
    _connect_for_case,
    _default_clock,
    _drain_case_publishes,
    _drain_publish_records,
    _error_sample_row,
    _frame_sample_row,
    _git_worktree_dirty,
    _installed_distribution_version,
    _make_default_wait_until,
    _read_frame_state,
    _resolve_driver_parameters,
    _resolve_evidence_kind,
    _resolve_frame_aligned,
    _resolve_full_state_available,
    _resolve_protocol_manifest,
    _resolve_shared_clock,
    _sample_motion_state,
    _SdkEventRecorder,
    _send_motion_target,
    _shutdown,
    _stop_info,
    _utc_now_iso,
    _validate_acceptance_binding,
)
from src.real.r1d.diagnostics.records import (
    AcceptanceAttemptIdentity,
    AcceptanceProvenance,
    StopInfo,
    snapshot_acceptance_records,
    snapshot_records,
)
from src.real.r1d.diagnostics.replay_config import R1DTrajectoryReplayConfig
from src.real.r1d.diagnostics.replay_evaluation import (
    R1D_REPLAY_SUMMARY_FILENAME,
    R1DReplayPhaseWindow,
    build_replay_summary,
    evaluate_trajectory_replay,
)
from src.real.r1d.diagnostics.writing import write_acceptance_artifacts
from src.real.r1d.r1d_command_policy import (
    R1DCommandPolicy,
    R1DCommandPolicyError,
    R1DSlotHold,
)
from src.real.r1d.r1d_config import (
    R1D_ARM_JOINT_COUNT,
    R1DHardwareConfig,
    validate_r1d_hardware_config,
)
from src.real.r1d.r1d_diagnostics import _git_commit_sha
from src.real.r1d.r1d_mapping import R1DJointMapping
from src.real.r1d.r1d_types import R1DSdkEventSource
from src.real.r1d.stage5_bundle import R1D_STAGE5_BUNDLE_SCHEMA, R1DReplayBundle
from src.real.r1d.unitree_r1d_interface import UnitreeR1DInterface
from src.real.resample_strategy import InterpolatingResampler
from src.robot.robot_profile import RobotProfile

logger = logging.getLogger(__name__)

#: 轨迹来源合法取值（与阶段 5A bundle 契约一致）。
_REPLAY_TRAJECTORY_SOURCES: tuple[str, ...] = ("actual", "desired")

#: 重演主段判定所需的全部关节数（模型序 7 关节）。
_REPLAY_ARM_JOINT_COUNT = R1D_ARM_JOINT_COUNT

#: 浮点等价容差（与 acceptance 绑定核对口径一致）。
_FLOAT_REL_TOL = 1e-9
_FLOAT_ABS_TOL = 1e-12


class R1DTrajectoryPrecheckError(ValueError):
    """连接硬件之前的轨迹重演预检拒绝。

    覆盖重采样失败、整轨迹位置/速度越界、槽位策略覆盖不完整、bundle/config/
    hardware/profile 身份或冻结校准不一致等场景。该异常在**任何副作用之前**
    抛出：不创建 attempt 目录、不连接传输层、不激活、不发布。
    """


@dataclass(frozen=True)
class R1DPlannedReplayTrajectory:
    """重采样预检通过后的可执行重演轨迹（只读数据视图）。

    Args:
        q_replay_model: 重采样后的模型序关节位置序列 ``(M, 7)``（rad）；
            ``M >= 2``，首帧为原轨迹首帧、末帧为真实采样点（不外推）。
        t_replay_s: 与 ``q_replay_model`` 同长的相对时间轴 ``(M,)``（秒），
            从 0 开始、严格递增、以 ``control_period_s`` 为间隔。
        speed_factor: 本次重演使用的时间拉伸倍率（``(0, 1]``）。
        control_period_s: 控制周期（秒，来自 hardware 配置）。
        max_abs_sdk_dq_rad_s: SDK 侧逐帧差分隐含速度的最大绝对值（rad/s，
            手性/偏置换算后真实下发速度，不按模型空间近似）。
        dq_utilization_ratio: 峰值隐含速度相对各关节 ``dq_limit`` 的最大
            利用率（无量纲；``<= 1`` 才允许执行）。
        suggested_max_speed_factor: 若需降速才满足限值时的建议倍率
            （``min(speed_factor, speed_factor / max(ratio, eps))``，``> 0``
            且不超过当前 ``speed_factor``）。

    Raises:
        ValueError: 数组形状/数值/时间轴不合法（构造期显式拒绝）。
    """

    q_replay_model: np.ndarray
    t_replay_s: np.ndarray
    speed_factor: float
    control_period_s: float
    max_abs_sdk_dq_rad_s: float
    dq_utilization_ratio: float
    suggested_max_speed_factor: float

    def __post_init__(self) -> None:
        q_values = np.array(self.q_replay_model, dtype=np.float64, copy=True)
        t_values = np.array(self.t_replay_s, dtype=np.float64, copy=True)
        if q_values.ndim != 2 or q_values.shape[1] != _REPLAY_ARM_JOINT_COUNT:
            raise ValueError(
                "重演轨迹 q_replay_model 必须是 "
                f"(M, {_REPLAY_ARM_JOINT_COUNT}) 数组，实际形状 {q_values.shape}"
            )
        if q_values.shape[0] < 2:
            raise ValueError(
                "重演轨迹至少需要 2 帧（重演主段首帧不重复发送）"
            )
        if t_values.shape != (q_values.shape[0],):
            raise ValueError(
                "重演轨迹 t_replay_s 必须与 q_replay_model 同帧数，实际 "
                f"{t_values.shape} vs {q_values.shape[0]}"
            )
        if not bool(np.all(np.isfinite(q_values))) or not bool(
            np.all(np.isfinite(t_values))
        ):
            raise ValueError("重演轨迹数组必须全部为有限数值")
        if abs(float(t_values[0])) > _FLOAT_ABS_TOL:
            raise ValueError(
                f"重演轨迹时间轴必须从 0 开始，实际首元素 {float(t_values[0])!r}"
            )
        if not bool(np.all(np.diff(t_values) > 0.0)):
            raise ValueError("重演轨迹时间轴必须严格递增")
        for name in (
            "speed_factor",
            "control_period_s",
            "max_abs_sdk_dq_rad_s",
            "dq_utilization_ratio",
            "suggested_max_speed_factor",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"重演轨迹字段 {name} 必须是数值")
            if not math.isfinite(float(value)):
                raise ValueError(f"重演轨迹字段 {name} 必须是有限数值")
        if not 0.0 < float(self.speed_factor) <= 1.0:
            raise ValueError(
                f"重演轨迹 speed_factor 必须在 (0, 1] 内，实际 {self.speed_factor!r}"
            )
        if float(self.control_period_s) <= 0.0:
            raise ValueError("重演轨迹 control_period_s 必须为正数")
        if float(self.max_abs_sdk_dq_rad_s) < 0.0:
            raise ValueError("重演轨迹 max_abs_sdk_dq_rad_s 必须非负")
        if float(self.dq_utilization_ratio) < 0.0:
            raise ValueError("重演轨迹 dq_utilization_ratio 必须非负")
        if not 0.0 < float(self.suggested_max_speed_factor) <= 1.0:
            raise ValueError(
                "重演轨迹 suggested_max_speed_factor 必须在 (0, 1] 内，实际 "
                f"{self.suggested_max_speed_factor!r}"
            )
        q_values.setflags(write=False)
        t_values.setflags(write=False)
        object.__setattr__(self, "q_replay_model", q_values)
        object.__setattr__(self, "t_replay_s", t_values)
        object.__setattr__(self, "speed_factor", float(self.speed_factor))
        object.__setattr__(self, "control_period_s", float(self.control_period_s))
        object.__setattr__(
            self, "max_abs_sdk_dq_rad_s", float(self.max_abs_sdk_dq_rad_s)
        )
        object.__setattr__(
            self, "dq_utilization_ratio", float(self.dq_utilization_ratio)
        )
        object.__setattr__(
            self, "suggested_max_speed_factor", float(self.suggested_max_speed_factor)
        )


# ---------------------------------------------------------------------------
# 小工具：数值核对、SDK 换算、速度指标
# ---------------------------------------------------------------------------


def _require_precheck_inputs(
    bundle: R1DReplayBundle,
    config: R1DTrajectoryReplayConfig,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
    slot_policies: Mapping[int, R1DSlotHold],
) -> None:
    """预检入口的纯类型校验（不做数值判断，不产生副作用）。"""
    if not isinstance(bundle, R1DReplayBundle):
        raise TypeError(
            f"bundle 必须是 R1DReplayBundle，实际 {type(bundle).__name__}"
        )
    if not isinstance(config, R1DTrajectoryReplayConfig):
        raise TypeError(
            "config 必须是 R1DTrajectoryReplayConfig，实际 "
            f"{type(config).__name__}"
        )
    if not isinstance(hardware, R1DHardwareConfig):
        raise TypeError(
            f"hardware 必须是 R1DHardwareConfig，实际 {type(hardware).__name__}"
        )
    if not isinstance(profile, RobotProfile):
        raise TypeError(f"profile 必须是 RobotProfile，实际 {type(profile).__name__}")
    if not isinstance(slot_policies, Mapping):
        raise TypeError(
            f"slot_policies 必须是槽位映射，实际 {type(slot_policies).__name__}"
        )


def _isclose(left: float, right: float) -> bool:
    """按验收绑定核对口径判定两个浮点是否等价。"""
    return math.isclose(
        float(left), float(right), rel_tol=_FLOAT_REL_TOL, abs_tol=_FLOAT_ABS_TOL
    )


def _check_config_numbers(config: R1DTrajectoryReplayConfig) -> None:
    """校验冻结重演配置的数值域（失败一律连接前预检拒绝）。"""
    problems: list[str] = []
    for name in (
        "control_period_s",
        "sample_period_s",
        "pre_motion_duration_s",
        "stop_hold_duration_s",
        "publish_deadline_s",
        "tracking_error_limit_rad",
        "position_reached_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "max_initial_deviation_rad",
    ):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"重演配置字段 {name} 必须是数值，实际 {value!r}")
        number = float(value)
        if not math.isfinite(number):
            problems.append(f"重演配置字段 {name} 必须是有限数值，实际 {value!r}")
        elif name != "max_initial_deviation_rad" and number <= 0.0:
            problems.append(f"重演配置字段 {name} 必须为正数，实际 {value!r}")
        elif name == "max_initial_deviation_rad" and number < 0.0:
            problems.append(f"重演配置字段 {name} 必须非负，实际 {value!r}")
    if isinstance(config.speed_factor, bool) or not isinstance(
        config.speed_factor, (int, float)
    ):
        raise TypeError(
            f"重演配置字段 speed_factor 必须是数值，实际 {config.speed_factor!r}"
        )
    speed_factor = float(config.speed_factor)
    if not math.isfinite(speed_factor) or not 0.0 < speed_factor <= 1.0:
        problems.append(
            "重演配置字段 speed_factor 必须在 (0, 1] 内，实际 "
            f"{config.speed_factor!r}"
        )
    if len(tuple(config.joint_names)) != _REPLAY_ARM_JOINT_COUNT:
        problems.append(
            "重演配置 joint_names 必须是 "
            f"{_REPLAY_ARM_JOINT_COUNT} 个模型序关节名，实际 "
            f"{tuple(config.joint_names)!r}"
        )
    for field_name in ("joint_signs", "joint_offsets_rad"):
        values = getattr(config, field_name)
        if values is None:
            problems.append(f"重演配置 {field_name} 未冻结（null），不能启用运动")
            continue
        if len(tuple(values)) != _REPLAY_ARM_JOINT_COUNT:
            problems.append(
                f"重演配置 {field_name} 长度必须是 {_REPLAY_ARM_JOINT_COUNT}，"
                f"实际 {len(tuple(values))}"
            )
    if problems:
        raise R1DTrajectoryPrecheckError(
            "轨迹重演配置非法（连接前拒绝）：" + "；".join(problems)
        )


def _check_bundle_structure(bundle: R1DReplayBundle) -> None:
    """校验 bundle 的结构、时间轴与数值（失败即连接前预检拒绝）。"""
    problems: list[str] = []
    if bundle.schema != R1D_STAGE5_BUNDLE_SCHEMA:
        problems.append(
            f"bundle schema 必须是 {R1D_STAGE5_BUNDLE_SCHEMA!r}，实际 {bundle.schema!r}"
        )
    if bundle.stage5_converted is not True:
        problems.append("bundle 未标记 stage5_converted=True（未经阶段 5 转换不得送真机）")
    if bundle.source_control_mode != "position":
        problems.append(
            f"bundle source_control_mode 必须是 'position'，实际 {bundle.source_control_mode!r}"
        )
    if bundle.trajectory_source not in _REPLAY_TRAJECTORY_SOURCES:
        problems.append(
            "bundle trajectory_source 必须是 "
            f"{_REPLAY_TRAJECTORY_SOURCES} 之一，实际 {bundle.trajectory_source!r}"
        )
    if len(tuple(bundle.joint_names)) != _REPLAY_ARM_JOINT_COUNT:
        problems.append(
            f"bundle joint_names 必须是 {_REPLAY_ARM_JOINT_COUNT} 个关节名，"
            f"实际 {tuple(bundle.joint_names)!r}"
        )
    q = np.asarray(bundle.q_model_rad, dtype=np.float64)
    t = np.asarray(bundle.t_s, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != _REPLAY_ARM_JOINT_COUNT:
        problems.append(
            f"bundle q_model_rad 形状必须是 (N, {_REPLAY_ARM_JOINT_COUNT})，"
            f"实际 {q.shape}"
        )
    if t.ndim != 1:
        problems.append(f"bundle t_s 必须是一维数组，实际形状 {t.shape}")
    if q.shape[0] != t.size:
        problems.append(
            f"bundle q_model_rad 行数 {q.shape[0]} 与 t_s 长度 {t.size} 不一致"
        )
    if int(bundle.n_frames) != q.shape[0]:
        problems.append(
            f"bundle n_frames={bundle.n_frames} 与数组行数 {q.shape[0]} 不一致"
        )
    if q.shape[0] < 2:
        problems.append(f"bundle 至少需要 2 帧，实际 {q.shape[0]}")
    if not bool(np.all(np.isfinite(q))):
        problems.append("bundle q_model_rad 含 NaN/Inf")
    if not bool(np.all(np.isfinite(t))):
        problems.append("bundle t_s 含 NaN/Inf")
    if t.size >= 2:
        if abs(float(t[0])) > _FLOAT_ABS_TOL:
            problems.append(f"bundle t_s 必须从 0 开始，实际首元素 {float(t[0])!r}")
        diffs = np.diff(t)
        if not bool(np.all(diffs > 0.0)):
            problems.append("bundle t_s 必须严格递增")
        else:
            dt_median = float(np.median(diffs))
            if not bool(
                np.allclose(
                    diffs, dt_median, rtol=0.0, atol=_FLOAT_ABS_TOL
                )
            ):
                problems.append("bundle t_s 必须是均匀步长（重演按固定控制周期发送）")
            if not _isclose(float(bundle.original_dt_s), dt_median):
                problems.append(
                    f"bundle original_dt_s={bundle.original_dt_s!r} 与 t_s 步长 "
                    f"{dt_median!r} 不一致"
                )
        if not _isclose(float(bundle.original_duration_s), float(t[-1])):
            problems.append(
                f"bundle original_duration_s={bundle.original_duration_s!r} 与 "
                f"t_s[-1]={float(t[-1])!r} 不一致"
            )
    if problems:
        raise R1DTrajectoryPrecheckError(
            "重演 bundle 非法（连接前拒绝）：" + "；".join(problems)
        )


def _check_identity(
    bundle: R1DReplayBundle,
    config: R1DTrajectoryReplayConfig,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
    mapping: R1DJointMapping,
) -> None:
    """核对 bundle/config/hardware/profile 的身份、周期与冻结校准一致性。"""
    problems: list[str] = []
    if config.robot_id != hardware.robot_id:
        problems.append(
            f"robot_id 不一致：配置 {config.robot_id!r}，hardware {hardware.robot_id!r}"
        )
    if config.robot_id != profile.robot_id:
        problems.append(
            f"robot_id 不一致：配置 {config.robot_id!r}，profile {profile.robot_id!r}"
        )
    if config.robot_id != bundle.robot_id:
        problems.append(
            f"robot_id 不一致：配置 {config.robot_id!r}，bundle {bundle.robot_id!r}"
        )
    if config.side != hardware.side:
        problems.append(
            f"侧别不一致：配置 {config.side!r}，hardware {hardware.side!r}"
        )
    if config.side != bundle.side:
        problems.append(
            f"侧别不一致：配置 {config.side!r}，bundle {bundle.side!r}"
        )
    profile_names = tuple(profile.active_joint_names)
    if tuple(config.joint_names) != profile_names:
        problems.append(
            "关节名顺序不一致：配置 "
            f"{tuple(config.joint_names)!r}，profile {profile_names!r}"
        )
    if tuple(bundle.joint_names) != tuple(config.joint_names):
        problems.append(
            "关节名顺序不一致：bundle "
            f"{tuple(bundle.joint_names)!r}，配置 {tuple(config.joint_names)!r}"
        )
    hardware_period = hardware.timing.control_period_s
    if hardware_period is None:
        problems.append("hardware timing.control_period_s 未配置（null），不能启用运动")
    elif not _isclose(float(config.control_period_s), float(hardware_period)):
        problems.append(
            f"控制周期不一致：配置 {config.control_period_s!r} s，hardware "
            f"{float(hardware_period)!r} s"
        )
    if tuple(mapping.joint_names) != tuple(config.joint_names):
        problems.append(
            f"映射关节顺序与配置不一致：映射 {tuple(mapping.joint_names)!r}"
        )
    configured_signs = np.asarray(config.joint_signs, dtype=np.float64)
    configured_offsets = np.asarray(config.joint_offsets_rad, dtype=np.float64)
    mapping_signs = np.asarray(mapping.signs, dtype=np.float64)
    mapping_offsets = np.asarray(mapping.offsets_rad, dtype=np.float64)
    if not bool(np.allclose(configured_signs, mapping_signs, rtol=0.0, atol=0.0)):
        problems.append("关节手性不一致：配置 joint_signs 与 hardware 冻结校准不同")
    if not bool(
        np.allclose(
            configured_offsets,
            mapping_offsets,
            rtol=_FLOAT_REL_TOL,
            atol=_FLOAT_ABS_TOL,
        )
    ):
        problems.append(
            "关节零位偏置不一致：配置 joint_offsets_rad 与 hardware 冻结校准不同"
        )
    if problems:
        raise R1DTrajectoryPrecheckError(
            "轨迹重演身份/校准核对失败（连接前拒绝）：" + "；".join(problems)
        )


def _sdk_positions_matrix(
    mapping: R1DJointMapping, q_model: np.ndarray
) -> np.ndarray:
    """把模型序 ``(N, 7)`` 位置批量换算到 SDK 侧（与映射同一合同）。

    换算关系与 :meth:`R1DJointMapping.to_sdk_positions` 完全一致
    （``q_sdk = sign * q_model + offset``，逐关节模型序）；这里批量向量化仅为
    避免在预检路径上逐帧 Python 循环，不引入第二套换算事实。
    """
    signs = np.asarray(mapping.signs, dtype=np.float64)
    offsets = np.asarray(mapping.offsets_rad, dtype=np.float64)
    return np.asarray(q_model, dtype=np.float64) * signs + offsets


def _trajectory_velocity_metrics(
    mapping: R1DJointMapping,
    q_replay_model: np.ndarray,
    hardware: R1DHardwareConfig,
    control_period_s: float,
) -> tuple[float, float]:
    """计算 SDK 侧峰值隐含速度与 dq 利用率（手性/偏置换算后逐帧差分）。

    Args:
        mapping: 模型序→SDK 侧关节映射（手性/偏置唯一来源）。
        q_replay_model: 重采样后的模型序轨迹 ``(M, 7)``。
        hardware: 硬件配置（``limits.dq_limit_rad_s`` 来源）。
        control_period_s: 控制周期（秒）。

    Returns:
        ``(max_abs_sdk_dq_rad_s, dq_utilization_ratio)``；后者为逐关节
        ``峰值隐含速度 / dq_limit`` 的最大值（无运动时 0.0）。
    """
    q_sdk = _sdk_positions_matrix(mapping, q_replay_model)
    deltas = np.abs(np.diff(q_sdk, axis=0)) / float(control_period_s)
    peak_per_joint = np.max(deltas, axis=0)
    limits_map = hardware.limits.dq_limit_rad_s
    if limits_map is None:
        raise R1DTrajectoryPrecheckError(
            "hardware limits.dq_limit_rad_s 未配置（null），不能启用运动"
        )
    limits = np.asarray(
        [float(limits_map[name]) for name in mapping.joint_names], dtype=np.float64
    )
    if not bool(np.all(limits > 0.0)):
        raise R1DTrajectoryPrecheckError(
            "hardware limits.dq_limit_rad_s 必须是正有限值（不静默截断）"
        )
    max_abs_sdk_dq = float(np.max(peak_per_joint)) if peak_per_joint.size else 0.0
    ratio = float(np.max(peak_per_joint / limits))
    return max_abs_sdk_dq, ratio


def _suggestion_text(
    speed_factor: float,
    dq_utilization_ratio: float,
    suggested_max_speed_factor: float,
) -> str:
    """构造“建议安全 speed_factor”消息片段（仅在超速时给出）。"""
    if dq_utilization_ratio <= 1.0 + 1e-12:
        return ""
    return (
        f"；建议安全 speed_factor ≈ {suggested_max_speed_factor:.6f}"
        f"（当前 speed_factor={speed_factor:.6f}，峰值隐含速度利用率 "
        f"{dq_utilization_ratio:.6f}）"
    )


# ---------------------------------------------------------------------------
# 公开入口 1：升余弦 pre_motion 规划
# ---------------------------------------------------------------------------


def plan_r1d_pre_motion(
    q_anchor_model: np.ndarray,
    q_target_start_model: np.ndarray,
    *,
    pre_motion_duration_s: float,
    control_period_s: float,
) -> np.ndarray:
    """生成从实测锚点到重演首帧的升余弦（余弦平滑）pre_motion 序列。

    公式（设计 §4.3.2）：``M_pre = max(1, ceil(pre_motion_duration_s /
    control_period_s))``，``p = m / M_pre``，``s = 0.5 * (1 - cos(pi * p))``，
    ``q_pre[m-1] = q_anchor + s * (q_target_start - q_anchor)``（``m=1..M_pre``）。
    末帧以**精确赋值**等于 ``q_target_start_model``（不是浮点近似）；首帧按
    升余弦第一步前进（``m=1``），当锚点与目标相同时恒等于锚点。

    Args:
        q_anchor_model: 实测锚点（模型序 7 维，rad）。
        q_target_start_model: 重演轨迹首帧目标（模型序 7 维，rad）。
        pre_motion_duration_s: 预运动时长（秒，正有限）。
        control_period_s: 控制周期（秒，正有限）。

    Returns:
        ``(M_pre, 7)`` 的预运动目标序列（新数组，调用方拥有）。

    Raises:
        ValueError: 参数非正/非有限，或输入形状不是 7 维。
    """
    anchor = np.asarray(q_anchor_model, dtype=np.float64)
    target = np.asarray(q_target_start_model, dtype=np.float64)
    if anchor.shape != (_REPLAY_ARM_JOINT_COUNT,):
        raise ValueError(
            f"q_anchor_model 必须是 ({_REPLAY_ARM_JOINT_COUNT},) 数组，"
            f"实际形状 {anchor.shape}"
        )
    if target.shape != (_REPLAY_ARM_JOINT_COUNT,):
        raise ValueError(
            f"q_target_start_model 必须是 ({_REPLAY_ARM_JOINT_COUNT},) 数组，"
            f"实际形状 {target.shape}"
        )
    if not bool(np.all(np.isfinite(anchor))) or not bool(np.all(np.isfinite(target))):
        raise ValueError("pre_motion 输入锚点/目标必须全部为有限数值")
    duration = _require_positive_finite(pre_motion_duration_s, "pre_motion_duration_s")
    period = _require_positive_finite(control_period_s, "control_period_s")
    n_steps = max(1, math.ceil(duration / period))
    indices = np.arange(1, n_steps + 1, dtype=np.float64)
    progress = indices / float(n_steps)
    smooth = 0.5 * (1.0 - np.cos(np.pi * progress))
    delta = target - anchor
    q_pre = anchor[None, :] + smooth[:, None] * delta[None, :]
    # 末帧严格等于目标（精确赋值，避免浮点近似）
    q_pre[-1, :] = target
    return np.asarray(q_pre, dtype=np.float64)


def _require_positive_finite(value: Any, name: str) -> float:
    """要求数值为正有限浮点数（拒绝 bool/NaN/Inf/非正）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是数值，实际 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值，实际 {value!r}")
    if number <= 0.0:
        raise ValueError(f"{name} 必须为正数，实际 {value!r}")
    return number


# ---------------------------------------------------------------------------
# 公开入口 2：重采样 + 整轨迹预检
# ---------------------------------------------------------------------------


def plan_r1d_replay_trajectory(
    bundle: R1DReplayBundle,
    config: R1DTrajectoryReplayConfig,
    *,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
    slot_policies: Mapping[int, R1DSlotHold],
) -> R1DPlannedReplayTrajectory:
    """对重演 bundle 做重采样预检并返回可执行轨迹（零副作用）。

    预检顺序（全部在连接硬件之前，失败一律抛
    :class:`R1DTrajectoryPrecheckError`）：类型 → 配置数值域 → bundle 结构/
    时间轴 → 身份/周期/冻结校准 → 映射构造 → 槽位策略覆盖（28 个非目标槽位
    全部显式覆盖且不覆盖目标槽位）→ 重采样 → SDK 侧速度指标 → 整轨迹
    ``validate_target_sequence``（位置限位 + 单周期步长）预检。

    Args:
        bundle: 阶段 5A 自证重演 bundle（只读）。
        config: 已冻结的重演配置（控制周期唯一来源 hardware 配置）。
        hardware: 已加载的 R1D 硬件配置（motion 级）。
        profile: R1D 单侧 7 关节机器人描述。
        slot_policies: 28 个非目标槽位的显式保持策略（槽位 → ``R1DSlotHold``）。

    Returns:
        ``R1DPlannedReplayTrajectory``：重采样轨迹、时间轴与速度指标。

    Raises:
        TypeError: 入参类型不符。
        R1DTrajectoryPrecheckError: 任一项预检未通过（消息含失败关节、
            超速比与建议安全 ``speed_factor``，如适用）。
    """
    _require_precheck_inputs(bundle, config, hardware, profile, slot_policies)
    _check_config_numbers(config)
    _check_bundle_structure(bundle)

    # 1) hardware 与 profile 的 motion 级一致性（位置/速度限值的唯一来源）。
    try:
        validate_r1d_hardware_config(hardware, profile, purpose="motion")
    except ValueError as error:
        raise R1DTrajectoryPrecheckError(
            "hardware/profile motion 级校验失败（连接前拒绝）：" f"{error}"
        ) from error
    try:
        mapping = R1DJointMapping.from_profile(profile, hardware)
    except ValueError as error:
        raise R1DTrajectoryPrecheckError(
            f"关节映射构造失败（连接前拒绝）：{error}"
        ) from error

    # 2) bundle/config/hardware/profile 身份、周期与冻结校准核对。
    _check_identity(bundle, config, hardware, profile, mapping)

    # 3) 槽位策略覆盖：28 个非目标槽位必须全部显式覆盖且与目标槽位无重叠。
    try:
        policy = R1DCommandPolicy(hardware, profile, slot_policies=slot_policies)
        policy._resolve_non_target_holds(
            np.asarray(mapping.sdk_indices, dtype=np.intp)
        )
    except (R1DCommandPolicyError, ValueError) as error:
        raise R1DTrajectoryPrecheckError(
            "槽位策略预检失败（连接前拒绝，activate 前必须显式覆盖全部非目标"
            f"槽位）：{error}"
        ) from error

    # 4) 重采样：时间轴拉伸 1/speed_factor，按控制周期均匀采样，端点来自真实
    #    采样点（不外推）。
    speed_factor = float(config.speed_factor)
    control_period_s = float(config.control_period_s)
    try:
        q_replay, t_replay = InterpolatingResampler().resample(
            np.asarray(bundle.q_model_rad, dtype=np.float64),
            np.asarray(bundle.t_s, dtype=np.float64),
            speed_factor,
            target_dt=control_period_s,
        )
    except ValueError as error:
        raise R1DTrajectoryPrecheckError(
            f"轨迹重采样失败（连接前拒绝）：{error}"
        ) from error
    q_replay = np.asarray(q_replay, dtype=np.float64)
    t_replay = np.asarray(t_replay, dtype=np.float64)
    expected_end = float(bundle.original_duration_s) / speed_factor
    resample_problems: list[str] = []
    if q_replay.ndim != 2 or q_replay.shape[1] != _REPLAY_ARM_JOINT_COUNT:
        resample_problems.append(f"重采样结果形状非法 {q_replay.shape}")
    if t_replay.shape != (q_replay.shape[0],):
        resample_problems.append("重采样时间轴长度与轨迹行数不一致")
    if q_replay.shape[0] < 2:
        resample_problems.append(
            f"重采样后帧数 {q_replay.shape[0]} < 2（重演主段首帧不重复发送）"
        )
    if not bool(np.all(np.isfinite(q_replay))) or not bool(
        np.all(np.isfinite(t_replay))
    ):
        resample_problems.append("重采样结果含 NaN/Inf")
    if t_replay.size:
        if abs(float(t_replay[0])) > _FLOAT_ABS_TOL:
            resample_problems.append("重采样时间轴必须从 0 开始")
        if not _isclose(float(t_replay[-1]), expected_end):
            resample_problems.append(
                f"重采样末点 {float(t_replay[-1])!r} s 与期望 "
                f"original_duration/speed_factor={expected_end!r} s 不一致"
            )
    if resample_problems:
        raise R1DTrajectoryPrecheckError(
            "重采样结果非法（连接前拒绝）：" + "；".join(resample_problems)
        )

    # 5) SDK 侧速度指标（手性/偏置换算后逐帧差分；不是模型空间近似）。
    max_abs_sdk_dq, dq_utilization_ratio = _trajectory_velocity_metrics(
        mapping, q_replay, hardware, control_period_s
    )
    suggested_max_speed_factor = min(
        speed_factor, speed_factor / max(dq_utilization_ratio, 1e-12)
    )

    # 6) 整轨迹预检：同帧首帧为锚（语义与逐帧 build_active 完全一致）。
    try:
        policy.validate_target_sequence(q_replay, q_start=q_replay[0])
    except R1DCommandPolicyError as error:
        raise R1DTrajectoryPrecheckError(
            "整轨迹预检失败（连接前拒绝：未连接/未激活/未发布任何命令）："
            f"{error}"
            + _suggestion_text(
                speed_factor, dq_utilization_ratio, suggested_max_speed_factor
            )
        ) from error

    return R1DPlannedReplayTrajectory(
        q_replay_model=q_replay,
        t_replay_s=t_replay,
        speed_factor=speed_factor,
        control_period_s=control_period_s,
        max_abs_sdk_dq_rad_s=max_abs_sdk_dq,
        dq_utilization_ratio=dq_utilization_ratio,
        suggested_max_speed_factor=suggested_max_speed_factor,
    )


# ---------------------------------------------------------------------------
# 内部：相位边界跟踪与执行流程
# ---------------------------------------------------------------------------


@dataclass
class _PhaseTracker:
    """单次重演尝试的相位边界记录（执行期就地更新，快照前可变）。

    Args:
        merged_frames: pre_motion 与 replay 合并后的总发送帧数。
        pre_frames: pre_motion 段帧数（``M_pre``）。
        pre_targets: pre_motion 目标序列；未规划时为 None。
        n_pre_sends: 实际写入证据的 pre_motion 发送行数。
        n_replay_sends: 实际写入证据的 replay 发送行数。
        pre_end_time_s: pre_motion 末帧真实调用开始时刻（replay 相位起点）。
        pre_publish_index: 首帧 replay 发送前的发布行计数。
        replay_end_time_s: replay 相位终点（停止请求前时刻）。
        replay_end_publish_index: 停止请求前的发布行计数。
        motion_started: 是否已成功 activate（进入执行阶段）。
    """

    merged_frames: int = 0
    pre_frames: int = 0
    pre_targets: np.ndarray | None = None
    n_pre_sends: int = 0
    n_replay_sends: int = 0
    pre_end_time_s: float | None = None
    pre_publish_index: int = 0
    replay_end_time_s: float | None = None
    replay_end_publish_index: int = 0
    motion_started: bool = False


def _anchor_wait_timeout_s(hardware: R1DHardwareConfig) -> float:
    """锚点等待超时（秒）：状态新鲜度超时的 2 倍（软件等待参数，非实机阈值）。"""
    state_timeout = hardware.timing.state_timeout_s
    if state_timeout is None:
        raise R1DTrajectoryPrecheckError(
            "hardware timing.state_timeout_s 未配置（null），不能启用运动"
        )
    return 2.0 * float(state_timeout)


def _acquire_anchor(
    arm: UnitreeR1DInterface,
    hardware: R1DHardwareConfig,
    config: R1DTrajectoryReplayConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> np.ndarray | None:
    """等待并读取第一帧新鲜同帧锚点（模型序 7 维）；超时返回 None。

    只走驱动正式状态帧接口（``get_arm_state_with_frame``，失败时补读原始帧），
    不读取驱动私有状态缓存；超时如实记录失败原因（不伪造锚点）。
    """
    timeout_s = _anchor_wait_timeout_s(hardware)
    state_timeout_s = float(hardware.timing.state_timeout_s or timeout_s)
    started = float(clock())
    deadline = started + timeout_s
    slice_s = min(float(config.control_period_s), float(config.sample_period_s))
    while True:
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        state: np.ndarray | None = None
        frame = None
        try:
            state, frame, _model_error = _read_frame_state(arm)
        except Exception:  # noqa: BLE001
            state = None
        if state is not None:
            values = np.asarray(state, dtype=np.float64).reshape(-1)
            # 只接受“新鲜”同帧状态（接收时刻距现在不超过 hardware
            # state_timeout_s）；缓存过期帧不得当作锚点。
            received_at = getattr(frame, "received_at", None)
            fresh = received_at is not None and (
                float(clock()) - float(received_at) <= state_timeout_s
            )
            if values.size >= _REPLAY_ARM_JOINT_COUNT and fresh:
                return np.array(
                    values[:_REPLAY_ARM_JOINT_COUNT], dtype=np.float64
                )
        if float(clock()) >= deadline:
            evidence.reasons.append(
                "读取失败：等待新鲜同帧锚点超时（"
                f"{timeout_s:.6f} s 内未取得可用模型序状态帧）"
            )
            return None
        wait_until(min(float(clock()) + slice_s, deadline))


def _stop_with_replay_evidence(
    arm: UnitreeR1DInterface,
    config: R1DTrajectoryReplayConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> None:
    """请求有限停止并在保持窗口内采集停止反馈证据（只记录事实，不写结论）。

    仅在驱动仍处于 ACTIVE/STOPPING 时调用 ``slow_stop()``；请求成功不等于
    硬件确认——``stop_confirmed`` 取驱动状态事实，``feedback_below_threshold_at_s``
    取停止保持窗口内首次探测到 ``max|dq| <= stop_confirm_dq_rad_s`` 的采样时刻
    （窗口内未探测到则如实记因，不伪造确认）。
    """
    try:
        phase: str | None = str(arm.get_status().phase)
    except Exception as exc:  # noqa: BLE001
        evidence.reasons.append(
            f"停止确认失败：读取驱动状态异常：{type(exc).__name__}: {exc}"
        )
        evidence.stop = _unrequested_stop_info(None)
        return
    if phase != "ACTIVE":
        # 只在驱动仍 ACTIVE 时主动请求缓停；已离开 ACTIVE/FAULT 时不再重复
        # 下发停止请求，只如实记录未请求事实（评估层据此判 fail）。
        evidence.stop = _unrequested_stop_info(phase)
        return
    requested_at = float(clock())
    stop = StopInfo(
        requested=True,
        requested_at_s=requested_at,
        software_detected_at_s=None,
        feedback_below_threshold_at_s=None,
        stop_confirmed=None,
        final_phase=None,
        source="trajectory_replay",
    )
    evidence.stop = stop
    try:
        arm.slow_stop()
    except Exception as exc:
        evidence.reasons.append(
            f"停止请求异常：{type(exc).__name__}: {exc}"
        )
        logger.exception("轨迹重演停止请求失败")
    stop["software_detected_at_s"] = float(clock())
    _append_status_event(arm, clock, evidence.status_events)
    _drain_case_publishes(arm, evidence)
    try:
        status = arm.get_status()
    except Exception as exc:  # noqa: BLE001
        evidence.reasons.append(
            f"停止确认失败：读取驱动状态异常：{type(exc).__name__}: {exc}"
        )
    else:
        stop["stop_confirmed"] = bool(status.stop_confirmed)
        stop["final_phase"] = str(status.phase)
    hold_s = float(config.stop_hold_duration_s)
    sample_period_s = float(config.sample_period_s)
    n_probes = max(1, math.ceil(hold_s / sample_period_s))
    deadline = requested_at + hold_s
    for _ in range(n_probes):
        target = min(float(clock()) + sample_period_s, deadline)
        wait_until(target)
        t_read = float(clock())
        _append_status_event(arm, clock, evidence.status_events)
        try:
            state, frame, model_error = _read_frame_state(arm)
        except Exception as exc:  # noqa: BLE001
            evidence.samples.append(
                _error_sample_row(
                    t_read, f"获取停止反馈失败：{type(exc).__name__}: {exc}"
                )
            )
        else:
            evidence.samples.append(
                _frame_sample_row(
                    t_read, frame, model_state=state, model_error=model_error
                )
            )
            if state is not None:
                dq = np.asarray(state, dtype=np.float64).reshape(-1)[
                    _REPLAY_ARM_JOINT_COUNT:
                ]
                if (
                    t_read > requested_at
                    and float(np.max(np.abs(dq)))
                    <= float(config.stop_confirm_dq_rad_s)
                ):
                    stop["feedback_below_threshold_at_s"] = t_read
                    break
        if float(clock()) >= deadline:
            break
    if stop["feedback_below_threshold_at_s"] is None:
        evidence.reasons.append(
            "缺少停止确认：停止保持窗口内未探测到反馈降速"
            f"（max|dq| > 冻结阈值 {float(config.stop_confirm_dq_rad_s):.6f} rad/s）"
        )
    _append_status_event(arm, clock, evidence.status_events)
    _drain_case_publishes(arm, evidence)


def _unrequested_stop_info(final_phase: str | None) -> StopInfo:
    """构造“未请求停止”的停止信息（来源固定为 trajectory_replay）。"""
    info = _stop_info(final_phase)
    info["source"] = "trajectory_replay"
    return info


# ---------------------------------------------------------------------------
# 公开入口 3：单次重演尝试
# ---------------------------------------------------------------------------


def _validate_run_inputs(
    arm: UnitreeR1DInterface,
    config: R1DTrajectoryReplayConfig,
    bundle: R1DReplayBundle,
    output_dir: Path,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
) -> None:
    """运行前输入校验（不触碰驱动状态、不创建目录）。"""
    if not isinstance(arm, UnitreeR1DInterface):
        raise TypeError("arm 必须是 UnitreeR1DInterface")
    if not isinstance(config, R1DTrajectoryReplayConfig):
        raise TypeError("config 必须是 R1DTrajectoryReplayConfig")
    if not isinstance(bundle, R1DReplayBundle):
        raise TypeError("bundle 必须是 R1DReplayBundle")
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir 必须是 pathlib.Path")
    if not isinstance(hardware, R1DHardwareConfig):
        raise TypeError("hardware 必须是 R1DHardwareConfig")
    if not isinstance(profile, RobotProfile):
        raise TypeError("profile 必须是 RobotProfile")
    phase = arm.get_status().phase
    if phase != "CLOSED":
        raise RuntimeError(
            f"轨迹重演要求输入驱动处于 CLOSED，实际 phase={phase}："
            "本模块拥有连接→清理生命周期，不接受已运行驱动"
        )
    if not output_dir.name:
        raise ValueError("output_dir 必须带目录名（用作 attempt_id）")
    if output_dir.exists():
        raise FileExistsError(
            f"输出目录已存在，拒绝覆盖：{output_dir}"
            "（每个 attempt 必须独立目录）"
        )


def _build_phase_windows(
    planned: R1DPlannedReplayTrajectory,
    config: R1DTrajectoryReplayConfig,
    evidence: _CaseEvidence,
    tracker: _PhaseTracker,
) -> tuple[R1DReplayPhaseWindow | None, R1DReplayPhaseWindow | None]:
    """按真实证据行边界构造 pre_motion / replay 相位窗口（不伪造索引）。

    窗口索引为半开区间且与真实 send/publish 证据行严格对应；某相位没有对应
    证据行时返回 None（由评估层给出“窗口缺失/反馈不足”的 fail 原因）。
    """
    sends = evidence.sends
    publishes = evidence.publishes
    if tracker.n_pre_sends <= 0 or tracker.pre_targets is None:
        pre_window: R1DReplayPhaseWindow | None = None
    else:
        pre_end_time = tracker.pre_end_time_s
        if pre_end_time is None:
            pre_end_time = float(sends[tracker.n_pre_sends - 1]["call_started_at"] or 0.0)
        pre_window = R1DReplayPhaseWindow(
            name="pre_motion",
            start_send_index=0,
            end_send_index=int(tracker.n_pre_sends),
            start_publish_index=0,
            end_publish_index=int(tracker.pre_publish_index),
            start_time_s=0.0,
            end_time_s=float(pre_end_time),
            target_positions_model=np.asarray(
                tracker.pre_targets, dtype=np.float64
            )[: int(tracker.n_pre_sends)],
        )
    if tracker.n_replay_sends <= 0:
        return pre_window, None
    replay_start_send = int(tracker.n_pre_sends)
    replay_end_send = replay_start_send + int(tracker.n_replay_sends)
    if tracker.pre_end_time_s is not None:
        replay_start_time = float(tracker.pre_end_time_s)
    elif replay_start_send > 0:
        replay_start_time = float(
            sends[replay_start_send - 1]["call_started_at"] or 0.0
        )
    else:
        replay_start_time = 0.0
    replay_end_time = tracker.replay_end_time_s
    if replay_end_time is None:
        replay_end_time = float(sends[replay_end_send - 1]["call_started_at"] or 0.0) + float(
            config.control_period_s
        )
    replay_end_time = max(float(replay_end_time), replay_start_time)
    replay_end_publish = int(tracker.replay_end_publish_index)
    if replay_end_publish < int(tracker.pre_publish_index):
        replay_end_publish = len(publishes)
    replay_end_publish = max(
        replay_end_publish, int(tracker.pre_publish_index)
    )
    targets = np.asarray(planned.q_replay_model, dtype=np.float64)[1:]
    replay_window = R1DReplayPhaseWindow(
        name="replay",
        start_send_index=replay_start_send,
        end_send_index=replay_end_send,
        start_publish_index=int(tracker.pre_publish_index),
        end_publish_index=replay_end_publish,
        start_time_s=replay_start_time,
        end_time_s=float(replay_end_time),
        target_positions_model=targets[: int(tracker.n_replay_sends)],
    )
    return pre_window, replay_window


def _build_bundle_info(bundle: R1DReplayBundle) -> dict[str, Any]:
    """构造摘要回显的 bundle 信息（只读字段，JSON 可序列化）。"""
    return {
        "schema": bundle.schema,
        "trajectory_source": bundle.trajectory_source,
        "source_control_mode": bundle.source_control_mode,
        "n_frames": int(bundle.n_frames),
        "original_dt_s": float(bundle.original_dt_s),
        "original_duration_s": float(bundle.original_duration_s),
        "npz_sha256": bundle.npz_sha256,
        "json_sha256": bundle.json_sha256,
        "provenance": dict(bundle.provenance),
        "kinematic_summary": dict(bundle.kinematic_summary),
    }


def _build_provenance(
    arm: UnitreeR1DInterface, transport: Any
) -> AcceptanceProvenance:
    """构造与验收同一口径的运行来源信息（失败项如实记录，不编造）。"""
    code_sha_error: str | None = None
    code_sha: str | None = None
    try:
        code_sha = _git_commit_sha()
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记来源故障
        code_sha_error = f"{type(exc).__name__}: {exc}"
    if code_sha is None and code_sha_error is None:
        code_sha_error = "git rev-parse 未返回提交号"
    code_dirty, code_dirty_error = _git_worktree_dirty()
    manifest_path, manifest_sha256, manifest_error = _resolve_protocol_manifest()
    driver_parameters, driver_parameters_error = _resolve_driver_parameters(arm)
    return AcceptanceProvenance(
        generated_at_utc=_utc_now_iso(),
        code_sha=code_sha,
        code_sha_error=code_sha_error,
        sdk_version=R1D_ACCEPTANCE_SDK_IDENTITY,
        schema_version=R1D_ACCEPTANCE_SCHEMA_VERSION,
        code_dirty=code_dirty,
        code_dirty_error=code_dirty_error,
        python_version=platform.python_version(),
        platform_name=platform.platform(),
        cyclonedds_version=_installed_distribution_version(
            _CYCLONEDDS_DISTRIBUTION
        ),
        installed_sdk_version=_installed_distribution_version(
            _INSTALLED_SDK_DISTRIBUTION
        ),
        evidence_kind=_resolve_evidence_kind(transport),
        sdk_identity_expected=R1D_ACCEPTANCE_SDK_IDENTITY,
        protocol_manifest_path=manifest_path,
        protocol_manifest_sha256=manifest_sha256,
        protocol_manifest_error=manifest_error,
        driver_parameters=driver_parameters,
        driver_parameters_error=driver_parameters_error,
    )


def _write_replay_summary(output_dir: Path, summary: Mapping[str, Any]) -> None:
    """原子写重演摘要 JSON（UTF-8/indent=2/allow_nan=False/尾换行）。

    先写同目录临时文件再 ``os.replace`` 原子替换；任一步失败清理临时文件并
    抛出（由调用方降级为 fail 并记录 ``summary_write_error``）。
    """
    payload = dict(summary)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    destination = output_dir / R1D_REPLAY_SUMMARY_FILENAME
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".r1d_replay_summary.", suffix=".tmp", dir=str(output_dir)
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _run_replay_case(
    arm: UnitreeR1DInterface,
    config: R1DTrajectoryReplayConfig,
    planned: R1DPlannedReplayTrajectory,
    hardware: R1DHardwareConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
    alignment: dict[str, Any],
    tracker: _PhaseTracker,
) -> bool:
    """执行重演主体（连接→执行→停止），返回流程是否正常完成。"""
    if not _connect_for_case(arm, clock, evidence, motion=True):
        return False
    anchor = _acquire_anchor(arm, hardware, config, clock, wait_until, evidence)
    if anchor is None:
        return False
    alignment["anchor_q_model_rad"] = [float(value) for value in anchor]
    planned_start = np.asarray(planned.q_replay_model[0], dtype=np.float64)
    deviation = float(np.max(np.abs(anchor - planned_start)))
    alignment["max_abs_deviation_rad"] = deviation
    within_limit = bool(deviation <= float(config.max_initial_deviation_rad))
    alignment["within_limit"] = within_limit
    if not within_limit:
        evidence.reasons.append(
            "起始对齐未通过（initial_deviation_exceeded）：初始偏差 "
            f"{deviation:.6f} rad > 允许 {float(config.max_initial_deviation_rad):.6f} rad"
            "（未 activate、未发布任何运动目标）"
        )
        return False

    q_pre = plan_r1d_pre_motion(
        anchor,
        planned_start,
        pre_motion_duration_s=float(config.pre_motion_duration_s),
        control_period_s=float(config.control_period_s),
    )
    alignment["pre_motion_steps"] = int(q_pre.shape[0])
    alignment["pre_motion_duration_s"] = float(
        q_pre.shape[0] * float(config.control_period_s)
    )
    merged = np.vstack([q_pre, np.asarray(planned.q_replay_model[1:], dtype=np.float64)])
    tracker.merged_frames = int(merged.shape[0])
    tracker.pre_frames = int(q_pre.shape[0])
    tracker.pre_targets = q_pre
    try:
        arm.preflight_target_sequence(merged, start_model_q=anchor)
    except R1DCommandPolicyError as error:
        evidence.reasons.append(
            "pre_motion 合流预检失败（pre_motion_step_limit_exceeded；"
            "未 activate、未发布任何命令）："
            f"{error}"
        )
        return False
    if not _activate_for_motion(arm, clock, evidence):
        return False
    tracker.motion_started = True

    period = float(planned.control_period_s)
    sample_period = float(config.sample_period_s)
    started = float(clock())
    next_sample_at = started + sample_period
    loop_failed = False
    for index in range(merged.shape[0]):
        wait_until(started + index * period)
        _append_status_event(arm, clock, evidence.status_events)
        try:
            phase = str(arm.get_status().phase)
        except Exception as exc:  # noqa: BLE001
            evidence.reasons.append(
                f"执行中止：读取驱动状态异常：{type(exc).__name__}: {exc}"
            )
            loop_failed = True
            break
        if phase != "ACTIVE":
            evidence.reasons.append(
                f"执行中止：发送第 {index + 1} 帧前驱动状态离开 ACTIVE"
                f"（phase={phase}）；已停止发送后续帧"
            )
            loop_failed = True
            break
        if index == tracker.pre_frames:
            # 首帧 replay 发送前固定 pre_motion 相位的发布行边界。
            _drain_case_publishes(arm, evidence)
            tracker.pre_publish_index = len(evidence.publishes)
        accepted = _send_motion_target(
            arm, merged[index], step=index, clock=clock, evidence=evidence
        )
        if not accepted:
            loop_failed = True
            break
        started_at = float(evidence.sends[-1]["call_started_at"] or 0.0)
        if index < tracker.pre_frames:
            tracker.pre_end_time_s = started_at
        _drain_case_publishes(arm, evidence)
        if float(clock()) >= next_sample_at:
            _sample_motion_state(arm, float(clock()), evidence)
            next_sample_at += sample_period

    tracker.n_pre_sends = min(int(tracker.pre_frames), len(evidence.sends))
    tracker.n_replay_sends = len(evidence.sends) - tracker.n_pre_sends

    if not loop_failed and not evidence.reasons:
        # 末帧后追加 settle 采样，让末帧反馈反映最终目标/稳定状态。
        for _ in range(_MOTION_SETTLE_SAMPLES):
            wait_until(float(clock()) + sample_period)
            _append_status_event(arm, clock, evidence.status_events)
            _sample_motion_state(arm, float(clock()), evidence)

    # 停止：在请求前固定 replay 相位的发布行边界与时间上界（停止帧不计入
    # replay 相位；只会出现在其后的清理证据里）。
    _append_status_event(arm, clock, evidence.status_events)
    _drain_case_publishes(arm, evidence)
    tracker.replay_end_publish_index = len(evidence.publishes)
    tracker.replay_end_time_s = float(clock())
    _stop_with_replay_evidence(arm, config, clock, wait_until, evidence)

    return bool(
        not evidence.reasons
        and not loop_failed
        and tracker.n_pre_sends + tracker.n_replay_sends == tracker.merged_frames
    )


def run_r1d_trajectory_replay(
    arm: UnitreeR1DInterface,
    config: R1DTrajectoryReplayConfig,
    bundle: R1DReplayBundle,
    output_dir: Path,
    *,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
    slot_policies: Mapping[int, R1DSlotHold],
    clock: Callable[[], float] | None = None,
    wait_until: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """执行一次轨迹重演尝试并写盘，返回重演摘要字典。

    生命周期（单次尝试独占）：校验输入 → **零副作用**重采样/整轨迹预检 →
    核对配置↔驱动绑定（连接前）→ 创建 attempt 目录 → 安装 SDK 观察钩子（默认
    关闭，本次尝试临时安装）→ 连接 → 等待新鲜同帧锚点 → 初始偏差检查 →
    pre_motion 规划 → 合流预检（不 activate）→ activate → 按绝对控制节拍发送
    （pre_motion ``M_pre`` 帧 + replay ``M-1`` 帧）→ settle 采样 → 有限停止
    确认 → 清理（必要时先停止，再断开）→ 还原观察钩子 → 证据快照 → 纯函数
    判定 → 写盘 → 返回摘要。

    Args:
        arm: 已注入传输层的驱动，必须处于 CLOSED（本函数不创建 transport）。
        config: 已冻结的重演配置（``R1DTrajectoryReplayConfig``）。
        bundle: 阶段 5A 自证重演 bundle（只读）。
        output_dir: 本次尝试的独立输出目录（必须不存在）。
        hardware: 已加载的 R1D 硬件配置（motion 级；控制周期唯一来源）。
        profile: R1D 单侧 7 关节机器人描述。
        slot_policies: 28 个非目标槽位的显式保持策略映射。
        clock: 单调时钟；None 时使用驱动注入时钟或 ``time.monotonic``。
        wait_until: 等待到给定时刻的函数；None 时用注入时钟自旋等待。

    Returns:
        重演摘要字典（``build_replay_summary`` 结果，含 ``verdict``/``reasons``/
        ``motion_executed``/``phases``/``checks``/``artifacts``）。

    Raises:
        TypeError: 参数类型不符。
        ValueError: 输出目录无目录名。
        R1DTrajectoryPrecheckError: 连接前预检拒绝（零目录/零连接/零发布）。
        FileExistsError: 输出目录已存在（拒绝覆盖）。
        RuntimeError: 输入驱动未处于 CLOSED。
    """
    _validate_run_inputs(arm, config, bundle, output_dir, hardware, profile)
    # 连接/接管前完成全部零副作用预检：预检失败不得创建目录、连接或发布。
    planned = plan_r1d_replay_trajectory(
        bundle,
        config,
        hardware=hardware,
        profile=profile,
        slot_policies=slot_policies,
    )
    try:
        _validate_acceptance_binding(arm, cast("Any", config))
    except ValueError as error:
        raise R1DTrajectoryPrecheckError(
            "重演配置与被测驱动不一致（连接前拒绝）：" f"{error}"
        ) from error

    clock_fn: Callable[[], float] = (
        clock
        if clock is not None
        else getattr(arm, "_clock", None) or _default_clock
    )
    if not callable(clock_fn):
        raise TypeError("clock 必须是可调用对象或 None")
    wait_fn: Callable[[float], None] = (
        wait_until if wait_until is not None else _make_default_wait_until(clock_fn)
    )
    if not callable(wait_fn):
        raise TypeError("wait_until 必须是可调用对象或 None")

    # 先创建 attempt 目录（exist_ok=False 与预检查双保险，拒绝覆盖）。
    output_dir.mkdir(parents=True, exist_ok=False)
    attempt = AcceptanceAttemptIdentity(
        attempt_id=output_dir.name,
        case="trajectory_replay",
        side=config.side,
        created_at_utc=_utc_now_iso(),
    )

    recorder = _SdkEventRecorder()
    transport = getattr(arm, "_transport", None)
    sdk_evidence_available = isinstance(transport, R1DSdkEventSource)
    notes: list[str] = []
    if sdk_evidence_available:
        try:
            transport.set_observer(recorder.observe)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            sdk_evidence_available = False
            notes.append(
                "安装 SDK 观察钩子失败："
                f"{type(exc).__name__}: {exc}；本次尝试无 SDK 原始事件证据"
            )
    else:
        notes.append(
            "传输层未实现 R1DSdkEventSource：本次尝试无 SDK 原始事件证据"
        )

    reasons: list[str] = []
    evidence = _CaseEvidence(
        samples=[],
        sends=[],
        publishes=[],
        status_events=[],
        reasons=reasons,
    )
    tracker = _PhaseTracker()
    alignment: dict[str, Any] = {
        "anchor_q_model_rad": None,
        "target_start_q_model_rad": [
            float(value) for value in planned.q_replay_model[0]
        ],
        "max_abs_deviation_rad": None,
        "limit_rad": float(config.max_initial_deviation_rad),
        "within_limit": False,
        "pre_motion_steps": 0,
        "pre_motion_duration_s": 0.0,
        "speed_factor": float(config.speed_factor),
        "control_period_s": float(config.control_period_s),
        "max_abs_sdk_dq_rad_s": float(planned.max_abs_sdk_dq_rad_s),
        "dq_utilization_ratio": float(planned.dq_utilization_ratio),
        "suggested_max_speed_factor": float(planned.suggested_max_speed_factor),
    }
    aborted = False
    aborted_reason: str | None = None
    completed = False
    final_phase: str | None = None
    try:
        completed = _run_replay_case(
            arm,
            config,
            planned,
            hardware,
            clock_fn,
            wait_fn,
            evidence,
            alignment,
            tracker,
        )
    except KeyboardInterrupt:
        aborted = True
        aborted_reason = "用户中断（Ctrl+C）"
        reasons.append("中止：用户中断（Ctrl+C）")
    except Exception as exc:
        reasons.append(f"重演过程异常：{type(exc).__name__}: {exc}")
        logger.exception("轨迹重演执行异常")
    finally:
        final_phase = _shutdown(arm, reasons, clock_fn, evidence.status_events)
        if sdk_evidence_available:
            try:
                transport.set_observer(None)  # type: ignore[union-attr]
            except Exception:
                logger.exception("还原 SDK 观察钩子失败（不影响结论，按证据完整处理）")
        try:
            _drain_publish_records(
                arm, consumed=len(evidence.publishes), rows=evidence.publishes
            )
        except Exception:
            logger.exception("收尾读取发布记录失败")

    if (
        tracker.n_pre_sends == 0
        and tracker.pre_frames > 0
        and evidence.sends
    ):
        tracker.n_pre_sends = min(tracker.pre_frames, len(evidence.sends))
        tracker.n_replay_sends = len(evidence.sends) - tracker.n_pre_sends

    observer_error_count = recorder.observer_error_count
    error_counter = getattr(transport, "sdk_event_error_count", None)
    if sdk_evidence_available and callable(error_counter):
        try:
            observer_error_count += int(error_counter())
        except Exception:
            logger.exception("读取 SDK 观察钩子失败计数失败")

    completed_normally = bool(completed and not aborted and not reasons)
    stop_info = evidence.stop if evidence.stop is not None else _unrequested_stop_info(
        final_phase
    )
    shared_clock = _resolve_shared_clock(clock_fn, arm)
    full_state_available = _resolve_full_state_available(evidence.samples)
    frame_aligned = _resolve_frame_aligned(evidence.samples)
    diagnostic = snapshot_records(
        samples=evidence.samples,
        sends=evidence.sends,
        publishes=evidence.publishes,
        status_events=evidence.status_events,
        stop_info=stop_info,
        reasons=reasons,
        notes=notes,
        aborted=aborted,
        aborted_reason=aborted_reason,
        completed_normally=completed_normally,
        shared_clock=shared_clock,
        full_state_available=full_state_available,
        frame_aligned=frame_aligned,
    )
    acceptance_records = snapshot_acceptance_records(
        attempt=attempt,
        diagnostic=diagnostic,
        sdk_events=recorder.events(),
        sdk_payloads=recorder.payloads(),
        observer_error_count=observer_error_count,
        sdk_evidence_available=sdk_evidence_available,
    )
    pre_window, replay_window = _build_phase_windows(
        planned, config, evidence, tracker
    )
    evaluation = evaluate_trajectory_replay(
        acceptance_records,
        config,
        initial_alignment=alignment,
        pre_motion_window=pre_window,
        replay_window=replay_window,
    )

    artifacts: dict[str, str] | None = None
    artifact_write_error: str | None = None
    try:
        written_artifacts = write_acceptance_artifacts(
            output_dir,
            acceptance_records,
            send_code_names=_ACCEPTANCE_SEND_CODE_NAMES,
        )
        artifacts = dict(written_artifacts)
        artifacts["replay_summary"] = R1D_REPLAY_SUMMARY_FILENAME
    except Exception as exc:
        artifact_write_error = f"{type(exc).__name__}: {exc}"
        logger.exception("轨迹重演产物写盘失败：%s", artifact_write_error)

    provenance = _build_provenance(arm, transport)
    summary = build_replay_summary(
        acceptance_records,
        config,
        evaluation,
        provenance,
        bundle_info=_build_bundle_info(bundle),
        initial_alignment=alignment,
        artifacts=artifacts,
    )
    if artifact_write_error is not None:
        summary["artifacts"] = None
        summary["artifact_write_error"] = artifact_write_error
        if summary["verdict"] != "aborted":
            summary["verdict"] = "fail"
        reasons_with_write = list(summary["reasons"])
        reasons_with_write.append(
            "产物写盘失败（pass 结论降级为 fail）：" + artifact_write_error
            if evaluation.verdict == "pass"
            else "产物写盘失败：" + artifact_write_error
        )
        summary["reasons"] = reasons_with_write
    try:
        _write_replay_summary(output_dir, summary)
    except Exception as exc:
        logger.exception("轨迹重演摘要写盘失败")
        summary["summary_write_error"] = f"{type(exc).__name__}: {exc}"
        if summary["verdict"] == "pass":
            summary["verdict"] = "fail"
        summary["reasons"] = [
            *list(summary["reasons"]),
            f"重演摘要写盘失败：{type(exc).__name__}: {exc}",
        ]
    return summary


__all__ = [
    "R1DPlannedReplayTrajectory",
    "R1DTrajectoryPrecheckError",
    "plan_r1d_pre_motion",
    "plan_r1d_replay_trajectory",
    "run_r1d_trajectory_replay",
]
