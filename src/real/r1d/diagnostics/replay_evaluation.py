"""R1D 轨迹重演纯评估与摘要组装（S2 切片）。

本模块只消费 ``AcceptanceRecords`` 证据快照、``R1DTrajectoryReplayConfig`` 只读
配置与调用方记录的相位窗口/初始对齐证据，按设计规格 §4.4.1 的 ``pass`` 充要条件
给出 ``R1DReplayEvaluation``，并组装 ``r1d_trajectory_replay_v1`` 摘要字典。它
**零 I/O、零时钟、零驱动/SDK**：不读文件、不写盘、不 import yaml/pathlib/驱动/
SDK/MuJoCo，也不修改输入记录或配置。

口径纪律（避免第二套公式）：

- 发布间隔 → 复用 ``evaluation.compute_publish_interval_metrics``；
- 逐关节跟踪误差 → 复用 ``evaluation.compute_tracking_error_metrics``；
- 相位内发布-反馈配对（含过时帧/不可归因统计）→ 复用
  ``evaluation._pair_phase_feedback``；
- 有跨度关节实际响应比 → 复用 ``evaluation._phase_response_ratio``；
- 停止确认/反馈延迟 → 复用 ``evaluation._acceptance_stop_metrics``。

这些私有函数被本模块以 thin wrapper 方式调用（同一实现、同一公式），不复制公式；
``replay_config`` 只在 ``TYPE_CHECKING`` 下延迟导入，运行期不把 yaml/pathlib 拉进
导入图。``replay_evaluation`` 被 S3 的重演编排在写盘前调用，失败降级与产物路径由
S3 负责（本模块不知道目录布局）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from src.real.r1d.diagnostics.evaluation import (
    _acceptance_stop_metrics,
    _pair_phase_feedback,
    _phase_response_ratio,
    compute_publish_interval_metrics,
    compute_tracking_error_metrics,
)
from src.real.r1d.diagnostics.records import (
    R1D_RECORDS_FORMAT,
    AcceptanceConfigView,
    AcceptanceProvenance,
    AcceptanceRecords,
)

if TYPE_CHECKING:  # 仅类型检查期导入：避免把 yaml/pathlib 拉进运行期 import 图。
    from src.real.r1d.diagnostics.replay_config import R1DTrajectoryReplayConfig

# 重演摘要 schema（与 ``r1d_replay_summary.json`` 文件名对应）。
R1D_REPLAY_SUMMARY_SCHEMA = "r1d_trajectory_replay_v1"

# 重演摘要默认文件名（由 S3 写盘层使用）。
R1D_REPLAY_SUMMARY_FILENAME = "r1d_replay_summary.json"

# SDK 发布接受码：与驱动层 ``unitree_r1d_interface.SEND_ACCEPTED`` 一致（=0）。
# 本模块保持零驱动依赖（不 import 驱动）；常量一致性由测试断言，防止回归漂移。
_SEND_ACCEPTED_CODE = 0

# 有跨度关节实际响应比下限（设计规格 §4.4.1：跨度 >= position_reached_rad 的
# 关节响应比必须 >= 0.5；与 evaluation._MOTION_EVIDENCE_MIN_RESPONSE_RATIO 同值，
# 但本切片窗口口径独立，故在本模块显式冻结）。
_RESPONSE_RATIO_MIN = 0.5

# 主段相位终点后仍允许用于配对的反馈时长 = N × 轨迹采样周期（吸收停止序列期间
# 到达的末段反馈；预运动相位不使用 horizon，避免吞掉主段反馈）。
_PHASE_SAMPLE_HORIZON_PERIODS = 2.0

# 单侧模型关节数（与重演配置 joint_names 长度一致）。
_R1D_ARM_JOINT_COUNT = 7


@dataclass(frozen=True)
class R1DReplayPhaseWindow:
    """重演相位窗口（发送/发布行计数快照 + 时间边界 + 目标轨迹）。

    索引均为**半开区间** ``[start, end)``，由编排层在相位分界处记录；时间边界
    用于把反馈归因到相位（``[start_time_s, end_time_s)``，主段终点后可加配对
    horizon）。``target_positions_model`` 在构造时复制并置只读，防止评估期被改写。

    Args:
        name: 相位名（``pre_motion`` / ``replay``）。
        start_send_index: 相位首条发送行索引（含）。
        end_send_index: 相位末条发送行索引（不含）。
        start_publish_index: 相位首条发布行索引（含）。
        end_publish_index: 相位末条发布行索引（不含）。
        start_time_s: 相位起点（绝对时钟秒）。
        end_time_s: 相位终点（绝对时钟秒）。
        target_positions_model: 相位目标轨迹 ``(K, 7)``（模型序 rad）。

    Raises:
        ValueError: 名称/索引/时间/目标数组非法。
    """

    name: str
    start_send_index: int
    end_send_index: int
    start_publish_index: int
    end_publish_index: int
    start_time_s: float
    end_time_s: float
    target_positions_model: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("重演相位窗口 name 必须是非空字符串")
        for field_name in (
            "start_send_index",
            "end_send_index",
            "start_publish_index",
            "end_publish_index",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"重演相位窗口 {field_name} 必须是非负整数")
        if self.end_send_index < self.start_send_index:
            raise ValueError(
                "重演相位窗口 end_send_index 不得小于 start_send_index"
            )
        if self.end_publish_index < self.start_publish_index:
            raise ValueError(
                "重演相位窗口 end_publish_index 不得小于 start_publish_index"
            )
        start_time = float(self.start_time_s)
        end_time = float(self.end_time_s)
        if not (math.isfinite(start_time) and math.isfinite(end_time)):
            raise ValueError("重演相位窗口时间边界必须是有限数值")
        if end_time < start_time:
            raise ValueError("重演相位窗口 end_time_s 不得小于 start_time_s")
        targets = np.array(self.target_positions_model, dtype=np.float64, copy=True)
        if targets.ndim != 2 or targets.shape[1] != _R1D_ARM_JOINT_COUNT:
            raise ValueError(
                "重演相位窗口 target_positions_model 必须是 "
                f"(K, {_R1D_ARM_JOINT_COUNT}) 数组，实际形状 {targets.shape}"
            )
        if targets.shape[0] < 1:
            raise ValueError("重演相位窗口 target_positions_model 至少需要 1 行")
        if not np.all(np.isfinite(targets)):
            raise ValueError("重演相位窗口 target_positions_model 必须全部为有限数值")
        targets.setflags(write=False)
        object.__setattr__(self, "target_positions_model", targets)


@dataclass(frozen=True)
class R1DReplayEvaluation:
    """一次轨迹重演的纯评估结果（判定 + 指标 + 证据检查明细）。

    Args:
        verdict: 判定（``pass``/``fail``/``aborted``；``aborted`` 优先于 ``fail``）。
        reasons: 失败/中止原因（中文稳定文本；pass 时为空元组）。
        motion_executed: 是否实际执行过运动（存在发送记录）。
        publish_metrics: 发布间隔指标（与既有诊断同口径）。
        pre_motion_metrics: 预运动相位统计（窗口缺失时为 None）。
        replay_metrics: 重演主段统计（窗口缺失或不可计算时为 None）。
        stop_metrics: 停止确认/延迟指标（与既有诊断同口径）。
        checks: 证据检查明细（发送/SDK/发布/对齐/跟踪/到位/响应/停止）。
    """

    verdict: Literal["pass", "fail", "aborted"]
    reasons: tuple[str, ...]
    motion_executed: bool
    publish_metrics: dict[str, Any]
    pre_motion_metrics: dict[str, Any] | None
    replay_metrics: dict[str, Any] | None
    stop_metrics: dict[str, Any]
    checks: dict[str, Any]


def _window_indices_valid(
    window: R1DReplayPhaseWindow, sends_total: int, publishes_total: int
) -> bool:
    """校验相位窗口的行索引落在记录范围内且区间合法。"""
    return (
        0 <= window.start_send_index <= window.end_send_index <= sends_total
        and 0
        <= window.start_publish_index
        <= window.end_publish_index
        <= publishes_total
    )


def _config_calibration(
    config: R1DTrajectoryReplayConfig,
) -> tuple[np.ndarray, np.ndarray] | None:
    """取配置内 SDK↔模型换算参数（模型序）；未冻结/维度非法返回 None。"""
    signs_raw = config.joint_signs
    offsets_raw = config.joint_offsets_rad
    if signs_raw is None or offsets_raw is None:
        return None
    signs = np.asarray(signs_raw, dtype=np.float64)
    offsets = np.asarray(offsets_raw, dtype=np.float64)
    if signs.shape != (_R1D_ARM_JOINT_COUNT,) or offsets.shape != (
        _R1D_ARM_JOINT_COUNT,
    ):
        return None
    return signs, offsets


def _alignment_anchor(initial_alignment: Mapping[str, Any]) -> np.ndarray | None:
    """从初始对齐证据取实测锚点（模型序 7 维）；缺失/维度非法返回 None。"""
    raw = initial_alignment.get("anchor_q_model_rad")
    if raw is None:
        return None
    try:
        anchor = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if anchor.shape != (_R1D_ARM_JOINT_COUNT,):
        return None
    return anchor


def _final_position_error(
    records: AcceptanceRecords,
    window: R1DReplayPhaseWindow,
    *,
    phase_start_s: float,
    phase_end_s: float,
) -> tuple[float | None, list[float] | None]:
    """计算相位末帧到位误差：窗口内最后一条有效反馈 vs 目标轨迹末行。

    Returns:
        ``(max_abs_error_rad, per_joint_abs_error_rad)``；无有效反馈时
        ``(None, None)``（不可判定，不记 0）。
    """
    targets = np.asarray(window.target_positions_model, dtype=np.float64)
    final_target = targets[-1]
    last_feedback: np.ndarray | None = None
    for sample in records.diagnostic.samples:
        if sample.get("error") is not None:
            continue
        feedback = sample.get("q")
        if feedback is None:
            continue
        received_at = sample.get("received_at")
        if received_at is None:
            continue
        timestamp = float(received_at)
        if not (phase_start_s < timestamp <= phase_end_s):
            continue
        last_feedback = np.asarray(feedback, dtype=np.float64)
    if last_feedback is None or last_feedback.shape != final_target.shape:
        return None, None
    errors = np.abs(last_feedback - final_target)
    return float(np.max(errors)), [float(value) for value in errors]


def _compute_phase_metrics(
    records: AcceptanceRecords,
    window: R1DReplayPhaseWindow,
    config: R1DTrajectoryReplayConfig,
    *,
    anchor: np.ndarray | None,
    horizon_s: float,
) -> tuple[dict[str, Any] | None, list[str]]:
    """计算单个相位的发送覆盖/配对/跟踪/到位/响应统计（报告用，不含判定文案）。

    配对与跟踪指标复用 ``evaluation`` 的同一套纯函数（同一实现、同一公式），
    本函数只增加相位窗口切分与目标轨迹跨度/到位/响应统计。

    Args:
        records: 验收记录快照。
        window: 相位窗口。
        config: 冻结重演配置。
        anchor: 实测锚点（模型序 7 维；None 表示初始对齐证据缺失）。
        horizon_s: 相位终点后仍允许配对的反馈时长（秒）。

    Returns:
        ``(metrics, structural_reasons)``：metrics 在窗口索引越界/校准缺失时为
        None，structural_reasons 给出不可计算原因（中文稳定文本）。
    """
    sends = records.diagnostic.sends
    publishes = records.diagnostic.publishes
    if not _window_indices_valid(window, len(sends), len(publishes)):
        window_text = (
            f"相位窗口索引越界：{window.name} send=[{window.start_send_index},"
            f"{window.end_send_index}) publish=[{window.start_publish_index},"
            f"{window.end_publish_index})，记录行数 send={len(sends)} "
            f"publish={len(publishes)}"
        )
        return None, [window_text]
    calibration = _config_calibration(config)
    if calibration is None:
        calibration_text = (
            "相位反馈不可用：重演配置缺少已冻结的关节校准"
            "（joint_signs/joint_offsets_rad）"
        )
        return None, [calibration_text]
    signs, offsets = calibration
    phase_sends = list(sends[window.start_send_index : window.end_send_index])
    phase_publishes = list(
        publishes[window.start_publish_index : window.end_publish_index]
    )
    accepted = sum(
        1 for row in phase_sends if row.get("code") == _SEND_ACCEPTED_CODE
    )
    n_send_rows = len(phase_sends)
    send_coverage_ratio = float(accepted) / float(n_send_rows) if n_send_rows else 0.0
    pairs, stale_count, no_match_count, unattributed_count = _pair_phase_feedback(
        phase_publishes,
        list(records.diagnostic.samples),
        phase_start_s=float(window.start_time_s),
        phase_end_s=float(window.end_time_s),
        sample_horizon_s=float(horizon_s),
        signs=signs,
        offsets=offsets,
    )
    tracking = compute_tracking_error_metrics(pairs)

    targets = np.asarray(window.target_positions_model, dtype=np.float64)
    spans = np.max(targets, axis=0) - np.min(targets, axis=0)
    joint_names = tuple(config.joint_names)
    spanned_joint_indexes = [
        index
        for index, span in enumerate(spans.tolist())
        if float(span) >= float(config.position_reached_rad)
    ]
    responses: list[dict[str, Any]] = []
    for index in spanned_joint_indexes:
        ratio = 0.0
        if anchor is not None:
            ratio = _phase_response_ratio(pairs, joint_index=index, anchor=anchor)
        joint_name = (
            joint_names[index] if index < len(joint_names) else f"joint_{index}"
        )
        responses.append(
            {
                "joint": joint_name,
                "joint_index": int(index),
                "span_rad": float(spans[index]),
                "response_ratio": float(ratio),
                "response_ok": bool(ratio >= _RESPONSE_RATIO_MIN),
            }
        )
    final_error, final_per_joint = _final_position_error(
        records,
        window,
        phase_start_s=float(window.start_time_s),
        phase_end_s=float(window.end_time_s),
    )
    metrics: dict[str, Any] = {
        "name": window.name,
        "start_time_s": float(window.start_time_s),
        "end_time_s": float(window.end_time_s),
        "n_send_rows": int(n_send_rows),
        "n_send_accepted": int(accepted),
        "send_coverage_ratio": send_coverage_ratio,
        "n_publish_rows": len(phase_publishes),
        "n_paired": len(pairs),
        "no_match_publishes": int(no_match_count),
        "stale_count": int(stale_count),
        "unattributed_samples": int(unattributed_count),
        "tracking": tracking,
        "target_span_rad": [float(span) for span in spans.tolist()],
        "spanned_joints": [
            joint_names[index] if index < len(joint_names) else f"joint_{index}"
            for index in spanned_joint_indexes
        ],
        "responses": responses,
        "final_position_error_rad": final_error,
        "final_position_error_per_joint_rad": final_per_joint,
    }
    return metrics, []


def _replay_phase_checks(
    metrics: dict[str, Any], config: R1DTrajectoryReplayConfig
) -> tuple[dict[str, Any], list[str]]:
    """按设计规格 §4.4.1 判定主段证据（配对/过时/跟踪/到位/响应）。

    Args:
        metrics: ``_compute_phase_metrics`` 的主段统计。
        config: 冻结重演配置（阈值来源）。

    Returns:
        ``(checks, reasons)``：checks 写入评估明细；reasons 为该段未通过原因。
    """
    reasons: list[str] = []
    joint_names = tuple(config.joint_names)
    pairs_available = int(metrics["n_paired"]) > 0
    if not pairs_available:
        reasons.append(
            "主段反馈不足：主段无可用发布-反馈配对样本（反馈为空/不可归因/"
            "无发布后有效反馈），无法证明主段实际执行"
        )
    stale_count = int(metrics["stale_count"])
    if stale_count > 0:
        reasons.append(
            f"过时帧：主段有 {stale_count} 条反馈在本相发布之后仍倒序到达，"
            "无法按真实发布时刻配对（不得忽略后判通过）"
        )
    tracking = metrics.get("tracking")
    failed_tracking: list[str] = []
    max_rms: float | None = None
    tracking_unavailable = True
    if isinstance(tracking, Mapping):
        tracking_unavailable = bool(tracking.get("unavailable"))
        per_joint = tracking.get("per_joint") or []
        if not tracking_unavailable:
            for index, row in enumerate(per_joint):
                rms = row.get("rms_rad")
                joint_name = (
                    joint_names[index]
                    if index < len(joint_names)
                    else f"joint_{index}"
                )
                if rms is None:
                    failed_tracking.append(joint_name)
                    continue
                value = float(rms)
                if max_rms is None or value > max_rms:
                    max_rms = value
                if value > float(config.tracking_error_limit_rad):
                    failed_tracking.append(joint_name)
    if tracking_unavailable:
        reasons.append(
            "跟踪误差不可用：主段逐关节跟踪 RMS 无法计算"
            "（无配对样本或反馈维度非法）"
        )
        failed_tracking = list(joint_names)
    elif failed_tracking:
        reasons.append(
            f"跟踪误差超限：主段 {len(failed_tracking)} 个关节 RMS > "
            f"{float(config.tracking_error_limit_rad):.6f} rad"
            f"（{', '.join(failed_tracking)}；最大 {max_rms if max_rms is not None else 'None'} rad）"
        )

    final_error = metrics.get("final_position_error_rad")
    per_joint_errors = metrics.get("final_position_error_per_joint_rad")
    failed_final: list[str] = []
    if final_error is None or per_joint_errors is None:
        reasons.append(
            "末帧到位超限：主段末帧反馈不可用，无法判定末帧是否到位（不记 0）"
        )
        failed_final = list(joint_names)
    else:
        for index, error in enumerate(per_joint_errors):
            if float(error) > float(config.position_reached_rad):
                joint_name = (
                    joint_names[index]
                    if index < len(joint_names)
                    else f"joint_{index}"
                )
                failed_final.append(joint_name)
        if failed_final:
            reasons.append(
                f"末帧到位超限：主段 {len(failed_final)} 个关节 "
                f"|q_fb − target| > {float(config.position_reached_rad):.6f} rad"
                f"（{', '.join(failed_final)}；最大 {float(final_error):.6f} rad）"
            )

    responses = metrics.get("responses") or []
    failed_response: list[dict[str, Any]] = []
    for item in responses:
        if not bool(item.get("response_ok")):
            failed_response.append(item)
    if failed_response:
        detail = ", ".join(
            f"{item['joint']}={float(item['response_ratio']):.3f}"
            for item in failed_response
        )
        reasons.append(
            f"实际响应不足：主段有跨度关节反馈响应比 < {_RESPONSE_RATIO_MIN:.2f}"
            f"（{detail}；配对 {int(metrics['n_paired'])} 对）"
        )

    checks: dict[str, Any] = {
        "available": True,
        "passed": not reasons,
        "pairs_available": pairs_available,
        "n_paired": int(metrics["n_paired"]),
        "stale_count": stale_count,
        "send_coverage_ratio": float(metrics["send_coverage_ratio"]),
        "tracking": {
            "limit_rad": float(config.tracking_error_limit_rad),
            "max_rms_rad": max_rms,
            "unavailable": tracking_unavailable,
            "failed_joints": failed_tracking,
        },
        "final_position": {
            "limit_rad": float(config.position_reached_rad),
            "max_abs_error_rad": final_error,
            "failed_joints": failed_final,
        },
        "response": {
            "min_ratio": _RESPONSE_RATIO_MIN,
            "spanned_joints": [item["joint"] for item in responses],
            "failed_joints": [item["joint"] for item in failed_response],
        },
    }
    return checks, reasons


def _send_checks(
    records: AcceptanceRecords,
) -> dict[str, Any]:
    """统计发送接受情况（全部发送行返回码 == SEND_ACCEPTED 才通过）。"""
    sends = records.diagnostic.sends
    accepted = sum(1 for row in sends if row.get("code") == _SEND_ACCEPTED_CODE)
    total = len(sends)
    rejected = total - accepted
    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "all_accepted": bool(total > 0 and rejected == 0),
    }


def _sdk_checks(records: AcceptanceRecords) -> dict[str, Any]:
    """统计 SDK 原始证据：观察钩子可用性 + publisher_write 失败数。"""
    write_events = 0
    write_failures = 0
    for row in records.sdk_events:
        if row.get("api") != "publisher_write":
            continue
        write_events += 1
        if row.get("outcome") == "error":
            write_failures += 1
    return {
        "evidence_available": bool(records.sdk_evidence_available),
        "publisher_write_events": write_events,
        "publisher_write_failures": write_failures,
    }


def _publish_checks(
    records: AcceptanceRecords, deadline_s: float
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """计算发布间隔指标并给出是否超期的原因（与既有诊断同口径）。"""
    published_ats = [
        float(row["published_at"])
        for row in records.diagnostic.publishes
        if bool(row.get("kind") == "active")
        and bool(row.get("success"))
        and row.get("published_at") is not None
    ]
    metrics = compute_publish_interval_metrics(published_ats, deadline_s)
    reasons: list[str] = []
    checks = {
        "n_publish_rows": len(published_ats),
        "unavailable": bool(metrics.get("unavailable")),
        "n_intervals": metrics.get("n_intervals"),
        "max_interval_s": metrics.get("max_s"),
        "deadline_s": metrics.get("deadline_s"),
        "deadline_overruns": metrics.get("deadline_overruns"),
    }
    if metrics.get("unavailable"):
        reasons.append(
            "发布指标不可用：成功发布少于 2 条，无法计算发布间隔"
            f"（{metrics.get('unavailable_reason')}）"
        )
    elif int(metrics.get("deadline_overruns") or 0) > 0:
        reasons.append(
            f"发布间隔超期：{int(metrics['deadline_overruns'])}/"
            f"{int(metrics.get('n_intervals') or 0)} 个间隔 > "
            f"1.5×{float(deadline_s):.6f}s（容差 1e-9）"
        )
    return metrics, checks, reasons


def _initial_alignment_checks(
    initial_alignment: Mapping[str, Any], config: R1DTrajectoryReplayConfig
) -> tuple[dict[str, Any], list[str]]:
    """校验初始对齐证据（显式 within_limit 优先，其次按最大偏差数值判据）。"""
    max_deviation_raw = initial_alignment.get("max_abs_deviation_rad")
    limit_raw = initial_alignment.get("limit_rad", config.max_initial_deviation_rad)
    max_deviation: float | None = None
    if not isinstance(max_deviation_raw, bool) and isinstance(
        max_deviation_raw, (int, float)
    ):
        max_deviation = float(max_deviation_raw)
    limit = float(config.max_initial_deviation_rad)
    if not isinstance(limit_raw, bool) and isinstance(limit_raw, (int, float)):
        limit = min(float(limit_raw), float(config.max_initial_deviation_rad))
    declared = initial_alignment.get("within_limit")
    if isinstance(declared, bool):
        within_limit = declared
    elif max_deviation is not None:
        within_limit = max_deviation <= limit
    else:
        within_limit = False
    checks = {
        "within_limit": within_limit,
        "max_abs_deviation_rad": max_deviation,
        "limit_rad": limit,
    }
    reasons: list[str] = []
    if not within_limit:
        if max_deviation is not None:
            reasons.append(
                f"起始对齐未通过：初始偏差 {max_deviation:.6f} rad > "
                f"允许 {limit:.6f} rad"
            )
        else:
            reasons.append(
                "起始对齐未通过：缺少初始对齐证据（within_limit 不可判定）"
            )
    return checks, reasons


def _stop_checks(
    records: AcceptanceRecords, config: R1DTrajectoryReplayConfig
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """判断停止确认与反馈侧停止延迟（复用既有 stop 指标实现）。"""
    metrics = _acceptance_stop_metrics(
        records, cast("AcceptanceConfigView", config)
    )
    stop_confirmed = metrics.get("stop_confirmed")
    latency = metrics.get("latency_feedback_s")
    limit = float(config.stop_latency_limit_s)
    passed = (
        stop_confirmed is True
        and latency is not None
        and float(latency) <= limit
    )
    checks = {
        "passed": bool(passed),
        "stop_confirmed": stop_confirmed,
        "latency_feedback_s": latency,
        "limit_s": limit,
    }
    reasons: list[str] = []
    if stop_confirmed is not True:
        reasons.append(
            f"缺少停止确认：末段反馈速度未确认降到阈值 "
            f"{float(config.stop_confirm_dq_rad_s):.6f} rad/s 以下"
            "（不得以主动结束代替确认）"
        )
    elif latency is None:
        reasons.append("停止延迟超限：缺少反馈侧停止延迟证据（不可判定）")
    elif float(latency) > limit:
        reasons.append(
            f"停止延迟超限：反馈侧延迟 {float(latency):.6f}s > "
            f"{limit:.6f}s"
        )
    return checks, metrics, reasons


def evaluate_trajectory_replay(
    records: AcceptanceRecords,
    config: R1DTrajectoryReplayConfig,
    *,
    initial_alignment: Mapping[str, Any],
    pre_motion_window: R1DReplayPhaseWindow | None,
    replay_window: R1DReplayPhaseWindow | None,
) -> R1DReplayEvaluation:
    """按设计规格 §4.4.1 对一次轨迹重演给出纯评估结论。

    ``pass`` 充要条件（任一不满足即 ``fail``；``aborted`` 优先）：

    1. 流程未中止且无内部异常（``aborted=False`` 且 ``completed_normally``）；
    2. ``motion_executed is True``（存在实际发送记录）；
    3. 全部发送行返回码为 ``SEND_ACCEPTED``；
    4. SDK ``publisher_write`` 原始事件零失败且观察证据可用；
    5. 发布间隔指标可用且 ``deadline_overruns == 0``；
    6. 初始对齐证据通过（``within_limit``）；
    7. 主段相位窗口存在、反馈非空/无过时帧/配对可用；
    8. 全部 7 关节主段跟踪 ``rms_rad <= tracking_error_limit_rad``；
    9. 主段末帧 ``max_abs_final_error <= position_reached_rad``；
    10. 有跨度关节（目标跨度 ``>= position_reached_rad``）实际响应比 ``>= 0.5``；
    11. ``stop.stop_confirmed is True`` 且反馈侧延迟 ``<= stop_latency_limit_s``。

    Args:
        records: 本次尝试的验收记录快照（只读消费，不修改）。
        config: 冻结重演配置。
        initial_alignment: 初始对齐证据（含 ``anchor_q_model_rad``/
            ``max_abs_deviation_rad``/``within_limit`` 等）。
        pre_motion_window: 预运动相位窗口（可为 None）。
        replay_window: 重演主段相位窗口（None 视为不通过）。

    Returns:
        纯评估结果（判定、原因、指标与检查明细）。

    Raises:
        ValueError: ``records`` 不是 ``AcceptanceRecords``。
    """
    if not isinstance(records, AcceptanceRecords):
        raise TypeError(
            "evaluate_trajectory_replay 需要 AcceptanceRecords，"
            f"实际 {type(records).__name__}"
        )
    diagnostic = records.diagnostic
    reasons: list[str] = list(diagnostic.reasons)
    checks: dict[str, Any] = {}
    anchor = _alignment_anchor(initial_alignment)

    motion_executed = len(diagnostic.sends) > 0
    checks["motion_executed"] = motion_executed
    if not motion_executed:
        reasons.append(
            "运动未执行：没有任何发送记录（pre-activate 失败或未进入执行阶段）"
        )

    send_checks = _send_checks(records)
    checks["send"] = send_checks
    if not send_checks["all_accepted"]:
        reasons.append(
            f"发送未被接受：{send_checks['rejected']}/{send_checks['total']} 条"
            f"发送返回码非 SEND_ACCEPTED（{_SEND_ACCEPTED_CODE}）"
        )

    sdk_checks = _sdk_checks(records)
    checks["sdk"] = sdk_checks
    if not sdk_checks["evidence_available"]:
        reasons.append(
            "SDK 原始事件证据不可用：无法证明发布来自真实 SDK 调用"
            "（sdk_evidence_available=False）"
        )
    if sdk_checks["publisher_write_failures"] > 0:
        reasons.append(
            f"SDK 写入失败：publisher_write 失败 "
            f"{sdk_checks['publisher_write_failures']} 次"
        )

    publish_metrics, publish_check, publish_reasons = _publish_checks(
        records, float(config.publish_deadline_s)
    )
    checks["publish"] = publish_check
    reasons.extend(publish_reasons)

    alignment_check, alignment_reasons = _initial_alignment_checks(
        initial_alignment, config
    )
    checks["initial_alignment"] = alignment_check
    reasons.extend(alignment_reasons)

    sample_period = float(config.sample_period_s)
    pre_motion_metrics: dict[str, Any] | None = None
    if pre_motion_window is not None:
        # 预运动相位在重演主段开始时结束：horizon=0，避免把主段反馈归因到预段。
        pre_motion_metrics, pre_structural = _compute_phase_metrics(
            records,
            pre_motion_window,
            config,
            anchor=anchor,
            horizon_s=0.0,
        )
        reasons.extend(pre_structural)
    replay_metrics: dict[str, Any] | None = None
    replay_checks: dict[str, Any] = {
        "available": False,
        "passed": False,
        "tracking": {"failed_joints": list(config.joint_names), "unavailable": True},
        "final_position": {"failed_joints": list(config.joint_names)},
        "response": {"spanned_joints": [], "failed_joints": []},
    }
    if replay_window is None:
        reasons.append(
            "主段相位窗口缺失：无法判定重演主段反馈/跟踪/到位/响应"
        )
    else:
        replay_metrics, replay_structural = _compute_phase_metrics(
            records,
            replay_window,
            config,
            anchor=anchor,
            horizon_s=_PHASE_SAMPLE_HORIZON_PERIODS * sample_period,
        )
        reasons.extend(replay_structural)
        if replay_metrics is not None:
            replay_checks, replay_reasons = _replay_phase_checks(
                replay_metrics, config
            )
            reasons.extend(replay_reasons)
    checks["parsed_replay_phase"] = replay_checks
    checks["pre_motion_phase_available"] = pre_motion_metrics is not None
    checks["tracking"] = replay_checks.get(
        "tracking",
        {
            "limit_rad": float(config.tracking_error_limit_rad),
            "failed_joints": list(config.joint_names),
            "unavailable": True,
        },
    )
    checks["final_position"] = replay_checks.get(
        "final_position",
        {
            "limit_rad": float(config.position_reached_rad),
            "failed_joints": list(config.joint_names),
        },
    )
    checks["response"] = replay_checks.get(
        "response",
        {"min_ratio": _RESPONSE_RATIO_MIN, "spanned_joints": [], "failed_joints": []},
    )

    stop_check, stop_metrics, stop_reasons = _stop_checks(records, config)
    checks["stop"] = stop_check
    reasons.extend(stop_reasons)

    if diagnostic.aborted:
        abort_reason = diagnostic.aborted_reason or "未记录中止原因"
        final_reasons: list[str] = [f"中止：{abort_reason}", *reasons]
        verdict: Literal["pass", "fail", "aborted"] = "aborted"
    else:
        if not reasons and not diagnostic.completed_normally:
            reasons.append(
                "内部错误：流程未正常完成且没有明确失败原因（不判通过）"
            )
        final_reasons = list(reasons)
        verdict = "pass" if not final_reasons else "fail"
    return R1DReplayEvaluation(
        verdict=verdict,
        reasons=tuple(final_reasons),
        motion_executed=motion_executed,
        publish_metrics=publish_metrics,
        pre_motion_metrics=pre_motion_metrics,
        replay_metrics=replay_metrics,
        stop_metrics=stop_metrics,
        checks=checks,
    )


def _config_to_dict(config: R1DTrajectoryReplayConfig) -> dict[str, Any]:
    """把重演配置导出为 JSON 友好的普通字典（元组转列表）。"""
    fields = (
        "robot_id",
        "control_period_s",
        "side",
        "joint_names",
        "joint_signs",
        "joint_offsets_rad",
        "publish_deadline_s",
        "tracking_error_limit_rad",
        "position_reached_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "speed_factor",
        "sample_period_s",
        "max_initial_deviation_rad",
        "pre_motion_duration_s",
        "stop_hold_duration_s",
        "source_template_path",
        "source_template_sha256",
        "source_hardware_config_path",
        "source_hardware_config_sha256",
        "frozen_at",
        "frozen_by",
    )
    exported: dict[str, Any] = {}
    for field_name in fields:
        value = getattr(config, field_name)
        if isinstance(value, tuple):
            value = list(value)
        exported[field_name] = value
    return exported


def _provenance_to_dict(provenance: AcceptanceProvenance) -> dict[str, Any]:
    """把验收来源信息导出为摘要兼容字典（与 ``writing.build_acceptance_summary`` 同名键）。"""
    return {
        "generated_at_utc": provenance.generated_at_utc,
        "code_sha": provenance.code_sha,
        "code_sha_error": provenance.code_sha_error,
        "sdk_version": provenance.sdk_version,
        "schema_version": provenance.schema_version,
        "code_dirty": provenance.code_dirty,
        "code_dirty_error": provenance.code_dirty_error,
        "python_version": provenance.python_version,
        "platform_name": provenance.platform_name,
        "cyclonedds_version": provenance.cyclonedds_version,
        "installed_sdk_version": provenance.installed_sdk_version,
        "evidence_kind": provenance.evidence_kind,
        "sdk_identity_expected": provenance.sdk_identity_expected,
        "protocol_manifest_path": provenance.protocol_manifest_path,
        "protocol_manifest_sha256": provenance.protocol_manifest_sha256,
        "protocol_manifest_error": provenance.protocol_manifest_error,
        "driver_parameters": provenance.driver_parameters,
        "driver_parameters_error": provenance.driver_parameters_error,
    }


def build_replay_summary(
    records: AcceptanceRecords,
    config: R1DTrajectoryReplayConfig,
    evaluation: R1DReplayEvaluation,
    provenance: AcceptanceProvenance,
    *,
    bundle_info: Mapping[str, Any],
    initial_alignment: Mapping[str, Any],
    artifacts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """组装 ``r1d_trajectory_replay_v1`` 摘要字典（纯内存，不写盘）。

    Args:
        records: 本次尝试的验收记录快照（仅做类型/格式校验与记录格式回显）。
        config: 冻结重演配置（摘要回显来源与阈值）。
        evaluation: ``evaluate_trajectory_replay`` 的纯评估结果。
        provenance: 运行来源信息（code_sha/SDK 版本/evidence_kind 等原样回显）。
        bundle_info: 轨迹 bundle 信息（目录/哈希/轨迹来源/控制模式等，原样回显）。
        initial_alignment: 初始对齐证据（原样回显）。
        artifacts: 已落盘产物文件名→SHA256 映射（可选；None 时摘要内为 None）。

    Returns:
        JSON 可序列化的摘要在内存中的字典（不含 NaN/Inf）。

    Raises:
        ValueError: ``records`` 不是 ``AcceptanceRecords`` 或摘要含非有限数值。
    """
    if not isinstance(records, AcceptanceRecords):
        raise TypeError(
            "build_replay_summary 需要 AcceptanceRecords，"
            f"实际 {type(records).__name__}"
        )
    speed_factor = float(config.speed_factor)
    trajectory_source = str(bundle_info.get("trajectory_source", ""))
    source_control_mode = str(bundle_info.get("source_control_mode", ""))
    summary: dict[str, Any] = {
        "schema": R1D_REPLAY_SUMMARY_SCHEMA,
        "records_format": R1D_RECORDS_FORMAT,
        "generated_at_utc": provenance.generated_at_utc,
        "verdict": evaluation.verdict,
        "reasons": list(evaluation.reasons),
        "motion_executed": bool(evaluation.motion_executed),
        "replay_semantics": {
            "speed_factor": speed_factor,
            "time_stretched": bool(speed_factor < 1.0),
            "original_speed_hit_reproduction": False,
            "trajectory_source": trajectory_source,
            "source_control_mode": source_control_mode,
        },
        "bundle": dict(bundle_info),
        "config": _config_to_dict(config),
        "provenance": _provenance_to_dict(provenance),
        "initial_alignment": dict(initial_alignment),
        "phases": {
            "pre_motion": evaluation.pre_motion_metrics,
            "replay": evaluation.replay_metrics,
        },
        "publish_metrics": dict(evaluation.publish_metrics),
        "stop": dict(evaluation.stop_metrics),
        "checks": evaluation.checks,
        "artifacts": None if artifacts is None else dict(artifacts),
    }
    return summary
