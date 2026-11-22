"""R1D 诊断纯评估层（S1 切片）。

本模块只消费 ``DiagnosticRecords`` 证据快照与 ``DiagnosticConfigView`` 配置视图：
计算发布间隔、跟踪误差、停止延迟指标，并按旧诊断实现逐字一致的文案与顺序给出
判定。它不接收驱动/时钟/输出目录，不做文件写入、Git 查询或任何 I/O，也不修改
输入记录；依赖方向 ``records ← evaluation``（``writing`` 与本模块互不依赖、
互不导入；不反向依赖旧模块 ``src.real.r1d_diagnostics``）。

迁移自旧采集器的三个纯函数与阈值判定逻辑，行为与文案保持 100% 不变。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from src.real.diagnostics.records import (
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticRecords,
)

# 模型序 7 关节数（R1D 单侧臂）。与 src.real.r1d_config.R1D_ARM_JOINT_COUNT 一致；
# 该配置模块依赖 yaml/robot_profile 且无类型存根，纯评估层不 import 它，
# 由测试侧断言两者一致以防漂移。
_R1D_ARM_JOINT_COUNT = 7

# 发布间隔超期判据：间隔严格大于 1.5×期限；1e-9 仅吸收浮点尾差，不放宽判据。
# （半拍容差吸收发布/唤醒开销，见旧模块同名常量注释；软件工程参数非实机数值。）
_PUBLISH_INTERVAL_TOLERANCE_S = 1e-9
_PUBLISH_INTERVAL_OVERRUN_RATIO = 0.5

# 配对规则说明（随 tracking_metrics 落盘；文案与旧实现逐字一致）。
_ALIGNMENT_RULE = (
    "每条成功发布的 active 记录（published_at、q_sdk=SDK 侧数值按模型序排列）"
    "与帧接收时刻（received_at，与模型序状态同帧原子取得）严格晚于 "
    "published_at 的最早未消费状态样本配对；目标换算到模型序 "
    "q_target=(q_sdk−offset)·sign（换算参数来自现场校准节）；误差 = "
    "q_fb_model − q_target（模型序 rad）。同一物理反馈帧（身份 = "
    "received_at + sequence）只作一条命令的反馈证据——重复采样到的"
    "同一缓存帧不为后续命令重复作证；received_at ≤ 发布时刻的发布前"
    "缓存与无可靠帧时间的样本均不参与配对。无匹配样本记录计入 "
    "no_match_samples，不参与误差统计；无配对样本时各关节误差 "
    "unavailable（不记 0）。"
)

# 停止延迟双口径文案（读数方无需回查源码；与旧实现逐字一致）。
_LATENCY_SOFTWARE_SCOPE = (
    "软件侧/观察上界口径：停止请求→slow_stop 返回"
    "（含有限停止序列发布、发布后低速反馈确认等待与退权/调用"
    "开销；是软件观察上界，不是纯计划执行时长，亦非精确机械"
    "减速时间）"
)
_LATENCY_FEEDBACK_SCOPE = (
    "反馈侧/实测口径：停止请求→首个晚于请求且|dq|≤阈值的新鲜"
    "反馈样本（含机械减速响应与采样量化，现场验收引用此值）"
)


def compute_publish_interval_metrics(
    published_ats: Sequence[float], deadline_s: float | None
) -> dict[str, Any]:
    """计算成功 active 发布记录的间隔分位与超期次数。

    Args:
        published_ats: 成功 active 发布的时刻序列（秒）。
        deadline_s: 发布间隔期限（秒）；None 表示未冻结，只算指标不判超期。

    Returns:
        指标字典：``n_intervals``、``p50_s``/``p95_s``/``p99_s``/``max_s``、
        ``deadline_s``、``deadline_overruns``、``unavailable`` 与
        ``unavailable_reason``；不足 2 条时数值项为 None 并标记 unavailable。
    """
    count = len(published_ats)
    if count < 2:
        return {
            "n_intervals": max(0, count - 1),
            "p50_s": None,
            "p95_s": None,
            "p99_s": None,
            "max_s": None,
            "deadline_s": deadline_s,
            "deadline_overruns": None,
            "unavailable": True,
            "unavailable_reason": "成功 active 发布记录不足 2 条，无法计算间隔指标",
        }
    intervals = np.diff(np.asarray(published_ats, dtype=np.float64))
    deadline_overruns: int | None = None
    if deadline_s is not None:
        overrun_threshold = deadline_s * (1.0 + _PUBLISH_INTERVAL_OVERRUN_RATIO)
        deadline_overruns = int(
            np.count_nonzero(
                intervals > overrun_threshold + _PUBLISH_INTERVAL_TOLERANCE_S
            )
        )
    return {
        "n_intervals": int(intervals.size),
        "p50_s": float(np.percentile(intervals, 50)),
        "p95_s": float(np.percentile(intervals, 95)),
        "p99_s": float(np.percentile(intervals, 99)),
        "max_s": float(np.max(intervals)),
        "deadline_s": deadline_s,
        "deadline_overruns": deadline_overruns,
        "unavailable": False,
        "unavailable_reason": None,
    }


def compute_tracking_error_metrics(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """计算逐关节跟踪误差（模型序 q_fb − q_target）。

    Args:
        pairs: ``(目标, 反馈)`` 配对序列，数组为模型序 7 维关节角（rad）。

    Returns:
        指标字典：``per_joint``（每关节 ``rms_rad``/``max_rad``）、
        ``n_matched``、``unavailable`` 与 ``unavailable_reason``；无配对样本
        时各关节误差为 None 并标记 unavailable（不记 0）。
    """
    if not pairs:
        return {
            "per_joint": [
                {"rms_rad": None, "max_rad": None}
                for _ in range(_R1D_ARM_JOINT_COUNT)
            ],
            "n_matched": 0,
            "unavailable": True,
            "unavailable_reason": "无配对样本（无成功发布记录或无发布后有效反馈）",
        }
    errors = np.stack(
        [
            np.asarray(feedback, dtype=np.float64) - np.asarray(target, dtype=np.float64)
            for target, feedback in pairs
        ]
    )
    joint_count = int(errors.shape[1])
    per_joint = [
        {
            "rms_rad": float(np.sqrt(np.mean(errors[:, joint] ** 2))),
            "max_rad": float(np.max(np.abs(errors[:, joint]))),
        }
        for joint in range(joint_count)
    ]
    return {
        "per_joint": per_joint,
        "n_matched": int(errors.shape[0]),
        "unavailable": False,
        "unavailable_reason": None,
    }


def _pair_feedback_frames(
    publish_rows: Sequence[tuple[float, np.ndarray | None]],
    sample_rows: Sequence[
        tuple[float | None, int | None, np.ndarray | None]
    ],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """按"严格晚于发布时间的最早未消费帧"为每条成功发布配对反馈。

    帧身份 = ``(received_at, sequence)``：同一物理帧的重复采样只作一条命令的
    反馈证据；发布前缓存（``received_at <= published_at``）与无可靠帧时间的
    样本不参与配对。无目标或无匹配样本的发布计入 ``no_match``。

    Args:
        publish_rows: ``(published_at, q_target)`` 序列；``q_target`` 可为 None。
        sample_rows: 已按接收时刻升序的 ``(received_at, sequence, q_fb)`` 序列。

    Returns:
        ``(pairs, no_match)``：``pairs`` 为 ``(q_target, q_fb)`` 列表，
        ``no_match`` 为未匹配到样本的发布条数。
    """
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    no_match = 0
    index = 0
    last_consumed: tuple[float, int | None] | None = None
    for published_at, q_target in publish_rows:
        if q_target is None:
            no_match += 1
            continue
        matched: np.ndarray | None = None
        while index < len(sample_rows):
            received_at, sequence, q_feedback = sample_rows[index]
            index += 1
            if received_at is None or received_at <= published_at:
                continue
            identity = (float(received_at), sequence)
            if identity == last_consumed:
                continue
            matched = q_feedback
            last_consumed = identity
            break
        if matched is None:
            no_match += 1
            continue
        pairs.append((q_target, matched))
    return pairs, no_match


def _tracking_error_metrics(
    records: DiagnosticRecords, config: DiagnosticConfigView
) -> dict[str, Any]:
    """从证据快照计算跟踪误差（仅 tracking 模式调用）。"""
    signs_value: Any = config.joint_signs
    offsets_value: Any = config.joint_offsets_rad
    signs = np.asarray(signs_value, dtype=np.float64)
    offsets = np.asarray(offsets_value, dtype=np.float64)

    publish_rows: list[tuple[float, np.ndarray | None]] = []
    for row in records.publishes:
        if not (row["success"] and row["kind"] == "active"):
            continue
        q_sdk = row["q_sdk"]
        if q_sdk is None:
            publish_rows.append((float(row["published_at"]), None))
        else:
            publish_rows.append(
                (float(row["published_at"]), (q_sdk - offsets) * signs)
            )

    sample_rows: list[tuple[float, int | None, np.ndarray]] = []
    for sample in records.samples:
        if sample["error"] is not None or sample["q"] is None:
            continue
        if sample["received_at"] is None:
            continue
        sample_rows.append(
            (float(sample["received_at"]), sample["sequence"], sample["q"])
        )
    sample_rows.sort(key=lambda item: item[0])

    pairs, no_match = _pair_feedback_frames(publish_rows, sample_rows)
    metrics = compute_tracking_error_metrics(pairs)
    metrics["no_match_samples"] = no_match
    metrics["alignment_rule"] = _ALIGNMENT_RULE
    return metrics


def _stop_metrics(
    records: DiagnosticRecords, config: DiagnosticConfigView
) -> dict[str, Any]:
    """停止指标：软件观察延迟与反馈达阈值延迟分口径返回。"""
    info = records.stop_info
    latency_software: float | None = None
    latency_feedback: float | None = None
    if (
        info["requested_at_s"] is not None
        and info["software_detected_at_s"] is not None
    ):
        latency_software = float(info["software_detected_at_s"]) - float(
            info["requested_at_s"]
        )
    if (
        info["requested_at_s"] is not None
        and info["feedback_below_threshold_at_s"] is not None
    ):
        latency_feedback = float(info["feedback_below_threshold_at_s"]) - float(
            info["requested_at_s"]
        )
    return {
        "requested": bool(info["requested"]),
        "requested_at_s": info["requested_at_s"],
        "software_detected_at_s": info["software_detected_at_s"],
        "feedback_below_threshold_at_s": info["feedback_below_threshold_at_s"],
        "stop_confirmed": info["stop_confirmed"],
        "final_phase": info["final_phase"],
        "source": info["source"],
        "latency_software_s": latency_software,
        "latency_feedback_s": latency_feedback,
        "latency_software_scope": _LATENCY_SOFTWARE_SCOPE,
        "latency_feedback_scope": _LATENCY_FEEDBACK_SCOPE,
        "threshold_rad_s": config.stop_confirm_dq_threshold,
    }


def _apply_threshold_verdicts(
    records: DiagnosticRecords,
    config: DiagnosticConfigView,
    publish: dict[str, Any],
    tracking: dict[str, Any] | None,
    stop: dict[str, Any],
    reasons: list[str],
) -> None:
    """按现场阈值把超限/证据不足逐项追加到局部原因列表（顺序同旧实现）。

    只 append 到调用方传入的局部列表，不去重、不修改输入记录；tracking 模式
    要求发布间隔证据 + 实际运动证据 + 完整有限阈值，缺任一项不判通过。
    """
    if (
        not publish["unavailable"]
        and publish["deadline_overruns"] is not None
        and int(publish["deadline_overruns"]) > 0
    ):
        reasons.append(
            f"publish 间隔超期 {int(publish['deadline_overruns'])} 次"
            f"（判据 > {1.0 + _PUBLISH_INTERVAL_OVERRUN_RATIO:.1f}×期限"
            f"={publish['deadline_s']}s，max={publish['max_s']:.6f}s）"
        )
    if config.mode != "tracking":
        return

    if publish["unavailable"]:
        reasons.append(
            "发布间隔证据不足：成功 active 发布记录不足 2 条，"
            "无法判定发布节奏——不足以判定跟踪验收通过"
        )
    selected_joint = config.selected_joint
    if selected_joint is None:  # pragma: no cover - 构造校验保证
        reasons.append(
            "selected_joint 缺失：tracking 判定要求选中关节"
            "（构造校验未生效，无法比较实际发布目标跨度）"
        )
        return
    actual_targets: list[float] = []
    for row in records.publishes:
        if row["kind"] != "active" or not row["success"]:
            continue
        q_sdk = row["q_sdk"]
        if q_sdk is None:
            continue
        try:
            value = float(q_sdk[selected_joint])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(value):
            actual_targets.append(value)
    if len(actual_targets) < 2:
        reasons.append(
            "实际发布目标证据不足：有效 active 发布目标仅 "
            f"{len(actual_targets)} 条（至少需要 2 条成功且 "
            "selected_joint 目标有限的 active 记录才能比较实际跨度）"
            "——不足以判定跟踪验收通过"
        )
    else:
        actual_span = max(actual_targets) - min(actual_targets)
        expected_span = config.expected_target_span_rad()
        if actual_span < 0.5 * expected_span:
            reasons.append(
                "实际发布的 SDK 侧目标（按模型序排列）未覆盖波形："
                f"actual={actual_span:.6f} rad < "
                f"0.5×expected={0.5 * expected_span:.6f} rad"
                f"（expected={expected_span:.6f} rad）"
                "——目标未随波形运动，不足以判定跟踪验收通过"
            )

    missing = [
        name
        for name, value in (
            ("tracking_error_limit_rad", config.tracking_error_limit_rad),
            ("stop_latency_limit_s", config.stop_latency_limit_s),
        )
        if value is None
    ]
    if missing:
        reasons.append(
            f"验收阈值缺失（{', '.join(missing)}）：tracking 验收要求"
            "完整有限阈值——本次仅完成数据采集，不构成验收通过"
            "（G4 冻结阈值后重跑方可判定）"
        )

    if tracking is None:  # pragma: no cover - tracking 模式必传入指标
        raise ValueError("tracking 模式缺少跟踪误差指标")
    if tracking["unavailable"]:
        reasons.append(
            "跟踪误差不可得（无配对样本）：无样本不能得出零误差通过——"
            f"{tracking['unavailable_reason']}"
        )
    elif config.tracking_error_limit_rad is not None:
        worst = max(item["max_rad"] for item in tracking["per_joint"])
        if worst > float(config.tracking_error_limit_rad):
            reasons.append(
                f"跟踪误差超阈值：max={worst:.6f} rad > "
                f"tracking_error_limit_rad={config.tracking_error_limit_rad}"
            )

    if (
        config.stop_latency_limit_s is not None
        and stop["latency_feedback_s"] is not None
        and float(stop["latency_feedback_s"]) > float(config.stop_latency_limit_s)
    ):
        reasons.append(
            f"停止延迟超阈值：反馈侧 {stop['latency_feedback_s']:.6f}s > "
            f"stop_latency_limit_s={config.stop_latency_limit_s}"
        )


def evaluate_diagnostic(
    records: DiagnosticRecords, config: DiagnosticConfigView
) -> DiagnosticEvaluation:
    """对证据快照做纯评估：三组指标 + 判定 + 原因（不改输入、无副作用）。

    顺序与旧实现一致：发布间隔指标 → 跟踪误差指标（仅 tracking）→ 停止指标 →
    阈值判定（原因追加到局部副本）→ verdict。verdict 优先级：aborted 最高；
    否则有原因即 fail；否则 completed_normally 为 pass；既未完成又无原因按 fail
    并追加兜底原因。``aborted_reason`` 非 None 时以 ``中止：...`` 置于原因首位。
    ``notes`` 只是降级说明，不参与判定。

    Args:
        records: 不可变证据快照（samples/publishes/stop_info/reasons/标志位）。
        config: 只读配置视图（含阈值与预期波形跨度方法）。

    Returns:
        ``DiagnosticEvaluation``：三组指标、verdict 与原因元组（含既有原因，
        保序不去重）。
    """
    publish_metrics = compute_publish_interval_metrics(
        [
            float(row["published_at"])
            for row in records.publishes
            if row["success"] and row["kind"] == "active"
        ],
        config.publish_deadline_s,
    )
    tracking_metrics: dict[str, Any] | None = None
    if config.mode == "tracking":
        tracking_metrics = _tracking_error_metrics(records, config)
    stop_metrics = _stop_metrics(records, config)

    reasons = list(records.reasons)
    _apply_threshold_verdicts(
        records, config, publish_metrics, tracking_metrics, stop_metrics, reasons
    )

    verdict: Literal["pass", "fail", "aborted"]
    if records.aborted:
        verdict = "aborted"
    elif reasons:
        verdict = "fail"
    elif records.completed_normally:
        verdict = "pass"
    else:
        verdict = "fail"
        reasons.append("内部错误：流程未正常完成也无失败原因，按失败处理")
    if records.aborted_reason is not None:
        reasons.insert(0, f"中止：{records.aborted_reason}")

    return DiagnosticEvaluation(
        publish_metrics=publish_metrics,
        tracking_metrics=tracking_metrics,
        stop_metrics=stop_metrics,
        verdict=verdict,
        reasons=tuple(reasons),
    )
