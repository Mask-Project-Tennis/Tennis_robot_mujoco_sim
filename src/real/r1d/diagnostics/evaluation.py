"""R1D 诊断纯评估层（S1 切片）。

本模块只消费 ``DiagnosticRecords`` 证据快照与 ``DiagnosticConfigView`` 配置视图：
计算发布间隔、跟踪误差、停止延迟指标，并按旧诊断实现逐字一致的文案与顺序给出
判定。它不接收驱动/时钟/输出目录，不做文件写入、Git 查询或任何 I/O，也不修改
输入记录；依赖方向 ``records ← evaluation``（``writing`` 与本模块互不依赖、
互不导入；不反向依赖同包集成模块 ``src.real.r1d.r1d_diagnostics``）。

迁移自旧采集器的三个纯函数与阈值判定逻辑，行为与文案保持 100% 不变。

本模块只保留纯函数判定；需要读文件的“产物纯证据重评估”在
``src.real.r1d.diagnostics.reevaluation``（该模块单向依赖本模块，本模块不反向
依赖它，也不依赖 ``writing``/``acceptance``）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple

import numpy as np

from src.real.r1d.diagnostics.records import (
    AcceptanceConfigView,
    AcceptanceEvaluation,
    AcceptanceRecords,
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticRecords,
    PublishRecord,
    SampleRecord,
)

# 模型序 7 关节数（R1D 单侧臂）。与 src.real.r1d.r1d_config.R1D_ARM_JOINT_COUNT 一致；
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


def _publish_interval_reasons(publish_metrics: dict[str, Any]) -> list[str]:
    """按旧诊断同口径给出发布间隔超期原因（GLM-001）。

    旧诊断 ``_apply_threshold_verdicts`` 在 ``deadline_overruns > 0`` 时失败；
    验收判定此前只把间隔指标写进 ``publish_metrics`` 而不参与判定，等于放宽
    了冻结的 ``publish_deadline_s`` 阈值。本函数复用同一阈值常量与逐字文案，
    保证 acceptance 与旧诊断层口径一致，且在线判定与纯证据重评估共用它。

    Args:
        publish_metrics: ``compute_publish_interval_metrics`` 的返回值。

    Returns:
        超期原因列表（未超期或证据不足时为空）；证据不足本身由采样检查与
        必需阈值检查另行报告，不在此静默放过。
    """
    if publish_metrics.get("unavailable"):
        return []
    overruns = publish_metrics.get("deadline_overruns")
    if overruns is None or int(overruns) <= 0:
        return []
    return [
        (
            f"publish 间隔超期 {int(overruns)} 次"
            f"（判据 > {1.0 + _PUBLISH_INTERVAL_OVERRUN_RATIO:.1f}×期限"
            f"={publish_metrics['deadline_s']}s，"
            f"max={publish_metrics['max_s']:.6f}s）"
        )
    ]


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


# ---------------------------------------------------------------------------
# S4 验收判定（acceptance schema 增量）
# ---------------------------------------------------------------------------
# 本节只做“证据 → 判定”的纯函数计算，不读写文件、不访问时钟/Git/驱动/SDK。
# 判定口径（字段名与文案在此冻结，S5/S6 只消费、不再扩展同名字段）：
#
# 1. 先判用例是否已知、阈值是否完整合法（缺阈值只能“采到数据”，不得通过）；
# 2. 再判 SDK 原始事件证据是否可得且完整（未安装观察钩子 = 不可验证 = 失败）；
# 3. 再判只读不变式（任何控制权/发布事件或发布记录都失败）；
# 4. 再判采样覆盖是否足以支撑结论（不足按数据不足失败，不记 0 误差）；
# 5. 运动用例再判到位/跟踪/停止确认与停止延迟；
# 6. ``aborted`` 语义最高优先；正常完成且无原因为 pass；否则 fail 并补内部兜底原因。
#
# 检查明细写入 ``AcceptanceEvaluation.checks``，键集合随本文件冻结。

# 每个用例必需的阈值字段名（接受 ``AcceptanceConfigView`` 同名属性）。
# 值为空表示该用例不依赖阈值（只读用例只证明“只读不发布”）。
ACCEPTANCE_REQUIRED_THRESHOLDS: dict[str, tuple[str, ...]] = {
    "read_only": (),
    "hold": (
        "position_reached_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
    ),
    "point_to_point": (
        "position_reached_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
    ),
    "stop": (
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
    ),
    "single_joint": (
        "tracking_error_limit_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
    ),
    "multi_joint": (
        "tracking_error_limit_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
    ),
}

# 所有用例共有的 SDK 调用证据（打开/关闭读取通道）。
_ACCEPTANCE_SDK_BASE_EVENTS: tuple[tuple[str, str], ...] = (
    ("channel_factory_initialize", "open"),
    ("subscriber_create", "open"),
    ("subscriber_init", "open"),
    ("subscriber_close", "close"),
)

# 运动用例额外的 SDK 调用证据（获取控制权 → 发布 → 释放 → 关闭）。
_ACCEPTANCE_SDK_MOTION_EVENTS: tuple[tuple[str, str], ...] = (
    ("switcher_create", "acquire"),
    ("switcher_set_timeout", "acquire"),
    ("switcher_init", "acquire"),
    ("switcher_check_mode", "acquire"),
    ("publisher_create", "acquire"),
    ("publisher_init", "acquire"),
    ("publisher_write", "publish"),
    ("publisher_close", "release"),
    ("publisher_close", "close"),
)

# 只读用例禁止出现的控制权/发布类 API（出现即视为违反只读不变式）。
_ACCEPTANCE_CONTROL_APIS: frozenset[str] = frozenset(
    {
        "switcher_create",
        "switcher_set_timeout",
        "switcher_init",
        "switcher_check_mode",
        "switcher_release_mode",
        "publisher_create",
        "publisher_init",
        "publisher_write",
    }
)

# 采样覆盖判据：有效样本数至少 max(2, ceil(0.5 × 期望采样数))。
# 期望采样数来自配置的时长/采样周期；数据不足只说明证据不足，不得当作通过。
_ACCEPTANCE_MIN_VALID_SAMPLES = 2
_ACCEPTANCE_MIN_SAMPLE_COVERAGE_RATIO = 0.5

# 流程正常结束但既无失败原因又未标记正常完成时的兜底失败原因（文案冻结）。
_ACCEPTANCE_INTERNAL_FAILURE_REASON = (
    "内部错误：验收流程未正常完成也无失败原因，按失败处理"
)

# 跟踪误差超限时逐关节原因的关节名回退格式（模型序索引）。
_ACCEPTANCE_JOINT_FALLBACK_FORMAT = "joint[{index}]"

# 逐关节跟踪用例（S6）：其跟踪判定只由 ``checks["joint_tracking"]`` 决定。
# 旧 ``_acceptance_tracking_reasons``（“发布-采样”配对口径）只保留
# ``tracking_metrics`` 参考值，不再对这两个用例产生失败原因（M1）。
_ACCEPTANCE_JOINT_TRACKING_CASES: frozenset[str] = frozenset(
    {"single_joint", "multi_joint"}
)


def _acceptance_motion_required_events(case: str) -> tuple[tuple[str, str], ...]:
    """返回用例必需的 SDK 调用证据 (api, stage) 序列。"""
    if case == "read_only":
        return _ACCEPTANCE_SDK_BASE_EVENTS
    return _ACCEPTANCE_SDK_BASE_EVENTS + _ACCEPTANCE_SDK_MOTION_EVENTS


def _acceptance_valid_sample_rows(records: AcceptanceRecords) -> list[Any]:
    """筛出可用于判定的有效状态样本行。

    只读阶段不一定能冻结校准/布局，此时反馈只能是整机槽位原始帧
    （``full_q/full_dq``）；运动用例则要求模型序 ``q/dq``（用于到位/跟踪判定）。
    """
    rows: list[Any] = []
    for row in records.diagnostic.samples:
        if row.get("t") is None or row.get("error") is not None:
            continue
        model_feedback = row.get("q") is not None and row.get("dq") is not None
        full_feedback = (
            row.get("full_q") is not None and row.get("full_dq") is not None
        )
        if model_feedback or full_feedback:
            rows.append(row)
    return rows


def _acceptance_threshold_check(
    config: AcceptanceConfigView,
) -> tuple[dict[str, Any], list[str]]:
    """检查用例必需阈值是否齐全且为正有限数值。"""
    if config.case not in ACCEPTANCE_REQUIRED_THRESHOLDS:
        return (
            {
                "case": config.case,
                "required": [],
                "missing": [],
                "invalid": [],
            },
            [f"未知验收用例：{config.case}（支持：{', '.join(ACCEPTANCE_REQUIRED_THRESHOLDS)}）"],
        )
    required_names = ACCEPTANCE_REQUIRED_THRESHOLDS[config.case]
    missing: list[str] = []
    invalid: list[str] = []
    reasons: list[str] = []
    for name in required_names:
        value = getattr(config, name)
        if value is None:
            missing.append(name)
            continue
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            invalid.append(name)
            reasons.append(
                f"验收阈值非法：{name}={value!r} 必须为正有限数值"
            )
    if missing:
        reasons.insert(
            0,
            "验收阈值缺失：用例 "
            f"{config.case} 需要 {', '.join(missing)}；"
            "缺失时仅完成数据采集，不构成验收通过",
        )
    return (
        {
            "case": config.case,
            "required": list(required_names),
            "missing": missing,
            "invalid": invalid,
        },
        reasons,
    )


def _acceptance_sdk_check(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> tuple[dict[str, Any], list[str]]:
    """检查 SDK 原始事件证据是否可得、完整，并检查只读不变式。"""
    reasons: list[str] = []
    events = records.sdk_events
    required = _acceptance_motion_required_events(config.case)
    missing_events = [
        {"api": api, "stage": stage}
        for api, stage in required
        if not any(
            row["api"] == api and row["stage"] == stage and row["outcome"] == "ok"
            for row in events
        )
    ]
    unexpected_control = sorted(
        {
            row["api"]
            for row in events
            if config.case == "read_only" and row["api"] in _ACCEPTANCE_CONTROL_APIS
        }
    )
    publish_records = len(records.diagnostic.publishes)
    sdk_publish_events = sum(
        1 for row in events if row["api"] == "publisher_write"
    )
    # GLM-002：SDK 的 Write 返回 False 是原始失败事实。传输层以 outcome="error"
    # 记录该事件并保留 detail["write_result"]=False；判定层必须据此失败，不能
    # 因为“项目侧随后抛出 R1DPublishError”就把它当成成功事件或忽略原始返回。
    # 兼容旧事件（outcome="ok" 但 write_result=False）：两者都算失败事实。
    publish_write_failures = [
        row
        for row in events
        if row["api"] == "publisher_write"
        and (
            row["outcome"] != "ok"
            or (row.get("detail") or {}).get("write_result") is False
        )
    ]
    if not records.sdk_evidence_available:
        reasons.append(
            "SDK 原始事件证据不可用：真实适配边界未安装观察钩子，"
            "无法证明实际 SDK 调用，按不可验证处理"
        )
    elif missing_events:
        reasons.append(
            "SDK 原始事件缺失：未观察到 "
            + "、".join(f"{item['api']}/{item['stage']}" for item in missing_events)
            + " 的成功调用（实际调用证据不足）"
        )
    if publish_write_failures:
        first = publish_write_failures[0]
        reasons.append(
            "SDK 写入失败：publisher_write 原始事件记录 "
            f"{len(publish_write_failures)} 次失败"
            f"（首条 outcome={first.get('outcome')!r}，"
            f"write_result={(first.get('detail') or {}).get('write_result')!r}；"
            "SDK 返回失败保留为原始事实，不因项目侧异常包装或后续重发改写）"
        )
    if records.observer_error_count > 0:
        reasons.append(
            f"SDK 观察钩子自身失败 {records.observer_error_count} 次："
            "事件证据不完整，按失败处理"
        )
    if config.case == "read_only":
        if publish_records > 0 or sdk_publish_events > 0:
            reasons.append(
                "只读用例发生发布："
                f"项目侧发布记录 {publish_records} 条 / "
                f"SDK 发布事件 {sdk_publish_events} 条"
                "（只读用例不得获取控制权或发布命令）"
            )
        if unexpected_control:
            reasons.append(
                "只读用例出现控制权/发布类 SDK 事件："
                + "、".join(unexpected_control)
                + "（只读用例不得 acquire/publish/release）"
            )
    return (
        {
            "sdk_evidence_available": bool(records.sdk_evidence_available),
            "sdk_events_total": len(events),
            "sdk_payloads_total": len(records.sdk_payloads),
            "required_events": [
                {"api": api, "stage": stage} for api, stage in required
            ],
            "missing_events": missing_events,
            "publisher_write_failures": len(publish_write_failures),
            "observer_error_count": int(records.observer_error_count),
            "read_only_publish_free": (
                bool(publish_records == 0 and sdk_publish_events == 0)
                if config.case == "read_only"
                else None
            ),
            "unexpected_control_apis": unexpected_control,
        },
        reasons,
    )


def _acceptance_sample_check(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> tuple[dict[str, Any], list[str]]:
    """检查采样覆盖是否足以支撑判定（数据不足按失败处理）。"""
    reasons: list[str] = []
    valid_rows = _acceptance_valid_sample_rows(records)
    failed_rows = [
        row
        for row in records.diagnostic.samples
        if row.get("error") is not None
    ]
    try:
        expected = config.expected_sample_count()
    except Exception:  # noqa: BLE001 - 视图实现异常时按最小期望处理，仍不得通过
        expected = _ACCEPTANCE_MIN_VALID_SAMPLES
    expected = max(_ACCEPTANCE_MIN_VALID_SAMPLES, expected)
    required = max(
        _ACCEPTANCE_MIN_VALID_SAMPLES,
        math.ceil(expected * _ACCEPTANCE_MIN_SAMPLE_COVERAGE_RATIO),
    )
    if failed_rows:
        reasons.append(
            f"状态采样失败 {len(failed_rows)} 条："
            f"首条原因 {failed_rows[0].get('error')}"
        )
    if len(valid_rows) < required:
        reasons.append(
            f"状态采样不足：有效 {len(valid_rows)} / 期望 {expected}，"
            f"要求至少 {required}"
        )
    return (
        {
            "valid_samples": len(valid_rows),
            "failed_samples": len(failed_rows),
            "expected_samples": expected,
            "required_samples": required,
        },
        reasons,
    )


def _acceptance_tracking_metrics(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> dict[str, Any] | None:
    """计算运动用例的模型序跟踪误差指标（未实施动作用例返回 None）。

    配对口径（m6 说明，行为不变）：发布行按**记录插入序**（``records.publishes``
    的原始顺序）配对，不按 ``published_at`` 重新排序——即要求调用方按采集顺序
    传入记录，本函数不保证“按发布时间排序”的输入会得到同一结果。该口径属于
    旧诊断冻结契约，仅供 ``tracking_metrics`` 参考与回归，不参与 single_joint/
    multi_joint 的通过判定（见 ``_acceptance_tracking_reasons`` 的 gate）。
    """
    if config.motion_mode is None:
        return None
    if config.joint_signs is None or config.joint_offsets_rad is None:
        return {
            "per_joint": [
                {"rms_rad": None, "max_rad": None}
                for _ in range(_R1D_ARM_JOINT_COUNT)
            ],
            "n_matched": 0,
            "unavailable": True,
            "unavailable_reason": (
                "校准未冻结（joint_signs/joint_offsets_rad 缺失），"
                "无法把 SDK 侧目标换算为模型序"
            ),
        }
    signs = np.asarray(config.joint_signs, dtype=np.float64)
    offsets = np.asarray(config.joint_offsets_rad, dtype=np.float64)
    publish_rows: list[tuple[float, np.ndarray | None]] = []
    for row in records.diagnostic.publishes:
        if row.get("q_sdk") is None or row.get("published_at") is None:
            publish_rows.append((float(row.get("published_at") or 0.0), None))
            continue
        target = (
            np.asarray(row["q_sdk"], dtype=np.float64) - offsets
        ) * signs
        publish_rows.append((float(row["published_at"]), target))
    sample_rows: list[tuple[float | None, int | None, np.ndarray | None]] = []
    # 变量名与上段区分：publishes 行是 PublishRecord 类型，samples 行是
    # SampleRecord 类型；复用 `row` 会让 mypy 把第二段误判为类型冲突。
    for sample in records.diagnostic.samples:
        q_feedback = sample.get("q")
        if sample.get("error") is not None or q_feedback is None:
            sample_rows.append(
                (sample.get("received_at"), sample.get("sequence"), None)
            )
            continue
        sample_rows.append(
            (
                sample.get("received_at"),
                sample.get("sequence"),
                np.asarray(q_feedback),
            )
        )
    pairs, no_match = _pair_feedback_frames(publish_rows, sample_rows)
    metrics = compute_tracking_error_metrics(pairs)
    metrics["no_match_publishes"] = int(no_match)
    metrics["alignment_rule"] = _ALIGNMENT_RULE
    return metrics


def _acceptance_stop_metrics(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> dict[str, Any]:
    """提取停止指标并检查停止确认/最终阶段/停止延迟。"""
    stop_info = records.diagnostic.stop_info
    requested = bool(stop_info.get("requested"))
    requested_at = stop_info.get("requested_at_s")
    software_detected_at = stop_info.get("software_detected_at_s")
    feedback_below_at = stop_info.get("feedback_below_threshold_at_s")
    latency_feedback: float | None = None
    if requested_at is not None and feedback_below_at is not None:
        latency_feedback = float(feedback_below_at) - float(requested_at)
    latency_software: float | None = None
    if requested_at is not None and software_detected_at is not None:
        latency_software = float(software_detected_at) - float(requested_at)
    metrics: dict[str, Any] = {
        "requested": requested,
        "requested_at_s": requested_at,
        "software_detected_at_s": software_detected_at,
        "feedback_below_threshold_at_s": feedback_below_at,
        "stop_confirmed": stop_info.get("stop_confirmed"),
        "final_phase": stop_info.get("final_phase"),
        "source": stop_info.get("source"),
        "latency_software_s": latency_software,
        "latency_feedback_s": latency_feedback,
        "threshold_rad_s": config.stop_confirm_dq_rad_s,
        "limit_s": config.stop_latency_limit_s,
    }
    return metrics


def _acceptance_position_check(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> dict[str, Any] | None:
    """检查 hold/point_to_point 用例末帧是否到达目标位姿。"""
    if config.case not in ("hold", "point_to_point"):
        return None
    if config.target_rad is None or config.position_reached_rad is None:
        return {
            "target_available": False,
            "limit_rad": config.position_reached_rad,
            "max_error_rad": None,
            "failed_joints": [],
        }
    valid_rows = _acceptance_valid_sample_rows(records)
    if not valid_rows:
        return {
            "target_available": True,
            "model_feedback_available": False,
            "limit_rad": float(config.position_reached_rad),
            "max_error_rad": None,
            "failed_joints": [],
        }
    final_row = valid_rows[-1]
    if final_row.get("q") is None:
        return {
            "target_available": True,
            "model_feedback_available": False,
            "limit_rad": float(config.position_reached_rad),
            "max_error_rad": None,
            "failed_joints": [],
        }
    target = np.asarray(config.target_rad, dtype=np.float64)
    final_q = np.asarray(final_row["q"], dtype=np.float64)
    errors = np.abs(final_q - target)
    limit = float(config.position_reached_rad)
    failed_joints = [
        {
            "joint": (
                config.joint_names[index]
                if index < len(config.joint_names)
                else _ACCEPTANCE_JOINT_FALLBACK_FORMAT.format(index=index)
            ),
            "error_rad": float(errors[index]),
        }
        for index in range(int(errors.size))
        if float(errors[index]) > limit
    ]
    return {
        "target_available": True,
        "limit_rad": limit,
        "max_error_rad": float(np.max(errors)) if errors.size else None,
        "failed_joints": failed_joints,
    }


def _acceptance_stop_reasons(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> list[str]:
    """按停止指标与阈值给停止相关失败原因（纯函数）。"""
    reasons: list[str] = []
    if config.stop_latency_limit_s is None:
        return reasons
    stop_info = records.diagnostic.stop_info
    if not stop_info.get("requested"):
        reasons.append("缺少停止确认：未记录停止请求（用例要求结束前完成停止）")
        return reasons
    if not stop_info.get("stop_confirmed"):
        reasons.append("缺少停止确认：未取得软件停止确认（stop_confirmed 非 True）")
    if stop_info.get("feedback_below_threshold_at_s") is None:
        reasons.append(
            "缺少停止确认：未取得反馈降速确认"
            "（feedback_below_threshold_at_s 为空）"
        )
    final_phase = stop_info.get("final_phase")
    if final_phase != "READ_ONLY":
        reasons.append(
            f"停止后最终阶段为 {final_phase}，期望 READ_ONLY"
        )
    metrics = _acceptance_stop_metrics(records, config)
    latency = metrics["latency_feedback_s"]
    limit = float(config.stop_latency_limit_s)
    if latency is not None and float(latency) > limit:
        reasons.append(
            f"停止延迟超限：反馈确认延迟 {float(latency):.6f} s > {limit:.6f} s"
        )
    return reasons


def _acceptance_tracking_reasons(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> list[str]:
    """按跟踪指标与阈值给跟踪相关失败原因（纯函数）。"""
    reasons: list[str] = []
    limit = config.tracking_error_limit_rad
    if limit is None:
        return reasons
    metrics = _acceptance_tracking_metrics(records, config)
    if metrics is None:
        reasons.append(
            f"跟踪误差不可得：用例 {config.case} 未冻结 motion_mode，无法判定"
        )
        return reasons
    if metrics.get("unavailable"):
        reasons.append(
            f"跟踪误差不可得：{metrics.get('unavailable_reason')}"
        )
        return reasons
    per_joint = metrics.get("per_joint") or []
    for index, joint_metrics in enumerate(per_joint):
        rms = joint_metrics.get("rms_rad")
        if rms is None:
            continue
        if float(rms) > float(limit):
            joint_name = (
                config.joint_names[index]
                if index < len(config.joint_names)
                else _ACCEPTANCE_JOINT_FALLBACK_FORMAT.format(index=index)
            )
            reasons.append(
                f"跟踪误差超限：{joint_name} RMS {float(rms):.6f} rad "
                f"> 阈值 {float(limit):.6f} rad"
            )
    return reasons


def _acceptance_position_reasons(
    position_check: dict[str, Any] | None, config: AcceptanceConfigView
) -> list[str]:
    """按到位检查结果给失败原因（纯函数）。"""
    if position_check is None:
        return []
    if not position_check.get("target_available"):
        return [
            f"到位检查不可得：用例 {config.case} 未冻结目标位姿 target_rad"
        ]
    reasons: list[str] = []
    if position_check.get("model_feedback_available") is False:
        reasons.append(
            f"到位检查不可得：用例 {config.case} 末帧缺少模型序反馈"
            "（只读原始槽位帧不能用于到位判定）"
        )
    for joint in position_check.get("failed_joints") or []:
        reasons.append(
            f"到位检查失败：{joint['joint']} 末帧误差 "
            f"{float(joint['error_rad']):.6f} rad "
            f"> 阈值 {float(position_check['limit_rad']):.6f} rad"
        )
    return reasons


def evaluate_acceptance(
    records: AcceptanceRecords,
    config: AcceptanceConfigView,
    *,
    joint_tracking: dict[str, Any] | None = None,
) -> AcceptanceEvaluation:
    """对单次验收尝试的证据做纯函数判定（不读写、不访问时钟/驱动/SDK）。

    判定顺序（任一环节产生原因即 fail；``aborted`` 优先级最高）：

    1. 用例已知性与必需阈值完整性/合法性；
    2. SDK 原始事件证据可得性、必需事件完整性、观察钩子自身失败；
    3. 只读不变式（发布记录/发布或控制权 SDK 事件必须为零）；
    4. 采样覆盖（有效样本 ≥ max(2, ceil(0.5×期望))，失败样本单列原因）；
    5. 运动用例的到位、跟踪误差、实际运动响应（仅基础 ``point_to_point`` 且
       冻结增量含非零项时的方向性证据）、停止确认/最终阶段/停止延迟；
    6. 单/多关节用例的 ``joint_tracking`` 证据必须存在且
       ``all_phases_passed is True``（C1-R05：证据缺失/未通过不得靠调用方
       reasons 为空旁路通过）；
    7. ``completed_normally`` 与内部兜底原因。

    Args:
        records: 验收证据快照（由 ``snapshot_acceptance_records`` 生成）。
        config: 验收配置视图（``AcceptanceConfigView``）。
        joint_tracking: 单/多关节用例的逐关节证据（``checks["joint_tracking"]``）；
            默认 None 时不追加该子键，``read_only``/``hold``/``point_to_point``/
            ``stop`` 的 ``checks`` 键集合与 S5 完全一致；单/多关节用例传入
            None 或 ``all_phases_passed`` 非 True 时按失败处理（C1-R05）。

    Returns:
        ``AcceptanceEvaluation``：``verdict`` 为 pass/fail/aborted，
        ``reasons`` 为失败/中止原因（保持顺序），``checks`` 为结构化检查明细。
    """
    threshold_check, threshold_reasons = _acceptance_threshold_check(config)
    # 执行器阶段原因（连接/锚定/激活/发送/停止请求/漂移）必须保留在最终结论里，
    # 不能被后续检查原因覆盖或丢失（S5 交接：原始失败原因保留）。
    reasons: list[str] = list(records.diagnostic.reasons)
    reasons.extend(threshold_reasons)
    # GLM-001/I-3：发布间隔只能统计“成功 active 发布”（与旧诊断层
    # ``evaluate_diagnostic`` 的过滤条件一致；停止帧 kind="stop" 不属运动目标），
    # 并把超期次数接回判定——冻结的 publish_deadline_s 不得只写指标不判。
    publish_metrics = compute_publish_interval_metrics(
        [
            float(row["published_at"])
            for row in records.diagnostic.publishes
            if row.get("published_at") is not None
            and row.get("success")
            and row.get("kind") == "active"
        ],
        config.publish_deadline_s,
    )
    reasons.extend(_publish_interval_reasons(publish_metrics))
    sdk_check, sdk_reasons = _acceptance_sdk_check(records, config)
    sample_check, sample_reasons = _acceptance_sample_check(records, config)
    position_check = _acceptance_position_check(records, config)
    reasons.extend(sdk_reasons)
    reasons.extend(sample_reasons)
    reasons.extend(
        _acceptance_position_reasons(position_check, config)
    )
    # C2-SP01：基础 point_to_point 的“实际运动响应”证据参与判定。只对冻结增量
    # deltas_rad 含非零项的 p2p 启用（其余用例返回 (None, [])，既有判定不变）；
    # 证据只 append-only 写入 tracking_metrics["motion_response"]，不新增 checks
    # 根键，因此旧 p2p/hold/stop/read_only 产物的 checks 键集合保持不变。
    motion_response_evidence, motion_response_reasons = _acceptance_motion_response(
        records, config
    )
    reasons.extend(motion_response_reasons)
    # M1：single_joint/multi_joint 的跟踪判定只由 checks["joint_tracking"]（新
    # 逐关节/逐对口径）决定。旧 `_acceptance_tracking_reasons` 的“发布-采样”
    # 配对口径在发布周期远小于采样周期时结构性放大误差（完美 plant 也会因
    # 旧 RMS 0.041397/0.025720 判 fail，而同 summary 的 all_phases_passed=True，
    # 自相矛盾），因此对这两个新用例不再 gate；其 tracking_metrics 字段保留为
    # 参考/回归值。旧四个用例（read_only/hold/point_to_point/stop）行为逐字不变。
    if config.case not in _ACCEPTANCE_JOINT_TRACKING_CASES:
        reasons.extend(_acceptance_tracking_reasons(records, config))
    # C1-R05：单/多关节用例的逐关节跟踪证据必须**直接参与**纯判定。此前本函数
    # 对这两个用例跳过旧 tracking gate，只把 joint_tracking 放进 checks，导致
    # 证据缺失或证据自身 all_phases_passed=False 时仍可仅凭调用方 reasons 为空
    # 而判 pass。这里把“缺失”与“证据未通过”作为两条互斥原因补上：二者都满足
    # （非 None 且 all_phases_passed is True）才允许继续走 pass 路径；调用方已
    # 记录的失败原因原样保留，不重复堆叠同一原因。
    if config.case in _ACCEPTANCE_JOINT_TRACKING_CASES:
        if joint_tracking is None:
            reasons.append(
                f"缺少关节跟踪证据：{config.case} 需要 checks[\"joint_tracking\"]"
                "（逐关节相位证据）参与判定；缺失时不得判通过"
            )
        elif joint_tracking.get("all_phases_passed") is not True:
            reasons.append(
                f"关节跟踪未通过：{config.case} 的逐关节证据 "
                f"all_phases_passed={joint_tracking.get('all_phases_passed')!r}；"
                "不得仅凭调用方 reasons 旁路通过"
            )
    if config.case != "read_only":
        reasons.extend(_acceptance_stop_reasons(records, config))

    stop_metrics = _acceptance_stop_metrics(records, config)
    tracking_metrics = _acceptance_tracking_metrics(records, config)
    # C2-SP01 证据明细 append-only：不新增/不改 checks 键集合，只在
    # tracking_metrics 下追加 motion_response 子键（启用本检查时才有）。
    if motion_response_evidence is not None:
        if tracking_metrics is None:
            tracking_metrics = {"motion_response": motion_response_evidence}
        else:
            tracking_metrics["motion_response"] = motion_response_evidence
    checks: dict[str, Any] = {
        "case": config.case,
        "side": config.side,
        "thresholds": threshold_check,
        "sdk_evidence": sdk_check,
        "sample_coverage": sample_check,
        "position_reached": position_check,
        "stop_confirmation": (
            None if config.case == "read_only" else stop_metrics
        ),
    }
    # 逐关节跟踪证据（S6 追加，append-only）：仅单/多关节用例出现；
    # 既有四个用例的 checks 键集合与 S5 完全一致，不新增根键。
    if config.case in ("single_joint", "multi_joint") and joint_tracking is not None:
        checks["joint_tracking"] = joint_tracking

    aborted = bool(records.diagnostic.aborted)
    if aborted:
        aborted_reason = records.diagnostic.aborted_reason or "未记录中止原因"
        final_reasons = [f"中止：{aborted_reason}", *reasons]
        return AcceptanceEvaluation(
            verdict="aborted",
            reasons=tuple(final_reasons),
            checks=checks,
            publish_metrics=publish_metrics,
            tracking_metrics=tracking_metrics,
            stop_metrics=stop_metrics,
        )

    if reasons:
        return AcceptanceEvaluation(
            verdict="fail",
            reasons=tuple(reasons),
            checks=checks,
            publish_metrics=publish_metrics,
            tracking_metrics=tracking_metrics,
            stop_metrics=stop_metrics,
        )
    if not records.diagnostic.completed_normally:
        reasons.append(_ACCEPTANCE_INTERNAL_FAILURE_REASON)
        return AcceptanceEvaluation(
            verdict="fail",
            reasons=tuple(reasons),
            checks=checks,
            publish_metrics=publish_metrics,
            tracking_metrics=tracking_metrics,
            stop_metrics=stop_metrics,
        )
    return AcceptanceEvaluation(
        verdict="pass",
        reasons=(),
        checks=checks,
        publish_metrics=publish_metrics,
        tracking_metrics=tracking_metrics,
        stop_metrics=stop_metrics,
    )

# ---------------------------------------------------------------------------
# 关节跟踪相位判定（S6 纯函数；M2/M3/M6 共用单一实现）
# ---------------------------------------------------------------------------
# 为什么放在本模块：在线执行（``acceptance._drive_joint_tracking``）与
# 离线纯证据重评估（``evaluate_acceptance_artifacts``）必须使用同一份
# “相位窗口 → 发布覆盖 / 反馈配对 / 逐关节 RMS”判定，避免两套口径
# 再次漂移（M1 的教训）。本模块仍不做 I/O：只消费记录快照与配置视图。

# 关节跟踪相位判定参数（软件判定参数，不是实机控制参数）。
#
# 该判定放在纯评估层：acceptance.py（在线执行）与
# evaluate_acceptance_artifacts（离线重评估）共用同一份逐相判定逻辑。
# 目标覆盖：相位内实际发送帧数 ≥ 该相位期望帧数 × 0.5，且至少 2 帧。
_JOINT_TRACKING_MIN_SEND_COVERAGE_RATIO = 0.5
# 反馈配对：相位内可用“发布→反馈”配对数 ≥ 期望样本数 × 0.5，且至少 1 对。
_JOINT_TRACKING_MIN_PAIR_COVERAGE_RATIO = 0.5
# 终值覆盖：末帧发布目标对选中关节的增量需达到冻结增量的 90%。
_JOINT_TRACKING_TARGET_REACHED_RATIO = 0.9
# 实际响应比下限（C1-SP01）：这是**验收证据完备性下限**，不是硬件阈值，也不是
# 放松既有判据——它只是补上“命令确实发出、反馈确有帧、RMS 不大”之外缺失的
# 方向性证据。当实际反馈相对命令的投影响应比不足 0.5 时，无法区分“未运动
# （反馈不动）、反向运动、反馈通道失效”这三种情况，因此不得判通过；该门与
# 既有目标覆盖/反馈配对/乱序/RMS 判据**并列**，任一不满足即 fail。
_MOTION_EVIDENCE_MIN_RESPONSE_RATIO = 0.5


class _JointRampPhase(NamedTuple):
    """一个模型关节的升余弦相位窗口（比例归一化到本次运动总时长）。

    用 ``typing.NamedTuple`` 而非 ``dataclasses.dataclass``：本模块的 import
    白名单由 ``tests/test_r1d_diagnostic_evaluation.py`` 用 AST 精确冻结
    （``dataclasses`` 不在白名单内），且该类型只承载 5 个不可变字段。
    """

    joint_name: str
    joint_index: int
    delta_rad: float
    start_ratio: float
    end_ratio: float


def _joint_ramp_phases(
    config: AcceptanceConfigView,
    indices: tuple[int, ...],
    execution_mode: str,
) -> list[_JointRampPhase]:
    """按执行语义生成逐关节相位（sequential 依次占用时窗 / simultaneous 同步）。"""
    deltas = np.asarray(config.deltas_rad, dtype=np.float64)
    joint_count = len(indices)
    phases: list[_JointRampPhase] = []
    for order, index in enumerate(indices):
        if execution_mode == "sequential":
            start_ratio = order / joint_count
            end_ratio = (order + 1) / joint_count
        else:
            start_ratio = 0.0
            end_ratio = 1.0
        joint_name = (
            config.joint_names[index]
            if index < len(config.joint_names)
            else f"joint_{index}"
        )
        phases.append(
            _JointRampPhase(
                joint_name=joint_name,
                joint_index=index,
                delta_rad=float(deltas[index]),
                start_ratio=start_ratio,
                end_ratio=end_ratio,
            )
        )
    return phases


def _joint_tracking_total_duration(
    config: AcceptanceConfigView, phase_count: int, execution_mode: str
) -> float:
    """返回本次关节跟踪运动的总时长（sequential = 逐相关节时长之和）。"""
    duration = float(config.duration_s)
    if execution_mode == "sequential":
        return duration * max(1, phase_count)
    return duration


def _pair_phase_feedback(
    publishes: list[PublishRecord],
    samples: list[SampleRecord],
    *,
    phase_start_s: float,
    phase_end_s: float,
    sample_horizon_s: float,
    signs: np.ndarray,
    offsets: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int, int]:
    """配对一相内“反馈 → 该反馈时刻生效的发布目标”。

    逐关节跟踪误差的定义是“反馈相对当时生效目标的偏差”，因此按反馈时刻
    向前取最近一条成功发布的模型序目标（同一发布可被多条反馈复用）；这与
    “发布-采样”频率比无关，不会因为发布远密于采样而只覆盖相位开头、把相位
    末段的真实误差漏掉。

    归因规则（M3 修正）：真实驱动由单发送线程异步发布，``published_at`` 是
    publish 返回点；因此相位起点附近“早于本相首条发布成功记录”的反馈**无法
    归因**（它可能属于上一条目标，也可能是发布晚于接收的时序错位），只计入
    ``unattributed_count`` 并排除，**不再**判为 stale。``stale_count`` 只统计
    本相发布之后仍然出现的倒序/乱序反馈（正常升序输入下应为 0）。本相位内
    未被任何反馈覆盖的发布计入 ``no_match_count``。

    Args:
        publishes: 本次尝试累计的发布记录（升序）。
        samples: 本次尝试累计的采样记录（升序）。
        phase_start_s: 相位窗口起点（绝对时钟秒）。
        phase_end_s: 相位窗口终点（绝对时钟秒）。
        sample_horizon_s: 相位终点后仍允许用于配对的反馈时长。
        signs: 关节手性（模型序 7 项）。
        offsets: 关节零位偏置（模型序 7 项）。

    Returns:
        ``(pairs, stale_count, no_match_count, unattributed_count)``：pairs 为
        ``(target_model_7, feedback_model_7)``；stale_count 为本相发布之后
        倒序/乱序的反馈数；no_match_count 为窗口内没有被任何反馈覆盖的发布
        数；unattributed_count 为早于本相首条发布、不可归因的反馈数。
    """
    sent: list[tuple[float, np.ndarray]] = []
    for publish_row in publishes:
        if not publish_row.get("success"):
            continue
        published_at = publish_row.get("published_at")
        q_sdk = publish_row.get("q_sdk")
        if published_at is None or q_sdk is None:
            continue
        timestamp = float(np.asarray(published_at, dtype=np.float64))
        if not (phase_start_s <= timestamp < phase_end_s):
            continue
        target_model = (np.asarray(q_sdk, dtype=np.float64) - offsets) * signs
        sent.append((timestamp, target_model))
    sent.sort(key=lambda item: item[0])
    if not sent:
        return [], 0, 0, 0
    pool: list[tuple[float, np.ndarray]] = []
    for sample_row in samples:
        if sample_row.get("error") is not None:
            continue
        received_at = sample_row.get("received_at")
        q_model = sample_row.get("q")
        if received_at is None or q_model is None:
            continue
        timestamp = float(np.asarray(received_at, dtype=np.float64))
        if not (phase_start_s < timestamp <= phase_end_s + sample_horizon_s):
            continue
        pool.append((timestamp, np.asarray(q_model, dtype=np.float64)))
    # stale 口径（M3）：只在**证据记录的插入序**上统计“本相首条发布之后仍倒序
    # 到达”的反馈；配对本身按时间戳排序，避免乱序输入把配对算错。插入序升序
    # 时 stale_count 恒为 0（正常驱动由单发送线程顺序投递）。
    first_publish_at = sent[0][0]
    stale_count = 0
    max_seen = float("-inf")
    for timestamp, _feedback in pool:
        if timestamp >= first_publish_at and timestamp < max_seen:
            stale_count += 1
        max_seen = max(max_seen, timestamp)
    pool.sort(key=lambda item: item[0])
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    covered = [False] * len(sent)
    unattributed_count = 0
    cursor = 0
    for timestamp, feedback in pool:
        while cursor < len(sent) and sent[cursor][0] <= timestamp:
            cursor += 1
        if cursor == 0:
            # 早于本相首条发布记录：不可归因（异步发布时序 / 相位起点前的反馈），
            # 排除而非判 stale——否则真实异步发布下完美跟踪也会被判失败。
            unattributed_count += 1
            continue
        target_model = sent[cursor - 1][1]
        covered[cursor - 1] = True
        pairs.append((target_model, feedback))
    no_match_count = sum(1 for flag in covered if not flag)
    return pairs, stale_count, no_match_count, unattributed_count


def _phase_response_ratio(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    joint_index: int,
    anchor: np.ndarray,
) -> float:
    """计算相位内“实际反馈相对命令”的投影响应比（C1-SP01）。

    只用已配对 ``(target_model, feedback_model)`` 序列（均已在模型序）：
    ``target_signal = target[index] − anchor[index]``、
    ``feedback_signal = feedback[index] − anchor[index]``，返回
    ``Σ(feedback_signal·target_signal) / Σ(target_signal²)``。

    该量对“反馈完全不动（≈0）”“反向跟随（≈−1）”“正常跟随（≈+1）”有
    单调区分度；分母为 0（相位内目标从未离开锚点）时没有可判别的命令方向，
    返回 0.0 按“无响应证据”处理，由调用方判失败。

    Args:
        pairs: 相位内已配对的目标/反馈模型序 7 维数组序列。
        joint_index: 被判定关节的模型序索引。
        anchor: 实测锚点（模型序 7 维）。

    Returns:
        投影响应比（无量纲）；无配对或目标信号恒为 0 时返回 0.0。
    """
    if not pairs:
        return 0.0
    targets = np.asarray(
        [float(target[joint_index]) for target, _feedback in pairs],
        dtype=np.float64,
    )
    feedbacks = np.asarray(
        [float(feedback[joint_index]) for _target, feedback in pairs],
        dtype=np.float64,
    )
    anchor_value = float(anchor[joint_index])
    target_signal = targets - anchor_value
    feedback_signal = feedbacks - anchor_value
    denominator = float(np.dot(target_signal, target_signal))
    if denominator <= 0.0:
        return 0.0
    return float(np.dot(feedback_signal, target_signal) / denominator)


def _motion_response_reason(
    joint_name: str, ratio: float, pair_count: int
) -> str:
    """构造“实际响应不足”失败原因（文案冻结；含关节名/比值/阈值/配对数）。"""
    return (
        f"实际响应不足：{joint_name} 实际反馈相对命令响应比 {ratio:.3f} < "
        f"{_MOTION_EVIDENCE_MIN_RESPONSE_RATIO:.2f}（配对 {pair_count} 对；"
        "静止或反向反馈不得判通过）"
    )


def _acceptance_motion_response(
    records: AcceptanceRecords, config: AcceptanceConfigView
) -> tuple[dict[str, Any] | None, list[str]]:
    """判定基础 ``point_to_point`` 的“实际运动响应”证据（C2-SP01）。

    仅在 ``config.case == "point_to_point"`` 且 ``config.deltas_rad`` 至少有一个
    非零项时启用；其余用例返回 ``(None, [])``，既有判定逐字不变。本门只补
    “命令确有运动、反馈确有同向响应”的方向性证据，不改任何既有阈值语义
    （``position_reached_rad``/``tracking_error_limit_rad`` 等冻结阈值照旧）。

    口径与 ``_acceptance_tracking_metrics`` 相同：publish 行的 ``q_sdk`` 按
    ``q_target=(q_sdk−joint_offsets_rad)·joint_signs`` 换算到模型序，sample 行
    取模型序 ``q``。配对采用 ``_pair_phase_feedback`` 的 M3 归因口径——每条
    反馈归属其时刻之前最近的一条成功发布目标（与 ``single_joint``/``wave``/
    ``sequence`` 的 C1-SP01 响应比证据一致）：真实驱动发布远密于采样，若按
    “发布→其后最早未消费帧”的一对一顺序配对，会把相位开头的极小目标与相位
    末段的大反馈错配，正常跟踪也会被算成反向响应（实测 ratio≈−7.6），故本门
    不采用该配对。首个有效样本（``error is None`` 且含模型序 ``q``）的模型序
    反馈即实测锚点 ``anchor``。对每个 ``|deltas_rad[i]| > 0`` 的模型序关节，
    令 ``target_signal = q_target[i] − anchor[i]``、
    ``feedback_signal = q_feedback[i] − anchor[i]``，计算投影响应比
    ``Σ(feedback_signal·target_signal)/Σ(target_signal²)``（分母 ≤ 0 记 0.0），
    并要求每个选中关节的响应比 ≥ ``_MOTION_EVIDENCE_MIN_RESPONSE_RATIO``。

    为什么需要这一门：基础 p2p 此前只判“末帧到位 + 旧 tracking RMS”，冻结增量
    0.005 rad 既小于到位容差 0.02 rad、也小于旧跟踪阈值 0.05 rad，因此反馈完全
    不动（≈0）或反向运动（≈−1）仍可 pass；本门把这两种情况显式判失败。

    证据写入 ``AcceptanceEvaluation.tracking_metrics["motion_response"]``
    （append-only 子键；不新增/不改 ``checks`` 键集合，避免旧 p2p 产物 checks
    键集合失配），结构为::

        {
            "applicable": True,        # 本次是否启用了本检查
            "per_joint": [             # 仅 deltas_rad 非零的关节（模型序）
                {
                    "joint": 关节名,
                    "delta_rad": 冻结增量（模型序 rad）,
                    "actual_response_ratio": 响应比，不可得时为 None,
                },
                ...
            ],
            "min_response_ratio": 选中关节的最小响应比，不可得时为 None,
            "pair_count": 反馈归因配对数（每条反馈归属其时刻前最近的成功发布）,
            "anchor_model": 实测锚点（模型序 7 维）或 None,
            "response_ok": 所有选中关节是否都达到响应比下限,
            "unavailable": 证据不可得标记,
            "unavailable_reason": 不可得原因（可得时为 None）,
        }

    Args:
        records: 验收证据快照（``AcceptanceRecords``）。
        config: 验收配置视图（``AcceptanceConfigView``）。

    Returns:
        ``(evidence, reasons)``：未启用时为 ``(None, [])``；启用但证据不可得时
        ``response_ok=False`` 且 ``reasons`` 给出“运动响应不可得：…”失败原因
        （不得判通过）；证据可得但有关节响应不足时按关节追加
        ``_motion_response_reason`` 文案（前缀“实际响应不足：…”）。
    """
    if config.case != "point_to_point" or config.deltas_rad is None:
        return None, []
    deltas = np.asarray(config.deltas_rad, dtype=np.float64)
    selected = [
        index for index in range(int(deltas.size)) if float(deltas[index]) != 0.0
    ]
    if not selected:
        return None, []
    per_joint: list[dict[str, Any]] = [
        {
            "joint": (
                config.joint_names[index]
                if index < len(config.joint_names)
                else _ACCEPTANCE_JOINT_FALLBACK_FORMAT.format(index=index)
            ),
            "delta_rad": float(deltas[index]),
            "actual_response_ratio": None,
        }
        for index in selected
    ]
    evidence: dict[str, Any] = {
        "applicable": True,
        "per_joint": per_joint,
        "min_response_ratio": None,
        "pair_count": 0,
        "anchor_model": None,
        "response_ok": False,
        "unavailable": True,
        "unavailable_reason": None,
    }
    # 实测锚点：首个有效样本（error 为 None 且含模型序 q）——与
    # `_acceptance_tracking_metrics` 的样本筛选口径一致（不额外要求 dq）。
    anchor: np.ndarray | None = None
    for sample in records.diagnostic.samples:
        q_feedback = sample.get("q")
        if sample.get("error") is not None or q_feedback is None:
            continue
        anchor = np.asarray(q_feedback, dtype=np.float64)
        break

    unavailable_reason: str | None = None
    if config.joint_signs is None or config.joint_offsets_rad is None:
        unavailable_reason = (
            "校准未冻结（joint_signs/joint_offsets_rad 缺失），"
            "无法把 SDK 侧目标换算为模型序"
        )
    elif anchor is None:
        unavailable_reason = (
            "无有效样本（error 为 None 且含模型序 q），无法确定实测锚点"
        )
    elif int(anchor.size) != _R1D_ARM_JOINT_COUNT:
        unavailable_reason = (
            f"实测锚点维度为 {int(anchor.size)}，"
            f"期望模型序 {_R1D_ARM_JOINT_COUNT} 维 q"
        )
    else:
        signs = np.asarray(config.joint_signs, dtype=np.float64)
        offsets = np.asarray(config.joint_offsets_rad, dtype=np.float64)
        publishes = list(records.diagnostic.publishes)
        samples = list(records.diagnostic.samples)
        # 相位窗口 = [首条成功发布, +inf)：`_pair_phase_feedback` 会把每条反馈
        # 归因到其时刻之前最近的一条成功发布目标；早于首条发布的反馈无法归因，
        # 计入 unattributed 并排除（不得据此判失败）。
        publish_times = [
            float(row["published_at"])
            for row in publishes
            if bool(row.get("success"))
            and row.get("published_at") is not None
            and row.get("q_sdk") is not None
        ]
        phase_start_s = min(publish_times) if publish_times else None
        if phase_start_s is None:
            unavailable_reason = (
                "无成功发布记录（success 为真且含 q_sdk/published_at），"
                "无法归因反馈时刻的目标"
            )
        else:
            pairs, _stale, _no_match, _unattributed = _pair_phase_feedback(
                publishes,
                samples,
                phase_start_s=phase_start_s,
                phase_end_s=float("inf"),
                sample_horizon_s=0.0,
                signs=signs,
                offsets=offsets,
            )
            if not pairs:
                unavailable_reason = (
                    "无发布-反馈配对样本（无成功发布记录或无发布后有效反馈）"
                )
            else:
                ratios: list[float] = []
                reasons: list[str] = []
                for position, index in enumerate(selected):
                    joint_name = str(per_joint[position]["joint"])
                    ratio = _phase_response_ratio(
                        pairs, joint_index=index, anchor=anchor
                    )
                    per_joint[position]["actual_response_ratio"] = ratio
                    ratios.append(ratio)
                    if ratio < _MOTION_EVIDENCE_MIN_RESPONSE_RATIO:
                        reasons.append(
                            _motion_response_reason(joint_name, ratio, len(pairs))
                        )
                evidence.update(
                    {
                        "min_response_ratio": min(ratios),
                        "pair_count": len(pairs),
                        "anchor_model": [float(value) for value in anchor],
                        "response_ok": not reasons,
                        "unavailable": False,
                    }
                )
                return evidence, reasons

    evidence["unavailable_reason"] = unavailable_reason
    return evidence, [f"运动响应不可得：{unavailable_reason}"]


def _evaluate_joint_phase(
    config: AcceptanceConfigView,
    phase: _JointRampPhase,
    *,
    anchor: np.ndarray,
    publishes: list[PublishRecord],
    samples: list[SampleRecord],
    phase_start_s: float,
    phase_end_s: float,
    total_duration_s: float,
    sample_horizon_s: float,
    limit_rad: float,
    evaluated_at_s: float | None = None,
    evidence_publish_rows: int | None = None,
    evidence_sample_rows: int | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """判定单个关节相位（目标覆盖 + 反馈配对 + 实际响应比 + 逐关节 RMS 阈值）。

    Args:
        evidence_publish_rows: 本次判定时已可见的发布证据行数（GLM-003 证据
            边界）；None 表示旧记录没有该元数据。写入结果行供纯证据重评估按
            同一证据集合重建判定，避免“最后 drain 到判定之间”的新增行改变
            重算结果。
        evidence_sample_rows: 同上，采样证据行数。

    Returns:
        ``(result_row, reasons)``：result_row 写入
        ``checks["joint_tracking"]["phases"]``；reasons 为该相位未通过的具体
        原因（含关节名与数值，不取平均掩盖）。
    """
    index = phase.joint_index
    delta = float(phase.delta_rad)
    period = float(config.control_period_s)
    sample_period = float(config.sample_period_s)
    span_ratio = phase.end_ratio - phase.start_ratio
    expected_sends = max(1, round(span_ratio * total_duration_s / period))
    expected_samples = max(1, math.floor(span_ratio * total_duration_s / sample_period))
    signs_raw = config.joint_signs
    offsets_raw = config.joint_offsets_rad
    if signs_raw is None or offsets_raw is None:
        raise RuntimeError("关节跟踪相位判定要求已冻结 joint_signs/joint_offsets_rad")
    signs = np.asarray(signs_raw, dtype=np.float64)
    offsets = np.asarray(offsets_raw, dtype=np.float64)
    pairs, stale_count, no_match_count, unattributed_count = _pair_phase_feedback(
        publishes,
        samples,
        phase_start_s=phase_start_s,
        phase_end_s=phase_end_s,
        sample_horizon_s=sample_horizon_s,
        signs=signs,
        offsets=offsets,
    )

    send_frames = 0
    reached_ratio = 0.0
    for row in publishes:
        if not row.get("success"):
            continue
        published_at = row.get("published_at")
        q_sdk = row.get("q_sdk")
        if published_at is None or q_sdk is None:
            continue
        timestamp = float(published_at)
        if not (phase_start_s <= timestamp < phase_end_s):
            continue
        send_frames += 1
        target_model = (np.asarray(q_sdk, dtype=np.float64) - offsets) * signs
        achieved = abs(float(target_model[index]) - float(anchor[index]))
        if delta != 0.0:
            reached_ratio = max(reached_ratio, achieved / abs(delta))

    required_frames = max(
        2, math.ceil(expected_sends * _JOINT_TRACKING_MIN_SEND_COVERAGE_RATIO)
    )
    coverage_ok = send_frames >= required_frames and (
        reached_ratio >= _JOINT_TRACKING_TARGET_REACHED_RATIO
    )
    required_pairs = max(
        1, math.ceil(expected_samples * _JOINT_TRACKING_MIN_PAIR_COVERAGE_RATIO)
    )
    pairs_ok = len(pairs) >= required_pairs
    # 过时/乱序反馈不可归因到任何生效目标：不能静默丢弃后判通过（A7 红线）。
    stale_ok = stale_count == 0

    # C1-SP01：实际反馈响应证据。目标覆盖/配对/RMS 只证明“命令发出、反馈有帧、
    # 偏差不大”，反馈完全不动或反向时 RMS 仍可能落在阈值内（例如反馈恒为锚点
    # 而目标增量小）；因此要求反馈对命令的投影响应比达到证据完备性下限，作为
    # 与覆盖/配对/乱序/RMS 并列的 pass 必要条件。
    actual_response_ratio = _phase_response_ratio(
        pairs, joint_index=index, anchor=anchor
    )
    response_ok = actual_response_ratio >= _MOTION_EVIDENCE_MIN_RESPONSE_RATIO

    errors = np.asarray(
        [float(feedback[index]) - float(target[index]) for target, feedback in pairs],
        dtype=np.float64,
    )
    rms_rad: float | None = None
    max_rad: float | None = None
    if errors.size:
        rms_rad = float(np.sqrt(np.mean(np.square(errors))))
        max_rad = float(np.max(np.abs(errors)))
    passed = bool(
        coverage_ok
        and pairs_ok
        and stale_ok
        and response_ok
        and rms_rad is not None
        and rms_rad <= float(limit_rad)
    )

    reasons: list[str] = []
    if not coverage_ok:
        reasons.append(
            f"目标覆盖不足：{phase.joint_name} 相位发送 {send_frames} 帧 / "
            f"期望 {expected_sends} 帧（要求 ≥{required_frames} 帧），"
            f"末帧增量 {reached_ratio:.3f}× 冻结增量"
            f"（要求 ≥{_JOINT_TRACKING_TARGET_REACHED_RATIO:.2f}）"
        )
    if not pairs_ok:
        reasons.append(
            f"缺少跟踪配对：{phase.joint_name} 相位可用配对 {len(pairs)} 对 / "
            f"需要 ≥{required_pairs} 对（不可归因反馈 {unattributed_count} 条，"
            f"未被反馈覆盖的发布 {no_match_count} 条）"
        )
    if not stale_ok:
        reasons.append(
            f"反馈乱序：{phase.joint_name} 相位有 {stale_count} 条反馈在本相"
            "发布之后仍倒序到达，无法按真实发布时刻配对（不得忽略后判通过）"
        )
    if rms_rad is not None and rms_rad > float(limit_rad):
        reasons.append(
            f"关节跟踪超限：{phase.joint_name} 相位 RMS {rms_rad:.6f} rad "
            f"> 阈值 {float(limit_rad):.6f} rad（配对 {len(pairs)} 对，"
            f"最大 {float(max_rad or 0.0):.6f} rad）"
        )
    if not response_ok:
        reasons.append(
            _motion_response_reason(
                phase.joint_name, actual_response_ratio, len(pairs)
            )
        )

    result_row: dict[str, Any] = {
        "joint": phase.joint_name,
        "joint_index": int(index),
        "delta_rad": delta,
        "start_ratio": float(phase.start_ratio),
        "end_ratio": float(phase.end_ratio),
        "send_frames": int(send_frames),
        "expected_send_frames": int(expected_sends),
        "paired_samples": len(pairs),
        "expected_paired_samples": int(expected_samples),
        "evaluated_at_s": evaluated_at_s,
        "evidence_publish_rows": evidence_publish_rows,
        "evidence_sample_rows": evidence_sample_rows,
        "stale_feedback": int(stale_count),
        "unattributed_feedback": int(unattributed_count),
        "no_match_publishes": int(no_match_count),
        "target_reached_ratio": float(reached_ratio),
        "rms_rad": rms_rad,
        "max_rad": max_rad,
        "coverage_ok": bool(coverage_ok),
        "pairs_ok": bool(pairs_ok),
        "stale_ok": bool(stale_ok),
        # C1-SP01 追加（append-only）：实际反馈响应证据；旧消费者忽略即可。
        "actual_response_ratio": float(actual_response_ratio),
        "response_ok": bool(response_ok),
        "passed": passed,
    }
    return result_row, reasons


_JOINT_TRACKING_WAVEFORM_RAMP = "raised_cosine"
"""固定参数升余弦轨迹波形（S6 逐关节 ramp；plan A7“无首步目标跳变”）。"""

_JOINT_TRACKING_WAVEFORM_CONTINUOUS = "sine_continuous"
"""单关节连续正弦跟踪波形（GLM-005：plan §1 第 6 条“单关节连续”）。"""

# 连续正弦的最小峰值覆盖：相位窗口内实际发送目标的峰值需达到冻结幅值的 50%，
# 证明本次尝试真的执行了配置的连续运动而不是只发了几帧锚点。
_CONTINUOUS_TARGET_MIN_PEAK_RATIO = 0.5


def _evaluate_continuous_joint_window(
    config: AcceptanceConfigView,
    *,
    joint_name: str,
    joint_index: int,
    anchor: np.ndarray,
    publishes: list[PublishRecord],
    samples: list[SampleRecord],
    phase_start_s: float,
    phase_end_s: float,
    amplitude_rad: float,
    frequency_hz: float,
    sample_horizon_s: float,
    limit_rad: float,
    evaluated_at_s: float | None = None,
    evidence_publish_rows: int | None = None,
    evidence_sample_rows: int | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """判定单关节连续正弦跟踪窗口（GLM-005；纯函数，与离线重评估共用）。

    判定口径：
    1. 目标覆盖：窗口内成功发布帧数 ≥ max(2, ceil(0.5×期望帧数))，且实际
       目标峰值 ≥ 冻结幅值的 50%（证明执行了配置的连续运动）。
    2. 首帧连续性：首个发送目标相对实测锚点的增量不得超过
       ``amplitude×2πf×控制周期``（正弦从锚点连续起振，杜绝首步目标跳变）。
    3. 反馈配对：复用 ``_pair_phase_feedback`` 的真实发布时间配对口径；
       配对数量 ≥ max(1, ceil(0.5×期望样本数))，且无本相发布之后的乱序反馈。
    4. 逐关节误差：选中关节 RMS ≤ 冻结 ``tracking_error_limit_rad``（只看被
       选中的单关节，不把其它未运动关节的偏差算进本例）。
    5. 实际响应：反馈相对命令的投影响应比 ≥
       ``_MOTION_EVIDENCE_MIN_RESPONSE_RATIO``（C1-SP01；反馈静止/反向即使
       目标覆盖与 RMS 都正常也不得判通过）。

    Args:
        config: 验收配置视图（周期/时基来源）。
        joint_name: 被选中的模型关节名（证据字段）。
        joint_index: 被选中的模型序索引。
        anchor: 实测锚点（模型序 7 维）。
        publishes: 本次判定的发布证据行（调用方已按证据边界截断）。
        samples: 本次判定的采样证据行（调用方已按证据边界截断）。
        phase_start_s: 连续窗口起点（绝对时钟秒）。
        phase_end_s: 连续窗口终点（绝对时钟秒）。
        amplitude_rad: 冻结正弦幅值（rad）。
        frequency_hz: 冻结正弦频率（Hz）。
        sample_horizon_s: 窗口终点后仍允许用于配对的反馈时长。
        limit_rad: 冻结跟踪误差上限（rad）。
        evaluated_at_s: 本次判定完成时刻（证据元数据）。
        evidence_publish_rows: 判定时已可见的发布证据行数（GLM-003 边界）。
        evidence_sample_rows: 判定时已可见的采样证据行数（GLM-003 边界）。

    Returns:
        ``(result_row, reasons)``：result_row 写入
        ``checks["joint_tracking"]["phases"]``（waveform=sine_continuous）；
        reasons 为未通过原因（带关节名与数值，不取平均掩盖）。
    """
    period = float(config.control_period_s)
    sample_period = float(config.sample_period_s)
    duration = float(phase_end_s) - float(phase_start_s)
    expected_sends = max(1, round(duration / period))
    expected_samples = max(1, math.floor(duration / sample_period))
    signs_raw = config.joint_signs
    offsets_raw = config.joint_offsets_rad
    if signs_raw is None or offsets_raw is None:
        raise RuntimeError("连续正弦判定要求已冻结 joint_signs/joint_offsets_rad")
    signs = np.asarray(signs_raw, dtype=np.float64)
    offsets = np.asarray(offsets_raw, dtype=np.float64)
    pairs, stale_count, no_match_count, unattributed_count = _pair_phase_feedback(
        publishes,
        samples,
        phase_start_s=phase_start_s,
        phase_end_s=phase_end_s,
        sample_horizon_s=sample_horizon_s,
        signs=signs,
        offsets=offsets,
    )

    send_frames = 0
    target_peak = 0.0
    first_step_delta: float | None = None
    for row in publishes:
        if not row.get("success"):
            continue
        published_at = row.get("published_at")
        q_sdk = row.get("q_sdk")
        if published_at is None or q_sdk is None:
            continue
        timestamp = float(published_at)
        if not (phase_start_s <= timestamp < phase_end_s):
            continue
        send_frames += 1
        target_model = (np.asarray(q_sdk, dtype=np.float64) - offsets) * signs
        requested = abs(float(target_model[joint_index]) - float(anchor[joint_index]))
        target_peak = max(target_peak, requested)
        if first_step_delta is None:
            first_step_delta = requested
    amplitude = float(amplitude_rad)
    target_peak_ratio = 0.0 if amplitude <= 0.0 else target_peak / amplitude
    # 正弦在首帧的解析增量上界 = amplitude×2πf×period（|sin(2πf·Δt)| ≤ 2πf·Δt）；
    # 1e-9 相对容差只吸收浮点尾差，不放宽连续性判据。
    allowed_first_step = amplitude * 2.0 * math.pi * max(0.0, frequency_hz) * period
    first_step_ok = (
        first_step_delta is not None
        and first_step_delta <= allowed_first_step * (1.0 + 1e-9) + 1e-12
    )
    required_frames = max(
        2, math.ceil(expected_sends * _JOINT_TRACKING_MIN_SEND_COVERAGE_RATIO)
    )
    coverage_ok = (
        send_frames >= required_frames
        and target_peak_ratio >= _CONTINUOUS_TARGET_MIN_PEAK_RATIO
        and first_step_ok
    )
    required_pairs = max(
        1, math.ceil(expected_samples * _JOINT_TRACKING_MIN_PAIR_COVERAGE_RATIO)
    )
    pairs_ok = len(pairs) >= required_pairs
    stale_ok = stale_count == 0

    # C1-SP01：与 ramp 路径同一份实际响应证据。连续正弦的目标峰值覆盖只证明
    # “命令确实按正弦发出”，反馈恒为锚点（完全不动）时 RMS 仍可能小于阈值，
    # 必须由投影响应比兜住。
    actual_response_ratio = _phase_response_ratio(
        pairs, joint_index=joint_index, anchor=anchor
    )
    response_ok = actual_response_ratio >= _MOTION_EVIDENCE_MIN_RESPONSE_RATIO

    errors = np.asarray(
        [float(feedback[joint_index]) - float(target[joint_index]) for target, feedback in pairs],
        dtype=np.float64,
    )
    rms_rad: float | None = None
    max_rad: float | None = None
    if errors.size:
        rms_rad = float(np.sqrt(np.mean(np.square(errors))))
        max_rad = float(np.max(np.abs(errors)))
    passed = bool(
        coverage_ok
        and pairs_ok
        and stale_ok
        and response_ok
        and rms_rad is not None
        and rms_rad <= float(limit_rad)
    )

    reasons: list[str] = []
    if not coverage_ok:
        reasons.append(
            f"目标覆盖不足：{joint_name} 连续窗口发送 {send_frames} 帧 / "
            f"期望 {expected_sends} 帧（要求 ≥{required_frames} 帧），"
            f"目标峰值 {target_peak:.6f} rad = {target_peak_ratio:.3f}× 冻结幅值 "
            f"{amplitude:.6f} rad（要求 ≥{_CONTINUOUS_TARGET_MIN_PEAK_RATIO:.2f}），"
            f"首帧增量 {first_step_delta if first_step_delta is not None else 'None'} rad "
            f"（上界 {allowed_first_step:.9f} rad）"
        )
    if not pairs_ok:
        reasons.append(
            f"缺少跟踪配对：{joint_name} 连续窗口可用配对 {len(pairs)} 对 / "
            f"需要 ≥{required_pairs} 对（不可归因反馈 {unattributed_count} 条，"
            f"未被反馈覆盖的发布 {no_match_count} 条）"
        )
    if not stale_ok:
        reasons.append(
            f"反馈乱序：{joint_name} 连续窗口有 {stale_count} 条反馈在本窗口"
            "发布之后仍倒序到达，无法按真实发布时刻配对（不得忽略后判通过）"
        )
    if rms_rad is not None and rms_rad > float(limit_rad):
        reasons.append(
            f"关节跟踪超限：{joint_name} 连续窗口 RMS {rms_rad:.6f} rad "
            f"> 阈值 {float(limit_rad):.6f} rad（配对 {len(pairs)} 对，"
            f"最大 {float(max_rad or 0.0):.6f} rad）"
        )
    if not response_ok:
        reasons.append(
            _motion_response_reason(joint_name, actual_response_ratio, len(pairs))
        )

    result_row: dict[str, Any] = {
        "joint": joint_name,
        "joint_index": int(joint_index),
        "waveform": _JOINT_TRACKING_WAVEFORM_CONTINUOUS,
        "amplitude_rad": amplitude,
        "frequency_hz": float(frequency_hz),
        "start_ratio": 0.0,
        "end_ratio": 1.0,
        "send_frames": int(send_frames),
        "expected_send_frames": int(expected_sends),
        "paired_samples": len(pairs),
        "expected_paired_samples": int(expected_samples),
        "evaluated_at_s": evaluated_at_s,
        "evidence_publish_rows": evidence_publish_rows,
        "evidence_sample_rows": evidence_sample_rows,
        "stale_feedback": int(stale_count),
        "unattributed_feedback": int(unattributed_count),
        "no_match_publishes": int(no_match_count),
        "target_peak_rad": float(target_peak),
        "target_peak_ratio": float(target_peak_ratio),
        "first_step_delta_rad": first_step_delta,
        "first_step_ok": bool(first_step_ok),
        "rms_rad": rms_rad,
        "max_rad": max_rad,
        "coverage_ok": bool(coverage_ok),
        "pairs_ok": bool(pairs_ok),
        "stale_ok": bool(stale_ok),
        # C1-SP01 追加（append-only）：实际反馈响应证据。
        "actual_response_ratio": float(actual_response_ratio),
        "response_ok": bool(response_ok),
        "passed": passed,
    }
    return result_row, reasons


def _build_joint_tracking_evidence(
    config: AcceptanceConfigView,
    phases: list[_JointRampPhase],
    execution_mode: str,
    phase_results: list[dict[str, Any]],
    *,
    anchor: np.ndarray | None = None,
    started_at_s: float | None = None,
    evaluated_at_s: float | None = None,
    waveform: str = _JOINT_TRACKING_WAVEFORM_RAMP,
) -> dict[str, Any]:
    """组装 ``checks["joint_tracking"]`` 的用例级证据（选中集/时基/逐相结果）。

    参数 ``anchor``/``started_at_s`` 为**相位对齐元数据**（实测锚点与运动起点）：
    在线执行时记录，离线纯证据重评估时用于复算相位窗口与目标覆盖口径；它们
    不参与 verdict 判定本身。

    Args:
        config: 验收配置视图（时长/周期/阈值来源）。
        phases: 本次执行的逐关节相位。
        execution_mode: 执行语义（single/sequential/simultaneous）。
        phase_results: 已判定的逐相结果行（顺序与 ``phases`` 一致）。
        anchor: 实测锚点（模型序 7 维）；未知为 None。
        started_at_s: 运动起点绝对时钟秒；未知为 None。
        evaluated_at_s: 本次逐相判定的完成时刻；未知为 None。
        waveform: 本次执行波形（ramp 固定参数升余弦 / 单关节连续正弦）；
            仅作证据标记，判定参数由逐相结果行携带。

    Returns:
        ``checks["joint_tracking"]`` 子字典（键为 append-only 契约）。
    """
    executed = {str(result.get("joint")) for result in phase_results}
    return {
        "execution_mode": execution_mode,
        "started_at_s": started_at_s,
        "evaluated_at_s": evaluated_at_s,
        "anchor_model": (
            None if anchor is None else [float(value) for value in anchor]
        ),
        "selected_joints": [phase.joint_name for phase in phases],
        "selected_indices": [int(phase.joint_index) for phase in phases],
        "not_executed_joints": [
            phase.joint_name for phase in phases if phase.joint_name not in executed
        ],
        "waveform": waveform,
        "control_period_s": float(config.control_period_s),
        "sample_period_s": float(config.sample_period_s),
        "phase_duration_s": float(config.duration_s),
        "total_duration_s": _joint_tracking_total_duration(
            config, len(phases), execution_mode
        ),
        "tracking_error_limit_rad": config.tracking_error_limit_rad,
        "phases": list(phase_results),
        "stale_feedback": sum(
            int(result.get("stale_feedback") or 0) for result in phase_results
        ),
        "no_match_publishes": sum(
            int(result.get("no_match_publishes") or 0) for result in phase_results
        ),
        "target_coverage_ok": bool(
            phase_results and all(bool(r.get("coverage_ok")) for r in phase_results)
        ),
        "all_phases_passed": bool(
            phase_results and all(bool(r.get("passed")) for r in phase_results)
        ),
    }
