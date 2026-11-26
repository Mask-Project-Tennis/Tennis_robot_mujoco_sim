"""R1D 诊断纯评估模块测试（S1 切片）。

覆盖范围：

- 三个迁移纯函数（发布间隔、跟踪误差、反馈配对）的边界，以及旧路径兼容
  导出指向新评估模块同一对象的一致性（**不是**历史实现差分）；
- ``evaluate_diagnostic`` 的判定文案、原因顺序、重复项、aborted 优先级与
  兜底；幂等且不修改输入记录；
- 实际发布目标跨度对选中关节/换算参数的语义；
- 停止延迟双口径、缺阈值、无配对样本等证据不足场景；
- 关节跟踪相位的实际反馈响应比门（C1-SP01）：完美跟踪通过、静止/反向反馈
  即使目标覆盖与 RMS 正常也不得通过；
- 单/多关节验收判定必须由 ``checks["joint_tracking"]`` 参与（C1-R05）：证据
  缺失或 ``all_phases_passed`` 非 True 时不得仅凭调用方 reasons 旁路通过。

全部用例只构造 ``DiagnosticRecords`` 快照与轻量配置，不实例化驱动、
不 sleep、不写文件；对旧模块的 import 仅用于覆盖兼容导出的转发路径（旧模块
函数即新模块同一对象，非历史差分）。真实历史差分证据为 S0 固定基点 4 场景字节级对照：见
``tests/test_r1d_diagnostics.py`` 的 ``test_baseline_read_only_pass_artifacts`` /
``test_baseline_tracking_fail_artifacts`` / ``test_baseline_aborted_artifacts`` /
``test_baseline_no_records_artifacts``，以及 Codex 独立复现产物
``.workflow/r1d-diagnostics-separation/codex-review1-baseline/``。
"""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_origin, get_type_hints

import numpy as np
import pytest

from src.real.r1d.diagnostics import (
    AcceptanceAttemptIdentity,
    AcceptanceRecords,
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticRecords,
    snapshot_acceptance_records,
    snapshot_records,
)
from src.real.r1d.diagnostics.evaluation import (
    _MOTION_EVIDENCE_MIN_RESPONSE_RATIO,
    _evaluate_continuous_joint_window,
    _evaluate_joint_phase,
    _JointRampPhase,
    _pair_feedback_frames,
    compute_publish_interval_metrics,
    compute_tracking_error_metrics,
    evaluate_acceptance,
    evaluate_diagnostic,
)
from src.real.r1d.r1d_diagnostics import R1DDiagnosticConfig

# 模型序 7 关节（SDK→模型换算参数取自现场校准节；测试固定值）
_SIGNS = (1, -1, 1, -1, 1, -1, 1)
_OFFSETS = (0.0, 0.05, -0.1, 0.2, -0.3, 0.4, 0.0)
_JOINT_COUNT = 7

_EVALUATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "real"
    / "r1d"
    / "diagnostics"
    / "evaluation.py"
)


# ---------------------------------------------------------------------------
# 辅助构造（轻量配置 + 记录快照，不触发任何 I/O）
# ---------------------------------------------------------------------------


def _read_only_config(**overrides: Any) -> R1DDiagnosticConfig:
    """构造 read_only 诊断配置（数值同 S0 记录测试的固定来源）。"""
    values: dict[str, Any] = {
        "mode": "read_only",
        "duration_s": 0.1,
        "sample_period_s": 0.02,
        "publish_deadline_s": 0.002,
        "hardware_config_path": "tests://hw_left.yaml",
        "hardware_config_sha256": "0" * 64,
        "side": "left",
    }
    values.update(overrides)
    return R1DDiagnosticConfig(**values)


def _tracking_config(**overrides: Any) -> R1DDiagnosticConfig:
    """构造 tracking 诊断配置（阈值完整；overrides 可置 None 模拟未冻结）。"""
    values: dict[str, Any] = {
        "mode": "tracking",
        "duration_s": 0.12,
        "send_period_s": 0.002,
        "selected_joint": 0,
        "amplitude_rad": 0.05,
        "frequency_hz": 1.0,
        "stop_confirm_dq_threshold": 0.05,
        "publish_deadline_s": 0.002,
        "tracking_error_limit_rad": 1.0,
        "stop_latency_limit_s": 10.0,
        "joint_signs": _SIGNS,
        "joint_offsets_rad": _OFFSETS,
        "hardware_config_path": "tests://hw_left.yaml",
        "hardware_config_sha256": "0" * 64,
        "side": "left",
    }
    values.update(overrides)
    return R1DDiagnosticConfig(**values)


@dataclass(frozen=True)
class _MinimalConfigView:
    """最小配置视图：证明纯评估只依赖 Protocol，不依赖旧配置类。"""

    mode: str = "read_only"
    duration_s: float = 0.1
    sample_period_s: float | None = 0.02
    send_period_s: float | None = None
    selected_joint: int | None = None
    amplitude_rad: float | None = None
    frequency_hz: float | None = None
    stop_confirm_dq_threshold: float | None = None
    publish_deadline_s: float | None = None
    tracking_error_limit_rad: float | None = None
    stop_latency_limit_s: float | None = None
    joint_signs: tuple[int, ...] | None = None
    joint_offsets_rad: tuple[float, ...] | None = None
    hardware_config_path: str | None = None
    hardware_config_sha256: str | None = None
    side: str | None = None

    def expected_target_span_rad(self) -> float:
        """read_only 模式无波形（与旧配置一致的错误语义）。"""
        raise ValueError("read_only 模式无波形")


def _expected_span(
    duration_s: float = 0.12,
    send_period_s: float = 0.002,
    amplitude_rad: float = 0.05,
    frequency_hz: float = 1.0,
) -> float:
    """独立实现离散升余弦波形的预期目标跨度（不调用被测配置方法）。"""
    steps = max(1, round(duration_s / send_period_s))
    values = [
        0.5
        * amplitude_rad
        * (1.0 - math.cos(2.0 * math.pi * frequency_hz * k * send_period_s))
        for k in range(steps)
    ]
    return max(values) - min(values)


def _vector(joint: int, value: float) -> np.ndarray:
    """构造 7 维模型序向量（仅指定关节非零）。"""
    array = np.zeros(_JOINT_COUNT, dtype=np.float64)
    array[joint] = value
    return array


def _sdk_to_model(q_sdk: np.ndarray) -> np.ndarray:
    """独立实现 SDK 数值→模型序目标换算：q_model=(q_sdk−offset)·sign。"""
    return (np.asarray(q_sdk, dtype=np.float64) - np.asarray(_OFFSETS)) * np.asarray(
        _SIGNS, dtype=np.float64
    )


def _publish_row(
    *,
    published_at: float,
    q_sdk: np.ndarray | None = None,
    kind: str = "active",
    success: bool = True,
    seq: int = 0,
) -> dict[str, Any]:
    """构造一条发布记录行（键与旧采集器 _publishes 行同构）。"""
    return {
        "seq": seq,
        "session_id": 1,
        "kind": kind,
        "published_at": published_at,
        "q_sdk": q_sdk,
        "mode_machine": 1,
        "success": success,
        "error": None if success else "fake publish failure",
    }


def _sample_row(
    *,
    received_at: float | None,
    sequence: int | None,
    q: np.ndarray | None,
    error: str | None = None,
) -> dict[str, Any]:
    """构造一条状态采样行（键与旧采集器 _samples 行同构）。"""
    return {
        "t": 0.0 if received_at is None else received_at,
        "q": q,
        "dq": None if q is None else np.zeros(_JOINT_COUNT, dtype=np.float64),
        "full_q": None,
        "full_dq": None,
        "received_at": received_at,
        "source_time": None,
        "sequence": sequence,
        "mode_machine": 1,
        "error": error,
        "model_error": None,
        "full_error": None,
    }


def _stop_info(
    *,
    requested: bool = True,
    requested_at_s: float | None = None,
    software_detected_at_s: float | None = None,
    feedback_below_threshold_at_s: float | None = None,
    stop_confirmed: bool | None = True,
    final_phase: str | None = "READ_ONLY",
    source: str | None = "diagnostic",
) -> dict[str, Any]:
    """构造停止信息字典（七键，与 StopInfo 契约同构）。"""
    return {
        "requested": requested,
        "requested_at_s": requested_at_s,
        "software_detected_at_s": software_detected_at_s,
        "feedback_below_threshold_at_s": feedback_below_threshold_at_s,
        "stop_confirmed": stop_confirmed,
        "final_phase": final_phase,
        "source": source,
    }


def _records(
    *,
    publishes: tuple[dict[str, Any], ...] = (),
    samples: tuple[dict[str, Any], ...] = (),
    stop_info: dict[str, Any] | None = None,
    reasons: tuple[str, ...] = (),
    notes: tuple[str, ...] = (),
    aborted: bool = False,
    aborted_reason: str | None = None,
    completed_normally: bool = True,
) -> DiagnosticRecords:
    """构造不可变证据快照（唯一证据来源，评估层不得写回）。"""
    return snapshot_records(
        samples=samples,
        sends=(),
        publishes=publishes,
        status_events=(),
        stop_info=_stop_info() if stop_info is None else stop_info,
        reasons=reasons,
        notes=notes,
        aborted=aborted,
        aborted_reason=aborted_reason,
        completed_normally=completed_normally,
        shared_clock=True,
        full_state_available=True,
        frame_aligned=True,
    )


def _motion_evidence_records(
    *,
    stop_info: dict[str, Any] | None = None,
    notes: tuple[str, ...] = (),
    reasons: tuple[str, ...] = (),
) -> DiagnosticRecords:
    """构造"目标覆盖半波形且误差为零"的通过证据（selected_joint=0）。"""
    half = 0.5 * _expected_span()
    publishes = (
        _publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), seq=1),
        _publish_row(published_at=0.002, q_sdk=_vector(0, half), seq=2),
    )
    samples = (
        _sample_row(received_at=0.001, sequence=1, q=_vector(0, 0.0)),
        _sample_row(received_at=0.003, sequence=2, q=_vector(0, half)),
    )
    return _records(
        publishes=publishes,
        samples=samples,
        stop_info=stop_info,
        notes=notes,
        reasons=reasons,
    )


# ---------------------------------------------------------------------------
# 指标纯函数：发布间隔
# ---------------------------------------------------------------------------


def test_publish_interval_metrics_basic_and_deadline_none() -> None:
    """发布间隔指标：四分位/最大间隔数值正确，期限为 None 时不给超期计数。

    断言 n_intervals、p50/p95/p99/max 的插值口径、deadline_s 回显与无超期，
    以及 deadline_s=None 时 deadline_overruns 为 None 但指标仍可用。
    """
    metrics = compute_publish_interval_metrics([0.0, 0.1, 0.25, 0.3], 0.12)
    assert metrics["n_intervals"] == 3
    assert metrics["p50_s"] == pytest.approx(0.1)
    assert metrics["p95_s"] == pytest.approx(0.145)
    assert metrics["p99_s"] == pytest.approx(0.149)
    assert metrics["max_s"] == pytest.approx(0.15)
    assert metrics["deadline_s"] == 0.12
    assert metrics["deadline_overruns"] == 0
    assert metrics["unavailable"] is False
    assert metrics["unavailable_reason"] is None

    no_deadline = compute_publish_interval_metrics([0.0, 0.1], None)
    assert no_deadline["deadline_overruns"] is None
    assert no_deadline["unavailable"] is False


@pytest.mark.parametrize("published_ats", [(), (1.0,)])
def test_publish_interval_metrics_unavailable_below_two_records(
    published_ats: tuple[float, ...],
) -> None:
    """发布间隔指标：成功记录不足 2 条时整块不可得，各统计量为 None。

    参数化覆盖 0 条与 1 条两种边界，断言 unavailable 标记与不可得原因文案。
    """
    metrics = compute_publish_interval_metrics(list(published_ats), 0.002)
    assert metrics["unavailable"] is True
    assert metrics["n_intervals"] == max(0, len(published_ats) - 1)
    for key in ("p50_s", "p95_s", "p99_s", "max_s", "deadline_overruns"):
        assert metrics[key] is None
    assert metrics["unavailable_reason"] == (
        "成功 active 发布记录不足 2 条，无法计算间隔指标"
    )


def test_publish_interval_overrun_boundary_is_strict_greater_than_1_5x_plus_1e9() -> None:
    """发布间隔超期判据为严格大于 1.5×期限 + 1e-9（容差只吸收浮点尾差）。

    断言恰好落在判据边界不超期、再加 1e-9 才超期，且 ≤1.5×期限的半拍容差
    不计超期。
    """
    deadline = 0.002
    # 判据：间隔严格大于 1.5×期限 + 1e-9（仅吸收浮点尾差，不放宽判据）
    boundary = deadline * 1.5 + 1e-9
    assert compute_publish_interval_metrics([0.0, boundary], deadline)[
        "deadline_overruns"
    ] == 0
    above = deadline * 1.5 + 2e-9
    assert compute_publish_interval_metrics([0.0, above], deadline)[
        "deadline_overruns"
    ] == 1
    # 半拍容差内（≤1.5×期限）不计超期
    assert compute_publish_interval_metrics([0.0, 0.003], deadline)[
        "deadline_overruns"
    ] == 0
    assert compute_publish_interval_metrics([0.0, 0.0031], deadline)[
        "deadline_overruns"
    ] == 1


# ---------------------------------------------------------------------------
# 指标纯函数：跟踪误差
# ---------------------------------------------------------------------------


def test_tracking_error_metrics_values_and_unavailable() -> None:
    """跟踪误差指标：逐关节 RMS/max 计算正确，空配对时整块不可得。

    断言两组配对的 RMS/max 数值、未选中关节为零误差，以及无配对样本时
    per_joint 全为 None 且带不可得原因。
    """
    pairs = [
        (_vector(0, 0.0), _vector(0, 0.01)),
        (_vector(0, 0.1), _vector(0, 0.12)),
    ]
    metrics = compute_tracking_error_metrics(pairs)
    assert metrics["n_matched"] == 2
    assert metrics["unavailable"] is False
    assert metrics["unavailable_reason"] is None
    assert metrics["per_joint"][0]["rms_rad"] == pytest.approx(
        math.sqrt((0.01**2 + 0.02**2) / 2.0)
    )
    assert metrics["per_joint"][0]["max_rad"] == pytest.approx(0.02)
    for item in metrics["per_joint"][1:]:
        assert item == {"rms_rad": 0.0, "max_rad": 0.0}

    empty = compute_tracking_error_metrics([])
    assert empty["unavailable"] is True
    assert empty["n_matched"] == 0
    assert len(empty["per_joint"]) == _JOINT_COUNT
    assert all(
        item == {"rms_rad": None, "max_rad": None} for item in empty["per_joint"]
    )
    assert empty["unavailable_reason"] == (
        "无配对样本（无成功发布记录或无发布后有效反馈）"
    )


# ---------------------------------------------------------------------------
# 反馈配对规则（帧身份 = received_at + sequence，严格晚于发布时刻）
# ---------------------------------------------------------------------------


def test_pair_frames_requires_received_at_strictly_after_publish() -> None:
    """反馈配对：只有 received_at 严格晚于发布时刻的帧才能作为反馈。

    断言与发布同刻的帧不配对（视为发布前缓存），晚于发布的首个帧配成一对。
    """
    target = _vector(0, 0.0)
    pairs, no_match = _pair_feedback_frames(
        [(10.0, target)],
        [
            (10.0, 1, _vector(0, 0.5)),  # 相等发布时间：发布前缓存，不配对
            (10.01, 2, _vector(0, 0.6)),
        ],
    )
    assert no_match == 0
    assert len(pairs) == 1
    assert pairs[0][0] is target
    np.testing.assert_array_equal(pairs[0][1], _vector(0, 0.6))


def test_pair_frames_matches_earliest_unconsumed_frame_only() -> None:
    """反馈配对：每条发布命令只匹配最早的未消费反馈帧。

    断言存在两条候选帧时只消费最早的 10.01 帧，较晚帧不参与本条配对。
    """
    target = _vector(0, 0.0)
    pairs, no_match = _pair_feedback_frames(
        [(10.0, target)],
        [
            (10.01, 1, _vector(0, 0.1)),
            (10.02, 2, _vector(0, 0.2)),
        ],
    )
    assert no_match == 0
    assert len(pairs) == 1
    np.testing.assert_array_equal(pairs[0][1], _vector(0, 0.1))


def test_pair_frames_duplicate_physical_frame_used_once() -> None:
    """反馈配对：同一物理帧（received_at 与 sequence 均相同）只作证一次。

    断言重复采样不会为第二条发布命令重复配对，no_match 计数为 1。
    """
    target = _vector(0, 0.0)
    frame = _vector(0, 0.3)
    pairs, no_match = _pair_feedback_frames(
        [(10.0, target), (10.002, target)],
        [
            (10.004, 7, frame),
            (10.004, 7, frame),  # 同一物理帧的重复采样：不为后续命令重复作证
        ],
    )
    assert len(pairs) == 1
    assert no_match == 1
    np.testing.assert_array_equal(pairs[0][1], frame)


def test_pair_frames_same_received_at_different_sequence_each_testifies() -> None:
    """反馈配对：同一 received_at 但 sequence 不同的帧视为不同物理帧。

    断言两条发布命令分别配对 (10.004,1) 与 (10.004,2)，且均无未匹配。
    """
    target = _vector(0, 0.0)
    first = _vector(0, 0.1)
    second = _vector(0, 0.2)
    pairs, no_match = _pair_feedback_frames(
        [(10.0, target), (10.0, target)],
        [(10.004, 1, first), (10.004, 2, second)],
    )
    assert no_match == 0
    assert len(pairs) == 2
    np.testing.assert_array_equal(pairs[0][1], first)
    np.testing.assert_array_equal(pairs[1][1], second)


def test_pair_frames_missing_target_or_received_at_never_pairs() -> None:
    """反馈配对：目标缺失、received_at 缺失或早于发布时刻的帧一律不配对。

    三种情形分别断言 pairs 为空、no_match 计数为 1。
    """
    pairs, no_match = _pair_feedback_frames(
        [(10.0, None)], [(10.01, 1, _vector(0, 0.1))]
    )
    assert pairs == []
    assert no_match == 1

    pairs, no_match = _pair_feedback_frames(
        [(10.0, _vector(0, 0.0))], [(None, 1, _vector(0, 0.1))]
    )
    assert pairs == []
    assert no_match == 1

    pairs, no_match = _pair_feedback_frames(
        [(10.0, _vector(0, 0.0))], [(9.999, 1, _vector(0, 0.1))]
    )
    assert pairs == []
    assert no_match == 1


# ---------------------------------------------------------------------------
# 旧路径兼容导出：与新评估模块是同一对象（非历史差分）
# ---------------------------------------------------------------------------


def test_legacy_metric_exports_are_same_objects_as_evaluation_module() -> None:
    """兼容导出一致性：旧模块指标入口必须是新评估模块的同一对象转发。

    集成后 ``src.real.r1d_diagnostics`` 的指标函数由新评估模块同对象重导出，
    旧路径与新路径必然指向同一实现；本测试保留原有逐用例等值对照，作为
    兼容导出转发后的行为回归。它**不是**历史实现差分，真实历史
    差分证据为 S0 固定基点 4 场景字节级对照，见
    ``tests/test_r1d_diagnostics.py`` 的
    ``test_baseline_read_only_pass_artifacts`` /
    ``test_baseline_tracking_fail_artifacts`` /
    ``test_baseline_aborted_artifacts`` /
    ``test_baseline_no_records_artifacts``，以及 Codex 独立复现产物
    ``.workflow/r1d-diagnostics-separation/codex-review1-baseline/``。
    """
    from src.real import r1d_diagnostics as legacy

    interval_cases: list[tuple[list[float], float | None]] = [
        ([], 0.002),
        ([1.0], 0.002),
        ([0.0, 0.1, 0.25, 0.3], 0.12),
        ([0.0, 0.0031], None),
        ([0.0, 0.002, 0.0040000011], 0.002),
    ]
    for published_ats, deadline_s in interval_cases:
        assert compute_publish_interval_metrics(
            published_ats, deadline_s
        ) == legacy.compute_publish_interval_metrics(published_ats, deadline_s)

    assert compute_tracking_error_metrics([]) == legacy.compute_tracking_error_metrics(
        []
    )
    pairs = [(_vector(0, 0.0), _vector(0, 0.01)), (_vector(1, 0.2), _vector(1, 0.15))]
    assert compute_tracking_error_metrics(
        pairs
    ) == legacy.compute_tracking_error_metrics(pairs)

    target = _vector(0, 0.0)
    pairing_cases = [
        (
            [(10.0, target)],
            [(10.0, 1, _vector(0, 0.5)), (10.01, 2, _vector(0, 0.6))],
        ),
        (
            [(10.0, target), (10.002, target)],
            [(10.004, 7, _vector(0, 0.3)), (10.004, 7, _vector(0, 0.3))],
        ),
        (
            [(10.0, target), (10.0, target)],
            [(10.004, 1, _vector(0, 0.1)), (10.004, 2, _vector(0, 0.2))],
        ),
        ([(10.0, None), (10.002, target)], [(10.01, 1, _vector(0, 0.1))]),
        ([(10.0, target)], [(None, 1, _vector(0, 0.1))]),
    ]
    for publish_rows, sample_rows in pairing_cases:
        new_pairs, new_no_match = _pair_feedback_frames(publish_rows, sample_rows)
        old_pairs, old_no_match = legacy._pair_feedback_frames(
            publish_rows, sample_rows
        )
        assert new_no_match == old_no_match
        assert len(new_pairs) == len(old_pairs)
        for (new_target, new_feedback), (old_target, old_feedback) in zip(
            new_pairs, old_pairs
        ):
            np.testing.assert_array_equal(new_target, old_target)
            np.testing.assert_array_equal(new_feedback, old_feedback)


# ---------------------------------------------------------------------------
# evaluate_diagnostic：基础行为与配置 Protocol
# ---------------------------------------------------------------------------


def test_read_only_completed_run_passes_with_minimal_protocol_view() -> None:
    """read_only 正常完成且无任何证据时，仅凭最小 Protocol 视图即判 pass。

    断言最小配置视图满足 ``DiagnosticConfigView``、结果类型正确、无失败原因；
    发布指标不可得不影响 pass。
    """
    view = _MinimalConfigView()
    assert isinstance(view, DiagnosticConfigView)
    records = _records(notes=("说明：无完整帧",))
    result = evaluate_diagnostic(records, view)
    assert isinstance(result, DiagnosticEvaluation)
    assert result.verdict == "pass"
    assert result.reasons == ()
    assert result.tracking_metrics is None
    assert result.publish_metrics["unavailable"] is True
    assert result.stop_metrics["requested"] is True


def test_evaluation_embeds_pure_metrics_and_stop_dual_latency() -> None:
    """评估结果内嵌纯指标对象，并同时保留停止延迟双口径。

    断言 publish_metrics 等于直接调用纯函数的结果、跟踪对齐规则文案、软件侧
    与反馈侧延迟数值和口径说明，以及完整阈值下判 pass。
    """
    config = _tracking_config()
    stop_info = _stop_info(
        requested_at_s=10.0,
        software_detected_at_s=10.05,
        feedback_below_threshold_at_s=10.2,
    )
    records = _motion_evidence_records(stop_info=stop_info)
    result = evaluate_diagnostic(records, config)
    assert result.publish_metrics == compute_publish_interval_metrics(
        [0.0, 0.002], 0.002
    )
    assert result.tracking_metrics is not None
    assert result.tracking_metrics["n_matched"] == 2
    assert result.tracking_metrics["no_match_samples"] == 0
    assert result.tracking_metrics["alignment_rule"].startswith(
        "每条成功发布的 active 记录"
    )
    assert result.stop_metrics["latency_software_s"] == pytest.approx(0.05)
    assert result.stop_metrics["latency_feedback_s"] == pytest.approx(0.2)
    assert result.stop_metrics["threshold_rad_s"] == 0.05
    assert result.stop_metrics["latency_software_scope"] == (
        "软件侧/观察上界口径：停止请求→slow_stop 返回"
        "（含有限停止序列发布、发布后低速反馈确认等待与退权/调用"
        "开销；是软件观察上界，不是纯计划执行时长，亦非精确机械"
        "减速时间）"
    )
    assert result.stop_metrics["latency_feedback_scope"] == (
        "反馈侧/实测口径：停止请求→首个晚于请求且|dq|≤阈值的新鲜"
        "反馈样本（含机械减速响应与采样量化，现场验收引用此值）"
    )
    # 默认配置阈值（10 s）未超限：通过
    assert result.verdict == "pass"


# ---------------------------------------------------------------------------
# 幂等：重复评估结果一致且不修改输入记录
# ---------------------------------------------------------------------------


def test_evaluation_repeatable_without_mutating_records() -> None:
    """评估幂等：重复评估结果一致，且不改写输入快照与既有原因/备注。

    断言两次评估相等、records 的 reasons/notes/stop_info/数组值不变、快照数组
    仍只读；既有失败原因使判定为 fail。
    """
    config = _tracking_config()
    records = _motion_evidence_records(reasons=("既有真实失败",), notes=("降级说明",))
    publish_q_before = [
        None if row["q_sdk"] is None else row["q_sdk"].copy()
        for row in records.publishes
    ]
    sample_q_before = [
        None if row["q"] is None else row["q"].copy() for row in records.samples
    ]
    stop_info_before = dict(records.stop_info)
    reasons_before = records.reasons
    notes_before = records.notes

    first = evaluate_diagnostic(records, config)
    second = evaluate_diagnostic(records, config)

    assert first == second
    assert first.reasons == second.reasons == ("既有真实失败",)
    assert records.reasons == reasons_before == ("既有真实失败",)
    assert records.notes == notes_before == ("降级说明",)
    assert dict(records.stop_info) == stop_info_before
    for row, before in zip(records.publishes, publish_q_before):
        if before is None:
            assert row["q_sdk"] is None
        else:
            assert row["q_sdk"] is not None
            np.testing.assert_array_equal(row["q_sdk"], before)
    for row, before in zip(records.samples, sample_q_before):
        if before is None:
            assert row["q"] is None
        else:
            assert row["q"] is not None
            np.testing.assert_array_equal(row["q"], before)
    # 快照数组只读：评估层不可能就地改写驱动证据
    assert all(
        not row["q_sdk"].flags.writeable
        for row in records.publishes
        if row["q_sdk"] is not None
    )
    assert first.verdict == "fail"


# ---------------------------------------------------------------------------
# 成功运动证据不足
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "publishes",
    [
        (),
        (_publish_row(published_at=0.0, q_sdk=_vector(0, 0.0)),),
        (_publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), success=False),),
        (_publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), kind="stop"),),
    ],
)
def test_no_successful_active_publish_is_insufficient_motion_evidence(
    publishes: tuple[dict[str, Any], ...],
) -> None:
    """无成功 active 发布时按证据不足判 fail（0/1 条、失败、stop 类）。

    参数化覆盖空集合、仅 1 条成功、失败发布与 stop 类发布；断言发布间隔、
    实际目标跨度、跟踪误差三条“证据不足”原因按固定顺序出现。
    """
    config = _tracking_config()
    result = evaluate_diagnostic(_records(publishes=publishes), config)
    assert result.verdict == "fail"
    assert result.publish_metrics["unavailable"] is True
    assert result.reasons[0] == (
        "发布间隔证据不足：成功 active 发布记录不足 2 条，"
        "无法判定发布节奏——不足以判定跟踪验收通过"
    )
    actual_target_count = sum(
        1
        for row in publishes
        if row["success"] and row["kind"] == "active" and row["q_sdk"] is not None
    )
    assert result.reasons[1] == (
        "实际发布目标证据不足：有效 active 发布目标仅 "
        f"{actual_target_count} 条（至少需要 2 条成功且 "
        "selected_joint 目标有限的 active 记录才能比较实际跨度）"
        "——不足以判定跟踪验收通过"
    )
    assert result.tracking_metrics is not None
    assert result.tracking_metrics["unavailable"] is True
    assert result.reasons[2] == (
        "跟踪误差不可得（无配对样本）：无样本不能得出零误差通过——"
        "无配对样本（无成功发布记录或无发布后有效反馈）"
    )


# ---------------------------------------------------------------------------
# 实际发布目标跨度：<、=、> 半预期跨度，选中关节与换算参数
# ---------------------------------------------------------------------------


def test_actual_target_span_half_boundary_behavior() -> None:
    """实际目标跨度相对半预期跨度的严格边界：< 失败，= 与 > 通过。

    先锁定离散升余弦波形的 expected 字面量，再以低于/等于/高于半跨度的第二
    目标评估，断言只有严格小于 0.5×expected 才追加目标未覆盖失败原因。
    """
    expected = _expected_span()
    assert f"{expected:.6f}" == "0.006562"

    def evaluate_with_targets(second_target: float) -> DiagnosticEvaluation:
        """用指定第二发布目标构造证据并评估（跟踪模式完整阈值）。

        Args:
            second_target: 第二条 active 发布的 SDK 侧目标值（仅选中关节非零）。

        Returns:
            对跟踪配置的判定结果，供半跨度边界断言复用。
        """
        publishes = (
            _publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), seq=1),
            _publish_row(published_at=0.002, q_sdk=_vector(0, second_target), seq=2),
        )
        samples = (
            _sample_row(received_at=0.001, sequence=1, q=_vector(0, 0.0)),
            _sample_row(received_at=0.003, sequence=2, q=_vector(0, second_target)),
        )
        return evaluate_diagnostic(
            _records(publishes=publishes, samples=samples), _tracking_config()
        )

    actual_below = 0.499 * expected
    span_reason = (
        "实际发布的 SDK 侧目标（按模型序排列）未覆盖波形："
        f"actual={actual_below:.6f} rad < 0.5×expected={0.5 * expected:.6f} rad"
        f"（expected={expected:.6f} rad）"
        "——目标未随波形运动，不足以判定跟踪验收通过"
    )
    below = evaluate_with_targets(actual_below)
    assert below.verdict == "fail"
    assert span_reason in below.reasons

    # 等于边界不失败（严格 < 才失败）
    equal = evaluate_with_targets(0.5 * expected)
    assert equal.verdict == "pass"
    assert span_reason not in equal.reasons

    above = evaluate_with_targets(0.8 * expected)
    assert above.verdict == "pass"
    assert span_reason not in above.reasons


def test_actual_target_span_only_counts_selected_joint() -> None:
    """实际目标跨度只统计 selected_joint，其他关节的波形运动不算覆盖。

    selected_joint=3 而发布只动关节 0，断言判 fail 且原因给出 actual=0.000000。
    """
    config = _tracking_config(selected_joint=3)
    publishes = (
        _publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), seq=1),
        _publish_row(published_at=0.002, q_sdk=_vector(0, 0.05), seq=2),
    )
    samples = (
        _sample_row(received_at=0.001, sequence=1, q=_sdk_to_model(_vector(0, 0.0))),
        _sample_row(received_at=0.003, sequence=2, q=_sdk_to_model(_vector(0, 0.05))),
    )
    result = evaluate_diagnostic(
        _records(publishes=publishes, samples=samples), config
    )
    assert result.verdict == "fail"
    span_reason = (
        "实际发布的 SDK 侧目标（按模型序排列）未覆盖波形：actual=0.000000 rad < "
        f"0.5×expected={0.5 * _expected_span():.6f} rad"
        f"（expected={_expected_span():.6f} rad）"
        "——目标未随波形运动，不足以判定跟踪验收通过"
    )
    assert span_reason in result.reasons


def test_tracking_error_uses_sdk_to_model_conversion() -> None:
    """跟踪误差用 SDK→模型序换算（sign/offset），实际目标跨度按 SDK 侧原值统计。

    实际目标跨度直接取发布记录里的 SDK 侧数值（不做 sign/offset 换算），
    换算只用于配对误差的模型序目标。selected_joint=1 时 SDK 侧目标
    0.05→0.02 跨度 0.03 > 半预期，断言判 pass 且跟踪误差为零；若配对误差
    误用原始 SDK 值，最大误差会变成 0.05 rad 而非 0。
    """
    # selected_joint=1：sign=-1、offset=0.05；SDK 目标 0.05→0.02 的原始跨度
    # 0.03 > 0.5×expected（跨度判定不做换算）；换算后模型序目标 0.0→0.03，
    # 反馈取同一换算值故配对误差为零。
    config = _tracking_config(selected_joint=1)
    first = _vector(1, 0.05)
    second = _vector(1, 0.02)
    publishes = (
        _publish_row(published_at=0.0, q_sdk=first, seq=1),
        _publish_row(published_at=0.002, q_sdk=second, seq=2),
    )
    samples = (
        _sample_row(received_at=0.001, sequence=1, q=_sdk_to_model(first)),
        _sample_row(received_at=0.003, sequence=2, q=_sdk_to_model(second)),
    )
    result = evaluate_diagnostic(
        _records(publishes=publishes, samples=samples), config
    )
    assert result.verdict == "pass"
    assert result.tracking_metrics is not None
    assert result.tracking_metrics["per_joint"][1]["max_rad"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 阈值：缺失、跟踪误差、停止延迟
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "missing_names"),
    [
        ({"tracking_error_limit_rad": None}, "tracking_error_limit_rad"),
        ({"stop_latency_limit_s": None}, "stop_latency_limit_s"),
        (
            {"tracking_error_limit_rad": None, "stop_latency_limit_s": None},
            "tracking_error_limit_rad, stop_latency_limit_s",
        ),
    ],
)
def test_missing_acceptance_threshold_fails(
    overrides: dict[str, Any], missing_names: str
) -> None:
    """tracking 验收阈值缺失（任一或两项）时判 fail 并列出缺失字段名。

    参数化覆盖缺跟踪误差阈值、缺停止延迟阈值与两者皆缺，断言原因文案包含
    全部缺失字段名，且“仅完成数据采集”不构成验收通过。
    """
    config = _tracking_config(**overrides)
    result = evaluate_diagnostic(_motion_evidence_records(), config)
    assert result.verdict == "fail"
    assert (
        f"验收阈值缺失（{missing_names}）：tracking 验收要求完整有限阈值——"
        "本次仅完成数据采集，不构成验收通过（G4 冻结阈值后重跑方可判定）"
    ) in result.reasons


def test_no_paired_samples_keeps_tracking_error_unavailable() -> None:
    """有成功发布但无反馈样本时，跟踪误差保持不可得并按失败处理。

    断言 tracking_metrics 不可得、逐关节为 None，唯一原因是不足以判通过的
    “跟踪误差不可得（无配对样本）”。
    """
    publishes = (
        _publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), seq=1),
        _publish_row(published_at=0.002, q_sdk=_vector(0, 0.5 * _expected_span()), seq=2),
    )
    result = evaluate_diagnostic(
        _records(publishes=publishes), _tracking_config()
    )
    assert result.verdict == "fail"
    assert result.tracking_metrics is not None
    assert result.tracking_metrics["unavailable"] is True
    assert all(
        item == {"rms_rad": None, "max_rad": None}
        for item in result.tracking_metrics["per_joint"]
    )
    expected_reason = (
        "跟踪误差不可得（无配对样本）：无样本不能得出零误差通过——"
        "无配对样本（无成功发布记录或无发布后有效反馈）"
    )
    assert result.reasons == (expected_reason,)


def test_tracking_error_over_limit_fails() -> None:
    """跟踪误差超过 tracking_error_limit_rad 时判 fail 并给出最大误差。

    构造 0.5 rad 配对误差、阈值 0.1，断言唯一原因为超阈值文案。
    """
    config = _tracking_config(tracking_error_limit_rad=0.1)
    half = 0.5 * _expected_span()
    publishes = (
        _publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), seq=1),
        _publish_row(published_at=0.002, q_sdk=_vector(0, half), seq=2),
    )
    samples = (
        _sample_row(received_at=0.001, sequence=1, q=_vector(0, 0.5)),
        _sample_row(received_at=0.003, sequence=2, q=_vector(0, half + 0.5)),
    )
    result = evaluate_diagnostic(
        _records(publishes=publishes, samples=samples), config
    )
    assert result.verdict == "fail"
    assert result.reasons == (
        "跟踪误差超阈值：max=0.500000 rad > tracking_error_limit_rad=0.1",
    )


def test_stop_latency_uses_feedback_side_only_and_keeps_dual_metrics() -> None:
    """停止延迟阈值只按反馈侧口径判定，同时如实保留软件侧/反馈侧双指标。

    覆盖反馈侧超限判 fail、软件侧超限但反馈侧在限内判 pass、反馈侧不可得
    不判失败三种情形。
    """
    # 反馈侧超限：失败
    config = _tracking_config(stop_latency_limit_s=0.1)
    records = _motion_evidence_records(
        stop_info=_stop_info(
            requested_at_s=10.0,
            software_detected_at_s=10.5,
            feedback_below_threshold_at_s=10.2,
        )
    )
    result = evaluate_diagnostic(records, config)
    assert result.verdict == "fail"
    assert result.stop_metrics["latency_software_s"] == pytest.approx(0.5)
    assert result.stop_metrics["latency_feedback_s"] == pytest.approx(0.2)
    assert result.reasons == (
        "停止延迟超阈值：反馈侧 0.200000s > stop_latency_limit_s=0.1",
    )

    # 软件观察侧超限但反馈侧在限内：不判失败（阈值只对反馈侧判定）
    config = _tracking_config(stop_latency_limit_s=0.1)
    records = _motion_evidence_records(
        stop_info=_stop_info(
            requested_at_s=10.0,
            software_detected_at_s=10.5,
            feedback_below_threshold_at_s=10.05,
        )
    )
    result = evaluate_diagnostic(records, config)
    assert result.verdict == "pass"
    assert result.stop_metrics["latency_software_s"] == pytest.approx(0.5)
    assert result.stop_metrics["latency_feedback_s"] == pytest.approx(0.05)

    # 反馈侧不可得：不判失败，延迟指标为 None（不编造）
    records = _motion_evidence_records(
        stop_info=_stop_info(
            requested_at_s=10.0, software_detected_at_s=10.5
        )
    )
    result = evaluate_diagnostic(records, config)
    assert result.verdict == "pass"
    assert result.stop_metrics["latency_feedback_s"] is None


# ---------------------------------------------------------------------------
# notes / 已有失败 / aborted / 兜底
# ---------------------------------------------------------------------------


def test_notes_do_not_participate_in_verdict() -> None:
    """notes 只是降级说明，不参与判定也不改写既有原因。

    断言带 notes 的通过证据仍判 pass、reasons 为空、notes 原样保留。
    """
    records = _motion_evidence_records(notes=("降级：无完整帧", "降级：无源时间"))
    result = evaluate_diagnostic(records, _tracking_config())
    assert result.verdict == "pass"
    assert result.reasons == ()
    assert records.notes == ("降级：无完整帧", "降级：无源时间")


def test_existing_reasons_are_preserved_without_deduplication() -> None:
    """快照中既有失败原因按原序保留，评估层不去重。

    断言 read_only 记录带两条重复既有原因时判 fail 且 reasons 原样两条。
    """
    records = _records(reasons=("同一原因", "同一原因"))
    result = evaluate_diagnostic(records, _read_only_config())
    assert result.verdict == "fail"
    assert result.reasons == ("同一原因", "同一原因")


def test_aborted_priority_and_abort_reason_first() -> None:
    """aborted 优先级最高，且“中止：原因”必须置为第一条原因。

    断言既有 cleanup 异常原因保留在中止原因之后。
    """
    records = _records(
        reasons=("清理阶段 slow_stop 异常: RuntimeError: fake stop failure",),
        aborted=True,
        aborted_reason="用户中断（Ctrl+C）",
        completed_normally=False,
    )
    result = evaluate_diagnostic(records, _read_only_config())
    assert result.verdict == "aborted"
    assert result.reasons[0] == "中止：用户中断（Ctrl+C）"
    assert result.reasons[1:] == (
        "清理阶段 slow_stop 异常: RuntimeError: fake stop failure",
    )


def test_aborted_without_reason_and_with_completed_flag_stays_aborted() -> None:
    """aborted 即使无中止说明、completed_normally=True 也保持 aborted。

    断言判定为 aborted 且不追加任何原因。
    """
    records = _records(
        aborted=True, aborted_reason=None, completed_normally=True
    )
    result = evaluate_diagnostic(records, _read_only_config())
    assert result.verdict == "aborted"
    assert result.reasons == ()


def test_incomplete_run_without_reason_falls_back_to_fail() -> None:
    """未正常完成且无失败原因时兜底判 fail，并追加内部错误原因。

    断言唯一原因为“内部错误：流程未正常完成也无失败原因，按失败处理”。
    """
    records = _records(completed_normally=False)
    result = evaluate_diagnostic(records, _read_only_config())
    assert result.verdict == "fail"
    assert result.reasons == (
        "内部错误：流程未正常完成也无失败原因，按失败处理",
    )


# ---------------------------------------------------------------------------
# 原因完整文本与顺序（含重复原因）
# ---------------------------------------------------------------------------


def test_reason_texts_order_and_duplicates_follow_legacy_rules() -> None:
    """原因完整文本与顺序：既有原因在前，随后是超期、跨度、缺阈值、无配对。

    构造同时触发四类问题的 tracking 记录，逐字断言 reasons 元组（既有重复
    原因也不去重）符合旧组装规则。
    """
    config = _tracking_config(stop_latency_limit_s=None)
    zero = _vector(0, 0.0)
    publishes = (
        _publish_row(published_at=0.0, q_sdk=zero, seq=1),
        _publish_row(published_at=0.02, q_sdk=zero, seq=2),
    )
    records = _records(
        publishes=publishes, reasons=("既有真实失败", "既有真实失败")
    )
    result = evaluate_diagnostic(records, config)
    assert result.verdict == "fail"
    expected_span = _expected_span()
    assert result.reasons == (
        "既有真实失败",
        "既有真实失败",
        "publish 间隔超期 1 次（判据 > 1.5×期限=0.002s，max=0.020000s）",
        (
            "实际发布的 SDK 侧目标（按模型序排列）未覆盖波形："
            f"actual=0.000000 rad < 0.5×expected={0.5 * expected_span:.6f} rad"
            f"（expected={expected_span:.6f} rad）"
            "——目标未随波形运动，不足以判定跟踪验收通过"
        ),
        (
            "验收阈值缺失（stop_latency_limit_s）：tracking 验收要求完整有限阈值——"
            "本次仅完成数据采集，不构成验收通过（G4 冻结阈值后重跑方可判定）"
        ),
        (
            "跟踪误差不可得（无配对样本）：无样本不能得出零误差通过——"
            "无配对样本（无成功发布记录或无发布后有效反馈）"
        ),
    )


# ---------------------------------------------------------------------------
# 纯层纪律：导入白名单、冻结签名、关节数事实来源
# ---------------------------------------------------------------------------


def test_evaluation_module_imports_are_pure() -> None:
    """evaluation 模块 import 白名单：仅纯标准库/NumPy/纯数据层，无 I/O 入口。

    用 AST 断言模块级 import 集合精确匹配，并禁止 open/exec/eval/compile/
    __import__ 等动态 I/O 调用。
    """
    tree = ast.parse(_EVALUATION_PATH.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    assert modules == {
        "__future__",
        "collections.abc",
        "math",
        "numpy",
        "typing",
        "src.real.r1d.diagnostics.records",
    }, modules
    # 禁止文件/时钟/子进程/旧模块依赖
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {
                "open",
                "exec",
                "eval",
                "compile",
                "__import__",
            }, node.func.id


def test_frozen_signatures_and_joint_count_source() -> None:
    """冻结签名与常量：关节数取自 r1d_config，容差/比值常量与参数名固定。

    断言模块常量与配置事实来源一致、四个函数参数名与类型标注完整，防止旧
    模块按签名转发时契约漂移。
    """
    from src.real.r1d import r1d_config
    from src.real.r1d.diagnostics import evaluation

    assert evaluation._R1D_ARM_JOINT_COUNT == r1d_config.R1D_ARM_JOINT_COUNT == 7
    assert evaluation._PUBLISH_INTERVAL_TOLERANCE_S == 1e-9
    assert evaluation._PUBLISH_INTERVAL_OVERRUN_RATIO == 0.5

    import inspect

    assert list(
        inspect.signature(evaluation.compute_publish_interval_metrics).parameters
    ) == ["published_ats", "deadline_s"]
    assert list(
        inspect.signature(evaluation.compute_tracking_error_metrics).parameters
    ) == ["pairs"]
    assert list(
        inspect.signature(evaluation._pair_feedback_frames).parameters
    ) == ["publish_rows", "sample_rows"]
    assert list(inspect.signature(evaluation.evaluate_diagnostic).parameters) == [
        "records",
        "config",
    ]

    hints = get_type_hints(evaluation.evaluate_diagnostic)
    assert hints["records"] is DiagnosticRecords
    assert hints["config"] is DiagnosticConfigView
    assert hints["return"] is DiagnosticEvaluation
    publish_hints = get_type_hints(evaluation.compute_publish_interval_metrics)
    assert get_origin(publish_hints["published_ats"]) is Sequence
    assert publish_hints["deadline_s"] == float | None
    assert publish_hints["return"] == dict[str, Any]


# ---------------------------------------------------------------------------
# C1-SP01：实际反馈响应比门（静止/反向反馈不得判通过）
# ---------------------------------------------------------------------------

_TRACKING_ANCHOR = np.array(
    [0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.0], dtype=np.float64
)
"""关节跟踪相位测试锚点（模型序；与审查证据 single-ignore 场景一致）。"""


@dataclass(frozen=True)
class _JointTrackingConfigView:
    """关节跟踪纯判定用最小配置视图（只提供判定实际读取的字段）。"""

    control_period_s: float = 0.002
    sample_period_s: float = 0.002
    joint_signs: tuple[int, ...] = _SIGNS
    joint_offsets_rad: tuple[float, ...] = _OFFSETS
    joint_names: tuple[str, ...] = tuple(
        f"joint_{index}" for index in range(_JOINT_COUNT)
    )


def _sdk_from_model(model: np.ndarray) -> np.ndarray:
    """模型序目标 → SDK 槽位值（与驱动换算互逆；测试使用固定符号/偏置）。"""
    signs = np.asarray(_SIGNS, dtype=np.float64)
    offsets = np.asarray(_OFFSETS, dtype=np.float64)
    return np.asarray(model, dtype=np.float64) / signs + offsets


def _phase_publish_rows(
    times: np.ndarray, targets: np.ndarray
) -> list[dict[str, Any]]:
    """构造相位内成功发布行（``q_sdk`` 由模型序目标换算）。"""
    return [
        {
            "seq": order,
            "session_id": 1,
            "kind": "active",
            "published_at": float(published_at),
            "q_sdk": _sdk_from_model(target),
            "mode_machine": "0",
            "success": True,
            "error": None,
        }
        for order, (published_at, target) in enumerate(zip(times, targets))
    ]


def _phase_sample_rows(
    times: np.ndarray, feedbacks: np.ndarray
) -> list[dict[str, Any]]:
    """构造相位内状态反馈行（``q`` 已为模型序）。"""
    return [
        {
            "t": float(received_at),
            "q": np.asarray(feedback, dtype=np.float64),
            "dq": np.zeros(_JOINT_COUNT, dtype=np.float64),
            "full_q": None,
            "full_dq": None,
            "received_at": float(received_at),
            "source_time": None,
            "sequence": order,
            "mode_machine": "0",
            "error": None,
            "model_error": None,
            "full_error": None,
        }
        for order, (received_at, feedback) in enumerate(zip(times, feedbacks))
    ]


def _phase_feedbacks(targets: np.ndarray, mode: str) -> np.ndarray:
    """按模式生成反馈序列：完美跟踪 / 静止（恒等锚点）/ 反向（锚点镜像）。"""
    if mode == "track":
        return np.asarray(targets, dtype=np.float64).copy()
    if mode == "ignore":
        return np.repeat(_TRACKING_ANCHOR[None, :], targets.shape[0], axis=0)
    if mode == "reverse":
        return 2.0 * _TRACKING_ANCHOR[None, :] - np.asarray(targets, dtype=np.float64)
    raise AssertionError(f"未知反馈模式：{mode}")


def _ramp_phase_case(
    feedback_mode: str, *, joint_index: int = 1, delta_rad: float = -0.05
) -> tuple[dict[str, Any], list[str], _JointTrackingConfigView]:
    """构造 ramp 相位判定输入（50 发布 / 50 配对样本）。"""
    config = _JointTrackingConfigView()
    start_s, duration_s = 1.0, 0.1
    publish_times = start_s + 0.001 + 0.002 * np.arange(50)
    progress = np.clip((publish_times - start_s) / duration_s, 0.0, 1.0)
    shape = 0.5 * (1.0 - np.cos(np.pi * progress))
    targets = np.repeat(_TRACKING_ANCHOR[None, :], publish_times.size, axis=0)
    targets[:, joint_index] = _TRACKING_ANCHOR[joint_index] + delta_rad * shape
    # 第 i 条样本时刻落在第 i 条发布之后、第 i+1 条发布之前，恰好配对第 i 条发布。
    sample_times = start_s + 0.0015 + 0.002 * np.arange(50)
    feedbacks = _phase_feedbacks(targets, feedback_mode)
    phase = _JointRampPhase(
        joint_name=config.joint_names[joint_index],
        joint_index=joint_index,
        delta_rad=delta_rad,
        start_ratio=0.0,
        end_ratio=1.0,
    )
    result_row, reasons = _evaluate_joint_phase(
        config,
        phase,
        anchor=_TRACKING_ANCHOR,
        publishes=_phase_publish_rows(publish_times, targets),
        samples=_phase_sample_rows(sample_times, feedbacks),
        phase_start_s=start_s,
        phase_end_s=start_s + duration_s,
        total_duration_s=duration_s,
        sample_horizon_s=2.0 * config.sample_period_s,
        limit_rad=0.05,
    )
    return result_row, reasons, config


def _sine_phase_case(
    feedback_mode: str,
) -> tuple[dict[str, Any], list[str], _JointTrackingConfigView]:
    """构造连续正弦相位判定输入（200 发布 / 200 配对样本）。"""
    config = _JointTrackingConfigView()
    start_s, duration_s = 1.0, 0.4
    joint_index = 1
    amplitude_rad, frequency_hz = 0.05, 2.0
    publish_times = start_s + 0.001 + 0.002 * np.arange(200)
    targets = np.repeat(_TRACKING_ANCHOR[None, :], publish_times.size, axis=0)
    targets[:, joint_index] += amplitude_rad * np.sin(
        2.0 * np.pi * frequency_hz * (publish_times - start_s)
    )
    sample_times = start_s + 0.0015 + 0.002 * np.arange(200)
    feedbacks = _phase_feedbacks(targets, feedback_mode)
    result_row, reasons = _evaluate_continuous_joint_window(
        config,
        joint_name=config.joint_names[joint_index],
        joint_index=joint_index,
        anchor=_TRACKING_ANCHOR,
        publishes=_phase_publish_rows(publish_times, targets),
        samples=_phase_sample_rows(sample_times, feedbacks),
        phase_start_s=start_s,
        phase_end_s=start_s + duration_s,
        amplitude_rad=amplitude_rad,
        frequency_hz=frequency_hz,
        sample_horizon_s=2.0 * config.sample_period_s,
        limit_rad=0.05,
    )
    return result_row, reasons, config


def test_motion_evidence_threshold_constant_is_documented_lower_bound() -> None:
    """响应比下限是证据完备性下限（0.5），不是放松既有判据的硬件阈值。"""
    assert _MOTION_EVIDENCE_MIN_RESPONSE_RATIO == 0.5


def test_joint_phase_response_ratio_passes_perfect_tracking() -> None:
    """ramp 完美跟踪：响应比≈1、response_ok=True、判定通过。"""
    result_row, reasons, _config = _ramp_phase_case("track")

    assert result_row["actual_response_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert result_row["response_ok"] is True
    assert result_row["passed"] is True
    assert reasons == []


def test_joint_phase_response_ratio_blocks_static_feedback() -> None:
    """ramp 反馈恒等锚点：RMS 未超限也不得判通过（无法证明实际运动）。"""
    result_row, reasons, _config = _ramp_phase_case("ignore")

    assert result_row["rms_rad"] is not None
    assert result_row["rms_rad"] <= 0.05
    assert result_row["actual_response_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert result_row["response_ok"] is False
    assert result_row["passed"] is False
    assert any(reason.startswith("实际响应不足：") for reason in reasons)


def test_joint_phase_response_ratio_blocks_reversed_feedback() -> None:
    """ramp 反向反馈（锚点镜像）：响应比≈-1，必须失败。"""
    result_row, reasons, _config = _ramp_phase_case("reverse")

    assert result_row["actual_response_ratio"] == pytest.approx(-1.0, abs=1e-9)
    assert result_row["response_ok"] is False
    assert result_row["passed"] is False
    assert any(reason.startswith("实际响应不足：") for reason in reasons)


def test_continuous_joint_window_response_ratio_passes_perfect_tracking() -> None:
    """连续正弦完美跟踪：响应比≈1、判定通过。"""
    result_row, reasons, _config = _sine_phase_case("track")

    assert result_row["actual_response_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert result_row["response_ok"] is True
    assert result_row["passed"] is True
    assert reasons == []


def test_continuous_joint_window_response_ratio_blocks_static_feedback() -> None:
    """连续正弦目标覆盖正常但反馈不动：峰值覆盖通过也不得判通过。"""
    result_row, reasons, _config = _sine_phase_case("ignore")

    assert result_row["target_peak_ratio"] >= 0.5
    assert result_row["coverage_ok"] is True
    assert result_row["rms_rad"] is not None
    assert result_row["rms_rad"] <= 0.05
    assert result_row["actual_response_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert result_row["response_ok"] is False
    assert result_row["passed"] is False
    assert any(reason.startswith("实际响应不足：") for reason in reasons)


def test_continuous_joint_window_response_ratio_blocks_reversed_feedback() -> None:
    """连续正弦反向反馈：响应比≈-1，必须失败。"""
    result_row, reasons, _config = _sine_phase_case("reverse")

    assert result_row["actual_response_ratio"] == pytest.approx(-1.0, abs=1e-9)
    assert result_row["response_ok"] is False
    assert result_row["passed"] is False
    assert any(reason.startswith("实际响应不足：") for reason in reasons)


# ---------------------------------------------------------------------------
# C1-R05：joint_tracking 证据直接参与 evaluate_acceptance 判定
# ---------------------------------------------------------------------------

_R05_STOP_INFO: dict[str, Any] = {
    "requested": True,
    "requested_at_s": 10.0,
    "software_detected_at_s": 10.01,
    "feedback_below_threshold_at_s": 10.02,
    "stop_confirmed": True,
    "final_phase": "READ_ONLY",
    "source": "acceptance",
}

_R05_BASE_EVENTS: tuple[tuple[str, str], ...] = (
    ("channel_factory_initialize", "open"),
    ("subscriber_create", "open"),
    ("subscriber_init", "open"),
    ("subscriber_close", "close"),
)

_R05_MOTION_EVENTS: tuple[tuple[str, str], ...] = (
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


def _r05_sdk_events(case: str) -> list[dict[str, Any]]:
    """构造 ``case`` 所需的 SDK 原始事件（全部成功，无发布失败事实）。"""
    events = list(_R05_BASE_EVENTS)
    if case != "read_only":
        events.extend(_R05_MOTION_EVENTS)
    return [
        {
            "sequence": order,
            "api": api,
            "stage": stage,
            "outcome": "ok",
            "called_at": 1.0,
            "returned_at": 1.0,
            "session_id": 1,
            "detail": {},
            "error_type": None,
            "error_message": None,
            "has_payload": False,
        }
        for order, (api, stage) in enumerate(events)
    ]


def _r05_records(case: str) -> AcceptanceRecords:
    """构造一组“除 joint_tracking 外全部合法”的验收证据（纯判定输入）。"""
    samples = [
        {
            "t": 1.0 + 0.02 * index,
            "q": np.zeros(_JOINT_COUNT, dtype=np.float64),
            "dq": np.zeros(_JOINT_COUNT, dtype=np.float64),
            "full_q": None,
            "full_dq": None,
            "received_at": 1.0 + 0.02 * index,
            "source_time": None,
            "sequence": index,
            "mode_machine": "0",
            "error": None,
            "model_error": None,
            "full_error": None,
        }
        for index in range(5)
    ]
    diagnostic = snapshot_records(
        samples=samples,
        sends=[],
        publishes=[],
        status_events=[],
        stop_info=dict(_R05_STOP_INFO),
        reasons=[],
        notes=[],
        aborted=False,
        aborted_reason=None,
        completed_normally=True,
        shared_clock=False,
        full_state_available=False,
        frame_aligned=True,
    )
    return snapshot_acceptance_records(
        attempt=AcceptanceAttemptIdentity(
            attempt_id="r05-attempt",
            case=case,
            side="left",
            created_at_utc="2026-11-26T00:00:00Z",
        ),
        diagnostic=diagnostic,
        sdk_events=_r05_sdk_events(case),
        sdk_payloads=[],
        observer_error_count=0,
        sdk_evidence_available=True,
    )


class _R05ConfigView:
    """R05 判定测试用最小验收配置视图（其余检查全部合法）。"""

    def __init__(self, case: str) -> None:
        self.case = case
        self.side = "left"
        self.joint_names = tuple(
            f"joint_{index}" for index in range(_JOINT_COUNT)
        )
        self.motion_mode = None
        self.target_rad = None
        self.deltas_rad = None
        self.amplitude_rad = None
        self.frequency_hz = None
        self.position_reached_rad = None
        # 只读用例不冻结跟踪阈值（旧路径无跟踪口径），单/多关节用例冻结。
        self.tracking_error_limit_rad = (
            0.05 if case in ("single_joint", "multi_joint") else None
        )
        self.stop_confirm_dq_rad_s = 0.05
        self.stop_latency_limit_s = 0.2
        self.publish_deadline_s = 0.004
        self.joint_signs = None
        self.joint_offsets_rad = None

    def expected_sample_count(self) -> int:
        """期望样本数（5 条合法样本恰好满足覆盖下限）。"""
        return 5


def test_evaluate_acceptance_requires_joint_tracking_evidence() -> None:
    """single/multi 缺 joint_tracking 证据时必须 fail（不得靠空 reasons 旁路）。"""
    for case in ("single_joint", "multi_joint"):
        evaluation = evaluate_acceptance(_r05_records(case), _R05ConfigView(case))

        assert evaluation.verdict == "fail"
        assert any(
            reason.startswith(f"缺少关节跟踪证据：{case} ")
            for reason in evaluation.reasons
        ), evaluation.reasons
        # 缺失时不加入 checks 键（保持既有键集合语义）。
        assert "joint_tracking" not in evaluation.checks


def test_evaluate_acceptance_gates_on_all_phases_passed() -> None:
    """single/multi 的 all_phases_passed 非 True 时必须 fail 且原因单一。"""
    for case in ("single_joint", "multi_joint"):
        evidence = {"all_phases_passed": False, "phases": []}
        evaluation = evaluate_acceptance(
            _r05_records(case), _R05ConfigView(case), joint_tracking=evidence
        )

        assert evaluation.verdict == "fail"
        expected_prefix = f"关节跟踪未通过：{case} 的逐关节证据 all_phases_passed=False；"
        matching = [
            reason for reason in evaluation.reasons if reason.startswith(expected_prefix)
        ]
        assert len(matching) == 1, evaluation.reasons
        assert evaluation.reasons == (matching[0],)
        assert evaluation.checks["joint_tracking"] is evidence


def test_evaluate_acceptance_passes_with_completed_joint_tracking() -> None:
    """single/multi 证据齐全且 all_phases_passed=True 时允许通过。"""
    for case in ("single_joint", "multi_joint"):
        evidence = {"all_phases_passed": True, "phases": [{}]}
        evaluation = evaluate_acceptance(
            _r05_records(case), _R05ConfigView(case), joint_tracking=evidence
        )

        assert evaluation.verdict == "pass", evaluation.reasons
        assert evaluation.reasons == ()
        assert evaluation.checks["joint_tracking"] is evidence


def test_evaluate_acceptance_legacy_read_only_contract_unchanged() -> None:
    """read_only 旧路径不受新门影响：不传 joint_tracking 仍通过、checks 键不变。"""
    case = "read_only"
    evaluation = evaluate_acceptance(_r05_records(case), _R05ConfigView(case))

    assert evaluation.verdict == "pass", evaluation.reasons
    assert "joint_tracking" not in evaluation.checks
    assert set(evaluation.checks) == {
        "case",
        "side",
        "thresholds",
        "sdk_evidence",
        "sample_coverage",
        "position_reached",
        "stop_confirmation",
    }


# ---------------------------------------------------------------------------
# C2-SP01：基础 point_to_point 的实际运动响应证据门
# ---------------------------------------------------------------------------

# 与审查证据一致的合法小增量场景：仅第 0 关节移动 0.005 rad（其余不动），
# 既小于冻结到位容差 0.02 rad、也小于旧跟踪阈值 0.05 rad。
_C2_P2P_DELTAS = (0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_C2_P2P_ANCHOR = np.array(
    [0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.0], dtype=np.float64
)
_C2_P2P_STEPS = 20


class _C2P2PConfigView:
    """基础 p2p 实际运动响应测试用最小配置视图（其余检查全部合法）。"""

    def __init__(self, deltas: tuple[float, ...] = _C2_P2P_DELTAS) -> None:
        self.case = "point_to_point"
        self.side = "left"
        self.joint_names = tuple(
            f"joint_{index}" for index in range(_JOINT_COUNT)
        )
        self.motion_mode = "point_to_point"
        self.target_rad = tuple(
            float(value)
            for value in _C2_P2P_ANCHOR + np.asarray(deltas, dtype=np.float64)
        )
        self.deltas_rad = tuple(float(value) for value in deltas)
        self.amplitude_rad = None
        self.frequency_hz = None
        self.position_reached_rad = 0.02
        # 与冻结 p2p 模板一致：p2p 不冻结 tracking_error_limit_rad（null）。
        self.tracking_error_limit_rad = None
        self.stop_confirm_dq_rad_s = 0.05
        self.stop_latency_limit_s = 0.2
        self.publish_deadline_s = 0.004
        self.joint_signs = _SIGNS
        self.joint_offsets_rad = _OFFSETS

    def expected_sample_count(self) -> int:
        """期望样本数（锚点样本 + 每个发布一帧反馈）。"""
        return _C2_P2P_STEPS + 1


def _c2_p2p_records(
    *,
    deltas: tuple[float, ...] = _C2_P2P_DELTAS,
    feedback_mode: str,
) -> AcceptanceRecords:
    """构造基础 p2p 纯判定证据：发布目标按升余弦推进，反馈按 mode 生成。

    ``feedback_mode``：``track`` 反馈=同一条命令的目标（响应比≈+1）、
    ``ignore`` 反馈恒为锚点（响应比=0）、``reverse`` 反馈=锚点−目标增量
    （响应比≈−1）。
    """
    signs = np.asarray(_SIGNS, dtype=np.float64)
    offsets = np.asarray(_OFFSETS, dtype=np.float64)
    deltas_array = np.asarray(deltas, dtype=np.float64)
    publishes: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = [
        _sample_row(
            received_at=1.0, sequence=0, q=_C2_P2P_ANCHOR.copy()
        )
    ]
    for step in range(_C2_P2P_STEPS):
        progress = (step + 1) / _C2_P2P_STEPS
        target_model = _C2_P2P_ANCHOR + progress * deltas_array
        publishes.append(
            _publish_row(
                published_at=1.0 + 0.002 * step,
                q_sdk=target_model / signs + offsets,
                kind="active",
                success=True,
                seq=step,
            )
        )
        if feedback_mode == "track":
            feedback = target_model
        elif feedback_mode == "ignore":
            feedback = _C2_P2P_ANCHOR.copy()
        elif feedback_mode == "reverse":
            feedback = _C2_P2P_ANCHOR - progress * deltas_array
        else:  # pragma: no cover - 测试内部只使用上述三种 mode
            raise AssertionError(f"未知 feedback_mode: {feedback_mode}")
        samples.append(
            _sample_row(
                received_at=1.0 + 0.002 * step + 0.001,
                sequence=step + 1,
                q=np.asarray(feedback, dtype=np.float64).copy(),
            )
        )
    diagnostic = snapshot_records(
        samples=samples,
        sends=[],
        publishes=publishes,
        status_events=[],
        stop_info=_stop_info(
            requested_at_s=1.05,
            software_detected_at_s=1.051,
            feedback_below_threshold_at_s=1.052,
        ),
        reasons=(),
        notes=(),
        aborted=False,
        aborted_reason=None,
        completed_normally=True,
        shared_clock=False,
        full_state_available=False,
        frame_aligned=True,
    )
    return snapshot_acceptance_records(
        attempt=AcceptanceAttemptIdentity(
            attempt_id="c2-p2p-attempt",
            case="point_to_point",
            side="left",
            created_at_utc="2026-11-26T00:00:00Z",
        ),
        diagnostic=diagnostic,
        sdk_events=_r05_sdk_events("point_to_point"),
        sdk_payloads=[],
        observer_error_count=0,
        sdk_evidence_available=True,
    )


def test_point_to_point_static_feedback_fails_motion_response() -> None:
    """C2-SP01：0.005 rad 小增量下反馈完全不动必须 fail（旧到位/RMS 检查会放过）。"""
    evaluation = evaluate_acceptance(
        _c2_p2p_records(feedback_mode="ignore"), _C2P2PConfigView()
    )

    assert evaluation.verdict == "fail"
    response_reasons = [
        reason
        for reason in evaluation.reasons
        if reason.startswith("实际响应不足：joint_0 ")
    ]
    assert len(response_reasons) == 1, evaluation.reasons
    # 到位/跟踪旧口径均未超限：这次失败只能来自新增的运动响应证据。
    assert not any(
        reason.startswith("到位检查失败") for reason in evaluation.reasons
    ), evaluation.reasons
    assert not any(
        reason.startswith("跟踪误差超限") for reason in evaluation.reasons
    ), evaluation.reasons
    motion = evaluation.tracking_metrics["motion_response"]
    assert motion["response_ok"] is False
    assert motion["unavailable"] is False
    assert motion["pair_count"] == _C2_P2P_STEPS
    assert motion["per_joint"][0]["actual_response_ratio"] == pytest.approx(0.0)
    assert motion["min_response_ratio"] == pytest.approx(0.0)


def test_point_to_point_reverse_feedback_fails_with_negative_ratio() -> None:
    """C2-SP01：反馈向负方向运动（响应比<0）必须 fail。"""
    evaluation = evaluate_acceptance(
        _c2_p2p_records(feedback_mode="reverse"), _C2P2PConfigView()
    )

    assert evaluation.verdict == "fail"
    assert any(
        reason.startswith("实际响应不足：joint_0 ")
        for reason in evaluation.reasons
    ), evaluation.reasons
    motion = evaluation.tracking_metrics["motion_response"]
    ratio = motion["per_joint"][0]["actual_response_ratio"]
    assert ratio == pytest.approx(-1.0)
    assert ratio < 0.0
    assert motion["response_ok"] is False


def test_point_to_point_small_aligned_feedback_passes_motion_response() -> None:
    """C2-SP01：正常同向 0.005 rad 小增量必须继续 pass（响应比≈1）。"""
    evaluation = evaluate_acceptance(
        _c2_p2p_records(feedback_mode="track"), _C2P2PConfigView()
    )

    assert evaluation.verdict == "pass", evaluation.reasons
    assert evaluation.reasons == ()
    motion = evaluation.tracking_metrics["motion_response"]
    assert motion["response_ok"] is True
    assert motion["unavailable"] is False
    assert motion["per_joint"][0]["actual_response_ratio"] == pytest.approx(1.0)
    assert motion["min_response_ratio"] >= _MOTION_EVIDENCE_MIN_RESPONSE_RATIO
    assert len(motion["anchor_model"]) == _JOINT_COUNT
    # 既有 checks 键集合不因新增证据变化（append-only 只进 tracking_metrics）。
    assert "motion_response" not in evaluation.checks
    assert set(evaluation.checks) == {
        "case",
        "side",
        "thresholds",
        "sdk_evidence",
        "sample_coverage",
        "position_reached",
        "stop_confirmation",
    }


def test_point_to_point_motion_response_reevaluation_is_deterministic() -> None:
    """C2-SP01：同一证据重复判定（在线/重评估同口径）结果完全一致。"""
    records = _c2_p2p_records(feedback_mode="track")
    config = _C2P2PConfigView()

    first = evaluate_acceptance(records, config)
    second = evaluate_acceptance(records, config)
    # 用同构输入重建一份证据（模拟离线重评估读回产物）再判一次。
    rebuilt = evaluate_acceptance(_c2_p2p_records(feedback_mode="track"), config)

    assert first == second
    assert first.verdict == second.verdict == "pass"
    assert first.tracking_metrics == second.tracking_metrics
    assert first.reasons == second.reasons == rebuilt.reasons == ()
    assert (
        rebuilt.tracking_metrics["motion_response"]
        == first.tracking_metrics["motion_response"]
    )
    assert rebuilt.checks == first.checks
    assert rebuilt.publish_metrics == first.publish_metrics
    assert rebuilt.stop_metrics == first.stop_metrics
