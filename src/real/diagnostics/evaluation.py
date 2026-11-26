"""R1D 诊断纯评估（evaluation）（兼容 facade）。

实现已迁移至 :mod:`src.real.r1d.diagnostics.evaluation`；本模块只按旧路径逐符号转发同一
对象（``is`` 相同，``__module__`` 指向新模块），不复制实现。新代码请
直接 import ``src.real.r1d.diagnostics.evaluation``。
"""

from __future__ import annotations

from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_CONTROL_APIS as _ACCEPTANCE_CONTROL_APIS,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_INTERNAL_FAILURE_REASON as _ACCEPTANCE_INTERNAL_FAILURE_REASON,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_JOINT_FALLBACK_FORMAT as _ACCEPTANCE_JOINT_FALLBACK_FORMAT,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_JOINT_TRACKING_CASES as _ACCEPTANCE_JOINT_TRACKING_CASES,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_MIN_SAMPLE_COVERAGE_RATIO as _ACCEPTANCE_MIN_SAMPLE_COVERAGE_RATIO,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_MIN_VALID_SAMPLES as _ACCEPTANCE_MIN_VALID_SAMPLES,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_SDK_BASE_EVENTS as _ACCEPTANCE_SDK_BASE_EVENTS,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ACCEPTANCE_SDK_MOTION_EVENTS as _ACCEPTANCE_SDK_MOTION_EVENTS,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _ALIGNMENT_RULE as _ALIGNMENT_RULE,  # noqa: PLC0414
)

# GLM 修复新增符号（evaluation 实现）：按旧路径继续转发同一对象。
from src.real.r1d.diagnostics.evaluation import (
    _CONTINUOUS_TARGET_MIN_PEAK_RATIO as _CONTINUOUS_TARGET_MIN_PEAK_RATIO,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _JOINT_TRACKING_MIN_PAIR_COVERAGE_RATIO as _JOINT_TRACKING_MIN_PAIR_COVERAGE_RATIO,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _JOINT_TRACKING_MIN_SEND_COVERAGE_RATIO as _JOINT_TRACKING_MIN_SEND_COVERAGE_RATIO,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _JOINT_TRACKING_TARGET_REACHED_RATIO as _JOINT_TRACKING_TARGET_REACHED_RATIO,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _JOINT_TRACKING_WAVEFORM_CONTINUOUS as _JOINT_TRACKING_WAVEFORM_CONTINUOUS,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _JOINT_TRACKING_WAVEFORM_RAMP as _JOINT_TRACKING_WAVEFORM_RAMP,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _LATENCY_FEEDBACK_SCOPE as _LATENCY_FEEDBACK_SCOPE,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _LATENCY_SOFTWARE_SCOPE as _LATENCY_SOFTWARE_SCOPE,  # noqa: PLC0414
)

# C1 修复新增符号的同对象转发（实现模块 src.real.r1d.diagnostics.evaluation → 旧路径 facade）。
from src.real.r1d.diagnostics.evaluation import (
    _MOTION_EVIDENCE_MIN_RESPONSE_RATIO as _MOTION_EVIDENCE_MIN_RESPONSE_RATIO,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _PUBLISH_INTERVAL_OVERRUN_RATIO as _PUBLISH_INTERVAL_OVERRUN_RATIO,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _PUBLISH_INTERVAL_TOLERANCE_S as _PUBLISH_INTERVAL_TOLERANCE_S,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _R1D_ARM_JOINT_COUNT as _R1D_ARM_JOINT_COUNT,  # noqa: PLC0414
)

# B2 审查修复（M1）新增的联合判定纯函数：逐符号转发到同一对象（is 语义）。
from src.real.r1d.diagnostics.evaluation import (
    ACCEPTANCE_REQUIRED_THRESHOLDS as ACCEPTANCE_REQUIRED_THRESHOLDS,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    DiagnosticConfigView as DiagnosticConfigView,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    DiagnosticEvaluation as DiagnosticEvaluation,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    DiagnosticRecords as DiagnosticRecords,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_motion_required_events as _acceptance_motion_required_events,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_motion_response as _acceptance_motion_response,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_position_check as _acceptance_position_check,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_position_reasons as _acceptance_position_reasons,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_sample_check as _acceptance_sample_check,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_sdk_check as _acceptance_sdk_check,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_stop_metrics as _acceptance_stop_metrics,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_stop_reasons as _acceptance_stop_reasons,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_threshold_check as _acceptance_threshold_check,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_tracking_metrics as _acceptance_tracking_metrics,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_tracking_reasons as _acceptance_tracking_reasons,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _acceptance_valid_sample_rows as _acceptance_valid_sample_rows,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _apply_threshold_verdicts as _apply_threshold_verdicts,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _build_joint_tracking_evidence as _build_joint_tracking_evidence,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _evaluate_continuous_joint_window as _evaluate_continuous_joint_window,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _evaluate_joint_phase as _evaluate_joint_phase,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _joint_ramp_phases as _joint_ramp_phases,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _joint_tracking_total_duration as _joint_tracking_total_duration,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _JointRampPhase as _JointRampPhase,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _motion_response_reason as _motion_response_reason,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _pair_feedback_frames as _pair_feedback_frames,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _pair_phase_feedback as _pair_phase_feedback,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _phase_response_ratio as _phase_response_ratio,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _publish_interval_reasons as _publish_interval_reasons,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _stop_metrics as _stop_metrics,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    _tracking_error_metrics as _tracking_error_metrics,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    compute_publish_interval_metrics as compute_publish_interval_metrics,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    compute_tracking_error_metrics as compute_tracking_error_metrics,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    evaluate_acceptance as evaluate_acceptance,  # noqa: PLC0414
)
from src.real.r1d.diagnostics.evaluation import (
    evaluate_diagnostic as evaluate_diagnostic,  # noqa: PLC0414
)
