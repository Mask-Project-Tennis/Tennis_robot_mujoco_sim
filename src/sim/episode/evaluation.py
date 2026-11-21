# ruff: noqa: PLC0414
"""评价/恢复段兼容入口（facade，仅同名重导出）。

E1 拆分（S3）后，原 ``src.sim.episode.evaluation`` 的实现已按关注点迁移：

- :mod:`src.sim.episode.assessment.records`：冻结记录类型
  （``RecoveryOutcome`` / ``ContactEvidence`` / ``EvaluationEvidence``）；
- :mod:`src.sim.episode.assessment.scoring`：纯评分与协议门禁
  （``contact_success`` / ``evaluate_evidence`` / ``evaluate_unreachable``
  以及历史私有 helper）；
- :mod:`src.sim.episode.assessment.evidence`：证据采集
  ``capture_evaluation_evidence`` 与组合入口 ``evaluate_episode``
  （一次采集 + 一次评分）；
- :mod:`src.sim.episode.assessment.recovery`：恢复保持段
  ``_hold_control`` / ``run_recovery_hold``（历史 logger 名
  ``src.sim.episode.evaluation`` 在该模块）。

本模块只做同名对象重导出：每个名字与实现模块中的对象 ``is`` 相同、
``__module__`` 指向实现模块，不定义任何 wrapper/常量，也不重新实现逻辑。
旧调用方与测试继续从本路径导入（包括历史私有 helper）；logger 与实现模块
共用同一底层 ``logging.Logger``，因此既有 ``caplog`` 日志契约不变。

导出面严格等于父 ``evaluation.py`` 的模块级名字集合（25 名 + 自
``evaluation_protocol`` 传入的 ``EvaluationProtocol``）。S3 新增的
``capture_evaluation_evidence`` / ``evaluate_evidence`` /
``ContactEvidence`` / ``EvaluationEvidence`` 不属于旧路径兼容面，只在
``assessment.*`` 实现模块提供，facade 不转发（避免扩大旧入口的公开面）。

注意：导入本模块会因 ``recovery`` 依赖而加载 ``mujoco``（力矩模式前馈需要
``mj_rne``），与父 ``evaluation.py`` 顶层 ``import mujoco`` 的副作用等级一致。
"""

from __future__ import annotations

from src.sim.episode.assessment.evidence import evaluate_episode as evaluate_episode
from src.sim.episode.assessment.records import RecoveryOutcome as RecoveryOutcome
from src.sim.episode.assessment.recovery import _hold_control as _hold_control
from src.sim.episode.assessment.recovery import logger as logger
from src.sim.episode.assessment.recovery import (
    run_recovery_hold as run_recovery_hold,
)
from src.sim.episode.assessment.scoring import (
    _CONTACT_FLOAT_FIELDS as _CONTACT_FLOAT_FIELDS,
)
from src.sim.episode.assessment.scoring import (
    _NUMERICAL_FAILURE_SOURCE_ORDER as _NUMERICAL_FAILURE_SOURCE_ORDER,
)
from src.sim.episode.assessment.scoring import EVALUATION_SCHEMA as EVALUATION_SCHEMA
from src.sim.episode.assessment.scoring import INDEX_CONVENTION as INDEX_CONVENTION
from src.sim.episode.assessment.scoring import (
    _as_float_array as _as_float_array,
)
from src.sim.episode.assessment.scoring import (
    _contact_events_have_nonfinite as _contact_events_have_nonfinite,
)
from src.sim.episode.assessment.scoring import (
    _event_field as _event_field,
)
from src.sim.episode.assessment.scoring import (
    _finite_or_none as _finite_or_none,
)
from src.sim.episode.assessment.scoring import (
    _history_has_nonfinite as _history_has_nonfinite,
)
from src.sim.episode.assessment.scoring import (
    _last_window_qdot as _last_window_qdot,
)
from src.sim.episode.assessment.scoring import (
    _native_run_metric_bool as _native_run_metric_bool,
)
from src.sim.episode.assessment.scoring import (
    _native_run_metric_int as _native_run_metric_int,
)
from src.sim.episode.assessment.scoring import (
    _native_run_metric_str as _native_run_metric_str,
)
from src.sim.episode.assessment.scoring import (
    _provided_distance as _provided_distance,
)
from src.sim.episode.assessment.scoring import (
    _require_evaluation_protocol as _require_evaluation_protocol,
)
from src.sim.episode.assessment.scoring import (
    _validate_evaluation_inputs as _validate_evaluation_inputs,
)
from src.sim.episode.assessment.scoring import (
    _validate_history_shapes as _validate_history_shapes,
)
from src.sim.episode.assessment.scoring import (
    _validate_run_metrics as _validate_run_metrics,
)
from src.sim.episode.assessment.scoring import contact_success as contact_success
from src.sim.episode.assessment.scoring import (
    evaluate_unreachable as evaluate_unreachable,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol as EvaluationProtocol
