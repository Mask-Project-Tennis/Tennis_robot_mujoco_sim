"""S2a 纯评分层测试：``episode.assessment.scoring`` 与父提交逐字段等价。

自包含：运行时不读取 ``.workflow/``、不 import 父 checkout、不依赖机器
绝对路径。父提交（7426776）的评价输出以字面量内嵌在本文件
``_PARENT_OUTPUTS``（由 s0 golden 导出）；输入数组按父生成脚本的确定性
公式在本文件重建，开发期已核对与 golden 输入逐位一致。

覆盖：

* ``evaluate_evidence`` 六个 fixture 全字段与父相等（含 19 键输出键集）；
* ``contact_success`` 独立结果与父 contact 子字典相等，及原因优先级/索引约定；
* ``evaluate_unreachable`` 两个 fixture 与父相等，且保留 contact 7 键 /
  settle 3 键 / ``run_metrics`` 为空 dict 的父形状不对称；
* 协议事实（schema、索引约定、默认 dict/hash）冻结；
* 无活跃环境：子进程阻断 MuJoCo/阶段实现 import 仍可导入并评分；
* 空/短/缺失 optional history 与早期失败的消息逐字契约；
* 严格 JSON：NaN/Inf 输入输出 ``json.dumps(allow_nan=False)`` 成功；
* 评分不修改证据数组、不保留 ndarray 引用。
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.assessment.scoring import (
    EVALUATION_SCHEMA,
    INDEX_CONVENTION,
    contact_success,
    evaluate_evidence,
    evaluate_unreachable,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol

NQ = 7
NU = 7
DT = 0.005
REPO_ROOT = Path(__file__).resolve().parents[1]

# 父提交（7426776）逐 fixture 输出：JSON 字面量（NaN/Inf 已由父实现归一为
# None，因此可直接以 Python 字面量内嵌；浮点 repr 逐位往返）。
_PARENT_OUTPUTS: dict[str, dict[str, object]] = {'eval_main_safety_stop': {'contact': {'contact_completed_step': 9,
                                       'contact_completed_time_s': 0.045,
                                       'contact_distance_m': 0.0,
                                       'contact_step': 8,
                                       'contact_success': True,
                                       'contact_time_s': 0.04,
                                       'face_speed_m_s': 1.5,
                                       'hit_type': 'active',
                                       'other_geom_name': 'racket_face',
                                       'reason': 'ok',
                                       'surface_kind': 'face'},
                           'contact_success': True,
                           'evaluated_steps': 12,
                           'evidence_issues': [],
                           'failure_reason': 'safety_filter_stop_after_contact',
                           'index_convention': {'completed_step': 'one_based_count',
                                                'event_step': 'zero_based_post_step',
                                                'post_contact_steps': 'executed_minus_contact_completed'},
                           'metrics': {'control_effort_integral_n2m2s': None,
                                       'max_qdot_rad_s': 0.012,
                                       'max_tcp_speed_m_s': 0.012,
                                       'min_joint_margin_rad': 1.89,
                                       'wall_time_s': None},
                           'min_post_contact_steps': 4,
                           'post_contact_steps': 3,
                           'protocol_hash': '22b798e611533c8ac03f90dc029e5434fac55001392b8662bfeb02cbcdad68b4',
                           'protocol_version': 'v1',
                           'recovery': {'end_step': 12,
                                        'failed': True,
                                        'failure_reason': 'main_stop_unsafe',
                                        'numerical_failure': False,
                                        'safety_stop_reason': None,
                                        'start_step': 12,
                                        'steps': 0},
                           'run_metrics': {'mpc_done': False,
                                           'safe_steps': 10,
                                           'stop_reason': 'unsafe',
                                           'total_steps': 12,
                                           'unsafe': True},
                           'safe_complete_success': False,
                           'safety': {'forbidden_contact': False,
                                      'last_stop_reason': 'tcp_speed',
                                      'numerical_failure': False,
                                      'numerical_failure_sources': [],
                                      'recovery_failed': True,
                                      'recovery_failure_reason': 'main_stop_unsafe',
                                      'stop_after_contact': True,
                                      'stop_before_contact': False,
                                      'stop_reason': 'unsafe',
                                      'unsafe_stop': True},
                           'schema': 'r1d_tuning_evaluation_v2',
                           'settle': {'ok': True,
                                      'qdot_limit_rad_s': 0.5,
                                      'qdot_ok': True,
                                      'qdot_ratio_limit': 0.1,
                                      'tcp_limit_m_s': 0.1,
                                      'tcp_ok': True,
                                      'window_steps': 4},
                           'status': 'failed',
                           'total_steps': 24},
 'eval_no_contact': {'contact': {'contact_completed_step': None,
                                 'contact_completed_time_s': None,
                                 'contact_distance_m': None,
                                 'contact_step': -1,
                                 'contact_success': False,
                                 'contact_time_s': 0.0,
                                 'face_speed_m_s': 0.0,
                                 'hit_type': 'miss',
                                 'other_geom_name': '',
                                 'reason': 'no_physical_contact',
                                 'surface_kind': ''},
                     'contact_success': False,
                     'evaluated_steps': 24,
                     'evidence_issues': [],
                     'failure_reason': 'no_qualified_contact:no_physical_contact',
                     'index_convention': {'completed_step': 'one_based_count',
                                          'event_step': 'zero_based_post_step',
                                          'post_contact_steps': 'executed_minus_contact_completed'},
                     'metrics': {'control_effort_integral_n2m2s': 0.0017171000000000003,
                                 'max_qdot_rad_s': 0.012,
                                 'max_tcp_speed_m_s': 0.024,
                                 'min_joint_margin_rad': 1.89,
                                 'wall_time_s': None},
                     'min_post_contact_steps': 4,
                     'post_contact_steps': 0,
                     'protocol_hash': '22b798e611533c8ac03f90dc029e5434fac55001392b8662bfeb02cbcdad68b4',
                     'protocol_version': 'v1',
                     'recovery': {'end_step': 24,
                                  'failed': False,
                                  'failure_reason': None,
                                  'numerical_failure': False,
                                  'safety_stop_reason': None,
                                  'start_step': 24,
                                  'steps': 0},
                     'run_metrics': {'mpc_done': True,
                                     'safe_steps': 24,
                                     'stop_reason': 'mpc_done',
                                     'total_steps': 24,
                                     'unsafe': False},
                     'safe_complete_success': False,
                     'safety': {'forbidden_contact': False,
                                'last_stop_reason': None,
                                'numerical_failure': False,
                                'numerical_failure_sources': [],
                                'recovery_failed': False,
                                'recovery_failure_reason': None,
                                'stop_after_contact': False,
                                'stop_before_contact': False,
                                'stop_reason': 'mpc_done',
                                'unsafe_stop': False},
                     'schema': 'r1d_tuning_evaluation_v2',
                     'settle': {'ok': True,
                                'qdot_limit_rad_s': 0.5,
                                'qdot_ok': True,
                                'qdot_ratio_limit': 0.1,
                                'tcp_limit_m_s': 0.1,
                                'tcp_ok': True,
                                'window_steps': 4},
                     'status': 'ok',
                     'total_steps': 24},
 'eval_nonfinite_tau_overflow': {'contact': {'contact_completed_step': 9,
                                             'contact_completed_time_s': 0.045,
                                             'contact_distance_m': 0.0,
                                             'contact_step': 8,
                                             'contact_success': True,
                                             'contact_time_s': 0.04,
                                             'face_speed_m_s': 1.5,
                                             'hit_type': 'active',
                                             'other_geom_name': 'racket_face',
                                             'reason': 'ok',
                                             'surface_kind': 'face'},
                                 'contact_success': True,
                                 'evaluated_steps': 24,
                                 'evidence_issues': [],
                                 'failure_reason': 'numerical_failure',
                                 'index_convention': {'completed_step': 'one_based_count',
                                                      'event_step': 'zero_based_post_step',
                                                      'post_contact_steps': 'executed_minus_contact_completed'},
                                 'metrics': {'control_effort_integral_n2m2s': None,
                                             'max_qdot_rad_s': 0.012,
                                             'max_tcp_speed_m_s': 0.024,
                                             'min_joint_margin_rad': 1.89,
                                             'wall_time_s': None},
                                 'min_post_contact_steps': 4,
                                 'post_contact_steps': 15,
                                 'protocol_hash': '22b798e611533c8ac03f90dc029e5434fac55001392b8662bfeb02cbcdad68b4',
                                 'protocol_version': 'v1',
                                 'recovery': {'end_step': 24,
                                              'failed': False,
                                              'failure_reason': None,
                                              'numerical_failure': False,
                                              'safety_stop_reason': None,
                                              'start_step': 24,
                                              'steps': 0},
                                 'run_metrics': {'mpc_done': True,
                                                 'safe_steps': 24,
                                                 'stop_reason': 'mpc_done',
                                                 'total_steps': 24,
                                                 'unsafe': False},
                                 'safe_complete_success': False,
                                 'safety': {'forbidden_contact': False,
                                            'last_stop_reason': None,
                                            'numerical_failure': True,
                                            'numerical_failure_sources': ['metrics'],
                                            'recovery_failed': False,
                                            'recovery_failure_reason': None,
                                            'stop_after_contact': False,
                                            'stop_before_contact': False,
                                            'stop_reason': 'mpc_done',
                                            'unsafe_stop': False},
                                 'schema': 'r1d_tuning_evaluation_v2',
                                 'settle': {'ok': True,
                                            'qdot_limit_rad_s': 0.5,
                                            'qdot_ok': True,
                                            'qdot_ratio_limit': 0.1,
                                            'tcp_limit_m_s': 0.1,
                                            'tcp_ok': True,
                                            'window_steps': 4},
                                 'status': 'failed',
                                 'total_steps': 24},
 'eval_nonfinite_tcp_nan': {'contact': {'contact_completed_step': 9,
                                        'contact_completed_time_s': 0.045,
                                        'contact_distance_m': 0.0,
                                        'contact_step': 8,
                                        'contact_success': True,
                                        'contact_time_s': 0.04,
                                        'face_speed_m_s': 1.5,
                                        'hit_type': 'active',
                                        'other_geom_name': 'racket_face',
                                        'reason': 'ok',
                                        'surface_kind': 'face'},
                            'contact_success': True,
                            'evaluated_steps': 24,
                            'evidence_issues': [],
                            'failure_reason': 'numerical_failure',
                            'index_convention': {'completed_step': 'one_based_count',
                                                 'event_step': 'zero_based_post_step',
                                                 'post_contact_steps': 'executed_minus_contact_completed'},
                            'metrics': {'control_effort_integral_n2m2s': 0.0017171000000000003,
                                        'max_qdot_rad_s': 0.012,
                                        'max_tcp_speed_m_s': None,
                                        'min_joint_margin_rad': 1.89,
                                        'wall_time_s': None},
                            'min_post_contact_steps': 4,
                            'post_contact_steps': 15,
                            'protocol_hash': '22b798e611533c8ac03f90dc029e5434fac55001392b8662bfeb02cbcdad68b4',
                            'protocol_version': 'v1',
                            'recovery': {'end_step': 24,
                                         'failed': False,
                                         'failure_reason': None,
                                         'numerical_failure': False,
                                         'safety_stop_reason': None,
                                         'start_step': 24,
                                         'steps': 0},
                            'run_metrics': {'mpc_done': True,
                                            'safe_steps': 24,
                                            'stop_reason': 'mpc_done',
                                            'total_steps': 24,
                                            'unsafe': False},
                            'safe_complete_success': False,
                            'safety': {'forbidden_contact': False,
                                       'last_stop_reason': None,
                                       'numerical_failure': True,
                                       'numerical_failure_sources': ['tcp_speed_history',
                                                                     'metrics'],
                                       'recovery_failed': False,
                                       'recovery_failure_reason': None,
                                       'stop_after_contact': False,
                                       'stop_before_contact': False,
                                       'stop_reason': 'mpc_done',
                                       'unsafe_stop': False},
                            'schema': 'r1d_tuning_evaluation_v2',
                            'settle': {'ok': False,
                                       'qdot_limit_rad_s': 0.5,
                                       'qdot_ok': True,
                                       'qdot_ratio_limit': 0.1,
                                       'tcp_limit_m_s': 0.1,
                                       'tcp_ok': False,
                                       'window_steps': 4},
                            'status': 'failed',
                            'total_steps': 24},
 'eval_success_full': {'contact': {'contact_completed_step': 9,
                                   'contact_completed_time_s': 0.045,
                                   'contact_distance_m': 0.0,
                                   'contact_step': 8,
                                   'contact_success': True,
                                   'contact_time_s': 0.04,
                                   'face_speed_m_s': 1.5,
                                   'hit_type': 'active',
                                   'other_geom_name': 'racket_face',
                                   'reason': 'ok',
                                   'surface_kind': 'face'},
                       'contact_success': True,
                       'evaluated_steps': 24,
                       'evidence_issues': [],
                       'failure_reason': None,
                       'index_convention': {'completed_step': 'one_based_count',
                                            'event_step': 'zero_based_post_step',
                                            'post_contact_steps': 'executed_minus_contact_completed'},
                       'metrics': {'control_effort_integral_n2m2s': 0.0017171000000000003,
                                   'max_qdot_rad_s': 0.012,
                                   'max_tcp_speed_m_s': 0.024,
                                   'min_joint_margin_rad': 1.89,
                                   'wall_time_s': 1.25},
                       'min_post_contact_steps': 4,
                       'post_contact_steps': 15,
                       'protocol_hash': '22b798e611533c8ac03f90dc029e5434fac55001392b8662bfeb02cbcdad68b4',
                       'protocol_version': 'v1',
                       'recovery': {'end_step': 24,
                                    'failed': False,
                                    'failure_reason': None,
                                    'numerical_failure': False,
                                    'safety_stop_reason': None,
                                    'start_step': 24,
                                    'steps': 0},
                       'run_metrics': {'mpc_done': True,
                                       'safe_steps': 24,
                                       'stop_reason': 'mpc_done',
                                       'total_steps': 24,
                                       'unsafe': False},
                       'safe_complete_success': True,
                       'safety': {'forbidden_contact': False,
                                  'last_stop_reason': None,
                                  'numerical_failure': False,
                                  'numerical_failure_sources': [],
                                  'recovery_failed': False,
                                  'recovery_failure_reason': None,
                                  'stop_after_contact': False,
                                  'stop_before_contact': False,
                                  'stop_reason': 'mpc_done',
                                  'unsafe_stop': False},
                       'schema': 'r1d_tuning_evaluation_v2',
                       'settle': {'ok': True,
                                  'qdot_limit_rad_s': 0.5,
                                  'qdot_ok': True,
                                  'qdot_ratio_limit': 0.1,
                                  'tcp_limit_m_s': 0.1,
                                  'tcp_ok': True,
                                  'window_steps': 4},
                       'status': 'ok',
                       'total_steps': 24},
 'protocol_facts_missing_mpc_done': {'contact': {'contact_completed_step': 3,
                                                 'contact_completed_time_s': 0.015,
                                                 'contact_distance_m': 0.0,
                                                 'contact_step': 2,
                                                 'contact_success': True,
                                                 'contact_time_s': 0.01,
                                                 'face_speed_m_s': 1.5,
                                                 'hit_type': 'active',
                                                 'other_geom_name': 'racket_face',
                                                 'reason': 'ok',
                                                 'surface_kind': 'face'},
                                     'contact_success': True,
                                     'evaluated_steps': 8,
                                     'evidence_issues': [],
                                     'failure_reason': None,
                                     'index_convention': {'completed_step': 'one_based_count',
                                                          'event_step': 'zero_based_post_step',
                                                          'post_contact_steps': 'executed_minus_contact_completed'},
                                     'metrics': {'control_effort_integral_n2m2s': 0.0007777000000000001,
                                                 'max_qdot_rad_s': 0.012,
                                                 'max_tcp_speed_m_s': 0.008,
                                                 'min_joint_margin_rad': 1.89,
                                                 'wall_time_s': None},
                                     'min_post_contact_steps': 0,
                                     'post_contact_steps': 5,
                                     'protocol_hash': '91b568f44e21feb99f8c97bc1019a21f47ac3c67a9a1173b57978df7b6ef0060',
                                     'protocol_version': 'v1',
                                     'recovery': {'end_step': 8,
                                                  'failed': False,
                                                  'failure_reason': None,
                                                  'numerical_failure': False,
                                                  'safety_stop_reason': None,
                                                  'start_step': 8,
                                                  'steps': 0},
                                     'run_metrics': {'mpc_done': None,
                                                     'safe_steps': 8,
                                                     'stop_reason': 'mpc_done',
                                                     'total_steps': 8,
                                                     'unsafe': False},
                                     'safe_complete_success': True,
                                     'safety': {'forbidden_contact': False,
                                                'last_stop_reason': None,
                                                'numerical_failure': False,
                                                'numerical_failure_sources': [],
                                                'recovery_failed': False,
                                                'recovery_failure_reason': None,
                                                'stop_after_contact': False,
                                                'stop_before_contact': False,
                                                'stop_reason': 'mpc_done',
                                                'unsafe_stop': False},
                                     'schema': 'r1d_tuning_evaluation_v2',
                                     'settle': {'ok': True,
                                                'qdot_limit_rad_s': 0.5,
                                                'qdot_ok': True,
                                                'qdot_ratio_limit': 0.1,
                                                'tcp_limit_m_s': 0.1,
                                                'tcp_ok': True,
                                                'window_steps': 1},
                                     'status': 'ok',
                                     'total_steps': 8},
 'unreachable_custom': {'contact': {'contact_completed_step': None,
                                    'contact_completed_time_s': None,
                                    'contact_distance_m': None,
                                    'contact_step': -1,
                                    'contact_success': False,
                                    'contact_time_s': 0.0,
                                    'reason': 'no_hit_window'},
                        'contact_success': False,
                        'evaluated_steps': 0,
                        'evidence_issues': [],
                        'failure_reason': 'no_hit_window',
                        'index_convention': {'completed_step': 'one_based_count',
                                             'event_step': 'zero_based_post_step',
                                             'post_contact_steps': 'executed_minus_contact_completed'},
                        'metrics': {'control_effort_integral_n2m2s': None,
                                    'max_qdot_rad_s': 0.0,
                                    'max_tcp_speed_m_s': None,
                                    'min_joint_margin_rad': None,
                                    'wall_time_s': None},
                        'min_post_contact_steps': 100,
                        'post_contact_steps': 0,
                        'protocol_hash': '1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a',
                        'protocol_version': 'v1',
                        'recovery': {'end_step': 0,
                                     'failed': True,
                                     'failure_reason': 'no_hit_window',
                                     'numerical_failure': False,
                                     'safety_stop_reason': None,
                                     'start_step': 0,
                                     'steps': 0},
                        'run_metrics': {},
                        'safe_complete_success': False,
                        'safety': {'forbidden_contact': False,
                                   'last_stop_reason': None,
                                   'numerical_failure': False,
                                   'numerical_failure_sources': [],
                                   'recovery_failed': True,
                                   'recovery_failure_reason': 'no_hit_window',
                                   'stop_after_contact': False,
                                   'stop_before_contact': False,
                                   'stop_reason': 'no_hit_window',
                                   'unsafe_stop': False},
                        'schema': 'r1d_tuning_evaluation_v2',
                        'settle': {'ok': False, 'qdot_ok': False, 'tcp_ok': False},
                        'status': 'failed',
                        'total_steps': 500},
 'unreachable_default': {'contact': {'contact_completed_step': None,
                                     'contact_completed_time_s': None,
                                     'contact_distance_m': None,
                                     'contact_step': -1,
                                     'contact_success': False,
                                     'contact_time_s': 0.0,
                                     'reason': 'ball_unreachable'},
                         'contact_success': False,
                         'evaluated_steps': 0,
                         'evidence_issues': [],
                         'failure_reason': 'ball_unreachable',
                         'index_convention': {'completed_step': 'one_based_count',
                                              'event_step': 'zero_based_post_step',
                                              'post_contact_steps': 'executed_minus_contact_completed'},
                         'metrics': {'control_effort_integral_n2m2s': None,
                                     'max_qdot_rad_s': 0.0,
                                     'max_tcp_speed_m_s': None,
                                     'min_joint_margin_rad': None,
                                     'wall_time_s': None},
                         'min_post_contact_steps': 100,
                         'post_contact_steps': 0,
                         'protocol_hash': '1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a',
                         'protocol_version': 'v1',
                         'recovery': {'end_step': 0,
                                      'failed': True,
                                      'failure_reason': 'ball_unreachable',
                                      'numerical_failure': False,
                                      'safety_stop_reason': None,
                                      'start_step': 0,
                                      'steps': 0},
                         'run_metrics': {},
                         'safe_complete_success': False,
                         'safety': {'forbidden_contact': False,
                                    'last_stop_reason': None,
                                    'numerical_failure': False,
                                    'numerical_failure_sources': [],
                                    'recovery_failed': True,
                                    'recovery_failure_reason': 'ball_unreachable',
                                    'stop_after_contact': False,
                                    'stop_before_contact': False,
                                    'stop_reason': 'ball_unreachable',
                                    'unsafe_stop': False},
                         'schema': 'r1d_tuning_evaluation_v2',
                         'settle': {'ok': False, 'qdot_ok': False, 'tcp_ok': False},
                         'status': 'failed',
                         'total_steps': 500}}

_DEFAULT_PROTOCOL_DICT: dict[str, Any] = {
    "protocol_version": "v1",
    "total_steps": 500,
    "min_post_contact_steps": 100,
    "contact_deadline_step": 400,
    "settle_window_steps": 20,
    "qdot_limit_rad_s": 0.5,
    "qdot_ratio_limit": 0.1,
    "tcp_limit_m_s": 0.1,
    "k_hit_remaining": 99,
    "timeout_s": 900.0,
    "contact_min_face_speed_m_s": 0.3,
    "recovery_hold": True,
    "legacy_post_hit_hold_steps": 20,
}
_DEFAULT_PROTOCOL_HASH = (
    "1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a"
)
_EXPECTED_INDEX_CONVENTION = {
    "event_step": "zero_based_post_step",
    "completed_step": "one_based_count",
    "post_contact_steps": "executed_minus_contact_completed",
}

_PROTOCOL_FULL: dict[str, Any] = {
    "total_steps": 24,
    "min_post_contact_steps": 4,
    "contact_deadline_step": 18,
    "settle_window_steps": 4,
}
_RUN_METRICS_FULL: dict[str, Any] = {
    "total_steps": 24,
    "safe_steps": 24,
    "mpc_done": True,
    "stop_reason": "mpc_done",
    "unsafe": False,
}
_RECOVERY_FULL = RecoveryOutcome(start_step=24, end_step=24, steps=0)

_EVAL_FIXTURES = (
    "eval_success_full",
    "eval_no_contact",
    "eval_main_safety_stop",
    "eval_nonfinite_tcp_nan",
    "eval_nonfinite_tau_overflow",
    "protocol_facts_missing_mpc_done",
)
_UNREACHABLE_CASES = {
    "unreachable_default": "ball_unreachable",
    "unreachable_custom": "no_hit_window",
}


# ---------------------------------------------------------------------------
# 确定性输入构造：复制 s0/generate_goldens.py 的等价精简版（纯 numpy）
# ---------------------------------------------------------------------------


def _protocol(**overrides: Any) -> EvaluationProtocol:
    """基于冻结默认值构造协议，只覆盖显式传入的字段。"""
    payload = EvaluationProtocol().to_dict()
    payload.update(overrides)
    return EvaluationProtocol.from_dict(payload)


def _q_limits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 fixture 统一使用的关节限位（±2.0 rad 与 qdot 10.0 rad/s）。"""
    return (
        np.full(NQ, -2.0, dtype=np.float64),
        np.full(NQ, 2.0, dtype=np.float64),
        np.full(NQ, 10.0, dtype=np.float64),
    )


def _build_history_arrays(n_steps: int) -> dict[str, np.ndarray]:
    """按父 generate_goldens.py 的公式构造确定性 history 数组。

    Args:
        n_steps: 已执行物理步数 N（X/球状态含初始帧，共 N+1 帧）。

    Returns:
        六类 history 数组（X/U/tau/tcp/ball_pos/ball_vel）。
    """
    frames = n_steps + 1
    x_history = np.zeros((frames, 2 * NQ), dtype=np.float64)
    u_history = np.zeros((n_steps, NU), dtype=np.float64)
    tau_history = np.zeros((n_steps, NU), dtype=np.float64)
    tcp_history = np.zeros(n_steps, dtype=np.float64)
    ball_pos = np.zeros((frames, 3), dtype=np.float64)
    ball_vel = np.zeros((frames, 3), dtype=np.float64)
    for frame in range(frames):
        for joint in range(NQ):
            x_history[frame, joint] = 0.05 - 0.0005 * frame + 0.01 * joint
            x_history[frame, NQ + joint] = 0.002 * joint - 0.0001 * frame
        ball_pos[frame] = (
            0.6 + 0.01 * frame,
            0.15 + 0.001 * frame,
            0.9 - 0.002 * frame,
        )
        ball_vel[frame] = (-0.05, 0.02, -0.3)
    for step in range(n_steps):
        u_history[step] = 0.01 * step - 0.002 * np.arange(NU, dtype=np.float64)
        tau_history[step] = (
            0.05 - 0.001 * step + 0.002 * np.arange(NU, dtype=np.float64)
        )
        tcp_history[step] = 0.001 * (step + 1)
    return {
        "x": x_history,
        "u": u_history,
        "tau": tau_history,
        "tcp": tcp_history,
        "ball_pos": ball_pos,
        "ball_vel": ball_vel,
    }


def _histories(n_steps: int) -> dict[str, Any]:
    """构造 EvaluationEvidence 的六个 history 字段（含初始帧标记）。"""
    arrays = _build_history_arrays(n_steps)
    return {
        "history_includes_initial_state": True,
        "x_history": arrays["x"],
        "u_history": arrays["u"],
        "ball_pos_history": arrays["ball_pos"],
        "ball_vel_history": arrays["ball_vel"],
        "tcp_speed_history": arrays["tcp"],
        "tau_history": arrays["tau"],
    }


def _contact_event(
    step: int,
    *,
    face_speed: float = 1.5,
    physical: bool = True,
    distance: float | None = 0.0,
    surface: str = "face",
    other_geom: str = "racket_face",
    hit_type: str = "active",
) -> ContactEvidence:
    """按父 fixture 的字段规则构造单个接触证据。"""
    return ContactEvidence(
        step=step,
        time_s=step * DT,
        ball_geom_name="ball_geom",
        other_geom_name=other_geom,
        surface_kind=surface,
        distance_m=None if distance is None else float(distance),
        face_speed_m_s=float(face_speed),
        physical_contact=physical,
        hit_type=hit_type,
    )


def _success_contact_events(contact_step: int) -> tuple[ContactEvidence, ...]:
    """父 fixture 的三事件序列：接近、合格拍面、同帧低速拍面。"""
    return (
        _contact_event(
            max(0, contact_step - 3),
            face_speed=0.0,
            physical=False,
            distance=0.35,
            hit_type="miss",
        ),
        _contact_event(contact_step, face_speed=1.5),
        _contact_event(contact_step, face_speed=0.25, distance=0.01),
    )


def _make_evidence(
    *,
    n_steps: int = 24,
    contact_events: Sequence[ContactEvidence] = (),
    run_metrics: Mapping[str, Any] | None = None,
    last_stop_reason: str | None = None,
    recovery: RecoveryOutcome | None = None,
    wall_time_s: float | None = None,
    tcp_nan: bool = False,
    tau_overflow: bool = False,
    histories: dict[str, Any] | None = None,
    dt: float = DT,
) -> EvaluationEvidence:
    """构造 EvaluationEvidence；可注入 NaN/Inf 与自定义 history 形状。"""
    fields = dict(_histories(n_steps) if histories is None else histories)
    if tcp_nan:
        tcp_values = np.array(fields["tcp_speed_history"], dtype=np.float64, copy=True)
        tcp_values[3] = np.nan
        fields["tcp_speed_history"] = tcp_values
    if tau_overflow:
        tau_values = np.array(fields["tau_history"], dtype=np.float64, copy=True)
        tau_values[...] = 1e200
        fields["tau_history"] = tau_values
    if run_metrics is None:
        run_metrics = {
            "total_steps": n_steps,
            "safe_steps": n_steps,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        }
    if recovery is None:
        recovery = RecoveryOutcome(start_step=n_steps, end_step=n_steps, steps=0)
    q_lower, q_upper, qdot_max = _q_limits()
    return EvaluationEvidence(
        nq=NQ,
        nu=NU,
        dt=dt,
        contact_events=tuple(contact_events),
        q_lower=q_lower,
        q_upper=q_upper,
        qdot_max=qdot_max,
        run_metrics=dict(run_metrics),
        last_stop_reason=last_stop_reason,
        recovery=recovery,
        wall_time_s=wall_time_s,
        **fields,
    )


def _parent_cases() -> dict[str, dict[str, Any]]:
    """父评价 fixture 的输入参数（与 s0/generate_goldens.py 逐项一致）。"""
    return {
        "eval_success_full": {
            "output_key": "eval_success_full",
            "n_steps": 24,
            "protocol": dict(_PROTOCOL_FULL),
            "contact_events": _success_contact_events(8),
            "run_metrics": dict(_RUN_METRICS_FULL),
            "last_stop_reason": None,
            "recovery": _RECOVERY_FULL,
            "wall_time_s": 1.25,
        },
        "eval_no_contact": {
            "output_key": "eval_no_contact",
            "n_steps": 24,
            "protocol": dict(_PROTOCOL_FULL),
            "contact_events": (
                _contact_event(
                    5, face_speed=0.0, physical=False, distance=0.35, hit_type="miss"
                ),
            ),
            "run_metrics": dict(_RUN_METRICS_FULL),
            "last_stop_reason": None,
            "recovery": _RECOVERY_FULL,
            "wall_time_s": None,
        },
        "eval_main_safety_stop": {
            "output_key": "eval_main_safety_stop",
            "n_steps": 12,
            "protocol": dict(_PROTOCOL_FULL),
            "contact_events": _success_contact_events(8),
            "run_metrics": {
                "total_steps": 12,
                "safe_steps": 10,
                "mpc_done": False,
                "stop_reason": "unsafe",
                "unsafe": True,
            },
            "last_stop_reason": "tcp_speed",
            "recovery": RecoveryOutcome(
                start_step=12,
                end_step=12,
                steps=0,
                failed=True,
                failure_reason="main_stop_unsafe",
            ),
            "wall_time_s": None,
        },
        "eval_nonfinite_tcp_nan": {
            "output_key": "eval_nonfinite_tcp_nan",
            "n_steps": 24,
            "protocol": dict(_PROTOCOL_FULL),
            "contact_events": _success_contact_events(8),
            "run_metrics": dict(_RUN_METRICS_FULL),
            "last_stop_reason": None,
            "recovery": _RECOVERY_FULL,
            "wall_time_s": None,
            "tcp_nan": True,
        },
        "eval_nonfinite_tau_overflow": {
            "output_key": "eval_nonfinite_tau_overflow",
            "n_steps": 24,
            "protocol": dict(_PROTOCOL_FULL),
            "contact_events": _success_contact_events(8),
            "run_metrics": dict(_RUN_METRICS_FULL),
            "last_stop_reason": None,
            "recovery": _RECOVERY_FULL,
            "wall_time_s": None,
            "tau_overflow": True,
        },
        "protocol_facts_missing_mpc_done": {
            "output_key": "protocol_facts_missing_mpc_done",
            "n_steps": 8,
            "protocol": {
                "total_steps": 8,
                "min_post_contact_steps": 0,
                "contact_deadline_step": 8,
                "settle_window_steps": 1,
            },
            "contact_events": _success_contact_events(2),
            "run_metrics": {
                "total_steps": 8,
                "safe_steps": 8,
                "stop_reason": "mpc_done",
                "unsafe": False,
            },
            "last_stop_reason": None,
            "recovery": RecoveryOutcome(start_step=8, end_step=8, steps=0),
            "wall_time_s": None,
        },
    }


def _parent_fixture(
    name: str,
) -> tuple[EvaluationEvidence, EvaluationProtocol, dict[str, Any]]:
    """返回某个父 fixture 的 ``(证据, 协议, 父输出字面量)``。"""
    case = _parent_cases()[name]
    evidence = _make_evidence(
        n_steps=case["n_steps"],
        contact_events=case["contact_events"],
        run_metrics=case["run_metrics"],
        last_stop_reason=case["last_stop_reason"],
        recovery=case["recovery"],
        wall_time_s=case["wall_time_s"],
        tcp_nan=bool(case.get("tcp_nan", False)),
        tau_overflow=bool(case.get("tau_overflow", False)),
    )
    protocol = _protocol(**case["protocol"])
    return evidence, protocol, _PARENT_OUTPUTS[case["output_key"]]


def _run_metrics(**overrides: Any) -> dict[str, Any]:
    """基于成功 fixture 的主段指标构造覆盖字典。"""
    metrics = dict(_RUN_METRICS_FULL)
    metrics.update(overrides)
    return metrics


def _assert_strictly_equal(actual: Any, expected: Any, *, path: str = "root") -> None:
    """递归严格比较：键集/长度/类型精确，浮点逐位（区分 -0.0），NaN 按位置。"""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), (
            f"{path}: 期望 dict，收到 {type(actual).__name__}"
        )
        assert set(actual) == set(expected), (
            f"{path}: 键集合不一致 {set(actual) ^ set(expected)}"
        )
        for key in expected:
            _assert_strictly_equal(actual[key], expected[key], path=f"{path}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), (
            f"{path}: 期望 list，收到 {type(actual).__name__}"
        )
        assert len(actual) == len(expected), (
            f"{path}: 长度不一致 {len(actual)} != {len(expected)}"
        )
        for index, (left, right) in enumerate(zip(actual, expected)):
            _assert_strictly_equal(left, right, path=f"{path}[{index}]")
        return
    if isinstance(expected, float) and math.isnan(expected):
        assert isinstance(actual, float) and math.isnan(actual), (
            f"{path}: 期望 NaN，收到 {actual!r}"
        )
        return
    if isinstance(expected, float):
        assert isinstance(actual, float), (
            f"{path}: 期望 float，收到 {type(actual).__name__}"
        )
        assert actual.hex() == expected.hex(), (
            f"{path}: 浮点逐位不一致 {actual!r} != {expected!r}"
        )
        return
    assert type(actual) is type(expected), (
        f"{path}: 类型不一致 {type(actual).__name__} != {type(expected).__name__}"
    )
    assert actual == expected, f"{path}: 值不一致 {actual!r} != {expected!r}"


# ---------------------------------------------------------------------------
# 与父提交逐字段相等
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", _EVAL_FIXTURES)
def test_evaluate_evidence_matches_corrected_parent(name: str) -> None:
    """六个评价 fixture 的 19 键输出与父提交输出逐字段严格相等。"""
    evidence, protocol, expected = _parent_fixture(name)
    actual = evaluate_evidence(evidence, protocol)
    assert actual["schema"] == EVALUATION_SCHEMA
    assert actual["index_convention"] == _EXPECTED_INDEX_CONVENTION
    _assert_strictly_equal(actual, expected, path=name)
    json.dumps(actual, allow_nan=False, sort_keys=True)


@pytest.mark.parametrize("name", _EVAL_FIXTURES)
def test_contact_success_matches_parent_subdict(name: str) -> None:
    """contact_success 独立输出与父输出 contact 子字典一致（少完成时间键）。"""
    evidence, protocol, expected = _parent_fixture(name)
    expected_contact = dict(expected["contact"])
    # contact_completed_time_s 由 evaluate_evidence 在 contact_success 之后补入；
    # 直接调用 contact_success 的父行为同样只有 10 键。
    expected_contact.pop("contact_completed_time_s")
    actual = contact_success(evidence.contact_events, protocol)
    _assert_strictly_equal(actual, expected_contact, path=f"{name}.contact")


def test_evaluate_output_key_set_is_frozen() -> None:
    """evaluate_evidence 输出 19 键；contact/settle/metrics 子键集与父一致。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    output = evaluate_evidence(evidence, protocol)
    assert set(output) == {
        "schema",
        "index_convention",
        "protocol_version",
        "protocol_hash",
        "status",
        "safe_complete_success",
        "failure_reason",
        "contact_success",
        "contact",
        "post_contact_steps",
        "min_post_contact_steps",
        "evaluated_steps",
        "total_steps",
        "evidence_issues",
        "safety",
        "settle",
        "metrics",
        "recovery",
        "run_metrics",
    }
    assert set(output["contact"]) == {
        "contact_success",
        "contact_step",
        "contact_time_s",
        "contact_completed_step",
        "contact_completed_time_s",
        "face_speed_m_s",
        "surface_kind",
        "other_geom_name",
        "hit_type",
        "contact_distance_m",
        "reason",
    }
    assert set(output["safety"]) == {
        "unsafe_stop",
        "stop_reason",
        "stop_before_contact",
        "stop_after_contact",
        "recovery_failed",
        "recovery_failure_reason",
        "forbidden_contact",
        "numerical_failure",
        "numerical_failure_sources",
        "last_stop_reason",
    }
    assert set(output["settle"]) == {
        "ok",
        "qdot_ok",
        "tcp_ok",
        "window_steps",
        "qdot_limit_rad_s",
        "qdot_ratio_limit",
        "tcp_limit_m_s",
    }
    assert set(output["metrics"]) == {
        "min_joint_margin_rad",
        "max_qdot_rad_s",
        "max_tcp_speed_m_s",
        "control_effort_integral_n2m2s",
        "wall_time_s",
    }
    assert set(output["recovery"]) == {
        "start_step",
        "end_step",
        "steps",
        "failed",
        "failure_reason",
        "safety_stop_reason",
        "numerical_failure",
    }
    assert set(output["run_metrics"]) == {
        "total_steps",
        "safe_steps",
        "mpc_done",
        "stop_reason",
        "unsafe",
    }


@pytest.mark.parametrize("name", tuple(_UNREACHABLE_CASES))
def test_evaluate_unreachable_matches_corrected_parent(name: str) -> None:
    """球不可达早退的两个 fixture 与父输出逐字段严格相等。"""
    protocol = EvaluationProtocol()
    actual = evaluate_unreachable(protocol, reason=_UNREACHABLE_CASES[name])
    _assert_strictly_equal(actual, _PARENT_OUTPUTS[name], path=name)


def test_unreachable_preserves_parent_shape_asymmetry() -> None:
    """早退字典保留父形状：contact 7 键、settle 3 键、run_metrics 空 dict。"""
    output = evaluate_unreachable(EvaluationProtocol(), reason="ball_unreachable")
    assert set(output["contact"]) == {
        "contact_success",
        "contact_step",
        "contact_time_s",
        "contact_completed_step",
        "contact_completed_time_s",
        "contact_distance_m",
        "reason",
    }
    assert set(output["settle"]) == {"ok", "qdot_ok", "tcp_ok"}
    assert output["run_metrics"] == {}
    assert output["status"] == "failed"
    assert output["safe_complete_success"] is False
    assert output["failure_reason"] == "ball_unreachable"
    assert output["safety"]["recovery_failed"] is True
    json.dumps(output, allow_nan=False, sort_keys=True)


def test_protocol_facts_are_frozen() -> None:
    """schema、索引约定与默认协议 dict/hash 与父提交冻结值一致。"""
    protocol = EvaluationProtocol()
    assert EVALUATION_SCHEMA == "r1d_tuning_evaluation_v2"
    assert INDEX_CONVENTION == _EXPECTED_INDEX_CONVENTION
    assert protocol.to_dict() == _DEFAULT_PROTOCOL_DICT
    assert protocol.hash == _DEFAULT_PROTOCOL_HASH


# ---------------------------------------------------------------------------
# contact_success 原因优先级与索引约定
# ---------------------------------------------------------------------------


def test_contact_success_reason_priority_and_index_convention() -> None:
    """原因优先级、完成步一基计数与两种事件容器（dataclass/dict）行为。"""
    protocol = _protocol(
        total_steps=500, min_post_contact_steps=100, contact_deadline_step=400
    )
    # deadline 比较完成步：事件 step=399 → completed=400 合格。
    ok = contact_success([_contact_event(399)], protocol)
    assert ok["contact_success"] is True
    assert ok["contact_step"] == 399
    assert ok["contact_completed_step"] == 400
    assert ok["reason"] == "ok"
    # 事件 step=400 → completed=401 超过 deadline。
    late = contact_success([_contact_event(400)], protocol)
    assert late["contact_success"] is False
    assert late["reason"] == "contact_too_late"
    # 非拍面 geom 优先于非有限拍速。
    bad_geom = contact_success(
        [_contact_event(3, other_geom="body", face_speed=float("nan"))], protocol
    )
    assert bad_geom["reason"] == "non_racket_face_geom"
    assert bad_geom["face_speed_m_s"] is None
    # 非有限拍速不得合格，且输出 None。
    nan_speed = contact_success([_contact_event(3, face_speed=float("nan"))], protocol)
    assert nan_speed["reason"] == "non_finite_face_speed"
    assert nan_speed["face_speed_m_s"] is None
    # 阈值严格大于：等于阈值仍不合格。
    low = contact_success([_contact_event(3, face_speed=0.3)], protocol)
    assert low["reason"] == "face_speed_too_low"
    # 命中类型必须 active。
    inactive = contact_success([_contact_event(3, hit_type="miss")], protocol)
    assert inactive["reason"] == "not_active"
    # 首物理拍面不合格后，后续合格事件仍可成功。
    later_ok = contact_success(
        [
            _contact_event(2, face_speed=0.1),
            _contact_event(5, face_speed=1.5),
        ],
        protocol,
    )
    assert later_ok["contact_success"] is True
    assert later_ok["contact_completed_step"] == 6
    # 只有接近事件/非 face 表面 → 默认 no_physical_contact。
    proximity_only = contact_success(
        [
            _contact_event(4, physical=False, distance=0.35, hit_type="miss"),
            _contact_event(4, surface="body"),
        ],
        protocol,
    )
    assert proximity_only["reason"] == "no_physical_contact"
    assert proximity_only["contact_step"] == -1
    assert proximity_only["contact_completed_step"] is None
    assert proximity_only["contact_distance_m"] is None
    # 缺失/非有限 distance 输出 None，不得伪装 0.0；非有限 time 同样 None。
    missing_distance = contact_success([_contact_event(3, distance=None)], protocol)
    assert missing_distance["contact_distance_m"] is None
    nan_distance = contact_success(
        [_contact_event(3, distance=float("nan"))], protocol
    )
    assert nan_distance["contact_distance_m"] is None
    # dict 事件走 Mapping 分支；缺 distance_m 键视为未提供。
    mapping_event = {
        "step": 3,
        "time_s": 0.015,
        "ball_geom_name": "ball_geom",
        "other_geom_name": "racket_face",
        "surface_kind": "face",
        "distance_m": 0.0,
        "face_speed_m_s": 1.5,
        "physical_contact": True,
        "hit_type": "active",
    }
    mapping_ok = contact_success([mapping_event], protocol)
    assert mapping_ok["contact_success"] is True
    without_distance = {
        key: value for key, value in mapping_event.items() if key != "distance_m"
    }
    assert contact_success([without_distance], protocol)["contact_distance_m"] is None


# ---------------------------------------------------------------------------
# 输入校验与门禁顺序（父异常类型与消息逐字）
# ---------------------------------------------------------------------------


def test_protocol_duck_type_is_rejected_at_every_entry() -> None:
    """伪协议对象在三个公开入口均抛父同文案 TypeError。"""
    duck = object()
    expected_message = (
        "评价协议必须是 src.sim.episode.evaluation_protocol.EvaluationProtocol "
        "的实例，收到 object"
    )
    evidence, _, _ = _parent_fixture("eval_success_full")
    for call in (
        lambda: contact_success([], duck),
        lambda: evaluate_evidence(evidence, duck),  # type: ignore[arg-type]
        lambda: evaluate_unreachable(duck),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError) as excinfo:
            call()
        assert str(excinfo.value) == expected_message


def test_dt_and_limits_validation_messages_are_verbatim() -> None:
    """dt/限位非法时抛父同文案 ValueError。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    with pytest.raises(ValueError) as excinfo:
        evaluate_evidence(dataclasses.replace(evidence, dt=0.0), protocol)
    assert str(excinfo.value) == "评价入口 dt 必须为有限正数，收到 0.0"
    with pytest.raises(ValueError) as excinfo:
        evaluate_evidence(dataclasses.replace(evidence, dt=float("nan")), protocol)
    assert str(excinfo.value) == "评价入口 dt 必须为有限正数，收到 nan"
    with pytest.raises(ValueError) as excinfo:
        evaluate_evidence(
            dataclasses.replace(evidence, q_lower=np.zeros(NQ - 1)), protocol
        )
    assert str(excinfo.value) == (
        f"评价限位 q_lower 形状必须为 ({NQ},)，收到 {(NQ - 1,)}"
    )
    with pytest.raises(ValueError) as excinfo:
        evaluate_evidence(
            dataclasses.replace(evidence, q_upper=np.full(NQ, np.nan)), protocol
        )
    assert str(excinfo.value) == "评价限位 q_upper 含 NaN/Inf，无法给出可信指标"


def _expect_value_error_message(call: Callable[[], Any], expected: str) -> None:
    """断言调用抛 ValueError，且消息与父 7426776 文案逐字相等。"""
    pattern = "^" + re.escape(expected) + "$"
    with pytest.raises(ValueError, match=pattern) as excinfo:
        call()
    assert str(excinfo.value) == expected


def test_history_shape_validation_messages_are_verbatim() -> None:
    """坏帧/缺失 history 的消息用父属性名（X_history/U_history），逐字保真。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    # 缺失：X_history（父属性名大写 X，对应证据字段 x_history）。
    _expect_value_error_message(
        lambda: evaluate_evidence(
            dataclasses.replace(evidence, x_history=None), protocol
        ),
        "评价输入 X_history 缺失，无法给出可信评价",
    )
    # 坏帧宽度：X_history。
    bad_x = [np.array(frame, copy=True) for frame in evidence.x_history]
    bad_x[1] = np.zeros(2 * NQ - 1)
    _expect_value_error_message(
        lambda: evaluate_evidence(
            dataclasses.replace(evidence, x_history=bad_x), protocol
        ),
        f"评价输入 X_history[1] 形状必须为 ({2 * NQ},)，收到 {(2 * NQ - 1,)}",
    )
    # 坏帧宽度：U_history（父属性名大写 U，对应证据字段 u_history）。
    bad_u = [np.array(frame, copy=True) for frame in evidence.u_history]
    bad_u[1] = np.zeros(NU - 1)
    _expect_value_error_message(
        lambda: evaluate_evidence(
            dataclasses.replace(evidence, u_history=bad_u), protocol
        ),
        f"评价输入 U_history[1] 形状必须为 ({NU},)，收到 {(NU - 1,)}",
    )
    # 缺失：tcp_speed_history（父同名小写）。
    _expect_value_error_message(
        lambda: evaluate_evidence(
            dataclasses.replace(evidence, tcp_speed_history=None), protocol
        ),
        "评价输入 tcp_speed_history 缺失，无法给出可信评价",
    )
    # 非标量帧：tcp_speed_history。
    _expect_value_error_message(
        lambda: evaluate_evidence(
            dataclasses.replace(
                evidence, tcp_speed_history=[0.0, np.zeros(1, dtype=np.float64)]
            ),
            protocol,
        ),
        "评价输入 tcp_speed_history[1] 必须是标量，收到形状 (1,)",
    )
    # 缺失：ball_pos_history（父同名小写）。
    _expect_value_error_message(
        lambda: evaluate_evidence(
            dataclasses.replace(evidence, ball_pos_history=None), protocol
        ),
        "评价输入 ball_pos_history 缺失，无法给出可信评价",
    )


def test_gate_order_matches_parent() -> None:
    """门禁顺序：协议 → run_metrics → dt/limits → history 形状 → 评分。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    # 协议检查最先：伪协议 + 非法 run_metrics 仍抛协议 TypeError。
    with pytest.raises(TypeError) as excinfo:
        evaluate_evidence(
            dataclasses.replace(evidence, run_metrics=[]),
            object(),  # type: ignore[arg-type]
        )
    assert str(excinfo.value).startswith("评价协议必须是")
    # run_metrics 先于 dt：非 Mapping + dt=0 抛 run_metrics TypeError。
    with pytest.raises(TypeError) as excinfo:
        evaluate_evidence(
            dataclasses.replace(evidence, dt=0.0, run_metrics=[]), protocol
        )
    assert str(excinfo.value) == "run_metrics 必须是 Mapping，收到 list"
    # dt 先于 history 形状：dt=0 + 坏 x 帧抛 dt ValueError。
    frames = [np.array(frame, copy=True) for frame in evidence.x_history]
    frames[1] = np.zeros(2 * NQ - 1)
    with pytest.raises(ValueError) as excinfo:
        evaluate_evidence(
            dataclasses.replace(evidence, dt=0.0, x_history=frames), protocol
        )
    assert str(excinfo.value).startswith("评价入口 dt")


@pytest.mark.parametrize(
    ("metrics", "error_type", "message"),
    [
        (
            {"total_steps": True},
            TypeError,
            "run_metrics.total_steps 必须是整数，不接受布尔值 True",
        ),
        (
            {"total_steps": 3.0},
            TypeError,
            "run_metrics.total_steps 必须是原生整数或 NumPy 整数，收到 float",
        ),
        (
            {"total_steps": -1},
            ValueError,
            "run_metrics.total_steps 不能为负，收到 -1",
        ),
        (
            {"mpc_done": 1},
            TypeError,
            "run_metrics.mpc_done 必须是布尔值，收到 int",
        ),
        (
            {"unsafe": None},
            TypeError,
            "run_metrics.unsafe 不能为 None",
        ),
        (
            {"stop_reason": 3},
            TypeError,
            "run_metrics.stop_reason 必须是字符串，收到 int",
        ),
        (
            {"error": 1.5},
            TypeError,
            "run_metrics.error 必须是字符串，收到 float",
        ),
    ],
)
def test_invalid_run_metrics_is_rejected(
    metrics: dict[str, Any], error_type: type[Exception], message: str
) -> None:
    """非法主段指标按父异常类型与逐字消息拒绝。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    with pytest.raises(error_type) as excinfo:
        evaluate_evidence(
            dataclasses.replace(evidence, run_metrics=_run_metrics(**metrics)),
            protocol,
        )
    assert str(excinfo.value) == message


def test_missing_run_metrics_field_is_rejected() -> None:
    """缺失 total_steps 不静默填 0，而是父同文案 TypeError。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    metrics = _run_metrics()
    metrics.pop("total_steps")
    with pytest.raises(TypeError) as excinfo:
        evaluate_evidence(dataclasses.replace(evidence, run_metrics=metrics), protocol)
    assert str(excinfo.value) == (
        "run_metrics.total_steps 必须是原生整数或 NumPy 整数，收到 NoneType"
    )


def test_numpy_run_metrics_are_normalized_to_json_native() -> None:
    """合法 NumPy 标量归一为 JSON 原生类型，且输出严格 JSON 可序列化。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    metrics = {
        "total_steps": np.int64(24),
        "safe_steps": np.int32(24),
        "mpc_done": np.bool_(True),
        "stop_reason": np.str_("mpc_done"),
        "unsafe": np.bool_(False),
        "error": np.str_("none"),
    }
    output = evaluate_evidence(
        dataclasses.replace(evidence, run_metrics=metrics), protocol
    )
    normalized = output["run_metrics"]
    assert type(normalized["total_steps"]) is int
    assert type(normalized["safe_steps"]) is int
    assert normalized["mpc_done"] is True
    assert normalized["unsafe"] is False
    assert type(normalized["stop_reason"]) is str
    json.dumps(output, allow_nan=False, sort_keys=True)


def test_absent_or_none_mpc_done_stays_none() -> None:
    """mpc_done 缺失/None 合法→None（不伪造 False），其它非法值被拒绝。"""
    evidence, protocol, _ = _parent_fixture("eval_success_full")
    absent = _run_metrics()
    absent.pop("mpc_done")
    absent_output = evaluate_evidence(
        dataclasses.replace(evidence, run_metrics=absent), protocol
    )
    assert absent_output["run_metrics"]["mpc_done"] is None
    none_output = evaluate_evidence(
        dataclasses.replace(evidence, run_metrics=_run_metrics(mpc_done=None)),
        protocol,
    )
    assert none_output["run_metrics"]["mpc_done"] is None
    for bad_value in (1, "True", 1.0, [True]):
        with pytest.raises(TypeError):
            evaluate_evidence(
                dataclasses.replace(
                    evidence, run_metrics=_run_metrics(mpc_done=bad_value)
                ),
                protocol,
            )


# ---------------------------------------------------------------------------
# optional history / 空历史 / 早期失败
# ---------------------------------------------------------------------------

_EMPTY_HISTORIES: dict[str, Any] = {
    "history_includes_initial_state": True,
    "x_history": [],
    "u_history": [],
    "ball_pos_history": [],
    "ball_vel_history": [],
    "tcp_speed_history": [],
    "tau_history": [],
}
_EMPTY_NDARRAY_HISTORIES: dict[str, Any] = {
    "history_includes_initial_state": True,
    "x_history": np.zeros((0, 2 * NQ), dtype=np.float64),
    "u_history": np.zeros((0, NU), dtype=np.float64),
    "ball_pos_history": np.zeros((0, 3), dtype=np.float64),
    "ball_vel_history": np.zeros((0, 3), dtype=np.float64),
    "tcp_speed_history": np.zeros((0,), dtype=np.float64),
    "tau_history": np.zeros((0, NU), dtype=np.float64),
}


@pytest.mark.parametrize("histories", [_EMPTY_HISTORIES, _EMPTY_NDARRAY_HISTORIES])
def test_empty_histories_keep_parent_semantics(histories: dict[str, Any]) -> None:
    """空 history/空 ndarray 保持父 ``_as_float_array`` 语义与无证据输出。"""
    protocol = _protocol(
        total_steps=8,
        min_post_contact_steps=0,
        contact_deadline_step=8,
        settle_window_steps=1,
    )
    evidence = _make_evidence(
        n_steps=0,
        histories=histories,
        run_metrics={
            "total_steps": 0,
            "safe_steps": 0,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        },
        recovery=RecoveryOutcome(start_step=0, end_step=0, steps=0),
    )
    output = evaluate_evidence(evidence, protocol)
    assert output["evaluated_steps"] == 0
    assert output["contact_success"] is False
    assert output["contact"]["reason"] == "no_physical_contact"
    assert output["failure_reason"] == (
        "no_qualified_contact:no_physical_contact"
    )
    assert output["status"] == "failed"
    assert output["post_contact_steps"] == 0
    assert output["settle"]["ok"] is False
    assert output["settle"]["qdot_ok"] is False
    assert output["settle"]["tcp_ok"] is False
    assert output["metrics"]["min_joint_margin_rad"] is None
    assert output["metrics"]["max_qdot_rad_s"] == 0.0
    assert output["metrics"]["max_tcp_speed_m_s"] is None
    assert output["metrics"]["control_effort_integral_n2m2s"] is None
    assert output["metrics"]["wall_time_s"] is None
    assert output["safety"]["numerical_failure"] is False
    json.dumps(output, allow_nan=False, sort_keys=True)


def test_short_history_cannot_reach_settle_window() -> None:
    """短历史无法凑满末段窗口：settle 失败但已命中合格接触，status 仍 ok。"""
    protocol = _protocol(
        total_steps=8,
        min_post_contact_steps=0,
        contact_deadline_step=8,
        settle_window_steps=20,
    )
    evidence = _make_evidence(
        n_steps=8,
        contact_events=(_contact_event(2),),
        run_metrics={
            "total_steps": 8,
            "safe_steps": 8,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        },
        recovery=RecoveryOutcome(start_step=8, end_step=8, steps=0),
    )
    output = evaluate_evidence(evidence, protocol)
    assert output["evaluated_steps"] == 8
    assert output["contact_success"] is True
    assert output["post_contact_steps"] == 5
    assert output["settle"] == {
        "ok": False,
        "qdot_ok": False,
        "tcp_ok": False,
        "window_steps": 20,
        "qdot_limit_rad_s": 0.5,
        "qdot_ratio_limit": 0.1,
        "tcp_limit_m_s": 0.1,
    }
    assert output["safe_complete_success"] is False
    assert output["failure_reason"] == "settle_failed"
    assert output["status"] == "ok"
    json.dumps(output, allow_nan=False, sort_keys=True)


def test_history_initial_state_flag_controls_executed_steps() -> None:
    """``history_includes_initial_state`` 决定初始帧是否计入已执行步。"""
    protocol = _protocol(
        total_steps=100, min_post_contact_steps=0, contact_deadline_step=100
    )
    with_initial = _make_evidence(n_steps=8)
    without_initial = dataclasses.replace(
        with_initial, history_includes_initial_state=False
    )
    assert evaluate_evidence(with_initial, protocol)["evaluated_steps"] == 8
    assert evaluate_evidence(without_initial, protocol)["evaluated_steps"] == 9


def test_short_tau_history_does_not_fake_effort() -> None:
    """tau 帧数不足 total_steps 时 effort=None，不伪造积分。"""
    protocol = _protocol(
        total_steps=8,
        min_post_contact_steps=0,
        contact_deadline_step=8,
        settle_window_steps=1,
    )
    run_metrics = {
        "total_steps": 8,
        "safe_steps": 8,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    recovery = RecoveryOutcome(start_step=8, end_step=8, steps=0)
    full = _make_evidence(
        n_steps=8,
        contact_events=(_contact_event(2),),
        run_metrics=run_metrics,
        recovery=recovery,
    )
    full_output = evaluate_evidence(full, protocol)
    assert full_output["metrics"]["control_effort_integral_n2m2s"] is not None
    short = dataclasses.replace(full, tau_history=full.tau_history[:-1])
    short_output = evaluate_evidence(short, protocol)
    assert short_output["metrics"]["control_effort_integral_n2m2s"] is None
    assert short_output["status"] == "ok"
    assert short_output["safety"]["numerical_failure"] is False
    json.dumps(short_output, allow_nan=False, sort_keys=True)


# ---------------------------------------------------------------------------
# 严格 JSON 与数值失败来源
# ---------------------------------------------------------------------------


def test_output_strict_json() -> None:
    """NaN/Inf 输入输出仍可 ``json.dumps(allow_nan=False)`` 且数值来源正确。"""
    tcp_evidence, tcp_protocol, tcp_expected = _parent_fixture(
        "eval_nonfinite_tcp_nan"
    )
    tcp_output = evaluate_evidence(tcp_evidence, tcp_protocol)
    json.dumps(tcp_output, allow_nan=False, sort_keys=True)
    assert tcp_output["status"] == "failed"
    assert tcp_output["failure_reason"] == "numerical_failure"
    assert tcp_output["safety"]["numerical_failure"] is True
    assert tcp_output["safety"]["numerical_failure_sources"] == [
        "tcp_speed_history",
        "metrics",
    ]
    assert tcp_output["metrics"]["max_tcp_speed_m_s"] is None
    assert tcp_output["contact_success"] is True
    _assert_strictly_equal(tcp_output, tcp_expected, path="tcp_nan")

    tau_evidence, tau_protocol, tau_expected = _parent_fixture(
        "eval_nonfinite_tau_overflow"
    )
    tau_output = evaluate_evidence(tau_evidence, tau_protocol)
    json.dumps(tau_output, allow_nan=False, sort_keys=True)
    assert tau_output["status"] == "failed"
    assert tau_output["failure_reason"] == "numerical_failure"
    assert tau_output["safety"]["numerical_failure_sources"] == ["metrics"]
    assert tau_output["metrics"]["control_effort_integral_n2m2s"] is None
    assert tau_output["metrics"]["max_tcp_speed_m_s"] == 0.024
    _assert_strictly_equal(tau_output, tau_expected, path="tau_overflow")


def test_scoring_keeps_evidence_arrays_untouched() -> None:
    """评分只读：证据数组同一个对象、内容与 flags 不被改写。"""
    evidence, protocol, _ = _parent_fixture("eval_nonfinite_tcp_nan")
    x_before = evidence.x_history.copy()
    tcp_before = evidence.tcp_speed_history.copy()
    x_object_id = id(evidence.x_history)
    evaluate_evidence(evidence, protocol)
    assert id(evidence.x_history) == x_object_id
    assert np.array_equal(evidence.x_history, x_before, equal_nan=True)
    assert np.array_equal(evidence.tcp_speed_history, tcp_before, equal_nan=True)
    assert evidence.x_history.flags.writeable == x_before.flags.writeable


# ---------------------------------------------------------------------------
# 无活跃环境：import 纯度 + 子进程 + 文件 IO/模型构造立即失败
# ---------------------------------------------------------------------------

_ALLOWED_SCORING_IMPORTS = {
    "__future__",
    "collections.abc",
    "typing",
    "numpy",
    "src.sim.episode.assessment.records",
    "src.sim.episode.evaluation_protocol",
}

_NO_LIVE_ENV_SCRIPT = r"""
import builtins
import importlib.abc
import json
import sys

BLOCKED_PREFIXES = (
    "mujoco",
    "src.sim.robot",
    "src.sim.episode.execution",
    "src.sim.episode.evidence",
    "src.sim.episode.recovery",
    "src.sim.episode.preparation",
    "src.sim.episode.assembly",
    "src.sim.episode.physics",
)


class _BlockLiveEnvironment(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        for prefix in BLOCKED_PREFIXES:
            if fullname == prefix or fullname.startswith(prefix + "."):
                raise RuntimeError("评分层不得导入 " + fullname)
        return None


sys.meta_path.insert(0, _BlockLiveEnvironment())

import numpy as np

from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.assessment.scoring import (
    contact_success,
    evaluate_evidence,
    evaluate_unreachable,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol

nq = nu = 7
n = 4
x_history = np.zeros((n + 1, 2 * nq), dtype=np.float64)
x_history[:, :nq] = 0.1
x_history[:, nq:] = 0.001
u_history = np.zeros((n, nu), dtype=np.float64)
tau_history = np.zeros((n, nu), dtype=np.float64)
tcp_history = np.linspace(0.001, 0.004, n)
ball_history = np.zeros((n + 1, 3), dtype=np.float64)
event = ContactEvidence(
    step=1,
    time_s=0.005,
    other_geom_name="racket_face",
    surface_kind="face",
    distance_m=0.0,
    face_speed_m_s=1.5,
    physical_contact=True,
    hit_type="active",
)
protocol = EvaluationProtocol.from_dict(
    {
        "total_steps": n,
        "min_post_contact_steps": 0,
        "contact_deadline_step": n,
        "settle_window_steps": 1,
    }
)
evidence = EvaluationEvidence(
    nq=nq,
    nu=nu,
    dt=0.005,
    history_includes_initial_state=True,
    x_history=x_history,
    u_history=u_history,
    ball_pos_history=ball_history,
    ball_vel_history=ball_history,
    tcp_speed_history=tcp_history,
    tau_history=tau_history,
    contact_events=(event,),
    q_lower=np.full(nq, -2.0),
    q_upper=np.full(nq, 2.0),
    qdot_max=np.full(nq, 10.0),
    run_metrics={
        "total_steps": n,
        "safe_steps": n,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    },
    last_stop_reason=None,
    recovery=RecoveryOutcome(n, n, 0),
    wall_time_s=0.1,
)


def _forbid_live_environment(*args, **kwargs):
    raise AssertionError("评分路径不得读取文件或构造模型")


builtins.open = _forbid_live_environment
np.load = _forbid_live_environment
np.save = _forbid_live_environment

output = evaluate_evidence(evidence, protocol)
unreachable = evaluate_unreachable(protocol)
assert output["status"] == "ok", output
assert output["safe_complete_success"] is True, output
assert contact_success(evidence.contact_events, protocol)["contact_success"] is True
json.dumps(output, allow_nan=False)
json.dumps(unreachable, allow_nan=False)
assert "mujoco" not in sys.modules
print("OK", output["safe_complete_success"], output["failure_reason"])
"""


def test_scoring_imports_only_pure_dependencies() -> None:
    """scoring.py 顶层 import 只允许标准库/numpy/records/protocol。"""
    module = sys.modules[evaluate_evidence.__module__]
    source_path = Path(module.__file__)  # type: ignore[arg-type]
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert imported <= _ALLOWED_SCORING_IMPORTS
    assert "mujoco" not in imported
    assert "time" not in imported
    assert "random" not in imported


def test_scoring_needs_no_live_environment() -> None:
    """干净子进程阻断 MuJoCo/阶段实现 import 后仍可导入并直接评分。"""
    script = textwrap.dedent(_NO_LIVE_ENV_SCRIPT)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().startswith("OK")


def test_scores_numpy_evidence_when_file_io_and_model_build_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """monkeypatch 文件读取与 MuJoCo import 立即失败，纯 numpy 证据仍可评分。"""
    evidence, protocol, expected = _parent_fixture("eval_success_full")

    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("评分路径不得读取文件/构造模型")

    monkeypatch.setattr(builtins, "open", _fail)
    monkeypatch.setattr(np, "load", _fail)
    monkeypatch.setattr(np, "save", _fail)
    original_import = builtins.__import__

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mujoco" or name.startswith("mujoco."):
            raise AssertionError(f"评分路径不得导入 {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    output = evaluate_evidence(evidence, protocol)
    _assert_strictly_equal(output, expected, path="no-live-env")


# ---------------------------------------------------------------------------
# RV1-SP03：原始 step 只允许在评分层父相同消费点 int()
#
# 父 74267764 的 ``contact_success`` 只对物理 face 事件先 int(step)，
# ``evaluate_episode`` 随后才在 evidence_issues 循环对全部事件 int(step)。
# 采集层保留原始值后，本节直接向 ``ContactEvidence`` 注入坏 step，证明在
# 评分层才转换，且转换顺序仍服从父的 contact_success 短路。
# ---------------------------------------------------------------------------


def test_contact_success_converts_raw_non_physical_step_at_evidence_loop() -> None:
    """``contact_success`` 跳过非物理事件，不在其中 int(step)。"""
    bad = ContactEvidence(step="bad", physical_contact=False)  # type: ignore[arg-type]
    result = contact_success((bad,), EvaluationProtocol())
    assert result["reason"] == "no_physical_contact"
    assert result["contact_step"] == -1


def test_evaluate_evidence_converts_raw_non_physical_step_at_evidence_loop() -> None:
    """父 evidence_issues 循环 int(step)：单个非物理坏 step 报 ValueError，
    不得被当成 ``invalid_evaluation_evidence`` 证据问题吞掉。"""
    bad = ContactEvidence(step="bad", physical_contact=False)  # type: ignore[arg-type]
    evidence = _make_evidence(contact_events=(bad,))
    with pytest.raises(ValueError, match="invalid literal for int") as excinfo:
        evaluate_evidence(evidence, EvaluationProtocol())
    assert str(excinfo.value) == "invalid literal for int() with base 10: 'bad'"


def test_evaluate_evidence_face_time_none_precedes_later_raw_bad_step() -> None:
    """物理 face/time_s=None 先在 contact_success 抛 TypeError；靠后非物理
    事件的原始坏 step 不被提前 int()（RV1-SP03 核心顺序）。"""
    face_none = dataclasses.replace(_contact_event(0), time_s=None)
    later_bad = ContactEvidence(step="bad", physical_contact=False)  # type: ignore[arg-type]
    evidence = _make_evidence(contact_events=(face_none, later_bad))
    with pytest.raises(TypeError, match="NoneType"):
        evaluate_evidence(evidence, EvaluationProtocol())


def test_evaluate_evidence_payload_error_precedes_later_raw_bad_step() -> None:
    """物理 face 的 time_s='bad' 在 payload 先报 ValueError；其后坏 step 不参与。"""
    face_bad_time = dataclasses.replace(_contact_event(0), time_s="bad")
    later_bad = ContactEvidence(step="bad", physical_contact=False)  # type: ignore[arg-type]
    evidence = _make_evidence(contact_events=(face_bad_time, later_bad))
    with pytest.raises(ValueError, match="could not convert string to float") as excinfo:
        evaluate_evidence(evidence, EvaluationProtocol())
    assert str(excinfo.value) == "could not convert string to float: 'bad'"


def test_evaluate_evidence_physical_face_raw_bad_step_raises_before_time() -> None:
    """物理 face 事件先 int(step)：坏 step 的 ValueError 早于同事件 time 转换。"""
    event = dataclasses.replace(_contact_event(0), step="bad", time_s=None)
    evidence = _make_evidence(contact_events=(event,))
    with pytest.raises(ValueError, match="invalid literal for int") as excinfo:
        evaluate_evidence(evidence, EvaluationProtocol())
    assert str(excinfo.value) == "invalid literal for int() with base 10: 'bad'"
