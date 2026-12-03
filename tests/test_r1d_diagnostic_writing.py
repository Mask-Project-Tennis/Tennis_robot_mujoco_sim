"""S2 摘要装配与原始产物写盘契约测试（对照 S0 固定基点字面量）。

覆盖：
- ``build_summary`` 与基点上旧 ``finalize`` 写出的 ``diagnostic_summary.json``
  逐字节一致（剔除 S2 不负责的 ``artifacts`` 子树后）；
- 3 个 CSV 文本与 NPZ 20 键的 dtype/shape/值/NaN/哨兵；
- writer 不修改输入；任一写盘阶段异常向上抛；
- writing 模块不 import 时钟、Git、驱动/评估层或旧诊断模块；导入门禁为完整
  AST 扫描（相对导入、``from 包 import 子模块``、字面量 ``__import__`` /
  ``importlib.import_module``），并用变异负例证明禁止目标确实被拒绝。

所有期望值均为基点上捕获的独立字面量，测试运行时不得调用待测实现生成期望。
"""

from __future__ import annotations

import ast
import copy
import csv
import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.real.r1d.diagnostics import writing
from src.real.r1d.diagnostics.records import (
    DiagnosticConfigView,
    DiagnosticEvaluation,
    DiagnosticProvenance,
    DiagnosticRecords,
    snapshot_records,
)
from src.real.r1d.diagnostics.writing import (
    build_summary,
    write_raw_artifacts,
    write_summary,
)

# 以下常量为 S0 固定基点捕获的独立期望字面量（禁止运行时调用待测实现生成）。
_BASELINE_FIXED_SHA = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
_BASELINE_FIXED_UTC = '2026-11-22T00:00:00+00:00'
_SDK_VERSION = 'unitree_sdk2py@814556d15970dd2ecf1c9984e845ca02ab07e206'

_BASELINE_EVIDENCE: dict[str, dict[str, Any]] = {
    'read_only_pass': {'config': 'read_only', 'samples': [{'t': 10.0, 'q': [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77], 'dq': [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6], 'full_q': [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0], 'full_dq': [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0], 'received_at': 9.5, 'source_time': 9.4, 'sequence': 7, 'mode_machine': 7, 'error': None, 'model_error': None, 'full_error': None}, {'t': 10.02, 'q': [-0.11, -0.22, -0.33, -0.44, -0.55, -0.66, -0.77], 'dq': [0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1], 'full_q': None, 'full_dq': None, 'received_at': None, 'source_time': None, 'sequence': None, 'mode_machine': None, 'error': None, 'model_error': None, 'full_error': None}], 'sends': [], 'publishes': [], 'status_events': [{'t': 10.0, 'phase': 'READ_ONLY', 'fault_reason': None, 'stop_confirmed': False, 'last_publish_at': None}, {'t': 10.02, 'phase': 'READ_ONLY', 'fault_reason': None, 'stop_confirmed': False, 'last_publish_at': None}], 'stop_info': {'requested': False, 'requested_at_s': None, 'software_detected_at_s': None, 'feedback_below_threshold_at_s': None, 'stop_confirmed': None, 'final_phase': None, 'source': None}, 'reasons': [], 'notes': ['测试备注：共享时钟不可得，发布/采样时刻可能跨时基'], 'aborted': False, 'aborted_reason': None, 'completed_normally': True, 'shared_clock': False, 'full_state_available': True, 'frame_aligned': True},
    'tracking_fail': {'config': 'tracking', 'samples': [{'t': 10.5, 'q': [0.0501, -0.0203, 0.0302, -0.0004, 0.0121, -0.0082, 0.0183], 'dq': [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6], 'full_q': None, 'full_dq': None, 'received_at': 10.5, 'source_time': None, 'sequence': 2, 'mode_machine': 7, 'error': None, 'model_error': None, 'full_error': None}, {'t': 10.52, 'q': [0.0503, -0.0201, 0.0298, 0.0002, 0.0091, -0.0102, 0.0211], 'dq': [0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1], 'full_q': None, 'full_dq': None, 'received_at': 10.52, 'source_time': None, 'sequence': 3, 'mode_machine': 7, 'error': None, 'model_error': None, 'full_error': None}, {'t': 10.54, 'q': None, 'dq': None, 'full_q': None, 'full_dq': None, 'received_at': None, 'source_time': None, 'sequence': None, 'mode_machine': None, 'error': '模型序与完整帧均不可得：RuntimeError: boom；ValueError: cache down', 'model_error': 'RuntimeError: boom', 'full_error': 'ValueError: cache down'}], 'sends': [{'step': 0, 'call_started_at': 10.0005, 'call_returned_at': 10.0007, 'target': [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02], 'code': 0}, {'step': 1, 'call_started_at': 10.0025, 'call_returned_at': 10.0027, 'target': [0.0502, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02], 'code': 0}], 'publishes': [{'seq': 0, 'session_id': 1, 'kind': 'active', 'published_at': 10.0, 'q_sdk': [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02], 'mode_machine': 7, 'success': True, 'error': None}, {'seq': 1, 'session_id': 1, 'kind': 'active', 'published_at': 10.002, 'q_sdk': [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02], 'mode_machine': 7, 'success': True, 'error': None}, {'seq': 2, 'session_id': 1, 'kind': 'stop', 'published_at': 10.5, 'q_sdk': [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02], 'mode_machine': 7, 'success': True, 'error': 'fake stop publish'}], 'status_events': [{'t': 10.5, 'phase': 'ACTIVE', 'fault_reason': None, 'stop_confirmed': False, 'last_publish_at': 10.002}, {'t': 10.6, 'phase': 'STOPPING', 'fault_reason': None, 'stop_confirmed': False, 'last_publish_at': 10.002}, {'t': 10.62, 'phase': 'READ_ONLY', 'fault_reason': None, 'stop_confirmed': True, 'last_publish_at': 10.002}], 'stop_info': {'requested': True, 'requested_at_s': 10.6, 'software_detected_at_s': 10.61, 'feedback_below_threshold_at_s': 10.62, 'stop_confirmed': True, 'final_phase': 'READ_ONLY', 'source': 'diagnostic'}, 'reasons': [], 'notes': [], 'aborted': False, 'aborted_reason': None, 'completed_normally': True, 'shared_clock': True, 'full_state_available': False, 'frame_aligned': False},
    'no_records': {'config': 'read_only', 'samples': [], 'sends': [], 'publishes': [], 'status_events': [], 'stop_info': {'requested': False, 'requested_at_s': None, 'software_detected_at_s': None, 'feedback_below_threshold_at_s': None, 'stop_confirmed': None, 'final_phase': None, 'source': None}, 'reasons': [], 'notes': [], 'aborted': False, 'aborted_reason': None, 'completed_normally': True, 'shared_clock': True, 'full_state_available': False, 'frame_aligned': False},
}

_EXPECTED_SUMMARY_JSON: dict[str, str] = {
    'read_only_pass': '{\n  "schema": "r1d_diagnostic_v1",\n  "records_format": "r1d_records_v2",\n  "generated_at_utc": "2026-11-22T00:00:00+00:00",\n  "verdict": "pass",\n  "reasons": [],\n  "mode": "read_only",\n  "config": {\n    "mode": "read_only",\n    "duration_s": 0.1,\n    "sample_period_s": 0.02,\n    "send_period_s": null,\n    "selected_joint": null,\n    "amplitude_rad": null,\n    "frequency_hz": null,\n    "stop_confirm_dq_threshold": null,\n    "publish_deadline_s": null,\n    "tracking_error_limit_rad": null,\n    "stop_latency_limit_s": null,\n    "joint_signs": null,\n    "joint_offsets_rad": null\n  },\n  "provenance": {\n    "sdk_version": "unitree_sdk2py@814556d15970dd2ecf1c9984e845ca02ab07e206",\n    "code_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",\n    "code_sha_error": null,\n    "hardware_config": {\n      "path": "tests://hw_left.yaml",\n      "sha256": "0000000000000000000000000000000000000000000000000000000000000000"\n    },\n    "side": "left",\n    "units": {\n      "position": "rad",\n      "velocity": "rad/s",\n      "time": "s（驱动注入单调时钟；sample/send 调用点与 publish 调用返回点同基）",\n      "tracking_error": "rad（模型序）"\n    },\n    "shared_clock": false,\n    "full_state_available": true,\n    "frame_aligned": true,\n    "notes": [\n      "测试备注：共享时钟不可得，发布/采样时刻可能跨时基"\n    ]\n  },\n  "session": {\n    "status_events": [\n      {\n        "t": 10.0,\n        "phase": "READ_ONLY",\n        "fault_reason": null,\n        "stop_confirmed": false,\n        "last_publish_at": null\n      },\n      {\n        "t": 10.02,\n        "phase": "READ_ONLY",\n        "fault_reason": null,\n        "stop_confirmed": false,\n        "last_publish_at": null\n      }\n    ],\n    "final_phase": "READ_ONLY"\n  },\n  "counts": {\n    "samples": 2,\n    "samples_ok": 2,\n    "send_calls": 0,\n    "send_accepted": 0,\n    "publish_records_total": 0,\n    "publish_active_success": 0,\n    "publish_stop": 0\n  },\n  "publish_metrics": {\n    "n_intervals": 0,\n    "p50_s": null,\n    "p95_s": null,\n    "p99_s": null,\n    "max_s": null,\n    "deadline_s": null,\n    "deadline_overruns": null,\n    "unavailable": true,\n    "unavailable_reason": "成功 active 发布记录不足 2 条，无法计算间隔指标"\n  },\n  "tracking_metrics": null,\n  "stop": {\n    "requested": false,\n    "requested_at_s": null,\n    "software_detected_at_s": null,\n    "feedback_below_threshold_at_s": null,\n    "stop_confirmed": null,\n    "final_phase": null,\n    "source": null,\n    "latency_software_s": null,\n    "latency_feedback_s": null,\n    "latency_software_scope": "软件侧/观察上界口径：停止请求→slow_stop 返回（含有限停止序列发布、发布后低速反馈确认等待与退权/调用开销；是软件观察上界，不是纯计划执行时长，亦非精确机械减速时间）",\n    "latency_feedback_scope": "反馈侧/实测口径：停止请求→首个晚于请求且|dq|≤阈值的新鲜反馈样本（含机械减速响应与采样量化，现场验收引用此值）",\n    "threshold_rad_s": null\n  },\n  "npz_notes": {\n    "pub_kind_code": "0=active, 1=stop, -1=未知",\n    "sample_sequence": "-1=None（协议无序号支持，不编造）",\n    "sample_source_time": "NaN=None（无源时间支持）",\n    "sample_full_q/full_dq": "NaN=该采样无完整帧（缓存不可用）",\n    "pub_q_sdk_model_order": "NaN=该记录 q_sdk 提取失败；列为 SDK 侧数值按模型序排列"\n  },\n  "artifacts": {\n    "publish_csv": "diagnostic_publish_records.csv",\n    "samples_csv": "diagnostic_samples.csv",\n    "send_csv": "diagnostic_send_log.csv",\n    "npz": "diagnostic_raw.npz"\n  }\n}\n',
    'tracking_fail': '{\n  "schema": "r1d_diagnostic_v1",\n  "records_format": "r1d_records_v2",\n  "generated_at_utc": "2026-11-22T00:00:00+00:00",\n  "verdict": "fail",\n  "reasons": [\n    "实际发布的 SDK 侧目标（按模型序排列）未覆盖波形：actual=0.000000 rad < 0.5×expected=0.003281 rad（expected=0.006562 rad）——目标未随波形运动，不足以判定跟踪验收通过"\n  ],\n  "mode": "tracking",\n  "config": {\n    "mode": "tracking",\n    "duration_s": 0.12,\n    "sample_period_s": null,\n    "send_period_s": 0.002,\n    "selected_joint": 0,\n    "amplitude_rad": 0.05,\n    "frequency_hz": 1.0,\n    "stop_confirm_dq_threshold": 0.05,\n    "publish_deadline_s": 0.002,\n    "tracking_error_limit_rad": 1.0,\n    "stop_latency_limit_s": 10.0,\n    "joint_signs": [\n      1,\n      -1,\n      1,\n      -1,\n      1,\n      -1,\n      1\n    ],\n    "joint_offsets_rad": [\n      0.0,\n      0.05,\n      -0.1,\n      0.2,\n      -0.3,\n      0.4,\n      0.0\n    ]\n  },\n  "provenance": {\n    "sdk_version": "unitree_sdk2py@814556d15970dd2ecf1c9984e845ca02ab07e206",\n    "code_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",\n    "code_sha_error": null,\n    "hardware_config": {\n      "path": "tests://hw_left.yaml",\n      "sha256": "0000000000000000000000000000000000000000000000000000000000000000"\n    },\n    "side": "left",\n    "units": {\n      "position": "rad",\n      "velocity": "rad/s",\n      "time": "s（驱动注入单调时钟；sample/send 调用点与 publish 调用返回点同基）",\n      "tracking_error": "rad（模型序）"\n    },\n    "shared_clock": true,\n    "full_state_available": false,\n    "frame_aligned": false,\n    "notes": []\n  },\n  "session": {\n    "status_events": [\n      {\n        "t": 10.5,\n        "phase": "ACTIVE",\n        "fault_reason": null,\n        "stop_confirmed": false,\n        "last_publish_at": 10.002\n      },\n      {\n        "t": 10.6,\n        "phase": "STOPPING",\n        "fault_reason": null,\n        "stop_confirmed": false,\n        "last_publish_at": 10.002\n      },\n      {\n        "t": 10.62,\n        "phase": "READ_ONLY",\n        "fault_reason": null,\n        "stop_confirmed": true,\n        "last_publish_at": 10.002\n      }\n    ],\n    "final_phase": "READ_ONLY"\n  },\n  "counts": {\n    "samples": 3,\n    "samples_ok": 2,\n    "send_calls": 2,\n    "send_accepted": 2,\n    "publish_records_total": 3,\n    "publish_active_success": 2,\n    "publish_stop": 1\n  },\n  "publish_metrics": {\n    "n_intervals": 1,\n    "p50_s": 0.002000000000000668,\n    "p95_s": 0.002000000000000668,\n    "p99_s": 0.002000000000000668,\n    "max_s": 0.002000000000000668,\n    "deadline_s": 0.002,\n    "deadline_overruns": 0,\n    "unavailable": false,\n    "unavailable_reason": null\n  },\n  "tracking_metrics": {\n    "per_joint": [\n      {\n        "rms_rad": 0.00022360679774997453,\n        "max_rad": 0.0002999999999999947\n      },\n      {\n        "rms_rad": 0.09020005543235549,\n        "max_rad": 0.0903\n      },\n      {\n        "rms_rad": 0.1000001999998,\n        "max_rad": 0.10020000000000001\n      },\n      {\n        "rms_rad": 0.20010022488742987,\n        "max_rad": 0.20040000000000002\n      },\n      {\n        "rms_rad": 0.29940375749145165,\n        "max_rad": 0.3009\n      },\n      {\n        "rms_rad": 0.4192011927463948,\n        "max_rad": 0.4202\n      },\n      {\n        "rms_rad": 0.0014317821063276356,\n        "max_rad": 0.0017000000000000001\n      }\n    ],\n    "n_matched": 2,\n    "unavailable": false,\n    "unavailable_reason": null,\n    "no_match_samples": 0,\n    "alignment_rule": "每条成功发布的 active 记录（published_at、q_sdk=SDK 侧数值按模型序排列）与帧接收时刻（received_at，与模型序状态同帧原子取得）严格晚于 published_at 的最早未消费状态样本配对；目标换算到模型序 q_target=(q_sdk−offset)·sign（换算参数来自现场校准节）；误差 = q_fb_model − q_target（模型序 rad）。同一物理反馈帧（身份 = received_at + sequence）只作一条命令的反馈证据——重复采样到的同一缓存帧不为后续命令重复作证；received_at ≤ 发布时刻的发布前缓存与无可靠帧时间的样本均不参与配对。无匹配样本记录计入 no_match_samples，不参与误差统计；无配对样本时各关节误差 unavailable（不记 0）。"\n  },\n  "stop": {\n    "requested": true,\n    "requested_at_s": 10.6,\n    "software_detected_at_s": 10.61,\n    "feedback_below_threshold_at_s": 10.62,\n    "stop_confirmed": true,\n    "final_phase": "READ_ONLY",\n    "source": "diagnostic",\n    "latency_software_s": 0.009999999999999787,\n    "latency_feedback_s": 0.019999999999999574,\n    "latency_software_scope": "软件侧/观察上界口径：停止请求→slow_stop 返回（含有限停止序列发布、发布后低速反馈确认等待与退权/调用开销；是软件观察上界，不是纯计划执行时长，亦非精确机械减速时间）",\n    "latency_feedback_scope": "反馈侧/实测口径：停止请求→首个晚于请求且|dq|≤阈值的新鲜反馈样本（含机械减速响应与采样量化，现场验收引用此值）",\n    "threshold_rad_s": 0.05\n  },\n  "npz_notes": {\n    "pub_kind_code": "0=active, 1=stop, -1=未知",\n    "sample_sequence": "-1=None（协议无序号支持，不编造）",\n    "sample_source_time": "NaN=None（无源时间支持）",\n    "sample_full_q/full_dq": "NaN=该采样无完整帧（缓存不可用）",\n    "pub_q_sdk_model_order": "NaN=该记录 q_sdk 提取失败；列为 SDK 侧数值按模型序排列"\n  },\n  "artifacts": {\n    "publish_csv": "diagnostic_publish_records.csv",\n    "samples_csv": "diagnostic_samples.csv",\n    "send_csv": "diagnostic_send_log.csv",\n    "npz": "diagnostic_raw.npz"\n  }\n}\n',
}

_EXPECTED_CSV: dict[str, dict[str, str]] = {
    'read_only_pass': {
        'diagnostic_publish_records.csv': 'seq,session_id,kind,published_at,mode_machine,success,error,q_sdk_0,q_sdk_1,q_sdk_2,q_sdk_3,q_sdk_4,q_sdk_5,q_sdk_6\n',
        'diagnostic_samples.csv': 'index,t,error,model_error,full_error,received_at,source_time,sequence,mode_machine,q_model_0,q_model_1,q_model_2,q_model_3,q_model_4,q_model_5,q_model_6,dq_model_0,dq_model_1,dq_model_2,dq_model_3,dq_model_4,dq_model_5,dq_model_6,full_q_0,full_q_1,full_q_2,full_q_3,full_q_4,full_q_5,full_q_6,full_q_7,full_q_8,full_q_9,full_q_10,full_q_11,full_q_12,full_q_13,full_q_14,full_q_15,full_q_16,full_q_17,full_q_18,full_q_19,full_q_20,full_q_21,full_q_22,full_q_23,full_q_24,full_q_25,full_q_26,full_q_27,full_q_28,full_q_29,full_q_30,full_q_31,full_q_32,full_q_33,full_q_34,full_dq_0,full_dq_1,full_dq_2,full_dq_3,full_dq_4,full_dq_5,full_dq_6,full_dq_7,full_dq_8,full_dq_9,full_dq_10,full_dq_11,full_dq_12,full_dq_13,full_dq_14,full_dq_15,full_dq_16,full_dq_17,full_dq_18,full_dq_19,full_dq_20,full_dq_21,full_dq_22,full_dq_23,full_dq_24,full_dq_25,full_dq_26,full_dq_27,full_dq_28,full_dq_29,full_dq_30,full_dq_31,full_dq_32,full_dq_33,full_dq_34\n0,10.0,,,,9.5,9.4,7,7,0.11,0.22,0.33,0.44,0.55,0.66,0.77,1.0,1.1,1.2,1.3,1.4,1.5,1.6,0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0,17.0,18.0,19.0,20.0,21.0,22.0,23.0,24.0,25.0,26.0,27.0,28.0,29.0,30.0,31.0,32.0,33.0,34.0,-2.0,-1.0,0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0,17.0,18.0,19.0,20.0,21.0,22.0,23.0,24.0,25.0,26.0,27.0,28.0,29.0,30.0,31.0,32.0\n1,10.02,,,,,,,,-0.11,-0.22,-0.33,-0.44,-0.55,-0.66,-0.77,0.5,0.4,0.3,0.2,0.1,0.0,-0.1,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,\n',
        'diagnostic_send_log.csv': 'step,call_started_at,call_returned_at,code,code_name,target_model_0,target_model_1,target_model_2,target_model_3,target_model_4,target_model_5,target_model_6\n',
    },
    'tracking_fail': {
        'diagnostic_publish_records.csv': 'seq,session_id,kind,published_at,mode_machine,success,error,q_sdk_0,q_sdk_1,q_sdk_2,q_sdk_3,q_sdk_4,q_sdk_5,q_sdk_6\n0,1,active,10.0,7,1,,0.05,-0.02,0.03,0.0,0.01,-0.01,0.02\n1,1,active,10.002,7,1,,0.05,-0.02,0.03,0.0,0.01,-0.01,0.02\n2,1,stop,10.5,7,1,fake stop publish,0.05,-0.02,0.03,0.0,0.01,-0.01,0.02\n',
        'diagnostic_samples.csv': 'index,t,error,model_error,full_error,received_at,source_time,sequence,mode_machine,q_model_0,q_model_1,q_model_2,q_model_3,q_model_4,q_model_5,q_model_6,dq_model_0,dq_model_1,dq_model_2,dq_model_3,dq_model_4,dq_model_5,dq_model_6,full_q_0,full_q_1,full_q_2,full_q_3,full_q_4,full_q_5,full_q_6,full_q_7,full_q_8,full_q_9,full_q_10,full_q_11,full_q_12,full_q_13,full_q_14,full_q_15,full_q_16,full_q_17,full_q_18,full_q_19,full_q_20,full_q_21,full_q_22,full_q_23,full_q_24,full_q_25,full_q_26,full_q_27,full_q_28,full_q_29,full_q_30,full_q_31,full_q_32,full_q_33,full_q_34,full_dq_0,full_dq_1,full_dq_2,full_dq_3,full_dq_4,full_dq_5,full_dq_6,full_dq_7,full_dq_8,full_dq_9,full_dq_10,full_dq_11,full_dq_12,full_dq_13,full_dq_14,full_dq_15,full_dq_16,full_dq_17,full_dq_18,full_dq_19,full_dq_20,full_dq_21,full_dq_22,full_dq_23,full_dq_24,full_dq_25,full_dq_26,full_dq_27,full_dq_28,full_dq_29,full_dq_30,full_dq_31,full_dq_32,full_dq_33,full_dq_34\n0,10.5,,,,10.5,,2,7,0.0501,-0.0203,0.0302,-0.0004,0.0121,-0.0082,0.0183,1.0,1.1,1.2,1.3,1.4,1.5,1.6,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,\n1,10.52,,,,10.52,,3,7,0.0503,-0.0201,0.0298,0.0002,0.0091,-0.0102,0.0211,0.5,0.4,0.3,0.2,0.1,0.0,-0.1,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,\n2,10.54,模型序与完整帧均不可得：RuntimeError: boom；ValueError: cache down,RuntimeError: boom,ValueError: cache down,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,\n',
        'diagnostic_send_log.csv': 'step,call_started_at,call_returned_at,code,code_name,target_model_0,target_model_1,target_model_2,target_model_3,target_model_4,target_model_5,target_model_6\n0,10.0005,10.0007,0,SEND_ACCEPTED,0.05,-0.02,0.03,0.0,0.01,-0.01,0.02\n1,10.0025,10.0027,0,SEND_ACCEPTED,0.0502,-0.02,0.03,0.0,0.01,-0.01,0.02\n',
    },
    'no_records': {
        'diagnostic_publish_records.csv': 'seq,session_id,kind,published_at,mode_machine,success,error,q_sdk_0,q_sdk_1,q_sdk_2,q_sdk_3,q_sdk_4,q_sdk_5,q_sdk_6\n',
        'diagnostic_samples.csv': 'index,t,error,model_error,full_error,received_at,source_time,sequence,mode_machine,q_model_0,q_model_1,q_model_2,q_model_3,q_model_4,q_model_5,q_model_6,dq_model_0,dq_model_1,dq_model_2,dq_model_3,dq_model_4,dq_model_5,dq_model_6,full_q_0,full_q_1,full_q_2,full_q_3,full_q_4,full_q_5,full_q_6,full_q_7,full_q_8,full_q_9,full_q_10,full_q_11,full_q_12,full_q_13,full_q_14,full_q_15,full_q_16,full_q_17,full_q_18,full_q_19,full_q_20,full_q_21,full_q_22,full_q_23,full_q_24,full_q_25,full_q_26,full_q_27,full_q_28,full_q_29,full_q_30,full_q_31,full_q_32,full_q_33,full_q_34,full_dq_0,full_dq_1,full_dq_2,full_dq_3,full_dq_4,full_dq_5,full_dq_6,full_dq_7,full_dq_8,full_dq_9,full_dq_10,full_dq_11,full_dq_12,full_dq_13,full_dq_14,full_dq_15,full_dq_16,full_dq_17,full_dq_18,full_dq_19,full_dq_20,full_dq_21,full_dq_22,full_dq_23,full_dq_24,full_dq_25,full_dq_26,full_dq_27,full_dq_28,full_dq_29,full_dq_30,full_dq_31,full_dq_32,full_dq_33,full_dq_34\n',
        'diagnostic_send_log.csv': 'step,call_started_at,call_returned_at,code,code_name,target_model_0,target_model_1,target_model_2,target_model_3,target_model_4,target_model_5,target_model_6\n',
    },
}

_EXPECTED_NPZ: dict[str, dict[str, np.ndarray]] = {
    'read_only_pass': {
        'records_format': np.array('r1d_records_v2'),
        'send_step': np.array([], dtype=np.int64),
        'send_call_started_at': np.array([], dtype=np.float64),
        'send_call_returned_at': np.array([], dtype=np.float64),
        'send_code': np.array([], dtype=np.int64),
        'send_target_model': np.array([], dtype=np.float64).reshape(0, 7),
        'sample_index': np.array([0, 1], dtype=np.int64),
        'sample_t': np.array([10.0, 10.02], dtype=np.float64),
        'sample_q_model': np.array([
        [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77],
        [-0.11, -0.22, -0.33, -0.44, -0.55, -0.66, -0.77],
    ], dtype=np.float64),
        'sample_dq_model': np.array([
        [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
        [0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1],
    ], dtype=np.float64),
        'sample_full_q': np.array([
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ], dtype=np.float64),
        'sample_full_dq': np.array([
        [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ], dtype=np.float64),
        'sample_received_at': np.array([9.5, np.nan], dtype=np.float64),
        'sample_source_time': np.array([9.4, np.nan], dtype=np.float64),
        'sample_sequence': np.array([7, -1], dtype=np.int64),
        'pub_seq': np.array([], dtype=np.int64),
        'pub_session_id': np.array([], dtype=np.int64),
        'pub_kind_code': np.array([], dtype=np.int64),
        'pub_published_at': np.array([], dtype=np.float64),
        'pub_mode_machine': np.array([], dtype=np.int64),
        'pub_success': np.array([], dtype=np.int64),
        'pub_q_sdk_model_order': np.array([], dtype=np.float64).reshape(0, 7),
    },
    'tracking_fail': {
        'records_format': np.array('r1d_records_v2'),
        'send_step': np.array([0, 1], dtype=np.int64),
        'send_call_started_at': np.array([10.0005, 10.0025], dtype=np.float64),
        'send_call_returned_at': np.array([10.0007, 10.0027], dtype=np.float64),
        'send_code': np.array([0, 0], dtype=np.int64),
        'send_target_model': np.array([
        [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02],
        [0.0502, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02],
    ], dtype=np.float64),
        'sample_index': np.array([0, 1, 2], dtype=np.int64),
        'sample_t': np.array([10.5, 10.52, 10.54], dtype=np.float64),
        'sample_q_model': np.array([
        [0.0501, -0.0203, 0.0302, -0.0004, 0.0121, -0.0082, 0.0183],
        [0.0503, -0.0201, 0.0298, 0.0002, 0.0091, -0.0102, 0.0211],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ], dtype=np.float64),
        'sample_dq_model': np.array([
        [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
        [0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ], dtype=np.float64),
        'sample_full_q': np.array([
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ], dtype=np.float64),
        'sample_full_dq': np.array([
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ], dtype=np.float64),
        'sample_received_at': np.array([10.5, 10.52, np.nan], dtype=np.float64),
        'sample_source_time': np.array([np.nan, np.nan, np.nan], dtype=np.float64),
        'sample_sequence': np.array([2, 3, -1], dtype=np.int64),
        'pub_seq': np.array([0, 1, 2], dtype=np.int64),
        'pub_session_id': np.array([1, 1, 1], dtype=np.int64),
        'pub_kind_code': np.array([0, 0, 1], dtype=np.int64),
        'pub_published_at': np.array([10.0, 10.002, 10.5], dtype=np.float64),
        'pub_mode_machine': np.array([7, 7, 7], dtype=np.int64),
        'pub_success': np.array([1, 1, 1], dtype=np.int64),
        'pub_q_sdk_model_order': np.array([
        [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02],
        [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02],
        [0.05, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02],
    ], dtype=np.float64),
    },
    'no_records': {
        'records_format': np.array('r1d_records_v2'),
        'send_step': np.array([], dtype=np.int64),
        'send_call_started_at': np.array([], dtype=np.float64),
        'send_call_returned_at': np.array([], dtype=np.float64),
        'send_code': np.array([], dtype=np.int64),
        'send_target_model': np.array([], dtype=np.float64).reshape(0, 7),
        'sample_index': np.array([], dtype=np.int64),
        'sample_t': np.array([], dtype=np.float64),
        'sample_q_model': np.array([], dtype=np.float64).reshape(0, 7),
        'sample_dq_model': np.array([], dtype=np.float64).reshape(0, 7),
        'sample_full_q': np.array([], dtype=np.float64).reshape(0, 35),
        'sample_full_dq': np.array([], dtype=np.float64).reshape(0, 35),
        'sample_received_at': np.array([], dtype=np.float64),
        'sample_source_time': np.array([], dtype=np.float64),
        'sample_sequence': np.array([], dtype=np.int64),
        'pub_seq': np.array([], dtype=np.int64),
        'pub_session_id': np.array([], dtype=np.int64),
        'pub_kind_code': np.array([], dtype=np.int64),
        'pub_published_at': np.array([], dtype=np.float64),
        'pub_mode_machine': np.array([], dtype=np.int64),
        'pub_success': np.array([], dtype=np.int64),
        'pub_q_sdk_model_order': np.array([], dtype=np.float64).reshape(0, 7),
    },
}

_ARTIFACTS: dict[str, str] = {
    "publish_csv": "diagnostic_publish_records.csv",
    "samples_csv": "diagnostic_samples.csv",
    "send_csv": "diagnostic_send_log.csv",
    "npz": "diagnostic_raw.npz",
}
_SEND_ACCEPTED = 0
_SEND_CODE_NAMES: dict[int, str] = {0: "SEND_ACCEPTED"}
_PROVENANCE = DiagnosticProvenance(
    generated_at_utc=_BASELINE_FIXED_UTC,
    code_sha=_BASELINE_FIXED_SHA,
    code_sha_error=None,
    sdk_version=_SDK_VERSION,
    schema_version=1,
)


class _ConfigView:
    """测试用只读配置视图：字段与 ``DiagnosticConfigView`` 协议一致。"""

    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)

    def expected_target_span_rad(self) -> float:
        """writing 不参与波形跨度计算，被调用即视为契约破坏。"""
        raise AssertionError("writing 模块不应依赖波形跨度计算")


def _expected_summary_object(case: str) -> dict[str, Any]:
    """解析基点期望的完整 summary JSON（含末尾 artifacts 子树）。"""
    return json.loads(_EXPECTED_SUMMARY_JSON[case])


def _summary_text_without_artifacts(case: str) -> tuple[str, dict[str, Any]]:
    """返回剔除 artifacts 后的期望文本与对象。

    先证明期望文本可按 writer 的序列化规则无损往返，再剔除末尾 ``artifacts``
    （S2 不负责该子树），剩余部分作为 ``build_summary`` 的逐字节对照。
    """
    text = _EXPECTED_SUMMARY_JSON[case]
    obj = json.loads(text)
    assert json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n" == text
    assert list(obj)[-1] == "artifacts"
    assert obj["artifacts"] == _ARTIFACTS
    del obj["artifacts"]
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", obj


def _array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    return np.array(value, dtype=np.float64)


def _records_for(case: str) -> DiagnosticRecords:
    """把基点证据还原为只读 ``DiagnosticRecords``（数组按模型序 float64）。"""
    evidence = _BASELINE_EVIDENCE[case]
    samples = [
        {
            **row,
            "q": _array(row["q"]),
            "dq": _array(row["dq"]),
            "full_q": _array(row["full_q"]),
            "full_dq": _array(row["full_dq"]),
        }
        for row in evidence["samples"]
    ]
    sends = [{**row, "target": _array(row["target"])} for row in evidence["sends"]]
    publishes = [{**row, "q_sdk": _array(row["q_sdk"])} for row in evidence["publishes"]]
    return snapshot_records(
        samples=samples,
        sends=sends,
        publishes=publishes,
        status_events=[dict(event) for event in evidence["status_events"]],
        stop_info=dict(evidence["stop_info"]),
        reasons=tuple(evidence["reasons"]),
        notes=tuple(evidence["notes"]),
        aborted=bool(evidence["aborted"]),
        aborted_reason=evidence["aborted_reason"],
        completed_normally=bool(evidence["completed_normally"]),
        shared_clock=bool(evidence["shared_clock"]),
        full_state_available=bool(evidence["full_state_available"]),
        frame_aligned=bool(evidence["frame_aligned"]),
    )


def _maybe_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _config_view_for(case: str) -> _ConfigView:
    """按基点期望 JSON 的 config 回显与 provenance 构造配置视图。"""
    obj = _expected_summary_object(case)
    echo = obj["config"]
    provenance = obj["provenance"]
    signs = echo["joint_signs"]
    offsets = echo["joint_offsets_rad"]
    return _ConfigView(
        mode=str(echo["mode"]),
        duration_s=float(echo["duration_s"]),
        sample_period_s=_maybe_float(echo["sample_period_s"]),
        send_period_s=_maybe_float(echo["send_period_s"]),
        selected_joint=echo["selected_joint"],
        amplitude_rad=_maybe_float(echo["amplitude_rad"]),
        frequency_hz=_maybe_float(echo["frequency_hz"]),
        stop_confirm_dq_threshold=echo["stop_confirm_dq_threshold"],
        publish_deadline_s=echo["publish_deadline_s"],
        tracking_error_limit_rad=echo["tracking_error_limit_rad"],
        stop_latency_limit_s=echo["stop_latency_limit_s"],
        joint_signs=None if signs is None else tuple(int(v) for v in signs),
        joint_offsets_rad=None if offsets is None else tuple(float(v) for v in offsets),
        hardware_config_path=provenance["hardware_config"]["path"],
        hardware_config_sha256=provenance["hardware_config"]["sha256"],
        side=provenance["side"],
    )


def _evaluation_for(case: str) -> DiagnosticEvaluation:
    """手写 evaluation：metrics/verdict/reasons 全部取自基点独立字面量。"""
    obj = _expected_summary_object(case)
    return DiagnosticEvaluation(
        publish_metrics=copy.deepcopy(obj["publish_metrics"]),
        tracking_metrics=copy.deepcopy(obj["tracking_metrics"]),
        stop_metrics=copy.deepcopy(obj["stop"]),
        verdict=obj["verdict"],
        reasons=tuple(obj["reasons"]),
    )


def _row_fingerprint(row: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple((key, _value_fingerprint(value)) for key, value in row.items())


def _value_fingerprint(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes(), value.flags.writeable)
    return value


def _rows_fingerprint(rows: tuple[dict[str, Any], ...]) -> tuple[Any, ...]:
    return tuple(_row_fingerprint(row) for row in rows)


def _records_fingerprint(records: DiagnosticRecords) -> dict[str, Any]:
    return {
        "samples": _rows_fingerprint(records.samples),
        "sends": _rows_fingerprint(records.sends),
        "publishes": _rows_fingerprint(records.publishes),
        "status_events": _rows_fingerprint(records.status_events),
        "stop_info": _row_fingerprint(records.stop_info),
        "reasons": records.reasons,
        "notes": records.notes,
        "aborted": records.aborted,
        "aborted_reason": records.aborted_reason,
        "completed_normally": records.completed_normally,
        "shared_clock": records.shared_clock,
        "full_state_available": records.full_state_available,
        "frame_aligned": records.frame_aligned,
    }


def _assert_arrays_readonly(records: DiagnosticRecords) -> None:
    for row in (*records.samples, *records.sends, *records.publishes):
        for value in row.values():
            if isinstance(value, np.ndarray):
                assert value.flags.writeable is False


def _read_csv_rows(path: Path) -> list[list[str]]:
    return list(csv.reader(path.read_text(encoding="utf-8").splitlines()))


@pytest.mark.parametrize("case", ["read_only_pass", "tracking_fail"])
def test_summary_full_contract_with_explicit_provenance(tmp_path: Path, case: str) -> None:
    """build_summary 与 S0 基点 summary 逐字节一致（剔除 artifacts 子树）。

    参数化 read_only_pass 与 tracking_fail：断言对象/键序/序列化文本与基点
    期望完全相同，且 write_summary 落盘文本一致并以换行结尾。
    """
    records = _records_for(case)
    config = _config_view_for(case)
    assert isinstance(config, DiagnosticConfigView)
    evaluation = _evaluation_for(case)

    summary = build_summary(
        records,
        config,
        evaluation,
        _PROVENANCE,
        send_accepted_code=_SEND_ACCEPTED,
    )

    expected_text, expected_obj = _summary_text_without_artifacts(case)
    actual_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    assert actual_text == expected_text
    assert summary == expected_obj
    assert list(summary) == list(expected_obj)
    assert "artifacts" not in summary
    assert "artifact_write_error" not in summary

    write_summary(tmp_path, summary)
    written = (tmp_path / "diagnostic_summary.json").read_text(encoding="utf-8")
    assert written == expected_text
    assert written.endswith("\n")



def test_raw_artifacts_values_and_empty_shapes(tmp_path: Path) -> None:
    """原始产物 3 CSV + NPZ 的列序、dtype/shape/值与空形状符合基点契约。

    遍历 tracking_fail/read_only_pass/no_records 三类证据逐字节比对 CSV、
    逐键比对 NPZ（含 NaN 哨兵与 (0,7)/(0,35) 空形状），并覆盖未知枚举的
    -1/NaN 哨兵与 code_name=UNKNOWN 降级。
    """
    for index, case in enumerate(("tracking_fail", "read_only_pass", "no_records")):
        records = _records_for(case)
        out = tmp_path / f"case_{index}_{case}"
        result = write_raw_artifacts(out, records, send_code_names=_SEND_CODE_NAMES)
        assert result == _ARTIFACTS
        assert sorted(path.name for path in out.iterdir()) == sorted(_ARTIFACTS.values())

        for filename, expected_text in _EXPECTED_CSV[case].items():
            assert (out / filename).read_text(encoding="utf-8") == expected_text, filename

        expected_npz = _EXPECTED_NPZ[case]
        assert len(expected_npz) == 22
        assert list(expected_npz)[:2] == ["records_format", "send_step"]
        assert list(expected_npz)[-1] == "pub_q_sdk_model_order"
        with np.load(out / _ARTIFACTS["npz"]) as npz:
            assert npz.files == list(expected_npz)
            for key, expected in expected_npz.items():
                actual = npz[key]
                assert actual.dtype == expected.dtype, key
                assert actual.shape == expected.shape, key
                # assert_array_equal 将 NaN 位置视为相等（NaN 哨兵语义）
                np.testing.assert_array_equal(actual, expected, err_msg=key)

        if case == "no_records":
            with np.load(out / _ARTIFACTS["npz"]) as npz:
                assert npz["send_step"].shape == (0,)
                assert npz["sample_q_model"].shape == (0, 7)
                assert npz["sample_dq_model"].shape == (0, 7)
                assert npz["sample_full_q"].shape == (0, 35)
                assert npz["sample_full_dq"].shape == (0, 35)
                assert npz["pub_q_sdk_model_order"].shape == (0, 7)
            samples_csv = _read_csv_rows(out / _ARTIFACTS["samples_csv"])
            assert len(samples_csv) == 1
            assert len(samples_csv[0]) == 9 + 7 + 7 + 35 + 35

    unknown_records = snapshot_records(
        samples=[
            {
                "t": 4.5,
                "q": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=np.float64),
                "dq": None,
                "full_q": None,
                "full_dq": None,
                "received_at": None,
                "source_time": None,
                "sequence": None,
                "mode_machine": None,
                "error": "未知采样",
                "model_error": None,
                "full_error": None,
            }
        ],
        sends=[
            {
                "step": 9,
                "call_started_at": 2.5,
                "call_returned_at": 2.7,
                "target": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float64),
                "code": 99,
            }
        ],
        publishes=[
            {
                "seq": 0,
                "session_id": 2,
                "kind": "mystery",
                "published_at": 3.5,
                "q_sdk": None,
                "mode_machine": 9,
                "success": False,
                "error": "未知发布",
            }
        ],
        status_events=[
            {
                "t": 5.0,
                "phase": "unknown_phase",
                "fault_reason": None,
                "stop_confirmed": False,
                "last_publish_at": None,
            }
        ],
        stop_info={
            "requested": False,
            "requested_at_s": None,
            "software_detected_at_s": None,
            "feedback_below_threshold_at_s": None,
            "stop_confirmed": None,
            "final_phase": "unknown_phase",
            "source": None,
        },
        reasons=("未知用例",),
        notes=(),
        aborted=False,
        aborted_reason=None,
        completed_normally=True,
        shared_clock=True,
        full_state_available=False,
        frame_aligned=False,
    )
    unknown_out = tmp_path / "unknown_sentinels"
    unknown_result = write_raw_artifacts(unknown_out, unknown_records, send_code_names=_SEND_CODE_NAMES)
    assert unknown_result == _ARTIFACTS
    with np.load(unknown_out / _ARTIFACTS["npz"]) as npz:
        np.testing.assert_array_equal(npz["pub_kind_code"], np.array([-1], dtype=np.int64))
        np.testing.assert_array_equal(npz["pub_success"], np.array([0], dtype=np.int64))
        np.testing.assert_array_equal(npz["sample_sequence"], np.array([-1], dtype=np.int64))
        assert npz["pub_q_sdk_model_order"].shape == (1, 7)
        assert np.isnan(npz["pub_q_sdk_model_order"]).all()
        assert npz["sample_dq_model"].shape == (1, 7)
        assert np.isnan(npz["sample_dq_model"]).all()
        assert npz["sample_full_q"].shape == (1, 35)
        assert np.isnan(npz["sample_full_q"]).all()
        assert np.isnan(npz["sample_received_at"]).all()
        assert np.isnan(npz["sample_source_time"]).all()
    publish_rows = _read_csv_rows(unknown_out / _ARTIFACTS["publish_csv"])
    assert publish_rows[0][:3] == ["seq", "session_id", "kind"]
    assert publish_rows[1][2] == "mystery"
    assert publish_rows[1][5] == "0"
    assert publish_rows[1][7:] == [""] * 7
    send_rows = _read_csv_rows(unknown_out / _ARTIFACTS["send_csv"])
    assert send_rows[1][4] == "UNKNOWN"
    assert send_rows[1][:4] == ["9", "2.5", "2.7", "99"]


def test_writer_does_not_mutate_inputs(tmp_path: Path) -> None:
    """写盘三个入口均不修改输入对象（records/config/evaluation/summary）。

    每次调用前后做指纹/深比较，并断言快照数组仍只读。
    """
    records = _records_for("tracking_fail")
    config = _config_view_for("tracking_fail")
    evaluation = _evaluation_for("tracking_fail")
    records_before = _records_fingerprint(records)
    config_before = copy.deepcopy(config.__dict__)
    evaluation_before = copy.deepcopy(evaluation)
    _assert_arrays_readonly(records)

    summary = build_summary(
        records,
        config,
        evaluation,
        _PROVENANCE,
        send_accepted_code=_SEND_ACCEPTED,
    )
    summary_before = copy.deepcopy(summary)
    assert _records_fingerprint(records) == records_before
    assert evaluation == evaluation_before
    assert config.__dict__ == config_before
    _assert_arrays_readonly(records)

    write_raw_artifacts(tmp_path / "raw", records, send_code_names=_SEND_CODE_NAMES)
    assert _records_fingerprint(records) == records_before
    assert evaluation == evaluation_before
    _assert_arrays_readonly(records)

    write_summary(tmp_path, summary)
    assert summary == summary_before
    expected_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    assert (tmp_path / "diagnostic_summary.json").read_text(encoding="utf-8") == expected_text
    assert _records_fingerprint(records) == records_before
    _assert_arrays_readonly(records)


def _raise_oserror(*args: Any, **kwargs: Any) -> Any:
    raise OSError("注入的写盘失败")


def test_each_artifact_write_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """任一写盘阶段异常都向上抛出，不被吞掉且不修改输入与 verdict。

    依次注入 mkdir、CSV open、np.savez、summary JSON open 失败，断言对应
    异常传播、目录/文件状态如实，且 records 指纹与 summary 保持不变。
    """
    records = _records_for("tracking_fail")

    # (1a) 目录创建失败：目标路径被普通文件占用 → mkdir 抛 FileExistsError
    blocked = tmp_path / "blocked"
    blocked.write_text("not a dir", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_raw_artifacts(blocked, records, send_code_names=_SEND_CODE_NAMES)
    assert blocked.is_file()

    # (1b) 目录创建失败：monkeypatch Path.mkdir 注入 OSError
    with monkeypatch.context() as patch:
        patch.setattr(Path, "mkdir", _raise_oserror)
        with pytest.raises(OSError, match="注入的写盘失败"):
            write_raw_artifacts(
                tmp_path / "mkdir_fail", records, send_code_names=_SEND_CODE_NAMES
            )

    # (2) CSV open 失败（仅对第一个 CSV 注入，验证异常不被吞掉）
    real_open = Path.open

    def _patched_open_csv(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "diagnostic_publish_records.csv":
            raise OSError("注入的 CSV 打开失败")
        return real_open(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", _patched_open_csv)
        with pytest.raises(OSError, match="CSV 打开失败"):
            write_raw_artifacts(
                tmp_path / "csv_fail", records, send_code_names=_SEND_CODE_NAMES
            )

    # (3) np.savez 失败
    with monkeypatch.context() as patch:
        patch.setattr(writing.np, "savez", _raise_oserror)
        with pytest.raises(OSError, match="注入的写盘失败"):
            write_raw_artifacts(
                tmp_path / "npz_fail", records, send_code_names=_SEND_CODE_NAMES
            )

    # (4) write_summary open 失败：异常上抛、不吞错、不改输入/verdict
    summary: dict[str, Any] = {
        "schema": "r1d_diagnostic_v1",
        "verdict": "pass",
        "reasons": [],
    }
    summary_before = copy.deepcopy(summary)

    def _patched_open_json(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "diagnostic_summary.json":
            raise OSError("注入的 JSON 打开失败")
        return real_open(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", _patched_open_json)
        with pytest.raises(OSError, match="JSON 打开失败"):
            write_summary(tmp_path, summary)
    assert summary == summary_before
    assert summary["verdict"] == "pass"
    assert not (tmp_path / "diagnostic_summary.json").exists()

    # 输入 records 在上面的全部失败路径中未被修改
    assert _records_fingerprint(records) == _records_fingerprint(_records_for("tracking_fail"))


# ---------------------------------------------------------------------------
# writer 导入门禁（M02）：完整 AST 扫描，覆盖相对导入与动态导入。
# 全部负例只做 ast.parse 与字符串拼接，**不执行**片段，因此不会真的 import 驱动。
# ---------------------------------------------------------------------------

# writing 模块所在包（相对导入解析基准：1 个点 = 本包，2 个点 = src.real）
_WRITING_PACKAGE = "src.real.r1d.diagnostics"
# 项目内部唯一允许的导入目标：纯数据层 records 与槽位常量 r1d_types
_ALLOWED_PROJECT_TARGETS = frozenset(
    {"src.real.r1d.diagnostics.records", "src.real.r1d.r1d_types"}
)
# 可能通过 ``from <包> import <子模块>`` 形式导入子模块的包路径（仅用于展开别名）
_PACKAGE_IMPORT_TARGETS = frozenset({"src.real.r1d.diagnostics"})
# 禁止的根模块：时钟、Git、进程/线程、网络、驱动/SDK/DDS、MuJoCo
_FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "time",
        "datetime",
        "tzdata",
        "subprocess",
        "multiprocessing",
        "threading",
        "socket",
        "http",
        "urllib",
        "requests",
        "ftplib",
        "ssl",
        "git",
        "unitree_sdk2py",
        "cyclonedds",
        "rclpy",
        "mujoco",
    }
)
_UNRESOLVED_DYNAMIC_MARKER = "无法静态解析的动态导入"


def _resolve_relative_module(level: int, module: str | None) -> str | None:
    """把相对导入（level 个点 + module）解析成绝对模块路径（无法解析返回 None）。"""
    parts = _WRITING_PACKAGE.split(".")
    drop = level - 1
    if drop >= len(parts):
        return None
    base = parts[: len(parts) - drop]
    if module:
        base.extend(module.split("."))
    return ".".join(base)


def _resolve_dynamic_literal(literal: str) -> str | None:
    """解析 ``__import__``/``import_module`` 的字符串字面量参数。"""
    if not literal.startswith("."):
        return literal
    level = len(literal) - len(literal.lstrip("."))
    return _resolve_relative_module(level, literal[level:] or None)


def _collect_import_violations(source: str) -> list[str]:
    """返回源码中违反 writer 导入边界的导入目标（空列表表示通过门禁）。

    覆盖 ``import``、绝对/相对 ``import from``（含 ``from 包 import 子模块``），
    以及字面量 ``__import__`` / ``importlib.import_module``；动态导入参数非
    字面量时显式报告为「无法静态解析的动态导入」而不是静默跳过。
    """
    tree = ast.parse(source)
    violations: list[str] = []

    def _check(target: str) -> None:
        root = target.split(".")[0]
        if root in _FORBIDDEN_IMPORT_ROOTS or (
            root == "src" and target not in _ALLOWED_PROJECT_TARGETS
        ):
            violations.append(target)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                if node.level == 0:
                    continue
                base = _resolve_relative_module(node.level, None)
                if base is None:
                    violations.append(
                        f"{_UNRESOLVED_DYNAMIC_MARKER}：相对导入层级 @ line {node.lineno}"
                    )
                    continue
                for alias in node.names:
                    _check(f"{base}.{alias.name}")
                continue
            resolved = (
                _resolve_relative_module(node.level, node.module)
                if node.level
                else node.module
            )
            if resolved is None:
                violations.append(
                    f"{_UNRESOLVED_DYNAMIC_MARKER}：相对导入层级 @ line {node.lineno}"
                )
                continue
            _check(resolved)
            if resolved in _PACKAGE_IMPORT_TARGETS:
                for alias in node.names:
                    _check(f"{resolved}.{alias.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            is_dynamic = (
                isinstance(func, ast.Name)
                and func.id in {"__import__", "import_module"}
            ) or (isinstance(func, ast.Attribute) and func.attr == "import_module")
            if not is_dynamic:
                continue
            if not node.args:
                violations.append(
                    f"{_UNRESOLVED_DYNAMIC_MARKER}：{ast.unparse(func)} 无参数 "
                    f"@ line {node.lineno}"
                )
                continue
            argument = node.args[0]
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                target = _resolve_dynamic_literal(argument.value)
                if target is None:
                    violations.append(
                        f"{_UNRESOLVED_DYNAMIC_MARKER}：{ast.unparse(argument)} "
                        f"@ line {node.lineno}"
                    )
                else:
                    _check(target)
            else:
                violations.append(
                    f"{_UNRESOLVED_DYNAMIC_MARKER}：{ast.unparse(func)} 参数非字面量 "
                    f"@ line {node.lineno}"
                )
    return violations


# 合法片段：writer 允许的依赖（stdlib/NumPy + 纯数据层 records/r1d_types），
# 含模块级与函数内相对导入；用于证明门禁不会把合规代码误判为违规。
_SAFE_IMPORT_BLOCK = '''"""合法 writer 依赖片段（仅解析，不执行）。"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.real.r1d.diagnostics.records import DiagnosticConfigView
from src.real.r1d.r1d_types import R1D_SLOT_COUNT


def _local() -> Any:
    from . import records
    from .records import DiagnosticRecords

    return records, DiagnosticRecords
'''

_DRIVER_IMPORT_TOP_LEVEL = """
import src.real.unitree_r1d_interface
"""
_DRIVER_IMPORT_IN_FUNCTION = """
def _inject() -> None:
    import src.real.unitree_r1d_interface
"""
_RELATIVE_EVALUATION_IMPORT = """
from . import evaluation
"""
_PACKAGE_EVALUATION_IMPORT = """
from src.real.diagnostics import evaluation
"""
_MODULE_EVALUATION_IMPORT = """
from src.real.diagnostics.evaluation import evaluate_diagnostic
"""
_LEGACY_INTEGRATION_IMPORT = """
import src.real.r1d_diagnostics
"""
_RELATIVE_DRIVER_IMPORT = """
from .. import r1d_driver
"""
_CLOCK_IMPORT = """
import time
"""
_SDK_IMPORT = """
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
"""
_DYNAMIC_DUNDER_IMPORT = """
import importlib

_MODULE = __import__("src.real.unitree_r1d_interface")
"""
_DYNAMIC_IMPORTLIB_IMPORT = """
import importlib

_MODULE = importlib.import_module("src.real.diagnostics.evaluation")
"""
_DYNAMIC_RELATIVE_IMPORT = """
import importlib

_MODULE = importlib.import_module(".evaluation")
"""
_DRIVER_IMPORT_TOP_LEVEL_NEW = """
import src.real.r1d.unitree_r1d_interface
"""
_DRIVER_IMPORT_IN_FUNCTION_NEW = """
def _inject() -> None:
    import src.real.r1d.unitree_r1d_interface
"""
_PACKAGE_EVALUATION_IMPORT_NEW = """
from src.real.r1d.diagnostics import evaluation
"""
_MODULE_EVALUATION_IMPORT_NEW = """
from src.real.r1d.diagnostics.evaluation import evaluate_diagnostic
"""
_LEGACY_INTEGRATION_IMPORT_NEW = """
import src.real.r1d.r1d_diagnostics
"""
_DYNAMIC_DUNDER_IMPORT_NEW = """
import importlib

_MODULE = __import__("src.real.r1d.unitree_r1d_interface")
"""
_DYNAMIC_IMPORTLIB_IMPORT_NEW = """
import importlib

_MODULE = importlib.import_module("src.real.r1d.diagnostics.evaluation")
"""


def test_writing_module_imports_no_clock_git_or_driver() -> None:
    """writing 模块不 import 旧诊断模块、评估层、时钟、Git、子进程或网络。

    AST 全树扫描（不再只看模块级），覆盖相对导入、``from 包 import 子模块``
    与字面量动态导入；允许集合见上方常量。
    """
    source = inspect.getsource(writing)
    assert _collect_import_violations(source) == []
    # 合法片段（LF/CRLF）与函数内相对导入必须通过门禁
    assert _collect_import_violations(_SAFE_IMPORT_BLOCK) == []
    crlf_source = _SAFE_IMPORT_BLOCK.replace(chr(10), chr(13) + chr(10))
    assert _collect_import_violations(crlf_source) == []

    # 保留原门禁的更宽断言：禁止集合与旧模块均不出现
    tree = ast.parse(source)
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    assert "src.real.r1d_diagnostics" not in modules
    assert "src.real.r1d.r1d_diagnostics" not in modules
    assert "src.real.r1d.unitree_r1d_interface" not in modules
    assert modules.isdisjoint({"time", "datetime", "subprocess", "socket", "git", "requests"})
    assert "tzdata" not in modules


# 旧路径负例保留（writing 也不得 import 旧 facade）；相对导入按新包解析基准
# （``_WRITING_PACKAGE = src.real.r1d.diagnostics``）报告违规目标，故 expected
# 使用解析后的新路径。新路径负例紧随其后，二者共同覆盖旧/新两种写法。
@pytest.mark.parametrize(
    ("fragment", "expected"),
    [
        (_DRIVER_IMPORT_TOP_LEVEL, "src.real.unitree_r1d_interface"),
        (_DRIVER_IMPORT_IN_FUNCTION, "src.real.unitree_r1d_interface"),
        (_RELATIVE_EVALUATION_IMPORT, "src.real.r1d.diagnostics.evaluation"),
        (_PACKAGE_EVALUATION_IMPORT, "src.real.diagnostics"),
        (_MODULE_EVALUATION_IMPORT, "src.real.diagnostics.evaluation"),
        (_LEGACY_INTEGRATION_IMPORT, "src.real.r1d_diagnostics"),
        (_RELATIVE_DRIVER_IMPORT, "src.real.r1d.r1d_driver"),
        (_CLOCK_IMPORT, "time"),
        (_SDK_IMPORT, "unitree_sdk2py.core.channel"),
        (_DYNAMIC_DUNDER_IMPORT, "src.real.unitree_r1d_interface"),
        (_DYNAMIC_IMPORTLIB_IMPORT, "src.real.diagnostics.evaluation"),
        (_DYNAMIC_RELATIVE_IMPORT, "src.real.r1d.diagnostics.evaluation"),
        (_DRIVER_IMPORT_TOP_LEVEL_NEW, "src.real.r1d.unitree_r1d_interface"),
        (_DRIVER_IMPORT_IN_FUNCTION_NEW, "src.real.r1d.unitree_r1d_interface"),
        (_PACKAGE_EVALUATION_IMPORT_NEW, "src.real.r1d.diagnostics.evaluation"),
        (_MODULE_EVALUATION_IMPORT_NEW, "src.real.r1d.diagnostics.evaluation"),
        (_LEGACY_INTEGRATION_IMPORT_NEW, "src.real.r1d.r1d_diagnostics"),
        (_DYNAMIC_DUNDER_IMPORT_NEW, "src.real.r1d.unitree_r1d_interface"),
        (
            _DYNAMIC_IMPORTLIB_IMPORT_NEW,
            "src.real.r1d.diagnostics.evaluation",
        ),
    ],
)
def test_writing_import_gate_rejects_forbidden_targets(
    fragment: str, expected: str
) -> None:
    """变异负例：顶层/函数内/相对/动态导入禁止目标必须被门禁拒绝。"""
    violations = _collect_import_violations(_SAFE_IMPORT_BLOCK + fragment)
    assert expected in violations, (expected, violations)


def test_writing_import_gate_reports_unresolved_dynamic_imports() -> None:
    """无法静态解析的动态导入必须显式报告（不得静默视为通过）。"""
    fragment = """
import importlib

_MODULE_NAME = "evaluation"

_MODULE = importlib.import_module(_MODULE_NAME)
"""
    violations = _collect_import_violations(_SAFE_IMPORT_BLOCK + fragment)
    assert any(_UNRESOLVED_DYNAMIC_MARKER in item for item in violations), violations
    fragment_dunder = """
_NAME = "x"

_MODULE = __import__(_NAME)
"""
    violations_dunder = _collect_import_violations(_SAFE_IMPORT_BLOCK + fragment_dunder)
    assert any(
        _UNRESOLVED_DYNAMIC_MARKER in item for item in violations_dunder
    ), violations_dunder


def test_format_constants_match_protocol_sources() -> None:
    """写盘格式常量必须与协议/配置事实来源一致（防漂移）。"""
    from src.real.r1d.r1d_config import R1D_ARM_JOINT_COUNT
    from src.real.r1d.r1d_types import R1D_SLOT_COUNT

    assert writing._ARM_JOINT_COUNT == R1D_ARM_JOINT_COUNT == 7
    assert writing._FULL_STATE_COUNT == R1D_SLOT_COUNT == 35


# ===========================================================================
# S3：r1d_records_v2 真实调用时刻的写盘门禁与格式标识
# ===========================================================================


def _records_with_send_override(**overrides: Any) -> DiagnosticRecords:
    """复制 tracking_fail 记录并覆写首条发送行的调用时刻（写盘负例）。"""
    from dataclasses import replace

    records = _records_for("tracking_fail")
    sends = [dict(row) for row in records.sends]
    sends[0].update(overrides)
    return replace(records, sends=tuple(sends))


def _acceptance_records_for(records: DiagnosticRecords) -> Any:
    """把项目侧证据快照包装为验收证据快照（写盘门禁负例用）。"""
    from src.real.r1d.diagnostics.records import (
        AcceptanceAttemptIdentity,
        snapshot_acceptance_records,
    )

    return snapshot_acceptance_records(
        attempt=AcceptanceAttemptIdentity(
            attempt_id="writer-gate",
            case="read_only",
            side="left",
            created_at_utc="2026-11-26T00:00:00+00:00",
        ),
        diagnostic=records,
        sdk_events=[],
        sdk_payloads=[],
        observer_error_count=0,
        sdk_evidence_available=True,
    )


_WRITER_NAMES = ("raw_artifacts", "acceptance_artifacts")


def _write_with_invalid_times(
    writer_name: str, output_dir: Path, records: DiagnosticRecords
) -> None:
    """按 writer 走同一非法时刻输入（两个入口都必须先拒绝、零 IO）。"""
    if writer_name == "raw_artifacts":
        write_raw_artifacts(output_dir, records, send_code_names=_SEND_CODE_NAMES)
        return
    writing.write_acceptance_artifacts(
        output_dir,
        _acceptance_records_for(records),
        send_code_names=_SEND_CODE_NAMES,
    )


@pytest.mark.parametrize("writer_name", _WRITER_NAMES)
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"call_started_at": None}, "缺少 call_started_at"),
        ({"call_started_at": math.nan}, "非有限"),
        ({"call_returned_at": math.inf}, "非有限"),
        ({"call_returned_at": 10.0004}, "早于"),
    ],
)
def test_write_rejects_invalid_send_call_times_before_any_io(
    tmp_path: Path, writer_name: str, overrides: dict[str, Any], match: str
) -> None:
    """发送时刻未知/非有限/逆序：两条写盘入口均在目录创建前拒绝（零 IO）。"""
    records = _records_with_send_override(**overrides)
    output_dir = tmp_path / "rejected"
    with pytest.raises(ValueError, match=match):
        _write_with_invalid_times(writer_name, output_dir, records)
    assert not output_dir.exists()


@pytest.mark.parametrize("writer_name", _WRITER_NAMES)
def test_write_rejects_invalid_times_without_touching_existing_dir(
    tmp_path: Path, writer_name: str
) -> None:
    """已有输出目录：校验先于任何打开/创建，既有文件逐字节不变。"""
    records = _records_with_send_override(call_returned_at=math.nan)
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    marker = output_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in output_dir.iterdir()}
    with pytest.raises(ValueError, match="非有限"):
        _write_with_invalid_times(writer_name, output_dir, records)
    after = {path.name: path.read_bytes() for path in output_dir.iterdir()}
    assert after == before


@pytest.mark.parametrize("writer_name", _WRITER_NAMES)
def test_write_rejects_invalid_times_without_mutating_input_records(
    tmp_path: Path, writer_name: str
) -> None:
    """拒绝路径不得改写输入记录行/数组（写盘只消费快照副本）。"""
    records = _records_with_send_override(call_returned_at=math.inf)
    before = [
        (
            row["step"],
            row["call_started_at"],
            row["call_returned_at"],
            row["code"],
            np.array(row["target"], copy=True),
        )
        for row in records.sends
    ]
    with pytest.raises(ValueError, match="非有限"):
        _write_with_invalid_times(writer_name, tmp_path / "rejected", records)
    after = [
        (
            row["step"],
            row["call_started_at"],
            row["call_returned_at"],
            row["code"],
            np.array(row["target"], copy=True),
        )
        for row in records.sends
    ]
    assert [row[:4] for row in after] == [row[:4] for row in before]
    assert all(
        np.array_equal(left[4], right[4])
        for left, right in zip(after, before, strict=True)
    )


def test_r1d_records_v2_marks_send_csv_npz_and_summary(tmp_path: Path) -> None:
    """新写入产物显式携带 r1d_records_v2：CSV 表头、NPZ 标量与摘要根键。"""
    from src.real.r1d.diagnostics.records import R1D_RECORDS_FORMAT

    records = _records_for("tracking_fail")
    result = write_raw_artifacts(
        tmp_path / "raw", records, send_code_names=_SEND_CODE_NAMES
    )

    out = tmp_path / "raw"
    assert result["send_csv"] == "diagnostic_send_log.csv"
    header = (out / result["send_csv"]).read_text(
        encoding="utf-8"
    ).splitlines()[0]
    assert header == (
        "step,call_started_at,call_returned_at,code,code_name,"
        "target_model_0,target_model_1,target_model_2,target_model_3,"
        "target_model_4,target_model_5,target_model_6"
    )
    with np.load(out / result["npz"]) as npz:
        assert npz["records_format"].item() == R1D_RECORDS_FORMAT
        assert "send_accepted_at" not in npz
        assert npz["send_call_started_at"].tolist() == [10.0005, 10.0025]
        assert npz["send_call_returned_at"].tolist() == [10.0007, 10.0027]

    summary = build_summary(
        records,
        _config_view_for("tracking_fail"),
        _evaluation_for("tracking_fail"),
        _PROVENANCE,
        send_accepted_code=_SEND_ACCEPTED,
    )
    assert list(summary)[:2] == ["schema", "records_format"]
    assert summary["records_format"] == R1D_RECORDS_FORMAT
