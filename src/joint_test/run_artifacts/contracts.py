"""运行产物契约层：公开常量、内部状态/产物常量与 PointContext。

本模块是 ``run_artifacts`` 的依赖根：只依赖标准库与 ``src.joint_test.types``，
不导入包内其他模块，供 normalization/metadata/persistence/provenance/context
共同引用。:class:`PointContext` 的 ``_run`` 字段仅以结构协议
:class:`_RunContextRef` 注解，避免契约层与 ``context`` 模块形成类型层回边。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Final, Protocol

from src.joint_test.types import AnalysisConfig

# ── 公开契约常量 ──

#: 运行清单 schema 标识（写入 manifest.json["schema"]）。
MANIFEST_SCHEMA: Final[str] = "joint_tracking_run_v1"


#: 运行期配置文件名（相对运行目录）。
CONFIG_FILE_NAME: Final[str] = "config.json"


#: 运行清单文件名（相对运行目录）。
MANIFEST_FILE_NAME: Final[str] = "manifest.json"


#: 单点指标文件名（相对点目录）。
METRICS_FILE_NAME: Final[str] = "metrics.json"


#: J2a 分析契约版本；运行级分析版本在 config.json 中显式记录。
ANALYSIS_CONTRACT_VERSION: Final[str] = "joint_tracking_v2"


# 运行模式：单次 / 扫频 / 批量。
_RUN_MODES: Final[frozenset[str]] = frozenset({"single", "sweep", "batch"})


# 运行状态（manifest.status）。
_RUN_STATUS_RUNNING: Final[str] = "running"


_RUN_STATUS_COMPLETED: Final[str] = "completed"


_RUN_STATUS_FAILED: Final[str] = "failed"


_RUN_STATUS_ABORTED: Final[str] = "aborted"


_FINISH_STATUSES: Final[frozenset[str]] = frozenset(
    {_RUN_STATUS_COMPLETED, _RUN_STATUS_FAILED, _RUN_STATUS_ABORTED}
)


# 汇总/扫频产物名（与既有 CLI/批量入口登记名一致；builder 据此声明必需产物）。
_BODE_ARTIFACT_NAME: Final[str] = "bode"


_RESULTS_CSV_ARTIFACT_NAME: Final[str] = "results_csv"


_ALL_JOINTS_BODE_ARTIFACT_NAME: Final[str] = "all_joints_bode"


_BANDWIDTH_SUMMARY_ARTIFACT_NAME: Final[str] = "bandwidth_summary"


# 点状态。
_POINT_STATUS_RUNNING: Final[str] = "running"


_POINT_STATUS_COMPLETED: Final[str] = "completed"


_POINT_STATUS_FAILED: Final[str] = "failed"


_POINT_STATUS_ABORTED: Final[str] = "aborted"


_POINT_STATUS_NOT_RUN: Final[str] = "not_run"


# 运行级有效输出选项的完整键集合（缺一不可，保证保存语义可追溯）。
_OUTPUT_OPTION_KEYS: Final[tuple[str, ...]] = (
    "save_npz",
    "save_csv",
    "save_png",
    "print_metrics",
    "realtime_plot",
)


# metadata 允许的顶层键（严格白名单，避免把环境变量/凭据写入运行目录）。
_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "mode",
        "plan",
        "output_options",
        "base_q",
        "analysis_config",
        "analysis_version",
        "batch_config_source",
        "required_artifacts",
    }
)


# WaveformConfig 的完整字段集合，顺序与 dataclass 定义一致。
_WAVEFORM_FIELDS: Final[tuple[str, ...]] = (
    "waveform",
    "joint_idx",
    "frequency_hz",
    "amplitude_rad",
    "offset_rad",
    "duration_s",
    "end_frequency_hz",
    "step_target_rad",
)


# 计划条目必须显式给出的字段（声明语义完整，不允许缺省）。
_PLAN_ENTRY_KEYS: Final[frozenset[str]] = frozenset(
    {"effective_config", "backend", "dt", "speed_ratio"}
)


# AnalysisConfig 字段名由 dataclass 推导，避免在 Python 侧复制第二份字段清单。
_ANALYSIS_FIELD_NAMES: Final[tuple[str, ...]] = tuple(
    item.name for item in fields(AnalysisConfig)
)


# 运行 ID / 产物名只允许单级安全名称（拒绝路径穿越与控制字符）。
_SAFE_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
)


# git 只读探测超时（秒）。
_GIT_TIMEOUT_S: Final[float] = 10.0


# 自动运行 ID 的最大重试次数（uuid 碰撞概率可忽略，仅作防御）。
_RUN_ID_MAX_ATTEMPTS: Final[int] = 16


# ── 公开数据结构 ──


class _RunContextRef(Protocol):
    """``RunContext`` 的结构引用协议（仅用于类型注解，不产生运行期依赖）。"""


@dataclass
class PointContext:
    """已分配实验点的身份。

    Attributes:
        point_id: 递增点编号（``000001`` 起，按执行顺序）。
        path: 点目录绝对路径（``<run>/points/<point_id>``）。
        sweep_id: 所属扫频编号；不属于扫频时为 None。
        status: 点状态（``running``/``completed``/``failed``/``aborted``）。
    """

    point_id: str
    path: Path
    sweep_id: str | None = None
    status: str = _POINT_STATUS_RUNNING
    _run: _RunContextRef | None = field(default=None, repr=False, compare=False)
    _plan_index: int = field(default=0, repr=False, compare=False)
    # 已成功写入磁盘的点级文件事实（逻辑名 → 相对运行目录路径）。由实际写入者
    # （complete_point 的 metrics.json、fail_point 的显式成功文件）登记；与
    # manifest 终态写成功解耦，manifest 临时写失败时仍保留，供后续失败收尾/
    # finish 消费。禁止扫描目录推断。
    _confirmed_files: dict[str, str] = field(
        default_factory=dict, repr=False, compare=False,
    )
