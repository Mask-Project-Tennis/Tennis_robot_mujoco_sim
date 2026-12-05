"""R1D 分级验收执行器（S4 切片：只读用例）。

本模块是验收工具与驱动之间的集成边界：接收**已注入传输层**的
``UnitreeR1DInterface``（驱动必须处于 CLOSED），为单次尝试建立独立输出目录，
安装默认关闭的 SDK 观察钩子，按用例执行“连接 → 采集 → 清理”的完整生命周期，
再把项目侧证据与 SDK 原始事件快照交给纯评估层判定并写盘。

S5 已实现用例：``read_only``（只订阅、不接管、不发布）、``hold``（实测
锚点保持 + 漂移阈值）、``point_to_point``（实测锚点 + 冻结增量的升余弦平滑
目标）、``stop``（请求发布—反馈确认—退出阶段证据）。

S6 追加关节跟踪用例：``single_joint``（恰移动冻结 ``deltas_rad`` 中唯一非零
关节）、``multi_joint``（``joint_sequence_mode`` 显式区分逐关节 ``sequential``
与同臂 ``simultaneous``）。两类用例的目标向量**恒为模型序 7 维**：选中关节按
冻结增量做固定参数升余弦，未选关节目标恒等于本次实测锚点；整机其余 28 个 SDK
槽位仍由构造期冻结的 slot policies 保持，不因验收而改写。逐关节误差按“真实
发布时刻 → 严格晚于它的最早反馈”配对计算并逐关节判阈（不取平均掩盖）；序列
中任一关节失败立即终止，不自动进入下一关节（下一个 attempt 必须重新读取新鲜
锚点并重跑完整预检）。

纪律：

- 输入驱动 CLOSED：本模块拥有“连接→清理”生命周期，不接受已运行驱动；
- 控制周期唯一来源是 hardware 配置（``timing.control_period_s``），本模块不接受
  调用方另给周期；运动参数缺失/非法在 ``R1DAcceptanceConfig`` 构造期拒绝；
- 输出目录已存在必须拒绝覆盖（``FileExistsError``）；
- 观察钩子默认关闭；安装后失败只计数并记日志，不改变驱动返回/异常/停止语义；
- 写盘失败返回失败（verdict 降级 fail 并记录 ``artifact_write_error``），不得标 pass；
- import 期不初始化 SDK、不启动线程、不加载模型、不写盘。
"""

from __future__ import annotations

import importlib.metadata
import logging
import math
import platform
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.real.r1d.diagnostics.acceptance_config import (
    R1D_ACCEPTANCE_CASE_MOTION_MODES,
    R1D_ACCEPTANCE_CASES,
    R1D_ACCEPTANCE_MOTION_MODES,
    R1D_ACCEPTANCE_SCHEMA_VERSION,
    R1DAcceptanceTemplateConfig,
    file_sha256,
)
from src.real.r1d.diagnostics.evaluation import (
    _JOINT_TRACKING_WAVEFORM_CONTINUOUS,
    ACCEPTANCE_REQUIRED_THRESHOLDS,
    _build_joint_tracking_evidence,
    _evaluate_continuous_joint_window,
    _evaluate_joint_phase,
    _joint_ramp_phases,
    _joint_tracking_total_duration,
    _JointRampPhase,
    evaluate_acceptance,
)
from src.real.r1d.diagnostics.records import (
    AcceptanceAttemptIdentity,
    AcceptanceProvenance,
    PublishRecord,
    SampleRecord,
    SdkCallEventRecord,
    SdkPublishPayloadRecord,
    SendRecord,
    StatusEvent,
    StopInfo,
    snapshot_acceptance_records,
    snapshot_records,
)
from src.real.r1d.diagnostics.writing import (
    build_acceptance_summary,
    write_acceptance_artifacts,
    write_acceptance_summary,
)
from src.real.r1d.r1d_config import (
    R1DHardwareConfig,
    validate_r1d_hardware_config,
)
from src.real.r1d.r1d_diagnostics import _git_commit_sha
from src.real.r1d.r1d_types import (
    R1DSdkCallEvent,
    R1DSdkEventSource,
    R1DSdkPublishPayload,
    R1DStateFrame,
)
from src.real.r1d.unitree_r1d_interface import (
    SEND_ACCEPTED,
    SEND_REJECT_INVALID_TARGET,
    SEND_REJECT_LATCHED,
    SEND_REJECT_PHASE,
    UnitreeR1DInterface,
)
from src.robot.robot_profile import RobotProfile

logger = logging.getLogger(__name__)

# 验收 schema 版本（与摘要 schema ``r1d_acceptance_v1`` 对应）由
# ``diagnostics.acceptance_config`` 冻结，本模块直接复用同一常量。

# SDK 身份（与 manifest 冻结 commit 一致；摘要 provenance.sdk_version 取值）。
R1D_ACCEPTANCE_SDK_IDENTITY = (
    "unitree_sdk2py@814556d15970dd2ecf1c9984e845ca02ab07e206"
)

# 已实现的用例（顺序即报告顺序）。
R1D_ACCEPTANCE_IMPLEMENTED_CASES: tuple[str, ...] = (
    "read_only",
    "hold",
    "point_to_point",
    "stop",
    "single_joint",
    "multi_joint",
)

# 关节跟踪用例（S6）：选中关节集由模板冻结的 deltas_rad 非零项按模型序派生。
R1D_ACCEPTANCE_JOINT_TRACKING_CASES: tuple[str, ...] = (
    "single_joint",
    "multi_joint",
)

# multi_joint 的执行语义（显式冻结，不允许默认值掩盖选择）。
R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES: tuple[str, ...] = (
    "sequential",
    "simultaneous",
)


# 单侧模型关节数（模型序 7 关节；与 r1d_config.R1D_ARM_JOINT_COUNT 一致）。
R1D_ACCEPTANCE_ARM_JOINT_COUNT = 7

# 整机状态维度 = 模型序 7 关节位置 + 7 关节速度（interface.get_arm_state 契约）。
_ARM_STATE_SIZE = 2 * R1D_ACCEPTANCE_ARM_JOINT_COUNT

# 默认等待实现的时间片（软件参数，非实机控制参数）。
_DEFAULT_WAIT_SLICE_S = 0.0005

# 发送返回码 → 具名常量（与旧诊断写盘口径一致；供 CSV 可读）。
_ACCEPTANCE_SEND_CODE_NAMES: dict[int, str] = {
    SEND_ACCEPTED: "SEND_ACCEPTED",
    SEND_REJECT_PHASE: "SEND_REJECT_PHASE",
    SEND_REJECT_INVALID_TARGET: "SEND_REJECT_INVALID_TARGET",
    SEND_REJECT_LATCHED: "SEND_REJECT_LATCHED",
}


# ---------------------------------------------------------------------------
# 本次尝试配置（验证后的纯数据）
# ---------------------------------------------------------------------------


def _require_positive_finite(value: Any, name: str) -> float:
    """要求数值为正有限浮点数（拒绝 bool/NaN/Inf/非正）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"验收配置字段 {name} 必须是数值，实际 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"验收配置字段 {name} 必须是有限数值，实际 {value!r}")
    if number <= 0.0:
        raise ValueError(f"验收配置字段 {name} 必须为正数，实际 {value!r}")
    return number


def _check_optional_threshold(value: float | None, name: str) -> None:
    """阈值若已给出则必须是正有限数值。"""
    if value is not None:
        _require_positive_finite(value, name)


def _check_vector(value: tuple[float, ...] | None, name: str) -> None:
    """向量若已给出必须是 7 项有限数值。"""
    if value is None:
        return
    if not isinstance(value, tuple) or len(value) != R1D_ACCEPTANCE_ARM_JOINT_COUNT:
        raise ValueError(
            f"验收配置字段 {name} 必须是长度 {R1D_ACCEPTANCE_ARM_JOINT_COUNT} 的元组或 None"
        )
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"验收配置字段 {name}[{index}] 必须是数值")
        if not math.isfinite(float(item)):
            raise ValueError(f"验收配置字段 {name}[{index}] 必须是有限数值")


@dataclass(frozen=True)
class R1DAcceptanceConfig:
    """一次验收尝试的已验证配置（构造即校验，失败早于 transport 构造）。

    本类只承载“本次尝试要做什么 + 用什么阈值判定 + 配置来源”，不持有驱动、
    时钟或输出目录。控制周期取自 hardware 配置（唯一来源），本类不做默认值。

    Args:
        schema_version: 验收配置 schema 版本（必须为 1）。
        case: 验收用例（``R1D_ACCEPTANCE_CASES`` 之一）。
        side: 机体侧（``left``/``right``）。
        joint_names: 模型关节名（模型序 7 项）。
        control_period_s: 控制周期（秒；来自 hardware ``timing.control_period_s``）。
        duration_s: 用例时长（秒）。
        sample_period_s: 采样周期（秒）。
        motion_mode: 运动执行方式（``hold``/``point_to_point``/``wave``；非运动用例 None）。
        target_rad: 目标位姿（模型序 7 关节，rad）。
        deltas_rad: 逐关节增量（模型序 7 关节，rad）。
        amplitude_rad: 单关节正弦幅值（rad）。
        frequency_hz: 单关节正弦频率（Hz）。
        position_reached_rad: 到位容差（rad）。
        tracking_error_limit_rad: 跟踪误差 RMS 上限（rad）。
        stop_confirm_dq_rad_s: 停止确认速度阈值（rad/s）。
        stop_latency_limit_s: 停止确认延迟上限（秒）。
        publish_deadline_s: 发布间隔期限（秒）。
        joint_signs: 关节手性（模型序 7 项，±1）。
        joint_offsets_rad: 关节零位偏置（模型序 7 项，rad）。
        source_template_path: 验收模板路径（冻结来源）。
        source_template_sha256: 验收模板内容哈希。
        source_hardware_config_path: hardware 配置路径（冻结来源）。
        source_hardware_config_sha256: hardware 配置内容哈希。
        frozen_at: 配置冻结时刻（ISO 文本）。
        frozen_by: 冻结操作人/角色。
        joint_sequence_mode: ``multi_joint`` 的执行语义（``sequential`` 逐关节 /
            ``simultaneous`` 同臂同步）；其它用例必须为 None。该字段由
            ``build_r1d_acceptance_config`` 的 keyword-only 参数显式注入
            （模板 YAML 不承载它，避免改动 S4 冻结的模板键集合）。

    Raises:
        ValueError: 任一字段缺失、非法，或按用例缺少必需运动参数/阈值。
    """

    schema_version: int
    case: str
    side: str
    joint_names: tuple[str, ...]
    control_period_s: float
    duration_s: float
    sample_period_s: float
    motion_mode: str | None
    target_rad: tuple[float, ...] | None
    deltas_rad: tuple[float, ...] | None
    amplitude_rad: float | None
    frequency_hz: float | None
    position_reached_rad: float | None
    tracking_error_limit_rad: float | None
    stop_confirm_dq_rad_s: float | None
    stop_latency_limit_s: float | None
    publish_deadline_s: float | None
    joint_signs: tuple[float, ...] | None
    joint_offsets_rad: tuple[float, ...] | None
    source_template_path: str
    source_template_sha256: str
    source_hardware_config_path: str
    source_hardware_config_sha256: str
    frozen_at: str
    frozen_by: str
    # 追加字段（带默认值，既有调用点逐位不变）：multi_joint 执行语义。
    joint_sequence_mode: str | None = None

    def __post_init__(self) -> None:
        """构造期纯校验（不访问驱动/SDK/文件系统/时钟）。"""
        if isinstance(self.schema_version, bool) or not isinstance(
            self.schema_version, int
        ):
            raise TypeError("验收配置字段 schema_version 必须是整数")
        if self.schema_version != R1D_ACCEPTANCE_SCHEMA_VERSION:
            raise ValueError(
                f"验收配置 schema_version={self.schema_version} 不受支持："
                f"仅支持 {R1D_ACCEPTANCE_SCHEMA_VERSION}"
            )
        if self.case not in R1D_ACCEPTANCE_CASES:
            raise ValueError(
                f"验收配置字段 case={self.case!r} 非法："
                f"允许 {', '.join(R1D_ACCEPTANCE_CASES)}"
            )
        if self.side not in ("left", "right"):
            raise ValueError(
                f"验收配置字段 side={self.side!r} 非法：允许 left/right"
            )
        if not isinstance(self.joint_names, tuple) or len(
            self.joint_names
        ) != R1D_ACCEPTANCE_ARM_JOINT_COUNT:
            raise ValueError(
                "验收配置字段 joint_names 必须是长度 "
                f"{R1D_ACCEPTANCE_ARM_JOINT_COUNT} 的元组"
            )
        if any(not isinstance(name, str) or not name for name in self.joint_names):
            raise ValueError("验收配置字段 joint_names 必须是非空字符串元组")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("验收配置字段 joint_names 不得重复")

        _require_positive_finite(self.control_period_s, "control_period_s")
        _require_positive_finite(self.duration_s, "duration_s")
        sample_period_s = _require_positive_finite(
            self.sample_period_s, "sample_period_s"
        )
        if sample_period_s > float(self.duration_s):
            raise ValueError(
                "验收配置字段 sample_period_s 不得大于 duration_s"
            )

        _check_vector(self.target_rad, "target_rad")
        _check_vector(self.deltas_rad, "deltas_rad")
        _check_vector(self.joint_offsets_rad, "joint_offsets_rad")
        if self.joint_signs is not None:
            _check_vector(self.joint_signs, "joint_signs")
            assert self.joint_signs is not None
            for index, sign in enumerate(self.joint_signs):
                if float(sign) not in (-1.0, 1.0):
                    raise ValueError(
                        f"验收配置字段 joint_signs[{index}] 必须是 ±1，实际 {sign!r}"
                    )
        for name in (
            "amplitude_rad",
            "frequency_hz",
            "position_reached_rad",
            "tracking_error_limit_rad",
            "stop_confirm_dq_rad_s",
            "stop_latency_limit_s",
            "publish_deadline_s",
        ):
            _check_optional_threshold(getattr(self, name), name)
        for name in (
            "source_template_path",
            "source_template_sha256",
            "source_hardware_config_path",
            "source_hardware_config_sha256",
            "frozen_at",
            "frozen_by",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"验收配置字段 {name} 必须是非空字符串")

        self._check_case_requirements()

    def _check_case_requirements(self) -> None:
        """按用例冻结值校验运动参数与必需阈值（缺失即拒绝，不给默认值）。"""
        motion_parameters = (
            self.target_rad,
            self.deltas_rad,
            self.amplitude_rad,
            self.frequency_hz,
        )
        if self.case == "read_only":
            if self.motion_mode is not None or any(
                value is not None for value in motion_parameters
            ):
                raise ValueError(
                    "read_only 用例不接受运动参数（motion_mode/target_rad/"
                    "deltas_rad/amplitude_rad/frequency_hz 必须为 None）"
                )
            if any(
                getattr(self, name) is not None
                for name in ACCEPTANCE_REQUIRED_THRESHOLDS["read_only"]
            ):
                raise ValueError("read_only 用例不依赖验收阈值，阈值必须为 None")
            if self.joint_signs is not None or self.joint_offsets_rad is not None:
                raise ValueError(
                    "read_only 用例不使用跟踪换算，joint_signs/"
                    "joint_offsets_rad 必须为 None"
                )
            if self.joint_sequence_mode is not None:
                raise ValueError(
                    "read_only 用例不使用关节序列语义，joint_sequence_mode 必须为 None"
                )
            return

        if self.motion_mode not in R1D_ACCEPTANCE_MOTION_MODES:
            raise ValueError(
                f"运动用例 {self.case} 必须冻结 motion_mode"
                f"（{', '.join(R1D_ACCEPTANCE_MOTION_MODES)}），"
                f"实际 {self.motion_mode!r}"
            )
        allowed_modes = R1D_ACCEPTANCE_CASE_MOTION_MODES[self.case]
        if self.motion_mode not in allowed_modes:
            raise ValueError(
                f"用例 {self.case} 不允许 motion_mode={self.motion_mode!r}"
                f"（允许：{', '.join(allowed_modes)}）"
            )
        if self.case in R1D_ACCEPTANCE_JOINT_TRACKING_CASES:
            self._check_joint_tracking_requirements()
        elif self.joint_sequence_mode is not None:
            raise ValueError(
                f"用例 {self.case} 不使用关节序列语义，"
                f"joint_sequence_mode 必须为 None，实际 {self.joint_sequence_mode!r}"
            )
        elif self.motion_mode == "hold":
            if self.target_rad is None or self.deltas_rad is not None:
                raise ValueError("hold 用例必须给出 target_rad，且不得给 deltas_rad")
        elif self.motion_mode == "point_to_point":
            if self.target_rad is None or self.deltas_rad is None:
                raise ValueError(
                    "point_to_point 用例必须同时给出 target_rad 与 deltas_rad"
                )
        else:  # wave
            if self.amplitude_rad is None or self.frequency_hz is None:
                raise ValueError(
                    "wave 用例必须同时给出 amplitude_rad 与 frequency_hz"
                )
            if self.target_rad is not None or self.deltas_rad is not None:
                raise ValueError(
                    "wave 用例不得给 target_rad/deltas_rad（锚点取自实测状态）"
                )
        missing = [
            name
            for name in ACCEPTANCE_REQUIRED_THRESHOLDS[self.case]
            if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(
                f"运动用例 {self.case} 缺少必需阈值：{', '.join(missing)}"
                "（未冻结阈值时只能采集数据，不允许构造本次尝试配置）"
            )
        if self.joint_signs is None or self.joint_offsets_rad is None:
            raise ValueError(
                "运动用例必须给出 joint_signs 与 joint_offsets_rad"
                "（取自已核验的 hardware calibration）"
            )

    def _check_joint_tracking_requirements(self) -> None:
        """校验 single_joint/multi_joint 的冻结关节集与执行语义（缺失即拒绝）。"""
        if self.case == "single_joint" and self.motion_mode == "wave":
            # plan §1 第 6 条“单关节连续”：幅值/频率冻结，被选中关节由
            # deltas_rad 唯一非零项确定，扫掠幅度不得超过该关节冻结增量绝对值。
            self._check_single_joint_wave_requirements()
            return
        if self.motion_mode != "point_to_point":
            raise ValueError(
                f"用例 {self.case} 必须冻结 motion_mode=point_to_point"
                f"（实测锚点 + 冻结增量 + 升余弦轨迹），实际 {self.motion_mode!r}"
            )
        if self.target_rad is None or self.deltas_rad is None:
            raise ValueError(
                f"用例 {self.case} 必须同时给出 target_rad 与 deltas_rad"
                "（目标/增量是冻结事实，不得由调用方临时生成）"
            )
        selected = self.selected_joint_indices()
        if self.case == "single_joint":
            if self.joint_sequence_mode is not None:
                raise ValueError(
                    "single_joint 不使用 joint_sequence_mode（单关节天然单相），"
                    f"必须为 None，实际 {self.joint_sequence_mode!r}"
                )
            if len(selected) != 1:
                raise ValueError(
                    "single_joint 的 deltas_rad 必须恰有 1 个非零项（模型序），"
                    f"实际 {len(selected)} 个：{list(selected)!r}"
                )
            return
        if self.joint_sequence_mode not in R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES:
            raise ValueError(
                "multi_joint 必须显式冻结 joint_sequence_mode"
                f"（{'/'.join(R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES)}），"
                f"实际 {self.joint_sequence_mode!r}"
                "（不接受默认值掩盖逐关节/同步语义）"
            )
        if len(selected) < 2:
            raise ValueError(
                "multi_joint 的 deltas_rad 必须至少 2 个非零项（模型序），"
                f"实际 {len(selected)} 个：{list(selected)!r}"
            )

    def _check_single_joint_wave_requirements(self) -> None:
        """校验 single_joint 的连续正弦（wave）冻结参数（缺失/矛盾即拒绝）。"""
        if self.joint_sequence_mode is not None:
            raise ValueError(
                "single_joint 的 wave 执行不使用 joint_sequence_mode，"
                f"必须为 None，实际 {self.joint_sequence_mode!r}"
            )
        if self.amplitude_rad is None or self.frequency_hz is None:
            raise ValueError(
                "single_joint 的 wave 执行必须同时给出 amplitude_rad 与 frequency_hz"
                "（连续正弦的幅值/频率是冻结事实，不得由调用方临时生成）"
            )
        if self.target_rad is not None:
            raise ValueError(
                "single_joint 的 wave 执行不得给 target_rad"
                "（连续正弦以实测锚点为中心，不用固定目标）"
            )
        if self.deltas_rad is None:
            raise ValueError(
                "single_joint 的 wave 执行必须给出 deltas_rad 以冻结被选中关节"
                "（deltas_rad 恰 1 个非零项；数值本身不参与正弦幅值）"
            )
        selected = self.selected_joint_indices()
        if len(selected) != 1:
            raise ValueError(
                "single_joint 的 deltas_rad 必须恰有 1 个非零项（模型序），"
                f"实际 {len(selected)} 个：{list(selected)!r}"
            )
        amplitude = float(self.amplitude_rad)
        delta = abs(float(self.deltas_rad[selected[0]]))
        if amplitude > delta * (1.0 + 1e-9):
            raise ValueError(
                f"single_joint 的 wave 幅值 {amplitude:.6f} rad 超过被选中关节"
                f"冻结增量绝对值 {delta:.6f} rad（连续正弦扫掠不得超出冻结受限增量）"
            )
        duration = float(self.duration_s)
        frequency = float(self.frequency_hz)
        if duration * frequency < 1.0:
            raise ValueError(
                f"single_joint 的 wave 时长 {duration:.6f} s × 频率 {frequency:.6f} Hz"
                " < 1 个完整周期，无法形成连续正弦跟踪证据"
            )

    def selected_joint_indices(self) -> tuple[int, ...]:
        """返回本次尝试要移动的模型关节下标（由冻结 ``deltas_rad`` 非零项派生）。

        零值判定用 ``float(delta) != 0.0``；NaN/Inf 已由构造期向量校验拒绝，
        因此派生结果只取决于冻结事实，不受实测锚点或调用方临时输入影响。

        Returns:
            模型序下标元组（升序）；``single_joint`` 恰 1 项、
            ``multi_joint`` 至少 2 项。

        Raises:
            ValueError: 用例不是关节跟踪用例，或 ``deltas_rad`` 未冻结。
        """
        if (
            self.case not in R1D_ACCEPTANCE_JOINT_TRACKING_CASES
            or self.deltas_rad is None
        ):
            raise ValueError(
                f"用例 {self.case} 没有冻结 deltas_rad，无法派生选中关节集"
            )
        return tuple(
            index
            for index, delta in enumerate(self.deltas_rad)
            if float(delta) != 0.0
        )

    def expected_sample_count(self) -> int:
        """返回按“时长/采样周期”计算的期望采样数（向下取整，至少 1）。"""
        return max(1, math.floor(float(self.duration_s) / float(self.sample_period_s)))


def build_r1d_acceptance_config(
    template: R1DAcceptanceTemplateConfig,
    *,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
    source_hardware_config_path: Path,
    source_hardware_config_sha256: str | None = None,
    joint_sequence_mode: str | None = None,
) -> R1DAcceptanceConfig:
    """把验收模板与 hardware 配置合并成已验证的本次尝试配置。

    顺序保证“运动参数缺失/非法在构造 transport 之前拒绝”：先按用例选择
    hardware 门槛（read_only / motion）调用 ``validate_r1d_hardware_config``，
    再取控制周期（唯一来源）与缺省时长，最后构造 ``R1DAcceptanceConfig``
    （构造期再校验一次用例完整性与阈值）。

    Args:
        template: 验收模板纯数据视图。
        hardware: 已加载的 hardware 配置（同侧）。
        profile: robot profile（关节名/模型序事实来源）。
        source_hardware_config_path: hardware 配置路径（记录到配置来源）。
        source_hardware_config_sha256: hardware 配置内容哈希；缺省时按路径计算。
        joint_sequence_mode: ``multi_joint`` 的执行语义（``sequential``/
            ``simultaneous``）；其它用例必须为 None。缺省 None 时既有行为逐位
            不变；``multi_joint`` 缺该参数会在构造期 ValueError（先于连接）。

    Returns:
        已验证的验收配置。

    Raises:
        TypeError: 参数类型不符。
        ValueError: 模板未冻结必要项、侧别/关节名不一致、hardware 门槛不足，
            或构造配置时缺运动参数/阈值。
        OSError: 计算 hardware 配置哈希时文件不可读。
    """
    if not isinstance(template, R1DAcceptanceTemplateConfig):
        raise TypeError("template 必须是 R1DAcceptanceTemplateConfig")
    if not isinstance(hardware, R1DHardwareConfig):
        raise TypeError("hardware 必须是 R1DHardwareConfig")
    if not isinstance(profile, RobotProfile):
        raise TypeError("profile 必须是 RobotProfile")
    if not isinstance(source_hardware_config_path, Path):
        raise TypeError("source_hardware_config_path 必须是 pathlib.Path")

    case = template.case
    if case is None:
        raise ValueError("验收模板未冻结 case，不能构造本次尝试配置")
    purpose: Literal["read_only", "motion"] = (
        "read_only" if case == "read_only" else "motion"
    )
    validate_r1d_hardware_config(hardware, profile, purpose=purpose)

    side = template.side if template.side is not None else hardware.side
    if side != hardware.side:
        raise ValueError(
            f"验收模板 side={side!r} 与 hardware 配置 side={hardware.side!r} 不一致"
        )
    joint_names = (
        template.joint_names
        if template.joint_names is not None
        else tuple(profile.active_joint_names)
    )
    if tuple(joint_names) != tuple(profile.active_joint_names):
        raise ValueError(
            "验收模板 joint_names 必须与 robot profile 的 active_joint_names "
            "完全一致（模型序），实际不一致"
        )

    control_period_s = hardware.timing.control_period_s
    if control_period_s is None:
        raise ValueError(
            "hardware 配置缺少 timing.control_period_s：控制周期唯一来源缺失，"
            "不能构造验收配置"
        )
    duration_s = (
        template.duration_s
        if template.duration_s is not None
        else hardware.timing.diagnostic_duration_s
    )
    if duration_s is None:
        raise ValueError(
            "验收模板未冻结 motion.duration_s，且 hardware 配置缺 "
            "timing.diagnostic_duration_s：时长无事实来源"
        )
    sample_period_s = template.sample_period_s
    if sample_period_s is None:
        raise ValueError("验收模板未冻结 motion.sample_period_s（必须显式给出）")
    if template.frozen_at is None or template.frozen_by is None:
        raise ValueError(
            "验收模板未冻结 provenance.frozen_at/frozen_by：本次尝试不可追溯，"
            "不得运行"
        )

    signs: tuple[float, ...] | None = None
    offsets: tuple[float, ...] | None = None
    if purpose == "motion":
        calibration = hardware.calibration
        if calibration.joint_signs is None or calibration.joint_offsets_rad is None:
            raise ValueError(
                "hardware calibration 未给出 joint_signs/joint_offsets_rad，"
                "运动用例无法换算模型序"
            )
        signs = tuple(
            float(calibration.joint_signs[name]) for name in joint_names
        )
        offsets = tuple(
            float(calibration.joint_offsets_rad[name]) for name in joint_names
        )

    hardware_sha256 = (
        source_hardware_config_sha256
        if source_hardware_config_sha256 is not None
        else file_sha256(source_hardware_config_path)
    )
    if not hardware_sha256:
        raise ValueError("source_hardware_config_sha256 必须是非空字符串")

    return R1DAcceptanceConfig(
        schema_version=template.schema_version,
        case=case,
        side=side,
        joint_names=tuple(joint_names),
        control_period_s=float(control_period_s),
        duration_s=float(duration_s),
        sample_period_s=float(sample_period_s),
        motion_mode=template.motion_mode,
        target_rad=template.target_rad,
        deltas_rad=template.deltas_rad,
        amplitude_rad=template.amplitude_rad,
        frequency_hz=template.frequency_hz,
        position_reached_rad=template.position_reached_rad,
        tracking_error_limit_rad=template.tracking_error_limit_rad,
        stop_confirm_dq_rad_s=template.stop_confirm_dq_rad_s,
        stop_latency_limit_s=template.stop_latency_limit_s,
        publish_deadline_s=template.publish_deadline_s,
        joint_signs=signs,
        joint_offsets_rad=offsets,
        source_template_path=str(template.source_path),
        source_template_sha256=template.source_sha256,
        source_hardware_config_path=str(source_hardware_config_path),
        source_hardware_config_sha256=hardware_sha256,
        frozen_at=template.frozen_at,
        frozen_by=template.frozen_by,
        joint_sequence_mode=joint_sequence_mode,
    )


# ---------------------------------------------------------------------------
# SDK 观察事件归档（本地小对象，不复制 _DiagnosticCollector）
# ---------------------------------------------------------------------------


class _SdkEventRecorder:
    """把真实适配边界产生的 SDK 调用事件归档为验收证据行。

    只做“事件 → 行”的纯转换与收集；归档异常只计数并记日志，绝不向驱动线程
    抛出（否则可能隐去驱动故障或跳过停止流程）。不复制旧诊断采集器的任何状态。
    """

    def __init__(self) -> None:
        self._events: list[SdkCallEventRecord] = []
        self._payloads: list[SdkPublishPayloadRecord] = []
        self._observer_error_count = 0

    def observe(self, event: R1DSdkCallEvent) -> None:
        """观察钩子入口（由 transport 在每次 SDK 调用前后调用）。"""
        try:
            self._events.append(_sdk_event_row(event))
            if event.payload is not None:
                self._payloads.append(_sdk_payload_row(event.sequence, event.payload))
        except Exception:
            self._observer_error_count += 1
            logger.exception("验收 SDK 事件归档失败（不影响驱动调用与验收主流程）")

    @property
    def observer_error_count(self) -> int:
        """返回观察钩子自身失败次数。"""
        return self._observer_error_count

    def events(self) -> tuple[SdkCallEventRecord, ...]:
        """返回事件行元组快照。"""
        return tuple(self._events)

    def payloads(self) -> tuple[SdkPublishPayloadRecord, ...]:
        """返回 payload 行元组快照。"""
        return tuple(self._payloads)


def _sdk_event_row(event: R1DSdkCallEvent) -> SdkCallEventRecord:
    """把 R1DSdkCallEvent 转换为验收证据行。"""
    return SdkCallEventRecord(
        sequence=int(event.sequence),
        api=event.api,
        stage=event.stage,
        outcome=event.outcome,
        called_at=float(event.called_at),
        returned_at=float(event.returned_at),
        session_id=None if event.session_id is None else int(event.session_id),
        detail=dict(event.detail),
        error_type=event.error_type,
        error_message=event.error_message,
        has_payload=event.payload is not None,
    )


def _sdk_payload_row(
    sequence: int, payload: R1DSdkPublishPayload
) -> SdkPublishPayloadRecord:
    """把发布 payload 转换为验收证据行（数组复制为只读）。"""

    def _copy(array: np.ndarray, dtype: Any) -> np.ndarray:
        copied = np.array(array, dtype=dtype, copy=True)
        copied.setflags(write=False)
        return copied

    return SdkPublishPayloadRecord(
        sequence=int(sequence),
        q=_copy(payload.q, np.float64),
        dq=_copy(payload.dq, np.float64),
        kp=_copy(payload.kp, np.float64),
        kd=_copy(payload.kd, np.float64),
        tau=_copy(payload.tau, np.float64),
        motor_mode=_copy(payload.motor_mode, np.uint8),
        mode_pr=int(payload.mode_pr),
        mode_machine=int(payload.mode_machine),
        crc=int(payload.crc),
    )


# ---------------------------------------------------------------------------
# 采集辅助（状态采样/发布记录/状态事件/停止信息）
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """返回当前 UTC 时刻的 ISO-8601 字符串。"""
    return datetime.now(timezone.utc).isoformat()


def _default_clock() -> float:
    """默认单调时钟（仅在调用方未注入时钟时使用）。"""
    return time.monotonic()


def _make_default_wait_until(clock: Callable[[], float]) -> Callable[[float], None]:
    """构造基于注入时钟的自旋等待实现（真实时钟路径）。"""

    def wait_until(target: float) -> None:
        while True:
            remaining = float(target) - float(clock())
            if remaining <= 0.0:
                return
            time.sleep(min(remaining, _DEFAULT_WAIT_SLICE_S))

    return wait_until


def _sample_row(
    t_read: float,
    state: np.ndarray,
    *,
    received_at: float | None = None,
) -> SampleRecord:
    """把驱动返回的 14 维模型序状态转换成采样行（同帧原子契约）。

    Args:
        t_read: 读取时刻（调用方时钟）。
        state: 驱动返回的模型序 14 维状态（q+dq）。
        received_at: 该状态对应反馈帧的接收时刻；运动用例用读取时刻对齐
            发布记录（只读用例走整帧原始槽位入口，不用本函数）。
    """
    values = np.asarray(state, dtype=np.float64).reshape(-1)
    if values.size != _ARM_STATE_SIZE:
        raise ValueError(
            f"驱动返回状态维度 {values.size} 与契约 {_ARM_STATE_SIZE} 不符"
        )
    return SampleRecord(
        t=float(t_read),
        q=np.array(values[:R1D_ACCEPTANCE_ARM_JOINT_COUNT], dtype=np.float64),
        dq=np.array(values[R1D_ACCEPTANCE_ARM_JOINT_COUNT:], dtype=np.float64),
        full_q=None,
        full_dq=None,
        received_at=(None if received_at is None else float(received_at)),
        source_time=None,
        sequence=None,
        mode_machine=None,
        error=None,
        model_error=None,
        full_error=None,
    )


def _error_sample_row(t_read: float, message: str) -> SampleRecord:
    """构造一条采集失败采样行（保留失败证据，不记 0 值）。"""
    return SampleRecord(
        t=float(t_read),
        q=None,
        dq=None,
        full_q=None,
        full_dq=None,
        received_at=None,
        source_time=None,
        sequence=None,
        mode_machine=None,
        error=message,
        model_error=None,
        full_error=None,
    )


def _read_frame_state(
    arm: UnitreeR1DInterface,
) -> tuple[np.ndarray | None, R1DStateFrame | None, str | None]:
    """读取一帧反馈：优先同帧模型序+原始帧，模型换算失败时补读 raw-only。

    S2：运动/停止采样的唯一取数入口，只走驱动正式状态帧接口——
    ``arm.get_arm_state_with_frame()`` 一次读缓存返回模型序 14 维与同帧原始
    35 槽；模型换算失败（如故障/校准不可用）时补读 ``arm.get_state_frame()``
    保留原始帧证据，返回 ``state=None`` 与模型错误说明：调用方据此把
    ``q/dq`` 记为 None（不伪造模型序、不丢原始帧时间戳）。不再读取驱动私有
    状态缓存或私有映射函数。

    Args:
        arm: 已连接（READ_ONLY/ACTIVE/STOPPING，或 FAULT 缓存尚新鲜）的驱动。

    Returns:
        ``(model_state, frame, model_error)``：

        - 全部成功：``(14 维模型序状态, 同帧原始帧, None)``；
        - 模型失败但原始帧可用：``(None, 同帧原始帧, 模型错误说明)``；
        - 原始帧也不可用：抛出合并了两段失败原因的 ``RuntimeError``。
    """
    try:
        state, frame = arm.get_arm_state_with_frame()
    except Exception as model_error:  # noqa: BLE001 - 模型序不可用如实记录
        try:
            frame = arm.get_state_frame()
        except Exception as raw_error:  # noqa: BLE001 - 原始帧亦不可用
            raise RuntimeError(
                f"获取状态失败：{type(model_error).__name__}: {model_error}；"
                f"补读原始帧失败：{type(raw_error).__name__}: {raw_error}"
            ) from model_error
        return None, frame, f"{type(model_error).__name__}: {model_error}"
    return np.asarray(state, dtype=np.float64).reshape(-1), frame, None


def _frame_sample_row(
    t_read: float,
    frame: R1DStateFrame | None,
    *,
    model_state: np.ndarray | None = None,
    model_error: str | None = None,
) -> SampleRecord:
    """把**同一帧**反馈转换成采样行（R03：运动/停止也保留原始 35 槽）。

    只读用例只记 SDK 原始槽位（不换算模型序）；运动/停止用例额外给出
    同帧换算的模型序状态。``full_q``/``full_dq``/``source_time``/``sequence``/
    ``mode_machine`` 一律取自该帧本身，保证“原始反馈与时间戳同帧原子”；
    frame 缺失时保持 None 并在 ``full_error`` 如实说明，**不反算、不伪造**。

    Args:
        t_read: 读取时刻（调用方时钟）。
        frame: 同帧原始反馈帧；None 表示本次未取得同帧帧。
        model_state: 同帧换算的模型序 14 维状态（运动/停止用例给出；
            只读用例与模型换算失败时保持 None）。
        model_error: 模型序缺失的真实原因（模型换算失败时给出；None 表示
            按“只读用例不换算模型序”的固定说明记录）。

    Returns:
        采样行：frame 存在时 ``full_q``/``full_dq`` 为真实 35 槽原始反馈。

    Raises:
        ValueError: 给出的模型序状态维度与契约不符。
    """
    if model_state is None:
        q_value: np.ndarray | None = None
        dq_value: np.ndarray | None = None
        if model_error is None:
            model_error = (
                "未冻结校准/布局：只读阶段记录 SDK 槽位原始反馈，不换算模型序"
                "（运动用例才要求模型序 q/dq）"
            )
    else:
        values = np.asarray(model_state, dtype=np.float64).reshape(-1)
        if values.size != _ARM_STATE_SIZE:
            raise ValueError(
                f"驱动返回状态维度 {values.size} 与契约 {_ARM_STATE_SIZE} 不符"
            )
        q_value = np.array(
            values[:R1D_ACCEPTANCE_ARM_JOINT_COUNT], dtype=np.float64
        )
        dq_value = np.array(
            values[R1D_ACCEPTANCE_ARM_JOINT_COUNT:], dtype=np.float64
        )
        model_error = None
    if frame is None:
        return SampleRecord(
            t=float(t_read),
            q=q_value,
            dq=dq_value,
            full_q=None,
            full_dq=None,
            received_at=None,
            source_time=None,
            sequence=None,
            mode_machine=None,
            error=None,
            model_error=model_error,
            full_error=(
                "未取得同帧原始反馈帧：full_q/full_dq/source_time/sequence/"
                "mode_machine 不可用（不反算、不伪造）"
            ),
        )
    return SampleRecord(
        t=float(t_read),
        q=q_value,
        dq=dq_value,
        full_q=np.array(frame.q, dtype=np.float64),
        full_dq=np.array(frame.dq, dtype=np.float64),
        received_at=frame.received_at,
        source_time=frame.source_time,
        sequence=frame.sequence,
        mode_machine=frame.mode_machine,
        error=None,
        model_error=model_error,
        full_error=None,
    )


def _drain_publish_records(
    arm: UnitreeR1DInterface,
    *,
    consumed: int,
    rows: list[PublishRecord],
) -> int:
    """增量消费驱动发布记录并追加为证据行，返回新的已消费条数。"""
    try:
        records = arm.publish_records()
    except Exception:
        logger.exception("读取发布记录失败（不影响采集主流程，按证据缺失处理）")
        return consumed
    for index in range(consumed, len(records)):
        record = records[index]
        rows.append(
            PublishRecord(
                seq=index + 1,
                session_id=int(record.session_id),
                kind=str(record.kind),
                published_at=float(record.published_at),
                q_sdk=(
                    None
                    if record.q_sdk is None
                    else np.array(record.q_sdk, dtype=np.float64)
                ),
                mode_machine=int(record.mode_machine),
                success=bool(record.success),
                error=record.error,
            )
        )
    return len(records)


def _append_status_event(
    arm: UnitreeR1DInterface,
    clock: Callable[[], float],
    events: list[StatusEvent],
) -> None:
    """读取驱动状态；状态字段变化时追加一条状态事件（保持顺序）。"""
    try:
        status = arm.get_status()
    except Exception:
        logger.exception("读取驱动状态失败（不影响采集主流程）")
        return
    row = StatusEvent(
        t=float(clock()),
        phase=str(status.phase),
        fault_reason=status.fault_reason,
        stop_confirmed=status.stop_confirmed,
        last_publish_at=status.last_publish_at,
    )
    if events:
        previous = events[-1]
        unchanged = (
            previous["phase"] == row["phase"]
            and previous["fault_reason"] == row["fault_reason"]
            and previous["stop_confirmed"] == row["stop_confirmed"]
            and previous["last_publish_at"] == row["last_publish_at"]
        )
        if unchanged:
            return
    events.append(row)


def _stop_info(final_phase: str | None) -> StopInfo:
    """构造本次尝试的停止信息（只读用例未请求停止）。"""
    return StopInfo(
        requested=False,
        requested_at_s=None,
        software_detected_at_s=None,
        feedback_below_threshold_at_s=None,
        stop_confirmed=None,
        final_phase=final_phase,
        source="acceptance",
    )


# ---------------------------------------------------------------------------
# 用例执行器
# ---------------------------------------------------------------------------

# 停止确认后探测“反馈已降速”的样本数上限（软件采样参数，不是实机阈值）。
_MOTION_STOP_PROBE_SAMPLES = 8

# 运动结束后追加的 settle 采样数（让末帧反映最终目标/稳定状态）。
_MOTION_SETTLE_SAMPLES = 3

# stop 用例在请求停止前采集的保持样本数（证明已进入 ACTIVE 且反馈新鲜）。
_MOTION_STOP_HOLD_SAMPLES = 2


@dataclass
class _CaseEvidence:
    """单次尝试的证据容器（就地追加；快照前可变）。

    Args:
        samples/sends/publishes/status_events: 证据行容器（就地追加）。
        reasons: 失败原因容器（就地追加，保持顺序）。
        stop: 停止证据；运动用例在完成停止后填入，None 表示未进入停止阶段
            （评估层按“未记录停止请求”判失败）。
        joint_tracking: 关节跟踪用例的逐相关节证据（选中集/相位/配对/误差）；
            其它用例保持 None，判定层仅在 ``single_joint``/``multi_joint`` 时
            把它组装进 ``checks["joint_tracking"]``。
    """

    samples: list[SampleRecord]
    sends: list[SendRecord]
    publishes: list[PublishRecord]
    status_events: list[StatusEvent]
    reasons: list[str]
    stop: StopInfo | None = None
    joint_tracking: dict[str, Any] | None = None


def _drain_case_publishes(
    arm: UnitreeR1DInterface, evidence: _CaseEvidence
) -> None:
    """增量消费驱动发布记录（已消费条数=已记录行数）。"""
    _drain_publish_records(
        arm, consumed=len(evidence.publishes), rows=evidence.publishes
    )


def _connect_for_case(
    arm: UnitreeR1DInterface,
    clock: Callable[[], float],
    evidence: _CaseEvidence,
    *,
    motion: bool,
) -> bool:
    """连接驱动并记录状态事件；返回是否进入 READ_ONLY。"""
    if not arm.connect():
        evidence.reasons.append(
            "连接失败：驱动未进入 READ_ONLY（"
            + ("运动用例要求先以只读门槛连接；" if motion else "")
            + "状态缓存不可用或传输层 open 失败）"
        )
        return False
    _append_status_event(arm, clock, evidence.status_events)
    return True


def _wait_fresh_model_state(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> np.ndarray | None:
    """等待第一帧可用的模型序状态（q+dq，14 维），超时返回 None。"""
    started = float(clock())
    deadline = started + float(config.duration_s)
    slice_s = min(
        float(config.control_period_s), float(config.sample_period_s)
    )
    while True:
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        state: np.ndarray | None
        try:
            state = np.asarray(arm.get_arm_state(), dtype=np.float64).reshape(-1)
        except Exception:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
            state = None
        if state is not None:
            return state
        if float(clock()) >= deadline:
            evidence.reasons.append(
                "读取失败：等待新鲜模型序状态超时（"
                f"{float(config.duration_s):.6f} s 内未取得可用状态帧）"
            )
            return None
        wait_until(min(float(clock()) + slice_s, deadline))


def _activate_for_motion(
    arm: UnitreeR1DInterface,
    clock: Callable[[], float],
    evidence: _CaseEvidence,
) -> bool:
    """显式激活（取得控制权）；失败不得继续发送运动目标。"""
    try:
        arm.activate()
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        evidence.reasons.append(
            f"激活失败：{type(exc).__name__}: {exc}（未发送任何运动目标）"
        )
        return False
    _append_status_event(arm, clock, evidence.status_events)
    return True


def _send_motion_target(
    arm: UnitreeR1DInterface,
    target: np.ndarray,
    *,
    step: int,
    clock: Callable[[], float],
    evidence: _CaseEvidence,
) -> bool:
    """发送一条运动目标并记录发送证据；返回驱动是否接受（code=0）。"""
    target_values = np.asarray(target, dtype=np.float64).reshape(-1)
    if target_values.size != R1D_ACCEPTANCE_ARM_JOINT_COUNT:
        evidence.reasons.append(
            "发送被拒绝：运动目标维度 "
            f"{target_values.size} 与契约 {R1D_ACCEPTANCE_ARM_JOINT_COUNT} 不符"
        )
        return False
    # S3：记录真实调用开始/返回时刻（不是驱动内部受理时刻，也不解释为
    # 硬件接受）；调用抛异常时保持既有处理，不补造发送行。
    call_started_at = float(clock())
    try:
        code = int(arm.send_joint_command(np.array(target_values, copy=True)))
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        evidence.reasons.append(
            f"发送异常：{type(exc).__name__}: {exc}"
        )
        return False
    call_returned_at = float(clock())
    evidence.sends.append(
        SendRecord(
            step=int(step),
            call_started_at=call_started_at,
            call_returned_at=call_returned_at,
            target=np.array(target_values, copy=True),
            code=code,
        )
    )
    if code != SEND_ACCEPTED:
        code_name = _ACCEPTANCE_SEND_CODE_NAMES.get(code, "UNKNOWN")
        evidence.reasons.append(
            "发送被拒绝：用例运动目标未被驱动接受"
            f"（code={code}：{code_name}）"
        )
        return False
    return True


def _sample_motion_state(
    arm: UnitreeR1DInterface,
    t_read: float,
    evidence: _CaseEvidence,
) -> np.ndarray | None:
    """采集一条模型序状态样本；获取失败记失败行并返回 None。

    R03：样本同时记录**同一帧**的原始 35 槽反馈（``full_q``/``full_dq``）、
    ``received_at``/``source_time``/``sequence``/``mode_machine``，保证
    ``diagnostic_raw.npz`` 的运动与停止样本不是有限值全 0 的空壳；模型序
    ``q``/``dq`` 与原始槽位出自同一帧（配对/过时判定按真实反馈接收时刻）。
    """
    try:
        state, frame, model_error = _read_frame_state(arm)
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        evidence.samples.append(
            _error_sample_row(
                t_read, f"获取状态失败：{type(exc).__name__}: {exc}"
            )
        )
        return None
    evidence.samples.append(
        _frame_sample_row(
            t_read, frame, model_state=state, model_error=model_error
        )
    )
    return state


def _max_joint_abs_error(
    values: np.ndarray, reference: np.ndarray
) -> float:
    """返回两组关节位置（模型序前 7 项）的逐关节绝对误差最大值。"""
    joint_count = R1D_ACCEPTANCE_ARM_JOINT_COUNT
    observed = np.asarray(values, dtype=np.float64).reshape(-1)[:joint_count]
    expected = np.asarray(reference, dtype=np.float64).reshape(-1)[:joint_count]
    return float(np.max(np.abs(observed - expected)))


def _cosine_ramp(progress: float) -> float:
    """升余弦归一化进度（0→1）：首末速度为 0，避免首步目标跳变。

    Args:
        progress: 归一化时间进度，取值 [0, 1]。

    Returns:
        升余弦平滑系数：progress=0 为 0.0，progress=1 为 1.0。
    """
    clamped = min(1.0, max(0.0, float(progress)))
    return 0.5 * (1.0 - math.cos(math.pi * clamped))


def _motion_target_deviation(
    config: R1DAcceptanceConfig, required: np.ndarray
) -> float | None:
    """返回“用例要求的目标”与冻结 target_rad 的偏差；不可判定时返回 None。

    运动用例以实测姿态为锚点（不回零），因此命令目标必须落在冻结
    ``target_rad`` 的到位容差内，否则与评估层的到位判定口径冲突。
    """
    if config.target_rad is None or config.position_reached_rad is None:
        return None
    return _max_joint_abs_error(
        required, np.asarray(config.target_rad, dtype=np.float64)
    )


def _drive_motion(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
    *,
    target_at_progress: Callable[[float], np.ndarray],
    hold_anchor: np.ndarray | None,
) -> bool:
    """按 hardware 控制周期发送平滑目标并采样反馈（hold/point_to_point 共用）。

    Args:
        target_at_progress: 归一化进度（0..1] → 模型序 7 维目标；升余弦等
            平滑性由调用方保证，本函数不另做限速。
        hold_anchor: 保持用例的实测锚点；给出时逐样本检查漂移是否超过冻结
            到位容差，超限立即停止发送并返回 False。点对点传 None。

    Returns:
        运动阶段是否正常完成（不表示判定通过；判定由评估层给出）。
    """
    started = float(clock())
    duration = float(config.duration_s)
    period = float(config.control_period_s)
    sample_period = float(config.sample_period_s)
    steps_total = max(1, round(duration / period))
    sample_count = config.expected_sample_count()
    drift_limit = config.position_reached_rad
    next_sample = 0
    for step in range(steps_total):
        wait_until(started + step * period)
        progress = (step + 1) / steps_total
        if not _send_motion_target(
            arm,
            target_at_progress(progress),
            step=step,
            clock=clock,
            evidence=evidence,
        ):
            return False
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        while (
            next_sample < sample_count
            and float(clock()) >= started + (next_sample + 1) * sample_period
        ):
            if not _hold_drift_guard(
                arm, clock, evidence, hold_anchor, drift_limit
            ):
                return False
            next_sample += 1
    for index in range(1, _MOTION_SETTLE_SAMPLES + 1):
        wait_until(started + duration + index * sample_period)
        if not _hold_drift_guard(arm, clock, evidence, hold_anchor, drift_limit):
            return False
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
    return True


def _hold_drift_guard(
    arm: UnitreeR1DInterface,
    clock: Callable[[], float],
    evidence: _CaseEvidence,
    hold_anchor: np.ndarray | None,
    drift_limit: float | None,
) -> bool:
    """采集一条样本；保持用例额外检查漂移，超限记原因并返回 False。"""
    sampled = _sample_motion_state(arm, float(clock()), evidence)
    if sampled is None:
        return False
    if hold_anchor is None or drift_limit is None:
        return True
    error = _max_joint_abs_error(sampled, hold_anchor)
    if error > float(drift_limit):
        evidence.reasons.append(
            "保持漂移超限：实测关节偏离保持锚点 "
            f"{error:.6f} rad > 冻结到位容差 {float(drift_limit):.6f} rad"
        )
        return False
    return True


def _read_measured_anchor(
    arm: UnitreeR1DInterface,
    evidence: _CaseEvidence,
) -> np.ndarray | None:
    """激活后读取实测模型序关节位置作为本次运动锚点（不回零）。"""
    try:
        state = np.asarray(arm.get_arm_state(), dtype=np.float64).reshape(-1)
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        evidence.reasons.append(
            "读取失败：激活后无法取得模型序状态"
            f"（{type(exc).__name__}: {exc}）"
        )
        return None
    return state[:R1D_ACCEPTANCE_ARM_JOINT_COUNT].copy()


def _request_stop_with_evidence(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> None:
    """请求停止并采集停止证据（请求/软件确认/反馈降速/最终阶段）。

    本函数只记录证据，不自行把“停止成功”写成结论——是否 pass 由评估层按
    冻结阈值判定；停止未确认/无反馈降速一律由评估层判失败。
    """
    requested_at = float(clock())
    stop: StopInfo = {
        "requested": True,
        "requested_at_s": requested_at,
        "software_detected_at_s": None,
        "feedback_below_threshold_at_s": None,
        "stop_confirmed": None,
        "final_phase": None,
        "source": config.case,
    }
    evidence.stop = stop
    stop_request_accepted = True
    try:
        arm.slow_stop()
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        stop_request_accepted = False
        evidence.reasons.append(
            f"停止请求失败：{type(exc).__name__}: {exc}"
        )
    if stop_request_accepted:
        # I-4：只有 slow_stop 正常返回才把该时刻记为“软件确认的停止请求时刻”；
        # 请求抛异常时保持 None，由评估层按“缺少停止确认”判失败，不伪造确认。
        stop["software_detected_at_s"] = float(clock())
    _append_status_event(arm, clock, evidence.status_events)
    _drain_case_publishes(arm, evidence)
    try:
        status = arm.get_status()
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        evidence.reasons.append(
            f"停止状态读取失败：{type(exc).__name__}: {exc}"
        )
        return
    stop["stop_confirmed"] = bool(status.stop_confirmed)
    stop["final_phase"] = str(status.phase)
    if str(status.phase) != "READ_ONLY":
        # FAULT/ACTIVE/STOPPING：不构造伪“降速确认”，评估层按停止未确认判失败。
        return
    threshold = config.stop_confirm_dq_rad_s
    if threshold is None:
        evidence.reasons.append(
            "缺少停止确认：未冻结 stop_confirm_dq_rad_s，无法判定反馈降速"
        )
        return
    probe_interval = min(float(config.control_period_s), float(config.sample_period_s))
    for _ in range(_MOTION_STOP_PROBE_SAMPLES):
        wait_until(float(clock()) + probe_interval)
        t_read = float(clock())
        try:
            state, frame, model_error = _read_frame_state(arm)
        except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
            evidence.samples.append(
                _error_sample_row(
                    t_read, f"获取状态失败：{type(exc).__name__}: {exc}"
                )
            )
            continue
        # R03：停止探测样本同样记录同帧原始 35 槽反馈 + 帧时间戳/序号；
        # S2：模型换算失败时 raw-only 样本仍保留（q/dq=None，model_error 记因），
        # 但不能据此判反馈降速——继续探测下一拍。
        evidence.samples.append(
            _frame_sample_row(
                t_read, frame, model_state=state, model_error=model_error
            )
        )
        if state is None:
            continue
        dq = state[R1D_ACCEPTANCE_ARM_JOINT_COUNT:]
        if t_read > requested_at and float(np.max(np.abs(dq))) <= float(threshold):
            stop["feedback_below_threshold_at_s"] = t_read
            _append_status_event(arm, clock, evidence.status_events)
            _drain_case_publishes(arm, evidence)
            return
    evidence.reasons.append(
        "缺少停止确认：停止请求后未探测到反馈降速"
        f"（{_MOTION_STOP_PROBE_SAMPLES} 个样本内 max|dq| > 冻结阈值 "
        f"{float(threshold):.6f} rad/s）"
    )


def _finish_motion_attempt(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
    completed: bool,
) -> bool:
    """运动结束/失败后统一请求有限停止并记录确认证据（不追加回位）。

    Args:
        arm: 被测驱动。
        config: 本次验收配置（停止阈值来源）。
        clock: 注入时钟。
        wait_until: 等待函数（停止确认探测用）。
        evidence: 本次尝试证据容器（写回 stop 证据）。
        completed: 运动阶段自身是否完成。

    Returns:
        原样返回运动阶段完成标志；停止请求失败只追加原因，不覆盖原结论。

    说明（m2）：读取驱动状态本身也可能抛异常。此时把异常追加为**额外**失败
    原因后原样返回，不覆盖此前的原始失败原因，也不把“未请求停止”粉饰成
    “已确认停止/缺少停止确认”。
    """
    try:
        phase = str(arm.get_status().phase)
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        evidence.reasons.append(
            f"停止确认失败：读取驱动状态异常：{type(exc).__name__}: {exc}"
        )
        return completed
    if phase in ("ACTIVE", "STOPPING"):
        _request_stop_with_evidence(arm, config, clock, wait_until, evidence)
    return completed


def _run_read_only_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> bool:
    """执行 read_only 用例：只订阅采集，不接管、不发布。

    Args:
        arm: 已注入传输层的驱动（必须 CLOSED，由调用方保证）。
        config: 本次尝试配置。
        clock: 单调时钟。
        wait_until: 等待到给定时刻的函数。
        evidence: 证据容器（就地追加 samples/publishes/status_events/reasons）。

    Returns:
        用例流程是否正常完成（不表示判定通过；判定由纯函数评估层给出）。
    """
    if not _connect_for_case(arm, clock, evidence, motion=False):
        return False
    started = float(clock())
    deadline = started + float(config.duration_s)
    first_frame: R1DStateFrame | None = None
    while True:
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        try:
            # S2：只读用例不要求模型标定，只用正式 raw 帧接口取首帧。
            first_frame = arm.get_state_frame()
        except Exception:  # noqa: BLE001 - 验收流程必须兜底记录所有异常，避免漏记驱动故障
            first_frame = None
        if first_frame is not None:
            break
        if float(clock()) >= deadline:
            evidence.reasons.append(
                "读取失败：等待首帧状态超时（"
                f"{float(config.duration_s):.6f} s 内未取得可用状态帧）"
            )
            return False
        wait_until(min(float(clock()) + float(config.sample_period_s), deadline))

    sample_count = config.expected_sample_count()
    for index in range(sample_count):
        wait_until(started + index * float(config.sample_period_s))
        t_read = float(clock())
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        try:
            frame = arm.get_state_frame()
        except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
            evidence.samples.append(
                _error_sample_row(
                    t_read, f"获取状态失败：{type(exc).__name__}: {exc}"
                )
            )
        else:
            evidence.samples.append(_frame_sample_row(t_read, frame))
    _append_status_event(arm, clock, evidence.status_events)
    _drain_case_publishes(arm, evidence)
    return True


def _run_hold_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> bool:
    """执行 hold 用例：以实测锚点保持，漂移超过冻结到位容差即失败。"""
    if not _connect_for_case(arm, clock, evidence, motion=True):
        return False
    if _wait_fresh_model_state(arm, config, clock, wait_until, evidence) is None:
        return False
    if not _activate_for_motion(arm, clock, evidence):
        return False
    anchor = _read_measured_anchor(arm, evidence)
    if anchor is None:
        return False
    deviation = _motion_target_deviation(config, anchor)
    limit = config.position_reached_rad
    if deviation is not None and limit is not None and deviation > float(limit):
        evidence.reasons.append(
            "保持目标不一致：实测锚点与冻结 target_rad 偏差 "
            f"{deviation:.6f} rad > 冻结到位容差 {float(limit):.6f} rad"
            "（hold 以实测姿态保持，本次不发送运动目标）"
        )
        # m2：保留原失败原因，同时仍走统一停止/证据收尾（驱动已 ACTIVE），
        # 不得让“未发送运动”变成“没有停止证据”。
        return _finish_motion_attempt(
            arm, config, clock, wait_until, evidence, False
        )
    completed = _drive_motion(
        arm,
        config,
        clock,
        wait_until,
        evidence,
        target_at_progress=lambda _progress: np.array(anchor, copy=True),
        hold_anchor=anchor,
    )
    return _finish_motion_attempt(
        arm, config, clock, wait_until, evidence, completed
    )


def _run_point_to_point_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> bool:
    """执行 point_to_point 用例：实测锚点 + 冻结增量，升余弦平滑到目标。"""
    if not _connect_for_case(arm, clock, evidence, motion=True):
        return False
    if _wait_fresh_model_state(arm, config, clock, wait_until, evidence) is None:
        return False
    if not _activate_for_motion(arm, clock, evidence):
        return False
    anchor = _read_measured_anchor(arm, evidence)
    if anchor is None:
        return False
    deltas_raw = config.deltas_rad
    if deltas_raw is None:
        evidence.reasons.append(
            "内部错误：point_to_point 配置缺少 deltas_rad（配置校验未生效）"
        )
        return False
    deltas = np.asarray(deltas_raw, dtype=np.float64)
    required = anchor + deltas
    deviation = _motion_target_deviation(config, required)
    limit = config.position_reached_rad
    if deviation is not None and limit is not None and deviation > float(limit):
        evidence.reasons.append(
            "点对点目标不一致：实测锚点+冻结增量与冻结 target_rad 偏差 "
            f"{deviation:.6f} rad > 冻结到位容差 {float(limit):.6f} rad"
            "（避免与到位判定口径冲突，本次不发送运动目标）"
        )
        return _finish_motion_attempt(
            arm, config, clock, wait_until, evidence, False
        )
    completed = _drive_motion(
        arm,
        config,
        clock,
        wait_until,
        evidence,
        target_at_progress=lambda progress: anchor + _cosine_ramp(progress) * deltas,
        hold_anchor=None,
    )
    return _finish_motion_attempt(
        arm, config, clock, wait_until, evidence, completed
    )


def _run_stop_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> bool:
    """执行 stop 用例：接管 → 按冻结时长持续采样（中途停止）→ 反馈确认。

    SP03：执行侧与评估判据对齐——评估层按冻结配置的
    ``expected_sample_count()``（``max(1, floor(duration_s/sample_period_s))``，
    并至少要求 2 个有效样本）判定采样覆盖，因此本用例按相同 ``duration_s``/
    ``sample_period_s`` 持续采样到该数量，而不是固定 2 个保持样本后提前结束
    （否则 1 s/20 ms 配置只有 3 个样本，远低于覆盖要求）。停止请求插在采样
    序列中段，其后的停止探测样本同样计入并通过 ``_append`` 记录；停止证据键
    与判定语义保持不变。
    """
    if not _connect_for_case(arm, clock, evidence, motion=True):
        return False
    if _wait_fresh_model_state(arm, config, clock, wait_until, evidence) is None:
        return False
    if not _activate_for_motion(arm, clock, evidence):
        return False
    anchor = _read_measured_anchor(arm, evidence)
    if anchor is None:
        return False
    # 先发一帧保持目标：证明已进入 ACTIVE 且后续停止有可观测的发布/控制权路径。
    if not _send_motion_target(
        arm, anchor, step=0, clock=clock, evidence=evidence
    ):
        # m2：发送失败原因已记录在 evidence.reasons；仍走统一停止/证据收尾，
        # 不把“未发送运动目标”表述成“缺少停止确认”。
        return _finish_motion_attempt(
            arm, config, clock, wait_until, evidence, False
        )
    sample_count = max(2, int(config.expected_sample_count()))
    # 第 2 个样本后请求停止：既保证停止前有可观测的保持反馈，又让冻结时长内
    # 的采样骨架不依赖停止探测样本数量。
    stop_after_sample = min(2, sample_count)
    sample_period = float(config.sample_period_s)
    started = float(clock())
    for index in range(1, sample_count + 1):
        wait_until(started + index * sample_period)
        if _sample_motion_state(arm, float(clock()), evidence) is None:
            # m2：采样失败原因已记录；仍请求停止并写停止证据。
            return _finish_motion_attempt(
                arm, config, clock, wait_until, evidence, False
            )
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        if index == stop_after_sample:
            _request_stop_with_evidence(arm, config, clock, wait_until, evidence)
    return True


# ---------------------------------------------------------------------------
# 关节跟踪用例（single_joint / multi_joint：S6）
# ---------------------------------------------------------------------------


def _joint_tracking_target(
    anchor: np.ndarray,
    phases: tuple[_JointRampPhase, ...],
    progress: float,
) -> np.ndarray:
    """按归一化进度给出模型序 7 维目标（未选关节恒等于本次实测锚点）。"""
    target = np.array(anchor, dtype=np.float64, copy=True)
    for phase in phases:
        if progress <= phase.start_ratio:
            continue
        span = phase.end_ratio - phase.start_ratio
        local = (progress - phase.start_ratio) / span if span > 0.0 else 1.0
        target[phase.joint_index] += _cosine_ramp(local) * phase.delta_rad
    return target


def _joint_tracking_step_count(total_duration_s: float, period_s: float) -> int:
    """按控制周期计算总发送帧数（至少 1 帧）。"""
    return max(1, round(total_duration_s / period_s))


def _preflight_complete_trajectory(
    arm: UnitreeR1DInterface,
    evidence: _CaseEvidence,
    targets: np.ndarray,
    *,
    anchor: np.ndarray,
) -> bool:
    """运动前对整条目标序列做位置/速度边界预检（R1D-SP02，fail-closed）。

    逐帧 ``build_active`` 的限位/步长检查只在发送时才触发，轨迹末端越界会
    造成“已接管并成功发布若干帧后才失败”（late-limit）。本函数在发送任何
    运动目标之前，把完整序列交给驱动实际命令策略预检；驱动缺少该能力时
    如实拒绝运动，不静默跳过（旧/替身驱动）。

    Args:
        arm: 被测驱动（须提供 ``preflight_target_sequence``）。
        evidence: 本次尝试证据容器（失败原因写回 ``reasons``）。
        targets: 完整模型序 7 维目标序列（按发送顺序）。
        anchor: 本次实测锚点（模型序 7 关节位置）。

    Returns:
        预检是否通过；False 时已追加“整轨迹预检失败：”原因且未发送任何目标。
    """
    preflight = getattr(arm, "preflight_target_sequence", None)
    if not callable(preflight):
        evidence.reasons.append(
            "整轨迹预检失败：驱动缺少 preflight_target_sequence 能力"
            "（fail-closed，不发送任何运动目标）"
        )
        return False
    try:
        preflight(targets, start_model_q=anchor)
    except Exception as exc:  # noqa: BLE001 - 预检拒绝一律显式失败，不得跳过
        evidence.reasons.append(
            f"整轨迹预检失败：{type(exc).__name__}: {exc}"
        )
        return False
    return True


def _joint_tracking_target_sequence(
    config: R1DAcceptanceConfig,
    anchor: np.ndarray,
    phases: list[_JointRampPhase],
    execution_mode: str,
) -> np.ndarray:
    """按冻结时长/控制周期生成整条升余弦目标序列（用于整轨迹预检）。"""
    total_duration = _joint_tracking_total_duration(
        config, len(phases), execution_mode
    )
    period = float(config.control_period_s)
    steps_total = _joint_tracking_step_count(total_duration, period)
    phase_tuple = tuple(phases)
    return np.stack(
        [
            _joint_tracking_target(anchor, phase_tuple, (step + 1) / steps_total)
            for step in range(steps_total)
        ]
    )


def _single_joint_wave_target_sequence(
    config: R1DAcceptanceConfig,
    anchor: np.ndarray,
    *,
    joint_index: int,
) -> np.ndarray:
    """按冻结时长/控制周期生成整条连续正弦目标序列（用于整轨迹预检）。"""
    if config.amplitude_rad is None or config.frequency_hz is None:
        raise RuntimeError(
            "连续正弦整轨迹预检要求已冻结 amplitude_rad/frequency_hz"
        )
    amplitude = float(config.amplitude_rad)
    frequency = float(config.frequency_hz)
    total_duration = float(config.duration_s)
    period = float(config.control_period_s)
    steps_total = _joint_tracking_step_count(total_duration, period)
    return np.stack(
        [
            _single_joint_wave_target(
                anchor,
                joint_index,
                amplitude_rad=amplitude,
                frequency_hz=frequency,
                nominal_elapsed_s=float(min(total_duration, (step + 1) * period)),
            )
            for step in range(steps_total)
        ]
    )


def _preflight_joint_tracking(
    config: R1DAcceptanceConfig,
    evidence: _CaseEvidence,
    arm: UnitreeR1DInterface,
    phases: list[_JointRampPhase],
    execution_mode: str,
) -> bool:
    """整条轨迹发送前的完整预检（参数有限性/阈值冻结/关节集/槽位与停止能力）。"""
    reasons: list[str] = []

    def _fail(detail: str) -> None:
        reasons.append(f"关节跟踪预检失败：{detail}")

    if not phases:
        _fail("冻结增量的非零关节集为空，没有可执行相位")
    if config.tracking_error_limit_rad is None:
        _fail("未冻结 tracking_error_limit_rad（无法逐关节判阈）")
    for name in (
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
    ):
        if getattr(config, name) is None:
            _fail(f"未冻结 {name}（停止/发布判据不完整）")
    if config.joint_signs is None or config.joint_offsets_rad is None:
        _fail("未冻结 joint_signs/joint_offsets_rad（无法把 SDK 目标换算成模型序）")
    for attribute in (
        "activate",
        "send_joint_command",
        "slow_stop",
        "get_arm_state",
        "get_status",
    ):
        if not callable(getattr(arm, attribute, None)):
            _fail(f"驱动缺少 {attribute}（反馈/发送/停止能力不完整）")
    if execution_mode not in ("single", *R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES):
        _fail(f"执行语义 {execution_mode!r} 非法")
    total_duration = _joint_tracking_total_duration(
        config, len(phases), execution_mode
    )
    steps_total = _joint_tracking_step_count(
        total_duration, float(config.control_period_s)
    )
    if steps_total < 2:
        _fail(
            f"总时长 {total_duration:.6f} s / 控制周期 "
            f"{float(config.control_period_s):.6f} s 仅 {steps_total} 帧，"
            "无法形成升余弦轨迹"
        )
    if steps_total < 2 * max(1, len(phases)):
        _fail(
            f"总帧数 {steps_total} 少于 2×相位关节数 {2 * max(1, len(phases))}，"
            "相位过短无法逐关节判定"
        )
    sample_count = max(1, math.floor(total_duration / float(config.sample_period_s)))
    if sample_count < 2:
        _fail(
            f"采样周期 {float(config.sample_period_s):.6f} s 相对总时长 "
            f"{total_duration:.6f} s 过大（仅 {sample_count} 个样本）"
        )
    evidence.reasons.extend(reasons)
    return not reasons


def _drive_joint_tracking(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
    *,
    anchor: np.ndarray,
    phases: list[_JointRampPhase],
    execution_mode: str,
) -> bool:
    """按相位发送升余弦目标并采样；sequential 相位末立即判定，失败即停。

    Returns:
        运动阶段是否完成且所有已判定相位通过（不表示整次尝试 pass；
        停止确认由评估层另行判定）。
    """
    limit = config.tracking_error_limit_rad
    if limit is None:
        raise RuntimeError("关节跟踪运动要求已冻结 tracking_error_limit_rad")
    phase_tuple = tuple(phases)
    phase_count = len(phases)
    total_duration = _joint_tracking_total_duration(
        config, phase_count, execution_mode
    )
    period = float(config.control_period_s)
    sample_period = float(config.sample_period_s)
    steps_total = _joint_tracking_step_count(total_duration, period)
    sample_count = max(1, math.floor(total_duration / sample_period))
    sample_horizon_s = 2.0 * sample_period
    phase_results: list[dict[str, Any]] = []
    evaluated = 0
    next_sample = 0
    started = float(clock())

    def _evaluate_next_phase(
        *, evidence_at_s: float | None = None
    ) -> tuple[dict[str, Any], list[str]]:
        """判定下一个相位；``evidence_at_s`` 给该次判定的证据截止时刻。

        相位边界判定发生在“本帧发送之前”：截止时刻取当次 ``clock()``，本帧
        自己的发布发生在判定之后（同一时钟刻度），因此重评估按“发布时刻严格
        早于该截止时刻、反馈时刻不晚于该截止时刻”截断即可复现在线证据；循环
        结束后判定剩余相位时证据已完整，传 None 使用当前时钟。
        """
        nonlocal evaluated
        phase = phases[evaluated]
        evaluated += 1
        # GLM-003：判定证据边界 = 判定时刻已 drain 的发布/采样行数。离线重评估
        # 按同一前缀切片重建证据集，避免“只按时间戳截断”在发布线程延迟时
        # 少算/多算一帧而导致在线判定与纯证据重评估不一致。
        evidence_publish_rows = len(evidence.publishes)
        evidence_sample_rows = len(evidence.samples)
        return _evaluate_joint_phase(
            config,
            phase,
            anchor=anchor,
            publishes=evidence.publishes,
            samples=evidence.samples,
            phase_start_s=started + phase.start_ratio * total_duration,
            phase_end_s=started + phase.end_ratio * total_duration,
            total_duration_s=total_duration,
            sample_horizon_s=sample_horizon_s,
            limit_rad=float(limit),
            evaluated_at_s=(
                float(clock()) if evidence_at_s is None else float(evidence_at_s)
            ),
            evidence_publish_rows=evidence_publish_rows,
            evidence_sample_rows=evidence_sample_rows,
        )

    def _abort_with_phase_failure() -> bool:
        evidence.joint_tracking = _build_joint_tracking_evidence(
            config,
            phases,
            execution_mode,
            phase_results,
            anchor=anchor,
            started_at_s=started,
            evaluated_at_s=float(clock()),
        )
        return False

    for step in range(steps_total):
        wait_until(started + step * period)
        progress = (step + 1) / steps_total
        # M2：每帧顺序固定为“收证据 → 采样 → 判定 → 发送”。任何一帧目标只能
        # 包含**已判通过**相位的关节增量；相位边界帧必须先判定再决定是否发送，
        # 否则未通过相位之后的关节会收到 phantom 增量，却又在原因里声称
        # “未发送其目标”（自相矛盾的证据）。
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        while (
            next_sample < sample_count
            and float(clock()) >= started + (next_sample + 1) * sample_period
        ):
            if _sample_motion_state(arm, float(clock()), evidence) is None:
                return _abort_with_phase_failure()
            next_sample += 1
        # sequential：非末相在相位边界先判定；失败时本帧不发送任何目标。
        while (
            execution_mode == "sequential"
            and evaluated < phase_count - 1
            and progress + 1e-12 >= phases[evaluated].end_ratio
        ):
            result_row, phase_reasons = _evaluate_next_phase(
                evidence_at_s=float(clock())
            )
            phase_results.append(result_row)
            if not bool(result_row.get("passed")):
                evidence.reasons.append(
                    f"序列中止：{result_row.get('joint')} 相位判定失败，"
                    f"后续关节 {[phase.joint_name for phase in phases[evaluated:]]} "
                    "未执行（未发送其目标）"
                )
                evidence.reasons.extend(phase_reasons)
                return _abort_with_phase_failure()
        target = _joint_tracking_target(anchor, phase_tuple, progress)
        if not _send_motion_target(
            arm, target, step=step, clock=clock, evidence=evidence
        ):
            return _abort_with_phase_failure()

    for index in range(1, _MOTION_SETTLE_SAMPLES + 1):
        wait_until(started + total_duration + index * sample_period)
        if _sample_motion_state(arm, float(clock()), evidence) is None:
            return _abort_with_phase_failure()
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)

    while evaluated < phase_count:
        result_row, phase_reasons = _evaluate_next_phase()
        phase_results.append(result_row)
        if not bool(result_row.get("passed")):
            evidence.reasons.extend(phase_reasons)

    evidence.joint_tracking = _build_joint_tracking_evidence(
        config,
        phases,
        execution_mode,
        phase_results,
        anchor=anchor,
        started_at_s=started,
        evaluated_at_s=float(clock()),
    )
    failed = [
        str(result_row.get("joint"))
        for result_row in phase_results
        if not bool(result_row.get("passed"))
    ]
    if failed:
        evidence.reasons.append(
            "逐关节跟踪未通过："
            + "、".join(failed)
            + "（逐关节判定，不取平均；各关节误差与阈值见 checks.joint_tracking）"
        )
        return False
    return True


def _single_joint_wave_target(
    anchor: np.ndarray,
    joint_index: int,
    *,
    amplitude_rad: float,
    frequency_hz: float,
    nominal_elapsed_s: float,
) -> np.ndarray:
    """按冻结幅值/频率生成连续正弦目标（仅选中关节偏离实测锚点）。"""
    target = np.array(anchor, dtype=np.float64, copy=True)
    target[joint_index] = float(anchor[joint_index]) + float(amplitude_rad) * math.sin(
        2.0 * math.pi * float(frequency_hz) * float(nominal_elapsed_s)
    )
    return target


def _preflight_single_joint_wave(
    config: R1DAcceptanceConfig,
    evidence: _CaseEvidence,
    arm: UnitreeR1DInterface,
    *,
    joint_index: int,
) -> bool:
    """连续正弦发送前的完整预检（阈值冻结/驱动能力/时长与帧数约束）。"""
    reasons: list[str] = []

    def _fail(detail: str) -> None:
        reasons.append(f"关节跟踪预检失败：{detail}")

    if config.tracking_error_limit_rad is None:
        _fail("未冻结 tracking_error_limit_rad（无法判定连续跟踪误差）")
    for name in (
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
    ):
        if getattr(config, name) is None:
            _fail(f"未冻结 {name}（停止/发布判据不完整）")
    if config.joint_signs is None or config.joint_offsets_rad is None:
        _fail("未冻结 joint_signs/joint_offsets_rad（无法把 SDK 目标换算成模型序）")
    for attribute in (
        "activate",
        "send_joint_command",
        "slow_stop",
        "get_arm_state",
        "get_status",
    ):
        if not callable(getattr(arm, attribute, None)):
            _fail(f"驱动缺少 {attribute}（反馈/发送/停止能力不完整）")
    if config.amplitude_rad is None or config.frequency_hz is None:
        _fail("未冻结 amplitude_rad/frequency_hz（连续正弦参数不完整）")
    if joint_index < 0 or joint_index >= R1D_ACCEPTANCE_ARM_JOINT_COUNT:
        _fail(f"选中关节下标 {joint_index} 越界（模型序 7 关节）")
    total_duration = float(config.duration_s)
    period = float(config.control_period_s)
    sample_period = float(config.sample_period_s)
    steps_total = _joint_tracking_step_count(total_duration, period)
    if steps_total < 4:
        _fail(
            f"总时长 {total_duration:.6f} s / 控制周期 {period:.6f} s 仅 "
            f"{steps_total} 帧，无法形成连续正弦轨迹（至少 4 帧）"
        )
    sample_count = max(1, math.floor(total_duration / sample_period))
    if sample_count < 2:
        _fail(
            f"采样周期 {sample_period:.6f} s 相对总时长 {total_duration:.6f} s"
            f" 过大（仅 {sample_count} 个样本）"
        )
    frequency_hz_value = config.frequency_hz
    if frequency_hz_value is not None:
        cycles = total_duration * float(frequency_hz_value)
        if cycles < 1.0:
            _fail(
                f"时长 {total_duration:.6f} s × 频率 {float(frequency_hz_value):.6f} Hz"
                f" = {cycles:.6f} 个周期 < 1（无法判定峰值覆盖）"
            )
    evidence.reasons.extend(reasons)
    return not reasons


def _drive_single_joint_wave(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
    *,
    anchor: np.ndarray,
    joint_index: int,
) -> bool:
    """按冻结幅值/频率发送连续正弦目标并逐帧采样，窗口末判定该关节。"""
    limit = config.tracking_error_limit_rad
    if limit is None:
        raise RuntimeError("连续正弦运动要求已冻结 tracking_error_limit_rad")
    if config.amplitude_rad is None or config.frequency_hz is None:
        raise RuntimeError("连续正弦运动要求已冻结 amplitude_rad/frequency_hz")
    amplitude = float(config.amplitude_rad)
    frequency = float(config.frequency_hz)
    total_duration = float(config.duration_s)
    period = float(config.control_period_s)
    sample_period = float(config.sample_period_s)
    steps_total = _joint_tracking_step_count(total_duration, period)
    sample_count = max(1, math.floor(total_duration / sample_period))
    sample_horizon_s = 2.0 * sample_period
    joint_name = config.joint_names[joint_index]
    phase = _JointRampPhase(
        joint_name=joint_name,
        joint_index=int(joint_index),
        delta_rad=amplitude,
        start_ratio=0.0,
        end_ratio=1.0,
    )
    started = float(clock())

    def _record(phase_rows: list[dict[str, Any]]) -> None:
        evidence.joint_tracking = _build_joint_tracking_evidence(
            config,
            [phase],
            "single",
            phase_rows,
            anchor=anchor,
            started_at_s=started,
            evaluated_at_s=float(clock()),
            waveform=_JOINT_TRACKING_WAVEFORM_CONTINUOUS,
        )

    next_sample = 0
    for step in range(steps_total):
        wait_until(started + step * period)
        # 目标时刻取标称进度（不取实际时钟），保证同冻结参数下逐位可复现。
        nominal_elapsed = min(total_duration, (step + 1) * period)
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)
        while (
            next_sample < sample_count
            and float(clock()) >= started + (next_sample + 1) * sample_period
        ):
            if _sample_motion_state(arm, float(clock()), evidence) is None:
                _record([])
                return False
            next_sample += 1
        target = _single_joint_wave_target(
            anchor,
            joint_index,
            amplitude_rad=amplitude,
            frequency_hz=frequency,
            nominal_elapsed_s=nominal_elapsed,
        )
        if not _send_motion_target(
            arm, target, step=step, clock=clock, evidence=evidence
        ):
            _record([])
            return False

    for index in range(1, _MOTION_SETTLE_SAMPLES + 1):
        wait_until(started + total_duration + index * sample_period)
        if _sample_motion_state(arm, float(clock()), evidence) is None:
            _record([])
            return False
        _append_status_event(arm, clock, evidence.status_events)
        _drain_case_publishes(arm, evidence)

    # GLM-003：判定证据边界同样记录为当前已见行数，供纯证据重评估前缀切片。
    result_row, phase_reasons = _evaluate_continuous_joint_window(
        config,
        joint_name=joint_name,
        joint_index=int(joint_index),
        anchor=anchor,
        publishes=evidence.publishes,
        samples=evidence.samples,
        phase_start_s=started,
        phase_end_s=started + total_duration,
        amplitude_rad=amplitude,
        frequency_hz=frequency,
        sample_horizon_s=sample_horizon_s,
        limit_rad=float(limit),
        evaluated_at_s=float(clock()),
        evidence_publish_rows=len(evidence.publishes),
        evidence_sample_rows=len(evidence.samples),
    )
    _record([result_row])
    if not bool(result_row.get("passed")):
        evidence.reasons.extend(phase_reasons)
        evidence.reasons.append(
            f"逐关节跟踪未通过：{joint_name}（连续正弦单关节判定；"
            "误差与阈值见 checks.joint_tracking）"
        )
        return False
    return True


def _run_single_joint_wave_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> bool:
    """执行 single_joint 的连续正弦（wave）路径：锚定 → 激活 → 预检 → 扫掠。"""
    if not _connect_for_case(arm, clock, evidence, motion=True):
        return False
    if _wait_fresh_model_state(arm, config, clock, wait_until, evidence) is None:
        return False
    if not _activate_for_motion(arm, clock, evidence):
        return False
    anchor = _read_measured_anchor(arm, evidence)
    if anchor is None:
        return False
    indices = config.selected_joint_indices()
    if len(indices) != 1:
        evidence.reasons.append(
            "关节跟踪预检失败：single_joint 的连续正弦必须恰有 1 个非零增量"
            f"（实际 {len(indices)} 个：{list(indices)!r}）"
        )
        return _finish_motion_attempt(arm, config, clock, wait_until, evidence, False)
    joint_index = int(indices[0])
    if not _preflight_single_joint_wave(
        config, evidence, arm, joint_index=joint_index
    ):
        return _finish_motion_attempt(arm, config, clock, wait_until, evidence, False)
    # R1D-SP02：整轨迹位置/速度限位必须在发送任何运动目标之前检查，
    # 否则轨迹末端越界会表现为“已接管并发布若干帧后才失败”。
    targets = _single_joint_wave_target_sequence(
        config, anchor, joint_index=joint_index
    )
    if not _preflight_complete_trajectory(arm, evidence, targets, anchor=anchor):
        return _finish_motion_attempt(arm, config, clock, wait_until, evidence, False)
    completed = _drive_single_joint_wave(
        arm,
        config,
        clock,
        wait_until,
        evidence,
        anchor=anchor,
        joint_index=joint_index,
    )
    return _finish_motion_attempt(arm, config, clock, wait_until, evidence, completed)


def _run_joint_tracking_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
    *,
    execution_mode: str,
) -> bool:
    """执行关节跟踪用例：锚定 → 激活 → 预检 → 升余弦相位 → 停止证据。"""
    if not _connect_for_case(arm, clock, evidence, motion=True):
        return False
    if _wait_fresh_model_state(arm, config, clock, wait_until, evidence) is None:
        return False
    if not _activate_for_motion(arm, clock, evidence):
        return False
    anchor = _read_measured_anchor(arm, evidence)
    if anchor is None:
        return False
    indices = config.selected_joint_indices()
    phases = _joint_ramp_phases(config, indices, execution_mode)
    if not _preflight_joint_tracking(config, evidence, arm, phases, execution_mode):
        return _finish_motion_attempt(arm, config, clock, wait_until, evidence, False)
    required = _joint_tracking_target(anchor, tuple(phases), 1.0)
    deviation = _motion_target_deviation(config, required)
    limit = config.position_reached_rad
    if deviation is not None and limit is not None and deviation > float(limit):
        evidence.reasons.append(
            "关节跟踪目标不一致：实测锚点+冻结增量与冻结 target_rad 偏差 "
            f"{deviation:.6f} rad > 冻结到位容差 {float(limit):.6f} rad"
            "（本次不发送运动目标）"
        )
        return _finish_motion_attempt(arm, config, clock, wait_until, evidence, False)
    # R1D-SP02：整轨迹位置/速度限位必须在发送任何运动目标之前检查，
    # 否则轨迹末端越界会表现为“已接管并发布若干帧后才失败”。
    targets = _joint_tracking_target_sequence(config, anchor, phases, execution_mode)
    if not _preflight_complete_trajectory(arm, evidence, targets, anchor=anchor):
        return _finish_motion_attempt(arm, config, clock, wait_until, evidence, False)
    completed = _drive_joint_tracking(
        arm,
        config,
        clock,
        wait_until,
        evidence,
        anchor=anchor,
        phases=phases,
        execution_mode=execution_mode,
    )
    return _finish_motion_attempt(arm, config, clock, wait_until, evidence, completed)


def _run_single_joint_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> bool:
    """执行 single_joint：升余弦 ramp（point_to_point）或连续正弦（wave）。"""
    if config.motion_mode == "wave":
        return _run_single_joint_wave_case(arm, config, clock, wait_until, evidence)
    return _run_joint_tracking_case(
        arm, config, clock, wait_until, evidence, execution_mode="single"
    )


def _run_multi_joint_case(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    clock: Callable[[], float],
    wait_until: Callable[[float], None],
    evidence: _CaseEvidence,
) -> bool:
    """执行 multi_joint：按显式 joint_sequence_mode 逐关节或同臂同步跟踪。"""
    execution_mode = config.joint_sequence_mode
    if execution_mode not in R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES:
        evidence.reasons.append(
            "关节跟踪预检失败：multi_joint 未显式冻结 joint_sequence_mode"
            f"（{'/'.join(R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES)}），"
            f"实际 {execution_mode!r}"
        )
        return False
    return _run_joint_tracking_case(
        arm, config, clock, wait_until, evidence, execution_mode=execution_mode
    )


_CASE_RUNNERS: dict[str, Callable[..., bool]] = {
    "read_only": _run_read_only_case,
    "hold": _run_hold_case,
    "point_to_point": _run_point_to_point_case,
    "stop": _run_stop_case,
    "single_joint": _run_single_joint_case,
    "multi_joint": _run_multi_joint_case,
}


def _unimplemented_case_message(case: str) -> str:
    """返回未实现用例的显式拒绝文案（不含切片版本号，随实现清单推进）。"""
    return (
        f"验收用例 {case} 尚未实现（已实现："
        f"{', '.join(R1D_ACCEPTANCE_IMPLEMENTED_CASES)}）；"
        "实现前显式拒绝，不回退成 tracking、不产出伪 pass（S6 逐项实现）"
    )


# ---------------------------------------------------------------------------
# 来源信息与证据标记（M4/M5：一律按事实计算，禁止硬编码常量）
# ---------------------------------------------------------------------------

_GIT_STATUS_TIMEOUT_S = 10.0
"""读取 ``git status --porcelain`` 的超时（秒）。"""

_REPO_ROOT = Path(__file__).resolve().parents[3]
"""仓库根目录（本文件位于 ``<root>/src/real/r1d/acceptance.py``）。"""

_EVIDENCE_KIND_REAL_SDK = "real_sdk"
_EVIDENCE_KIND_FAKE = "fake"
_EVIDENCE_KIND_UNKNOWN = "unknown"
_EVIDENCE_KINDS: tuple[str, ...] = (
    _EVIDENCE_KIND_REAL_SDK,
    _EVIDENCE_KIND_FAKE,
    _EVIDENCE_KIND_UNKNOWN,
)

_INSTALLED_SDK_DISTRIBUTION = "unitree_sdk2py"
"""安装态 SDK 的发行版名（与期望身份常量分开探测，不得写死版本号）。"""

_CYCLONEDDS_DISTRIBUTION = "cyclonedds"
"""CycloneDDS Python 绑定的发行版名。"""

_R1D_PROTOCOL_MANIFEST_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_protocol_manifest.yaml"
"""仓库内 R1D 协议 manifest 的固定位置（R1D-R04 溯源用；存在与否按事实探测）。"""


def _resolve_protocol_manifest() -> tuple[str | None, str | None, str | None]:
    """读取协议 manifest 的路径与 sha256（R1D-R04）。

    只登记仓库内既有 manifest 的事实：文件缺失或读取/哈希失败时返回
    ``(None, None, 中文原因)``，不编造路径与哈希。

    Returns:
        ``(路径字符串, sha256 十六进制字符串, 失败原因)``；成功时原因为 None。
    """
    path = _R1D_PROTOCOL_MANIFEST_PATH
    if not path.is_file():
        return None, None, f"协议 manifest 不存在：{path}"
    try:
        digest = file_sha256(path)
    except OSError as exc:
        return None, None, f"协议 manifest 读取失败：{type(exc).__name__}: {exc}"
    return str(path), digest, None


def _resolve_driver_parameters(
    arm: UnitreeR1DInterface,
) -> tuple[dict[str, Any] | None, str | None]:
    """取驱动实际生效参数快照（R1D-R04）。

    值必须来自驱动构造期实际保存的参数；驱动未提供该能力或读取异常时
    如实返回原因，不填默认值冒充。

    Args:
        arm: 被测驱动。

    Returns:
        ``(参数字典, 失败原因)``；成功时原因为 None。
    """
    getter = getattr(arm, "driver_parameters", None)
    if not callable(getter):
        return None, "驱动未提供 driver_parameters()（无法溯源有效运行参数）"
    try:
        parameters = getter()
    except Exception as exc:  # noqa: BLE001 - 溯源失败如实记录，不中断验收
        return None, f"读取驱动有效参数失败：{type(exc).__name__}: {exc}"
    return parameters, None


def _git_worktree_dirty() -> tuple[bool | None, str | None]:
    """按 ``git status --porcelain`` 判定当前工作树是否含未提交改动。

    本批改动在验收时尚未提交：若把“提交 SHA”当成代码身份而不记录工作树脏/净，
    真实 attempt 会把改动中的代码记成干净提交（M5 实证）。因此这里显式探测
    工作树状态，探测失败时返回 ``(None, 原因)``，绝不默认成“干净”。

    Returns:
        ``(dirty, error)``：dirty 为 True/False；无法判定时 (None, 原因)。
    """
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            timeout=_GIT_STATUS_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"执行 git status 失败：{type(exc).__name__}: {exc}"
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()
        return (
            None,
            f"git status 返回码 {completed.returncode}：{detail or '无 stderr 输出'}",
        )
    text = completed.stdout.decode("utf-8", "replace")
    return bool(text.strip()), None


def _installed_distribution_version(distribution: str) -> str | None:
    """读取已安装发行版版本（未安装或元数据不可用时返回 None）。

    只查 ``importlib.metadata``，不 import 目标包（避免触发 DDS/SDK 初始化）。

    Args:
        distribution: 发行版名（如 ``"cyclonedds"``/``"unitree_sdk2py"``）。

    Returns:
        版本字符串；未安装/元数据损坏时为 None。
    """
    try:
        return str(importlib.metadata.version(distribution))
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 - 元数据损坏等极端情况不得中断验收
        logger.warning(
            "读取发行版版本失败：%s（%s: %s）", distribution, type(exc).__name__, exc
        )
        return None


def _is_real_sdk_transport(transport: Any) -> bool:
    """判定传输层实例是否为真实 SDK 传输实现（只读 isinstance，不 import SDK）。

    真实传输类在模块导入期即存在（SDK 本体由 :meth:`_load_sdk_bundle` 懒加载），
    因此该判定不会触发 DDS 初始化。
    """
    try:
        from src.real.r1d.r1d_transport import SdkR1DTransport
    except Exception:  # noqa: BLE001 - 传输模块不可导入时无法判定
        return False
    return isinstance(transport, SdkR1DTransport)


def _resolve_evidence_kind(transport: Any) -> str:
    """判定本次尝试的 SDK 证据来源类别（``real_sdk``/``fake``/``unknown``）。

    判定顺序：① 传输层自报 ``evidence_kind``（三种合法值原样采信，未知值记
    ``unknown``）；② 实例是真实 ``SdkR1DTransport`` → ``real_sdk``；③ 无传输层
    → ``unknown``；④ 其余注入的替身传输层 → ``fake``（明确不是真实 SDK 边界）。

    Args:
        transport: 驱动的传输层实例（驱动未暴露时为 None）。

    Returns:
        ``"real_sdk"`` / ``"fake"`` / ``"unknown"`` 之一。
    """
    declared = getattr(transport, "evidence_kind", None)
    if isinstance(declared, str):
        return declared if declared in _EVIDENCE_KINDS else _EVIDENCE_KIND_UNKNOWN
    if transport is None:
        return _EVIDENCE_KIND_UNKNOWN
    if _is_real_sdk_transport(transport):
        return _EVIDENCE_KIND_REAL_SDK
    return _EVIDENCE_KIND_FAKE


def _resolve_shared_clock(
    clock: Callable[[], float], arm: UnitreeR1DInterface
) -> bool:
    """判定验收采样与驱动传输是否使用同一时钟来源（对齐旧诊断 ``_shared_clock``）。

    旧实现写死 ``clock is not None``：默认路径（CLI 不传 clock）恒为 False，与
    “驱动/传输共用同一 ``time.monotonic`` 实例”的事实相反（M4）。这里改为按
    “采样时钟与传输层时钟是否为同一对象”判定：

    * 默认路径：``run_r1d_acceptance`` 取 ``arm._clock``，``build_r1d_arm`` 把同一
      clock 实例同时传给驱动与真实传输层 → True；
    * 显式注入与传输层不同的时钟 → False（跨时基，发布/采样时刻不可直接比较）。

    Args:
        clock: 本次验收实际使用的采样时钟。
        arm: 被测驱动（只读访问 ``_transport``/``_clock``，不修改驱动）。

    Returns:
        是否同一时钟来源。
    """
    transport_clock = getattr(getattr(arm, "_transport", None), "_clock", None)
    return bool(callable(transport_clock) and transport_clock is clock)


def _resolve_full_state_available(samples: list[SampleRecord]) -> bool:
    """判定本次尝试是否真的读到过完整 35 槽状态帧（``full_q/full_dq`` 非空）。

    Args:
        samples: 本次尝试的状态采样行（收尾快照前的采集行）。

    Returns:
        至少一条有效样本同时携带 ``full_q`` 与 ``full_dq`` 时为 True。
    """
    return any(
        row.get("error") is None
        and row.get("full_q") is not None
        and row.get("full_dq") is not None
        for row in samples
    )


def _resolve_frame_aligned(samples: list[SampleRecord]) -> bool:
    """判定样本 q/dq 与时间戳是否来自同一帧（M3 修好后按事实计算）。

    运动/停止样本由 :func:`_read_frame_state` 从**同一帧**换算模型序状态并写入
    该帧的 ``received_at``；因此“同帧对齐”等价于：所有有效模型序样本都带
    ``received_at``。只读用例没有模型序样本时，检查原生整帧样本
    （``full_q/full_dq`` 与 ``received_at`` 同样来自一帧）。

    Args:
        samples: 本次尝试的状态采样行。

    Returns:
        有有效样本且全部带接收时刻时为 True；否则 False（不硬编码）。
    """
    model_samples = [
        row
        for row in samples
        if row.get("error") is None
        and row.get("q") is not None
        and row.get("dq") is not None
    ]
    if model_samples:
        return all(row.get("received_at") is not None for row in model_samples)
    full_samples = [
        row
        for row in samples
        if row.get("error") is None
        and row.get("full_q") is not None
        and row.get("full_dq") is not None
    ]
    return bool(full_samples) and all(
        row.get("received_at") is not None for row in full_samples
    )


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _validate_run_inputs(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    output_dir: Path,
) -> None:
    """运行前输入校验（不触碰驱动状态、不创建目录）。"""
    if not isinstance(arm, UnitreeR1DInterface):
        raise TypeError("arm 必须是 UnitreeR1DInterface")
    if not isinstance(config, R1DAcceptanceConfig):
        raise TypeError("config 必须是 R1DAcceptanceConfig")
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir 必须是 pathlib.Path")
    phase = arm.get_status().phase
    if phase != "CLOSED":
        raise RuntimeError(
            f"验收要求输入驱动处于 CLOSED，实际 phase={phase}："
            "本模块拥有连接→清理生命周期，不接受已运行驱动"
        )
    if config.case not in R1D_ACCEPTANCE_IMPLEMENTED_CASES:
        raise NotImplementedError(_unimplemented_case_message(config.case))
    if config.case == "multi_joint" and (
        config.joint_sequence_mode not in R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES
    ):
        raise ValueError(
            "multi_joint 必须显式冻结 joint_sequence_mode"
            f"（{'/'.join(R1D_ACCEPTANCE_JOINT_SEQUENCE_MODES)}），"
            f"实际 {config.joint_sequence_mode!r}"
        )
    if not output_dir.name:
        raise ValueError("output_dir 必须带目录名（用作 attempt_id）")
    if output_dir.exists():
        raise FileExistsError(
            f"输出目录已存在，拒绝覆盖：{output_dir}"
            "（每个 attempt 必须独立目录）"
        )


def _identity_str_tuple(value: Any) -> tuple[str, ...] | None:
    """把驱动身份快照里的名称序列规范化为 ``tuple[str, ...]``。

    只接受非字符串的序列（字符串按单元素迭代会产生误导性比较）；元素必须是
    字符串，否则返回 None（调用方按“字段不可核对”处理，fail-closed）。
    """
    if isinstance(value, str) or not isinstance(value, Sequence):
        return None
    items = tuple(value)
    if not all(isinstance(item, str) for item in items):
        return None
    return items


def _identity_float_tuple(value: Any) -> tuple[float, ...] | None:
    """把驱动身份快照里的数值序列规范化为 ``tuple[float, ...]``。

    非法类型或不可转换元素返回 None（调用方按“字段不可核对”处理，fail-closed）。
    """
    if isinstance(value, str) or not isinstance(value, Sequence):
        return None
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None


def _validate_acceptance_binding(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
) -> None:
    """连接/接管前核对验收配置与被测驱动的身份、映射与周期（fail-closed）。

    背景（Codex 第2轮 C2-SP02）：仅校验驱动 ``phase == "CLOSED"`` 不足以证明
    “配置与驱动同源”。用右臂验收配置驱动左臂驱动时 CLOSED 同样成立，随后会在
    错误槽位发布并生成“侧别=右臂”的摘要。本函数在**零连接、零目录、零发布**
    阶段用驱动提供的只读身份快照（``acceptance_identity()``）逐项核对：

    1. 侧别 ``config.side`` 必须等于驱动硬件配置侧别；
    2. 关节名顺序必须与驱动 ``profile.active_joint_names``（模型序）逐位相同；
    3. 控制周期两侧都必须已配置且 ``math.isclose``；
    4. 配置已冻结校准（``joint_signs``/``joint_offsets_rad`` 非 None）时，必须
       与驱动冻结事实一致；read_only 配置不冻结校准（None）时跳过——保持
       “read_only 用例允许校准未冻结”的既有边界。配置已冻结而驱动未冻结即
       无法核对，显式拒绝。

    Args:
        arm: 被测驱动（须提供可调用的 ``acceptance_identity()``）。
        config: 本次验收配置。

    Raises:
        ValueError: 驱动未提供可调用的只读身份快照，或任一项与配置不一致。
            所有不一致合并为一条异常，便于一次暴露全部绑定问题。
    """
    identity_method = getattr(arm, "acceptance_identity", None)
    if not callable(identity_method):
        raise ValueError(  # noqa: TRY004 - 任务书要求 fail-closed 统一用 ValueError
            "验收配置与被测驱动不一致（连接/接管前拒绝）："
            "被测驱动未提供可调用的 acceptance_identity() 只读身份快照；"
            "验收要求驱动能证明侧别/关节映射/控制周期与配置同源，"
            "拒绝在无法核对时连接或接管"
        )
    try:
        identity = identity_method()
    except Exception as exc:
        raise ValueError(
            "验收配置与被测驱动不一致（连接/接管前拒绝）："
            f"读取驱动身份快照失败：{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(identity, Mapping):
        raise ValueError(  # noqa: TRY004 - 绑定不一致统一以 ValueError 拒绝
            "验收配置与被测驱动不一致（连接/接管前拒绝）："
            f"驱动身份快照必须是 Mapping，实际 {type(identity).__name__}"
        )

    problems: list[str] = []
    # 1) 侧别：错侧配置会以错误槽位发布，必须在连接前拒绝。
    driver_side = identity.get("side")
    if config.side != driver_side:
        problems.append(
            f"侧别不一致：配置 side={config.side!r}，驱动 side={driver_side!r}"
        )

    # 2) 关节名顺序：逐位同序才能保证目标映射到同一关节。
    driver_names = _identity_str_tuple(identity.get("joint_names"))
    if driver_names is None:
        problems.append("驱动身份缺少 joint_names（无法核对关节映射顺序）")
    elif tuple(config.joint_names) != driver_names:
        problems.append(
            f"关节名顺序不一致：配置 {tuple(config.joint_names)}，驱动 {driver_names}"
        )

    # 3) 控制周期：任一侧未配置即无法核对（不假设默认值）。
    driver_period = identity.get("control_period_s")
    config_period = config.control_period_s
    if config_period is None or driver_period is None:
        problems.append(
            "控制周期不可核对：配置 control_period_s="
            f"{config_period!r}，驱动 control_period_s={driver_period!r}"
        )
    else:
        try:
            driver_period_value = float(driver_period)
        except (TypeError, ValueError):
            problems.append(
                f"控制周期格式非法：驱动 control_period_s={driver_period!r}"
            )
        else:
            if not math.isclose(
                float(config_period),
                driver_period_value,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                problems.append(
                    "控制周期不一致：配置 "
                    f"{float(config_period)!r} s，驱动 {driver_period_value!r} s"
                )

    # 4) 校准冻结事实：read_only 配置不冻结校准（None）时跳过；配置已冻结
    #    而驱动未冻结或数值不同即无法核对，拒绝继续。
    for field_name, label in (
        ("joint_signs", "关节手性"),
        ("joint_offsets_rad", "关节零位偏置"),
    ):
        configured = getattr(config, field_name)
        if configured is None:
            continue
        configured_values = tuple(float(value) for value in configured)
        driver_values = _identity_float_tuple(identity.get(field_name))
        if driver_values is None:
            problems.append(
                f"驱动校准未冻结，无法核对{label}：配置已冻结 {field_name}，"
                f"驱动 {field_name}=None"
            )
            continue
        if len(driver_values) != len(configured_values):
            problems.append(
                f"{label}（{field_name}）长度不一致：配置 "
                f"{len(configured_values)}，驱动 {len(driver_values)}"
            )
            continue
        mismatched = [
            index
            for index, (left, right) in enumerate(
                zip(configured_values, driver_values)
            )
            if not math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)
        ]
        if mismatched:
            problems.append(
                f"{label}（{field_name}）不一致：关节位 {mismatched} 数值不同"
            )

    if problems:
        raise ValueError(
            "验收配置与被测驱动不一致（连接/接管前拒绝）："
            + "；".join(problems)
        )


def run_r1d_acceptance(
    arm: UnitreeR1DInterface,
    config: R1DAcceptanceConfig,
    output_dir: Path,
    *,
    clock: Callable[[], float] | None = None,
    wait_until: Callable[[float], None] | None = None,
) -> dict[str, object]:
    """执行一次验收尝试并写盘，返回验收摘要字典。

    生命周期（单次尝试独占）：校验输入 → 核对配置↔驱动绑定（连接前）→
    创建 attempt 目录 → 安装 SDK 观察钩子（默认关闭，本次尝试临时安装）→
    连接 → 等待新鲜反馈锚定 → 显式激活（仅运动用例）→ 分用例执行（含停止
    确认）→ 清理（必要时先停止，再断开）→ 还原观察钩子 → 冻结证据快照 →
    纯函数判定 → 写盘 → 返回摘要。

    Args:
        arm: 已注入传输层的驱动，必须处于 CLOSED（由工厂/测试注入，本函数
            不创建 transport）。
        config: 已验证的本次尝试配置（``R1DAcceptanceConfig``）。
        output_dir: 本次尝试的独立输出目录（必须不存在）。
        clock: 单调时钟；None 时使用驱动注入时钟或 ``time.monotonic``。
        wait_until: 等待到给定时刻的函数；None 时用注入时钟自旋等待。

    Returns:
        验收摘要字典（``build_acceptance_summary`` 结果，含 artifacts /
        可能的 artifact_write_error）；``verdict`` 为 pass/fail/aborted。

    Raises:
        TypeError: 参数类型不符。
        ValueError: 输出目录无目录名，或验收配置与被测驱动的身份/映射/周期/
            校准冻结事实不一致（连接/接管前拒绝）。
        FileExistsError: 输出目录已存在（拒绝覆盖）。
        RuntimeError: 输入驱动未处于 CLOSED。
        NotImplementedError: 用例在 S5/S6 尚未实现（显式拒绝）。
    """
    _validate_run_inputs(arm, config, output_dir)
    # 连接/接管前核对配置↔驱动身份：错侧/错映射/错周期必须零连接、零目录、
    # 零发布地失败，不能等到发布阶段才暴露。
    _validate_acceptance_binding(arm, config)

    clock_fn: Callable[[], float] = (
        clock if clock is not None else getattr(arm, "_clock", None) or _default_clock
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
        case=config.case,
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
        except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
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
    samples = evidence.samples
    sends = evidence.sends
    publishes = evidence.publishes
    status_events = evidence.status_events
    aborted = False
    aborted_reason: str | None = None
    case_completed = False
    final_phase: str | None = None
    try:
        case_runner = _CASE_RUNNERS[config.case]
        case_completed = bool(
            case_runner(arm, config, clock_fn, wait_fn, evidence)
        )
    except KeyboardInterrupt:
        aborted = True
        aborted_reason = "用户中断（Ctrl+C）"
        reasons.append("中止：用户中断（Ctrl+C）")
    except Exception as exc:
        reasons.append(f"验收过程异常：{type(exc).__name__}: {exc}")
        logger.exception("验收过程异常")
    finally:
        final_phase = _shutdown(arm, reasons, clock_fn, status_events)
        if sdk_evidence_available:
            try:
                transport.set_observer(None)  # type: ignore[union-attr]
            except Exception:
                logger.exception("还原 SDK 观察钩子失败（不影响结论，按证据完整处理）")
        try:
            _drain_publish_records(arm, consumed=len(publishes), rows=publishes)
        except Exception:
            logger.exception("收尾读取发布记录失败")

    observer_error_count = recorder.observer_error_count
    if sdk_evidence_available and hasattr(transport, "sdk_event_error_count"):
        try:
            observer_error_count += int(transport.sdk_event_error_count())  # type: ignore[union-attr]
        except Exception:
            logger.exception("读取 SDK 观察钩子失败计数失败")

    completed_normally = bool(case_completed and not aborted and not reasons)
    # 运动用例在用例流程内完成停止并填入证据（final_phase 期望 READ_ONLY）；
    # 未进入停止阶段（含只读/异常中断）沿用未请求停止的信息，评估层按此判失败。
    stop_info = evidence.stop if evidence.stop is not None else _stop_info(final_phase)
    # M4：三个证据标记按事实计算（旧实现写死 shared_clock=clock is not None、
    # full_state_available=False、frame_aligned=True，与事实可能相反）。
    shared_clock = _resolve_shared_clock(clock_fn, arm)
    full_state_available = _resolve_full_state_available(samples)
    frame_aligned = _resolve_frame_aligned(samples)
    diagnostic = snapshot_records(
        samples=samples,
        sends=sends,
        publishes=publishes,
        status_events=status_events,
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
    evaluation = evaluate_acceptance(
        acceptance_records, config, joint_tracking=evidence.joint_tracking
    )

    artifacts: dict[str, str] | None = None
    artifact_write_error: str | None = None
    try:
        artifacts = write_acceptance_artifacts(
            output_dir,
            acceptance_records,
            send_code_names=_ACCEPTANCE_SEND_CODE_NAMES,
        )
    except Exception as exc:
        # I-5：写盘失败不仅有 OSError（如 NaN 触发 json 序列化 ValueError、
        # 行结构异常 KeyError/TypeError）；一律降级 fail 并记录原因，避免清理后
        # 无摘要向上传播。
        artifact_write_error = f"{type(exc).__name__}: {exc}"
        logger.exception("验收产物写盘失败：%s", artifact_write_error)

    code_sha_error: str | None = None
    code_sha: str | None = None
    try:
        code_sha = _git_commit_sha()
    except Exception as exc:  # 该函数内部已兜底，此处仅防御性处理  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        code_sha_error = f"{type(exc).__name__}: {exc}"
    if code_sha is None and code_sha_error is None:
        code_sha_error = "git rev-parse 未返回提交号"
    # M5：工作树脏/净、解释器/平台、实际安装依赖版本、证据来源类别一律按事实
    # 记录；sdk_version 保留冻结的期望身份常量（旧 schema 兼容），期望身份另存
    # sdk_identity_expected，避免把“期望 SDK 版本”当成“已安装 SDK 版本”。
    code_dirty, code_dirty_error = _git_worktree_dirty()
    # R1D-R04：协议 manifest 与本次运行的有效参数也必须可核查；取不到时
    # 如实写 error（宁可为 None 也不编造路径/哈希/默认参数值）。
    manifest_path, manifest_sha256, manifest_error = _resolve_protocol_manifest()
    driver_parameters, driver_parameters_error = _resolve_driver_parameters(arm)
    provenance = AcceptanceProvenance(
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
    summary = build_acceptance_summary(
        acceptance_records, config, evaluation, provenance, artifacts=artifacts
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
        write_acceptance_summary(output_dir, summary)
    except Exception as exc:
        # I-5：同上，非 OSError 同样按写盘失败处理（pass 降级 fail）。
        logger.exception("验收摘要写盘失败")
        summary["summary_write_error"] = f"{type(exc).__name__}: {exc}"
        if summary["verdict"] == "pass":
            summary["verdict"] = "fail"
        summary["reasons"] = [
            *list(summary["reasons"]),
            f"验收摘要写盘失败：{type(exc).__name__}: {exc}",
        ]
    return summary


def _shutdown(
    arm: UnitreeR1DInterface,
    reasons: list[str],
    clock: Callable[[], float],
    status_events: list[StatusEvent],
) -> str | None:
    """清理驱动：断开连接并确认最终 CLOSED；返回最终 phase。

    本函数不吞错误：断开异常追加为失败原因；最终 phase 非 CLOSED 同样追加
    原因（清理未完成不得判通过）。
    """
    try:
        phase = arm.get_status().phase
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        reasons.append(f"清理失败：读取驱动状态异常：{type(exc).__name__}: {exc}")
        return None
    if phase == "CLOSED":
        return phase
    if phase in ("ACTIVE", "STOPPING"):
        # 失败/Ctrl+C 后的清理：只请求停止并确认退出阶段，不追加任何“回位”
        # 运动；停止请求失败只追加原因，不覆盖原始失败原因。
        try:
            arm.slow_stop()
        except Exception as exc:  # 清理必须兜底，不得掩盖原始失败
            reasons.append(
                f"清理失败：停止请求异常：{type(exc).__name__}: {exc}"
            )
            logger.exception("验收清理停止请求失败")
        _append_status_event(arm, clock, status_events)
    try:
        arm.disconnect()
    except Exception as exc:
        reasons.append(f"清理失败：disconnect 异常：{type(exc).__name__}: {exc}")
        logger.exception("验收清理 disconnect 失败")
    _append_status_event(arm, clock, status_events)
    try:
        final_phase = arm.get_status().phase
    except Exception as exc:  # noqa: BLE001 - 兜底记录所有异常，不得漏记驱动故障
        reasons.append(f"清理失败：读取最终状态异常：{type(exc).__name__}: {exc}")
        return None
    if final_phase != "CLOSED":
        reasons.append(f"清理未完成：最终 phase={final_phase}，期望 CLOSED")
    return final_phase


__all__ = [
    "R1D_ACCEPTANCE_IMPLEMENTED_CASES",
    "R1D_ACCEPTANCE_SDK_IDENTITY",
    "R1DAcceptanceConfig",
    "build_r1d_acceptance_config",
    "run_r1d_acceptance",
]
