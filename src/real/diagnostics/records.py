"""R1D 诊断证据快照与纯数据契约（内部模块）。

本模块只承载数据：状态采样、发送记录、发布记录、状态事件、停止信息，
以及评估结果与来源信息。它不接触驱动、线程、时钟、文件系统或 Git，也
不在 import 期做任何 I/O；旧模块 ``src.real.r1d_diagnostics`` 是唯一集成
边界（配置、执行器、采集、cleanup/wait/stop 与外部时钟/Git 来源）。

证据快照纪律（``snapshot_records``）：

- 行容器统一转为 tuple，逐行复制为新的普通 dict：行 dict 本身可改，但消费方
  约定只读；字段绑定在 ``DiagnosticRecords`` 上冻结，不承诺任意层级深复制；
- 行内 numpy 数组复制并置为只读，防止评估/写盘层意外改写驱动证据；其他
  值按原样保留（引用复制）；
- 停止信息字典复制；reasons/notes 复制为 tuple，保持原顺序且不去重
  （重复失败原因本身即诊断证据，不得静默合并）；
- 快照生成后，采集器源容器继续变化不影响已生成快照的行集合与行内数组内容
  ——收尾阶段 evaluate/build_summary/写盘必须消费同一份快照。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import (
    Any,
    Literal,
    Protocol,
    TypedDict,
    TypeVar,
    cast,
    runtime_checkable,
)

import numpy as np
from numpy.typing import NDArray

# 冻结的数值数组类型：行内模型序/完整帧数值一律为 float64 ndarray，
# 缺失项用 None 表示；快照会复制数组并置为只读。
FloatArray = NDArray[np.float64]


class SampleRecord(TypedDict):
    """单次状态采样记录。

    目标关节模型序 q/dq 与完整帧 q/dq 可各自缺失（降级采样），缺失项为
    None；``received_at``/``sequence`` 仅完整帧可用时存在；``t`` 是状态
    读取完成时刻。
    """

    t: float
    q: FloatArray | None
    dq: FloatArray | None
    full_q: FloatArray | None
    full_dq: FloatArray | None
    received_at: float | None
    source_time: float | None
    sequence: int | None
    mode_machine: int | None
    error: str | None
    model_error: str | None
    full_error: str | None


class SendRecord(TypedDict):
    """单次发送记录（``accepted_at`` 是驱动接受调用返回时刻，不是发布时刻）。"""

    step: int
    accepted_at: float
    target: FloatArray
    code: int


class PublishRecord(TypedDict):
    """单条发布记录（``published_at`` 来自驱动发布记录，与发送时刻不混用）。"""

    seq: int
    session_id: int
    kind: str
    published_at: float
    q_sdk: FloatArray | None
    mode_machine: int
    success: bool
    error: str | None


class StatusEvent(TypedDict):
    """一条状态事件（仅在 phase/fault/stop_confirmed 组合变化时记录）。"""

    t: float
    phase: str
    fault_reason: str | None
    stop_confirmed: bool | None
    last_publish_at: float | None


class StopInfo(TypedDict):
    """停止流程信息（诊断请求或 cleanup 兜底，二选一来源）。"""

    requested: bool
    requested_at_s: float | None
    software_detected_at_s: float | None
    feedback_below_threshold_at_s: float | None
    stop_confirmed: bool | None
    final_phase: str | None
    source: str | None


@dataclass(frozen=True)
class DiagnosticRecords:
    """收尾阶段的证据快照（字段绑定冻结、行容器 tuple、行内 ndarray 只读）。

    该快照是评估、摘要与写盘的唯一证据来源；行 dict 本身可改（消费方约定
    只读），行内数组为复制且只读，其他值按 ``_copy_row`` 的实际实现原样保留
    ——不承诺任意层级深复制。生成后采集器继续变化不影响本对象的行集合与
    行内数组内容，重复评估也不会累积原因或修改输入。
    """

    samples: tuple[SampleRecord, ...]
    sends: tuple[SendRecord, ...]
    publishes: tuple[PublishRecord, ...]
    status_events: tuple[StatusEvent, ...]
    stop_info: StopInfo
    reasons: tuple[str, ...]
    notes: tuple[str, ...]
    aborted: bool
    aborted_reason: str | None
    completed_normally: bool
    shared_clock: bool
    full_state_available: bool
    frame_aligned: bool


@runtime_checkable
class DiagnosticConfigView(Protocol):
    """评估/摘要层所需的只读配置视图（16 个构造字段 + 期望跨度方法）。

    该 Protocol 让纯层不依赖旧模块的配置类；``R1DDiagnosticConfig`` 天然
    满足结构，运行期用 ``isinstance`` 做结构自检。
    """

    @property
    def mode(self) -> str:
        """诊断模式（read_only 或 tracking）。"""

    @property
    def duration_s(self) -> float:
        """诊断时长（秒）。"""

    @property
    def sample_period_s(self) -> float | None:
        """read_only 状态采样周期（秒）；不适用时为 None。"""

    @property
    def send_period_s(self) -> float | None:
        """tracking 发送周期（秒）；不适用时为 None。"""

    @property
    def selected_joint(self) -> int | None:
        """tracking 选中关节（模型序 0..6）；不适用时为 None。"""

    @property
    def amplitude_rad(self) -> float | None:
        """tracking 波形峰值幅度（rad）；不适用时为 None。"""

    @property
    def frequency_hz(self) -> float | None:
        """tracking 波形频率（Hz）；不适用时为 None。"""

    @property
    def stop_confirm_dq_threshold(self) -> float | None:
        """停止反馈确认速度阈值（rad/s）；未冻结时为 None。"""

    @property
    def publish_deadline_s(self) -> float | None:
        """发布间隔期限（秒）；未冻结时为 None。"""

    @property
    def tracking_error_limit_rad(self) -> float | None:
        """跟踪误差阈值（rad）；未冻结时为 None。"""

    @property
    def stop_latency_limit_s(self) -> float | None:
        """停止延迟阈值（秒，反馈侧判定用）；未冻结时为 None。"""

    @property
    def joint_signs(self) -> tuple[int, ...] | None:
        """模型序 7 项方向符号；read_only 为 None。"""

    @property
    def joint_offsets_rad(self) -> tuple[float, ...] | None:
        """模型序 7 项零位偏移（rad）；read_only 为 None。"""

    @property
    def hardware_config_path(self) -> str | None:
        """现场硬件配置来源路径；未记录为 None。"""

    @property
    def hardware_config_sha256(self) -> str | None:
        """现场硬件配置文件 SHA256；未记录为 None。"""

    @property
    def side(self) -> str | None:
        """侧别（left/right）；未记录为 None。"""

    def expected_target_span_rad(self) -> float:
        """返回离散升余弦波形的预期目标跨度（rad）。

        Returns:
            模型序目标跨度（max−min，rad）。

        Raises:
            ValueError: 非 tracking 模式（read_only 无可验证波形）。
        """
        ...


@dataclass(frozen=True)
class DiagnosticEvaluation:
    """纯评估结果（判定与原因，不含文件/驱动/时间副作用）。"""

    publish_metrics: dict[str, Any]
    tracking_metrics: dict[str, Any] | None
    stop_metrics: dict[str, Any]
    verdict: Literal["pass", "fail", "aborted"]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class DiagnosticProvenance:
    """产物来源信息（由旧模块边界一次性采集后显式传入）。"""

    generated_at_utc: str
    code_sha: str | None
    code_sha_error: str | None
    sdk_version: str
    schema_version: int


_RowT = TypeVar("_RowT", bound=Mapping[str, Any])


def _copy_row(row: _RowT) -> _RowT:
    """复制一行记录：行 dict 为新的普通 dict，numpy 数组复制并置只读，其他值原样保留。

    只做单层复制：数组以外的值（含潜在的嵌套可变对象）按引用保留，因此不承诺
    任意层级深复制；行 dict 本身可改，消费方约定按只读使用。
    """
    copied: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, np.ndarray):
            array = np.array(value, copy=True)
            array.setflags(write=False)
            copied[key] = array
        else:
            copied[key] = value
    return cast(_RowT, copied)


def snapshot_records(
    *,
    samples: Sequence[SampleRecord],
    sends: Sequence[SendRecord],
    publishes: Sequence[PublishRecord],
    status_events: Sequence[StatusEvent],
    stop_info: StopInfo,
    reasons: Sequence[str],
    notes: Sequence[str],
    aborted: bool,
    aborted_reason: str | None,
    completed_normally: bool,
    shared_clock: bool,
    full_state_available: bool,
    frame_aligned: bool,
) -> DiagnosticRecords:
    """生成收尾阶段使用的证据快照（逐行新 dict + 数组复制只读，非任意层级深复制）。

    该函数在 cleanup 之后调用一次；返回对象的行集合与行内 ndarray 内容同采集器
    源容器解耦（行 dict 本身为新的普通 dict，其他值按 ``_copy_row`` 原样保留），
    后续评估/摘要/写盘只能读取该快照。入口参数使用具体行类型（而不是泛化的
    ``Mapping[str, Any]``），以固化行字典的键与数组 dtype 契约。

    Args:
        samples: 状态采样行序列（``SampleRecord``）。
        sends: 发送记录行序列（``SendRecord``）。
        publishes: 发布记录行序列（``PublishRecord``）。
        status_events: 状态事件行序列（``StatusEvent``）。
        stop_info: 停止信息字典（``StopInfo`` 七键）。
        reasons: 失败/清理原因序列（保持顺序与重复项）。
        notes: 降级说明序列（保持顺序与重复项）。
        aborted: 是否因中止（aborted 语义最高优先）结束。
        aborted_reason: 中止说明；未中止为 None。
        completed_normally: 流程是否正常完成（无失败原因时用于判定通过）。
        shared_clock: 是否使用驱动注入共享时钟。
        full_state_available: 是否取得完整非目标状态。
        frame_aligned: 是否取得同帧模型序状态。

    Returns:
        证据快照：字段绑定冻结、行容器为 tuple；行 dict 为新的普通 dict、行内
        ndarray 为复制且只读；其他值按 ``_copy_row`` 原样保留（不承诺任意层级
        深复制）。
    """
    return DiagnosticRecords(
        samples=tuple(_copy_row(row) for row in samples),
        sends=tuple(_copy_row(row) for row in sends),
        publishes=tuple(_copy_row(row) for row in publishes),
        status_events=tuple(_copy_row(row) for row in status_events),
        stop_info=_copy_row(stop_info),
        reasons=tuple(str(reason) for reason in reasons),
        notes=tuple(str(note) for note in notes),
        aborted=bool(aborted),
        aborted_reason=aborted_reason,
        completed_normally=bool(completed_normally),
        shared_clock=bool(shared_clock),
        full_state_available=bool(full_state_available),
        frame_aligned=bool(frame_aligned),
    )
