"""R1D 诊断证据快照与纯数据契约（内部模块）。

本模块只承载数据：状态采样、发送记录、发布记录、状态事件、停止信息，
以及评估结果与来源信息。它不接触驱动、线程、时钟、文件系统或 Git，也
不在 import 期做任何 I/O；同包集成模块 ``src.real.r1d.r1d_diagnostics`` 是唯一集成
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

# 诊断原始记录格式标识（S3，r1d-state-evidence-contract-v1）。
# 与旧产物 ``r1d_diagnostic_v1`` 的差别：发送记录记录真实调用窗口
# （call_started_at=调用前取时、call_returned_at=返回后取时）；旧格式
# accepted_at 的精确采时事件未核实，不解释为“驱动接受调用返回时刻”。
# 落盘后同时出现在 CSV 表头、NPZ 字段与两类摘要根键。
R1D_RECORDS_FORMAT = "r1d_records_v2"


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
    """单次发送记录（真实调用开始/返回时刻，不是发布或硬件接受时刻）。

    ``call_started_at`` 在调用 ``send_joint_command`` 之前取，
    ``call_returned_at`` 在该调用返回后立刻取；二者都不代表驱动内部受理
    时刻或硬件接受时刻。``None`` 只服务旧产物归一化：``r1d_records_v2``
    写盘前会统一拒绝 None/NaN/Inf/返回早于开始。
    """

    step: int
    call_started_at: float | None
    call_returned_at: float | None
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


# ---------------------------------------------------------------------------
# S4 验收证据契约（acceptance schema 增量）
# ---------------------------------------------------------------------------
# 本节新增验收（acceptance）所需的证据数据结构，**不改变**上面旧诊断 schema
# 的任何字段与语义：验收摘要会复用 ``DiagnosticRecords`` 作为项目侧证据
# （状态采样/发送/发布/状态事件/停止信息），并在其旁并列 SDK 原始调用事件与
# 发布 payload。验收判定同样只消费本模块的纯数据快照，因此可在无驱动、无
# SDK、无时钟的条件下由纯函数重算。
#
# 与旧诊断的差异只有两点：① 追加 attempt 身份（哪个用例、哪一侧、何时创建）；
# ② 追加 SDK 原始调用事件（API/阶段/单调时间/返回码或异常/必要状态字段）与
# 发布 payload（大数组走 NPZ 落盘，不进入实时循环同步写盘）。


class SdkCallEventRecord(TypedDict):
    """单条 SDK 原始调用事件（验收证据行）。

    事件由真实适配边界（``SdkR1DTransport``）在每次 SDK 调用前后产生，因此
    其 API/阶段/时间/返回或异常可直接证明“证据来自实际调用参数”，而不是测试
    脚本自行编造。``detail`` 只允许标量（bool/int/float/str/None），大数组必须
    走 ``SdkPublishPayloadRecord``（``has_payload`` 标记是否存在对应 payload）。
    """

    sequence: int  # 事件序号（同一次尝试内从 0 单调递增）
    api: str  # R1D_SDK_API_NAMES 之一
    stage: str  # R1D_SDK_STAGES 之一：open/acquire/publish/release/close
    outcome: str  # R1D_SDK_EVENT_OUTCOMES 之一：ok/error
    called_at: float  # 调用前单调时钟秒
    returned_at: float  # 调用结束单调时钟秒（≥ called_at）
    session_id: int | None  # 事件发生时的驱动会话号（close 前快照）
    detail: dict[str, Any]  # 标量细节（返回码、主题、写结果等）
    error_type: str | None  # outcome=error 时的异常类型名
    error_message: str | None  # outcome=error 时的异常消息
    has_payload: bool  # 是否伴随 SdkPublishPayloadRecord


class SdkPublishPayloadRecord(TypedDict):
    """单次 lowcmd 发布的完整 payload（验收证据行）。

    只在安装观察钩子时构造；未安装钩子的默认路径零额外分配、零额外时钟读取，
    不改变发布成功/异常语义。数组按 35 槽整机布局保存（SDK 侧数值，未换算
    模型序），供离线复核“实际发出的命令”与项目发布记录逐项对应。
    """

    sequence: int  # 对应 SdkCallEventRecord.sequence
    q: FloatArray  # 35 槽目标位置（SDK 侧数值）
    dq: FloatArray  # 35 槽目标速度
    kp: FloatArray  # 35 槽 kp
    kd: FloatArray  # 35 槽 kd
    tau: FloatArray  # 35 槽前馈力矩
    motor_mode: NDArray[np.uint8]  # 35 槽电机模式
    mode_pr: int  # 整机 PR 模式
    mode_machine: int  # 机型回读值
    crc: int  # 写入消息的 CRC 值


@dataclass(frozen=True)
class AcceptanceAttemptIdentity:
    """单次验收尝试的不可变身份。

    ``attempt_id`` 即本次尝试的独立输出目录名：目录已存在必须拒绝覆盖，
    因此身份字段同时是“该目录归属哪次尝试”的凭据。全部字段非空。

    Args:
        attempt_id: 尝试标识（输出目录名，调用方提供且唯一）。
        case: 验收用例名（``read_only/hold/point_to_point/stop/single_joint/multi_joint``）。
        side: 机体侧（``left``/``right``）。
        created_at_utc: 创建时刻的 UTC ISO-8601 字符串。

    Raises:
        ValueError: 任一字段为空字符串。
    """

    attempt_id: str
    case: str
    side: str
    created_at_utc: str

    def __post_init__(self) -> None:
        for name in ("attempt_id", "case", "side", "created_at_utc"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"验收尝试身份字段 {name} 必须是非空字符串")


@runtime_checkable
class AcceptanceConfigView(Protocol):
    """验收评估层可见的配置视图（结构子类型，按属性访问）。

    只暴露判定真正需要的字段：用例/侧、模型关节名、控制周期与采样/时长、
    运动参数、各阈值、冻结配置来源（模板与 hardware 配置路径/哈希）、以及
    跟踪误差换算所需的手性/零位偏置。``R1DAcceptanceConfig``（acceptance.py）
    实现本协议；评估层不依赖 acceptance.py 的具体类，也不 import 驱动/SDK。
    """

    # 注意：冻结配置是 frozen dataclass，属性只读；协议成员必须声明为
    # 只读 ``@property``，否则 frozen 实现无法满足可写属性协议（mypy 报错）。
    @property
    def case(self) -> str: ...

    @property
    def side(self) -> str: ...

    @property
    def joint_names(self) -> tuple[str, ...]: ...

    @property
    def control_period_s(self) -> float: ...

    @property
    def duration_s(self) -> float: ...

    @property
    def sample_period_s(self) -> float: ...

    @property
    def motion_mode(self) -> str | None: ...

    @property
    def target_rad(self) -> tuple[float, ...] | None: ...

    @property
    def deltas_rad(self) -> tuple[float, ...] | None: ...

    @property
    def amplitude_rad(self) -> float | None: ...

    @property
    def frequency_hz(self) -> float | None: ...

    @property
    def position_reached_rad(self) -> float | None: ...

    @property
    def tracking_error_limit_rad(self) -> float | None: ...

    @property
    def stop_confirm_dq_rad_s(self) -> float | None: ...

    @property
    def stop_latency_limit_s(self) -> float | None: ...

    @property
    def publish_deadline_s(self) -> float | None: ...

    @property
    def joint_signs(self) -> tuple[float, ...] | None: ...

    @property
    def joint_offsets_rad(self) -> tuple[float, ...] | None: ...

    @property
    def source_template_path(self) -> str: ...

    @property
    def source_template_sha256(self) -> str: ...

    @property
    def source_hardware_config_path(self) -> str: ...

    @property
    def source_hardware_config_sha256(self) -> str: ...

    def expected_sample_count(self) -> int:
        """返回按“时长/采样周期”计算的期望采样数（向下取整，至少 1）。"""
        ...


@dataclass(frozen=True)
class AcceptanceRecords:
    """验收尝试的全部证据快照（项目侧 + SDK 原始事件）。

    Args:
        attempt: 尝试身份。
        diagnostic: 项目侧证据快照（复用旧诊断 ``DiagnosticRecords``）。
        sdk_events: SDK 原始调用事件行（tuple，按 sequence 顺序）。
        sdk_payloads: 发布 payload 行（tuple，按 sequence 顺序）。
        observer_error_count: 观察钩子自身失败次数（事件构造/归档异常）。
        sdk_evidence_available: 本次尝试是否成功安装 SDK 观察钩子；False 表示
            SDK 原始事件证据不可得，判定不得因此给出通过。
    """

    attempt: AcceptanceAttemptIdentity
    diagnostic: DiagnosticRecords
    sdk_events: tuple[SdkCallEventRecord, ...]
    sdk_payloads: tuple[SdkPublishPayloadRecord, ...]
    observer_error_count: int
    sdk_evidence_available: bool


@dataclass(frozen=True)
class AcceptanceEvaluation:
    """验收纯函数判定结果。

    Args:
        verdict: ``pass``/``fail``/``aborted``（aborted 优先级最高）。
        reasons: 失败/中止原因（保持顺序与重复项）。
        checks: 结构化检查明细（写盘与复核共用，键集合由评估层冻结）。
        publish_metrics: 发布间隔指标（复用诊断指标函数）。
        tracking_metrics: 跟踪误差指标；未实施动作用例时为 None。
        stop_metrics: 停止指标（未请求停止时 requested=False 的占位结构）。
    """

    verdict: Literal["pass", "fail", "aborted"]
    reasons: tuple[str, ...]
    checks: dict[str, Any]
    publish_metrics: dict[str, Any]
    tracking_metrics: dict[str, Any] | None
    stop_metrics: dict[str, Any]


@dataclass(frozen=True)
class AcceptanceProvenance:
    """验收摘要的来源信息（代码版本/SDK 身份/schema 版本）。

    Args:
        generated_at_utc: 摘要生成时刻的 UTC ISO-8601 字符串。
        code_sha: 生成时的 Git 提交（失败为 None）。
        code_sha_error: 无法取得提交号时的原因。
        sdk_version: 固定 SDK 身份字符串（manifest 的 commit）。
        schema_version: 验收 schema 版本。
        code_dirty: 生成时工作树是否含未提交改动（``git status --porcelain``
            非空即 True；无法取得时为 None，原因见 ``code_dirty_error``）。
        code_dirty_error: 无法判定工作树脏/净时的原因（成功判定时为 None）。
        python_version: 生成时的 Python 版本（``platform.python_version()``）。
        platform_name: 生成时的平台标识（``platform.platform()``）。
        cyclonedds_version: 已安装 ``cyclonedds`` 发行版版本（未安装为 None）。
        installed_sdk_version: 已安装 ``unitree_sdk2py`` 发行版版本（未安装为
            None）；与 ``sdk_version``（期望身份常量）分离，避免把期望身份
            当成实际安装版本。
        evidence_kind: 本次尝试的 SDK 证据来源类别，取值 ``"real_sdk"`` /
            ``"fake"`` / ``"unknown"``（无法判定时）。
        sdk_identity_expected: 期望的 SDK 身份常量（与 installed 版本分开记录）。
        protocol_manifest_path: 协议 manifest 文件路径（字符串；读取失败为 None）。
        protocol_manifest_sha256: 协议 manifest 文件内容 sha256（读取失败为 None）。
        protocol_manifest_error: 无法读取/哈希协议 manifest 时的原因。
        driver_parameters: 本次运行的驱动有效参数可核查快照（来自驱动实际构造
            参数；无法取得时为 None，原因见 ``driver_parameters_error``）。
        driver_parameters_error: 无法取得驱动有效参数快照时的原因。

    说明：以上 8 个字段为追加字段（均带默认值，默认值等价于“无法判定/未安装”），
    追加在原有 5 个字段之后，保证旧 summary 读取与旧构造调用兼容。R1D-R04 再追加
    5 个字段（协议 manifest 溯源 + 驱动有效参数），同样追加在末尾并带默认值。
    """

    generated_at_utc: str
    code_sha: str | None
    code_sha_error: str | None
    sdk_version: str
    schema_version: int
    code_dirty: bool | None = None
    code_dirty_error: str | None = None
    python_version: str = ""
    platform_name: str = ""
    cyclonedds_version: str | None = None
    installed_sdk_version: str | None = None
    evidence_kind: str = "unknown"
    sdk_identity_expected: str = ""
    protocol_manifest_path: str | None = None
    protocol_manifest_sha256: str | None = None
    protocol_manifest_error: str | None = None
    driver_parameters: dict[str, Any] | None = None
    driver_parameters_error: str | None = None


def _copy_readonly_array(value: NDArray[Any], dtype: Any) -> NDArray[Any]:
    """复制数组为指定 dtype 的只读副本（快照隔离用）。"""
    copied = np.array(value, dtype=dtype, copy=True)
    copied.setflags(write=False)
    return copied


def _copy_sdk_event_row(row: SdkCallEventRecord) -> SdkCallEventRecord:
    """复制单条 SDK 事件行为新的普通 dict（detail 浅复制）。"""
    return SdkCallEventRecord(
        sequence=int(row["sequence"]),
        api=str(row["api"]),
        stage=str(row["stage"]),
        outcome=str(row["outcome"]),
        called_at=float(row["called_at"]),
        returned_at=float(row["returned_at"]),
        session_id=None if row["session_id"] is None else int(row["session_id"]),
        detail=dict(row["detail"]),
        error_type=None if row["error_type"] is None else str(row["error_type"]),
        error_message=(
            None if row["error_message"] is None else str(row["error_message"])
        ),
        has_payload=bool(row["has_payload"]),
    )


def _copy_sdk_payload_row(row: SdkPublishPayloadRecord) -> SdkPublishPayloadRecord:
    """复制单条发布 payload 行为新的普通 dict（数组复制且只读）。"""
    return SdkPublishPayloadRecord(
        sequence=int(row["sequence"]),
        q=_copy_readonly_array(row["q"], np.float64),
        dq=_copy_readonly_array(row["dq"], np.float64),
        kp=_copy_readonly_array(row["kp"], np.float64),
        kd=_copy_readonly_array(row["kd"], np.float64),
        tau=_copy_readonly_array(row["tau"], np.float64),
        motor_mode=_copy_readonly_array(row["motor_mode"], np.uint8),
        mode_pr=int(row["mode_pr"]),
        mode_machine=int(row["mode_machine"]),
        crc=int(row["crc"]),
    )


def snapshot_acceptance_records(
    *,
    attempt: AcceptanceAttemptIdentity,
    diagnostic: DiagnosticRecords,
    sdk_events: Sequence[SdkCallEventRecord],
    sdk_payloads: Sequence[SdkPublishPayloadRecord],
    observer_error_count: int,
    sdk_evidence_available: bool,
) -> AcceptanceRecords:
    """生成验收证据快照（收尾一次，评估/写盘只消费该快照）。

    与 ``snapshot_records`` 同一纪律：行容器转 tuple、行 dict 为新普通 dict、
    行内 ndarray 复制只读；``diagnostic`` 必须是已经冻结的 ``DiagnosticRecords``
    快照（调用方先 ``snapshot_records``），本函数不再重复复制其内容。

    Args:
        attempt: 尝试身份。
        diagnostic: 已冻结的项目侧证据快照。
        sdk_events: SDK 原始调用事件行序列。
        sdk_payloads: 发布 payload 行序列。
        observer_error_count: 观察钩子自身失败次数（非负整数）。
        sdk_evidence_available: 本次尝试是否成功安装 SDK 观察钩子。

    Returns:
        验收证据快照。

    Raises:
        TypeError: attempt/diagnostic 类型不符。
        ValueError: observer_error_count 为负整数。
    """
    if not isinstance(attempt, AcceptanceAttemptIdentity):
        raise TypeError("attempt 必须是 AcceptanceAttemptIdentity")
    if not isinstance(diagnostic, DiagnosticRecords):
        raise TypeError("diagnostic 必须是已冻结的 DiagnosticRecords")
    if isinstance(observer_error_count, bool) or not isinstance(
        observer_error_count, int
    ):
        raise TypeError("observer_error_count 必须是整数")
    if observer_error_count < 0:
        raise ValueError("observer_error_count 不能为负数")
    return AcceptanceRecords(
        attempt=attempt,
        diagnostic=diagnostic,
        sdk_events=tuple(_copy_sdk_event_row(row) for row in sdk_events),
        sdk_payloads=tuple(_copy_sdk_payload_row(row) for row in sdk_payloads),
        observer_error_count=observer_error_count,
        sdk_evidence_available=bool(sdk_evidence_available),
    )
