"""评价证据与恢复结果的唯一冻结契约（E1/S1）。

本模块是 ``episode.assessment`` 深包的契约层：只定义类型别名、接触证据、
完整评价证据与恢复保持结果，不读取回合状态、不构造/推进模型、不写文件。
``evidence``/``scoring``/``recovery`` 各切片只从本模块导入这些类型，禁止
第二份定义；旧路径 :mod:`src.sim.episode.evaluation` 只做同一对象导出。

数据所有权（plan「所有权与生命周期」）：

* history 与关节限位是**借用**：同一对象（ndarray 为 same object，list 为
  same list），不 copy、不改写 writable flags、不为“不可变”强制 tuple 化
  大历史；
* 借用期限为写者停止后、同一线程内 capture→score→（可选序列化）的短期
  窗口：窗口内调用者禁止任何别名写入、异步线程共享与持久缓存；窗口结束
  （评分返回/序列化完成）后本包不再引用这些对象，调用者可自由复用底层
  缓冲（旧证据如仍需使用必须自行复制）；
* ``frozen=True`` 只阻止字段属性重绑，不保证数组/列表底层不可变；
* 原始证据中的 NaN/Inf 原样保留，由评分层按协议决定严格 JSON 输出与数值
  失败判定——本模块不抹零、不替换、不提前清洗。

离线构造同样受支持：证据可完全由 ndarray/序列构造，不依赖 MuJoCo 或任何
回合对象。
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ContactEvidence",
    "EvaluationEvidence",
    "FloatArray",
    "RawContactField",
    "RecoveryOutcome",
    "ScalarHistory",
    "VectorHistory",
]

# 冻结的 float64 数组别名：证据中的数组按借用语义传递，本模块不做复制。
FloatArray = NDArray[np.float64]
# 向量历史：独立历史快照序列，或单个已堆叠数组 (N, width)。
VectorHistory = Sequence[FloatArray] | FloatArray
# 标量历史：独立标量序列，或单个已堆叠数组 (N,)。
ScalarHistory = Sequence[float] | FloatArray
# 接触事件的原始浮点字段：采集层不提前 ``float()``，保留原始对象（含 None、
# NaN/Inf 或非数值），由评分层在父相同消费时机转换；``Any`` 如实表达运行时
# 可能值，避免类型注解假装已归一。
RawContactField = Any


@dataclass(frozen=True)
class RecoveryOutcome:
    """恢复保持结果。"""

    start_step: int
    end_step: int
    steps: int
    failed: bool = False
    failure_reason: str | None = None
    safety_stop_reason: str | None = None
    numerical_failure: bool = False

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ContactEvidence:
    """单个接触事件的最小只读证据（完整原始顺序，不筛选、不合并）。

    缺省值严格对照旧评价输入：``step=-1`` 表示缺失索引，``time_s``/
    ``face_speed_m_s`` 缺省为 0.0，名称类字段缺省为空串，``distance_m``
    缺省为 ``None``（键缺失与显式 ``None`` 都不得伪装成 NaN/0）。

    浮点字段（``time_s``/``distance_m``/``face_speed_m_s``）与 ``step`` 保持采集
    时的**原始值**：采集层不提前 ``float()``/``int()``，显式 ``None``、NaN/Inf
    与任何非数值原始对象均原样保留，由评分层在父实现相同的消费时机转换并抛出与
    父同类型的异常（例如物理 ``face`` 路径的 ``TypeError``、非有限扫描“首个坏值
    即返回”的短路顺序）；缺失键仍取父缺省值。只有名称类字段用 ``str()``、布尔
    字段用 ``bool()`` 按父语义当场归一。

    Attributes:
        step: 事件零基 POST-step 的原始值；缺失键为父缺省 ``-1``，显式坏值
            （``None``/字符串/浮点/映射等）原样保留，评分层才 ``int()``。
        time_s: 旧版接触时间（秒）的原始值；缺失键 0.0，显式 ``None``、
            NaN/Inf/非数值对象原样保留，评分层才 ``float()``。
        ball_geom_name: 球侧 geom 名，缺失为空串。
        other_geom_name: 另一侧 geom 名，缺失为空串。
        surface_kind: 接触面类别（如 ``face``），缺失为空串。
        distance_m: 实际给定距离（米）的原始值；未提供为 ``None``，
            NaN/Inf/非数值对象原样保留，评分层才有限化。
        face_speed_m_s: 同帧拍面速度（米/秒）的原始值；缺失键 0.0，显式
            ``None``/NaN/Inf/非数值对象原样保留，评分层才 ``float()``。
        physical_contact: 是否为真实物理接触，缺省 ``False``。
        hit_type: 命中类型，缺省 ``"miss"``。
    """

    step: RawContactField = -1
    time_s: RawContactField = 0.0
    ball_geom_name: str = ""
    other_geom_name: str = ""
    surface_kind: str = ""
    distance_m: RawContactField = None
    face_speed_m_s: RawContactField = 0.0
    physical_contact: bool = False
    hit_type: str = "miss"


@dataclass(frozen=True)
class EvaluationEvidence:
    """一次回合结束后可独立复评的完整只读证据。

    字段只覆盖评分需要的数据，**不含** prep/assembly/env/model/runner/
    safety 等上下文：评分由显式协议参数驱动，不读取活跃 MuJoCo 状态，也不
    依赖回合编排对象。

    数据借用契约：``x_history``/``u_history``/``ball_pos_history``/
    ``ball_vel_history``/``tcp_speed_history``/``tau_history`` 与
    ``q_lower``/``q_upper``/``qdot_max`` 均直接借用调用方对象（同一对象，
    不 copy、不改 flags）；写者此时必须已经停止。借用期限为同线程
    capture→score→（可选序列化）窗口：窗口内调用者不得再写入、跨线程共享或
    持久缓存；窗口结束（评分返回/序列化完成）后本包不再引用这些对象，调用者
    可自由复用底层缓冲，旧证据如仍需使用必须自行复制。
    ``contact_events`` 与 ``run_metrics`` 是小型独立值快照。
    ``frozen=True`` 仅阻止属性重绑，不能保证数组/列表底层不可变。

    索引约定：``N = len(x_history) - int(history_includes_initial_state)``，
    即 N 只统计已执行物理步；``u_history`` 正常为 ``(N, nu)``。较短
    ``tau_history`` 仍按原对象完整借用/序列化（不转 ``None``、不裁剪）；
    “无法求完整积分”只影响评分输出的
    ``metrics.control_effort_integral_n2m2s``（为 ``None``），不改变证据本身；
    只有 ``tau_history=None`` 才表示缺失（旧评分入口抛 ``ValueError``）。原始
    证据允许含 NaN/Inf，本模块原样保留。

    Attributes:
        nq: 实际执行模型关节位置维数（不硬编码 7）。
        nu: 实际控制维数。
        dt: 实际物理步长（秒）。
        history_includes_initial_state: ``x_history`` 首帧是否为初始帧。
        x_history: 状态历史；(N+b, 2*nq)，b=int(flag)。
        u_history: 控制历史，正常完整记录 (N, nu)。
        ball_pos_history: 球位置历史；缺失为 ``None``，不得替成零。
        ball_vel_history: 球速度历史；缺失为 ``None``，不得替成零。
        tcp_speed_history: 末端 TCP 速率历史；正常 (N,)，不含初始帧。
        tau_history: 实际施加力矩历史；正常完整 (N, nu)，较短时按原对象完整
            借用（不转 ``None``、不裁剪）；仅积分不可得时输出指标 ``None``。
        contact_events: 完整原始顺序的接触事件，包括正距离接近/边框/无效拍速。
        q_lower: 关节位置下限 (nq,)，借用有效限位。
        q_upper: 关节位置上限 (nq,)，借用有效限位。
        qdot_max: 关节速度上限 (nq,)，借用有效限位。
        run_metrics: 主控制段指标投影（缺失键不伪造）。
        last_stop_reason: 安全器最终停止原因，独立标量。
        recovery: 最终不可变恢复结果。
        wall_time_s: 回合墙钟耗时（秒，可选），与旧评价入口一致。
        safety_evidence: 执行安全证据快照（合同 S3，可选）。默认 ``None``
            表示“无新安全证据”，评分层据此保持 legacy_v1 行为；未知字段值必须
            为 ``None``（不伪造 0/False）。末尾新增保证既有 kwarg 构造兼容。
        face_geom_name: 权威拍面 geom 名（B5/S12，可选）。R1D 由
            ``bundle.geometry.racket_face_geom`` 单源解析并随证据透传；默认
            ``None`` 表示旧证据没有该事实，v3 评分据此 fail-closed（不得用
            ``surface_kind`` 名字猜测替代）。末尾新增保证旧构造/解码兼容。
    """

    nq: int
    nu: int
    dt: float
    history_includes_initial_state: bool
    x_history: VectorHistory
    u_history: VectorHistory
    ball_pos_history: VectorHistory | None
    ball_vel_history: VectorHistory | None
    tcp_speed_history: ScalarHistory | None
    tau_history: VectorHistory | None
    contact_events: tuple[ContactEvidence, ...]
    q_lower: FloatArray
    q_upper: FloatArray
    qdot_max: FloatArray
    run_metrics: Mapping[str, object]
    last_stop_reason: str | None
    recovery: RecoveryOutcome
    wall_time_s: float | None = None
    # B3/S8：末尾新增（带默认值），旧调用方按既有关键字构造不受影响；
    # 只有采集层显式传入新安全证据时才非 None，评分层据此推断评分版本。
    safety_evidence: Mapping[str, Any] | None = None
    # B5/S12：末尾新增（带默认值），权威拍面 geom 名（D-006 单源）。
    # None 表示证据缺少该事实，v3 评分必须 fail-closed，不得回退名字猜测。
    face_geom_name: str | None = None
