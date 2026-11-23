"""只读评价证据采集与唯一兼容评价入口（E1/S2b）。

本模块负责把一次回合结束后**不能继续留在写者生命期内**的数据，从
:class:`~src.sim.episode.preparation.EpisodePreparation` /
:class:`~src.sim.episode.assembly.EpisodeAssembly` 中取出，封装为冻结的
:class:`~src.sim.episode.assessment.records.EvaluationEvidence`；同时保留旧
``evaluate_episode`` 入口形状：一次采集 → 一次纯评分，不缓存、不重复评分。

读取来源严格对照旧 ``src/sim/episode/evaluation.py::evaluate_episode``：

* ``assembly.sim_component``：六类 history、``contact_events`` 与初始帧标志；
* ``assembly.safety``：``last_stop_reason`` 标量；
* ``prep``：``dt`` 原值与 ``limits.q_lower/q_upper/qdot_max`` 限位对象；
* ``prep.execution``：只取 ``NQ``/``NU`` 维数，不调用 ``get_arm_state``；
* ``run_metrics``：只投影六键中实际存在键的值快照。

所有权与生命周期（约定，不是运行时强制的“深快照”）：

* :class:`EvaluationEvidence` 的 ``frozen=True`` **只阻止属性重绑**；本模块
  借用 history 与关节限位原对象（list 保持同一 list、ndarray 保持同一
  ndarray），不整段复制、不写回、不修改 ``writeable`` flags；
* 调用者必须在 ``capture_evaluation_evidence`` → ``evaluate_evidence`` →
  （可选）序列化 的同一线程窗口内保持独占：禁止通过原 prep/assembly 的
  别名写入同一 list/数组、禁止跨线程共享证据、禁止持久缓存后重复使用；
* 借用不是深快照：若调用者违约在 capture 之后修改原数组，证据会观察到该
  变化（示例见 ``tests/test_episode_assessment_evidence.py`` 的
  ``test_invalid_lifecycle_is_visible``）；本模块不提供昂贵的隐式防护；
* ``contact_events`` 被转成独立的小型 :class:`ContactEvidence` tuple，
  ``run_metrics`` 被投影为独立的小字典，二者不与被采集对象共享可变状态。

接触事件与指标字段的“缺省语义”与父实现一致：缺失键使用父缺省值，显式
``None`` 与缺失键区分处理，NaN/Inf 原样保留（不在采集层清洗）。其中
``time_s``/``distance_m``/``face_speed_m_s`` 与 ``step`` 都必须原样保留到
证据，由评分层在父实现相同的消费时机转换：浮点字段只在物理 ``face`` 事件
payload / 有限性扫描时 ``float()``，``step`` 只在 ``contact_success``（首个
物理 face 事件）与 evidence_issues 循环（全部事件）时 ``int()``。采集层
提前转换会改变父的异常分类与顺序：例如首事件物理 face/time_s=None 在父先抛
``TypeError``，若采集期对全部事件先 ``int(step)``，其后的非物理坏 step 会抢成
``ValueError``（RV1-SP03）。因此采集层不得把 ``None`` 洗成 0.0/-1，也不得
提前把坏 step 转成 int 或丢弃坏事件。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)

if TYPE_CHECKING:
    from src.sim.episode.assembly import EpisodeAssembly
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.preparation import EpisodePreparation

__all__ = ["capture_evaluation_evidence", "evaluate_episode"]

#: ``run_metrics`` 中允许进入证据的键（父评价入口实际消费的六键）。
#: 其他键直接丢弃；缺失键保持缺失，不发明 ``False``/``0``。
_RUN_METRIC_KEYS: tuple[str, ...] = (
    "total_steps",
    "safe_steps",
    "mpc_done",
    "stop_reason",
    "unsafe",
    "error",
)


def _event_field(event: object, name: str, default: Any = None) -> Any:
    """按父语义读取接触事件字段：Mapping 走 ``get``，对象走 ``getattr``。

    这是父 ``evaluation.py::_event_field`` 的本地副本：采集层必须先于评分层
    独立可用（scoring.py 由并行切片提供，且本模块顶层不得 import 它），因此
    不能复用评分层实现；两处语义保持一致。

    Args:
        event: 接触事件对象或映射。
        name: 字段名。
        default: 字段缺失时的缺省值。

    Returns:
        字段原值或缺省值。
    """
    if isinstance(event, Mapping):
        return event.get(name, default)
    return getattr(event, name, default)


def _provided_distance_raw(event: object) -> Any:
    """读取接触事件 ``distance_m`` 的“实际提供值”（缺失与显式 None 均为 None）。

    父 ``_provided_distance`` 区分“键缺失/属性缺失”和“实际提供值”，再对提供
    值做有限化；采集层保留原始值（含 NaN/Inf），有限化由评分层完成。

    Args:
        event: 接触事件对象或映射。

    Returns:
        ``distance_m`` 原值；未提供或显式 ``None`` 返回 ``None``。
    """
    if isinstance(event, Mapping):
        if "distance_m" not in event:
            return None
        return event["distance_m"]
    return getattr(event, "distance_m", None)


def _raw_float_field(event: object, name: str, default: float = 0.0) -> Any:
    """读取接触事件浮点字段的原始值，采集层不提前 ``float()``。

    父评分层在真正消费字段时才做 ``float(...)``：显式 ``None`` 在物理
    ``face`` 接触判定路径会抛 ``TypeError``，在非物理/非 face 路径则被跳过；
    NaN/Inf 与坏对象同样只在父消费时机暴露（review E05/R1-01）。采集层若
    提前 ``float()`` 会改变异常类型/时机（例如对全部事件提前转换后，父实现
    在“首个非有限值即返回”的短路之后根本不会触碰的事件也会先抛错），因此
    这里只做“缺失键取父缺省值、显式 None 与其余原始值原样返回”的读取。

    Args:
        event: 接触事件对象或映射。
        name: 字段名。
        default: 字段缺失时的父缺省值（不用于显式 ``None``）。

    Returns:
        字段原始值；缺失键返回 ``default``；显式 ``None`` 原样返回。
    """
    return _event_field(event, name, default)


def _contact_evidence_from_event(event: object) -> ContactEvidence:
    """把单个接触事件归一为小型 :class:`ContactEvidence`。

    字段缺省值严格对照父消费语义：``step=-1``、``time_s=0.0``、名称类为空
    串、``distance_m`` 未提供为 ``None``、``face_speed_m_s=0.0``、
    ``physical_contact=False``、``hit_type="miss"``。浮点字段（``time_s``/
    ``distance_m``/``face_speed_m_s``）与 ``step`` 均保留原始值，不在采集期
    ``float()``/``int()``：显式 ``None``、NaN/Inf 与坏对象均由评分层在父相同
    消费时机转换（见 :func:`_raw_float_field`）；不筛选、不合并、不重排事件。

    ``step`` 不提前 ``int()`` 是 RV1-SP03 的硬要求：父 ``evaluate_episode``
    先按事件顺序跑 ``contact_success``（首个物理 face 事件才 ``int(step)``，
    其余字段转换在其后），全部事件处理完才在 evidence_issues 循环对每个事件
    ``int(step)``。若采集期先转换，像“首事件物理 face/time_s=None，次事件
    非物理/step='bad'”的反例就会从父的 ``TypeError(float None)`` 变成
    ``ValueError(int bad)``；单个坏 step 父同样报错，因此只推迟转换、不吞错。

    Args:
        event: 接触事件对象或映射。

    Returns:
        独立的标量接触证据；``step`` 运行期可能为 ``_event_field`` 返回的
        原始值（含缺失键时的 -1），注解与浮点字段一样使用 ``RawContactField``
        如实表达未归一，``int()`` 留在评分层父消费点。
    """
    distance_raw = _provided_distance_raw(event)
    return ContactEvidence(
        # 原样保留 step（含缺失键的父缺省 -1），int() 留给评分层父消费点。
        step=_event_field(event, "step", -1),
        time_s=_raw_float_field(event, "time_s"),
        ball_geom_name=str(_event_field(event, "ball_geom_name", "")),
        other_geom_name=str(_event_field(event, "other_geom_name", "")),
        surface_kind=str(_event_field(event, "surface_kind", "")),
        distance_m=distance_raw,
        face_speed_m_s=_raw_float_field(event, "face_speed_m_s"),
        physical_contact=bool(_event_field(event, "physical_contact", False)),
        hit_type=str(_event_field(event, "hit_type", "miss")),
    )


def _project_run_metrics(run_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """把主控制段指标投影为六键中存在键的值快照。

    逐值类型校验、缺失 ``mpc_done`` 归一为 ``None`` 等父语义由评分层承担
    （R11）；采集层只做“存在键”的小字典投影，不改写、不补默认值，也不复制
    整个原映射。

    Args:
        run_metrics: 主控制段指标映射。

    Returns:
        只含六键中存在键的独立字典。
    """
    return {
        name: run_metrics[name] for name in _RUN_METRIC_KEYS if name in run_metrics
    }


def capture_evaluation_evidence(
    *,
    prep: EpisodePreparation,
    assembly: EpisodeAssembly,
    run_metrics: Mapping[str, Any],
    recovery: RecoveryOutcome,
    wall_time_s: float | None = None,
    safety_evidence: Mapping[str, Any] | None = None,
    face_geom_name: str | None = None,
) -> EvaluationEvidence:
    """在写者停止后采集一次回合的只读评价证据。

    只读取既有字段，不调用 ``execute``/``filter``/模型 API/文件/时间/RNG，
    不改变原 list/数组内容或 ``writeable`` flags。history 与关节限位直接借用
    原对象；``contact_events`` 与 ``run_metrics`` 生成独立的小型值快照。

    读取来源与父 ``evaluate_episode`` 完全一致：history/``contact_events``/
    初始帧标志来自 ``assembly.sim_component``，``dt``/限位来自 ``prep``，
    ``nq``/``nu`` 只从 ``prep.execution`` 的 ``NQ``/``NU`` 读取。

    ``safety_evidence`` 是 B3/S8 新增的**单源执行安全证据快照**（合同 S3）：
    采集层只原样透传调用方（编排层由观察器 finalize 得到的同一份映射），
    不读取 ``hit_type``/``X_history`` 反推、不补键、不伪造未知值；``None``
    表示无安全证据。

    ``face_geom_name`` 是 B5/S12 新增的**权威拍面 geom 名**（D-006 单源）：
    未显式传入时优先读取 ``assembly.contact_face_geom_name``（R1D 由
    ``bundle.geometry.racket_face_geom`` 解析）；两者都缺失时保持 ``None``，
    v3 评分据此 fail-closed，不用 ``surface_kind``/``hit_type`` 反推。

    Args:
        prep: 准备阶段结果（``execution``/``limits``/``dt``）。
        assembly: 组装阶段结果（``sim_component``/``safety``）。
        run_metrics: 主控制段指标；必须是 ``Mapping``。
        recovery: 恢复保持的最终不可变结果。
        wall_time_s: 回合墙钟耗时（可选），原样保留（含非有限值）。
        safety_evidence: 执行安全证据快照（合同 S3，可选）；原样透传，
            不复制、不修改。
        face_geom_name: 权威拍面 geom 名（B5/S12，可选）；``None`` 时回退到
            ``assembly.contact_face_geom_name``。

    Returns:
        冻结的 :class:`EvaluationEvidence`；数组/列表字段借用调用方对象。

    Raises:
        TypeError: ``run_metrics`` 不是 ``Mapping``（消息与父实现一致）。
        AttributeError: 必需字段缺失时按父直接属性访问语义抛出。
    """
    if not isinstance(run_metrics, Mapping):
        raise TypeError(
            "run_metrics 必须是 Mapping，收到 " f"{type(run_metrics).__name__}"
        )
    sim_component = assembly.sim_component
    safety = assembly.safety
    execution = prep.execution
    nq = int(execution.NQ)
    nu = int(execution.NU)
    # B5/S12：显式入参优先；否则从装配结果取单源拍面名（fake assembly
    # 可能没有该属性，getattr 默认 None 保持旧测试替身兼容）。
    resolved_face_geom_name = (
        face_geom_name
        if face_geom_name is not None
        else getattr(assembly, "contact_face_geom_name", None)
    )
    return EvaluationEvidence(
        nq=nq,
        nu=nu,
        # dt 保留原值（不 float 归一），使评分层的异常消息 repr 与父一致。
        dt=prep.dt,
        history_includes_initial_state=getattr(
            sim_component, "history_includes_initial_state", False
        ),
        # history 缺失时保持 None，由评分层抛父同款“评价输入缺失”ValueError；
        # 采集层不推进模型、也不擅自补空列表。
        x_history=getattr(sim_component, "X_history", None),
        u_history=getattr(sim_component, "U_history", None),
        ball_pos_history=getattr(sim_component, "ball_pos_history", None),
        ball_vel_history=getattr(sim_component, "ball_vel_history", None),
        tcp_speed_history=getattr(sim_component, "tcp_speed_history", None),
        tau_history=getattr(sim_component, "tau_history", None),
        contact_events=tuple(
            _contact_evidence_from_event(event)
            for event in sim_component.contact_events
        ),
        q_lower=prep.limits.q_lower,
        q_upper=prep.limits.q_upper,
        qdot_max=prep.limits.qdot_max,
        run_metrics=_project_run_metrics(run_metrics),
        last_stop_reason=getattr(safety, "last_stop_reason", None),
        recovery=recovery,
        wall_time_s=wall_time_s,
        # B3/S8：单源安全证据原样透传（不复制/不补默认值）；None 表示
        # 无新证据。
        safety_evidence=safety_evidence,
        # B5/S12：权威拍面 geom 名随证据透传到 v3 评分（None=fail-closed）。
        face_geom_name=resolved_face_geom_name,
    )


def evaluate_episode(
    *,
    prep: EpisodePreparation,
    assembly: EpisodeAssembly,
    run_metrics: Mapping[str, Any],
    protocol: EvaluationProtocol,
    recovery: RecoveryOutcome,
    wall_time_s: float | None = None,
    safety_evidence: Mapping[str, Any] | None = None,
    face_geom_name: str | None = None,
) -> dict[str, Any]:
    """旧 ``evaluate_episode`` 的唯一兼容入口：一次采集 + 一次纯评分。

    函数签名、默认值与异常语义与父 ``evaluation.evaluate_episode`` 一致；
    本入口不缓存证据、不重复采集、不重复评分。父实现第一步即校验协议对象
    （早于任何 prep/assembly 属性读取），这里保持同一异常顺序：先做纯类型
    门禁，再采集一次、评分一次。

    ``safety_evidence`` 是 B3/S8 新增的可选执行安全证据快照：原样透传给
    :func:`capture_evaluation_evidence`，评分版本仍由评分层依据证据自身推断
    （不新增必需位置参数，保持旧调用方/fake 兼容）。

    ``face_geom_name`` 是 B5/S12 新增的可选权威拍面 geom 名：原样透传给
    :func:`capture_evaluation_evidence`（未传时由采集层回退读取
    ``assembly.contact_face_geom_name``），同样不新增必需参数。

    Args:
        prep: 准备阶段结果。
        assembly: 组装阶段结果。
        run_metrics: 主控制段指标。
        protocol: 评价协议。
        recovery: 恢复保持的最终不可变结果。
        wall_time_s: 回合墙钟耗时（可选）。
        safety_evidence: 执行安全证据快照（合同 S3，可选）。
        face_geom_name: 权威拍面 geom 名（B5/S12，可选）。

    Returns:
        JSON 原生的评价字典。

    Raises:
        TypeError: 协议对象类型非法，或 ``run_metrics`` 结构非法。
        ValueError: 评价输入（dt/限位/history 形状等）非法。
    """
    # 延迟 import：评分层由并行切片提供，顶层 import 会让 evidence 在
    # scoring.py 尚未出现时不可用，也会造成“采集层反向依赖评分层”的 import
    # 期耦合；运行期行为与父入口一致（协议门禁 → 采集 → 评分）。
    from src.sim.episode.assessment.scoring import (
        _require_evaluation_protocol,
        evaluate_evidence,
    )

    # 父实现第一步即校验协议对象；该调用只是纯类型门禁，不构成采集/评分。
    _require_evaluation_protocol(protocol)
    evidence = capture_evaluation_evidence(
        prep=prep,
        assembly=assembly,
        run_metrics=run_metrics,
        recovery=recovery,
        wall_time_s=wall_time_s,
        safety_evidence=safety_evidence,
        face_geom_name=face_geom_name,
    )
    return evaluate_evidence(evidence, protocol)
