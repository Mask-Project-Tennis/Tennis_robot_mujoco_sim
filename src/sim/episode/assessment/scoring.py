"""纯评分：无模型 / 无 IO / 无全局状态；输入为 EvaluationEvidence + EvaluationProtocol。

本模块是 E1 评价重构中“如何判定一次回合是否完整安全成功”的**唯一实现**
（自旧 ``src/sim/episode/evaluation.py`` 的纯评分部分原样迁入）：

* :func:`contact_success`：接触判定与原因优先级；
* :func:`evaluate_evidence`：以只读证据 + 协议汇总完整评价；
* :func:`evaluate_unreachable`：球不可达早退的固定失败字典。

设计约束（plan「评分层职责」）：

* 不导入 MuJoCo、不导入 prep/assembly/execution/recovery/evidence，不读取
  活跃模型或回合编排对象；全部输入来自 :class:`EvaluationEvidence` 与
  :class:`EvaluationProtocol`；
* 不做文件 IO、不取时间/随机数、不写全局可变状态、不重新构造环境；
* 原始证据中的 NaN/Inf 原样参与判定，输出按父提交行为置 ``None`` 或保留
  有限值，保证 ``json.dumps(..., allow_nan=False)`` 成功；
* history 每个只做一次整体转换并复用，不复制整段数组、不改写证据内容。

索引约定（plan L73）：接触事件 ``step`` 为零基 POST-step，完成步为一基计数，
触后观察步 = 已执行物理步 - 接触完成步。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.sim.episode.assessment.records import EvaluationEvidence, RecoveryOutcome
from src.sim.episode.evaluation_protocol import EvaluationProtocol

__all__ = [
    "EVALUATION_CONTRACT_VERSION_LEGACY",
    "EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2",
    "EVALUATION_CONTRACT_VERSION_V3",
    "EVALUATION_SCHEMA",
    "INDEX_CONVENTION",
    "contact_success",
    "evaluate_evidence",
    "evaluate_unreachable",
]

EVALUATION_SCHEMA = "r1d_tuning_evaluation_v2"

# B3/S8：评分合同版本（与 ``EvaluationProtocol.PROTOCOL_VERSION``、证据文件
# schema、产物 schema 均无关，只表示“本次评分采用哪一套成功判定规则”）：
#
# * ``legacy_v1``：冻结历史纯评分语义（19 个顶层键逐字段不变）；
# * ``r1d_execution_safety_v2``：在 legacy 之上叠加执行安全证据判定
#   （合同 S5），新增 4 个顶层键；
# * ``r1d_protocol_scoring_v3``（B5/S12 起 R1D 默认）：完整继承 v2 的
#   安全证据否决条件，并把命中合格性改为依据权威拍面 geom 名与原始真实
#   拍面接触证据独立判断（严格 > 协议拍速阈值），不再依赖
#   ``hit_type == "active"`` 旧标签。
#
# 版本由调用方显式指定或证据推断：v3 起 ``safety_evidence`` 存在且
# ``applicability == "applicable"`` 推断为 v3；历史 v2 结果重评分必须显式
# 传 ``r1d_execution_safety_v2``。``not_applicable``/缺失证据仍保持 legacy
# 冻结输出，不因新字段缺失报错。
EVALUATION_CONTRACT_VERSION_LEGACY = "legacy_v1"
EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2 = "r1d_execution_safety_v2"
EVALUATION_CONTRACT_VERSION_V3 = "r1d_protocol_scoring_v3"

#: 支持的评分合同版本白名单。
_EVALUATION_CONTRACT_VERSIONS: tuple[str, ...] = (
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    EVALUATION_CONTRACT_VERSION_V3,
)

#: 执行安全证据快照的合同版本（``safety_evidence["version"]``，合同 S3）。
_SAFETY_EVIDENCE_VERSION = 1

#: ``applicability`` 的合同取值（合同 S3）；只有首个取值进入 v2 安全判定。
_SAFETY_APPLICABILITY = "applicable"

# B3/S8：``safety_problems`` 的稳定问题标记（可独立查询的否决/证据问题）。
# 只用于 v2 输出；legacy 路径不产生任何新键。
_SAFETY_PROBLEM_MISSING = "safety_evidence_missing"
_SAFETY_PROBLEM_APPLICABILITY = "safety_applicability_unknown"
_SAFETY_PROBLEM_INCOMPLETE = "safety_evidence_incomplete"
_SAFETY_PROBLEM_OBSERVED = "observed_forbidden_contact"

# 索引约定（plan L73）：事件 step 为零基 POST-step，完成步为一基计数，
# 触后观察步 = 已执行物理步 - 接触完成步。
INDEX_CONVENTION: dict[str, str] = {
    "event_step": "zero_based_post_step",
    "completed_step": "one_based_count",
    "post_contact_steps": "executed_minus_contact_completed",
}

# 数值失败来源的固定输出顺序（plan L87）：先报告输入/report 标记，
# 最后报告派生指标；排序列表按此顺序过滤命中项，保证有序且不重复。
_NUMERICAL_FAILURE_SOURCE_ORDER: tuple[str, ...] = (
    "recovery",
    "run_metrics.error",
    "X_history",
    "U_history",
    "ball_pos_history",
    "ball_vel_history",
    "tcp_speed_history",
    "tau_history",
    "contact_events",
    "metrics",
)

# 接触事件中需要做有限性检查的浮点字段（缺失键视为未提供）。
_CONTACT_FLOAT_FIELDS: tuple[str, ...] = ("time_s", "distance_m", "face_speed_m_s")

# 证据字段名 → 父实现（sim_component）属性名。异常消息是行为契约的一部分：
# 父 7426776 的 ``_validate_history_shapes`` 用 ``X_history``/``U_history`` 等
# 属性名组消息，迁移后必须逐字保真，不能改成证据字段的小写名。
_HISTORY_DISPLAY_NAMES: dict[str, str] = {
    "x_history": "X_history",
    "u_history": "U_history",
    "tau_history": "tau_history",
    "ball_pos_history": "ball_pos_history",
    "ball_vel_history": "ball_vel_history",
    "tcp_speed_history": "tcp_speed_history",
}


def _require_evaluation_protocol(protocol: object) -> None:
    """校验协议必须是唯一 ``EvaluationProtocol`` 实例（禁止鸭子类型绕过）。

    plan ReviewFocus4 要求两条 import 路径、``from_dict`` 与 worker 使用同一
    协议对象与同一套校验；简单命名空间/替身对象不得跳过 ``__post_init__``
    的类型与跨字段校验后进入公开评分入口。
    """
    if type(protocol) is not EvaluationProtocol:
        raise TypeError(
            "评价协议必须是 src.sim.episode.evaluation_protocol.EvaluationProtocol "
            f"的实例，收到 {type(protocol).__name__}"
        )


# ---------------------------------------------------------------------------
# 主控制段指标校验（父实现逐字迁移）
# ---------------------------------------------------------------------------


def _native_run_metric_int(value: Any, name: str) -> int:
    """把合法原生/NumPy 整数指标归一到 int；布尔、浮点与非整数拒绝。"""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"run_metrics.{name} 必须是整数，不接受布尔值 {value!r}")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"run_metrics.{name} 必须是原生整数或 NumPy 整数，收到 "
            f"{type(value).__name__}"
        )
    number = int(value)
    if number < 0:
        raise ValueError(f"run_metrics.{name} 不能为负，收到 {number}")
    return number


def _native_run_metric_bool(
    value: Any,
    name: str,
    *,
    allow_none: bool = False,
) -> bool | None:
    """把合法原生/NumPy 布尔指标归一到 bool；``None`` 按参数决定是否允许。"""
    if value is None:
        if allow_none:
            return None
        raise TypeError(f"run_metrics.{name} 不能为 None")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(
        f"run_metrics.{name} 必须是布尔值，收到 {type(value).__name__}"
    )


def _native_run_metric_str(
    value: Any,
    name: str,
    *,
    allow_none: bool,
) -> str | None:
    """把 ``str``/NumPy 字符串指标归一到 str；``None`` 按参数决定是否允许。"""
    if value is None:
        if allow_none:
            return None
        raise TypeError(f"run_metrics.{name} 不能为 None")
    if isinstance(value, str):
        # np.str_ 是 str 子类，str() 返回原生 str，保证严格 JSON 可序列化。
        return str(value)
    raise TypeError(
        f"run_metrics.{name} 必须是字符串，收到 {type(value).__name__}"
    )


def _validate_run_metrics(
    run_metrics: Mapping[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """校验并归一主控制段指标，返回 ``(JSON 原生字典, error 值)``。

    合法 NumPy 标量（``np.int64``/``np.bool_``/``np.str_`` 等）归一为原生
    类型；字段缺失、NaN 浮点、布尔冒充整数等明确非法结构抛 ValueError，不把
    坏值静默填 0，也不伪造成功（plan L91）。

    唯一例外是 ``mpc_done``：真实 ``EpisodeRunner.run`` 的初始 ``no_ball`` 早退
    （``src/ilqt/episode_runner.py`` 的合法早退字典）没有该键，旧评价输出保持
    ``None`` 语义；因此缺失或显式 ``None`` 归一为 ``None``，不伪造 ``False``，
    但实际提供的非布尔值仍明确拒绝（R2-01，继承 R1-04）。

    Args:
        run_metrics: 主控制段指标映射。

    Returns:
        ``(normalized, error)``：透传五字段的 JSON 原生字典与数值失败标记。

    Raises:
        TypeError: ``run_metrics`` 不是映射，或字段类型非法。
        ValueError: 字段缺失或取值非法。
    """
    if not isinstance(run_metrics, Mapping):
        raise TypeError(
            "run_metrics 必须是 Mapping，收到 "
            f"{type(run_metrics).__name__}"
        )
    normalized: dict[str, Any] = {
        "total_steps": _native_run_metric_int(
            run_metrics.get("total_steps"), "total_steps"
        ),
        "safe_steps": _native_run_metric_int(
            run_metrics.get("safe_steps"), "safe_steps"
        ),
        # mpc_done 允许缺失/None：真实 Runner 初始 no_ball 早退字典没有该键，
        # 旧评价输出 None；但实际提供的非法值不能借 None 豁免（R2-01）。
        "mpc_done": _native_run_metric_bool(
            run_metrics.get("mpc_done"), "mpc_done", allow_none=True
        ),
        "stop_reason": _native_run_metric_str(
            run_metrics.get("stop_reason"), "stop_reason", allow_none=True
        ),
        "unsafe": _native_run_metric_bool(run_metrics.get("unsafe"), "unsafe"),
    }
    error = _native_run_metric_str(
        run_metrics.get("error"), "error", allow_none=True
    )
    return normalized, error


# ---------------------------------------------------------------------------
# 输入结构与数值校验（父实现逐字迁移，只把数据来源换成证据字段）
# ---------------------------------------------------------------------------


def _validate_history_shapes(
    evidence: EvaluationEvidence,
    nq: int,
    nu: int,
) -> None:
    """校验评价读取的历史数组结构，损坏形状抛 ValueError（R1-02）。

    plan L91 要求结构损坏的类型/形状交给 worker 错误，而不是让 NumPy 广播
    把错误维度“算成功”。这里只做最小必要校验：逐帧宽度、球三维与 TCP 标量；
    空 history 与短 ``tau_history`` 仍是合法科学语义（短 tau 不伪造积分）。

    Args:
        evidence: 只读评价证据。
        nq: 关节位置维数。
        nu: 控制维数。

    Raises:
        ValueError: history 缺失或单帧形状不符合契约。
    """
    frame_widths = (
        ("x_history", 2 * nq),
        ("u_history", nu),
        ("tau_history", nu),
        ("ball_pos_history", 3),
        ("ball_vel_history", 3),
    )
    for name, width in frame_widths:
        display_name = _HISTORY_DISPLAY_NAMES[name]
        values = getattr(evidence, name, None)
        if values is None:
            raise ValueError(f"评价输入 {display_name} 缺失，无法给出可信评价")
        for index, frame in enumerate(values):
            shape = np.asarray(frame, dtype=np.float64).shape
            if shape != (width,):
                raise ValueError(
                    f"评价输入 {display_name}[{index}] 形状必须为 ({width},)，"
                    f"收到 {shape}"
                )
    tcp_name = "tcp_speed_history"
    tcp_display_name = _HISTORY_DISPLAY_NAMES[tcp_name]
    tcp_values = getattr(evidence, tcp_name, None)
    if tcp_values is None:
        raise ValueError(f"评价输入 {tcp_display_name} 缺失，无法给出可信评价")
    for index, value in enumerate(tcp_values):
        shape = np.asarray(value, dtype=np.float64).shape
        if shape != ():
            raise ValueError(
                f"评价输入 {tcp_display_name}[{index}] 必须是标量，收到形状 "
                f"{shape}"
            )


def _validate_evaluation_inputs(
    evidence: EvaluationEvidence,
    nq: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """校验入口 dt 与关节限位；非法输入抛 ValueError（plan L91）。

    Args:
        evidence: 只读评价证据。
        nq: 关节位置维数。

    Returns:
        ``(dt, q_lower, q_upper, qdot_max)``，其中限位均为形状 ``(nq,)``
        的有限 float 数组。
    """
    dt = float(evidence.dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"评价入口 dt 必须为有限正数，收到 {evidence.dt!r}")
    arrays: list[np.ndarray] = []
    for name in ("q_lower", "q_upper", "qdot_max"):
        arr = np.asarray(getattr(evidence, name), dtype=np.float64)
        if arr.shape != (nq,):
            raise ValueError(f"评价限位 {name} 形状必须为 ({nq},)，收到 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"评价限位 {name} 含 NaN/Inf，无法给出可信指标")
        arrays.append(arr)
    return dt, arrays[0], arrays[1], arrays[2]


# ---------------------------------------------------------------------------
# 接触判定（父实现逐字迁移）
# ---------------------------------------------------------------------------


def _event_field(event: object, name: str, default: Any = None) -> Any:
    """从 ``ContactEvent``/``ContactEvidence`` 或 dict 读取字段。"""
    if isinstance(event, Mapping):
        return event.get(name, default)
    return getattr(event, name, default)


def _strict_event_bool(event: object, key: str) -> bool:
    """严格读取接触事件的布尔字段（v3 专用，禁止隐式真值转换）。

    与 :func:`_event_field` + ``bool()`` 不同，这里只接受原生 ``bool`` 或
    ``np.bool_``：``0/1``、``"false"``、非有限浮点等一律视为证据损坏，
    由调用方 fail-closed 处理（不得把非法值当成 ``True``/``False`` 消费）。

    Args:
        event: 接触事件对象或 dict。
        key: 字段名。

    Returns:
        原生 ``bool`` 值。

    Raises:
        ValueError: 字段缺失，或取值不是 ``bool``/``np.bool_``。
    """
    if isinstance(event, Mapping):
        if key not in event:
            raise ValueError(f"contact event 字段 {key!r} 必须是布尔值")
        value: Any = event[key]
    elif hasattr(event, key):
        value = getattr(event, key)
    else:
        raise ValueError(f"contact event 字段 {key!r} 必须是布尔值")
    if not isinstance(value, (bool, np.bool_)):
        # v3 证据合同（design §1.1）：字段值非法统一 ValueError，不按
        # Python 习惯改成 TypeError（E1 合同测试断言 ValueError）。
        raise ValueError(  # noqa: TRY004 - v3 证据合同：非法接触事件字段统一 ValueError
            f"contact event 字段 {key!r} 必须是布尔值"
        )
    return bool(value)


def _finite_or_none(value: Any) -> float | None:
    """把数值转为 float；非有限值返回 None，避免 NaN/Inf 泄漏到 JSON。"""
    number = float(value)
    return number if np.isfinite(number) else None


def _provided_distance(event: object) -> float | None:
    """读取接触距离；键缺失或非有限时返回 None（缺失不得伪装成 NaN/0）。"""
    if isinstance(event, Mapping):
        if "distance_m" not in event:
            return None
        raw = event["distance_m"]
    else:
        if not hasattr(event, "distance_m"):
            return None
        raw = event.distance_m
    if raw is None:
        return None
    return _finite_or_none(raw)


def contact_success(
    contact_events: Sequence[object],
    protocol: EvaluationProtocol,
) -> dict[str, Any]:
    """判定一次回合是否存在合格接触。

    合格接触必须同时满足：真实物理接触、拍面、R1D 拍面 geom 名
    ``racket_face``、同一物理帧拍速严格大于阈值且有限、命中类型
    ``active``、且完成步（事件 step+1）不晚于 ``contact_deadline_step``
    （plan L79：deadline 是完成步上限，事件 step 399 合格、400 不合格）。

    Args:
        contact_events: 接触证据序列（对象或 dict 均可）。证据里保留的原始
            ``step``（采集层为服从父异常顺序而不提前转换，见
            ``assessment.evidence``）在本函数对物理 face 事件、与父相同的位置
            ``int()``；非物理/非 face 事件不消费 ``step``。
        protocol: 评价协议。

    Returns:
        接触判定字典（JSON 原生类型）。``contact_completed_step`` 对
        step>=0 的物理拍面事件为 step+1，无事件/负索引为 None；非有限的
        时间、距离、拍速一律输出 None，且非有限拍速不得判为合格。
    """
    _require_evaluation_protocol(protocol)
    first_physical_face: dict[str, Any] | None = None
    for event in contact_events:
        if not bool(_event_field(event, "physical_contact", False)):
            continue
        surface_kind = str(_event_field(event, "surface_kind", ""))
        if surface_kind != "face":
            continue
        step = int(_event_field(event, "step", -1))
        other_geom = str(_event_field(event, "other_geom_name", ""))
        face_speed = float(_event_field(event, "face_speed_m_s", 0.0))
        hit_type = str(_event_field(event, "hit_type", "miss"))
        # 完成步是一基计数：事件 step 为零基 POST-step（plan L73）。
        completed_step = step + 1 if step >= 0 else None
        payload = {
            "contact_success": False,
            "contact_step": step,
            "contact_time_s": _finite_or_none(_event_field(event, "time_s", 0.0)),
            "contact_completed_step": completed_step,
            "face_speed_m_s": _finite_or_none(face_speed),
            "surface_kind": surface_kind,
            "other_geom_name": other_geom,
            "hit_type": hit_type,
            "contact_distance_m": _provided_distance(event),
            "reason": "",
        }
        if first_physical_face is None:
            first_physical_face = payload
        if other_geom != "racket_face":
            payload["reason"] = "non_racket_face_geom"
            continue
        if not np.isfinite(face_speed):
            payload["reason"] = "non_finite_face_speed"
            continue
        if face_speed <= float(protocol.contact_min_face_speed_m_s):
            payload["reason"] = "face_speed_too_low"
            continue
        if hit_type != "active":
            payload["reason"] = "not_active"
            continue
        # deadline 比较的是完成步：step399→completed400 合格，step400 不合格。
        if completed_step is None or completed_step > int(protocol.contact_deadline_step):
            payload["reason"] = "contact_too_late"
            continue
        payload["contact_success"] = True
        payload["reason"] = "ok"
        return payload

    if first_physical_face is not None:
        if not first_physical_face["reason"]:
            first_physical_face["reason"] = "no_qualified_contact"
        return first_physical_face
    return {
        "contact_success": False,
        "contact_step": -1,
        "contact_time_s": 0.0,
        "contact_completed_step": None,
        "face_speed_m_s": 0.0,
        "surface_kind": "",
        "other_geom_name": "",
        "hit_type": "miss",
        "contact_distance_m": None,
        "reason": "no_physical_contact",
    }


def _failed_contact_payload(reason: str) -> dict[str, Any]:
    """构造固定失败命中判定（10 键，v3 fail-closed 路径专用）。

    Args:
        reason: 失败原因词（写入 ``reason`` 键）。

    Returns:
        与 legacy 无事件固定输出同值、仅 ``reason`` 参数化的 10 键字典。
    """
    return {
        "contact_success": False,
        "contact_step": -1,
        "contact_time_s": 0.0,
        "contact_completed_step": None,
        "face_speed_m_s": 0.0,
        "surface_kind": "",
        "other_geom_name": "",
        "hit_type": "miss",
        "contact_distance_m": None,
        "reason": reason,
    }


def _validate_physical_contact_events(
    contact_events: Sequence[object],
) -> None:
    """v3 fail-closed 校验：每个接触事件都必须携带严格布尔物理接触字段。

    Args:
        contact_events: 接触证据序列（对象或 dict）。

    Raises:
        ValueError: 任一事件缺失 ``physical_contact`` 或取值不是严格布尔
            （v3 不得把 ``0/1``、``"false"``、NaN 等当作真值消费）。
    """
    for event in contact_events:
        _strict_event_bool(event, "physical_contact")


def _contact_success_v3(
    contact_events: Sequence[object],
    protocol: EvaluationProtocol,
    face_geom_name: str | None,
) -> dict[str, Any]:
    """v3 命中判定：按权威拍面 geom 名与原始真实接触证据判合格（D-005/D-006）。

    与 :func:`contact_success` 输出同样的 10 键，但合格条件为：

    * ``physical_contact`` 必须存在且是严格布尔 ``True``；非法证据直接抛
      ``ValueError``，由评价层登记为证据不完整（fail-closed）；
    * ``surface_kind == "face"``；
    * ``other_geom_name`` 必须等于证据携带的权威拍面 geom 名
      ``face_geom_name``；拍面名缺失/为空时无法确认拍面身份，一律
      ``face_geometry_unresolved``（不得用名字子串或 ``hit_type`` 猜测）；
    * ``face_speed_m_s`` 有限且**严格大于**
      ``protocol.contact_min_face_speed_m_s``（等值即不合格，D-004）；
    * ``completed_step`` 存在且不晚于 ``protocol.contact_deadline_step``。

    **不看** ``hit_type``：旧 ``active`` 标签仅原样写回 raw 字段，不再参与
    成功判定。

    Args:
        contact_events: 接触证据序列（对象或 dict）。
        protocol: 评价协议。
        face_geom_name: 权威拍面 geom 名（R1D 由 bundle 几何单源解析）。

    Returns:
        10 键接触判定字典。失败 reason 取值：``no_physical_contact`` /
        ``face_geometry_unresolved`` / ``non_face_geom`` /
        ``non_finite_face_speed`` / ``face_speed_too_low`` /
        ``contact_too_late`` / ``no_qualified_contact``。

    Raises:
        ValueError: 任一事件的 ``physical_contact`` 缺失或不是严格布尔值。
    """
    _require_evaluation_protocol(protocol)
    # 先整体严格校验：非法物理接触证据不得被后面的合格事件掩盖。
    _validate_physical_contact_events(contact_events)
    face_name = "" if face_geom_name is None else str(face_geom_name).strip()
    first_physical_face: dict[str, Any] | None = None
    for event in contact_events:
        if _strict_event_bool(event, "physical_contact") is not True:
            continue
        surface_kind = str(_event_field(event, "surface_kind", ""))
        if surface_kind != "face":
            continue
        step = int(_event_field(event, "step", -1))
        other_geom = str(_event_field(event, "other_geom_name", ""))
        face_speed = float(_event_field(event, "face_speed_m_s", 0.0))
        hit_type = str(_event_field(event, "hit_type", "miss"))
        # 完成步是一基计数：事件 step 为零基 POST-step。
        completed_step = step + 1 if step >= 0 else None
        payload: dict[str, Any] = {
            "contact_success": False,
            "contact_step": step,
            "contact_time_s": _finite_or_none(_event_field(event, "time_s", 0.0)),
            "contact_completed_step": completed_step,
            "face_speed_m_s": _finite_or_none(face_speed),
            "surface_kind": surface_kind,
            "other_geom_name": other_geom,
            "hit_type": hit_type,
            "contact_distance_m": _provided_distance(event),
            "reason": "",
        }
        if first_physical_face is None:
            first_physical_face = payload
        # D-006：拍面名未解析时无法判定“是否为拍面”，一律 fail-closed。
        if not face_name:
            payload["reason"] = "face_geometry_unresolved"
            continue
        if other_geom != face_name:
            payload["reason"] = "non_face_geom"
            continue
        if not np.isfinite(face_speed):
            payload["reason"] = "non_finite_face_speed"
            continue
        # D-004：严格大于阈值，等值即不合格。
        if face_speed <= float(protocol.contact_min_face_speed_m_s):
            payload["reason"] = "face_speed_too_low"
            continue
        # deadline 比较的是完成步：step399→completed400 合格，step400 不合格。
        if completed_step is None or completed_step > int(
            protocol.contact_deadline_step
        ):
            payload["reason"] = "contact_too_late"
            continue
        payload["contact_success"] = True
        payload["reason"] = "ok"
        return payload

    if first_physical_face is not None:
        if not first_physical_face["reason"]:
            first_physical_face["reason"] = "no_qualified_contact"
        return first_physical_face
    return _failed_contact_payload("no_physical_contact")


# ---------------------------------------------------------------------------
# 纯数组 helper（父实现逐字迁移；输入为已一次性转换的数组）
# ---------------------------------------------------------------------------


def _as_float_array(values: Any) -> np.ndarray:
    """把 history 序列/堆叠数组一次转为 float64 数组；空输入返回空数组。

    与父 ``_as_float_array`` 语义一致：``None`` 与空序列返回 ``(0,)`` 空
    数组；已堆叠的 float64 数组直接复用（同一对象），不复制整段数据。
    """
    if values is None:
        return np.zeros((0,), dtype=np.float64)
    if isinstance(values, np.ndarray):
        return np.asarray(values, dtype=np.float64)
    if not values:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _last_window_qdot(
    x_history: np.ndarray,
    nq: int,
    window: int,
) -> np.ndarray:
    """取最近 ``window`` 步的关节速度 (window, nq)；不足返回 (0, nq)。"""
    if x_history.shape[0] < window:
        return np.zeros((0, nq), dtype=np.float64)
    return np.asarray(x_history[-window:, nq:], dtype=np.float64)


def _history_has_nonfinite(values: np.ndarray | None) -> bool:
    """检查已转换的 history 是否出现 NaN/Inf（None/空数组视为未提供）。"""
    if values is None or values.size == 0:
        return False
    return not bool(np.all(np.isfinite(values)))


def _contact_events_have_nonfinite(contact_events: Sequence[object]) -> bool:
    """检查接触事件中实际提供的浮点字段是否出现 NaN/Inf。"""
    for event in contact_events:
        for name in _CONTACT_FLOAT_FIELDS:
            if isinstance(event, Mapping):
                if name not in event:
                    continue
                raw = event[name]
            else:
                if not hasattr(event, name):
                    continue
                raw = getattr(event, name)
            if raw is None:
                continue
            if not np.isfinite(float(raw)):
                return True
    return False


# ---------------------------------------------------------------------------
# B3/S8：版本化安全评分（legacy_v1 / r1d_execution_safety_v2）
# ---------------------------------------------------------------------------


def _json_native_value(value: Any) -> Any:
    """把安全证据递归转成 JSON 原生值（深拷贝，不修改输入）。

    ``safety_evidence`` 是跨层透传的结构化快照：评分层输出前必须做一次
    与 IO 无关的本地深拷贝/规范化，保证结果可 ``json.dumps(allow_nan=False)``
    且调用方后续修改输入映射不会影响评分输出。规则：

    * ``Mapping`` → 新的 ``dict``（键转 ``str``，递归处理值）；
    * ``list``/``tuple`` → 新的 ``list``；``set``/``frozenset`` → 排序后的 list；
    * ``numpy.ndarray`` → 嵌套 list；``numpy.generic`` → 原生标量；
    * 非有限 ``float`` → ``None``（与产物层 ``_jsonable`` 语义一致，未知不伪造）；
    * 其余标量（``str``/``int``/``bool``/``None``）原样返回。

    Args:
        value: 安全证据中的任意子值。

    Returns:
        JSON 原生的独立副本。
    """
    if isinstance(value, np.ndarray):
        return _json_native_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_native_value(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_native_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_json_native_value(item) for item in value)
    return value


def _resolve_evaluation_contract_version(
    evidence: EvaluationEvidence,
    evaluation_contract_version: str | None,
) -> str:
    """确定本次评分采用的合同版本（显式参数优先于证据推断）。

    推断规则（B5/S12 更新）：证据 ``safety_evidence`` 是 ``Mapping`` 且
    ``applicability == "applicable"`` → :data:`EVALUATION_CONTRACT_VERSION_V3`；
    否则 :data:`EVALUATION_CONTRACT_VERSION_LEGACY`。缺失证据、``unknown``、
    ``not_applicable`` 都不会进入 v3，保证旧证据/旧产物仍走冻结的 legacy
    路径，也不因为新字段缺失而报错。历史 v2 结果重评分必须显式传
    ``r1d_execution_safety_v2``，不再由证据推断。

    Args:
        evidence: 待评分证据。
        evaluation_contract_version: 显式版本；``None`` 表示按证据推断。

    Returns:
        版本字符串（白名单内）。

    Raises:
        ValueError: 显式版本不在支持白名单内。
    """
    if evaluation_contract_version is not None:
        if evaluation_contract_version not in _EVALUATION_CONTRACT_VERSIONS:
            supported = ", ".join(_EVALUATION_CONTRACT_VERSIONS)
            raise ValueError(
                "不支持的评分合同版本："
                f"{evaluation_contract_version!r}（支持：{supported}）"
            )
        return evaluation_contract_version
    raw = evidence.safety_evidence
    if isinstance(raw, Mapping) and raw.get("applicability") == _SAFETY_APPLICABILITY:
        return EVALUATION_CONTRACT_VERSION_V3
    return EVALUATION_CONTRACT_VERSION_LEGACY


def _normalize_safety_evidence(
    safety_evidence: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """把安全证据映射深拷贝为 JSON 原生字典（缺失/非映射返回 ``None``）。

    Args:
        safety_evidence: 合同 S3 的执行安全证据快照。

    Returns:
        独立的新字典；输入为 ``None`` 或非 ``Mapping`` 时返回 ``None``。
    """
    if not isinstance(safety_evidence, Mapping):
        return None
    return {str(key): _json_native_value(value) for key, value in safety_evidence.items()}


def _evaluate_safety_evidence(
    safety_evidence: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, bool, list[str], bool]:
    """按合同 S5 判定执行安全证据是否通过（v2 分支，不写输出）。

    判定严格区分“实测禁止接触”“证据不完整”与“证据缺失/不适用”：

    * ``safety_pass`` 仅当 ``applicability == "applicable"``、``sampling_complete
      is True``、``initial_forbidden_contact is False``、
      ``observed_forbidden_contact_steps == 0``、``executed_physical_steps`` 为非负
      整数，且合同版本为 1、无 ``observation_error``/``incomplete_reasons``；
    * 证据缺失/无法判读时 ``safety_pass`` 为 False，但**不**宣称发生碰撞：
      问题标记只写“证据缺失/不完整”，不写 ``observed_forbidden_contact``；
    * ``not_applicable``/未知 ``applicability`` 返回 applicability 问题标记，
      v2 前提不满足（调用方推断路径本不会进入 v2；显式强制时保守否决）。

    Args:
        safety_evidence: 合同 S3 的执行安全证据快照。

    Returns:
        ``(规范化证据或 None, safety_pass, safety_problems, incomplete)``；
        其中 ``incomplete`` 表示“证据层面无法证明安全”，用于失败原因优先级。
    """
    normalized = _normalize_safety_evidence(safety_evidence)
    if normalized is None:
        return None, False, [_SAFETY_PROBLEM_MISSING], True

    applicability = normalized.get("applicability")
    if applicability != _SAFETY_APPLICABILITY:
        # 缺失/unknown/not_applicable 都不满足 v2 前提；不得据此宣称碰撞。
        return normalized, False, [_SAFETY_PROBLEM_APPLICABILITY], True

    incomplete = False
    version = normalized.get("version")
    # ``bool`` 是 ``int`` 子类，必须显式排除，避免 True 被当成 version=1。
    if not (
        isinstance(version, int)
        and not isinstance(version, bool)
        and version == _SAFETY_EVIDENCE_VERSION
    ):
        incomplete = True

    sampling_complete = normalized.get("sampling_complete")
    if sampling_complete is not True:
        incomplete = True

    executed_steps = normalized.get("executed_physical_steps")
    executed_ok = (
        isinstance(executed_steps, int)
        and not isinstance(executed_steps, bool)
        and executed_steps >= 0
    )
    if not executed_ok:
        incomplete = True

    observed_steps = normalized.get("observed_forbidden_contact_steps")
    observed_ok = (
        isinstance(observed_steps, int)
        and not isinstance(observed_steps, bool)
        and observed_steps >= 0
    )
    if not observed_ok:
        incomplete = True

    initial_forbidden = normalized.get("initial_forbidden_contact")
    if not isinstance(initial_forbidden, bool):
        incomplete = True

    # 观察器故障/不完整原因与 ``sampling_complete=False`` 等价：证据链断裂
    # 时既不能判通过，也不能把“未知”写成“已碰撞”。
    if normalized.get("observation_error") is not None:
        incomplete = True
    incomplete_reasons = normalized.get("incomplete_reasons")
    if isinstance(incomplete_reasons, (list, tuple)):
        if len(incomplete_reasons) > 0:
            incomplete = True
    elif incomplete_reasons is not None:
        incomplete = True

    observed_violation = bool(initial_forbidden is True) or bool(
        observed_ok and isinstance(observed_steps, int) and observed_steps > 0
    )
    safety_problems: list[str] = []
    if incomplete:
        safety_problems.append(_SAFETY_PROBLEM_INCOMPLETE)
    if observed_violation:
        safety_problems.append(_SAFETY_PROBLEM_OBSERVED)

    safety_pass = bool(
        not incomplete
        and sampling_complete is True
        and initial_forbidden is False
        and observed_ok
        and observed_steps == 0
        and executed_ok
    )
    return normalized, safety_pass, safety_problems, incomplete


# ---------------------------------------------------------------------------
# 评价汇总
# ---------------------------------------------------------------------------


def evaluate_evidence(
    evidence: EvaluationEvidence,
    protocol: EvaluationProtocol,
    *,
    evaluation_contract_version: str | None = None,
) -> dict[str, Any]:
    """以只读证据与协议汇总完整安全击球评价（主指标 + 诊断项）。

    门禁顺序与父 ``evaluate_episode`` 一致：协议对象校验 → ``run_metrics``
    结构校验 → dt/limits 校验 → history 形状校验 → 评分；评分公式、原因
    优先级、索引约定与输出键集合逐字段保持父行为。

    评分合同版本（B3/S8 起，B5/S12 扩展）：

    * 默认按证据推断：``safety_evidence`` 存在且
      ``applicability == "applicable"`` → ``r1d_protocol_scoring_v3``（B5/S12
      起改为推断 v3，不再推断 v2），否则 ``legacy_v1``（旧证据/旧产物的冻结
      路径）；历史 v2 结果重评分必须显式传 ``r1d_execution_safety_v2``；
    * ``evaluation_contract_version`` 显式给出时优先于推断；仅接受白名单内
      三个版本，其他值抛 ``ValueError``；
    * ``legacy_v1`` 输出 19 个顶层键，逐字段与旧评分一致，不新增任何键；
    * ``r1d_execution_safety_v2`` 在 legacy 19 键之上追加
      ``evaluation_contract_version``/``safety_evidence``/``safety_pass``/
      ``safety_problems`` 4 键：``safe_complete_success`` 追加“安全证据通过”
      合取，``status`` 在 legacy 成功但安全不通过时改为 ``"error"``（legacy
      已失败则保留 ``"failed"``），``failure_reason`` 优先级为
      ``safety_evidence_incomplete``（证据缺失/不完整/无法判读）>
      ``observed_forbidden_contact``（实测初始或执行中禁止接触）> legacy 原因；
    * ``r1d_protocol_scoring_v3``（B5/S12，D-005/D-006）：完整继承 v2 的
      安全证据否决与输出键集合，命中合格性改由 :func:`_contact_success_v3`
      判定——权威拍面 geom 名（证据 ``face_geom_name``）+ 原始真实物理接触、
      有限拍速严格大于协议阈值、完成步不晚于 deadline，**不看**
      ``hit_type``；``physical_contact`` 非严格布尔时 fail-closed：命中判负、
      ``evidence_issues`` 追加 ``contact_event_physical_contact_invalid``；
    * ``not_applicable`` 证据保持 legacy 输出，不因安全字段缺失报错。

    Args:
        evidence: 一次回合结束后的完整只读证据。
        protocol: 评价协议。
        evaluation_contract_version: 显式评分合同版本；``None`` 表示按证据
            推断。该 keyword 仅新增可选参数，旧调用方行为不变。

    Returns:
        JSON 原生的评价字典：legacy 为 19 个顶层键；v2/v3 为 23 个顶层键。
        ``json.dumps(allow_nan=False)`` 必须成功。

    Raises:
        TypeError: 协议不是唯一 ``EvaluationProtocol`` 实例、``run_metrics``
            不是 Mapping 或字段类型非法。
        ValueError: run_metrics 字段取值非法、dt/limits 非法、history 形状
            损坏，或显式评分合同版本不在支持白名单内。
    """
    # 公开入口先校验协议对象与主段指标结构（R1-03/R1-04）：伪协议不得进入
    # 评分路径，非法 run_metrics 必须明确报错而不是等到 JSON 落盘才炸。
    _require_evaluation_protocol(protocol)
    normalized_run_metrics, run_metrics_error = _validate_run_metrics(
        evidence.run_metrics
    )
    nq = int(evidence.nq)
    nu = int(evidence.nu)
    # 非法 dt/limits/history 形状属于调用方错误，必须在扫描/输出前抛
    # ValueError（plan L91）；必要时最小校验，不做宽泛数据框架。
    dt, q_lower, q_upper, qdot_max = _validate_evaluation_inputs(evidence, nq)
    _validate_history_shapes(evidence, nq, nu)
    # 版本解析放在既有输入门禁之后：legacy 输入的异常顺序/类型保持不变；
    # 显式非法版本在这里抛出（早于任何输出构造）。
    contract_version = _resolve_evaluation_contract_version(
        evidence, evaluation_contract_version
    )

    # 每个 history 只做一次整体转换并复用：形状校验已逐帧确认宽度一致，
    # 这里不复制整段数组（float64 堆叠数组直接复用同一对象）。
    x_all = _as_float_array(evidence.x_history)
    u_all = _as_float_array(evidence.u_history)
    ball_pos_all = _as_float_array(evidence.ball_pos_history)
    ball_vel_all = _as_float_array(evidence.ball_vel_history)
    tcp_all = _as_float_array(evidence.tcp_speed_history)
    tau_all = _as_float_array(evidence.tau_history)

    # 1) 索引契约（plan L73-77）：N 只统计已执行物理步，初始帧不算。
    frames = int(x_all.shape[0])
    history_offset = (
        1 if bool(evidence.history_includes_initial_state) else 0
    )
    executed_steps = max(0, frames - history_offset)

    # v3：命中合格性改用权威拍面 geom 名 + 原始真实拍面接触证据（D-005/
    # D-006）；legacy/v2 保持父实现的逐字节命中判定（H2 冻结基线）。
    v3_contact_invalid = False
    if contract_version == EVALUATION_CONTRACT_VERSION_V3:
        try:
            _validate_physical_contact_events(evidence.contact_events)
        except ValueError:
            # 非法物理接触证据 fail-closed：不参与命中判定，并在下面登记
            # 证据问题（评价不完整），不得把非法值静默当 True/False 消费。
            contact = _failed_contact_payload("invalid_physical_contact")
            v3_contact_invalid = True
        else:
            contact = _contact_success_v3(
                evidence.contact_events, protocol, evidence.face_geom_name
            )
    else:
        contact = contact_success(evidence.contact_events, protocol)
    contact_step = int(contact.get("contact_step", -1))
    completed_step_raw = contact.get("contact_completed_step")
    contact_completed_step = (
        None if completed_step_raw is None else int(completed_step_raw)
    )
    contact_completed_time_s: float | None = None
    # 有限输入派生计算也可能溢出（例如 dt=1e308 的完成时间），必须记录为
    # 数值失败来源，不能静默置 None 后仍报告成功（R1-01）。
    derived_metric_overflow = False
    if contact_completed_step is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            completed_time_value = float(
                np.float64(contact_completed_step) * np.float64(dt)
            )
        if np.isfinite(completed_time_value):
            contact_completed_time_s = completed_time_value
        else:
            derived_metric_overflow = True
    contact["contact_completed_time_s"] = contact_completed_time_s
    # 触后观察步用完成步计算（plan L77），无有效事件时为 0。
    post_contact_steps = (
        max(0, executed_steps - contact_completed_step)
        if contact_completed_step is not None
        else 0
    )

    # 2) 越界证据（plan L79）：事件索引 >= N 已不是本回合内发生的接触。
    evidence_issues: list[str] = []
    if v3_contact_invalid:
        # v3 证据不完整：物理接触字段缺失/非严格布尔（fail-closed）。
        evidence_issues.append("contact_event_physical_contact_invalid")
    for event in evidence.contact_events:
        event_step = int(_event_field(event, "step", -1))
        if (
            event_step >= executed_steps
            and "contact_step_out_of_range" not in evidence_issues
        ):
            evidence_issues.append("contact_step_out_of_range")

    # 3) 有限性扫描（plan L83-91）：先检查原值，绝不写回或就地清洗。
    numerical_sources: set[str] = set()
    if bool(evidence.recovery.numerical_failure):
        numerical_sources.add("recovery")
    if run_metrics_error == "numerical_failure":
        numerical_sources.add("run_metrics.error")
    array_nonfinite: dict[str, bool] = {}
    for name, values in (
        ("X_history", x_all),
        ("U_history", u_all),
        ("ball_pos_history", ball_pos_all),
        ("ball_vel_history", ball_vel_all),
        ("tcp_speed_history", tcp_all),
        ("tau_history", tau_all),
    ):
        polluted = _history_has_nonfinite(values)
        array_nonfinite[name] = polluted
        if polluted:
            numerical_sources.add(name)
    if _contact_events_have_nonfinite(evidence.contact_events):
        numerical_sources.add("contact_events")

    stop_reason = str(normalized_run_metrics["stop_reason"] or "")
    unsafe_stop = bool(normalized_run_metrics["unsafe"]) or stop_reason == "unsafe"
    recovery_failed = bool(evidence.recovery.failed)
    contact_ok = bool(contact["contact_success"])
    # 触后安全停只对“已发生合格接触”的回合有意义；无接触回合即使
    # 在安全停后 recovery 被拒绝，也不能计入触后停止率。
    safety_stop_before_contact = bool(unsafe_stop and not contact_ok)
    safety_stop_after_contact = bool(
        (unsafe_stop or recovery_failed) and contact_ok and contact_step >= 0
    )

    last_reason = str(evidence.last_stop_reason or "")
    recovery_reason = str(evidence.recovery.failure_reason or "")
    forbidden_contact = bool(
        "forbidden" in last_reason.lower()
        or "forbidden" in recovery_reason.lower()
    )

    # 末段稳定：只用已完成物理帧评估 qdot/tcp 窗口（plan L80）。
    # 初始帧不是执行步，必须先从窗口输入中扣除；否则 N=19 时会用
    # “初始帧 + 19 执行帧”凑满 20 帧窗口，违反冻结契约。
    window_steps = int(protocol.settle_window_steps)
    executed_x_history = x_all[history_offset:]
    tau_frames = int(tau_all.shape[0])
    tcp_frames = int(tcp_all.shape[0])

    # 受污染指标置 None（plan L87），独立且有限的指标继续照常计算。
    metrics_hit = derived_metric_overflow
    x_polluted = array_nonfinite["X_history"]
    tcp_polluted = array_nonfinite["tcp_speed_history"]
    tau_polluted = array_nonfinite["tau_history"]
    # R1-05：位置与速度污染分开判断，各指标只依赖自己的分量，不能因为
    # 位置 NaN 把一个仍然有限的速度指标也抹掉（反之亦然）。
    q_polluted = False
    qdot_polluted = False
    if x_polluted and x_all.size:
        q_polluted = not bool(np.all(np.isfinite(x_all[:, :nq])))
        qdot_polluted = not bool(np.all(np.isfinite(x_all[:, nq:])))

    # 末段 qdot 阈值：有限输入的比例乘积仍可能溢出为 inf；若在 np.minimum
    # 之前不检查，有限 qdot_limit 会把 inf 掩盖成可信阈值（R1-01）。
    with np.errstate(over="ignore", invalid="ignore"):
        ratio_threshold = float(protocol.qdot_ratio_limit) * qdot_max
    qdot_threshold_finite = bool(np.all(np.isfinite(ratio_threshold)))
    if qdot_threshold_finite:
        qdot_threshold = np.minimum(
            float(protocol.qdot_limit_rad_s), ratio_threshold
        )
    else:
        qdot_threshold = np.zeros(nq, dtype=np.float64)
        metrics_hit = True
    qdot_window = (
        np.empty((0, nq), dtype=np.float64)
        if qdot_polluted
        else _last_window_qdot(executed_x_history, nq=nq, window=window_steps)
    )
    qdot_ok = bool(
        qdot_threshold_finite
        and not qdot_polluted
        and qdot_window.shape[0] >= window_steps
        and np.all(np.abs(qdot_window) <= qdot_threshold[None, :])
    )

    tcp_window = np.asarray(tcp_all[-window_steps:], dtype=np.float64)
    tcp_ok = bool(
        not tcp_polluted
        and tcp_window.shape[0] >= window_steps
        and np.all(tcp_window <= float(protocol.tcp_limit_m_s))
    )
    settle_ok = bool(qdot_ok and tcp_ok)

    # 最小关节限位裕量（弧度，取整段最小）；只依赖位置分量，位置污染或
    # 中间计算溢出时不得输出伪数值。
    if q_polluted or not x_all.size:
        min_joint_margin_rad: float | None = None
        if q_polluted:
            metrics_hit = True
    else:
        q_all = x_all[:, :nq]
        with np.errstate(over="ignore", invalid="ignore"):
            lower_margin = q_all - q_lower[None, :]
            upper_margin = q_upper[None, :] - q_all
        # 有限 q 与有限限位相减仍可能溢出；np.minimum/np.min 会把个别
        # inf 掩盖为有限最小值，必须在 reductions 之前检查中间量（R1-01）。
        if not (
            np.all(np.isfinite(lower_margin))
            and np.all(np.isfinite(upper_margin))
        ):
            min_joint_margin_rad = None
            metrics_hit = True
        else:
            min_joint_margin_rad = float(
                np.min(np.minimum(lower_margin, upper_margin))
            )

    # 最大关节速度只依赖速度分量；速度污染时置 None，位置污染不影响它。
    max_qdot: float | None = 0.0
    if qdot_polluted:
        max_qdot = None
        metrics_hit = True
    elif x_all.size:
        abs_qdot = np.abs(x_all[:, nq:])
        if not np.all(np.isfinite(abs_qdot)):
            max_qdot = None
            metrics_hit = True
        else:
            max_qdot = float(np.max(abs_qdot))

    if tcp_polluted:
        max_tcp: float | None = None
        metrics_hit = True
    elif tcp_frames:
        max_tcp = float(np.max(tcp_all))
        if not np.isfinite(max_tcp):
            max_tcp = None
            metrics_hit = True
    else:
        max_tcp = None

    # 控制量积分只在完整 500 步且 tau history 完整时报告。
    effort: float | None = None
    if (
        executed_steps >= int(protocol.total_steps)
        and tau_frames >= int(protocol.total_steps)
    ):
        if tau_polluted:
            metrics_hit = True
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                effort = float(np.sum(tau_all * tau_all) * dt)
            if not np.isfinite(effort):
                effort = None
                metrics_hit = True

    if evidence.wall_time_s is None:
        wall_value: float | None = None
    else:
        wall_value = float(evidence.wall_time_s)
        if not np.isfinite(wall_value):
            wall_value = None
            metrics_hit = True

    if metrics_hit:
        numerical_sources.add("metrics")
    numerical_failure = bool(numerical_sources)
    numerical_failure_sources = [
        name for name in _NUMERICAL_FAILURE_SOURCE_ORDER if name in numerical_sources
    ]

    reached_total = executed_steps >= int(protocol.total_steps)
    safe_complete = bool(
        contact["contact_success"]
        and post_contact_steps >= int(protocol.min_post_contact_steps)
        and reached_total
        and not unsafe_stop
        and not recovery_failed
        and not forbidden_contact
        and not numerical_failure
        and settle_ok
        and not evidence_issues
    )

    if not contact["contact_success"]:
        failure_reason = f"no_qualified_contact:{contact.get('reason', 'unknown')}"
    # 注：不再有 "safety_filter_stop_before_contact" 失败原因——该分支在
    # legacy 语义下不可达（未命中接触的失败原因永远优先），故删除；但
    # ``safety_stop_before_contact`` 变量仍保留在 ``safety.stop_before_contact``
    # 诊断键中，供下游统计触前停止率。
    elif safety_stop_after_contact:
        failure_reason = "safety_filter_stop_after_contact"
    elif post_contact_steps < int(protocol.min_post_contact_steps):
        failure_reason = "post_contact_observation_short"
    elif forbidden_contact:
        failure_reason = "forbidden_contact"
    elif numerical_failure:
        failure_reason = "numerical_failure"
    elif not settle_ok:
        failure_reason = "settle_failed"
    elif not reached_total:
        failure_reason = "evaluation_incomplete"
    elif evidence_issues:
        failure_reason = "invalid_evaluation_evidence"
    else:
        failure_reason = None

    legacy_status = "ok" if (
        reached_total
        and not unsafe_stop
        and not recovery_failed
        and not numerical_failure
        and not evidence_issues
    ) else "failed"
    legacy_safe_complete = safe_complete
    legacy_failure_reason = failure_reason

    evaluation: dict[str, Any] = {
        "schema": EVALUATION_SCHEMA,
        "index_convention": dict(INDEX_CONVENTION),
        "protocol_version": protocol.protocol_version,
        "protocol_hash": protocol.hash,
        "status": legacy_status,
        "safe_complete_success": legacy_safe_complete,
        "failure_reason": legacy_failure_reason,
        "contact_success": bool(contact["contact_success"]),
        "contact": contact,
        "post_contact_steps": int(post_contact_steps),
        "min_post_contact_steps": int(protocol.min_post_contact_steps),
        "evaluated_steps": int(executed_steps),
        "total_steps": int(protocol.total_steps),
        "evidence_issues": list(evidence_issues),
        "safety": {
            "unsafe_stop": unsafe_stop,
            "stop_reason": stop_reason,
            "stop_before_contact": safety_stop_before_contact,
            "stop_after_contact": safety_stop_after_contact,
            "recovery_failed": recovery_failed,
            "recovery_failure_reason": evidence.recovery.failure_reason,
            "forbidden_contact": forbidden_contact,
            "numerical_failure": numerical_failure,
            "numerical_failure_sources": numerical_failure_sources,
            "last_stop_reason": last_reason or None,
        },
        "settle": {
            "ok": settle_ok,
            "qdot_ok": qdot_ok,
            "tcp_ok": tcp_ok,
            "window_steps": window_steps,
            "qdot_limit_rad_s": float(protocol.qdot_limit_rad_s),
            "qdot_ratio_limit": float(protocol.qdot_ratio_limit),
            "tcp_limit_m_s": float(protocol.tcp_limit_m_s),
        },
        "metrics": {
            "min_joint_margin_rad": min_joint_margin_rad,
            "max_qdot_rad_s": max_qdot,
            "max_tcp_speed_m_s": max_tcp,
            "control_effort_integral_n2m2s": effort,
            "wall_time_s": wall_value,
        },
        "recovery": evidence.recovery.to_dict(),
        # R1-04：透传字段统一为校验后的 JSON 原生值（NumPy 标量已归一），
        # 非法字段在入口已抛错，不会出现 NaN/Inf 或非原生类型。
        "run_metrics": dict(normalized_run_metrics),
    }

    # legacy_v1：保持 19 个顶层键逐字段不变（不新增、不删除、不改值），
    # 这是历史产物/H2 冻结基线可逐字复现的唯一路径。
    if contract_version == EVALUATION_CONTRACT_VERSION_LEGACY:
        return evaluation

    # v2/r1d_execution_safety_v2 与 v3/r1d_protocol_scoring_v3 共用本段：
    # 在 legacy 结果之上叠加执行安全证据判定（v3 的命中合格性已在上游用
    # v3 规则算好，这里的安全否决语义与 v2 完全一致）。
    # 安全判定只读证据自身（不读 hit_type/X_history 反推），缺失/未知/不完整
    # 时明确标记证据问题，绝不把“无法证明安全”写成“已碰撞”。
    (
        normalized_safety_evidence,
        safety_pass,
        safety_problems,
        safety_incomplete,
    ) = _evaluate_safety_evidence(evidence.safety_evidence)
    observed_violation = _SAFETY_PROBLEM_OBSERVED in safety_problems
    if safety_incomplete:
        # 优先级 1：证据缺失/不完整/无法判读（合同 S5）。
        contract_failure_reason: str | None = "safety_evidence_incomplete"
    elif observed_violation:
        # 优先级 2：实测初始或执行中禁止接触（合同 S5）。
        contract_failure_reason = "observed_forbidden_contact"
    else:
        # 证据通过：失败原因回落到 legacy 既有原因（可能为 None）。
        contract_failure_reason = legacy_failure_reason

    # 只有“legacy 已成功、但安全证据否决”才把 status 升级为 error；
    # legacy 已判 failed（预测拒绝/safety stop/数值失败等）时保留 failed，
    # 不掩盖更早的失败链。安全字段始终存在，便于独立查询。
    contract_status = (
        "error" if legacy_status == "ok" and not safety_pass else legacy_status
    )
    evaluation["status"] = contract_status
    evaluation["safe_complete_success"] = bool(
        legacy_safe_complete and safety_pass is True
    )
    evaluation["failure_reason"] = contract_failure_reason
    evaluation["evaluation_contract_version"] = contract_version
    evaluation["safety_evidence"] = normalized_safety_evidence
    evaluation["safety_pass"] = bool(safety_pass)
    evaluation["safety_problems"] = list(safety_problems)
    return evaluation


def evaluate_unreachable(
    protocol: EvaluationProtocol,
    reason: str = "ball_unreachable",
    *,
    evaluation_contract_version: str | None = None,
) -> dict[str, Any]:
    """为球不可达早退构造评价字典（不得伪装成功）。

    版本语义（B5/S12）：``evaluation_contract_version`` 为 ``None`` 时保持
    冻结 legacy 输出（19 个顶层键，历史调用方/旧产物逐字节兼容）；显式传
    ``r1d_execution_safety_v2`` 或 ``r1d_protocol_scoring_v3`` 时在 19 键之上
    追加与 :func:`evaluate_evidence` 相同的 4 个合同键。早退路径没有执行安全
    证据，因此那 4 键为 fail-closed 取值。

    Args:
        protocol: 评价协议。
        reason: 早退原因，原样写入 ``failure_reason`` 与安全/恢复两处。
        evaluation_contract_version: 显式评分合同版本；``None`` 表示冻结
            legacy 19 键输出（该 keyword 仅新增可选参数，旧调用方行为不变）。

    Returns:
        固定失败字典；``contact`` 仅 7 键、``settle`` 仅 3 键、
        ``run_metrics`` 为空 dict——这些不对称是父提交的既有形状。legacy
        为 19 个顶层键，v2/v3 为 23 个顶层键。

    Raises:
        ValueError: 显式版本不在支持白名单内。
    """
    _require_evaluation_protocol(protocol)
    if evaluation_contract_version is None:
        resolved_version = EVALUATION_CONTRACT_VERSION_LEGACY
    elif evaluation_contract_version not in _EVALUATION_CONTRACT_VERSIONS:
        supported = ", ".join(_EVALUATION_CONTRACT_VERSIONS)
        raise ValueError(
            "不支持的评分合同版本："
            f"{evaluation_contract_version!r}（支持：{supported}）"
        )
    else:
        resolved_version = evaluation_contract_version
    evaluation: dict[str, Any] = {
        "schema": EVALUATION_SCHEMA,
        "index_convention": dict(INDEX_CONVENTION),
        "protocol_version": protocol.protocol_version,
        "protocol_hash": protocol.hash,
        "status": "failed",
        "safe_complete_success": False,
        "failure_reason": reason,
        "contact_success": False,
        "contact": {
            "contact_success": False,
            "contact_step": -1,
            "contact_time_s": 0.0,
            "contact_completed_step": None,
            "contact_completed_time_s": None,
            "contact_distance_m": None,
            "reason": reason,
        },
        "post_contact_steps": 0,
        "min_post_contact_steps": int(protocol.min_post_contact_steps),
        "evaluated_steps": 0,
        "total_steps": int(protocol.total_steps),
        "evidence_issues": [],
        "safety": {
            "unsafe_stop": False,
            "stop_reason": reason,
            "stop_before_contact": False,
            "stop_after_contact": False,
            "recovery_failed": True,
            "recovery_failure_reason": reason,
            "forbidden_contact": False,
            "numerical_failure": False,
            "numerical_failure_sources": [],
            "last_stop_reason": None,
        },
        "settle": {"ok": False, "qdot_ok": False, "tcp_ok": False},
        "metrics": {
            "min_joint_margin_rad": None,
            "max_qdot_rad_s": 0.0,
            "max_tcp_speed_m_s": None,
            "control_effort_integral_n2m2s": None,
            "wall_time_s": None,
        },
        "recovery": RecoveryOutcome(
            start_step=0,
            end_step=0,
            steps=0,
            failed=True,
            failure_reason=reason,
        ).to_dict(),
        "run_metrics": {},
    }
    # legacy_v1：冻结 19 个顶层键逐字段不变（不新增、不删除、不改值）。
    if resolved_version == EVALUATION_CONTRACT_VERSION_LEGACY:
        return evaluation
    # v2/v3：最早退路径没有任何执行安全证据，安全判定 fail-closed 为
    # “证据缺失、未通过”，与 evaluate_evidence 的 4 个合同键形状一致。
    _, safety_pass, safety_problems, _ = _evaluate_safety_evidence(None)
    evaluation["evaluation_contract_version"] = resolved_version
    evaluation["safety_evidence"] = None
    evaluation["safety_pass"] = bool(safety_pass)
    evaluation["safety_problems"] = list(safety_problems)
    return evaluation
