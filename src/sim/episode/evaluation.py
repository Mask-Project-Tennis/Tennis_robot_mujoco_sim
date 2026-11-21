"""R1D 调参评价（输出 schema v2）与恢复保持（T1）。

本模块只负责“如何判定一次回合是否完整安全成功”，不构造 MPC、不写产物、
不改变执行/规划模型。评价协议字段的唯一实现位于
``src/sim/episode/evaluation_protocol.py``（本模块转发同一对象）；科学协议版本
仍为 ``v1``，评价实现版本由输出 ``schema="r1d_tuning_evaluation_v2"`` 表达。

评价阶段与原有 V12 主循环不同：

1. 主控制段预算取准备阶段预算与 ``protocol.total_steps`` 的较小值；恢复保持
   只填充到协议总步数，不扩大主段时域；
2. 恢复门禁顺序固定：主段 unsafe/非正常停止拒绝 → MPC 不可达拒绝 →
   总预算已满零步成功 → 恢复开关 → 控制/安全/执行；
3. 只有主控制正常结束（``mpc_done``/``max_steps``）、主段非 unsafe 且 MPC
   未标记 ``ball_unreachable`` 才进入恢复保持；
4. 恢复保持每步都经过同一个 ``PredictiveSafetyFilter``，不允许未滤波
   ``step_full``，也不允许终段豁免；安全拒绝立即停止，不推进物理步；
5. 恢复段 ``execute`` 抛异常时只记录“确认完整返回的 execute 次数”并原异常
   重抛，不补造步数、不归为数值发散；异常 execute 可能已推进部分物理，
   真实物理步数未知。

设计约束：

* 本模块不导入 ``src.sim.v12_episode`` 或 ``src.sim.episode.execution``，
  避免循环依赖；
* 接触事件由 ``SimComponent`` 采集，本模块只读不写；
* 返回字典全部为 JSON 原生类型（numpy 标量转 float/int）。
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from src.sim.episode.evaluation_protocol import EvaluationProtocol

logger = logging.getLogger(__name__)

EVALUATION_SCHEMA = "r1d_tuning_evaluation_v2"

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


def _validate_history_shapes(sim_component: Any, nq: int, nu: int) -> None:
    """校验评价读取的历史数组结构，损坏形状抛 ValueError（R1-02）。

    plan L91 要求结构损坏的类型/形状交给 worker 错误，而不是让 NumPy 广播
    把错误维度“算成功”。这里只做最小必要校验：逐帧宽度、球三维与 TCP 标量；
    空 history 与短 ``tau_history`` 仍是合法科学语义（短 tau 不伪造积分）。

    Args:
        sim_component: 提供各 history 的执行组件。
        nq: 关节位置维数。
        nu: 控制维数。

    Raises:
        ValueError: history 缺失或单帧形状不符合契约。
    """
    frame_widths = (
        ("X_history", 2 * nq),
        ("U_history", nu),
        ("tau_history", nu),
        ("ball_pos_history", 3),
        ("ball_vel_history", 3),
    )
    for name, width in frame_widths:
        values = getattr(sim_component, name, None)
        if values is None:
            raise ValueError(f"评价输入 {name} 缺失，无法给出可信评价")
        for index, frame in enumerate(values):
            shape = np.asarray(frame, dtype=np.float64).shape
            if shape != (width,):
                raise ValueError(
                    f"评价输入 {name}[{index}] 形状必须为 ({width},)，"
                    f"收到 {shape}"
                )
    tcp_values = getattr(sim_component, "tcp_speed_history", None)
    if tcp_values is None:
        raise ValueError("评价输入 tcp_speed_history 缺失，无法给出可信评价")
    for index, value in enumerate(tcp_values):
        shape = np.asarray(value, dtype=np.float64).shape
        if shape != ():
            raise ValueError(
                f"评价输入 tcp_speed_history[{index}] 必须是标量，收到形状 "
                f"{shape}"
            )


# ---------------------------------------------------------------------------
# 接触判定
# ---------------------------------------------------------------------------


def _event_field(event: object, name: str, default: Any = None) -> Any:
    """从 ``ContactEvent`` 或 dict 读取字段。"""
    if isinstance(event, Mapping):
        return event.get(name, default)
    return getattr(event, name, default)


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
        contact_events: ``SimComponent.contact_events``（对象或 dict 均可）。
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


# ---------------------------------------------------------------------------
# 恢复保持
# ---------------------------------------------------------------------------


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


def _hold_control(
    *,
    prep: Any,
    q_ref: np.ndarray,
    arm_state: np.ndarray,
    nq: int,
    nu: int,
) -> np.ndarray:
    """按模式生成恢复保持控制（position 直接给目标角，torque 用 PD+前馈）。"""
    q = np.asarray(arm_state[:nq], dtype=np.float64)
    qdot = np.asarray(arm_state[nq:], dtype=np.float64)
    if bool(prep.is_position_mode):
        return q_ref.copy()

    hold_kp = getattr(prep.bundle, "hold_kp", None)
    hold_kd = getattr(prep.bundle, "hold_kd", None)
    if hold_kp is None or hold_kd is None:
        raise ValueError(
            "torque 评价模式需要 bundle.hold_kp/hold_kd（冻结 runtime 增益），"
            "当前 bundle 未提供"
        )
    kp = np.asarray(hold_kp, dtype=np.float64).reshape(-1)
    kd = np.asarray(hold_kd, dtype=np.float64).reshape(-1)
    if kp.shape != (nu,) or kd.shape != (nu,):
        raise ValueError(
            f"hold_kp/hold_kd 形状必须为 ({nu},)，收到 {kp.shape}/{kd.shape}"
        )

    execution = prep.execution
    model = execution.model
    data = execution.data
    data.qacc[:] = 0.0
    tau_bias = np.zeros(int(model.nv), dtype=np.float64)
    mujoco.mj_rne(model, data, 0, tau_bias)
    control = kp * (q_ref - q) - kd * qdot + tau_bias[:nu]
    ctrl_range = np.asarray(model.actuator_ctrlrange[:nu], dtype=np.float64)
    return np.clip(control, ctrl_range[:, 0], ctrl_range[:, 1])


def run_recovery_hold(
    *,
    prep: Any,
    assembly: Any,
    protocol: EvaluationProtocol,
    run_metrics: Mapping[str, Any],
    start_step: int | None = None,
) -> RecoveryOutcome:
    """在主控制正常结束后执行逐步安全过滤的恢复保持。

    门禁顺序固定为：

    1. 主段拒绝：``run_metrics["unsafe"] is True`` 或 ``stop_reason`` 不在
       ``{"mpc_done", "max_steps"}`` 中；unsafe 优先返回
       ``main_stop_unsafe``，非正常停止返回 ``main_stop_<stop_reason>``
       （原因为空时 ``main_stop_unknown``）；
    2. MPC 不可达拒绝：``assembly.mpc.ball_unreachable`` 为 True 时返回零步
       ``failed=True`` 与 ``ball_unreachable``；该判断必须位于“预算已满零步
       成功”之前，旧轻量测试替身没有 ``mpc`` 属性时按 False 处理；
    3. 总预算已满（``start >= protocol.total_steps``）：零步成功；
    4. 恢复开关关闭（``recovery_hold=False``）：``recovery_disabled`` 失败；
    5. 逐步恢复：生成控制 → ``safety.filter`` → ``sim_component.execute``，
       不得先推进物理步再检查。

    恢复段 ``execute`` 抛异常时不补造步数或失败结果：记录“确认完整返回的
    execute 次数”后原异常对象重抛；异常 execute 可能已推进部分物理，真实
    物理步数未知。``_hold_control`` 异常保持 ``recovery_control_error:...``
    结构化失败（此时尚未执行）；``get_arm_state``/``safety.filter`` 异常原样
    传播。``run_metrics`` 只读，不回填主段停止原因。

    Args:
        prep: ``EpisodePreparation``（提供 execution/bundle/limits）。
        assembly: ``EpisodeAssembly``（提供 safety/sim_component/mpc）。
        protocol: 评价协议。
        run_metrics: 主控制段指标（只读 ``stop_reason``/``total_steps``/``unsafe``）。
        start_step: 恢复起始步；默认取 ``run_metrics["total_steps"]``。

    Returns:
        :class:`RecoveryOutcome`。
    """
    # 恢复执行同样只接受唯一协议对象：伪协议不得进入控制/清理路径（R1-03）。
    _require_evaluation_protocol(protocol)
    start = int(run_metrics.get("total_steps", 0)) if start_step is None else int(start_step)
    stop_reason = str(run_metrics.get("stop_reason") or "")
    # 门禁 1：主段 unsafe 或非正常停止拒绝；unsafe=True 优先，即使 stop_reason 正常。
    if run_metrics.get("unsafe") is True:
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason="main_stop_unsafe",
        )
    if stop_reason not in {"mpc_done", "max_steps"}:
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason=f"main_stop_{stop_reason or 'unknown'}",
        )
    # 门禁 2：MPC 不可达拒绝先于“预算已满零步成功”；旧轻量替身无 mpc 按 False。
    assembly_mpc = getattr(assembly, "mpc", None)
    if bool(getattr(assembly_mpc, "ball_unreachable", False)):
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason="ball_unreachable",
        )
    # 门禁 3：总预算已满，无需恢复。
    if start >= int(protocol.total_steps):
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=False,
        )
    # 门禁 4：恢复开关关闭且仍有剩余预算。
    if not bool(protocol.recovery_hold):
        return RecoveryOutcome(
            start_step=start,
            end_step=start,
            steps=0,
            failed=True,
            failure_reason="recovery_disabled",
        )

    execution = prep.execution
    sim_component = assembly.sim_component
    safety = assembly.safety
    nq = int(execution.NQ)
    nu = int(execution.NU)
    q_ref = np.asarray(execution.get_arm_state()[:nq], dtype=np.float64).copy()
    steps = 0
    end = start

    for _step in range(start, int(protocol.total_steps)):
        arm_state = np.asarray(execution.get_arm_state(), dtype=np.float64)
        try:
            control = _hold_control(
                prep=prep,
                q_ref=q_ref,
                arm_state=arm_state,
                nq=nq,
                nu=nu,
            )
        except Exception as exc:
            logger.exception("恢复保持控制生成失败")
            return RecoveryOutcome(
                start_step=start,
                end_step=end,
                steps=steps,
                failed=True,
                failure_reason=f"recovery_control_error:{type(exc).__name__}:{exc}",
            )

        safe_u, is_safe = safety.filter(control, arm_state)
        if not is_safe:
            reason = getattr(safety, "last_stop_reason", None) or "safety_filter_stop"
            return RecoveryOutcome(
                start_step=start,
                end_step=end,
                steps=steps,
                failed=True,
                failure_reason=reason,
                safety_stop_reason=reason,
            )
        try:
            sim_component.execute(safe_u)
        except Exception:
            # 恢复段 ``steps`` 只在 execute 完整返回后递增，因此它就是
            # “确认完整返回的 execute 次数”；异常 execute 可能已推进部分物理。
            logger.exception(
                "恢复保持物理步异常：确认完整返回的 execute 次数=%d；"
                "异常 execute 可能已推进部分物理，真实物理步数未知，"
                "不足以证明该次物理零步",
                steps,
            )
            raise
        steps += 1
        end += 1

    return RecoveryOutcome(
        start_step=start,
        end_step=end,
        steps=steps,
        failed=False,
    )


# ---------------------------------------------------------------------------
# 评价汇总
# ---------------------------------------------------------------------------


def _as_float_array(values: Sequence[Any]) -> np.ndarray:
    """把 history 序列转为 (N, ...) float 数组；空序列返回空数组。"""
    if not values:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _last_window_qdot(
    x_history: Sequence[Any],
    nq: int,
    window: int,
) -> np.ndarray:
    """取最近 ``window`` 步的关节速度 (window, nq)。"""
    if len(x_history) < window:
        return np.zeros((0, nq), dtype=np.float64)
    states = x_history[-window:]
    return np.asarray([np.asarray(x, dtype=np.float64)[nq:] for x in states])


def _history_has_nonfinite(values: Any) -> bool:
    """检查一个 history 是否出现 NaN/Inf（None/缺失视为未提供）。"""
    if values is None:
        return False
    for value in values:
        if not np.all(np.isfinite(np.asarray(value, dtype=np.float64))):
            return True
    return False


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


def _validate_evaluation_inputs(
    prep: Any,
    nq: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """校验入口 dt 与关节限位；非法输入抛 ValueError（plan L91）。

    Returns:
        ``(dt, q_lower, q_upper, qdot_max)``，其中限位均为形状 ``(nq,)``
        的有限 float 数组。
    """
    dt = float(prep.dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"评价入口 dt 必须为有限正数，收到 {prep.dt!r}")
    limits = prep.limits
    arrays: list[np.ndarray] = []
    for name in ("q_lower", "q_upper", "qdot_max"):
        arr = np.asarray(getattr(limits, name), dtype=np.float64)
        if arr.shape != (nq,):
            raise ValueError(f"评价限位 {name} 形状必须为 ({nq},)，收到 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"评价限位 {name} 含 NaN/Inf，无法给出可信指标")
        arrays.append(arr)
    return dt, arrays[0], arrays[1], arrays[2]


def evaluate_episode(
    *,
    prep: Any,
    assembly: Any,
    run_metrics: Mapping[str, Any],
    protocol: EvaluationProtocol,
    recovery: RecoveryOutcome,
    wall_time_s: float | None = None,
) -> dict[str, Any]:
    """汇总完整安全击球评价（主指标 + 诊断项）。

    Args:
        prep: 准备阶段结果。
        assembly: 组装阶段结果。
        run_metrics: 主控制段指标。
        protocol: 评价协议。
        recovery: 恢复保持结果。
        wall_time_s: 回合墙钟耗时（可选）。

    Returns:
        JSON 原生的评价字典。
    """
    # 公开入口先校验协议对象与主段指标结构（R1-03/R1-04）：伪协议不得进入
    # 评分路径，非法 run_metrics 必须明确报错而不是等到 JSON 落盘才炸。
    _require_evaluation_protocol(protocol)
    normalized_run_metrics, run_metrics_error = _validate_run_metrics(run_metrics)
    sim_component = assembly.sim_component
    safety = assembly.safety
    execution = prep.execution
    nq = int(execution.NQ)
    nu = int(execution.NU)
    # 非法 dt/limits/history 形状属于调用方错误，必须在扫描/输出前抛
    # ValueError（plan L91）；必要时最小校验，不做宽泛数据框架。
    dt, q_lower, q_upper, qdot_max = _validate_evaluation_inputs(prep, nq)
    _validate_history_shapes(sim_component, nq, nu)

    # 1) 索引契约（plan L73-77）：N 只统计已执行物理步，初始帧不算。
    frames = len(sim_component.X_history)
    history_offset = (
        1 if bool(getattr(sim_component, "history_includes_initial_state", False)) else 0
    )
    executed_steps = max(0, frames - history_offset)

    contact = contact_success(sim_component.contact_events, protocol)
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
    for event in sim_component.contact_events:
        event_step = int(_event_field(event, "step", -1))
        if (
            event_step >= executed_steps
            and "contact_step_out_of_range" not in evidence_issues
        ):
            evidence_issues.append("contact_step_out_of_range")

    # 3) 有限性扫描（plan L83-91）：先检查原值，绝不写回或就地清洗。
    numerical_sources: set[str] = set()
    if bool(getattr(recovery, "numerical_failure", False)):
        numerical_sources.add("recovery")
    if run_metrics_error == "numerical_failure":
        numerical_sources.add("run_metrics.error")
    array_nonfinite: dict[str, bool] = {}
    for name in (
        "X_history",
        "U_history",
        "ball_pos_history",
        "ball_vel_history",
        "tcp_speed_history",
        "tau_history",
    ):
        polluted = _history_has_nonfinite(getattr(sim_component, name, None))
        array_nonfinite[name] = polluted
        if polluted:
            numerical_sources.add(name)
    if _contact_events_have_nonfinite(sim_component.contact_events):
        numerical_sources.add("contact_events")

    stop_reason = str(normalized_run_metrics["stop_reason"] or "")
    unsafe_stop = bool(normalized_run_metrics["unsafe"]) or stop_reason == "unsafe"
    recovery_failed = bool(recovery.failed)
    contact_ok = bool(contact["contact_success"])
    # 触后安全停只对“已发生合格接触”的回合有意义；无接触回合即使
    # 在安全停后 recovery 被拒绝，也不能计入触后停止率。
    safety_stop_before_contact = bool(unsafe_stop and not contact_ok)
    safety_stop_after_contact = bool(
        (unsafe_stop or recovery_failed) and contact_ok and contact_step >= 0
    )

    last_reason = str(getattr(safety, "last_stop_reason", "") or "")
    recovery_reason = str(recovery.failure_reason or "")
    forbidden_contact = bool(
        "forbidden" in last_reason.lower()
        or "forbidden" in recovery_reason.lower()
    )

    # 末段稳定：只用已完成物理帧评估 qdot/tcp 窗口（plan L80）。
    # 初始帧不是执行步，必须先从窗口输入中扣除；否则 N=19 时会用
    # “初始帧 + 19 执行帧”凑满 20 帧窗口，违反冻结契约。
    window_steps = int(protocol.settle_window_steps)
    executed_x_history = list(sim_component.X_history)[history_offset:]
    tau_history = list(getattr(sim_component, "tau_history", ()) or ())
    tcp_history = list(getattr(sim_component, "tcp_speed_history", ()) or ())

    # 受污染指标置 None（plan L87），独立且有限的指标继续照常计算。
    metrics_hit = derived_metric_overflow
    x_all = _as_float_array(sim_component.X_history)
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

    tcp_window = np.asarray(tcp_history[-window_steps:], dtype=np.float64)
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
    elif tcp_history:
        max_tcp = float(np.max(np.asarray(tcp_history, dtype=np.float64)))
        if not np.isfinite(max_tcp):
            max_tcp = None
            metrics_hit = True
    else:
        max_tcp = None

    # 控制量积分只在完整 500 步且 tau history 完整时报告。
    effort: float | None = None
    if (
        executed_steps >= int(protocol.total_steps)
        and len(tau_history) >= int(protocol.total_steps)
    ):
        if tau_polluted:
            metrics_hit = True
        else:
            tau_arr = np.asarray(tau_history, dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                effort = float(np.sum(tau_arr * tau_arr) * dt)
            if not np.isfinite(effort):
                effort = None
                metrics_hit = True

    if wall_time_s is None:
        wall_value: float | None = None
    else:
        wall_value = float(wall_time_s)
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
    elif safety_stop_before_contact:
        failure_reason = "safety_filter_stop_before_contact"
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

    status = "ok" if (
        reached_total
        and not unsafe_stop
        and not recovery_failed
        and not numerical_failure
        and not evidence_issues
    ) else "failed"

    return {
        "schema": EVALUATION_SCHEMA,
        "index_convention": dict(INDEX_CONVENTION),
        "protocol_version": protocol.protocol_version,
        "protocol_hash": protocol.hash,
        "status": status,
        "safe_complete_success": safe_complete,
        "failure_reason": failure_reason,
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
            "recovery_failure_reason": recovery.failure_reason,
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
        "recovery": recovery.to_dict(),
        # R1-04：透传字段统一为校验后的 JSON 原生值（NumPy 标量已归一），
        # 非法字段在入口已抛错，不会出现 NaN/Inf 或非原生类型。
        "run_metrics": dict(normalized_run_metrics),
    }


def evaluate_unreachable(
    protocol: EvaluationProtocol,
    reason: str = "ball_unreachable",
) -> dict[str, Any]:
    """为球不可达早退构造评价字典（不得伪装成功）。"""
    _require_evaluation_protocol(protocol)
    return {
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
