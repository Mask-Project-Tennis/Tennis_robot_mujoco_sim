"""R1D 调参评价协议 v1 与恢复保持（T1）。

本模块只负责“如何判定一次回合是否完整安全成功”，不构造 MPC、不写产物、
不改变执行/规划模型。评价协议字段与
``docs/experiments/design/r1d_v12_parallel_tuning.md`` §3 及 T0
``scripts/exp/r1d_tuning_schema.py::EvaluationProtocol`` 同名同值，避免
“设计一套、实现一套”。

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
import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

logger = logging.getLogger(__name__)

# 活跃击球拍速阈值：与 T0/设计 §3 一致，不随协议字段变化。
ACTIVE_FACE_SPEED_THRESHOLD = 0.3

EVALUATION_SCHEMA = "r1d_tuning_evaluation_v1"


# ---------------------------------------------------------------------------
# 协议
# ---------------------------------------------------------------------------


def _canonical_json(payload: Any) -> str:
    """返回排序、紧凑、拒绝 NaN 的规范 JSON 文本。"""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_text(text: str) -> str:
    """返回文本的 SHA256 十六进制摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvaluationProtocol:
    """完整安全击球评价协议 v1（字段与 T0 冻结协议一致）。

    Attributes:
        protocol_version: 协议版本。
        total_steps: 评价期总物理步数。
        min_post_contact_steps: 合格接触后至少观察的物理步数。
        contact_deadline_step: 允许判为合格接触的最晚步。
        settle_window_steps: 末段稳定检查窗口。
        qdot_limit_rad_s: 末段关节速度绝对上限。
        qdot_ratio_limit: 末段关节速度相对 ``qdot_max`` 上限。
        tcp_limit_m_s: 末段 TCP 速度上限。
        k_hit_remaining: 安全滤波器的击球剩余步（默认 99，禁用终段豁免）。
        timeout_s: 调度器墙钟超时。
        contact_min_face_speed_m_s: 合格接触的最小拍面速度。
        recovery_hold: 是否执行恢复保持。
        legacy_post_hit_hold_steps: 旧 20 步保持步数（评价模式不得使用）。
    """

    protocol_version: str = "v1"
    total_steps: int = 500
    min_post_contact_steps: int = 100
    contact_deadline_step: int = 400
    settle_window_steps: int = 20
    qdot_limit_rad_s: float = 0.5
    qdot_ratio_limit: float = 0.1
    tcp_limit_m_s: float = 0.1
    k_hit_remaining: int = 99
    timeout_s: float = 900.0
    contact_min_face_speed_m_s: float = ACTIVE_FACE_SPEED_THRESHOLD
    recovery_hold: bool = True
    legacy_post_hit_hold_steps: int = 20

    def __post_init__(self) -> None:
        """校验协议字段的物理与逻辑约束。"""
        if self.protocol_version != "v1":
            raise ValueError(f"不支持的评价协议版本：{self.protocol_version!r}")
        if self.total_steps <= 0:
            raise ValueError("total_steps 必须为正整数")
        if self.min_post_contact_steps < 0:
            raise ValueError("min_post_contact_steps 不能为负")
        if self.contact_deadline_step < 0:
            raise ValueError("contact_deadline_step 不能为负")
        if self.contact_deadline_step + self.min_post_contact_steps > self.total_steps:
            raise ValueError(
                "contact_deadline_step + min_post_contact_steps 不能超过 "
                "total_steps（否则合格接触后无法完成观察）"
            )
        if self.settle_window_steps <= 0:
            raise ValueError("settle_window_steps 必须为正整数")
        for name in ("qdot_limit_rad_s", "qdot_ratio_limit", "tcp_limit_m_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} 必须为非负有限值")
        if self.k_hit_remaining <= 0:
            raise ValueError("k_hit_remaining 必须为正整数")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须为正数")
        if self.contact_min_face_speed_m_s < 0.0:
            raise ValueError("contact_min_face_speed_m_s 不能为负")
        if self.legacy_post_hit_hold_steps < 0:
            raise ValueError("legacy_post_hit_hold_steps 不能为负")

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EvaluationProtocol:
        """从 T0 协议字典恢复；忽略未知扩展键。"""
        known = {item.name for item in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})

    @property
    def hash(self) -> str:
        """返回协议规范 JSON 的 SHA256（进入 task 身份）。"""
        return _sha256_text(_canonical_json(self.to_dict()))


# ---------------------------------------------------------------------------
# 接触判定
# ---------------------------------------------------------------------------


def _event_field(event: object, name: str, default: Any = None) -> Any:
    """从 ``ContactEvent`` 或 dict 读取字段。"""
    if isinstance(event, Mapping):
        return event.get(name, default)
    return getattr(event, name, default)


def contact_success(
    contact_events: Sequence[object],
    protocol: EvaluationProtocol,
) -> dict[str, Any]:
    """判定一次回合是否存在合格接触。

    合格接触必须同时满足：真实物理接触、拍面、R1D 拍面 geom 名
    ``racket_face``、同一物理帧拍速大于阈值、命中类型 ``active``、且
    接触步不晚于 ``contact_deadline_step``。

    Args:
        contact_events: ``SimComponent.contact_events``（对象或 dict 均可）。
        protocol: 评价协议。

    Returns:
        接触判定字典（JSON 原生类型）。
    """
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
        payload = {
            "contact_success": False,
            "contact_step": step,
            "contact_time_s": float(_event_field(event, "time_s", 0.0)),
            "face_speed_m_s": face_speed,
            "surface_kind": surface_kind,
            "other_geom_name": other_geom,
            "hit_type": hit_type,
            "contact_distance_m": float(
                _event_field(event, "distance_m", float("nan"))
            ),
            "reason": "",
        }
        if first_physical_face is None:
            first_physical_face = payload
        if other_geom != "racket_face":
            payload["reason"] = "non_racket_face_geom"
            continue
        if face_speed <= float(protocol.contact_min_face_speed_m_s):
            payload["reason"] = "face_speed_too_low"
            continue
        if hit_type != "active":
            payload["reason"] = "not_active"
            continue
        if step < 0 or step > int(protocol.contact_deadline_step):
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


def _nonfinite_in_result(sim_component: Any) -> bool:
    """检查主 history 与恢复 history 是否出现 NaN/Inf。"""
    for name in ("X_history", "U_history", "ball_pos_history", "ball_vel_history"):
        values = getattr(sim_component, name, None)
        if values is None:
            continue
        for value in values:
            if not np.all(np.isfinite(np.asarray(value, dtype=np.float64))):
                return True
    return False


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
    sim_component = assembly.sim_component
    safety = assembly.safety
    execution = prep.execution
    nq = int(execution.NQ)
    limits = prep.limits
    dt = float(prep.dt)

    contact = contact_success(sim_component.contact_events, protocol)
    contact_step = int(contact.get("contact_step", -1))
    frames = len(sim_component.X_history)
    history_offset = (
        1 if bool(getattr(sim_component, "history_includes_initial_state", False)) else 0
    )
    executed_steps = max(0, frames - history_offset)
    post_contact_steps = (
        max(0, executed_steps - contact_step) if contact_step >= 0 else 0
    )

    stop_reason = str(run_metrics.get("stop_reason") or "")
    unsafe_stop = bool(run_metrics.get("unsafe")) or stop_reason == "unsafe"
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
    numerical_failure = bool(
        recovery.numerical_failure
        or _nonfinite_in_result(sim_component)
        or (run_metrics.get("error") == "numerical_failure")
    )

    # 末段稳定：最近 settle_window 步 qdot 与 TCP。
    qdot_window = _last_window_qdot(
        sim_component.X_history, nq=nq, window=int(protocol.settle_window_steps)
    )
    tcp_history = list(getattr(sim_component, "tcp_speed_history", ()) or ())
    tcp_window = np.asarray(
        tcp_history[-int(protocol.settle_window_steps):], dtype=np.float64
    )
    qdot_threshold = np.minimum(
        float(protocol.qdot_limit_rad_s),
        float(protocol.qdot_ratio_limit)
        * np.asarray(limits.qdot_max, dtype=np.float64),
    )
    qdot_ok = bool(
        qdot_window.shape[0] >= int(protocol.settle_window_steps)
        and np.all(np.abs(qdot_window) <= qdot_threshold[None, :])
    )
    tcp_ok = bool(
        tcp_window.shape[0] >= int(protocol.settle_window_steps)
        and np.all(tcp_window <= float(protocol.tcp_limit_m_s))
    )
    settle_ok = bool(qdot_ok and tcp_ok)

    # 最小关节限位裕量（弧度，取整段最小）。
    x_all = _as_float_array(sim_component.X_history)
    if x_all.size:
        q_all = x_all[:, :nq]
        lower = np.asarray(limits.q_lower, dtype=np.float64)
        upper = np.asarray(limits.q_upper, dtype=np.float64)
        margin = np.minimum(q_all - lower[None, :], upper[None, :] - q_all)
        min_joint_margin_rad = float(np.min(margin))
    else:
        min_joint_margin_rad = None

    max_qdot = 0.0
    if x_all.size:
        max_qdot = float(np.max(np.abs(x_all[:, nq:])))
    max_tcp = (
        float(np.max(np.asarray(tcp_history, dtype=np.float64)))
        if tcp_history else None
    )

    # 控制量积分只在完整 500 步且 tau history 完整时报告。
    tau_history = list(getattr(sim_component, "tau_history", ()) or ())
    effort: float | None = None
    if (
        executed_steps >= int(protocol.total_steps)
        and len(tau_history) >= int(protocol.total_steps)
    ):
        tau_arr = np.asarray(tau_history, dtype=np.float64)
        effort = float(np.sum(tau_arr * tau_arr) * dt)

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
    else:
        failure_reason = None

    status = "ok" if (
        reached_total and not unsafe_stop and not recovery_failed and not numerical_failure
    ) else "failed"

    return {
        "schema": EVALUATION_SCHEMA,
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
        "safety": {
            "unsafe_stop": unsafe_stop,
            "stop_reason": stop_reason,
            "stop_before_contact": safety_stop_before_contact,
            "stop_after_contact": safety_stop_after_contact,
            "recovery_failed": recovery_failed,
            "recovery_failure_reason": recovery.failure_reason,
            "forbidden_contact": forbidden_contact,
            "numerical_failure": numerical_failure,
            "last_stop_reason": last_reason or None,
        },
        "settle": {
            "ok": settle_ok,
            "qdot_ok": qdot_ok,
            "tcp_ok": tcp_ok,
            "window_steps": int(protocol.settle_window_steps),
            "qdot_limit_rad_s": float(protocol.qdot_limit_rad_s),
            "qdot_ratio_limit": float(protocol.qdot_ratio_limit),
            "tcp_limit_m_s": float(protocol.tcp_limit_m_s),
        },
        "metrics": {
            "min_joint_margin_rad": min_joint_margin_rad,
            "max_qdot_rad_s": max_qdot,
            "max_tcp_speed_m_s": max_tcp,
            "control_effort_integral_n2m2s": effort,
            "wall_time_s": None if wall_time_s is None else float(wall_time_s),
        },
        "recovery": recovery.to_dict(),
        "run_metrics": {
            key: run_metrics.get(key)
            for key in ("total_steps", "safe_steps", "mpc_done", "stop_reason", "unsafe")
        },
    }


def evaluate_unreachable(
    protocol: EvaluationProtocol,
    reason: str = "ball_unreachable",
) -> dict[str, Any]:
    """为球不可达早退构造评价字典（不得伪装成功）。"""
    return {
        "schema": EVALUATION_SCHEMA,
        "protocol_version": protocol.protocol_version,
        "protocol_hash": protocol.hash,
        "status": "failed",
        "safe_complete_success": False,
        "failure_reason": reason,
        "contact_success": False,
        "contact": {
            "contact_success": False,
            "contact_step": -1,
            "reason": reason,
        },
        "post_contact_steps": 0,
        "min_post_contact_steps": int(protocol.min_post_contact_steps),
        "evaluated_steps": 0,
        "total_steps": int(protocol.total_steps),
        "safety": {
            "unsafe_stop": False,
            "stop_reason": reason,
            "stop_before_contact": False,
            "stop_after_contact": False,
            "recovery_failed": True,
            "recovery_failure_reason": reason,
            "forbidden_contact": False,
            "numerical_failure": False,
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
