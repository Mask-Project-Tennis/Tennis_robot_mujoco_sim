"""恢复保持段实现（从 ``src.sim.episode.evaluation`` 原样搬出）。

E1 拆分（S3）把评价相关实现按关注点拆到 :mod:`src.sim.episode.assessment`：

- :mod:`src.sim.episode.assessment.records`：冻结记录类型（``RecoveryOutcome``
  在此唯一定义）；
- :mod:`src.sim.episode.assessment.scoring`：纯评分与协议门禁
  （``_require_evaluation_protocol`` 唯一定义）；
- :mod:`src.sim.episode.assessment.evidence`：证据采集与组合入口；
- 本模块：恢复保持控制生成与恢复保持步进（``_hold_control`` /
  ``run_recovery_hold``），逐行保持父实现逻辑与日志文本。

依赖方向为 ``recovery → records/scoring``（借用门禁），不 import
evidence/execution/preparation/assembly；除历史 logger 名外不产生副作用。
导入本模块会加载 ``mujoco``（力矩模式前馈需要 ``mj_rne``），与父
``evaluation.py`` 顶层 ``import mujoco`` 的副作用等级一致。

logger 使用历史兼容名 ``src.sim.episode.evaluation``：父实现在该 logger 下
记录恢复段日志，既有测试通过
``caplog.set_level(..., logger="src.sim.episode.evaluation")`` 捕获；迁移
实现模块后必须保持同一底层 logger 才能不破坏该契约，因此日志文本也逐字保留。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np

from src.sim.episode.assessment.records import RecoveryOutcome
from src.sim.episode.assessment.scoring import _require_evaluation_protocol
from src.sim.episode.evaluation_protocol import EvaluationProtocol

_LOGGER: logging.Logger = logging.getLogger("src.sim.episode.evaluation")
"""历史兼容 logger（父 evaluation.py 的 logger 名，日志文本逐字保留）。"""

logger: logging.Logger = _LOGGER
"""搬运段内 ``logger.exception`` 使用的模块级别名（与 ``_LOGGER`` 同一对象）。"""


def _require_active_dof_indices(
    prep: Any,
    *,
    model: Any,
    nu: int,
) -> np.ndarray:
    """读取并校验恢复保持前馈使用的主动关节 dof 地址。

    地址是冻结在 ``bundle.active_dof_indices`` 上的绑定事实（PT-R1-01）：
    torque 评价模式的 ``mj_rne`` 偏置必须按该地址索引，禁止 ``[:nu]``
    前缀切片（R1D 执行模型球自由关节 dof 0..5 在前）。缺失时明确报错，
    不得静默前缀回退。

    Args:
        prep: ``EpisodePreparation``（提供 bundle 冻结事实）。
        model: MuJoCo 执行模型（提供 ``nv`` 范围）。
        nu: 执行环境控制维数。

    Returns:
        主动关节 dof 地址（``(nu,)`` int 数组，绑定顺序）。

    Raises:
        ValueError: bundle 未提供地址、长度/重复/范围不合法。
    """
    active_dof_indices = getattr(prep.bundle, "active_dof_indices", None)
    if active_dof_indices is None:
        raise ValueError(
            "torque 评价模式需要 bundle.active_dof_indices（冻结主动关节 "
            "dof 地址），当前 bundle 未提供"
        )
    indices = np.asarray(active_dof_indices, dtype=np.int64).reshape(-1)
    if indices.shape != (nu,):
        raise ValueError(
            f"active_dof_indices 形状必须为 ({nu},)，收到 {indices.shape}"
        )
    if np.unique(indices).size != indices.size:
        raise ValueError(f"active_dof_indices 存在重复地址：{indices.tolist()}")
    nv = int(model.nv)
    if np.any((indices < 0) | (indices >= nv)):
        raise ValueError(
            f"active_dof_indices 超出执行模型 dof 范围 nv={nv}："
            f"{indices.tolist()}"
        )
    return indices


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
    active_dof_indices = _require_active_dof_indices(prep, model=model, nu=nu)
    data.qacc[:] = 0.0
    tau_bias = np.zeros(int(model.nv), dtype=np.float64)
    mujoco.mj_rne(model, data, 0, tau_bias)
    # PT-R1-01：前馈偏置按绑定主动 dof 地址取，禁止 `[:nu]` 前缀切片
    # （R1D 执行模型球自由关节 dof 0..5 在前、主动关节 dof 6..12）。
    control = (
        kp * (q_ref - q)
        - kd * qdot
        + tau_bias[active_dof_indices]
    )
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
