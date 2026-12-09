"""执行安全事实上下文 — 规划候选准入与真实执行安全器的只读同源事实。

本模块把“组装时真正会执行的安全判据”冻结为一个只读上下文，供规划侧
在求解器内部对完整候选轨迹 ``(X, U)`` 做逐步准入验证，避免规划用一个
更宽松的默认值（如 TCP 1.0 或错误的终段豁免）冒充执行层（TCP 1.8、
``k_hit_remaining=99``）的裁决。

设计边界：
- 复用执行层同一份 ``RobotLimits``、同一执行器模式、同一 X 墙开关/
  body 名单/阈值、同一 ``ForbiddenContactChecker`` 保护对、同一
  ``strict_braking_check`` 实现；
- 上下文持有独立克隆环境（独立 ``MjData``），只做运动学/TCP/墙体
  查询，不推进 live 物理、不改 live ``ctrl``/``time``/观察器；
- 仅验证候选自身的硬约束可达性；不证明候选之后的原计划安全，也不
  替代执行层每步 ``SafetyComponent.filter``；
- 无法构造完整事实（墙体 body 缺失等）时构造即失败，不静默降级。

调用方（``assemble_episode``）在 safety/checker 构造完成后创建该上下文，
并通过 ``MPCController.set_execution_candidate_validator`` 注入规划。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.ilqt.components.predictive_safety import (
    X_WALL_BODY_NAMES,
    braking_control,
    clone_prediction_environment,
)
from src.ilqt.robot_limits import RobotLimits, strict_braking_check

logger = logging.getLogger(__name__)

#: 执行安全器在本 V12 回合使用的 k_hit_remaining。生产执行安全器默认
#: 99（全程无终段豁免）；本上下文用同一值，避免规划侧按请求递减制造
#: 执行实际不存在的速度豁免。
_EXECUTION_K_HIT_REMAINING = 99


class ExecutionSafetyFacts:
    """只读执行安全事实上下文（完整候选轨迹准入验证）。

    Args:
        env: 执行环境原型（不修改其 live 状态；内部构造独立克隆）。
        robot_limits: 执行层同一 RobotLimits 对象/副本内容。
        is_position_mode: 执行器是否位置模式。
        enable_x_wall: 是否启用世界 X 平面墙。
        x_wall_body_names: X 墙参与刚体名；``None`` 时用 RM65 共享常量。
        x_wall_limit: 世界 X 坐标上限。
        contact_checker: 可选禁止对检查器（``has_contact_at_q(q)``）。
        k_hit_remaining: 执行安全器实际值，默认 99。

    Raises:
        ValueError: 启用 X 墙但任一 body 名在模型中不存在。
    """

    def __init__(
        self,
        env: Any,
        robot_limits: RobotLimits,
        *,
        is_position_mode: bool,
        enable_x_wall: bool = True,
        x_wall_body_names: tuple[str, ...] | None = None,
        x_wall_limit: float = -0.1,
        contact_checker: Any | None = None,
        k_hit_remaining: int = _EXECUTION_K_HIT_REMAINING,
        gravity_control: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        self._env = env
        self._limits = robot_limits
        self._is_position_mode = bool(is_position_mode)
        self._enable_x_wall = bool(enable_x_wall)
        self._contact_checker = contact_checker
        # R5-02：只有 V12 装配显式注入 actuator 映射重力策略；默认 None 保持
        # 历史无重力前馈语义，绝不把 qfrc_bias 直接当 ctrl。
        self._gravity_control = gravity_control
        self._k_hit_remaining = int(k_hit_remaining)
        self._nu = int(env.NU)
        self._nq = int(env.NQ)
        self._nx = int(env.NX)
        self._dt = float(env.dt)
        self._actuator_mode = int(getattr(env, "actuator_mode", 1 if is_position_mode else 0))
        names = (
            X_WALL_BODY_NAMES if x_wall_body_names is None else tuple(x_wall_body_names)
        )
        self._x_wall_body_ids: tuple[int, ...] = ()
        if self._enable_x_wall:
            import mujoco  # type: ignore[import-untyped]

            ids: list[int] = []
            missing: list[str] = []
            for name in names:
                bid = mujoco.mj_name2id(
                    env.model, mujoco.mjtObj.mjOBJ_BODY, str(name)
                )
                if bid < 0:
                    missing.append(str(name))
                else:
                    ids.append(int(bid))
            if missing:
                raise ValueError(
                    "执行安全 context 的 X 墙 body 名缺失 " + repr(missing)
                )
            self._x_wall_body_ids = tuple(ids)
        self._x_wall_body_names = (
            None if x_wall_body_names is None
            else tuple(str(name) for name in x_wall_body_names)
        )
        self._x_wall_limit = float(x_wall_limit)
        # 独立克隆：只读该环境做运动学/TCP 查询；不推进、不写 live。
        self._kin = clone_prediction_environment(env)
        # R4-03：力矩制动初值的重力前馈复用同一 MjData 快照。
        self._gravity_scratch: Any | None = None  # 兼容旧字段；策略闭包自管 scratch
        if not self._is_position_mode and hasattr(
            getattr(self._kin, "model", None), "nq"
        ):
            import mujoco  # type: ignore[import-untyped]

            self._gravity_scratch = mujoco.MjData(self._kin.model)

    def fork(self) -> ExecutionSafetyFacts:
        """为后台 worker 创建完全独占的安全事实上下文。

        新上下文拥有独立克隆环境与独立禁止对检查器（含独立模型/MjData），
        不共享主线程规划的 ``_kin``、checker ``_data`` 或 live 环境状态。

        Returns:
            新的 :class:`ExecutionSafetyFacts` 实例。
        """
        checker = None
        if self._contact_checker is not None:
            checker = self._contact_checker.clone()
        import copy

        gravity_control = self._gravity_control
        if gravity_control is not None and hasattr(gravity_control, "fork"):
            gravity_control = gravity_control.fork()
        return ExecutionSafetyFacts(
            self._env,
            copy.deepcopy(self._limits),
            is_position_mode=self._is_position_mode,
            enable_x_wall=self._enable_x_wall,
            x_wall_body_names=self._x_wall_body_names,
            x_wall_limit=self._x_wall_limit,
            contact_checker=checker,
            k_hit_remaining=self._k_hit_remaining,
            gravity_control=gravity_control,
        )

    # ── 公共查询 ───────────────────────────────────────────────────

    @property
    def k_hit_remaining(self) -> int:
        """本上下文使用的执行安全器 k_hit_remaining（99）。"""
        return self._k_hit_remaining

    @property
    def nq(self) -> int:
        """臂关节数。"""
        return self._nq

    @property
    def nu(self) -> int:
        """控制维数。"""
        return self._nu

    def repair_initial_sequence(
        self,
        arm_state: NDArray[np.floating],
        U_init: NDArray[np.floating],
    ) -> NDArray[np.floating] | None:
        """用原制动控制律把不可行初值修复为可执行的初始猜测。

        仅当现有初值（JT/热启动等原控制律构造）在执行安全事实上不可行时
        使用：逐 step 用同一 ``strict_braking_check``/X 墙/保护对验证；失败
        的 step 改用唯一 ``braking_control``（位置保持或阻尼制动；V12 装配下为同增益的
        隐式 Euler 稳定离散实现）并重新验证。
        不改变目标、求解预算、控制盒或任何安全阈值；修复后的序列必须整体
        通过 :meth:`validate_trajectory`，否则返回 ``None``，由调用方回退。

        Args:
            arm_state: 初始臂状态（长度 ``NX``）。
            U_init: 原初值控制序列 ``(N, NU)``。

        Returns:
            可行的控制序列副本；无法修复时 ``None``。
        """
        U0 = np.asarray(U_init, dtype=np.float64)
        if U0.ndim != 2 or U0.shape[1] != self._nu:
            return None
        n_steps = int(U0.shape[0])
        lo = np.asarray(self._limits.u_min, dtype=np.float64)
        hi = np.asarray(self._limits.u_max, dtype=np.float64)
        env = self._kin
        state = np.asarray(arm_state, dtype=np.float64)
        if state.shape != (self._nx,):
            return None
        env.set_arm_state(state)  # type: ignore[attr-defined]
        cur = state.copy()
        X_rows = [cur.copy()]
        U_out = np.array(U0, dtype=np.float64, copy=True)
        for k in range(n_steps):
            u = np.clip(U0[k], lo, hi)
            x_next = np.asarray(env.step_from_state(cur, u), dtype=np.float64)
            reason = self._state_reason(x_next, cur, u, k)
            if reason:
                model = getattr(env, "model", None)
                if (
                    self._gravity_control is not None
                    and model is not None
                    and hasattr(model, "nq")
                ):
                    # V12 装配绑定重力前馈时，真实执行模型走唯一制动律的
                    # 隐式 Euler 稳定离散（B1R2）；未绑定的历史调用保持原显式律。
                    u_brake_raw = braking_control(
                        cur,
                        is_position_mode=self._is_position_mode,
                        nq=self._nq,
                        env=env,
                    )
                else:
                    gravity = (
                        None
                        if self._is_position_mode or self._gravity_control is None
                        else self._gravity_control(env, cur)
                    )
                    u_brake_raw = braking_control(
                        cur,
                        is_position_mode=self._is_position_mode,
                        nq=self._nq,
                        gravity=gravity,
                    )
                u_brake = np.clip(u_brake_raw, lo, hi)
                # 注意：这里的 beta 是“向制动控制插值”的启发式权重，不是
                # 执行安全器的 apply_control_beta 同律（后者按真实 beta
                # 递降列表与位置/力矩模式不同）；仅用于生成可行初值猜测。
                repaired = False
                for beta in (0.8, 0.6, 0.4, 0.2, 0.0):
                    u_try = np.clip(
                        beta * u + (1.0 - beta) * u_brake, lo, hi
                    )
                    x_try = np.asarray(
                        env.step_from_state(cur, u_try), dtype=np.float64
                    )
                    if not self._state_reason(x_try, cur, u_try, k):
                        u = u_try
                        x_next = x_try
                        repaired = True
                        break
                if not repaired:
                    return None
            U_out[k] = u
            X_rows.append(x_next)
            cur = x_next
        if self.validate_trajectory(np.asarray(X_rows, dtype=np.float64), U_out):
            return None
        return U_out

    def validate_trajectory(
        self, X: NDArray[np.floating], U: NDArray[np.floating]
    ) -> str:
        """逐 step 验证完整候选轨迹；返回空串表示都通过。

        Args:
            X: 候选状态序列 (N+1, NX)。
            U: 候选控制序列 (N, NU)。

        Returns:
            空串或带步号的拒绝原因。
        """
        X_arr = np.asarray(X, dtype=np.float64)
        U_arr = np.asarray(U, dtype=np.float64)
        n_steps = int(U_arr.shape[0])
        if U_arr.shape != (n_steps, self._nu):
            return f"candidate U shape mismatch: {U_arr.shape}"
        if X_arr.shape != (n_steps + 1, self._nx):
            return (
                "candidate X shape mismatch: "
                f"{X_arr.shape} != ({n_steps + 1}, {self._nx})"
            )
        initial = self._state_reason(X_arr[0], None, None, 0)
        if initial:
            return initial
        for k in range(n_steps):
            reason = self._state_reason(X_arr[k + 1], X_arr[k], U_arr[k], k)
            if reason:
                return reason
        return ""

    # ── 内部 ───────────────────────────────────────────────────────

    def _state_reason(
        self,
        x_next: NDArray[np.floating],
        x_prev: NDArray[np.floating] | None,
        u: NDArray[np.floating] | None,
        step_index: int,
    ) -> str:
        """检查候选某一步的既有执行硬条件。"""
        env = self._kin
        # 禁止对接触：先查候选终态；第一步同时查初态（与执行层 layer0 一致）
        if self._contact_checker is not None:
            if self._contact_checker.has_contact_at_q(x_next[: self._nq]):
                return f"step {step_index}: forbidden contact predicted"
            if x_prev is not None and self._contact_checker.has_contact_at_q(
                x_prev[: self._nq]
            ):
                return f"step {step_index}: forbidden contact at previous state"
        # 控制盒 / 关节限位 / 制动感知 / TCP：复用执行层同一实现与同一 env 事实
        if x_prev is not None and u is not None:
            ok, reason = strict_braking_check(
                x_prev,
                x_next,
                u,
                self._limits,
                self._dt,
                k_hit_remaining=self._k_hit_remaining,
                env=env,
                actuator_mode=self._actuator_mode,
            )
            if not ok:
                return f"step {step_index}: {reason}"
        # X 平面墙：用同一克隆环境刷新运动学后查 body xpos
        if self._enable_x_wall:
            env.set_arm_state(x_next)  # type: ignore[attr-defined]
            env.update_kinematics()  # type: ignore[attr-defined]
            data = env.data  # type: ignore[attr-defined]
            for bid in self._x_wall_body_ids:
                if float(data.xpos[bid, 0]) > self._x_wall_limit:
                    return (
                        f"step {step_index}: x wall violated, body_id={bid} "
                        f"x={float(data.xpos[bid, 0]):.6f} > {self._x_wall_limit}"
                    )
        return ""
