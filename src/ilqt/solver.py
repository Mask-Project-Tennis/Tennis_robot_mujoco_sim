"""iLQT（迭代线性二次跟踪器）求解器。

求解器同时支持两条入口：

- **旧局部代价路径**（``cost_fn`` 为 ``RunningCost``）：保持既有行为；
- **统一目标路径**（构造时绑定 ``PlanningObjective`` + ``horizon``）：
  支持控制记忆增广 ``z=[x,p]``、可行成本基线、usable/converged 双状态、
  投影驻点判据、Cholesky 正则化重试与 PSD 曲率认证。

``last_solve_diagnostics`` 在每次 ``solve`` / ``solve_few_iters`` 后给出
冻结的 :class:`SolveDiagnostics`，两入口共享同一字段语义。
"""

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.dynamics.linearize import linearize_analytical_trajectory, linearize_trajectory
from src.ilqt.components.protocols import RunningCost, SmoothnessMixin
from src.ilqt.objectives.core import PlanningObjective
from src.ilqt.robot_env_protocol import RobotEnv
from src.ilqt.robot_limits import (
    RobotLimits,
    build_qdot_history,
    check_step_feasibility,
)
from src.ilqt.utils import (
    compute_total_cost,
    forward_pass_single,
    forward_pass_with_linesearch,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SolveDiagnostics:
    """一次求解的可观测状态合同（Python/C++ 入口共享字段语义）。

    - ``usable``：存在「有效候选」（动力学一致、成本有限、命令在范围、
      通过本次启用的前向有效性检查）。``solve_few_iters`` 第 4 个返回值
      与这里的 ``usable`` 是同一语义。
    - ``converged``：只在数值驻点判据满足时为 True；快速/解析近似模型
      的小梯度只能记 ``stationarity_kind='model_stationary'``，不宣称收敛。
    """

    usable: bool
    converged: bool
    termination: str
    stationarity_kind: str = "not_checked"
    projected_gradient_norm: float | None = None
    nominal_feasible: bool = False
    feasibility_scope: str = "none"
    clipped_steps: int = 0
    regularization_retries: int = 0
    curvature_corrections: int = 0
    curvature_correction_norm_max: float = 0.0
    backend: str = "python"
    linearization: str = "analytical"
    candidate_cost: float | None = None
    candidate_accepted: bool | None = None
    descent_check: str = "none"
    acceptance_reason: str | None = None


#: 共享终止原因词表（Python 目标路径与 C++ 包装层对外合同的唯一取值集合）。
TERMINATION_VALUES: frozenset[str] = frozenset(
    {
        "stationarity",
        "model_stationary",
        "iteration_budget",
        "search_stalled",
        "constraint_stalled",
        "regularization_failed",
        "no_usable_candidate",
        "rejected",
    }
)

#: 后端内部终止词到共享词表的唯一映射（只允许改词，不允许改语义）。
_BACKEND_TERMINATION_ALIASES: dict[str, str] = {
    "converged": "stationarity",
}


def normalize_backend_termination(termination: str, *, backend: str = "python") -> str:
    """把后端内部终止词归一为 :data:`TERMINATION_VALUES` 中的共享词。

    Args:
        termination: 后端返回的终止词（Python 目标路径已是共享词，C++ 内部
            可能有 ``"converged"`` 等别名）。
        backend: 后端名称，仅用于错误信息。

    Returns:
        共享词表中的一个值。

    Raises:
        TypeError: ``termination`` 不是非空字符串。
        ValueError: 归一后仍不在共享词表中（新增后端词必须先在本模块登记，
            禁止在包装层另造词表）。
    """
    if not isinstance(termination, str) or not termination:
        raise TypeError(f"termination 必须是非空字符串，实际 {type(termination).__name__}")
    mapped = _BACKEND_TERMINATION_ALIASES.get(termination, termination)
    if mapped not in TERMINATION_VALUES:
        raise ValueError(
            f"未知终止原因 {termination!r}（backend={backend}）；"
            f"共享词表只允许 {sorted(TERMINATION_VALUES)}"
        )
    return mapped


def trajectory_reject_reason(
    env: RobotEnv,
    X: np.ndarray,
    U: np.ndarray,
    limits: RobotLimits | None,
) -> str:
    """有效候选检查：轨迹有限、命令在盒内、可选硬约束。

    本函数是 Python 目标路径与 C++ 包装层共享的唯一可行性判定实现，
    避免两套状态机各自解释"名义可行"。

    Args:
        env: 规划环境（提供 NQ/dt/control_range/actuator_mode）。
        X: 状态轨迹，形状 (N+1, NX)。
        U: 控制序列，形状 (N, NU)。
        limits: 机器人硬约束；None 表示只做盒约束检查。

    Returns:
        空串表示通过；否则为拒绝原因（用于诊断，不改变物理）。
    """
    if not np.isfinite(X).all() or not np.isfinite(U).all():
        return "nonfinite_trajectory"
    ctrl_range = getattr(env, "control_range", None)
    if ctrl_range is not None:
        arr = np.asarray(ctrl_range, dtype=np.float64)
        if arr.shape != (env.NU, 2):
            raise ValueError(
                f"env.control_range 形状应为 ({env.NU}, 2)，实际 {arr.shape}"
            )
        lo = arr[:, 0]
        hi = arr[:, 1]
        if np.any(hi < lo):
            raise ValueError("env.control_range 存在上界小于下界的分量")
        if np.any(U < lo) or np.any(U > hi):
            return "control_out_of_range"
    if limits is None:
        return ""
    n_q = env.NQ
    dt = env.dt
    actuator_mode = getattr(env, "actuator_mode", 0)
    margin = limits.forward_pass_margin
    fp_q_tol = limits.forward_pass_q_tol_rad
    qdot_hist: deque = deque(maxlen=limits.qddot_window_size + 1)
    build_qdot_history(qdot_hist, X[0][n_q:], limits.qddot_window_size)
    for k in range(len(U)):
        build_qdot_history(qdot_hist, X[k + 1][n_q:], limits.qddot_window_size)
        ok, reason = check_step_feasibility(
            X[k],
            X[k + 1],
            U[k],
            limits,
            dt,
            step=k,
            margin=margin,
            skip_qdot="braking",
            skip_qddot=False,
            qdot_history=qdot_hist,
            fp_q_tol=fp_q_tol,
            actuator_mode=actuator_mode,
        )
        if not ok:
            return reason or "limits_rejected"
    return ""


def reduced_gradient_norm(
    As: list[np.ndarray],
    Bs: list[np.ndarray],
    stages: list[tuple],
    terminal: tuple[np.ndarray, np.ndarray],
    U: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    stationarity_step: float = 1.0,
) -> float | None:
    """一次一阶伴随递推计算整条控制序列的约化梯度投影驻点范数。

    驻点度量（盒宽 ``d = hi - lo`` 归一化）::

        V = (U - lo) / d
        gV = d * gU
        ||V - clip(V - eta * gV, 0, 1)||_inf / eta

    固定分量（``d=0``）不参与；不除以当前总成本。Python 目标路径与
    C++ 包装层共享本实现（C++ 目标能力门保证无控制记忆增广）。
    """
    N = len(Bs)
    if N == 0:
        return None
    lam = np.asarray(terminal[0], dtype=np.float64).copy()
    g_u = np.zeros_like(U, dtype=np.float64)
    for k in range(N - 1, -1, -1):
        g_u[k] = stages[k][1] + Bs[k].T @ lam
        lam = stages[k][0] + As[k].T @ lam
    widths = np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64)
    if not np.isfinite(widths).all():
        return float(np.max(np.abs(g_u))) if g_u.size else None
    fixed = widths <= 0.0
    if fixed.all():
        return None
    v = np.zeros_like(U)
    gv = np.zeros_like(U)
    for j in range(U.shape[1]):
        if fixed[j]:
            continue
        v[:, j] = (U[:, j] - lo[j]) / widths[j]
        gv[:, j] = widths[j] * g_u[:, j]
    projected = np.clip(v - stationarity_step * gv, 0.0, 1.0)
    residual = v - projected
    return float(np.max(np.abs(residual)) / stationarity_step)


class ILQTSolver:
    """iLQT 求解器：后向-前向迭代主循环。"""

    def __init__(
        self,
        config: dict,
        use_analytical: bool = True,
        horizon_override: int | None = None,
        objective: PlanningObjective | None = None,
        horizon: int | None = None,
        *,
        candidate_validator: Callable[[np.ndarray, np.ndarray], str] | None = None,
        candidate_initializer: (
            Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None
        ) = None,
    ) -> None:
        """初始化求解器。

        Args:
            config: iLQT 超参数字典，包含：
                max_iter, tol, horizon, mu_min, mu_max, mu_init,
                delta_0, alpha_list, lin_eps；统一目标路径另可给出
                ``stationarity_step``（默认 1.0）与
                ``stationarity_tol``（默认继承 ``tol``）。
            use_analytical: 是否使用解析线性化（True=快速，False=有限差分）。
            horizon_override: 覆盖 config 中的 horizon 值（用于 MPC 短地平线）。
            objective: 统一规划目标；非空时求解走增广/新状态语义路径。
            horizon: 统一目标路径的控制步数 N；objective 非空时必填。
            candidate_validator: 可选执行层候选准入回调，签名
                ``(X, U) -> str``；返回空串表示通过，否则为拒绝原因。
                名义轨迹、每个前向候选与最终返回计划都经同一回调验证；
            candidate_initializer: 可选初值修复回调，签名
                ``(x0, U_init) -> U_repaired | None``。仅当名义轨迹被
                ``candidate_validator`` 拒绝时调用，用于把原控制律
                （JT/制动等）构造的初值修复为可执行序列；不得改变目标、
                预算或安全阈值。修复失败/形状不符时保持原拒绝路径。
                被拒候选不进入成本基线/计划。回调异常按真实错误传播。

        Raises:
            ValueError: objective 非空但 horizon 缺失或非法。
            TypeError: candidate_validator 非可调用对象。
        """
        if candidate_validator is not None and not callable(candidate_validator):
            raise TypeError(
                "candidate_validator 必须可调用（(X, U) -> str），实际 "
                f"{type(candidate_validator).__name__}"
            )
        self.candidate_validator = candidate_validator
        if candidate_initializer is not None and not callable(
            candidate_initializer
        ):
            raise TypeError("candidate_initializer 必须可调用")
        self.candidate_initializer = candidate_initializer
        self.max_iter = int(config["max_iter"])
        self.tol = float(config["tol"])
        self.horizon = horizon_override if horizon_override is not None else int(config["horizon"])
        self.mu_min = float(config["mu_min"])
        self.mu_max = float(config["mu_max"])
        self.mu_init = float(config["mu_init"])
        self.delta_0 = float(config["delta_0"])
        self.alpha_list = [float(a) for a in config["alpha_list"]]
        self.lin_eps = float(config["lin_eps"])
        self.use_analytical = use_analytical
        self.stationarity_step = float(config.get("stationarity_step", 1.0))
        self.stationarity_tol = float(config.get("stationarity_tol", self.tol))
        if self.stationarity_step <= 0.0:
            raise ValueError(f"stationarity_step 必须 > 0，实际 {self.stationarity_step}")

        self.objective = objective
        self.backend = "python"
        self._last_diagnostics: SolveDiagnostics | None = None
        if objective is not None:
            if horizon is None:
                raise ValueError(
                    "绑定 PlanningObjective 时必须显式给出 horizon（控制步数 N）"
                )
            if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
                raise ValueError(f"horizon 必须是整数，实际 {type(horizon).__name__}")
            if int(horizon) < 1:
                raise ValueError(f"horizon 必须 >= 1，实际 {horizon}")
            self.horizon = int(horizon)
            # 构造期只校验 horizon 参数本身；目标能力（requirements）在
            # solve 入口按实际控制序列长度校验，避免把“窗口不匹配”提前
            # 变成构造失败（失败仍显式，见 _solve_objective 入口）。

    @property
    def last_solve_diagnostics(self) -> SolveDiagnostics:
        """最近一次求解的冻结诊断；尚未求解时抛 AttributeError。"""
        if self._last_diagnostics is None:
            raise AttributeError("尚未执行 solve/solve_few_iters，没有诊断可读")
        return self._last_diagnostics

    def _linearize(self, env: RobotEnv, X: np.ndarray, U: np.ndarray,
                   ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """根据配置选择线性化方法。"""
        if self.use_analytical:
            actuator_mode = getattr(env, 'actuator_mode', 0)
            kp = getattr(env, 'kp', None)
            kd = getattr(env, 'kd', None)
            use_ff = getattr(env, 'use_feedforward', False)
            return linearize_analytical_trajectory(
                env, X, U, self.lin_eps,
                actuator_mode=actuator_mode, kp=kp, kd=kd,
                use_feedforward=use_ff,
            )
        return linearize_trajectory(env, X, U, self.lin_eps)

    def solve(
        self,
        env: RobotEnv,
        cost_fn: RunningCost,
        x0: np.ndarray,
        U_init: np.ndarray | None = None,
        limits: RobotLimits | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """运行 iLQT 优化。

        Args:
            env: MuJoCo 环境实例。
            cost_fn: 代价函数实例。
            x0: 初始臂状态，形状 (NX,)。
            U_init: 初始控制序列，形状 (N, NU)。若为 None 则用零初始化。
            limits: 真实机器人硬约束参数。None 表示不启用。

        Returns:
            (X_opt, U_opt, cost_history): 最优轨迹、最优控制、代价历史。
        """
        if self.objective is not None:
            objective_result = self._solve_objective(
                env,
                x0,
                U_init,
                limits,
                max_iter=self.max_iter,
                alpha_list=list(self.alpha_list),
                fixed_mode=False,
                use_fast_lin=False,
            )
            return objective_result[0], objective_result[1], objective_result[2]

        # 旧评分入口显式适配纪律：含 Qdu 的旧 CompositeCost 不得静默丢弃
        # 控制差分项；调用方须改用统一 PlanningObjective。
        if cost_fn is not None:
            from src.ilqt.cost import raise_if_legacy_cost_drops_control_difference

            raise_if_legacy_cost_drops_control_difference(cost_fn)

        N = self.horizon
        n_u = env.NU
        termination = "iteration_budget"
        converged = False

        if U_init is None:
            U = np.zeros((N, n_u))
        else:
            U = U_init.copy()

        X = self._rollout(env, x0, U)
        cost_old = compute_total_cost(env, cost_fn, X, U)
        cost_history: list[float] = [cost_old]

        mu = self.mu_init

        for iteration in range(self.max_iter):
            As, Bs, _fs = self._linearize(env, X, U)

            l_xs, l_us, l_xxs, l_uxs, l_uus = self._running_cost_derivatives(
                cost_fn, X, U
            )
            l_x_N, l_xx_N = cost_fn.terminal_derivatives(X[-1])

            result = self._backward_pass(
                As, Bs, l_xs, l_us, l_xxs, l_uxs, l_uus, l_x_N, l_xx_N, mu
            )

            if result is None:
                mu = min(mu * self.delta_0, self.mu_max)
                if mu >= self.mu_max:
                    termination = "regularization_failed"
                    logger.warning("正则化参数达到上限，停止迭代")
                    break
                continue

            Ks, ks = result

            X_new, U_new, cost_new, accepted = forward_pass_with_linesearch(
                env, cost_fn, X, U, Ks, ks, self.alpha_list, cost_old,
                limits=limits,
            )

            if accepted:
                X = X_new
                U = U_new
                mu = max(mu / self.delta_0, self.mu_min)

                rel_improve = abs(cost_old - cost_new) / max(abs(cost_old), 1.0)
                cost_old = cost_new
                cost_history.append(cost_old)

                logger.info(
                    f"迭代 {iteration}: 代价 = {cost_old:.6f}, "
                    f"相对改进 = {rel_improve:.2e}, mu = {mu:.2e}"
                )

                if rel_improve < self.tol:
                    logger.info(f"收敛于迭代 {iteration}")
                    converged = True
                    termination = "stationarity"
                    break
            else:
                mu = min(mu * self.delta_0, self.mu_max)
                cost_history.append(cost_old)
                logger.info(
                    f"迭代 {iteration}: 未改进, mu = {mu:.2e}"
                )
                if mu >= self.mu_max:
                    termination = "regularization_failed"
                    logger.warning("正则化参数达到上限，停止迭代")
                    break

        bounded = getattr(env, "control_range", None) is not None
        self._last_diagnostics = SolveDiagnostics(
            usable=bool(np.isfinite(X).all() and np.isfinite(U).all()),
            converged=converged,
            termination=termination,
            stationarity_kind="not_checked",
            nominal_feasible=bool(np.isfinite(X).all()),
            feasibility_scope=(
                "limits"
                if limits is not None
                else ("command_box" if bounded else "none")
            ),
            linearization="analytical" if self.use_analytical else "fd",
            candidate_cost=float(cost_history[-1]) if cost_history else None,
            candidate_accepted=bool(cost_history),
            descent_check="legacy_forward_pass",
        )
        return X, U, cost_history

    def solve_few_iters(
        self,
        env: RobotEnv,
        cost_fn: RunningCost,
        x0: np.ndarray,
        U_init: np.ndarray,
        max_iter: int = 3,
        skip_linesearch: bool = True,
        limits: RobotLimits | None = None,
        use_fast_lin: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[float], bool]:
        """运行指定次数的 iLQT 迭代（用于 MPC 实时规划）。

        Args:
            env: MuJoCo 环境实例。
            cost_fn: 代价函数实例。
            x0: 初始臂状态，形状 (NX,)。
            U_init: 初始控制序列，形状 (N, NU)。
            max_iter: 最大迭代次数。
            skip_linesearch: 是否跳过线搜索（MPC 模式默认 True）。
            limits: 真实机器人硬约束参数。None 表示不启用。
            use_fast_lin: 是否使用快速线性化（跳过 ∂h/∂q, ∂h/∂qdot）。
                ``use_analytical=False``（FD 后端）时该快捷路径自动回退
                完整有限差分，不绕过 backend 选择（Task 3.5）。

        Returns:
            (X_opt, U_opt, cost_history, success):
              success=False 表示硬约束饱和，所有迭代 forward pass 均被拒绝。
              绑定统一目标时 ``success`` 与 ``last_solve_diagnostics.usable``
              同义：只要存在有效候选就为 True（不等于 converged）。
        """
        if self.objective is not None:
            # 固定步长沿用既有 MPC 步长语义：跳过线搜索时使用 0.5 的固定
            # 步长（与 legacy forward_pass_single 一致），本任务不另改其
            # 步长算法；无效候选仍由可行基线规则拒绝。
            alphas = [0.5] if skip_linesearch else list(self.alpha_list)
            return self._solve_objective(
                env,
                x0,
                U_init,
                limits,
                max_iter=max_iter,
                alpha_list=alphas,
                fixed_mode=bool(skip_linesearch),
                use_fast_lin=bool(use_fast_lin),
            )

        # 旧评分入口显式适配纪律（同 solve）：不得静默丢弃 Qdu。
        if cost_fn is not None:
            from src.ilqt.cost import raise_if_legacy_cost_drops_control_difference

            raise_if_legacy_cost_drops_control_difference(cost_fn)

        U = U_init.copy()
        X = self._rollout(env, x0, U)
        cost_old = compute_total_cost(env, cost_fn, X, U)
        cost_history: list[float] = [cost_old]

        mu = self.mu_init
        rejection_streak: int = 0
        max_rejection_streak: int = 3
        solver_success: bool = True

        for iteration in range(max_iter):
            if use_fast_lin:
                As, Bs, _fs = self._linearize_fast(env, X, U)
            else:
                As, Bs, _fs = self._linearize(env, X, U)

            l_xs, l_us, l_xxs, l_uxs, l_uus = self._running_cost_derivatives(
                cost_fn, X, U
            )
            l_x_N, l_xx_N = cost_fn.terminal_derivatives(X[-1])

            result = self._backward_pass(
                As, Bs, l_xs, l_us, l_xxs, l_uxs, l_uus, l_x_N, l_xx_N, mu
            )

            if result is None:
                mu = min(mu * self.delta_0, self.mu_max)
                continue

            Ks, ks = result

            if skip_linesearch:
                X_new, U_new, cost_new, reject_reason = forward_pass_single(
                    env, cost_fn, X, U, Ks, ks, alpha=0.5,
                    limits=limits,
                )
                if X_new is None:
                    # 所有 alpha 被硬约束拒绝
                    rejection_streak += 1
                    mu = min(mu * self.delta_0, self.mu_max)
                    cost_history.append(cost_old)
                    logger.warning(
                        "迭代 %d: forward pass 硬约束拒绝 (%s), "
                        "rejection_streak=%d, mu=%.2e",
                        iteration, reject_reason, rejection_streak, mu,
                    )
                    if rejection_streak >= max_rejection_streak:
                        solver_success = False
                        logger.warning(
                            "迭代 %d: 连续 %d 次硬约束拒绝，求解失败",
                            iteration, rejection_streak,
                        )
                        break
                    continue
                else:
                    rejection_streak = 0

                # MPC 模式：始终接受更新，依赖重规划纠错。
                # forward_pass_single 为省一次遍历传入 skip_cost=True（返回 0.0），
                # 此处必须用真实总成本记录历史/诊断，不能保留 0 哨兵。
                if np.isfinite(X_new[-1]).all():
                    X = X_new
                    U = U_new
                    cost_new = float(compute_total_cost(env, cost_fn, X, U))
                    mu = max(mu / self.delta_0, self.mu_min)
                    cost_history.append(cost_new)
                else:
                    mu = min(mu * self.delta_0, self.mu_max)
                    cost_history.append(cost_old)
            else:
                X_new, U_new, cost_new, accepted = forward_pass_with_linesearch(
                    env, cost_fn, X, U, Ks, ks, self.alpha_list, cost_old,
                    limits=limits,
                )

                if accepted:
                    X = X_new
                    U = U_new
                    mu = max(mu / self.delta_0, self.mu_min)
                    cost_old = cost_new
                    cost_history.append(cost_old)
                    rejection_streak = 0
                else:
                    rejection_streak += 1
                    mu = min(mu * self.delta_0, self.mu_max)
                    cost_history.append(cost_old)
                    if rejection_streak >= max_rejection_streak:
                        solver_success = False
                        break
                    if mu >= self.mu_max:
                        solver_success = False
                        break

        bounded = getattr(env, "control_range", None) is not None
        self._last_diagnostics = SolveDiagnostics(
            usable=bool(solver_success),
            converged=False,
            termination="iteration_budget" if solver_success else "search_stalled",
            stationarity_kind="not_checked",
            nominal_feasible=bool(np.isfinite(X).all()),
            feasibility_scope=(
                "limits"
                if limits is not None
                else ("command_box" if bounded else "none")
            ),
            linearization="analytical" if self.use_analytical else "fd",
            candidate_cost=float(cost_history[-1]) if cost_history else None,
            candidate_accepted=bool(solver_success),
            descent_check="legacy_forward_pass",
        )
        return X, U, cost_history, solver_success

    # ── 统一目标路径：增广递推、可行基线与状态诊断 ──

    def _control_bounds(self, env: RobotEnv) -> tuple[np.ndarray, np.ndarray] | None:
        """返回按执行器绑定序的控制盒上下界；环境未暴露时返回 None。"""
        ctrl_range = getattr(env, "control_range", None)
        if ctrl_range is None:
            return None
        arr = np.asarray(ctrl_range, dtype=np.float64)
        if arr.shape != (env.NU, 2):
            raise ValueError(
                f"env.control_range 形状应为 ({env.NU}, 2)，实际 {arr.shape}"
            )
        lo = arr[:, 0].copy()
        hi = arr[:, 1].copy()
        if np.any(hi < lo):
            raise ValueError("env.control_range 存在上界小于下界的分量")
        return lo, hi

    def _trajectory_reject_reason(
        self,
        env: RobotEnv,
        X: np.ndarray,
        U: np.ndarray,
        limits: RobotLimits | None,
    ) -> str:
        """有效候选检查：轨迹有限、命令在盒内、可选硬约束。

        实例方法保留兼容，内部复用模块级
        :func:`trajectory_reject_reason`，保证 Python 与 C++ 两条公开求解
        入口对候选可行性的判定完全同源，不再维护两份实现。

        Returns:
            空串表示通过；否则为拒绝原因（仅用于诊断，不改变物理）。
        """
        return trajectory_reject_reason(env, X, U, limits)

    def _candidate_validation_reason(
        self, X: np.ndarray, U: np.ndarray
    ) -> str:
        """调用执行层候选准入回调并规范化返回值。

        未绑定回调时返回空串（保持旧行为）。回调必须返回 ``str``；返回
        非字符串视为合同违反并抛 ``TypeError``，不得把异常静默当成通过。

        Args:
            X: 候选状态轨迹，形状 (N+1, NX)。
            U: 候选控制序列，形状 (N, NU)。

        Returns:
            空串表示通过；否则为拒绝原因。
        """
        validator = self.candidate_validator
        if validator is None:
            return ""
        reason = validator(X, U)
        if not isinstance(reason, str):
            raise TypeError(
                "candidate_validator 必须返回 str，实际 "
                f"{type(reason).__name__}"
            )
        return reason


    def _audit_curvature(
        self, problem: Any, contract: str
    ) -> tuple[list[tuple], tuple[np.ndarray, np.ndarray], int, float]:
        """按曲率合同认证局部二次模型并处理舍入级负曲率。

        ``psd_local_model`` 声明下检查联合阶段块
        ``[[lxx, lux.T], [lux, luu]]`` 与终端 Hessian；容差
        ``1e-12 * max(1, ||H||_2)``。舍入级负特征值投影到零并记录修正；
        显著负值抛 ``ValueError``（不把非法负曲率带进后向递推）。
        ``general_symmetric`` 路径不裁剪合法负曲率。
        """
        stages = list(problem.stage_derivatives)
        terminal = problem.terminal_derivatives
        if contract == "general_symmetric":
            return stages, terminal, 0, 0.0
        corrections = 0
        norm_max = 0.0
        audited: list[tuple] = []
        for k, stage in enumerate(stages):
            lz, lu, lzz, luz, luu = stage
            nz = lzz.shape[0]
            nu = luu.shape[0]
            joint = np.zeros((nz + nu, nz + nu), dtype=np.float64)
            joint[:nz, :nz] = lzz
            joint[:nz, nz:] = luz.T
            joint[nz:, :nz] = luz
            joint[nz:, nz:] = luu
            joint = 0.5 * (joint + joint.T)
            eig, vec = np.linalg.eigh(joint)
            tol = 1e-12 * max(1.0, float(np.max(np.abs(eig))) if eig.size else 1.0)
            if eig.size and float(eig[0]) < -tol:
                raise ValueError(
                    "psd_local_model 声明下局部二次模型非 PSD："
                    f"k={k} 联合块 min eig={float(eig[0]):.3e} < -{tol:.3e}"
                )
            if eig.size and float(eig[0]) < 0.0:
                projected = (vec * np.clip(eig, 0.0, None)) @ vec.T
                projected = 0.5 * (projected + projected.T)
                diff = projected - joint
                norm_max = max(norm_max, float(np.linalg.norm(diff, 2)))
                corrections += 1
                lzz = projected[:nz, :nz].copy()
                luz = projected[nz:, :nz].copy()
                luu = projected[nz:, nz:].copy()
            audited.append((np.asarray(lz).copy(), np.asarray(lu).copy(), lzz, luz, luu))
        terminal_lx, terminal_lxx = terminal
        term = 0.5 * (np.asarray(terminal_lxx, dtype=np.float64) + np.asarray(terminal_lxx, dtype=np.float64).T)
        eig, vec = np.linalg.eigh(term)
        tol = 1e-12 * max(1.0, float(np.max(np.abs(eig))) if eig.size else 1.0)
        if eig.size and float(eig[0]) < -tol:
            raise ValueError(
                "psd_local_model 声明下终端 Hessian 非 PSD："
                f"min eig={float(eig[0]):.3e} < -{tol:.3e}"
            )
        if eig.size and float(eig[0]) < 0.0:
            projected = (vec * np.clip(eig, 0.0, None)) @ vec.T
            projected = 0.5 * (projected + projected.T)
            norm_max = max(norm_max, float(np.linalg.norm(projected - term, 2)))
            corrections += 1
            term = projected
        return (
            audited,
            (np.asarray(terminal_lx).copy(), term),
            corrections,
            norm_max,
        )

    def _backward_pass_objective(
        self,
        As: list[np.ndarray],
        Bs: list[np.ndarray],
        stages: list[tuple],
        terminal: tuple[np.ndarray, np.ndarray],
        mu: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """统一目标后向递推：每步 ``Q_uu + mu I`` 先 Cholesky。

        失败返回 None，由调用方增大 mu 后**重做整趟后向**（正则化重试
        不消耗优化迭代）。该递推等价于局部正则化二次子问题
        ``min_delta 0.5 delta^T H delta + g^T delta + mu/2 ||delta_u||^2``，
        代价下降判断始终使用原目标计值。
        """
        if not np.isfinite(mu) or mu <= 0.0:
            raise ValueError(f"正则化参数 mu 必须严格 > 0，实际 {mu}")
        N = len(As)
        if N == 0:
            return [], []
        n_u = Bs[0].shape[1]
        reg = mu * np.eye(n_u)
        Ks: list[np.ndarray] = []
        ks: list[np.ndarray] = []
        V_x = np.asarray(terminal[0], dtype=np.float64).copy()
        V_xx = np.asarray(terminal[1], dtype=np.float64).copy()
        for k in range(N - 1, -1, -1):
            l_x, l_u, l_xx, l_ux, l_uu = stages[k]
            A = As[k]
            B = Bs[k]
            A_T = A.T
            B_T = B.T
            Q_x = l_x + A_T @ V_x
            Q_u = l_u + B_T @ V_x
            Q_xx = l_xx + A_T @ V_xx @ A
            Q_ux = l_ux + B_T @ V_xx @ A
            Q_uu = l_uu + B_T @ V_xx @ B
            Q_uu_reg = Q_uu + reg
            try:
                chol = np.linalg.cholesky(Q_uu_reg)
            except np.linalg.LinAlgError:
                return None
            eye = np.eye(n_u)
            chol_inv = np.linalg.solve(chol, eye)
            Q_uu_inv = chol_inv.T @ chol_inv
            K = -Q_uu_inv @ Q_ux
            k_vec = -Q_uu_inv @ Q_u
            Ks.insert(0, K)
            ks.insert(0, k_vec)
            Q_ux_T = Q_ux.T
            V_x = Q_x - Q_ux_T @ Q_uu_inv @ Q_u
            V_xx = Q_xx - Q_ux_T @ Q_uu_inv @ Q_ux
            V_xx = 0.5 * (V_xx + V_xx.T)
        return Ks, ks

    def _reduced_gradient_norm(
        self,
        problem: Any,
        stages: list[tuple],
        terminal: tuple[np.ndarray, np.ndarray],
        U: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> float | None:
        """一次一阶伴随递推计算整条控制序列的约化梯度投影驻点范数。

        实例方法保留兼容，内部复用模块级
        :func:`reduced_gradient_norm`（不除以总成本；固定分量不参与），
        与 C++ 包装目标状态机使用同一判据。
        """
        return reduced_gradient_norm(
            problem.As,
            problem.Bs,
            stages,
            terminal,
            U,
            lo,
            hi,
            self.stationarity_step,
        )

    def _forward_objective(
        self,
        env: RobotEnv,
        problem: Any,
        X_nom: np.ndarray,
        U_nom: np.ndarray,
        Ks: list[np.ndarray],
        ks: list[np.ndarray],
        alpha_list: list[float],
        limits: RobotLimits | None,
        lo: np.ndarray,
        hi: np.ndarray,
        baseline: float | None,
        *,
        accept_any_valid: bool = False,
    ) -> dict[str, Any]:
        """统一目标前向传递：增广记忆反馈 + 真实目标计值 + 有效候选筛选。

        Args:
            env: 规划环境。
            problem: ``objective.prepare`` 返回的求解问题。
            X_nom: 名义状态轨迹。
            U_nom: 名义控制序列。
            Ks: 各步反馈增益。
            ks: 各步前馈项。
            alpha_list: 线搜索步长候选。
            limits: 机器人限位（可选）。
            lo: 控制下界。
            hi: 控制上界。
            baseline: 当前有效成本基线；None 表示尚未建立。
            accept_any_valid: 为 True 时（固定步长/fixed 模式），第一个有效
                候选直接返回而不再比较成本；固定步长语义允许候选成本高于
                基线，由调用方决定是否接受并记录真实成本。

        Returns:
            候选字典（``X``/``U``/``cost``/``alpha``/``clipped``/``valid``/
            ``reason``）；无有效候选时 ``X``/``U`` 为 None、``cost`` 为 inf。
        """
        nx = problem.physical_nx
        augmented = bool(problem.control_memory_enabled)
        p_nom = problem.Z[:, nx:] if augmented else None
        nu = U_nom.shape[1]
        N = U_nom.shape[0]
        n_q = env.NQ
        dt = env.dt
        actuator_mode = getattr(env, "actuator_mode", 0)
        margin = limits.forward_pass_margin if limits is not None else 1.0
        fp_q_tol = limits.forward_pass_q_tol_rad if limits is not None else 0.0
        alphas = list(alpha_list)
        if limits is not None:
            for candidate_alpha in limits.alpha_fallback:
                if candidate_alpha not in alphas:
                    alphas.append(float(candidate_alpha))
        objective = self.objective
        if objective is None:
            raise RuntimeError("目标求解路径缺少 PlanningObjective 绑定")
        best: dict[str, Any] | None = None
        last_reason = "no_candidate"
        clipped_total = 0
        for alpha in alphas:
            X_new = np.zeros_like(X_nom)
            U_new = np.zeros_like(U_nom)
            X_new[0] = X_nom[0].copy()
            p_prev = np.zeros(nu) if augmented else None
            qdot_hist: deque = deque(
                maxlen=(limits.qddot_window_size + 1) if limits is not None else 6
            )
            if limits is not None:
                build_qdot_history(qdot_hist, X_new[0][n_q:], limits.qddot_window_size)
            clipped = 0
            valid = True
            reason = ""
            for k in range(N):
                if augmented:
                    assert p_prev is not None and p_nom is not None
                    dz = np.concatenate([X_new[k] - X_nom[k], p_prev - p_nom[k]])
                else:
                    dz = X_new[k] - X_nom[k]
                du = alpha * ks[k] + Ks[k] @ dz
                u_raw = U_nom[k] + du
                u = np.clip(u_raw, lo, hi)
                if np.any(u != u_raw):
                    clipped += 1
                U_new[k] = u
                X_new[k + 1] = env.step_from_state(X_new[k], u)
                if not np.all(np.isfinite(X_new[k + 1])):
                    valid = False
                    reason = f"nonfinite state at k={k}"
                    break
                if limits is not None:
                    build_qdot_history(qdot_hist, X_new[k + 1][n_q:], limits.qddot_window_size)
                    ok, reason = check_step_feasibility(
                        X_new[k],
                        X_new[k + 1],
                        u,
                        limits,
                        dt,
                        step=k,
                        margin=margin,
                        skip_qdot="braking",
                        skip_qddot=False,
                        qdot_history=qdot_hist,
                        fp_q_tol=fp_q_tol,
                        actuator_mode=actuator_mode,
                    )
                    if not ok:
                        valid = False
                        reason = reason or "limits_rejected"
                        break
                if augmented:
                    p_prev = u.copy()
            clipped_total += clipped
            if not valid:
                last_reason = reason
                continue
            execution_reason = self._candidate_validation_reason(X_new, U_new)
            if execution_reason:
                # 执行层准入拒绝的候选不得进入真实成本计算，也不得成为
                # 有效基线；记录原因供诊断与后续 alpha 继续尝试。
                last_reason = f"candidate_rejected: {execution_reason}"
                continue
            try:
                cost = float(objective.evaluate(X_new, U_new))
            except ValueError as exc:  # 目标合同拒绝该轨迹：按无效候选处理
                last_reason = f"objective_rejected: {exc}"
                continue
            if not np.isfinite(cost):
                last_reason = "nonfinite_cost"
                continue
            candidate = {
                "X": X_new,
                "U": U_new,
                "cost": cost,
                "alpha": alpha,
                "clipped": clipped_total,
                "valid": True,
                "reason": "",
            }
            if best is None or cost < float(best["cost"]):
                best = candidate
            if accept_any_valid:
                # 固定步长语义：有效候选即返回（成本可高于基线），
                # 保持与 C++ fixed 路径一致的可接受性定义。
                return candidate
            if baseline is None or cost < baseline:
                return candidate
        if best is not None:
            return best
        return {
            "X": None,
            "U": None,
            "cost": float("inf"),
            "alpha": None,
            "clipped": clipped_total,
            "valid": False,
            "reason": last_reason,
        }

    def _solve_objective(
        self,
        env: RobotEnv,
        x0: np.ndarray,
        U_init: np.ndarray | None,
        limits: RobotLimits | None,
        *,
        max_iter: int,
        alpha_list: list[float],
        fixed_mode: bool,
        use_fast_lin: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[float], bool]:
        """统一目标路径的公共求解循环（solve / solve_few_iters 共享）。"""
        objective = self.objective
        if objective is None:  # pragma: no cover - 调用方已保证
            raise RuntimeError("未绑定 PlanningObjective")
        self._last_diagnostics = None
        N = self.horizon
        requirements = objective.requirements(N)
        bounds = self._control_bounds(env)
        if bounds is None:
            lo = np.full(env.NU, -np.inf, dtype=np.float64)
            hi = np.full(env.NU, np.inf, dtype=np.float64)
        else:
            lo, hi = bounds

        if U_init is None:
            U = np.zeros((N, env.NU), dtype=np.float64)
        else:
            U = np.array(U_init, dtype=np.float64, copy=True)
            if U.shape != (N, env.NU):
                raise ValueError(
                    f"U_init 形状应为 ({N}, {env.NU})，实际 {U.shape}"
                )
        if bounds is not None:
            U = np.clip(U, lo, hi)
        X = self._rollout(env, x0, U)
        nominal_reason = self._trajectory_reject_reason(env, X, U, limits)
        # 执行层候选准入（例如执行用严格制动检查）同样作用于名义轨迹：
        # 名义轨迹不可执行时不得建立可行成本基线，也不能宣称 nominal_feasible。
        nominal_execution_reason = self._candidate_validation_reason(X, U)
        if nominal_execution_reason and self.candidate_initializer is not None:
            # 现有初值（JT/热启动）被执行层准入拒绝时，允许用原控制律
            # （制动/位置保持）生成可行初始猜测；不改变目标、预算或阈值。
            repaired = self.candidate_initializer(x0, U)
            if repaired is not None:
                repaired_arr = np.array(repaired, dtype=np.float64, copy=True)
                if repaired_arr.shape == (N, env.NU):
                    U = (
                        np.clip(repaired_arr, lo, hi)
                        if bounds is not None
                        else repaired_arr
                    )
                    X = self._rollout(env, x0, U)
                    nominal_reason = self._trajectory_reject_reason(
                        env, X, U, limits
                    )
                    nominal_execution_reason = self._candidate_validation_reason(
                        X, U
                    )
        if nominal_execution_reason:
            nominal_reason = (
                f"{nominal_reason}; {nominal_execution_reason}"
                if nominal_reason
                else nominal_execution_reason
            )
        nominal_feasible = nominal_reason == ""
        # R1-S05：被拒绝的名义轨迹不进入优化历史，也不对“仅可行域”目标
        # 强制计值（evaluate 可能因边界/不可行语义抛错，从而伪造失败）。
        # 拒绝原因单独进入诊断；cost_history 只记录接受过的基线与候选。
        if nominal_feasible:
            try:
                cost0 = float(objective.evaluate(X, U))
            except ValueError:
                cost0 = float("inf")
            cost_history: list[float] = [cost0]
        else:
            cost0 = float("inf")
            cost_history = []
        baseline: float | None = cost0 if (nominal_feasible and np.isfinite(cost0)) else None
        plan_X: np.ndarray | None = X.copy() if baseline is not None else None
        plan_U: np.ndarray | None = U.copy() if baseline is not None else None
        plan_cost = baseline

        mu = self.mu_init
        if mu <= 0.0:
            raise ValueError(f"mu_init 必须严格 > 0，实际 {mu}")
        if not np.isfinite(self.mu_min) or self.mu_min <= 0.0:
            raise ValueError(f"mu_min 必须有限且严格 > 0，实际 {self.mu_min}")
        if not np.isfinite(self.mu_max) or self.mu_max <= 0.0:
            raise ValueError(f"mu_max 必须有限且严格 > 0，实际 {self.mu_max}")
        streak = 0
        termination = "iteration_budget"
        converged = False
        stationarity_norm: float | None = None
        stationarity_kind = "not_checked"
        regularization_retries = 0
        curvature_corrections = 0
        curvature_norm_max = 0.0
        clipped_steps = 0
        last_candidate_cost: float | None = None
        last_candidate_accepted: bool | None = None
        descent_check = "none"
        acceptance_reason: str | None = None
        full_fd_required = bool(getattr(requirements, "needs_full_fd", False))
        if full_fd_required:
            # 目标要求完整有限差分（例如控制差分/加速度转移项）：内部必须
            # 忽略 use_analytical 与 use_fast_lin 的快捷路径，否则近似线性化
            # 会绕过 approved 的数值合同（M3）。
            def linearizer(
                env: RobotEnv, X: np.ndarray, U: np.ndarray
            ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
                """完整有限差分线性化（不依赖解析前缀布局假设）。"""
                return linearize_trajectory(env, X, U, self.lin_eps)

            linearization_kind = "fd"
        elif self.use_analytical and use_fast_lin:
            linearizer = self._linearize_fast
            linearization_kind = "fast"
        else:
            linearizer = self._linearize
            linearization_kind = "analytical" if self.use_analytical else "fd"
        model_kind = (
            "projected_gradient" if linearization_kind == "fd" else "model_stationary"
        )

        for iteration in range(max_iter):
            As, Bs, _fs = linearizer(env, X, U)
            problem = objective.prepare(X, U, As, Bs)
            # 增广问题使用 problem 的等价动力学（Abar/Bbar），
            # 不能用 prepare 前的物理 A/B（维度与反馈结构都不同）。
            sol_As = list(problem.As)
            sol_Bs = list(problem.Bs)
            stages, terminal, corrections, correction_norm = self._audit_curvature(
                problem, requirements.curvature_contract
            )
            curvature_corrections += corrections
            curvature_norm_max = max(curvature_norm_max, correction_norm)

            norm = self._reduced_gradient_norm(problem, stages, terminal, U, lo, hi)
            # 驻点判据只在存在有效基线时成立：不可行 nominal 轨迹上的
            # “小梯度”不能替代可行性，否则会误报 converged=True。
            if norm is not None and baseline is not None:
                stationarity_norm = norm
                stationarity_kind = model_kind
                if norm <= self.stationarity_tol:
                    converged = model_kind == "projected_gradient"
                    # 近似模型的小梯度只能声明 model_stationary，不能宣称完整
                    # 目标收敛（任务合同状态表）。
                    termination = (
                        "stationarity" if converged else "model_stationary"
                    )
                    logger.info(
                        "迭代 %d: 投影驻点范数 %.3e <= %.3e，停止",
                        iteration, norm, self.stationarity_tol,
                    )
                    break

            result = None
            while True:
                result = self._backward_pass_objective(
                    sol_As, sol_Bs, stages, terminal, mu
                )
                if result is not None:
                    break
                regularization_retries += 1
                mu = min(mu * self.delta_0, self.mu_max)
                if mu >= self.mu_max:
                    termination = "regularization_failed"
                    logger.warning("正则化参数达到上限，停止迭代")
                    break
            if result is None:
                break
            Ks, ks = result

            candidate = self._forward_objective(
                env,
                problem,
                X,
                U,
                Ks,
                ks,
                alpha_list,
                limits,
                lo,
                hi,
                baseline,
                accept_any_valid=bool(fixed_mode),
            )
            clipped_steps += int(candidate["clipped"])
            if not candidate["valid"]:
                last_candidate_cost = None
                last_candidate_accepted = False
                # R3-M1：无效候选未做真实成本比较，不能沿用上一轮接受时
                # 的 descent_check；与 C++ 包装保持同一诊断语义。
                descent_check = "none"
                streak += 1
                logger.info(
                    "迭代 %d: 前向候选无效 (%s), streak=%d",
                    iteration, candidate["reason"], streak,
                )
                mu = min(mu * self.delta_0, self.mu_max)
                if streak >= 3:
                    # 区分"状态约束挡住全部候选"与一般搜索停滞：
                    # 一阶驻点范数仍显著非零时记录 constraint_stalled。
                    if (
                        stationarity_norm is not None
                        and stationarity_norm > self.stationarity_tol
                    ):
                        termination = "constraint_stalled"
                    else:
                        termination = "search_stalled"
                    break
                if mu >= self.mu_max:
                    termination = "regularization_failed"
                    break
                cost_history.append(baseline if baseline is not None else cost0)
                continue

            candidate_cost = float(candidate["cost"])
            last_candidate_cost = candidate_cost
            if baseline is None:
                accepted = True
                reason = "feasibility_initialization"
                descent_check = "feasibility_initialization"
            elif fixed_mode:
                # 固定步长（MPC）语义：有效性优先于成本下降，保持最后接受
                # 的有效候选；真实成本仍逐次记录，不伪造下降。
                accepted = True
                reason = "fixed_step"
                descent_check = "fixed_step"
            elif candidate_cost < baseline:
                accepted = True
                reason = "descent"
                descent_check = "strict_descent"
            else:
                accepted = False
                reason = "no_descent"
                descent_check = "no_descent"
            last_candidate_accepted = accepted
            if accepted:
                acceptance_reason = reason
                X = candidate["X"]
                U = candidate["U"]
                baseline = candidate_cost
                plan_X = X.copy()
                plan_U = U.copy()
                plan_cost = candidate_cost
                mu = max(mu / self.delta_0, self.mu_min)
                streak = 0
                cost_history.append(candidate_cost)
                logger.info(
                    "迭代 %d: 接受候选 cost=%.6f reason=%s mu=%.2e",
                    iteration, candidate_cost, reason, mu,
                )
            else:
                streak += 1
                logger.info(
                    "迭代 %d: 候选未下降 cost=%.6f baseline=%.6f, mu=%.2e",
                    iteration, candidate_cost, baseline, mu,
                )
                mu = min(mu * self.delta_0, self.mu_max)
                if baseline is not None:
                    cost_history.append(baseline)
                else:
                    cost_history.append(candidate_cost)
                if streak >= 3:
                    termination = "search_stalled"
                    break
                if mu >= self.mu_max:
                    termination = "regularization_failed"
                    break

        # 最终返回计划必须再经同一执行层准入：即使历史候选曾被接受，
        # 也以最终计划的实际 X/U 复核一次（拒绝时不得返回 usable=True）。
        final_execution_reason: str | None = None
        if plan_X is not None and plan_U is not None:
            final_execution_reason = self._candidate_validation_reason(
                plan_X, plan_U
            )
            if final_execution_reason:
                plan_X = None
                plan_U = None
                plan_cost = None
                last_candidate_accepted = False
                descent_check = "none"
                acceptance_reason = (
                    f"final_validation_failed: {final_execution_reason}"
                )

        usable = plan_X is not None and plan_cost is not None and np.isfinite(plan_cost)
        if not usable:
            # 从未建立可用计划的公开主终止必须忠实表达该事实；内部搜索/
            # 正则化失败原因不覆盖可用性分类（Task 2 状态表），但记入
            # acceptance_reason 供诊断追溯。
            rejection_reason = (
                final_execution_reason
                or nominal_execution_reason
                or None
            )
            if rejection_reason and acceptance_reason is None:
                acceptance_reason = f"rejected: {rejection_reason}"
            acceptance_reason = acceptance_reason or termination
            termination = "no_usable_candidate"
        X_ret = plan_X if plan_X is not None else X
        U_ret = plan_U if plan_U is not None else U
        if limits is not None:
            scope = "limits"
        elif bounds is not None:
            scope = "command_box"
        else:
            scope = "none"
        self._last_diagnostics = SolveDiagnostics(
            usable=bool(usable),
            converged=bool(converged),
            termination=termination,
            stationarity_kind=stationarity_kind,
            projected_gradient_norm=stationarity_norm,
            nominal_feasible=bool(nominal_feasible),
            feasibility_scope=scope,
            clipped_steps=clipped_steps,
            regularization_retries=regularization_retries,
            curvature_corrections=curvature_corrections,
            curvature_correction_norm_max=curvature_norm_max,
            backend=self.backend,
            linearization=linearization_kind,
            candidate_cost=(
                last_candidate_cost
                if last_candidate_cost is not None
                else (float(plan_cost) if plan_cost is not None else None)
            ),
            candidate_accepted=last_candidate_accepted,
            descent_check=descent_check,
            acceptance_reason=acceptance_reason,
        )
        return X_ret, U_ret, [float(c) for c in cost_history], bool(usable)

    def _rollout(
        self, env: RobotEnv, x0: np.ndarray, U: np.ndarray
    ) -> np.ndarray:
        """前向仿真获取轨迹（规划期间禁用球拍碰撞，避免干扰球轨迹）。"""
        has_collision_ctrl = hasattr(env, "set_arm_collision")
        if has_collision_ctrl:
            env.set_arm_collision(False)
        N = len(U)
        X = np.zeros((N + 1, env.NX))
        env.set_arm_state(x0)
        X[0] = x0.copy()
        for k in range(N):
            X[k + 1] = env.step_from_state(X[k], U[k])
        if has_collision_ctrl:
            env.set_arm_collision(True)
        return X

    def _running_cost_derivatives(
        self, cost_fn: RunningCost, X: np.ndarray, U: np.ndarray
    ) -> tuple[list, list, list, list, list]:
        """计算所有时间步的运行代价导数。"""
        N = len(U)
        l_xs, l_us, l_xxs, l_uxs, l_uus = [], [], [], [], []
        for k in range(N):
            if k > 0 and isinstance(cost_fn, SmoothnessMixin):
                cost_fn.set_u_prev(U[k - 1])
            lx, lu, lxx, lux, luu = cost_fn.running_derivatives(X[k], U[k], k)
            # 必须复制：CompositeCost（Flyweight 模式）返回持久引用，
            # 不复制会导致列表中所有元素指向同一数组（aliasing）
            l_xs.append(lx.copy())
            l_us.append(lu.copy())
            l_xxs.append(lxx.copy())
            l_uxs.append(lux.copy())
            l_uus.append(luu.copy())
        return l_xs, l_us, l_xxs, l_uxs, l_uus

    def _linearize_fast(
        self, env: RobotEnv, X: np.ndarray, U: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """快速线性化（仅 M^{-1}，跳过 ∂h/∂q, ∂h/∂qdot 有限差分）。

        后端选择保护（Task 3.5）：``use_analytical=False``（FD 后端，
        R1D 等非前缀布局环境的既定选择）时**回退完整有限差分**，
        确保任何 solve 路径（含 ``solve_few_iters(use_fast_lin=True)``
        快捷路径）都不会绕过 backend 选择去计算基于前缀布局假设的
        解析近似 A/B。
        """
        if not self.use_analytical:
            return self._linearize(env, X, U)
        from src.dynamics.linearize import linearize_fast_trajectory
        actuator_mode = getattr(env, 'actuator_mode', 0)
        kp = getattr(env, 'kp', None)
        kd = getattr(env, 'kd', None)
        return linearize_fast_trajectory(
            env, X, U, actuator_mode=actuator_mode, kp=kp, kd=kd,
        )

    def _backward_pass(
        self,
        As: list[np.ndarray],
        Bs: list[np.ndarray],
        l_xs: list[np.ndarray],
        l_us: list[np.ndarray],
        l_xxs: list[np.ndarray],
        l_uxs: list[np.ndarray],
        l_uus: list[np.ndarray],
        l_x_N: np.ndarray,
        l_xx_N: np.ndarray,
        mu: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """后向传递：计算增益矩阵 K_k, k_k。

        使用 np.linalg.solve 替代 Cholesky 分解求逆，减少开销。

        Args:
            As, Bs: 动力学线性化矩阵列表。
            l_xs, l_us, ...: 运行代价导数列表。
            l_x_N, l_xx_N: 终端代价导数。
            mu: 正则化参数。

        Returns:
            (Ks, ks) 增益列表，或 None（若正则化失败）。
        """
        N = len(As)
        n_u = Bs[0].shape[1]
        reg = mu * np.eye(n_u)

        Ks: list[np.ndarray] = []
        ks: list[np.ndarray] = []

        V_x = l_x_N.copy()
        V_xx = l_xx_N.copy()

        for k in range(N - 1, -1, -1):
            A_T = As[k].T
            B_T = Bs[k].T

            Q_x = l_xs[k] + A_T @ V_x
            Q_u = l_us[k] + B_T @ V_x
            Q_xx = l_xxs[k] + A_T @ V_xx @ As[k]
            Q_ux = l_uxs[k] + B_T @ V_xx @ As[k]
            Q_uu = l_uus[k] + B_T @ V_xx @ Bs[k]

            Q_uu_reg = Q_uu + reg

            try:
                # solve(Q_uu_reg, I) 等价于 Q_uu_reg^{-1}，但数值更稳定
                Q_uu_inv = np.linalg.solve(Q_uu_reg, np.eye(n_u))
            except np.linalg.LinAlgError:
                return None

            K_k = -Q_uu_inv @ Q_ux
            k_k = -Q_uu_inv @ Q_u

            Ks.insert(0, K_k)
            ks.insert(0, k_k)

            Q_ux_T = Q_ux.T
            V_x = Q_x - Q_ux_T @ Q_uu_inv @ Q_u
            V_xx = Q_xx - Q_ux_T @ Q_uu_inv @ Q_ux
            V_xx = 0.5 * (V_xx + V_xx.T)

        return Ks, ks


# 旧 C++ 内核硬编码维数（src/cpp/types.h kNQ/kNX/kNU），兼容性判定的依据
_CPP_KERNEL_NQ = 6
_CPP_KERNEL_NX = 12
_CPP_KERNEL_NU = 6

# 缺省 iLQT 超参数（build_solver 无 config 时使用，与旧版本逐值一致）
_DEFAULT_SOLVER_CONFIG: dict[str, Any] = {
    "max_iter": 10,
    "tol": 1e-4,
    "horizon": 60,
    "mu_min": 1e-6,
    "mu_max": 1e10,
    "mu_init": 0.01,
    "delta_0": 1.6,
    "alpha_list": [1.0, 0.5, 0.25, 0.1, 0.05, 0.01],
    "lin_eps": 1e-6,
}


def is_cpp_kernel_compatible(env: RobotEnv) -> bool:
    """判定环境是否满足旧六维 C++ 内核的全部布局假设。

    C++ 内核（``src/cpp/*``，kNQ=6/kNX=12/kNU=6 硬编码）假设：
    1. 受控臂维数恰为 n=6（NX=12/NU=6）——**维数是必要条件而非充分条件**；
    2. Python 入口直接消费 RM65 专属属性 ``init_q_left`` 与
       ``_torque_ctrlrange``（缺失即运行期崩溃，见
       ``src/cpp/solver_cpp.py::_linearize_cpp/_forward_pass_cpp``）；
    3. 臂的 qpos/qvel/执行器地址为**前缀布局**（qpos[0:6]/qvel[0:6]/
       ctrl[0:6]）——六维但地址重排（如 free joint 前置或执行器乱序的
       绑定环境）同样会落入错误的内存布局，必须拒绝。

    带 ``binding`` 属性的环境（``BoundRobotEnv`` 族）按绑定地址显式核对
    前缀；旧 RM65 环境（RM65Env/PlanningEnv，无 binding 属性）按属性
    组合判定。本谓词是 build_solver 的 backend 判定规则，也被
    ``src/cpp/solver_cpp.py`` 的 Python 入口能力拒绝复用（Task 3.5）。

    Args:
        env: 待判定的机器人环境。

    Returns:
        True 表示环境可安全进入旧六维 C++ 内核。
    """
    if env.NQ != _CPP_KERNEL_NQ or env.NX != _CPP_KERNEL_NX or env.NU != _CPP_KERNEL_NU:
        return False
    # 条件 2：C++ Python 入口直接消费的 RM65 专属属性
    if not hasattr(env, "init_q_left") or not hasattr(env, "_torque_ctrlrange"):
        return False
    # 条件 3：绑定环境必须为前缀地址布局
    binding = getattr(env, "binding", None)
    if binding is not None:
        prefix = np.arange(_CPP_KERNEL_NQ)
        if not (
            np.array_equal(np.asarray(binding.qpos_indices), prefix)
            and np.array_equal(np.asarray(binding.qvel_indices), prefix)
            and np.array_equal(np.asarray(binding.actuator_ids), prefix)
        ):
            return False
    return True


def build_solver(
    *,
    env: RobotEnv | None = None,
    backend: Literal["auto", "python", "cpp"] = "auto",
    config: dict[str, Any] | None = None,
    objective: PlanningObjective | None = None,
    horizon: int | None = None,
    candidate_validator: Callable[[np.ndarray, np.ndarray], str] | None = None,
    candidate_initializer: (
        Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None
    ) = None,
) -> Any:
    """构建 ILQTSolver（带后端选择与统一目标能力判定）。

    纯 ILQTSolver 工厂函数，零真机依赖，自然属于 ``src.ilqt``。
    ``src/real/runner_factory.py`` 重导出本函数以保持真机入口与测试零改动。

    Backend 判定规则（Task 2 扩展后语义）：
    - 统一目标（``objective`` 非空）必须显式给出 ``horizon``；目标能力由
      ``objective.requirements(horizon)`` 判定。声明需要控制记忆增广
      （``needs_control_augmentation``）、完整 FD（``needs_full_fd``）或
      一般对称曲率（``curvature_contract='general_symmetric'``）的目标
      **整次走 Python**，显式 ``backend='cpp'`` 时在任何 C++ 内核/扩展
      导入之前拒绝，禁止静默丢弃目标能力。
    - ``backend='python'``：恒返回纯 Python ``ILQTSolver``。兼容环境
      （六维前缀布局 RM65 族）沿用旧 Python 缺省 ``use_analytical=True``；
      非兼容环境（R1D n=7、六维地址重排等）或 ``needs_full_fd`` 目标
      强制 ``use_analytical=False``（Python FD）。
    - ``backend='cpp'``：显式要求 C++ 后端。环境不兼容旧六维内核时
      ``ValueError``（判定先于导入尝试，与机器上是否装有扩展无关）；
      目标能力不足时同样在任何内核调用前 ``ValueError``；
      入口不可导入或扩展不可用（未编译/ABI 不匹配）时同样 ``ValueError``，
      不静默回退。
    - ``backend='auto'``（缺省）：
      - ``env=None`` 且无目标：与旧版零参行为逐字一致（入口可导入 →
        C++ 类，否则 Python 类）；
      - 兼容环境且目标可进 C++：同旧偏好（入口可导入 → C++ 类，
        否则 Python）；
      - 非兼容环境：**强制 Python FD**；目标能力不足：**整次 Python**，
        即使机器上装有可用扩展也不把增广/一般曲率/完整 FD 目标送进旧内核。

    Args:
        env: 目标规划环境；None 表示沿用旧零参缺省行为。
        backend: 'auto' | 'python' | 'cpp'。
        config: iLQT 超参数字典；在缺省值上做按键覆盖（浅合并）。
        objective: 统一规划目标（PlanningObjective 合同）；None 表示旧
            RunningCost 语义。
        horizon: 控制步数 N；objective 非空时必填，用于
            ``objective.requirements(horizon)``。
        candidate_validator: 可选执行层候选准入回调 ``(X, U) -> str``；
            空串通过。Python/C++ 两条目标求解入口都必须对名义轨迹、
            每个前向候选与最终返回计划调用同一回调；固定步长模式也
            不绕过。回调不得改变规划环境状态（调用方负责隔离/恢复）。

    Returns:
        ILQTSolver 实例（C++ 或 Python 实现，二者接口一致）。

    Raises:
        ValueError: backend 非法；objective 非空但 horizon 缺失/非整数/小于 1；
            显式 cpp 但环境不兼容、目标能力不足或扩展不可用。
    """
    if backend not in ("auto", "python", "cpp"):
        raise ValueError(
            f"未知 backend={backend!r}（支持 'auto' / 'python' / 'cpp'）"
        )
    cfg: dict[str, Any] = {
        **_DEFAULT_SOLVER_CONFIG,
        **(config if config is not None else {}),
    }
    compatible = True if env is None else is_cpp_kernel_compatible(env)

    requirements = None
    if objective is not None:
        if horizon is None:
            raise ValueError(
                "绑定 PlanningObjective 时必须显式给出 horizon（控制步数 N）"
            )
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
            raise ValueError(f"horizon 必须是整数，实际 {type(horizon).__name__}")
        if int(horizon) < 1:
            raise ValueError(f"horizon 必须 >= 1，实际 {horizon}")
        horizon = int(horizon)

    cached_requirements: list[Any] = []

    def _requirements() -> Any:
        """按绑定的 horizon 延迟计算目标能力（仅 C++ 分支需要）。"""
        assert objective is not None
        assert horizon is not None
        if not cached_requirements:
            cached_requirements.append(objective.requirements(int(horizon)))
        return cached_requirements[0]

    def _objective_cpp_supported() -> bool:
        """目标能力是否允许进入旧 C++ 局部内核（无增广/无完整 FD/PSD 局部）。"""
        requirements = _requirements()
        return bool(
            requirements.supports_cpp
            and not requirements.needs_control_augmentation
            and not requirements.needs_full_fd
        )

    def _python_solver() -> Any:
        use_analytical = compatible
        if objective is not None:
            # 能力按 horizon 聚合：未激活的转移惩罚（如全零离散加速度）
            # 不得强制 full-FD，也不得改变后端选择。
            needs_full_fd = bool(_requirements().needs_full_fd)
            if needs_full_fd:
                use_analytical = False
        # 合成/假环境（无真实 MuJoCo model）无法解析线性化：Python FD 兜底。
        if env is not None and not hasattr(getattr(env, "model", None), "nv"):
            use_analytical = False
        return ILQTSolver(
            cfg,
            use_analytical=use_analytical,
            horizon_override=(horizon if objective is None else None),
            objective=objective,
            horizon=horizon,
            candidate_validator=candidate_validator,
            candidate_initializer=candidate_initializer,
        )

    def _cpp_solver() -> Any:
        return CppILQTSolver(
            cfg,
            horizon_override=(horizon if objective is None else None),
            objective=objective,
            horizon=horizon,
            candidate_validator=candidate_validator,
            candidate_initializer=candidate_initializer,
        )

    CppILQTSolver: Any = None
    try:  # 延迟导入：backend='python' 时不触碰 C++ 入口
        if backend in ("cpp", "auto"):
            from src.cpp.solver_cpp import ILQTSolver as _CppILQTSolver

            CppILQTSolver = _CppILQTSolver
    except ImportError as exc:  # 入口导入失败留给各 backend 分支判定
        if backend == "cpp":
            raise ValueError(
                "显式要求 C++ 后端，但 src.cpp.solver_cpp 入口不可导入: "
                f"{exc}"
            ) from exc
        CppILQTSolver = None

    if backend == "python":
        return _python_solver()

    if backend == "cpp":
        if env is not None and not compatible:
            raise ValueError(
                "显式要求 C++ 后端，但环境与旧六维内核不兼容"
                f"（NQ={env.NQ}/NX={env.NX}/NU={env.NU} 或地址布局非前缀；"
                "C++ 内核为 RM65 前缀布局专用，R1D 等请使用 "
                "backend='python'——auto 会自动选择 Python FD）"
            )
        if objective is not None and not _objective_cpp_supported():
            requirements = _requirements()
            raise ValueError(
                "显式要求 C++ 后端，但目标声明需要 Python 专属能力："
                f"curvature_contract={requirements.curvature_contract!r}、"
                f"needs_control_augmentation="
                f"{requirements.needs_control_augmentation}、"
                f"needs_full_fd={requirements.needs_full_fd}；"
                "禁止在 C++ 内核前静默丢弃目标能力，请使用 backend='python'"
            )
        from src.cpp import solver_cpp as _solver_cpp

        if not bool(getattr(_solver_cpp, "_CPP_AVAILABLE", False)):
            raise ValueError(
                "显式要求 C++ 后端，但 C++ 扩展模块不可用"
                "（未编译或 ABI 不匹配，如 cp313 扩展在 py3.11 下）；"
                "不静默回退 Python"
            )
        if CppILQTSolver is None:  # pragma: no cover - 上面已抛错
            raise ValueError("C++ 入口不可用")
        return _cpp_solver()

    # backend == 'auto'
    if CppILQTSolver is None:
        return _python_solver()
    if env is not None and not compatible:
        # R1D（n=7）及六维地址重排等非兼容环境：强制 Python FD
        return _python_solver()
    if objective is not None and not _objective_cpp_supported():
        # 增广控制记忆/一般对称曲率/完整 FD 目标：整次 Python，不混后端
        return _python_solver()
    return _cpp_solver()
