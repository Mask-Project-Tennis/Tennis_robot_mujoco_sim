"""求解器数值可用性合同测试（T2 求解器新合同，独立编写）。

契约来源：``.workflow/objective-refactor-v1/objective-refactor-plan.md``
Task 2 的 Solve-state 合同表与 ``objective-refactor-design.md`` 第一阶段第 10 条。

覆盖的合同：
  - ``solve_few_iters`` 第 4 个返回值语义是 **usable**（可用候选），不是 converged；
  - 已达到数值投影稳定点的初值轨迹直接可用且收敛；
  - 预算耗尽但存在有效候选时仍 usable，只是未收敛；
  - 线搜索下降基线只来自有效轨迹：初值不可行时，首个有效候选可建立
    ``feasibility_initialization`` 基线，之后才要求严格下降；
  - 初值与全部候选都无效时 ``usable=False`` 且 ``termination="no_usable_candidate"``；
  - 投影稳定点判据不因控制无关的代价常数改变（不得除以当前总代价）；
  - 控制块不定时先做 mu 正则（记录 retries），且不产生正 g·k 上升方向；
  - ``SolveDiagnostics`` 为字段精确冻结的 dataclass。

所有环境均为纯 numpy 假环境，不加载 MuJoCo 模型；动力学为线性，FD 精确。
被测试实现尚未完成时本文件属于预期 RED，本文件不按旧 API 折中。
"""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest

from src.ilqt.objectives import PlanningObjective
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import ILQTSolver, SolveDiagnostics, build_solver

# 目标层求和顺序带来的差异上限。
_VALUE_TOL = 1e-10

# 求解器完整配置（直接构造 ILQTSolver/CppILQTSolver 时使用）。
_SOLVER_CONFIG = {
    "max_iter": 10,
    "tol": 1e-4,
    "horizon": 2,
    "mu_min": 1e-6,
    "mu_max": 1e10,
    "mu_init": 0.01,
    "delta_0": 1.6,
    "alpha_list": [1.0, 0.5, 0.25, 0.1],
    "lin_eps": 1e-6,
}

# SolveDiagnostics 的精确字段集合（新公开合同）。
_DIAGNOSTIC_FIELDS = {
    "usable",
    "converged",
    "termination",
    "stationarity_kind",
    "projected_gradient_norm",
    "nominal_feasible",
    "feasibility_scope",
    "clipped_steps",
    "regularization_retries",
    "curvature_corrections",
    "curvature_correction_norm_max",
    "backend",
    "linearization",
    "candidate_cost",
    "candidate_accepted",
    "descent_check",
    "acceptance_reason",
}


# ──────────────────────────────────────────────────────────────────────
# 纯 numpy 假环境与假局部目标（不加载 MuJoCo 模型）
# ──────────────────────────────────────────────────────────────────────


class _ToyEnv:
    """纯 numpy 线性动力学假环境：``x_{k+1} = A x_k + B u_k``。

    满足求解器与 FD 线性化实际消费的 ``RobotEnv`` 接口子集。控制维度、
    状态维度、状态布局均与真实环境无关，仅保证 ``NX == 2 * NQ``。
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        control_range: np.ndarray,
        dt: float = 1.0,
        nq: int | None = None,
    ) -> None:
        """构造假环境。

        Args:
            A: 状态转移矩阵，形状 (NX, NX)。
            B: 控制矩阵，形状 (NX, NU)。
            control_range: 控制盒，形状 (NU, 2)。
            dt: 时间步长。
            nq: 位置维数；缺省取 ``NX // 2``。
        """
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.NX = int(self.A.shape[0])
        self.NU = int(self.B.shape[1])
        self.NQ = int(nq) if nq is not None else max(self.NX // 2, 1)
        self.dt = float(dt)
        self.control_range = np.asarray(control_range, dtype=np.float64)
        self.model = types.SimpleNamespace(
            actuator_ctrlrange=self.control_range.copy()
        )
        self.data = types.SimpleNamespace(
            qpos=np.zeros(self.NQ),
            qvel=np.zeros(self.NQ),
            ctrl=np.zeros(self.NU),
        )
        self._x = np.zeros(self.NX)
        self.n_step_calls = 0

    def get_arm_state(self) -> np.ndarray:
        """返回当前臂状态。"""
        return self._x.copy()

    def set_arm_state(self, x: np.ndarray) -> None:
        """写入当前臂状态。"""
        self._x = np.asarray(x, dtype=np.float64).copy()

    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """从给定状态推进一步。"""
        self.n_step_calls += 1
        return self.A @ np.asarray(x, dtype=np.float64) + self.B @ np.asarray(
            u, dtype=np.float64
        )

    def step(self, u: np.ndarray) -> np.ndarray:
        """从当前状态推进一步。"""
        self._x = self.step_from_state(self._x, u)
        return self._x.copy()

    def update_kinematics(self) -> None:
        """无需更新运动学（假环境）。"""

    def get_ee_pos(self) -> np.ndarray:
        """返回末端位置占位值。"""
        return np.zeros(3)

    def get_ee_vel(self) -> np.ndarray:
        """返回末端速度占位值。"""
        return np.zeros(3)

    def get_ee_jacp(self) -> np.ndarray:
        """返回末端位置雅可比占位值。"""
        return np.zeros((3, self.NX))

    def get_ee_jacr(self) -> np.ndarray:
        """返回末端旋转雅可比占位值。"""
        return np.zeros((3, self.NX))

    def get_ee_normal(self) -> np.ndarray:
        """返回拍面法向占位值。"""
        return np.array([0.0, 0.0, 1.0])

    def solve_ik(self, target_pos: np.ndarray, **kwargs: object) -> np.ndarray:
        """返回零位解占位值。"""
        return np.zeros(self.NQ)


class _QuadraticControlCost:
    """纯控制二次局部目标：``Σ_k 0.5 (u_k - c_k)^T R (u_k - c_k) + constant``。

    终端代价恒为零。``constant`` 为与状态/控制无关的加性常数，用于验证
    投影稳定点判据不受其影响（旧实现除以总代价的缺陷）。
    """

    def __init__(
        self,
        R: np.ndarray,
        nx: int,
        center: np.ndarray | None = None,
        constant: float = 0.0,
        curvature_contract: str = "psd_local_model",
    ) -> None:
        """初始化。

        Args:
            R: 控制权重矩阵，形状 (NU, NU)。
            nx: 物理状态维数。
            center: 各步控制中心；形状 (N, NU) 或 (NU,)。
            constant: 每步叠加的常数项。
            curvature_contract: 曲率声明。
        """
        self.R = np.asarray(R, dtype=np.float64)
        self.nu = int(self.R.shape[0])
        self.nx = int(nx)
        self.center = (
            None if center is None else np.asarray(center, dtype=np.float64)
        )
        self.constant = float(constant)
        self.curvature_contract = curvature_contract

    def _center_at(self, k: int) -> np.ndarray:
        """取第 k 步控制中心。"""
        if self.center is None:
            return np.zeros(self.nu)
        if self.center.ndim == 2:
            return self.center[k]
        return self.center

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
        """运行代价。"""
        diff = np.asarray(u, dtype=np.float64) - self._center_at(k)
        return float(0.5 * diff @ self.R @ diff + self.constant)

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int = 0
    ) -> tuple[np.ndarray, ...]:
        """运行代价导数 (l_x, l_u, l_xx, l_ux, l_uu)。"""
        diff = np.asarray(u, dtype=np.float64) - self._center_at(k)
        return (
            np.zeros(self.nx),
            self.R @ diff,
            np.zeros((self.nx, self.nx)),
            np.zeros((self.nu, self.nx)),
            self.R.copy(),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价为零。"""
        return 0.0

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """终端导数为零。"""
        return np.zeros(self.nx), np.zeros((self.nx, self.nx))

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """局部目标分项和。"""
        total = 0.0
        for k in range(len(U)):
            total += self.running_cost(X[k], U[k], k)
        return {"local_total": total}

    def describe(self) -> tuple:
        """术语描述为空。"""
        return ()


class _DoubleWellCost:
    """一维双井局部目标：``Σ_k (u_k^2 - 1)^2``（控制 Hessian 可不定）。"""

    curvature_contract = "general_symmetric"

    def __init__(self, nx: int) -> None:
        """初始化。"""
        self.nx = int(nx)
        self.nu = 1

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
        """运行代价。"""
        uu = np.asarray(u, dtype=np.float64)
        return float(np.sum((uu**2 - 1.0) ** 2))

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int = 0
    ) -> tuple[np.ndarray, ...]:
        """运行代价导数：l_u = 4u(u²-1)，l_uu = 12u²-4。"""
        uu = np.asarray(u, dtype=np.float64)
        grad = 4.0 * uu * (uu**2 - 1.0)
        hess = np.diag(12.0 * uu**2 - 4.0)
        return (
            np.zeros(self.nx),
            grad,
            np.zeros((self.nx, self.nx)),
            np.zeros((self.nu, self.nx)),
            hess,
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价为零。"""
        return 0.0

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """终端导数为零。"""
        return np.zeros(self.nx), np.zeros((self.nx, self.nx))

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """局部目标分项和。"""
        return {
            "double_well": sum(
                self.running_cost(X[k], U[k], k) for k in range(len(U))
            )
        }

    def describe(self) -> tuple:
        """术语描述为空。"""
        return ()


class _CrossBlockCost:
    """二维控制非定二次局部目标：``Σ_k (0.5 u^T H u + b·u)``。"""

    curvature_contract = "general_symmetric"

    def __init__(self, H: np.ndarray, b: np.ndarray, nx: int) -> None:
        """初始化。

        Args:
            H: 对称但不定（或负定）的控制 Hessian。
            b: 控制线性项。
            nx: 物理状态维数。
        """
        self.H = np.asarray(H, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)
        self.nu = int(self.H.shape[0])
        self.nx = int(nx)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
        """运行代价。"""
        uu = np.asarray(u, dtype=np.float64)
        return float(0.5 * uu @ self.H @ uu + self.b @ uu)

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int = 0
    ) -> tuple[np.ndarray, ...]:
        """运行代价导数：l_u = Hu + b，l_uu = H。"""
        uu = np.asarray(u, dtype=np.float64)
        return (
            np.zeros(self.nx),
            self.H @ uu + self.b,
            np.zeros((self.nx, self.nx)),
            np.zeros((self.nu, self.nx)),
            self.H.copy(),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价为零。"""
        return 0.0

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """终端导数为零。"""
        return np.zeros(self.nx), np.zeros((self.nx, self.nx))

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """局部目标分项和。"""
        return {
            "cross_block": sum(
                self.running_cost(X[k], U[k], k) for k in range(len(U))
            )
        }

    def describe(self) -> tuple:
        """术语描述为空。"""
        return ()


def _rollout(
    env: _ToyEnv, x0: np.ndarray, U: np.ndarray
) -> np.ndarray:
    """用假环境 rollout 名义状态轨迹（外部物理状态维度）。"""
    X = np.zeros((len(U) + 1, env.NX))
    X[0] = np.asarray(x0, dtype=np.float64)
    for k in range(len(U)):
        X[k + 1] = env.step_from_state(X[k], U[k])
    return X


def _control_only_env(
    horizon: int, nu: int = 1, dt: float = 1.0, nx: int = 2
) -> _ToyEnv:
    """构造状态恒定（B=0）的纯控制假环境。"""
    A = np.eye(nx)
    B = np.zeros((nx, nu))
    return _ToyEnv(
        A,
        B,
        control_range=np.tile(np.array([[-2.0, 2.0]]), (nu, 1)),
        dt=dt,
        nq=nx // 2,
    )


def _build_toy_solver(
    env: _ToyEnv, local_cost: object, horizon: int
) -> tuple[ILQTSolver, PlanningObjective]:
    """构造绑定目标与地平线的 Python 求解器。"""
    objective = PlanningObjective(local_cost=local_cost)  # type: ignore[arg-type]
    solver = build_solver(
        env=env, backend="python", objective=objective, horizon=horizon
    )
    return solver, objective


def _baseline_env_and_limits() -> tuple[_ToyEnv, RobotLimits]:
    """初值轨迹不可行、存在有效候选的线性小系统。

    q_{k+1}=q_k+dt*qdot_k、qdot_{k+1}=qdot_k+dt*u_k；U0=[1,1] 时
    q_2=1.0 超出上限 0.6，初值轨迹不可行；无状态代价的牛顿方向使
    u≈0.0099，rollout 后全部状态在盒内，可作为首个有效候选。
    """
    nq, nu = 1, 1
    A = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[0.0], [1.0]])
    env = _ToyEnv(
        A,
        B,
        control_range=np.array([[-2.0, 2.0]]),
        dt=1.0,
        nq=nq,
    )
    del nu
    limits = RobotLimits(
        q_lower=np.array([-2.0]),
        q_upper=np.array([0.6]),
        qdot_max=np.array([5.0]),
        qddot_max=np.array([100.0]),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )
    return env, limits


# ──────────────────────────────────────────────────────────────────────
# 合同 1–3：usable 语义（不是 converged 语义）
# ──────────────────────────────────────────────────────────────────────


def test_stationary_initial_plan_is_usable() -> None:
    """已最优的初值轨迹直接 usable；数值稳定点才允许 converged。"""
    horizon = 4
    env = _control_only_env(horizon)
    local = _QuadraticControlCost(
        R=np.eye(1),
        nx=env.NX,
        center=np.full((horizon, 1), 0.5),
    )
    solver, objective = _build_toy_solver(env, local, horizon)
    x0 = env.get_arm_state()
    U0 = np.full((horizon, 1), 0.5)

    X, U, cost_history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=5, skip_linesearch=True
    )
    assert usable is True
    assert X.shape == (horizon + 1, env.NX)
    assert U.shape == (horizon, 1)
    assert isinstance(cost_history, list)

    diag = solver.last_solve_diagnostics
    assert isinstance(diag, SolveDiagnostics)
    assert diag.usable is True
    assert diag.converged is True
    assert diag.projected_gradient_norm is not None
    assert float(diag.projected_gradient_norm) <= 1e-6
    term = diag.termination.lower()
    assert "stationar" in term or "budget" in term

    # solve() 入口保持三返回值，并共享同一份冻结诊断。
    X2, U2, cost_history2 = solver.solve(env, objective, x0, U0)
    assert X2.shape == (horizon + 1, env.NX)
    assert U2.shape == (horizon, 1)
    assert isinstance(cost_history2, list)
    np.testing.assert_allclose(U2, U0, rtol=0.0, atol=1e-6)
    diag_solve = solver.last_solve_diagnostics
    assert diag_solve.usable is True


def test_accepted_plan_remains_usable_after_convergence() -> None:
    """收敛后最后接受的有效候选仍然 usable；固定步长按既有 alpha=0.5 收敛。"""
    horizon = 2
    env = _control_only_env(horizon)
    center = np.full((horizon, 1), 0.5)
    local = _QuadraticControlCost(R=np.eye(1), nx=env.NX, center=center)
    x0 = env.get_arm_state()

    # 固定步长（skip_linesearch=True）沿用既有 MPC 语义 alpha=0.5；该纯二次
    # 问题每步解析迭代为 e <- e * (alpha + mu) / (1 + mu)，接受后
    # mu <- max(mu / delta_0, mu_min)。用 1/2/3 次迭代锁定真实步长，避免实现
    # 被改成完整 Newton 步（alpha=1.0）时测试仍然通过。
    alpha = 0.5
    mu = 0.01  # _DEFAULT_SOLVER_CONFIG 的 mu_init
    delta_0 = 1.6
    mu_min = 1e-6
    expected_error = -0.5  # U0=0，center=0.5
    for max_iter in (1, 2, 3):
        solver, objective = _build_toy_solver(env, local, horizon)
        U0 = np.zeros((horizon, 1))
        _X, U_iter, _, usable_iter = solver.solve_few_iters(
            env, objective, x0, U0, max_iter=max_iter, skip_linesearch=True
        )
        assert usable_iter is True
        expected_error = expected_error * (alpha + mu) / (1.0 + mu)
        mu = max(mu / delta_0, mu_min)
        np.testing.assert_allclose(
            U_iter, center + expected_error, rtol=0.0, atol=1e-12
        )

    # 满预算 20 次时 alpha=0.5 的几何收敛已进入固定容差；最后接受的有效候选
    # 仍 usable，只按数值停止判据收敛。
    solver, objective = _build_toy_solver(env, local, horizon)
    U0 = np.zeros((horizon, 1))
    _X, U, _, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=20, skip_linesearch=True
    )
    assert usable is True
    diag = solver.last_solve_diagnostics
    assert diag.usable is True
    assert diag.converged is True
    assert diag.candidate_accepted is True
    assert diag.candidate_cost is not None
    assert float(diag.candidate_cost) >= 0.0
    # 驻点判据按控制盒宽度（4）归一化，容差 1e-4 允许控制误差约 2.5e-5；
    # alpha=0.5 每步误差约减半，20 步后误差远小于 1e-4，不依赖完整 Newton 步。
    np.testing.assert_allclose(U, center, rtol=0.0, atol=1e-4)


def test_budget_exhaustion_keeps_feasible_plan() -> None:
    """预算耗尽但存在有效候选：usable=True、converged=False。"""
    horizon = 3
    env = _control_only_env(horizon)
    local = _QuadraticControlCost(
        R=np.eye(1), nx=env.NX, center=np.full((horizon, 1), 0.5)
    )
    x0 = env.get_arm_state()
    U0 = np.zeros((horizon, 1))

    for max_iter in (0, 1):
        solver, objective = _build_toy_solver(env, local, horizon)
        X, U, _, usable = solver.solve_few_iters(
            env, objective, x0, U0, max_iter=max_iter, skip_linesearch=True
        )
        assert usable is True
        assert X.shape == (horizon + 1, env.NX)
        assert U.shape == (horizon, 1)
        diag = solver.last_solve_diagnostics
        assert diag.usable is True
        assert diag.converged is False
        assert diag.termination in {"iteration_budget", "search_stalled"}


# ──────────────────────────────────────────────────────────────────────
# 合同 4–5：有效候选基线与"全部无效"
# ──────────────────────────────────────────────────────────────────────


def test_first_feasible_candidate_establishes_cost_baseline() -> None:
    """初值不可行时首个有效候选建立 feasibility_initialization 基线。"""
    env, limits = _baseline_env_and_limits()
    horizon = 2
    local = _QuadraticControlCost(
        R=np.eye(1), nx=env.NX, center=np.zeros((horizon, 1))
    )
    x0 = env.get_arm_state()
    U0 = np.ones((horizon, 1))

    # —— 第一次运行：只有一次迭代，接受原因必须是"可行化初始化" ——
    solver, objective = _build_toy_solver(env, local, horizon)
    Xa, Ua, _, usable_a = solver.solve_few_iters(
        env,
        objective,
        x0,
        U0,
        max_iter=1,
        skip_linesearch=False,
        limits=limits,
    )
    assert usable_a is True
    diag_a = solver.last_solve_diagnostics
    assert diag_a.usable is True
    assert diag_a.nominal_feasible is False
    assert diag_a.acceptance_reason == "feasibility_initialization"
    assert diag_a.candidate_accepted is True
    assert diag_a.candidate_cost is not None
    # 记录的是原目标上的真实代价，不是未计算的 0 哨兵。
    np.testing.assert_allclose(
        float(diag_a.candidate_cost),
        objective.evaluate(Xa, Ua),
        rtol=1e-9,
        atol=1e-12,
    )
    # 返回的候选轨迹真正满足当前硬约束（q 上限 0.6），且确实已更新。
    assert np.all(Xa[:, 0] <= 0.6 + 1e-9)
    assert np.all(np.abs(Ua) <= 2.0 + 1e-12)
    assert not np.allclose(Ua, U0, rtol=0.0, atol=1e-6)

    # —— 第二次运行：多一次迭代，后续候选必须走严格下降，不再标初始化 ——
    solver2, objective2 = _build_toy_solver(env, local, horizon)
    _Xb, _Ub, _, usable_b = solver2.solve_few_iters(
        env,
        objective2,
        x0,
        U0,
        max_iter=2,
        skip_linesearch=False,
        limits=limits,
    )
    assert usable_b is True
    diag_b = solver2.last_solve_diagnostics
    assert diag_b.usable is True
    assert diag_b.acceptance_reason != "feasibility_initialization"
    assert diag_b.candidate_accepted is True
    assert diag_b.candidate_cost is not None
    # 基线建立后仍要求下降：第二次的最佳候选代价不高于第一次的基线候选。
    assert float(diag_b.candidate_cost) <= float(diag_a.candidate_cost) + 1e-12
    assert np.all(_Xb[:, 0] <= 0.6 + 1e-9)


def test_no_usable_candidate_when_all_invalid() -> None:
    """初值与全部候选都无效时 usable=False 且 termination=no_usable_candidate。"""
    env, _ = _baseline_env_and_limits()
    horizon = 2
    # 初始 q=1.0 已高于上限 0.5，且第一步后的 q 恒等于 1.0，全轨迹无效。
    limits = RobotLimits(
        q_lower=np.array([-2.0]),
        q_upper=np.array([0.5]),
        qdot_max=np.array([5.0]),
        qddot_max=np.array([100.0]),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )
    local = _QuadraticControlCost(
        R=np.eye(1), nx=env.NX, center=np.zeros((horizon, 1))
    )
    solver, objective = _build_toy_solver(env, local, horizon)
    x0 = np.array([1.0, 0.0])
    U0 = np.zeros((horizon, 1))

    X, U, _, usable = solver.solve_few_iters(
        env,
        objective,
        x0,
        U0,
        max_iter=2,
        skip_linesearch=False,
        limits=limits,
    )
    assert usable is False
    assert np.all(np.isfinite(X))
    assert np.all(np.isfinite(U))
    diag = solver.last_solve_diagnostics
    assert diag.usable is False
    assert diag.converged is False
    assert diag.termination == "no_usable_candidate"
    assert diag.nominal_feasible is False


# ──────────────────────────────────────────────────────────────────────
# 合同 6：投影稳定点判据与代价常数无关
# ──────────────────────────────────────────────────────────────────────


def test_stationarity_is_invariant_to_additive_cost_constant() -> None:
    """控制无关的加性常数（1e9）不改变投影稳定点度量与停止决策。"""
    horizon = 3
    env = _control_only_env(horizon)
    center = np.ones((horizon, 1))
    U0 = np.array([[0.0], [0.2], [-0.1]])
    x0 = env.get_arm_state()

    local_plain = _QuadraticControlCost(R=np.eye(1), nx=env.NX, center=center)
    local_shift = _QuadraticControlCost(
        R=np.eye(1), nx=env.NX, center=center, constant=1e9
    )
    solver_plain, objective_plain = _build_toy_solver(env, local_plain, horizon)
    solver_shift, objective_shift = _build_toy_solver(env, local_shift, horizon)

    X1, U1, _, usable_plain = solver_plain.solve_few_iters(
        env, objective_plain, x0, U0, max_iter=1, skip_linesearch=True
    )
    X2, U2, _, usable_shift = solver_shift.solve_few_iters(
        env, objective_shift, x0, U0, max_iter=1, skip_linesearch=True
    )
    assert usable_plain is True and usable_shift is True
    diag_plain = solver_plain.last_solve_diagnostics
    diag_shift = solver_shift.last_solve_diagnostics
    assert diag_plain.projected_gradient_norm is not None
    assert diag_shift.projected_gradient_norm is not None
    norm_plain = float(diag_plain.projected_gradient_norm)
    norm_shift = float(diag_shift.projected_gradient_norm)
    # 非稳定点不可被加性常数掩盖。
    assert norm_plain > 1e-8
    assert norm_shift > 1e-8
    rel = abs(norm_plain - norm_shift) / max(abs(norm_plain), 1e-12)
    assert rel < 1e-9
    # 常数不改变本迭代实际采用的候选方向。
    np.testing.assert_allclose(U1, U2, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(X1, X2, rtol=0.0, atol=1e-12)


# ──────────────────────────────────────────────────────────────────────
# 合同 7：不定控制曲率先做 mu 正则，不允许正 g·k 上升方向
# ──────────────────────────────────────────────────────────────────────


def test_indefinite_control_model_regularizes_before_forward() -> None:
    """控制块不定时 Python 路径记录正则重试，且候选在原目标上真实下降。"""
    # —— (a) 一维双井：起点 u=0.1 处 l_uu=12u²-4<0 ——
    horizon = 3
    env = _control_only_env(horizon)
    local = _DoubleWellCost(nx=env.NX)
    solver, objective = _build_toy_solver(env, local, horizon)
    x0 = env.get_arm_state()
    U0 = np.full((horizon, 1), 0.1)
    X0 = _rollout(env, x0, U0)
    initial_cost = objective.evaluate(X0, U0)
    assert initial_cost == pytest.approx(
        horizon * (0.1**2 - 1.0) ** 2, rel=1e-12, abs=1e-12
    )

    X, U, _, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=2, skip_linesearch=True
    )
    assert usable is True
    diag = solver.last_solve_diagnostics
    assert diag.usable is True
    assert diag.regularization_retries >= 1
    final_cost = objective.evaluate(X, U)
    assert np.isfinite(final_cost)
    # 不允许正 g·k 上升方向：最终原目标代价不得高于初值。
    assert final_cost <= initial_cost + 1e-9
    # 还应是真实下降（正则子问题仍需给出原目标的下降方向）。
    assert final_cost < initial_cost - 1e-6
    assert np.all(np.isfinite(U))
    assert np.all(U >= -2.0 - 1e-12) and np.all(U <= 2.0 + 1e-12)

    # —— (b) 两控制维非零交叉块：H 不定但 H+mu I 正定后可解 ——
    nx, nu = 4, 2
    A = np.block(
        [
            [np.eye(2), np.eye(2)],
            [np.zeros((2, 2)), np.eye(2)],
        ]
    )
    B = np.block([[np.zeros((2, 2))], [np.eye(2)]])
    env2 = _ToyEnv(
        A,
        B,
        control_range=np.tile(np.array([[-2.0, 2.0]]), (nu, 1)),
        dt=1.0,
        nq=nx // 2,
    )
    H = np.array([[1.0, 3.0], [3.0, 1.0]])
    assert np.linalg.eigvalsh(H).min() < 0.0
    b = np.array([1.0, -1.0])
    local2 = _CrossBlockCost(H=H, b=b, nx=nx)
    solver2, objective2 = _build_toy_solver(env2, local2, horizon=2)
    x0_2 = env2.get_arm_state()
    U0_2 = np.zeros((2, nu))
    X0_2 = _rollout(env2, x0_2, U0_2)
    initial_cost2 = objective2.evaluate(X0_2, U0_2)
    assert initial_cost2 == pytest.approx(0.0, abs=1e-15)

    X2, U2, _, usable2 = solver2.solve_few_iters(
        env2, objective2, x0_2, U0_2, max_iter=1, skip_linesearch=True
    )
    assert usable2 is True
    diag2 = solver2.last_solve_diagnostics
    assert diag2.usable is True
    assert diag2.regularization_retries >= 1
    final_cost2 = objective2.evaluate(X2, U2)
    # 已知 LQ 解析方向：ks=-(H+mu I)^{-1}b ≈ [-0.552, +0.552]，
    # 原目标应严格下降而不是产生上升方向。
    assert final_cost2 < -1e-6
    assert not np.allclose(U2, U0_2)


# ──────────────────────────────────────────────────────────────────────
# 合同 8：诊断记录结构（精确字段、冻结）
# ──────────────────────────────────────────────────────────────────────


def test_solve_diagnostics_fields_are_frozen_contract() -> None:
    """last_solve_diagnostics 是字段精确的冻结 dataclass。"""
    horizon = 2
    env = _control_only_env(horizon)
    local = _QuadraticControlCost(
        R=np.eye(1), nx=env.NX, center=np.full((horizon, 1), 0.5)
    )
    solver, objective = _build_toy_solver(env, local, horizon)
    solver.solve_few_iters(
        env,
        objective,
        env.get_arm_state(),
        np.zeros((horizon, 1)),
        max_iter=1,
        skip_linesearch=True,
    )
    diag = solver.last_solve_diagnostics
    assert isinstance(diag, SolveDiagnostics)
    assert dataclasses.is_dataclass(diag)
    field_names = {field.name for field in dataclasses.fields(diag)}
    assert field_names == _DIAGNOSTIC_FIELDS
    with pytest.raises(dataclasses.FrozenInstanceError):
        diag.usable = False  # type: ignore[misc]

def test_needs_full_fd_forces_fd_linearization() -> None:
    """M3：目标声明 needs_full_fd 时，直接 Python 入口也必须走完整 FD。

    即使调用方偏好解析/快速线性化（``solver.use_analytical=True`` 且
    ``use_fast_lin=True``），求解器内部也必须强制完整 FD，并在诊断中
    ``linearization="fd"``，不得静默丢弃目标能力。
    """
    horizon = 3
    env = _control_only_env(horizon)
    local = _QuadraticControlCost(R=np.eye(1), nx=env.NX)
    local.needs_full_fd = True  # type: ignore[attr-defined]
    solver, objective = _build_toy_solver(env, local, horizon)
    solver.use_analytical = True  # 显式偏好解析线性化
    x0 = env.get_arm_state()
    U0 = np.full((horizon, 1), 0.2)

    _X, _U, _cost_history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=1, skip_linesearch=False,
        use_fast_lin=True,
    )
    assert usable is True
    diag = solver.last_solve_diagnostics
    assert isinstance(diag, SolveDiagnostics)
    assert diag.linearization == "fd"
    assert diag.backend == "python"


def test_fixed_mode_accepts_valid_candidate_with_higher_cost() -> None:
    """M5：fixed（skip_linesearch=True）接受有效候选并记录真实成本。

    旧实现 fixed 分支沿用严格下降判断，会把合法的固定步长候选误判为
    ``no_descent`` 并返回旧计划；修复后 fixed 语义接受有效候选（允许成本
    升高），真实成本历史与 candidate_accepted/acceptance_reason 如实记录。
    """
    horizon = 1
    env = _control_only_env(horizon)
    local = _DoubleWellCost(nx=env.NX)
    objective = PlanningObjective(local_cost=local)
    solver = build_solver(
        env=env,
        backend="python",
        config={"mu_init": 4.0},
        objective=objective,
        horizon=horizon,
    )
    x0 = env.get_arm_state()
    U0 = np.full((horizon, 1), 0.1)

    X, U, cost_history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=1, skip_linesearch=True
    )
    assert usable is True
    diag = solver.last_solve_diagnostics
    assert isinstance(diag, SolveDiagnostics)
    assert diag.acceptance_reason == "fixed_step"
    assert diag.descent_check == "fixed_step"
    assert diag.candidate_accepted is True
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(U))
    initial_cost = float(local.running_cost(x0, U0[0], 0))
    plan_cost = float(objective.evaluate(X, U))
    assert plan_cost > initial_cost
    assert cost_history[-1] == pytest.approx(plan_cost, rel=1e-12)

def test_zero_budget_projects_out_of_box_initial() -> None:
    """M1：Python 零预算也先投影初值，并按投影后轨迹建立名义可行基线。"""
    horizon = 2
    env = _control_only_env(horizon)
    local = _QuadraticControlCost(R=np.eye(1), nx=env.NX)
    solver, objective = _build_toy_solver(env, local, horizon)
    x0 = env.get_arm_state()
    U0 = np.full((horizon, 1), 10.0)

    X, U, cost_history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=0, skip_linesearch=True
    )
    assert usable is True
    assert np.all(np.abs(U) <= 2.0 + 1e-12)
    assert np.all(np.isfinite(X))
    diag = solver.last_solve_diagnostics
    assert isinstance(diag, SolveDiagnostics)
    assert diag.usable is True
    assert diag.nominal_feasible is True
    assert diag.termination == "iteration_budget"
    assert diag.projected_gradient_norm is None
    assert diag.candidate_accepted is None
    assert diag.candidate_cost == pytest.approx(float(objective.evaluate(X, U)))
    assert cost_history == [pytest.approx(diag.candidate_cost)]

