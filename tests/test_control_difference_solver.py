"""控制差分增广求解器合同测试（T2 求解器新合同，独立编写）。

契约来源：``.workflow/objective-refactor-v1/objective-refactor-plan.md``
Task 2 与 ``objective-refactor-design.md`` 第一阶段第 3–5 条。

本文件只使用文档化的新公开接口::

    from src.ilqt.solver import build_solver, ILQTSolver, SolveDiagnostics

覆盖的合同：
  - 增广状态 ``z=[x, p]``、``p_0 = 0``、``p_{k+1} = U_k``，终端新增块导数为零；
  - 增广反馈必须真正使用新增的控制记忆增益列（不能只看返回数组形状）；
  - 外部 ``X/U`` 维度保持物理维度，不暴露增广块；
  - 控制差分的地平线激活规则（N=1 不增广、N=0 被拒绝、仅末步权重非零仍激活）；
  - 生产平滑项的控制差分（``Q_du``）在 ``evaluate``/``prepare`` 中恰好计入一次。

说明：被测试实现尚未完成时本文件属于预期 RED（ImportError/TypeError），
测试本身不改写为旧 API。
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from src.ilqt.objectives import ControlDifferencePenalty, PlanningObjective
from src.ilqt.solver import ILQTSolver, build_solver

# 数值容差：目标层为精确二次式，1e-10 足够容纳求和顺序差异。
_VALUE_TOL = 1e-10

# 求解器完整配置（与旧缺省同构，避免依赖内部合并逻辑）。
_SOLVER_CONFIG = {
    "max_iter": 3,
    "tol": 1e-4,
    "horizon": 2,
    "mu_min": 1e-6,
    "mu_max": 1e10,
    "mu_init": 0.01,
    "delta_0": 1.6,
    "alpha_list": [1.0, 0.5, 0.25],
    "lin_eps": 1e-6,
}


# ──────────────────────────────────────────────────────────────────────
# 纯 numpy 假环境与假局部目标（不加载 MuJoCo 模型）
# ──────────────────────────────────────────────────────────────────────


class _LinearToyEnv:
    """纯 numpy 线性动力学假环境：``x_{k+1} = A x_k + B u_k``。

    实现 ``RobotEnv`` 求解器实际消费的接口子集。``B`` 全零时物理状态与
    控制无关，便于构造"物理 x 偏差为零、控制记忆 p 偏差非零"的情形。
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        control_range: np.ndarray,
        dt: float = 0.1,
    ) -> None:
        """构造假环境。

        Args:
            A: 状态转移矩阵，形状 (NX, NX)。
            B: 控制矩阵，形状 (NX, NU)。
            control_range: 控制盒，形状 (NU, 2)。
            dt: 时间步长。
        """
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.NX = int(self.A.shape[0])
        self.NU = int(self.B.shape[1])
        self.NQ = max(self.NX // 2, 1)
        self.dt = float(dt)
        self.control_range = np.asarray(control_range, dtype=np.float64)
        # 部分代码路径可能直接读 model.actuator_ctrlrange；与 control_range 同源。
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
        """从给定状态推进一步（线性动力学）。"""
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


class _StageZeroControlCost:
    """仅第 0 步有控制跟踪项的局部目标。

    控制项 ``0.5 * ||u_0 - target||^2``，其余步与终端为零。这样无差分的
    旧路径在第 1 步不会产生任何前馈/反馈控制更新，而增广路径的
    ``p`` 反馈增益列会改变第 1 步控制，便于区分"真的用了新增增益列"。
    """

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int, target: float = 1.0) -> None:
        """初始化。

        Args:
            nx: 物理状态维数。
            nu: 控制维数。
            target: 第 0 步控制目标。
        """
        self._nx = int(nx)
        self._nu = int(nu)
        self._target = float(target)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
        """运行代价：仅 k=0 非零。"""
        if k != 0:
            return 0.0
        diff = np.asarray(u, dtype=np.float64) - self._target
        return 0.5 * float(diff @ diff)

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int = 0
    ) -> tuple[np.ndarray, ...]:
        """运行代价导数 (l_x, l_u, l_xx, l_ux, l_uu)。"""
        zeros_x = np.zeros(self._nx)
        zeros_xx = np.zeros((self._nx, self._nx))
        zeros_ux = np.zeros((self._nu, self._nx))
        if k != 0:
            return (
                zeros_x.copy(),
                np.zeros(self._nu),
                zeros_xx.copy(),
                zeros_ux.copy(),
                np.zeros((self._nu, self._nu)),
            )
        diff = np.asarray(u, dtype=np.float64) - self._target
        return (
            zeros_x.copy(),
            diff.copy(),
            zeros_xx.copy(),
            zeros_ux.copy(),
            np.eye(self._nu),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价为零。"""
        return 0.0

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """终端导数均为零。"""
        return np.zeros(self._nx), np.zeros((self._nx, self._nx))

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """局部目标分项（与 evaluate 的局部部分一致）。"""
        total = 0.0
        for k in range(len(U)):
            total += self.running_cost(X[k], U[k], k)
        total += self.terminal_cost(X[-1])
        return {"stage_zero_control": total}

    def describe(self) -> tuple:
        """术语描述为空。"""
        return ()


class _QuadraticLocalCost:
    """一般二次局部目标：``0.5 x^T Q x + 0.5 u^T R u``（终端 ``0.5 x^T Qf x``）。"""

    curvature_contract = "psd_local_model"

    def __init__(
        self,
        Q: np.ndarray,
        R: np.ndarray,
        Qf: np.ndarray,
    ) -> None:
        """初始化权重矩阵。"""
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self.Qf = np.asarray(Qf, dtype=np.float64)
        self._nx = int(self.Q.shape[0])
        self._nu = int(self.R.shape[0])

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
        """运行代价。"""
        return 0.5 * (
            float(np.asarray(x) @ self.Q @ np.asarray(x))
            + float(np.asarray(u) @ self.R @ np.asarray(u))
        )

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int = 0
    ) -> tuple[np.ndarray, ...]:
        """运行代价导数。"""
        return (
            self.Q @ np.asarray(x, dtype=np.float64),
            self.R @ np.asarray(u, dtype=np.float64),
            self.Q.copy(),
            np.zeros((self._nu, self._nx)),
            self.R.copy(),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价。"""
        return 0.5 * float(np.asarray(x) @ self.Qf @ np.asarray(x))

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """终端导数。"""
        return (
            self.Qf @ np.asarray(x, dtype=np.float64),
            self.Qf.copy(),
        )

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """局部目标分项。"""
        running = 0.0
        for k in range(len(U)):
            running += self.running_cost(X[k], U[k], k)
        return {
            "quadratic_running": running,
            "quadratic_terminal": self.terminal_cost(X[-1]),
        }

    def describe(self) -> tuple:
        """术语描述为空。"""
        return ()


def _rollout_linear(
    env: _LinearToyEnv, x0: np.ndarray, U: np.ndarray
) -> np.ndarray:
    """用线性动力学假环境生成名义状态轨迹（外部观测维度）。"""
    X = np.zeros((len(U) + 1, env.NX))
    X[0] = np.asarray(x0, dtype=np.float64)
    for k in range(len(U)):
        X[k + 1] = env.step_from_state(X[k], U[k])
    return X


# ──────────────────────────────────────────────────────────────────────
# 合同 1：增广反馈必须使用上一条候选控制（p 记忆）
# ──────────────────────────────────────────────────────────────────────


def test_augmented_feedback_uses_previous_candidate_control() -> None:
    """增广状态 p_{k+1}=U_k，且 p 反馈增益列真的改变下一步控制。"""
    nx, nu, horizon = 2, 1, 2
    # B=0：物理状态轨迹与控制无关；A=I：状态恒定。用于隔离"p 反馈"。
    A = np.eye(nx)
    B = np.zeros((nx, nu))
    env = _LinearToyEnv(A, B, control_range=np.array([[-2.0, 2.0]]))
    local = _StageZeroControlCost(nx=nx, nu=nu, target=1.0)
    plain = PlanningObjective(local_cost=local)
    weights = np.ones((horizon, nu, nu))
    augmented = PlanningObjective(
        local_cost=local,
        control_difference=ControlDifferencePenalty(weights),
    )

    U = np.zeros((horizon, nu))
    x0 = np.zeros(nx)
    X = _rollout_linear(env, x0, U)
    As = [A.copy() for _ in range(horizon)]
    Bs = [B.copy() for _ in range(horizon)]

    # —— (a) 增广问题 Z 的 p 块：p0=0、p_{k+1}=U_k，物理块等于 X ——
    problem = augmented.prepare(X, U, As, Bs)
    assert problem.control_memory_enabled is True
    assert problem.physical_nx == nx
    assert problem.Z.shape == (horizon + 1, nx + nu)
    np.testing.assert_allclose(problem.Z[:, :nx], X, rtol=0.0, atol=_VALUE_TOL)
    p_block = problem.Z[:, nx:]
    np.testing.assert_allclose(p_block[0], np.zeros(nu), rtol=0.0, atol=_VALUE_TOL)
    np.testing.assert_allclose(p_block[1], U[0], rtol=0.0, atol=_VALUE_TOL)
    np.testing.assert_allclose(p_block[2], U[1], rtol=0.0, atol=_VALUE_TOL)
    # 非增广目标保持物理维度，不产生 p 块。
    plain_problem = plain.prepare(X, U, As, Bs)
    assert plain_problem.control_memory_enabled is False
    assert plain_problem.Z.shape == (horizon + 1, nx)
    np.testing.assert_allclose(plain_problem.Z, X, rtol=0.0, atol=_VALUE_TOL)

    # —— (b) solver 绑定 objective+horizon 后可直接求一个 iLQR 迭代 ——
    solver_aug = build_solver(
        env=env, backend="python", objective=augmented, horizon=horizon
    )
    solver_plain = build_solver(
        env=env, backend="python", objective=plain, horizon=horizon
    )
    assert solver_aug.horizon == horizon
    assert solver_plain.horizon == horizon
    # 构造 ILQTSolver 也接受 objective/horizon 关键字（新公开签名）。
    manual = ILQTSolver(
        _SOLVER_CONFIG, objective=augmented, horizon=horizon
    )
    assert manual.horizon == horizon

    X_aug, U_aug, _, usable_aug = solver_aug.solve_few_iters(
        env, augmented, x0, U, max_iter=1, skip_linesearch=True
    )
    X_plain, U_plain, _, usable_plain = solver_plain.solve_few_iters(
        env, plain, x0, U, max_iter=1, skip_linesearch=True
    )
    assert usable_aug is True and usable_plain is True

    # —— (c) 外部 X/U 维度保持物理维度，不返回增广 p 块 ——
    assert X_aug.shape == (horizon + 1, nx)
    assert X_plain.shape == (horizon + 1, nx)
    assert U_aug.shape == (horizon, nu)
    assert U_plain.shape == (horizon, nu)

    # 非增广路径第 1 步既无局部代价也无 p 反馈，控制保持 0；增广路径的
    # 完整反馈包含新增 p 增益列，第 1 步控制显著非零，整段 U 与无差分
    # 求解器不同（不能只比较形状——形状在两条路径上都相同）。
    np.testing.assert_allclose(U_plain[1], np.zeros(nu), rtol=0.0, atol=1e-12)
    assert abs(float(U_aug[1, 0])) > 1e-3
    assert not np.allclose(U_aug, U_plain, rtol=0.0, atol=1e-6)
    # 物理状态不受 p 记忆影响（B=0），轨迹应一致。
    np.testing.assert_allclose(X_aug, X_plain, rtol=0.0, atol=1e-12)


# ──────────────────────────────────────────────────────────────────────
# 合同 2：地平线激活规则
# ──────────────────────────────────────────────────────────────────────


def test_horizon_activation_rules() -> None:
    """N=1 不增广、N=0 被拒绝、仅末步权重非零仍激活。"""
    nx, nu = 2, 2
    local = _QuadraticLocalCost(
        Q=np.eye(nx), R=0.1 * np.eye(nu), Qf=np.eye(nx)
    )

    # —— (1) N=1：差分项为零，不要求控制增广 ——
    one_weights = np.ones((2, nu, nu))
    penalty = ControlDifferencePenalty(one_weights)
    objective = PlanningObjective(local_cost=local, control_difference=penalty)
    assert objective.requirements(1).needs_control_augmentation is False
    X1 = np.zeros((2, nx))
    U1 = np.zeros((1, nu))
    problem1 = objective.prepare(
        X1, U1, [np.eye(nx)], [np.zeros((nx, nu))]
    )
    assert problem1.control_memory_enabled is False
    assert problem1.Z.shape == (2, nx)

    # —— (2) N=0 被 objective.requirements 明确拒绝（不允许空 Riccati） ——
    with pytest.raises(ValueError):
        objective.requirements(0)

    # —— (3) 只有 weights[2] 非零：horizon=3 激活、horizon=2 不激活 ——
    last_weights = np.zeros((3, nu, nu))
    last_weights[2] = np.eye(nu)
    last_penalty = ControlDifferencePenalty(last_weights)
    last_objective = PlanningObjective(
        local_cost=local, control_difference=last_penalty
    )
    assert last_objective.requirements(2).needs_control_augmentation is False
    assert last_objective.requirements(3).needs_control_augmentation is True
    assert last_penalty.is_active(3) is True
    assert last_penalty.is_active(2) is False

    # —— (4) 工厂的 horizon 校验：objective 非空但 horizon 缺失/非法 ——
    with pytest.raises(ValueError):
        build_solver(backend="python", objective=objective, horizon=None)
    with pytest.raises(ValueError):
        build_solver(backend="python", objective=objective, horizon=0)
    with pytest.raises(ValueError):
        build_solver(backend="python", objective=objective, horizon=2.0)
    # objective 非空时允许 env=None（纯 Python 合成测试）。
    solver = build_solver(
        backend="python", objective=last_objective, horizon=3
    )
    assert solver.horizon == 3


# ──────────────────────────────────────────────────────────────────────
# 合同 3：生产平滑项的控制差分不被丢弃（Q_du 恰好计一次）
# ──────────────────────────────────────────────────────────────────────


def test_production_smoothness_du_not_dropped() -> None:
    """局部目标的控制 Hessian 与差分项 Hessian 在 prepare 中相加；差分只计一次。"""
    nx, nu, horizon = 2, 2, 3
    local = _QuadraticLocalCost(
        Q=np.diag([1.0, 0.5]), R=0.3 * np.eye(nu), Qf=2.0 * np.eye(nx)
    )
    weight = 2.0 * np.eye(nu)
    weights = np.tile(weight, (horizon, 1, 1))
    penalty = ControlDifferencePenalty(weights)
    plain = PlanningObjective(local_cost=local)
    objective = PlanningObjective(local_cost=local, control_difference=penalty)

    rng = np.random.default_rng(20261130)
    X = rng.normal(size=(horizon + 1, nx))
    U = rng.normal(size=(horizon, nu))
    As = [0.9 * np.eye(nx) for _ in range(horizon)]
    Bs = [0.1 * np.ones((nx, nu)) for _ in range(horizon)]

    # —— (1) evaluate：差分项只计一次，且分项和等于总分 ——
    plain_value = plain.evaluate(X, U)
    objective_value = objective.evaluate(X, U)
    difference_value = penalty.cost(U)
    assert difference_value > 0.0
    assert objective_value - plain_value == pytest.approx(
        difference_value, rel=1e-12, abs=_VALUE_TOL
    )
    items = objective.breakdown(X, U)
    assert sum(items.values()) == pytest.approx(
        objective_value, rel=1e-12, abs=1e-9
    )
    plain_items = plain.breakdown(X, U)
    assert sum(items.values()) - sum(plain_items.values()) == pytest.approx(
        difference_value, rel=1e-12, abs=1e-9
    )

    # —— (2) prepare：luu 含 Q_du 贡献（k>=1 加 W_k，k=0 不变） ——
    plain_problem = plain.prepare(X, U, As, Bs)
    objective_problem = objective.prepare(X, U, As, Bs)
    for k in range(horizon):
        local_luu = plain_problem.stage_derivatives[k][4]
        expect = local_luu + (weights[k] if k >= 1 else np.zeros_like(weights[k]))
        np.testing.assert_allclose(
            objective_problem.stage_derivatives[k][4],
            expect,
            rtol=0.0,
            atol=1e-10,
        )
    # 增广 p 块结构存在（差分项激活）。
    assert objective_problem.control_memory_enabled is True
    assert objective_problem.Z.shape == (horizon + 1, nx + nu)
