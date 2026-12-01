"""求解器诊断字段（SolveDiagnostics）覆盖测试。

本文件不导入任何其他测试模块，而是在本地复制最小合成环境与合成目标，
覆盖以下契约面：

- ``last_solve_diagnostics`` 的首次访问异常、冻结性与 17 个字段顺序；
- ``model_stationary``、``iteration_budget``、``no_usable_candidate``、
  ``regularization_failed`` 等终止码与实际诊断取值；
- ``feasibility_scope`` 的三种取值与初始控制投影（``clipped_steps``）；
- ``stationarity_step`` 的正性校验、投影梯度缩放与加性常数不变性；
- 旧版 ``RunningCost`` 路径（无 ``PlanningObjective``）的三/四元组返回值；
- ``build_solver`` 的 horizon/backend 绑定校验（含 C++ 后端能力拒绝）。

本文件只做读断言，不修改求解器实现；若实现行为与任务预期不一致，
测试直接断言实现的实际行为并在注释中说明差异（如实暴露契约问题）。
"""

import dataclasses
import types

import numpy as np
import pytest

from src.ilqt.objectives import ControlDifferencePenalty, PlanningObjective
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import ILQTSolver, SolveDiagnostics, build_solver

# 求解器基础配置（与 tests/test_solver_numerical_contract.py 中的独立副本一致，
# 在本文件内复制以保持测试自包含）。
_SOLVER_CONFIG: dict[str, object] = {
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

# 诊断数据类的字段顺序（必须与 SolveDiagnostics 完全一致）。
_DIAGNOSTIC_FIELD_ORDER: tuple[str, ...] = (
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
)


class _ToyEnv:
    """最小合成线性环境：``x_{k+1} = A x_k + B u_k``。

    只实现求解器所需的 ``RobotEnv`` 子集（状态读写、按状态推进、
    控制盒 ``control_range`` 与模型/数据占位对象），不包含真实动力学。
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        control_range: np.ndarray,
        dt: float = 1.0,
        nq: int | None = None,
    ) -> None:
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.NX = int(self.A.shape[0])
        self.NU = int(self.B.shape[1])
        self.NQ = int(nq) if nq is not None else max(self.NX // 2, 1)
        self.dt = float(dt)
        self.control_range = np.asarray(control_range, dtype=float).copy()
        # 求解器在部分路径上会读取 model/data 属性；合成占位即可。
        self.model = types.SimpleNamespace(
            actuator_ctrlrange=self.control_range.copy(),
        )
        self.data = types.SimpleNamespace(
            qpos=np.zeros(self.NQ),
            qvel=np.zeros(self.NQ),
            ctrl=np.zeros(self.NU),
        )
        self._x = np.zeros(self.NX)
        self.n_step_calls = 0

    def get_arm_state(self) -> np.ndarray:
        """返回当前臂状态副本。"""
        return self._x.copy()

    def set_arm_state(self, x: np.ndarray) -> None:
        """设置当前臂状态。"""
        self._x = np.asarray(x, dtype=float).copy()

    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """从给定状态推进一步（线性映射）。"""
        self.n_step_calls += 1
        return self.A @ x + self.B @ u

    def step(self, u: np.ndarray) -> np.ndarray:
        """按当前状态推进一步并更新内部状态。"""
        self._x = self.step_from_state(self._x, u)
        return self._x

    def update_kinematics(self) -> None:
        """合成环境无运动学更新。"""
        return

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
        """返回全零关节解占位值。"""
        return np.zeros(self.NQ)


class _QuadraticControlCost:
    """控制二次型目标：``0.5 (u - center)^T R (u - center) + constant``。

    曲率契约默认为 ``psd_local_model``（``luu = R`` 半正定），
    用于覆盖 PSD 局部模型与曲率审计路径。
    """

    def __init__(
        self,
        R: np.ndarray,
        nx: int,
        center: np.ndarray | float | None = None,
        constant: float = 0.0,
        curvature_contract: str = "psd_local_model",
    ) -> None:
        self.R = np.asarray(R, dtype=float)
        self.nu = int(self.R.shape[0])
        self.nx = int(nx)
        self.center = None if center is None else np.asarray(center, dtype=float)
        self.constant = float(constant)
        self.curvature_contract = curvature_contract

    def _center_at(self, k: int) -> np.ndarray:
        """返回第 ``k`` 步的控制中心（支持按步中心）。"""
        if self.center is None:
            return np.zeros(self.nu)
        if self.center.ndim == 2:
            return self.center[k]
        return self.center

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        """返回第 ``k`` 步运行代价。"""
        diff = np.asarray(u, dtype=float) - self._center_at(k)
        return float(0.5 * diff @ self.R @ diff + self.constant)

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回第 ``k`` 步运行代价的一阶/二阶导数。"""
        diff = np.asarray(u, dtype=float) - self._center_at(k)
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

    def terminal_derivatives(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """终端代价导数全零。"""
        return np.zeros(self.nx), np.zeros((self.nx, self.nx))

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """返回代价分项（本合成目标只有控制二次项）。"""
        total = sum(self.running_cost(X[k], U[k], k) for k in range(len(U)))
        return {"local_total": float(total)}

    def describe(self) -> tuple[object, ...]:
        """无额外描述项。"""
        return ()


class _DoubleWellCost:
    """负曲率控制目标 ``sum (u^2 - 1)^2``（曲率契约 general_symmetric）。

    ``luu = diag(12 u^2 - 4)`` 在 ``|u| < 1/sqrt(3)`` 时为负定，
    用于触发正则化上界不足（Cholesky 失败）路径。
    """

    def __init__(self, nx: int) -> None:
        self.nx = int(nx)
        self.nu = 1
        self.curvature_contract = "general_symmetric"

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        """返回第 ``k`` 步运行代价。"""
        arr = np.asarray(u, dtype=float)
        return float(np.sum((arr**2 - 1.0) ** 2))

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回第 ``k`` 步运行代价的一阶/二阶导数。"""
        arr = np.asarray(u, dtype=float)
        return (
            np.zeros(self.nx),
            4.0 * arr * (arr**2 - 1.0),
            np.zeros((self.nx, self.nx)),
            np.zeros((self.nu, self.nx)),
            np.diag(12.0 * arr**2 - 4.0),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价为零。"""
        return 0.0

    def terminal_derivatives(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """终端代价导数全零。"""
        return np.zeros(self.nx), np.zeros((self.nx, self.nx))

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """返回代价分项。"""
        total = sum(self.running_cost(X[k], U[k], k) for k in range(len(U)))
        return {"double_well": float(total)}

    def describe(self) -> tuple[object, ...]:
        """无额外描述项。"""
        return ()


# 本文件只使用两类合成目标。
_SyntheticCost = _QuadraticControlCost | _DoubleWellCost


def _control_only_env(horizon: int, nu: int = 1, dt: float = 1.0, nx: int = 2) -> _ToyEnv:
    """构造控制维可配置的合成环境（控制盒 ``[-2, 2]``）。

    Args:
        horizon: 控制步数（仅用于保持与真实环境构造签名一致）。
        nu: 控制维度。
        dt: 步长。
        nx: 状态维度。

    Returns:
        合成环境实例。
    """
    _ = horizon
    return _ToyEnv(
        A=np.eye(nx),
        B=np.zeros((nx, nu)),
        control_range=np.tile([[-2.0, 2.0]], (nu, 1)),
        dt=dt,
        nq=nx // 2,
    )


def _build_toy_solver(
    env: _ToyEnv,
    local: _SyntheticCost,
    horizon: int,
    config: dict[str, object] | None = None,
) -> tuple[ILQTSolver, PlanningObjective]:
    """在合成环境上绑定 ``PlanningObjective`` 并构造 Python 后端求解器。"""
    objective = PlanningObjective(local_cost=local)
    solver = build_solver(
        env=env,
        backend="python",
        objective=objective,
        horizon=horizon,
        config=config,
    )
    return solver, objective


def _baseline_env_and_limits() -> tuple[_ToyEnv, RobotLimits]:
    """构造基线线性环境与机器人限位（用于可行/不可行名义轨迹对照）。"""
    env = _ToyEnv(
        A=np.array([[1.0, 1.0], [0.0, 1.0]]),
        B=np.array([[0.0], [1.0]]),
        control_range=np.array([[-2.0, 2.0]]),
        dt=1.0,
        nq=1,
    )
    limits = RobotLimits(
        q_lower=np.array([-2.0]),
        q_upper=np.array([0.6]),
        qdot_max=np.array([5.0]),
        qddot_max=np.array([100.0]),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )
    return env, limits


def test_last_solve_diagnostics_raises_before_any_solve() -> None:
    """求解前访问诊断属性必须抛 AttributeError，而不是返回占位对象。"""
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, _ = _build_toy_solver(env, local, 2)

    assert hasattr(solver, "last_solve_diagnostics") is False
    with pytest.raises(AttributeError, match="没有诊断可读"):
        _ = solver.last_solve_diagnostics


def test_diagnostics_after_solve_are_frozen_with_exact_fields() -> None:
    """求解后诊断必须是冻结 dataclass，字段与顺序精确等于 17 字段契约。"""
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, _ = _build_toy_solver(env, local, 2)

    _X, _U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=True,
    )
    diag = solver.last_solve_diagnostics

    assert usable is True
    assert type(diag) is SolveDiagnostics
    assert dataclasses.is_dataclass(diag) is True
    assert len(dataclasses.fields(diag)) == 17
    assert tuple(field.name for field in dataclasses.fields(diag)) == _DIAGNOSTIC_FIELD_ORDER
    with pytest.raises(dataclasses.FrozenInstanceError):
        diag.usable = False
    assert diag.backend == "python"
    assert diag.linearization == "fd"
    assert diag.converged is False
    assert diag.nominal_feasible is True
    # R1 M5：fixed（skip_linesearch=True）必须如实标记固定步长接受，
    # 不再伪装成“严格下降”，即使该步实际可能升高成本。
    assert diag.descent_check == "fixed_step"
    assert diag.acceptance_reason == "fixed_step"
    assert diag.candidate_accepted is True
    assert diag.stationarity_kind == "projected_gradient"


def test_two_consecutive_solves_replace_diagnostics() -> None:
    """连续两次求解会整体替换诊断，结果反映最近一次调用而非缓存。"""
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, _ = _build_toy_solver(env, local, 2)
    mu_init = 0.01
    nominal_cost = 2.0 * 0.5 * (0.0 - 0.5) ** 2

    # 第一次：固定步长 alpha=0.5，一步后控制为 0.5*0.5/(1+mu)。
    _X1, U1, cost_history1, usable1 = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=True,
    )
    diag1 = solver.last_solve_diagnostics
    expected_u1 = 0.5 * 0.5 / (1.0 + mu_init)
    np.testing.assert_allclose(U1, expected_u1, rtol=1e-12)
    assert usable1 is True
    assert diag1.candidate_cost == pytest.approx(
        2.0 * 0.5 * (expected_u1 - 0.5) ** 2, rel=1e-12
    )
    assert diag1.clipped_steps == 0
    assert cost_history1[0] == pytest.approx(nominal_cost, rel=1e-12)

    # 第二次：完整线搜索（首个 alpha=1.0），一步后控制为 0.5/(1+mu)。
    _X2, U2, cost_history2, usable2 = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=False,
    )
    diag2 = solver.last_solve_diagnostics
    expected_u2 = 1.0 * 0.5 / (1.0 + mu_init)
    np.testing.assert_allclose(U2, expected_u2, rtol=1e-12)
    assert usable2 is True
    assert diag2 is not diag1
    assert diag2.candidate_cost == pytest.approx(
        2.0 * 0.5 * (expected_u2 - 0.5) ** 2, rel=1e-12
    )
    assert diag2.candidate_cost < diag1.candidate_cost
    assert diag1.candidate_cost != diag2.candidate_cost
    assert cost_history2[0] == pytest.approx(nominal_cost, rel=1e-12)


def test_model_stationary_contract_on_psd_local_objective() -> None:
    """PSD 局部模型 + 固定步长 + fast-linearization 开关下的诊断契约。

    实现说明（如实断言，不弱化）：合成环境没有真实 MuJoCo 模型，
    ``build_solver`` 强制走有限差分，因此 ``linearization`` 暴露为
    ``"fd"`` 而非 ``"fast"``；``stationarity_kind`` 为
    ``"projected_gradient"``；``termination`` 在没有触发驻点判据时
    返回 ``"iteration_budget"``——当前实现中并不存在
    ``"model_stationary"`` 终止码（该名字只对应 stationarity_kind 的
    解析线性化分支）。
    """
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, objective = _build_toy_solver(env, local, 2)
    assert objective.requirements(2).curvature_contract == "psd_local_model"

    _X, _U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=True,
        use_fast_lin=True,
    )
    diag = solver.last_solve_diagnostics

    assert usable is True
    assert diag.usable is True
    assert diag.linearization == "fd"
    assert diag.stationarity_kind == "projected_gradient"
    assert diag.termination == "iteration_budget"
    assert diag.termination != "model_stationary"
    assert diag.converged is False
    # 名义控制 u=0、中心 c=0.5、盒宽 4：投影梯度归一化后为 0.5。
    assert diag.projected_gradient_norm == pytest.approx(0.5, rel=1e-12)
    assert diag.nominal_feasible is True
    assert diag.clipped_steps == 0
    assert diag.regularization_retries == 0
    assert diag.curvature_corrections == 0
    assert diag.candidate_accepted is True
    assert diag.acceptance_reason == "fixed_step"


def test_iteration_budget_keeps_usable_plan_not_converged() -> None:
    """有限迭代预算耗尽时：计划可用、未收敛、终止码为 iteration_budget。"""
    env = _control_only_env(3)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, _ = _build_toy_solver(env, local, 3)

    X, U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.zeros((3, 1)),
        max_iter=1,
        skip_linesearch=True,
    )
    diag = solver.last_solve_diagnostics

    assert usable is True
    assert diag.usable is True
    assert diag.converged is False
    assert diag.termination == "iteration_budget"
    assert diag.candidate_cost is not None
    assert diag.candidate_accepted is True
    assert diag.nominal_feasible is True
    assert diag.stationarity_kind == "projected_gradient"
    assert np.isfinite(X).all()
    assert np.isfinite(U).all()


def test_no_usable_candidate_when_nominal_infeasible() -> None:
    """名义轨迹不可行且所有候选都不可行时：usable=False 且终止码表明无可用候选。"""
    env, _ = _baseline_env_and_limits()
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, _ = _build_toy_solver(env, local, 2)
    tight_limits = RobotLimits(
        q_lower=np.array([-2.0]),
        q_upper=np.array([0.5]),
        qdot_max=np.array([5.0]),
        qddot_max=np.array([100.0]),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )

    X, U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.array([1.0, 0.0]),
        np.zeros((2, 1)),
        max_iter=2,
        skip_linesearch=False,
        limits=tight_limits,
    )
    diag = solver.last_solve_diagnostics

    assert usable is False
    assert diag.usable is False
    assert diag.termination == "no_usable_candidate"
    assert diag.nominal_feasible is False
    assert diag.projected_gradient_norm is None
    assert diag.candidate_cost is None
    assert diag.candidate_accepted is False
    assert diag.feasibility_scope == "limits"
    # 失败时仍回退到名义轨迹，且不得出现非有限值。
    assert np.isfinite(X).all()
    assert np.isfinite(U).all()


def test_regularization_failed_with_tiny_mu_max() -> None:
    """``mu_max`` 过小时正则化上界不足：保留名义计划但终止码为 regularization_failed。"""
    env = _control_only_env(3)
    local = _DoubleWellCost(2)
    solver, _ = _build_toy_solver(
        env,
        local,
        3,
        config={"mu_max": 1e-12, "mu_init": 1.0},
    )

    _X, _U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.full((3, 1), 0.1),
        max_iter=2,
        skip_linesearch=True,
    )
    diag = solver.last_solve_diagnostics

    assert usable is True
    assert diag.usable is True
    assert diag.termination == "regularization_failed"
    assert diag.regularization_retries >= 1
    # 名义控制 u=0.1 的投影梯度归一化：盒宽 4，梯度 4*(0.1^2-1)=-0.396，
    # 归一化后 |v - clip(v - 4*u')| = 0.475。
    assert diag.projected_gradient_norm == pytest.approx(0.475, rel=1e-12)
    expected_nominal_cost = 3.0 * (0.1**2 - 1.0) ** 2
    assert diag.candidate_cost == pytest.approx(expected_nominal_cost, rel=1e-12)
    # R1 M1：候选接受状态与可用性解耦；从未接受任何候选时为 unknown。
    assert diag.candidate_accepted is None
    # 未接受任何下降步：descent_check/acceptance_reason 保持缺省值。
    assert diag.descent_check == "none"
    assert diag.acceptance_reason is None
    assert diag.nominal_feasible is True


def test_regularization_failed_without_nominal_plan() -> None:
    """名义不可行 + 正则化上界不足：usable=False、无候选代价与梯度记录。"""
    env, _ = _baseline_env_and_limits()
    local = _DoubleWellCost(2)
    solver, _ = _build_toy_solver(
        env,
        local,
        2,
        config={"mu_max": 1e-12, "mu_init": 1.0},
    )
    tight_limits = RobotLimits(
        q_lower=np.array([-2.0]),
        q_upper=np.array([0.5]),
        qdot_max=np.array([5.0]),
        qddot_max=np.array([100.0]),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )

    _X, _U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.array([1.0, 0.0]),
        np.full((2, 1), 0.1),
        max_iter=2,
        skip_linesearch=True,
        limits=tight_limits,
    )
    diag = solver.last_solve_diagnostics

    assert usable is False
    # R2-M3：主终止类型必须表达“从未建立可用计划”，内部失败原因另记。
    assert diag.termination == "no_usable_candidate"
    assert diag.acceptance_reason == "regularization_failed"
    assert diag.usable is False
    assert diag.regularization_retries >= 1
    assert diag.nominal_feasible is False
    assert diag.projected_gradient_norm is None
    assert diag.candidate_cost is None
    assert diag.candidate_accepted is None
    assert diag.feasibility_scope == "limits"


def test_mu_init_non_positive_rejected_at_solve() -> None:
    """``mu_init <= 0`` 在求解开始时由实现拒绝并抛 ValueError。"""
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, _ = _build_toy_solver(env, local, 2, config={"mu_init": 0.0})

    with pytest.raises(ValueError, match="mu_init 必须严格 > 0"):
        solver.solve_few_iters(
            env,
            None,
            np.zeros(2),
            np.zeros((2, 1)),
            max_iter=1,
            skip_linesearch=True,
        )


def test_non_positive_regularization_params_rejected() -> None:
    """``mu_max<=0`` / ``mu_min<=0`` 在求解入口被拒绝（B2 补齐的正则化契约）。"""
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)

    solver_max, _ = _build_toy_solver(
        env, local, 2, config={"mu_max": 0.0, "mu_init": 1.0}
    )
    with pytest.raises(ValueError, match="mu_max"):
        solver_max.solve_few_iters(
            env,
            None,
            np.zeros(2),
            np.zeros((2, 1)),
            max_iter=2,
            skip_linesearch=True,
        )

    solver_min, _ = _build_toy_solver(
        env, local, 2, config={"mu_min": 0.0, "mu_max": 10.0}
    )
    with pytest.raises(ValueError, match="mu_min"):
        solver_min.solve_few_iters(
            env,
            None,
            np.zeros(2),
            np.zeros((2, 1)),
            max_iter=2,
            skip_linesearch=True,
        )


def test_feasibility_scope_none_and_command_box() -> None:
    """无控制盒且无 limits → none；仅有控制盒 → command_box。"""
    # 无控制盒、无 limits。
    env_none = _control_only_env(2)
    env_none.control_range = None
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver_none, _ = _build_toy_solver(env_none, local, 2)
    _X_none, _U_none, _cost_none, usable_none = solver_none.solve_few_iters(
        env_none,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=True,
    )
    diag_none = solver_none.last_solve_diagnostics

    assert usable_none is True
    assert diag_none.feasibility_scope == "none"
    assert diag_none.clipped_steps == 0
    assert diag_none.usable is True

    # 仅有控制盒（无 limits）。
    env_box = _control_only_env(2)
    solver_box, _ = _build_toy_solver(env_box, local, 2)
    _X_box, _U_box, _cost_box, usable_box = solver_box.solve_few_iters(
        env_box,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=True,
    )
    diag_box = solver_box.last_solve_diagnostics

    assert usable_box is True
    assert diag_box.feasibility_scope == "command_box"
    assert diag_box.clipped_steps == 0


def test_feasibility_scope_limits_without_control_box() -> None:
    """B2 契约：只要传入 ``limits`` 快照，作用域即记 ``"limits"``。

    控制盒（``env.control_range``）只决定命令维度投影，不决定安全限位
    作用域；无控制盒但有 limits 时也必须如实记录 ``"limits"``。
    """
    feasible_limits = RobotLimits(
        q_lower=np.array([-2.0]),
        q_upper=np.array([2.0]),
        qdot_max=np.array([5.0]),
        qddot_max=np.array([100.0]),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)

    # 有 limits、无控制盒：作用域仍为 limits。
    env_no_box = _control_only_env(2)
    env_no_box.control_range = None
    solver_no_box, _ = _build_toy_solver(env_no_box, local, 2)
    _X1, _U1, _cost1, usable1 = solver_no_box.solve_few_iters(
        env_no_box,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=True,
        limits=feasible_limits,
    )
    diag_no_box = solver_no_box.last_solve_diagnostics

    assert usable1 is True
    assert diag_no_box.feasibility_scope == "limits"
    assert diag_no_box.clipped_steps == 0

    # 同时有控制盒与 limits：作用域为 limits。
    env_box, limits_box = _baseline_env_and_limits()
    solver_box, _ = _build_toy_solver(env_box, local, 2)
    _X2, _U2, _cost2, usable2 = solver_box.solve_few_iters(
        env_box,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=1,
        skip_linesearch=True,
        limits=limits_box,
    )
    diag_box = solver_box.last_solve_diagnostics

    assert usable2 is True
    assert diag_box.feasibility_scope == "limits"
    assert diag_box.nominal_feasible is True


def test_command_box_clips_initial_control_and_reports_steps() -> None:
    """初始控制越界时会被投影到控制盒，且 ``clipped_steps`` 计数真实反映裁剪。"""
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=-5.0)
    solver, _ = _build_toy_solver(env, local, 2)

    _X, U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.full((2, 1), 5.0),
        max_iter=1,
        skip_linesearch=False,
    )
    diag = solver.last_solve_diagnostics

    assert usable is True
    assert diag.feasibility_scope == "command_box"
    # 初始 U=5 被投影到上界 2；候选步再次越界被投影到 -2，两步均计裁剪。
    assert diag.clipped_steps == 2
    assert np.all(U <= 2.0)
    assert np.all(U >= -2.0)
    np.testing.assert_allclose(U, -2.0, rtol=1e-12)
    # 候选 u=-2、中心 c=-5、两步：2 * 0.5 * 9 = 9。
    assert diag.candidate_cost == pytest.approx(9.0, rel=1e-12)
    assert diag.candidate_accepted is True
    assert diag.descent_check == "strict_descent"


def test_stationarity_step_non_positive_rejected() -> None:
    """``stationarity_step <= 0`` 在构造求解器时必须抛 ValueError。"""
    with pytest.raises(ValueError, match="stationarity_step 必须 > 0"):
        ILQTSolver({**_SOLVER_CONFIG, "stationarity_step": 0.0})
    with pytest.raises(ValueError, match="stationarity_step 必须 > 0"):
        ILQTSolver({**_SOLVER_CONFIG, "stationarity_step": -1e-3})

    env = _control_only_env(2)
    objective = PlanningObjective(
        local_cost=_QuadraticControlCost(np.eye(1), 2, center=0.5)
    )
    with pytest.raises(ValueError, match="stationarity_step 必须 > 0"):
        build_solver(
            env=env,
            backend="python",
            objective=objective,
            horizon=2,
            config={"stationarity_step": 0.0},
        )


def test_stationarity_step_scales_projected_gradient() -> None:
    """同一名义问题下，``stationarity_step`` 只改变投影梯度的尺度（1/step）。"""
    env = _control_only_env(1)
    local = _QuadraticControlCost(np.array([[1000.0]]), 2, center=1.5)
    default_solver, _ = _build_toy_solver(env, local, 1)
    small_solver, _ = _build_toy_solver(
        env, local, 1, config={"stationarity_step": 1e-3}
    )
    U_init = np.array([[0.5]])

    _X1, U1, _cost1, usable1 = default_solver.solve_few_iters(
        env, None, np.zeros(2), U_init, max_iter=1, skip_linesearch=True
    )
    diag_default = default_solver.last_solve_diagnostics
    _X2, U2, _cost2, usable2 = small_solver.solve_few_iters(
        env, None, np.zeros(2), U_init, max_iter=1, skip_linesearch=True
    )
    diag_small = small_solver.last_solve_diagnostics

    assert usable1 is True and usable2 is True
    assert diag_default.converged is False and diag_small.converged is False
    assert diag_default.termination == "iteration_budget"
    assert diag_small.termination == "iteration_budget"
    # 盒宽 4，控制梯度 1000*(0.5-1.5)=-1000：default 归一化 0.375，
    # step=1e-3 时按 1/step 放大到 375。
    assert diag_default.projected_gradient_norm == pytest.approx(0.375, rel=1e-12)
    assert diag_small.projected_gradient_norm == pytest.approx(375.0, rel=1e-12)
    assert diag_small.projected_gradient_norm / diag_default.projected_gradient_norm == (
        pytest.approx(1.0 / 1e-3, rel=1e-9)
    )
    # 缩放只影响诊断尺度，不影响候选计划本身。
    assert diag_small.candidate_cost == pytest.approx(
        diag_default.candidate_cost, rel=1e-12
    )
    np.testing.assert_allclose(U1, U2, rtol=1e-12)


def test_stationarity_decision_independent_of_additive_constant() -> None:
    """投影梯度与驻点判定不得除以总代价：+1e9 常数不改变 usable/converged。"""
    env = _control_only_env(3)
    center = np.ones((3, 1))
    U_init = np.array([[0.0], [0.2], [-0.1]])
    plain_solver, _ = _build_toy_solver(
        env, _QuadraticControlCost(np.eye(1), 2, center=center), 3
    )
    big_solver, _ = _build_toy_solver(
        env,
        _QuadraticControlCost(np.eye(1), 2, center=center, constant=1e9),
        3,
    )

    _X1, U1, _cost1, usable1 = plain_solver.solve_few_iters(
        env, None, np.zeros(2), U_init, max_iter=1, skip_linesearch=True
    )
    diag_plain = plain_solver.last_solve_diagnostics
    _X2, U2, _cost2, usable2 = big_solver.solve_few_iters(
        env, None, np.zeros(2), U_init, max_iter=1, skip_linesearch=True
    )
    diag_big = big_solver.last_solve_diagnostics

    assert usable1 is True and usable2 is True
    assert diag_plain.usable is True and diag_big.usable is True
    assert diag_plain.converged is False and diag_big.converged is False
    assert diag_plain.termination == "iteration_budget"
    assert diag_big.termination == "iteration_budget"
    # 名义控制 [0, 0.2, -0.1] 对中心 1 的投影梯度归一化值。
    assert diag_plain.projected_gradient_norm == pytest.approx(0.525, rel=1e-12)
    assert diag_big.projected_gradient_norm == pytest.approx(
        diag_plain.projected_gradient_norm, rel=1e-12
    )
    assert diag_big.projected_gradient_norm == pytest.approx(0.525, rel=1e-12)
    np.testing.assert_allclose(U1, U2, rtol=1e-12)
    # 常数只进入代价绝对值，每步 +1e9、共 3 步。
    assert diag_big.candidate_cost - diag_plain.candidate_cost == pytest.approx(
        3e9, rel=1e-12
    )


def test_legacy_running_cost_solve_path() -> None:
    """无 PlanningObjective 的旧版 RunningCost 路径：三/四元组返回与诊断一致。"""
    legacy_config = {**_SOLVER_CONFIG, "horizon": 2, "max_iter": 10}
    env = _control_only_env(2)
    cost_fn = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver = ILQTSolver(legacy_config, use_analytical=False)

    result = solver.solve(env, cost_fn, np.zeros(2), np.zeros((2, 1)))
    assert isinstance(result, tuple)
    assert len(result) == 3
    X, U, cost_history = result
    assert X.shape == (3, env.NX)
    assert U.shape == (2, env.NU)
    assert isinstance(cost_history, list)
    assert len(cost_history) >= 1
    diag_solve = solver.last_solve_diagnostics
    assert isinstance(diag_solve, SolveDiagnostics)
    assert diag_solve.backend == "python"
    assert diag_solve.linearization == "fd"
    assert diag_solve.termination in {"iteration_budget", "search_stalled", "stationarity"}
    assert diag_solve.stationarity_kind == "not_checked"
    assert diag_solve.descent_check == "legacy_forward_pass"
    assert diag_solve.nominal_feasible is True
    assert diag_solve.feasibility_scope == "command_box"
    assert diag_solve.usable is True
    assert diag_solve.candidate_accepted is True
    assert diag_solve.candidate_cost == pytest.approx(cost_history[-1], rel=1e-12)

    # 固定步长版本（use_fast_lin 在旧版路径上生效）返回四元组。
    result_few = solver.solve_few_iters(
        env,
        cost_fn,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=3,
        skip_linesearch=True,
        use_fast_lin=True,
    )
    assert isinstance(result_few, tuple)
    assert len(result_few) == 4
    X_few, U_few, cost_history_few, success = result_few
    assert isinstance(success, bool)
    assert X_few.shape == (3, env.NX)
    assert U_few.shape == (2, env.NU)
    assert len(cost_history_few) >= 1
    diag_few = solver.last_solve_diagnostics
    assert diag_few.usable == success
    assert diag_few.candidate_accepted == success
    assert diag_few.termination in {
        "iteration_budget",
        "search_stalled",
        "stationarity",
    }
    assert diag_few.converged is False
    assert diag_few.linearization == "fd"
    assert diag_few.descent_check == "legacy_forward_pass"

    # 完整线搜索版本同样返回四元组，且诊断 usable 与第 4 个返回值一致。
    result_linesearch = solver.solve_few_iters(
        env,
        cost_fn,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=3,
        skip_linesearch=False,
    )
    assert isinstance(result_linesearch, tuple)
    assert len(result_linesearch) == 4
    success_linesearch = result_linesearch[-1]
    assert isinstance(success_linesearch, bool)
    assert solver.last_solve_diagnostics.usable == success_linesearch


def test_solver_binding_rules_and_horizon_validation() -> None:
    """``build_solver`` 的 horizon 类型/范围与 C++ 后端能力拒绝契约。"""
    augmented = PlanningObjective(
        local_cost=_QuadraticControlCost(np.eye(2), 2, center=0.5),
        control_difference=ControlDifferencePenalty(np.ones((3, 2, 2))),
    )

    with pytest.raises(ValueError, match="绑定 PlanningObjective 时必须显式给出 horizon"):
        build_solver(backend="python", objective=augmented, horizon=None)
    with pytest.raises(ValueError, match="绑定 PlanningObjective 时必须显式给出 horizon"):
        ILQTSolver(_SOLVER_CONFIG, objective=augmented)

    for bad_horizon, message in (
        (0, "horizon 必须 >= 1"),
        (True, "horizon 必须是整数，实际 bool"),
        (2.0, "horizon 必须是整数，实际 float"),
        (-3, "horizon 必须 >= 1"),
    ):
        with pytest.raises(ValueError, match=message):
            build_solver(
                backend="python",
                objective=augmented,
                horizon=bad_horizon,
            )

    # 显式要求 C++ 后端但目标声明需要 Python 专属能力：必须在进入内核前拒绝。
    with pytest.raises(ValueError, match="Python 专属能力"):
        build_solver(backend="cpp", objective=augmented, horizon=3)
    with pytest.raises(ValueError, match="needs_control_augmentation=True"):
        build_solver(backend="cpp", objective=augmented, horizon=3)
    with pytest.raises(ValueError, match="禁止在 C\\+\\+ 内核前静默丢弃目标能力"):
        build_solver(backend="cpp", objective=augmented, horizon=3)

    # 显式要求 C++ 后端但环境不兼容旧六维内核：同样在构造阶段拒绝。
    dense_env = _control_only_env(2)
    plain_objective = PlanningObjective(
        local_cost=_QuadraticControlCost(np.eye(1), 2, center=0.5)
    )
    with pytest.raises(ValueError, match="与旧六维内核不兼容"):
        build_solver(
            env=dense_env,
            backend="cpp",
            objective=plain_objective,
            horizon=2,
        )


def test_cpp_backend_diagnostics_container_contract() -> None:
    """C++ 后端构造级契约：外部诊断是 ``SolveDiagnostics | None`` 同一合同。

    说明：C++ 求解循环需要真实 MuJoCo ``model``/``data`` 指针，本文件的
    合成 ``_ToyEnv`` 无法驱动其内核，因此这里只断言构造级 API：

    - ``last_solve_diagnostics`` 在首次 solve 之前为 ``None``，类型注解指向
      与 Python 入口共享的冻结 dataclass ``SolveDiagnostics``（不再是 dict）；
    - 后端内部明细 dict 单独保存在 ``last_backend_diagnostics``，同样初始为
      ``None``，不进入对外诊断合同；
    - 实例仍来自 ``src.cpp.solver_cpp``。

    实际 solve 的字段映射与拒绝路径由 ``tests/test_solver_cpp_diagnostics.py``
    在真实 MuJoCo 环境上覆盖；本测试不伪造内核调用，也不在缺少扩展时静默跳过。
    """
    from src.cpp import solver_cpp as cpp_solver_cpp

    if not bool(getattr(cpp_solver_cpp, "_CPP_AVAILABLE", False)):
        # 显式要求 C++ 后端且扩展不可用：必须抛 ValueError，不得静默回退。
        with pytest.raises(ValueError, match="C\\+\\+ 扩展模块不可用"):
            build_solver(backend="cpp", horizon=2)
        return

    solver = build_solver(backend="cpp", horizon=2)
    assert isinstance(solver, cpp_solver_cpp.ILQTSolver)
    # 对外诊断容器与 Python 入口一致：SolveDiagnostics | None，不是 dict。
    assert solver.last_solve_diagnostics is None
    assert isinstance(solver.last_solve_diagnostics, SolveDiagnostics) is False
    # 后端内部明细 dict 独立保存，不混入对外诊断。
    assert solver.last_backend_diagnostics is None


def test_zero_iteration_budget_is_explicit() -> None:
    """``max_iter=0`` 的显式行为：不做迭代，仅返回名义计划并如实记录诊断。"""
    env = _control_only_env(2)
    local = _QuadraticControlCost(np.eye(1), 2, center=0.5)
    solver, _ = _build_toy_solver(env, local, 2)

    _X, U, cost_history, usable = solver.solve_few_iters(
        env,
        None,
        np.zeros(2),
        np.zeros((2, 1)),
        max_iter=0,
        skip_linesearch=True,
    )
    diag = solver.last_solve_diagnostics

    # 名义轨迹可行：预算为 0 时仍返回名义计划（usable=True），但从未评估梯度。
    assert usable is True
    assert diag.usable is True
    assert diag.converged is False
    assert diag.termination == "iteration_budget"
    assert diag.stationarity_kind == "not_checked"
    assert diag.projected_gradient_norm is None
    # R1 M1：零预算从未接受候选，accepted 记为 unknown 而不是复用 usable。
    assert diag.candidate_accepted is None
    assert diag.candidate_cost == pytest.approx(0.25, rel=1e-12)
    assert diag.descent_check == "none"
    assert diag.acceptance_reason is None
    assert diag.nominal_feasible is True
    assert np.array_equal(U, np.zeros((2, 1)))
    assert cost_history == [pytest.approx(0.25, rel=1e-12)]
