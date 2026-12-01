"""R2 集中审查剩余求解状态合同反例（M1/M2/M3）。

本文件由 R2-math 的独立反例驱动，锁定三个仍开放的合同：

- R2-M1：C++ 目标求解必须保留真实未下降候选成本与接受/拒绝事实；
  无状态约束的连续未下降应为 ``search_stalled``，只有真实约束挡住
  候选时才记 ``constraint_stalled``；``usable`` 仍表示旧有效计划可用。
- R2-M2：后向正则化失败的重试必须在本优化迭代内完成，重试次数单独
  累计，不消耗优化迭代/前向拒绝预算；``mu_max`` 到达时有限退出。
- R2-M3：Python 两个公开入口在从未建立可用计划时，主要终止类型必须
  是 ``no_usable_candidate``（与预算大小无关）。

C++ 用例使用真实 ``PlanningEnv`` 与本树已编译扩展；扩展未构建时显式
失败并给出构建命令，不静默 skip。所有目标均为精确导数，不调权重。
"""

from __future__ import annotations

import contextlib
import signal

import numpy as np
import pytest

from src.cpp import solver_cpp as cpp_solver_cpp
from src.ilqt.objectives import PlanningObjective
from src.ilqt.objectives.reporting import build_objective_report
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import ILQTSolver, build_solver

_CPP_IMPORT_ERROR: BaseException | None = None
try:  # pragma: no cover - 环境相关
    from src.cpp.iLQR_Core import backward_pass as _cpp_backward_pass  # noqa: F401
except (ImportError, ModuleNotFoundError) as _exc:  # pragma: no cover
    _CPP_IMPORT_ERROR = _exc


@pytest.fixture(autouse=True)
def _require_cpp_extension() -> None:
    """C++ 扩展不可用时让每个用例以明确信息失败。"""
    if _CPP_IMPORT_ERROR is not None:
        pytest.fail(
            "需要已编译的 C++ 扩展 src.cpp.iLQR_Core（导入失败："
            f"{_CPP_IMPORT_ERROR}）。请先在本工作树运行 "
            "`python setup.py build_ext --inplace` 后重跑测试。",
            pytrace=False,
        )


# ---------------------------------------------------------------------------
# 精确导数目标（纯控制 / 状态跟踪）
# ---------------------------------------------------------------------------


class _ExpControlLocalCost:
    """J(U)=Σ(exp(u)-u)，精确梯度 exp(u)-1、Hessian diag(exp(u))。"""

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        self.zero_x = np.zeros(self.nx)
        self.zero_xx = np.zeros((self.nx, self.nx))
        self.zero_ux = np.zeros((self.nu, self.nx))

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        del x, k
        return float(np.sum(np.exp(u) - u))

    def running_derivatives(self, x: np.ndarray, u: np.ndarray, k: int):
        del x, k
        return (
            self.zero_x,
            np.exp(u) - 1.0,
            self.zero_xx,
            self.zero_ux,
            np.diag(np.exp(u)),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        del x
        return 0.0

    def terminal_derivatives(self, x: np.ndarray):
        del x
        return self.zero_x, self.zero_xx

    def breakdown(self, x: np.ndarray, u: np.ndarray) -> dict[str, float]:
        del x, u
        return {}

    def describe(self) -> str:
        return "r2_exp_control"


class _LinearControlLocalCost:
    """J(U)=ΣΣu，阶段/终端 Hessian 全 0（合法 PSD）。"""

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        self.zero_x = np.zeros(self.nx)
        self.zero_xx = np.zeros((self.nx, self.nx))
        self.zero_ux = np.zeros((self.nu, self.nx))
        self.zero_uu = np.zeros((self.nu, self.nu))
        self.ones_u = np.ones(self.nu)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        del x, k
        return float(np.sum(u))

    def running_derivatives(self, x: np.ndarray, u: np.ndarray, k: int):
        del x, u, k
        return (
            self.zero_x,
            self.ones_u,
            self.zero_xx,
            self.zero_ux,
            self.zero_uu,
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        del x
        return 0.0

    def terminal_derivatives(self, x: np.ndarray):
        del x
        return self.zero_x, self.zero_xx

    def breakdown(self, x: np.ndarray, u: np.ndarray) -> dict[str, float]:
        del x, u
        return {}

    def describe(self) -> str:
        return "r2_linear_control"


class _JointTrackingLocalCost:
    """J=0.5Σ||q-q_target||²，精确导数；用于构造约束挡候选反例。"""

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int, nq: int, target: np.ndarray) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        self.nq = int(nq)
        self.target = np.asarray(target, dtype=np.float64)
        self.l_xx = np.zeros((self.nx, self.nx))
        self.l_xx[: self.nq, : self.nq] = np.eye(self.nq)
        self.l_ux = np.zeros((self.nu, self.nx))
        self.l_uu = np.zeros((self.nu, self.nu))

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        del u, k
        diff = x[: self.nq] - self.target
        return 0.5 * float(diff @ diff)

    def running_derivatives(self, x: np.ndarray, u: np.ndarray, k: int):
        del u, k
        l_x = np.zeros(self.nx)
        l_x[: self.nq] = x[: self.nq] - self.target
        return l_x, np.zeros(self.nu), self.l_xx, self.l_ux, self.l_uu

    def terminal_cost(self, x: np.ndarray) -> float:
        diff = x[: self.nq] - self.target
        return 0.5 * float(diff @ diff)

    def terminal_derivatives(self, x: np.ndarray):
        g = np.zeros(self.nx)
        g[: self.nq] = x[: self.nq] - self.target
        return g, self.l_xx

    def breakdown(self, x: np.ndarray, u: np.ndarray) -> dict[str, float]:
        del u
        diff = x[: self.nq] - self.target
        return {"joint_tracking": 0.5 * float(diff @ diff)}

    def describe(self) -> str:
        return "r2_joint_tracking"


# ---------------------------------------------------------------------------
# C++ 目标模式入口（M1/M2）
# ---------------------------------------------------------------------------

_CPP_CONFIG: dict[str, object] = {
    "max_iter": 3,
    "tol": 1e-9,
    "horizon": 1,
    "mu_min": 1e-6,
    "mu_max": 1e10,
    "mu_init": 0.01,
    "delta_0": 2.0,
    "alpha_list": [1.0, 0.5],
    "lin_eps": 1e-6,
    "stationarity_step": 1.0,
    "stationarity_tol": 1e-9,
}


def _make_cpp_solver(
    objective: PlanningObjective,
    horizon: int,
    **overrides: object,
) -> cpp_solver_cpp.CppILQTSolver:
    """通过 ``build_solver`` 构造 C++ 目标求解器。"""
    config = dict(_CPP_CONFIG)
    config["horizon"] = int(horizon)
    config.update(overrides)
    env = PlanningEnv()
    solver = build_solver(
        env=env,
        backend="cpp",
        config=config,
        objective=objective,
        horizon=horizon,
    )
    assert isinstance(solver, cpp_solver_cpp.CppILQTSolver)
    return solver


def _run_cpp_entry(
    solver: cpp_solver_cpp.CppILQTSolver,
    entry: str,
    *,
    max_iter: int,
    skip_linesearch: bool = False,
    limits: RobotLimits | None = None,
    u_init_value: float = -3.0,
):
    """按公开入口调用 C++ 求解器，返回 (X, U, costs, usable, diag)。"""
    env = PlanningEnv()
    horizon = int(solver.horizon)
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.full(
        (horizon, env.NU), float(u_init_value), dtype=np.float64
    )
    if entry == "few":
        result = solver.solve_few_iters(
            env,
            None,
            x0,
            U_init,
            max_iter=max_iter,
            skip_linesearch=skip_linesearch,
            limits=limits,
        )
        X, U, costs, usable = result
    elif entry == "solve":
        X, U, costs = solver.solve(env, None, x0, U_init, limits=limits)
        usable = bool(solver.last_solve_diagnostics.usable)
    else:  # pragma: no cover - 参数化保护
        raise AssertionError(entry)
    diag = solver.last_solve_diagnostics
    return X, U, costs, usable, diag


@pytest.mark.parametrize("entry", ["few", "solve"])
def test_r2_m1_finite_rejected_candidate_facts_are_kept(entry: str) -> None:
    """有限未下降候选不得被抹为 None/inf，也不得误报约束停滞。"""
    env = PlanningEnv()
    horizon = 1
    objective = PlanningObjective(
        local_cost=_ExpControlLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(
        objective,
        horizon,
        mu_init=0.01,
        mu_min=1e-6,
        mu_max=1e10,
        delta_0=2.0,
    )

    X, U, costs, usable, diag = _run_cpp_entry(
        solver, entry, max_iter=3,
    )

    assert usable is True
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(U))
    # 基线为 U_init=-3 的有限名义成本，而不是被拒候选的回填值。
    baseline = float(costs[0])
    assert np.isfinite(baseline)
    raw = solver.last_backend_diagnostics
    assert raw is not None
    finite_candidates = [
        float(c) for c in raw["candidate_costs"] if c is not None
    ]
    assert finite_candidates, "必须保留真实有限候选成本"
    assert any(c > baseline for c in finite_candidates)
    # 至少有一条真实候选被记录为拒绝（未下降），而不是全部被抹掉。
    assert any(
        reason and "descent" in str(reason).lower()
        for reason in raw["forward_rejections"]
    )
    assert diag.candidate_cost is not None
    assert float(diag.candidate_cost) > baseline
    assert diag.candidate_accepted is False
    # 无状态约束，搜索未下降应记 search_stalled，不得误报约束停滞。
    assert diag.termination == "search_stalled"
    assert diag.usable is True


@pytest.mark.parametrize("entry", ["few", "solve"])
def test_r2_m1_real_constraints_blocking_candidates_still_report_stalled(
    entry: str,
) -> None:
    """真实 limits 挡住全部候选时，仍以 constraint_stalled 表达。"""
    env = PlanningEnv()
    horizon = 1
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    nq = int(env.NQ)
    q0 = x0[:nq].copy()
    ctrl = env.model.actuator_ctrlrange[: env.NU]
    limits = RobotLimits(
        q_lower=q0 - 0.01,
        q_upper=q0 + 0.01,
        qdot_max=np.full(nq, 1.0e6),
        qddot_max=np.full(nq, 1.0e12),
        u_min=np.asarray(ctrl[:, 0], dtype=np.float64),
        u_max=np.asarray(ctrl[:, 1], dtype=np.float64),
    )
    objective = PlanningObjective(
        local_cost=_PreferredControlLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(
        objective,
        horizon,
        mu_init=0.01,
        mu_min=1e-6,
        mu_max=1e10,
        delta_0=2.0,
    )

    X, U, _costs, usable, diag = _run_cpp_entry(
        solver, entry, max_iter=3, skip_linesearch=True, limits=limits,
        u_init_value=0.0,
    )

    assert usable is True
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(U))
    assert diag.termination == "constraint_stalled"
    assert diag.projected_gradient_norm is not None
    assert float(diag.projected_gradient_norm) > 1e-9


@pytest.mark.parametrize("entry", ["few", "solve"])
def test_r2_m2_backward_regularization_retry_within_one_iteration(
    entry: str,
) -> None:
    """后向正则化重试不消耗优化预算：budget=1 仍需完成真实前向改善。"""
    env = PlanningEnv()
    horizon = 1
    objective = PlanningObjective(
        local_cost=_LinearControlLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(
        objective,
        horizon,
        max_iter=1,
        mu_init=1e-14,
        mu_min=1e-14,
        mu_max=1.0,
        delta_0=2.0,
    )

    X, U, costs, usable, diag = _run_cpp_entry(
        solver, entry, max_iter=1, skip_linesearch=False,
    )

    assert usable is True
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(U))
    raw = solver.last_backend_diagnostics
    assert raw is not None
    assert int(raw["regularization_retries"]) >= 6
    assert int(diag.regularization_retries) >= 6
    # 重试不得被记成额外优化迭代。
    assert raw["iterations"] == 1
    assert diag.termination != "regularization_failed"
    assert len(costs) >= 2
    assert float(costs[-1]) < float(costs[0])


# ---------------------------------------------------------------------------
# Python 入口（M3）
# ---------------------------------------------------------------------------


class _ToyEnv:
    """二维线性纯 numpy 环境（不加载 MuJoCo 模型）。"""

    NQ = 1
    NX = 2
    NU = 1

    def __init__(self) -> None:
        self.dt = 1.0
        self.model = type(
            "Model",
            (),
            {"actuator_ctrlrange": np.array([[-2.0, 2.0]])},
        )()
        self.data = type("Data", (), {"qpos": np.zeros(2)})()

    def get_arm_state(self) -> np.ndarray:
        return np.array([1.0, 0.0])

    def set_arm_state(self, x: np.ndarray) -> None:
        del x

    def update_kinematics(self) -> None:
        return None

    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        A = np.array([[1.0, 1.0], [0.0, 1.0]])
        B = np.array([[0.0], [1.0]])
        return A @ x + B @ u

    def step(self, u: np.ndarray) -> None:
        del u

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3)

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3)

    def get_ee_jacp(self) -> np.ndarray:
        return np.zeros((3, self.NX))

    def jacr(self) -> np.ndarray:
        return np.zeros((3, self.NX))

    def normal(self) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0])

    def solve_ik(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


class _QuadraticControlCost:
    """J=.5Σu²（无状态代价），精确导数。"""

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        self.zero_x = np.zeros(self.nx)
        self.zero_xx = np.zeros((self.nx, self.nx))
        self.zero_ux = np.zeros((self.nu, self.nx))
        self.eye_u = np.eye(self.nu)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        del x, k
        return 0.5 * float(u @ u)

    def running_derivatives(self, x: np.ndarray, u: np.ndarray, k: int):
        del x, k
        return self.zero_x, u, self.zero_xx, self.zero_ux, self.eye_u

    def terminal_cost(self, x: np.ndarray) -> float:
        del x
        return 0.0

    def terminal_derivatives(self, x: np.ndarray):
        del x
        return self.zero_x, self.zero_xx

    def breakdown(self, x: np.ndarray, u: np.ndarray) -> dict[str, float]:
        del x, u
        return {}

    def describe(self) -> str:
        return "r2_python_quadratic_control"


def _python_never_usable_limits() -> RobotLimits:
    """初始 q=1.0 已高于上限 0.5，且一步后 q 恒为 1.0：从未可行。"""
    return RobotLimits(
        q_lower=np.array([-2.0]),
        q_upper=np.array([0.5]),
        qdot_max=np.array([5.0]),
        qddot_max=np.array([100.0]),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )


def _build_python_solver(
    budget: int,
) -> tuple[ILQTSolver, _ToyEnv, PlanningObjective]:
    env = _ToyEnv()
    horizon = 2
    objective = PlanningObjective(
        local_cost=_QuadraticControlCost(env.NX, env.NU)
    )
    solver = build_solver(
        env=env,
        backend="python",
        config={
            "max_iter": int(budget),
            "tol": 1e-9,
            "horizon": horizon,
            "mu_min": 1e-6,
            "mu_max": 1e10,
            "mu_init": 0.01,
            "delta_0": 1.6,
            "alpha_list": [1.0, 0.5],
            "lin_eps": 1e-6,
        },
        objective=objective,
        horizon=horizon,
    )
    assert isinstance(solver, ILQTSolver)
    return solver, env, objective


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 5])
def test_r2_m3_python_never_usable_plan_reports_no_usable_candidate(
    budget: int,
) -> None:
    """从未建立可用计划时，任意预算都以 no_usable_candidate 表示。"""
    solver, env, objective = _build_python_solver(budget)
    limits = _python_never_usable_limits()
    x0 = env.get_arm_state()
    U0 = np.zeros((2, env.NU))

    Xa, Ua, _costs, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=budget, limits=limits,
    )
    diag = solver.last_solve_diagnostics

    assert usable is False
    assert diag.usable is False
    assert diag.converged is False
    assert diag.termination == "no_usable_candidate"
    assert np.all(np.isfinite(Xa)) and np.all(np.isfinite(Ua))


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 5])
def test_r2_m3_python_solve_entry_never_usable_plan(budget: int) -> None:
    """``solve`` 入口同样以 no_usable_candidate 表达从未建立可用计划。"""
    solver, env, objective = _build_python_solver(budget)
    limits = _python_never_usable_limits()
    x0 = env.get_arm_state()
    U0 = np.zeros((2, env.NU))

    Xa, Ua, _costs = solver.solve(env, objective, x0, U0, limits=limits)
    diag = solver.last_solve_diagnostics

    assert diag.usable is False
    assert diag.termination == "no_usable_candidate"
    assert np.all(np.isfinite(Xa)) and np.all(np.isfinite(Ua))

class _PreferredControlLocalCost:
    """J(U)=Σ 0.5 * ||u - 1||²，精确导数且 U=0 处梯度非零。"""

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        self.zero_x = np.zeros(self.nx)
        self.zero_xx = np.zeros((self.nx, self.nx))
        self.zero_ux = np.zeros((self.nu, self.nx))

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        """返回阶段成本 0.5 * ||u - 1||²。"""
        del x, k
        diff = np.asarray(u, dtype=np.float64) - 1.0
        return float(0.5 * float(diff @ diff))

    def running_derivatives(self, x: np.ndarray, u: np.ndarray, k: int):
        """返回精确阶段导数。"""
        del x, k
        diff = np.asarray(u, dtype=np.float64) - 1.0
        return (self.zero_x, diff, self.zero_xx, self.zero_ux, np.eye(self.nu))

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端成本为零。"""
        del x
        return 0.0

    def terminal_derivatives(self, x: np.ndarray):
        """终端导数为零。"""
        del x
        return self.zero_x, self.zero_xx

    def breakdown(self, x: np.ndarray, u: np.ndarray) -> dict[str, float]:
        """返回空分项映射（单一控制项）。"""
        del x, u
        return {}

    def describe(self) -> str:
        """返回稳定的目标描述。"""
        return "r2_preferred_control"


# ---------------------------------------------------------------------------
# R3 集中审查剩余反例（R3-M1/R3-M2）
# ---------------------------------------------------------------------------


class _ExpControlOffsetLocalCost(_ExpControlLocalCost):
    """J(U)=Σ(exp(u)-u)+1e9；常数项不改变梯度/Hessian 与下降比较。"""

    _offset = 1.0e9

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        """返回带控制无关常数的凸目标值。"""
        return super().running_cost(x, u, k) + self._offset


@contextlib.contextmanager
def _deadline(seconds: float):
    """用 SIGALRM 给求解设置硬时限，防止回归时 pytest 挂死。"""

    def _raise_timeout(signum: int, frame: object) -> None:
        del signum, frame
        raise TimeoutError(f"求解未在 {seconds:.1f}s 内返回")

    previous = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("entry", ["few", "solve"])
def test_r3_m1_last_rejected_candidate_reports_no_descent(entry: str) -> None:
    """先接受后拒绝：descent_check 必须来自末次候选的实际比较。"""
    env = PlanningEnv()
    horizon = 1
    objective = PlanningObjective(
        local_cost=_ExpControlOffsetLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(
        objective,
        horizon,
        max_iter=20,
        mu_init=0.01,
        mu_min=1e-6,
        mu_max=1e10,
        delta_0=2.0,
    )

    X, U, costs, usable, diag = _run_cpp_entry(
        solver, entry, max_iter=20, u_init_value=0.1,
    )

    raw = solver.last_backend_diagnostics
    assert raw is not None
    accepted = [bool(value) for value in raw["accepted"]]
    assert any(accepted), "反例要求先出现接受步"
    assert accepted[-1] is False, "反例要求最后候选被拒绝"
    assert usable is True
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(U))
    # 最后接受后建立的有效成本基线（costs[-1] 即当前计划成本）。
    baseline = float(costs[-1])
    assert diag.candidate_accepted is False
    assert diag.candidate_cost is not None
    assert abs(float(diag.candidate_cost) - baseline) <= 1e-6
    assert diag.termination == "search_stalled"
    assert diag.descent_check == "no_descent"

    report = build_objective_report(
        spec=None,
        inputs=None,
        context=None,
        objective=None,
        diagnostics=diag,
        status="ok",
        reason=None,
    )
    assert report.descent_check == "no_descent"
    assert report.candidate_accepted is False


@pytest.mark.parametrize("entry", ["few", "solve"])
def test_r3_m1_all_reject_case_reports_no_descent(entry: str) -> None:
    """从未接受的全拒反例也必须明确 no_descent，而不是继承 none。"""
    env = PlanningEnv()
    horizon = 1
    objective = PlanningObjective(
        local_cost=_ExpControlLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(
        objective,
        horizon,
        max_iter=1,
        mu_init=0.01,
        mu_min=1e-6,
        mu_max=1e10,
        delta_0=2.0,
    )

    _X, _U, costs, usable, diag = _run_cpp_entry(
        solver, entry, max_iter=1, u_init_value=-3.0,
    )

    raw = solver.last_backend_diagnostics
    assert raw is not None
    assert all(not bool(value) for value in raw["accepted"])
    assert usable is True
    assert diag.candidate_accepted is False
    # budget=1 时预算先耗尽；只要从未接受，主终止就不得声称停滞。
    assert diag.termination in {"iteration_budget", "search_stalled"}
    assert diag.candidate_cost is not None
    assert float(diag.candidate_cost) > float(costs[-1])
    assert diag.descent_check == "no_descent"


@pytest.mark.parametrize("entry", ["few"])
def test_r3_m1_fixed_step_acceptance_reason_preserved(entry: str) -> None:
    """fixed 策略的接受事实仍记为 fixed_step（不被 R3-M1 修复改写）。

    ``solve()`` 契约固定使用线搜索（skip_linesearch=False），fixed 语义由
    ``solve_few_iters(skip_linesearch=True)`` 这一公开入口承载，因此这里只
    覆盖 ``few`` 入口；两个公开入口的候选事实另由上面两例共同覆盖。
    """
    env = PlanningEnv()
    horizon = 1
    objective = PlanningObjective(
        local_cost=_PreferredControlLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(
        objective,
        horizon,
        max_iter=2,
        mu_init=0.01,
        mu_min=1e-6,
        mu_max=1e10,
        delta_0=2.0,
    )

    _X, _U, _costs, usable, diag = _run_cpp_entry(
        solver, entry, max_iter=2, skip_linesearch=True, u_init_value=0.0,
    )

    assert usable is True
    assert diag.candidate_accepted is True or diag.candidate_accepted is None
    assert diag.descent_check == "fixed_step"


_BAD_REGULARIZATION_CASES: list[tuple[str, dict[str, float]]] = [
    ("mu_init_zero", {"mu_init": 0.0, "mu_min": 1e-6, "delta_0": 2.0}),
    (
        "delta_one",
        {"mu_init": 1e-14, "mu_min": 1e-14, "mu_max": 1.0, "delta_0": 1.0},
    ),
    ("mu_min_zero", {"mu_init": 0.01, "mu_min": 0.0, "delta_0": 2.0}),
    (
        "mu_max_below_min",
        {"mu_init": 1e-14, "mu_min": 1e-12, "mu_max": 1e-13, "delta_0": 2.0},
    ),
    (
        "mu_max_infinite",
        {"mu_init": 0.01, "mu_min": 1e-6, "mu_max": float("inf"), "delta_0": 2.0},
    ),
    (
        "delta_infinite",
        {"mu_init": 0.01, "mu_min": 1e-6, "mu_max": 1e10, "delta_0": float("inf")},
    ),
]


@pytest.mark.parametrize("entry", ["few", "solve"])
@pytest.mark.parametrize(
    ("case", "overrides"), _BAD_REGULARIZATION_CASES, ids=[c[0] for c in _BAD_REGULARIZATION_CASES]
)
def test_r3_m2_invalid_regularization_rejected_before_retry_loop(
    entry: str,
    case: str,
    overrides: dict[str, float],
) -> None:
    """非法/无法增长的 mu 配置必须立即 ValueError，不得同一 mu 无限重试。"""
    del case
    env = PlanningEnv()
    horizon = 1
    objective = PlanningObjective(
        local_cost=_LinearControlLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(objective, horizon, **overrides)

    with _deadline(5.0), pytest.raises(ValueError, match="正则化"):
        _run_cpp_entry(solver, entry, max_iter=1)


@pytest.mark.parametrize("entry", ["few", "solve"])
def test_r3_m2_legal_regularization_still_terminates(entry: str) -> None:
    """合法参数（含 mu_init=mu_min 的真实重试）仍有限完成并改善成本。"""
    env = PlanningEnv()
    horizon = 1
    objective = PlanningObjective(
        local_cost=_LinearControlLocalCost(env.NX, env.NU)
    )
    solver = _make_cpp_solver(
        objective,
        horizon,
        max_iter=1,
        mu_init=1e-14,
        mu_min=1e-14,
        mu_max=1.0,
        delta_0=2.0,
    )

    with _deadline(5.0):
        _X, _U, costs, usable, diag = _run_cpp_entry(
            solver, entry, max_iter=1, skip_linesearch=False,
        )

    assert usable is True
    assert diag.termination != "regularization_failed"
    assert len(costs) >= 2
    assert float(costs[-1]) < float(costs[0])
