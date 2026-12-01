"""C++ 后端外部诊断合同（``SolveDiagnostics``）集成测试。

本文件锁定 ``src/cpp/solver_cpp.py::CppILQTSolver`` 与 Python 入口共享同一
外部诊断合同：

- ``last_solve_diagnostics`` 是冻结 dataclass ``SolveDiagnostics``，字段语义与
  Python 求解器一致，终止词必须落在 ``TERMINATION_VALUES`` 内；
- 后端内部明细 dict 单独保存在 ``last_backend_diagnostics``，不作为对外状态
  判定词表；
- 能力门/环境兼容门在 ``raise ValueError`` 之前写入 ``rejected`` 诊断，供调用
  方在异常路径上读取拒绝原因；
- C++ 内部终止词（如 ``converged``，语义是相对改进停止）经
  ``normalize_backend_termination`` 归一为共享词表，不另造第二套词表。

说明：C++ 求解循环需要真实 MuJoCo ``model``/``data`` 指针，因此正常路径用例
使用 ``PlanningEnv`` + 纯局部二次代价（``psd_local_model``，满足 C++ 能力门）。
C++ 扩展未构建时本文件显式失败并给出构建命令，不静默 skip。
"""

import dataclasses

import numpy as np
import pytest

from src.cpp import solver_cpp as cpp_solver_cpp
from src.ilqt.objectives import PlanningObjective
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.solver import (
    TERMINATION_VALUES,
    SolveDiagnostics,
    build_solver,
    normalize_backend_termination,
)

# C++ 扩展是这些用例的必要条件：未构建时必须显式失败（不 skip、不静默通过）。
_CPP_IMPORT_ERROR: BaseException | None = None
try:
    from src.cpp.iLQR_Core import backward_pass as _cpp_backward_pass  # noqa: F401
except (ImportError, ModuleNotFoundError) as _exc:  # pragma: no cover - 环境相关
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


# 求解器基础配置（本文件自包含副本）。
_SOLVER_CONFIG: dict[str, object] = {
    "max_iter": 3,
    "tol": 1e-9,
    "horizon": 2,
    "mu_min": 1e-6,
    "mu_max": 1e10,
    "mu_init": 0.01,
    "delta_0": 1.6,
    "alpha_list": [1.0, 0.5, 0.25],
    "lin_eps": 1e-6,
}


class _QuadraticLocalCost:
    """纯局部二次代价：``psd_local_model``，满足旧六维 C++ 内核能力门。"""

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        n_q = self.nx // 2
        self.Q = np.diag(np.concatenate([np.ones(n_q), 0.1 * np.ones(n_q)]))
        self.Qf = 10.0 * self.Q
        self.R = 0.1 * np.eye(self.nu)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        return 0.5 * (x @ self.Q @ x + u @ self.R @ u)

    def running_derivatives(self, x: np.ndarray, u: np.ndarray, k: int):
        return (
            self.Q @ x,
            self.R @ u,
            self.Q,
            np.zeros((self.nu, self.nx)),
            self.R,
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        return 0.5 * x @ self.Qf @ x

    def terminal_derivatives(self, x: np.ndarray):
        return self.Qf @ x, self.Qf

    def breakdown(self, x: np.ndarray, u: np.ndarray) -> dict[str, float]:
        return {}

    def describe(self) -> str:
        return "quadratic_local"


class _RejectingRequirements:
    """声明需要控制记忆增广的需求快照：触发 C++ 能力门拒绝。"""

    needs_control_augmentation = True
    needs_full_fd = False
    supports_cpp = False
    curvature_contract = "psd_local_model"
    reasons = (
        "curvature_contract=psd_local_model",
        "needs_control_augmentation=True",
    )


class _RejectingObjective:
    """能力不足的目标：``prepare``/``evaluate`` 在能力门拒绝前不应被调用。"""

    def requirements(self, horizon: int) -> _RejectingRequirements:
        return _RejectingRequirements()

    def prepare(self, X, U, As, Bs):  # pragma: no cover - 不应被调用
        raise AssertionError("能力门拒绝前不得调用 prepare")

    def evaluate(self, X, U):  # pragma: no cover - 不应被调用
        raise AssertionError("能力门拒绝前不得调用 evaluate")


class _SevenDofEnv:
    """仅提供维度的假环境：不兼容旧六维前缀布局，应在内核调用前被拒绝。"""

    NQ = 7
    NX = 14
    NU = 7


def _make_env() -> PlanningEnv:
    """创建真实 MuJoCo 规划环境（RM65 六维前缀布局）。"""
    return PlanningEnv()


def _make_objective(env: PlanningEnv) -> PlanningObjective:
    """创建满足 C++ 能力门的纯局部二次目标。"""
    return PlanningObjective(local_cost=_QuadraticLocalCost(env.NX, env.NU))


def _make_config(horizon: int, **overrides: object) -> dict[str, object]:
    """按 horizon 组装求解器配置。"""
    config = dict(_SOLVER_CONFIG)
    config["horizon"] = int(horizon)
    config.update(overrides)
    return config


def _make_cpp_solver(
    env: PlanningEnv,
    objective: PlanningObjective,
    horizon: int,
    **config_overrides: object,
) -> cpp_solver_cpp.CppILQTSolver:
    """通过 ``build_solver`` 构造 C++ 求解器（能力门在构造期先通过）。"""
    solver = build_solver(
        env=env,
        backend="cpp",
        config=_make_config(horizon, **config_overrides),
        objective=objective,
        horizon=horizon,
    )
    assert isinstance(solver, cpp_solver_cpp.CppILQTSolver)
    return solver


def _assert_shared_diagnostics(diag: object) -> SolveDiagnostics:
    """断言对外诊断对象属于共享冻结 dataclass，且终止词在共享词表内。"""
    assert isinstance(diag, SolveDiagnostics)
    assert diag.termination in TERMINATION_VALUES
    with pytest.raises(dataclasses.FrozenInstanceError):
        diag.usable = True  # type: ignore[misc]
    return diag


# ============================================================================
# 正常路径：objective solve 的诊断语义
# ============================================================================


def test_objective_solve_few_iters_exposes_shared_diagnostics() -> None:
    """目标模式 ``solve_few_iters`` 正常返回时写入共享诊断合同。

    语义对齐 Python 入口：

    - ``usable`` 表示存在有效候选（不等于收敛）；
    - C++ 单轮迭代未触发 ``converged`` 时终止词为 ``iteration_budget``；
    - ``stationarity_kind`` 保持 ``not_checked``（C++ 循环未评估驻点条件），
      不声称 ``projected_gradient``；
    - ``candidate_cost`` 取后端最后接受候选的真实成本，不接受任何哨兵值；
    - 内部明细 dict 保存在 ``last_backend_diagnostics``。
    """
    env = _make_env()
    horizon = 3
    objective = _make_objective(env)
    solver = _make_cpp_solver(env, objective, horizon)

    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((horizon, env.NU), dtype=np.float64)
    X, U, cost_history, usable = solver.solve_few_iters(
        env,
        None,
        x0,
        U_init,
        max_iter=2,
        skip_linesearch=True,
        use_fast_lin=True,
    )

    diag = _assert_shared_diagnostics(solver.last_solve_diagnostics)
    assert usable is True
    assert diag.usable is True
    assert diag.converged is False
    assert diag.termination == "iteration_budget"
    # 驻点条件每轮都会计算；未达到阈值时 kind 仍为 not_checked。
    assert diag.stationarity_kind in {"not_checked", "model_stationary"}
    assert diag.projected_gradient_norm is not None
    assert float(diag.projected_gradient_norm) >= 0.0
    assert diag.backend == "cpp"
    assert diag.linearization == "fast"
    assert diag.candidate_accepted is True
    assert diag.candidate_cost is not None
    assert diag.candidate_cost == pytest.approx(float(cost_history[-1]), rel=1e-12)
    # M1：初值投影 + 投影后轨迹名义可行性检查已接入 C++ 目标状态机。
    assert diag.nominal_feasible is True
    assert diag.feasibility_scope == "control_box"
    assert diag.clipped_steps == 0
    # skip_linesearch=True 对应 fixed 语义：有效候选直接接受并真实记录成本。
    assert diag.descent_check == "fixed_step"
    assert diag.acceptance_reason == "fixed_step"
    assert X.shape == (horizon + 1, env.NX)
    assert U.shape == (horizon, env.NU)

    # 内部明细 dict 保留排障信息，且与对外诊断数值一致。
    raw = solver.last_backend_diagnostics
    assert isinstance(raw, dict)
    assert raw["backend"] == "cpp"
    assert raw["objective_mode"] is True
    assert raw["linearization"] == "fast"
    assert raw["iterations"] == 2
    assert raw["termination"] == "iteration_budget"
    assert len(raw["candidate_costs"]) == 2
    assert diag.regularization_retries == raw["regularization_retries"]
    assert diag.curvature_corrections == raw["curvature_corrections"]
    assert diag.curvature_correction_norm_max == pytest.approx(
        raw["curvature_correction_norm_max"]
    )


def test_zero_iteration_budget_reports_nominal_candidate() -> None:
    """``max_iter=0``：不做迭代仍返回名义计划，诊断如实记录预算终止。"""
    env = _make_env()
    horizon = 2
    objective = _make_objective(env)
    solver = _make_cpp_solver(env, objective, horizon)

    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((horizon, env.NU), dtype=np.float64)
    X, U, cost_history, usable = solver.solve_few_iters(
        env,
        None,
        x0,
        U_init,
        max_iter=0,
        skip_linesearch=True,
        use_fast_lin=True,
    )

    diag = _assert_shared_diagnostics(solver.last_solve_diagnostics)
    assert usable is True
    assert diag.usable is True
    assert diag.converged is False
    assert diag.termination == "iteration_budget"
    assert diag.stationarity_kind == "not_checked"
    assert diag.projected_gradient_norm is None
    # 零迭代没有任何候选：accepted 只能说 unknown（不编造 True）。
    assert diag.candidate_accepted is None
    # 零迭代没有接受候选成本：回退到名义轨迹的真实目标成本（不编造数值）。
    expected_cost = float(objective.evaluate(X, U))
    assert diag.candidate_cost == pytest.approx(expected_cost, rel=1e-12)
    assert cost_history[0] == pytest.approx(expected_cost, rel=1e-12)
    # M1：零预算也做了初值投影与名义可行性判定。
    assert diag.nominal_feasible is True
    assert diag.feasibility_scope == "control_box"
    assert diag.clipped_steps == 0

    raw = solver.last_backend_diagnostics
    assert isinstance(raw, dict)
    assert raw["iterations"] == 0
    assert raw["candidate_costs"] == []
    assert raw["accepted"] == []


def test_cpp_solve_writes_shared_diagnostics_on_real_env() -> None:
    """目标模式 ``solve`` 返回后同样写入共享诊断（不再是 dict）。"""
    env = _make_env()
    horizon = 2
    objective = _make_objective(env)
    solver = _make_cpp_solver(env, objective, horizon)

    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    solver.solve(env, None, x0, U_init=np.zeros((horizon, env.NU), dtype=np.float64))

    diag = _assert_shared_diagnostics(solver.last_solve_diagnostics)
    assert diag.backend == "cpp"
    assert diag.linearization == "analytical"

    raw = solver.last_backend_diagnostics
    assert isinstance(raw, dict)
    assert raw["backend"] == "cpp"
    assert raw["objective_mode"] is True
    assert raw["iterations"] >= 0
    # 对外终止词必须由后端内部词经共享归一函数得到（无第二套判定）。
    expected = normalize_backend_termination(str(raw["termination"]), backend="cpp")
    if not diag.usable and expected == "iteration_budget":
        expected = normalize_backend_termination("no_usable_candidate", backend="cpp")
    assert diag.termination == expected


# ============================================================================
# 拒绝路径：能力门与环境兼容门在 raise 前写入 rejected 诊断
# ============================================================================


def test_capability_gate_rejection_writes_rejected_diagnostics() -> None:
    """能力不足目标：拒绝码写入 ``acceptance_reason``，终止词 ``rejected``。"""
    env = _make_env()
    horizon = 2
    config = _make_config(horizon)
    solver = cpp_solver_cpp.CppILQTSolver(
        config,
        objective=_RejectingObjective(),
        horizon=horizon,
    )
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)

    with pytest.raises(ValueError, match="augmented control memory"):
        solver.solve_few_iters(
            env,
            None,
            x0,
            np.zeros((horizon, env.NU), dtype=np.float64),
            max_iter=1,
            skip_linesearch=True,
        )

    diag = _assert_shared_diagnostics(solver.last_solve_diagnostics)
    assert diag.usable is False
    assert diag.converged is False
    assert diag.termination == "rejected"
    assert diag.stationarity_kind == "not_checked"
    assert diag.projected_gradient_norm is None
    assert diag.backend == "cpp"
    assert diag.linearization == "none"
    assert diag.candidate_cost is None
    assert diag.candidate_accepted is None
    # 拒绝原因字符串直接透传后端拒绝码，便于调用方区分能力门分支。
    assert diag.acceptance_reason == "needs_control_augmentation"

    raw = solver.last_backend_diagnostics
    assert isinstance(raw, dict)
    assert raw["termination"] == "rejected"
    assert raw["reject_reason"] == "needs_control_augmentation"

    # solve() 走同一能力门，也必须先写诊断再抛错。
    solver_solve = cpp_solver_cpp.CppILQTSolver(
        config,
        objective=_RejectingObjective(),
        horizon=horizon,
    )
    with pytest.raises(ValueError, match="augmented control memory"):
        solver_solve.solve(
            env,
            None,
            x0,
            U_init=np.zeros((horizon, env.NU), dtype=np.float64),
        )
    diag_solve = _assert_shared_diagnostics(solver_solve.last_solve_diagnostics)
    assert diag_solve.termination == "rejected"
    assert diag_solve.acceptance_reason == "needs_control_augmentation"


def test_incompatible_env_rejection_writes_rejected_diagnostics() -> None:
    """环境不兼容旧六维内核：内核调用前拒绝，诊断记录 ``incompatible_env``。"""
    fake_env = _SevenDofEnv()
    config = _make_config(2)
    solver = cpp_solver_cpp.CppILQTSolver(config, use_analytical=True)

    with pytest.raises(ValueError, match="六维"):
        solver.solve_few_iters(
            fake_env,
            None,
            np.zeros(fake_env.NX, dtype=np.float64),
            np.zeros((2, fake_env.NU), dtype=np.float64),
            max_iter=1,
        )

    diag = _assert_shared_diagnostics(solver.last_solve_diagnostics)
    assert diag.usable is False
    assert diag.converged is False
    assert diag.termination == "rejected"
    assert diag.backend == "cpp"
    assert diag.linearization == "none"
    assert diag.acceptance_reason == "incompatible_env"
    raw = solver.last_backend_diagnostics
    assert isinstance(raw, dict)
    assert raw["reject_reason"] == "incompatible_env"

    # solve() 入口同样先重置再拒绝（不得残留上一次诊断）。
    solver_solve = cpp_solver_cpp.CppILQTSolver(config, use_analytical=True)
    with pytest.raises(ValueError, match="六维"):
        solver_solve.solve(
            fake_env,
            None,
            np.zeros(fake_env.NX, dtype=np.float64),
            U_init=np.zeros((2, fake_env.NU), dtype=np.float64),
        )
    diag_solve = _assert_shared_diagnostics(solver_solve.last_solve_diagnostics)
    assert diag_solve.termination == "rejected"
    assert diag_solve.acceptance_reason == "incompatible_env"


# ============================================================================
# 与 Python 入口的合同一致性
# ============================================================================


def test_field_names_match_python_solver_diagnostics() -> None:
    """C++ 与 Python 求解器暴露同一 ``SolveDiagnostics`` 字段名集合。"""
    env = _make_env()
    horizon = 3
    objective = _make_objective(env)
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((horizon, env.NU), dtype=np.float64)

    cpp_solver = _make_cpp_solver(env, objective, horizon)
    cpp_solver.solve_few_iters(
        env,
        None,
        x0,
        U_init,
        max_iter=2,
        skip_linesearch=True,
        use_fast_lin=True,
    )

    python_solver = build_solver(
        env=env,
        backend="python",
        config=_make_config(horizon),
        objective=objective,
        horizon=horizon,
    )
    python_solver.solve_few_iters(
        env,
        objective,
        x0,
        U_init,
        max_iter=2,
        skip_linesearch=True,
        use_fast_lin=True,
    )

    cpp_diag = cpp_solver.last_solve_diagnostics
    py_diag = python_solver.last_solve_diagnostics
    _assert_shared_diagnostics(cpp_diag)
    _assert_shared_diagnostics(py_diag)
    assert type(cpp_diag) is type(py_diag) is SolveDiagnostics
    assert {field.name for field in dataclasses.fields(cpp_diag)} == {
        field.name for field in dataclasses.fields(py_diag)
    }
    assert {field.name for field in dataclasses.fields(cpp_diag)} == {
        field.name for field in dataclasses.fields(SolveDiagnostics)
    }

    # 后端标识如实区分，终止词共用同一词表。
    assert cpp_diag.backend == "cpp"
    assert py_diag.backend == "python"
    assert cpp_diag.termination in TERMINATION_VALUES
    assert py_diag.termination in TERMINATION_VALUES


# ============================================================================
# 映射层单元测试：后端内部词 → 共享词表（不改 .cpp，只验证 Python 映射）
# ============================================================================


def test_backend_termination_and_linearization_are_normalized() -> None:
    """后端内部词经共享归一函数映射，未知词必须拒绝而非静默放行。"""
    env = _make_env()
    horizon = 2
    solver = _make_cpp_solver(env, _make_objective(env), horizon)

    # 线性化词表映射（内部四值与 Python 三值对齐）。
    for raw, expected in (
        ("fast", "fast"),
        ("cpp_analytical", "analytical"),
        ("python_analytical", "analytical"),
        ("python_fd", "fd"),
    ):
        assert solver._shared_linearization_kind(raw) == expected

    # C++ 内部 "converged" 语义（相对改进停止）→ 共享 stationarity，但不得
    # 宣称驻点检查（stationarity_kind 保持 not_checked）。
    diag_dict = solver._reset_solve_state(True)
    assert isinstance(solver.last_backend_diagnostics, dict)
    assert solver.last_solve_diagnostics is None
    diag_dict["termination"] = "converged"
    diag_dict["candidate_costs"] = [1.5]
    diag_dict["accepted"] = [True]
    diag_dict["cost_history"] = [2.0, 1.5]
    converted = solver._build_solve_diagnostics(diag_dict, usable=True)
    assert isinstance(converted, SolveDiagnostics)
    assert converted.termination == "stationarity"
    assert converted.termination in TERMINATION_VALUES
    assert converted.converged is True
    assert converted.stationarity_kind == "not_checked"
    assert converted.projected_gradient_norm is None
    assert converted.candidate_cost == pytest.approx(1.5)
    assert converted.candidate_accepted is True
    assert converted.backend == "cpp"
    assert converted.linearization == "fast"

    # 未知后端终止词必须抛 ValueError（防止第二套词表静默通过）。
    bad = solver._reset_solve_state(True)
    bad["termination"] = "bogus_termination"
    with pytest.raises(ValueError, match="未知终止原因"):
        solver._build_solve_diagnostics(bad, usable=True)
    with pytest.raises(ValueError, match="未知终止原因"):
        normalize_backend_termination("bogus_termination", backend="cpp")

    # 旧 RunningCost 路径的 0.0 前向哨兵不得冒充候选成本。
    legacy = solver._reset_solve_state(True)
    legacy["objective_mode"] = False
    legacy["termination"] = "iteration_budget"
    legacy["candidate_costs"] = [None]
    legacy["accepted"] = [True]
    legacy["cost_history"] = [4.2, 0.0]
    converted_legacy = solver._build_solve_diagnostics(legacy, usable=True)
    assert converted_legacy.candidate_cost is None
    # 单点真实成本（无迭代）仍可作为回退候选成本。
    legacy_zero = solver._reset_solve_state(True)
    legacy_zero["objective_mode"] = False
    legacy_zero["termination"] = "iteration_budget"
    legacy_zero["candidate_costs"] = []
    legacy_zero["accepted"] = []
    legacy_zero["cost_history"] = [4.2]
    converted_zero = solver._build_solve_diagnostics(legacy_zero, usable=True)
    assert converted_zero.candidate_cost == pytest.approx(4.2)

# ============================================================================
# M1/M2：可行基线、初值投影、固定步长与驻点状态语义
# ============================================================================


def test_zero_budget_projects_out_of_box_initial() -> None:
    """M1：零预算也先把初值投影到控制盒，并按投影后轨迹判定名义可行。"""
    env = _make_env()
    horizon = 2
    objective = _make_objective(env)
    solver = _make_cpp_solver(env, objective, horizon)
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    ctrl_range = np.asarray(env.control_range, dtype=np.float64)
    lo = ctrl_range[:, 0]
    hi = ctrl_range[:, 1]
    U_init = np.tile(hi + 100.0, (horizon, 1))

    _X, U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        x0,
        U_init,
        max_iter=0,
        skip_linesearch=True,
        use_fast_lin=True,
    )

    assert usable is True
    assert np.all(U >= lo - 1e-12)
    assert np.all(U <= hi + 1e-12)
    diag = solver.last_solve_diagnostics
    assert diag is not None
    assert diag.usable is True
    assert diag.nominal_feasible is True
    assert diag.feasibility_scope == "control_box"
    assert diag.clipped_steps == int(horizon * env.NU)
    assert diag.termination == "iteration_budget"


def test_small_budgets_keep_usable_plan_and_return_fourth_value() -> None:
    """M1：第 4 返回值必须与诊断 usable 一致（不再返回旧的 solver_success）。"""
    env = _make_env()
    horizon = 3
    objective = _make_objective(env)
    solver = _make_cpp_solver(env, objective, horizon)
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((horizon, env.NU), dtype=np.float64)

    for budget in (1, 3):
        X, U, cost_history, usable = solver.solve_few_iters(
            env,
            None,
            x0,
            U_init,
            max_iter=budget,
            skip_linesearch=True,
            use_fast_lin=True,
        )
        diag = solver.last_solve_diagnostics
        assert diag is not None
        assert usable is True
        assert diag.usable is True
        assert usable == diag.usable
        assert diag.termination != "no_usable_candidate"
        assert np.all(np.isfinite(X))
        assert np.all(np.isfinite(U))
        assert np.isfinite(cost_history[-1])


class _ConstantOffsetLocalCost(_QuadraticLocalCost):
    """在二次局部代价上叠加与状态/控制无关的加性常数（M2 反例）。"""

    def __init__(self, nx: int, nu: int, offset: float) -> None:
        super().__init__(nx, nu)
        self.offset = float(offset)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        return super().running_cost(x, u, k) + self.offset


def _solve_cpp_with_offset(horizon: int, offset: float) -> tuple[np.ndarray, object]:
    """用给定加性常数求解一次，返回控制序列与诊断。"""
    env = _make_env()
    local = _ConstantOffsetLocalCost(env.NX, env.NU, offset)
    objective = PlanningObjective(local_cost=local)
    solver = _make_cpp_solver(env, objective, horizon)
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((horizon, env.NU), dtype=np.float64)
    _X, U, _cost_history, usable = solver.solve_few_iters(
        env,
        None,
        x0,
        U_init,
        max_iter=2,
        skip_linesearch=False,
        use_fast_lin=True,
    )
    assert usable is True
    diag = solver.last_solve_diagnostics
    assert diag is not None
    return U, diag


def test_additive_constant_does_not_fake_stationarity() -> None:
    """M2：给目标加 1e9 常数不得把相对成本变化伪装成驻点/收敛。"""
    horizon = 3
    U_plain, diag_plain = _solve_cpp_with_offset(horizon, 0.0)
    U_offset, diag_offset = _solve_cpp_with_offset(horizon, 1e9)

    # 加常数会抬高成本量级（1e9 级），浮点比较精度内轨迹允许极小差异；
    # 关键是驻点判据本身不能被相对成本变化伪造。
    np.testing.assert_allclose(U_offset, U_plain, rtol=0.0, atol=1e-3)
    for diag in (diag_plain, diag_offset):
        assert diag.converged is False
        assert diag.termination != "stationarity"
    assert diag_offset.converged == diag_plain.converged


def test_cpp_analytical_never_claims_converged() -> None:
    """M2：解析/快速线性化只能声明模型驻点，不能声称数值收敛。"""
    env = _make_env()
    horizon = 3
    objective = _make_objective(env)
    solver = _make_cpp_solver(env, objective, horizon)
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((horizon, env.NU), dtype=np.float64)
    solver.solve_few_iters(
        env,
        None,
        x0,
        U_init,
        max_iter=5,
        skip_linesearch=True,
        use_fast_lin=True,
    )
    diag = solver.last_solve_diagnostics
    assert diag is not None
    assert diag.linearization == "fast"
    assert diag.converged is False
    if diag.termination in {"stationarity", "model_stationary"}:
        assert diag.termination == "model_stationary"
        assert diag.stationarity_kind == "model_stationary"

