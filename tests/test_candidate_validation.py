"""求解器执行层候选准入合同测试（B2 Task 3，独立编写）。

契约来源：``.workflow/objective-behavior-repair-v1/plan.md`` revision 2
的 T3 与用户任务书：Python/C++ 求解器在名义轨迹、每一个 alpha 候选与
最终返回计划上都调用同一个 ``candidate_validator``；被拒候选不得进入
成本历史或充当可行基线；固定步长模式不得绕过准入；最终计划复核失败
时不得返回 ``usable=True``。

所有环境均为纯 numpy 假环境，不加载 MuJoCo 模型。
"""

from __future__ import annotations

import numpy as np

from src.ilqt.objectives import PlanningObjective
from src.ilqt.replan_core import (
    _EXECUTION_CANDIDATE_K_HIT_REMAINING,
    _make_execution_candidate_validator,
)
from src.ilqt.solver import ILQTSolver, build_solver
from tests.test_solver_numerical_contract import (
    _SOLVER_CONFIG,
    _baseline_env_and_limits,
    _QuadraticControlCost,
    _ToyEnv,
)


class _CountingQuadraticCost(_QuadraticControlCost):
    """记录终端代价评估次数的二次局部目标。"""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """初始化并清零计数。"""
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.terminal_evaluations = 0

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价为零，同时计数一次目标评估。"""
        self.terminal_evaluations += 1
        return super().terminal_cost(x)


def _make_solver(
    env: _ToyEnv,
    local_cost: object,
    horizon: int,
    validator: object,
) -> ILQTSolver:
    """构造带候选准入回调的 Python 求解器。"""
    objective = PlanningObjective(local_cost=local_cost)  # type: ignore[arg-type]
    solver = build_solver(
        env=env,
        backend="python",
        objective=objective,
        horizon=horizon,
        candidate_validator=validator,  # type: ignore[arg-type]
    )
    assert isinstance(solver, ILQTSolver)
    return solver


def test_nominal_rejection_does_not_block_first_feasible_candidate() -> None:
    """名义轨迹被拒时不得建立基线，但后续首个有效候选仍可成为可用计划。"""
    horizon = 2
    env, limits = _baseline_env_and_limits()
    local = _QuadraticControlCost(R=np.eye(1), nx=env.NX)
    calls: list[np.ndarray] = []

    def validator(X: np.ndarray, U: np.ndarray) -> str:
        calls.append(np.array(U, dtype=np.float64, copy=True))
        if len(calls) == 1:
            return "nominal_trajectory_not_admissible"
        return ""

    solver = _make_solver(env, local, horizon, validator)
    objective = PlanningObjective(local_cost=local)  # type: ignore[arg-type]
    x0 = env.get_arm_state()
    U0 = np.ones((horizon, 1))

    _X, _U, _history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=1, skip_linesearch=False, limits=limits
    )

    diag = solver.last_solve_diagnostics
    assert usable is True
    assert diag.usable is True
    assert diag.nominal_feasible is False
    assert diag.acceptance_reason is not None
    assert diag.acceptance_reason.startswith("feasibility_initialization")
    assert len(calls) >= 3
    # 最终返回的计划必须自身通过同一准入；最后一次调用即最终复核。
    np.testing.assert_allclose(calls[-1], _U, rtol=0.0, atol=0.0)


def test_rejected_alpha_skipped_and_later_alpha_usable() -> None:
    """被拒 alpha 候选不评估成本，后续较小 alpha 仍可建立首个可行基线。"""
    horizon = 2
    env, limits = _baseline_env_and_limits()
    local = _CountingQuadraticCost(R=np.eye(1), nx=env.NX)
    calls: list[int] = []
    rejected: list[float] = []

    def validator(X: np.ndarray, U: np.ndarray) -> str:
        calls.append(1)
        if len(calls) == 2:
            rejected.append(float(np.max(np.abs(U))))
            return "alpha_candidate_too_large"
        return ""

    solver = _make_solver(env, local, horizon, validator)
    objective = PlanningObjective(local_cost=local)  # type: ignore[arg-type]
    x0 = env.get_arm_state()
    U0 = np.ones((horizon, 1))

    _X, _U, _history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=1, skip_linesearch=False, limits=limits
    )

    diag = solver.last_solve_diagnostics
    assert usable is True
    assert diag.usable is True
    assert diag.nominal_feasible is False
    assert rejected, "至少应有一个 alpha 候选被拒"
    assert len(calls) >= 3
    # R1-S05：被拒名义轨迹不再计值；终端评估只发生在接受候选与最终复核
    # 的真实成本路径上（此处一个可行 alpha + 一次最终复核）。
    assert local.terminal_evaluations == 1


def test_fixed_mode_does_not_bypass_candidate_validation() -> None:
    """固定步长模式同样执行准入；全部候选被拒时如实 unusable。"""
    horizon = 2
    env, limits = _baseline_env_and_limits()
    local = _QuadraticControlCost(R=np.eye(1), nx=env.NX)
    calls: list[int] = []

    def validator(X: np.ndarray, U: np.ndarray) -> str:
        calls.append(1)
        return "execution_denied"

    solver = _make_solver(env, local, horizon, validator)
    objective = PlanningObjective(local_cost=local)  # type: ignore[arg-type]
    x0 = env.get_arm_state()
    U0 = np.ones((horizon, 1))

    _X, _U, _history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=1, skip_linesearch=True, limits=limits
    )

    diag = solver.last_solve_diagnostics
    assert usable is False
    assert diag.usable is False
    assert diag.termination == "no_usable_candidate"
    assert diag.acceptance_reason is not None
    assert "execution_denied" in diag.acceptance_reason
    # 名义轨迹一次 + 固定步长候选一次；计划从未建立，无需最终复核。
    assert len(calls) == 2


def test_final_plan_validation_failure_clears_usable_plan() -> None:
    """历史候选被接受但最终复核失败时，不得返回 usable 计划。"""
    horizon = 2
    env, limits = _baseline_env_and_limits()
    local = _QuadraticControlCost(R=np.eye(1), nx=env.NX)
    calls: list[int] = []

    def validator(X: np.ndarray, U: np.ndarray) -> str:
        calls.append(1)
        if len(calls) == 3:
            return "final_execution_gate_rejected"
        return ""

    solver = _make_solver(env, local, horizon, validator)
    objective = PlanningObjective(local_cost=local)  # type: ignore[arg-type]
    x0 = env.get_arm_state()
    U0 = np.ones((horizon, 1))

    _X, _U, _history, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=1, skip_linesearch=True, limits=limits
    )

    diag = solver.last_solve_diagnostics
    assert usable is False
    assert diag.usable is False
    assert diag.termination == "no_usable_candidate"
    assert diag.acceptance_reason is not None
    assert diag.acceptance_reason.startswith("final_validation_failed")
    assert "final_execution_gate_rejected" in diag.acceptance_reason


def test_build_solver_forwards_validator_to_python_and_cpp() -> None:
    """build_solver 的 Python 分支与 C++ 包装均保存同一准入回调。"""
    env, _limits = _baseline_env_and_limits()
    local = _QuadraticControlCost(R=np.eye(1), nx=env.NX)
    objective = PlanningObjective(local_cost=local)  # type: ignore[arg-type]

    def validator(X: np.ndarray, U: np.ndarray) -> str:
        return ""

    py_solver = build_solver(
        env=env,
        backend="python",
        objective=objective,
        horizon=2,
        candidate_validator=validator,
    )
    assert py_solver.candidate_validator is validator

    import importlib

    try:
        importlib.import_module("src.cpp.iLQR_Core")
    except Exception as exc:
        raise AssertionError(
            "本树必须构建 src.cpp.iLQR_Core 扩展；缺失即 fail（R4-05）"
        ) from exc
    from src.cpp.solver_cpp import CppILQTSolver

    cpp_solver = CppILQTSolver(
        dict(_SOLVER_CONFIG),
        objective=objective,
        horizon=2,
        candidate_validator=validator,
    )
    assert cpp_solver.candidate_validator is validator
    dummy_X = np.zeros((3, env.NX))
    dummy_U = np.zeros((2, env.NU))
    assert cpp_solver._candidate_validation_reason(dummy_X, dummy_U) == ""
    cpp_solver.candidate_validator = lambda X, U: "cpp_denied"
    assert (
        cpp_solver._candidate_validation_reason(dummy_X, dummy_U) == "cpp_denied"
    )


def test_execution_candidate_validator_detects_overspeed_and_restores_env() -> None:
    """replan 绑定器用原 strict_braking_check 拒绝超速轨迹，并恢复环境状态。"""
    env, limits = _baseline_env_and_limits()
    validator = _make_execution_candidate_validator(env, limits)
    x_before = env.get_arm_state()

    overspeed_X = np.array([[0.0, 0.0], [0.1, 6.0]])
    overspeed_U = np.array([[1.0]])
    reason = validator(overspeed_X, overspeed_U)
    assert reason != ""
    assert "qdot" in reason or "velocity" in reason or "速度" in reason
    np.testing.assert_array_equal(env.get_arm_state(), x_before)

    valid_X = np.array([[0.0, 0.0], [0.1, 0.5]])
    valid_U = np.array([[0.5]])
    assert validator(valid_X, valid_U) == ""
    np.testing.assert_array_equal(env.get_arm_state(), x_before)
    assert _EXECUTION_CANDIDATE_K_HIT_REMAINING == 99


def test_candidate_initializer_repairs_rejected_nominal_initial_guess() -> None:
    """C 合同：原初值被准入拒绝时，可行初值回调应建立真实基线。

    仅在名义轨迹被 ``candidate_validator`` 拒绝时调用 initializer；修复后
    的轨迹必须重新通过同一准入，才可建立可行成本基线。初始猜测坏而修复
    后的序列可执行时，不得直接返回 ``usable=False``。
    """
    env, limits = _baseline_env_and_limits()
    horizon = 2
    cost = _QuadraticControlCost(R=np.eye(1), nx=2)
    validator_calls = {"count": 0}

    def validator(X: np.ndarray, U: np.ndarray) -> str:
        del X
        validator_calls["count"] += 1
        if not np.allclose(U, 0.0):
            return "synthetic nonzero candidate"
        return ""

    initializer_calls: list[tuple[np.ndarray, np.ndarray]] = []

    def initializer(x0: np.ndarray, U: np.ndarray) -> np.ndarray | None:
        initializer_calls.append((np.array(x0, copy=True), np.array(U, copy=True)))
        return np.zeros_like(U)

    objective = PlanningObjective(local_cost=cost)  # type: ignore[arg-type]
    solver = build_solver(
        env=env,
        backend="python",
        objective=objective,
        horizon=horizon,
        candidate_validator=validator,
        candidate_initializer=initializer,
    )
    x0 = np.zeros(2)
    U0 = np.ones((horizon, 1))
    _X, plan_U, _costs, usable = solver.solve_few_iters(
        env, objective, x0, U0, max_iter=2, limits=limits
    )
    assert initializer_calls, "名义初值被拒时必须调用 initializer"
    assert initializer_calls[0][1].shape == U0.shape
    assert usable is True
    assert np.allclose(plan_U, 0.0)
    assert validator_calls["count"] >= 2


def test_without_initializer_rejected_nominal_remains_unusable() -> None:
    """C 合同反例：无 initializer 时，仅由坏初值不得伪造可用计划。"""
    env, limits = _baseline_env_and_limits()
    horizon = 2
    cost = _QuadraticControlCost(R=np.eye(1), nx=2)

    def validator(X: np.ndarray, U: np.ndarray) -> str:
        del X
        return "" if np.allclose(U, 0.0) else "synthetic nonzero candidate"

    objective = PlanningObjective(local_cost=cost)  # type: ignore[arg-type]
    solver = build_solver(
        env=env,
        backend="python",
        objective=objective,
        horizon=horizon,
        candidate_validator=validator,
    )
    _X, _U, _costs, usable = solver.solve_few_iters(
        env, objective, np.zeros(2), np.ones((horizon, 1)), max_iter=2, limits=limits
    )
    assert usable is False
    assert solver.last_solve_diagnostics is not None
    assert solver.last_solve_diagnostics.termination == "no_usable_candidate"
