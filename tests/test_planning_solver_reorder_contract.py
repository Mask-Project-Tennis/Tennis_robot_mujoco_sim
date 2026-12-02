"""规划求解器换序/失败恢复合同（R6-D2-B4）。

契约：真实 Python/C++ 求解器在真实 RM65 规划模型上，对小规模非零控制序列
满足：
- 保存/恢复完整 ``MjData`` checkpoint 后，同一输入重复求解得到逐位相同的
  ``X/U/cost_history``（不依赖此前候选顺序或失败尝试）；
- 返回的 ``X`` 可从同一起点用同一 ``U`` 重放逐位复现；
- 执行环境（live）不被规划求解触碰；
- 全部候选被拒绝时给出 ``usable=False``，恢复有效求解器后结果与首次一致；
- 力矩/位置两种执行器模式共享同一合同。

这些验证只使用真实 MuJoCo 模型与真实求解器内核，不引入测试替身动力学。
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from src.ilqt.objectives import PlanningObjective
from src.ilqt.solver import build_solver
from src.robot.constants import INIT_Q
from src.sim.rm65_env import RM65Env

_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
)
_HORIZON = 3


class _QuadraticControlLocalCost:
    """真实求解器可消费的纯控制二次局部目标（终端为零）。"""

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        self.R = np.eye(self.nu, dtype=np.float64) * 0.5

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
        return float(0.5 * np.asarray(u) @ self.R @ np.asarray(u))

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int = 0
    ) -> tuple[np.ndarray, ...]:
        return (
            np.zeros(self.nx),
            self.R @ np.asarray(u),
            np.zeros((self.nx, self.nx)),
            np.zeros((self.nu, self.nx)),
            self.R.copy(),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        return 0.0

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(self.nx), np.zeros((self.nx, self.nx))

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        return {"local_total": 0.0}

    def describe(self) -> tuple:
        return ()


def _clone_checkpoint(env: RM65Env) -> mujoco.MjData:
    """复制完整 MjData（qpos/qvel/act/ctrl/time/contact 等全部字段）。"""
    saved = mujoco.MjData(env.model)
    mujoco.mj_copyData(saved, env.model, env.data)
    return saved


def _restore_checkpoint(env: RM65Env, checkpoint: mujoco.MjData) -> None:
    """恢复完整 MjData checkpoint。"""
    mujoco.mj_copyData(env.data, env.model, checkpoint)


def _build_planning_env(position_mode: bool) -> RM65Env:
    env = RM65Env(_MODEL_PATH, planning_contact_mode=True)
    if position_mode:
        env.configure_actuator_mode(
            "position", kp=np.full(env.NU, 200.0), kd=np.full(env.NU, 20.0)
        )
    return env


@pytest.fixture(scope="module")
def _exec_env() -> RM65Env:
    """独立执行环境，用于验证规划求解不改 live 执行状态。"""
    return RM65Env(_MODEL_PATH)


def _initial_state(env: RM65Env) -> np.ndarray:
    x0 = np.zeros(env.NX)
    x0[: env.NQ] = INIT_Q
    return x0


def _initial_controls(env: RM65Env, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=0.2, size=(_HORIZON, env.NU))


@pytest.mark.parametrize("position_mode", [False, True], ids=["torque", "position"])
@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_solver_reordering_is_checkpoint_deterministic(
    position_mode: bool, backend: str, _exec_env: RM65Env
) -> None:
    """同一输入在换序/失败后仍逐位复现，返回 X 可用同 U 重放。"""
    try:
        env = _build_planning_env(position_mode)
        obj = PlanningObjective(_QuadraticControlLocalCost(env.NX, env.NU))
        solver = build_solver(env=env, backend=backend, objective=obj, horizon=_HORIZON)
    except (ImportError, ValueError) as exc:  # C++ 扩展必须真实构建，不得静默跳过
        if backend == "cpp" and "cpp" in str(exc).lower():
            pytest.fail(
                "C++ 求解器不可用，四 cpp 路径必须真实执行；请先在本树运行 "
                f"`python setup.py build_ext --inplace`。原始错误：{exc}"
            )
        raise
    x0 = _initial_state(env)
    u_a = _initial_controls(env, seed=11)
    u_b = _initial_controls(env, seed=29)
    before = _clone_checkpoint(env)
    exec_before = _clone_checkpoint(_exec_env)

    def solve(u: np.ndarray, *, linesearch: bool = True):
        _restore_checkpoint(env, before)
        return solver.solve_few_iters(
            env, None, x0, u, max_iter=2, skip_linesearch=not linesearch
        )

    X_first, U_first, cost_first, ok_first = solve(u_a)
    assert ok_first is True
    _restore_checkpoint(env, before)
    exec_after = _clone_checkpoint(_exec_env)
    np.testing.assert_array_equal(
        np.asarray(exec_after.qpos), np.asarray(exec_before.qpos)
    )
    np.testing.assert_array_equal(
        np.asarray(exec_after.qvel), np.asarray(exec_before.qvel)
    )

    # 候选换序：先解 B 再解回 A，结果与首次逐位一致。
    solve(u_b)
    X_again, U_again, cost_again, ok_again = solve(u_a)
    assert ok_again is True
    np.testing.assert_array_equal(X_again, X_first)
    np.testing.assert_array_equal(U_again, U_first)
    assert cost_again == cost_first

    # 线搜索 alpha 路径同样确定性（skip_linesearch=False 使用 alpha_list）。
    _, _, cost_alpha_1, _ = solve(u_a, linesearch=True)
    _, _, cost_alpha_2, _ = solve(u_a, linesearch=True)
    assert cost_alpha_1 == cost_alpha_2

    # 返回 X 可从同一起点、同一 U 重放。Python 路径逐位一致；C++ 内核的
    # 前向展开与 Python ``_rollout`` 允许浮点末位差（实测 ~1e-14），用
    # 只收不放的绝对容差核验物理等价，而不是用相对容差掩盖。
    _restore_checkpoint(env, before)
    X_replay = np.asarray(solver._rollout(env, x0, U_first))
    np.testing.assert_allclose(X_replay, X_first, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("position_mode", [False, True], ids=["torque", "position"])
@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_candidate_rejection_then_valid_solve_matches_first(
    position_mode: bool, backend: str, _exec_env: RM65Env
) -> None:
    """全部候选被拒给出不可用；恢复有效求解器后与首次结果一致。"""
    env = _build_planning_env(position_mode)
    obj = PlanningObjective(_QuadraticControlLocalCost(env.NX, env.NU))
    x0 = _initial_state(env)
    u = _initial_controls(env, seed=7)
    before = _clone_checkpoint(env)

    try:
        rejecting = build_solver(
            env=env,
            backend=backend,
            objective=obj,
            horizon=_HORIZON,
            candidate_validator=lambda X, U: "reject: test contract",
        )
    except (ImportError, ValueError) as exc:  # C++ 扩展必须真实构建，不得静默跳过
        if backend == "cpp" and ("cpp" in str(exc).lower() or "扩展" in str(exc)):
            pytest.fail(
                "C++ 求解器不可用，四 cpp 路径必须真实执行；请先在本树运行 "
                f"`python setup.py build_ext --inplace`。原始错误：{exc}"
            )
        raise
    _restore_checkpoint(env, before)
    _, _, _, usable = rejecting.solve_few_iters(
        env, None, x0, u, max_iter=2, skip_linesearch=True
    )
    diagnostics = rejecting.last_solve_diagnostics
    assert usable is False
    assert diagnostics.usable is False
    assert diagnostics.termination == "no_usable_candidate"

    _restore_checkpoint(env, before)
    valid = build_solver(env=env, backend=backend, objective=obj, horizon=_HORIZON)
    X_valid, U_valid, cost_valid, ok_valid = valid.solve_few_iters(
        env, None, x0, u, max_iter=2, skip_linesearch=True
    )
    assert ok_valid is True
    _restore_checkpoint(env, before)
    X_retry, U_retry, cost_retry, ok_retry = valid.solve_few_iters(
        env, None, x0, u, max_iter=2, skip_linesearch=True
    )
    assert ok_retry is True
    np.testing.assert_array_equal(X_retry, X_valid)
    np.testing.assert_array_equal(U_retry, U_valid)
    assert cost_retry == cost_valid
