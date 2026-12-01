"""增广控制记忆 rollout 与方向导数的一阶契约测试。

本文件验证 `PlanningObjective` 在启用控制差分惩罚
（:class:`ControlDifferencePenalty`）后得到的增广求解问题
`:class:`SolverReadyProblem` 的数值契约：

1. 增广轨迹 ``z = [x; p]`` 的布局与控制记忆语义：``p_0 = 0``、
   ``p_{k+1} = u_k``；``Abar_k``/``Bbar_k`` 的物理块分别等于线性化得到的
   ``A_k``/``B_k``，且 ``Z[:, :nx]``、``Z[1:, nx:]`` 分别等于外部 ``X``/``U``；
2. 增广线性动力学只在**偏差坐标**下保证一阶一致性：对扰动控制序列
   ``U + δU``，用 ``Abar/Bbar`` 从 ``δz_0 = 0`` 推进得到的状态偏差，与用
   ``env.step_from_state`` 完整非线性重放得到的状态偏差一致，
   偏差本身量级为 ``O(δU)``、残差为 ``O(δU²)``。绝对状态推进与非线性重放
   不存在逐点相等关系（线性化截断），因此本文件不做绝对状态的逐点比较，
   只断言精确的块结构/控制记忆语义与偏差一阶一致性；
3. 目标函数沿单位控制方向的方向导数，与增广问题解析一阶变分一致
   （两个有限差分步长 ``1e-5``/``1e-6``，并检查 eps 稳定性）；
4. 控制差分惩罚只作用于 ``k = 1..N-1``（权重第 0 行不参与），
   并且只有最后一步权重非零时惩罚仍然激活（``is_active`` 与
   ``needs_control_augmentation`` 均为真）。

测试覆盖 RM65（6 自由度，`PlanningEnv`）与 R1D（7 自由度，`BoundRobotEnv`，
该机型的既有测试夹具）在力矩（torque）与位置（position）两种执行器模式下的
组合；固定随机种子保证可复现。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest

from src.dynamics.linearize import linearize_trajectory
from src.ilqt.objectives import (
    ControlDifferencePenalty,
    PlanningObjective,
    SolverReadyProblem,
)
from src.ilqt.planning_env import PlanningEnv
from src.robot.model_factory import load_robot_model
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.bound_robot_env import BoundRobotEnv

_REPO_ROOT = Path(__file__).resolve().parent.parent

# 固定随机种子：控制序列与扰动方向均由此种子生成，保证失败可复现
_RNG_SEED = 20261130
# 轨迹步数：小 N，且只覆盖 k=1..N-1 的中间步
_HORIZON = 5
# 线性化中心差分步长
_LIN_EPS = 1e-6
# 控制差分惩罚权重标量：权重矩阵为 W * I
_QDU_WEIGHT = 2.0
# 偏差一致性验证使用的控制扰动幅度
_DEV_EPS = 1e-6
# 归一化方向导数验收容差
_FD_RTOL = 2e-3
_FD_ATOL = 2e-5
# 两个有限差分步长
_FD_EPS_LIST: tuple[float, ...] = (1e-5, 1e-6)
# 偏差一阶一致性容差：rtol=1e-10；atol 为 float64 舍入与 O(δU²) 截断的数值地板
_DEV_RTOL = 1e-10
_DEV_ATOL = 1e-12

_ROBOT_MODE_CASES: tuple[tuple[str, str], ...] = (
    ("rm65", "torque"),
    ("rm65", "position"),
    ("r1d", "torque"),
    ("r1d", "position"),
)
_CASE_IDS = ("rm65-torque", "rm65-position", "r1d-torque", "r1d-position")


class _RolloutEnv(Protocol):
    """测试所需的最小规划环境接口（PlanningEnv/BoundRobotEnv 均满足）。"""

    NQ: int
    NX: int
    NU: int

    @property
    def control_range(self) -> np.ndarray: ...

    def reset(self, q0: np.ndarray | None = None) -> np.ndarray: ...

    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray: ...

    def configure_actuator_mode(
        self,
        mode: str,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class _Case:
    """一个（机器人，执行器模式）测试用例的环境与初始关节角。"""

    robot: str
    mode: str
    env: _RolloutEnv
    q0: np.ndarray


@dataclass(frozen=True)
class _ProblemBundle:
    """固定种子下的完整测试数据：轨迹、线性化雅可比与增广求解问题。"""

    case: _Case
    X: np.ndarray
    U: np.ndarray
    As: list[np.ndarray]
    Bs: list[np.ndarray]
    local_cost: _QuadraticLocalCost
    objective: PlanningObjective
    problem: SolverReadyProblem


class _QuadraticLocalCost:
    """测试用二次型局部代价（实现 LocalCost 协议的最小集合）。

    代价形式（``x = [q, qdot]``，参考状态 ``x_ref = [q_ref, 0]``）::

        running_k = 0.5 (x-x_ref)^T Q  (x-x_ref) + 0.5 u^T R u
        terminal  = 0.5 (x-x_ref)^T Qf (x-x_ref)

    其中 ``Q = diag(I_nq, 0.5 I_nq)``、``Qf = diag(2 I_nq, I_nq)``、
    ``R = 0.05 I_nu``。导数与计值使用同一份解析式，便于方向导数对照。
    """

    def __init__(self, nq: int, nu: int, q_ref: np.ndarray) -> None:
        self.nq = int(nq)
        self.nu = int(nu)
        self.nx = 2 * self.nq
        self.x_ref = np.concatenate(
            [np.asarray(q_ref, dtype=np.float64), np.zeros(self.nq)]
        )
        self.Q = np.diag(
            np.concatenate([np.ones(self.nq), 0.5 * np.ones(self.nq)])
        )
        self.Qf = np.diag(
            np.concatenate([2.0 * np.ones(self.nq), np.ones(self.nq)])
        )
        self.R = 0.05 * np.eye(self.nu)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        """第 k 步 running 代价。"""
        dx = x - self.x_ref
        return float(0.5 * dx @ self.Q @ dx + 0.5 * u @ self.R @ u)

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """第 k 步 running 导数 ``(lx, lu, lxx, lux, luu)``。"""
        dx = x - self.x_ref
        return (
            self.Q @ dx,
            self.R @ u,
            self.Q.copy(),
            np.zeros((self.nu, self.nx)),
            self.R.copy(),
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价。"""
        dx = x - self.x_ref
        return float(0.5 * dx @ self.Qf @ dx)

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """终端导数 ``(lx, lxx)``。"""
        return self.Qf @ (x - self.x_ref), self.Qf.copy()

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """分项计值：running 与 terminal 两项。"""
        n_steps = int(U.shape[0])
        running = sum(self.running_cost(X[k], U[k], k) for k in range(n_steps))
        return {
            "quadratic_running": float(running),
            "quadratic_terminal": self.terminal_cost(X[n_steps]),
        }

    def describe(self) -> tuple[()]:
        """本测试局部项不注册术语表。"""
        return ()


def _load_r1d_environment(mode: str) -> tuple[BoundRobotEnv, np.ndarray]:
    """按既有 R1D 测试夹具方式构造 7 自由度环境与初始关节角。"""
    profile = load_robot_profile(_REPO_ROOT / "configs/robots/r1d_left.yaml")
    parameters = load_runtime_parameters(
        _REPO_ROOT / "configs/robots/r1d_sim_runtime_left.yaml", profile
    )
    env = BoundRobotEnv(load_robot_model(profile, parameters))
    if mode == "position":
        env.configure_actuator_mode(
            "position",
            kp=np.asarray(parameters.kp, dtype=np.float64),
            kd=np.asarray(parameters.kd, dtype=np.float64),
        )
    else:
        env.configure_actuator_mode("torque")
    env.reset()
    return env, np.asarray(parameters.init_q, dtype=np.float64).copy()


def _load_rm65_environment(mode: str) -> tuple[PlanningEnv, np.ndarray]:
    """按 RM65 既有测试方式构造 6 自由度 PlanningEnv 与初始关节角。"""
    # 延迟导入：避免测试收集阶段加载求解器装配链
    from src.real.runner_factory import DT, INIT_Q, KD, KP

    env = PlanningEnv(dt=DT)
    if mode == "position":
        env.configure_actuator_mode("position", kp=KP, kd=KD)
    else:
        env.configure_actuator_mode("torque")
    env.reset(INIT_Q)
    return env, np.asarray(INIT_Q, dtype=np.float64).copy()


@lru_cache(maxsize=4)
def _make_case(robot: str, mode: str) -> _Case:
    """构造（机器人，执行器模式）对应的环境与初始关节角（缓存复用）。"""
    if robot == "rm65":
        env, q0 = _load_rm65_environment(mode)
    elif robot == "r1d":
        env, q0 = _load_r1d_environment(mode)
    else:  # pragma: no cover - 参数化只会传入上述两种机器人
        raise ValueError(f"未知机器人: {robot!r}")
    return _Case(robot=robot, mode=mode, env=env, q0=q0)


def _nominal_state(case: _Case) -> np.ndarray:
    """构造名义初始状态 ``[q0, 0]``。"""
    return np.concatenate(
        [case.q0, np.zeros(case.env.NQ, dtype=np.float64)]
    )


def _rollout(
    env: _RolloutEnv, x0: np.ndarray, controls: np.ndarray
) -> np.ndarray:
    """用 ``env.step_from_state`` 做完整非线性重放，返回 ``(N+1, NX)`` 状态。"""
    n_steps = int(controls.shape[0])
    states = np.empty((n_steps + 1, env.NX), dtype=np.float64)
    states[0] = x0
    for k in range(n_steps):
        states[k + 1] = env.step_from_state(states[k], controls[k])
    return states


def _interior_controls(
    case: _Case, rng: np.random.Generator
) -> np.ndarray:
    """生成远离控制限位/位置跟踪误差裁剪区的控制序列 ``(N, NU)``。"""
    nu = case.env.NU
    pattern = rng.uniform(-1.0, 1.0, size=(_HORIZON, nu))
    if case.mode == "torque":
        torque_max = np.abs(case.env.control_range[:, 1])
        controls = 0.2 * torque_max[None, :] * pattern
    else:
        # 位置模式：在小邻域内跟踪初始关节角，确保 |u-q| 小于裁剪阈值
        controls = case.q0[None, :] + 0.02 * pattern
    lower = case.env.control_range[:, 0]
    upper = case.env.control_range[:, 1]
    # 距限位至少 0.01，保证线性化控制差分使用中心差分而非单侧差分
    assert np.all(controls > lower[None, :] + 0.01), "控制序列过于接近下限"
    assert np.all(controls < upper[None, :] - 0.01), "控制序列过于接近上限"
    return controls


def _active_weights(nu: int) -> np.ndarray:
    """构造 "激活" 的控制差分权重：第 0 行非零但应被忽略，1..N-1 为 W*I。"""
    weights = np.zeros((_HORIZON, nu, nu), dtype=np.float64)
    weights[0] = 3.0 * _QDU_WEIGHT * np.eye(nu)
    weights[1:] = _QDU_WEIGHT * np.eye(nu)
    return weights


def _build_problem(robot: str, mode: str) -> _ProblemBundle:
    """按固定种子构造测试轨迹、线性化雅可比与增广求解问题（缓存复用）。"""
    case = _make_case(robot, mode)
    rng = np.random.default_rng(_RNG_SEED)
    x0 = _nominal_state(case)
    U = _interior_controls(case, rng)
    X = _rollout(case.env, x0, U)
    As, Bs, _ = linearize_trajectory(case.env, X, U, eps=_LIN_EPS)

    local_cost = _QuadraticLocalCost(case.env.NQ, case.env.NU, case.q0)
    control_difference = ControlDifferencePenalty(_active_weights(case.env.NU))
    objective = PlanningObjective(
        local_cost, control_difference=control_difference
    )
    problem = objective.prepare(X, U, As, Bs)
    return _ProblemBundle(
        case=case,
        X=X,
        U=U,
        As=list(As),
        Bs=list(Bs),
        local_cost=local_cost,
        objective=objective,
        problem=problem,
    )


def _analytic_directional_derivative(
    problem: SolverReadyProblem,
    direction: np.ndarray,
) -> float:
    """增广问题沿单位控制方向 ``direction`` 的解析一阶变分。

    要求 ``direction`` 为单位方向（``||direction|| = 1``），
    则返回值即归一化方向导数 :math:`dJ/d\\epsilon`。
    """
    nx = problem.physical_nx
    nu = direction.shape[1]
    dz = np.zeros(nx + nu, dtype=np.float64)
    total = 0.0
    for k in range(len(problem.As)):
        lx, lu, _, _, _ = problem.stage_derivatives[k]
        total += float(lx @ dz) + float(lu @ direction[k])
        dz = problem.As[k] @ dz + problem.Bs[k] @ direction[k]
    terminal_lx, _ = problem.terminal_derivatives
    total += float(terminal_lx @ dz)
    return total


@pytest.mark.parametrize(("robot", "mode"), _ROBOT_MODE_CASES, ids=_CASE_IDS)
def test_augmented_dynamics_matches_physical_rollout(
    robot: str, mode: str
) -> None:
    """增广动力学结构精确 + 偏差坐标下与完整物理重放一阶一致。"""
    bundle = _build_problem(robot, mode)
    case = bundle.case
    env = case.env
    nq, nx, nu = env.NQ, env.NX, env.NU
    # 维度合同：RM65 6/12/6，R1D 7/14/7
    expected_dims = (6, 12, 6) if robot == "rm65" else (7, 14, 7)
    assert (nq, nx, nu) == expected_dims
    assert bundle.X.shape == (_HORIZON + 1, nx)
    assert bundle.U.shape == (_HORIZON, nu)
    # 轨迹远离限位/速度上限（构造约束）：关节偏移 < 0.1 rad、关节速度峰值
    # < 10 rad/s；R1D 初始姿态最小关节裕度 21.25°、qdot_max 下限 18.8 rad/s
    assert np.all(np.isfinite(bundle.X))
    max_excursion = float(
        np.max(np.abs(bundle.X[:, :nq] - case.q0[None, :]))
    )
    max_speed = float(np.max(np.abs(bundle.X[:, nq:])))
    assert max_excursion < 0.1
    assert max_speed < 10.0

    problem = bundle.problem
    n_steps = _HORIZON
    assert problem.control_memory_enabled is True
    assert problem.physical_nx == nx
    assert problem.Z.shape == (_HORIZON + 1, nx + nu)

    # 1) Z 布局：物理块 = X，第 0 步控制记忆 = 0，后续控制记忆 = U
    np.testing.assert_allclose(
        problem.Z[:, :nx], bundle.X, rtol=0.0, atol=0.0, err_msg="Z.X != X"
    )
    np.testing.assert_allclose(
        problem.Z[0, nx:], 0.0, rtol=0.0, atol=0.0, err_msg="p_0 != 0"
    )
    np.testing.assert_allclose(
        problem.Z[1:, nx:], bundle.U, rtol=0.0, atol=0.0, err_msg="p != U"
    )

    # 2) Abar/Bbar 块结构精确：物理块 = A/B，p 块按定义
    for k in range(n_steps):
        expected_abar = np.zeros((nx + nu, nx + nu), dtype=np.float64)
        expected_abar[:nx, :nx] = bundle.As[k]
        expected_bbar = np.zeros((nx + nu, nu), dtype=np.float64)
        expected_bbar[:nx, :] = bundle.Bs[k]
        expected_bbar[nx:, :] = np.eye(nu)
        np.testing.assert_allclose(
            problem.As[k],
            expected_abar,
            rtol=_DEV_RTOL,
            atol=_DEV_ATOL,
            err_msg=f"Abar[{k}] 块结构错误",
        )
        np.testing.assert_allclose(
            problem.Bs[k],
            expected_bbar,
            rtol=_DEV_RTOL,
            atol=_DEV_ATOL,
            err_msg=f"Bbar[{k}] 块结构错误",
        )

    # 3) 名义控制下增广线性推进：p_{k+1}=U_k，物理块=A_k x_k+B_k u_k
    z = problem.Z[0].copy()
    for k in range(n_steps):
        z_previous = z
        z = problem.As[k] @ z + problem.Bs[k] @ bundle.U[k]
        np.testing.assert_allclose(
            z[nx:],
            bundle.U[k],
            rtol=_DEV_RTOL,
            atol=_DEV_ATOL,
            err_msg=f"名义推进 p[{k + 1}] != U[{k}]",
        )
        np.testing.assert_allclose(
            z[:nx],
            bundle.As[k] @ z_previous[:nx] + bundle.Bs[k] @ bundle.U[k],
            rtol=_DEV_RTOL,
            atol=_DEV_ATOL,
            err_msg=f"名义推进物理块[{k + 1}] != A x + B u",
        )

    # 4) 扰动控制序列：增广线性偏差 与 env.step_from_state 完整重放偏差一致
    rng = np.random.default_rng(_RNG_SEED + 1)
    direction = rng.standard_normal((n_steps, nu))
    direction /= np.linalg.norm(direction)
    delta_u = _DEV_EPS * direction
    states_perturbed = _rollout(env, bundle.X[0].copy(), bundle.U + delta_u)

    dz = np.zeros(nx + nu, dtype=np.float64)
    deviations = np.empty((n_steps + 1, nx + nu), dtype=np.float64)
    deviations[0] = dz
    for k in range(n_steps):
        dz = problem.As[k] @ dz + problem.Bs[k] @ delta_u[k]
        deviations[k + 1] = dz

    # 控制记忆偏差 = 上一步扰动控制（p_{k+1} = u_k）
    np.testing.assert_allclose(
        deviations[1:, nx:],
        delta_u,
        rtol=_DEV_RTOL,
        atol=_DEV_ATOL,
        err_msg="扰动传播的控制记忆块 != 上一步扰动控制",
    )
    np.testing.assert_allclose(
        deviations[0], 0.0, rtol=0.0, atol=0.0, err_msg="δz_0 必须为 0"
    )

    deviation_numeric = states_perturbed - bundle.X
    deviation_linear = deviations[:, :nx]
    for k in range(n_steps + 1):
        np.testing.assert_allclose(
            deviation_linear[k],
            deviation_numeric[k],
            rtol=_DEV_RTOL,
            atol=_DEV_ATOL,
            err_msg=(
                f"物理块[{k}] 的增广线性偏差与完整重放偏差不一致"
                "（线性化只在一阶偏差坐标下成立，atol 覆盖 O(δU²) 截断）"
            ),
        )


@pytest.mark.parametrize(("robot", "mode"), _ROBOT_MODE_CASES, ids=_CASE_IDS)
def test_augmented_directional_derivative(robot: str, mode: str) -> None:
    """沿单位控制方向的有限差分方向导数与增广解析一阶变分一致。"""
    bundle = _build_problem(robot, mode)
    case = bundle.case
    env = case.env
    n_steps, nu = _HORIZON, env.NU
    problem = bundle.problem
    objective = bundle.objective

    rng = np.random.default_rng(_RNG_SEED + 2)
    direction = rng.standard_normal((n_steps, nu))
    direction /= np.linalg.norm(direction)

    j_nominal = float(objective.evaluate(bundle.X, bundle.U))
    analytic = _analytic_directional_derivative(problem, direction)
    # 方向导数不应退化到 0，否则对照无意义
    assert abs(analytic) > 1e-3

    numeric_values: list[float] = []
    for eps in _FD_EPS_LIST:
        controls_perturbed = bundle.U + eps * direction
        states_perturbed = _rollout(
            env, bundle.X[0].copy(), controls_perturbed
        )
        j_perturbed = float(
            objective.evaluate(states_perturbed, controls_perturbed)
        )
        numeric = (j_perturbed - j_nominal) / eps
        numeric_values.append(numeric)
        np.testing.assert_allclose(
            numeric,
            analytic,
            rtol=_FD_RTOL,
            atol=_FD_ATOL,
            err_msg=(
                f"{robot}-{mode} eps={eps:g}: 有限差分方向导数与解析变分不一致"
            ),
        )

    # eps 稳定性：两个有限差分步长的结果本身也必须落在同一容差内
    np.testing.assert_allclose(
        numeric_values[0],
        numeric_values[1],
        rtol=_FD_RTOL,
        atol=_FD_ATOL,
        err_msg=f"{robot}-{mode}: 不同 eps 的方向导数不稳定",
    )


def test_control_difference_ignores_first_weight_row() -> None:
    """控制差分惩罚不使用权重第 0 行：仅由 k=1..N-1 的权重决定。"""
    bundle = _build_problem("rm65", "torque")
    X, U = bundle.X, bundle.U
    As, Bs = bundle.As, bundle.Bs
    nu = bundle.case.env.NU
    n_steps = _HORIZON

    weights_row0_nonzero = _active_weights(nu)
    weights_row0_zero = weights_row0_nonzero.copy()
    weights_row0_zero[0] = 0.0
    penalty_nonzero = ControlDifferencePenalty(weights_row0_nonzero)
    penalty_zero = ControlDifferencePenalty(weights_row0_zero)
    objective_nonzero = PlanningObjective(
        bundle.local_cost, control_difference=penalty_nonzero
    )
    objective_zero = PlanningObjective(
        bundle.local_cost, control_difference=penalty_zero
    )
    assert penalty_nonzero.is_active(n_steps) is True

    # 第 0 行不参与计值
    assert float(objective_nonzero.evaluate(X, U)) == float(
        objective_zero.evaluate(X, U)
    )
    # 第 0 行不参与增广问题准备：Z/As/Bs/阶段导数/终端导数逐项一致
    problem_nonzero = objective_nonzero.prepare(X, U, As, Bs)
    problem_zero = objective_zero.prepare(X, U, As, Bs)
    assert problem_nonzero.control_memory_enabled is True
    assert problem_zero.control_memory_enabled is True
    np.testing.assert_array_equal(problem_nonzero.Z, problem_zero.Z)
    for k in range(n_steps):
        np.testing.assert_array_equal(problem_nonzero.As[k], problem_zero.As[k])
        np.testing.assert_array_equal(problem_nonzero.Bs[k], problem_zero.Bs[k])
        for field_nonzero, field_zero in zip(
            problem_nonzero.stage_derivatives[k],
            problem_zero.stage_derivatives[k],
            strict=True,
        ):
            np.testing.assert_array_equal(field_nonzero, field_zero)
    np.testing.assert_array_equal(
        problem_nonzero.terminal_derivatives[0],
        problem_zero.terminal_derivatives[0],
    )
    np.testing.assert_array_equal(
        problem_nonzero.terminal_derivatives[1],
        problem_zero.terminal_derivatives[1],
    )

    # 手算：J_du = 0.5 * Σ_{k=1..N-1} r_k^T W r_k，r_k = U[k]-U[k-1]
    W = _QDU_WEIGHT * np.eye(nu)
    expected_cost = 0.0
    for k in range(1, n_steps):
        r = U[k] - U[k - 1]
        expected_cost += 0.5 * float(r @ W @ r)
    np.testing.assert_allclose(
        penalty_nonzero.cost(U),
        expected_cost,
        rtol=1e-12,
        atol=1e-12,
        err_msg="控制差分手算代价不一致",
    )
    plain_objective = PlanningObjective(bundle.local_cost)
    np.testing.assert_allclose(
        objective_nonzero.evaluate(X, U),
        plain_objective.evaluate(X, U) + penalty_nonzero.cost(U),
        rtol=1e-12,
        atol=1e-12,
        err_msg="增广目标 ≠ 局部目标 + 控制差分惩罚",
    )

    # 增广阶段导数：控制记忆块 k=0 为 0，k>=1 为 -W r_k；控制梯度块加 W r_k
    nx = problem_nonzero.physical_nx
    for k in range(n_steps):
        lx, lu, _, _, _ = problem_nonzero.stage_derivatives[k]
        lx_local, lu_local, _, _, _ = bundle.local_cost.running_derivatives(
            X[k], U[k], k
        )
        if k == 0:
            np.testing.assert_allclose(
                lx[nx:], 0.0, rtol=0.0, atol=0.0,
                err_msg="k=0 控制记忆梯度必须为 0",
            )
            np.testing.assert_allclose(lu, lu_local, rtol=1e-12, atol=1e-12)
        else:
            r = U[k] - U[k - 1]
            np.testing.assert_allclose(
                lx[nx:],
                -(W @ r),
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"k={k} 控制记忆梯度 != -W r",
            )
            np.testing.assert_allclose(
                lu,
                lu_local + W @ r,
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"k={k} 控制梯度未叠加 W r",
            )
            np.testing.assert_allclose(
                lx[:nx], lx_local, rtol=1e-12, atol=1e-12
            )


def test_control_difference_last_step_only_still_active() -> None:
    """仅最后一步权重非零时惩罚仍激活；窗口缩短后不再激活。"""
    bundle = _build_problem("rm65", "torque")
    X, U = bundle.X, bundle.U
    As, Bs = bundle.As, bundle.Bs
    nu = bundle.case.env.NU
    n_steps = _HORIZON

    weights_last_only = np.zeros((n_steps, nu, nu), dtype=np.float64)
    weights_last_only[-1] = _QDU_WEIGHT * np.eye(nu)
    penalty = ControlDifferencePenalty(weights_last_only)
    objective = PlanningObjective(
        bundle.local_cost, control_difference=penalty
    )

    # k=1..N-1 中只有最后一步非零：窗口 N 激活，窗口 N-1 不激活
    assert penalty.is_active(n_steps) is True
    assert penalty.is_active(n_steps - 1) is False
    assert objective.requirements(n_steps).needs_control_augmentation is True
    assert (
        objective.requirements(n_steps - 1).needs_control_augmentation
        is False
    )

    r_last = U[n_steps - 1] - U[n_steps - 2]
    W = _QDU_WEIGHT * np.eye(nu)
    assert float(r_last @ W @ r_last) > 1e-6

    # 完整窗口准备：增广激活，且控制记忆梯度只在最后一步非零
    problem = objective.prepare(X, U, As, Bs)
    assert problem.control_memory_enabled is True
    assert problem.Z.shape == (n_steps + 1, problem.physical_nx + nu)
    np.testing.assert_allclose(
        problem.Z[0, problem.physical_nx:], 0.0, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        problem.Z[1:, problem.physical_nx:], U, rtol=0.0, atol=0.0
    )
    nx = problem.physical_nx
    for k in range(n_steps):
        lx = problem.stage_derivatives[k][0]
        if k < n_steps - 1:
            np.testing.assert_allclose(
                lx[nx:],
                0.0,
                rtol=0.0,
                atol=0.0,
                err_msg=f"仅最后一步有权重，k={k} 控制记忆梯度应为 0",
            )
        else:
            np.testing.assert_allclose(
                lx[nx:],
                -(W @ r_last),
                rtol=1e-12,
                atol=1e-12,
                err_msg="最后一步控制记忆梯度 != -W r",
            )

    # 计值增量 == 0.5 r_last^T W r_last
    penalty_only_gap = float(objective.evaluate(X, U)) - float(
        PlanningObjective(bundle.local_cost).evaluate(X, U)
    )
    np.testing.assert_allclose(
        penalty_only_gap,
        0.5 * float(r_last @ W @ r_last),
        rtol=1e-12,
        atol=1e-12,
        err_msg="仅最后一步生效时的计值增量不正确",
    )

    # 窗口缩短到 N-1：最后一个受惩罚环节被裁掉，增广关闭，问题退回物理维度
    short_problem = objective.prepare(
        X[:n_steps], U[: n_steps - 1], As[: n_steps - 1], Bs[: n_steps - 1]
    )
    assert short_problem.control_memory_enabled is False
    assert short_problem.Z.shape == (n_steps, nx)
    np.testing.assert_array_equal(short_problem.Z, X[:n_steps])
