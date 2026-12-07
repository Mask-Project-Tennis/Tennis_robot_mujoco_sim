"""T4 生产目标装配测试：运动权重迁移消费、Qdu 外置与加速度过渡能力。

测试目标（装配统一走 ``DefaultObjectiveFactory.prepare`` →
``ObjectiveInputs`` + ``ObjectiveBuildContext`` → ``build_objective``）：
1. ``select_motion_phase`` 的 far/mid/near 规则由配置层测试与目标工厂阶段权重测试覆盖；
2. ``JointVelocityTerm`` 的 Q_velocity 与旧 SmoothnessTerm
   （Q_qdot + Q_qddot/dt²）在相同阶段乘数下数值等价，并用手算
   J=½·Wv·vᵀv / 梯度 Wv·v / Hessian Wv·I 独立对照；
3. 控制变化率从局部项外置到 ``ControlDifferencePenalty``（k=1..N-1），
   且经目标 ``prepare`` 增广 Z；
4. Q_acceleration 全零时后端能力不变；非零时声明 full_fd 并拒绝旧 C++ 内核；
5. position 模式下控制努力项为零（不把目标总 Hessian 写成零）。

本文件使用最小 FakeEnv 数据，避免真实 MuJoCo 开销；真实 6/7 维矩阵由
tests/test_multi_robot_cost.py 覆盖。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ilqt.cost_terms import JointVelocityTerm, SmoothnessTerm


class _FakeEnv:
    """最小规划环境：NQ=2/NX=4/NU=2，只实现 CompositeCost 需要的方法。"""

    NQ = 2
    NX = 4
    NU = 2
    dt = 0.005

    def __init__(self) -> None:
        self.control_range = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=float)
        self._x = np.zeros(self.NX)

    def set_arm_state(self, x: np.ndarray) -> None:
        self._x = np.asarray(x, dtype=float).copy()

    def get_arm_state(self) -> np.ndarray:
        return self._x.copy()

    def update_kinematics(self) -> None:
        """FakeEnv 的 FK 由 get_ee_* 即时计算，无缓存需要刷新。"""

    def get_ee_pos(self) -> np.ndarray:
        return np.array([self._x[0], self._x[1], 0.1], dtype=float)

    def get_ee_vel(self) -> np.ndarray:
        return np.array([self._x[2], self._x[3], 0.0], dtype=float)

    def get_ee_jacp(self) -> np.ndarray:
        jac = np.zeros((3, self.NQ), dtype=float)
        jac[0, 0] = 1.0
        jac[1, 1] = 1.0
        return jac

    def get_ee_jacr(self) -> np.ndarray:
        return np.zeros((3, self.NQ), dtype=float)

    def get_ee_normal(self) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0], dtype=float)


def test_velocity_term_matches_legacy_smoothness_equivalence() -> None:
    """Q_velocity 与旧 SmoothnessTerm(Q_qdot + Q_qddot/dt², 同乘数) 数值等价。"""
    env = _FakeEnv()
    legacy = SmoothnessTerm(0.001, 0.0005, 0.0, NQ=2, NX=4, NU=2, dt=env.dt)
    legacy.set_smoothness_scale(1.0, 1.0, 1.0)
    new = JointVelocityTerm(20.001, NQ=2, NX=4)
    x = np.array([0.3, -0.2, 0.4, -0.5])
    u = np.zeros(2)
    fk = None
    assert new.running_cost(x, u, 0, fk) == pytest.approx(
        legacy.running_cost(x, u, 0, fk), rel=0.0, abs=1e-15
    )
    new_d = new.running_derivatives(x, u, 0, fk)
    old_d = legacy.running_derivatives(x, u, 0, fk)
    np.testing.assert_allclose(new_d.l_x, old_d.l_x, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(new_d.l_xx, old_d.l_xx, rtol=0.0, atol=1e-15)
    # 独立手算（不只靠旧 term 对照）：dt=.005 → Wv=Q_qdot+Q_qddot/dt²=20.001；
    # J=½·Wv·vᵀv、梯度速度块=Wv·v、Hessian 速度块=Wv·I、其余为零。
    assert 20.001 == pytest.approx(0.001 + 0.0005 / env.dt**2, rel=1e-15)
    qdot = x[2:]
    wv = 20.001
    assert new.running_cost(x, u, 0, fk) == pytest.approx(
        0.5 * wv * float(qdot @ qdot), rel=0.0, abs=1e-15
    )
    expected_lx = np.zeros(4)
    expected_lx[2:] = wv * qdot
    expected_lxx = np.zeros((4, 4))
    expected_lxx[2:, 2:] = wv * np.eye(2)
    np.testing.assert_allclose(new_d.l_x, expected_lx, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(new_d.l_xx, expected_lxx, rtol=0.0, atol=1e-15)
    assert new_d.l_u is None and new_d.l_uu is None


def test_qdu_moves_to_outer_objective_and_augments() -> None:
    """控制变化率外置：prepare 增广 Z 的 p 块=上一控制，requirements 增广。

    现行工厂 settings：R=.1、全阶段 Wdu=.5；N=3、NX=4（NQ=2）、NU=2。
    局部 ControlEffort 贡献 R·I，差分贡献（k≥1）Wdu·I，因此
    stage luu=(.1+(.5 if k>=1 else 0))·I。
    """
    env, objective, _ = _build_factory_objective(q_acceleration=0.0)
    requirements = objective.requirements(3)
    assert requirements.needs_control_augmentation is True
    assert requirements.needs_full_fd is False
    # 纯局部项声明 PSD 局部二次模型 → 无增广时支持 C++；增广则整次 Python。
    assert requirements.supports_cpp is False

    N, NX, NU = 3, env.NX, env.NU
    assert (NX, NU) == (4, 2)
    rng = np.random.default_rng(0)
    X = rng.normal(scale=0.1, size=(N + 1, NX))
    U = rng.normal(scale=0.2, size=(N, NU))
    As = np.tile(np.eye(NX), (N, 1, 1))
    Bs = np.zeros((N, NX, NU))
    problem = objective.prepare(X, U, As, Bs)
    assert problem.Z.shape == (N + 1, NX + NU)
    np.testing.assert_allclose(problem.Z[:, :NX], X, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(problem.Z[0, NX:], 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(problem.Z[1:, NX:], U, rtol=0.0, atol=0.0)
    assert problem.physical_nx == NX
    assert problem.control_memory_enabled is True
    # 控制差分二次化：stage k>=1 的 l_uu 增加 Wdu·I；k=0 不增加。
    for k, stage in enumerate(problem.stage_derivatives):
        np.testing.assert_allclose(
            stage[4], np.eye(NU) * (0.1 + (0.0 if k == 0 else 0.5)),
            rtol=0.0, atol=1e-12,
        )


def test_zero_qdu_keeps_backend_eligibility() -> None:
    """Qdu 全零：不增广、无 transitions、保留 psd_local_model 的 C++ 资格。"""
    env, objective, has_acceleration = _build_factory_objective(
        q_acceleration=0.0, q_control_difference=0.0
    )
    assert has_acceleration is False
    requirements = objective.requirements(3)
    assert requirements.needs_control_augmentation is False
    assert requirements.needs_full_fd is False
    assert requirements.supports_cpp is True
    X = np.zeros((4, env.NX))
    U = np.zeros((3, env.NU))
    As = np.tile(np.eye(env.NX), (3, 1, 1))
    Bs = np.zeros((3, env.NX, env.NU))
    problem = objective.prepare(X, U, As, Bs)
    assert problem.Z.shape == (4, env.NX)
    assert problem.control_memory_enabled is False


def test_qacceleration_requires_full_fd_and_rejects_cpp() -> None:
    """Q_acceleration>0：声明 full-FD、supports_cpp=False，并装配过渡惩罚。

    布尔能力不替代真实 C++ 拒绝哨兵（真实拒绝由
    tests/test_transition_objective.py 既有测试承担）。
    """
    _env, objective, has_acceleration = _build_factory_objective(
        q_acceleration=0.25, q_control_difference=0.0
    )
    assert has_acceleration is True
    assert len(objective.transitions) == 1
    requirements = objective.requirements(3)
    assert requirements.needs_full_fd is True
    assert requirements.supports_cpp is False


def test_position_mode_control_effort_is_zero() -> None:
    """position 模式：控制努力项 l_uu 精确为零；不把目标总 Hessian 写成零。"""
    env, objective, _ = _build_factory_objective(
        q_acceleration=0.0, q_control_difference=0.0, actuator_mode="position"
    )
    effort = objective.local_cost.running_terms[0]
    x = np.zeros(env.NX)
    u = np.ones(env.NU)
    derivs = effort.running_derivatives(x, u, 0, None)
    np.testing.assert_allclose(derivs.l_uu, np.zeros((2, 2)), rtol=0.0, atol=0.0)
    # 其他运行项不因 position 自动为零：JointVelocityTerm 仍在且速度块=Wv·I。
    velocity = [
        t
        for t in objective.local_cost.running_terms
        if isinstance(t, JointVelocityTerm)
    ]
    assert len(velocity) == 1
    d_velocity = velocity[0].running_derivatives(x, u, 0, None)
    np.testing.assert_allclose(d_velocity.l_xx[2:, 2:], np.eye(2), rtol=0.0, atol=1e-15)
    # torque 分支保留 R·u / R·I 手算（R=.1）。
    _, torque_objective, _ = _build_factory_objective(
        q_acceleration=0.0, q_control_difference=0.0
    )
    torque_effort = torque_objective.local_cost.running_terms[0]
    u_torque = np.full(env.NU, 0.3)
    d_torque = torque_effort.running_derivatives(x, u_torque, 0, None)
    np.testing.assert_allclose(d_torque.l_u, 0.1 * u_torque, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(d_torque.l_uu, 0.1 * np.eye(2), rtol=0.0, atol=1e-15)


# ──────────────────────────────────────────────────────────────────────
# T5 承接：Q_acceleration 非零走规范配置 → 工厂目标 → 真实求解
# ──────────────────────────────────────────────────────────────────────


class _SolverFakeEnv(_FakeEnv):
    """在 _FakeEnv 上补二阶积分器动力学，供真实 solve 路径使用。"""

    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """q_{k+1}=q+dt*qdot，qdot_{k+1}=qdot+dt*u。"""
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        return np.concatenate([x[: self.NQ] + self.dt * x[self.NQ :], x[self.NQ :] + self.dt * u])


def _factory_settings(
    *,
    q_acceleration: float,
    q_control_difference: float = 0.5,
) -> dict:
    """构造目标专属 settings（Q_acceleration 非零合法；Qdu 按用例显式给出）。"""
    phases = {
        stage: {
            "Q_velocity": 1.0,
            "Q_control_difference": q_control_difference,
            "Q_acceleration": q_acceleration,
        }
        for stage in ("far", "mid", "near")
    }
    return {
        "R": 0.1,
        "normal_weight": 0.5,
        "Q_p_base": np.eye(3) * 10.0,
        "Q_v_base": np.eye(3) * 2.0,
        "terminal_schedule": {
            "Q_p_scale_far": 5.0,
            "Q_v_scale_far": 3.0,
            "Q_p_scale_near": 8.0,
            "Q_v_scale_near": 120.0,
            "sigmoid_center": 0.10,
            "sigmoid_width": 0.03,
        },
        "phases": phases,
        "r_decay": {"use_r_decay": False, "ratio": 0.4},
    }


def _build_factory_objective(
    *,
    q_acceleration: float,
    q_control_difference: float = 0.5,
    actuator_mode: str = "torque",
):
    """经现行唯一装配路径构建生产目标（加速度/Qdu/执行模式按用例显式给出）。"""
    from pathlib import Path

    from src.ilqt.objectives.factory import (
        DefaultObjectiveFactory,
        ObjectiveBuildContext,
        default_objective_spec,
    )
    from src.ilqt.objectives.penalties import DiscreteAccelerationPenalty

    env = _SolverFakeEnv()
    factory = DefaultObjectiveFactory()
    spec = default_objective_spec()
    settings = _factory_settings(
        q_acceleration=q_acceleration,
        q_control_difference=q_control_difference,
    )
    inputs = factory.prepare(
        spec,
        dt=env.dt,
        joint_names=("q1", "q2"),
        actuator_mode=actuator_mode,
        settings=settings,
        base_dir=Path("."),
    )
    context = ObjectiveBuildContext(
        request_step=0,
        dt=env.dt,
        horizon=3,
        horizon_full=3,
        nq=env.NQ,
        nx=env.NX,
        nu=env.NU,
        joint_names=("q1", "q2"),
        actuator_mode=actuator_mode,
        k_hit=10,
        x_current=np.zeros(env.NX),
        p_hit=np.array([0.1, 0.2, 0.5]),
        p_schedule=np.array([0.1, 0.2, 0.5]),
        v_hit=np.zeros(3),
        n_des=np.array([0.0, 0.0, 1.0]),
        tube=None,
        ablation_mode="none",
        limits={},
    )
    objective = factory(inputs, context, env)
    has_acceleration = any(
        isinstance(term, DiscreteAccelerationPenalty) for term in objective.transitions
    )
    return env, objective, has_acceleration


def test_nonzero_qacceleration_flows_through_factory_and_solves_in_python() -> None:
    """非零 Q_acceleration：配置→工厂→TransitionPenalty→整次 Python full_fd 求解。"""
    from src.ilqt.solver import SolveDiagnostics, build_solver

    env, objective, has_acceleration = _build_factory_objective(q_acceleration=0.002)
    assert has_acceleration is True
    requirements = objective.requirements(3)
    assert requirements.needs_full_fd is True
    assert requirements.supports_cpp is False

    solver = build_solver(env=env, backend="auto", objective=objective, horizon=3)
    assert solver.backend == "python"
    X, U, history, usable = solver.solve_few_iters(
        env,
        None,
        np.zeros(env.NX),
        np.zeros((3, env.NU)),
        max_iter=3,
        skip_linesearch=True,
    )
    diagnostics: SolveDiagnostics = solver.last_solve_diagnostics
    assert usable is True
    assert diagnostics.linearization == "fd"
    assert X.shape == (4, env.NX)
    assert np.all(np.isfinite(U))
    assert np.all(np.isfinite(history))


def test_qacceleration_and_control_difference_blocks_are_both_kept() -> None:
    """Qacc 与 Qdu 同时启用：梯度块都保留，真实求解解不同且可用。"""
    from src.ilqt.solver import build_solver

    env_acc, objective_acc, _ = _build_factory_objective(q_acceleration=5.0)
    env_du, objective_du, has_acc = _build_factory_objective(q_acceleration=0.0)
    assert has_acc is False

    # 同一线性化点比较经 prepare 合并后的阶段导数：加速度项必须改变 l_u/l_uu。
    from src.dynamics.linearize import linearize_dynamics

    x = np.zeros(env_acc.NX)
    u = np.array([0.1, -0.05])
    A, B, _ = linearize_dynamics(env_acc, x, u, eps=1e-6)
    As = [A.copy() for _ in range(3)]
    Bs = [B.copy() for _ in range(3)]
    X = np.zeros((4, env_acc.NX))
    U = np.zeros((3, env_acc.NU))
    U[0] = u
    prepared_acc = objective_acc.prepare(X, U, As, Bs)
    prepared_du = objective_du.prepare(X, U, As, Bs)
    # 加速度 GN 块经 G_u 进入控制 Hessian（Qdu 只含相邻控制差分块）。
    stage_uu_acc = np.asarray(prepared_acc.stage_derivatives[0][4], dtype=float)
    stage_uu_du = np.asarray(prepared_du.stage_derivatives[0][4], dtype=float)
    assert np.abs(stage_uu_acc - stage_uu_du).sum() > 0.0
    stage_uu_acc0 = np.asarray(prepared_acc.stage_derivatives[1][4], dtype=float)
    stage_uu_du0 = np.asarray(prepared_du.stage_derivatives[1][4], dtype=float)
    assert np.abs(stage_uu_acc0 - stage_uu_du0).sum() > 0.0

    solver_acc = build_solver(env=env_acc, backend="auto", objective=objective_acc, horizon=3)
    solver_du = build_solver(env=env_du, backend="auto", objective=objective_du, horizon=3)
    _, U_acc, _, usable_acc = solver_acc.solve_few_iters(
        env_acc, None, np.zeros(env_acc.NX), np.zeros((3, env_acc.NU)),
        max_iter=3, skip_linesearch=True,
    )
    _, U_du, _, usable_du = solver_du.solve_few_iters(
        env_du, None, np.zeros(env_du.NX), np.zeros((3, env_du.NU)),
        max_iter=3, skip_linesearch=True,
    )
    assert usable_acc is True and usable_du is True
    assert np.all(np.isfinite(U_acc)) and np.all(np.isfinite(U_du))
    assert np.abs(U_acc - U_du).max() > 1e-8
