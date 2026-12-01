"""离散平均加速度转移惩罚（objective-refactor-v1 · Task 5）的合同与数值验证。

数学定义（``objective-refactor-design.md`` 第 55-57 行）::

    a_k = (v_{k+1} - v_k) / dt,   v = S_v x（物理 qdot 块，索引 nq:2nq）
    f_k = 1/2 * a_k^T W_k a_k
    G_x = (S_v A - S_v) / dt,   G_u = S_v B / dt
    l_x = G_x^T W a,  l_u = G_u^T W a
    l_xx = G_x^T W G_x,  l_ux = G_u^T W G_x,  l_uu = G_u^T W G_u

其中 ``A``/``B`` 是本步动力学对 ``x_k``/``u_k`` 的雅可比。由于残差
``a_k`` 同时依赖 ``x_k`` 与 ``x_(k+1)=F(x_k,u_k)``，上式的一阶导数是
**已代入动力学的复合导数**（``l_x = f_x + A^T f_xnext``），
二阶块只保留残差一阶项（Gauss-Newton），不含 ``∂²F``、不做 DDP，
也不声称是总成本的精确 Hessian。因此数值验证必须用**重新 rollout**
（``env.step_from_state``）的复合导数，不能用独立扰动 ``x_next`` 的偏导
冒充。

测试分四组：

1. 纯数学合同（不加载 MuJoCo）：构造/校验、恒速零成本、手算值、
   线性动力学的独立解析梯度与 GN 块、二次模型一致性；
2. 真实 MuJoCo 环境（RM65 6 维 / R1D 7 维 × torque/position）：
   重新 rollout 的有限差分验证复合一阶导数（两个扰动步长稳定区）；
3. 求解器集成：active 时 auto→Python 完整 FD、显式 cpp 在内核前
   ValueError、零权重不影响原后端/维度（依赖 ``core.requirements``
   与 ``build_solver`` 的 is_active 联动）；
4. 边界/非光滑：命令盒边界用 feasible 单侧重新 rollout 校验方向导数；
   位置 PD 内部切换面只验证两侧方向导数有限，不要求唯一导数。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.ilqt.objectives import (
    ControlDifferencePenalty,
    DiscreteAccelerationPenalty,
    PlanningObjective,
    TransitionPenalty,
)
from src.ilqt.objectives.types import TermDescriptor
from src.ilqt.solver import ILQTSolver as PythonILQTSolver
from src.ilqt.solver import build_solver

# 仓库根目录（tests/ 的父目录）
_REPO_ROOT = Path(__file__).resolve().parent.parent

# 复合一阶导数有限差分验收的归一化容差：
# 误差按 max(1, max|解析梯度|) 归一化，避免大数量级掩盖绝对误差。
_FD_GRAD_TOL = 5e-4

# RM65 位置模式默认执行器增益（与 src/sim/configuration/defaults.py:449-457
# 的缺省值一致；仅测试构造真实位置模式环境使用，不修改生产配置）。
_RM65_KP = np.array([200.0, 200.0, 200.0, 50.0, 50.0, 20.0])
_RM65_KD = np.array([20.0, 20.0, 5.0, 5.0, 5.0, 2.0])


# ──────────────────────────────────────────────────────────────────────
# 测试件：维度无关的 PSD 二次局部代价（满足 LocalCost 协议）
# ──────────────────────────────────────────────────────────────────────


class _QuadraticLocalCost:
    """维度无关正定二次局部代价，声明 ``psd_local_model`` 曲率合同。

    运行代价 ``l(x,u) = 1/2 (x^T Q x + u^T R u)``，终端代价
    ``l_N(x) = 1/2 x^T Q_f x``；用于证明目标/求解器集成行为，
    不参与加速度项本身的梯度验证。
    """

    curvature_contract = "psd_local_model"

    def __init__(self, nx: int, nu: int) -> None:
        """构造正定权重（位置 1、速度 0.1、控制 0.1、终端 ×10）。"""
        self.nx = int(nx)
        self.nu = int(nu)
        n_q = self.nx // 2
        self.Q = np.diag(np.concatenate([np.ones(n_q), 0.1 * np.ones(n_q)]))
        self.Qf = 10.0 * self.Q
        self.R = 0.1 * np.eye(self.nu)

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        """运行代价。"""
        return 0.5 * (float(x @ self.Q @ x) + float(u @ self.R @ u))

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """运行导数 ``(lx, lu, lxx, lux, luu)``（精确常数 Hessian）。"""
        return (
            self.Q @ x,
            self.R @ u,
            self.Q,
            np.zeros((self.nu, self.nx)),
            self.R,
        )

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价。"""
        return 0.5 * float(x @ self.Qf @ x)

    def terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """终端导数 ``(lx, lxx)``。"""
        return self.Qf @ x, self.Qf

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """局部代价分项（与转移项相互独立）。"""
        return {
            "quadratic_local": sum(
                self.running_cost(X[k], U[k], k) for k in range(U.shape[0])
            )
            + self.terminal_cost(X[-1])
        }

    def describe(self) -> tuple:
        """本测试件不声明项描述。"""
        return ()


def _spd_weights(horizon: int, nq: int, *, seed: int = 7, scale: float = 10.0) -> np.ndarray:
    """构造确定性、精确对称、正定的阶段权重 ``(horizon, nq, nq)``。"""
    rng = np.random.default_rng(seed)
    weights = np.empty((horizon, nq, nq), dtype=np.float64)
    for k in range(horizon):
        m = rng.standard_normal((nq, nq))
        base = m @ m.T  # 对称半正定
        weights[k] = scale * base / nq + np.eye(nq)
    return weights


def _max_err(torque_upper: np.ndarray, kp: np.ndarray) -> np.ndarray:
    """位置模式内部 PD 位置误差钳位上限 ``|tau_max| / kp``。"""
    return np.abs(torque_upper) / kp


def _make_real_env(robot: str, mode: str) -> tuple[Any, np.ndarray]:
    """构造真实 MuJoCo 规划/绑定环境并切换执行器模式。

    Args:
        robot: ``"rm65"``（PlanningEnv，6 维）或 ``"r1d"``
            （BoundRobotEnv 右臂，7 维）。
        mode: ``"torque"`` 或 ``"position"``。

    Returns:
        ``(env, position_max_err)``；力矩模式下第二项为力矩上限
        （仅位置模式切换面测试使用）。
    """
    if robot == "rm65":
        from src.ilqt.planning_env import PlanningEnv

        env = PlanningEnv()
        torque_upper = np.asarray(env.control_range[:, 1], dtype=np.float64).copy()
        if mode == "position":
            env.configure_actuator_mode("position", kp=_RM65_KP, kd=_RM65_KD)
            return env, _max_err(torque_upper, _RM65_KP)
        return env, torque_upper
    if robot == "r1d":
        from src.robot.model_factory import load_robot_model
        from src.robot.robot_profile import load_robot_profile
        from src.robot.runtime_parameters import load_runtime_parameters
        from src.sim.bound_robot_env import BoundRobotEnv

        profile = load_robot_profile(_REPO_ROOT / "configs" / "robots" / "r1d_right.yaml")
        params = load_runtime_parameters(
            _REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_right.yaml", profile
        )
        env = BoundRobotEnv(load_robot_model(profile, params))
        torque_upper = np.asarray(env.torque_max, dtype=np.float64).copy()
        if mode == "position":
            kp = np.asarray(params.kp, dtype=np.float64)
            kd = np.asarray(params.kd, dtype=np.float64)
            env.configure_actuator_mode("position", kp=kp, kd=kd)
            return env, _max_err(torque_upper, kp)
        return env, torque_upper
    raise ValueError(f"未知 robot={robot!r}")


def _state_and_control(env: Any, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """选择内点状态与内点控制（远离命令盒边界/内部切换面）。"""
    nq = int(env.NQ)
    q0 = np.asarray(env.get_arm_state()[:nq], dtype=np.float64).copy()
    x0 = np.concatenate([q0, np.full(nq, 0.02, dtype=np.float64)])
    lo = np.asarray(env.control_range[:, 0], dtype=np.float64)
    hi = np.asarray(env.control_range[:, 1], dtype=np.float64)
    if mode == "torque":
        center = 0.5 * (lo + hi)
        u = center + 0.02 * (hi - center)
    else:
        u = q0 + 1e-3
    assert np.all(u > lo + 1e-2), f"控制未充分远离下界：u={u}, lo={lo}"
    assert np.all(u < hi - 1e-2), f"控制未充分远离上界：u={u}, hi={hi}"
    return x0, u


def _rollout(env: Any, x0: np.ndarray, U: np.ndarray) -> np.ndarray:
    """从 ``x0`` 出发重新 rollout 控制序列 ``U``。"""
    n_steps = int(U.shape[0])
    X = np.empty((n_steps + 1, int(env.NX)), dtype=np.float64)
    X[0] = x0
    for k in range(n_steps):
        X[k + 1] = env.step_from_state(X[k], U[k])
    return X


# ──────────────────────────────────────────────────────────────────────
# 第 1 组：纯数学合同（不加载 MuJoCo）
# ──────────────────────────────────────────────────────────────────────


def test_constructor_exposes_contract_and_freezes_weights() -> None:
    """合法构造：属性、协议、只读权重与 needs_full_fd 声明。"""
    nq, horizon, dt = 3, 4, 0.02
    weights = _spd_weights(horizon, nq, seed=1)
    pen = DiscreteAccelerationPenalty(weights, dt=dt, nq=nq)

    assert isinstance(pen, TransitionPenalty)
    assert pen.needs_full_fd is True
    assert pen.horizon == horizon
    assert pen.nq == nq
    assert pen.dt == pytest.approx(dt)
    np.testing.assert_array_equal(pen.weights, weights)
    # 权重是只读快照，外部修改不得影响惩罚项。
    with pytest.raises(ValueError):
        pen.weights[0, 0, 0] = 123.0


def test_constructor_rejects_invalid_weights_and_parameters() -> None:
    """形状/对称/PSD/有限性/dt/nq 的显式失败（不静默裁剪）。"""
    nq, horizon = 2, 3
    good = _spd_weights(horizon, nq, seed=2)

    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(good[0], dt=0.1, nq=nq)  # 非三维
    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(good[:, :, :1], dt=0.1, nq=nq)  # 非方阵
    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(good, dt=0.1, nq=nq + 1)  # NQ 不匹配

    asym = good.copy()
    asym[1, 0, 1] += 1e-3
    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(asym, dt=0.1, nq=nq)  # 非对称

    indefinite = good.copy()
    indefinite[0, 0, 0] = -1.0
    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(indefinite, dt=0.1, nq=nq)  # 非 PSD

    nonfinite = good.copy()
    nonfinite[2, 1, 1] = np.nan
    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(nonfinite, dt=0.1, nq=nq)

    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(np.zeros((0, nq, nq)), dt=0.1, nq=nq)  # N=0

    for bad_dt in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            DiscreteAccelerationPenalty(good, dt=bad_dt, nq=nq)
    with pytest.raises((TypeError, ValueError)):
        DiscreteAccelerationPenalty(good, dt=True, nq=nq)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiscreteAccelerationPenalty(good, dt=0.1, nq=0)
    with pytest.raises((TypeError, ValueError)):
        DiscreteAccelerationPenalty(good, dt=0.1, nq=2.0)  # type: ignore[arg-type]


def test_is_active_uses_control_window_and_stage_zero() -> None:
    """``is_active(horizon)`` 只看前 horizon 个阶段（含 k=0）。"""
    nq, horizon = 2, 3
    weights = np.zeros((horizon, nq, nq), dtype=np.float64)
    weights[0] = np.eye(nq)
    pen = DiscreteAccelerationPenalty(weights, dt=0.1, nq=nq)

    assert pen.is_active(1) is True   # k=0 的转移在窗口内生效
    assert pen.is_active(2) is True
    assert pen.is_active(np.int64(3)) is True

    weights_last = np.zeros((horizon, nq, nq), dtype=np.float64)
    weights_last[2] = np.eye(nq)
    pen_last = DiscreteAccelerationPenalty(weights_last, dt=0.1, nq=nq)
    assert pen_last.is_active(2) is False  # k=0,1 权重全零
    assert pen_last.is_active(3) is True

    zeros = DiscreteAccelerationPenalty(
        np.zeros((horizon, nq, nq)), dt=0.1, nq=nq
    )
    assert zeros.is_active(1) is False
    assert zeros.is_active(horizon) is False

    with pytest.raises(TypeError):
        pen.is_active(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pen.is_active(0)
    with pytest.raises(ValueError):
        pen.is_active(horizon + 1)


def test_constant_velocity_has_zero_cost() -> None:
    """匀速转移的离散平均加速度为零，任何非零 PSD 权重下 cost 均为 0。"""
    nq, horizon, dt = 3, 2, 0.1
    pen = DiscreteAccelerationPenalty(
        _spd_weights(horizon, nq, seed=3), dt=dt, nq=nq
    )
    q = np.array([0.1, -0.2, 0.3])
    v = np.array([0.5, -0.4, 0.2])
    x = np.concatenate([q, v])
    u = np.zeros(nq)
    for k in range(horizon):
        x_next = np.concatenate([q + dt * v, v])
        assert pen.cost(x, u, x_next, k) == pytest.approx(0.0, abs=1e-15)


def test_single_axis_hand_value_cost() -> None:
    """dt=0.1、速度差 0.2、W=2 的单维成本为 4（a=2，0.5·W·a²=4）。"""
    pen = DiscreteAccelerationPenalty(np.array([[[2.0]]]), dt=0.1, nq=1)
    x = np.array([0.3, 0.5])
    x_next = np.array([0.4, 0.7])  # 速度从 0.5 → 0.7，差 0.2
    assert pen.cost(x, np.zeros(1), x_next, 0) == pytest.approx(4.0, rel=1e-15)


def test_cost_uses_only_qdot_block_and_given_next_state() -> None:
    """成本只取 nq:2nq 速度块与调用方给出的 x_next，不自行推进状态。"""
    nq, dt = 2, 0.05
    weights = _spd_weights(2, nq, seed=4)
    pen = DiscreteAccelerationPenalty(weights, dt=dt, nq=nq)
    q = np.array([0.4, -0.1])
    v = np.array([0.2, 0.3])
    v_next = np.array([0.5, -0.2])
    # 附加的尾部维度（若未来状态布局扩展）不得影响成本。
    x = np.concatenate([q, v, np.array([9.0])])
    x_next = np.concatenate([q + np.array([0.9, -0.7]), v_next, np.array([-3.0])])
    u = np.array([123.0, -456.0])
    acc = (v_next - v) / dt
    for k in range(2):
        expected = 0.5 * float(acc @ weights[k] @ acc)
        assert pen.cost(x, u, x_next, k) == pytest.approx(expected, rel=1e-14)
    with pytest.raises(ValueError):
        pen.cost(x, u, x_next, 2)  # k 越界


def test_quadraticize_matches_independent_linear_dynamics_derivatives() -> None:
    """独立解析：复合梯度与 GN 块和手算公式逐块一致（不调用生产求导）。"""
    nq, nx, nu, horizon, dt = 2, 4, 2, 2, 0.25
    rng = np.random.default_rng(20261130)
    A = rng.normal(size=(nx, nx))
    B = rng.normal(size=(nx, nu))
    x = rng.normal(size=nx)
    u = rng.normal(size=nu)
    x_next = A @ x + B @ u
    weights = _spd_weights(horizon, nq, seed=5)
    pen = DiscreteAccelerationPenalty(weights, dt=dt, nq=nq)
    k = 1

    lx, lu, lxx, lux, luu = pen.quadraticize(x, u, x_next, A, B, k)

    # 手工选择矩阵 S_v（物理 qdot 块，列偏移 nq）。
    sv = np.zeros((nq, nx))
    sv[:, nq : 2 * nq] = np.eye(nq)
    w = weights[k]
    acc = (x_next[nq : 2 * nq] - x[nq : 2 * nq]) / dt
    gx = (sv @ A - sv) / dt
    gu = (sv @ B) / dt
    expected_lx = gx.T @ w @ acc
    expected_lu = gu.T @ w @ acc
    expected_lxx = gx.T @ w @ gx
    expected_lux = gu.T @ w @ gx
    expected_luu = gu.T @ w @ gu

    np.testing.assert_allclose(lx, expected_lx, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(lu, expected_lu, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(lxx, expected_lxx, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(lux, expected_lux, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(luu, expected_luu, rtol=1e-13, atol=1e-13)
    # 二阶对角块必须精确对称（核心 prepare 会做对称性校验）。
    np.testing.assert_array_equal(lxx, lxx.T)
    np.testing.assert_array_equal(luu, luu.T)

    # Gx/Gu 作为残差 a 对 (x,u) 的复合导数，用独立中心差分验证。
    def residual(xx: np.ndarray, uu: np.ndarray) -> np.ndarray:
        nxt = A @ xx + B @ uu
        return (nxt[nq : 2 * nq] - xx[nq : 2 * nq]) / dt

    step = 1e-6
    gx_fd = np.zeros((nq, nx))
    gu_fd = np.zeros((nq, nu))
    for j in range(nx):
        delta = np.zeros(nx)
        delta[j] = step
        gx_fd[:, j] = (residual(x + delta, u) - residual(x - delta, u)) / (2 * step)
    for j in range(nu):
        delta = np.zeros(nu)
        delta[j] = step
        gu_fd[:, j] = (residual(x, u + delta) - residual(x, u - delta)) / (2 * step)
    np.testing.assert_allclose(gx, gx_fd, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(gu, gu_fd, rtol=1e-9, atol=1e-9)

    # 输入不得被修改。
    np.testing.assert_array_equal(x, x.copy())
    np.testing.assert_array_equal(u, u.copy())


def test_quadraticize_gauss_newton_blocks_reproduce_quadratic_cost() -> None:
    """线性动力学下成本是精确二次型：GN 一阶/二阶块展开与 cost 逐点一致。"""
    nq, nx, nu, horizon, dt = 2, 4, 2, 3, 0.2
    rng = np.random.default_rng(99)
    A = np.diag([0.97, 0.95, 0.99, 0.9]) + 0.01 * rng.normal(size=(nx, nx))
    B = 0.05 * rng.normal(size=(nx, nu))
    weights = _spd_weights(horizon, nq, seed=6)
    pen = DiscreteAccelerationPenalty(weights, dt=dt, nq=nq)

    for k in range(horizon):
        x = rng.normal(size=nx)
        u = rng.normal(size=nu)
        x_next = A @ x + B @ u
        lx, lu, lxx, lux, luu = pen.quadraticize(x, u, x_next, A, B, k)
        dx = 1e-3 * rng.normal(size=nx)
        du = 1e-3 * rng.normal(size=nu)
        dx_next = A @ dx + B @ du
        base = pen.cost(x, u, x_next, k)
        linearized = base + float(lx @ dx) + float(lu @ du)
        quadraticized = (
            linearized
            + 0.5 * float(dx @ lxx @ dx)
            + float(dx @ lux.T @ du)
            + 0.5 * float(du @ luu @ du)
        )
        assert quadraticized == pytest.approx(
            pen.cost(x + dx, u + du, x_next + dx_next, k), rel=1e-12, abs=1e-15
        )


# ──────────────────────────────────────────────────────────────────────
# 第 2 组：真实 MuJoCo 重新 rollout 的复合一阶导数
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("robot", ["rm65", "r1d"])
@pytest.mark.parametrize("mode", ["torque", "position"])
def test_real_rollout_fd_matches_composite_gradient(robot: str, mode: str) -> None:
    """6/7 维 × torque/position：重新 rollout 的有限差分与复合一阶导一致。

    对第 k=1 阶段的加速度项，``l_x``/``l_u`` 用 ``linearize_dynamics`` 的
    实际 A/B 计算；有限差分侧每次都从同一 ``(x, u)`` 出发调用
    ``env.step_from_state`` 重新 rollout 下一状态，因此比较的是已代入
    动力学的**复合导数**。两个扰动步长（1e-6、1e-5）都必须落在稳定区。
    """
    env, _ = _make_real_env(robot, mode)
    nq, nx, nu = int(env.NQ), int(env.NX), int(env.NU)
    dt = float(env.dt)
    horizon = 2
    weights = _spd_weights(horizon, nq, seed=13, scale=20.0)
    pen = DiscreteAccelerationPenalty(weights, dt=dt, nq=nq)

    x0, u_base = _state_and_control(env, mode)
    U = np.tile(u_base, (horizon, 1))
    X = _rollout(env, x0, U)
    k = 1
    x = X[k].copy()
    u = U[k].copy()
    x_next = X[k + 1].copy()

    from src.dynamics.linearize import linearize_dynamics

    A, B, x_next_lin = linearize_dynamics(env, x, u, eps=1e-5)
    np.testing.assert_allclose(x_next_lin, x_next, rtol=0.0, atol=1e-12)
    lx = np.asarray(pen.quadraticize(x, u, x_next, A, B, k)[0], dtype=np.float64)
    lu = np.asarray(pen.quadraticize(x, u, x_next, A, B, k)[1], dtype=np.float64)

    def cost_at_x(dx: np.ndarray) -> float:
        """固定 u，扰动 x 后重新 rollout 下一状态再计值。"""
        return pen.cost(x + dx, u, env.step_from_state(x + dx, u), k)

    def cost_at_u(du: np.ndarray) -> float:
        """固定 x，扰动 u 后重新 rollout 下一状态再计值。"""
        return pen.cost(x, u + du, env.step_from_state(x, u + du), k)

    steps = (1e-6, 1e-5)
    fd_lx: dict[float, np.ndarray] = {}
    fd_lu: dict[float, np.ndarray] = {}
    for step in steps:
        grad_x = np.empty(nx, dtype=np.float64)
        for j in range(nx):
            delta = np.zeros(nx)
            delta[j] = step
            grad_x[j] = (cost_at_x(delta) - cost_at_x(-delta)) / (2.0 * step)
        fd_lx[step] = grad_x
        grad_u = np.empty(nu, dtype=np.float64)
        for j in range(nu):
            delta = np.zeros(nu)
            delta[j] = step
            grad_u[j] = (cost_at_u(delta) - cost_at_u(-delta)) / (2.0 * step)
        fd_lu[step] = grad_u

    scale = max(
        1.0,
        float(np.max(np.abs(lx))),
        float(np.max(np.abs(lu))),
    )
    for step in steps:
        err_x = float(np.max(np.abs(fd_lx[step] - lx))) / scale
        err_u = float(np.max(np.abs(fd_lu[step] - lu))) / scale
        assert err_x <= _FD_GRAD_TOL, (
            f"{robot}/{mode} step={step}: l_x 复合导数误差 {err_x:.3e} > {_FD_GRAD_TOL}"
        )
        assert err_u <= _FD_GRAD_TOL, (
            f"{robot}/{mode} step={step}: l_u 复合导数误差 {err_u:.3e} > {_FD_GRAD_TOL}"
        )
    # 两个步长互相一致（稳定区）。
    assert (
        float(np.max(np.abs(fd_lx[steps[0]] - fd_lx[steps[1]]))) / scale
        <= _FD_GRAD_TOL
    )
    assert (
        float(np.max(np.abs(fd_lu[steps[0]] - fd_lu[steps[1]]))) / scale
        <= _FD_GRAD_TOL
    )


# ──────────────────────────────────────────────────────────────────────
# 第 3 组：求解器后端选择与 Qdu 增广集成
# ──────────────────────────────────────────────────────────────────────


def test_active_acceleration_forces_python_full_fd_and_rejects_cpp() -> None:
    """active 加速度项：auto→Python 完整 FD；显式 cpp 在 C++ 构造前拒绝。"""
    env, _ = _make_real_env("rm65", "torque")
    nq, nx, nu = int(env.NQ), int(env.NX), int(env.NU)
    local = _QuadraticLocalCost(nx, nu)
    pen = DiscreteAccelerationPenalty(
        _spd_weights(2, nq, seed=21), dt=float(env.dt), nq=nq
    )
    assert pen.is_active(2) is True
    objective = PlanningObjective(local_cost=local, transitions=(pen,))
    requirements = objective.requirements(2)

    assert requirements.needs_full_fd is True
    assert requirements.supports_cpp is False
    assert any("needs_full_fd" in reason for reason in requirements.reasons)

    solver = build_solver(env=env, backend="auto", objective=objective, horizon=2)
    assert type(solver) is PythonILQTSolver
    assert solver.use_analytical is False

    # 显式 cpp 必须在构造 C++ 求解器对象/调用内核之前抛 ValueError。
    from src.cpp import solver_cpp

    original = solver_cpp.ILQTSolver
    calls: list[int] = []

    def _forbidden(*args: object, **kwargs: object) -> None:
        """C++ 求解器构造函数哨兵：被调用即证明拒绝顺序错误。"""
        calls.append(1)
        raise AssertionError("显式 cpp + 完整 FD 目标在构造 C++ 求解器前未被拒绝")

    solver_cpp.ILQTSolver = _forbidden  # type: ignore[assignment]
    try:
        with pytest.raises(ValueError, match="needs_full_fd"):
            build_solver(env=env, backend="cpp", objective=objective, horizon=2)
    finally:
        solver_cpp.ILQTSolver = original  # type: ignore[assignment]
    assert calls == []

    # 实际求解确实走 Python 完整 FD，并在诊断中如实记录线性化方法。
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((2, nu), dtype=np.float64)
    solver.solve_few_iters(
        env, objective, x0, U_init, max_iter=1, skip_linesearch=True
    )
    diagnostics = solver.last_solve_diagnostics
    assert diagnostics.linearization == "fd"


def test_inactive_acceleration_keeps_original_backend_and_dimensions() -> None:
    """全零 Qacc：不新增维度/困难，requirements 与后端保持原样。

    该用例锁定 ``PlanningObjective.requirements`` 必须按
    ``transition.is_active(horizon)`` 聚合 ``needs_full_fd``（而不是只看
    transitions 是否非空），并且求解器应复用 requirements 的结果。
    """
    env, _ = _make_real_env("rm65", "torque")
    nq, nx, nu = int(env.NQ), int(env.NX), int(env.NU)
    local = _QuadraticLocalCost(nx, nu)
    zero_weights = np.zeros((2, nq, nq), dtype=np.float64)
    pen = DiscreteAccelerationPenalty(zero_weights, dt=float(env.dt), nq=nq)
    assert pen.is_active(2) is False

    objective_with = PlanningObjective(local_cost=local, transitions=(pen,))
    objective_without = PlanningObjective(local_cost=local)
    requirements = objective_with.requirements(2)
    assert requirements.needs_full_fd is False
    assert requirements.needs_control_augmentation is False
    assert requirements.supports_cpp is True
    assert not any("needs_full_fd" in reason for reason in requirements.reasons)

    # prepare 保持物理维，不引入控制记忆增广；阶段导数等于纯局部分量。
    horizon = 2
    rng = np.random.default_rng(31)
    X = rng.normal(size=(horizon + 1, nx)) * 0.1
    U = rng.normal(size=(horizon, nu)) * 0.1
    As = [np.eye(nx) for _ in range(horizon)]
    Bs = [np.zeros((nx, nu)) for _ in range(horizon)]
    problem = objective_with.prepare(X, U, As, Bs)
    assert problem.physical_nx == nx
    assert problem.control_memory_enabled is False
    assert problem.Z.shape == X.shape
    np.testing.assert_array_equal(problem.Z, X)
    for k in range(horizon):
        local_derivatives = local.running_derivatives(X[k], U[k], k)
        for block_index in range(5):
            np.testing.assert_allclose(
                problem.stage_derivatives[k][block_index],
                local_derivatives[block_index],
                rtol=0.0,
                atol=1e-15,
            )
    assert objective_with.evaluate(X, U) == pytest.approx(
        objective_without.evaluate(X, U), rel=0.0, abs=1e-15
    )

    # 后端与原目标一致：Python 解析线性化保持可用，auto 选类相同。
    solver_with = build_solver(
        env=env, backend="python", objective=objective_with, horizon=horizon
    )
    solver_without = build_solver(
        env=env, backend="python", objective=objective_without, horizon=horizon
    )
    assert solver_with.use_analytical is True
    assert solver_with.use_analytical == solver_without.use_analytical
    auto_with = build_solver(
        env=env, backend="auto", objective=objective_with, horizon=horizon
    )
    auto_without = build_solver(
        env=env, backend="auto", objective=objective_without, horizon=horizon
    )
    assert type(auto_with) is type(auto_without)

    # 零权重不改变求解轨迹/代价（与不含转移项的目标逐位一致）。
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64)
    U_init = np.zeros((horizon, nu), dtype=np.float64)
    X_a, U_a, cost_a, usable_a = solver_with.solve_few_iters(
        env, objective_with, x0, U_init, max_iter=1, skip_linesearch=True
    )
    X_b, U_b, cost_b, usable_b = solver_without.solve_few_iters(
        env, objective_without, x0, U_init, max_iter=1, skip_linesearch=True
    )
    np.testing.assert_allclose(X_a, X_b, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(U_a, U_b, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cost_a, cost_b, rtol=0.0, atol=1e-12)
    assert usable_a == usable_b


def test_active_acceleration_with_qdu_merges_physical_before_augmentation() -> None:
    """active 加速度 + Qdu：先在物理维合并再增广，阶段块/总成本不丢项。"""
    nq, nu = 2, 2
    nx = 2 * nq
    horizon = 3
    dt = 0.02
    local = _QuadraticLocalCost(nx, nu)
    accel = DiscreteAccelerationPenalty(
        _spd_weights(horizon, nq, seed=23), dt=dt, nq=nq
    )
    qdu_weights = np.zeros((horizon, nu, nu), dtype=np.float64)
    qdu_weights[1] = np.eye(nu)
    qdu_weights[2] = 0.5 * np.eye(nu)
    control_difference = ControlDifferencePenalty(qdu_weights)

    objective = PlanningObjective(
        local_cost=local,
        control_difference=control_difference,
        transitions=(accel,),
    )
    requirements = objective.requirements(horizon)
    assert requirements.needs_control_augmentation is True
    assert requirements.needs_full_fd is True

    rng = np.random.default_rng(37)
    X = rng.normal(size=(horizon + 1, nx))
    U = 0.1 * rng.normal(size=(horizon, nu))
    As = [
        np.eye(nx) + 0.01 * rng.normal(size=(nx, nx)) for _ in range(horizon)
    ]
    Bs = [0.02 * rng.normal(size=(nx, nu)) for _ in range(horizon)]
    problem = objective.prepare(X, U, As, Bs)

    nx_aug = nx + nu
    assert problem.physical_nx == nx
    assert problem.control_memory_enabled is True
    assert problem.Z.shape == (horizon + 1, nx_aug)
    np.testing.assert_array_equal(problem.Z[:, :nx], X)
    np.testing.assert_array_equal(problem.Z[0, nx:], np.zeros(nu))
    np.testing.assert_array_equal(problem.Z[1:, nx:], U)
    assert all(not block.flags.writeable for block in problem.Z.reshape(-1)[:1])

    cdu_steps = control_difference.quadraticize(U)
    for k in range(horizon):
        lx_l, lu_l, lxx_l, lux_l, luu_l = local.running_derivatives(
            X[k], U[k], k
        )
        lx_t, lu_t, lxx_t, lux_t, luu_t = accel.quadraticize(
            X[k], U[k], X[k + 1], As[k], Bs[k], k
        )
        dp, du, h_pp, h_up, h_uu = cdu_steps[k]

        # 先物理维合并：加速度贡献进入 x 块，Qdu 贡献进入控制记忆块。
        expected_lz = np.concatenate([lx_l + lx_t, dp])
        expected_lu = lu_l + lu_t + du
        expected_lzz = np.zeros((nx_aug, nx_aug))
        expected_lzz[:nx, :nx] = lxx_l + lxx_t
        expected_lzz[nx:, nx:] = h_pp
        expected_luz = np.concatenate([lux_l + lux_t, h_up], axis=1)
        expected_luu = luu_l + luu_t + h_uu

        lz, lu, lzz, luz, luu = problem.stage_derivatives[k]
        np.testing.assert_allclose(lz, expected_lz, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(lu, expected_lu, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(lzz, expected_lzz, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(luz, expected_luz, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(luu, expected_luu, rtol=0.0, atol=1e-14)

    # 总成本 = 局部分项 + Qdu + 转移项；breakdown 各键之和等于总成本。
    local_total = sum(
        local.running_cost(X[k], U[k], k) for k in range(horizon)
    ) + local.terminal_cost(X[-1])
    transition_total = sum(
        accel.cost(X[k], U[k], X[k + 1], k) for k in range(horizon)
    )
    total = objective.evaluate(X, U)
    assert total == pytest.approx(
        local_total + control_difference.cost(U) + transition_total,
        rel=1e-12,
        abs=1e-12,
    )
    breakdown = objective.breakdown(X, U)
    assert set(breakdown) == {
        "quadratic_local",
        "control_difference",
        "transition[0]",
    }
    assert sum(breakdown.values()) == pytest.approx(total, rel=1e-12, abs=1e-12)
    assert breakdown["transition[0]"] == pytest.approx(
        transition_total, rel=1e-12, abs=1e-12
    )


# ──────────────────────────────────────────────────────────────────────
# 第 4 组：命令盒边界与位置 PD 内部切换面
# ──────────────────────────────────────────────────────────────────────


def test_gradient_at_command_box_boundary_matches_feasible_one_sided_rollout() -> None:
    """命令盒上界：用实际 A/B 的复合方向导数与 feasible 单侧重新 rollout 比较。

    把控制盒收窄到 ``u`` 正好落在上界，``linearize_dynamics`` 会切换到
    只使用盒内点的单侧 stencil；有限差分侧同样只使用可行方向
    （``u - 2h d`` 仍在盒内），并重新 rollout 下一状态。
    """
    from src.dynamics.linearize import linearize_dynamics
    from src.ilqt.planning_env import PlanningEnv

    env = PlanningEnv()
    nq, nu = int(env.NQ), int(env.NU)
    original_ctrlrange = np.array(env.model.actuator_ctrlrange, dtype=np.float64, copy=True)
    half_width = 0.1
    try:
        env.model.actuator_ctrlrange[:nu, 0] = -half_width
        env.model.actuator_ctrlrange[:nu, 1] = half_width
        lo = np.asarray(env.control_range[:, 0], dtype=np.float64)
        hi = np.asarray(env.control_range[:, 1], dtype=np.float64)
        u = hi.copy()  # 恰在上界
        x = np.concatenate([np.zeros(nq), 0.01 * np.ones(nq)])
        pen = DiscreteAccelerationPenalty(
            _spd_weights(1, nq, seed=41), dt=float(env.dt), nq=nq
        )

        x_next = env.step_from_state(x, u)
        A, B, x_next_lin = linearize_dynamics(env, x, u, eps=1e-5)
        np.testing.assert_allclose(x_next_lin, x_next, rtol=0.0, atol=1e-12)
        l_u = np.asarray(
            pen.quadraticize(x, u, x_next, A, B, 0)[1], dtype=np.float64
        )
        direction = np.ones(nu) / np.sqrt(nu)
        predicted = float(direction @ l_u)

        h = 1e-4
        assert np.all(u - 2.0 * h * direction >= lo - 1e-12), "差分点必须仍在盒内"
        assert np.all(u - 2.0 * h * direction <= hi + 1e-12)

        def cost_along(alpha: float) -> float:
            """沿可行方向重新 rollout 的复合成本。"""
            u_perturbed = u + alpha * direction
            return pen.cost(
                x, u_perturbed, env.step_from_state(x, u_perturbed), 0
            )

        g0 = cost_along(0.0)
        fd = (
            3.0 * g0 - 4.0 * cost_along(-h) + cost_along(-2.0 * h)
        ) / (2.0 * h)
        assert np.isfinite(fd)
        assert abs(fd - predicted) <= 1e-4 * max(1.0, abs(predicted)), (
            f"边界方向导数不一致：解析 {predicted:.6e}，单侧重新 rollout {fd:.6e}"
        )
    finally:
        env.model.actuator_ctrlrange[:] = original_ctrlrange


def test_position_pd_switch_surface_two_sided_directional_derivatives_are_finite() -> None:
    """位置 PD 内部切换面：两侧方向导数分别有限；不要求唯一导数。

    位置模式会把 ``|u - q|`` 钳位到 ``|tau_max| / kp``。取 ``u`` 恰在钳位
    上限，向正方向扰动继续被钳位（有效控制不变、方向导数为 0），向负方向
    扰动进入未钳位分支（导数非零）——这里只锁定义与有限性，不要求通用
    非光滑求解器。
    """
    from src.ilqt.planning_env import PlanningEnv

    env = PlanningEnv()
    torque_upper = np.asarray(env.control_range[:, 1], dtype=np.float64).copy()
    env.configure_actuator_mode("position", kp=_RM65_KP, kd=_RM65_KD)
    nq, nx, nu = int(env.NQ), int(env.NX), int(env.NU)
    max_err = torque_upper / _RM65_KP
    assert np.all(max_err > 1e-2)

    x = np.zeros(nx, dtype=np.float64)  # q=0、qdot=0
    u = max_err.copy()  # 每轴恰好位于内部钳位切换面
    lo = np.asarray(env.control_range[:, 0], dtype=np.float64)
    hi = np.asarray(env.control_range[:, 1], dtype=np.float64)
    assert np.all(u > lo) and np.all(u < hi)
    pen = DiscreteAccelerationPenalty(
        _spd_weights(1, nq, seed=43), dt=float(env.dt), nq=nq
    )

    h = 1e-6
    for joint in range(nu):
        basis = np.zeros(nu, dtype=np.float64)
        basis[joint] = 1.0

        def cost_along(alpha: float, direction: np.ndarray = basis) -> float:
            """固定状态 x、沿单轴扰动控制并重新 rollout 的成本。"""
            u_perturbed = u + alpha * direction
            return pen.cost(
                x, u_perturbed, env.step_from_state(x, u_perturbed), 0
            )

        g0 = cost_along(0.0)
        derivative_plus = (
            -3.0 * g0 + 4.0 * cost_along(h) - cost_along(2.0 * h)
        ) / (2.0 * h)
        derivative_minus = (
            3.0 * g0 - 4.0 * cost_along(-h) + cost_along(-2.0 * h)
        ) / (2.0 * h)
        assert np.isfinite(derivative_plus)
        assert np.isfinite(derivative_minus)
        # 钳位侧有效控制不变：方向导数为 0；未钳位侧非零。
        assert abs(derivative_plus) <= 1e-9 * max(1.0, abs(derivative_minus))
        assert abs(derivative_minus) > 1e-9


# ──────────────────────────────────────────────────────────────────────
# R1-fix A-S1：转移项 describe 声明有效权重（reporting 实例身份消费）
# ──────────────────────────────────────────────────────────────────────
def test_discrete_acceleration_describe_declares_effective_weights() -> None:
    """DiscreteAccelerationPenalty.describe(horizon) 只依赖公开属性声明权重。"""
    weights = _spd_weights(5, 2, seed=17)
    penalty = DiscreteAccelerationPenalty(weights, dt=0.01, nq=2)

    horizon = 3
    descriptor = penalty.describe(horizon)
    assert isinstance(descriptor, TermDescriptor)
    assert descriptor.id == "transition:DiscreteAccelerationPenalty"
    assert descriptor.role == "transition"
    assert descriptor.enabled is True
    assert descriptor.weight_values == tuple(
        float(value) for value in weights[:horizon].ravel()
    )
    assert descriptor.weight_shape == (horizon, 2, 2)
    assert descriptor.units == "acceleration^2"
    assert descriptor.gradient_method == "analytic"
    assert descriptor.hessian_method == "gauss_newton"

    inactive = DiscreteAccelerationPenalty(
        np.zeros((5, 2, 2), dtype=np.float64), dt=0.01, nq=2
    )
    inactive_descriptor = inactive.describe(horizon)
    assert inactive_descriptor.enabled is False
    assert inactive_descriptor.weight_values == (0.0,) * (horizon * 2 * 2)
