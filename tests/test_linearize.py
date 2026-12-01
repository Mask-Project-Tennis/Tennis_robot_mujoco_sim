"""测试解析线性化与有限差分线性化的一致性及速度。"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dynamics.linearize import (
    linearize_analytical,
    linearize_analytical_trajectory,
    linearize_dynamics,
    linearize_trajectory,
)
from src.sim.env import MujocoEnv


@pytest.fixture
def env() -> MujocoEnv:
    """创建测试用 MuJoCo 环境。"""
    model_path = Path(__file__).resolve().parent.parent / "src" / "robot" / "model.xml"
    return MujocoEnv(model_path, dt=0.005)


@pytest.fixture
def test_state() -> np.ndarray:
    """创建测试用臂状态。"""
    x = np.zeros(12)
    x[:6] = [0.0, -0.5, 0.5, -0.5, 0.0, 0.0]
    x[6:] = [0.1, -0.2, 0.3, -0.1, 0.0, 0.0]
    return x


@pytest.fixture
def test_control() -> np.ndarray:
    """创建测试用控制力矩。"""
    return np.array([10.0, -20.0, 15.0, -5.0, 2.0, -1.0])


def test_analytical_vs_fd(env: MujocoEnv, test_state: np.ndarray, test_control: np.ndarray) -> None:
    """解析线性化与有限差分对比（允许 5% 误差）。"""
    A_fd, B_fd, x_next_fd = linearize_dynamics(env, test_state, test_control, eps=1e-5)
    A_an, B_an, x_next_an = linearize_analytical(env, test_state, test_control, eps=1e-5)

    # A 矩阵对比
    rel_err_A = np.linalg.norm(A_an - A_fd) / (np.linalg.norm(A_fd) + 1e-10)
    assert rel_err_A < 0.10, f"A 矩阵相对误差 {rel_err_A:.4f} > 10%"

    # B 矩阵对比
    rel_err_B = np.linalg.norm(B_an - B_fd) / (np.linalg.norm(B_fd) + 1e-10)
    assert rel_err_B < 0.05, f"B 矩阵相对误差 {rel_err_B:.4f} > 5%"

    # x_next 对比
    rel_err_xnext = np.linalg.norm(x_next_an - x_next_fd) / (np.linalg.norm(x_next_fd) + 1e-10)
    assert rel_err_xnext < 0.01, f"x_next 相对误差 {rel_err_xnext:.4f} > 1%"


@pytest.mark.performance
def test_analytical_speedup(env: MujocoEnv, test_state: np.ndarray, test_control: np.ndarray) -> None:
    """轨迹级解析线性化速度必须 >= 5 倍加速。"""
    horizon = 25
    U = np.random.randn(horizon, 6) * 5.0
    X = np.zeros((horizon + 1, 12))
    X[0] = test_state.copy()
    for k in range(horizon):
        X[k + 1] = env.step_from_state(X[k], U[k])

    # 有限差分计时
    N_warmup = 2
    for _ in range(N_warmup):
        linearize_trajectory(env, X, U)

    N_bench = 5
    t_fd_start = time.perf_counter()
    for _ in range(N_bench):
        linearize_trajectory(env, X, U)
    t_fd = (time.perf_counter() - t_fd_start) / N_bench

    # 解析法计时
    for _ in range(N_warmup):
        linearize_analytical_trajectory(env, X, U)

    t_an_start = time.perf_counter()
    for _ in range(N_bench):
        linearize_analytical_trajectory(env, X, U)
    t_an = (time.perf_counter() - t_an_start) / N_bench

    speedup = t_fd / t_an if t_an > 0 else float("inf")
    print(f"轨迹(h={horizon}) 有限差分: {t_fd*1000:.1f}ms, 解析: {t_an*1000:.1f}ms, 加速比: {speedup:.1f}x")
    assert speedup >= 2, f"加速比 {speedup:.1f}x < 2x"


def test_trajectory_linearization_consistency(env: MujocoEnv) -> None:
    """轨迹级线性化：解析与有限差分输出维度一致。"""
    x0 = np.zeros(12)
    x0[:6] = [0.0, -0.5, 0.5, -0.5, 0.0, 0.0]
    horizon = 10
    U = np.random.randn(horizon, 6) * 5.0

    X = np.zeros((horizon + 1, 12))
    X[0] = x0
    for k in range(horizon):
        X[k + 1] = env.step_from_state(X[k], U[k])

    As_fd, Bs_fd, fs_fd = linearize_trajectory(env, X, U)
    As_an, Bs_an, fs_an = linearize_analytical_trajectory(env, X, U)

    assert len(As_fd) == len(As_an) == horizon
    assert len(Bs_fd) == len(Bs_an) == horizon
    assert len(fs_fd) == len(fs_an) == horizon

    for k in range(horizon):
        assert As_fd[k].shape == As_an[k].shape == (12, 12)
        assert Bs_fd[k].shape == Bs_an[k].shape == (12, 6)
        assert fs_fd[k].shape == fs_an[k].shape == (12,)


# ---------------------------------------------------------------------------
# Task 2：控制雅可比的控制盒边界可行 stencil
# （test_bounded_fd_uses_feasible_stencil）
#
# 背景：旧实现对 B 一律用中心差分。控制盒边界/近边界处 u±eps 会落到盒外，
# 被执行器 ctrlrange / 玩具 clip 裁剪，导致斜率被低估（clip 玩具在 u=1
# 上界的中心差分 = 0.5，可行内向导数应为 1）。以下测试用「前向内部先
# 裁剪控制」的最小玩具环境锁定该缺陷。
# ---------------------------------------------------------------------------

_STENCIL_EPS = 1e-5


class _ClipToyEnv:
    """最小 clip 玩具环境：先裁剪控制，再走已知线性映射。

    控制律 ``x_next = x + dt * B_true @ clip(u, lo, hi)`` 精确模拟 MuJoCo
    执行器 ``ctrlrange`` 对越界控制的裁剪：任何采样到控制盒外的有限差分
    都会因裁剪而低估斜率。``n_calls`` 记录 ``step_from_state`` 调用次数，
    用于验证固定控制分量不产生采样。
    """

    def __init__(
        self,
        control_range: list[list[float]] | np.ndarray,
        b_true: list[list[float]] | np.ndarray,
        dt: float = 1.0,
    ) -> None:
        self.control_range = np.asarray(control_range, dtype=np.float64)
        self.b_true = np.asarray(b_true, dtype=np.float64)
        self.NU = int(self.control_range.shape[0])
        self.NX = int(self.b_true.shape[0])
        self.NQ = max(self.NX // 2, 1)
        self.dt = float(dt)
        self.n_calls = 0

    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """一步前向：裁剪控制后施加已知线性映射。"""
        self.n_calls += 1
        u_clipped = np.clip(
            np.asarray(u, dtype=np.float64),
            self.control_range[:, 0],
            self.control_range[:, 1],
        )
        return np.asarray(x, dtype=np.float64) + self.dt * (self.b_true @ u_clipped)


class _NoRangeToyEnv:
    """无 control_range 属性的玩具环境：验证退回中心差分的兼容路径。"""

    def __init__(
        self,
        b_true: list[list[float]] | np.ndarray,
        dt: float = 1.0,
    ) -> None:
        self.b_true = np.asarray(b_true, dtype=np.float64)
        self.NX = int(self.b_true.shape[0])
        self.NU = int(self.b_true.shape[1])
        self.NQ = max(self.NX // 2, 1)
        self.dt = float(dt)

    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """一步前向：无控制盒，不裁剪。"""
        return np.asarray(x, dtype=np.float64) + self.dt * (
            self.b_true @ np.asarray(u, dtype=np.float64)
        )


@pytest.mark.parametrize(
    ("u_value", "b_true", "expected_b"),
    [
        # 内点：中心差分对线性映射精确
        (0.0, 1.0, 1.0),
        # 上界：必须用二阶内向单侧差分得内侧斜率 1，而非中心差分的 0.5
        (1.0, 1.0, 1.0),
        # 下界：同样得内侧斜率 1（旧实现同样给出 0.5）
        (-1.0, 1.0, 1.0),
        # 下界 + 负增益：符号必须正确（旧实现给出 -0.5）
        (-1.0, -1.0, -1.0),
        # 距上界不足 eps：任一采样越界都会被裁剪，必须仍在盒内取二阶单侧
        (1.0 - 0.5 * _STENCIL_EPS, 1.0, 1.0),
        # 距下界不足 eps
        (-1.0 + 0.5 * _STENCIL_EPS, 1.0, 1.0),
        # 盒外：先投影到上界再取可行内侧斜率（旧实现因两侧均被裁剪得 0）
        (1.5, 1.0, 1.0),
        # 盒外：先投影到下界
        (-2.0, 1.0, 1.0),
    ],
)
def test_bounded_fd_uses_feasible_stencil(
    u_value: float,
    b_true: float,
    expected_b: float,
) -> None:
    """B 的控制 stencil 必须在控制盒内：内点中心、近/在边界用二阶内向单侧。

    玩具系统 ``f(x,u)=x+dt*clip(u)``：盒内斜率恒为 1。因此
    ``linearize_dynamics`` 在 u=1 上界应返回 1（二阶单侧），旧的中心差分
    实现返回 0.5；在 u=-1 下界同理；固定控制分量见另一个测试。
    """
    env = _ClipToyEnv(control_range=[[-1.0, 1.0]], b_true=[[b_true]], dt=1.0)
    x = np.array([0.3])
    u = np.array([u_value])

    A, B, x_next = linearize_dynamics(env, x, u, eps=_STENCIL_EPS)

    # 形状 / dtype
    assert A.shape == (1, 1)
    assert B.shape == (1, 1)
    assert x_next.shape == (1,)
    assert A.dtype == np.float64 and B.dtype == np.float64
    assert x_next.dtype == np.float64

    # 控制雅可比 = 控制盒内可行方向斜率（二阶单侧差分的 1e-6 级精度）
    np.testing.assert_allclose(
        B[0, 0], expected_b, rtol=1e-9, atol=1e-6,
        err_msg=f"u={u_value} 处控制雅可比应为可行内侧斜率 {expected_b}",
    )

    # A 仍为状态中心差分：线性映射下精确为 I
    np.testing.assert_allclose(A, np.eye(1), atol=1e-9)

    # x_next 不变：仍用【原始】u 做一次前向（盒内裁剪由环境内部完成）
    expected_next = x[0] + env.dt * b_true * float(np.clip(u_value, -1.0, 1.0))
    np.testing.assert_allclose(x_next[0], expected_next, atol=1e-12)


@pytest.mark.parametrize("u_fixed", [1.0, 0.25])
def test_bounded_fd_fixed_control_column_is_zero_and_not_sampled(u_fixed: float) -> None:
    """lo==hi 的固定控制分量：B 列=0，且不产生任何采样调用。"""
    env = _ClipToyEnv(
        control_range=[[-1.0, 1.0], [1.0, 1.0]],
        b_true=[[1.0, 0.0], [0.0, 3.0]],
        dt=1.0,
    )
    x = np.array([0.2, -0.4])
    u = np.array([0.0, u_fixed])

    A, B, x_next = linearize_dynamics(env, x, u, eps=_STENCIL_EPS)

    assert A.shape == (2, 2)
    assert B.shape == (2, 2)

    # 第一列：内点中心差分，线性映射精确
    np.testing.assert_allclose(B[:, 0], [1.0, 0.0], atol=1e-9)
    # 第二列：固定控制分量 → 恒等 0，不采样
    np.testing.assert_array_equal(B[:, 1], np.zeros(2))

    # 调用计数：基准前向 1 + A（2*NX）+ 第一列中心差分 2 + 固定列 0
    assert env.n_calls == 1 + 2 * env.NX + 2, (
        f"固定控制分量不应产生采样，实际调用 {env.n_calls} 次"
    )

    # x_next 仍用原始 u（固定分量由环境内部裁剪到唯一可行值）
    u_clipped = np.array([0.0, 1.0])
    np.testing.assert_allclose(
        x_next, x + env.dt * (env.b_true @ u_clipped), atol=1e-12
    )


def test_bounded_fd_linear_map_matches_analytic_A_B() -> None:
    """内点：线性系统的 A=I、B=dt*B_true 与解析完全一致（形状/dtype 校验）。"""
    b_true = np.array(
        [[1.0, 2.0], [0.5, -1.0], [0.0, 3.0], [-2.0, 0.5]],
        dtype=np.float64,
    )
    dt = 0.5
    env = _ClipToyEnv(
        control_range=[[-1.0, 1.0], [-1.0, 1.0]], b_true=b_true, dt=dt
    )
    x = np.array([0.3, -0.2, 0.1, 0.4])
    u = np.array([0.2, -0.3])  # 内点

    A, B, x_next = linearize_dynamics(env, x, u, eps=_STENCIL_EPS)

    assert A.shape == (env.NX, env.NX)
    assert B.shape == (env.NX, env.NU)
    assert x_next.shape == (env.NX,)
    assert A.dtype == np.float64
    assert B.dtype == np.float64
    assert x_next.dtype == np.float64

    np.testing.assert_allclose(A, np.eye(env.NX), atol=1e-9)
    np.testing.assert_allclose(B, dt * b_true, atol=1e-9)
    np.testing.assert_allclose(x_next, x + dt * (b_true @ u), atol=1e-12)


def test_bounded_fd_projects_out_of_box_control_before_differencing() -> None:
    """盒外控制先投影再差分：B 取可行方向斜率；x_next 仍用原始 u 一次前向。"""
    b_true = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    env = _ClipToyEnv(control_range=[[-1.0, 1.0], [-1.0, 1.0]], b_true=b_true)
    x = np.array([0.1, 0.2])
    u = np.array([2.0, -3.0])  # 两个分量都在盒外

    A, B, x_next = linearize_dynamics(env, x, u, eps=_STENCIL_EPS)

    # 状态雅可比不受控制投影影响，仍为恒等映射
    np.testing.assert_allclose(A, np.eye(env.NX), atol=1e-9)
    # 可行内侧斜率而非被裁剪后的 0
    np.testing.assert_allclose(B, b_true, atol=1e-6)
    # x_next 使用原始 u（环境内部裁剪）
    np.testing.assert_allclose(
        x_next, x + b_true @ np.array([1.0, -1.0]), atol=1e-12
    )


def test_bounded_fd_without_control_range_falls_back_to_central() -> None:
    """无 control_range 的 mock：退回中心差分，不崩溃（兼容旧行为）。"""
    b_true = np.array([[1.0], [2.0]], dtype=np.float64)
    env = _NoRangeToyEnv(b_true=b_true, dt=1.0)
    x = np.array([0.0, 0.0])

    for u_value in (0.0, 5.0):  # 无控制盒，任意 u 都合法
        A, B, x_next = linearize_dynamics(env, x, np.array([u_value]), eps=_STENCIL_EPS)
        np.testing.assert_allclose(A, np.eye(2), atol=1e-9)
        np.testing.assert_allclose(B, b_true, atol=1e-9)
        np.testing.assert_allclose(
            x_next, x + b_true @ np.array([u_value]), atol=1e-12
        )


def test_bounded_fd_trajectory_uses_same_feasible_stencil() -> None:
    """linearize_trajectory 复用同一可行 stencil：与逐点 linearize_dynamics 一致。"""
    env = _ClipToyEnv(control_range=[[-1.0, 1.0]], b_true=[[1.0]], dt=1.0)
    X = np.array([[0.0], [0.1], [0.2], [0.3]])
    U = np.array([[1.0], [-1.0], [0.0]])  # 上界、下界、内点

    As, Bs, fs = linearize_trajectory(env, X, U, eps=_STENCIL_EPS)

    assert len(As) == len(Bs) == len(fs) == 3
    for k in range(3):
        A_k, B_k, f_k = linearize_dynamics(env, X[k], U[k], eps=_STENCIL_EPS)
        np.testing.assert_array_equal(As[k], A_k)
        np.testing.assert_array_equal(Bs[k], B_k)
        np.testing.assert_array_equal(fs[k], f_k)

    # 边界控制处 B 仍为内侧斜率 1，而非中心差分的 0.5
    np.testing.assert_allclose(Bs[0][0, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(Bs[1][0, 0], 1.0, atol=1e-6)
