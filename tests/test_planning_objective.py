"""PlanningObjective 数学合同测试（T1，独立编写）。

仅使用文档化公开接口::

    from src.ilqt.objectives import PlanningObjective, ControlDifferencePenalty, LocalCost

契约来源：.workflow/objective-refactor-v1/objective-refactor-plan.md Task 1
及 objective-refactor-design.md 第一阶段第 1–5 条。

独立 oracle 原则：本文件的期望值只来自
  1. 设计文档的解析定义（手写公式与矩阵）；
  2. 对纯计值 ``evaluate(X,U)`` 的独立中心有限差分（梯度、Hessian）。
不使用生产求导结果生成期望值，也不导入 objectives 内部 helper。

覆盖的合同：
  - test_control_difference_matches_closed_form：
      U=[0,1,3]、W=2I 时 J_du=5、整条 U 梯度 [-2,-2,4]、
      Hessian=2[[1,-1,0],[-1,2,-1],[0,-1,1]]；
      重复计值/交错导数仍为 5；总分等于 breakdown 分项和；
      差分项不与局部项重复计入。
  - test_horizon_and_derivative_contracts：
      N=1 差分为零且不增广；N=0 明确 ValueError；仅末步 W 非零仍 active；
      非法 weights/输入拒绝；int/float32 归一化为 float64 C 连续；
      合法不定局部 Hessian 不被 prepare 拒绝；外部数组修改不影响目标。
  - test_prepare_owns_each_stage_derivative：
      局部项复用同一组导数缓冲时，prepare 必须对每步做独立快照，
      之后再次求导不得覆盖已准备的 problem；普通局部目标保持物理维度，
      差分 active 时 Z 按 (N+1, NX+NU) 增广。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.ilqt.objectives import (  # noqa: F401  —— LocalCost 可导入属于文档化公开接口
    ControlDifferencePenalty,
    LocalCost,
    PlanningObjective,
)

# 纯计值本身是精确二次式，1e-12 足够容纳浮点求和顺序差异。
_VALUE_TOL = 1e-12
# 中心差分截断/舍入误差容差（二阶差分用更松的 1e-6）。
_FD_ATOL = 1e-6


# ──────────────────────────────────────────────────────────────────────
# 独立 oracle 与容器适配辅助
# ──────────────────────────────────────────────────────────────────────


def _central_gradient(fn, U, h: float = 1e-6) -> np.ndarray:
    """对纯计值 fn(U) 做中心差分，得到整条 U 的梯度（独立 oracle，非生产求导）。"""
    U = np.array(U, dtype=np.float64)
    grad = np.zeros_like(U)
    for idx in np.ndindex(U.shape):
        up = U.copy()
        up[idx] += h
        down = U.copy()
        down[idx] -= h
        grad[idx] = (fn(up) - fn(down)) / (2.0 * h)
    return grad


def _central_hessian(fn, U, h: float = 1e-4) -> np.ndarray:
    """四点中心差分构造整条 U 的 Hessian（独立 oracle，非生产求导）。

    对二次形式该公式无截断误差，h=1e-4 时舍入误差约 1e-7 量级。
    """
    base = np.array(U, dtype=np.float64)
    shape = base.shape
    n = base.size
    flat = base.reshape(n)

    def f(v: np.ndarray) -> float:
        return fn(v.reshape(shape))

    hess = np.zeros((n, n))
    for i in range(n):
        e_i = np.zeros(n)
        e_i[i] = h
        for j in range(n):
            e_j = np.zeros(n)
            e_j[j] = h
            hess[i, j] = (
                f(flat + e_i + e_j)
                - f(flat + e_i - e_j)
                - f(flat - e_i + e_j)
                + f(flat - e_i - e_j)
            ) / (4.0 * h * h)
    return hess


def _stage_fields(snapshot):
    """取 stage 导数快照的 (lx, lu, lxx, lux, luu)。

    文档只规定字段语义，未固定容器类型；这里兼容属性名 ``lx/...``、
    ``l_x/...`` 或 5 元组三种等价表示，使断言聚焦“每步独立快照”而非容器细节。
    """
    if hasattr(snapshot, "lx"):
        return snapshot.lx, snapshot.lu, snapshot.lxx, snapshot.lux, snapshot.luu
    if hasattr(snapshot, "l_x"):
        return snapshot.l_x, snapshot.l_u, snapshot.l_xx, snapshot.l_ux, snapshot.l_uu
    seq = tuple(snapshot)
    assert len(seq) == 5, "stage 导数快照应含 5 个字段"
    return seq


def _terminal_fields(snapshot):
    """取 terminal 导数快照的 (lx, lxx)，容器适配同 ``_stage_fields``。"""
    if hasattr(snapshot, "lx"):
        return snapshot.lx, snapshot.lxx
    if hasattr(snapshot, "l_x"):
        return snapshot.l_x, snapshot.l_xx
    seq = tuple(snapshot)
    assert len(seq) == 2, "terminal 导数快照应含 2 个字段"
    return seq


# ──────────────────────────────────────────────────────────────────────
# 测试用 LocalCost 实现（协议方法齐全，不含生产代码依赖）
# ──────────────────────────────────────────────────────────────────────


class _ZeroLocalCost:
    """全零局部项：running/terminal 均为零，各阶导数均为零。"""

    def __init__(self, nx: int = 2, nu: int = 2) -> None:
        self._nx = nx
        self._nu = nu

    def running_cost(self, x, u, k) -> float:
        return 0.0

    def running_derivatives(self, x, u, k):
        return (
            np.zeros(self._nx),
            np.zeros(self._nu),
            np.zeros((self._nx, self._nx)),
            np.zeros((self._nu, self._nx)),
            np.zeros((self._nu, self._nu)),
        )

    def terminal_cost(self, x) -> float:
        return 0.0

    def terminal_derivatives(self, x):
        return np.zeros(self._nx), np.zeros((self._nx, self._nx))

    def breakdown(self, X, U) -> dict:
        return {"zero_local": 0.0}

    def describe(self):
        return ()


class _ConstLocalCost(_ZeroLocalCost):
    """各步常数 running + 常数 terminal 的局部项。

    只用于计值/分解测试：其导数刻意保持零，本测试不消费其导数。
    """

    def __init__(self, nx: int = 2, nu: int = 2,
                 running: float = 1.5, terminal: float = 2.5) -> None:
        super().__init__(nx, nu)
        self._running_c = running
        self._terminal_c = terminal

    def running_cost(self, x, u, k) -> float:
        return self._running_c

    def terminal_cost(self, x) -> float:
        return self._terminal_c

    def breakdown(self, X, U) -> dict:
        n_steps = len(X) - 1
        return {
            "const_running": n_steps * self._running_c,
            "const_terminal": self._terminal_c,
        }


class _IndefiniteLocalCost(_ZeroLocalCost):
    """返回合法对称不定控制 Hessian 的局部项（须被 prepare 接受）。"""

    def running_derivatives(self, x, u, k):
        lx, lu, lxx, lux, _luu = super().running_derivatives(x, u, k)
        return lx, lu, lxx, lux, np.array([[1.0, 2.0], [2.0, 1.0]])


class _BufferReusingLocalCost:
    """复用同一组导数缓冲的局部项；各步数值由 (x, u, k) 解析给定。

    模拟既有 Flyweight 约定：running_derivatives/terminal_derivatives 每次
    原地覆盖同一组数组并返回其引用。prepare 必须复制快照，否则各步会互相
    覆盖、且后续调用会改写已准备好的 problem。
    """

    def __init__(self, nx: int, nu: int) -> None:
        self._nx = nx
        self._nu = nu
        self.lx = np.zeros(nx)
        self.lu = np.zeros(nu)
        self.lxx = np.zeros((nx, nx))
        self.lux = np.zeros((nu, nx))
        self.luu = np.zeros((nu, nu))
        self.term_lx = np.zeros(nx)
        self.term_lxx = np.zeros((nx, nx))

    def running_cost(self, x, u, k) -> float:
        return 0.0

    def running_derivatives(self, x, u, k):
        for j in range(self._nx):
            self.lx[j] = 10.0 * k + x[j]
        for j in range(self._nu):
            self.lu[j] = 10.0 * k + u[j]
        for i in range(self._nx):
            for j in range(self._nx):
                self.lxx[i, j] = 100.0 * k + x[i] + x[j]
        for i in range(self._nu):
            for j in range(self._nx):
                self.lux[i, j] = 100.0 * k + u[i] + x[j]
        for i in range(self._nu):
            for j in range(self._nu):
                self.luu[i, j] = 100.0 * k + u[i] + u[j]
        return self.lx, self.lu, self.lxx, self.lux, self.luu

    def terminal_cost(self, x) -> float:
        return 0.0

    def terminal_derivatives(self, x):
        for j in range(self._nx):
            self.term_lx[j] = 7.0 + x[j]
        for i in range(self._nx):
            for j in range(self._nx):
                self.term_lxx[i, j] = 50.0 + x[i] + x[j]
        return self.term_lx, self.term_lxx

    def breakdown(self, X, U) -> dict:
        return {"buffer_local": 0.0}

    def describe(self):
        return ()


def _expected_stage(x: np.ndarray, u: np.ndarray, k: int):
    """手写 _BufferReusingLocalCost 在 (x,u,k) 处的导数期望。"""
    nx, nu = len(x), len(u)
    lx = np.array([10.0 * k + x[j] for j in range(nx)])
    lu = np.array([10.0 * k + u[j] for j in range(nu)])
    lxx = np.array([[100.0 * k + x[i] + x[j] for j in range(nx)] for i in range(nx)])
    lux = np.array([[100.0 * k + u[i] + x[j] for j in range(nx)] for i in range(nu)])
    luu = np.array([[100.0 * k + u[i] + u[j] for j in range(nu)] for i in range(nu)])
    return lx, lu, lxx, lux, luu


# ──────────────────────────────────────────────────────────────────────
# 合同 1：控制差分闭合形式（值、梯度、Hessian、分项）
# ──────────────────────────────────────────────────────────────────────


def test_control_difference_matches_closed_form():
    """U=[0,1,3]、W=2I：J_du=5，梯度 [-2,-2,4]，Hessian 2*[[1,-1,0],[-1,2,-1],[0,-1,1]]。"""
    nx, nu, horizon = 2, 1, 3
    weight = 2.0 * np.eye(nu)
    weights = np.tile(weight, (horizon, 1, 1))  # (N, NU, NU)
    penalty = ControlDifferencePenalty(weights)
    local = _ZeroLocalCost(nx, nu)
    objective = PlanningObjective(local_cost=local, control_difference=penalty)

    X = np.zeros((horizon + 1, nx))
    U = np.array([[0.0], [1.0], [3.0]])
    expect_value = 5.0
    expect_grad = np.array([[-2.0], [-2.0], [4.0]])
    # 手写 2*[[1,-1,0],[-1,2,-1],[0,-1,1]]，不调用生产函数生成。
    expect_hess = np.array([
        [2.0, -2.0, 0.0],
        [-2.0, 4.0, -2.0],
        [0.0, -2.0, 2.0],
    ])

    # —— (1) 纯计值闭合形式：5；重复计值、交错生产导数调用后仍为 5 ——
    assert objective.evaluate(X, U) == pytest.approx(expect_value, rel=0.0, abs=_VALUE_TOL)
    penalty.quadraticize(U)  # 交错调用生产求导，再计值必须不变
    assert objective.evaluate(X, U) == pytest.approx(expect_value, rel=0.0, abs=_VALUE_TOL)
    assert penalty.cost(U) == pytest.approx(expect_value, rel=0.0, abs=_VALUE_TOL)
    assert penalty.is_active(horizon)

    # —— (2) evaluate 与 breakdown 分项和一致，差分项不重复计入局部项 ——
    items = objective.breakdown(X, U)
    assert isinstance(items, dict) and items
    assert math.isclose(sum(items.values()), expect_value, rel_tol=0.0, abs_tol=_VALUE_TOL)

    plain_local = PlanningObjective(local_cost=local)
    plain_items = plain_local.breakdown(X, U)
    plain_value = plain_local.evaluate(X, U)
    assert plain_value == pytest.approx(0.0, rel=0.0, abs=_VALUE_TOL)
    # 加差分项后总分/分项和都只增加恰好 J_du 一次。
    assert math.isclose(
        objective.evaluate(X, U) - plain_value, expect_value,
        rel_tol=0.0, abs_tol=_VALUE_TOL,
    )
    assert math.isclose(
        sum(items.values()) - sum(plain_items.values()), expect_value,
        rel_tol=0.0, abs_tol=_VALUE_TOL,
    )

    # 非零局部项交叉验证：总分 = 局部总分 + J_du，且分项和 = 总分。
    const_local = _ConstLocalCost(nx, nu, running=1.5, terminal=2.5)
    const_plain = PlanningObjective(local_cost=const_local)
    const_diff = PlanningObjective(local_cost=const_local, control_difference=penalty)
    expect_local_value = horizon * 1.5 + 2.5  # 3 步 running + 1 个 terminal
    const_plain_value = const_plain.evaluate(X, U)
    assert const_plain_value == pytest.approx(expect_local_value, rel=0.0, abs=_VALUE_TOL)
    assert const_diff.evaluate(X, U) == pytest.approx(
        expect_local_value + expect_value, rel=0.0, abs=_VALUE_TOL
    )
    const_diff_items = const_diff.breakdown(X, U)
    const_plain_items = const_plain.breakdown(X, U)
    assert math.isclose(
        sum(const_diff_items.values()), const_plain_value + expect_value,
        rel_tol=0.0, abs_tol=_VALUE_TOL,
    )
    assert math.isclose(
        sum(const_diff_items.values()) - sum(const_plain_items.values()), expect_value,
        rel_tol=0.0, abs_tol=_VALUE_TOL,
    )

    # —— (3) 整条 U 梯度：解析 [-2,-2,4] 与 evaluate 中心差分两种独立证据 ——
    fd_grad = _central_gradient(lambda Uin: objective.evaluate(X, Uin), U)
    np.testing.assert_allclose(fd_grad, expect_grad, rtol=0.0, atol=_FD_ATOL)

    # 生产 quadraticize 的块按文档公式组装，作为与解析梯度/矩阵一致的附加证据；
    # 期望值仍来自手写解析定义。
    blocks = penalty.quadraticize(U)
    assert len(blocks) == horizon
    # 把每步的 (nu,nu) 块按控制步展平成 (N*NU, N*NU)；此处 NU=1，索引即步索引。
    assembled_grad = np.zeros(horizon * nu)
    assembled_hess = np.zeros((horizon * nu, horizon * nu))
    for k in range(horizon):
        dp, du, hpp, hup, huu = blocks[k]
        dp = np.asarray(dp, dtype=np.float64).reshape(nu)
        du = np.asarray(du, dtype=np.float64).reshape(nu)
        hpp = np.asarray(hpp, dtype=np.float64).reshape(nu, nu)
        hup = np.asarray(hup, dtype=np.float64).reshape(nu, nu)
        huu = np.asarray(huu, dtype=np.float64).reshape(nu, nu)
        if k == 0:
            # 窗口内定义不惩罚首步与窗口外命令之差：k=0 差分导数全零。
            for arr in (dp, du, hpp, hup, huu):
                np.testing.assert_allclose(arr, 0.0, rtol=0.0, atol=_VALUE_TOL)
            continue
        residual = U[k] - U[k - 1]
        np.testing.assert_allclose(dp, -(weight @ residual), rtol=0.0, atol=_VALUE_TOL)
        np.testing.assert_allclose(du, weight @ residual, rtol=0.0, atol=_VALUE_TOL)
        np.testing.assert_allclose(hpp, weight, rtol=0.0, atol=_VALUE_TOL)
        np.testing.assert_allclose(huu, weight, rtol=0.0, atol=_VALUE_TOL)
        np.testing.assert_allclose(hup, -weight, rtol=0.0, atol=_VALUE_TOL)
        # p_k = u_{k-1}：dp 汇入第 k-1 个控制，du 汇入第 k 个控制。
        prev = slice((k - 1) * nu, k * nu)
        curr = slice(k * nu, (k + 1) * nu)
        assembled_grad[prev] += dp
        assembled_grad[curr] += du
        assembled_hess[prev, prev] += hpp
        assembled_hess[prev, curr] += hup
        assembled_hess[curr, prev] += hup.T
        assembled_hess[curr, curr] += huu
    np.testing.assert_allclose(
        assembled_grad.reshape(horizon, nu), expect_grad, rtol=0.0, atol=_VALUE_TOL
    )
    np.testing.assert_allclose(assembled_hess, expect_hess, rtol=0.0, atol=_VALUE_TOL)

    # —— (4) 总 Hessian：手写解析矩阵与 evaluate 独立四点差分两种证据 ——
    fd_hess = _central_hessian(lambda Uin: objective.evaluate(X, Uin), U)
    np.testing.assert_allclose(fd_hess, expect_hess, rtol=0.0, atol=_FD_ATOL)


# ──────────────────────────────────────────────────────────────────────
# 合同 2：地平线、能力声明与导数/输入合同
# ──────────────────────────────────────────────────────────────────────


def test_horizon_and_derivative_contracts():
    """N=1 差分为零不增广、N=0 拒绝、能力/非法输入/归一化/防御性拷贝合同。"""
    nx, nu = 2, 2
    local = _ZeroLocalCost(nx, nu)

    # —— (1) N=1：控制差分为零且不要求增广 ——
    penalty_one = ControlDifferencePenalty(2.0 * np.eye(nu)[None, :, :])
    assert not penalty_one.is_active(1)
    assert penalty_one.cost(np.zeros((1, nu))) == pytest.approx(0.0, rel=0.0, abs=_VALUE_TOL)
    objective_one = PlanningObjective(local_cost=local, control_difference=penalty_one)
    assert not objective_one.requirements(1).needs_control_augmentation
    X_one = np.zeros((2, nx))
    U_one = np.zeros((1, nu))
    assert objective_one.evaluate(X_one, U_one) == pytest.approx(
        0.0, rel=0.0, abs=_VALUE_TOL
    )

    # —— (2) N=0：明确 ValueError，不构造空问题 ——
    objective_zero = PlanningObjective(local_cost=local)
    with pytest.raises(ValueError):
        objective_zero.requirements(0)

    # —— (3) 仅末步 W 非零：horizon 参数决定是否 active/增广 ——
    weight = np.array([[1.0, 0.0], [0.0, 2.0]])
    weights = np.zeros((3, nu, nu))
    weights[2] = weight
    penalty = ControlDifferencePenalty(weights)
    assert penalty.is_active(3)
    assert not penalty.is_active(2)  # horizon=2 只覆盖 weights[1]=0
    U3 = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]])
    # J_du = .5*(u2-u1)^T W (u2-u1) = .5*(1*4 + 2*4) = 6
    assert penalty.cost(U3) == pytest.approx(6.0, rel=0.0, abs=_VALUE_TOL)
    objective_active = PlanningObjective(local_cost=local, control_difference=penalty)
    assert objective_active.requirements(3).needs_control_augmentation
    assert not objective_active.requirements(2).needs_control_augmentation

    # —— (4) 非法 weights：NaN/Inf/错形状/非对称/非 PSD 均须 ValueError ——
    base_weights = np.tile(2.0 * np.eye(nu), (2, 1, 1))  # N=2
    nan_weights = base_weights.copy()
    nan_weights[1, 0, 0] = np.nan
    inf_weights = base_weights.copy()
    inf_weights[1, 0, 0] = np.inf
    wrong_ndim = np.zeros((2, nu))
    non_square = np.zeros((2, nu, nu - 1))
    nonsym_weights = base_weights.copy()
    nonsym_weights[1] = np.array([[1.0, 2.0], [3.0, 1.0]])
    nonpsd_weights = base_weights.copy()
    nonpsd_weights[1] = np.array([[1.0, 2.0], [2.0, 1.0]])  # 特征值 3, -1
    for bad_weights in (
        nan_weights,
        inf_weights,
        wrong_ndim,
        non_square,
        nonsym_weights,
        nonpsd_weights,
    ):
        with pytest.raises(ValueError):
            ControlDifferencePenalty(bad_weights)

    # object dtype / complex 输入被拒绝。
    object_weights = np.array(
        [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]], dtype=object
    )
    complex_weights = np.array(
        [[[1.0 + 1.0j, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]], dtype=np.complex128
    )
    for bad_weights in (object_weights, complex_weights):
        with pytest.raises((TypeError, ValueError)):
            ControlDifferencePenalty(bad_weights)

    # —— (5) 合法对称不定局部 Hessian：prepare 不拒绝 ——
    horizon = 3
    X = np.zeros((horizon + 1, nx))
    U = np.zeros((horizon, nu))
    As = np.tile(np.eye(nx), (horizon, 1, 1))
    Bs = np.zeros((horizon, nx, nu))
    indefinite = PlanningObjective(local_cost=_IndefiniteLocalCost(nx, nu))
    problem_indefinite = indefinite.prepare(X, U, As, Bs)
    assert problem_indefinite.Z.shape == (horizon + 1, nx)

    # —— (6) 有限 int/float32 输入规范化为 float64 C 连续输出 ——
    plain = PlanningObjective(local_cost=_ZeroLocalCost(nx, nu))
    X_int = np.arange((horizon + 1) * nx, dtype=np.int64).reshape(horizon + 1, nx)
    U_int = np.arange(horizon * nu, dtype=np.int64).reshape(horizon, nu)
    As_int = np.tile(np.eye(nx, dtype=np.int64), (horizon, 1, 1))
    Bs_int = np.zeros((horizon, nx, nu), dtype=np.int64)
    problem_int = plain.prepare(X_int, U_int, As_int, Bs_int)
    _assert_f64_c_contiguous(problem_int.Z, "Z")
    _assert_f64_c_contiguous(problem_int.As, "As")
    _assert_f64_c_contiguous(problem_int.Bs, "Bs")
    for k in range(horizon):
        for index, array in enumerate(_stage_fields(problem_int.stage_derivatives[k])):
            _assert_f64_c_contiguous(array, f"stage[{k}][{index}]")
    tlx, tlxx = _terminal_fields(problem_int.terminal_derivatives)
    _assert_f64_c_contiguous(tlx, "terminal.lx")
    _assert_f64_c_contiguous(tlxx, "terminal.lxx")

    problem_f32 = plain.prepare(
        X_int.astype(np.float32),
        U_int.astype(np.float32),
        As_int.astype(np.float32),
        Bs_int.astype(np.float32),
    )
    assert problem_f32.Z.dtype == np.float64
    assert problem_f32.Z.flags["C_CONTIGUOUS"]

    # —— (7) complex / object 轨迹输入被拒绝 ——
    with pytest.raises((TypeError, ValueError)):
        plain.evaluate(X, U.astype(np.complex128))
    with pytest.raises((TypeError, ValueError)):
        plain.prepare(X.astype(object), U, As, Bs)

    # —— (8) 构造后修改原始 weights 数组不改变目标内部状态 ——
    mutable_weights = np.tile(2.0 * np.eye(1), (3, 1, 1))
    copied_penalty = ControlDifferencePenalty(mutable_weights)
    one_local = _ZeroLocalCost(nx=2, nu=1)
    copied_objective = PlanningObjective(
        local_cost=one_local, control_difference=copied_penalty
    )
    X_copy = np.zeros((4, 2))
    U_copy = np.array([[0.0], [1.0], [3.0]])
    assert copied_objective.evaluate(X_copy, U_copy) == pytest.approx(
        5.0, rel=0.0, abs=_VALUE_TOL
    )
    mutable_weights[:] = 0.0
    assert copied_objective.evaluate(X_copy, U_copy) == pytest.approx(
        5.0, rel=0.0, abs=_VALUE_TOL
    )
    assert copied_penalty.cost(U_copy) == pytest.approx(5.0, rel=0.0, abs=_VALUE_TOL)

    # —— (9) evaluate/breakdown 的轨迹形状校验：非二维或行数不一致明确报错 ——
    with pytest.raises(ValueError):
        plain.evaluate(np.zeros((horizon, nx)), U)  # X 应为 horizon+1 步
    with pytest.raises(ValueError):
        plain.evaluate(X, np.zeros((horizon - 1, nu)))  # U 少一步
    with pytest.raises(ValueError):
        plain.evaluate(X, np.zeros(horizon))  # U 必须二维 (N,NU)
    with pytest.raises(ValueError):
        plain.breakdown(np.zeros((horizon, nx)), U)  # breakdown 同样校验 X
    with pytest.raises(ValueError):
        plain.breakdown(X, np.zeros((horizon + 1, nu)))  # breakdown 同样校验行数


def _assert_f64_c_contiguous(array, name: str) -> None:
    """断言数值数组为 float64 且 C 连续。"""
    arr = np.asarray(array)
    assert arr.dtype == np.float64, f"{name} dtype={arr.dtype}，应为 float64"
    assert arr.flags["C_CONTIGUOUS"], f"{name} 不是 C 连续布局"


# ──────────────────────────────────────────────────────────────────────
# 合同 3：prepare 对每步导数拥有独立快照
# ──────────────────────────────────────────────────────────────────────


def test_prepare_owns_each_stage_derivative():
    """局部项复用同一缓冲时，prepare 必须复制每步快照且不被后续求导覆盖。"""
    nx, nu, horizon = 2, 2, 3
    X = np.array([
        [0.0, 1.0],
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
    ])
    U = np.array([
        [0.0, -1.0],
        [1.0, 0.0],
        [2.0, 1.0],
    ])
    As = np.tile(np.eye(nx), (horizon, 1, 1))
    Bs = np.zeros((horizon, nx, nu))

    local = _BufferReusingLocalCost(nx, nu)
    objective = PlanningObjective(local_cost=local)
    problem = objective.prepare(X, U, As, Bs)

    expected = [_expected_stage(X[k], U[k], k) for k in range(horizon)]
    assert len(problem.stage_derivatives) == horizon

    # (a) 每步快照数值分别正确，且不与局部项的复用缓冲共享内存。
    stage_lx = []
    for k in range(horizon):
        lx, lu, lxx, lux, luu = _stage_fields(problem.stage_derivatives[k])
        for actual, source, name in (
            (lx, local.lx, "lx"),
            (lu, local.lu, "lu"),
            (lxx, local.lxx, "lxx"),
            (lux, local.lux, "lux"),
            (luu, local.luu, "luu"),
        ):
            assert actual is not source, f"stage[{k}].{name} 不得复用局部项缓冲对象"
            assert not np.shares_memory(actual, source), (
                f"stage[{k}].{name} 不得与局部项缓冲共享内存"
            )
        for actual, want, name in zip(
            (lx, lu, lxx, lux, luu), expected[k], ("lx", "lu", "lxx", "lux", "luu")
        ):
            np.testing.assert_allclose(
                actual, want, rtol=0.0, atol=_VALUE_TOL,
                err_msg=f"stage[{k}].{name} 快照数值错误",
            )
        stage_lx.append(lx)

    # (b) 各步快照之间互不共享内存（防止整段保留同一 Flyweight 对象）。
    for i in range(horizon):
        for j in range(i + 1, horizon):
            assert stage_lx[i] is not stage_lx[j]
            assert not np.shares_memory(stage_lx[i], stage_lx[j])

    # (c) terminal 快照同样独立于复用缓冲且数值正确。
    tlx, tlxx = _terminal_fields(problem.terminal_derivatives)
    assert tlx is not local.term_lx
    assert not np.shares_memory(tlx, local.term_lx)
    np.testing.assert_allclose(tlx, 7.0 + X[-1], rtol=0.0, atol=_VALUE_TOL)
    np.testing.assert_allclose(
        tlxx, 50.0 + X[-1][:, None] + X[-1][None, :], rtol=0.0, atol=_VALUE_TOL
    )

    # (d) prepare 之后再次求导覆盖复用缓冲：已准备的 problem 数值必须不变。
    X_new = X + 100.0
    U_new = U - 50.0
    for k in range(horizon):
        local.running_derivatives(X_new[k], U_new[k], k)
    local.terminal_derivatives(X_new[-1])
    for k in range(horizon):
        for actual, want in zip(_stage_fields(problem.stage_derivatives[k]), expected[k]):
            np.testing.assert_allclose(
                actual, want, rtol=0.0, atol=_VALUE_TOL,
                err_msg=f"再次求导后 stage[{k}] 快照被覆盖",
            )
    tlx_after, tlxx_after = _terminal_fields(problem.terminal_derivatives)
    np.testing.assert_allclose(tlx_after, 7.0 + X[-1], rtol=0.0, atol=_VALUE_TOL)
    np.testing.assert_allclose(
        tlxx_after, 50.0 + X[-1][:, None] + X[-1][None, :], rtol=0.0, atol=_VALUE_TOL
    )

    # (e) 普通局部目标（无差分）prepare 保持物理维度。
    plain = PlanningObjective(local_cost=_ZeroLocalCost(nx, nu))
    assert not plain.requirements(horizon).needs_control_augmentation
    plain_problem = plain.prepare(X, U, As, Bs)
    assert plain_problem.Z.shape == (horizon + 1, nx)
    assert plain_problem.physical_nx == nx
    assert not plain_problem.control_memory_enabled
    assert len(plain_problem.stage_derivatives) == horizon
    for k in range(horizon):
        lx, lu, lxx, lux, luu = _stage_fields(plain_problem.stage_derivatives[k])
        assert lx.shape == (nx,)
        assert lu.shape == (nu,)
        assert lxx.shape == (nx, nx)
        assert lux.shape == (nu, nx)
        assert luu.shape == (nu, nu)
    plx, plxx = _terminal_fields(plain_problem.terminal_derivatives)
    assert plx.shape == (nx,)
    assert plxx.shape == (nx, nx)

    # (f) 控制差分 active 时按能力增广：Z=(N+1, NX+NU)，physical_nx 不变。
    augmented_penalty = ControlDifferencePenalty(np.tile(2.0 * np.eye(nu), (horizon, 1, 1)))
    augmented = PlanningObjective(
        local_cost=_ZeroLocalCost(nx, nu), control_difference=augmented_penalty
    )
    assert augmented.requirements(horizon).needs_control_augmentation
    augmented_problem = augmented.prepare(X, U, As, Bs)
    assert augmented_problem.Z.shape == (horizon + 1, nx + nu)
    assert augmented_problem.physical_nx == nx
    assert augmented_problem.control_memory_enabled
    # 增广布局 z=[x,p]：p_0=0、p_(k+1)=u_k。
    np.testing.assert_allclose(
        augmented_problem.Z[:, :nx], X, rtol=0.0, atol=_VALUE_TOL
    )
    np.testing.assert_allclose(
        augmented_problem.Z[0, nx:], np.zeros(nu), rtol=0.0, atol=_VALUE_TOL
    )
    np.testing.assert_allclose(
        augmented_problem.Z[1:, nx:], U, rtol=0.0, atol=_VALUE_TOL
    )
    assert len(augmented_problem.stage_derivatives) == horizon
    for k in range(horizon):
        a_lx, a_lu, a_lxx, a_lux, a_luu = _stage_fields(
            augmented_problem.stage_derivatives[k]
        )
        assert a_lx.shape == (nx + nu,)
        assert a_lu.shape == (nu,)
        assert a_lxx.shape == (nx + nu, nx + nu)
        assert a_lux.shape == (nu, nx + nu)
        assert a_luu.shape == (nu, nu)
    a_tlx, a_tlxx = _terminal_fields(augmented_problem.terminal_derivatives)
    assert a_tlx.shape == (nx + nu,)
    assert a_tlxx.shape == (nx + nu, nx + nu)


# ──────────────────────────────────────────────────────────────────────
# M4：只实现协议公开方法的转移项必须可用（不得强迫实现未声明接口）
# ──────────────────────────────────────────────────────────────────────


class _BareTransition:
    """只实现 TransitionPenalty 协议两个公开方法的独立转移项（M4 反例）。

    数学定义：``f_k = 0.5 * ||x_{k+1}||^2``（x_next 由求解器 rollout 提供）。
    二次化按 Gauss-Newton：``G_x = A``、``G_u = B``，即
    ``l_x = Aᵀ x_next``、``l_u = Bᵀ x_next``、``l_xx = AᵀA``、
    ``l_ux = BᵀA``、``l_uu = BᵀB``。本类**不实现** ``is_active``。
    """

    def cost(self, x: np.ndarray, u: np.ndarray, x_next: np.ndarray, k: int) -> float:
        """转移代价 0.5*||x_next||²。"""
        return 0.5 * float(np.dot(x_next, x_next))

    def quadraticize(
        self,
        x: np.ndarray,
        u: np.ndarray,
        x_next: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gauss-Newton 二次化块（不依赖任何未声明的活动性接口）。"""
        return (
            A.T @ x_next,
            B.T @ x_next,
            A.T @ A,
            B.T @ A,
            B.T @ B,
        )


def test_transition_penalty_with_only_public_protocol_methods_works() -> None:
    """合规转移项只需 cost/quadraticize：requirements/prepare/evaluate 均不得崩。"""
    from src.ilqt.objectives import TransitionPenalty

    nx, nu, horizon = 2, 2, 3
    transition = _BareTransition()
    assert isinstance(transition, TransitionPenalty)
    objective = PlanningObjective(
        local_cost=_ZeroLocalCost(nx, nu), transitions=(transition,)
    )

    X = np.linspace(-0.4, 0.8, num=(horizon + 1) * nx).reshape(horizon + 1, nx)
    U = np.linspace(0.1, 0.6, num=horizon * nu).reshape(horizon, nu)
    expected = sum(
        0.5 * float(np.dot(X[k + 1], X[k + 1])) for k in range(horizon)
    )
    assert objective.evaluate(X, U) == pytest.approx(expected, rel=0.0, abs=1e-12)
    breakdown = objective.breakdown(X, U)
    assert sum(breakdown.values()) == pytest.approx(expected, rel=0.0, abs=1e-12)

    # 活动性未声明时保守视为生效：必须要求完整 FD，且不能进 C++ 内核。
    requirements = objective.requirements(horizon)
    assert requirements.needs_full_fd is True
    assert requirements.needs_control_augmentation is False
    assert requirements.supports_cpp is False
    assert "transition_active:needs_full_fd" in requirements.reasons

    # prepare 必须走通，并把转移项二次化块合并进 stage 导数。
    As = [np.eye(nx, dtype=np.float64) for _ in range(horizon)]
    Bs = [np.zeros((nx, nu), dtype=np.float64) for _ in range(horizon)]
    problem = objective.prepare(X, U, As, Bs)
    assert len(problem.stage_derivatives) == horizon
    lx, lu, lxx, lux, luu = _stage_fields(problem.stage_derivatives[0])
    np.testing.assert_allclose(lx, X[1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(lu, np.zeros(nu), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(lxx, np.eye(nx), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(lux, np.zeros((nu, nx)), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(luu, np.zeros((nu, nu)), rtol=0.0, atol=1e-12)


def test_transition_penalty_optional_is_active_can_disable_full_fd() -> None:
    """协议可选活动性：显式 is_active=False 或全零内置加速度项不改变后端。"""
    from src.ilqt.objectives import DiscreteAccelerationPenalty

    def _zero_acceleration(nq: int, horizon: int) -> DiscreteAccelerationPenalty:
        return DiscreteAccelerationPenalty(
            np.zeros((horizon, nq, nq), dtype=np.float64), dt=0.1, nq=nq
        )

    zero = _zero_acceleration(2, 3)
    objective = PlanningObjective(
        local_cost=_ZeroLocalCost(2, 2), transitions=(zero,)
    )
    requirements = objective.requirements(3)
    assert requirements.needs_full_fd is False
    assert "transition_active:needs_full_fd" not in requirements.reasons
