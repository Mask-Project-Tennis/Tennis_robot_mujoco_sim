"""惩罚项独立测试 — 使用 MockFKContext，不依赖 MuJoCo。"""

import numpy as np
import pytest

from src.ilqt.cost import FKContext
from src.ilqt.cost_terms import (
    BodyAvoidanceTerm,
    ControlEffortTerm,
    JointLimitTerm,
    QdotLimitTerm,
    SmoothnessTerm,
    TcpSoftTerm,
    TerminalHitTerm,
    XWallTerm,
)


class MockFKContext:
    """测试用 FKContext 替身，纯数据不依赖 MuJoCo。

    新增 ``velocity_jacobian(epsilon=None)`` 接口（T3 合同）：返回
    v_ee 对完整状态 x=[q, qdot] 的 (3, NX) 雅可比。默认 ``J_v`` 为
    ``[0 | J_p]``，即 q 方向速度导数为零、qdot 方向等于位置雅可比，
    与“v_ee = J_p·qdot 且 J_p 不随 q 变化”的简化模型一致；需要验证
    速度 q 耦合（J_vq 非零）的用例显式传入 ``J_v``。
    """

    def __init__(self, p_ee=None, v_ee=None, J_p=None, J_r=None,
                 n_rack=None, J_n=None, J_v=None, NQ=6, NX=12):
        self._p_ee = p_ee if p_ee is not None else np.zeros(3)
        self._v_ee = v_ee if v_ee is not None else np.zeros(3)
        self._J_p = J_p if J_p is not None else np.zeros((3, NQ))
        self._J_r = J_r if J_r is not None else np.zeros((3, NQ))
        self._n_rack = n_rack if n_rack is not None else np.array([1.0, 0.0, 0.0])
        self._J_n = J_n if J_n is not None else np.zeros((3, NX))
        self.velocity_epsilon = 1e-6
        self._J_v = (
            np.hstack([np.zeros((3, NQ)), self._J_p])
            if J_v is None
            else np.asarray(J_v, dtype=np.float64)
        )

    def update(self, x):
        pass  # 测试中不需要真实 FK

    def velocity_jacobian(self, epsilon=None):
        """返回预置的速度雅可比（epsilon 在本替身中不参与计算）。"""
        return self._J_v

    @property
    def p_ee(self):
        return self._p_ee

    @property
    def v_ee(self):
        return self._v_ee

    @property
    def J_p(self):
        return self._J_p

    @property
    def J_r(self):
        return self._J_r

    @property
    def n_rack(self):
        return self._n_rack

    @property
    def J_n(self):
        return self._J_n


def test_control_effort_torque_mode():
    """力矩模式：l = ½ R uᵀu。"""
    term = ControlEffortTerm(R=2.0, NU=6)
    u = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    fk = MockFKContext()
    cost = term.running_cost(np.zeros(12), u, k=0, fk=fk)
    assert cost == pytest.approx(1.0)  # 0.5 * 2.0 * 1.0


def test_control_effort_position_mode():
    """位置模式：控制代价为零。"""
    term = ControlEffortTerm(R=2.0, actuator_mode=1, NU=6)
    u = np.ones(6)
    fk = MockFKContext()
    cost = term.running_cost(np.zeros(12), u, k=0, fk=fk)
    assert cost == 0.0


def test_control_effort_derivatives_torque():
    """力矩模式导数：l_u = R·u, l_uu = R。"""
    term = ControlEffortTerm(R=3.0, NU=6)
    u = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    fk = MockFKContext()
    d = term.running_derivatives(np.zeros(12), u, k=0, fk=fk)
    assert np.allclose(d.l_u, 3.0 * u)
    assert np.allclose(d.l_uu, 3.0 * np.eye(6))
    assert d.l_x is None  # 不依赖状态
    assert d.l_xx is None


def test_control_effort_r_schedule():
    """R 调度：时变 R_k 覆盖常数 R。"""
    schedule = np.array([1.0, 2.0, 3.0])
    term = ControlEffortTerm(R=0.0, R_schedule=schedule, NU=6)
    term.set_R_schedule(schedule)
    u = np.ones(6)
    fk = MockFKContext()
    # k=0: R=1.0, cost = 0.5 * 1.0 * 6 = 3.0
    assert term.running_cost(np.zeros(12), u, k=0, fk=fk) == pytest.approx(3.0)
    # k=1: R=2.0, cost = 0.5 * 2.0 * 6 = 6.0
    assert term.running_cost(np.zeros(12), u, k=1, fk=fk) == pytest.approx(6.0)


def test_control_effort_r_joint_scale():
    """关节级缩放：R_mat[j,j] *= scale。"""
    term = ControlEffortTerm(R=1.0, R_joint_scale={0: 0.5}, NU=6)
    u = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    fk = MockFKContext()
    # R_mat[0,0] = 1.0 * 0.5 = 0.5, cost = 0.5 * 0.5 * 4 = 1.0
    assert term.running_cost(np.zeros(12), u, k=None, fk=fk) == pytest.approx(1.0)


# ── SmoothnessTerm 测试 ──


def test_smoothness_qdot_cost():
    """Q_qdot 惩罚关节速度幅值。"""
    term = SmoothnessTerm(Q_qdot=2.0, Q_qddot=0.0, Q_du=0.0)
    x = np.zeros(12)
    x[6:] = 1.0  # qdot = [1,1,1,1,1,1]
    fk = MockFKContext()
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    assert cost == pytest.approx(0.5 * 2.0 * 6.0)  # 0.5*2*|qdot|^2 = 6.0


def test_smoothness_qdot_derivatives():
    """Q_qdot 导数：l_x[nq:] = Q·qdot, l_xx[nq:,nq:] = Q·I。"""
    term = SmoothnessTerm(Q_qdot=3.0, Q_qddot=0.0, Q_du=0.0)
    x = np.zeros(12)
    x[6:] = 2.0
    fk = MockFKContext()
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    assert np.allclose(d.l_x[6:], 3.0 * 2.0)
    assert np.allclose(d.l_x[:6], 0.0)  # 位置部分为零
    assert np.allclose(d.l_xx[6:, 6:], 3.0 * np.eye(6))


def test_smoothness_du_requires_u_prev():
    """Q_du 在 set_u_prev 前不产生代价；且 k=0 不应用 Q_du（k>0 守卫）。"""
    term = SmoothnessTerm(Q_qdot=0.0, Q_qddot=0.0, Q_du=5.0)
    u = np.ones(6)
    fk = MockFKContext()
    # 未设置 u_prev
    assert term.running_cost(np.zeros(12), u, k=0, fk=fk) == 0.0
    # 设置后 k=0 仍不产生代价（k>0 守卫，防止 _u_prev 残留幽灵代价）
    term.set_u_prev(np.zeros(6))
    assert term.running_cost(np.zeros(12), u, k=0, fk=fk) == 0.0
    # k>0 才产生代价
    cost = term.running_cost(np.zeros(12), u, k=1, fk=fk)
    assert cost == pytest.approx(0.5 * 5.0 * 6.0)


def test_smoothness_scale():
    """set_smoothness_scale 动态调整权重。"""
    term = SmoothnessTerm(Q_qdot=2.0, Q_qddot=0.0, Q_du=0.0)
    x = np.zeros(12)
    x[6:] = 1.0
    fk = MockFKContext()
    cost_base = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    term.set_smoothness_scale(qdot_scale=0.5, qddot_scale=1.0, du_scale=1.0)
    cost_scaled = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    assert cost_scaled == pytest.approx(cost_base * 0.5)


def test_smoothness_none_semantics():
    """None 语义：Q_qdot=Q_qddot=0 时 l_x=None；Q_du=0 时 l_u=None。

    对齐 ControlEffortTerm 与 RunningDerivatives None 约定——
    此项数学上不依赖该变量时返回 None（非零数组），便于 CompositeCost 跳过聚合。
    """
    # 全零权重：无状态依赖、无控制依赖
    term_zero = SmoothnessTerm(Q_qdot=0.0, Q_qddot=0.0, Q_du=0.0)
    fk = MockFKContext()
    d_zero = term_zero.running_derivatives(np.zeros(12), np.zeros(6), k=0, fk=fk)
    assert d_zero.l_x is None
    assert d_zero.l_xx is None
    assert d_zero.l_u is None
    assert d_zero.l_uu is None

    # 仅 qdot：有状态依赖、无控制依赖
    term_qdot = SmoothnessTerm(Q_qdot=1.0, Q_qddot=0.0, Q_du=0.0)
    d_qdot = term_qdot.running_derivatives(np.zeros(12), np.zeros(6), k=0, fk=MockFKContext())
    assert d_qdot.l_x is not None
    assert d_qdot.l_u is None

    # 仅 du：无状态依赖、有控制依赖
    term_du = SmoothnessTerm(Q_qdot=0.0, Q_qddot=0.0, Q_du=1.0)
    term_du.set_u_prev(np.zeros(6))
    d_du = term_du.running_derivatives(np.zeros(12), np.zeros(6), k=0, fk=MockFKContext())
    assert d_du.l_x is None
    assert d_du.l_u is not None


def test_smoothness_qddot_cost():
    """Q_qddot 用 qdot/dt 近似加速度：cost = 0.5*Q_qddot*|qdot/dt|^2。"""
    dt = 0.005
    term = SmoothnessTerm(Q_qdot=0.0, Q_qddot=4.0, Q_du=0.0, dt=dt)
    x = np.zeros(12)
    x[6:] = 0.01  # qdot = 0.01
    fk = MockFKContext()
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    qddot = 0.01 / dt
    assert cost == pytest.approx(0.5 * 4.0 * 6.0 * qddot * qddot)


# ── QdotLimitTerm 测试 ──


def test_qdot_limit_below_threshold():
    """关节速度低于阈值时代价为 0。"""
    thresholds = np.full(6, 2.0)
    term = QdotLimitTerm(Q_qdot_limit=100.0, qdot_limit_thresholds=thresholds)
    x = np.zeros(12)
    x[6:] = 1.0  # 全部低于 2.0
    fk = MockFKContext()
    assert term.running_cost(x, np.zeros(6), k=0, fk=fk) == 0.0


def test_qdot_limit_above_threshold():
    """关节速度超过阈值时产生 hinge 代价。"""
    thresholds = np.full(6, 1.0)
    term = QdotLimitTerm(Q_qdot_limit=100.0, qdot_limit_thresholds=thresholds)
    x = np.zeros(12)
    x[6:] = 2.0  # excess = 1.0 per joint
    fk = MockFKContext()
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    # 6 关节 × 0.5 × 100 × 1.0^2 = 300.0
    assert cost == pytest.approx(300.0)


def test_qdot_limit_disabled():
    """Q=0 时禁用：代价恒为 0，导数恒为零。"""
    thresholds = np.full(6, 1.0)
    term = QdotLimitTerm(Q_qdot_limit=0.0, qdot_limit_thresholds=thresholds)
    x = np.zeros(12)
    x[6:] = 5.0  # 远超阈值
    fk = MockFKContext()
    assert term.running_cost(x, np.zeros(6), k=0, fk=fk) == 0.0
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    assert np.allclose(d.l_x, 0.0)
    assert np.allclose(d.l_xx, 0.0)


def test_qdot_limit_derivatives():
    """导数：l_x[nq+j] = Q·excess·sign(qdot_j), l_xx 对角 = Q。"""
    thresholds = np.full(6, 1.0)
    term = QdotLimitTerm(Q_qdot_limit=100.0, qdot_limit_thresholds=thresholds)
    x = np.zeros(12)
    x[6:] = 2.0  # excess = 1.0 per joint
    fk = MockFKContext()
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    # 全部超限：l_x[6:] = 100 * 1.0 * sign(2.0) = 100
    assert np.allclose(d.l_x[6:], 100.0)
    assert np.allclose(d.l_x[:6], 0.0)  # 位置部分为零
    assert np.allclose(d.l_xx[6:, 6:], 100.0 * np.eye(6))
    assert d.l_u is None  # 不依赖控制
    assert d.l_uu is None


def test_qdot_limit_mixed():
    """部分超限部分未超限：仅超限关节贡献代价。"""
    thresholds = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    term = QdotLimitTerm(Q_qdot_limit=100.0, qdot_limit_thresholds=thresholds)
    x = np.zeros(12)
    x[6:] = [0.5, 2.0, -3.0, 0.0, 1.5, -0.5]  # 关节 1,2,4 超限
    fk = MockFKContext()
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    # excess: [0, 1.0, 2.0, 0, 0.5, 0] → 0.5*100*(1+4+0.25) = 262.5
    expected = 0.5 * 100.0 * (1.0**2 + 2.0**2 + 0.5**2)
    assert cost == pytest.approx(expected)
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    # l_x[7]=100*1*1=100, l_x[8]=100*2*(-1)=-200, l_x[10]=100*0.5*1=50
    assert np.isclose(d.l_x[7], 100.0)
    assert np.isclose(d.l_x[8], -200.0)
    assert np.isclose(d.l_x[10], 50.0)
    assert np.isclose(d.l_x[6], 0.0)  # 未超限
    assert np.isclose(d.l_x[9], 0.0)  # 未超限
    assert np.isclose(d.l_x[11], 0.0)  # 未超限


# ── TcpSoftTerm 测试 ──


def test_tcp_soft_below_threshold():
    """TCP 速度低于阈值时代价为 0。"""
    # J_p = identity → tcp_vel = qdot, tcp_speed = |qdot|
    J_p = np.eye(3, 6)
    fk = MockFKContext(J_p=J_p)
    term = TcpSoftTerm(Q_tcp_soft=5000.0, tcp_threshold=10.0)
    x = np.zeros(12)
    x[6:] = 1.0  # tcp_speed = sqrt(3) ≈ 1.73 < 10
    assert term.running_cost(x, np.zeros(6), k=0, fk=fk) == 0.0


def test_tcp_soft_above_threshold():
    """TCP 速度超过阈值时产生二次惩罚。"""
    J_p = np.eye(3, 6)
    fk = MockFKContext(J_p=J_p)
    term = TcpSoftTerm(Q_tcp_soft=5000.0, tcp_threshold=1.0)
    x = np.zeros(12)
    x[6:] = 1.0  # tcp_speed = sqrt(3) ≈ 1.732
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    excess = np.sqrt(3) - 1.0
    expected = 0.5 * 5000.0 * excess ** 2
    assert cost == pytest.approx(expected, rel=1e-4)


def test_tcp_soft_disabled():
    """Q=0 时禁用：代价恒为 0。"""
    J_p = np.eye(3, 6)
    fk = MockFKContext(J_p=J_p)
    term = TcpSoftTerm(Q_tcp_soft=0.0, tcp_threshold=1.0)
    x = np.zeros(12)
    x[6:] = 10.0
    assert term.running_cost(x, np.zeros(6), k=0, fk=fk) == 0.0
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    assert np.allclose(d.l_x, 0.0)
    assert d.l_u is None


def test_tcp_soft_derivatives_finite_difference():
    """导数与独立中心差分一致（全 NX；Gauss-Newton 近似）。

    本用例的 MockFKContext 取 q 方向速度导数 J_vq=0（默认 ``J_v=[0|J_p]``），
    故该项的 running_cost 作为 x 的函数不显式依赖 q，q 块解析梯度为零，
    与成本对 q 的中心差分为零一致（q 块非零时的验证见
    ``test_tcp_soft_uses_velocity_jacobian_q_block``）。
    对 qdot 块用两档步长 1e-7 / 1e-6 的中心差分交叉核验：
    步长 1e-7 时舍入误差放大（约 O(1e-16/1e-7)），1e-6 时截断误差仍可忽略，
    两者在 atol=1e-4 内一致，说明差分结果不是由单一步长的截断/舍入支配。
    """
    J_p = np.eye(3, 6)
    fk = MockFKContext(J_p=J_p)
    term = TcpSoftTerm(Q_tcp_soft=5000.0, tcp_threshold=0.5)
    x = np.zeros(12)
    x[6:] = [1.0, 0.5, -0.3, 0.0, 0.0, 0.0]
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)

    # q 方向：成本不显式依赖 q（mock 的 J_p 恒定），解析 q 块与差分都应为零
    assert np.allclose(d.l_x[:6], 0.0)

    for eps in (1e-7, 1e-6):
        grad_fd = np.zeros(12)
        for i in range(12):
            xp = x.copy()
            xp[i] += eps
            xm = x.copy()
            xm[i] -= eps
            cp = term.running_cost(xp, np.zeros(6), k=0, fk=fk)
            cm = term.running_cost(xm, np.zeros(6), k=0, fk=fk)
            grad_fd[i] = (cp - cm) / (2.0 * eps)
        np.testing.assert_allclose(
            d.l_x, grad_fd, atol=1e-4,
            err_msg=f"eps={eps} 时 TCP 速度 hinge 梯度与中心差分不一致",
        )


def test_tcp_soft_uses_velocity_jacobian_q_block():
    """TcpSoftTerm 导数使用完整速度雅可比 J_v=fk.velocity_jacobian()。

    合同（全 NX，删掉旧实现的 /speed 因子）：
        l_x   = Q·excess·(J_vᵀ·v̂)
        l_xx  = Q·J_vᵀ·(v̂ v̂ᵀ)·J_v          （激活集；Gauss-Newton）
    其中 v = J_p·qdot，v̂ = v/|v|，excess = |v| - threshold，v 只由 qdot 块
    进入成本，但 v_ee 对 q 的依赖通过速度雅可比 q 块 J_vq 进入一阶与 Hessian。
    期望值由合同公式独立手算（生产实现不参与生成期望）。
    """
    NQ, NX = 6, 12
    J_p = np.eye(3, 6)
    # 非零 q 块：J_vq[0,1]、J_vq[1,2]、J_vq[2,0] 打开耦合
    J_vq = np.zeros((3, 6))
    J_vq[0, 1] = 0.5
    J_vq[1, 2] = -0.25
    J_vq[2, 0] = 1.5
    J_v = np.hstack([J_vq, J_p])
    fk = MockFKContext(J_p=J_p, J_v=J_v, NQ=NQ, NX=NX)
    Q = 5000.0
    threshold = 0.5
    term = TcpSoftTerm(Q_tcp_soft=Q, tcp_threshold=threshold, NQ=NQ, NX=NX)
    x = np.zeros(NX)
    x[NQ:] = [1.0, 0.5, -0.3, 0.0, 0.0, 0.0]

    v = J_p @ x[NQ:]
    speed = float(np.linalg.norm(v))
    v_hat = v / speed
    excess = speed - threshold
    assert excess > 0.0  # 确保 hinge 激活

    # 手算期望（合同公式；不调用生产导数生成期望）
    expected_l_x = Q * excess * (J_v.T @ v_hat)
    expected_l_xx = Q * (J_v.T @ np.outer(v_hat, v_hat) @ J_v)

    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)

    np.testing.assert_allclose(d.l_x, expected_l_x, atol=1e-9)
    np.testing.assert_allclose(d.l_xx, expected_l_xx, atol=1e-9)

    # q 块必须非零（旧实现只有 qdot 块，缺少 J_vqᵀv̂ 的证据）
    assert np.linalg.norm(d.l_x[:NQ]) > 1.0
    # q 块与 qdot 块分开可手算核验
    np.testing.assert_allclose(d.l_x[:NQ], Q * excess * (J_vq.T @ v_hat))
    np.testing.assert_allclose(d.l_x[NQ:], Q * excess * (J_p.T @ v_hat))
    # Hessian 结构：对称、PSD（GN 形式为 J_vᵀ(v̂v̂ᵀ)J_v 的半正定缩放）
    assert np.allclose(d.l_xx, d.l_xx.T)
    assert np.linalg.eigvalsh(d.l_xx).min() >= -1e-8 * np.linalg.norm(d.l_xx, 2)
    # 本项不依赖控制
    assert d.l_u is None
    assert d.l_uu is None


def test_tcp_soft_threshold_one_sided_and_finite():
    """阈值处取单侧（未激活侧）定义，阈值两侧导数有限。

    hinge 在 |v|=threshold 处不可微：实现取左侧（未激活）极限，
    即 l_x=0、l_xx=0；紧邻阈值上方进入激活集后一阶/二阶导数有限。
    """
    J_p = np.eye(3, 6)
    fk = MockFKContext(J_p=J_p)
    Q = 5000.0
    threshold = 1.0
    term = TcpSoftTerm(Q_tcp_soft=Q, tcp_threshold=threshold)

    # 恰好等于阈值：|v| = |qdot| = 1，取单侧零导数
    x_at = np.zeros(12)
    x_at[6] = threshold
    assert term.running_cost(x_at, np.zeros(6), k=0, fk=fk) == 0.0
    d_at = term.running_derivatives(x_at, np.zeros(6), k=0, fk=fk)
    assert np.allclose(d_at.l_x, 0.0)
    assert np.allclose(d_at.l_xx, 0.0)

    # 阈值下方（未激活）：零导数
    x_below = np.zeros(12)
    x_below[6] = threshold - 1e-6
    d_below = term.running_derivatives(x_below, np.zeros(6), k=0, fk=fk)
    assert np.allclose(d_below.l_x, 0.0)
    assert np.allclose(d_below.l_xx, 0.0)

    # 阈值上方（激活）：代价与导数均有限且非零
    x_above = np.zeros(12)
    x_above[6] = threshold + 1e-4
    d_above = term.running_derivatives(x_above, np.zeros(6), k=0, fk=fk)
    assert np.all(np.isfinite(d_above.l_x))
    assert np.all(np.isfinite(d_above.l_xx))
    assert np.linalg.norm(d_above.l_x) > 0.0
    assert term.running_cost(x_above, np.zeros(6), k=0, fk=fk) > 0.0
    # 阈值处单侧定义的连续性：l_x 的模按 Q·excess 线性趋近 0
    assert np.linalg.norm(d_above.l_x) == pytest.approx(Q * 1e-4, rel=1e-9)
    x_near = np.zeros(12)
    x_near[6] = threshold + 1e-8
    d_near = term.running_derivatives(x_near, np.zeros(6), k=0, fk=fk)
    assert np.linalg.norm(d_near.l_x) == pytest.approx(Q * 1e-8, rel=1e-9)
    assert np.linalg.norm(d_near.l_x) < 1e-3


# ── TerminalHitTerm 测试 ──


def test_terminal_hit_cost_zero_at_target():
    """末端恰好在击打点时代价为 0。"""
    p_hit = np.array([0.5, -0.3, 1.0])
    v_hit = np.array([0.0, -3.0, 0.0])
    Q_p = np.diag([100.0, 100.0, 100.0])
    Q_v = np.diag([10.0, 10.0, 10.0])
    term = TerminalHitTerm(p_hit, v_hit, Q_p, Q_v, Q_n=0.0)
    fk = MockFKContext(p_ee=p_hit, v_ee=v_hit)
    assert term.terminal_cost(np.zeros(12), fk) == pytest.approx(0.0)


def test_terminal_hit_cost_position_error():
    """末端偏离击打点产生位置代价。"""
    p_hit = np.array([0.5, -0.3, 1.0])
    v_hit = np.array([0.0, 0.0, 0.0])
    Q_p = np.diag([100.0, 100.0, 100.0])
    Q_v = np.diag([0.0, 0.0, 0.0])  # 禁用速度代价
    term = TerminalHitTerm(p_hit, v_hit, Q_p, Q_v, Q_n=0.0)
    p_ee = p_hit + np.array([0.1, 0.0, 0.0])  # 偏移 0.1m
    fk = MockFKContext(p_ee=p_ee, v_ee=v_hit)
    cost = term.terminal_cost(np.zeros(12), fk)
    expected = 0.5 * 100.0 * 0.1 ** 2
    assert cost == pytest.approx(expected)


def test_terminal_hit_cost_velocity_error():
    """末端速度偏离期望速度产生速度代价。"""
    p_hit = np.array([0.0, 0.0, 0.0])
    v_hit = np.array([0.0, -3.0, 0.0])
    Q_p = np.diag([0.0, 0.0, 0.0])
    Q_v = np.diag([10.0, 10.0, 10.0])
    term = TerminalHitTerm(p_hit, v_hit, Q_p, Q_v, Q_n=0.0)
    v_ee = np.array([0.0, 0.0, 0.0])  # 速度偏差 3.0
    fk = MockFKContext(p_ee=p_hit, v_ee=v_ee)
    cost = term.terminal_cost(np.zeros(12), fk)
    expected = 0.5 * 10.0 * 3.0 ** 2
    assert cost == pytest.approx(expected)


def test_terminal_hit_derivatives_shape():
    """终端导数形状正确。"""
    p_hit = np.array([0.5, -0.3, 1.0])
    v_hit = np.array([0.0, -3.0, 0.0])
    Q_p = np.eye(3) * 100.0
    Q_v = np.eye(3) * 10.0
    J_p = np.eye(3, 6)
    term = TerminalHitTerm(p_hit, v_hit, Q_p, Q_v, Q_n=0.0)
    fk = MockFKContext(p_ee=np.zeros(3), v_ee=np.zeros(3), J_p=J_p)
    d = term.terminal_derivatives(np.zeros(12), fk)
    assert d.l_x.shape == (12,)
    assert d.l_xx.shape == (12, 12)


def test_terminal_hit_update_target():
    """update_target 更新击打目标。"""
    term = TerminalHitTerm(
        np.zeros(3), np.zeros(3), np.eye(3), np.eye(3), Q_n=0.0
    )
    new_p = np.array([1.0, 0.0, 0.0])
    new_v = np.array([0.0, 1.0, 0.0])
    term.update_target(new_p, new_v)
    fk = MockFKContext(p_ee=new_p, v_ee=new_v)
    assert term.terminal_cost(np.zeros(12), fk) == pytest.approx(0.0)


def test_terminal_hit_update_weights():
    """update_weights 缩放 Q_p/Q_v。"""
    p_hit = np.array([1.0, 0.0, 0.0])
    term = TerminalHitTerm(p_hit, np.zeros(3), np.eye(3), np.eye(3), Q_n=0.0)
    fk = MockFKContext(p_ee=np.zeros(3), v_ee=np.zeros(3))
    cost_base = term.terminal_cost(np.zeros(12), fk)
    term.update_weights(Q_p_scale=2.0, Q_v_scale=1.0)
    cost_scaled = term.terminal_cost(np.zeros(12), fk)
    # Q_p 翻倍 → 位置代价翻倍（速度代价不变，但 v_ee=v_hit=0 所以速度代价=0）
    assert cost_scaled == pytest.approx(cost_base * 2.0)


def test_terminal_hit_derivatives_include_jv_coupling():
    """TerminalHitTerm 一阶/二阶导数包含 v_ee 对 q 的耦合项（T3 合同）。

    残差 h=[p_ee-p_hit; v_ee-v_hit]，雅可比
        J_h = [[J_p, 0], [J_vq, J_p]]   （J_vq 为速度雅可比 q 块）
    与 Q=blkdiag(Q_p, Q_v) 组合后，合同中速度项对 q 的依赖给出：
        l_x[:nq]      = J_pᵀQ_p·dp + J_vqᵀQ_v·dv
        l_x[nq:]      = J_pᵀQ_v·dv
        l_xx[:nq,:nq] = J_pᵀQ_p·J_p + J_vqᵀQ_v·J_vq
        l_xx[:nq,nq:] = J_vqᵀQ_v·J_p （及转置，对称）
        l_xx[nq:,nq:] = J_pᵀQ_v·J_p
    旧实现缺 J_vq 项，速度残差对 q 的梯度恒为零；本用例用非零 J_vq 核对
    全部四块（期望值直接由合同矩阵公式独立算出，不调用生产导数）。
    """
    NQ, NX = 6, 12
    J_p = np.eye(3, NQ)
    J_vq = np.array([
        [0.3, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.2, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, -0.5, 0.0, 0.0, 1.0],
    ])
    J_v = np.hstack([J_vq, J_p])
    p_hit = np.array([0.4, -0.2, 0.9])
    v_hit = np.array([0.0, -2.0, 1.0])
    p_ee = np.array([0.5, -0.3, 1.0])
    v_ee = np.array([0.0, -1.0, 0.0])
    Q_p = np.eye(3) * 100.0
    Q_v = np.diag([10.0, 20.0, 30.0])

    fk = MockFKContext(
        p_ee=p_ee, v_ee=v_ee, J_p=J_p, J_v=J_v, NQ=NQ, NX=NX
    )
    term = TerminalHitTerm(
        p_hit, v_hit, Q_p, Q_v, Q_n=0.0, NQ=NQ, NX=NX
    )
    d = term.terminal_derivatives(np.zeros(NX), fk)

    dp = p_ee - p_hit
    dv = v_ee - v_hit

    # 手算期望（合同公式，不含生产导数调用）
    expected_l_x = np.concatenate([
        J_p.T @ Q_p @ dp + J_vq.T @ Q_v @ dv,
        J_p.T @ Q_v @ dv,
    ])
    expected_l_xx = np.zeros((NX, NX))
    expected_l_xx[:NQ, :NQ] = J_p.T @ Q_p @ J_p + J_vq.T @ Q_v @ J_vq
    expected_l_xx[:NQ, NQ:] = J_vq.T @ Q_v @ J_p
    expected_l_xx[NQ:, :NQ] = J_p.T @ Q_v @ J_vq
    expected_l_xx[NQ:, NQ:] = J_p.T @ Q_v @ J_p

    np.testing.assert_allclose(d.l_x, expected_l_x, atol=1e-9)
    np.testing.assert_allclose(d.l_xx, expected_l_xx, atol=1e-9)

    # 交叉块必须非零（旧实现恒为零的证据），且 Hessian 对称
    assert np.linalg.norm(d.l_xx[:NQ, NQ:]) > 0.0
    assert np.allclose(d.l_xx, d.l_xx.T)

    # 一阶位置块中速度耦合贡献必须出现：去掉 J_vq 后 l_x[:nq] 应改变
    J_v_zero = np.hstack([np.zeros((3, NQ)), J_p])
    fk_zero = MockFKContext(
        p_ee=p_ee, v_ee=v_ee, J_p=J_p, J_v=J_v_zero, NQ=NQ, NX=NX
    )
    d_zero = term.terminal_derivatives(np.zeros(NX), fk_zero)
    np.testing.assert_allclose(
        d_zero.l_x[:NQ], J_p.T @ Q_p @ dp, atol=1e-9
    )
    # qdot 块与 q 块的耦合无关：两种 J_vq 下末尾块一致
    np.testing.assert_allclose(
        d.l_x[NQ:], d_zero.l_x[NQ:], atol=1e-12
    )
    np.testing.assert_allclose(
        d.l_xx[NQ:, NQ:], d_zero.l_xx[NQ:, NQ:], atol=1e-12
    )
    assert np.allclose(d_zero.l_xx[:NQ, NQ:], 0.0)
    assert np.allclose(d_zero.l_xx[NQ:, :NQ], 0.0)


# ── JointLimitTerm 测试 ──


def test_joint_limit_within_bounds():
    """关节角度在限位内时代价为 0。"""
    term = JointLimitTerm({0: (-1.0, 1.0)}, Q_joint_limit=100.0)
    x = np.zeros(12)
    x[0] = 0.5  # 在 (-1, 1) 内
    fk = MockFKContext()
    assert term.running_cost(x, np.zeros(6), k=0, fk=fk) == 0.0


def test_joint_limit_above_upper():
    """关节角度超上界产生代价。"""
    term = JointLimitTerm({0: (-1.0, 1.0)}, Q_joint_limit=100.0)
    x = np.zeros(12)
    x[0] = 1.5  # excess = 0.5
    fk = MockFKContext()
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    assert cost == pytest.approx(0.5 * 100.0 * 0.5 ** 2)


def test_joint_limit_below_lower():
    """关节角度低于下界产生代价（对称于上界）。"""
    term = JointLimitTerm({0: (-1.0, 1.0)}, Q_joint_limit=100.0)
    x = np.zeros(12)
    x[0] = -1.5  # excess = 0.5
    fk = MockFKContext()
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    assert cost == pytest.approx(0.5 * 100.0 * 0.5 ** 2)


def test_joint_limit_derivatives_above():
    """超上界导数：l_x[j] = Q·margin, l_xx[j,j] = Q。"""
    term = JointLimitTerm({0: (-1.0, 1.0)}, Q_joint_limit=100.0)
    x = np.zeros(12)
    x[0] = 1.5  # margin = 0.5
    fk = MockFKContext()
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    assert np.isclose(d.l_x[0], 100.0 * 0.5)
    assert np.isclose(d.l_xx[0, 0], 100.0)
    assert d.l_u is None  # 不依赖控制
    assert d.l_uu is None


def test_joint_limit_derivatives_below():
    """超下界导数：l_x[j] = -Q·margin, l_xx[j,j] = Q。"""
    term = JointLimitTerm({0: (-1.0, 1.0)}, Q_joint_limit=100.0)
    x = np.zeros(12)
    x[0] = -1.5  # margin = 0.5
    fk = MockFKContext()
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    assert np.isclose(d.l_x[0], -100.0 * 0.5)
    assert np.isclose(d.l_xx[0, 0], 100.0)


def test_joint_limit_mixed_multi_joint():
    """多关节混合：部分超上界、部分超下界、部分在范围内。"""
    term = JointLimitTerm(
        {0: (-1.0, 1.0), 1: (-1.0, 1.0), 2: (-1.0, 1.0)},
        Q_joint_limit=100.0,
    )
    x = np.zeros(12)
    x[0] = 1.5  # 超上界 margin=0.5
    x[1] = -2.0  # 超下界 margin=1.0
    x[2] = 0.5  # 在范围内
    fk = MockFKContext()
    cost = term.running_cost(x, np.zeros(6), k=0, fk=fk)
    # 0.5*100*(0.5^2 + 1.0^2) = 0.5*100*1.25 = 62.5
    assert cost == pytest.approx(62.5)
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    assert np.isclose(d.l_x[0], 100.0 * 0.5)  # 超上界 +
    assert np.isclose(d.l_x[1], -100.0 * 1.0)  # 超下界 -
    assert np.isclose(d.l_x[2], 0.0)  # 在范围内
    assert np.isclose(d.l_xx[0, 0], 100.0)
    assert np.isclose(d.l_xx[1, 1], 100.0)
    assert np.isclose(d.l_xx[2, 2], 0.0)


def test_joint_limit_none_bound():
    """某侧界为 None 时不惩罚该侧。"""
    term = JointLimitTerm({0: (None, 1.0)}, Q_joint_limit=100.0)
    x = np.zeros(12)
    x[0] = -10.0  # 无下界，不惩罚
    fk = MockFKContext()
    assert term.running_cost(x, np.zeros(6), k=0, fk=fk) == 0.0
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    assert np.allclose(d.l_x, 0.0)


def test_joint_limit_finite_difference():
    """导数与有限差分一致（数值梯度验证）。"""
    term = JointLimitTerm({0: (-1.0, 1.0), 1: (-0.5, 0.5)}, Q_joint_limit=1000.0)
    x = np.zeros(12)
    x[0] = 1.3  # 超上界
    x[1] = -0.8  # 超下界
    fk = MockFKContext()
    d = term.running_derivatives(x, np.zeros(6), k=0, fk=fk)
    eps = 1e-6
    grad_fd = np.zeros(12)
    for i in range(2):
        xp = x.copy()
        xp[i] += eps
        xm = x.copy()
        xm[i] -= eps
        cp = term.running_cost(xp, np.zeros(6), k=0, fk=fk)
        cm = term.running_cost(xm, np.zeros(6), k=0, fk=fk)
        grad_fd[i] = (cp - cm) / (2 * eps)
    assert np.allclose(d.l_x, grad_fd, atol=1e-3)


def test_joint_limit_flyweight_persistent_ref():
    """Flyweight：running_derivatives 返回持久引用（多次调用同一对象）。"""
    term = JointLimitTerm({0: (-1.0, 1.0)}, Q_joint_limit=100.0)
    fk = MockFKContext()
    x1 = np.zeros(12)
    x1[0] = 1.5
    d1 = term.running_derivatives(x1, np.zeros(6), k=0, fk=fk)
    x2 = np.zeros(12)
    x2[0] = 0.0  # 在范围内
    d2 = term.running_derivatives(x2, np.zeros(6), k=0, fk=fk)
    assert d1 is d2  # 同一对象
    # 第二次调用后应清零（在范围内无贡献）
    assert np.isclose(d2.l_x[0], 0.0)


def test_body_avoidance_stub_raises():
    """BodyAvoidanceTerm 构造时抛 NotImplementedError（Phase 4 占位）。"""
    with pytest.raises(NotImplementedError):
        BodyAvoidanceTerm(
            center_xy=np.zeros(2),
            radius=0.2,
            Q_body=1.0,
            body_names=["r_link3"],
        )


def test_xwall_stub_raises():
    """XWallTerm 构造时抛 NotImplementedError（Phase 4 占位）。"""
    with pytest.raises(NotImplementedError):
        XWallTerm(limit_x=-0.1, Q_x=1.0, body_names=["r_link3"])


# ── FKContext.velocity_jacobian 合同测试（T3）──
# 使用状态相关的 mock env：v_ee = A·qdot + g(q)，其中 g(q) 非线性，
# 用于独立验证速度雅可比（qdot 块为 J_p，q 块为 g(q) 的中心差分）。


def _default_velocity_x():
    """velocity_jacobian 用例的固定状态 x=[q, qdot]。"""
    return np.array(
        [1.0, 0.5, 2.0, 0.3, -0.4, 0.7,
         0.2, -0.1, 0.3, 0.0, 0.1, -0.2]
    )


class _MockVelocityEnv:
    """非线性末端速度 mock env（无 MuJoCo）。

    get_ee_vel = A·qdot + [q0³, q1²·q2, sin(q3)]：q 方向导数非平凡，
    便于用独立中心差分核对 velocity_jacobian 的 q 块；同时记录调用次数，
    用于验证“同状态重复调用命中缓存、不重复扰动环境”。
    """

    NX = 12
    NQ = 6
    NU = 6
    A = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
    ])
    P0 = np.array([0.5, -0.3, 1.0])

    def __init__(self):
        self.state = np.zeros(12)
        self.set_calls = 0
        self.vel_calls = 0
        self.fail_vel = False

    def set_arm_state(self, x):
        self.state = np.array(x, dtype=np.float64).copy()
        self.set_calls += 1

    def get_ee_pos(self):
        q = self.state[:self.NQ]
        return self.P0 + self.A @ q

    def get_ee_vel(self):
        self.vel_calls += 1
        if self.fail_vel:
            raise RuntimeError("注入的 get_ee_vel 异常")
        q = self.state[:self.NQ]
        qdot = self.state[self.NQ:]
        nonlinear = np.array([q[0] ** 3, q[1] ** 2 * q[2], np.sin(q[3])])
        return self.A @ qdot + nonlinear

    def get_ee_jacp(self):
        return self.A.copy()

    def get_ee_jacr(self):
        return np.zeros((3, self.NQ))

    def get_ee_normal(self):
        return np.array([1.0, 0.0, 0.0])


def _independent_velocity_q_block(env, x, eps):
    """独立中心差分：返回 v_ee 对 q 的 3×NQ 数值雅可比。"""
    q_block = np.zeros((3, env.NQ))
    for j in range(env.NQ):
        xp = x.copy()
        xp[j] += eps
        env.set_arm_state(xp)
        v_plus = env.get_ee_vel()
        xm = x.copy()
        xm[j] -= eps
        env.set_arm_state(xm)
        v_minus = env.get_ee_vel()
        q_block[:, j] = (v_plus - v_minus) / (2.0 * eps)
    env.set_arm_state(x)
    return q_block


def test_velocity_jacobian_contract_on_mock_env():
    """FKContext.velocity_jacobian 合同：维度、qdot 块、q 块、缓存与状态恢复。

    合同要点：
      1) 必须先 update(x)，否则 RuntimeError；
      2) 返回 (3, NX)：qdot 块（列 nq:2nq）等于 env.get_ee_jacp()；
      3) q 块（列 0:nq）等于 v_ee 对 q 的中心差分（独立差分两档步长核验）；
      4) 默认 epsilon 为 velocity_epsilon（1e-6）；
      5) 调用结束后 env 恢复到调用前的 x，且同状态重复调用命中缓存。
    """
    env = _MockVelocityEnv()
    fk = FKContext(env)
    x = _default_velocity_x()

    # 未 update 前应拒绝
    with pytest.raises(RuntimeError):
        fk.velocity_jacobian()

    fk.update(x)
    assert fk.velocity_epsilon == pytest.approx(1e-6)
    # 复制一份：实现返回持久缓冲区，后续重算会原地覆盖
    J = fk.velocity_jacobian().copy()

    assert J.shape == (3, 12)
    # qdot 块 == 位置雅可比（解析量，不应有数值误差）
    np.testing.assert_allclose(J[:, 6:], env.get_ee_jacp(), atol=1e-12)
    # q 块 == 独立中心差分（两档步长）
    for eps in (1e-7, 1e-6):
        q_block_fd = _independent_velocity_q_block(env, x, eps)
        np.testing.assert_allclose(
            J[:, :6], q_block_fd, atol=1e-8,
            err_msg=f"eps={eps} 时 velocity_jacobian 的 q 块与独立中心差分不一致",
        )
    # 默认 epsilon 下的 q 块解析值（g(q) 的偏导，非对角结构）
    expected_q_block = np.array([
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.25, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.9553364891256061, 0.0, 0.0],
    ])
    np.testing.assert_allclose(J[:, :6], expected_q_block, atol=1e-9)
    # 调用后环境状态恢复（差分扰动不泄漏）
    np.testing.assert_array_equal(env.state, x)

    # 同状态重复调用：命中缓存，不再扰动 env / 调用 get_ee_vel
    set_calls = env.set_calls
    vel_calls = env.vel_calls
    J_again = fk.velocity_jacobian().copy()
    assert env.set_calls == set_calls
    assert env.vel_calls == vel_calls
    np.testing.assert_array_equal(J_again, J)

    # update 新状态后缓存失效、重新计算且数值改变
    x2 = x.copy()
    x2[0] = -0.7
    x2[3] = 0.9
    fk.update(x2)
    J_new = fk.velocity_jacobian()
    assert J_new[0, 0] == pytest.approx(3.0 * (-0.7) ** 2, abs=1e-6)
    assert not np.allclose(J_new[:, :6], J[:, :6])


def test_velocity_jacobian_epsilon_override_and_validation():
    """velocity_jacobian 支持 epsilon 覆盖，并拒绝非有限/非正步长。"""
    env = _MockVelocityEnv()
    x = _default_velocity_x()
    # velocity_epsilon 属性可配置（立方项 g0=q0³ 的中心差分为 3q0²+eps²）
    fk_custom = FKContext(env)
    fk_custom.velocity_epsilon = 1e-2
    fk_custom.update(x)
    J_custom = fk_custom.velocity_jacobian()
    assert J_custom[0, 0] == pytest.approx(3.0 + 1e-4, abs=1e-6)

    # 显式 epsilon 覆盖默认值
    env2 = _MockVelocityEnv()
    fk_override = FKContext(env2)
    fk_override.update(x)
    J_override = fk_override.velocity_jacobian(epsilon=1e-2)
    assert J_override[0, 0] == pytest.approx(3.0 + 1e-4, abs=1e-6)

    # 显式默认步长与属性默认一致
    env3 = _MockVelocityEnv()
    fk_default = FKContext(env3)
    fk_default.update(x)
    J_default = fk_default.velocity_jacobian(epsilon=1e-6)
    assert J_default[0, 0] == pytest.approx(3.0, abs=1e-9)

    # 非法步长：0 / 负数 / NaN / inf 均应拒绝
    for bad in (0.0, -1e-6, float("nan"), float("inf")):
        env_bad = _MockVelocityEnv()
        fk_bad = FKContext(env_bad)
        fk_bad.update(x)
        with pytest.raises(ValueError):
            fk_bad.velocity_jacobian(epsilon=bad)


def test_velocity_jacobian_returns_readonly_view():
    """velocity_jacobian 返回只读视图（合同要求，防止调用方意外改写缓存）。"""
    env = _MockVelocityEnv()
    fk = FKContext(env)
    fk.update(_default_velocity_x())
    J = fk.velocity_jacobian()
    assert not J.flags.writeable
    with pytest.raises(ValueError):
        J[0, 0] = 1.0


def test_velocity_jacobian_restores_env_on_error():
    """差分过程中 env 抛异常时，velocity_jacobian 仍恢复 env 状态（try/finally）。"""
    env = _MockVelocityEnv()
    fk = FKContext(env)
    x = _default_velocity_x()
    fk.update(x)

    env.fail_vel = True
    with pytest.raises(RuntimeError):
        fk.velocity_jacobian()
    # 异常路径也必须把 env 恢复到 x（不留下 +eps 扰动状态）
    np.testing.assert_array_equal(env.state, x)

    # 恢复后同一实例可继续正常计算
    env.fail_vel = False
    J = fk.velocity_jacobian()
    assert np.all(np.isfinite(J))
    np.testing.assert_array_equal(env.state, x)


# ── TubeHittingCostWrapper 终端委托测试（C4）──
# 验证 softmin 关闭/单候选时 terminal_cost/derivatives 委托给 base_cost，
# softmin 开启多候选时走自身 softmin 路径。全部使用替身，不依赖 MuJoCo。


class _MockEnvForTube:
    """TubeHittingCostWrapper 测试用 env 替身（无 MuJoCo 依赖）。"""

    NX = 12
    NQ = 6
    NU = 6

    def __init__(self, p_ee=None, v_ee=None, n_rack=None, J_p=None, J_r=None):
        self._p_ee = p_ee if p_ee is not None else np.zeros(3)
        self._v_ee = v_ee if v_ee is not None else np.zeros(3)
        self._n_rack = n_rack if n_rack is not None else np.array([1.0, 0.0, 0.0])
        self._J_p = J_p if J_p is not None else np.zeros((3, 6))
        self._J_r = J_r if J_r is not None else np.zeros((3, 6))

    def set_arm_state(self, x):
        pass

    def get_ee_pos(self):
        return self._p_ee

    def get_ee_vel(self):
        return self._v_ee

    def get_ee_normal(self):
        return self._n_rack

    def get_ee_jacp(self):
        return self._J_p

    def get_ee_jacr(self):
        return self._J_r


class _RecordingBaseCost:
    """记录终端调用并暴露 softmin 路径所需属性的 base_cost 替身。"""

    def __init__(self, term_cost=2.5):
        self._term_cost = term_cost
        self.terminal_calls = 0
        self.derivatives_calls = 0
        self.last_term_x = None
        self.last_deriv_x = None
        # softmin 路径读取的属性
        self.p_hit = np.zeros(3)
        self.v_hit = np.zeros(3)
        self.Q_p = np.eye(3)
        self.Q_v = np.eye(3)
        self.Q_n = 0.0
        self.n_des = None
        # CompositeCost 显式角色声明的兼容属性（T3 合同）
        self.hit_term = None
        self.extra_terminal_terms = ()

    def terminal_cost(self, x):
        self.terminal_calls += 1
        self.last_term_x = x.copy()
        return self._term_cost

    def terminal_derivatives(self, x):
        self.derivatives_calls += 1
        self.last_deriv_x = x.copy()
        return np.zeros(12), np.zeros((12, 12))

    def running_cost(self, x, u, k=None):
        return 0.0

    def running_derivatives(self, x, u, k=None):
        return np.zeros(12), np.zeros(6), np.zeros((12, 12)), np.zeros((6, 12)), np.zeros((6, 6))


def _empty_hitting_tube():
    """构造无候选的空 HittingTube（触发委托路径）。"""
    from src.ilqt.tube_types import HittingTube
    return HittingTube(
        k_candidates=np.array([], dtype=int),
        p_racket_des=np.zeros((0, 3)),
        v_racket_des=np.zeros((0, 3)),
        n_racket_des=np.zeros((0, 3)),
        p_ball=np.zeros((0, 3)),
        v_ball=np.zeros((0, 3)),
        weights=np.zeros(0),
        best_k=0,
    )


def test_tube_wrapper_delegates_terminal_cost_when_softmin_off():
    """C4: softmin 关闭时 terminal_cost 委托给 base_cost（不自行计算）。"""
    from src.ilqt.tube_cost import TubeHittingCostWrapper
    from src.ilqt.tube_types import TubeConfig

    base = _RecordingBaseCost(term_cost=3.14)
    cfg = TubeConfig(use_softmin_terminal=False)
    wrapper = TubeHittingCostWrapper(
        env=_MockEnvForTube(), base_cost=base,
        hitting_tube=_empty_hitting_tube(), horizon=50, config=cfg,
    )

    x = np.linspace(0.0, 1.0, 12)
    assert wrapper.terminal_cost(x) == pytest.approx(3.14)
    assert base.terminal_calls == 1
    np.testing.assert_allclose(base.last_term_x, x)


def test_tube_wrapper_delegates_terminal_derivatives_when_softmin_off():
    """C4: softmin 关闭时 terminal_derivatives 委托给 base_cost。"""
    from src.ilqt.tube_cost import TubeHittingCostWrapper
    from src.ilqt.tube_types import TubeConfig

    base = _RecordingBaseCost()
    cfg = TubeConfig(use_softmin_terminal=False)
    wrapper = TubeHittingCostWrapper(
        env=_MockEnvForTube(), base_cost=base,
        hitting_tube=_empty_hitting_tube(), horizon=50, config=cfg,
    )

    x = np.full(12, 0.5)
    lx, lxx = wrapper.terminal_derivatives(x)
    assert base.derivatives_calls == 1
    np.testing.assert_allclose(base.last_deriv_x, x)
    np.testing.assert_allclose(lx, np.zeros(12))
    np.testing.assert_allclose(lxx, np.zeros((12, 12)))


def test_tube_wrapper_delegates_when_softmin_on_but_single_candidate():
    """C4: softmin 开启但仅单候选（M<=1）时仍委托（len(candidates)>1 为 False）。"""
    from src.ilqt.tube_cost import TubeHittingCostWrapper
    from src.ilqt.tube_types import HittingTube, TubeConfig

    single_tube = HittingTube(
        k_candidates=np.array([10]),
        p_racket_des=np.array([[0.5, -0.3, 1.0]]),
        v_racket_des=np.array([[0.0, -3.0, 0.0]]),
        n_racket_des=np.array([[1.0, 0.0, 0.0]]),
        p_ball=np.array([[0.5, -0.3, 1.0]]),
        v_ball=np.array([[0.0, 3.0, 0.0]]),
        weights=np.array([1.0]),
        best_k=10,
    )
    base = _RecordingBaseCost(term_cost=9.9)
    cfg = TubeConfig(use_softmin_terminal=True)  # 开启，但仅 1 个候选
    wrapper = TubeHittingCostWrapper(
        env=_MockEnvForTube(), base_cost=base,
        hitting_tube=single_tube, horizon=50, config=cfg,
    )

    x = np.zeros(12)
    assert wrapper.terminal_cost(x) == pytest.approx(9.9)
    assert base.terminal_calls == 1  # 走委托路径


def test_tube_wrapper_uses_softmin_when_enabled_multi_candidate():
    """C4: softmin 开启且多候选（M>1）时不委托，走自身 softmin 路径。"""
    from src.ilqt.tube_cost import TubeHittingCostWrapper
    from src.ilqt.tube_types import HittingTube, TubeConfig

    multi_tube = HittingTube(
        k_candidates=np.array([9, 10, 11]),
        p_racket_des=np.array([[0.5, -0.3, 1.0]] * 3),
        v_racket_des=np.array([[0.0, -3.0, 0.0]] * 3),
        n_racket_des=np.array([[1.0, 0.0, 0.0]] * 3),
        p_ball=np.array([[0.5, -0.3, 1.0], [0.51, -0.3, 1.0], [0.49, -0.3, 1.0]]),
        v_ball=np.array([[0.0, 3.0, 0.0]] * 3),
        weights=np.array([0.2, 0.6, 0.2]),
        best_k=10,
    )
    base = _RecordingBaseCost(term_cost=9.9)
    base.Q_n = 0.0  # 禁用法向量项，简化 softmin 数值
    cfg = TubeConfig(use_softmin_terminal=True, softmin_beta=5.0)
    env = _MockEnvForTube(p_ee=np.array([0.5, -0.3, 1.0]), v_ee=np.array([0.0, -3.0, 0.0]))
    wrapper = TubeHittingCostWrapper(
        env=env, base_cost=base, hitting_tube=multi_tube, horizon=50, config=cfg,
    )

    x = np.zeros(12)
    cost = wrapper.terminal_cost(x)
    # 末端在中心候选附近 → softmin 代价很小（off-center 候选贡献微弱），且不委托
    assert base.terminal_calls == 0
    assert cost == pytest.approx(0.0, abs=1e-2)
