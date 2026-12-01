"""CompositeCost 集成测试。

验证 CompositeCost 作为组合代价聚合器：
1. 运行/终端代价 = 各项之和
2. 导数形状正确 + None 贡献跳过
3. MPC 动态更新委托（update_target / set_u_prev / update_weights 等）
4. R1 修复：6 个 @property 透传终端项属性（Tube wrapper softmin 兼容）
5. R3b 修复：活跃代码路径额外委托（set_smoothness_scale 等）
6. Protocol 满足性
"""

import numpy as np
import pytest

from src.ilqt.cost import CompositeCost, TerminalDerivatives
from src.ilqt.cost_terms import ControlEffortTerm, SmoothnessTerm, TerminalHitTerm


class _MockEnv:
    """最小 env 替身 — 满足 FKContext 所需接口。"""

    NQ = 6
    NX = 12
    NU = 6

    def set_arm_state(self, x):
        pass

    def get_ee_pos(self):
        return np.array([0.5, -0.3, 1.0])

    def get_ee_vel(self):
        return np.array([0.0, -3.0, 0.0])

    def get_ee_jacp(self):
        return np.eye(3, 6)

    def get_ee_jacr(self):
        return np.zeros((3, 6))

    def get_ee_normal(self):
        return np.array([1.0, 0.0, 0.0])


def test_composite_cost_running_sum():
    """CompositeCost.running_cost = 各运行项之和。"""
    env = _MockEnv()
    ctrl = ControlEffortTerm(R=2.0, NU=6)
    smooth = SmoothnessTerm(Q_qdot=1.0, Q_qddot=0.0, Q_du=0.0)
    composite = CompositeCost(env, running_terms=[ctrl, smooth], terminal_terms=[])
    x = np.zeros(12)
    x[6:] = 1.0
    u = np.ones(6)
    cost = composite.running_cost(x, u, k=0)
    # ctrl: 0.5 * 2.0 * 6 = 6.0
    # smooth: 0.5 * 1.0 * 6 = 3.0
    assert cost == pytest.approx(9.0)


def test_composite_cost_terminal():
    """CompositeCost.terminal_cost = 各终端项之和。"""
    env = _MockEnv()
    p_hit = np.array([0.5, -0.3, 1.0])
    v_hit = np.array([0.0, -3.0, 0.0])
    term = TerminalHitTerm(p_hit, v_hit, np.eye(3) * 100, np.eye(3) * 10, Q_n=0.0)
    composite = CompositeCost(
        env, running_terms=[], terminal_terms=[term], hit_term=term
    )
    # 末端恰好在击打点
    cost = composite.terminal_cost(np.zeros(12))
    assert cost == pytest.approx(0.0)


def test_composite_cost_derivatives_shape():
    """CompositeCost.running_derivatives 返回正确形状的 5 元组。"""
    env = _MockEnv()
    ctrl = ControlEffortTerm(R=1.0, NU=6)
    composite = CompositeCost(env, running_terms=[ctrl], terminal_terms=[])
    l_x, l_u, l_xx, l_ux, l_uu = composite.running_derivatives(
        np.zeros(12), np.ones(6), k=0
    )
    assert l_x.shape == (12,)
    assert l_u.shape == (6,)
    assert l_xx.shape == (12, 12)
    assert l_ux.shape == (6, 12)
    assert l_uu.shape == (6, 6)


def test_composite_cost_delegates_update_target() -> None:
    """CompositeCost.update_target 委托给实现了 TargetUpdatable 的项。

    除验证底层 term 的目标被更新外，还经 CompositeCost 的 @property
    透传路径（p_hit / v_hit）断言新目标可读——这是被移除的旧用例独有覆盖。
    """
    env = _MockEnv()
    term = TerminalHitTerm(
        np.zeros(3), np.zeros(3), np.eye(3), np.eye(3), Q_n=0.0
    )
    composite = CompositeCost(
        env, running_terms=[], terminal_terms=[term], hit_term=term
    )
    new_p = np.array([1.0, 0.0, 0.0])
    new_v = np.array([0.0, 1.0, 0.0])
    composite.update_target(new_p, new_v)
    # 底层 term 目标已更新
    assert np.allclose(term.p_hit, new_p)
    assert np.allclose(term.v_hit, new_v)
    # CompositeCost @property 透传路径同步返回新目标
    assert np.allclose(composite.p_hit, new_p)
    assert np.allclose(composite.v_hit, new_v)


def test_composite_cost_delegates_set_u_prev():
    """CompositeCost.set_u_prev 委托给 SmoothnessMixin 项。"""
    env = _MockEnv()
    smooth = SmoothnessTerm(Q_qdot=0.0, Q_qddot=0.0, Q_du=1.0)
    composite = CompositeCost(env, running_terms=[smooth], terminal_terms=[])
    u_prev = np.ones(6)
    composite.set_u_prev(u_prev)
    assert smooth._u_prev is not None
    assert np.allclose(smooth._u_prev, u_prev)


def test_composite_cost_protocol_satisfied():
    """CompositeCost 满足 RunningCost + TerminalCost Protocol。"""
    from src.ilqt.components.protocols import RunningCost, TerminalCost
    env = _MockEnv()
    composite = CompositeCost(env, running_terms=[], terminal_terms=[])
    assert isinstance(composite, RunningCost)
    assert isinstance(composite, TerminalCost)


# ── R1 修复测试：Tube wrapper softmin 兼容属性 ──

def test_composite_cost_exposes_terminal_attributes():
    """CompositeCost 通过 @property 暴露终端项属性（Tube wrapper 兼容）。"""
    env = _MockEnv()
    p_hit = np.array([0.5, -0.3, 1.0])
    v_hit = np.array([0.0, -3.0, 0.0])
    Q_p = np.eye(3) * 100.0
    Q_v = np.eye(3) * 10.0
    term = TerminalHitTerm(p_hit, v_hit, Q_p, Q_v, Q_n=5.0, n_des=np.array([0, 0, 1.0]))
    composite = CompositeCost(
        env, running_terms=[], terminal_terms=[term], hit_term=term
    )
    # 全部属性可读且值正确
    assert np.allclose(composite.p_hit, p_hit)
    assert np.allclose(composite.v_hit, v_hit)
    assert np.allclose(composite.Q_p, Q_p)
    assert np.allclose(composite.Q_v, Q_v)
    assert composite.Q_n == 5.0
    assert np.allclose(composite.n_des, [0, 0, 1.0])


def test_composite_cost_attributes_reflect_weight_update() -> None:
    """update_weights 后 @property 返回更新后的 Q_p/Q_v 两个缩放。

    用显式 Q_p、Q_v 矩阵构造 TerminalHitTerm（Q_v 取与 Q_p 不同的数值，
    使 2.0/3.0 两个缩放因子可区分），先断言初始透传值，
    再断言 update_weights(Q_p_scale=2.0, Q_v_scale=3.0) 后两个 @property 各自的缩放结果。
    """
    env = _MockEnv()
    Q_p = np.diag([100.0, 110.0, 120.0])
    Q_v = np.diag([10.0, 20.0, 30.0])
    term = TerminalHitTerm(np.zeros(3), np.zeros(3), Q_p, Q_v, Q_n=0.0)
    composite = CompositeCost(
        env, running_terms=[], terminal_terms=[term], hit_term=term
    )
    # 初始透传值与构造参数一致
    assert np.allclose(composite.Q_p, Q_p)
    assert np.allclose(composite.Q_v, Q_v)
    composite.update_weights(Q_p_scale=2.0, Q_v_scale=3.0)
    # @property 返回更新后的 Q_p / Q_v 两个缩放
    assert np.allclose(composite.Q_p, Q_p * 2.0)
    assert np.allclose(composite.Q_v, Q_v * 3.0)


# ── R3b 修复测试：额外委托方法 ──

def test_composite_cost_delegates_set_smoothness_scale():
    """CompositeCost.set_smoothness_scale 委托给 SmoothnessTerm。

    注意：SmoothnessTerm 的有效权重属性名为 _Q_qdot_eff / _Q_qddot_eff / _Q_du_eff
    （见 cost_terms.py:143-145），非 _effective 后缀。
    """
    env = _MockEnv()
    smooth = SmoothnessTerm(Q_qdot=1.0, Q_qddot=1.0, Q_du=1.0)
    composite = CompositeCost(env, running_terms=[smooth], terminal_terms=[])
    composite.set_smoothness_scale(2.0, 3.0, 0.5)
    assert smooth._Q_qdot_eff == pytest.approx(2.0)
    assert smooth._Q_qddot_eff == pytest.approx(3.0)
    assert smooth._Q_du_eff == pytest.approx(0.5)


def test_composite_cost_setter_absent_term_and_retired_entry():
    """无对应 term 的委托静默跳过；已退役的旧在线入口必须显式报错。"""
    env = _MockEnv()
    composite = CompositeCost(env, running_terms=[], terminal_terms=[])
    # 仍存在的委托方法在无对应 term 时跳过（不崩溃）
    composite.set_smoothness_scale(1.0, 1.0, 1.0)
    # 已退役入口不再容忍任何调用（含 None），避免静默丢目标
    with pytest.raises(ValueError, match="已退役"):
        composite.set_q_des_traj(None, None)
    with pytest.raises(ValueError, match="已退役"):
        composite.set_q_des_traj(np.zeros((10, 6)), Q_joint=None)
    with pytest.raises(ValueError, match="已退役"):
        composite.set_midpoint_target(None, None)


# ── P3 契约：set_q_des_traj / set_midpoint_target 已退役，调用即显式报错 ──


@pytest.fixture
def composite_cost_with_standard_terms():
    """构建生产路径风格代价（ControlEffortTerm + SmoothnessTerm + TerminalHitTerm）。

    用于验证已退役的 set_q_des_traj / set_midpoint_target 显式报错且不改评分。
    """
    env = _MockEnv()
    ctrl = ControlEffortTerm(R=0.0001, NU=6)
    smooth = SmoothnessTerm(Q_qdot=0.001, Q_qddot=0.0005, Q_du=0.001)
    term = TerminalHitTerm(
        np.array([0.5, -0.5, 1.2]),
        np.array([0.0, -3.0, 1.0]),
        np.eye(3) * 50000.0,
        np.eye(3) * 200.0,
        Q_n=0.0,
    )
    return CompositeCost(
        env, running_terms=[ctrl, smooth], terminal_terms=[term], hit_term=term
    )


def test_set_q_des_traj_rejects_legacy_online_data(composite_cost_with_standard_terms):
    """set_q_des_traj 已退役：旧在线数据必须显式失败并指向参考文件目标。"""
    x = np.zeros(12)
    u = np.zeros(6)
    k = 5
    cost_before = composite_cost_with_standard_terms.running_cost(x, u, k)
    with pytest.raises(ValueError, match="tennis_joint_reference"):
        composite_cost_with_standard_terms.set_q_des_traj(
            np.ones((10, 6)), Q_joint={0: 100.0}
        )
    cost_after = composite_cost_with_standard_terms.running_cost(x, u, k)
    np.testing.assert_allclose(cost_before, cost_after)


def test_set_midpoint_target_rejects_legacy_call(composite_cost_with_standard_terms):
    """set_midpoint_target 已退役：显式失败，不静默忽略（含 None）。"""
    x = np.zeros(12)
    u = np.zeros(6)
    k = 5
    cost_before = composite_cost_with_standard_terms.running_cost(x, u, k)
    with pytest.raises(ValueError, match="已退役"):
        composite_cost_with_standard_terms.set_midpoint_target(
            5, np.array([1.0, 2.0, 3.0])
        )
    with pytest.raises(ValueError, match="已退役"):
        composite_cost_with_standard_terms.set_midpoint_target(None, None)
    cost_after = composite_cost_with_standard_terms.running_cost(x, u, k)
    np.testing.assert_allclose(cost_before, cost_after)


# ── T3：显式 hit_term 角色与额外终端项 ──
# CompositeCost 不再用 hasattr(p_hit) 猜测击球角色：hit_term 必须显式声明且
# 与 terminal_terms 中的项按身份匹配；未声明时兼容属性抛 RuntimeError。
# extra_terminal_terms 显式给出“除击球终端外的额外终端项”，供消融组合使用。


class _QuadraticTerminal:
    """假终端项：只在 q 上生效的二次代价，用于验证额外终端项保留。

    注意它刻意也带一个 ``p_hit`` 属性（诱饵），用于证明 CompositeCost 的
    p_hit 等属性按显式 hit_term 读取、不会误取额外终端项。
    """

    needs_fk = False

    def __init__(self, ref, Q):
        self.ref = np.asarray(ref, dtype=np.float64)
        self.Q = np.asarray(Q, dtype=np.float64)
        self.p_hit = np.array([9.0, 9.0, 9.0])  # 诱饵：不应被 CompositeCost 选中

    def terminal_cost(self, x, fk=None):
        err = x[:len(self.ref)] - self.ref
        return float(0.5 * err @ self.Q @ err)

    def terminal_derivatives(self, x, fk=None):
        err = x[:len(self.ref)] - self.ref
        l_x = np.zeros(12)
        l_xx = np.zeros((12, 12))
        n = len(self.ref)
        l_x[:n] = self.Q @ err
        l_xx[:n, :n] = self.Q
        return TerminalDerivatives(l_x=l_x, l_xx=l_xx)


def test_composite_cost_explicit_hit_term_and_extras():
    """显式 hit_term + 额外终端项：代价值、导数、属性角色都按声明归属。

    构造成本：
      - hit_term：TerminalHitTerm，_MockEnv 的 FK 恰好等于其目标 → 0 代价，
        位置/速度 Hessian 为 100I3 / 10I3；
      - extra：_QuadraticTerminal(ref=[0.1,0.2,0,0,0,0], Q=diag(2,4,6))，
        在 x=0 处代价 ½(2·0.01+4·0.04)=0.09，梯度 [-0.2,-0.8,0...]，
        Hessian diag(2,4,6)。
    期望值均为手算常量（不调用生产终端项导数）。
    """
    env = _MockEnv()
    p_hit = np.array([0.5, -0.3, 1.0])
    v_hit = np.array([0.0, -3.0, 0.0])
    hit = TerminalHitTerm(
        p_hit, v_hit, np.eye(3) * 100.0, np.eye(3) * 10.0, Q_n=0.0
    )
    extra = _QuadraticTerminal(
        ref=np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0]),
        Q=np.diag([2.0, 4.0, 6.0, 0.0, 0.0, 0.0]),
    )
    composite = CompositeCost(
        env,
        running_terms=[],
        terminal_terms=[extra, hit],
        hit_term=hit,
    )

    # 额外终端项 = terminal_terms 中除 hit_term 外的项（按身份）
    extras = composite.extra_terminal_terms
    assert len(extras) == 1 and extras[0] is extra
    assert composite.hit_term is hit

    # 终端代价 = 击球项 0 + 额外项 0.09
    assert composite.terminal_cost(np.zeros(12)) == pytest.approx(0.09)

    l_x, l_xx = composite.terminal_derivatives(np.zeros(12))
    expected_l_x = np.zeros(12)
    expected_l_x[:6] = np.array([-0.2, -0.8, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(l_x, expected_l_x, atol=1e-12)
    expected_l_xx = np.zeros((12, 12))
    expected_l_xx[:6, :6] = np.diag([102.0, 104.0, 106.0, 0.0, 0.0, 0.0])
    expected_l_xx[6:, 6:] = np.diag([10.0, 10.0, 10.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(l_xx, expected_l_xx, atol=1e-12)

    # 属性角色：取 hit_term 的值，不取额外终端项的诱饵 p_hit
    np.testing.assert_allclose(composite.p_hit, p_hit)
    np.testing.assert_allclose(composite.v_hit, v_hit)
    np.testing.assert_allclose(composite.Q_p, np.eye(3) * 100.0)
    np.testing.assert_allclose(composite.Q_v, np.eye(3) * 10.0)
    assert composite.Q_n == pytest.approx(0.0)


def test_composite_cost_rejects_undeclared_hit_role():
    """未声明 hit_term 时兼容属性抛 RuntimeError；非法 hit_term 抛 ValueError。"""
    env = _MockEnv()
    hit = TerminalHitTerm(
        np.zeros(3), np.zeros(3), np.eye(3), np.eye(3), Q_n=0.0
    )
    # 1) 未声明 hit_term：6 个 softmin 兼容属性各自抛 RuntimeError（可操作提示）
    undeclared = CompositeCost(env, running_terms=[], terminal_terms=[hit])
    assert undeclared.hit_term is None
    assert undeclared.extra_terminal_terms == (hit,)
    for name in ("p_hit", "v_hit", "Q_p", "Q_v", "Q_n", "n_des"):
        with pytest.raises(RuntimeError, match="hit_term"):
            getattr(undeclared, name)

    # 2) hit_term 不在 terminal_terms 中（按身份匹配）→ ValueError
    other = TerminalHitTerm(
        np.ones(3), np.ones(3), np.eye(3), np.eye(3), Q_n=0.0
    )
    with pytest.raises(ValueError, match="hit_term"):
        CompositeCost(env, running_terms=[], terminal_terms=[hit], hit_term=other)
