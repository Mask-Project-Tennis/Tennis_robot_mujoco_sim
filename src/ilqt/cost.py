"""iLQT 代价函数：终端击打点代价 + 拍面法向量代价 + 运行代价 + 身体硬约束。

Phase 1 (C1): FKContext + RunningDerivatives + TerminalDerivatives 基础设施。
Phase 2 (C2): CompositeCost + 惩罚项组合化（替换旧 HittingCost）。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.components.protocols import (
    RScheduleUpdatable,
    SmoothnessMixin,
    SmoothnessScaleUpdatable,
    TargetUpdatable,
    WeightUpdatable,
)
from src.ilqt.objectives.types import (
    TermDescriptor,
    TermRole,
    validate_trajectory,
)

if TYPE_CHECKING:
    from src.ilqt.components.protocols import TerminalTerm


class RunningDerivatives:
    """惩罚项运行导数贡献（Flyweight 模式）。

    数组在惩罚项构造时预分配，每步 np.copyto 原地更新。
    返回持久引用——零分配/步。

    None 语义：此项数学上不依赖该变量（非缺失实现）。
    例如 ControlEffortTerm.l_x = None，因为 R·u² 不依赖状态 x。
    """

    __slots__ = ("l_u", "l_uu", "l_ux", "l_x", "l_xx")

    def __init__(
        self,
        l_x: np.ndarray | None = None,
        l_u: np.ndarray | None = None,
        l_xx: np.ndarray | None = None,
        l_ux: np.ndarray | None = None,
        l_uu: np.ndarray | None = None,
    ) -> None:
        """初始化导数容器。

        Args:
            l_x: 状态梯度 (NX,)。None=不依赖状态。
            l_u: 控制梯度 (NU,)。None=不依赖控制。
            l_xx: 状态 Hessian (NX,NX)。None=不依赖状态。
            l_ux: 控制-状态交叉 Hessian (NU,NX)。None=不贡献。
            l_uu: 控制 Hessian (NU,NU)。None=不依赖控制。
        """
        self.l_x = l_x
        self.l_u = l_u
        self.l_xx = l_xx
        self.l_ux = l_ux
        self.l_uu = l_uu


class TerminalDerivatives:
    """惩罚项终端导数贡献（Flyweight 模式）。

    同 RunningDerivatives，但终端代价仅依赖状态（无控制）。
    """

    __slots__ = ("l_x", "l_xx")

    def __init__(
        self,
        l_x: np.ndarray | None = None,
        l_xx: np.ndarray | None = None,
    ) -> None:
        """初始化终端导数容器。

        Args:
            l_x: 状态梯度 (NX,)。
            l_xx: 状态 Hessian (NX,NX)。
        """
        self.l_x = l_x
        self.l_xx = l_xx


class FKContext:
    """末端 FK 缓存上下文（维度无关：n=6/7 通吃，缓冲随 env.NQ/NX）。

    缓存一次 env.set_arm_state(x) 的全部末端 FK 结果（位置/速度/雅可比/法向量），
    供所有惩罚项共享读取。惩罚项不直接接触 env，通过此对象获取 FK 量，
    便于单元测试（MockFKContext 纯数据，不依赖 MuJoCo）。

    缓存失效语义（RM65 既有约定，保持不变）：缓存以传入状态 x 为键——
    相同状态重复调用 update 时跳过（避免冗余 mj_forward）；环境状态
    变化后传入新 x 即刷新。update 之外直接修改 env 状态不会使缓存
    失效，消费方应始终以最新 x 调用 update。
    """

    def __init__(self, env) -> None:
        """初始化 FK 上下文。

        Args:
            env: 满足 RobotEnv Protocol 的环境实例（NQ/NX 为实例属性或
                类属性，维数任意，如 RM65Env n=6 / BoundRobotEnv n=7）。
        """
        self._env = env
        self._x_cached: np.ndarray | None = None
        # 初始缓冲区（update 时由 env 返回值替换）
        # 优化点：当前 env.get_ee_*() 内部 .copy() 导致每步分配 8 个小数组（~816B）。
        # 可通过添加 get_ee_*_into(buf) API 实现零拷贝，但 profiling 显示分配仅占
        # 总 solve 的 0.2-0.5%（mj_forward 和 iLQR 迭代是瓶颈），当前不值得优化。
        self._p_ee: np.ndarray = np.zeros(3)
        self._v_ee: np.ndarray = np.zeros(3)
        self._J_p: np.ndarray = np.zeros((3, env.NQ))
        self._J_r: np.ndarray = np.zeros((3, env.NQ))
        self._n_rack: np.ndarray = np.zeros(3)
        self._J_n: np.ndarray = np.zeros((3, env.NX))
        self._skew: np.ndarray = np.zeros((3, 3))
        # 速度雅可比缓存：v_ee 对完整状态 x=[q, qdot] 的 (3, NX) Jacobian。
        # 由 velocity_jacobian() 惰性计算；update(x) 刷新缓存后失效。
        self.velocity_epsilon: float = 1e-6
        self._J_v: np.ndarray = np.zeros((3, env.NX))
        self._J_v_x: np.ndarray | None = None

    def update(self, x: np.ndarray) -> None:
        """设置机器人状态并缓存全部末端 FK 结果。

        相同状态跳过（避免冗余 mj_forward 调用）；新状态刷新全部缓存。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
        """
        if self._x_cached is not None and np.array_equal(x, self._x_cached):
            return
        # 新状态：速度雅可比缓存失效（惰性重算）
        self._J_v_x = None
        self._env.set_arm_state(x)
        self._p_ee = self._env.get_ee_pos()
        self._v_ee = self._env.get_ee_vel()
        self._J_p = self._env.get_ee_jacp()
        self._J_r = self._env.get_ee_jacr()
        self._n_rack = self._env.get_ee_normal()
        # 法向量雅可比：J_n = skew(-n_rack) @ J_r，写入 (3, NX) 前 NQ 列
        nx_, ny_, nz_ = -self._n_rack[0], -self._n_rack[1], -self._n_rack[2]
        self._skew[0, 0] = 0.0;  self._skew[0, 1] = -nz_; self._skew[0, 2] = ny_
        self._skew[1, 0] = nz_;  self._skew[1, 1] = 0.0;  self._skew[1, 2] = -nx_
        self._skew[2, 0] = -ny_; self._skew[2, 1] = nx_;  self._skew[2, 2] = 0.0
        self._J_n.fill(0)
        self._J_n[:, : self._env.NQ] = self._skew @ self._J_r
        if self._x_cached is None:
            self._x_cached = x.copy()
        else:
            np.copyto(self._x_cached, x)

    def velocity_jacobian(self, epsilon: float | None = None) -> np.ndarray:
        """计算末端线速度 v_ee 对完整状态 x=[q, qdot] 的雅可比 (3, NX)。

        v_ee = J_p(q)·qdot，故 qdot 块等于位置雅可比 J_p(q)；q 块用
        固定 qdot 时对 v_ee 的中心差分求得（与直接差分 J_p 再乘 qdot
        数学等价，但直接差分 v_ee 与终端项使用的 fk.v_ee 同源，误差更小）。

        缓存：同一状态重复调用返回持久缓冲（只读视图，消费方不得原地修改）；
        ``update(x)`` 换状态时失效，下一次调用重新计算。

        Args:
            epsilon: 关节角差分步长；None 时使用 ``self.velocity_epsilon``。

        Returns:
            (3, NX) 速度雅可比缓存。

        Raises:
            RuntimeError: 尚未调用 update(x)，或状态维数小于 2*NQ。
            ValueError: epsilon 非有限正数。
        """
        if self._x_cached is None:
            raise RuntimeError("velocity_jacobian 需先 update(x)：FK 缓存为空")
        nq = self._J_p.shape[1]
        nx = self._J_v.shape[1]
        if nx < 2 * nq:
            raise RuntimeError(
                f"状态维数 {nx} 小于 2*NQ={2 * nq}，无法拆分 q/qdot 块"
            )
        if self._J_v_x is not None and np.array_equal(self._x_cached, self._J_v_x):
            return self._velocity_jacobian_view()
        eps = self.velocity_epsilon if epsilon is None else float(epsilon)
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(
                f"velocity_jacobian 的 epsilon 必须为有限正数，实际 {eps}"
            )
        x_base = self._x_cached.copy()
        self._J_v.fill(0.0)
        self._J_v[:, nq:2 * nq] = self._J_p
        try:
            for j in range(nq):
                x_plus = x_base.copy()
                x_plus[j] += eps
                self._env.set_arm_state(x_plus)
                v_plus = np.asarray(
                    self._env.get_ee_vel(), dtype=np.float64
                ).copy()
                x_minus = x_base.copy()
                x_minus[j] -= eps
                self._env.set_arm_state(x_minus)
                v_minus = np.asarray(
                    self._env.get_ee_vel(), dtype=np.float64
                ).copy()
                self._J_v[:, j] = (v_plus - v_minus) / (2.0 * eps)
        finally:
            # 规划线程独占环境：无论差分是否异常（如注入的 get_ee_vel 抛错），
            # 都必须把环境恢复到调用前状态。
            self._env.set_arm_state(x_base)
        if self._J_v_x is None:
            self._J_v_x = x_base.copy()
        else:
            np.copyto(self._J_v_x, x_base)
        return self._velocity_jacobian_view()

    def _velocity_jacobian_view(self) -> np.ndarray:
        """返回速度雅可比的只读视图（共享内部缓存，消费方不得原地修改）。

        返回视图而非缓存本体，使 ``J.flags.writeable`` 为 False；写入会抛
        ``ValueError``，避免调用方破坏后续速度项复用的一致性。
        """
        view = self._J_v.view()
        view.flags.writeable = False
        return view

    @property
    def p_ee(self) -> np.ndarray:
        """末端位置 (3,)。"""
        return self._p_ee

    @property
    def v_ee(self) -> np.ndarray:
        """末端速度 (3,)。"""
        return self._v_ee

    @property
    def J_p(self) -> np.ndarray:
        """位置雅可比 (3, NQ)。"""
        return self._J_p

    @property
    def J_r(self) -> np.ndarray:
        """旋转雅可比 (3, NQ)。"""
        return self._J_r

    @property
    def n_rack(self) -> np.ndarray:
        """拍面法向量 (3,)，单位向量。"""
        return self._n_rack

    @property
    def J_n(self) -> np.ndarray:
        """法向量雅可比 (3, NX)。前 NQ 列 = skew(-n)@J_r，后 NQ 列为零。"""
        return self._J_n


class CompositeCost:
    """组合代价聚合器 — 统一管理多个惩罚项。

    实现 RunningCost + TerminalCost Protocol。
    核心职责：
    1. FKContext 统一管理（每步只调一次 set_arm_state，避免冗余 mj_forward）
    2. 预分配累加器（Flyweight，零分配/步）
    3. MPC 动态更新委托（update_target / update_weights / set_u_prev /
       set_R_schedule / set_smoothness_scale）。已退役的旧在线入口
       ``set_q_des_traj`` / ``set_midpoint_target`` 保留同名方法只为把旧调用
       显式失败（``ValueError``），不再静默忽略。

    组合优于继承：惩罚项通过列表组合，新增项只需追加到列表，无需修改本类。
    各惩罚项实现 RunningCost 或 TerminalCost Protocol（或两者），通过本类聚合。

    导数累加规则：惩罚项的 running_derivatives / terminal_derivatives 可能返回
    None（该项数学上不依赖该变量，如 ControlEffortTerm.l_x = None）。本类对每个
    字段单独做 None 守卫，跳过未贡献的项。

    击球终端角色：T3 起不再用 ``hasattr(p_hit)`` 猜测，必须通过 keyword-only 的
    ``hit_term`` 显式声明（生产装配由
    :class:`~src.ilqt.objectives.factory.DefaultObjectiveFactory` 构建期经
    ``build_objective`` / ``objectives.tennis.assemble_tennis_local_cost`` 传入；
    旧 ``CompositeCost`` 只经 :func:`build_legacy_objective` 显式适配）。
    ``p_hit`` / ``v_hit`` /
    ``Q_p`` / ``Q_v`` / ``Q_n`` / ``n_des`` 属性读取该显式项；未声明时抛
    ``RuntimeError``，避免把「额外终端项」误当击球项。``extra_terminal_terms`` 为
    ``terminal_terms`` 中排除 ``hit_term`` 后的其余项。
    """

    needs_fk: bool  # 由 running_terms 的 needs_fk 决定
    #: 生产局部代价只声明 psd_local_model：各项 Hessian 均为 PSD 或 PSD 的
    #: GN 近似；是否真正允许进入 C++ 内核由求解器按目标能力与联合块 PSD
    #: 校验再决定（本类不直接挑选后端）。
    curvature_contract: str = "psd_local_model"
    #: 生产局部项本身不要求完整有限差分动力学；跨步项由统一目标外层提供。
    needs_full_fd: bool = False

    def __init__(
        self,
        env,
        running_terms: list,
        terminal_terms: list,
        *,
        hit_term: TerminalTerm | None = None,
    ) -> None:
        """初始化组合代价。

        Args:
            env: 满足 RobotEnv Protocol 的环境实例（提供 NQ/NX/NU 维度与 FK 接口）。
            running_terms: 运行代价项列表（实现 RunningTerm 项级协议）。
            terminal_terms: 终端代价项列表（实现 TerminalTerm 项级协议）。
            hit_term: 显式声明的击球终端项，必须是 ``terminal_terms`` 中的同一对象。
                T3 起不再用 ``hasattr(p_hit)`` 猜测击球角色；未声明时
                ``p_hit``/``Q_p`` 等 softmin 兼容属性访问抛 RuntimeError。

        Raises:
            ValueError: ``hit_term`` 非 None 但不在 ``terminal_terms`` 中（按身份匹配）。
        """
        self._env = env
        self._logger = logging.getLogger(__name__)
        self.fk = FKContext(env)
        self.running_terms = running_terms
        self.terminal_terms = terminal_terms
        self._NX = env.NX
        self._NU = env.NU
        self._NQ = env.NQ
        # 判断是否需要 FK（任意运行项或终端项 needs_fk=True 即启用）
        self.needs_fk = any(getattr(t, "needs_fk", False) for t in running_terms)
        self._terminal_needs_fk = any(
            getattr(t, "needs_fk", False) for t in terminal_terms
        )
        # 预分配累加器（Flyweight：每步 fill(0) 原地清零，零分配）
        self._acc_l_x = np.zeros(env.NX)
        self._acc_l_u = np.zeros(env.NU)
        self._acc_l_xx = np.zeros((env.NX, env.NX))
        self._acc_l_ux = np.zeros((env.NU, env.NX))
        self._acc_l_uu = np.zeros((env.NU, env.NU))
        self._term_l_x = np.zeros(env.NX)
        self._term_l_xx = np.zeros((env.NX, env.NX))
        # T3：显式声明击球终端角色（禁止 hasattr 猜测）
        if hit_term is not None and all(t is not hit_term for t in terminal_terms):
            raise ValueError(
                "hit_term 必须与 terminal_terms 中的某个项是同一对象（按身份匹配）"
            )
        self.hit_term = hit_term
        self._terminal_hit = hit_term

    # ── Softmin 兼容属性（显式 hit_term，不再 hasattr 猜测角色） ──

    @property
    def extra_terminal_terms(self) -> tuple:
        """除显式 hit_term 之外的额外终端项（消融四种模式下都保留）。"""
        return tuple(t for t in self.terminal_terms if t is not self.hit_term)

    def _require_hit_term(self, name: str) -> Any:
        """返回显式声明的击球终端项；未声明时抛出可操作的 RuntimeError。"""
        if self.hit_term is None:
            raise RuntimeError(
                f"未声明 hit_term：CompositeCost.{name} 不可用；"
                "请在装配时显式传入 hit_term=（不再用 hasattr 猜测击球角色）"
            )
        return self.hit_term

    @property
    def p_hit(self) -> np.ndarray:
        """终端击打位置（Tube wrapper softmin 路径读取）。"""
        return self._require_hit_term("p_hit").p_hit

    @property
    def v_hit(self) -> np.ndarray:
        """终端击打速度（Tube wrapper softmin 路径读取）。"""
        return self._require_hit_term("v_hit").v_hit

    @property
    def Q_p(self) -> np.ndarray:
        """位置权重矩阵（Tube wrapper softmin 路径读取）。"""
        return self._require_hit_term("Q_p").Q_p

    @property
    def Q_v(self) -> np.ndarray:
        """速度权重矩阵（Tube wrapper softmin 路径读取）。"""
        return self._require_hit_term("Q_v").Q_v

    @property
    def Q_n(self) -> float:
        """法向量权重。"""
        return float(self._require_hit_term("Q_n").Q_n)

    @property
    def n_des(self) -> np.ndarray | None:
        """期望法向量。"""
        return self._require_hit_term("n_des").n_des

    def running_cost(self, x, u, k=None) -> float:
        """计算运行代价 = 各运行项之和。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量，形状 (NU,)。
            k: 当前时间步索引。None 表示无时间依赖。

        Returns:
            运行代价值（标量）。
        """
        if self.needs_fk:
            self.fk.update(x)
        return sum(t.running_cost(x, u, k, self.fk) for t in self.running_terms)

    def terminal_cost(self, x) -> float:
        """计算终端代价 = 各终端项之和。

        Args:
            x: 臂状态，形状 (NX,)。

        Returns:
            终端代价值（标量）。
        """
        if self._terminal_needs_fk:
            self.fk.update(x)
        return sum(t.terminal_cost(x, self.fk) for t in self.terminal_terms)

    def running_derivatives(self, x, u, k=None):
        """计算运行导数 = 各运行项之和（预分配累加器，零分配/步）。

        对每个项返回的 RunningDerivatives 各字段做 None 守卫：该项数学上不依赖
        某变量时该字段为 None（如 ControlEffortTerm.l_x=None），累加时跳过。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量，形状 (NU,)。
            k: 当前时间步索引。None 表示无时间依赖。

        Returns:
            5 元组 (l_x, l_u, l_xx, l_ux, l_uu)，形状分别为
            (NX,), (NU,), (NX,NX), (NU,NX), (NU,NU)。
            l_ux 恒为零（当前无项贡献交叉项）。
        """
        if self.needs_fk:
            self.fk.update(x)
        self._acc_l_x.fill(0)
        self._acc_l_u.fill(0)
        self._acc_l_xx.fill(0)
        self._acc_l_ux.fill(0)
        self._acc_l_uu.fill(0)
        for t in self.running_terms:
            d = t.running_derivatives(x, u, k, self.fk)
            if d.l_x is not None:
                self._acc_l_x += d.l_x
            if d.l_u is not None:
                self._acc_l_u += d.l_u
            if d.l_xx is not None:
                self._acc_l_xx += d.l_xx
            if d.l_ux is not None:
                self._acc_l_ux += d.l_ux
            if d.l_uu is not None:
                self._acc_l_uu += d.l_uu
        return (
            self._acc_l_x,
            self._acc_l_u,
            self._acc_l_xx,
            self._acc_l_ux,
            self._acc_l_uu,
        )

    def terminal_derivatives(self, x):
        """计算终端导数 = 各终端项之和（预分配累加器，零分配/步）。

        Args:
            x: 臂状态，形状 (NX,)。

        Returns:
            2 元组 (l_x, l_xx)，形状分别为 (NX,), (NX,NX)。
        """
        if self._terminal_needs_fk:
            self.fk.update(x)
        self._term_l_x.fill(0)
        self._term_l_xx.fill(0)
        for t in self.terminal_terms:
            d = t.terminal_derivatives(x, self.fk)
            if d.l_x is not None:
                self._term_l_x += d.l_x
            if d.l_xx is not None:
                self._term_l_xx += d.l_xx
        return self._term_l_x, self._term_l_xx

    # ── MPC 动态更新委托 ──
    # 通过 isinstance(t, XxxProtocol) 守卫：仅委托给实现了对应 Protocol 的项，
    # 无对应项时静默跳过（循环不迭代或 isinstance 返回 False）。

    def update_target(self, p_hit, v_hit, n_des=None):
        """委托终端目标更新（TerminalHitTerm 实现 TargetUpdatable）。

        Args:
            p_hit: 新的期望击打位置 (3,)。
            v_hit: 新的期望击打速度 (3,)。
            n_des: 新的期望拍面法向量 (3,)。None 表示保持不变。
        """
        for t in self.terminal_terms:
            if isinstance(t, TargetUpdatable):
                t.update_target(p_hit, v_hit, n_des)

    def update_weights(self, Q_p_scale=1.0, Q_v_scale=1.0):
        """委托权重缩放（TerminalHitTerm 实现 WeightUpdatable，MPC far/near 调度）。

        Args:
            Q_p_scale: 位置权重缩放因子。
            Q_v_scale: 速度权重缩放因子。
        """
        for t in self.terminal_terms:
            if isinstance(t, WeightUpdatable):
                t.update_weights(Q_p_scale, Q_v_scale)

    def set_u_prev(self, u_prev):
        """委托上一帧控制量设置（SmoothnessTerm 实现 SmoothnessMixin）。

        Args:
            u_prev: 上一帧控制量 u_{k-1}，形状 (NU,)。
        """
        for t in self.running_terms:
            if isinstance(t, SmoothnessMixin):
                t.set_u_prev(u_prev)

    def set_R_schedule(self, R_schedule):
        """委托 R 调度更新（ControlEffortTerm 实现 RScheduleUpdatable，R 退火）。

        Args:
            R_schedule: 时变 R 调度数组 (N,)，或 None 清除调度。
        """
        for t in self.running_terms:
            if isinstance(t, RScheduleUpdatable):
                t.set_R_schedule(R_schedule)

    # ── 已退役的旧在线改评分入口（任何调用都显式失败，禁止静默丢目标） ──

    def set_q_des_traj(
        self,
        q_des_traj: np.ndarray | None,
        Q_joint: dict[str, Any] | None = None,
    ) -> None:
        """已退役：旧在线关节跟踪入口，任何调用都显式失败。

        旧 ``JointTrackingTerm`` / ``JointTrackUpdatable`` 已删除。旧脚本传入的
        在线数据是相对当前起点的 ``(horizon, NQ)`` 关节轨迹，不是统一目标合同
        要求的**绝对时序** ``(N+1, NQ)`` 参考文件（行 0 = 绝对控制步 0，不补帧、
        不插值），因此不能静默映射到参考目标。请改用统一目标：在任务配置的
        ``cost.objective`` 中声明 ``id=tennis_joint_reference``，并通过
        ``reference_path`` 提供 ``schema_version: 1`` 的参考文件（键：
        ``schema_version`` / ``dt`` / ``joint_names`` / ``q_ref``，加载与校验见
        :mod:`src.ilqt.objectives.reference`）。

        Args:
            q_des_traj: 旧在线关节轨迹（不接受；保留形参只为显式报错）。
            Q_joint: 旧关节级权重（不接受）。

        Raises:
            ValueError: 无条件抛出；本入口不再接受任何输入（含 None）。
        """
        raise ValueError(
            "set_q_des_traj 已退役：旧在线关节跟踪数据不是统一目标的绝对时序 "
            "N+1 参考文件（(horizon+1, NQ)、行 0 = 绝对控制步 0，且不得补帧/"
            "插值）。请在任务配置 cost.objective 使用 id=tennis_joint_reference，"
            "并通过 reference_path 提供 schema_version:1 的参考文件"
            "（schema_version/dt/joint_names/q_ref，见 src.ilqt.objectives.reference），"
            "不要再从脚本向 CompositeCost 注入在线轨迹。"
        )

    def set_smoothness_scale(self, qdot_scale, qddot_scale, du_scale):
        """委托平滑度缩放更新（SmoothnessTerm 实现 SmoothnessScaleUpdatable）。

        V12 生产规划期已不再调度平滑度缩放（统一目标在装配时确定权重）；
        本入口只保留给旧脚本/Tube 包装的显式委托。注意：T3 起
        ``TubeHittingCostWrapper`` 显式委托本方法（转调 base 代价），
        Tube 模式下旧脚本的平滑度调度才能生效；本方法保持幂等/无历史。

        Args:
            qdot_scale: Q_qdot 缩放因子。
            qddot_scale: Q_qddot 缩放因子。
            du_scale: Q_du 缩放因子。
        """
        for t in self.running_terms:
            if isinstance(t, SmoothnessScaleUpdatable):
                t.set_smoothness_scale(qdot_scale, qddot_scale, du_scale)

    def set_midpoint_target(
        self,
        step: int | None,
        target: np.ndarray | None = None,
        **kwargs: Any,
    ) -> None:
        """已退役：旧中途目标入口，任何调用都显式失败。

        历史 ``MidpointTerm`` / ``MidpointUpdatable`` 已随旧 HittingCost 体系
        删除（47170e1）；统一目标合同没有“运行中改写中途目标”的概念。击球
        位置/速度目标请在目标项/任务配置中显式声明（例如 ``tennis_hit`` 的
        ``p_hit`` / ``v_hit``，由目标工厂 prepare 后随回合固定），不要由脚本
        在线改写。

        Args:
            step: 旧目标生效时间步（不接受；保留形参只为显式报错）。
            target: 旧中途目标位置（不接受）。
            **kwargs: 旧额外参数（不接受）。

        Raises:
            ValueError: 无条件抛出；本入口不再接受任何输入（含 None）。
        """
        raise ValueError(
            "set_midpoint_target 已退役：旧 MidpointTerm 已删除，统一目标合同"
            "没有运行中改写中途目标的能力。请在目标项/任务配置中显式声明击球"
            "位置与速度目标（例如 tennis_hit 的 p_hit/v_hit），不要在脚本中"
            "调用 set_midpoint_target（含 (None, None)）。"
        )

    # ── 目标描述 / 分项分解（T1 统一规划目标合同）──

    @staticmethod
    def _term_id(role: str, index: int, term: object) -> str:
        """生成稳定项 ID：``role:index:类名``（报告与分解共用）。"""
        return f"{role}:{index}:{type(term).__name__}"

    @staticmethod
    def _term_descriptor(role: TermRole, index: int, term: object) -> TermDescriptor:
        """构造单项描述；权重只从项显式声明的属性读取，否则留空。

        惩罚项可选择声明 ``weight_values``/``weight_shape``/``units``/
        ``gradient_method``/``hessian_method`` 属性；未声明时描述保持
        空权重与 ``analytic`` 默认值，不猜测内部权重。
        """
        raw_values = getattr(term, "weight_values", None)
        if raw_values is None:
            weight_values: tuple[float, ...] = ()
        else:
            flat = np.asarray(raw_values, dtype=np.float64).ravel()
            weight_values = tuple(float(v) for v in flat)
        raw_shape = getattr(term, "weight_shape", None)
        weight_shape = tuple(int(v) for v in raw_shape) if raw_shape else ()
        return TermDescriptor(
            id=CompositeCost._term_id(role, index, term),
            role=role,
            enabled=True,
            weight_values=weight_values,
            weight_shape=weight_shape,
            units=str(getattr(term, "units", "未声明")),
            gradient_method=str(getattr(term, "gradient_method", "analytic")),
            hessian_method=str(getattr(term, "hessian_method", "analytic")),
        )

    def describe(self) -> tuple[TermDescriptor, ...]:
        """返回运行项与终端项的描述元组（顺序与内部列表一致）。

        Returns:
            每项一个 :class:`TermDescriptor`；ID 形如
            ``running:0:ControlEffortTerm``。
        """
        descriptors: list[TermDescriptor] = []
        for index, term in enumerate(self.running_terms):
            descriptors.append(self._term_descriptor("running", index, term))
        for index, term in enumerate(self.terminal_terms):
            descriptors.append(self._term_descriptor("terminal", index, term))
        return tuple(descriptors)

    def breakdown(self, X, U) -> dict[str, float]:
        """按项 ID 分解整条轨迹的局部代价（诊断/报告用）。

        与 ``running_cost``/``terminal_cost`` 使用同一项级四参数接口与同一
        FK 缓存规则；分解只做诊断，不改变求解计值路径。

        Args:
            X: 状态轨迹 ``(N+1, NX)``。
            U: 控制轨迹 ``(N, NU)``。

        Returns:
            项 ID → 该项在整条轨迹上的代数和。

        Raises:
            ValueError: 轨迹形状/有限性不合法（与统一目标入口一致）。
        """
        Xa, Ua, n_steps, _nx, _nu = validate_trajectory(X, U)
        values: dict[str, float] = {}
        running_ids = [
            self._term_id("running", index, term)
            for index, term in enumerate(self.running_terms)
        ]
        for term_id in running_ids:
            values[term_id] = 0.0
        for k in range(n_steps):
            if self.needs_fk:
                self.fk.update(Xa[k])
            for term_id, term in zip(running_ids, self.running_terms):
                values[term_id] += float(
                    term.running_cost(Xa[k], Ua[k], k, self.fk)
                )
        if self._terminal_needs_fk:
            self.fk.update(Xa[n_steps])
        for index, term in enumerate(self.terminal_terms):
            values[self._term_id("terminal", index, term)] = float(
                term.terminal_cost(Xa[n_steps], self.fk)
            )
        return values


def legacy_control_difference_weight(cost_fn: Any) -> float:
    """返回旧 CompositeCost 中 SmoothnessTerm 的有效 Qdu 权重（无则 0）。"""
    from src.ilqt.cost_terms import SmoothnessTerm

    total = 0.0
    for term in getattr(cost_fn, "running_terms", ()) or ():
        if isinstance(term, SmoothnessTerm):
            total += float(term.effective_control_difference_weight)
    return total


def raise_if_legacy_cost_drops_control_difference(cost_fn: Any) -> None:
    """旧评分入口若含 Qdu 且未显式迁移，必须报错而不是静默丢弃。

    B2-continuation：允许旧 ``CompositeCost`` 继续走 legacy 求解路径的前提是
    它不含控制变化率局部项（Qdu）——含 Qdu 时必须显式适配到
    :class:`PlanningObjective.control_difference`，否则统一目标路径的新增能力
    会被静默绕过。
    """
    weight = legacy_control_difference_weight(cost_fn)
    if weight > 0.0:
        raise ValueError(
            "legacy CompositeCost 含 Q_du 局部项（有效权重 "
            f"{weight:.6g}）；旧评分入口不会静默丢弃控制差分。请显式适配为 "
            "PlanningObjective（见 src.ilqt.cost.build_legacy_objective）或改用 "
            "目标工厂 build_objective 装配。"
        )


def build_legacy_objective(cost_fn: Any, *, horizon: int) -> Any:
    """把旧 CompositeCost 显式适配为统一 PlanningObjective（含 Qdu 拆分）。

    保留旧项的终端/软约束项与数值语义；把 ``SmoothnessTerm`` 中的速度项拆成
    ``JointVelocityTerm``、Qdu 拆成 ``ControlDifferencePenalty``（仅 k=1..N-1），
    因此旧入口的 Qdu 不再被静默丢弃。该适配函数不改变生产入口（生产必须走目标工厂
    ``build_objective``）。
    """
    from src.ilqt.cost_terms import JointVelocityTerm, SmoothnessTerm
    from src.ilqt.objectives.core import PlanningObjective
    from src.ilqt.objectives.penalties import ControlDifferencePenalty

    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon 必须 >= 1，实际 {horizon}")
    env = getattr(cost_fn, "_env", None)
    if env is None:
        raise TypeError("build_legacy_objective 需要 CompositeCost（缺少 _env）")
    nq = int(cost_fn._NQ)
    nx = int(cost_fn._NX)
    nu = int(cost_fn._NU)
    terminal_terms = list(getattr(cost_fn, "terminal_terms", ()) or ())
    hit_term = getattr(cost_fn, "hit_term", None)
    running: list[Any] = []
    velocity_weight = 0.0
    control_difference_weight = 0.0
    for term in getattr(cost_fn, "running_terms", ()) or ():
        if isinstance(term, SmoothnessTerm):
            velocity_weight += float(term.effective_velocity_weight)
            control_difference_weight += float(term.effective_control_difference_weight)
        else:
            running.append(term)
    if velocity_weight > 0.0:
        running.append(JointVelocityTerm(velocity_weight, NQ=nq, NX=nx))
    control_difference = None
    if control_difference_weight > 0.0:
        weights = np.zeros((horizon, nu, nu), dtype=np.float64)
        for k in range(1, horizon):
            weights[k] = control_difference_weight * np.eye(nu)
        control_difference = ControlDifferencePenalty(weights)
    local_cost = CompositeCost(
        env,
        running,
        terminal_terms,
        hit_term=hit_term,
    )
    return PlanningObjective(
        local_cost=local_cost,
        control_difference=control_difference,
        transitions=(),
    )
