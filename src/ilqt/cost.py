"""iLQT 代价函数：终端击打点代价 + 拍面法向量代价 + 运行代价 + 身体硬约束。

Phase 1 (C1): FKContext + RunningDerivatives + TerminalDerivatives 基础设施。
Phase 2 (C2): CompositeCost + 惩罚项组合化（替换旧 HittingCost）。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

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
    ``hit_term`` 显式声明（生产装配由 ``build_production_terms``（经
    ``build_production_objective``）/ ``objectives.tennis.assemble_tennis_local_cost``
    传入；本文件里的 :func:`build_production_cost` 仅保留给测试与旧调用者）。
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


def build_production_cost(
    env,
    config,
    robot_limits,
    p_hit: np.ndarray,
    v_hit: np.ndarray,
    n_des: np.ndarray | None,
    Q_p_mat: np.ndarray | None,
    Q_v_mat: np.ndarray | None,
    *,
    cost_config: Mapping[str, Any] | None = None,
) -> CompositeCost:
    """从 MPCConfig 构建旧版 CompositeCost 局部代价（兼容/测试入口，维度无关）。

    维度全部显式取自 env（NQ/NX/NU），不依赖各 cost term 的 RM65 缺省 6。
    生产装配已迁移到统一目标 ``build_production_objective``（内部
    ``build_production_terms``），V12 规划期不再调用本工厂；本函数只保留给
    测试与旧调用者。返回值含 ``Q_du`` 局部项时不得直接送 legacy 求解入口
    （会显式抛 ``ValueError``），必须先 :func:`build_legacy_objective` 适配为
    ``PlanningObjective``。Q_p_mat/Q_v_mat 由调用方预计算后以矩阵传入，
    R_schedule 由调用方在工厂返回后设置（旧 replan_core 调度口径，已随 T6
    迁出生产规划路径）。

    机器人专属权重（阶段 3 Task 3.6）：``cost_config`` 接收 task YAML 的
    cost_config 字典（``SimTaskConfig.cost_config``，3.1 交付），键名仅认
    既有口径、不发明新键：

    - 工厂消费的 MPCConfig 字段名：``R``、``Q_qdot_base``、``Q_qddot_base``、
      ``Q_du_base``、``Q_tcp_soft``、``Q_qdot_limit``、``normal_weight``、
      ``tcp_soft_ratio``、``qdot_limit_ratio``——出现即覆盖 ``config``
      同名字段（None 缺省完全不覆盖，RM65 数值路径原样）；
    - 终端基准权重 ``Q_p`` / ``Q_v``（3.1 YAML 已有键）：标量 → ×I₃、
      (3,) → 对角、(3,3) → 原样；提供后可省 Q_p_mat/Q_v_mat（二者
      全缺时 ValueError，不静默零权重）。注意不收 ``Q_p_base``/``Q_v_base``
      （那是旧 replan_core 的 sigmoid 调度口径，已退役；保留拒绝以免歧义）；
    - ``tube`` 子字典：仅校验键名须为 TubeConfig 字段（拼写错误快速
      失败），本工厂不消费——Tube 包装由 MPC 层按 ``config.tube_cfg`` 组装。

    Args:
        env: 规划环境（PlanningEnv / RM65Env / BoundRobotEnv），满足
            RobotEnv Protocol，维数任意（RM65 n=6 / R1D n=7）。
        config: MPCConfig 实例（包含 R/Q_qdot/Q_tcp_soft 等参数）。
        robot_limits: RobotLimits 实例（包含 max_tcp_speed/qdot_max）。
        p_hit: 终端击打位置 (3,)。
        v_hit: 终端击打速度 (3,)。
        n_des: 期望拍面法向量 (3,) 或 None。
        Q_p_mat: 预计算的位置权重矩阵 (3,3)，由调用方从 config + sigmoid
            调度生成。None 时必须由 cost_config["Q_p"] 提供。
        Q_v_mat: 预计算的速度权重矩阵 (3,3)，同上。
        cost_config: task YAML 代价权重覆盖（keyword-only）。None=缺省，
            行为与旧版完全一致（RM65 路径不变）。

    Returns:
        CompositeCost 实例，组装了生产路径全部活跃惩罚项。

    Raises:
        ValueError: cost_config 含未知键、tube 子字典含非 TubeConfig 字段，
            或 Q_p/Q_v 两个来源（矩阵参数与 cost_config）均未提供。
    """
    from src.ilqt.cost_terms import (
        ControlEffortTerm,
        QdotLimitTerm,
        SmoothnessTerm,
        TcpSoftTerm,
        TerminalHitTerm,
    )

    overrides = _validate_task_cost_config(cost_config)

    NU = env.NU
    NQ = env.NQ
    NX = env.NX
    actuator_mode = 1 if config.is_position_mode else 0

    # 终端基准权重：cost_config 覆盖 > 显式矩阵 > 拒绝（不静默零权重）
    Q_p_final = _resolve_terminal_weight(
        Q_p_mat, overrides.get("Q_p"), "Q_p"
    )
    Q_v_final = _resolve_terminal_weight(
        Q_v_mat, overrides.get("Q_v"), "Q_v"
    )

    running = [
        ControlEffortTerm(
            R=float(overrides.get("R", config.R)),
            actuator_mode=actuator_mode,
            NU=NU,
        ),
        SmoothnessTerm(
            Q_qdot=float(overrides.get("Q_qdot_base", config.Q_qdot_base)),
            Q_qddot=float(overrides.get("Q_qddot_base", config.Q_qddot_base)),
            Q_du=float(overrides.get("Q_du_base", config.Q_du_base)),
            NQ=NQ, NX=NX, NU=NU, dt=env.dt,
        ),
        TcpSoftTerm(
            Q_tcp_soft=float(overrides.get("Q_tcp_soft", config.Q_tcp_soft)),
            tcp_threshold=float(overrides.get("tcp_soft_ratio", config.tcp_soft_ratio))
            * robot_limits.max_tcp_speed,
            NQ=NQ, NX=NX,
        ),
        QdotLimitTerm(
            Q_qdot_limit=float(
                overrides.get("Q_qdot_limit", config.Q_qdot_limit)
            ),
            qdot_limit_thresholds=float(
                overrides.get("qdot_limit_ratio", config.qdot_limit_ratio)
            )
            * robot_limits.qdot_max,
            NQ=NQ, NX=NX,
        ),
    ]

    hit_term = TerminalHitTerm(
        p_hit=p_hit, v_hit=v_hit,
        Q_p=Q_p_final, Q_v=Q_v_final,
        Q_n=float(overrides.get("normal_weight", config.normal_weight)),
        n_des=n_des,
        NX=NX, NQ=NQ,
    )

    return CompositeCost(env, running, [hit_term], hit_term=hit_term)


# 工厂消费的 task cost_config 顶层键（MPCConfig 字段名 + 3.1 YAML 终端基准键）
_FACTORY_COST_KEYS: frozenset[str] = frozenset(
    {
        "R",
        "Q_qdot_base",
        "Q_qddot_base",
        "Q_du_base",
        "Q_tcp_soft",
        "Q_qdot_limit",
        "normal_weight",
        "tcp_soft_ratio",
        "qdot_limit_ratio",
        "Q_p",
        "Q_v",
        "tube",
        # T4 规范化快照键：由 resolve_mpc_config_motion_weights 直接消费，
        # 只做配置层识别，不进入任何局部代价项。
        "motion_weights",
        "motion_weights_version",
    }
)


def _validate_task_cost_config(
    cost_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """校验 task cost_config 键名并返回普通 dict（None → 空 dict）。

    键名口径：工厂消费的 MPCConfig 字段名 + 3.1 YAML 终端基准键 Q_p/Q_v
    + tube 子字典（仅校验，不消费）。未知键（含杜撰键、Q_p_base 等
    调度口径别名）快速失败，不静默忽略。

    Args:
        cost_config: task YAML 的 cost_config 映射；None 表示缺省路径。

    Returns:
        可覆盖键值 dict（空 = 无覆盖）。

    Raises:
        ValueError: 未知顶层键，或 tube 子字典含非 TubeConfig 字段名。
    """
    if cost_config is None:
        return {}
    unknown = set(cost_config) - _FACTORY_COST_KEYS
    if unknown:
        raise ValueError(
            f"cost_config 含未识别键 {sorted(unknown)}；"
            f"可用键（MPCConfig 字段名 / 3.1 YAML 终端基准键）: "
            f"{sorted(_FACTORY_COST_KEYS)}。"
            "注：Q_p_base/Q_v_base 是 replan_core 的 sigmoid 调度口径，"
            "请经 MPCConfig 或 Q_p_mat/Q_v_mat 传入。"
        )
    tube_cfg = cost_config.get("tube")
    if tube_cfg is not None:
        from dataclasses import fields as dc_fields

        from src.ilqt.tube_types import TubeConfig

        if not isinstance(tube_cfg, Mapping):
            raise ValueError("cost_config['tube'] 必须是映射（TubeConfig 字段名口径）")
        valid_tube = {f.name for f in dc_fields(TubeConfig)}
        tube_unknown = set(tube_cfg) - valid_tube
        if tube_unknown:
            raise ValueError(
                f"cost_config['tube'] 含非 TubeConfig 字段 {sorted(tube_unknown)}；"
                f"可用字段: {sorted(valid_tube)}"
            )
    return dict(cost_config)


def _resolve_terminal_weight(
    mat: np.ndarray | None,
    override: Any,
    name: str,
) -> np.ndarray:
    """解析终端基准权重矩阵（cost_config 覆盖 > 显式矩阵 > 拒绝）。

    Args:
        mat: 调用方预计算的权重（(3,)/(3,3) 均可，交由 TerminalHitTerm
            统一化）或 None。
        override: cost_config 提供的标量 / (3,) / (3,3) 权重。
        name: 键名（用于报错信息）。

    Returns:
        (3,3) 或 (3,) 权重数组。

    Raises:
        ValueError: 两个来源均未提供（不静默零权重）。
    """
    if override is not None:
        arr = np.asarray(override, dtype=float)
        if arr.ndim == 0:
            return float(arr) * np.eye(3)
        return arr
    if mat is not None:
        return mat
    raise ValueError(
        f"终端权重 {name} 未提供：须传入 {name}_mat 或 cost_config['{name}']，"
        "不接受静默零权重"
    )


# ---------------------------------------------------------------------------
# T4 生产目标装配：配置迁移入口 → 统一 PlanningObjective
# ---------------------------------------------------------------------------

_PHASE_NAMES: tuple[str, ...] = ("far", "mid", "near")


def select_motion_phase(k_hit: int | None) -> str:
    """按击球剩余步数选择运动权重阶段（委托配置迁移模块的唯一实现）。

    阶段划分沿用既有平滑度调度规则（非规划 near_threshold）：
    k_hit > 50 → far；k_hit > 20 → mid；其余 → near；None/非整数保持
    既有入口的 ``ValueError`` 拒绝语义（不静默映射到某个阶段）。
    """
    from src.sim.configuration.objectives import (
        select_motion_phase as _select_motion_phase,
    )

    # 唯一实现负责类型校验；这里用 cast 保留“None 交给实现拒绝”的旧行为。
    return _select_motion_phase(cast(Any, k_hit))


@dataclass(frozen=True)
class ProductionTerms:
    """生产目标的冻结装配结果（权重、活跃项与阶段）。

    running_terms/hit_term 直接来自既有纯局部项；control_difference 与
    transitions 是目标层的跨步骤惩罚，不在局部项内重复计入。
    """

    phase: str
    motion_weights: Any
    running_terms: tuple[Any, ...]
    hit_term: Any
    control_difference: Any | None
    transitions: tuple[Any, ...]
    horizon: int


@dataclass(frozen=True)
class ProductionObjectiveBundle:
    """生产目标装配包：统一目标 + 局部代价（供 R 调度）+ 装配事实。"""

    objective: Any
    local_cost: CompositeCost
    terms: ProductionTerms


def _motion_weights_from_config(config: Any, *, dt: float) -> Any:
    """从 MPCConfig 解析三阶段运动权重（单一公式入口在配置层）。

    优先使用配置解析阶段已冻结的 ``config.motion_weights``；若缺失（程序化
    构造的 MPCConfig），调用配置迁移入口 ``resolve_motion_weights`` 对
    MPCConfig 字段做同一适配，禁止在本模块复制 Wv/Wdu 公式。
    """
    motion = getattr(config, "motion_weights", None)
    if motion is not None:
        return motion
    try:
        from src.sim.configuration.objectives import (
            resolve_mpc_config_motion_weights,
        )
    except ImportError as exc:  # pragma: no cover - 仅在配置层缺失时触发
        raise RuntimeError(
            "MPCConfig 未携带运动权重，且配置迁移入口 "
            "src.sim.configuration.objectives.resolve_mpc_config_motion_weights "
            "不可用；禁止在 cost.py 复制运动权重公式。"
        ) from exc
    weights, _report = resolve_mpc_config_motion_weights(
        config,
        getattr(config, "cost_config", None),
        dt=dt,
    )
    return weights


def motion_weights_for_config(config: Any) -> Any:
    """公开的运动权重解析入口（唯一公式在配置迁移模块，供目标工厂/接线复用）。"""
    dt = getattr(config, "dt", None)
    if dt is None:
        raise ValueError("config 缺少 dt，无法解析运动权重")
    return _motion_weights_from_config(config, dt=float(dt))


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
            "build_production_objective/目标工厂装配。"
        )


def build_legacy_objective(cost_fn: Any, *, horizon: int) -> Any:
    """把旧 CompositeCost 显式适配为统一 PlanningObjective（含 Qdu 拆分）。

    保留旧项的终端/软约束项与数值语义；把 ``SmoothnessTerm`` 中的速度项拆成
    ``JointVelocityTerm``、Qdu 拆成 ``ControlDifferencePenalty``（仅 k=1..N-1），
    因此旧入口的 Qdu 不再被静默丢弃。该适配函数不改变生产入口（生产必须走
    目标工厂/``build_production_objective``）。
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


def _phase_weights(motion_weights: Any, phase: str) -> Any:
    """取出指定阶段的权重对象（字段：Q_velocity/Q_control_difference/Q_acceleration）。"""
    if phase not in _PHASE_NAMES:
        raise ValueError(f"未知运动权重阶段 {phase!r}；可用: {list(_PHASE_NAMES)}")
    return getattr(motion_weights, phase)


def build_production_terms(
    env: Any,
    config: Any,
    robot_limits: Any,
    *,
    p_hit: np.ndarray,
    v_hit: np.ndarray,
    n_des: np.ndarray | None,
    Q_p_mat: np.ndarray | None,
    Q_v_mat: np.ndarray | None,
    k_hit: int | None,
    horizon: int,
    cost_config: Mapping[str, Any] | None = None,
    motion_weights: Any | None = None,
    phase: str | None = None,
) -> ProductionTerms:
    """装配兼容/测试用目标项（生产装配入口为 objectives.factory.build_objective）。

    本函数保留既有公开签名与行为，供旧脚本/独立测试构造与生产等价的项清单；
    生产 replan 走 ``PlanningObjective`` 工厂（同一有效权重口径：
    ``Q_p/Q_v`` 覆盖优先，其次 ``Q_p_mat/Q_v_mat``）。

    - 局部运行项：控制代价 + 关节速度代价（Q_velocity 已合成 qdot/qddot）
      + TCP 软限 + 关节速度软限；终端为击球项（显式 hit_term）。
    - 控制变化率：目标层 ``ControlDifferencePenalty``（仅 k=1..N-1）。
    - 离散加速度：仅当阶段 ``Q_acceleration > 0`` 时加入过渡惩罚；
      生产默认 0，不改变后端能力。
    """
    from src.ilqt.cost_terms import (
        ControlEffortTerm,
        JointVelocityTerm,
        QdotLimitTerm,
        TcpSoftTerm,
        TerminalHitTerm,
    )

    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon 必须 >= 1，实际 {horizon}")
    overrides = _validate_task_cost_config(cost_config)
    resolved_phase = phase if phase is not None else select_motion_phase(k_hit)
    resolved_motion = (
        motion_weights
        if motion_weights is not None
        else _motion_weights_from_config(config, dt=float(env.dt))
    )
    phase_weights = _phase_weights(resolved_motion, resolved_phase)

    NU = env.NU
    NQ = env.NQ
    NX = env.NX
    actuator_mode = 1 if config.is_position_mode else 0

    Q_p_final = _resolve_terminal_weight(Q_p_mat, overrides.get("Q_p"), "Q_p")
    Q_v_final = _resolve_terminal_weight(Q_v_mat, overrides.get("Q_v"), "Q_v")

    running_terms = (
        ControlEffortTerm(
            R=float(overrides.get("R", config.R)),
            actuator_mode=actuator_mode,
            NU=NU,
        ),
        JointVelocityTerm(
            float(getattr(phase_weights, "Q_velocity", 0.0)),
            NQ=NQ,
            NX=NX,
        ),
        TcpSoftTerm(
            Q_tcp_soft=float(overrides.get("Q_tcp_soft", config.Q_tcp_soft)),
            tcp_threshold=float(
                overrides.get("tcp_soft_ratio", config.tcp_soft_ratio)
            )
            * robot_limits.max_tcp_speed,
            NQ=NQ,
            NX=NX,
        ),
        QdotLimitTerm(
            Q_qdot_limit=float(overrides.get("Q_qdot_limit", config.Q_qdot_limit)),
            qdot_limit_thresholds=float(
                overrides.get("qdot_limit_ratio", config.qdot_limit_ratio)
            )
            * robot_limits.qdot_max,
            NQ=NQ,
            NX=NX,
        ),
    )

    hit_term = TerminalHitTerm(
        p_hit=p_hit,
        v_hit=v_hit,
        Q_p=Q_p_final,
        Q_v=Q_v_final,
        Q_n=float(overrides.get("normal_weight", config.normal_weight)),
        n_des=n_des,
        NX=NX,
        NQ=NQ,
    )

    # 控制变化率：weights[k] = Wdu·I（k=1..N-1 有效；第 0 行不使用）。
    W_du = float(getattr(phase_weights, "Q_control_difference", 0.0))
    if W_du > 0:
        from src.ilqt.objectives.penalties import ControlDifferencePenalty

        du_weights = np.zeros((horizon, NU, NU), dtype=float)
        for k in range(1, horizon):
            du_weights[k] = W_du * np.eye(NU)
        control_difference: Any | None = ControlDifferencePenalty(du_weights)
    else:
        control_difference = None

    # 离散加速度过渡惩罚：生产默认 0，不触发 full-FD/后端能力变化。
    W_acc = float(getattr(phase_weights, "Q_acceleration", 0.0))
    if W_acc > 0:
        from src.ilqt.objectives.penalties import DiscreteAccelerationPenalty

        acc_weights = np.empty((horizon, NQ, NQ), dtype=float)
        acc_weights[:] = W_acc * np.eye(NQ)
        transitions: tuple[Any, ...] = (
            DiscreteAccelerationPenalty(acc_weights, dt=float(env.dt), nq=NQ),
        )
    else:
        transitions = ()

    return ProductionTerms(
        phase=resolved_phase,
        motion_weights=resolved_motion,
        running_terms=running_terms,
        hit_term=hit_term,
        control_difference=control_difference,
        transitions=transitions,
        horizon=horizon,
    )


def build_production_objective(
    env: Any,
    config: Any,
    robot_limits: Any,
    *,
    p_hit: np.ndarray,
    v_hit: np.ndarray,
    n_des: np.ndarray | None,
    Q_p_mat: np.ndarray | None,
    Q_v_mat: np.ndarray | None,
    k_hit: int | None,
    horizon: int,
    cost_config: Mapping[str, Any] | None = None,
    motion_weights: Any | None = None,
    phase: str | None = None,
) -> ProductionObjectiveBundle:
    """装配生产统一目标（LocalCost + 控制差分 + 过渡惩罚）。

    返回的 ``local_cost`` 是 CompositeCost（保留 R 调度/描述接口），
    ``objective`` 是送往 build_solver 的统一 PlanningObjective。
    """
    from src.ilqt.objectives import PlanningObjective

    terms = build_production_terms(
        env,
        config,
        robot_limits,
        p_hit=p_hit,
        v_hit=v_hit,
        n_des=n_des,
        Q_p_mat=Q_p_mat,
        Q_v_mat=Q_v_mat,
        k_hit=k_hit,
        horizon=horizon,
        cost_config=cost_config,
        motion_weights=motion_weights,
        phase=phase,
    )
    local_cost = CompositeCost(
        env,
        list(terms.running_terms),
        [terms.hit_term],
        hit_term=terms.hit_term,
    )
    objective = PlanningObjective(
        local_cost,
        control_difference=terms.control_difference,
        transitions=terms.transitions,
    )
    return ProductionObjectiveBundle(
        objective=objective,
        local_cost=local_cost,
        terms=terms,
    )
