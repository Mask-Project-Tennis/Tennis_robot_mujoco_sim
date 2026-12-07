"""惩罚项独立模块 — 每个惩罚项是一个可独立测试的深模块。

组合优于继承：惩罚项通过 CompositeCost 组合，不通过继承扩展。
每个项实现 RunningCost 或 TerminalCost Protocol（或两者）。

Flyweight 模式：导数容器在构造时预分配，每步原地更新，返回持久引用。
"""

from __future__ import annotations

import numpy as np

from src.ilqt.cost import RunningDerivatives, TerminalDerivatives
from src.ilqt.objectives.types import freeze_json_mapping

__all__ = [
    "BodyAvoidanceTerm",
    "ControlEffortTerm",
    "JointLimitTerm",
    "JointVelocityTerm",
    "QdotLimitTerm",
    "SmoothnessTerm",
    "TcpSoftTerm",
    "TerminalHitTerm",
    "XWallTerm",
]


def _finite_or_none(values: object) -> tuple[float | None, ...]:
    """把数值数组展平为 JSON 安全的元组（±Inf/NaN 记为 None）。"""
    flattened: list[float | None] = []
    for value in np.asarray(values, dtype=np.float64).ravel():
        numeric = float(value)
        flattened.append(numeric if np.isfinite(numeric) else None)
    return tuple(flattened)


def _matrix_rows(matrix: object) -> tuple[tuple[float, ...], ...]:
    """把权重矩阵/向量转换为嵌套有限数值元组（有效定义要求可查内容）。"""
    array = np.asarray(matrix, dtype=np.float64)
    rows: list[tuple[float, ...]] = []
    for row in array:
        values = tuple(float(value) for value in np.asarray(row).ravel())
        if not all(np.isfinite(value) for value in values):
            raise ValueError("effective_definition 不接受非有限权重元素")
        rows.append(values)
    return tuple(rows)


class ControlEffortTerm:
    """控制力矩代价 l = ½ uᵀ R u。

    力矩模式（actuator_mode=0）：R·u² 全矩阵代价（含 R_joint_scale 关节级缩放）。
    位置模式（actuator_mode=1）：R=0，控制代价为零。
    R 调度：时变 R_schedule[k] 覆盖常数 R（退火策略）。

    needs_fk = False（纯控制空间，不需要末端 FK）。
    """

    needs_fk = False

    #: 报告声明：权重单位与求导方法（reporting 经 CompositeCost.describe 只读）。
    units = "control_weight"
    gradient_method = "analytic"
    hessian_method = "analytic"

    @property
    def weight_values(self) -> tuple[float, ...]:
        """当前有效控制权重（调度存在时展平全部步，否则为常数 R 对角线）。"""
        if self._actuator_mode == 1:
            return (0.0,)
        if self._R_schedule is not None:
            schedule = np.asarray(self._R_schedule, dtype=np.float64)
            return tuple(float(value) for value in schedule.ravel())
        return tuple(float(value) for value in np.diag(self._R_mat))

    @property
    def weight_shape(self) -> tuple[int, ...]:
        """有效控制权重的声明形状（常数 R 记为对角线长度）。"""
        if self._actuator_mode == 1:
            return (1,)
        if self._R_schedule is not None:
            return tuple(int(size) for size in np.shape(self._R_schedule))
        return (int(self._R_mat.shape[0]),)

    @property
    def effective_definition(self) -> object:
        """实际生效定义：执行器模式、R 矩阵内容与（可选）R 调度内容。"""
        r_schedule = (
            None
            if self._R_schedule is None
            else tuple(
                float(value)
                for value in np.asarray(self._R_schedule, dtype=np.float64).ravel()
            )
        )
        return freeze_json_mapping(
            {
                "kind": "quadratic_control_effort",
                "cost_function": "0.5 * u^T R u",
                "actuator_mode": "torque" if int(self._actuator_mode) == 0 else "position",
                "R_matrix": _matrix_rows(self._R_mat),
                "R_schedule": r_schedule,
                "R_schedule_shape": (
                    None
                    if self._R_schedule is None
                    else tuple(int(size) for size in np.shape(self._R_schedule))
                ),
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
            },
            name="ControlEffortTerm.effective_definition",
        )

    def __init__(
        self,
        R: float,
        R_joint_scale: dict[int, float] | None = None,
        R_schedule: np.ndarray | None = None,
        actuator_mode: int = 0,
        *,
        NU: int = 6,
    ) -> None:
        """初始化控制代价项。

        Args:
            R: 控制代价权重（标量）。
            R_joint_scale: 关节级缩放，{关节索引: 缩放因子}。
            R_schedule: 时变 R 值，形状 (N,)。None 表示常数 R。
            actuator_mode: 0=力矩模式, 1=位置模式（R=0）。
            NU: 控制维度（keyword-only；缺省 6 为 RM65 兼容值，
                多机器人路径必须显式传 env.NU，不依赖缺省）。
        """
        self._actuator_mode = actuator_mode
        self._R_schedule = R_schedule
        # 构建基础 R 矩阵
        if actuator_mode == 1:
            self._R_mat = np.zeros((NU, NU))
        else:
            self._R_mat = R * np.eye(NU)
            for j_idx, scale in (R_joint_scale or {}).items():
                self._R_mat[j_idx, j_idx] *= scale
        self._eye_nu = np.eye(NU)
        # Flyweight：预分配导数容器
        self._derivs = RunningDerivatives(
            l_u=np.zeros(NU),
            l_uu=np.zeros((NU, NU)),
        )

    def running_cost(self, x, u, k, fk) -> float:
        """计算控制代价。"""
        if self._actuator_mode == 1:
            return 0.0
        if k is not None and self._R_schedule is not None and k < len(self._R_schedule):
            R_k = self._R_schedule[k]
            if np.ndim(R_k) == 0:
                return 0.5 * R_k * float(u @ u)
            return 0.5 * float(u @ (R_k * u))
        return 0.5 * float(u @ self._R_mat @ u)

    def running_derivatives(self, x, u, k, fk) -> RunningDerivatives:
        """计算控制代价导数。原地更新预分配容器，返回持久引用。"""
        if self._actuator_mode == 1:
            self._derivs.l_u.fill(0)
            self._derivs.l_uu.fill(0)
        elif k is not None and self._R_schedule is not None and k < len(self._R_schedule):
            R_k = self._R_schedule[k]
            if np.ndim(R_k) == 0:
                np.copyto(self._derivs.l_u, R_k * u)
                np.copyto(self._derivs.l_uu, R_k * self._eye_nu)
            else:
                np.copyto(self._derivs.l_u, R_k * u)
                np.copyto(self._derivs.l_uu, np.diag(R_k))
        else:
            np.copyto(self._derivs.l_u, self._R_mat @ u)
            np.copyto(self._derivs.l_uu, self._R_mat)
        return self._derivs

    def set_R_schedule(self, R_schedule: np.ndarray | None) -> None:
        """更新时变 R 调度（MPC 重规划时调用）。"""
        self._R_schedule = R_schedule


class SmoothnessTerm:
    """关节平滑代价 l = ½(Q_qdot·|qdot|² + Q_qddot·|qdot/dt|² + Q_du·|Δu|²)。

    Q_qdot：关节速度软平滑权重（惩罚速度幅值）。
    Q_qddot：关节加速度软平滑权重（θ̈ ≈ θ̇/dt 近似）。
    Q_du：控制变化率权重（||u_k - u_{k-1}||²），需要 set_u_prev。

    needs_fk = False（纯关节空间，不需要末端 FK）。
    实现 SmoothnessMixin（仅此项需要 set_u_prev）与 SmoothnessScaleUpdatable
    （旧脚本/Tube 包装的显式缩放入口；V12 生产规划期不再调度）。

    统一目标装配：旧 ``CompositeCost`` 经 :func:`build_legacy_objective` 把本项
    拆成 ``JointVelocityTerm``（速度项）+ ``ControlDifferencePenalty``（Q_du
    目标外层跨步项）；现行生产路径由目标工厂直接装配 ``JointVelocityTerm``，
    不经过本类。旧 ``HittingCost`` 体系里的内联平滑实现已删除，本类即唯一实现。

    None 语义（对齐 ControlEffortTerm）：Q_qdot=Q_qddot=0 时 l_x=l_xx=None；
    Q_du=0 时 l_u=l_uu=None。基于基础权重判定（0*scale 恒为 0，稳定）。
    """

    needs_fk = False

    #: 报告声明：三项有效平滑权重展平与求导方法。
    units = "smoothness_weight"
    gradient_method = "analytic"
    hessian_method = "analytic"

    @property
    def weight_values(self) -> tuple[float, ...]:
        """当前有效平滑权重 ``(Q_qdot_eff, Q_qddot_eff, Q_du_eff)``。"""
        return (
            float(self._Q_qdot_eff),
            float(self._Q_qddot_eff),
            float(self._Q_du_eff),
        )

    @property
    def weight_shape(self) -> tuple[int, ...]:
        """三项平滑权重的声明形状。"""
        return (3,)

    @property
    def effective_definition(self) -> object:
        """实际生效定义：三项基础/有效权重、dt、差分语义与作用范围。

        声明必须忠实于 :meth:`running_cost` 的旧兼容实现：``Q_qddot_eff`` 项在
        ``k is not None`` 时按 ``qddot = qdot / dt`` 计（并入速度等效权重
        ``Q_qdot_eff + Q_qddot_eff/dt²``），而不是相邻速度差分；``Q_du`` 项只在
        ``k>0`` 且上一帧控制量存在时生效。正常 V12 使用 ``JointVelocityTerm``，
        本项保持旧兼容语义不变。
        """
        return freeze_json_mapping(
            {
                "kind": "quadratic_smoothness",
                "cost_function": (
                    "0.5*(Q_qdot_eff + Q_qddot_eff/dt^2)*||qdot||^2 "
                    "+ 0.5*Q_du_eff*||u_k-u_{k-1}||^2"
                ),
                "qddot_definition": "qdot / dt",
                "qddot_definition_note": (
                    "旧兼容语义：仅 Q_qddot_eff>0 且 k 非 None 时生效；加速度按"
                    "速度除以 dt 近似，其贡献并入速度等效权重"
                ),
                "velocity_equivalent_weight": float(self.effective_velocity_weight),
                "qdot_term_scope": "所有 k（Q_qdot_eff>0 时）",
                "qddot_term_scope": "k is not None 且 Q_qddot_eff>0（qdot/dt 近似）",
                "du_term_scope": "k>0 且上一帧控制量存在 且 Q_du_eff>0",
                "dt": float(self._dt),
                "Q_qdot_base": float(self._Q_qdot),
                "Q_qddot_base": float(self._Q_qddot),
                "Q_du_base": float(self._Q_du),
                "Q_qdot_effective": float(self._Q_qdot_eff),
                "Q_qddot_effective": float(self._Q_qddot_eff),
                "Q_du_effective": float(self._Q_du_eff),
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
            },
            name="SmoothnessTerm.effective_definition",
        )

    def __init__(
        self,
        Q_qdot: float,
        Q_qddot: float,
        Q_du: float,
        *,
        NQ: int = 6,
        NX: int = 12,
        NU: int = 6,
        dt: float = 0.005,
    ) -> None:
        """初始化平滑代价项。

        Args:
            Q_qdot: 关节速度平滑权重（0=禁用）。
            Q_qddot: 关节加速度平滑权重（0=禁用）。
            Q_du: 控制变化率权重（0=禁用）。
            NQ: 关节维度（keyword-only；缺省 6 为 RM65 兼容值）。
            NX: 状态维度（keyword-only；缺省 12 为 RM65 兼容值）。
            NU: 控制维度（keyword-only；缺省 6 为 RM65 兼容值）。
            dt: 时间步长（用于 qddot ≈ qdot/dt）。
        """
        self._Q_qdot = max(0.0, Q_qdot)
        self._Q_qddot = max(0.0, Q_qddot)
        self._Q_du = max(0.0, Q_du)
        self._dt = dt
        self._NQ = NQ
        self._NU = NU
        self._u_prev: np.ndarray | None = None
        # 动态缩放后的有效权重（MPC 分阶段调度用；0*scale 恒为 0）
        self._Q_qdot_eff = self._Q_qdot
        self._Q_qddot_eff = self._Q_qddot
        self._Q_du_eff = self._Q_du
        # 预分配单位矩阵
        self._eye_nq = np.eye(NQ)
        self._eye_nu = np.eye(NU)
        # None 语义：仅分配该项实际贡献的导数数组（基于基础权重，稳定）
        has_state = (self._Q_qdot > 0) or (self._Q_qddot > 0)
        has_control = self._Q_du > 0
        # Flyweight：预分配导数容器，每步原地更新
        self._derivs = RunningDerivatives(
            l_x=np.zeros(NX) if has_state else None,
            l_xx=np.zeros((NX, NX)) if has_state else None,
            l_u=np.zeros(NU) if has_control else None,
            l_uu=np.zeros((NU, NU)) if has_control else None,
        )

    def set_u_prev(self, u_prev: np.ndarray) -> None:
        """设置上一帧控制量（用于 Q_du 计算控制变化率）。

        实现 SmoothnessMixin Protocol。solver 用 isinstance(cost, SmoothnessMixin)
        替代 hasattr 守卫。

        Args:
            u_prev: 上一帧控制量 u_{k-1}，形状 (NU,)。
        """
        self._u_prev = u_prev.copy()

    @property
    def effective_velocity_weight(self) -> float:
        """有效速度权重 ``Q_qdot_eff + Q_qddot_eff/dt²``（含阶段缩放）。"""
        return float(self._Q_qdot_eff) + float(self._Q_qddot_eff) / (float(self._dt) ** 2)

    @property
    def effective_control_difference_weight(self) -> float:
        """有效控制变化率权重 ``Q_du_eff``（含阶段缩放）。"""
        return float(self._Q_du_eff)

    def set_smoothness_scale(
        self, qdot_scale: float, qddot_scale: float, du_scale: float
    ) -> None:
        """动态调整软平滑项权重（旧脚本/Tube 包装的显式调度入口）。

        实现 SmoothnessScaleUpdatable Protocol。
        V12 生产规划期已不再调度平滑度缩放（统一目标在装配时确定权重）；
        本入口只服务旧脚本与 ``TubeHittingCostWrapper`` 的显式委托。

        Args:
            qdot_scale: Q_qdot 缩放因子。
            qddot_scale: Q_qddot 缩放因子。
            du_scale: Q_du 缩放因子。
        """
        self._Q_qdot_eff = self._Q_qdot * qdot_scale
        self._Q_qddot_eff = self._Q_qddot * qddot_scale
        self._Q_du_eff = self._Q_du * du_scale

    def running_cost(self, x, u, k, fk) -> float:
        """计算平滑代价。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量，形状 (NU,)。
            k: 当前时间步索引。None 表示无时间依赖。
            fk: 末端 FK 上下文（本项不使用，保持接口一致）。

        Returns:
            平滑代价值。
        """
        nq = self._NQ
        qdot = x[nq:]
        cost = 0.0
        if self._Q_qdot_eff > 0:
            cost += 0.5 * self._Q_qdot_eff * float(qdot @ qdot)
        if self._Q_qddot_eff > 0 and k is not None:
            qddot = qdot / self._dt
            cost += 0.5 * self._Q_qddot_eff * float(qddot @ qddot)
        if self._Q_du_eff > 0 and k is not None and k > 0 and self._u_prev is not None:
            du = u - self._u_prev
            cost += 0.5 * self._Q_du_eff * float(du @ du)
        return cost

    def running_derivatives(self, x, u, k, fk) -> RunningDerivatives:
        """计算平滑代价导数。原地更新预分配容器，返回持久引用。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量，形状 (NU,)。
            k: 当前时间步索引。None 表示无时间依赖。
            fk: 末端 FK 上下文（本项不使用，保持接口一致）。

        Returns:
            RunningDerivatives，未贡献项为 None。
        """
        nq = self._NQ
        qdot = x[nq:]
        d = self._derivs
        # 读入局部变量以利类型收窄（l_x/l_xx 同生灭，l_u/l_uu 同生灭）
        l_x = d.l_x
        l_xx = d.l_xx
        l_u = d.l_u
        l_uu = d.l_uu
        # 原地清零（仅对已分配的数组）
        if l_x is not None:
            l_x.fill(0)
        if l_xx is not None:
            l_xx.fill(0)
        if l_u is not None:
            l_u.fill(0)
        if l_uu is not None:
            l_uu.fill(0)

        if self._Q_qdot_eff > 0 and l_x is not None and l_xx is not None:
            l_x[nq:] += self._Q_qdot_eff * qdot
            l_xx[nq:, nq:] += self._Q_qdot_eff * self._eye_nq
        if self._Q_qddot_eff > 0 and k is not None and l_x is not None and l_xx is not None:
            scale = self._Q_qddot_eff / (self._dt * self._dt)
            l_x[nq:] += scale * qdot
            l_xx[nq:, nq:] += scale * self._eye_nq
        if (
            self._Q_du_eff > 0
            and k is not None
            and k > 0
            and self._u_prev is not None
            and l_u is not None
            and l_uu is not None
        ):
            du = u - self._u_prev
            l_u += self._Q_du_eff * du
            l_uu += self._Q_du_eff * self._eye_nu
        return self._derivs


class JointVelocityTerm:
    """统一迁移后的关节速度代价 l = ½·Q_velocity·||qdot||²。

    T4 迁移的生产运行项：``Q_velocity`` 由配置迁移入口
    :func:`src.sim.configuration.objectives.resolve_motion_weights` 直接给出，
    已把旧 Q_qdot 与 Q_qddot/dt² 等价合成为一个权重；因此本项不再计算 dt
    或 qddot 近似，也不再消费 u/u_prev。控制变化率代价由目标层
    ``ControlDifferencePenalty`` 承担，本项内不重复计入。

    needs_fk = False（纯关节空间，不需要末端 FK）。
    """

    needs_fk = False

    #: 报告声明：权重单位与求导方法。
    units = "velocity_weight"
    gradient_method = "analytic"
    hessian_method = "analytic"

    @property
    def weight_values(self) -> tuple[float, ...]:
        """当前有效关节速度权重（单标量）。"""
        return (float(self._Q_velocity),)

    @property
    def weight_shape(self) -> tuple[int, ...]:
        """关节速度权重的声明形状。"""
        return (1,)

    @property
    def effective_definition(self) -> object:
        """实际生效定义：权重、状态速度切片与代价形式。"""
        return freeze_json_mapping(
            {
                "kind": "quadratic_joint_velocity",
                "cost_function": "0.5 * Q_velocity * ||qdot||^2",
                "weight": float(self._Q_velocity),
                "state_velocity_slice": (self._NQ, 2 * self._NQ),
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
            },
            name="JointVelocityTerm.effective_definition",
        )

    def __init__(self, Q_velocity: float, *, NQ: int = 6, NX: int = 12) -> None:
        """初始化关节速度代价项。

        Args:
            Q_velocity: 速度平滑权重（0=禁用；等价旧 Q_qdot + Q_qddot/dt²）。
            NQ: 关节维度（keyword-only；缺省 6 为 RM65 兼容值）。
            NX: 状态维度（keyword-only；缺省 12 为 RM65 兼容值）。
        """
        self._Q_velocity = max(0.0, float(Q_velocity))
        self._NQ = NQ
        self._NX = NX
        self._eye_nq = np.eye(NQ)
        if self._Q_velocity > 0:
            self._derivs = RunningDerivatives(
                l_x=np.zeros(NX),
                l_xx=np.zeros((NX, NX)),
            )
        else:
            # 权重为零：明确不依赖状态，保持 None 语义（与其它项一致）。
            self._derivs = RunningDerivatives()

    @property
    def Q_velocity(self) -> float:
        """当前速度权重（只读）。"""
        return self._Q_velocity

    def running_cost(self, x, u, k, fk) -> float:
        """计算关节速度代价。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量，形状 (NU,)（本项不使用）。
            k: 当前时间步索引（本项无时间依赖）。
            fk: 末端 FK 上下文（本项不使用，保持接口一致）。

        Returns:
            关节速度代价值。
        """
        qdot = x[self._NQ:]
        return 0.5 * self._Q_velocity * float(qdot @ qdot)

    def running_derivatives(self, x, u, k, fk) -> RunningDerivatives:
        """计算关节速度代价导数。原地更新预分配容器，返回持久引用。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量，形状 (NU,)（本项不使用）。
            k: 当前时间步索引（本项无时间依赖）。
            fk: 末端 FK 上下文（本项不使用，保持接口一致）。

        Returns:
            RunningDerivatives；权重为零时各项为 None。
        """
        nq = self._NQ
        d = self._derivs
        l_x = d.l_x
        l_xx = d.l_xx
        if self._Q_velocity <= 0 or l_x is None or l_xx is None:
            return d
        qdot = x[nq:]
        l_x.fill(0.0)
        l_xx.fill(0.0)
        l_x[nq:] = self._Q_velocity * qdot
        l_xx[nq:, nq:] = self._Q_velocity * self._eye_nq
        return d


class QdotLimitTerm:
    """关节速度阈值软惩罚 l = ½·Q·Σⱼ max(0, |qdot_j| - threshold_j)²。

    与安全滤波的硬限位不同，这是代价函数中的软惩罚，鼓励求解器
    主动降低关节速度。Q=0 时禁用。

    needs_fk = False（纯关节空间速度，从状态 x[NQ:] 读取 qdot）。
    移植来源：src/ilqt/cost.py:574-579（cost）+ :748-756（derivatives）。
    """

    needs_fk = False

    #: 报告声明：权重单位与求导方法。
    units = "velocity_limit_weight"
    gradient_method = "analytic"
    hessian_method = "analytic"

    @property
    def weight_values(self) -> tuple[float, ...]:
        """当前有效速度限位权重（单标量）。"""
        return (float(self._Q),)

    @property
    def weight_shape(self) -> tuple[int, ...]:
        """速度限位权重的声明形状。"""
        return (1,)

    @property
    def effective_definition(self) -> object:
        """实际生效定义：权重、各关节阈值及其来源（ratio×原始限位等）。"""
        return freeze_json_mapping(
            {
                "kind": "quadratic_velocity_limit_hinge",
                "cost_function": (
                    "0.5 * weight * sum_j max(0, |qdot_j| - threshold_j)^2"
                ),
                "weight": float(self._Q),
                "thresholds": _finite_or_none(self._thresholds),
                "threshold_shape": tuple(int(size) for size in np.shape(self._thresholds)),
                "threshold_definition": self._threshold_definition,
                "threshold_scale": self._threshold_scale,
                "raw_thresholds": (
                    None
                    if self._raw_thresholds is None
                    else _finite_or_none(self._raw_thresholds)
                ),
                "state_velocity_slice": (self._NQ, 2 * self._NQ),
                "hinge_definition": (
                    "excess_j = max(0, |qdot_j| - threshold_j)；weight<=0 时恒为 0"
                ),
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
            },
            name="QdotLimitTerm.effective_definition",
        )

    def __init__(
        self,
        Q_qdot_limit: float,
        qdot_limit_thresholds: np.ndarray,
        *,
        NQ: int = 6,
        NX: int = 12,
        threshold_definition: str = "explicit",
        threshold_scale: float | None = None,
        raw_thresholds: np.ndarray | None = None,
    ) -> None:
        """初始化关节速度限制项。

        Args:
            Q_qdot_limit: 软惩罚权重（0=禁用）。
            qdot_limit_thresholds: 各关节速度阈值 (NQ,)。
            NQ: 关节维度（keyword-only；缺省 6 为 RM65 兼容值）。
            NX: 状态维度（keyword-only；缺省 12 为 RM65 兼容值）。
            threshold_definition: 阈值来源声明（"explicit" 直接给出 /
                "ratio_times_limit" = ratio×动态限位）。
            threshold_scale: 阈值缩放系数（ratio×动态限位时给出）。
            raw_thresholds: 缩放前的原始动态限位（可查证据）。
        """
        self._Q = max(0.0, Q_qdot_limit)
        self._thresholds = np.asarray(qdot_limit_thresholds, dtype=float).copy()
        self._NQ = NQ
        if threshold_definition not in {"explicit", "ratio_times_limit"}:
            raise ValueError(
                "threshold_definition 必须是 'explicit' 或 'ratio_times_limit'，"
                f"实际 {threshold_definition!r}"
            )
        self._threshold_definition = threshold_definition
        self._threshold_scale = (
            None if threshold_scale is None else float(threshold_scale)
        )
        self._raw_thresholds = (
            None
            if raw_thresholds is None
            else np.asarray(raw_thresholds, dtype=float).copy()
        )
        # Flyweight：预分配导数容器（此项仅依赖状态 x，不依赖控制 u）
        self._derivs = RunningDerivatives(
            l_x=np.zeros(NX),
            l_xx=np.zeros((NX, NX)),
        )

    def running_cost(self, x, u, k, fk) -> float:
        """计算关节速度超限代价。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量（本项不使用，保持接口一致）。
            k: 当前时间步索引（本项不使用）。
            fk: 末端 FK 上下文（本项不使用）。

        Returns:
            关节速度超限代价值。
        """
        if self._Q <= 0:
            return 0.0
        qdot = x[self._NQ:]
        excess = np.maximum(0.0, np.abs(qdot) - self._thresholds)
        return 0.5 * self._Q * float(excess @ excess)

    def running_derivatives(self, x, u, k, fk) -> RunningDerivatives:
        """计算关节速度超限导数。原地更新预分配容器，返回持久引用。

        对每个超限关节 j：l_x[NQ+j] = Q·excess·sign(qdot_j)，l_xx[NQ+j,NQ+j] = Q。
        符号函数取 qdot>=0 → +1，qdot<0 → -1（与原 cost.py 一致）。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量（本项不使用）。
            k: 当前时间步索引（本项不使用）。
            fk: 末端 FK 上下文（本项不使用）。

        Returns:
            RunningDerivatives，l_u/l_uu 为 None（不依赖控制）。
        """
        assert self._derivs.l_x is not None
        assert self._derivs.l_xx is not None
        self._derivs.l_x.fill(0)
        self._derivs.l_xx.fill(0)
        if self._Q <= 0:
            return self._derivs
        qdot = x[self._NQ:]
        excess = np.maximum(0.0, np.abs(qdot) - self._thresholds)
        mask = excess > 0
        if np.any(mask):
            # sign(qdot)，qdot>=0 → +1（与原 cost.py :754 一致）
            sign = np.where(qdot >= 0, 1.0, -1.0)
            self._derivs.l_x[self._NQ:] = self._Q * excess * sign * mask
            # Hessian 对角块：超限关节对角元 = Q
            diag_idx = np.arange(self._NQ)
            self._derivs.l_xx[
                self._NQ + diag_idx, self._NQ + diag_idx
            ] = self._Q * mask
        return self._derivs


class TcpSoftTerm:
    """TCP 速度软惩罚 l = ½·Q·max(0, |v_tcp| - threshold)²。

    v_tcp = J_p(q) @ qdot，末端线速度（位置雅可比作用于关节速度）。
    超过阈值时二次惩罚，鼓励求解器在代价层面约束 TCP 速度。
    Q=0 时禁用。

    needs_fk = True（需要位置雅可比与速度雅可比）。
    移植来源：src/ilqt/cost.py:566-572（cost）+ :735-746（derivatives）。

    T3 修正：导数使用完整速度雅可比 J_v = ∂v_ee/∂x（含 q 块与 qdot 块）：
        ∂l/∂x   = Q·excess·J_vᵀ·v̂
        ∂²l/∂x² ≈ Q·J_vᵀ·v̂v̂ᵀ·J_v   （局部 PSD 的 Gauss-Newton 近似）
    hinge 激活集由 |v_tcp|>threshold 判定，阈值面不可微，实现取单侧定义。
    """

    needs_fk = True

    #: 报告声明：Hessian 为速度雅可比 GN 近似（一阶精确、二阶近似），不称 analytic。
    units = "tcp_speed_weight"
    gradient_method = "analytic"
    hessian_method = "gauss_newton"

    @property
    def weight_values(self) -> tuple[float, ...]:
        """当前有效 TCP 速度软惩罚权重（单标量）。"""
        return (float(self._Q),)

    @property
    def weight_shape(self) -> tuple[int, ...]:
        """TCP 速度软惩罚权重的声明形状。"""
        return (1,)

    @property
    def effective_definition(self) -> object:
        """实际生效定义：权重、TCP 速度阈值及其来源、GN Hessian 说明。"""
        return freeze_json_mapping(
            {
                "kind": "quadratic_tcp_speed_hinge",
                "cost_function": (
                    "0.5 * weight * max(0, ||J_p(q) @ qdot|| - threshold)^2"
                ),
                "weight": float(self._Q),
                "threshold": (
                    float(self._threshold) if np.isfinite(self._threshold) else None
                ),
                "threshold_unbounded": not np.isfinite(self._threshold),
                "threshold_definition": self._threshold_definition,
                "threshold_scale": self._threshold_scale,
                "tcp_speed_definition": "||J_p(q) @ qdot||（末端线速度欧氏范数）",
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
                "hessian_derivation": (
                    "Gauss-Newton: weight * J_v^T (v_hat v_hat^T) J_v"
                ),
            },
            name="TcpSoftTerm.effective_definition",
        )

    def __init__(
        self,
        Q_tcp_soft: float,
        tcp_threshold: float,
        *,
        NQ: int = 6,
        NX: int = 12,
        threshold_definition: str = "explicit",
        threshold_scale: float | None = None,
    ) -> None:
        """初始化 TCP 软惩罚项。

        Args:
            Q_tcp_soft: 软惩罚权重（0=禁用）。
            tcp_threshold: TCP 速度阈值（m/s）。
            NQ: 关节维度（keyword-only；缺省 6 为 RM65 兼容值）。
            NX: 状态维度（keyword-only；缺省 12 为 RM65 兼容值）。
            threshold_definition: 阈值来源声明（"explicit" 直接给出 /
                "ratio_times_limit" = ratio×动态限位）。
            threshold_scale: 阈值缩放系数（ratio×动态限位时给出）。
        """
        self._Q = max(0.0, Q_tcp_soft)
        self._threshold = float(tcp_threshold)
        self._NQ = NQ
        if threshold_definition not in {"explicit", "ratio_times_limit"}:
            raise ValueError(
                "threshold_definition 必须是 'explicit' 或 'ratio_times_limit'，"
                f"实际 {threshold_definition!r}"
            )
        self._threshold_definition = threshold_definition
        self._threshold_scale = (
            None if threshold_scale is None else float(threshold_scale)
        )
        # Flyweight：预分配导数容器（此项仅依赖状态 x，不依赖控制 u）
        self._derivs = RunningDerivatives(
            l_x=np.zeros(NX),
            l_xx=np.zeros((NX, NX)),
        )

    def running_cost(self, x, u, k, fk) -> float:
        """计算 TCP 速度超限代价。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量（本项不使用，保持接口一致）。
            k: 当前时间步索引（本项不使用）。
            fk: 末端 FK 上下文，提供位置雅可比 J_p (3, NQ)。

        Returns:
            TCP 速度超限代价值。
        """
        if self._Q <= 0:
            return 0.0
        J_p = fk.J_p  # (3, NQ)
        qdot = x[self._NQ:]
        tcp_vel = J_p @ qdot
        tcp_speed = float(np.linalg.norm(tcp_vel))
        if tcp_speed <= self._threshold:
            return 0.0
        excess = tcp_speed - self._threshold
        return 0.5 * self._Q * excess * excess

    def running_derivatives(self, x, u, k, fk) -> RunningDerivatives:
        """计算 TCP 速度超限导数（全状态 Gauss-Newton 近似）。原地更新，返回持久引用。

        v_tcp(x) = J_p(q)·qdot，其一阶导数使用完整速度雅可比
        ``J_v = ∂v_ee/∂x``（由 ``fk.velocity_jacobian`` 提供，含 q 块与 qdot 块）：
            ∂l/∂x   = Q·excess·J_vᵀ·v̂
            ∂²l/∂x² ≈ Q·J_vᵀ·(v̂ v̂ᵀ)·J_v   （局部 PSD 的 Gauss-Newton 近似）
        hinge 激活集（|v|>threshold）在阈值面不可微，本实现取单侧定义。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量（本项不使用）。
            k: 当前时间步索引（本项不使用）。
            fk: 末端 FK 上下文，提供位置雅可比与速度雅可比。

        Returns:
            RunningDerivatives，l_u/l_uu 为 None（不依赖控制）。
        """
        assert self._derivs.l_x is not None
        assert self._derivs.l_xx is not None
        self._derivs.l_x.fill(0)
        self._derivs.l_xx.fill(0)
        if self._Q <= 0:
            return self._derivs
        J_p = fk.J_p  # (3, NQ)
        qdot = x[self._NQ:]
        tcp_vel = J_p @ qdot
        tcp_speed = float(np.linalg.norm(tcp_vel))
        if tcp_speed <= self._threshold or tcp_speed < 1e-8:
            return self._derivs
        excess = tcp_speed - self._threshold
        v_hat = tcp_vel / tcp_speed
        # 完整速度雅可比：q 块来自速度对关节角的差分，qdot 块来自 J_p
        J_v = fk.velocity_jacobian(fk.velocity_epsilon)  # (3, NX)
        self._derivs.l_x[:] = self._Q * excess * (J_v.T @ v_hat)
        # Gauss-Newton：Q·J_vᵀ·v̂v̂ᵀ·J_v（旧实现误用位置雅可比与 /speed 因子）
        H_tcp = self._Q * np.outer(v_hat, v_hat)
        self._derivs.l_xx[:] = J_v.T @ H_tcp @ J_v
        return self._derivs


class TerminalHitTerm:
    """终端击打代价 l_N = ½||p_ee-p_hit||²_Qp + ½||v_ee-v_hit||²_Qv + ½Q_n||n-n_des||²。

    位置代价：末端偏离期望击打点。
    速度代价：末端速度偏离期望击打速度。
    法向量代价：拍面法向量偏离期望方向（Q_n=0 时禁用）。

    needs_fk = True（需要末端位置/速度/法向量/位置与速度雅可比）。
    实现 TargetUpdatable + WeightUpdatable（MPC 动态更新）。

    移植来源：src/ilqt/cost.py:603-648（terminal_cost）+ :850-865（terminal_derivatives）。

    T3 修正：速度残差 v_ee-v_hit 对 q 的依赖不可丢弃。v_ee = J_p(q)·qdot，
    故完整一阶雅可比为
        J_h = [[J_p,   0 ],        h = [p_ee - p_hit; v_ee - v_hit]
               [J_vq, J_p]]
    其中 J_vq = ∂v_ee/∂q（速度雅可比的 q 块）。Hessian 采用局部 PSD 的
    Gauss-Newton 近似 J_hᵀ·diag(Q_p,Q_v)·J_h：一阶导数精确，二阶项丢弃
    （忽略残差二阶导、J_vq 对状态的导数与法向量项的高阶项），不宣称精确 Hessian。
    """

    needs_fk = True

    #: 报告声明：Hessian 为 GN 近似（一阶精确、二阶近似），不称 analytic。
    units = "terminal_hit_weight"
    gradient_method = "analytic"
    hessian_method = "gauss_newton"

    @property
    def weight_values(self) -> tuple[float, ...]:
        """当前终端权重展平：Q_p 全部元素、Q_v 全部元素与法向量权重 Q_n。"""
        q_p = np.asarray(self.Q_p, dtype=np.float64).ravel()
        q_v = np.asarray(self.Q_v, dtype=np.float64).ravel()
        return (
            *[float(value) for value in q_p],
            *[float(value) for value in q_v],
            float(self.Q_n),
        )

    @property
    def weight_shape(self) -> tuple[int, ...]:
        """展平后的终端权重长度（Q_p 元素数 + Q_v 元素数 + 1）。"""
        return (
            int(np.asarray(self.Q_p).size + np.asarray(self.Q_v).size + 1),
        )

    @property
    def effective_definition(self) -> object:
        """实际生效定义：期望击打目标、终端权重矩阵与 GN Hessian 说明。"""
        return freeze_json_mapping(
            {
                "kind": "terminal_hit_target",
                "cost_function": (
                    "0.5*(p_ee-p_hit)^T Q_p (p_ee-p_hit) "
                    "+ 0.5*(v_ee-v_hit)^T Q_v (v_ee-v_hit) "
                    "+ 0.5*Q_n*||n_rack-n_des||^2"
                ),
                "p_hit": _finite_or_none(self.p_hit),
                "v_hit": _finite_or_none(self.v_hit),
                "n_des": (
                    None if self.n_des is None else _finite_or_none(self.n_des)
                ),
                "Q_p": _matrix_rows(self.Q_p),
                "Q_v": _matrix_rows(self.Q_v),
                "Q_n": float(self.Q_n),
                "position_definition": "p_ee - p_hit",
                "velocity_definition": "v_ee - v_hit，v_ee = J_p(q) @ qdot",
                "normal_definition": "n_rack - n_des（Q_n=0 或 n_des=None 时不计）",
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
                "hessian_derivation": (
                    "Gauss-Newton: J_h^T diag(Q_p, Q_v) J_h（一阶精确、二阶近似）"
                ),
            },
            name="TerminalHitTerm.effective_definition",
        )

    def __init__(
        self,
        p_hit: np.ndarray,
        v_hit: np.ndarray,
        Q_p: np.ndarray,
        Q_v: np.ndarray,
        Q_n: float = 0.0,
        n_des: np.ndarray | None = None,
        *,
        NX: int = 12,
        NQ: int = 6,
    ) -> None:
        """初始化终端击打代价项。

        Args:
            p_hit: 期望击打位置 (3,)。
            v_hit: 期望击打速度 (3,)。
            Q_p: 位置代价权重 (3,) 或 (3,3)。(3,) 视为对角线。
            Q_v: 速度代价权重 (3,) 或 (3,3)。(3,) 视为对角线。
            Q_n: 法向量代价权重（标量，0=禁用）。
            n_des: 期望拍面法向量 (3,)。None 且 Q_n>0 时不参与。
            NX: 状态维度（keyword-only；缺省 12 为 RM65 兼容值，
                多机器人路径必须显式传 env.NX）。
            NQ: 关节维度（keyword-only；缺省 6 为 RM65 兼容值，
                多机器人路径必须显式传 env.NQ，不依赖缺省）。
        """
        self._NQ = NQ
        self._NX = NX
        self.p_hit = p_hit.copy()
        self.v_hit = v_hit.copy()
        # 接受 (3,) 或 (3,3)，统一化为矩阵形式
        self._Q_p_base = np.diag(Q_p) if Q_p.ndim == 1 else Q_p.copy()
        self._Q_v_base = np.diag(Q_v) if Q_v.ndim == 1 else Q_v.copy()
        self.Q_p = self._Q_p_base.copy()
        self.Q_v = self._Q_v_base.copy()
        self.Q_n = Q_n
        self.n_des = n_des.copy() if n_des is not None else None
        # Flyweight：预分配终端导数容器
        self._derivs = TerminalDerivatives(
            l_x=np.zeros(NX),
            l_xx=np.zeros((NX, NX)),
        )

    def terminal_cost(self, x, fk) -> float:
        """计算终端击打代价。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)（本项不直接读 x，全部从 fk 取）。
            fk: 末端 FK 上下文，提供 p_ee/v_ee/n_rack。

        Returns:
            终端代价值。
        """
        dp = fk.p_ee - self.p_hit
        cost = 0.5 * float(dp @ self.Q_p @ dp)
        dv = fk.v_ee - self.v_hit
        cost += 0.5 * float(dv @ self.Q_v @ dv)
        if self.n_des is not None and self.Q_n > 0:
            n_err = fk.n_rack - self.n_des
            cost += 0.5 * self.Q_n * float(n_err @ n_err)
        return cost

    def terminal_derivatives(self, x, fk) -> TerminalDerivatives:
        """计算终端击打代价导数（速度残差含 q 依赖的 Gauss-Newton 近似）。

        数学：h=[p_ee-p_hit; v_ee-v_hit]，J_h=[[J_p,0],[J_vq,J_p]]，Q=diag(Q_p,Q_v)
            l_x[:NQ]      = J_pᵀ Q_p dp + J_vqᵀ Q_v dv
            l_x[NQ:]      = J_pᵀ Q_v dv
            l_xx[:NQ,:NQ] = J_pᵀ Q_p J_p + J_vqᵀ Q_v J_vq
            l_xx[:NQ,NQ:] = J_vqᵀ Q_v J_p（及其转置，保持对称）
            l_xx[NQ:,NQ:] = J_pᵀ Q_v J_p
        其中 J_vq = ∂v_ee/∂q（速度雅可比的 q 块）。
        法向量贡献：l_x += Q_n·J_nᵀ·n_err，l_xx += Q_n·J_nᵀ·J_n，
        J_n (3, NX)=skew(-n)·J_ω（仅前 NQ 列非零）。
        上述 Hessian 为局部 PSD 的 Gauss-Newton 近似：一阶导数精确，二阶项丢弃
        （忽略残差二阶导、J_vq 对状态的导数与法向量项高阶项），不宣称精确 Hessian。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)（本项不直接读 x）。
            fk: 末端 FK 上下文，提供 J_p/J_n/n_rack/p_ee/v_ee 与速度雅可比。

        Returns:
            TerminalDerivatives，l_x (NX,) + l_xx (NX,NX)。
        """
        n_q = self._NQ
        J_p = fk.J_p  # (3, NQ)

        dp = fk.p_ee - self.p_hit
        dv = fk.v_ee - self.v_hit

        # 原地清零（Flyweight 模式）
        assert self._derivs.l_x is not None
        assert self._derivs.l_xx is not None
        self._derivs.l_x.fill(0)
        self._derivs.l_xx.fill(0)

        # 位置部分：l_x[:n_q] = J_pᵀ Q_p dp，l_xx[:n_q,:n_q] = J_pᵀ Q_p J_p
        self._derivs.l_x[:n_q] = J_p.T @ self.Q_p @ dp
        self._derivs.l_xx[:n_q, :n_q] = J_p.T @ self.Q_p @ J_p

        # 速度部分：v_ee = J_p(q)·qdot；q 依赖经 J_vq 进入一阶与交叉块
        if np.any(self.Q_v):
            J_v = fk.velocity_jacobian(fk.velocity_epsilon)  # (3, NX)
            J_vq = J_v[:, :n_q]
            Qv_dv = self.Q_v @ dv
            self._derivs.l_x[:n_q] += J_vq.T @ Qv_dv
            self._derivs.l_x[n_q:] = J_p.T @ Qv_dv
            Jvq_Qv_Jp = J_vq.T @ self.Q_v @ J_p
            self._derivs.l_xx[:n_q, :n_q] += J_vq.T @ self.Q_v @ J_vq
            self._derivs.l_xx[:n_q, n_q:] = Jvq_Qv_Jp
            self._derivs.l_xx[n_q:, :n_q] = Jvq_Qv_Jp.T
            self._derivs.l_xx[n_q:, n_q:] = J_p.T @ self.Q_v @ J_p

        # 法向量部分（Q_n=0 或 n_des=None 时禁用）
        if self.n_des is not None and self.Q_n > 0:
            J_n = fk.J_n  # (3, NX)
            n_err = fk.n_rack - self.n_des
            self._derivs.l_x += self.Q_n * (J_n.T @ n_err)
            self._derivs.l_xx += self.Q_n * (J_n.T @ J_n)

        return self._derivs

    def update_target(
        self,
        p_hit: np.ndarray,
        v_hit: np.ndarray,
        n_des: np.ndarray | None = None,
    ) -> None:
        """更新击打目标（MPC 重规划时调用）。

        实现 TargetUpdatable Protocol。

        Args:
            p_hit: 新的期望击打位置 (3,)。
            v_hit: 新的期望击打速度 (3,)。
            n_des: 新的期望拍面法向量 (3,)。None 表示保持不变。
        """
        self.p_hit = p_hit.copy()
        self.v_hit = v_hit.copy()
        if n_des is not None:
            self.n_des = n_des.copy()

    def update_weights(self, Q_p_scale: float = 1.0, Q_v_scale: float = 1.0) -> None:
        """缩放位置/速度权重（MPC far/near 阶段调度）。

        实现 WeightUpdatable Protocol。基于构造时的基准权重缩放，
        保证可逆：scale=1.0 恢复基准。

        Args:
            Q_p_scale: 位置权重缩放因子。
            Q_v_scale: 速度权重缩放因子。
        """
        self.Q_p = self._Q_p_base * Q_p_scale
        self.Q_v = self._Q_v_base * Q_v_scale


# ── 可选惩罚项（旧脚本/实验用，V12 生产路径未启用）──


class BodyAvoidanceTerm:
    """身体碰撞规避代价 — 将躯干建模为竖直圆柱体，惩罚臂关键点进入半径内。

    移植自 HittingCost._add_body_avoidance_cost (cost.py:801-824)
    和 _add_body_avoidance_derivatives (cost.py:825-864)。

    needs_fk = True（需 body_pos_by_id，FKContext 需扩展或直接传 env）。
    """

    needs_fk = True

    def __init__(
        self,
        center_xy: np.ndarray,
        radius: float,
        Q_body: float,
        body_names: list[str],
        *,
        NX: int = 12,
        NQ: int = 6,
    ) -> None:
        """初始化身体规避项。

        Args:
            center_xy: 圆柱体中心 (2,)，XY 平面。
            radius: 圆柱体半径（m）。
            Q_body: 规避代价权重。
            body_names: 需检测的 body 名称列表。
            NX: 状态维度（keyword-only 占位，实现时使用）。
            NQ: 关节维度（keyword-only 占位，实现时使用）。
        """
        # TODO: 移植 _init_body_avoidance_ids + _add_body_avoidance_cost/derivatives
        # 注意：此项需要 env.get_body_pos_by_id，FKContext 需扩展
        raise NotImplementedError("BodyAvoidanceTerm — Phase 4 迁移旧脚本时实现")


class JointLimitTerm:
    """关节角度安全范围软惩罚 l = ½·Q·Σ hinge(q_j, lo_j, hi_j)。

    移植自 HittingCost.running_cost 的 joint_limits 分支 (cost.py:552-560)
    及 _running_cost_derivatives 的 joint_limits 分支 (cost.py:714-726)。

    hinge 形式（单侧二次惩罚）：
        超下界贡献 = ½·Q·max(0, lo - q_j)²
        超上界贡献 = ½·Q·max(0, q_j - hi)²

    needs_fk = False（纯关节空间，从状态 x[:NQ] 读取 q）。
    实现 RunningCost Protocol。
    """

    needs_fk = False

    #: 报告声明：权重单位与分段精确求导方法。
    units = "joint_limit_weight"
    gradient_method = "analytic"
    hessian_method = "analytic"

    @property
    def weight_values(self) -> tuple[float, ...]:
        """当前有效关节限位权重（单标量）。"""
        return (float(self._Q),)

    @property
    def weight_shape(self) -> tuple[int, ...]:
        """关节限位权重的声明形状。"""
        return (1,)

    @property
    def effective_definition(self) -> object:
        """实际生效定义：权重、逐关节上下界（无边为 None）、hinge 形式。"""
        bounded_lower = tuple(bool(flag) for flag in self._active_lo.ravel())
        bounded_upper = tuple(bool(flag) for flag in self._active_hi.ravel())
        return freeze_json_mapping(
            {
                "kind": "quadratic_joint_limit_hinge",
                "cost_function": (
                    "0.5*weight*sum_j [max(0, lower_j - q_j)^2 + "
                    "max(0, q_j - upper_j)^2]"
                ),
                "weight": float(self._Q),
                "lower_bounds": _finite_or_none(self._lo),
                "upper_bounds": _finite_or_none(self._hi),
                "bounded_lower": bounded_lower,
                "bounded_upper": bounded_upper,
                "hinge_definition": (
                    "无界侧记 None 且不参与计值；仅超界关节产生二次惩罚"
                ),
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
            },
            name="JointLimitTerm.effective_definition",
        )

    def __init__(
        self,
        joint_limits: dict[int, tuple[float | None, float | None]],
        Q_joint_limit: float = 100000.0,
        *,
        NQ: int = 6,
        NX: int = 12,
    ) -> None:
        """初始化关节限位项。

        Args:
            joint_limits: {关节索引: (下界, 上界)}，None 表示该侧无边。
            Q_joint_limit: 限位惩罚权重。
            NQ: 关节维度（keyword-only；缺省 6 为 RM65 兼容值）。
            NX: 状态维度（keyword-only；缺省 12 为 RM65 兼容值）。
        """
        self._Q = Q_joint_limit
        self._NQ = NQ
        # 预计算向量化数组：将 dict 展开为 (NQ,) 数组
        # None 边界替换为 ±inf 使 max(0, ...) 自然为零
        self._lo = np.full(NQ, -np.inf)
        self._hi = np.full(NQ, np.inf)
        self._active_lo = np.zeros(NQ, dtype=bool)
        self._active_hi = np.zeros(NQ, dtype=bool)
        for j, (lo, hi) in joint_limits.items():
            if lo is not None:
                self._lo[j] = lo
                self._active_lo[j] = True
            if hi is not None:
                self._hi[j] = hi
                self._active_hi[j] = True
        # Flyweight：预分配导数容器
        self._derivs = RunningDerivatives(
            l_x=np.zeros(NX),
            l_xx=np.zeros((NX, NX)),
        )

    def running_cost(self, x, u, k, fk) -> float:
        """计算关节限位代价。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量（本项不使用，保持接口一致）。
            k: 当前时间步索引（本项不使用）。
            fk: 末端 FK 上下文（本项不使用）。

        Returns:
            关节超限代价值。
        """
        q = x[:self._NQ]
        excess_lo = np.maximum(0.0, self._lo - q) * self._active_lo
        excess_hi = np.maximum(0.0, q - self._hi) * self._active_hi
        return 0.5 * self._Q * float(excess_lo @ excess_lo + excess_hi @ excess_hi)

    def running_derivatives(self, x, u, k, fk) -> RunningDerivatives:
        """计算关节限位导数。原地更新预分配容器，返回持久引用。

        超下界时：l_x[j] = -Q·margin，l_xx[j,j] = Q（margin = lo - q_j > 0）。
        超上界时：l_x[j] = +Q·margin，l_xx[j,j] = Q（margin = q_j - hi > 0）。

        Args:
            x: 臂状态 [q(NQ), qdot(NQ)]，形状 (NX,)。
            u: 控制量（本项不使用）。
            k: 当前时间步索引（本项不使用）。
            fk: 末端 FK 上下文（本项不使用）。

        Returns:
            RunningDerivatives，l_u/l_uu 为 None（不依赖控制）。
        """
        assert self._derivs.l_x is not None
        assert self._derivs.l_xx is not None
        self._derivs.l_x.fill(0)
        self._derivs.l_xx.fill(0)
        q = x[:self._NQ]
        # 下界违反: margin > 0 时 l_x = -Q·margin, l_xx = Q
        excess_lo = np.maximum(0.0, self._lo - q) * self._active_lo
        mask_lo = excess_lo > 0
        if np.any(mask_lo):
            self._derivs.l_x[:self._NQ] -= np.where(mask_lo, self._Q * excess_lo, 0.0)
            diag_idx = np.where(mask_lo)[0]
            self._derivs.l_xx[diag_idx, diag_idx] = self._Q
        # 上界违反: margin > 0 时 l_x = +Q·margin, l_xx = Q
        excess_hi = np.maximum(0.0, q - self._hi) * self._active_hi
        mask_hi = excess_hi > 0
        if np.any(mask_hi):
            self._derivs.l_x[:self._NQ] += np.where(mask_hi, self._Q * excess_hi, 0.0)
            diag_idx = np.where(mask_hi)[0]
            self._derivs.l_xx[diag_idx, diag_idx] = self._Q
        return self._derivs


class XWallTerm:
    """X 平面墙约束 — 右臂 body 的 X 坐标必须 ≤ limit_x。

    移植自 HittingCost._add_x_limit_cost (cost.py:875-893)
    和 _add_x_limit_derivatives (cost.py:894-925)。

    needs_fk = True（需 body X 坐标）。
    """

    needs_fk = True

    def __init__(
        self,
        limit_x: float,
        Q_x: float,
        body_names: list[str],
        *,
        NX: int = 12,
        NQ: int = 6,
    ) -> None:
        """初始化 X 平面墙约束项。

        Args:
            limit_x: X 坐标上界（m），右臂 body 的 X 不得超过此值。
            Q_x: 越墙惩罚权重。
            body_names: 需检测的 body 名称列表。
            NX: 状态维度（keyword-only 占位，实现时使用）。
            NQ: 关节维度（keyword-only 占位，实现时使用）。
        """
        # TODO: 移植 _init_x_limit_ids + _add_x_limit_cost/derivatives
        raise NotImplementedError("XWallTerm — Phase 4 迁移旧脚本时实现")
