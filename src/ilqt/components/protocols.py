"""管线组件接口协议 — 仿真/真机组件的共同接口。

所有组件通过 Protocol 解耦，EpisodeRunner 依赖 Protocol 不依赖具体类。
组合优于继承：不同实现可以自由替换。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    # 仅类型检查期导入，避免运行期循环依赖。
    from src.ilqt.cost import FKContext, RunningDerivatives, TerminalDerivatives
    from src.perception.types import BallEstimate


@runtime_checkable
class PerceptionComponent(Protocol):
    """感知组件接口 — 采样接纳与只读查询分离。

    ``observe`` 只在物理步边界调用一次，负责把当前样本交给感知链（是否
    接纳由实现按观测频率/样本身份决定）；``get_ball_estimate`` 是纯查询，
    把已有后验投影到目标时刻，不重复融合、不改写采样基准。
    """

    def observe(self, step: int, *, now: float) -> None:
        """在物理步边界接纳一次球观测。

        Args:
            step: 当前物理步数。
            now: 当前物理时刻（s），作为该样本的观测时刻。
        """
        ...

    def get_ball_estimate(
        self, step: int, *, state_at: float
    ) -> BallEstimate | None:
        """只读查询目标物理时刻的球估计。

        Args:
            step: 当前物理步数。
            state_at: 目标物理时刻（s）。

        Returns:
            球估计快照；未就绪时返回 ``None``（原因见实现的 ``unavailable_reason``）。
        """
        ...

    def reset(self) -> None:
        """重置感知链状态（新 episode 时调用）。"""
        ...


@runtime_checkable
class ExecutorComponent(Protocol):
    """执行组件接口 — 执行控制指令、提供臂状态和指标。"""

    def get_arm_state(self) -> NDArray[np.floating]:
        """读取当前臂状态 [q(n), qdot(n)]，弧度，形状 (2n,)。

        n 为臂关节数（RM65=6 → (12,)；R1D=7 → (14,)），维度由
        注入的环境决定，组件不得假设固定宽度。
        """
        ...

    def execute(self, u_cmd: NDArray[np.floating]) -> None:
        """执行控制指令（力矩或 q_desired），形状 (n,)。"""
        ...

    def get_metrics(self) -> dict:
        """返回汇总指标（碰撞检测、history、安全统计等）。"""
        ...


@runtime_checkable
class TimedExecutorComponent(ExecutorComponent, Protocol):
    """timed 回合扩展执行器接口 — 无计划物理步与保持/制动控制入口。

    旧执行器不必实现这些方法；只有显式 timing 实验模式的回合编排
    （``EpisodeRunner.run_timed``）会把执行器视为该扩展接口使用。

    本接口同时声明执行侧观察相位与只读事实：编排层只发“进入哪个相位”的
    窄指令、只读执行端给出的事实，不再通过执行环境私有属性寻找观察器。
    相位入口在无观察器环境中安全 no-op；事实查询返回已知标量的新字典，
    不采样、不 finalize、不缓存。
    """

    def execute_unplanned(
        self,
        u_cmd: NDArray[np.floating],
        *,
        control_source: str,
        physical_step: int,
    ) -> None:
        """执行一个无计划（等待/停止/失败）物理步并记录真实接触事实。"""
        ...

    def wait_hold_control(
        self,
        arm_state: NDArray[np.floating],
        *,
        q_hold: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """返回等待相位固定入口 q_hold 的原始控制（未裁剪前）。"""
        ...

    def stop_braking_control(
        self, arm_state: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """返回既有制动控制律（含重力前馈与原始控制盒裁剪）。"""
        ...

    def begin_execution_phase(self, *, timed_serving: bool = False) -> None:
        """声明进入执行观察相位（幂等、只向前；无观察器时 no-op）。

        ``timed_serving`` 仅供 timed 路径按其既有顺序尝试
        ``first_plan_flight → execution``；普通路径只从初始相位前进到
        ``execution``，已处执行之后不回退、不重复声明。
        """
        ...

    def begin_recovery_phase(self) -> bool:
        """声明进入恢复观察相位（必要时先经 ``execution``）。

        Returns:
            本次调用是否真正向前推进了观察相位；无观察器或已处
            ``recovery`` 时返回 ``False``。
        """
        ...

    def get_observation_facts(self) -> dict[str, bool]:
        """只读当下已知观测事实的独立标量副本（未知键省略）。

        仅在观察器已挂接时返回 ``sampling_complete`` /
        ``initial_forbidden_contact`` 的已知值；不推进物理、不采样、
        不调用 ``finalize``、不缓存结果，调用方修改返回值不影响观察器。
        """
        ...


@runtime_checkable
class SafetyComponent(Protocol):
    """安全组件接口 — 安全滤波。

    实现可以:
    - 仅做基础检查（无预测）：BasicSafetyFilter
    - 做预测性检查（需 RobotEnv）：PredictiveSafetyFilter
    """

    def filter(
        self, u_cmd: NDArray[np.floating], arm_state: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], bool]:
        """安全滤波 → (safe_u, is_safe)。"""
        ...


# ── 仿真执行环境协议（Task 3.9：SimComponent 按协议而非 RM65 类型消费）──


@runtime_checkable
class SimExecutionEnv(Protocol):
    """仿真执行环境接口 — SimComponent 消费的最小成员集合。

    RM65Env（旧 RM65 路径）与 ProfileSimEnv（R1D 路径，阶段 3 · 3.4）
    共同满足本协议；SimComponent 依赖本协议而非具体环境类型，
    执行/诊断逻辑对臂维数 n（6 或 7）通用。

    成员语义：
      - ``NQ``/``NU``：主动臂关节数/执行器数（实例属性或 property）；
      - ``dt``：物理步长（秒）；
      - ``model``/``data``：MuJoCo 模型与 live 数据（接触判定读
        ``data.ncon``/``data.contact``，geom 查询走 ``model``）；
      - ``control_range``：(n,2) 执行器控制范围副本（X 墙推回/
        保持控制的力矩裁剪用它，不假设执行器占据地址前缀）；
      - ``step_full(u)``：前进一步返回 (arm_state, ball_pos, ball_vel)；
      - ``set_arm_collision(enabled)``：碰撞窗口（RM65=臂 geom 掩码；
        ProfileSimEnv=仅球—拍 pair_margin 通道，机身保护常开）；
      - 球读写：``get_ball_pos``/``get_ball_vel``/``set_ball_vel``；
      - 末端查询：``get_ee_pos``/``get_ee_vel``/``get_ee_normal``/
        ``get_racket_face_speed``（主动命中拍速阈值判定）。
    """

    @property
    def NQ(self) -> int:
        """主动臂关节数 n。"""
        ...

    @property
    def NU(self) -> int:
        """执行器数 n。"""
        ...

    @property
    def dt(self) -> float:
        """物理步长（秒）。"""
        ...

    @property
    def model(self) -> Any:
        """MuJoCo MjModel（geom 查询与接触判定用）。"""
        ...

    @property
    def data(self) -> Any:
        """MuJoCo MjData（live 状态与接触数组）。"""
        ...

    @property
    def control_range(self) -> NDArray[np.floating]:
        """(n,2) 执行器控制范围副本。"""
        ...

    def get_arm_state(self) -> NDArray[np.floating]:
        """读取臂状态 (2n,)。"""
        ...

    def update_kinematics(self) -> None:
        """轻量运动学刷新。"""
        ...

    def step_full(
        self, u: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
        """前进一步 → (arm_state, ball_pos, ball_vel)。"""
        ...

    def set_arm_collision(self, enabled: bool) -> None:
        """碰撞窗口开关（语义见类 docstring）。"""
        ...

    def get_ball_pos(self) -> NDArray[np.floating]:
        """物理球位置 (3,)。"""
        ...

    def get_ball_vel(self) -> NDArray[np.floating]:
        """物理球线速度 (3,)。"""
        ...

    def set_ball_vel(self, vel: NDArray[np.floating]) -> None:
        """写入物理球速度（反弹）。"""
        ...

    def get_ee_pos(self) -> NDArray[np.floating]:
        """末端（拍面中心）位置 (3,)。"""
        ...

    def get_ee_vel(self) -> NDArray[np.floating]:
        """末端线速度 (3,)。"""
        ...

    def get_ee_normal(self) -> NDArray[np.floating]:
        """拍面法向 (3,)。"""
        ...

    def get_racket_face_speed(self) -> float:
        """拍面中心线速度标量 [m/s]。"""
        ...


# ── 代价模块协议 ──
# 拆分 Running + Terminal 匹配最优控制理论 J = Σ l_k(x,u) + l_N(x)。
# 13 个惩罚项无一跨界（全部纯运行或纯终端），证明拆分是自然的。


@runtime_checkable
class RunningCost(Protocol):
    """运行代价模块接口 — solver 调用此接口（CompositeCost 实现）。

    注意：独立惩罚项（ControlEffortTerm 等）的签名多一个 fk 参数
    （running_cost(self, x, u, k, fk)），不直接满足此 Protocol。
    CompositeCost 适配两层接口：solver 调 3-arg，内部委托 4-arg 给各惩罚项。

    数学含义：运行代价 l_k(x, u)，依赖状态和控制。
    导数返回 5 元组 (l_x, l_u, l_xx, l_ux, l_uu)。
    """

    def running_cost(
        self, x: NDArray[np.floating], u: NDArray[np.floating], k: int | None = None
    ) -> float:
        """计算运行代价 l(x, u, k)。

        Args:
            x: 臂状态 [q(6), qdot(6)]，形状 (12,)。
            u: 控制量，形状 (6,)。
            k: 当前时间步索引。None 表示无时间依赖。

        Returns:
            运行代价值。
        """
        ...

    def running_derivatives(
        self, x: NDArray[np.floating], u: NDArray[np.floating], k: int | None = None
    ) -> tuple[NDArray[np.floating], ...]:
        """计算运行代价导数 (l_x, l_u, l_xx, l_ux, l_uu)。

        Returns:
            5 元组，形状分别为 (NX,), (NU,), (NX,NX), (NU,NX), (NU,NU)。
        """
        ...


@runtime_checkable
class TerminalCost(Protocol):
    """终端代价模块接口 — solver 调用此接口（CompositeCost 实现）。

    注意：独立惩罚项签名多一个 fk 参数（terminal_cost(self, x, fk)），
    由 CompositeCost 适配。此 Protocol 描述 solver-facing 接口。

    数学含义：终端代价 l_N(x)，仅依赖状态（终端步无控制量）。
    导数返回 2 元组 (l_x, l_xx)。
    """

    def terminal_cost(self, x: NDArray[np.floating]) -> float:
        """计算终端代价 l_N(x)。

        Args:
            x: 臂状态，形状 (12,)。

        Returns:
            终端代价值。
        """
        ...

    def terminal_derivatives(
        self, x: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """计算终端代价导数 (l_x, l_xx)。

        Returns:
            2 元组，形状 (NX,), (NX,NX)。
        """
        ...


@runtime_checkable
class RunningTerm(Protocol):
    """项级运行代价接口（四参数：多一个共享 FK 上下文）。

    ``CompositeCost`` 负责把 solver-facing 的三参数 :class:`RunningCost`
    适配到本接口；具体惩罚项按步接收同一 ``FKContext``，避免重复
    ``mj_forward``。本接口与 :class:`TerminalTerm` 是项级组合接口，
    不同于 ``objectives.types.LocalCost`` 的求解器三参数纯局部接口。

    属性:
        needs_fk: 该项是否需要末端 FK 上下文（False 表示纯关节空间项）。
    """

    needs_fk: bool

    def running_cost(
        self,
        x: NDArray[np.floating],
        u: NDArray[np.floating],
        k: int | None,
        fk: FKContext,
    ) -> float:
        """计算第 k 步该项运行代价。"""
        ...

    def running_derivatives(
        self,
        x: NDArray[np.floating],
        u: NDArray[np.floating],
        k: int | None,
        fk: FKContext,
    ) -> RunningDerivatives:
        """返回该项运行导数贡献（Flyweight 容器，可能含 None 字段）。"""
        ...


@runtime_checkable
class TerminalTerm(Protocol):
    """项级终端代价接口（两参数：多一个共享 FK 上下文）。

    属性:
        needs_fk: 该项是否需要末端 FK 上下文。
    """

    needs_fk: bool

    def terminal_cost(self, x: NDArray[np.floating], fk: FKContext) -> float:
        """计算终端步该项代价。"""
        ...

    def terminal_derivatives(
        self, x: NDArray[np.floating], fk: FKContext
    ) -> TerminalDerivatives:
        """返回该项终端导数贡献 (l_x, l_xx)。"""
        ...


@runtime_checkable
class SmoothnessMixin(Protocol):
    """需要上一帧控制量的惩罚项接口。

    仅 SmoothnessTerm（Q_du 控制变化率项）需要此接口。
    solver 用 isinstance(cost, SmoothnessMixin) 替代 hasattr 守卫。
    """

    def set_u_prev(self, u_prev: NDArray[np.floating]) -> None:
        """设置上一帧控制量 u_{k-1}，用于计算 Δu = u_k - u_{k-1}。"""
        ...


# ── MPC 动态更新协议（CompositeCost 委托用）──


@runtime_checkable
class TargetUpdatable(Protocol):
    """终端目标可更新的代价项（TerminalHitTerm 实现）。"""

    def update_target(
        self,
        p_hit: NDArray[np.floating],
        v_hit: NDArray[np.floating],
        n_des: NDArray[np.floating] | None = None,
    ) -> None: ...


@runtime_checkable
class WeightUpdatable(Protocol):
    """权重可缩放的代价项（TerminalHitTerm 实现，MPC far/near 阶段调度）。"""

    def update_weights(self, Q_p_scale: float = 1.0, Q_v_scale: float = 1.0) -> None: ...


@runtime_checkable
class RScheduleUpdatable(Protocol):
    """R 调度可更新的代价项（ControlEffortTerm 实现，R 退火）。"""

    def set_R_schedule(self, R_schedule: NDArray[np.floating] | None) -> None: ...


# ── 活跃代码路径动态更新协议（R3 修复追加）──


@runtime_checkable
class SmoothnessScaleUpdatable(Protocol):
    """平滑度缩放动态更新接口（SmoothnessTerm 实现）。

    活跃调用点：replan_core.py:336 生产路径（分阶段平滑度调度）。
    注意：TubeHittingCostWrapper 未委托此方法，Tube 模式下 hasattr 跳过（已有行为）。
    """

    def set_smoothness_scale(
        self, qdot_scale: float, qddot_scale: float, du_scale: float,
    ) -> None: ...


# ── B3/T8：执行调用证据窄协议（EpisodeRunner 唯一 execute 入口）──


@runtime_checkable
class ExecutionCallEvidence(Protocol):
    """执行调用证据接收者（窄接口）。

    仅声明 ``EpisodeRunner`` 在唯一 ``execute`` 调用点所需的最小写入面，
    使通用编排器不依赖具体记录实现（``src.ilqt.objectives.reporting`` 的
    ``ObjectiveEvidenceRecorder`` 满足本协议，并额外提供 ``record_consumed``）。

    语义边界：

    * ``begin_execute`` 在调用 ``execute`` 之前登记一次调用并分配 id；
    * ``complete_execute`` 只表示 ``execute`` 已完整返回，不表示物理步一定
      产生、更不等价于实际执行力矩；
    * ``fail_execute`` 只表示 ``execute`` 自身抛出了异常；``execute`` 之后的
      hook/停止判定异常不属于 raised（物理结果未知由实现侧语义承载）。
    """

    def begin_execute(self, record: Mapping[str, object]) -> int:
        """登记一次即将发起的 execute 调用，返回本次调用 id。"""
        ...

    def complete_execute(self, call_id: int) -> None:
        """标记 ``call_id`` 对应调用已完整返回。"""
        ...

    def fail_execute(
        self, call_id: int, error_type: str, error_message: str,
    ) -> None:
        """标记 ``call_id`` 对应调用自身抛出异常（物理结果未知）。"""
        ...
