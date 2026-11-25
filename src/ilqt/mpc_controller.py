"""MPC 规划控制器 — 可组合的规划模块。

封装完整规划生命周期：
击球点搜索 → refine 后过滤 → Tube 构建 → iLQR 求解 → 阶段调度 → 随挥目标计算。

不含：球感知、物理步进、碰撞检测、可视化。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, TYPE_CHECKING

import numpy as np

from src.ilqt.async_replanner import AsyncReplanner, PlanRequest
from src.ilqt.mpc_helpers import _is_bound_env, validate_workspace_against_model
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.replan_core import do_replan
from src.ilqt.strategies.direction import DirectionPolicy, ReflectDirection
from src.ilqt.strategies.follow_through import (
    FollowContext,
    FollowThroughPolicy,
    PlannedFollowThrough,
)
from src.ilqt.strategies.hit_point_refiner import (
    HitPointRefiner,
    HybridRefiner,
)
from src.ilqt.strategies.phase_schedule import DefaultPhaseSchedule, PhaseSchedule
from src.ilqt.strategies.replan_mode import (
    AsyncReplanMode,
    ReplanMode,
    SyncReplanMode,
)
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import build_solver
from src.ilqt.tube_types import ReplanState, TubeConfig
from src.ilqt.strategy_config import StrategyConfig

if TYPE_CHECKING:
    # 仅类型标注：绑定环境（R1D 规划副本）作为 MPCController 的 env
    from src.sim.bound_robot_env import BoundRobotEnv
    from src.ilqt.robot_env_protocol import RobotEnv

logger = logging.getLogger(__name__)


@dataclass
class MPCConfig:
    """MPC 控制器配置 — 控制规划行为，可版本化。"""

    # ── 版本与模式 ──
    version: str = "v11"
    is_position_mode: bool = False
    ablation_mode: str = "full"           # full / tube_only / softmin_only / none

    # ── 时间参数 ──
    dt: float = 0.005
    total_horizon: int = 250
    fixed_horizon: int = 120
    replan_interval: int = 20

    # ── 迭代参数 ──
    max_iter_per_plan: int = 10
    first_plan_iters: int = 30
    near_plan_iters: int = 5
    near_threshold: int = 80

    # ── 代价参数 ──
    Q_p_scale_far: float = 5.0
    Q_v_scale_far: float = 3.0
    Q_p_scale_near: float = 8.0
    Q_v_scale_near: float = 120.0
    R: float = 0.0001
    normal_weight: float = 500000.0
    racket_speed: float = 1.8
    target_speed: float = 1.8
    Q_tcp_soft: float = 0.0
    Q_qdot_limit: float = 0.0

    # ── 软惩罚阈值比例（相对于硬限位的百分比）──
    tcp_soft_ratio: float = 0.8          # TcpSoftTerm 阈值 = ratio × max_tcp_speed
    qdot_limit_ratio: float = 0.8        # QdotLimitTerm 阈值 = ratio × qdot_max

    # ── Tube 参数 ──
    tube_cfg: TubeConfig = field(default_factory=TubeConfig)
    softmin_beta: float = 5.0

    # ── 随挥参数 ──
    follow_through_length: float = 0.0
    follow_through_steps: int = 0
    follow_through_v_terminal: float = 0.3
    follow_trigger: str = "planned"       # planned / contact
    no_follow_through: bool = False

    # ── 后摆参数 ──
    use_backswing: bool = False
    backswing_offset: float = 0.6
    backswing_ratio: float = 0.35

    # ── 几何参数 ──
    shoulder_pos: np.ndarray = field(
        default_factory=lambda: np.array([-0.1, -0.22693, 1.302645])
    )
    workspace_radius: float = 0.90

    # ── 扰动参数（实验用）──
    time_perturb_s: float = 0.0
    space_perturb_m: float = 0.0
    perturb_alpha_min: float = 0.0
    # 空间扰动注入口径：
    #   "hitpoint"（默认，历史口径）= 只偏移单点目标 p_hit；
    #   "ballstate"（chat9 审稿建议）= 偏移喂给规划器的球状态估计，
    #   使单点目标、候选集合、走廊轴、warm start 同源于一份有偏预测。
    spatial_perturb_target: str = "hitpoint"
    # 统一观测扰动（chat12 审稿 C2）：ballstate 口径下进一步让到达时刻预测
    # 与可达性门限也消费同一份受扰球态 —— 所有规划模块共用同一观测，
    # 端到端的预测偏差实验（而非"目标几何有偏、时序通道无偏"的解耦口径）。
    shared_input_full: bool = False

    # ── R 退火 ──
    use_r_decay: bool = False
    r_decay_ratio: float = 0.40

    # ── joint5 固定 ──
    fix_joint5_angle: float | None = None
    normal_flip: bool = False

    # ── 阶段权重 ──
    smooth_far: dict = field(
        default_factory=lambda: {"Q_qdot_mult": 0.01, "Q_qddot_mult": 0.01, "Q_du_mult": 0.1}
    )
    smooth_mid: dict = field(
        default_factory=lambda: {"Q_qdot_mult": 0.1, "Q_qddot_mult": 0.1, "Q_du_mult": 0.2}
    )
    smooth_near: dict = field(
        default_factory=lambda: {"Q_qdot_mult": 1.0, "Q_qddot_mult": 1.0, "Q_du_mult": 0.5}
    )

    # ── 代价基底（v12: 对齐 V11 base_cost_fn 的 Q_p/Q_v基底；None 表示走 do_replan 默认 eye(3)）──
    Q_p_base: np.ndarray | None = field(
        default_factory=lambda: np.array([100000.0, 100000.0, 100000.0])
    )
    Q_v_base: np.ndarray | None = field(
        default_factory=lambda: np.array([400.0, 400.0, 400.0])
    )
    Q_qdot_base: float = 0.001
    Q_qddot_base: float = 0.0005
    Q_du_base: float = 0.001

    # ── 远段阈值（V11 far_threshold：k_hit > 此值时用 JT 控制）──
    far_threshold: int = 50

    # ── 策略内部参数（原硬编码在策略类中）──
    follow_kp: float = 200.0             # 随挥 PD 比例增益
    follow_kd: float = 20.0              # 随挥 PD 微分增益
    hit_lock_threshold: int = 60         # 击球点防抖锁定步数
    hard_margin_deg: float = 2.0         # IK 硬裕度（度）
    warn_margin_deg: float = 5.0         # IK 警告裕度（度）
    j1_warn_margin_deg: float = 8.0      # 关节1 警告裕度（度）
    refiner_window_half: int = 15        # Refiner 搜索窗口半宽（步）

    # ── 多机器人（阶段 3 Task 3.8）──
    # task YAML cost_config 透传（3.6 键域：MPCConfig 字段名 + Q_p/Q_v
    # + tube 子字典）。do_replan 会把 Q_p/Q_v 提取为终端基准（乘 sigmoid
    # 调度 scale），其余键透传 build_production_cost。None = RM65 缺省路径。
    cost_config: Mapping[str, Any] | None = None
    # 求解器后端（3.5 build_solver backend 参数；R1D 传 env 后 auto 自动
    # 落 Python FD，显式 'cpp' 不兼容时报 ValueError）
    solver_backend: Literal["auto", "python", "cpp"] = "auto"
    # 求解器数值参数覆盖（3.5 build_solver config；缺省用求解器缺省值）
    solver_config: dict[str, Any] | None = None

    # ── 异步重规划 ──
    async_mode: bool = False

    # ── 工作空间中心（A-104/B-005）──
    # MPC 的工作空间校验 / refiner / tube 参考点。None → 回退 shoulder_pos
    # （RM65 旧语义，逐位不变）；R1D 由调用方显式传入 target_center，不再
    # 把工作空间中心塞进 shoulder_pos（后者恢复为真实肩点/模型派生值）。
    workspace_center: np.ndarray | None = None

    @property
    def effective_workspace_center(self) -> np.ndarray:
        """返回实际工作空间中心：显式提供时用它，否则回退 shoulder_pos。"""
        if self.workspace_center is not None:
            return np.asarray(self.workspace_center, dtype=np.float64)
        return np.asarray(self.shoulder_pos, dtype=np.float64)


@dataclass
class MPCStepResult:
    """MPC 一步输出结果。"""

    u_cmd: np.ndarray              # (NU,) 控制指令（力矩或 q_desired）；NU 由环境决定（R1D 7、RM65 6）
    phase: str                     # "far" / "mid" / "near" / "follow_through" / "done"
    k_hit: int                     # 距击球步数（剩余）
    ball_unreachable: bool = False # 球是否不可达
    replanned: bool = False        # 本步是否触发了重规划
    p_hit: np.ndarray | None = None       # (3,) 当前击球点
    n_des: np.ndarray | None = None       # (3,) 期望拍面法向量
    info: dict = field(default_factory=dict)  # 额外信息


def describe_solver_backend(solver: object) -> str:
    """按求解器实际实现返回 effective 后端标签。

    产物 ``v12_episode_v2`` 的 ``backend.effective`` 沿用既有约定：
    ``"cpp"`` = C++ 内核可用且实际生效；``"python-analytic"`` = Python
    解析线性化；``"python-fd"`` = Python 有限差分。

    Args:
        solver: ``build_solver`` 返回的求解器实例（C++ 包装类或
            ``ILQTSolver``）。

    Returns:
        后端标签（``"cpp"`` / ``"python-analytic"`` / ``"python-fd"``）。

    Raises:
        ValueError: 无法判定后端。不猜测、不静默归类为 Python，避免把
            未知实例记成错误事实。

    Note:
        ``src/cpp/solver_cpp.py`` 在扩展缺失时会退化为重导出 Python
        ``ILQTSolver``，其 ``__module__`` 仍是 ``src.ilqt.solver``；因此这里
        额外检查 ``_CPP_AVAILABLE``，避免把回退实例误报为 ``"cpp"``。
    """
    module = type(solver).__module__
    if module == "src.cpp.solver_cpp":
        from src.cpp import solver_cpp

        if not bool(getattr(solver_cpp, "_CPP_AVAILABLE", False)):
            raise ValueError(
                "求解器类型来自 src.cpp.solver_cpp，但 C++ 扩展实际不可用"
                "（该模块已退化为 Python 求解器重导出），不能记为 cpp"
            )
        return "cpp"
    use_analytical = getattr(solver, "use_analytical", None)
    if isinstance(use_analytical, (bool, np.bool_)):
        return "python-analytic" if bool(use_analytical) else "python-fd"
    raise ValueError(
        "无法判定求解器 effective 后端：缺少 use_analytical 且不是 C++ "
        f"包装类（{module}.{type(solver).__name__}）"
    )


class MPCController:
    """MPC 规划控制器 — 可组合的规划模块。

    封装完整规划生命周期：
    击球点搜索 → refine 后过滤 → Tube 构建 → iLQR 求解 → 阶段调度 → 随挥目标计算。

    不包含：球感知、物理步进、碰撞检测、可视化。

    设计要点：
    - 同步/异步统一调用 ``do_replan``（消除 V11 中 ~325 行同步路径重复）
    - refine_hit_point 从 V11 嵌套闭包提取为实例方法，闭包变量变实例属性
    - 随挥触发和控制计算在 ``step()`` 内部完成
    """

    def __init__(
        self,
        env: "PlanningEnv | BoundRobotEnv",
        config: MPCConfig,
        robot_limits: RobotLimits,
        strategies: "StrategyConfig | None" = None,
        *,
        planning_env_factory: "Callable[[], RobotEnv] | None" = None,
    ) -> None:
        """初始化 solver/limits/replanner/state 构建。

        Args:
            env: 规划环境（RM65：PlanningEnv/RM65Env；R1D：绑定环境族
                ProfilePlanningEnv），用于规划计算。绑定环境触发 R1D 分派：
                build_solver env 注入（Python FD）、工作空间对模型校验。
            config: MPC 配置（控制规划行为）。
            robot_limits: 关节限位 + 安全滤波器（必传）。调用方负责构建，
                仿真通常用 ``build_robot_limits(env, RealRobotConfig())``，
                研究对比可传入自定义限位。
            strategies: 可选策略注入容器。None → 全部使用 MPCConfig 驱动的默认实现。
            planning_env_factory: 可选规划环境工厂。None 时保持 T0 行为：
                RM65 用 ``type(env)(model_path, dt=...)`` 延迟构造独立 env_plan；
                绑定环境（R1D）不允许异步。提供时（R1D 异步唯一合法路径）
                每个 AsyncReplanner 通过它构建独立规划环境实例（独立 MjData），
                后台线程独占该环境与独立 solver，不与执行环境共享状态。

        Raises:
            ValueError: 绑定环境 + async_mode=True 且未提供
                ``planning_env_factory``（不静默改同步），或工作空间中心/半径
                对模型校验失败。
        """
        self._env = env
        self._config = config
        self._NU: int = env.NU
        self._NQ: int = env.NQ
        # 绑定环境（BoundRobotEnv 族，R1D 路径）：策略/后端/校验按
        # Task 3.8 决定分派；RM65（PlanningEnv/RM65Env）保持原路径原行为
        self._is_bound_env: bool = _is_bound_env(env)
        # 规划环境工厂：None → T0 语义；提供 → R1D 独立规划环境注入
        self._planning_env_factory = planning_env_factory

        # ── R1D：工作空间中心/半径显式来自当前侧配置并对模型校验 ──
        # （中心 IK 可达 + 限位内；不能读 RM65 SHOULDER_POS/WORKSPACE_RADIUS）
        if self._is_bound_env:
            validate_workspace_against_model(
                env,
                np.asarray(config.effective_workspace_center, dtype=np.float64),
                float(config.workspace_radius),
                robot_limits=robot_limits,
            )

        # ── R1D 异步重规划：仅在注入独立规划环境工厂时开放 ──
        # 绑定环境无法按 RM65 构造签名延迟构造 env_plan；调用方未提供工厂时
        # 明确拒绝（不静默改同步），提供工厂后由 AsyncReplanner 独占规划环境。
        if self._is_bound_env and config.async_mode and planning_env_factory is None:
            raise ValueError(
                "R1D（绑定环境）异步重规划需要独立的规划环境工厂："
                "请传入 planning_env_factory（返回独立规划环境实例），"
                "或设 async_mode=False。不静默改为同步。"
            )

        # ── RobotLimits（调用方注入，依赖方向不再反转到 src.real）──
        self._robot_limits = robot_limits
        # Task 3.8: env 注入 build_solver —— R1D（非 C++ 兼容）自动落
        # Python FD；RM65（兼容环境）行为与旧 build_solver() 零参一致
        self._solver: Any = build_solver(
            env=env, backend=config.solver_backend, config=config.solver_config,
        )
        # 后台线程独占求解器：工厂路径再建一个独立实例（不共享状态），
        # 非工厂路径保持 T0 行为（同一实例）。
        self._replan_solver: Any = (
            build_solver(
                env=env, backend=config.solver_backend, config=config.solver_config,
            )
            if planning_env_factory is not None
            else self._solver
        )

        # ── AsyncReplanner（独立 env_plan；config/robot_limits/solver 静态注入）──
        # 未注入工厂的绑定环境（R1D）不构造 AsyncReplanner：同步路径直接
        # 以 env 为 env_plan（规划副本本就无球/无私 scratch 副作用）。
        if self._is_bound_env and planning_env_factory is None:
            self._replanner: AsyncReplanner | None = None
        else:
            model_path = (
                None
                if planning_env_factory is not None
                else Path(__file__).resolve().parent.parent
                / "robot"
                / "rm65_model.xml"
            )
            self._replanner = AsyncReplanner(
                env, do_replan, config, robot_limits, self._replan_solver,
                state=None, model_path=model_path,
                planning_env_factory=planning_env_factory,
            )
        self._replan_state: ReplanState | None = None

        # ── 规划状态变量（V11 行 1047-1067）──
        self._step_count: int = 0
        self._U_buffer: np.ndarray = np.zeros((0, self._NU))
        self._buffer_idx: int = 0
        self._k_hit: int = 0
        self._p_hit: np.ndarray = np.zeros(3)
        self._v_ball_hit: np.ndarray = np.zeros(3)
        self._n_des: np.ndarray = np.zeros(3)
        self._d_hat: np.ndarray = np.zeros(3)
        self._v_hit_desired: np.ndarray = np.zeros(3)
        self._d_follow: np.ndarray = np.zeros(3)
        self._U_prev: np.ndarray = np.zeros((0, self._NU))
        self._x_current: np.ndarray = np.zeros(env.NX)

        # ── 随挥状态（V11 行 1054-1061）──
        self._ball_was_hit: bool = False

        # ── 结束标志 ──
        self._ball_unreachable: bool = False
        self._done: bool = False

        # ── 异步状态 ──
        self._mpc_horizon: int = config.total_horizon

        # ── 规划生命周期/异步应用状态（B4 S10-S12）──
        # 可见终止事实：规划线程异常（outcome="error"）或同步规划异常时置位，
        # 由只读属性 planning_failed/planning_error 暴露给产物层（A3 消费）。
        self._planning_failed: bool = False
        self._planning_error: str | None = None
        # 最近一次规划的 outcome（ok/degraded/unreachable/error；遥测/日志用）
        self._last_plan_outcome: str = "ok"
        # 异步结果应用：真实前缀长度、短前缀提前重规划标志、已应用代际
        self._async_prefix_len: int = 0
        self._async_short_prefix: bool = False
        self._last_applied_generation: int = 0
        # refiner 建议（B-007：只读遥测，不参与控制事实）
        self._refine_suggestion: Any | None = None

        # ── 策略（A4/A1/A2 提取 — 支持外部注入）──
        strat = strategies  # 别名缩短
        self._phase_schedule: PhaseSchedule = (
            strat.phase_schedule if strat and strat.phase_schedule
            else DefaultPhaseSchedule(
                far_threshold=config.far_threshold,
                near_threshold=config.near_threshold,
            )
        )
        self._direction_policy: DirectionPolicy = (
            strat.direction_policy if strat and strat.direction_policy
            else ReflectDirection(target_speed=config.target_speed)
        )
        follow_steps = 0 if config.no_follow_through else config.follow_through_steps
        self._follow_through: FollowThroughPolicy = (
            strat.follow_through if strat and strat.follow_through
            else PlannedFollowThrough(
                follow_through_steps=follow_steps,
                follow_trigger=config.follow_trigger,
                dt=config.dt,
                is_position_mode=config.is_position_mode,
                NQ=self._NQ,
                NU=self._NU,
                kp=config.follow_kp,
                kd=config.follow_kd,
            )
        )
        self._refiner: HitPointRefiner = (
            strat.hit_point_refiner if strat and strat.hit_point_refiner
            else HybridRefiner(
                # A-104：refiner 的“肩点”参数实为工作空间参考点，用有效中心
                shoulder_pos=config.effective_workspace_center,
                workspace_radius=config.workspace_radius,
                hit_lock_threshold=config.hit_lock_threshold,
                hard_margin_deg=config.hard_margin_deg,
                warn_margin_deg=config.warn_margin_deg,
                j1_warn_margin_deg=config.j1_warn_margin_deg,
                window_half_steps=config.refiner_window_half,
            )
        )

        # ── 重规划模式（A3 提取：同步/异步统一）──
        self._replan_mode: ReplanMode = self._make_replan_mode()

    # ──────────────────────────────────────────────────────────────────
    # 公有接口
    # ──────────────────────────────────────────────────────────────────

    def _make_replan_mode(self) -> ReplanMode:
        """按 ``MPCConfig.async_mode`` 构建重规划模式对象。

        MC-04：重启回合时用新实例丢弃上一回合的 ``_result``/``_submitted``
        标志（策略类不由本切片维护，故以重新构造代替跨对象改私有字段）。

        Returns:
            ``AsyncReplanMode``（异步）或 ``SyncReplanMode``（同步）。
        """
        if self._config.async_mode:
            return AsyncReplanMode(self._replanner)
        return SyncReplanMode(self._sync_replan_fn)

    def _reset_episode_state(self) -> None:
        """重置全部回合级状态（MC-04：同一实例 start→stop→再 start）。

        构造级状态（env/config/solver/limits/策略参数）保持不动；本方法只清
        上一回合留下的控制缓冲、规划字段、终止事实、异步应用标志，以及策略
        对象内部的回合级状态（随挥起始/记录位置、refine hysteresis）。由
        :meth:`start` 在新回合被接受之后调用，避免被拒绝的重复 start 破坏
        正在运行的回合。
        """
        self._step_count = 0
        self._U_buffer = np.zeros((0, self._NU))
        self._buffer_idx = 0
        self._k_hit = 0
        self._p_hit = np.zeros(3)
        self._v_ball_hit = np.zeros(3)
        self._n_des = np.zeros(3)
        self._d_hat = np.zeros(3)
        self._v_hit_desired = np.zeros(3)
        self._d_follow = np.zeros(3)
        self._U_prev = np.zeros((0, self._NU))
        self._x_current = np.zeros(self._env.NX)
        # 随挥状态（V11 行 1054-1061）
        self._ball_was_hit = False
        # 结束标志
        self._ball_unreachable = False
        self._done = False
        # 异步状态
        self._mpc_horizon = self._config.total_horizon
        # 规划生命周期/异步应用状态（B4 S10-S12）：上一回合失败事实不得泄漏
        self._planning_failed = False
        self._planning_error = None
        self._last_plan_outcome = "ok"
        self._async_prefix_len = 0
        self._async_short_prefix = False
        self._last_applied_generation = 0
        self._refine_suggestion = None
        # 重规划上下文（start() 重新构建，此处先清空以防被拒绝路径误用）
        self._replan_state = None
        # 策略对象内部回合级状态（随挥起始/记录位置、refine hysteresis）
        self._follow_through.reset()
        self._refiner.reset()
        # 重规划模式的请求/结果标志
        self._replan_mode = self._make_replan_mode()

    def _sync_replan_fn(self, request: PlanRequest) -> Any:
        """同步重规划闭包 — 供 SyncReplanMode 调用。

        Args:
            request: 规划请求。

        Returns:
            PlanResult（do_replan 结果）。
        """
        env_plan = (
            self._replanner.env_plan
            if self._replanner is not None
            else self._env
        )
        assert env_plan is not None
        assert self._replan_state is not None
        return do_replan(
            request, env_plan,
            self._replan_state, self._config,
            self._robot_limits, self._solver,
        )

    def start(self, ball_pos: np.ndarray, ball_vel: np.ndarray,
              arm_state: np.ndarray) -> None:
        """首次同步规划。

        计算击球方向 → 首次 do_replan（直接消费 MPCConfig）→ 初始化 buffer。

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)；NQ/NV 由环境决定（R1D 7、RM65 6）。

        Raises:
            RuntimeError: 上一代后台规划线程仍在运行（重复 start 被拒，
                沿用 ``AsyncReplanner.start()`` 既有合同）。拒绝发生在任何
                回合级状态改写之前，正在运行的回合保持原样。
        """
        # MC-04(a)：重复 start 必须被拒绝（沿用 AsyncReplanner 既有合同），
        # 且拒绝发生在任何回合级状态被改写之前——不得破坏正在运行的回合。
        if self._replanner is not None and self._replanner.is_running:
            raise RuntimeError("上一代规划线程尚未退出，拒绝启动新代")
        # MC-04(b)：新 start 被接受后才重置上一回合的回合级状态。
        self._reset_episode_state()

        self._x_current = arm_state.copy()

        # 1. 计算击球方向（V11 行 819-838）→ DirectionPolicy
        direction = self._direction_policy.compute(ball_vel)
        self._d_hat = direction.d_hat.copy()
        self._v_hit_desired = direction.v_hit_desired.copy()
        self._d_follow = direction.d_follow.copy()

        # 2. 构建 ReplanState（V11 行 1254-1261）
        self._replan_state = ReplanState(
            k_hit_new=self._config.total_horizon,
            p_hit_new=ball_pos.copy(),
            v_ball_hit_new=ball_vel.copy(),
            current_n_des=self._d_hat.copy(),
            U_prev=np.zeros((0, self._NU)),
            is_first_plan=True,
        )
        # 绑定环境（R1D）：无 AsyncReplanner，同步以 env 为 env_plan
        if self._replanner is not None:
            self._replanner._state = self._replan_state

            # 3. 确保 env_plan 就绪（V11 行 1315-1318）
            if self._planning_env_factory is None:
                # T0 RM65 顺序：先启动后台线程，再延迟构造 env_plan
                self._replanner.start()
                self._replanner._ensure_env_plan()
            else:
                # R1D 工厂路径：主线程先创建独立 env_plan，首次同步规划
                # 完成后再启动后台线程（避免线程在首 plan 期间争用/空转）
                self._replanner._ensure_env_plan()

        # 4. 首次同步 do_replan（V11 行 1349-1364）
        first_request = PlanRequest(
            x_current=arm_state.copy(),
            ball_pos=ball_pos.copy(),
            ball_vel=ball_vel.copy(),
            step=0,
            k_hit_current=self._config.total_horizon,
            U_prev=np.zeros((0, self._NU)),
            p_hit_current=ball_pos.copy(),
            v_hit_desired=self._v_hit_desired.copy(),
            n_des_current=self._d_hat.copy(),
            d_hat=self._d_hat.copy(),
            is_first_plan=True,
        )
        env_plan = (
            self._replanner.env_plan
            if self._replanner is not None
            else self._env
        )
        assert env_plan is not None, "env_plan 未就绪"
        t_replan_start = time.perf_counter()
        result = do_replan(
            first_request, env_plan,
            self._replan_state, self._config,
            self._robot_limits, self._solver,
        )
        t_replan_ms = (time.perf_counter() - t_replan_start) * 1000
        logger.info(
            "REPLAN step=0 k_hit=%d iters=%d horizon=%d t=%.0fms",
            result.k_hit_new, result.iters_plan, result.horizon_plan, t_replan_ms,
        )

        # 6. 终止结果处理（同步路径同样消费 outcome：error/unreachable 可见终止）
        outcome = self._result_outcome(result)
        self._last_plan_outcome = outcome
        if outcome == "error":
            # 规划异常：holding 终止，失败原因经只读属性暴露
            self._planning_failed = True
            self._planning_error = (
                getattr(result, "error", None)
                or getattr(result, "failure_reason", None)
                or "planner_error"
            )
            self._done = True
            logger.error(
                "MPCController.start: 规划异常终止, error=%s", self._planning_error,
            )
            return
        if outcome == "unreachable" or result.ball_unreachable:
            self._last_plan_outcome = "unreachable"
            self._ball_unreachable = True
            self._done = True
            self._planning_error = (
                getattr(result, "failure_reason", None) or "ball_unreachable"
            )
            logger.warning("MPCController.start: 球不可达, ball_pos=%s", ball_pos)
            return

        # 7. 更新规划状态（V11 行 1373-1392）
        self._replan_state.is_first_plan = False
        self._replan_state.k_hit_new = result.k_hit_new
        self._replan_state.p_hit_new = result.p_hit_new.copy()
        self._replan_state.v_ball_hit_new = result.v_ball_hit_new.copy()
        self._replan_state.current_n_des = result.n_des_new.copy()
        self._replan_state.U_prev = result.U_prev.copy()

        self._k_hit = result.k_hit_new
        self._p_hit = result.p_hit_new.copy()
        self._v_ball_hit = result.v_ball_hit_new.copy()
        self._n_des = result.n_des_new.copy()
        self._U_prev = result.U_prev.copy()

        # 8. refine_hit_point 初始过滤 → HitPointRefiner（V11 行 1590 调用点）
        # B-007：refine 只产出建议（_refine_suggestion + REFINE_SUGGEST 日志），
        # 控制事实（_p_hit/_k_hit/_replan_state/buffer）只来自本次求解结果。
        self._env.set_ball_state(ball_pos.copy(), ball_vel.copy())
        refine_result = self._refiner.refine(
            p_hit=self._p_hit, k_hit=self._k_hit,
            remaining=self._config.total_horizon,
            env=self._env, arm_state=self._x_current,
            robot_limits=self._robot_limits,
        )
        self._refine_suggestion = refine_result
        logger.info(
            "REFINE_SUGGEST start step=0 solved=(p_hit=%s, k_hit=%d) "
            "suggest=(p_hit=%s, k_hit=%d) refine=%s applied=False",
            np.round(self._p_hit, 4), self._k_hit,
            np.round(refine_result.p_hit, 4), refine_result.k_hit,
            refine_result.log,
        )

        # 9. 初始化 buffer（V11 行 1381-1382）
        self._U_buffer = result.U_buffer.copy()
        self._buffer_idx = 0
        self._step_count = 0
        self._mpc_horizon = self._config.total_horizon

        # 9.5 R1D 工厂路径：首次同步规划完成后启动后台规划线程
        # （此后 step() 的重规划在独立 env_plan/data/solver 上进行）。
        # 同步模式即便持有工厂也不启动后台线程（T0 同步行为不变）。
        if (
            self._replanner is not None
            and self._planning_env_factory is not None
            and self._config.async_mode
        ):
            self._replanner.start()

        # 10. 异步模式首次提交 → ReplanMode.submit（V11 行 1394-1409）
        if self._config.async_mode:
            async_request = self._build_replan_request(
                ball_pos, ball_vel, arm_state, step=0,
            )
            self._replan_mode.submit(async_request)

        logger.info(
            "MPCController.start 完成: k_hit=%d, p_hit=%s, buffer=%d",
            self._k_hit, np.round(self._p_hit, 3), len(self._U_buffer),
        )

    def step(self, ball_pos: np.ndarray, ball_vel: np.ndarray,
             arm_state: np.ndarray) -> MPCStepResult:
        """一步 MPC 循环。

        1. 检查随挥触发（step_count >= mpc_horizon 或 k_hit <= 1）
        2. 随挥阶段 → 计算随挥控制（PD/IK），返回 phase="follow_through"
        3. MPC 阶段 → 异步/同步重规划 + buffer 提取
        4. 返回 MPCStepResult

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)；NQ/NV 由环境决定（R1D 7、RM65 6）。

        Returns:
            MPCStepResult（含 u_cmd, phase, k_hit 等）。
        """
        sc = self._step_count
        self._step_count += 1
        self._x_current = arm_state.copy()

        # ── 已结束：返回 hold 控制 ──
        if self._done:
            u_hold = self._hold_control(arm_state)
            return MPCStepResult(
                u_cmd=u_hold, phase="done", k_hit=0,
                ball_unreachable=self._ball_unreachable,
            )

        # ── 1. 检查随挥触发 → FollowThroughPolicy ──
        follow_ctx = FollowContext(
            step_count=sc,
            mpc_horizon=self._mpc_horizon,
            k_hit=self._k_hit,
            arm_state=arm_state,
            ball_pos=ball_pos,
            d_follow=self._d_follow,
            v_hit_desired=self._v_hit_desired,
            env=self._env,
            # Task 3.8: 绑定环境位置模式随挥 IK 误差/限位校验用；
            # RM65 策略忽略该字段（原行为）
            robot_limits=self._robot_limits,
        )
        if not self._follow_through.is_active:
            if self._follow_through.should_trigger(follow_ctx):
                # 触发当步即进入随挥（step_in_follow=0）
                u_cmd = self._follow_through.compute_control(follow_ctx, 0)
                return MPCStepResult(
                    u_cmd=u_cmd, phase="follow_through", k_hit=0,
                    p_hit=self._p_hit.copy(), n_des=self._n_des.copy(),
                    info={"follow_step": 0},
                )
        else:
            # ── 已在随挥阶段 ──
            step_in_follow = sc - self._follow_through.follow_through_start
            if not self._follow_through.is_done(step_in_follow, follow_ctx):
                u_cmd = self._follow_through.compute_control(follow_ctx, step_in_follow)
                return MPCStepResult(
                    u_cmd=u_cmd, phase="follow_through", k_hit=0,
                    p_hit=self._p_hit.copy(), n_des=self._n_des.copy(),
                    info={"follow_step": step_in_follow},
                )
            else:
                # 随挥完成
                self._done = True
                u_hold = self._hold_control(arm_state)
                return MPCStepResult(
                    u_cmd=u_hold, phase="done", k_hit=0,
                )

        # ── 2. MPC 阶段（A3 统一：ReplanMode 调度）──
        need_replan = (
            (sc % self._config.replan_interval == 0)
            or (self._buffer_idx >= len(self._U_buffer))
            # B-001/D3：异步短前缀（<2*replan_interval）提前重规划，避免执行段耗尽
            or (self._config.async_mode and self._async_short_prefix)
        ) and sc < self._mpc_horizon

        replanned = False

        # 2a. 轮询异步结果（之前提交的规划完成）
        if self._config.async_mode and self._replan_mode.has_result():
            apply_status = self._apply_async_result(
                self._replan_mode.get_result(), sc,
            )
            if apply_status in ("error", "unreachable"):
                # 终止可见（B-002）：立即 hold 返回 done，供 Runner 如实收尾
                return self._terminal_step_result(arm_state)
            if apply_status == "applied":
                replanned = True

        # 2b. 提交新请求（同步：立即获取结果；异步：提交到后台）
        can_submit = need_replan and not self._replan_mode.is_busy()
        if self._config.async_mode:
            can_submit = can_submit and sc > 0  # async: start() 已首次提交
        if can_submit:
            request = self._build_replan_request(ball_pos, ball_vel, arm_state, sc)
            t_replan_start = time.perf_counter()
            self._replan_mode.submit(request)
            t_replan_ms = (time.perf_counter() - t_replan_start) * 1000
            if not self._config.async_mode:
                # 同步：submit 后结果立即可用
                result = self._replan_mode.get_result()
                if result is not None:
                    logger.debug(
                        "REPLAN step=%d k_hit=%d iters=%d horizon=%d t=%.0fms",
                        sc, result.k_hit_new, result.iters_plan,
                        result.horizon_plan, t_replan_ms,
                    )
                sync_status = self._apply_sync_result(
                    result, sc, ball_pos, ball_vel,
                )
                if sync_status in ("error", "unreachable"):
                    return self._terminal_step_result(arm_state)
                if sync_status == "applied":
                    replanned = True

        # ── 3. 提取 U_buffer（V11 行 1889-1912）──
        if self._buffer_idx < len(self._U_buffer):
            u_cmd = self._U_buffer[self._buffer_idx].copy()
            self._buffer_idx += 1
        else:
            u_cmd = self._compute_buffer_fallback(arm_state)

        # ── 3.5 递减 k_hit（每步减 1，触发随挥 should_trigger 的 k_hit<=1 条件）──
        # 不递减则 k_hit 保持在最近一次 replan 的值，随挥永远不触发，
        # 而 post-hit replan 会判定球不可达 → _done=True → 提前结束。
        self._k_hit = max(0, self._k_hit - 1)

        # ── 4. 确定阶段 → PhaseSchedule ──
        phase = self._phase_schedule.classify(self._k_hit)

        return MPCStepResult(
            u_cmd=u_cmd, phase=phase, k_hit=self._k_hit,
            replanned=replanned,
            p_hit=self._p_hit.copy(), n_des=self._n_des.copy(),
        )

    def stop(self) -> None:
        """停止 AsyncReplanner 后台线程（幂等；未构造重规划器时为空操作）。"""
        if self._replanner is not None:
            self._replanner.stop()

    @property
    def replanner(self) -> AsyncReplanner | None:
        """异步重规划器实例（未构造时为 None，供产物/诊断读取统计）。"""
        return self._replanner

    @property
    def done(self) -> bool:
        """是否结束（球不可达/随挥完成）。"""
        return self._done

    @property
    def ball_unreachable(self) -> bool:
        """球是否不可达。"""
        return self._ball_unreachable

    @property
    def planning_failed(self) -> bool:
        """规划是否异常终止（可见错误；不可达不算规划失败）。"""
        return self._planning_failed

    @property
    def planning_error(self) -> str | None:
        """规划异常/不可达的可见终止原因（未终止或正常结束为 None）。"""
        return self._planning_error

    @property
    def planner_error(self) -> str | None:
        """``planning_error`` 的产物层兼容别名（``get_metrics`` 键名为 ``planner_error``）。"""
        return self._planning_error

    @property
    def refine_suggestion(self) -> Any | None:
        """最近一次 refine 建议（只读遥测；控制事实不采用该建议，B-007）。"""
        return self._refine_suggestion

    @property
    def async_prefix_len(self) -> int:
        """最近一次成功应用的异步计划前缀真实长度（行数；未应用为 0）。"""
        return self._async_prefix_len

    @property
    def effective_backend(self) -> str:
        """实际构造的求解器后端（``cpp`` / ``python-analytic`` / ``python-fd``）。

        与 ``MPCConfig.solver_backend``（请求值，可能为 ``"auto"``）不同：
        本属性读取 ``build_solver`` 实际返回的实例，是产物
        ``backend.effective`` 的唯一事实来源，避免把被拒/回退的请求值当成
        实际执行路径。
        """
        return describe_solver_backend(self._solver)

    # ──────────────────────────────────────────────────────────────────
    # 私有方法：重规划（A3 统一辅助）
    # ──────────────────────────────────────────────────────────────────

    def _build_replan_request(
        self, ball_pos: np.ndarray, ball_vel: np.ndarray,
        arm_state: np.ndarray, step: int,
        is_first_plan: bool = False,
    ) -> PlanRequest:
        """构建重规划请求（消除 start/sync/async 三处重复）。

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)。
            step: 当前步索引。
            is_first_plan: 是否首次规划。

        Returns:
            PlanRequest（可直接传给 do_replan 或 ReplanMode.submit）。
        """
        return PlanRequest(
            x_current=arm_state.copy(),
            ball_pos=ball_pos.copy(),
            ball_vel=ball_vel.copy(),
            step=step,
            k_hit_current=self._k_hit,
            U_prev=self._U_prev.copy() if len(self._U_prev) > 0 else np.zeros((0, self._NU)),
            p_hit_current=self._p_hit.copy(),
            v_hit_desired=self._v_hit_desired.copy(),
            n_des_current=self._n_des.copy(),
            d_hat=self._d_hat.copy(),
            is_first_plan=is_first_plan,
        )

    def _apply_plan_fields(self, result: Any) -> None:
        """从 PlanResult 更新规划字段 + 同步 replan_state（共享后处理）。

        更新：_p_hit, _v_ball_hit, _n_des, _U_prev 及对应的 replan_state 字段。
        注意：_k_hit 由调用方设置（sync/async 计算方式不同）。

        Args:
            result: PlanResult（do_replan 或 AsyncReplanner 的结果）。
        """
        assert self._replan_state is not None
        self._p_hit = result.p_hit_new.copy()
        self._v_ball_hit = result.v_ball_hit_new.copy()
        self._n_des = result.n_des_new.copy()
        self._U_prev = result.U_prev.copy()
        self._replan_state.k_hit_new = self._k_hit
        self._replan_state.p_hit_new = self._p_hit.copy()
        self._replan_state.v_ball_hit_new = self._v_ball_hit.copy()
        self._replan_state.current_n_des = self._n_des.copy()
        self._replan_state.U_prev = self._U_prev.copy()

    def _result_outcome(self, result: Any) -> str:
        """读取 PlanResult.outcome，并对缺失/未知取值做兼容降级。

        A1 尚未落地 outcome 字段时按 ``"ok"`` 处理；未知字符串只告警不终止。

        Args:
            result: PlanResult。

        Returns:
            ``"ok"`` / ``"degraded"`` / ``"unreachable"`` / ``"error"``。
        """
        outcome = getattr(result, "outcome", "ok")
        if not isinstance(outcome, str) or not outcome:
            return "ok"
        if outcome not in ("ok", "degraded", "unreachable", "error"):
            logger.warning(
                "MPCController: 未知 plan outcome=%r，按 ok 处理", outcome,
            )
            return "ok"
        return outcome

    def _replanner_generation(self) -> int:
        """当前 AsyncReplanner 的 generation（未构造/未实现 generation 时为 0）。"""
        value = getattr(self._replanner, "generation", 0)
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _terminal_step_result(self, arm_state: np.ndarray) -> MPCStepResult:
        """构造可见终止步结果：hold 控制 + phase="done" + 终止原因遥测。

        Args:
            arm_state: 臂状态 [q, qdot]。

        Returns:
            MPCStepResult（phase="done"，info 携带 plan_outcome/planning_error）。
        """
        return MPCStepResult(
            u_cmd=self._hold_control(arm_state),
            phase="done",
            k_hit=0,
            ball_unreachable=self._ball_unreachable,
            info={
                "plan_outcome": self._last_plan_outcome,
                "planning_error": self._planning_error,
            },
        )

    def _apply_sync_result(
        self, result: Any, step: int,
        ball_pos: np.ndarray, ball_vel: np.ndarray,
    ) -> str:
        """应用同步重规划结果（refine 仅存建议，不覆写控制事实，B-007）。

        Args:
            result: PlanResult（SyncReplanMode.get_result）。
            step: 当前步索引。
            ball_pos: 球当前位置（refine 用）。
            ball_vel: 球当前速度（refine 用）。

        Returns:
            ``"applied"``（已应用）/``"ignored"``（无结果）/
            ``"unreachable"``（球不可达终止）/``"error"``（规划异常终止）。
        """
        if result is None:
            logger.warning("MPCController.step %d: 同步重规划返回 None", step)
            return "ignored"

        # 先消费终止 outcome（同步路径同样可见终止；不可达 k_hit_new 可能为 0）
        outcome = self._result_outcome(result)
        self._last_plan_outcome = outcome
        if outcome == "error":
            self._planning_failed = True
            self._planning_error = (
                getattr(result, "error", None)
                or getattr(result, "failure_reason", None)
                or "planner_error"
            )
            self._done = True
            logger.error(
                "MPCController.step %d: 同步规划异常终止, error=%s",
                step, self._planning_error,
            )
            return "error"
        if outcome == "unreachable" or result.ball_unreachable:
            self._last_plan_outcome = "unreachable"
            self._ball_unreachable = True
            self._done = True
            self._planning_error = (
                getattr(result, "failure_reason", None) or "ball_unreachable"
            )
            logger.warning("MPCController.step %d: 球不可达", step)
            return "unreachable"

        # 控制事实只来自本次求解结果（B-007）
        self._k_hit = result.k_hit_new
        self._apply_plan_fields(result)

        # refine_hit_point 后过滤 → 只存建议（REFINE_SUGGEST），不覆写控制事实/buffer
        self._env.set_ball_state(ball_pos.copy(), ball_vel.copy())
        remaining = max(self._config.total_horizon - step, 5)
        refine_result = self._refiner.refine(
            p_hit=self._p_hit, k_hit=self._k_hit, remaining=remaining,
            env=self._env, arm_state=self._x_current,
            robot_limits=self._robot_limits,
        )
        self._refine_suggestion = refine_result
        logger.info(
            "REFINE_SUGGEST step=%d solved=(p_hit=%s, k_hit=%d) "
            "suggest=(p_hit=%s, k_hit=%d) refine=%s applied=False",
            step, np.round(self._p_hit, 4), self._k_hit,
            np.round(refine_result.p_hit, 4), refine_result.k_hit,
            refine_result.log,
        )

        self._U_buffer = result.U_buffer.copy()
        self._buffer_idx = 0

        logger.debug(
            "MPCController.step %d: replan k_hit=%d refine=%s buffer=%d",
            step, self._k_hit, refine_result.log, len(self._U_buffer),
        )
        return "applied"

    def _apply_async_result(self, result: Any, step: int) -> str:
        """应用异步重规划结果（含 buffer 时间偏移，无 refine）。

        异步结果可能来自若干步前的请求，需按 elapsed 偏移 U_mpc_full。

        B-001：接受 1..N 行非空有效前缀（不再要求 >=replan_interval），buffer
        长度在 6/4/2/1 档位内取最大可满足档，不足一档时取整段（只取真实行，
        禁止补齐/外推/重复最后一行）。
        B-002：终止 outcome（error/unreachable）先于长度/时效拒绝返回，避免
        不可达早退（k_hit_new=0）被当成无效结果静默丢弃。

        Args:
            result: PlanResult（AsyncReplanMode.get_result）。
            step: 当前步索引。

        Returns:
            ``"applied"``（已应用）/``"ignored"``（代际不符或无效）/
            ``"unreachable"``（球不可达终止）/``"error"``（规划异常终止）。
        """
        assert self._replan_state is not None
        if result is None:
            return "ignored"

        # 代际门禁：旧代（replanner 重启/停滞前的请求）结果不得影响当前回合
        result_generation = getattr(result, "generation", 0)
        current_generation = self._replanner_generation()
        if result_generation != current_generation:
            logger.debug(
                "ASYNC_IGNORE step=%d reason=generation result_gen=%s current_gen=%d",
                step, result_generation, current_generation,
            )
            return "ignored"

        # 终止 outcome 先于 elapsed/k_hit 拒绝（B-002）
        outcome = self._result_outcome(result)
        self._last_plan_outcome = outcome
        if outcome == "error":
            self._planning_failed = True
            self._planning_error = (
                getattr(result, "error", None)
                or getattr(result, "failure_reason", None)
                or "planner_error"
            )
            self._done = True
            logger.error(
                "ASYNC_TERMINAL step=%d outcome=error error=%s",
                step, self._planning_error,
            )
            return "error"
        if outcome == "unreachable" or bool(getattr(result, "ball_unreachable", False)):
            self._last_plan_outcome = "unreachable"
            self._ball_unreachable = True
            self._done = True
            self._planning_error = (
                getattr(result, "failure_reason", None) or "ball_unreachable"
            )
            logger.warning("ASYNC_TERMINAL step=%d outcome=unreachable", step)
            return "unreachable"

        # 有效性拒绝（D4：显式原因码，不再静默）
        request_step = getattr(result, "request_step", -1)
        if request_step is None or request_step < 0:
            logger.debug("ASYNC_IGNORE step=%d reason=request_step", step)
            return "ignored"
        elapsed = step - request_step
        if elapsed < 0:
            logger.debug("ASYNC_IGNORE step=%d reason=negative_elapsed", step)
            return "ignored"
        U_mpc_full = result.U_mpc_full
        if elapsed >= len(U_mpc_full):
            logger.debug(
                "ASYNC_IGNORE step=%d reason=overrun elapsed=%d", step, elapsed,
            )
            return "ignored"
        if elapsed >= result.k_hit_new:
            logger.debug(
                "ASYNC_IGNORE step=%d reason=k_hit elapsed=%d", step, elapsed,
            )
            return "ignored"
        U_shifted = U_mpc_full[elapsed:]
        if len(U_shifted) == 0:
            logger.debug("ASYNC_IGNORE step=%d reason=empty_prefix", step)
            return "ignored"

        # B-001：取真实前缀（档位 6/4/2/1；不足一档取整段）
        ri = int(self._config.replan_interval)
        applied_len = len(U_shifted)
        if ri > 0:
            for mult in (6, 4, 2, 1):
                if len(U_shifted) >= ri * mult:
                    applied_len = ri * mult
                    break
        self._U_buffer = U_shifted[:applied_len].copy()
        self._buffer_idx = 0
        self._async_prefix_len = int(applied_len)
        # 短前缀（<2*ri）→ 下一步触发提前重规划；长前缀应用后清除旧标志
        self._async_short_prefix = ri > 0 and applied_len < 2 * ri

        self._k_hit = max(1, result.k_hit_new - elapsed)
        self._last_applied_generation = int(result_generation)
        self._apply_plan_fields(result)
        logger.info(
            "ASYNC_APPLY step=%d k_hit=%d elapsed=%d prefix=%d short=%s",
            step, self._k_hit, elapsed, self._async_prefix_len,
            self._async_short_prefix,
        )
        return "applied"

    # ──────────────────────────────────────────────────────────────────
    # 私有方法：辅助
    # ──────────────────────────────────────────────────────────────────

    def _compute_buffer_fallback(self, arm_state: np.ndarray) -> np.ndarray:
        """buffer 耗尽 fallback（V11 行 1892-1909）。

        位置模式：``q + clip(J_p.T @ err, ±0.05)``
        力矩模式：``clip(J_p.T @ err * 30 - 2*qdot, ctrlrange)``

        Args:
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)。

        Returns:
            控制指令 (NU,)，NU 由环境决定（R1D 7、RM65 6）。
        """
        if self._k_hit > 0:
            self._env.set_arm_state(arm_state)
            p_ee = self._env.get_ee_pos()
            J_p = self._env.get_ee_jacp()
            err = self._p_hit - p_ee
            if self._config.is_position_mode:
                dq_backup = J_p.T @ err
                dq_backup = np.clip(dq_backup, -0.05, 0.05)
                return arm_state[:self._NQ] + dq_backup
            else:
                tau_backup = J_p.T @ err * 30.0
                tau_backup -= 2.0 * arm_state[self._NQ:]
                # Task 3.8: 控制界经 env.control_range（按执行器绑定序）
                ctrl_range = np.asarray(self._env.control_range, dtype=np.float64)
                return np.clip(tau_backup, ctrl_range[:, 0], ctrl_range[:, 1])
        return self._hold_control(arm_state)

    def _hold_control(self, arm_state: np.ndarray) -> np.ndarray:
        """保持当前角度（done/buffer 耗尽时的兜底）。

        Args:
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)。

        Returns:
            控制指令 (NU,)，NU 由环境决定（R1D 7、RM65 6）。
        """
        if self._config.is_position_mode:
            return arm_state[:self._NQ].copy()
        return np.zeros(self._NU)
