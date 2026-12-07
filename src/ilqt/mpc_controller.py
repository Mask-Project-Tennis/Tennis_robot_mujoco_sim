"""MPC 规划控制器 — 可组合的规划模块。

封装完整规划生命周期：
击球点搜索 → refine 后过滤 → Tube 构建 → iLQR 求解 → 阶段调度 → 随挥目标计算。

不含：球感知、物理步进、碰撞检测、可视化。
"""

from __future__ import annotations

import copy
import hashlib
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
from src.ilqt.mpc_helpers import _is_bound_env, validate_workspace_against_model
from src.ilqt.plan_timing import (
    TimingExperimentSpec,
    remaining_plan_window,
    validate_runtime_s,
)
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.replan_core import do_replan
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import build_solver
from src.ilqt.step_context import ExecutionTarget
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
    DelayedReplanMode,
    ReplanMode,
    SyncReplanMode,
)
from src.ilqt.strategy_config import StrategyConfig
from src.ilqt.tube_types import ReplanState, TubeConfig
from src.ilqt.warm_start import WarmStartSource

if TYPE_CHECKING:
    # 仅类型标注：绑定环境（R1D 规划副本）作为 MPCController 的 env
    from src.ilqt.objectives.types import ObjectiveSpec
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.perception.types import BallEstimate
    from src.sim.bound_robot_env import BoundRobotEnv

logger = logging.getLogger(__name__)


def _sha256_controls(controls: Any) -> str:
    """计算实际安装控制序列的 sha256（R2-05 请求账本来源哈希）。

    Args:
        controls: 形状 ``(n, nu)`` 的控制序列。

    Returns:
        64 位小写十六进制摘要；无控制行时返回空数组序列的哈希。
    """
    array = np.ascontiguousarray(
        np.asarray(controls, dtype=np.float64)
    )
    return hashlib.sha256(array.tobytes()).hexdigest()

# R1-E8：controller 侧拒收明细的硬上限（防无限增长；超出部分只保留计数）。
_DIAG_MAX_REJECTION_RECORDS = 256

# S2：共同候选窗口的拒绝原因到两个接纳点原原因码的映射（原因码合同不变）。
_TIMED_WINDOW_REJECTION_CODES: dict[str, str] = {
    "negative_elapsed": "timed_negative_elapsed",
    "source_expired": "timed_expired_prefix",
    "hit_expired": "timed_k_hit_expired",
}
_ORDINARY_WINDOW_REJECTION_CODES: dict[str, str] = {
    "negative_elapsed": "negative_elapsed",
    "source_expired": "overrun",
    "hit_expired": "k_hit",
}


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
    # + tube 子字典）。生产目标工厂消费 Q_p/Q_v（乘 sigmoid 调度 scale）与
    # 其余已声明键；None = RM65 缺省路径。
    cost_config: Mapping[str, Any] | None = None
    # 主动关节名（绑定顺序；V12 装配由机器人 bundle 注入，缺省空表示未知）。
    joint_names: tuple[str, ...] = ()
    # 求解器后端（3.5 build_solver backend 参数；R1D 传 env 后 auto 自动
    # 落 Python FD，显式 'cpp' 不兼容时报 ValueError）
    solver_backend: Literal["auto", "python", "cpp"] = "auto"
    # 求解器数值参数覆盖（3.5 build_solver config；缺省用求解器缺省值）
    solver_config: dict[str, Any] | None = None
    # 目标外壳（T6）：V12 由配置壳解析并注入；None → 直接 MPC 入口使用
    # 缺省 tennis_hit 目标并在构造期 prepare 一次冻结 Inputs。
    objective_spec: ObjectiveSpec | None = None

    # ── 目标注入与规划策略（T6）──
    # 远段策略：默认保留 V11 的 JT 捷径（不运行目标）；'optimize' 才真实求解。
    far_plan_policy: Literal["jt", "optimize"] = "jt"
    # 步长策略：默认沿用既有线搜索/跳过策略；'fixed' 强制固定步长（仍用真实
    # 目标计值，不提供零成本哨兵）。
    solver_step_policy: Literal["line_search", "fixed"] = "line_search"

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
    # T8 执行证据：本步控制来源与计划/安装 buffer 索引（无计划时为 None）。
    control_source: str = "unknown"
    plan_id: int | None = None
    accepted_buffer_index: int | None = None
    # S1：本步返回边界的只读执行目标快照（未接纳计划时为 None；结果本身不冻结）。
    execution_target: ExecutionTarget | None = None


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
        env: PlanningEnv | BoundRobotEnv,
        config: MPCConfig,
        robot_limits: RobotLimits,
        strategies: StrategyConfig | None = None,
        *,
        planning_env_factory: Callable[[], RobotEnv] | None = None,
        objective_factory: Any | None = None,
        objective_inputs: Any | None = None,
        objective_evidence: Any | None = None,
        execution_candidate_validator: (
            Callable[[np.ndarray, np.ndarray], str] | None
        ) = None,
        execution_candidate_initializer: (
            Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None
        ) = None,
        execution_safety_factory: Callable[[], object] | None = None,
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
            objective_factory: 可选的统一目标工厂（T6 两阶段协议）。
                None → do_replan 内部按缺省目标装配（无外部输入）。
            objective_inputs: 与 objective_factory 配套的每回合冻结输入
                （由 episode 准备阶段 prepare 一次得到；submit 不重读）。
            objective_evidence: 可选的回合内执行证据记录器
                （``src.ilqt.objectives.reporting.ObjectiveEvidenceRecorder``）；
                主线程单写，规划/执行事实只登记真实发生的事件。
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
        # 回合冻结：配置与规划限位在 controller 创建时深拷贝，调用方在回合
        # 运行期间修改原始对象不影响已冻结的评分/安全语义。
        self._config = copy.deepcopy(config)
        config = self._config
        frozen_robot_limits = copy.deepcopy(robot_limits)
        self._NU: int = env.NU
        self._NQ: int = env.NQ
        # 绑定环境（BoundRobotEnv 族，R1D 路径）：策略/后端/校验按
        # Task 3.8 决定分派；RM65（PlanningEnv/RM65Env）保持原路径原行为
        self._is_bound_env: bool = _is_bound_env(env)
        # 规划环境工厂：None → T0 语义；提供 → R1D 独立规划环境注入
        self._planning_env_factory = planning_env_factory
        # 目标注入（T6）：工厂+冻结输入在回合创建时确定，规划期只读使用。
        self._objective_factory = objective_factory
        self._objective_inputs = objective_inputs
        # T8 执行证据：目标使用/计划接受/执行事实（调用方注入；可为 None）。
        self._objective_evidence = objective_evidence
        # I1：执行安全事实回调（由 assemble_episode 在 safety/checker 构造后
        # 注入；对完整候选 (X,U) 逐 step 验证真实执行硬条件）。None 表示
        # 不做执行层准入（不是回退到规划侧保守检查），能力边界由调用方声明。
        self._execution_candidate_validator = execution_candidate_validator
        self._execution_candidate_initializer = execution_candidate_initializer
        self._execution_safety_factory = execution_safety_factory
        self._plan_id_counter: int = 0
        self._active_plan_id: int | None = None
        self._active_plan_control_source: str = "unknown"

        # ── R1D：工作空间中心/半径显式来自当前侧配置并对模型校验 ──
        # （中心 IK 可达 + 限位内；不能读 RM65 SHOULDER_POS/WORKSPACE_RADIUS）
        if self._is_bound_env:
            validate_workspace_against_model(
                env,
                np.asarray(config.effective_workspace_center, dtype=np.float64),
                float(config.workspace_radius),
                robot_limits=frozen_robot_limits,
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

        # ── RobotLimits（调用方注入，依赖方向不再反转到 src.real；回合冻结）──
        # 注入对象保持同一性（兼容既有依赖方向断言）；规划/安全判定统一
        # 使用下方冻结快照，外部回合中途修改原对象不影响规划语义。
        self._robot_limits = robot_limits
        self._frozen_robot_limits = frozen_robot_limits
        # ── T6 目标工厂/冻结输入：构造期准备一次 ──
        # 无显式 Inputs 时用缺省目标 + 配置静态参数 prepare 一次，覆盖直接
        # MPCController 入口；显式 Inputs 必须与其工厂同源，禁止无工厂的
        # 裸输入（否则无法证明目标装配事实）。
        if objective_inputs is not None and objective_factory is None:
            raise ValueError(
                "提供 objective_inputs 时必须同时提供 objective_factory："
                "冻结输入必须与产生它的工厂同源使用。"
            )
        if objective_inputs is None:
            from src.ilqt.objectives.factory import (
                DEFAULT_OBJECTIVE_FACTORY,
                default_objective_spec,
                env_joint_names,
                objective_settings_from_config,
            )

            factory = objective_factory or DEFAULT_OBJECTIVE_FACTORY
            spec = config.objective_spec
            if spec is None:
                spec = default_objective_spec()
            settings = objective_settings_from_config(
                config, tube_config=config.tube_cfg,
            )
            raw_joint_names = tuple(str(n) for n in config.joint_names)
            joint_names = raw_joint_names or env_joint_names(env)
            objective_inputs = factory.prepare(
                spec,
                dt=float(getattr(env, "dt", config.dt)),
                joint_names=joint_names,
                actuator_mode=(
                    "position" if config.is_position_mode else "torque"
                ),
                settings=settings,
                base_dir=Path.cwd(),
            )
            objective_factory = factory
        self._objective_factory = objective_factory
        self._objective_inputs = objective_inputs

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
                env, do_replan, config, self._frozen_robot_limits,
                self._replan_solver,
                state=None, model_path=model_path,
                planning_env_factory=planning_env_factory,
                objective_factory=self._objective_factory,
                objective_inputs=self._objective_inputs,
                execution_safety_factory=self._execution_safety_factory,
            )
        self._replan_state: ReplanState | None = None

        # ── 规划状态变量（V11 行 1047-1067）──
        self._step_count: int = 0
        # 本回合是否已成功 start：同步模式没有后台线程，仍须拒绝未 stop
        # 的重复 start（MC-04(a)），避免覆盖正在运行的回合状态。
        self._episode_started: bool = False
        self._U_buffer: np.ndarray = np.zeros((0, self._NU))
        # S3：活动计划消费锚点（物理边界 n）。行号与剩余 k_hit 只从这两个
        # 安装事实投影，不再依赖独立自增计数器。
        self._active_buffer_start_step: int | None = None
        self._active_hit_step: int | None = None
        # 兼容诊断投影：本控制边界的行号（只由 `_project_active_plan_at` 写）。
        self._buffer_idx: int = 0
        self._k_hit: int = 0
        self._p_hit: np.ndarray = np.zeros(3)
        self._v_ball_hit: np.ndarray = np.zeros(3)
        self._n_des: np.ndarray = np.zeros(3)
        self._d_hat: np.ndarray = np.zeros(3)
        self._v_hit_desired: np.ndarray = np.zeros(3)
        self._d_follow: np.ndarray = np.zeros(3)
        self._U_prev: np.ndarray = np.zeros((0, self._NU))
        # B1/T2：热启动唯一权威来源（只在真实安装控制序列时更新）。
        self._warm_start_source: WarmStartSource | None = None
        self._warm_start_installed_step: int | None = None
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
        # 最近一次规划实际采用的目标与策略（回合冻结事实，供产物/诊断读取）
        self._last_plan_far_policy: str = str(
            getattr(config, "far_plan_policy", "jt")
        )
        self._last_plan_solver_step_policy: str = str(
            getattr(config, "solver_step_policy", "line_search")
        )
        self._last_plan_objective_id: str = ""
        self._last_plan_formula_version: str = ""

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

        # ── 显式 timing 实验模式（timing=None 时完全旧行为）──
        # 记录每回合的虚拟时钟/发球/首响应/停止锁存状态；由
        # configure_timed_mode / activate_timed_serving 显式启用。
        self._timing_spec: TimingExperimentSpec | None = None
        self._timed_served = False
        self._timed_clock = 0.0
        self._timed_release_runtime_s = 0.0
        self._timed_deadline_step = 0
        self._timed_main_cutoff_step = 0
        self._timed_last_submit_step: int | None = None
        self._timed_stop_reason: str | None = None
        self._timed_awaiting_first = False
        self._timed_first_response_pending = False
        self._timed_has_accepted_plan = False
        self._timed_jt_active = False
        self._timed_generation = 0
        # R1-05：本回合已安装过的请求号集合（同一结果只接纳一次）。
        self._timed_applied_request_ids: set[int] = set()
        self._timed_request_outcomes: dict[int, dict[str, Any]] = {}
        self._deferred_ball_vel = np.zeros(3)

        # ── 重规划模式（A3 提取：同步/异步统一）──
        self._replan_mode: ReplanMode = self._make_replan_mode()

    # ──────────────────────────────────────────────────────────────────
    # 公有接口
    # ──────────────────────────────────────────────────────────────────

    def execution_target_snapshot(self) -> ExecutionTarget | None:
        """返回当前已接纳执行窗口的单步只读目标快照。

        纯查询：不推进仿真时钟、``_step_count``、``_buffer_idx``，不改物理、
        不触发重规划；仅复用既有接纳事实 ``_active_plan_id`` 判断“是否已接纳”，
        不引入第二套有效性账本。

        约定：

        - ``start`` 前、``reset_episode_state`` 后、从未接纳计划时返回 ``None``；
        - ``stop`` 后仍可查询（``stop`` 不清 ``_active_plan_id``）；
        - ``k_hit`` 取发布时刻的真实执行窗口整数；``p_hit``/``n_des`` 是 MPC
          自有只读存储的只读 view，递减/重规划/reset 不会改写旧快照数值。

        Returns:
            只读执行目标快照；未接纳任何计划时为 ``None``。
        """
        return self._publish_execution_target()

    def _publish_execution_target(self) -> ExecutionTarget | None:
        """集中构造返回边界的只读执行目标（所有结果分支与快照共用）。

        不复制数组：``p_hit``/``n_des`` 是 MPC 安装时冻结的自有数组的只读 view，
        保证 MPC → Runner → Sim 观察到同一不可写存储。

        Returns:
            只读执行目标快照；未接纳任何计划时为 ``None``。
        """
        if self._active_plan_id is None:
            return None
        p_hit = self._p_hit.view()
        p_hit.setflags(write=False)
        n_des = self._n_des.view()
        n_des.setflags(write=False)
        return ExecutionTarget(
            k_hit=int(self._k_hit),
            p_hit=p_hit,
            n_des=n_des,
        )

    def _freeze_plan_target_arrays(self) -> None:
        """冻结 MPC 自有的击球点/法向数组（只读执行目标的同源存储）。"""
        self._p_hit.setflags(write=False)
        self._n_des.setflags(write=False)

    def _make_replan_mode(self) -> ReplanMode:
        """按 timing 配置/``MPCConfig.async_mode`` 构建重规划模式对象。

        MC-04：重启回合时用新实例丢弃上一回合的 ``_result``/``_submitted``/
        ``_pending`` 标志（策略类不由本切片维护，故以重新构造代替跨对象改
        私有字段）。

        Returns:
            ``DelayedReplanMode``（显式 timing）、``AsyncReplanMode``（异步）
            或 ``SyncReplanMode``（同步）。
        """
        if self._timing_spec is not None:
            # R1-05：首响应由回合宿主持有并占用请求号 0；本模式的首个重提
            # 从 1 起，保证同一回合请求号 0 起统一递增且不会与首包重复。
            return DelayedReplanMode(
                self._sync_replan_fn,
                self._timing_spec.replan_delay_cycle_s,
                next_request_id=1,
            )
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
        self._active_buffer_start_step = None
        self._active_hit_step = None
        self._active_plan_id = None
        self._active_plan_control_source = "unknown"
        self._k_hit = 0
        self._p_hit = np.zeros(3)
        self._v_ball_hit = np.zeros(3)
        self._n_des = np.zeros(3)
        self._d_hat = np.zeros(3)
        self._v_hit_desired = np.zeros(3)
        self._d_follow = np.zeros(3)
        self._U_prev = np.zeros((0, self._NU))
        self._warm_start_source = None
        self._warm_start_installed_step = None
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
        # 回合级 timed 状态复位（保留 _timing_spec 配置本身）。
        self._timed_served = False
        self._timed_clock = 0.0
        self._timed_release_runtime_s = 0.0
        self._timed_deadline_step = 0
        self._timed_main_cutoff_step = 0
        self._timed_last_submit_step = None
        self._timed_stop_reason = None
        self._timed_awaiting_first = False
        self._timed_first_response_pending = False
        self._timed_has_accepted_plan = False
        self._timed_jt_active = False
        self._timed_generation = 0
        # R1-05：本回合已安装过的请求号集合（同一结果只接纳一次）。
        self._timed_applied_request_ids = set()
        self._timed_request_outcomes = {}
        self._deferred_ball_vel = np.zeros(3)
        # 重规划模式的请求/结果标志
        self._replan_mode = self._make_replan_mode()
        # R1-E8：回合级异步诊断记录（拒收/接受计数/收尾快照）随 reset 清空。
        self._reset_async_diagnostics()

    # ── S3：活动计划消费锚点（唯一安装事实 → 物理边界投影） ──

    def _project_active_plan_at(self, physical_step: int) -> None:
        """把活动计划的行号与剩余击球量投影到当前物理边界 n。

        行号 = ``n - _active_buffer_start_step``，饱和在缓冲长度；剩余量 =
        ``max(0, _active_hit_step - n)``。安装锚点缺失时（旧测试替身手动写
        ``_U_buffer``/``_k_hit`` 的路径）不做投影，保留原字段语义。

        Args:
            physical_step: 本控制边界对应的发球后绝对物理步 n。
        """
        start = getattr(self, "_active_buffer_start_step", None)
        if start is None:
            return
        n = int(physical_step)
        row = n - int(start)
        self._buffer_idx = min(max(0, row), len(self._U_buffer))
        hit_step = getattr(self, "_active_hit_step", None)
        if hit_step is not None:
            self._k_hit = max(0, int(hit_step) - n)

    def _advance_active_buffer_projection(self) -> None:
        """把诊断索引投影到下一边界（``min(row+1, len)``，不独立计数）。"""
        self._buffer_idx = min(int(self._buffer_idx) + 1, len(self._U_buffer))

    def _advance_hit_after_boundary(self, physical_step: int) -> None:
        """产出本拍控制后更新剩余击球量（原返回边界语义的投影）。

        有安装锚点时取 ``max(0, _active_hit_step - (n+1))``；旧测试替身没有
        锚点字段时保持原“每调用减 1”的兼容语义。

        Args:
            physical_step: 本控制边界对应的发球后绝对物理步 n。
        """
        hit_step = getattr(self, "_active_hit_step", None)
        if hit_step is None:
            self._k_hit = max(0, int(self._k_hit) - 1)
            return
        self._k_hit = max(0, int(hit_step) - (int(physical_step) + 1))

    def _replan_period_due(self, current_step: int, prev_boundary: int) -> bool:
        """周期跨越判定：当前边界是否跨过一个新的重规划周期。

        连续调用时与原 ``step % replan_interval == 0`` 逐边界等价；缺拍时
        只在当前边界最多触发一次（``n // ri > p // ri``），不补发过去请求。

        Args:
            current_step: 当前控制边界 n。
            prev_boundary: 上一实际调用边界 p（旧 next_expected - 1）。

        Returns:
            本边界是否需要按周期提交一次重规划请求。
        """
        interval = int(self._config.replan_interval)
        if interval <= 0:
            return False
        if int(current_step) == 0:
            return True
        return int(current_step) // interval > int(prev_boundary) // interval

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
        injection = self._objective_injection()
        return do_replan(
            request, env_plan,
            self._replan_state, self._config,
            self._frozen_robot_limits, self._solver,
            candidate_validator=self._execution_candidate_validator,
            candidate_initializer=self._execution_candidate_initializer,
            **injection,
        )

    # ── 兼容性：测试替身以 object.__new__ 构造，未跑 __init__ ──
    # 既有单元测试只注入 apply/terminal 路径所需字段；T8 新增的证据与
    # 生命周期状态必须有惰性缺省值，否则既有测试会因缺少私有属性而失败。
    # 真实实例的 __init__ 会显式赋值，__getattr__ 只在属性确实不存在时生效。
    _LAZY_DEFAULTS: ClassVar[dict[str, Any]] = {
        "_objective_evidence": None,
        "_plan_id_counter": 0,
        "_active_plan_id": None,
        "_active_plan_control_source": "unknown",
        # S3：测试替身未注入安装锚点；缺失时投影退化（保留手动字段语义）。
        "_active_buffer_start_step": None,
        "_active_hit_step": None,
        "_last_plan_outcome": "ok",
        "_last_plan_far_policy": "jt",
        "_last_plan_solver_step_policy": "line_search",
        "_last_plan_objective_id": "",
        "_last_plan_formula_version": "",
        # B1/T2：既有测试替身不注入热启动字段，缺省视为“无来源”。
        "_warm_start_source": None,
        "_warm_start_installed_step": None,
        # I1：测试替身未注入执行安全回调；缺省视为无（生产组装会显式注入）。
        "_execution_candidate_validator": None,
        "_execution_safety_factory": None,
        "_execution_candidate_initializer": None,
        # S3：显式 timing 实验模式的回合级字段缺省值（旧路径从不读写）。
        "_timing_spec": None,
        "_timed_served": False,
        "_timed_clock": 0.0,
        "_timed_release_runtime_s": 0.0,
        "_timed_deadline_step": 0,
        "_timed_main_cutoff_step": 0,
        "_timed_last_submit_step": None,
        "_timed_stop_reason": None,
        "_timed_awaiting_first": False,
        "_timed_first_response_pending": False,
        "_timed_has_accepted_plan": False,
        "_timed_jt_active": False,
        "_timed_generation": 0,
        "_timed_applied_request_ids": frozenset(),
        "_timed_request_outcomes": MappingProxyType({}),
        "_deferred_ball_vel": None,
    }

    def __getattr__(self, name: str) -> Any:
        """为未初始化实例提供 T8 字段的只读缺省值（不掩盖其他属性错误）。"""
        defaults = type(self)._LAZY_DEFAULTS
        if name in defaults:
            return defaults[name]
        raise AttributeError(
            f"{type(self).__name__!s} 对象没有属性 {name!r}"
        )

    def _objective_injection(self) -> dict[str, Any]:
        """构造 do_replan 的目标注入关键字（无注入时返回空以保持兼容）。"""
        if self._objective_factory is None and self._objective_inputs is None:
            return {}
        return {
            "objective_factory": self._objective_factory,
            "objective_inputs": self._objective_inputs,
        }

    def start(self, ball_pos: np.ndarray, ball_vel: np.ndarray,
              arm_state: np.ndarray, *,
              ball_estimate: BallEstimate | None = None) -> None:
        """首次同步规划。

        计算击球方向 → 首次 do_replan（直接消费 MPCConfig）→ 初始化 buffer。

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)；NQ/NV 由环境决定（R1D 7、RM65 6）。
            ball_estimate: 生成 ``ball_pos``/``ball_vel`` 的同一估计快照；
                仅写入请求的最小溯源标量（真值路径保持 ``None``）。

        Raises:
            RuntimeError: 上一代后台规划线程仍在运行（重复 start 被拒，
                沿用 ``AsyncReplanner.start()`` 既有合同）。拒绝发生在任何
                回合级状态改写之前，正在运行的回合保持原样。
        """
        # MC-04(a)：重复 start 必须被拒绝（沿用 AsyncReplanner 既有合同），
        # 且拒绝发生在任何回合级状态被改写之前——不得破坏正在运行的回合。
        self._raise_if_start_blocked()
        self._begin_episode_init(ball_pos, ball_vel, arm_state)
        first_request = self._build_first_request(
            ball_pos, ball_vel, arm_state, ball_estimate=ball_estimate,
        )
        result = self._solve_first_plan(first_request)
        outcome = self._install_first_plan(
            result, ball_pos=ball_pos, ball_vel=ball_vel, accepted_step=0,
        )
        if outcome != "applied":
            return

        # 9.5 R1D 工厂路径：首次同步规划完成后启动后台规划线程
        # （此后 step() 的重规划在独立 env_plan/data/solver 上进行）。
        # 同步模式即便持有工厂也不启动后台线程（T0 同步行为不变）。
        self._start_async_worker_if_needed()

        # 10. 异步模式首次提交 → ReplanMode.submit（V11 行 1394-1409）
        self._submit_async_first_request_if_needed(
            ball_pos, ball_vel, arm_state, ball_estimate=ball_estimate,
        )

        logger.info(
            "MPCController.start 完成: k_hit=%d, p_hit=%s, buffer=%d",
            self._k_hit, np.round(self._p_hit, 3), len(self._U_buffer),
        )

    def _raise_if_start_blocked(self) -> None:
        """MC-04 启动守卫：重复 start / 异步缺执行安全工厂必须拒绝。

        Raises:
            RuntimeError: 上一代规划线程未退出，或异步路径缺少 worker 专属
                ``execution_safety_factory``。拒绝发生在任何回合级状态改写
                之前。
        """
        if self._episode_started or (
            self._replanner is not None and self._replanner.is_running
        ):
            raise RuntimeError("上一代规划线程尚未退出，拒绝启动新代")
        if self._config.async_mode and (
            self._execution_candidate_validator is not None
            or self._execution_candidate_initializer is not None
        ) and self._execution_safety_factory is None:
            raise RuntimeError(
                "异步路径已注入执行安全候选回调，但缺少 worker 专属 "
                "execution_safety_factory；禁止让 worker 绕过执行准入"
            )

    def _begin_episode_init(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
    ) -> None:
        """回合级公共初始化：重置状态 → 方向 → ReplanState → env_plan 就绪。

        旧 ``start`` 与显式 timing 的延迟首响应共用本 helper，保证初始化
        事实只有一份；不在本 helper 内求解/安装任何计划结果。

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]。
        """
        replanner = getattr(self, "_replanner", None)
        if replanner is not None:
            replanner.set_execution_safety_factory(
                self._execution_safety_factory
            )
        self._reset_episode_state()
        self._episode_started = True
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
                # T0 RM65 同步/异步共用延迟构造规划环境；同步模式没有
                # worker 请求，只构造 env_plan，不启动空转线程。
                if bool(getattr(self._config, "async_mode", False)):
                    self._replanner.start()
                self._replanner._ensure_env_plan()
            else:
                # R1D 工厂路径：主线程先创建独立 env_plan，首次同步规划
                # 完成后再启动后台线程（避免线程在首 plan 期间争用/空转）。
                self._replanner._ensure_env_plan()

    def _build_initial_plan_request(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        step: int = 0,
        timed_generation: bool = False,
        ball_estimate: BallEstimate | None = None,
        is_first_plan: bool = True,
    ) -> PlanRequest:
        """构造首计划/延迟重提请求的公共装配（S3 单一来源）。

        请求的 ``step`` 是发球后绝对物理步 ``n``，``k_hit_current`` 取剩余
        期限 ``max(1, total_horizon - n)``：绝对步与剩余量只在这里换算一次，
        下游不再叠加偏移。真值路径 ``n=0`` 时字段与旧实现逐字一致。

        Args:
            ball_pos: 本请求起点的球位置 (3,)。
            ball_vel: 本请求起点的球速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]。
            step: 发球后已完成的绝对物理步 ``n``。
            timed_generation: 是否写显式 timing 规划代际（旧首请求保持 0）。
            ball_estimate: 生成该请求的同一估计快照；仅写最小溯源标量。
            is_first_plan: 是否为首次规划（重规划请求置 ``False``）。

        Returns:
            首计划 :class:`PlanRequest`。
        """
        assert self._replan_state is not None
        n = max(0, int(step))
        remaining = max(1, int(self._config.total_horizon) - n)
        sample_id: tuple[int, int] | None = None
        observed_at: float | None = None
        state_at: float | None = None
        source: str | None = None
        if ball_estimate is not None:
            sample_id = (
                int(ball_estimate.sample_id[0]),
                int(ball_estimate.sample_id[1]),
            )
            observed_at = float(ball_estimate.observed_at)
            state_at = float(ball_estimate.state_at)
            source = str(ball_estimate.source)
        return PlanRequest(
            x_current=arm_state.copy(),
            ball_pos=ball_pos.copy(),
            ball_vel=ball_vel.copy(),
            step=n,
            k_hit_current=remaining,
            U_prev=np.zeros((0, self._NU)),
            p_hit_current=ball_pos.copy(),
            v_hit_desired=self._v_hit_desired.copy(),
            n_des_current=self._d_hat.copy(),
            d_hat=self._d_hat.copy(),
            is_first_plan=bool(is_first_plan),
            generation=(
                int(getattr(self, "_timed_generation", 0))
                if timed_generation
                else 0
            ),
            ball_sample_id=sample_id,
            ball_observed_at=observed_at,
            ball_state_at=state_at,
            ball_source=source,
        )

    def _build_first_request(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: BallEstimate | None = None,
    ) -> PlanRequest:
        """构造首计划请求（step=0、is_first_plan=True）。

        Args:
            ball_pos: 球位置 (3,)。
            ball_vel: 球速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]。
            ball_estimate: 生成球的同一估计快照（仅写最小溯源标量）。

        Returns:
            首计划 :class:`PlanRequest`（字段与旧 start 逐字一致）。
        """
        return self._build_initial_plan_request(
            ball_pos, ball_vel, arm_state, ball_estimate=ball_estimate,
        )

    def _solve_first_plan(
        self,
        request: PlanRequest,
        *,
        frozen_state: ReplanState | None = None,
    ) -> PlanResult:
        """求解首计划（只求解与记录耗时，不安装、不写 buffer）。

        Args:
            request: 首计划请求。
            frozen_state: 冻结的 ReplanState 副本；``None`` 时使用控制器自身
                的实时 ``_replan_state``（旧同步 start 路径）。延迟首响应必须
                传冻结副本，避免候选求解改写主机状态。

        Returns:
            do_replan 产出的 :class:`PlanResult`。
        """
        env_plan = (
            self._replanner.env_plan
            if self._replanner is not None
            else self._env
        )
        assert env_plan is not None, "env_plan 未就绪"
        state = self._replan_state if frozen_state is None else frozen_state
        assert state is not None
        t_replan_start = time.perf_counter()
        injection = self._objective_injection()
        result = do_replan(
            request, env_plan,
            state, self._config,
            self._frozen_robot_limits, self._solver,
            candidate_validator=self._execution_candidate_validator,
            candidate_initializer=self._execution_candidate_initializer,
            **injection,
        )
        t_replan_ms = (time.perf_counter() - t_replan_start) * 1000
        logger.info(
            "REPLAN step=%d k_hit=%d iters=%d horizon=%d t=%.0fms",
            request.step, result.k_hit_new, result.iters_plan,
            result.horizon_plan, t_replan_ms,
        )
        return result

    def _install_first_plan(
        self,
        result: PlanResult,
        *,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        accepted_step: int,
    ) -> str:
        """安装首计划结果（含终止/不可达处理），旧 start 与延迟首响应共用。

        Args:
            result: 首计划求解结果。
            ball_pos: 球位置（用于不可达日志）。
            ball_vel: 球速度（refine 建议输入；旧 start 行为不变）。
            accepted_step: 接纳时的绝对物理步（旧 start 为 0）。

        Returns:
            ``"applied"`` / ``"error"`` / ``"unreachable"``。
        """
        # 6. 终止结果处理（同步路径同样消费 outcome：error/unreachable 可见终止）
        outcome = self._result_outcome(result)
        self._last_plan_outcome = outcome
        plan_id = self._record_plan_attempt(result, accepted_step)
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
            return "error"
        if outcome == "unreachable" or result.ball_unreachable:
            self._last_plan_outcome = "unreachable"
            self._ball_unreachable = True
            self._done = True
            self._planning_error = (
                getattr(result, "failure_reason", None) or "ball_unreachable"
            )
            logger.warning("MPCController.start: 球不可达, ball_pos=%s", ball_pos)
            return "unreachable"

        # 7. 更新规划状态（V11 行 1373-1392）
        state = self._replan_state
        if state is None:  # 防御：helper 契约要求上一阶段已创建 ReplanState
            raise RuntimeError("首计划安装前缺少 ReplanState")
        state.is_first_plan = False
        state.k_hit_new = result.k_hit_new
        state.p_hit_new = result.p_hit_new.copy()
        state.v_ball_hit_new = result.v_ball_hit_new.copy()
        state.current_n_des = result.n_des_new.copy()
        state.U_prev = result.U_prev.copy()

        self._k_hit = result.k_hit_new
        self._p_hit = result.p_hit_new.copy()
        self._v_ball_hit = result.v_ball_hit_new.copy()
        self._n_des = result.n_des_new.copy()
        self._U_prev = result.U_prev.copy()
        self._freeze_plan_target_arrays()

        # 8. refine_hit_point 初始过滤 → HitPointRefiner（V11 行 1590 调用点）
        # B-007：refine 只产出建议（_refine_suggestion + REFINE_SUGGEST 日志），
        # 控制事实（_p_hit/_k_hit/_replan_state/buffer）只来自本次求解结果。
        refine_result = self._refine_preserving_live_env(
            ball_pos=ball_pos, ball_vel=ball_vel,
            p_hit=self._p_hit, k_hit=self._k_hit,
            remaining=self._config.total_horizon,
            arm_state=self._x_current,
            robot_limits=getattr(
                self,
                "_frozen_robot_limits",
                getattr(self, "_robot_limits", None),
            ),
        )
        self._refine_suggestion = refine_result
        logger.info(
            "REFINE_SUGGEST start step=%d solved=(p_hit=%s, k_hit=%d) "
            "suggest=(p_hit=%s, k_hit=%d) refine=%s applied=False",
            accepted_step, np.round(self._p_hit, 4), self._k_hit,
            np.round(refine_result.p_hit, 4), refine_result.k_hit,
            refine_result.log,
        )

        # 9. 初始化 buffer（V11 行 1381-1382）
        self._U_buffer = result.U_buffer.copy()
        self._accept_plan(
            result, accepted_step, plan_id=plan_id,
            accepted_prefix_len=len(self._U_buffer), source_offset=0,
        )
        # B1/T2：首计划也是真实安装来源，覆盖上一回合遗留后登记。
        self._install_warm_start_source(
            result, accepted_step, source_kind="first_plan",
        )
        self._step_count = accepted_step
        self._mpc_horizon = self._config.total_horizon
        return "applied"

    def _start_async_worker_if_needed(self) -> None:
        """R1D 工厂路径 + 真实异步模式：首计划完成后启动后台线程并刷新代际。"""
        if (
            self._replanner is not None
            and self._planning_env_factory is not None
            and self._config.async_mode
        ):
            self._replanner.start()
            # R1-S03：worker.start() 开启新一代（generation+1）；首计划来源
            # 登记发生在 start 之前，必须把来源代际刷新到当前 worker 代，
            # 否则同一回合内的 remaining() 会因代际不符返回空窗口。
            self._refresh_warm_start_generation(0)

    def _submit_async_first_request_if_needed(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: BallEstimate | None = None,
    ) -> None:
        """真实异步模式：首计划安装后提交第一次重规划请求。"""
        if self._config.async_mode:
            self._replan_mode.submit(
                self._build_replan_request(
                    ball_pos, ball_vel, arm_state, step=0,
                    ball_estimate=ball_estimate,
                )
            )

    def begin_deferred_start(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: BallEstimate | None = None,
        origin_step: int = 0,
    ) -> PlanRequest:
        """显式 timing 延迟首响应的起点：只初始化并交付首请求。

        与 ``start`` 共用初始化/请求构造事实，但**不求解、不安装**；候选
        求解与可见性由 ``assembly.InitialResponse`` 在虚拟延迟后驱动。
        S3 起支持感知快照路径：``origin_step=n`` 表示请求从发球后绝对物理
        步 ``n`` 开始，``k_hit_current`` 取剩余期限 ``H-n``；真值路径
        （``ball_estimate is None`` 且 ``origin_step == 0``）与旧实现逐字一致。

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]。
            ball_estimate: 生成该请求的同一估计快照（仅写最小溯源标量）。
            origin_step: 发球后已完成的绝对物理步 ``n``（真值路径恒 0）。

        Returns:
            首计划 :class:`PlanRequest`；调用方应把 ``deepcopy(_replan_state)``
            作为冻结状态交给候选求解。

        Raises:
            RuntimeError: 重复 start / 真实异步模式（timing 模式禁止）。
        """
        self._raise_if_start_blocked()
        if bool(getattr(self._config, "async_mode", False)):
            raise RuntimeError(
                "显式 timing 延迟首响应不支持真实异步模式（async_mode=True）"
            )
        origin = max(0, int(origin_step))
        self._begin_episode_init(ball_pos, ball_vel, arm_state)
        # 冻结首请求的球速，供后续 accept_timed_result 的 refine 建议使用。
        self._deferred_ball_vel = ball_vel.copy()
        if ball_estimate is None and origin == 0:
            return self._build_first_request(ball_pos, ball_vel, arm_state)
        return self._build_initial_plan_request(
            ball_pos,
            ball_vel,
            arm_state,
            step=origin,
            timed_generation=True,
            ball_estimate=ball_estimate,
        )

    def solve_deferred_start(
        self,
        request: PlanRequest,
        *,
        frozen_state: ReplanState | None = None,
    ) -> PlanResult:
        """求解延迟首请求（只求解，不安装、不记账）。

        Args:
            request: ``begin_deferred_start`` 返回的首请求。
            frozen_state: 冻结 ReplanState 副本；``None`` 时深拷贝控制器当前
                ``_replan_state``，避免候选求解改写主机状态。

        Returns:
            :class:`PlanResult`（含调用方写入的 ``timing``）。
        """
        state = (
            frozen_state
            if frozen_state is not None
            else copy.deepcopy(self._replan_state)
        )
        # R2-05：首计划真实求解 wall 时长（报告 request_id=0 事件用）。
        solve_start = time.perf_counter()
        result = self._solve_first_plan(request, frozen_state=state)
        self._timed_first_plan_wall_s = max(
            0.0, time.perf_counter() - solve_start,
        )
        # R2-05：request_id=0 的提交事实（真实 perf_counter 求解 wall 由
        # accept 时的 timing 补齐；此处记录提交起点与 wall 来源标记）。
        self._record_timed_request_outcome(
            0,
            "submitted",
            extra={
                "submit_runtime_s": 0.0,
                "submit_step": 0,
                "origin_step": 0,
                "origin_runtime_s": 0.0,
                "solver_wall_s": float(self._timed_first_plan_wall_s),
                "wall_source": "perf_counter",
            },
        )
        return result

    def _record_timed_request_outcome(
        self,
        request_id: int | None,
        decision: str,
        reject_reason: str | None = None,
        *,
        physical_step: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """记录单个请求的接纳/拒收结局（R2-05：每请求完整账本事实）。

        除决策/拒绝原因/代际外，当当前正在接纳某个延迟结果时（
        ``_timed_accept_timing`` 已设置）自动补齐 submit/ready/visible/
        apply 时间与 origin 规划起点，供 execution 生成 ``requests`` 账本；
        ``extra`` 用于补充 plan_id、安装前缀哈希等安装事实。

        Args:
            request_id: 请求号；None/负数表示未知请求，不记录。
            decision: ``applied`` / ``ignored`` / ``rejected`` / ``submitted``。
            reject_reason: 拒收原因（仅 ignored/rejected 使用）。
            physical_step: 决策发生边界（物理步），未知时 None。
            extra: 附加事实（plan_id/install_offset/source_prefix_sha256 等）。
        """
        if request_id is None:
            return
        rid = int(request_id)
        if rid < 0:
            return
        current = getattr(self, "_timed_request_outcomes", None)
        merged: dict[int, dict[str, Any]] = (
            dict(current) if isinstance(current, Mapping) else {}
        )
        entry: dict[str, Any] = {
            "request_id": rid,
            "decision": str(decision),
            "reject_reason": (
                None if reject_reason is None else str(reject_reason)
            ),
            "generation": int(getattr(self, "_timed_generation", 0)),
            "physical_step": (
                None if physical_step is None else int(physical_step)
            ),
        }
        timing = getattr(self, "_timed_accept_timing", None)
        if timing is not None:
            origin_step = int(timing.origin_step)
            submitted = float(timing.submitted_runtime_s)
            ready = float(timing.ready_runtime_s)
            # R3-04.2：ready 只是“最早可交付”承诺；visible/apply 必须是宿主
            # 真实接纳边界（物理步 n 对应运行时），拒绝/过期时亦然。
            host_runtime = getattr(
                self, "_timed_accept_host_runtime_s", None,
            )
            if host_runtime is None:
                host_runtime = float(
                    getattr(self, "_timed_clock", ready)
                )
            apply_step = (
                None if physical_step is None else int(physical_step)
            )
            entry.update(
                {
                    "submit_runtime_s": submitted,
                    "submit_step": origin_step,
                    "origin_step": origin_step,
                    "origin_runtime_s": submitted,
                    "ready_runtime_s": ready,
                    "visible_runtime_s": float(host_runtime),
                    "apply_runtime_s": float(host_runtime),
                    "apply_step": apply_step,
                    "boundary_source": "host_physical_step",
                }
            )
        if extra:
            for key, value in extra.items():
                if value is not None:
                    entry[str(key)] = value
        # 保留先前“已提交/已求解”阶段记录的真实 wall 等事实（R2-05）。
        existing = merged.get(rid)
        if isinstance(existing, Mapping):
            entry = {**existing, **entry}
        merged[rid] = entry
        self._timed_request_outcomes = merged

    def accept_timed_result(
        self,
        result: PlanResult,
        *,
        physical_step: int,
        host_runtime_s: float | None = None,
    ) -> str:
        """安装延迟可见的首计划结果（按发球绝对物理步裁前缀）。

        只处理首计划接纳：旧代结果先拒收；error/unreachable 锁存终止；
        过期/空前缀/负 elapsed 拒收并记录诊断，不安装任何字段。

        Args:
            result: 延迟可见的首计划结果（``timing.origin_step`` 指示轨迹起点）。
            physical_step: 接纳时刻的绝对物理步 n（发球后已完成步数）。
            host_runtime_s: 宿主真实接纳/可见边界运行时（秒）；None 时按
                ``发球运行时 + n*dt`` 推导。不得用 ready 时间冒充真实可见时间
                （R3-04.2）。

        Returns:
            ``"applied"`` / ``"ignored"`` / ``"error"`` / ``"unreachable"``。
        """
        outcome = self._result_outcome(result)
        step = max(0, int(physical_step))
        timing = getattr(result, "timing", None)
        # R3-04.2：真实接纳/可见边界由宿主传入；None 时按绝对物理步推导，
        # 绝不使用 ready 时间或过期虚拟时钟冒充可见边界。
        if host_runtime_s is None:
            host_runtime = float(
                getattr(self, "_timed_release_runtime_s", 0.0)
                + step * float(getattr(self._config, "dt", 0.0) or 0.0)
            )
        else:
            host_runtime = float(host_runtime_s)
        self._timed_accept_host_runtime_s = host_runtime
        # R2-05：本次接纳上下文的提交/可见/起点时间，供逐请求账本自动补齐。
        self._timed_accept_timing = timing
        request_id = (
            int(getattr(timing, "request_id", -1))
            if timing is not None
            else -1
        )
        # R1-05：同一请求结果只接纳一次；重复消费不得改写活动计划/缓冲。
        if request_id >= 0 and request_id in self._timed_applied_request_ids:
            self._record_async_rejection(
                result, step, "timed_duplicate_request",
                source="U_buffer",
                source_len=len(getattr(result, "U_buffer", ())),
            )
            self._last_plan_outcome = "stale"
            self._record_timed_request_outcome(
                request_id,
                "ignored",
                "timed_duplicate_request",
                physical_step=step,
            )
            return "ignored"
        # 旧代/过期结果不得进入任何接纳分支（规范 §2.2/§3.2 情况①—④）。
        result_generation = int(getattr(result, "generation", 0))
        current_generation = int(getattr(self, "_timed_generation", 0))
        if result_generation != current_generation:
            self._record_async_rejection(
                result, step, "timed_generation",
                source="U_buffer",
                source_len=len(getattr(result, "U_buffer", ())),
            )
            self._last_plan_outcome = "stale"
            self._record_timed_request_outcome(
                request_id,
                "ignored",
                "timed_generation",
                physical_step=step,
            )
            return "ignored"
        # 当前代响应已到达（无论接纳/拒收），首响应不再处于“等待中”。
        self._timed_first_response_pending = False
        if outcome == "error":
            self._last_plan_outcome = "error"
            self._timed_stop_reason = "planner_error"
            self._record_plan_attempt(result, step)
            self._planning_failed = True
            self._planning_error = (
                getattr(result, "error", None)
                or getattr(result, "failure_reason", None)
                or "planner_error"
            )
            self._done = True
            logger.error(
                "MPCController.accept_timed_result: 规划异常终止, error=%s",
                self._planning_error,
            )
            self._record_timed_request_outcome(
                request_id,
                "rejected",
                "planner_error",
                physical_step=step,
            )
            return "error"
        if outcome == "unreachable" or bool(
            getattr(result, "ball_unreachable", False)
        ):
            self._last_plan_outcome = "unreachable"
            self._timed_stop_reason = "unreachable"
            self._record_plan_attempt(result, step)
            self._ball_unreachable = True
            self._done = True
            self._planning_error = (
                getattr(result, "failure_reason", None) or "ball_unreachable"
            )
            logger.warning("MPCController.accept_timed_result: 球不可达")
            self._record_timed_request_outcome(
                request_id,
                "rejected",
                "ball_unreachable",
                physical_step=step,
            )
            return "unreachable"

        origin_step = (
            int(getattr(timing, "origin_step", 0)) if timing is not None else 0
        )
        # 延迟首响应按规范 §3.2 使用同步 U_buffer（可执行序列）作来源，
        # 不拿 U_mpc_full 换取免费的未来控制。
        source = result.U_buffer
        source_len = len(source)
        # S2：候选有效窗口（负 elapsed → 源耗尽 → 击球期限）由共同函数
        # 判定；本接纳点只把共同原因映射为原 timed 原因码并记录诊断。
        window = remaining_plan_window(
            origin_step=origin_step,
            current_step=step,
            source_length=source_len,
            k_hit=int(result.k_hit_new),
        )
        if window.rejection is not None:
            reason = _TIMED_WINDOW_REJECTION_CODES[window.rejection]
            self._record_async_rejection(
                result, step, reason, elapsed=window.elapsed_steps,
                source="U_buffer", source_len=source_len,
            )
            self._last_plan_outcome = "stale"
            self._record_timed_request_outcome(
                request_id,
                "ignored",
                reason,
                physical_step=step,
            )
            return "ignored"

        elapsed = window.elapsed_steps
        u_shifted = source[elapsed:]
        self._last_plan_outcome = "ok"
        self._k_hit = max(1, int(result.k_hit_new) - elapsed)
        self._apply_plan_fields(result)
        assert self._replan_state is not None
        self._replan_state.is_first_plan = False
        # refine 只产出建议（与旧 start 语义一致），控制事实来自求解结果。
        ball_vel = getattr(self, "_deferred_ball_vel", None)
        refine_result = self._refine_preserving_live_env(
            ball_pos=self._p_hit.copy(),
            ball_vel=(
                np.zeros(3) if ball_vel is None else np.asarray(ball_vel).copy()
            ),
            p_hit=self._p_hit, k_hit=self._k_hit,
            remaining=self._config.total_horizon,
            arm_state=self._x_current,
            robot_limits=getattr(
                self,
                "_frozen_robot_limits",
                getattr(self, "_robot_limits", None),
            ),
        )
        self._refine_suggestion = refine_result
        logger.info(
            "REFINE_SUGGEST timed step=%d solved=(p_hit=%s, k_hit=%d) "
            "suggest=(p_hit=%s, k_hit=%d) refine=%s applied=False",
            step, np.round(self._p_hit, 4), self._k_hit,
            np.round(refine_result.p_hit, 4), refine_result.k_hit,
            refine_result.log,
        )
        self._U_buffer = u_shifted.copy()
        self._async_prefix_len = len(self._U_buffer)
        self._async_short_prefix = False
        plan_id = self._record_plan_attempt(result, step)
        self._accept_plan(
            result, step, plan_id=plan_id,
            accepted_prefix_len=len(self._U_buffer), source_offset=elapsed,
        )
        self._install_warm_start_source(
            result, step, source_kind="first_plan",
        )
        self._timed_has_accepted_plan = True
        self._timed_awaiting_first = False
        # R1-03：接纳只记录安装事实，不回拨绝对物理步；物理步由 step() 的
        # 显式 physical_step 驱动，避免下一控制边界重复使用同一步。
        if request_id >= 0:
            self._timed_applied_request_ids = set(
                self._timed_applied_request_ids
            ) | {int(request_id)}
        solver_wall = getattr(result, "solve_wall_s", None)
        self._record_timed_request_outcome(
            request_id,
            "applied",
            physical_step=step,
            extra={
                "plan_id": int(plan_id),
                "install_offset": int(elapsed),
                "accepted_prefix_len": len(u_shifted),
                "source_prefix_sha256": _sha256_controls(u_shifted),
                "solver_control_hash": getattr(
                    result, "solver_control_hash", None
                ),
                "installed_source_hash": getattr(
                    result, "installed_source_hash", None
                ),
                "solver_wall_s": (
                    None if solver_wall is None else float(solver_wall)
                ),
                "wall_source": "perf_counter",
            },
        )
        self._mpc_horizon = self._config.total_horizon
        # R1-05：首响应占用请求号 0；后续重规划请求号必须从 1 起唯一递增。
        # 把已接纳请求号回写为模式的下一号，避免“首响应 0 + 重规划从 0”
        # 在同一回合内产生重复号（也覆盖测试替身/旧配置入口）。
        if request_id >= 0:
            reserve = getattr(self._replan_mode, "reserve_request_id", None)
            if callable(reserve):
                reserve(int(request_id) + 1)
        logger.info(
            "MPCController.accept_timed_result: applied step=%d origin=%d "
            "k_hit=%d prefix=%d",
            step, origin_step, self._k_hit, len(self._U_buffer),
        )
        return "applied"

    def advance_timed_clock(self, runtime_s: float) -> None:
        """推进显式 timing 模式的虚拟运行时钟（只影响结果可见性）。

        发球前的逻辑等待与发球后的绝对物理步边界都由回合宿主调用本方法
        推进虚拟时间；未到 ``ready_runtime_s`` 的候选结果保持不可见，不
        提前安装、不泄漏目标。

        Args:
            runtime_s: 虚拟运行时间（秒），从回合开始计，必须单调不减。

        Raises:
            RuntimeError: 当前控制器未启用显式 timing 模式。
            TypeError: ``runtime_s`` 不是有限实数。
            ValueError: ``runtime_s`` 为负或小于已推进时钟。
        """
        if self._timing_spec is None:
            raise RuntimeError(
                "advance_timed_clock 仅用于显式 timing 模式"
            )
        mode = self._replan_mode
        advance_to = getattr(mode, "advance_to", None)
        if advance_to is None:
            raise RuntimeError(
                "当前重规划模式不支持虚拟时钟（非 DelayedReplanMode）"
            )
        advance_to(validate_runtime_s(runtime_s, name="runtime_s"))

    def submit_timed_retry(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        physical_step: int = 0,
        ball_estimate: BallEstimate | None = None,
    ) -> bool:
        """发球前首包普通拒绝后的重提（从当前观测、原预算剩余量）。

        只在尚未接受任何计划、重规划模式空闲时提交；请求仍是“首计划”
        语义（``is_first_plan=True``），使用当前球/臂观测与原始预算剩余
        量，不复用被拒结果的目标/热启动。重复调用不消耗请求序号。

        Args:
            ball_pos: 当前球位置 (3,)。
            ball_vel: 当前球速度 (3,)。
            arm_state: 当前臂状态 [q(NQ), qdot(NV)]。
            physical_step: 发球后已完成物理步数；发球前固定 0。
            ball_estimate: 生成球的同一估计快照（仅写最小溯源标量）。

        Returns:
            ``True`` 表示已提交；``False`` 表示已有已接受计划/模式 busy。

        Raises:
            RuntimeError: 当前控制器未启用显式 timing 模式。
        """
        if self._timing_spec is None:
            raise RuntimeError("submit_timed_retry 仅用于显式 timing 模式")
        if bool(getattr(self, "_timed_has_accepted_plan", False)):
            return False
        if self._replan_mode.is_busy():
            return False
        step = int(physical_step)
        request = self._build_timed_first_request(
            ball_pos, ball_vel, arm_state, step, ball_estimate=ball_estimate,
        )
        self._replan_mode.submit(request)
        self._timed_last_submit_step = step
        logger.info(
            "MPCController.submit_timed_retry: submitted step=%d k_hit_current=%d",
            step, self._k_hit,
        )
        return True

    # ──────────────────────────────────────────────────────────────────
    # 显式 timing 实验模式：配置 / 发球激活 / 每步切换（S3）
    # ──────────────────────────────────────────────────────────────────

    def timed_pending_ready_runtime_s(self) -> float | None:
        """返回当前在途 timed 请求的虚拟可见时刻；无在途请求返回 None。"""
        mode = self._replan_mode
        if not isinstance(mode, DelayedReplanMode):
            return None
        pending = getattr(mode, "_pending", None)
        timing = getattr(pending, "timing", None)
        if timing is None:
            return None
        return float(timing.ready_runtime_s)

    def poll_timed_service_result(self, *, physical_step: int) -> str:
        """只消费可见 timed 结果而不产生控制（发球前规划服务用）。

        W=None 等必须在发球前重提的场景没有物理步推进；本方法把虚拟时钟
        推进到在途请求的可见时刻，消费其结果并按控制器规则接纳。它不提取
        控制、不推进步计数，只返回状态字符串。

        Args:
            physical_step: 当前绝对物理步（发球前恒为 0）。

        Returns:
            ``"none"``（无可见结果）、``"applied"``、``"ignored"``、
            ``"error"`` 或 ``"unreachable"``。

        Raises:
            TypeError: 当前不是延迟重规划模式。
        """
        mode = self._replan_mode
        if not isinstance(mode, DelayedReplanMode):
            raise TypeError("timed 模式需要 DelayedReplanMode")
        if self._timing_spec is None:
            raise RuntimeError("timed 规划服务未配置")
        # R2-01：不得把宿主虚拟时钟快进到 future ready；只消费当前时钟
        # 已真实可见的结果（时钟由宿主按物理步推进）。
        if not mode.has_result():
            return "none"
        result = mode.get_result()
        if result is None:
            return "none"
        dt = float(getattr(self._config, "dt", 0.0) or 0.0)
        host_runtime = float(
            getattr(self, "_timed_release_runtime_s", 0.0)
            + int(physical_step) * dt
        )
        outcome = self._result_outcome(result)
        if outcome in ("error", "unreachable") or bool(
            getattr(result, "ball_unreachable", False)
        ):
            self.accept_timed_result(
                result,
                physical_step=int(physical_step),
                host_runtime_s=host_runtime,
            )
            return "unreachable" if outcome != "error" else "error"
        return str(
            self.accept_timed_result(
                result,
                physical_step=int(physical_step),
                host_runtime_s=host_runtime,
            )
        )

    def configure_timed_mode(self, spec: TimingExperimentSpec) -> None:
        """配置本控制器使用显式 timing 实验模式（``timing=None`` 旧路径不变）。

        必须在回合开始前调用；启用后 ``_make_replan_mode`` 返回
        :class:`DelayedReplanMode`，由 :meth:`activate_timed_serving` 在到期发球
        后激活，并由 :meth:`step` 的 timed 分支接管每步切换。

        Args:
            spec: 冻结的时序实验规格。

        Raises:
            TypeError: ``spec`` 不是 :class:`TimingExperimentSpec`。
            ValueError: 与真实异步模式（``async_mode=True``）同时开启。
            RuntimeError: 回合已经开始。
        """
        if not isinstance(spec, TimingExperimentSpec):
            raise TypeError(
                "configure_timed_mode 需要 TimingExperimentSpec，"
                f"实际 {type(spec).__name__}"
            )
        if bool(getattr(self._config, "async_mode", False)):
            raise ValueError(
                "显式 timing 模式禁止与真实异步模式（async_mode=True）同时开启"
            )
        if bool(getattr(self, "_episode_started", False)):
            raise RuntimeError("回合已开始，禁止切换到显式 timing 模式")
        self._timing_spec = spec
        self._replan_mode = self._make_replan_mode()

    def activate_timed_serving(
        self,
        release_runtime_s: float,
        *,
        physical_step: int = 0,
        main_cutoff_step: int | None = None,
        first_response_pending: bool = True,
    ) -> None:
        """发球逻辑时刻到达：激活显式 timing 的绝对物理步时间轴。

        发球后所有切换按“发球起已完成物理步数 n”驱动；虚拟时钟只为延迟
        可见性服务（``r = release_runtime_s + n*dt``），不反向影响物理步。
        等待首计划不重置原规划期限（主控制截止仍为 total_horizon）。

        Args:
            release_runtime_s: 发球对应的虚拟运行时刻（秒）。
            physical_step: 发球时刻绝对物理步（当前实现为 0，保留参数）。
            main_cutoff_step: 主控制截止步；``None`` 时取 ``total_horizon``。
            first_response_pending: 首响应是否仍在途（过期/错误后由
                :meth:`accept_timed_result` 清除）。

        Raises:
            RuntimeError: 未配置 timing 模式或重规划模式不可延迟。
            ValueError: 时间/步数非法。
        """
        if self._timing_spec is None:
            raise RuntimeError("未配置 timing 模式，不能激活发球")
        release = validate_runtime_s(release_runtime_s)
        step = int(physical_step)
        if step < 0:
            raise ValueError(f"physical_step 必须非负，实际 {physical_step!r}")
        if not isinstance(self._replan_mode, DelayedReplanMode):
            raise TypeError(
                "timed 模式需要 DelayedReplanMode；请先 configure_timed_mode"
            )
        self._timed_served = True
        self._timed_release_runtime_s = release
        self._timed_clock = release
        mark_served = getattr(self._replan_mode, "mark_served", None)
        if callable(mark_served):
            mark_served()
        self._replan_mode.advance_to(release)
        self._step_count = step
        self._timed_deadline_step = int(self._config.total_horizon)
        cutoff = (
            self._timed_deadline_step
            if main_cutoff_step is None
            else int(main_cutoff_step)
        )
        if cutoff < 0:
            raise ValueError(f"main_cutoff_step 必须非负，实际 {main_cutoff_step!r}")
        self._timed_main_cutoff_step = cutoff
        self._timed_last_submit_step = None
        self._timed_awaiting_first = (
            bool(first_response_pending) and not self._timed_has_accepted_plan
        )
        self._timed_first_response_pending = bool(first_response_pending)
        self._timed_jt_active = False

    @property
    def timed_stop_reason(self) -> str | None:
        """timed 模式已锁存的停止原因（无停止为 None）。"""
        return self._timed_stop_reason

    @property
    def timed_request_ledger(self) -> dict[int, dict[str, Any]]:
        """逐请求账本只读副本（R2-05；request_id 从 0 连续）。

        Returns:
            ``{request_id: 事实字典}`` 的浅拷贝，事实字典为独立副本。
        """
        raw = getattr(self, "_timed_request_outcomes", None)
        if not isinstance(raw, Mapping):
            return {}
        return {
            int(key): dict(value)
            for key, value in raw.items()
            if isinstance(value, Mapping)
        }

    @property
    def timed_has_accepted_plan(self) -> bool:
        """timed 模式是否已接纳过一份有效计划（JT 只允许在接纳之后）。"""
        return self._timed_has_accepted_plan

    @property
    def timed_generation(self) -> int:
        """当前 timed 规划代际（只读整数，供首响应 0 号来源记录使用）。"""
        return int(getattr(self, "_timed_generation", 0))

    @property
    def timed_main_cutoff_step(self) -> int:
        """timed 模式主控制截止步（等待不重置该期限）。"""
        return self._timed_main_cutoff_step

    @property
    def timed_deadline_step(self) -> int:
        """timed 模式首计划规划期限步（= 原 total_horizon）。"""
        return self._timed_deadline_step

    def _build_timed_first_request(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        step: int,
        *,
        ball_estimate: BallEstimate | None = None,
    ) -> PlanRequest:
        """构造 timed 模式重提的首计划请求（从当前观测、原预算剩余量）。

        Args:
            ball_pos: 当前球位置。
            ball_vel: 当前球速度。
            arm_state: 当前臂状态。
            step: 当前绝对物理步 n（发球后已完成步数）。
            ball_estimate: 生成该请求的同一估计快照（仅写最小溯源标量）。

        Returns:
            仍标记 ``is_first_plan=True`` 的首计划请求（真正接纳前一直如此）。
        """
        return self._build_initial_plan_request(
            ball_pos,
            ball_vel,
            arm_state,
            step=step,
            timed_generation=True,
            ball_estimate=ball_estimate,
        )

    def _timed_public_step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        physical_step: int | None,
        *,
        ball_estimate: BallEstimate | None = None,
    ) -> MPCStepResult:
        """timed 模式公共单步入口：显式绝对物理步驱动。

        R1-03：timed 模式不再依赖 ``_step_count`` 自增/回拨推断物理步，
        由回合宿主传入本边界对应物理步 ``n``（发球后已完成物理步数）；
        物理步只能单调前进，回退/非整数一律 fail-closed。

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q, qdot]。
            physical_step: 本控制边界对应的发球后绝对物理步；None 时退化为
                当前 ``_step_count``（兼容测试替身）。
            ball_estimate: 本边界观测球的同一估计快照（来源随请求记录）。

        Returns:
            :class:`MPCStepResult`（timed 阶段/来源标记）。

        Raises:
            ValueError: physical_step 为负或小于已推进的物理步。
        """
        # 上一实际调用边界 p（旧 next_expected - 1）必须在改写 _step_count
        # 之前捕获，供 S4 周期跨越判定使用（缺拍时只按当前边界触发一次）。
        prev_expected = int(self._step_count)
        if physical_step is None:
            n = prev_expected
        else:
            if isinstance(physical_step, bool) or not isinstance(
                physical_step, (int, np.integer),
            ):
                raise ValueError(
                    f"physical_step 必须是整数，实际 {physical_step!r}"
                )
            n = int(physical_step)
        if n < 0:
            raise ValueError(f"physical_step 必须非负，实际 {physical_step!r}")
        if n < prev_expected:
            raise ValueError(
                f"timed 物理步不得倒退：{n} < 已推进 {self._step_count}"
            )
        self._step_count = n
        self._x_current = arm_state.copy()
        result = self._timed_step(
            ball_pos, ball_vel, arm_state, n, ball_estimate=ball_estimate,
            period_prev_boundary=prev_expected - 1,
        )
        # R1-03：timed 单步完成后绝对物理步前进一步（n → n+1）；
        # 接纳结果不得再回拨计数，下一控制边界由宿主显式传入 n+1。
        self._step_count = n + 1
        return result

    def _timed_policy_stop_result(self, arm_state: np.ndarray) -> MPCStepResult:
        """构造已锁存停止的 timed 步结果（hold + policy_stop 相位）。"""
        return MPCStepResult(
            u_cmd=self._hold_control(arm_state),
            phase="policy_stop",
            k_hit=0,
            ball_unreachable=self._ball_unreachable,
            info={"timed_stop_reason": self._timed_stop_reason},
            control_source="policy_stop",
            execution_target=self.execution_target_snapshot(),
        )

    def _consume_visible_timed_results(
        self,
        arm_state: np.ndarray,
        physical_step: int,
        *,
        host_runtime_s: float | None = None,
    ) -> tuple[MPCStepResult | None, bool]:
        """消费当前控制边界所有可见的重规划结果。

        虚拟时钟已推进到边界后调用；单在途模式最多交付一次，但零延迟重提
        可能在同一边界再次可见，故循环消费直到无结果。可见 error/unreachable
        在此锁存终态并返回终止步；普通拒绝/旧代只记诊断不安装。

        Args:
            arm_state: 臂状态 [q, qdot]（终止 hold 用）。
            physical_step: 当前绝对物理步 n。
            host_runtime_s: 当前边界真实运行时（秒），传给接纳账本。

        Returns:
            ``(terminal_result, applied)``：``terminal_result`` 非 None 表示
            已锁存 error/unreachable 终止；``applied`` 表示本边界是否安装过
            新计划。
        """
        applied = False
        while self._replan_mode.has_result():
            result = self._replan_mode.get_result()
            if result is None:
                break
            generation = int(getattr(result, "generation", 0))
            if generation != int(getattr(self, "_timed_generation", 0)):
                self._record_async_rejection(
                    result, int(physical_step), "timed_generation",
                    source="U_buffer",
                    source_len=len(getattr(result, "U_buffer", ())),
                )
                self._last_plan_outcome = "stale"
                continue
            outcome = self._result_outcome(result)
            if outcome in ("error", "unreachable") or bool(
                getattr(result, "ball_unreachable", False)
            ):
                # 当前代计算终态：可见时刻锁存，不重试、不安装。
                self.accept_timed_result(
                    result,
                    physical_step=int(physical_step),
                    host_runtime_s=host_runtime_s,
                )
                return self._terminal_step_result(arm_state), applied
            status = self.accept_timed_result(
                result,
                physical_step=int(physical_step),
                host_runtime_s=host_runtime_s,
            )
            if status == "applied":
                applied = True
                self._timed_has_accepted_plan = True
                self._timed_awaiting_first = False
            if status in ("error", "unreachable"):
                return self._terminal_step_result(arm_state), applied
        return None, applied

    def _timed_step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        sc: int,
        *,
        ball_estimate: BallEstimate | None = None,
        period_prev_boundary: int | None = None,
    ) -> MPCStepResult:
        """timed 模式的一步切换：可见性轮询 → 提交 → 控制选择 → 停止决定。

        顺序严格遵循规范 §2.2/§3.2：先消费本边界可见的新候选（含零延迟
        重提/重规划），再判旧缓冲是否耗尽与停止策略；error/unreachable
        可见即锁存；主控制截止为原 ``total_horizon+follow_through_steps``，
        等待首计划不重置该期限；JT 只在已接纳计划之后使用。

        Args:
            ball_pos: 球当前位置。
            ball_vel: 球当前速度。
            arm_state: 臂状态 [q, qdot]。
            sc: 发球后已完成物理步数 n（本边界）。
            ball_estimate: 本边界观测球的同一估计快照。
            period_prev_boundary: 上一实际调用边界 p（旧 next_expected-1）；
                None 时按连续调用推断为 ``sc-1``（兼容既有单测直接入口）。

        Returns:
            :class:`MPCStepResult`（phase/control_source 显式标记 timed 阶段）。
        """
        assert self._timing_spec is not None
        sc = int(sc)
        prev_boundary = (
            sc - 1 if period_prev_boundary is None else int(period_prev_boundary)
        )
        dt = float(getattr(self._config, "dt", 0.0))
        replan_interval = int(getattr(self._config, "replan_interval", 0) or 0)
        if not isinstance(self._replan_mode, DelayedReplanMode):
            raise TypeError("timed 模式需要 DelayedReplanMode")

        # 0) 已结束（主截止/终止）：保持 hold，不再产生新运动。
        if self._done:
            return MPCStepResult(
                u_cmd=self._hold_control(arm_state),
                phase="done",
                k_hit=0,
                ball_unreachable=self._ball_unreachable,
                info={"timed_stop_reason": self._timed_stop_reason},
                control_source="hold",
                execution_target=self.execution_target_snapshot(),
            )

        # 虚拟时钟只服务延迟可见性；物理切换始终按绝对物理步 n 驱动。
        self._timed_clock = self._timed_release_runtime_s + sc * dt
        self._replan_mode.advance_to(self._timed_clock)
        self._x_current = arm_state.copy()

        # 已锁存的停止决定优先于接纳（R1-07：安全/停止锁存先于新结果消费）。
        if self._timed_stop_reason is not None:
            return self._timed_policy_stop_result(arm_state)

        boundary_runtime = self._timed_release_runtime_s + sc * dt
        # 1) R1-04：先消费本边界可见结果（新候选优先于旧缓冲耗尽/停止判定）。
        terminal, replanned = self._consume_visible_timed_results(
            arm_state, sc, host_runtime_s=boundary_runtime,
        )
        if terminal is not None:
            return terminal

        # 2) 首计划仍等待：到期停止；普通拒绝后按绝对边界从当前观测重提。
        #    无计划时原规划期限优先于主控制截止（等待不重置期限）。
        if not self._timed_has_accepted_plan:
            if sc >= self._timed_deadline_step:
                self._timed_stop_reason = "no_usable_initial_plan"
                return self._timed_policy_stop_result(arm_state)
            submitted = False
            if (
                not self._timed_first_response_pending
                and not self._replan_mode.is_busy()
                and replan_interval > 0
                and self._replan_period_due(sc, prev_boundary)
                and self._timed_last_submit_step != sc
            ):
                request = self._build_timed_first_request(
                    ball_pos, ball_vel, arm_state, sc,
                    ball_estimate=ball_estimate,
                )
                self._replan_mode.submit(request)
                self._timed_last_submit_step = sc
                submitted = True
            # R1-04：零延迟重提在同一边界就绪时立即消费，不得拖到下一步。
            if submitted:
                terminal, applied_now = self._consume_visible_timed_results(
                    arm_state, sc, host_runtime_s=boundary_runtime,
                )
                replanned = replanned or applied_now
                if terminal is not None:
                    return terminal
                if self._timed_stop_reason is not None:
                    return self._timed_policy_stop_result(arm_state)
            if not self._timed_has_accepted_plan:
                return MPCStepResult(
                    u_cmd=self._hold_control(arm_state),
                    phase="waiting",
                    k_hit=0,
                    p_hit=self._p_hit.copy(),
                    n_des=self._n_des.copy(),
                    info={"timed_awaiting_first_plan": True},
                    control_source="startup_hold",
                    execution_target=self.execution_target_snapshot(),
                )

        # 3) 已接纳计划的真实随挥：优先于主截止判断（R2-02）。随挥按原
        #    FollowThroughPolicy 从触发步连续运行 follow_through_steps 步；
        #    随挥完成即正常规划终态（mpc_done，后续由恢复段填满观察）。
        # S3：未激活随挥时先把活动计划投影到当前物理边界 n；已激活随挥的
        # 分支保持冻结值（不越过原随挥/冻结诊断语义）。
        follow_policy = getattr(self, "_follow_through", None)
        if follow_policy is None or not follow_policy.is_active:
            self._project_active_plan_at(sc)
        # R2-02：是否触发由原 FollowThroughPolicy 自身判断（步数=0 时其
        # should_trigger 返回 False），不在此处用配置二次门禁。
        if follow_policy is not None:
            follow_result = self._timed_follow_through_step(
                ball_pos, ball_vel, arm_state, sc,
            )
            if follow_result is not None:
                return follow_result

        # 4) 主控制截止（H + 随挥）：随挥异常未结束时兜底锁存 main_cutoff。
        if sc >= self._timed_main_cutoff_step:
            self._timed_stop_reason = "main_cutoff"
            self._done = True
            return MPCStepResult(
                u_cmd=self._hold_control(arm_state),
                phase="done",
                k_hit=0,
                ball_unreachable=self._ball_unreachable,
                info={"timed_stop_reason": "main_cutoff"},
                control_source="hold",
                execution_target=self.execution_target_snapshot(),
            )

        # 5) 已接纳计划：按发球绝对步的重规划节奏提交下一次请求。
        submitted = False
        if (
            not self._replan_mode.is_busy()
            and replan_interval > 0
            and sc > 0
            and sc < int(self._mpc_horizon)
            and self._replan_period_due(sc, prev_boundary)
            and self._timed_last_submit_step != sc
        ):
            request = self._build_replan_request(
                ball_pos, ball_vel, arm_state, sc,
                ball_estimate=ball_estimate,
            )
            request.generation = int(getattr(self, "_timed_generation", 0))
            self._replan_mode.submit(request)
            self._timed_last_submit_step = sc
            submitted = True

        # 6) R1-04：新候选与旧缓冲耗尽同边界时，先检查新候选再判耗尽。
        if submitted:
            terminal, applied_now = self._consume_visible_timed_results(
                arm_state, sc, host_runtime_s=boundary_runtime,
            )
            replanned = replanned or applied_now
            if terminal is not None:
                return terminal
            if self._timed_stop_reason is not None:
                return self._timed_policy_stop_result(arm_state)

        # 7) 提取当前边界控制（旧有效缓冲优先；耗尽后才按策略决定 JT/停止）。
        accepted_buffer_index: int | None = None
        consumed_plan_id: int | None = None
        if self._buffer_idx < len(self._U_buffer):
            u_cmd = self._U_buffer[self._buffer_idx].copy()
            accepted_buffer_index = self._buffer_idx
            consumed_plan_id = getattr(self, "_active_plan_id", None)
            control_source = getattr(
                self, "_active_plan_control_source", "unknown",
            )
            self._advance_active_buffer_projection()
        elif self._timing_spec.exhaustion_policy == "jt":
            # 首计划之前不得借用旧目标 JT（上面 waiting 分支已返回）。
            if self._k_hit > 0:
                u_cmd = self._jt_control(arm_state)
                # R2-02：原计划耗尽回退来源名保持 buffer_fallback，
                # 并关联最近一次已接受计划（不改 JT 控制公式）。
                control_source = "buffer_fallback"
                consumed_plan_id = getattr(self, "_active_plan_id", None)
                self._timed_jt_active = True
            else:
                u_cmd = self._hold_control(arm_state)
                control_source = "hold"
        else:
            # 停止组：缓冲耗尽即锁存停止决定（结果不消费、不再产出新运动）。
            self._timed_stop_reason = "plan_exhausted"
            return MPCStepResult(
                u_cmd=self._hold_control(arm_state),
                phase="policy_stop",
                k_hit=0,
                info={"timed_stop_reason": "plan_exhausted"},
                control_source="policy_stop",
                execution_target=self.execution_target_snapshot(),
            )

        # S3：剩余击球量由安装锚点按物理边界投影（不独立自减）。
        self._advance_hit_after_boundary(sc)
        phase = self._phase_schedule.classify(self._k_hit)
        return MPCStepResult(
            u_cmd=u_cmd,
            phase=phase,
            k_hit=self._k_hit,
            replanned=replanned,
            p_hit=self._p_hit.copy(),
            n_des=self._n_des.copy(),
            info={
                "effective_far_plan_policy": self._last_plan_far_policy,
                "effective_solver_step_policy": (
                    self._last_plan_solver_step_policy
                ),
                "objective_id": self._last_plan_objective_id,
                "formula_version": self._last_plan_formula_version,
                "timed_jt_active": self._timed_jt_active,
            },
            control_source=control_source,
            plan_id=consumed_plan_id,
            accepted_buffer_index=accepted_buffer_index,
            execution_target=self.execution_target_snapshot(),
        )

    def _timed_follow_through_step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        sc: int,
    ) -> MPCStepResult | None:
        """timed 模式的真实随挥判断（复用原 FollowThroughPolicy）。

        R2-02：显式 timing 模式不得绕开原随挥控制。仅在已接纳计划且原配置
        ``follow_through_steps > 0`` 时检查：触发当步进入随挥；已在随挥则按
        原策略继续；随挥完成后返回 hold/done。返回 None 表示本步不进入随挥。

        Args:
            ball_pos: 球当前位置。
            ball_vel: 球当前速度。
            arm_state: 臂状态 [q, qdot]。
            sc: 发球后已完成物理步数。

        Returns:
            随挥/完成步结果；不需要随挥时返回 None。
        """
        follow_ctx = FollowContext(
            step_count=int(sc),
            mpc_horizon=int(self._mpc_horizon),
            k_hit=self._k_hit,
            arm_state=arm_state,
            ball_pos=ball_pos,
            d_follow=self._d_follow,
            v_hit_desired=self._v_hit_desired,
            env=self._env,
            robot_limits=getattr(
                self,
                "_frozen_robot_limits",
                getattr(self, "_robot_limits", None),
            ),
        )
        cutoff = int(self._timed_main_cutoff_step)
        if not self._follow_through.is_active:
            if self._follow_through.should_trigger(follow_ctx):
                # R3-01：H+follow 绝对截止后不得再返回任何随挥动作。
                if int(sc) >= cutoff:
                    return None
                u_cmd = self._follow_through.compute_control(follow_ctx, 0)
                self._timed_jt_active = False
                return MPCStepResult(
                    u_cmd=u_cmd,
                    phase="follow_through",
                    k_hit=0,
                    p_hit=self._p_hit.copy(),
                    n_des=self._n_des.copy(),
                    info={"follow_step": 0, "timed_follow_through": True},
                    control_source="follow_through",
                    execution_target=self.execution_target_snapshot(),
                )
            return None
        step_in_follow = int(sc) - int(
            self._follow_through.follow_through_start
        )
        if not self._follow_through.is_done(step_in_follow, follow_ctx):
            # R3-01：绝对截止后不得返回随挥动作；完成判定仍按原 “>” 语义。
            if int(sc) >= cutoff:
                return None
            u_cmd = self._follow_through.compute_control(
                follow_ctx, step_in_follow,
            )
            self._timed_jt_active = False
            return MPCStepResult(
                u_cmd=u_cmd,
                phase="follow_through",
                k_hit=0,
                p_hit=self._p_hit.copy(),
                n_des=self._n_des.copy(),
                info={
                    "follow_step": step_in_follow,
                    "timed_follow_through": True,
                },
                control_source="follow_through",
                execution_target=self.execution_target_snapshot(),
            )
        # 随挥完成：保持 hold，回合由宿主按原截止结束（不重复进入随挥）。
        self._done = True
        return MPCStepResult(
            u_cmd=self._hold_control(arm_state),
            phase="done",
            k_hit=0,
            ball_unreachable=self._ball_unreachable,
            info={
                "timed_follow_through": True,
                "timed_stop_reason": "follow_through_done",
            },
            control_source="hold",
            execution_target=self.execution_target_snapshot(),
        )

    def step(self, ball_pos: np.ndarray, ball_vel: np.ndarray,
             arm_state: np.ndarray, *,
             physical_step: int | None = None,
             ball_estimate: BallEstimate | None = None) -> MPCStepResult:
        """一步 MPC 循环。

        1. 检查随挥触发（step_count >= mpc_horizon 或 k_hit <= 1）
        2. 随挥阶段 → 计算随挥控制（PD/IK），返回 phase="follow_through"
        3. MPC 阶段 → 异步/同步重规划 + buffer 提取
        4. 返回 MPCStepResult

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)；NQ/NV 由环境决定（R1D 7、RM65 6）。
            physical_step: 本控制边界对应的发球后绝对物理步 n（S4 后 ordinary
                也接受显式值）；None 时沿内部连续步计数推进。显式值必须是
                非负 int/np.integer，不得倒退或重复，在推进状态/提交/取结果前
                校验失败即报错（bool/浮点按类型错误拒绝）。
            ball_estimate: 本边界观测球的同一估计快照；请求携带最小溯源标量。

        Returns:
            MPCStepResult（含 u_cmd, phase, k_hit 等）。
        """
        # 显式 timing 模式：等待/停止/JT/延迟可见切换全部由
        # _timed_public_step 接管，绝不进入普通随挥或旧异步调度
        # （R1-03/R1-04：随挥分支曾屏蔽可见 error 并越过主截止）。
        if self._timing_spec is not None:
            return self._timed_public_step(
                ball_pos, ball_vel, arm_state, physical_step,
                ball_estimate=ball_estimate,
            )

        # S4：ordinary 也接受显式物理边界 n；bool/负数/回退/重复必须在本步
        # 任何状态更新、轮询与提交之前 fail-closed。None 保持原连续边界语义：
        # 上一实际调用边界 p = 旧 next_expected - 1。
        prev_expected = int(self._step_count)
        if physical_step is None:
            sc = prev_expected
        else:
            if isinstance(physical_step, bool) or not isinstance(
                physical_step, (int, np.integer)
            ):
                raise TypeError(
                    f"physical_step 必须是 int/np.integer，实际 {physical_step!r}"
                )
            sc = int(physical_step)
            if sc < 0:
                raise ValueError(
                    f"physical_step 必须非负，实际 {physical_step!r}"
                )
            if sc < prev_expected:
                raise ValueError(
                    "ordinary 物理步不得倒退或重复："
                    f"{sc} < 下一期望边界 {prev_expected}"
                )
        prev_boundary = prev_expected - 1
        self._step_count = sc + 1
        self._x_current = arm_state.copy()

        # ── 已结束：返回 hold 控制 ──
        if self._done:
            u_hold = self._hold_control(arm_state)
            return MPCStepResult(
                u_cmd=u_hold, phase="done", k_hit=0,
                ball_unreachable=self._ball_unreachable,
                control_source="hold",
                execution_target=self.execution_target_snapshot(),
            )

        # ── 1. 检查随挥触发 → FollowThroughPolicy ──
        # S3：未激活随挥时先把活动计划投影到当前物理边界 n（已激活随挥的
        # 早退分支保持冻结值，不越过原 done/随挥语义）。
        if not self._follow_through.is_active:
            self._project_active_plan_at(sc)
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
            robot_limits=getattr(
                self,
                "_frozen_robot_limits",
                getattr(self, "_robot_limits", None),
            ),
        )
        if not self._follow_through.is_active:
            if self._follow_through.should_trigger(follow_ctx):
                # 触发当步即进入随挥（step_in_follow=0）
                u_cmd = self._follow_through.compute_control(follow_ctx, 0)
                return MPCStepResult(
                    u_cmd=u_cmd, phase="follow_through", k_hit=0,
                    p_hit=self._p_hit.copy(), n_des=self._n_des.copy(),
                    info={"follow_step": 0},
                    control_source="follow_through",
                    execution_target=self.execution_target_snapshot(),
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
                    control_source="follow_through",
                    execution_target=self.execution_target_snapshot(),
                )
            else:
                # 随挥完成
                self._done = True
                u_hold = self._hold_control(arm_state)
                return MPCStepResult(
                    u_cmd=u_hold, phase="done", k_hit=0,
                    control_source="hold",
                    execution_target=self.execution_target_snapshot(),
                )

        # ── 2. MPC 阶段（A3 统一：ReplanMode 调度）──
        # S4：缺拍时周期触发只在当前边界最多一次（n//ri > p//ri），
        # 连续调用与原 sc % replan_interval == 0 逐边界等价。
        need_replan = (
            self._replan_period_due(sc, prev_boundary)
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
            request = self._build_replan_request(
                ball_pos, ball_vel, arm_state, sc,
                ball_estimate=ball_estimate,
            )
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

        # ── 3. 提取 U_buffer（V11 行 1889-1912；行号由安装锚点投影）──
        accepted_buffer_index: int | None = None
        consumed_plan_id: int | None = None
        if self._buffer_idx < len(self._U_buffer):
            u_cmd = self._U_buffer[self._buffer_idx].copy()
            accepted_buffer_index = self._buffer_idx
            consumed_plan_id = getattr(self, "_active_plan_id", None)
            control_source = getattr(self, "_active_plan_control_source", "unknown")
            self._advance_active_buffer_projection()
        else:
            u_cmd = self._compute_buffer_fallback(arm_state)
            control_source = "buffer_fallback"

        # ── 3.5 更新剩余击球量（S3：由安装锚点按物理边界投影，不独立自减）──
        # 不递减则 k_hit 保持在最近一次 replan 的值，随挥永远不触发，
        # 而 post-hit replan 会判定球不可达 → _done=True → 提前结束。
        self._advance_hit_after_boundary(sc)

        # ── 4. 确定阶段 → PhaseSchedule ──
        phase = self._phase_schedule.classify(self._k_hit)

        return MPCStepResult(
            u_cmd=u_cmd, phase=phase, k_hit=self._k_hit,
            replanned=replanned,
            p_hit=self._p_hit.copy(), n_des=self._n_des.copy(),
            info={
                "effective_far_plan_policy": self._last_plan_far_policy,
                "effective_solver_step_policy": (
                    self._last_plan_solver_step_policy
                ),
                "objective_id": self._last_plan_objective_id,
                "formula_version": self._last_plan_formula_version,
            },
            control_source=control_source,
            plan_id=consumed_plan_id,
            accepted_buffer_index=accepted_buffer_index,
            execution_target=self.execution_target_snapshot(),
        )

    def stop(self) -> None:
        """停止后台规划线程并冻结本回合异步诊断快照（幂等）。

        R1-E8：worker 线程从不写 recorder；stop 收尾时由主线程读取
        ``diagnostic_snapshot()``，冻结保存到 ``last_diagnostic_snapshot``，
        并在首次收尾时 duck-type 调用 ``recorder.record_diagnostic`` 一次。
        未构造重规划器时 ``_replanner`` 为 None，仅做诊断冻结。
        """
        self._episode_started = False
        if self._replanner is not None:
            stop_fn = getattr(self._replanner, "stop", None)
            if callable(stop_fn):
                stop_fn()
        self._finalize_diagnostics()

    @property
    def last_diagnostic_snapshot(self) -> Mapping[str, object] | None:
        """stop() 收尾时冻结的诊断快照（reset 后为 None；返回独立副本）。"""
        snapshot = self._diag_state()["last_snapshot"]
        if snapshot is None:
            return None
        return copy.deepcopy(snapshot)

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
    def last_plan_far_policy(self) -> str:
        """最近一次规划实际使用的远段策略（jt/optimize）。"""
        return self._last_plan_far_policy

    @property
    def last_plan_solver_step_policy(self) -> str:
        """最近一次规划实际使用的步长策略（line_search/fixed）。"""
        return self._last_plan_solver_step_policy

    @property
    def last_plan_objective_id(self) -> str:
        """最近一次规划使用的目标 ID（空串表示尚未规划）。"""
        return self._last_plan_objective_id

    @property
    def last_plan_formula_version(self) -> str:
        """最近一次规划使用的目标公式版本（空串表示尚未规划）。"""
        return self._last_plan_formula_version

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

    # ──────────────────────────────────────────────────────────────────
    # 私有方法：T8 目标证据与计划接受
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _objective_report_mapping(result: Any) -> dict[str, object] | None:
        """把 PlanResult 携带的目标报告转为中性 JSON 映射（不可用时 None）。"""
        report = getattr(result, "objective_report", None)
        if report is None:
            return None
        try:
            from src.ilqt.objectives.reporting import objective_report_to_mapping
        except ImportError:
            logger.debug("MPCController: objectives.reporting 不可用，报告不落证据")
            return None
        try:
            return dict(objective_report_to_mapping(report))
        except (TypeError, ValueError):
            logger.warning(
                "MPCController: 目标报告无法映射为中性 payload", exc_info=True,
            )
            return None

    @staticmethod
    def _plan_control_origin(result: Any) -> str:
        """规划结果的控制来源（solver/solver_postprocessed/jt/unknown）。"""
        origin = getattr(result, "control_origin", None)
        if isinstance(origin, str) and origin:
            return origin
        return "solver" if bool(getattr(result, "solver_ok", True)) else "jt"

    # ──────────────────────────────────────────────────────────────────
    # R1-E8：异步诊断快照（controller 侧拒收记录 + 收尾冻结）
    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _optional_int(value: Any) -> int | None:
        """把可选整数宽松转成 int（None/非法值返回 None）。"""
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _diag_state(self) -> dict[str, Any]:
        """惰性获取 controller 侧诊断状态（测试替身不经 __init__ 也安全）。"""
        state = self.__dict__.get("_async_diag_state")
        if state is None:
            state = {
                "rejection_records": [],
                "rejection_reasons": {},
                "rejection_overflow": 0,
                "accepted_plans": 0,
                "last_snapshot": None,
                "recorded": False,
            }
            self.__dict__["_async_diag_state"] = state
        return state

    def _reset_async_diagnostics(self) -> None:
        """清空 controller 侧诊断记录（回合 reset / 重新 start 时调用）。"""
        self.__dict__["_async_diag_state"] = {
            "rejection_records": [],
            "rejection_reasons": {},
            "rejection_overflow": 0,
            "accepted_plans": 0,
            "last_snapshot": None,
            "recorded": False,
        }

    def _record_async_rejection(
        self,
        result: Any,
        step: int,
        reason: str,
        *,
        elapsed: int | None = None,
        source: str | None = None,
        source_len: int | None = None,
    ) -> None:
        """记录一次异步结果拒收（只进诊断快照，不写 attempt/accepted）。"""
        state = self._diag_state()
        reasons: dict[str, int] = state["rejection_reasons"]
        reasons[str(reason)] = int(reasons.get(str(reason), 0)) + 1
        records: list[dict[str, object]] = state["rejection_records"]
        if len(records) < _DIAG_MAX_REJECTION_RECORDS:
            records.append(
                {
                    "reason": str(reason),
                    "step": int(step),
                    "request_step": self._optional_int(
                        getattr(result, "request_step", None)
                    ),
                    "result_generation": self._optional_int(
                        getattr(result, "generation", None)
                    ),
                    "current_generation": int(self._replanner_generation()),
                    "elapsed": None if elapsed is None else int(elapsed),
                    "source": None if source is None else str(source),
                    "source_len": None if source_len is None else int(source_len),
                }
            )
        else:
            state["rejection_overflow"] = int(state["rejection_overflow"]) + 1
        logger.debug(
            "ASYNC_REJECT step=%d reason=%s elapsed=%s source=%s",
            step, reason, elapsed, source,
        )

    def diagnostic_snapshot(self) -> Mapping[str, object]:
        """返回异步诊断快照（worker 合并 + controller 拒收记录，冻结深拷贝）。

        结构（Task 8 诊断合同，schema_version=1）：
        - ``generation``：当前规划代际；
        - ``worker``：``AsyncReplanner.diagnostic_snapshot()`` 的深拷贝；
          无异步后端或后端不支持时为 None；
        - ``controller``：``accepted_plans`` / ``rejected`` /
          ``rejected_by_reason`` / ``rejection_records`` / ``plan_attempts``。

        worker 侧丢弃只留在其自有快照，本方法不把任何拒收结果补入 accepted
        历史；返回结构可安全交给产物层（全 JSON 标量）。
        """
        state = self._diag_state()
        reasons: dict[str, int] = state["rejection_reasons"]
        records: list[dict[str, object]] = state["rejection_records"]
        controller_part: dict[str, object] = {
            "accepted_plans": int(state["accepted_plans"]),
            "rejected": int(sum(int(count) for count in reasons.values())),
            "rejected_by_reason": {
                str(reason): int(count) for reason, count in reasons.items()
            },
            "rejection_records": [dict(record) for record in records],
            "rejection_overflow": int(state["rejection_overflow"]),
            "plan_attempts": int(getattr(self, "_plan_id_counter", 0)),
            "timed_request_outcomes": {
                str(int(key)): dict(value)
                for key, value in sorted(
                    dict(
                        getattr(self, "_timed_request_outcomes", {}) or {}
                    ).items()
                )
            },
        }

        worker_part: dict[str, object] | None = None
        replanner = getattr(self, "_replanner", None)
        snapshot_fn = getattr(replanner, "diagnostic_snapshot", None)
        if callable(snapshot_fn):
            try:
                raw_worker = snapshot_fn()
            except Exception:
                logger.warning(
                    "MPCController.diagnostic_snapshot: worker 快照读取失败",
                    exc_info=True,
                )
            else:
                if raw_worker is not None:
                    worker_part = copy.deepcopy(dict(raw_worker))

        snapshot: dict[str, object] = {
            "schema_version": 1,
            "generation": int(self._replanner_generation()),
            "worker": worker_part,
            "controller": controller_part,
        }
        return copy.deepcopy(snapshot)

    def _finalize_diagnostics(self) -> None:
        """收尾：冻结诊断快照，并由主线程经 duck-type 写 recorder 一次。

        worker 线程从不写 recorder；只有这里（stop 收尾）在确认后端停止后
        读取冻结快照。旧 recorder 没有 ``record_diagnostic`` 时安全跳过。
        """
        state = self._diag_state()
        snapshot = self.diagnostic_snapshot()
        state["last_snapshot"] = snapshot
        if state["recorded"]:
            return
        recorder = getattr(self, "_objective_evidence", None)
        record_diagnostic = getattr(recorder, "record_diagnostic", None)
        if not callable(record_diagnostic):
            return
        try:
            record_diagnostic(snapshot)
        except Exception:
            logger.warning(
                "MPCController: recorder.record_diagnostic 失败，诊断仅保留在内存",
                exc_info=True,
            )
            return
        state["recorded"] = True

    def _record_plan_attempt(self, result: Any, step: int) -> int:
        """记录一次已观察的规划尝试，返回本回合内稳定的 plan_id。

        attempt 只登记真实观察到的规划结果（error/unreachable/正常返回）；
        迟到/失效被丢弃的异步结果不进本记录（recorder 只收主线程事实）。
        """
        # 兼容测试替身：部分既有测试以 __new__ 构造控制器后只注入必要状态，
        # 不经过 __init__，因此新增证据字段必须按缺省值惰性初始化。
        self._plan_id_counter = int(getattr(self, "_plan_id_counter", 0)) + 1
        plan_id = self._plan_id_counter
        evidence = getattr(self, "_objective_evidence", None)
        if evidence is None:
            return plan_id
        record: dict[str, object] = {
            "plan_id": plan_id,
            "request_step": int(getattr(result, "request_step", -1)),
            "accepted_step": int(step),
            "generation": int(getattr(result, "generation", 0) or 0),
            "outcome": self._result_outcome(result),
            "failure_reason": getattr(result, "failure_reason", None),
            "control_origin": self._plan_control_origin(result),
            "objective_id": str(getattr(result, "objective_id", "")),
            "formula_version": str(getattr(result, "formula_version", "")),
            "far_plan_policy": str(getattr(result, "far_plan_policy", "")),
            "solver_step_policy": str(getattr(result, "solver_step_policy", "")),
            "objective_report": self._objective_report_mapping(result),
            # R3-02：球输入快照四溯源标量沿既有 plan_attempt 记录链保留；
            # 旧/缺省路径为 None（unknown），不改变其他键语义。
            "ball_sample_id": getattr(result, "ball_sample_id", None),
            "ball_observed_at": getattr(result, "ball_observed_at", None),
            "ball_state_at": getattr(result, "ball_state_at", None),
            "ball_source": getattr(result, "ball_source", None),
        }
        evidence.record_plan_attempt(record)
        return plan_id

    def _accept_plan(
        self,
        result: Any,
        step: int,
        *,
        plan_id: int,
        accepted_prefix_len: int,
        source_offset: int,
        control_origin: str | None = None,
    ) -> None:
        """登记真实安装事实（不接受=不记录）。

        逐条比对安装事实：只有真正安装进 ``_U_buffer`` 的序列才登记；被拒收/
        过期/重置的候选不调用本方法。S3：活动计划的时间锚点也在此（任何
        recorder/诊断提前返回之前）设置，保证无 recorder 时也正确。

        Args:
            result: PlanResult（或兼容对象）。
            step: 安装时刻的绝对物理步 n（发球后已完成的步数）。
            plan_id: 本回合内稳定的计划编号。
            accepted_prefix_len: 实际安装的控制行数。
            source_offset: 安装序列在来源中的起始行偏移。
            control_origin: 控制来源标记；None 时从结果推导。
        """
        # S3：真实安装点即设置活动时间锚点（不依赖 recorder/evidence）。
        # 行号与剩余 k_hit 后续只从这两个锚点按物理边界投影。
        self._active_buffer_start_step = int(step)
        self._active_hit_step = int(step) + max(0, int(getattr(self, "_k_hit", 0)))
        self._buffer_idx = 0
        origin = control_origin or self._plan_control_origin(result)
        self._active_plan_id = int(plan_id)
        self._active_plan_control_source = "accepted_plan"
        # R1-E8：controller 侧接受计数（诊断快照用；不依赖 recorder 是否存在）。
        diag_state = self._diag_state()
        diag_state["accepted_plans"] = int(diag_state["accepted_plans"]) + 1
        evidence = getattr(self, "_objective_evidence", None)
        if evidence is None:
            return
        record: dict[str, object] = {
            "plan_id": int(plan_id),
            "request_step": int(getattr(result, "request_step", -1)),
            "accepted_step": int(step),
            "generation": int(getattr(result, "generation", 0) or 0),
            "accepted_prefix_len": int(accepted_prefix_len),
            "source_offset": int(source_offset),
            "control_origin": origin,
            "outcome": self._result_outcome(result),
            "objective_id": str(getattr(result, "objective_id", "")),
            "formula_version": str(getattr(result, "formula_version", "")),
            "solver_control_hash": getattr(result, "solver_control_hash", None),
            "installed_source_hash": getattr(result, "installed_source_hash", None),
            # R2-05：实际安装（裁剪后）控制前缀哈希，供请求账本与
            # accepted_plans 事实关联；与 request ledger 的
            # ``source_prefix_sha256`` 同源。
            "installed_prefix_sha256": _sha256_controls(
                getattr(self, "_U_buffer", np.zeros((0, 0)))
            ),
            "installed_prefix_len": len(getattr(self, "_U_buffer", ())),
            "objective_report": self._objective_report_mapping(result),
            # R3-02：接受记录同样携带球输入四溯源标量（与 attempt 同源）。
            "ball_sample_id": getattr(result, "ball_sample_id", None),
            "ball_observed_at": getattr(result, "ball_observed_at", None),
            "ball_state_at": getattr(result, "ball_state_at", None),
            "ball_source": getattr(result, "ball_source", None),
        }
        evidence.accept_plan(record)

    # ── 热启动来源（B1/T2）：唯一权威 = 真正安装的控制序列 ──

    def _installed_control_sequence(self, result: Any) -> np.ndarray:
        """读取本次真实安装的完整控制序列。

        solver_ok=True 时安装源是 ``U_mpc_full``（求解器/后处理的完整序列）；
        solver_ok=False（degraded/JT fallback）时真实安装的是 ``U_buffer``。

        Args:
            result: PlanResult（或兼容对象）。

        Returns:
            形状 ``(n, NU)`` 的 float64 序列；缺失时返回空序列。
        """
        solver_ok = bool(getattr(result, "solver_ok", True))
        candidate = (
            getattr(result, "U_mpc_full", None)
            if solver_ok
            else getattr(result, "U_buffer", None)
        )
        if candidate is None:
            candidate = getattr(result, "U_buffer", None)
        if candidate is None:
            return np.zeros((0, self._warm_start_nu()), dtype=np.float64)
        controls = np.asarray(candidate, dtype=np.float64)
        if controls.ndim != 2:
            raise ValueError(
                "安装控制序列必须是二维数组，实际 shape="
                f"{controls.shape}"
            )
        if controls.size > 0 and controls.shape[1] != self._warm_start_nu():
            raise ValueError(
                "安装控制序列列数应为 NU="
                f"{self._warm_start_nu()}，实际 {controls.shape[1]}"
            )
        return controls

    def _warm_start_nu(self) -> int:
        """控制维数（兼容 ``object.__new__`` 测试替身未注入 ``_NU`` 的情形）。

        Returns:
            控制维数；优先 ``_NU``，其次缓冲/来源列数，再次环境 NU，最后 6。
        """
        nu = getattr(self, "_NU", None)
        if nu is not None:
            return int(nu)
        for attr in ("_U_buffer", "_U_prev"):
            value = getattr(self, attr, None)
            if (
                isinstance(value, np.ndarray)
                and value.ndim == 2 and value.shape[1] > 0
            ):
                return int(value.shape[1])
        env = getattr(self, "_env", None)
        env_nu = getattr(env, "NU", None) if env is not None else None
        if env_nu is not None:
            return int(env_nu)
        return 6

    def _install_warm_start_source(
        self, result: Any, step: int, *, source_kind: str,
        generation: int | None = None,
    ) -> None:
        """登记一条真实安装的规划序列为新的热启动来源。

        只在控制器真正安装（首计划/同步接受/异步接受/JT 安装）后调用；
        被拒绝、过期、重置的候选不得调用本方法。

        Args:
            result: PlanResult。
            step: 接受/安装该序列的绝对回合步。
            source_kind: ``first_plan`` / ``sync_accepted`` / ``async_accepted``；
                当实际安装源是 JT（``control_origin=="jt"`` 或 solver_ok=False）
                时内部改写为 ``jt``。
            generation: 该结果所属代际；None 时按当前 replanner 代际。
        """
        controls = self._installed_control_sequence(result)
        if len(controls) == 0:
            self._warm_start_source = None
            self._warm_start_installed_step = None
            self._project_warm_start_compat(step)
            return
        request_step = int(getattr(result, "request_step", step))
        if request_step < 0 or request_step > int(step):
            request_step = int(step)
        generation_value = (
            self._replanner_generation() if generation is None else int(generation)
        )
        solver_ok = bool(getattr(result, "solver_ok", True))
        kind = (
            "jt"
            if (getattr(result, "control_origin", "") == "jt" or not solver_ok)
            else str(source_kind)
        )
        self._warm_start_source = WarmStartSource(
            controls=controls,
            request_step=request_step,
            generation=generation_value,
            source_kind=kind,
        )
        self._warm_start_installed_step = int(step)
        self._project_warm_start_compat(step)

    def _warm_start_remaining(self, step: int) -> np.ndarray:
        """当前绝对步仍可执行的未来控制窗口；无来源时为空序列。

        Args:
            step: 当前绝对回合步。

        Returns:
            形状 ``(k, NU)`` 的拷贝；无来源/代际不符/耗尽时为 ``(0, NU)``。
        """
        source = self._warm_start_source
        if source is None:
            return np.zeros((0, self._warm_start_nu()), dtype=np.float64)
        return source.remaining(
            step=int(step), generation=self._replanner_generation(),
        )

    def _project_warm_start_compat(self, step: int) -> None:
        """把 ``_U_prev``/``ReplanState.U_prev`` 写成兼容投影。

        新请求不再读取这两个字段；它们保留给旧测试/投影消费方，内容为当前
        绝对步的未来窗口。

        Args:
            step: 当前绝对回合步。
        """
        projection = self._warm_start_remaining(int(step))
        self._U_prev = projection
        if self._replan_state is not None:
            self._replan_state.U_prev = projection.copy()

    def _ensure_runtime_configurable(self, name: str) -> None:
        """R2-S03：运行中的 replanner 禁止运行期替换安全上下文回调。

        所有相关 setter 在修改字段前调用；``stop`` 超时但线程仍存活的边界
        同样视为运行中，拒绝变更而不是先改字段再报错。

        Args:
            name: 被修改的配置名（用于错误信息）。

        Raises:
            RuntimeError: 后台规划线程仍在运行，或 stop 超时未退出。
        """
        replanner = getattr(self, "_replanner", None)
        if replanner is None:
            return
        if bool(getattr(replanner, "is_running", False)) or bool(
            getattr(replanner, "stop_timed_out", False)
        ):
            raise RuntimeError(
                f"异步规划运行中（或 stop 超时仍存活），禁止变更 {name}"
            )

    def set_execution_safety_factory(
        self, factory: Callable[[], object] | None
    ) -> None:
        """注入后台 worker 专属执行安全上下文工厂（R1-S02）。

        每次 ``AsyncReplanner.start()`` 调用工厂一次，构建独立克隆环境与
        独立禁止对检查器数据；worker 的 ``do_replan`` 使用该上下文提供的
        validator/initializer，不共享主线程规划状态。

        Args:
            factory: 返回安全上下文对象的无参 callable，或 ``None``。

        Raises:
            TypeError: 传入既不是 None 也不是 callable。
        """
        if factory is not None and not callable(factory):
            raise TypeError("execution_safety_factory 必须是 callable 或 None")
        self._ensure_runtime_configurable("execution_safety_factory")
        self._execution_safety_factory = factory
        replanner = getattr(self, "_replanner", None)
        if replanner is not None:
            replanner.set_execution_safety_factory(factory)

    def _refresh_warm_start_generation(self, step: int) -> None:
        """把已安装热启动来源的代际刷新为当前 replanner 代（R1-S03）。

        R1D 工厂路径在首次同步规划后才启动 worker，``start()`` 会递增
        generation；首计划来源登记在启动前，需在启动后刷新代际，否则
        同一回合后续请求会因代际不符拿到空窗口。

        Args:
            step: 当前绝对回合步（用于刷新兼容投影）。
        """
        source = self._warm_start_source
        if source is None:
            return
        generation = int(self._replanner_generation())
        if int(source.generation) == generation:
            return
        self._warm_start_source = WarmStartSource(
            controls=source.controls,
            request_step=int(source.request_step),
            generation=generation,
            source_kind=str(source.source_kind),
        )
        self._project_warm_start_compat(int(step))

    def set_execution_candidate_validator(
        self, validator: Callable[[np.ndarray, np.ndarray], str] | None
    ) -> None:
        """注入/清除执行安全候选回调（I1 窄通道）。

        组装阶段在 ``safety``/``contact_checker`` 等真实执行安全事实就绪后
        调用；回调对完整候选 ``(X, U)`` 逐步验证并返回空串/拒绝原因。传入
        ``None`` 表示清除（不做执行层准入，不是回退到规划侧保守检查；
        能力边界由调用方声明）。

        Args:
            validator: 可为空串通过的回调，或 ``None``。

        Raises:
            TypeError: 传入既不是 None 也不是 callable。
        """
        if validator is not None and not callable(validator):
            raise TypeError("execution_candidate_validator 必须是 callable 或 None")
        self._ensure_runtime_configurable("execution_candidate_validator")
        self._execution_candidate_validator = validator

    def set_execution_candidate_initializer(
        self,
        initializer: (
            Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None
        ),
    ) -> None:
        """注入/清除执行层可行初值修复回调（C 窄通道）。

        组装阶段与 :meth:`set_execution_candidate_validator` 一起注入；仅当
        名义轨迹被候选准入拒绝时由求解器调用，用原控制律（制动/位置保持）
        生成可执行初始猜测。``None`` 表示不修复，保持原拒绝路径。

        Args:
            initializer: ``(x0, U_init) -> U_repaired|None``，或 ``None``。

        Raises:
            TypeError: 传入既不是 None 也不是 callable。
        """
        if initializer is not None and not callable(initializer):
            raise TypeError(
                "execution_candidate_initializer 必须是 callable 或 None"
            )
        self._ensure_runtime_configurable("execution_candidate_initializer")
        self._execution_candidate_initializer = initializer

    def _refine_preserving_live_env(
        self,
        *,
        ball_pos: np.ndarray | None = None,
        ball_vel: np.ndarray | None = None,
        **kwargs: Any,
    ) -> Any:
        """在独立克隆环境上执行击球点 refiner，绝不触碰 live 执行环境。

        R4-02：R3 的 ``vars()`` 快照对闭包/``__slots__``/只读 property 的恢复
        不成立，且恢复失败会被吞掉后仍用被污染的 live 环境继续执行。这里
        改为“只读遥测”的窄计算：使用
        :func:`~src.ilqt.components.predictive_safety.clone_prediction_environment`
        深拷贝模型与独立 ``MjData``，refiner 的 IK/轨迹预测全部发生在克隆上；
        返回的建议只含 p_hit/k_hit，不放大任何 live 物理或观测副作用。
        refiner 对象自身的 hysteresis 状态（``_hit_lock_active`` 等）属于
        策略状态，按原语义保留，不要求可 deepcopy 或替换身份。

        Returns:
            refiner 的 :class:`RefineResult` 建议（仅数据）。
        """
        from src.ilqt.components.predictive_safety import (
            clone_prediction_environment,
        )

        env = self._env
        # 非物理测试替身（无 MjModel/MjData）没有可污染的 live 物理状态；
        # 保持原 env 直传以兼容既有单元测试。真实执行环境必须走独立克隆。
        if getattr(env, "model", None) is None or getattr(env, "data", None) is None:
            return self._refiner.refine(env=env, **kwargs)
        refinement_env = clone_prediction_environment(env)
        # R5-03：仅规划观测写入隔离副本（execution env 的 live 球物理态与
        # 角速度不得被观测估计覆盖）；refiner 读取的球位/球速来自该副本。
        if ball_pos is not None and ball_vel is not None:
            refinement_env.set_ball_state(
                np.array(ball_pos, dtype=np.float64, copy=True),
                np.array(ball_vel, dtype=np.float64, copy=True),
            )
        return self._refiner.refine(env=refinement_env, **kwargs)

    def _build_replan_request(
        self, ball_pos: np.ndarray, ball_vel: np.ndarray,
        arm_state: np.ndarray, step: int,
        is_first_plan: bool = False,
        *,
        ball_estimate: BallEstimate | None = None,
    ) -> PlanRequest:
        """构建重规划请求（消除 start/sync/async 三处重复）。

        Args:
            ball_pos: 球当前位置 (3,)。
            ball_vel: 球当前速度 (3,)。
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)。
            step: 当前步索引（timed 模式为发球后绝对物理步 n）。
            is_first_plan: 是否首次规划。
            ball_estimate: 生成球的同一估计快照；只写最小溯源标量
                （R1-03：同步/异步首请求与后续重规划统一携带）。

        Returns:
            PlanRequest（可直接传给 do_replan 或 ReplanMode.submit）。
        """
        return PlanRequest(
            x_current=arm_state.copy(),
            ball_pos=ball_pos.copy(),
            ball_vel=ball_vel.copy(),
            step=step,
            k_hit_current=self._k_hit,
            # B1/T2：请求只从已安装来源按当前绝对步取未来窗口；
            # _U_prev 仅保留为兼容投影，不参与下一请求。
            U_prev=self._warm_start_remaining(step),
            p_hit_current=self._p_hit.copy(),
            v_hit_desired=self._v_hit_desired.copy(),
            n_des_current=self._n_des.copy(),
            d_hat=self._d_hat.copy(),
            is_first_plan=is_first_plan,
            ball_sample_id=(
                None if ball_estimate is None
                else (
                    int(ball_estimate.sample_id[0]),
                    int(ball_estimate.sample_id[1]),
                )
            ),
            ball_observed_at=(
                None if ball_estimate is None else float(ball_estimate.observed_at)
            ),
            ball_state_at=(
                None if ball_estimate is None else float(ball_estimate.state_at)
            ),
            ball_source=(
                None if ball_estimate is None else str(ball_estimate.source)
            ),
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
        self._freeze_plan_target_arrays()
        self._replan_state.k_hit_new = self._k_hit
        self._replan_state.p_hit_new = self._p_hit.copy()
        self._replan_state.v_ball_hit_new = self._v_ball_hit.copy()
        self._replan_state.current_n_des = self._n_des.copy()
        self._replan_state.U_prev = self._U_prev.copy()
        # 目标/策略事实来自本次 PlanResult（冻结回合内唯一事实来源）
        self._last_plan_far_policy = str(
            getattr(result, "far_plan_policy", self._last_plan_far_policy)
        )
        self._last_plan_solver_step_policy = str(
            getattr(
                result, "solver_step_policy",
                self._last_plan_solver_step_policy,
            )
        )
        self._last_plan_objective_id = str(
            getattr(result, "objective_id", self._last_plan_objective_id)
        )
        self._last_plan_formula_version = str(
            getattr(result, "formula_version", self._last_plan_formula_version)
        )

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
            control_source="hold",
            execution_target=self.execution_target_snapshot(),
        )

    def _apply_sync_result(
        self, result: Any, step: int,
        ball_pos: np.ndarray, ball_vel: np.ndarray,
    ) -> str:
        """应用同步重规划结果（refine 仅存建议，不覆写控制事实，B-007）。

        R1-E4 同步语义：安装源固定为 ``result.U_buffer``——solver_ok 时它与
        ``U_mpc_full`` 是同一已安装源序列的前缀（字节一致），degraded 时它就是
        JT fallback 序列；因此 accepted 记录 ``source_offset=0``、
        ``accepted_prefix_len=len(result.U_buffer)``，而
        ``installed_source_hash``/``solver_control_hash``/``control_origin``
        直接原样取 result（生产端按实际安装源填写），无需在 controller 侧重算。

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
        plan_id = self._record_plan_attempt(result, step)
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
        remaining = max(self._config.total_horizon - step, 5)
        refine_result = self._refine_preserving_live_env(
            ball_pos=ball_pos, ball_vel=ball_vel,
            p_hit=self._p_hit, k_hit=self._k_hit, remaining=remaining,
            arm_state=self._x_current,
            robot_limits=getattr(
                self,
                "_frozen_robot_limits",
                getattr(self, "_robot_limits", None),
            ),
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
        self._accept_plan(
            result, step, plan_id=plan_id,
            accepted_prefix_len=len(self._U_buffer), source_offset=0,
        )
        # B1/T2：同步接受是真实安装点，刷新热启动来源。
        self._install_warm_start_source(result, step, source_kind="sync_accepted")

        logger.debug(
            "MPCController.step %d: replan k_hit=%d refine=%s buffer=%d",
            step, self._k_hit, refine_result.log, len(self._U_buffer),
        )
        return "applied"

    def _apply_async_result(self, result: Any, step: int) -> str:
        """应用异步重规划结果（含 buffer 时间偏移，无 refine）。

        异步结果可能来自若干步前的请求，需按 elapsed 偏移安装源序列。

        R1-E4：安装源按 ``result.solver_ok`` 选择——True 用 ``U_mpc_full``
        （求解器/后处理真实序列），False（degraded）用 ``U_buffer``（生产端
        写入的 JT fallback 序列）；不得把失败求解器序列标成 JT 安装。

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
            self._record_async_rejection(result, step, "generation")
            logger.debug(
                "ASYNC_IGNORE step=%d reason=generation result_gen=%s current_gen=%d",
                step, result_generation, current_generation,
            )
            return "ignored"

        # 终止 outcome 先于 elapsed/k_hit 拒绝（B-002）
        outcome = self._result_outcome(result)
        self._last_plan_outcome = outcome
        if outcome == "error":
            self._record_plan_attempt(result, step)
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
            self._record_plan_attempt(result, step)
            self._last_plan_outcome = "unreachable"
            self._ball_unreachable = True
            self._done = True
            self._planning_error = (
                getattr(result, "failure_reason", None) or "ball_unreachable"
            )
            logger.warning("ASYNC_TERMINAL step=%d outcome=unreachable", step)
            return "unreachable"

        # 有效性拒绝（D4：显式原因码，不再静默；R1-E8：同时留结构化诊断）
        request_step = getattr(result, "request_step", -1)
        if request_step is None or request_step < 0:
            self._record_async_rejection(result, step, "request_step")
            logger.debug("ASYNC_IGNORE step=%d reason=request_step", step)
            return "ignored"
        # R1-E4：安装源必须是“实际可安装的序列”，不能一律用 U_mpc_full。
        # solver_ok=True 时 U_mpc_full 是求解器（或后处理）真实序列；
        # solver_ok=False（degraded/early JT）时 U_mpc_full 仍是失败求解器
        # 输出，真正可安装的是 replan_core 写入 U_buffer 的 JT fallback 序列。
        # 同步路径本就安装 U_buffer，此处让异步路径与之一致；control_origin/
        # hash 仍原样取自 result（生产端已按实际安装源填写）。
        solver_ok = bool(getattr(result, "solver_ok", True))
        source_kind = "solver" if solver_ok else "fallback"
        source = result.U_mpc_full if solver_ok else result.U_buffer
        source_len = len(source)
        # S2：候选有效窗口（负 elapsed → 源耗尽 → 击球期限）由共同函数
        # 判定；本接纳点只把共同原因映射为原 ordinary 原因码并记录诊断，
        # 源选择与安装前缀策略保持原样。
        window = remaining_plan_window(
            origin_step=int(request_step),
            current_step=int(step),
            source_length=source_len,
            k_hit=int(result.k_hit_new),
        )
        if window.rejection is not None:
            reason = _ORDINARY_WINDOW_REJECTION_CODES[window.rejection]
            self._record_async_rejection(
                result, step, reason, elapsed=window.elapsed_steps,
                source=source_kind, source_len=source_len,
            )
            logger.debug(
                "ASYNC_IGNORE step=%d reason=%s elapsed=%d source=%s",
                step, reason, window.elapsed_steps, source_kind,
            )
            return "ignored"
        elapsed = window.elapsed_steps
        U_shifted = source[elapsed:]

        # B-001：取真实前缀（档位 6/4/2/1；不足一档取整段）
        ri = int(self._config.replan_interval)
        applied_len = len(U_shifted)
        if ri > 0:
            for mult in (6, 4, 2, 1):
                if len(U_shifted) >= ri * mult:
                    applied_len = ri * mult
                    break
        plan_id = self._record_plan_attempt(result, step)
        self._U_buffer = U_shifted[:applied_len].copy()
        self._async_prefix_len = int(applied_len)
        # 短前缀（<2*ri）→ 下一步触发提前重规划；长前缀应用后清除旧标志
        self._async_short_prefix = ri > 0 and applied_len < 2 * ri

        self._k_hit = max(1, result.k_hit_new - elapsed)
        self._last_applied_generation = int(result_generation)
        self._apply_plan_fields(result)
        self._accept_plan(
            result, step, plan_id=plan_id,
            accepted_prefix_len=int(applied_len), source_offset=int(elapsed),
        )
        # B1/T2：异步接受是真实安装点，来源代际取本次已通过门禁的结果代际。
        self._install_warm_start_source(
            result, step, source_kind="async_accepted",
            generation=int(result_generation),
        )
        logger.info(
            "ASYNC_APPLY step=%d k_hit=%d elapsed=%d prefix=%d short=%s",
            step, self._k_hit, elapsed, self._async_prefix_len,
            self._async_short_prefix,
        )
        return "applied"

    # ──────────────────────────────────────────────────────────────────
    # 私有方法：辅助
    # ──────────────────────────────────────────────────────────────────

    def _jt_control(self, arm_state: np.ndarray) -> np.ndarray:
        """JT 保持控制律原语（旧 buffer fallback 的计算公式，唯一实现）。

        位置模式：``q + clip(J_p.T @ err, ±0.05)``
        力矩模式：``clip(J_p.T @ err * 30 - 2*qdot, ctrlrange)``

        显式 timing 的 JT 组（有限 degraded 计划耗尽后的持续兜底）与本方法的
        旧 buffer fallback 共用同一实现，不得复制第二份公式。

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

    def _compute_buffer_fallback(self, arm_state: np.ndarray) -> np.ndarray:
        """buffer 耗尽 fallback（V11 行 1892-1909）：复用 :meth:`_jt_control`。

        Args:
            arm_state: 臂状态 [q(NQ), qdot(NV)]，形状 (NQ+NV,)。

        Returns:
            控制指令 (NU,)，NU 由环境决定（R1D 7、RM65 6）。
        """
        return self._jt_control(arm_state)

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
