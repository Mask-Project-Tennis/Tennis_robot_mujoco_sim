"""异步重规划器：后台线程执行 iLQR，主线程永不阻塞。

架构：
  主线程（执行层，5ms/步）        后台线程（规划层）
  ──────────────────────        ──────────────
  读取球状态                      
  检查新规划就绪？                  
  ├─ 是: 切换 U_active            
  └─ 否: 继续旧 buffer            
  need_replan?                    
  ├─ 是: 提交请求 ──────→        拷贝球状态到 env_plan
  │   (非阻塞)                   执行完整规划流程
  │   继续执行 U_active          完成后写 U_pending
  │   ←─────── 通知就绪 ────     设 new_plan_ready
  u_cmd = U_active[idx++]
  safety_filter + env.step

关键设计：
  - 双缓冲：U_active（主线程消费）/ U_pending（后台写入）
  - 独立 MjData：后台线程使用独立 env_plan，避免竞态
  - 非阻塞提交：submit() 立即返回，后台线程异步执行
  - Buffer 耗尽保护：U_active 用完后 fallback 到 JT 控制
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.plan_timing import PlanTiming
from src.sim.rm65_env import RM65Env

if TYPE_CHECKING:
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.ilqt.robot_limits import RobotLimits
    from src.ilqt.solver import ILQTSolver

logger = logging.getLogger(__name__)

# R1-E8：worker 侧丢弃明细的硬上限（防无限增长；超出部分只保留计数）。
_DIAG_MAX_DISCARD_RECORDS = 256


@dataclass
class PlanRequest:
    """规划请求：主线程 → 后台线程。"""

    x_current: np.ndarray
    ball_pos: np.ndarray
    ball_vel: np.ndarray
    step: int
    k_hit_current: int
    U_prev: np.ndarray
    p_hit_current: np.ndarray
    v_hit_desired: np.ndarray
    n_des_current: np.ndarray
    d_hat: np.ndarray                           # 期望击球方向（来球反方向）
    is_first_plan: bool = False
    d_follow: np.ndarray | None = None          # 随挥方向；None 时回退为 d_hat
    # 代际标记：AsyncReplanner.submit() 在锁内写入提交时刻的 epoch，
    # 后台线程发布结果前校验是否仍属当前代际（迟到结果丢弃，B-001）。
    generation: int = 0
    # 显式 timing 实验的时序事实（None = 旧行为，不参与调度）。
    # 由回合宿主或 DelayedReplanMode 在提交时刻写入；不重复保存代际/回合。
    timing: PlanTiming | None = None
    # S3：球输入快照的最小溯源事实（None = 真值/旧路径，不参与调度）。
    # 只保存不可变标量与样本身份，不保存感知对象或估计器内部状态；worker
    # 通过既有 deepcopy 快照读取，提交后修改源数组不影响后台求解。
    ball_sample_id: tuple[int, int] | None = None
    ball_observed_at: float | None = None
    ball_state_at: float | None = None
    ball_source: str | None = None


@dataclass
class PlanResult:
    """规划结果：后台线程 → 主线程。"""
    U_buffer: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    U_prev: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    U_mpc_full: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    k_hit_new: int = 0
    p_hit_new: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_ball_hit_new: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_des_new: np.ndarray = field(default_factory=lambda: np.zeros(3))
    solver_ok: bool = True
    iters_plan: int = 0
    horizon_plan: int = 0
    fast_lin: bool = False
    fp_limits_was_none: bool = False
    plan_duration_ms: float = 0.0
    ball_unreachable: bool = False
    request_step: int = -1
    hitting_tube_data: object = None
    # 控制维数（R1D=7 与 RM65=6 共用本结构；空控制序列形状按 NU 归一化）
    nu: int = 6
    # ---- 计划结果分级（B4 design.md §1.1 合同）----
    # outcome 取值：ok | degraded | unreachable | error。
    #   ok          正常规划结果；
    #   degraded    solver 未收敛但走既有 JT fallback（非终止）；
    #   unreachable 球不可达（终止，ball_unreachable=True）；
    #   error       规划线程异常（终止）。
    outcome: str = "ok"
    failure_reason: str | None = None
    error: str | None = None
    # 结果所属代际（AsyncReplanner 发布时回填 request.generation）
    generation: int = 0
    # T6/T7 生产贯通诊断：本次规划实际采用的目标与策略（冻结回合事实）。
    far_plan_policy: str = "jt"
    solver_step_policy: str = "line_search"
    objective_id: str = ""
    formula_version: str = ""
    # T8 执行证据（B3）：本次规划携带的目标报告与安装来源元数据。
    objective_report: object = None
    control_origin: str = "unknown"
    solver_control_hash: str | None = None
    installed_source_hash: str | None = None
    # 显式 timing 实验的时序事实（None = 旧行为）：请求序号、提交/可见时刻、
    # 相对发球的物理步原点；由提交方按同一份 PlanTiming 写回请求与结果。
    timing: PlanTiming | None = None
    # R2-05：求解/延迟处理实测耗时（秒，perf_counter）；仅记录事实。
    solve_wall_s: float | None = None
    request_delay_s: float | None = None
    # S3/R3-02：球输入快照的最小溯源事实（与 PlanRequest 同义）。
    # 由 do_replan/worker 异常/延迟模式从请求复制；None = 真值/旧路径/未知来源，
    # 只保存不可变标量与样本身份，不保存感知对象或估计器内部状态。
    ball_sample_id: tuple[int, int] | None = None
    ball_observed_at: float | None = None
    ball_state_at: float | None = None
    ball_source: str | None = None

    def __post_init__(self) -> None:
        """按 ``nu`` 归一化三条控制序列的形状。

        后台线程在“球不可达/规划异常”等路径直接构造 ``PlanResult``，
        此时尚未填充控制序列，必须让空数组的列数等于实际 NU：
        - 空序列统一改写为 ``(0, nu)``（R1D 为 ``(0, 7)``，RM65 为 ``(0, 6)``）；
        - 非空序列列数必须等于 ``nu``，否则主线程按列消费会静默错位。

        Raises:
            ValueError: nu 非正、序列不是二维、或非空序列列数不等于 nu。
        """
        nu = int(self.nu)
        if nu <= 0:
            raise ValueError(f"PlanResult.nu 必须为正整数，实际 {self.nu!r}")
        for name in ("U_buffer", "U_prev", "U_mpc_full"):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 2:
                raise ValueError(
                    f"PlanResult.{name} 必须是二维数组，实际 shape={value.shape}"
                )
            if value.size == 0:
                value = np.zeros((0, nu), dtype=np.float64)
            elif value.shape[1] != nu:
                raise ValueError(
                    f"PlanResult.{name} 列数应为 nu={nu}，实际 {value.shape[1]}"
                )
            setattr(self, name, value)


def carry_ball_provenance(source: object, result: PlanResult) -> PlanResult:
    """把球输入四溯源标量从请求（或暂存副本）复制到规划结果。

    R3-02：请求 → 结果 → 既有 plan 记录链的单一复制点；只搬运不可变标量，
    不做数值换算。缺失/未知来源保持 ``None``（真值/旧路径语义不变）。

    Args:
        source: 携带四字段的请求或已暂存副本（``PlanRequest`` 或兼容替身）。
        result: 待回填的规划结果（原地写入）。

    Returns:
        原 ``result``（便于调用方链式使用）。
    """
    sample_id = getattr(source, "ball_sample_id", None)
    result.ball_sample_id = (
        (int(sample_id[0]), int(sample_id[1]))
        if sample_id is not None
        else None
    )
    observed_at = getattr(source, "ball_observed_at", None)
    result.ball_observed_at = (
        None if observed_at is None else float(observed_at)
    )
    state_at = getattr(source, "ball_state_at", None)
    result.ball_state_at = None if state_at is None else float(state_at)
    source_name = getattr(source, "ball_source", None)
    result.ball_source = None if source_name is None else str(source_name)
    return result


class AsyncReplanner:
    """异步重规划器：后台线程执行 iLQR 规划，主线程永不阻塞。

    使用双缓冲机制：
    - U_active：主线程正在消费的控制序列
    - U_pending：后台线程规划完成后写入的新序列
    主线程在合适的时机原子切换到新序列。

    Args:
        env: 主线程的 MuJoCo 执行环境（RM65 路径仅读取 model_path/dt；
            R1D 绑定环境路径不读取构造签名，改由 ``planning_env_factory``
            交付独立规划环境）。
        replan_fn: 规划函数，签名为
            (request, env_plan, state, config, robot_limits, solver) -> PlanResult。
        config: MPCConfig（规划参数集，类型安全直接消费）。
        robot_limits: 关节约束 + 安全滤波器。
        solver: ILQTSolver 实例（C++ 或 Python；后台线程独占实例）。
        state: 初始重规划状态（可选）。
        model_path: 模型 XML 路径（可选，自动推断；factory 路径忽略）。
        planning_env_factory: 规划环境工厂（可选）。提供时每个重规划器
            通过它构建**独立**的规划环境实例（独立 MjData），不依赖
            ``type(env)(model_path, dt=...)`` 构造签名、不调用
            ``clone_actuator_config``；R1D 异步路径必须提供本参数。
    """

    def __init__(
        self,
        env: RobotEnv,
        replan_fn: Callable[..., PlanResult],
        config: MPCConfig,
        robot_limits: RobotLimits,
        solver: ILQTSolver,
        state: object | None = None,
        model_path: Path | None = None,
        planning_env_factory: Callable[[], RobotEnv] | None = None,
        objective_factory: object | None = None,
        objective_inputs: object | None = None,
        execution_safety_factory: Callable[[], object] | None = None,
    ) -> None:
        """初始化异步重规划器（RM65 延迟构造 / R1D 工厂注入两条路径）。

        Args:
            env: 主线程执行环境（只读引用；后台线程不得触碰其 MjData）。
            replan_fn: 规划函数（do_replan）。
            config: MPC 配置。
            robot_limits: 关节约束 + 安全滤波器。
            solver: 后台线程独占的求解器实例。
            state: 初始 ReplanState（MPCController 在 start() 中回填）。
            model_path: RM65 路径的模型 XML；factory 路径可为 None。
            planning_env_factory: 规划环境工厂；None 时保持 T0 RM65 行为
                （``type(env)(model_path, dt=...)`` 延迟构造）。

        Raises:
            ValueError: 传入绑定环境（BoundRobotEnv 族，R1D）但未提供
                ``planning_env_factory``。绑定环境无法按 RM65 构造签名
                延迟构造 env_plan，必须由调用方显式提供独立工厂，
                否则明确拒绝而非静默改同步或延迟崩溃。
        """
        if hasattr(env, "binding") and planning_env_factory is None:
            raise ValueError(
                "AsyncReplanner 不支持未提供 planning_env_factory 的绑定环境"
                "（R1D）：绑定环境无法按 RM65 构造签名（model_path, dt）"
                "延迟构造 env_plan。请注入 planning_env_factory（返回独立"
                "规划环境实例），或改用同步重规划。"
            )
        self._replan_fn = replan_fn
        # 静态配置：MPCConfig + RobotLimits + ILQTSolver 直接注入，
        # 后台线程调用 do_replan(request, env_plan, state, config, robot_limits, solver)
        # 回合冻结：配置/规划限位在重规划器创建时深拷贝，外部回合中途修改
        # 不改变已提交请求的规划语义；目标工厂/Inputs 同样只读快照。
        self._config: MPCConfig = copy.deepcopy(config)
        self._robot_limits: RobotLimits = copy.deepcopy(robot_limits)
        self._solver: ILQTSolver = solver
        self._state = state
        self._env = env
        self._planning_env_factory = planning_env_factory
        # 目标工厂/冻结输入（T6）：创建时快照，submit/换回合不重读。
        self._objective_factory = objective_factory
        self._objective_inputs = objective_inputs
        # R1-S02：worker 专属执行安全上下文工厂。在 start() 中构建一次，
        # 之后仅由后台线程使用（独立 kin env/checker data，不共享主线程）。
        self._execution_safety_factory = execution_safety_factory
        self._worker_execution_safety: Any | None = None

        # 创建独立 MjData 的规划环境（RM65：共享 MjModel 只读/独立 MjData；
        # R1D：工厂交付完全独立实例，后台线程独占）
        if planning_env_factory is not None:
            # 工厂路径不从执行环境推断模型路径（R1D 模型路径由工厂持有）
            self._model_path: Path | None = (
                Path(model_path) if model_path is not None else None
            )
        else:
            self._model_path = model_path or self._find_model_path(env)
        self._dt = env.dt
        self._NU: int = int(env.NU)
        self.env_plan: RobotEnv | None = None  # 延迟初始化
        self._env_plan_lock = threading.Lock()

        # 线程同步
        self._lock = threading.Lock()
        self._request_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        # 代际计数：start() 成功启动新一代时递增；submit() 把当前代际写入
        # 请求，后台线程发布前校验 request.generation == self._epoch，
        # 非当代的迟到结果直接丢弃（B-001）。
        self._epoch: int = 0
        # stop() 等待超时后置 True：保留线程引用（不得置 None）并拒绝 start()，
        # 直到线程真正退出后由下一次 stop()/start() 回收（B-009）。
        self._stop_timed_out: bool = False
        # stop() 等待后台线程退出的超时秒数（测试可注入更短值）
        self._stop_join_timeout_s: float = 5.0
        # 迟到的非当代结果丢弃计数（诊断用）
        self._dropped_stale_count: int = 0
        # R1-E8：后台线程自有诊断快照（worker 不写 recorder）。按代重置：
        # start() 开启新一代时清空，保证 reset/代际隔离；记录本代
        # 请求/发布/消费计数与 worker 侧丢弃明细（原因 + 请求步 + 代际）。
        self._diag_requested: int = 0
        self._diag_published: int = 0
        self._diag_consumed: int = 0
        self._diag_discarded: int = 0
        self._diag_discard_reasons: dict[str, int] = {}
        self._diag_discard_records: list[dict[str, object]] = []
        self._diag_discard_overflow: int = 0

        # 请求/结果
        self._request: PlanRequest | None = None
        self._result: PlanResult | None = None
        self._has_new_plan = False
        self._is_planning = False

        # 统计
        self.submit_count = 0
        self.complete_count = 0
        self.buffer_exhaustion_count = 0
        self.replan_durations_ms: list[float] = []
        self.replan_k_hit_history: list[int] = []

    @staticmethod
    def _find_model_path(env: RM65Env) -> Path | None:
        """从 env 实例推导 model 文件路径。

        RM65Env/执行适配子类在构造时保存 ``model_path``，这是首选来源。
        MuJoCo 3.9 的 ``MjModel`` 没有 ``filedir`` 属性，不能依赖旧实现
        的 ``env.model.filedir``；拿不到路径时返回 ``None``，由
        ``_ensure_env_plan`` 给出明确 ValueError，而不是构造期 AttributeError。
        """
        direct = getattr(env, "model_path", None)
        if direct is not None:
            return Path(direct)
        filedir = getattr(env.model, "filedir", None)
        if not filedir:
            return None
        import glob
        xml_files = glob.glob(str(Path(filedir) / "*.xml"))
        if xml_files:
            return Path(xml_files[0])
        return None

    @property
    def generation(self) -> int:
        """当前规划代际（每次成功 start() 启动新线程时递增）。"""
        return self._epoch

    def set_execution_safety_factory(
        self, factory: Callable[[], object] | None
    ) -> None:
        """注入/清除 worker 专属执行安全上下文工厂（R1-S02）。

        必须在 :meth:`start` 之前设置；``start()`` 会调用工厂一次并把
        返回对象绑定给后台线程使用。``None`` 表示该调用方不要求执行层
        候选准入（能力边界须在报告声明），不伪造“已注入”。

        Args:
            factory: 返回具备 ``validate_trajectory``/``repair_initial_sequence``
                的对象；或 ``None``。

        Raises:
            TypeError: 传入既不是 ``None`` 也不是 callable。
        """
        if factory is not None and not callable(factory):
            raise TypeError("execution_safety_factory 必须是 callable 或 None")
        # R2-S03：运行中（含 stop 超时后线程仍存活）禁止替换/清除，必须在
        # 修改任何字段前 fail-closed；否则 worker 会在请求之间丢回调。
        if self.is_running or self.stop_timed_out:
            raise RuntimeError(
                "AsyncReplanner 运行中（或 stop 超时后仍存活），"
                "禁止变更 execution_safety_factory"
            )
        self._execution_safety_factory = factory
        if factory is None:
            self._worker_execution_safety = None

    @property
    def is_running(self) -> bool:
        """后台规划线程是否仍在运行（线程引用存在且存活）。"""
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def stop_timed_out(self) -> bool:
        """上一次 stop() 是否等待超时（线程可能仍在规划，禁止重启）。"""
        return self._stop_timed_out

    def start(self) -> None:
        """启动后台规划线程（同一实例同一时刻至多一个后台 worker）。

        与旧实现不同，若上一代线程仍存活则**拒绝**启动（B-009）：stop()
        等待超时后线程引用被保留，此时若置 None 并启动会制造两个后台
        worker，共享同一规划状态。调用方需先等待线程退出。

        Raises:
            RuntimeError: 上一代规划线程尚未退出，拒绝启动新代。
        """
        thread = self._thread
        if thread is not None and thread.is_alive():
            raise RuntimeError("上一代规划线程尚未退出，拒绝启动新代")
        if thread is not None:
            # 已退出的旧线程：回收引用与超时标记（join 对已退出线程立即返回）
            thread.join(timeout=0.0)
            self._thread = None
            self._stop_timed_out = False
        self._stop_event.clear()
        # R1-S02：worker 独占安全上下文（独立克隆环境/检查器数据）。
        if self._execution_safety_factory is not None:
            worker_safety = self._execution_safety_factory()
            if not callable(
                getattr(worker_safety, "validate_trajectory", None)
            ) or not callable(
                getattr(worker_safety, "repair_initial_sequence", None)
            ):
                raise ValueError(
                    "execution_safety_factory 返回对象必须提供 "
                    "validate_trajectory/repair_initial_sequence"
                )
            self._worker_execution_safety = worker_safety
        else:
            self._worker_execution_safety = None
        # 清理上一回合残留的请求/结果标志，保证重复回合互不污染；
        # epoch 递增使旧代际的迟到结果在发布前被丢弃。
        with self._lock:
            self._epoch += 1
            self._request = None
            self._result = None
            self._has_new_plan = False
            self._is_planning = False
            # R1-E8：新一代清空 worker 诊断（reset / 代际隔离）。
            self._reset_generation_diagnostics_locked()
        self._thread = threading.Thread(target=self._planner_loop, daemon=True)
        self._thread.start()
        logger.info("AsyncReplanner: 后台规划线程已启动（generation=%d）", self._epoch)

    def stop(self) -> None:
        """停止后台规划线程（幂等：重复调用/未启动均安全）。

        注意（B-009）：join 超时后**保留** ``self._thread`` 引用并置
        ``_stop_timed_out=True``，不置 None；否则 ``start()`` 会误判为
        可安全启动新代，产生两个后台 worker。线程真正退出后才清空引用。
        """
        self._stop_event.set()
        self._request_event.set()  # 唤醒等待中的线程
        thread = self._thread
        timed_out = False
        if thread is not None:
            thread.join(timeout=self._stop_join_timeout_s)
            if thread.is_alive():
                timed_out = True
                self._stop_timed_out = True
                logger.error(
                    "AsyncReplanner: 后台线程在 %.1fs 内未退出（可能仍在规划），"
                    "保留线程引用并拒绝 restart",
                    self._stop_join_timeout_s,
                )
            else:
                self._thread = None
                self._stop_timed_out = False
        with self._lock:
            self._request = None
            self._is_planning = False
        if not timed_out:
            logger.info("AsyncReplanner: 后台规划线程已停止")

    def close(self) -> None:
        """释放后台线程资源（等价 ``stop()``，便于上下文管理器/收尾调用）。"""
        self.stop()

    def submit(self, request: PlanRequest) -> bool:
        """非阻塞提交规划请求。

        如果后台线程未运行或正在规划，则跳过（避免堆积请求）。

        Args:
            request: 规划请求快照；提交时会写入当前代际（在深拷贝上）。

        Returns:
            True 表示请求已提交，False 表示后台未运行或忙（已跳过）。
        """
        thread = self._thread
        if thread is None or not thread.is_alive():
            logger.warning(
                "AsyncReplanner: 后台线程未运行，拒绝提交步 %d 的规划请求",
                request.step,
            )
            return False
        with self._lock:
            if self._is_planning:
                logger.debug(f"步 {request.step}: 后台正在规划，跳过本次请求")
                return False
            # 深拷贝请求：主线程提交后可能立即复用/改写数组（如 ball_pos
            # 缓冲），后台线程必须持有提交时刻的不可变快照（T4 §5 要求）。
            submitted = copy.deepcopy(request)
            # 锁内写入代际：与 _planner_loop 的发布校验使用同一 epoch
            submitted.generation = self._epoch
            self._request = submitted
            self._is_planning = True
            self.submit_count += 1
            # R1-E8：worker 侧请求计数（主线程在锁内累加，worker 只读）。
            self._diag_requested += 1
        self._request_event.set()
        return True

    def has_new_plan(self) -> bool:
        """检查后台规划是否完成且有新结果。"""
        return self._has_new_plan

    def apply_new_plan(self) -> PlanResult | None:
        """取出规划结果并重置标志。

        Returns:
            PlanResult 或 None（如果没有新结果）。
        """
        if not self._has_new_plan:
            return None
        with self._lock:
            result = self._result
            self._result = None
            self._has_new_plan = False
            if result is not None:
                # R1-E8：主线程真正取走结果才计消费（worker 不写记录）。
                self._diag_consumed += 1
        if result is not None:
            self.complete_count += 1
            self.replan_durations_ms.append(result.plan_duration_ms)
            self.replan_k_hit_history.append(result.k_hit_new)
        return result

    def is_planning(self) -> bool:
        """后台线程是否正在规划。"""
        with self._lock:
            return self._is_planning

    def _reset_generation_diagnostics_locked(self) -> None:
        """清空本代 worker 诊断（调用方必须持有 ``_lock``）。"""
        self._diag_requested = 0
        self._diag_published = 0
        self._diag_consumed = 0
        self._diag_discarded = 0
        self._diag_discard_reasons = {}
        self._diag_discard_records = []
        self._diag_discard_overflow = 0

    def _record_generation_discard_locked(self, request: PlanRequest, request_generation: int) -> None:
        """记录一条跨代丢弃明细（调用方必须持有 ``_lock``）。"""
        self._dropped_stale_count += 1
        self._diag_discarded += 1
        self._diag_discard_reasons["generation"] = (
            int(self._diag_discard_reasons.get("generation", 0)) + 1
        )
        if len(self._diag_discard_records) < _DIAG_MAX_DISCARD_RECORDS:
            self._diag_discard_records.append(
                {
                    "reason": "generation",
                    "request_step": int(request.step),
                    "request_generation": int(request_generation),
                    "current_generation": int(self._epoch),
                }
            )
        else:
            self._diag_discard_overflow += 1

    def diagnostic_snapshot(self) -> Mapping[str, object]:
        """返回本代后台诊断快照（冻结深拷贝；worker 不直接写 recorder）。

        结构（Task 8 诊断合同）：
        - ``schema_version``：快照版本（当前 1）；
        - ``generation``：当前规划代际；
        - ``requested`` / ``published`` / ``consumed`` / ``discarded``：本代
          submit / 发布 / 主线程取走 / worker 侧丢弃计数；
        - ``discarded_by_reason``：丢弃原因计数（当前为 generation；
          缺失 ``elapsed`` 等消费侧拒绝由 controller 记录）；
        - ``discard_records``：丢弃明细（请求步、请求代际、当前代际）；
        - ``pending`` / ``has_unconsumed_result`` / ``stop_timed_out``：状态。

        返回结构为全新深拷贝：调用方修改不会影响内部状态，主线程可在收尾
        （``MPCController.stop``）读取并写入 recorder，worker 自身不写。
        """
        with self._lock:
            return {
                "schema_version": 1,
                "generation": int(self._epoch),
                "requested": int(self._diag_requested),
                "published": int(self._diag_published),
                "consumed": int(self._diag_consumed),
                "discarded": int(self._diag_discarded),
                "discarded_by_reason": {
                    str(reason): int(count)
                    for reason, count in self._diag_discard_reasons.items()
                },
                "discard_records": [dict(record) for record in self._diag_discard_records],
                "discard_overflow": int(self._diag_discard_overflow),
                "pending": bool(self._is_planning),
                "has_unconsumed_result": bool(self._has_new_plan),
                "stop_timed_out": bool(self._stop_timed_out),
            }

    def _ensure_env_plan(self) -> RobotEnv:
        """确保独立规划环境就绪（线程安全，主线程/后台线程均可调用）。

        两条路径：
        - ``planning_env_factory`` 提供时：调用工厂构建独立规划环境
          （R1D：全新 MjModel/MjData + 已配置执行器模式），不触碰执行环境；
        - 否则走 legacy 延迟构造：若环境类提供 ``build_planning_env``
          能力入口（RM65Env），调用它派生规划专用模型；没有该能力的
          环境类保持既有 ``type(env)(model_path, dt=...)`` 构造，避免破坏
          其它机器人/测试替身的签名。规划环境不得退回执行模型（球—臂显式
          pair 会绕过 geom 掩码）。构造后复制 ``init_q_left`` 并
          ``clone_actuator_config``。

        Returns:
            独立规划环境实例（与执行环境不共享 MjData）。

        Raises:
            ValueError: 工厂返回 None 或返回执行环境本身（会破坏线程隔离）。
        """
        with self._env_plan_lock:
            if self.env_plan is not None:
                return self.env_plan
            if self._planning_env_factory is not None:
                env_plan = self._planning_env_factory()
                if env_plan is None:
                    raise ValueError("planning_env_factory 返回 None")
                if env_plan is self._env:
                    raise ValueError(
                        "planning_env_factory 返回了执行环境本身："
                        "后台规划必须使用独立实例（独立 MjData）"
                    )
                self.env_plan = env_plan
                logger.info(
                    "AsyncReplanner: planning_env_factory 创建规划环境"
                    "（独立实例，NQ=%d NU=%d）",
                    int(env_plan.NQ),
                    int(env_plan.NU),
                )
                return env_plan
            # legacy 延迟构造路径：若环境类提供规划环境工厂，必须构造
            # 规划专用模型；其它类保持既有执行模型构造签名。只按类能力
            # 分发，不向下传 ``planning_contact_mode``（执行适配子类不接受）。
            env_class = type(self._env)
            if self._model_path is None:
                raise ValueError(
                    "无 planning_env_factory 时 model_path 不能为 None："
                    "无法为 legacy 环境构造独立规划环境"
                )
            builder = getattr(env_class, "build_planning_env", None)
            if callable(builder):
                env_plan = builder(self._model_path, dt=self._dt)
            else:
                env_plan = env_class(self._model_path, dt=self._dt)  # type: ignore[call-arg]
            if hasattr(self._env, "init_q_left"):
                env_plan.init_q_left = self._env.init_q_left.copy()
            self._env.clone_actuator_config(env_plan)
            # 初始化 env_plan 的 qpos 到默认值并调用 mj_forward
            import mujoco
            mujoco.mj_forward(env_plan.model, env_plan.data)
            self.env_plan = env_plan
            logger.info("AsyncReplanner: 规划环境已创建（独立 MjData）")
            return env_plan

    def _planner_loop(self) -> None:
        """后台线程主循环：等待请求 → 执行规划 → 通知主线程。

        env_plan 只在本线程/mpc 主线程经 ``_ensure_env_plan()`` 获取一次，
        循环内复用局部引用，避免每次都做锁竞争与 None 判定。
        """
        env_plan = self._ensure_env_plan()

        while not self._stop_event.is_set():
            # 阻塞等待规划请求
            self._request_event.wait(timeout=1.0)
            self._request_event.clear()

            if self._stop_event.is_set():
                break

            # 取出请求
            with self._lock:
                request = self._request
                self._request = None

            if request is None:
                continue

            t_start = time.perf_counter()
            result: PlanResult | None = None
            # 请求代际快照：submit() 在锁内写入，发布前用同一 epoch 校验，
            # 若期间 start() 开启了新一代，本条结果作废（迟到结果丢弃）。
            request_generation = request.generation

            try:
                injection: dict[str, object] = {}
                if (
                    self._objective_factory is not None
                    or self._objective_inputs is not None
                ):
                    injection["objective_factory"] = self._objective_factory
                    injection["objective_inputs"] = self._objective_inputs
                worker_safety = self._worker_execution_safety
                if worker_safety is not None:
                    # R1-S02：生产 worker 必须携带与组装注入等价的窄回调；
                    # 未注入工厂的旧/测试调用保持空 injection（能力边界声明）。
                    injection["candidate_validator"] = worker_safety.validate_trajectory
                    injection["candidate_initializer"] = worker_safety.repair_initial_sequence
                result = self._replan_fn(
                    request, env_plan, self._state,
                    self._config, self._robot_limits, self._solver,
                    **injection,
                )
            except Exception as e:
                logger.error(f"AsyncReplanner: 规划异常: {e}", exc_info=True)
                # 异常结果按实际 NU 构造（R1D=7），并带真实请求步与代际，
                # 主线程可安全判废（B-001）。
                result = PlanResult(
                    nu=self._NU,
                    solver_ok=False,
                    outcome="error",
                    failure_reason="planner_exception",
                    error=f"{type(e).__name__}: {e}",
                    request_step=request.step,
                    generation=request_generation,
                    objective_report=getattr(e, "objective_report", None),
                    control_origin="unknown",
                )
                # R3-02：异常结果同样携带本请求的球输入溯源事实（未知保持 None）。
                carry_ball_provenance(request, result)
            finally:
                t_dur = (time.perf_counter() - t_start) * 1000
                if result is not None:
                    result.plan_duration_ms = t_dur

            assert result is not None  # 正常/异常路径均已赋值

            # 发布前回填代际与真实请求步（生产函数未填 request_step 时补齐）
            result.generation = request_generation
            if result.request_step < 0:
                result.request_step = request.step

            # 写入结果，通知主线程；非当代结果直接丢弃，不置 _has_new_plan
            with self._lock:
                if request_generation != self._epoch:
                    # R1-E8：丢弃明细只进 worker 自有诊断快照，不进入 accepted，
                    # 也不写 recorder（主线程收尾统一读取）。
                    self._record_generation_discard_locked(request, request_generation)
                    self._is_planning = False
                    logger.info(
                        "ASYNC_DISCARD generation=%d epoch=%d step=%d",
                        request_generation, self._epoch, request.step,
                    )
                    continue
                self._result = result
                self._has_new_plan = True
                self._is_planning = False
                self._diag_published += 1

            logger.info(
                f"ASYNC_PLAN done: step={request.step} k_hit={result.k_hit_new} "
                f"iters={result.iters_plan} horizon={result.horizon_plan} "
                f"t={t_dur:.0f}ms fast_lin={result.fast_lin} ok={result.solver_ok}"
            )
