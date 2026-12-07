"""V12 回合的组装阶段（MPC → 感知/安全/执行组件 → runner/recorder）。

本模块承担原 ``run_v12_episode`` 中段（约 7–8 步）的职责：把准备阶段产出
的事实组装成可运行的 ``EpisodeRunner``。所有构造参数都来自
:class:`~src.sim.episode.preparation.EpisodePreparation`，本模块不读取配置
以外的全局状态、不启动仿真、不写文件（recorder 仅在 ``dump_trajectory``
非空时构造，构造本身不落盘）。

状态所有权：

* ``mpc`` / ``perception`` / ``safety`` / ``sim_component`` / ``runner``
  均由本阶段创建，并交给 :class:`EpisodeAssembly` 唯一持有；
* ``recorder`` 由 ``hooks.build_execution_hooks`` 创建后放入 assembly，
  由执行编排层在击打后阶段与落盘阶段使用；
* 本模块不调用 ``runner.run``；装配流程不释放执行环境/执行器对象
  （环境生命周期由调用方的 bundle 持有）。首响应候选的局部清理由
  :meth:`InitialResponse.close` 承担，宿主在未接管候选时负责调用；
  已接管的候选由接管方停止。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src.ilqt.components.predictive_safety import PredictiveSafetyFilter
from src.ilqt.components.sim_component import (
    DEFAULT_BALL_RADIUS,
    DEFAULT_PROXIMITY_MARGIN,
    DEFAULT_RACKET_RADIUS,
    SimComponent,
)
from src.ilqt.components.sim_perception import SimPerception
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCConfig, MPCController
from src.ilqt.plan_timing import PlanTiming, validate_runtime_s
from src.ilqt.tube_types import TubeConfig
from src.perception.types import BallEstimate

if TYPE_CHECKING:
    from src.perception.ball_obs_gate import BallObservationGate
from src.sim.collision_checks import ForbiddenContactChecker
from src.sim.configuration.types import ResolvedV12Config
from src.sim.contact_observation import build_contact_observer
from src.sim.episode.execution_safety import ExecutionSafetyFacts
from src.sim.episode.hooks import _seed_ball_history, build_execution_hooks
from src.sim.episode.preparation import (
    EpisodePreparation,
    _effective_backend,
    prepare_episode_target,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置/感知辅助
# ---------------------------------------------------------------------------


def _build_mpc_config(
    config: ResolvedV12Config,
    *,
    near_threshold: int,
    shoulder_pos: np.ndarray,
    workspace_center: np.ndarray | None,
    workspace_radius: float,
    tube_cfg: TubeConfig,
    async_mode: bool,
    joint_names: tuple[str, ...] = (),
    objective_spec: Any = None,
) -> MPCConfig:
    """从 ``ResolvedV12Config`` 构建 ``MPCConfig``。

    规则（brief §4.2 ⑨）：

    * ``mpc`` 段按键覆盖 ``MPCConfig`` 字段（未知键在此前解析阶段已失败）；
    * ``near_threshold`` 由候选击打步派生（旧脚本 L764）；
    * ``shoulder_pos`` / ``workspace_center`` / ``workspace_radius`` /
      ``tube_cfg`` 显式注入（B-005：工作空间中心走独立字段，None 时 MPC
      层回退 shoulder_pos，RM65 行为逐位不变）；
    * ``solver_config``：RM65 保持 ``MPCConfig`` 缺省（旧脚本未透传
      ``configs/default.yaml`` 的 ilqt 节，透传会改变 T0 行为）；R1D 必须
      透传解析后的 iLQT 配置（legacy R1D task solver_config 语义）。
    * ``objective_spec``：配置壳解析出的目标外壳原样下传（B2/T6）。直接
      MPC 入口未显式注入冻结 Inputs 时会按它自行 prepare，参数缺省时取
      ``config.objective_spec``，保证 episode 层与直接入口的目标不分叉。
    * ``cost_config``：只下传未被派生基底吸收的工厂可消费键（``R`` /
      平滑基底 / ``tube`` / 运动权重快照）。V12 兼容镜像 ``Q_p``/``Q_v``
      已由 ``configuration.resolution._finalize`` 吸收进派生基底
      ``Q_p_base``/``Q_v_base``，不得再下传（R2-A1：否则控制器自 prepare
      时工厂优先取未 ×2 的镜像，与 episode 准备链路终端权重分叉）。
    """
    allowed = {f.name for f in fields(MPCConfig)}
    unknown = sorted(
        str(key) for key in dict(config.mpc_config) if str(key) not in allowed
    )
    if unknown:
        raise ValueError(
            f"mpc_config 含未知 MPCConfig 字段：{unknown}（未知键必须早失败，"
            "不得静默忽略）"
        )
    values: dict[str, Any] = {
        str(key): value for key, value in dict(config.mpc_config).items()
    }
    # T4: 解析后的规范运动权重快照与工厂可消费覆盖进入 MPCConfig。
    # V12 兼容镜像键（Q_qdot/Q_qddot/Q_du/stage_weights）不下传：其语义已由
    # MPCConfig 字段与 motion_weights 快照表达；下传会被旧工厂键域拒绝。
    # R2-A1：Q_p/Q_v 是 cost 段兼容镜像，resolution._finalize 已把它们 ×2
    # 吸收为派生基底 mpc.Q_p_base/Q_v_base（V12 有效终端基底唯一来源）。
    # 若把它们下传进 MPCConfig.cost_config，控制器自 prepare 时工厂会按旧
    # task 优先级优先取未 ×2 的镜像，导致同一解析配置在 episode 与直接
    # controller 两条链路上终端权重分叉（100000/400 vs 50000/200）。
    # 因此该转换边界只下传未被派生基底吸收的工厂可消费键。
    _factory_keys = frozenset(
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
            "tube",
            "motion_weights",
            "motion_weights_version",
        }
    )
    merged_cost = {**dict(config.cost_config), **dict(values.get("cost_config") or {})}
    values["cost_config"] = {
        key: value for key, value in merged_cost.items() if key in _factory_keys
    }
    values["joint_names"] = tuple(str(name) for name in joint_names)
    values.update(
        near_threshold=int(near_threshold),
        shoulder_pos=np.asarray(shoulder_pos, dtype=np.float64).copy(),
        workspace_center=(
            None
            if workspace_center is None
            else np.asarray(workspace_center, dtype=np.float64).copy()
        ),
        workspace_radius=float(workspace_radius),
        tube_cfg=tube_cfg,
        async_mode=bool(async_mode),
    )
    # B2/T6：配置壳解析出的目标外壳随 MPCConfig 下传。直接 MPC 入口在未
    # 显式注入冻结 Inputs 时会按该字段自行 prepare 一次，因此不能让
    # MPCConfig 与 episode 层使用不同目标（显式参数优先，缺省取 config）。
    values["objective_spec"] = (
        objective_spec
        if objective_spec is not None
        else getattr(config, "objective_spec", None)
    )
    if config.robot_id != "rm65":
        solver_cfg = dict(config.solver_config)
        solver_cfg.pop("backend", None)
        values["solver_config"] = solver_cfg
    return MPCConfig(**values)


def _mpc_joint_names(prep: EpisodePreparation) -> tuple[str, ...]:
    """取本回合主动关节名（供 ``MPCConfig.joint_names`` 绑定顺序）。

    优先使用机器人 bundle 显式注入的名字（V12 生产路径，RM65 6 / R1D 7）；
    bundle 缺省时回退到准备阶段冻结的目标 ``robot`` 设置（工厂在 prepare
    时已按 ``env_joint_names`` 推导同一组名字），两者都缺省才返回空元组，
    由下游按自己的缺省规则处理——这里不猜测模型关节。
    """
    names = tuple(str(name) for name in getattr(prep.bundle, "joint_names", ()))
    if names:
        return names
    inputs = getattr(prep, "objective_inputs", None)
    settings = getattr(inputs, "settings", None)
    if isinstance(settings, Mapping):
        robot = settings.get("robot")
        if isinstance(robot, Mapping):
            return tuple(str(name) for name in robot.get("joint_names", ()))
    return ()


def _construct_mpc(
    prep: Any,
    *,
    near_threshold: int,
    mpc_controller_cls: Callable[..., Any] = MPCController,
    objective_evidence: Any | None = None,
) -> tuple[Any, MPCConfig]:
    """按准备阶段事实构造 MPCConfig 与 MPCController（唯一构造知识）。

    旧 ``assemble_episode`` 与显式 timing 的候选 controller 共用本函数，
    避免两份配置映射/参数透传知识漂移；本函数只构造、不绑定执行安全回调。

    Args:
        prep: 准备阶段事实（EpisodePreparation 或 EpisodeWorld 同字段替身）。
        near_threshold: 阶段切换近阈值（来自 Target 派生事实）。
        mpc_controller_cls: MPC 控制器类；facade 在调用时注入当前模块属性，
            使 monkeypatch 生效。
        objective_evidence: 可选目标/执行证据记录器（同一实例交给 MPC）。

    Returns:
        ``(尚未绑定执行端的 MPCController, 构造使用的 MPCConfig)``；
        MPCConfig 必须原样交给证据/装配消费（控制器内部持有深拷贝，
        ``objective_spec`` 的同一对象语义只在本返回值上成立）。
    """
    config = prep.config
    bundle = prep.bundle
    mpc_config = _build_mpc_config(
        config,
        near_threshold=int(near_threshold),
        # B-005：肩点与工作空间中心分离（RM65 workspace_center=None 回退旧语义）
        shoulder_pos=np.asarray(prep.shoulder_pos, dtype=np.float64).copy(),
        workspace_center=prep.workspace_center,
        workspace_radius=prep.workspace_radius,
        tube_cfg=prep.tube_cfg,
        async_mode=bool(prep.mpc_cfg.get("async_mode", False)),
        joint_names=_mpc_joint_names(prep),
        # B2/T6：目标外壳随 MPCConfig 下传（与准备阶段冻结 Inputs 同源）。
        objective_spec=getattr(config, "objective_spec", None),
    )
    # T4 适配器工厂对 RM65 已与 T0 逐位等价（见文件头说明）；R1D 亦复用
    # 同一 bundle 工厂，两个机器人不再有分支。
    mpc_kwargs: dict[str, Any] = {
        "robot_limits": prep.limits,
        "planning_env_factory": bundle.planning_env_factory,
        # B2/T6：目标工厂/冻结输入在准备阶段恰准备一次，这里只透传同一
        # 对象（不重新 prepare、不复制、不缓存）。
        "objective_factory": prep.objective_factory,
        "objective_inputs": prep.objective_inputs,
        # B3/T8：同一证据记录器也交给控制器（目标生效点/消费证据由 MPC 侧
        # 写入）；测试替身统一接受 **kwargs，因此无条件透传。
        "objective_evidence": objective_evidence,
    }
    return mpc_controller_cls(prep.planning, mpc_config, **mpc_kwargs), mpc_config


def _build_obs_gate(
    config: ResolvedV12Config, dt: float, rng: np.random.Generator
) -> BallObservationGate | None:
    """按感知配置重建观测门控（旧脚本 L923-937 语义）。"""
    perception = config.perception_config
    freq = float(perception.get("obs_freq_effective", 0.0) or 0.0)
    if freq <= 0.0:
        return None
    from src.perception.ball_estimator import BallEstimator
    from src.perception.ball_obs_gate import BallObservationGate

    noise_pos = float(perception.get("obs_noise_pos", 0.0) or 0.0)
    noise_vel = float(perception.get("obs_noise_vel", 0.0) or 0.0)
    kf = None
    if bool(perception.get("obs_use_kf", False)):
        kf = BallEstimator(dt=dt, pos_noise_std=noise_pos, vel_noise_std=noise_vel)
    return BallObservationGate(
        freq, dt, noise_pos=noise_pos, noise_vel=noise_vel, kf=kf, rng=rng,
    )



def _resolve_body_ids(model: object, names: tuple[str, ...]) -> list[int]:
    """把 body 名解析为 MuJoCo body ID（旧 ``_resolve_body_ids`` 逐字搬移）。"""
    import mujoco

    return [
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
        for name in names
    ]


def _racket_radius_from_bundle(bundle: object) -> float:
    """从机器人 bundle 的球拍几何推导接触判定半径。"""
    racket = getattr(bundle, "racket", None)
    if racket is None:
        return float(DEFAULT_RACKET_RADIUS)
    return float(tuple(racket.face_semi_axes)[1])


def _resolve_geom_ids(model: object, names: tuple[str, ...]) -> tuple[int, ...]:
    """把 geom 名解析为 MuJoCo geom ID 元组（旧实现逐字搬移）。"""
    import mujoco

    return tuple(
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        for name in names
    )


def _resolve_geom_pairs(
    model: object, pairs: tuple[tuple[object, ...], ...]
) -> tuple[tuple[int, int], ...]:
    """把禁用接触对（名或 ID）解析为 geom ID 对。

    Raises:
        ValueError: 接触对含未知 geom 名（保护对必须可解析）。
    """
    import mujoco

    resolved: list[tuple[int, int]] = []
    for pair in pairs:
        ids: list[int] = []
        for item in pair:
            if isinstance(item, str):
                geom_id = int(
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, item)
                )
                if geom_id < 0:
                    raise ValueError(
                        f"禁止接触对含未知 geom 名 {item!r}（保护对必须可解析）"
                    )
                ids.append(geom_id)
            else:
                ids.append(int(item))
        resolved.append((ids[0], ids[1]))
    return tuple(resolved)


def build_episode_contact_observer(prep: EpisodePreparation) -> Any:
    """按准备阶段事实构建本回合的禁止接触观察器。

    R1D 执行环境使用配置中真实的 ``protected_contacts`` 解析 geom ID 对
    后构建观察器；RM65 本批不启用观察器（保留 legacy 安全口径），返回
    ``None`` 表示不适用。构造过程只读模型/配置，不推进物理。

    Args:
        prep: 准备阶段结果（``robot_id``/``bundle``/``execution``）。

    Returns:
        观察器实例（R1D）或 ``None``（RM65 / 缺准备事实的测试替身）。

    Raises:
        ValueError: R1D 保护对为空或含未知 geom 名。
    """
    # 测试替身可能只提供最小字段：缺 robot_id 视为 RM65 不适用路径，
    # 避免对 SimpleNamespace 假对象产生不必要依赖。
    if getattr(prep, "robot_id", "rm65") == "rm65":
        return None
    bundle = getattr(prep, "bundle", None)
    execution = getattr(prep, "execution", None)
    if bundle is None or execution is None:
        return None
    pairs = _resolve_geom_pairs(
        execution.model, tuple(getattr(bundle, "protected_contacts", ())),
    )
    return build_contact_observer(execution.model, pairs)


# ---------------------------------------------------------------------------
# 组装阶段结果
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeAssembly:
    """一次 V12 回合组装阶段产出的运行期对象集合。

    Attributes:
        mpc: MPC 控制器（``ball_unreachable`` 等事实的唯一来源）。
        mpc_config: 构造 MPC 时使用的配置。
        perception: 感知组件（``SimPerception``）。
        safety: 安全滤波组件（``PredictiveSafetyFilter``）。
        sim_component: 执行 + 诊断组件（history 宿主）。
        runner: ``EpisodeRunner`` 实例（尚未运行）。
        recorder: 轨迹记录器或 ``None``（仅 ``dump_trajectory`` 非空时）。
        on_executed_hooks: 执行确认记录类 hook 列表（含 recorder hook），
            在 execute 完整返回后立即调用（MC-10）。
        backend: 以 MPC 实例为准的 ``{"requested", "effective"}``。
        hard_x_body_ids: X 墙硬约束 body ID 列表（RM65 解析，R1D 为空）。
        ball_radius: 接触门控球半径。
        racket_radius: 接触门控球拍半径。
        proximity_margin: 接触门控余量。
        contact_ball_geom_id: R1D 显式球 geom ID（RM65 为 ``None``）。
        contact_racket_geom_ids: R1D 显式球拍 geom ID 元组（RM65 为 ``None``）。
        obs_gate: 观测门控或 ``None``（保留引用便于诊断/测试）。
        contact_observer: 禁止接触观察器（R1D）或 ``None``（RM65/未启用）。
        contact_face_geom_name: 权威拍面 geom 名（B5/S12，R1D 来自
            ``bundle.geometry.racket_face_geom`` 单源；RM65 为 ``None``）。末尾
            默认值字段，评分证据透传用，旧构造/测试替身不传保持兼容。
    """

    mpc: Any
    mpc_config: MPCConfig
    perception: Any
    safety: Any
    sim_component: SimComponent
    runner: EpisodeRunner
    recorder: Any
    on_executed_hooks: list[Callable[[object], None]]
    backend: dict[str, str]
    hard_x_body_ids: list[int]
    ball_radius: float
    racket_radius: float
    proximity_margin: float
    contact_ball_geom_id: int | None
    contact_racket_geom_ids: tuple[int, ...] | None
    obs_gate: Any
    # 末尾默认值字段：保持既有关键字构造兼容（RM65/旧测试替身不传）。
    contact_observer: Any = None
    # B5/S12：权威拍面 geom 名（D-006 单源），随评价证据透传到 v3 评分；
    # None 表示该装配没有 R1D 拍面几何事实（RM65 路径），v3 评分据此 fail-closed。
    contact_face_geom_name: str | None = None
    # T5：主段有限恢复窗口的步预算状态（可变 dict；execution 在 runner.run
    # 前写入本回合生效的 max_steps，hook 每步读取并生成 RecoveryWindow）。
    # None 表示旧装配/测试替身未启用有限恢复声明。
    recovery_window_state: dict[str, int] | None = None

    def set_recovery_window(
        self,
        *,
        physical_step: int,
        remaining_main_steps: int,
        remaining_post_hit_steps: int,
    ) -> None:
        """把本步有限恢复预算交给安全滤波（仅真实安全器实现该能力）。"""
        setter = getattr(self.safety, "set_recovery_window", None)
        if not callable(setter):
            return
        from src.ilqt.components.predictive_safety import RecoveryWindow

        setter(
            RecoveryWindow(
                physical_step=int(physical_step),
                remaining_main_steps=int(remaining_main_steps),
                remaining_post_hit_steps=int(remaining_post_hit_steps),
            )
        )


# ---------------------------------------------------------------------------
# 阶段入口
# ---------------------------------------------------------------------------


def _recovery_control_bounds(execution: Any) -> np.ndarray:
    """读取执行环境控制盒（与 ``PredictiveSafetyFilter._control_range`` 同源）。"""
    control_range = getattr(execution, "control_range", None)
    if control_range is not None:
        return np.asarray(control_range, dtype=np.float64).copy()
    nu = int(getattr(execution, "NU", execution.model.actuator_ctrlrange.shape[0]))
    return np.asarray(execution.model.actuator_ctrlrange[:nu], dtype=np.float64).copy()


def _build_recovery_tail_control(
    prep: Any, execution: Any
) -> Any:
    """构造 T5 尾段控制函数（复用 T4 唯一 ``post_hit_hold_control``）。"""
    # 延迟导入：assembly 是 sim 装配层，可单向依赖 ilqt/sim 模块；此处避免
    # 模块导入期形成 post_hit -> assembly 的循环。
    from src.ilqt.components.execution_physics import ActuatorGravityPolicy
    from src.sim.episode.post_hit import post_hit_hold_control

    is_position_mode = bool(prep.is_position_mode)
    gravity_policy = None if is_position_mode else ActuatorGravityPolicy()
    nq = int(execution.NQ)
    bounds = _recovery_control_bounds(execution)

    def _tail_control(arm_state: Any, *, env: Any = None) -> Any:
        # R6-B：重力策略必须按调用方给定的物理环境计算。生产尾段调用
        # 使用 live execution；预测/有限恢复调用必须传入隔离工作区环境，
        # 不能把 live 环境隐式捕获进预测路径。重力只依赖模型常量与
        # arm_state，两环境模型逐字段一致时结果相同（有合同测试）。
        policy_env = execution if env is None else env
        gravity = (
            None if gravity_policy is None
            else gravity_policy(policy_env, np.asarray(arm_state, dtype=np.float64))
        )
        return post_hit_hold_control(
            arm_state,
            is_position_mode=is_position_mode,
            nq=nq,
            control_bounds=bounds,
            gravity=gravity,
        )

    return _tail_control


# ---------------------------------------------------------------------------
# 延迟首响应（显式 timing 实验专用，S2）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 首响应准备链的 0 号时序元数据（S9/F-03）
# ---------------------------------------------------------------------------

#: 首响应准备链的固定阶段顺序（plan.md §S9）：目标 → controller → 首请求
#: → 首求解 → 结果准备。只有真实发生的阶段才标记 ``ok``；异常阶段标记
#: ``error``；未进入的阶段保持 ``not_started``（不伪造已执行）。
FIRST_RESPONSE_PHASES: tuple[str, ...] = (
    "target_preparation",
    "controller_creation",
    "first_request",
    "first_solve",
    "result_preparation",
)

#: 首响应 0 号时序事实的 schema 标识。
FIRST_RESPONSE_TIMING_SCHEMA = "r1d_first_response_timing_v1"


def _new_first_response_phases() -> dict[str, dict[str, Any]]:
    """创建全 ``not_started`` 的阶段事实表（按固定顺序）。"""
    return {
        name: {
            "phase": name,
            "status": "not_started",
            "wall_s": None,
            "error": None,
        }
        for name in FIRST_RESPONSE_PHASES
    }


def _freeze_first_response_value(value: Any) -> Any:
    """把纯标量/映射/序列事实冻结为只读结构（不接收私有运行对象）。"""
    if isinstance(value, Mapping):
        return MappingProxyType(
            {
                str(key): _freeze_first_response_value(item)
                for key, item in value.items()
            }
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_first_response_value(item) for item in value)
    return value


@dataclass(frozen=True)
class InitialResponsePackage:
    """首响应整包（仅在首个虚拟可见时刻之后交付）。

    Attributes:
        target: 目标准备结果；不可达/准备失败时可为 ``None``。
        mpc: 候选 MPC 控制器（尚未绑定执行端）；不可达/失败时为 ``None``。
        request: 首计划请求；不可达/失败时为 ``None``。
        result: 首计划求解结果；不可达/失败时为 ``None``。
        outcome: ``"ok"`` / ``"unreachable"`` / ``"error"`` 之一。
        release_runtime_s: 交付时刻的虚拟运行时间；``None`` 表示永不自动可见
            （W=None 且首响应无延迟时由宿主处理）。
        error: 有来源的失败描述（不可达/准备异常时非空）。
    """

    target: Any
    mpc: Any
    request: Any
    result: Any
    outcome: str
    release_runtime_s: float | None
    error: str | None = None


class InitialResponse:
    """延迟可见的整包首响应（Target + 候选 controller + 首请求 + 结果）。

    构造时按固定内部顺序完成：目标准备 → 候选 MPCConfig/controller →
    首请求 → 同一 ``do_replan`` 求解 → 结果准备。整包只在虚拟时刻
    ``release_runtime_s = start_runtime_s + first_response_delay_s`` 之后
    可见；宿主可见后先 ``release()`` 取整包，门禁通过并
    ``MPCController.accept_timed_result`` 返回 ``"applied"``/``"ignored"``
    后才调用 ``take_controller()`` 一次性接管候选；只有 ``"applied"`` 再
    绑定执行器，``"ignored"`` 仅作未绑定的规划服务。``"error"``/
    ``"unreachable"`` 不接管，候选仍归本类所有，由宿主在清理边界调用
    ``close()`` 释放（只尝试一次 stop）；已接管的候选由接管方负责。
    ``take_controller()``/``close()`` 不改写已记录的准备/交付事实，也不
    产生 accept/bind/execute 事件。

    本类只持有事实，不推进物理、不读取未就绪控制器。
    """

    def __init__(
        self,
        *,
        target: Any,
        mpc: Any,
        request: Any,
        result: Any,
        outcome: str,
        release_runtime_s: float | None,
        error: str | None = None,
        preparation_wall_s: float = 0.0,
        timing_facts: Mapping[str, Any] | None = None,
    ) -> None:
        """初始化首响应整包（由 :func:`prepare_initial_response` 构造）。

        Args:
            target: EpisodeTargetPreparation 或 None。
            mpc: 候选 MPCController 或 None。
            request: 首计划 PlanRequest 或 None。
            result: 首计划 PlanResult 或 None。
            outcome: ``"ok"`` / ``"unreachable"`` / ``"error"``。
            release_runtime_s: 虚拟可见时刻；None 表示永不自动可见。
            error: 有来源的失败描述。
            preparation_wall_s: 准备+求解的实际墙钟耗时（仅证据）。
            timing_facts: 0 号准备链时序事实（纯标量语义副本，可选）。

        Raises:
            ValueError: outcome 非法。
        """
        if outcome not in ("ok", "unreachable", "error"):
            raise ValueError(f"非法首响应 outcome={outcome!r}")
        self._target = target
        self._mpc = mpc
        self._request = request
        self._result = result
        self._outcome = outcome
        self._release_runtime_s = release_runtime_s
        self._error = error
        self._preparation_wall_s = float(preparation_wall_s)
        self._timing_facts: dict[str, Any] | None = (
            dict(timing_facts) if timing_facts is not None else None
        )
        self._clock = 0.0
        self._released = False
        # 关闭后不再交付/接管；候选的清理责任只在 ``_owns_controller``
        # 为真时仍归本类，``take_controller`` 成功后立即转移给接管方。
        self._closed = False
        self._owns_controller = mpc is not None

    @property
    def outcome(self) -> str:
        """首响应终态：``"ok"`` / ``"unreachable"`` / ``"error"``。"""
        return self._outcome

    @property
    def release_runtime_s(self) -> float | None:
        """整包可见的虚拟运行时间（D0 = start + first_response_delay_s）。"""
        return self._release_runtime_s

    @property
    def preparation_wall_s(self) -> float:
        """准备 + 首求解 + 结果准备的实际墙钟耗时（秒，仅证据）。"""
        return self._preparation_wall_s

    @property
    def error(self) -> str | None:
        """有来源的失败描述（不可达/准备异常）。"""
        return self._error

    def _manual_timing_facts(self) -> dict[str, Any]:
        """为手动构造（无准备链事实）的实例生成保守快照。

        只从既有公开属性得到确定事实；未知的准备阶段/求解调用保持 ``None``
        （不伪造阶段、不伪造求解耗时）。
        """
        return {
            "schema": FIRST_RESPONSE_TIMING_SCHEMA,
            "request_id": 0,
            "outcome": self._outcome,
            "error": self._error,
            "submitted_runtime_s": None,
            "ready_runtime_s": self._release_runtime_s,
            "origin_step": 0,
            "request_step": None,
            "generation": None,
            "controller_created": self._mpc is not None,
            "request_built": self._request is not None,
            "solver_called": None,
            "solver_wall_s": None,
            "wall_source": None,
            "preparation_wall_s": self._preparation_wall_s,
            "preparation_wall_source": "perf_counter",
            "failed_phase": None,
            "phases": (),
            "phase_status": {},
            "is_first_plan": True,
        }

    def timing_snapshot(self) -> Mapping[str, Any]:
        """返回首响应 0 号来源的独立只读语义事实副本（S9/F-03）。

        快照只含标量/序列/映射事实：准备链阶段状态与实测 wall、请求身份、
        可见资格（ready）与终态；**不**包含 Target/MPC/PlanRequest/PlanResult
        等私有对象，也不含可写 numpy 数组。准备阶段总 wall 来自
        ``time.perf_counter()``；``solver_wall_s`` 只在真正调用首求解并完成
        测量时非空，未调用保持 ``None``。

        Returns:
            只读映射（``MappingProxyType`` 递归冻结），每次调用返回独立副本。
        """
        facts = (
            self._manual_timing_facts()
            if self._timing_facts is None
            else dict(self._timing_facts)
        )
        return cast(Mapping[str, Any], _freeze_first_response_value(facts))

    def advance_to(self, runtime_s: float) -> None:
        """推进虚拟时钟（只允许单调前进）。

        Args:
            runtime_s: 当前虚拟运行时间（秒）。

        Raises:
            ValueError: 负值/NaN/Inf，或早于当前虚拟时钟。
        """
        value = validate_runtime_s(runtime_s)
        if value < self._clock:
            raise ValueError(
                f"虚拟运行时间不得倒退：{value!r} < 当前 {self._clock!r}"
            )
        self._clock = value

    def has_result(self) -> bool:
        """当前虚拟时钟下整包是否可见且未交付（关闭后恒为 False）。"""
        if self._released or self._closed or self._release_runtime_s is None:
            return False
        return self._clock >= self._release_runtime_s

    def release(self) -> InitialResponsePackage | None:
        """交付整包（一次性；未到可见时刻、已交付或已关闭时返回 None）。

        Returns:
            :class:`InitialResponsePackage`；未到可见时刻返回 ``None``。
        """
        if not self.has_result():
            return None
        self._released = True
        package = InitialResponsePackage(
            target=self._target,
            mpc=self._mpc,
            request=self._request,
            result=self._result,
            outcome=self._outcome,
            release_runtime_s=self._release_runtime_s,
            error=self._error,
        )
        return package

    def take_controller(self) -> MPCController:
        """一次性移交候选控制器及其清理责任（仅交付后允许）。

        Returns:
            交付包中的同一候选控制器对象（不创建替代对象）。

        Raises:
            RuntimeError: 尚未交付、已关闭、已移交或候选不存在。
        """
        if self._closed:
            raise RuntimeError("首响应已关闭，不能接管候选控制器")
        if not self._released:
            raise RuntimeError("首响应尚未交付，不能接管候选控制器")
        if not self._owns_controller or self._mpc is None:
            raise RuntimeError("首响应没有可接管的候选控制器")
        self._owns_controller = False
        return cast(MPCController, self._mpc)

    def close(self) -> None:
        """关闭尚由本响应保管的候选（重复调用不再次尝试停止）。

        只解除本类对候选的清理责任并尝试一次 ``stop``，不改写已交付/
        可见/接纳等历史事实，也不产生 release/apply/execute 事件。清理
        异常只记录日志：不重试、不向外抛出、不覆盖调用方的原异常。
        """
        if self._closed:
            return
        self._closed = True
        if not self._owns_controller:
            return
        candidate = self._mpc
        # 先解除清理责任再调用 stop：即便 stop 抛错，重复 close 也不会
        # 第二次尝试。
        self._owns_controller = False
        _stop_initial_response_candidate(candidate)


def _default_target_preparer(world: Any) -> Any:
    """默认目标准备：隔离查询环境计算（不读/不写 live World）。"""
    return prepare_episode_target(world)


def _default_controller_factory(
    world: Any,
    target: Any,
) -> MPCController:
    """默认候选 MPC 构造：与旧装配同一 MPCConfig/MPCController 构造知识。"""
    mpc, _mpc_config = _construct_mpc(
        world, near_threshold=int(target.near_threshold),
    )
    return mpc


# ---------------------------------------------------------------------------
# 运行期组件（World 阶段）：感知 / 安全 / 执行安全事实（RM65 与 R1D 唯分支）
# ---------------------------------------------------------------------------


def build_episode_perception(world: Any) -> SimPerception:
    """按 World 事实构造本回合唯一的感知组件。

    感知模式需要在目标准备之前先完成一次采样（首次输入与目标同快照），
    宿主用本函数构造组件后交给 :func:`assemble_episode` /
    :func:`assemble_timed_world` 复用，避免同一 World 的 RNG 被第二次消费，
    也避免同一回合出现两份门控状态。

    Args:
        world: 世界阶段事实（需 ``config``/``dt``/``rng``/``execution``）。

    Returns:
        :class:`~src.ilqt.components.sim_perception.SimPerception` 实例。
    """
    obs_gate = _build_obs_gate(world.config, world.dt, world.rng)
    return SimPerception(world.execution, obs_gate=obs_gate)


@dataclass(frozen=True)
class _RuntimeParts:
    """准备阶段事实 → 运行期对象（不依赖 Target，MPC 绑定前即可构造）。"""

    perception: Any
    safety: Any
    execution_safety: Any
    hard_x_body_ids: list[int]
    contact_observer: Any
    contact_checker: Any
    gravity_policy: Any
    x_wall_kwargs: dict[str, Any]
    obs_gate: Any


def _build_runtime_parts(
    prep: Any, *, perception: Any | None = None
) -> _RuntimeParts:
    """装配感知/安全组件与执行安全事实（旧路径与显式 timing 共用）。

    本函数只依赖 World 阶段事实（配置、模型、limits、机器人身份），不读取
    目标（窗口/IK/Tube/方向）；RM65 与 R1D 两条互斥分支集中在此一处，避免
    显式 timing 新路径复制安全参数差异。

    Args:
        prep: :class:`EpisodePreparation` 或 :class:`EpisodeWorld`。
        perception: 已由 :func:`build_episode_perception` 构造的感知组件；
            ``None`` 时按本函数事实新建（保持旧路径兼容）。

    Returns:
        :class:`_RuntimeParts`。
    """
    bundle = prep.bundle
    execution = prep.execution
    robot_id = prep.robot_id
    limits = prep.limits

    if perception is None:
        perception = build_episode_perception(prep)
    # 门控引用只用于诊断/测试（与旧 EpisodeAssembly.obs_gate 语义一致）。
    obs_gate = getattr(perception, "_obs_gate", None)

    hard_x_body_ids: list[int] = []
    # C-003/C-008：执行层 X 墙参数只对 RM65 注入（R1D 不传 → 缺省无墙，
    # 完全保持旧行为；R1D 的机身保护由禁止接触检查器承担）。
    x_wall_kwargs: dict[str, Any] = {}
    # 禁止接触观察器只在 R1D 分支构建；RM65 保持 None（legacy 兼容）。
    contact_observer: Any = None
    contact_checker: Any = None
    # R5-02：仅 V12 装配把 actuator 映射的重力前馈显式绑定到安全链路；
    # 历史/直接 API 调用保持 6eb 无重力语义。
    from src.ilqt.components.execution_physics import ActuatorGravityPolicy

    # R6-B：策略对象不绑定 live 环境/单 scratch；每次调用使用传入环境的
    # 完整 data 快照在按模型隔离的 scratch 上计算，fork 后各自独占 scratch。
    gravity_policy = None if prep.is_position_mode else ActuatorGravityPolicy()
    if robot_id == "rm65":
        # 旧 RM65 路径：默认滤波参数构造（与 T0 逐位一致）；T5 起启用
        # 有限恢复能力，因此窗口缺失时必须 fail-closed（require=True）。
        safety = PredictiveSafetyFilter(
            execution,
            limits,
            is_position_mode=prep.is_position_mode,
            recovery_tail_control=_build_recovery_tail_control(prep, execution),
            require_recovery_window=True,
            gravity_control=gravity_policy,
        )
        hard_x_body_ids = _resolve_body_ids(
            execution.model, tuple(bundle.x_wall.body_names),
        )
        # X 墙阈值/开关取 bundle 单一事实来源；执行层用相同阈值锁存
        # ``x_wall_violation``（C-003：不再使用硬编码 -0.1 的 PD 推回）。
        x_wall_kwargs = {
            "x_wall_limit": float(bundle.x_wall.limit),
            "x_wall_enabled": bool(bundle.x_wall.enabled),
        }
    else:
        # 保护对解析一次，同时供安全滤波 checker 与接触观察器使用，
        # 保证两条安全路径看到完全相同的 geom ID 对（单一事实来源）。
        pairs = _resolve_geom_pairs(
            execution.model, tuple(bundle.protected_contacts),
        )
        checker = ForbiddenContactChecker.from_env(execution, pairs)
        contact_checker = checker
        safety = PredictiveSafetyFilter(
            execution,
            limits,
            is_position_mode=prep.is_position_mode,
            arm_nq=int(execution.NQ),
            enable_x_wall=bool(bundle.x_wall.enabled),
            contact_checker=checker,
            x_wall_body_names=tuple(bundle.x_wall.body_names),
            x_wall_limit=float(bundle.x_wall.limit),
            recovery_tail_control=_build_recovery_tail_control(prep, execution),
            require_recovery_window=True,
            gravity_control=gravity_policy,
        )
        # S2/S4：观察器挂到执行环境上，由真实物理步驱动；初始位形在这里
        # 立即检查，initial 违例时 runner 不会执行第一步。
        contact_observer = build_contact_observer(execution.model, pairs)
        execution.set_contact_observer(contact_observer)
        contact_observer.check_initial(
            np.array(execution.data.qpos, copy=True),
        )

    # I1：把组装时真实执行安全事实（同一 RobotLimits/控制模式/墙体/保护对）
    # 冻结为只读上下文，并以窄回调注入规划；规划准入与执行层看到同一组
    # 硬条件（TCP 1.8、k_hit=99、X 墙、禁止对），不再用规划默认值冒充。
    execution_safety = ExecutionSafetyFacts(
        execution,
        limits,
        is_position_mode=prep.is_position_mode,
        enable_x_wall=bool(bundle.x_wall.enabled),
        x_wall_body_names=tuple(bundle.x_wall.body_names),
        x_wall_limit=float(bundle.x_wall.limit),
        contact_checker=contact_checker,
        gravity_control=gravity_policy,
    )
    return _RuntimeParts(
        perception=perception,
        safety=safety,
        execution_safety=execution_safety,
        hard_x_body_ids=hard_x_body_ids,
        contact_observer=contact_observer,
        contact_checker=contact_checker,
        gravity_policy=gravity_policy,
        x_wall_kwargs=x_wall_kwargs,
        obs_gate=obs_gate,
    )


def _build_sim_component(
    prep: Any,
    mpc: Any | None,
    *,
    sim_component_cls: Callable[..., Any],
    initial_hitting_tube: Any,
    x_wall_kwargs: dict[str, Any],
    hard_x_body_ids: list[int],
) -> tuple[SimComponent, dict[str, Any]]:
    """构造执行+诊断组件并完成初态 seeding（旧路径与显式 timing 共用）。

    Args:
        prep: :class:`EpisodePreparation` 或 :class:`EpisodeWorld`。
        mpc: 已绑定控制器或 ``None``（显式 timing 的 World 阶段）。
        sim_component_cls: 执行组件类（facade 注入以支持 monkeypatch）。
        initial_hitting_tube: 首计划 Tube（World 阶段可为 ``None``）。
        x_wall_kwargs: RM65 执行层 X 墙参数（R1D 为空 dict）。
        hard_x_body_ids: 执行层 X 墙硬约束 body ID 列表（R1D 为空）。

    Returns:
        ``(sim_component, geometry)``；``geometry`` 含球/拍半径、接触 geom
        ID 与权威拍面 geom 名，供装配/评分证据透传。
    """
    execution = prep.execution
    bundle = prep.bundle
    robot_id = prep.robot_id
    scene_cfg = prep.scene_cfg

    ball_radius = float(scene_cfg.get("ball_radius", DEFAULT_BALL_RADIUS))
    racket_radius = _racket_radius_from_bundle(bundle)
    proximity_margin = float(DEFAULT_PROXIMITY_MARGIN)
    if robot_id == "rm65":
        # RM65 显式传 V12 旧值，确保与旧 SimComponent 缺省逐位一致；
        # 接触判定保持旧 geom 名子串路径（不传解析 ID）
        ball_radius = DEFAULT_BALL_RADIUS
        racket_radius = DEFAULT_RACKET_RADIUS
        contact_ball_geom_id: int | None = None
        contact_racket_geom_ids: tuple[int, ...] | None = None
        contact_face_geom_name: str | None = None
    else:
        contact_ball_geom_id = int(bundle.geometry.ball_geom_id)
        contact_racket_geom_ids = _resolve_geom_ids(
            execution.model, bundle.geometry.racket_geom_names,
        )
        # D-006：拍面身份只取自 bundle 的几何事实（单源），供 v3 评分判定
        # 真实拍面接触；不得在此用名字子串或 hit_type 等旧标签推测。
        contact_face_geom_name = str(bundle.geometry.racket_face_geom)
    sim_component = sim_component_cls(
        execution,
        mpc,
        prep.limits,
        prep.init_q,
        prep.is_position_mode,
        hard_x_body_ids,
        initial_hitting_tube,
        prep.tube_cfg,
        prep.dt,
        always_collision=prep.always_collision_value,
        ball_geom_id=contact_ball_geom_id,
        racket_geom_ids=contact_racket_geom_ids,
        ball_radius=ball_radius,
        racket_radius=racket_radius,
        proximity_margin=proximity_margin,
        # PT-R1-01：主动关节 dof 地址由绑定事实显式注入（R1D 球 dof 0..5
        # 在前、主动关节 dof 6..12），执行层不得用 `[:nu]` 前缀取广义力。
        active_dof_indices=bundle.active_dof_indices,
        # C-003/C-008：RM65 执行层 X 墙锁存参数（R1D 空 dict → 缺省无墙）。
        **x_wall_kwargs,
    )
    geometry: dict[str, Any] = {
        "ball_radius": float(ball_radius),
        "racket_radius": float(racket_radius),
        "proximity_margin": proximity_margin,
        "contact_ball_geom_id": contact_ball_geom_id,
        "contact_racket_geom_ids": contact_racket_geom_ids,
        "contact_face_geom_name": contact_face_geom_name,
    }
    return sim_component, geometry


# ---------------------------------------------------------------------------
# 显式 timing World 阶段装配（目标未知、MPC 未绑定，S5）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimedRuntimeAssembly:
    """显式 timing 的 World 阶段装配结果（尚无目标/尚未绑定控制器）。

    Attributes:
        perception: 感知组件。
        safety: 安全滤波组件（已绑定执行物理视图）。
        sim_component: 执行+诊断组件（``mpc=None``，等待 D0 后绑定）。
        execution_safety: 执行安全事实（候选 controller 准入注入源）。
        hard_x_body_ids: X 墙硬约束 body ID 列表。
        backend: 控制器实际后端（World 阶段以环境兼容性推断）。
        geometry: 球/拍半径、接触 geom ID 与权威拍面 geom 名。
        obs_gate: 观测门控或 ``None``。
        contact_observer: 禁止接触观察器或 ``None``。
    """

    perception: Any
    safety: Any
    sim_component: SimComponent
    execution_safety: Any
    hard_x_body_ids: list[int]
    backend: dict[str, str]
    geometry: dict[str, Any]
    obs_gate: Any
    contact_observer: Any = None

    @property
    def contact_face_geom_name(self) -> str | None:
        """权威拍面 geom 名（R1D 来自 bundle 单源；RM65 为 None）。"""
        return self.geometry.get("contact_face_geom_name")

    def set_recovery_window(
        self,
        *,
        physical_step: int,
        remaining_main_steps: int,
        remaining_post_hit_steps: int = 0,
    ) -> None:
        """为当前物理步设置有限恢复窗口（S5 timed 受检观察使用）。

        Args:
            physical_step: 发球后已完成物理步数 ``n``。
            remaining_main_steps: 主段剩余预算（``T − n``）。
            remaining_post_hit_steps: 尾段预算；timed 模式固定 0。
        """
        from src.ilqt.components.predictive_safety import RecoveryWindow

        set_window = getattr(self.safety, "set_recovery_window", None)
        if not callable(set_window):
            return
        if remaining_main_steps <= 0 and remaining_post_hit_steps <= 0:
            set_window(None)
            return
        set_window(
            RecoveryWindow(
                physical_step=int(physical_step),
                remaining_main_steps=int(remaining_main_steps),
                remaining_post_hit_steps=int(remaining_post_hit_steps),
            )
        )


def _seed_sim_component(sim_component: SimComponent, prep: Any) -> None:
    """写入回合初态 history 首帧（旧路径与显式 timing 共用）。

    Args:
        sim_component: 已构造（并已绑定安全物理视图）的执行组件。
        prep: :class:`EpisodePreparation` 或 :class:`EpisodeWorld`。
    """
    sim_component.X_history = [prep.x0.copy()]
    sim_component.history_includes_initial_state = True
    # R07：球位置/速度 history 首帧必须与环境实际初态（p0_real/v0_real）
    # 同源。旧实现用 p0（扰动前）会与 set_ball_state(p0_real, ...) 及产物
    # ball_initial 自相矛盾（ball_speed_perturb_pct≠0 时 p0_real ≠ p0）。
    _seed_ball_history(
        sim_component, ball_pos=prep.p0_real, ball_vel=prep.v0_real,
    )


def _default_timed_controller_factory(
    world: Any,
    target: Any,
    *,
    timing: Any,
    execution_safety: Any,
    mpc_controller_cls: Callable[..., Any] = MPCController,
    objective_evidence: Any | None = None,
) -> Any:
    """构造显式 timing 候选控制器（与旧装配共用 _construct_mpc 配置知识）。

    R1-09：timed 控制器必须接入与旧路径同一个 ``objective_evidence`` 记录器，
    使计划尝试/接纳记录进入回合产物，而不是另起一份可写状态。
    """
    mpc, _mpc_config = _construct_mpc(
        world,
        near_threshold=int(target.near_threshold),
        mpc_controller_cls=mpc_controller_cls,
        objective_evidence=objective_evidence,
    )
    mpc.set_execution_candidate_validator(
        execution_safety.validate_trajectory
    )
    mpc.set_execution_candidate_initializer(
        execution_safety.repair_initial_sequence
    )
    mpc.set_execution_safety_factory(execution_safety.fork)
    mpc.configure_timed_mode(timing)
    return mpc


def assemble_timed_world(
    world: Any,
    *,
    sim_component_cls: Callable[..., Any] = SimComponent,
    perception: Any | None = None,
) -> TimedRuntimeAssembly:
    """显式 timing 的 World 阶段装配：先有执行器/观察器/安全器（S5）。

    与旧装配共用同一安全参数绑定与 ``SimComponent`` 构造知识；区别仅在
    目标未知、MPC 未绑定（``mpc=None``），候选控制器由
    :func:`prepare_initial_response` 的 controller factory 在 D0 内部构造，
    宿主在首响应可见且门控通过后才 ``bind_controller``。

    Args:
        world: :class:`EpisodeWorld` 或同字段替身。
        sim_component_cls: 执行组件类（支持 monkeypatch 注入）。
        perception: 已构造的唯一感知组件；``None``（默认）时按旧路径新建。

    Returns:
        :class:`TimedRuntimeAssembly`。
    """
    parts = _build_runtime_parts(world, perception=perception)
    sim_component, geometry = _build_sim_component(
        world,
        None,
        sim_component_cls=sim_component_cls,
        initial_hitting_tube=None,
        x_wall_kwargs=parts.x_wall_kwargs,
        hard_x_body_ids=parts.hard_x_body_ids,
    )
    # R1-S04：安全预测绑定执行层物理视图，使等待/停止相位预测复用真实
    # 碰撞窗口（ball_was_hit/always_collision/k_hit/dist 判定）。
    bind_physics = getattr(parts.safety, "bind_execution_physics", None)
    if callable(bind_physics):
        bind_physics(sim_component)
    _seed_sim_component(sim_component, world)
    # S4：timed 有限恢复回放使用"当前候选一步 + 其后既有制动"语义。
    set_continuation = getattr(
        parts.safety, "set_timed_braking_continuation", None,
    )
    if callable(set_continuation):
        set_continuation(True)
    backend = _effective_backend(world.planning, world.bundle, None)
    return TimedRuntimeAssembly(
        perception=parts.perception,
        safety=parts.safety,
        sim_component=sim_component,
        execution_safety=parts.execution_safety,
        hard_x_body_ids=parts.hard_x_body_ids,
        backend=backend,
        geometry=geometry,
        obs_gate=parts.obs_gate,
        contact_observer=parts.contact_observer,
    )


def prepare_initial_response(
    world: Any,
    *,
    target_preparer: Callable[[Any], Any] | None = None,
    controller_factory: Callable[[Any, Any], MPCController] | None = None,
    ball_pos: np.ndarray | None = None,
    ball_vel: np.ndarray | None = None,
    arm_state: np.ndarray | None = None,
    ball_estimate: BallEstimate | None = None,
    origin_step: int = 0,
    delay_s: float | None = None,
    start_runtime_s: float = 0.0,
) -> InitialResponse:
    """准备延迟可见的整包首响应（S2 接口；S5 由回合宿主调用）。

    内部顺序固定：目标准备 → 候选 controller → 首请求 → 同一 ``do_replan``
    求解 → 结果准备。构造在主线程同步完成，但整包直到
    ``start_runtime_s + delay_s`` 才可见；目标不可达/准备异常收敛为有来源的
    终态包，不抛出（不伪造有效轨迹）。

    S3 输入合同：``ball_estimate`` 给出时，目标、首请求球态、控制器求解
    使用**同一快照**；``origin_step=n`` 进入首请求 ``step``/剩余期限与
    ``PlanTiming.origin_step``。真值路径（``None``/0）保持旧 ``p0_real/
    v0_real`` 与 ``step=0`` 行为逐位不变。

    Args:
        world: :class:`~src.sim.episode.preparation.EpisodeWorld`（或同字段替身）。
        target_preparer: 目标准备函数；默认
            :func:`~src.sim.episode.preparation.prepare_episode_target`。
        controller_factory: 候选 controller 工厂 ``(world, target) -> MPC``；
            默认用与旧装配相同的配置构造知识创建未绑定控制器。
        ball_pos: 首请求球位置；默认 ``world.p0_real``（R1-01：与执行器
            live 球初态和 history 首帧同源，而不是名义 ``world.p0``）。
            传入 ``ball_estimate`` 时默认取快照位置。
        ball_vel: 首请求球速度；默认 ``world.v0_real``（感知路径取快照速度）。
        arm_state: 首请求臂状态 [q, qdot]；默认 ``world.x0``。
        ball_estimate: 感知快照；``None`` = 真值/旧路径。
        origin_step: 快照相对发球时刻的绝对物理步 ``n``（真值路径必须 0）。
        delay_s: 首响应延迟 D0（秒）；``None`` 表示永不自动可见。
        start_runtime_s: 首响应计时起点（发球释放的虚拟运行时间）。

    Returns:
        :class:`InitialResponse`。
    """
    import time as _time

    origin_step = int(origin_step)
    if origin_step < 0:
        raise ValueError(
            f"prepare_initial_response: origin_step 不得为负，得到 {origin_step}"
        )
    if ball_estimate is None and origin_step != 0:
        raise ValueError(
            "prepare_initial_response: 真值路径的 origin_step 必须为 0，"
            f"得到 {origin_step}"
        )
    t_start = _time.perf_counter()
    start = validate_runtime_s(start_runtime_s, name="start_runtime_s")
    release_runtime_s: float | None
    if delay_s is None:
        release_runtime_s = None
    else:
        release_runtime_s = start + validate_runtime_s(
            delay_s, name="first_response_delay_s",
        )

    # S3：感知路径以同一估计快照作为目标/首请求的唯一球输入，不与
    # world.p0_real/v0_real 混用（否则目标/求解两套来源）。
    default_pos: Any
    default_vel: Any
    if ball_estimate is not None:
        default_pos = ball_estimate.position
        default_vel = ball_estimate.velocity
    else:
        # R1-01：默认使用 World 阶段真实安装到执行器的 p0_real/v0_real；
        # 名义 p0/v0 在球速扰动时与 live 球态不同源，会造成规划/物理分叉。
        # 兼容缺少 p0_real 字段的测试替身（回退名义 p0/v0）。
        default_pos = getattr(world, "p0_real", None)
        if default_pos is None:
            default_pos = world.p0
        default_vel = getattr(world, "v0_real", None)
        if default_vel is None:
            default_vel = world.v0
    pos = np.asarray(
        default_pos if ball_pos is None else ball_pos, dtype=np.float64,
    ).copy()
    vel = np.asarray(
        default_vel if ball_vel is None else ball_vel, dtype=np.float64,
    ).copy()
    arm = np.asarray(
        world.x0 if arm_state is None else arm_state, dtype=np.float64,
    ).copy()

    target: Any | None = None
    mpc: Any | None = None
    request: Any | None = None
    result: Any | None = None
    # S9/F-03：从合法准备链起点创建 0 号时序元数据。阶段状态只按真实
    # 执行顺序推进；异常/不可达/永不交付都返回完整来源，不伪造已执行阶段。
    phases = _new_first_response_phases()
    solver_called = False
    generation: int | None = None
    request_step: int | None = None

    def _run_phase(name: str, action: Callable[[], Any]) -> Any:
        """执行一个准备阶段并记录真实墙钟/状态（异常阶段记 ``error``）。"""
        record = phases[name]
        started = _time.perf_counter()
        try:
            value = action()
        except Exception as exc:
            record["wall_s"] = max(0.0, _time.perf_counter() - started)
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["status"] = "error"
            raise
        record["wall_s"] = max(0.0, _time.perf_counter() - started)
        record["status"] = "ok"
        return value

    def _build_response(
        *,
        outcome: str,
        error: str | None,
    ) -> InitialResponse:
        """按当前真实事实构造首响应（含 0 号准备链快照）。"""
        total_wall = max(0.0, _time.perf_counter() - t_start)
        failed_phase = next(
            (
                name
                for name in FIRST_RESPONSE_PHASES
                if phases[name]["status"] == "error"
            ),
            None,
        )
        solver_wall: float | None = (
            phases["first_solve"]["wall_s"] if solver_called else None
        )
        timing_facts: dict[str, Any] = {
            "schema": FIRST_RESPONSE_TIMING_SCHEMA,
            "request_id": 0,
            "outcome": outcome,
            "error": error,
            "submitted_runtime_s": start,
            "ready_runtime_s": release_runtime_s,
            "origin_step": int(origin_step),
            "request_step": request_step,
            # S3：命中绝对步 = 局部命中步 + origin_step，只在此换算一次。
            "hit_step_absolute": (
                None
                if getattr(target, "hit_info", None) is None
                else int(getattr(target, "origin_step", origin_step))
                + int(getattr(target, "k_hit_total", 0))
            ),
            "ball_sample_id": (
                None
                if ball_estimate is None
                else (
                    int(ball_estimate.sample_id[0]),
                    int(ball_estimate.sample_id[1]),
                )
            ),
            "ball_observed_at": (
                None if ball_estimate is None else float(ball_estimate.observed_at)
            ),
            "ball_state_at": (
                None if ball_estimate is None else float(ball_estimate.state_at)
            ),
            "ball_source": (
                None if ball_estimate is None else str(ball_estimate.source)
            ),
            "generation": generation,
            "controller_created": mpc is not None,
            "request_built": request is not None,
            "solver_called": bool(solver_called),
            # 只有真正进入首求解阶段才可能有实测 wall；未调用保持 None。
            "solver_wall_s": solver_wall,
            "wall_source": (
                "perf_counter" if solver_wall is not None else None
            ),
            "preparation_wall_s": total_wall,
            "preparation_wall_source": "perf_counter",
            "failed_phase": failed_phase,
            "phases": tuple(dict(record) for record in phases.values()),
            "phase_status": {
                name: str(record["status"])
                for name, record in phases.items()
            },
            "is_first_plan": True,
        }
        return InitialResponse(
            target=target,
            mpc=mpc,
            request=request,
            result=result,
            outcome=outcome,
            release_runtime_s=release_runtime_s,
            error=error,
            preparation_wall_s=total_wall,
            timing_facts=timing_facts,
        )

    try:
        if target_preparer is not None:
            target = _run_phase(
                "target_preparation", lambda: target_preparer(world),
            )
        elif ball_estimate is None and origin_step == 0:
            target = _run_phase(
                "target_preparation", lambda: _default_target_preparer(world),
            )
        else:
            target = _run_phase(
                "target_preparation",
                lambda: prepare_episode_target(
                    world,
                    ball_estimate=ball_estimate,
                    origin_step=origin_step,
                ),
            )
        if getattr(target, "hit_info", None) is None:
            # 目标不可达是真实首响应终态：请求/求解阶段未进入，保持
            # ``not_started``，不伪造 solver 已执行。
            return _build_response(
                outcome="unreachable",
                error="target_unreachable",
            )
        factory = (
            _default_controller_factory
            if controller_factory is None
            else controller_factory
        )
        mpc = _run_phase(
            "controller_creation",
            lambda: factory(world, target),
        )
        # 代际来自控制器只读公开属性（无 controller 时保持 None）。
        generation = int(getattr(mpc, "timed_generation", 0))
        if ball_estimate is None and origin_step == 0:
            request = _run_phase(
                "first_request",
                lambda: mpc.begin_deferred_start(pos, vel, arm),
            )
        else:
            request = _run_phase(
                "first_request",
                lambda: mpc.begin_deferred_start(
                    pos,
                    vel,
                    arm,
                    ball_estimate=ball_estimate,
                    origin_step=origin_step,
                ),
            )
        request_step = int(getattr(request, "step", 0))

        def _solve_first_plan() -> Any:
            nonlocal solver_called
            solver_called = True
            return mpc.solve_deferred_start(request)

        result = _run_phase("first_solve", _solve_first_plan)

        def _prepare_result() -> None:
            result.timing = PlanTiming(
                request_id=0,
                submitted_runtime_s=start,
                ready_runtime_s=release_runtime_s,
                origin_step=int(origin_step),
            )

        _run_phase("result_preparation", _prepare_result)
        return _build_response(outcome="ok", error=None)
    except Exception as exc:
        logger.exception("prepare_initial_response: 首响应准备失败")
        return _build_response(
            outcome="error",
            error=f"{type(exc).__name__}: {exc}",
        )
    except BaseException:
        # R3-01：准备链在首响应交付前抛出 BaseException（如 KeyboardInterrupt、
        # SystemExit）时，候选控制器可能已创建但调用者拿不到引用；必须在本
        # 构造边界内停止一次，再用裸 raise 原样传播异常对象与 traceback。
        # 清理自身异常只记录，不覆盖原异常；Exception 仍走上面的 error 响应终态。
        _stop_initial_response_candidate(mpc)
        raise


def _stop_initial_response_candidate(mpc: Any | None) -> None:
    """停止仍归首响应保管的候选控制器（构造边界与 ``close`` 共用）。

    Args:
        mpc: 已创建但尚未被接管/未被交付的候选控制器；``None`` 表示未创建。
    """
    if mpc is None:
        return
    stop = getattr(mpc, "stop", None)
    if not callable(stop):
        return
    try:
        stop()
    except BaseException:
        logger.exception("首响应候选控制器清理失败（不重试、不覆盖原异常）")


def assemble_episode(
    prep: EpisodePreparation,
    *,
    mpc_controller_cls: Callable[..., Any] = MPCController,
    sim_component_cls: Callable[..., Any] = SimComponent,
    dump_trajectory: Path | None = None,
    post_exec_hooks: tuple[Callable[[object], None], ...] = (),
    objective_evidence: Any | None = None,
    perception: Any | None = None,
) -> EpisodeAssembly:
    """把准备阶段事实组装成可运行的 ``EpisodeRunner``。

    行数说明（contracts §1.7）：约 156 行，主要是 RM65 / R1D 两条互斥的
    组件构造分支（安全过滤器、球/拍半径与 contact geom）。再抽子函数会把
    ``prep`` 的十余个字段作为参数透传，收益低；同一处对照两套分支更利于
    审查参数差异，故保留。

    Args:
        prep: 准备阶段结果（``hit_info`` 必须非 ``None``）。
        mpc_controller_cls: MPC 控制器类；facade 在调用时注入当前模块属性，
            使 monkeypatch 生效。
        sim_component_cls: 执行组件类；同样由 facade 在调用时注入。
        dump_trajectory: 轨迹 npz 落盘路径；决定是否构造 recorder。
        post_exec_hooks: 调用方额外 hook（外部诊断/副作用回调），保持旧
            post_exec 语义；不与记录类 on_executed hook 同槽。
        objective_evidence: 可选目标/执行证据记录器（同一实例同时交给
            MPC 与 runner：控制器侧记录目标生效点/消费证据，runner 侧记录
            执行调用 started/completed/raised）。``None``（默认）时保持旧行为。
        perception: 已构造的唯一感知组件；感知模式传入以便与准备阶段共享
            同一份采样/门控状态，``None``（默认）时按旧路径新建。

    Returns:
        :class:`EpisodeAssembly`。
    """
    bundle = prep.bundle

    # ── 7. MPC 配置/控制器（旧 L839-917）──────────────────────────────
    # 构造知识与显式 timing 的候选 controller 共用 `_construct_mpc`（同一
    # MPCConfig/MPCController 参数来源）；这里不保留第二份参数映射。
    mpc, mpc_config = _construct_mpc(
        prep,
        near_threshold=int(prep.near_threshold),
        mpc_controller_cls=mpc_controller_cls,
        objective_evidence=objective_evidence,
    )
    # 求解器实际后端以构造出的实例为准（P2：旧实现只看环境兼容性，把已启用
    # 的 C++ 内核误记为 python-analytic）。早退路径仍用准备阶段的推断值。
    backend = _effective_backend(prep.planning, bundle, mpc)

    # ── 8. 组件组装（旧 L919-982；与显式 timing 的 World 阶段共用）──
    parts = _build_runtime_parts(prep, perception=perception)
    perception = parts.perception
    safety = parts.safety
    execution_safety = parts.execution_safety
    hard_x_body_ids = parts.hard_x_body_ids
    contact_observer = parts.contact_observer
    obs_gate = parts.obs_gate

    # I1：把组装时真实执行安全事实（同一 RobotLimits/控制模式/墙体/保护对）
    # 冻结为只读上下文，并以窄回调注入规划；规划准入与执行层看到同一组
    # 硬条件（TCP 1.8、k_hit=99、X 墙、禁止对），不再用规划默认值冒充。
    mpc.set_execution_candidate_validator(
        execution_safety.validate_trajectory
    )
    # C：仅当原初值被执行准入拒绝时，用原制动律生成可执行初始猜测
    # （不改变目标、预算、控制盒或安全阈值）。
    mpc.set_execution_candidate_initializer(
        execution_safety.repair_initial_sequence
    )
    # R1-S02：异步 worker 必须拿到自己的安全上下文克隆（独立 kin env 与
    # 独立禁止对检查器数据），不能复用主线程规划事实或 live 检查器数据。
    mpc.set_execution_safety_factory(execution_safety.fork)

    # T5：主段每步由 runner 的 pre_plan hook 提供有限恢复窗口（含当前待执行
    # 步与尾段 20 步）；窗口只描述本步执行事实，不承诺原计划后续安全。
    from src.ilqt.components.predictive_safety import RecoveryWindow
    from src.sim.episode.post_hit import _POST_HIT_STEPS

    recovery_window_state: dict[str, int] = {"max_steps": int(prep.total_steps)}

    def _update_recovery_window(ctx: object) -> None:
        # 兼容只实现两步 filter 协议的最小安全替身：真实
        # PredictiveSafetyFilter 提供 set_recovery_window；无该能力时不注入
        # 窗口（相应测试替身不承担有限恢复验证职责）。
        set_window = getattr(safety, "set_recovery_window", None)
        if not callable(set_window):
            return
        step = int(getattr(ctx, "step_count", 0))
        if step == 0 and not recovery_window_state.get("epoch_reset"):
            # R1-P05：新回合首个执行步边界重置窗口消费/epoch 跟踪。
            reset_tracking = getattr(safety, "reset_recovery_tracking", None)
            if callable(reset_tracking):
                reset_tracking()
            recovery_window_state["epoch_reset"] = 1
        max_steps = int(recovery_window_state["max_steps"])
        remaining_main = max(0, max_steps - step)
        # R1-P05：窗口的 physical_step 必须来自真实执行边界（含首飞
        # advance_ball），不能沿用主循环计划步；主预算/剩余步仍按原
        # ``ctx.step_count`` 语义计算（首飞不消耗主段 budget）。
        physical_step = step
        facts_fn = getattr(sim_component, "prediction_facts", None)
        if callable(facts_fn):
            try:
                facts = facts_fn()
                candidate = int(getattr(facts, "step", -1))
            except Exception:  # noqa: BLE001 - 事实读取失败走计划步回退
                candidate = -1
            if candidate >= 0:
                physical_step = candidate
        if remaining_main + _POST_HIT_STEPS <= 0:
            set_window(None)
            return
        set_window(
            RecoveryWindow(
                physical_step=physical_step,
                remaining_main_steps=remaining_main,
                remaining_post_hit_steps=_POST_HIT_STEPS,
            )
        )

    # 执行+诊断组件与球/拍接触几何（旧 L919-982；构造知识单源）。
    sim_component, geometry = _build_sim_component(
        prep,
        mpc,
        sim_component_cls=sim_component_cls,
        initial_hitting_tube=prep.initial_hitting_tube,
        x_wall_kwargs=parts.x_wall_kwargs,
        hard_x_body_ids=parts.hard_x_body_ids,
    )
    ball_radius = float(geometry["ball_radius"])
    racket_radius = float(geometry["racket_radius"])
    proximity_margin = float(geometry["proximity_margin"])
    contact_ball_geom_id = geometry["contact_ball_geom_id"]
    contact_racket_geom_ids = geometry["contact_racket_geom_ids"]
    contact_face_geom_name = geometry["contact_face_geom_name"]

    # R1-S04：安全预测绑定执行层物理视图，使主段多步预测复用真实碰撞窗口
    # （ball_was_hit/always_collision/k_hit/dist 判定），不再看模型残留态。
    bind_physics = getattr(safety, "bind_execution_physics", None)
    if callable(bind_physics):
        bind_physics(sim_component)
    _seed_sim_component(sim_component, prep)

    recorder, on_executed_hooks, post_exec_hook_list = build_execution_hooks(
        prep,
        dump_trajectory=dump_trajectory,
        post_exec_hooks=post_exec_hooks,
    )

    runner = EpisodeRunner(
        mpc=mpc,
        perception=perception,
        safety=safety,
        executor=sim_component,
        pre_plan_hooks=[_update_recovery_window],
        on_executed_hooks=list(on_executed_hooks),
        post_exec_hooks=list(post_exec_hook_list),
        # B3/T8：执行调用证据（started/completed/raised）由 runner 唯一执行
        # 入口写入；None 时保持旧行为。
        objective_evidence=objective_evidence,
    )

    return EpisodeAssembly(
        mpc=mpc,
        mpc_config=mpc_config,
        perception=perception,
        safety=safety,
        sim_component=sim_component,
        runner=runner,
        recorder=recorder,
        on_executed_hooks=on_executed_hooks,
        backend=backend,
        hard_x_body_ids=hard_x_body_ids,
        ball_radius=float(ball_radius),
        racket_radius=float(racket_radius),
        proximity_margin=proximity_margin,
        contact_ball_geom_id=contact_ball_geom_id,
        contact_racket_geom_ids=contact_racket_geom_ids,
        obs_gate=obs_gate,
        contact_observer=contact_observer,
        contact_face_geom_name=contact_face_geom_name,
        recovery_window_state=recovery_window_state,
    )
