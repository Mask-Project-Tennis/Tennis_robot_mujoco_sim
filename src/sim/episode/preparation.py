"""V12 回合的准备阶段（配置解析 → 机器人事实 → 发球 → 击打点/Tube）。

本模块承担原 ``run_v12_episode`` 前半段（约 1–5 步）的全部职责，并把结果
收敛为不可变的准备记录。为支持 R1D 显式 timing 实验（到期发球不依赖目标
计算成功），准备过程拆成两段事实：

* :class:`EpisodeWorld`（:func:`prepare_episode_world`）：配置解析/机器人
  bundle/限位、唯一 RNG 与来球采样、初始物理状态 ``p0_real/v0_real/x0``、
  主控制截止所需的 ``follow_through_steps`` 等"无需目标知识即可成立"的事实；
* :class:`EpisodeTargetPreparation`（:func:`prepare_episode_target`）：在
  **隔离查询环境**上计算的击打点/IK 过滤/方向/阶段阈值/候选窗口/Tube。

旧 ``timing=None`` 路径仍由 :func:`prepare_episode` 按旧顺序组合两段并返回
:class:`EpisodePreparation`，行为与拆分前逐位一致：

1. 收集显式运行时覆盖、解析 ``ResolvedV12Config``、构建机器人 bundle 并
   把限位覆盖真正落到 bundle；
2. 解析发球模式所需的场景/发球事实（shoulder_pos、工作空间、重力等）；
3. 创建唯一 RNG 并按旧顺序生成来球初态；
4. 计算击打点、IK 可达性后过滤、固定击打方向/随挥方向、阶段阈值；
5. 搜索候选击打窗口并构建 initial Tube；
6. 应用球速耦合扰动、重置环境并写入球初态，得到 ``p0_real/v0_real/x0``。

约定：

* 本模块不构造 MPC/组件/runner（由 ``assembly`` 负责），也不写任何文件；
* RNG 只在这里创建一次，发球分支的消费次数/顺序与旧实现逐字一致；
* Target 计算只在隔离查询环境（``clone_prediction_environment``）上执行，
  不得改写 live 执行环境或 World 事实；``query_env`` 直接传 live execution
  会被拒绝（fail-closed）；
* 早退（``hit_info is None``）时返回 ``hit_info=None`` 的实例，由
  ``execution`` 阶段转交 ``results.build_unreachable_result``；
* 状态所有权：``bundle``/``execution``/``planning``/``rng`` 由本阶段创建，
  随后交给 :class:`EpisodePreparation` 的唯一持有者（execution 编排层）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from src.ilqt.tube_builder import build_hitting_tube, search_hit_window
from src.ilqt.tube_types import HittingTube, HitWindow, TubeConfig
from src.perception.types import BallEstimate, validate_ball_estimate
from src.robot.constants import INIT_Q_LEFT
from src.sim.configuration.types import ResolvedV12Config
from src.sim.configuration.validation import resolve_fixed_serve_initial_state
from src.sim.episode.objective_wiring import prepare_episode_objective
from src.sim.episode.physics import PhysicsOverride, apply_physics_override
from src.sim.episode_runtime import (
    UNSET,
    UnsetType,
    apply_runtime_limits,
    resolve_requested_execution_cap,
    resolve_runtime_options,
)
from src.sim.v12_robot_adapter import V12RobotBundle, build_v12_robot
from src.tennis.ball import (
    generate_ball_from_serve_box,
    generate_ball_to_target_box,
)
from src.tennis.hitting import find_hitting_point_physics

# 固定击打方向的兜底值（对应 ``configs/default.yaml`` 的
# ``hitting.hit_direction`` 缺省 [0, -1, 0.3]）。仅在 ``--fixed-direction``
# 且 runtime 与 ``hitting`` 配置都未给出方向时使用；完整优先级见
# :func:`_resolve_hit_direction`。
_DEFAULT_HIT_DIRECTION = (0.0, -1.0, 0.3)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 机器人事实 / 配置辅助
# ---------------------------------------------------------------------------


def _set_rm65_left_arm(execution: Any, left_q: np.ndarray) -> None:
    """把 RM65 左臂（不被驱动的 6 关节）设到待机角。

    旧脚本在每次 ``env.reset(init_q)`` 后手动写 ``qpos[NQ:NQ+LEFT_ARM_NQ]``
    与同段 qvel=0（L674-675、L831-832）。RM65Env.reset 不设置左臂，故共享
    管线必须在重置后补这一步以保持 T0 逐位一致；R1D 场景对侧臂已烘成静态
    几何、不存在左臂关节，因此不调用本函数。
    """
    nq = int(execution.NQ)
    count = int(left_q.shape[0])
    execution.data.qpos[nq:nq + count] = left_q
    execution.data.qvel[nq:nq + count] = 0.0


def _resolve_serve_box_center(
    robot_id: str,
    serve_config: dict[str, Any],
    target_center: np.ndarray,
) -> tuple[float, float, float]:
    """解析发球区中心的世界坐标（机器人朝向感知）。

    RM65 直接使用 V12 常量（``serve.serve_box_center``，T0 逐位一致）：
    球从 -Y 侧沿 +Y 飞来。

    R1D 的模型/任务世界坐标与朝向不同：T4 事实为 ``base_quaternion=[1,0,0,0]``
    （面向 +X），旧 ``configs/r1d_sim_right.yaml`` 的来球也来自 +X 侧
    （p0.x≈0.3、v0.x≈-11.5，沿 -X 飞向 target.x≈-11.75）。因此 R1D 发球区
    必须以目标中心为参照放在 +X 一侧：
    ``(target_x + serve_distance, target_y, serve_height)``，使球沿 -X 飞向
    目标（与拍面法向 +X 相对），而不是沿 -Y 侧向掠过。该平移只改发球采样框
    的位置，不改 RNG 调用顺序/球速/弹跳参数。
    """
    if robot_id == "rm65":
        return tuple(
            float(x) for x in serve_config["serve_box_center"]
        )
    serve_distance = float(serve_config.get("serve_distance", 8.0))
    serve_height = float(serve_config.get("serve_height", 1.2))
    target = np.asarray(target_center, dtype=np.float64)
    return (
        float(target[0] + serve_distance),
        float(target[1]),
        float(serve_height),
    )


def _resolve_serve_box_halfsize(
    robot_id: str,
    serve_config: dict[str, Any],
) -> tuple[float, float, float]:
    """解析发球区半尺寸（随来球方向旋转）。

    RM65 的来球沿 +Y，全尺寸 8m 长轴在 X 方向，故半尺寸为
    ``(4.0, 0.1, 0.15)``（T0 常量，逐位不变）。
    R1D 的来球沿 -X，8m 长轴应旋转到 Y 方向，故半尺寸为
    ``(0.1, 4.0, 0.15)``。这里只做 X/Y 互换，不改共享配置值本身。
    """
    halfsize = tuple(
        float(x) for x in serve_config["serve_box_halfsize"]
    )
    if robot_id == "rm65":
        return (halfsize[0], halfsize[1], halfsize[2])
    return (halfsize[1], halfsize[0], halfsize[2])


def _resolve_shoulder_pos(
    config: ResolvedV12Config,
    bundle: V12RobotBundle,
) -> np.ndarray:
    """解析规划/代价/发球用的 shoulder_pos（必须是模型/配置事实）。

    RM65 使用 V12 常量 ``SHOULDER_POS``（配置 ``scene.shoulder_pos``，T0 逐位
    一致）；R1D 场景未给该值，按 T5 计划从执行模型按名取肩部 body
    ``{side}_shoulder_pitch_Link`` 的世界坐标（模型事实，不是 target_center
    的代称，也不复用 RM65 常量）。
    """
    shoulder = config.scene_config.get("shoulder_pos")
    if shoulder is not None:
        return np.asarray(shoulder, dtype=np.float64).copy()
    return _model_shoulder_pos(bundle)


def _shoulder_body_name(bundle: V12RobotBundle) -> str:
    """R1D 肩部 body 名（由主动关节名侧别派生，如 right_shoulder_pitch_Link）。"""
    joint_names = tuple(str(name) for name in bundle.joint_names)
    side = joint_names[0].split("_", 1)[0] if joint_names else "right"
    return f"{side}_shoulder_pitch_Link"


def _model_shoulder_pos(bundle: V12RobotBundle) -> np.ndarray:
    """从执行模型读取肩部 body 的 world xpos（R1D 分支）。"""
    import mujoco

    execution = bundle.execution
    model = execution.model
    name = _shoulder_body_name(bundle)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:  # pragma: no cover - 模型契约破坏才会发生
        raise ValueError(
            f"R1D 模型缺少肩部 body {name!r}，无法派生 shoulder_pos"
        )
    mujoco.mj_kinematics(model, execution.data)
    return np.asarray(execution.data.xpos[body_id], dtype=np.float64).copy()


def _mpc_workspace_center_pos(
    config: ResolvedV12Config,
    shoulder_pos: np.ndarray,
) -> np.ndarray:
    """``MPCConfig.shoulder_pos`` 槽位：RM65 用 T0 常量，R1D 用工作空间中心。

    T4 ``MPCController.__init__`` 对绑定环境调用
    ``validate_workspace_against_model(env, config.shoulder_pos, radius)``，
    要求该点 IK 可达且在关节限位内。R1D 的模型肩点
    ``{side}_shoulder_pitch_Link`` 是 TCP 不可达点（实测 IK 残差 0.143 m
    超过 0.05 m 容差），直接注入会让 R1D 在构造控制器前 ValueError；因此
    该槽位保留 T4/legacy 语义（= workspace center = ``config.target_center``），
    模型肩点只用于发球生成/击球点候选搜索，并写入
    ``metrics["shoulder_pos"]`` / ``metrics["shoulder_pos_source"]``。
    若 T4 后续把“校验中心”拆成独立字段，只需改本函数。
    """
    if config.scene_config.get("shoulder_pos") is not None:
        return np.asarray(shoulder_pos, dtype=np.float64).copy()
    return np.asarray(config.target_center, dtype=np.float64).copy()


def _mpc_explicit_workspace_center(
    config: ResolvedV12Config,
) -> np.ndarray | None:
    """返回 ``MPCConfig.workspace_center`` 的显式值（B-005）。

    RM65 返回 None（MPC 层回退 ``shoulder_pos``，与旧行为逐位等价）；
    R1D 返回 ``config.target_center``（工作空间中心不再占用 shoulder_pos
    槽位，``shoulder_pos`` 恢复为真实肩点/模型派生值）。该函数是
    :func:`_mpc_workspace_center_pos` 旧槽位语义的显式字段版本，供
    assembly 侧接线；旧函数保留给旧调用方/兼容导出。
    """
    if config.scene_config.get("shoulder_pos") is not None:
        return None
    return np.asarray(config.target_center, dtype=np.float64).copy()


def _build_tube_config(cost_config: dict[str, Any]) -> TubeConfig:
    """从解析后的 cost 配置构建 ``TubeConfig``（缺省字段用 TubeConfig 默认）。"""
    tube_raw = cost_config.get("tube") or {}
    allowed = {f.name for f in fields(TubeConfig)}
    kwargs = {
        str(key): value
        for key, value in dict(tube_raw).items()
        if str(key) in allowed
    }
    return TubeConfig(**kwargs)


def _predict_effective_backend(planning: object, requested: str) -> str:
    """按 ``build_solver`` 的选择规则推断 effective 后端。

    仅用于 MPC 尚未构造的早退路径（球不可达，solver 实例不存在）；正常
    回合以 :attr:`MPCController.effective_backend` 为唯一事实来源。

    Args:
        planning: 规划环境（用于 C++ 内核兼容性判定）。
        requested: 请求的 solver 后端（``auto`` / ``python`` / ``cpp``）。

    Returns:
        ``"cpp"`` / ``"python-analytic"`` / ``"python-fd"``。
    """
    from src.ilqt.solver import is_cpp_kernel_compatible

    compatible = bool(is_cpp_kernel_compatible(planning))
    if requested == "python":
        # build_solver：兼容环境沿用解析线性化，否则强制有限差分。
        return "python-analytic" if compatible else "python-fd"
    if requested == "cpp":
        # build_solver 对显式 cpp 只接受兼容环境且扩展缺失会直接报错；
        # 早退路径没有实例可读，按请求值记录（不存在回退成 Python 的路径）。
        return "cpp"
    if not compatible:
        # auto + 非兼容环境：build_solver 直接给 Python FD。
        return "python-fd"
    try:
        from src.cpp import solver_cpp
    except ImportError:  # pragma: no cover - 入口缺失等价于扩展不可用
        return "python-analytic"
    if bool(getattr(solver_cpp, "_CPP_AVAILABLE", False)):
        return "cpp"
    # auto + 兼容环境 + 扩展缺失：build_solver 回退 Python 解析线性化。
    return "python-analytic"


def _effective_backend(
    planning: object,
    bundle: V12RobotBundle,
    mpc: Any | None = None,
) -> dict[str, str]:
    """描述求解后端事实（requested / effective）。

    ``requested`` 始终是请求值（``bundle.backend``，可能为 ``"auto"``）；
    ``effective`` 优先读取构造出的 :class:`MPCController` 实例
    （:attr:`MPCController.effective_backend`），MPC 尚未构造的早退路径
    才按 ``build_solver`` 规则推断——不能只看 requested 或环境兼容性，
    否则已启用的 C++ 内核会被误记为 Python。

    Args:
        planning: 规划环境。
        bundle: 机器人 bundle（提供 requested 后端）。
        mpc: 已构造的 MPC 控制器；``None`` 表示早退路径。

    Returns:
        ``{"requested": ..., "effective": ...}``。
    """
    requested = str(bundle.backend or "auto")
    if mpc is not None:
        return {"requested": requested, "effective": mpc.effective_backend}
    return {
        "requested": requested,
        "effective": _predict_effective_backend(planning, requested),
    }


def _normalize_hit_direction(raw: object, *, source: str) -> np.ndarray:
    """校验并归一化方向向量（长度 3、有限、非零）。

    Args:
        raw: 原始方向配置（序列或长度为 3 的一维数组）。
        source: 来源标签，仅用于错误信息定位配置层。

    Returns:
        单位方向向量 ``(3,)``。

    Raises:
        ValueError: 不是长度为 3 的有限数值序列，或为零向量。
    """
    if isinstance(raw, (str, bytes)) or not isinstance(
        raw, (list, tuple, np.ndarray)
    ):
        raise ValueError(  # noqa: TRY004 - 历史契约：类型校验也报 ValueError
            f"击打方向配置（来源 {source}）必须是长度 3 的数值序列，"
            f"实际为 {type(raw).__name__}：{raw!r}"
        )
    try:
        vector = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"击打方向配置（来源 {source}）无法转换为数值向量：{raw!r}"
        ) from exc
    if vector.size != 3:
        raise ValueError(
            f"击打方向配置（来源 {source}）必须恰好 3 维，"
            f"实际 {vector.size} 维：{raw!r}"
        )
    if not bool(np.all(np.isfinite(vector))):
        raise ValueError(
            f"击打方向配置（来源 {source}）含非有限值（NaN/Inf）：{raw!r}"
        )
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError(
            f"击打方向配置（来源 {source}）为零向量，无法确定击球方向：{raw!r}"
        )
    return vector / norm


def _resolve_hit_direction(
    runtime_hit_direction: object,
    hitting_config: Mapping[str, Any],
) -> tuple[np.ndarray, str]:
    """解析固定击打方向，返回单位向量与来源标签。

    优先级（高 → 低）：

    1. 显式 runtime 覆盖（``run_v12_episode(hit_direction=...)``）或已保存
       runtime 的 ``hit_direction``；
    2. ``config.hitting_config["hit_direction"]``（YAML 或
       ``--task-overrides hitting.hit_direction``）；
    3. 内置 :data:`_DEFAULT_HIT_DIRECTION`。

    只有 ``--fixed-direction`` 分支使用本结果；非 fixed 仍用来球反方向，
    不会误用配置里的固定方向。

    Args:
        runtime_hit_direction: ``runtime_overrides["hit_direction"]``
            （``None`` 表示未显式指定）。
        hitting_config: 合并后的 ``hitting`` 配置节。

    Returns:
        ``(单位方向向量, 来源标签)``；来源标签为 ``"runtime"`` /
        ``"config:hitting.hit_direction"`` / ``"default"``。

    Raises:
        ValueError: 选中的向量非法（长度非 3 / 非有限 / 零向量）。
    """
    if runtime_hit_direction is not None:
        raw: object = runtime_hit_direction
        source = "runtime"
    elif hitting_config.get("hit_direction") is not None:
        raw = hitting_config["hit_direction"]
        source = "config:hitting.hit_direction"
    else:
        raw = _DEFAULT_HIT_DIRECTION
        source = "default"
    return _normalize_hit_direction(raw, source=source), source


def _select_follow_direction(
    *,
    fixed_direction: bool,
    configured_direction: np.ndarray,
    configured_source: str,
    v_ball_hit: np.ndarray,
) -> tuple[np.ndarray, str]:
    """选择随挥/击球方向及实际来源标签。

    ``--fixed-direction`` 开启时使用配置方向（已归一化）；否则一律用击球点
    来球反方向，**不消费**配置的固定方向（避免非 fixed 模式误用配置）。

    Args:
        fixed_direction: 是否 ``--fixed-direction``。
        configured_direction: 已归一化的配置方向 ``(3,)``。
        configured_source: 配置方向来源标签。
        v_ball_hit: 击球点来球速度 ``(3,)``。

    Returns:
        ``(单位方向向量, 来源标签)``；非 fixed 的来源标签为 ``"reflect"``。
    """
    if fixed_direction:
        return configured_direction, configured_source
    return -v_ball_hit / (np.linalg.norm(v_ball_hit) + 1e-8), "reflect"


# ---------------------------------------------------------------------------
# 准备阶段结果
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodePreparation:
    """一次 V12 回合准备阶段产出的全部事实（不可变快照）。

    该对象是准备阶段唯一的输出契约：``execution`` 阶段只读地消费它，
    ``assembly`` 阶段从中取 bundle/limits/MPC 参数，``results`` 阶段从中取
    初态/击打事实/配置快照。任何字段都不在阶段之间二次写回。

    Attributes:
        config: 已解析并应用运行时限位覆盖的配置。
        bundle: 机器人 bundle（含 execution/planning/init_q/robot_limits）。
        execution: 执行环境（物理步进与 FK）。
        planning: 规划环境（MPC 线性化使用）。
        dt: 控制周期（秒）。
        robot_id: 机器人标识（``rm65`` / R1D side）。
        is_position_mode: 是否位置模式。
        runtime: 应用覆盖后的 ``runtime_overrides`` 副本。
        init_q: 初始关节角副本。
        limits: 机器人限位（与 bundle.robot_limits 同一对象）。
        backend: ``{"requested": ..., "effective": ...}`` 后端事实。
        always_collision_value: 球-拍碰撞常开实际生效值。
        ball_speed_perturb_value: 球速耦合扰动百分比实际生效值。
        fixed_direction_value: 固定随挥方向实际生效值。
        hit_direction_vec: 配置/覆盖解析出的单位方向向量。
        hit_direction_config_source: 该向量的来源标签。
        scene_cfg: ``scene`` 配置节副本。
        serve_cfg: ``serve`` 配置节副本。
        mpc_cfg: ``mpc`` 配置节副本（含派生阈值写回）。
        cost_cfg: ``cost`` 配置节副本。
        total_horizon: 主评估段步数。
        total_steps: 主评估段 + 随挥段总步数。
        workspace_radius: 工作空间半径。
        target_center: 目标中心副本。
        target_offset: 目标偏移。
        g: 重力（或 ``None``，由发球生成器取默认）。
        tube_cfg: Tube 配置。
        rng: 本回合唯一 RNG（发球分支已消费）。
        p_racket_init: 初始拍心位置副本。
        shoulder_pos: 肩部位置副本。
        shoulder_pos_source: 肩点来源标签。
        p0: 发球生成器原始球初态位置。
        v0: 发球生成器原始球初态速度。
        hit_info: 击打点字典；``None`` 表示球不可达（早退）。
        k_hit_total: 击打步（命中前过滤后的最终值）。
        p_hit: 击打点位置。
        v_ball_hit: 击球点来球速度。
        n_des_single: 单候选期望拍面法向。
        near_threshold: near 阶段阈值（已写回 ``mpc_cfg``）。
        far_threshold: far 阶段阈值（已写回 ``mpc_cfg``）。
        d_follow: 随挥方向单位向量。
        hit_direction_source: 随挥方向实际来源标签。
        target_speed: 期望来球反方向速度标量。
        v_hit_at_contact: 期望击球速度向量。
        follow_through_steps: 随挥步数。
        racket_speed: 球拍速度阈值。
        ablation_mode: 消融模式字符串。
        need_candidates: 是否需要候选窗口/Tube。
        initial_hitting_tube: 初始 Tube（未搜索到时为 ``None``）。
        hit_window: 候选击打窗口（未搜索到时为 ``None``）。
        p0_real: 应用球速扰动后的环境实际初态位置。
        v0_real: 应用球速扰动后的环境实际初态速度。
        x0: 初始状态向量（前 NQ 为 ``init_q``）。
    """

    config: ResolvedV12Config
    bundle: V12RobotBundle
    execution: Any
    planning: Any
    dt: float
    robot_id: str
    is_position_mode: bool
    runtime: dict[str, Any]
    init_q: np.ndarray
    limits: Any
    backend: dict[str, str]
    always_collision_value: bool
    ball_speed_perturb_value: float
    fixed_direction_value: bool
    hit_direction_vec: np.ndarray
    hit_direction_config_source: str
    scene_cfg: dict[str, Any]
    serve_cfg: dict[str, Any]
    mpc_cfg: dict[str, Any]
    cost_cfg: dict[str, Any]
    total_horizon: int
    total_steps: int
    workspace_radius: float
    target_center: np.ndarray
    target_offset: float
    g: Any
    tube_cfg: TubeConfig
    rng: np.random.Generator
    p_racket_init: np.ndarray
    shoulder_pos: np.ndarray
    shoulder_pos_source: str
    p0: np.ndarray
    v0: np.ndarray
    hit_info: Mapping[str, Any] | None = None
    k_hit_total: int = 0
    p_hit: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_ball_hit: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_des_single: np.ndarray = field(default_factory=lambda: np.zeros(3))
    near_threshold: int = 50
    far_threshold: int = 50
    d_follow: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hit_direction_source: str = "reflect"
    target_speed: float = 1.8
    v_hit_at_contact: np.ndarray = field(default_factory=lambda: np.zeros(3))
    follow_through_steps: int = 0
    racket_speed: float = 1.8
    ablation_mode: str = "full"
    need_candidates: bool = True
    initial_hitting_tube: HittingTube | None = None
    hit_window: HitWindow | None = None
    p0_real: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v0_real: np.ndarray = field(default_factory=lambda: np.zeros(3))
    x0: np.ndarray = field(default_factory=lambda: np.zeros(0))
    physics_snapshot: dict[str, Any] | None = None
    # A-104/B-005：MPC 工作空间中心显式值（RM65=None → 回退 shoulder_pos）
    workspace_center: np.ndarray | None = None
    # A-004/F-007：目标区域来源元数据（覆盖层声明 + 未声明 unknown）
    target_metadata: dict[str, Any] | None = None
    # B2/T6：本回合目标工厂与冻结输入。准备阶段调用工厂 ``prepare`` 恰一次
    # 后原样存入；组装阶段只做对象透传（同一对象身份），不重新 prepare、
    # 不跨回合缓存。默认 None 仅用于兼容旧的准备替身/旧构造点。
    objective_factory: Any = None
    objective_inputs: Any = None
    # S3：目标计算使用的估计快照与绝对起点（真值路径 None/0）。
    ball_estimate: BallEstimate | None = None
    origin_step: int = 0


# ---------------------------------------------------------------------------
# 阶段入口
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# World / Target 两段事实（S2：R1D 显式 timing 实验准备拆分）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeWorld:
    """准备阶段前半段的全部事实（不可变快照）：配置、模型、发球与 RNG。

    这一记录只承载"无需任何击打目标知识即可成立"的事实：配置解析/模型
    构建/限位、唯一 RNG 与来球采样、初始物理状态 ``p0_real/v0_real/x0``、
    主控制截止所需的纯配置派生量（``follow_through_steps``）、以及本回合
    目标工厂/冻结输入。它必须先于 Target 建立，且不得被 Target 计算改写。

    Attributes:
        config: 已解析并应用运行时限位覆盖的配置。
        bundle: 机器人 bundle（执行/规划环境、限位、初态）。
        execution: 本回合唯一执行环境。
        planning: 规划环境。
        dt: 控制周期（秒）。
        robot_id: 机器人标识（``rm65`` / R1D side）。
        is_position_mode: 是否位置模式。
        runtime: 应用覆盖后的 ``runtime_overrides`` 副本。
        init_q: 初始关节角副本。
        limits: 机器人限位。
        backend: 后端请求/生效事实。
        always_collision_value: 球-拍碰撞常开实际生效值。
        ball_speed_perturb_value: 球速耦合扰动百分比实际生效值。
        fixed_direction_value: 固定随挥方向实际生效值。
        hit_direction_vec: 配置/覆盖解析出的单位方向向量。
        hit_direction_config_source: 该向量的来源标签。
        scene_cfg: ``scene`` 配置节副本。
        serve_cfg: ``serve`` 配置节副本。
        mpc_cfg: ``mpc`` 配置节副本（Target 阶段派生阈值不回写本记录）。
        cost_cfg: ``cost`` 配置节副本。
        total_horizon: 主评估段步数。
        total_steps: 主评估段步数（不含随挥；组合阶段按 Target/配置扩展）。
        workspace_radius: 工作空间半径。
        target_center: 目标中心副本。
        target_offset: 目标偏移。
        g: 重力（或 ``None``，由发球生成器取默认）。
        tube_cfg: Tube 配置。
        rng: 本回合唯一 RNG（发球分支已消费）。
        p_racket_init: 初始拍心位置副本。
        shoulder_pos: 肩部位置副本。
        shoulder_pos_source: 肩点来源标签。
        p0: 发球生成器原始球初态位置。
        v0: 发球生成器原始球初态速度。
        physics_snapshot: P3 物理覆盖快照；未覆盖为 ``None``。
        workspace_center: MPC 工作空间中心显式值（RM65 ``None`` 回退肩点）。
        target_metadata: 目标区域来源元数据。
        objective_factory: 本回合目标工厂（prepare 恰一次后原样保存）。
        objective_inputs: 本回合冻结目标输入。
        p0_real: 应用球速扰动后的环境实际初态位置。
        v0_real: 应用球速扰动后的环境实际初态速度。
        x0: 初始状态向量（前 NQ 为 ``init_q``）。
        follow_through_steps: 主段之后的受控随挥步数（纯配置派生）。
    """

    config: ResolvedV12Config
    bundle: V12RobotBundle
    execution: Any
    planning: Any
    dt: float
    robot_id: str
    is_position_mode: bool
    runtime: dict[str, Any]
    init_q: np.ndarray
    limits: Any
    backend: dict[str, str]
    always_collision_value: bool
    ball_speed_perturb_value: float
    fixed_direction_value: bool
    hit_direction_vec: np.ndarray
    hit_direction_config_source: str
    scene_cfg: dict[str, Any]
    serve_cfg: dict[str, Any]
    mpc_cfg: dict[str, Any]
    cost_cfg: dict[str, Any]
    total_horizon: int
    total_steps: int
    workspace_radius: float
    target_center: np.ndarray
    target_offset: float
    g: Any
    tube_cfg: TubeConfig
    rng: np.random.Generator
    p_racket_init: np.ndarray
    shoulder_pos: np.ndarray
    shoulder_pos_source: str
    p0: np.ndarray
    v0: np.ndarray
    physics_snapshot: dict[str, Any] | None = None
    workspace_center: np.ndarray | None = None
    target_metadata: dict[str, Any] | None = None
    objective_factory: Any = None
    objective_inputs: Any = None
    p0_real: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v0_real: np.ndarray = field(default_factory=lambda: np.zeros(3))
    x0: np.ndarray = field(default_factory=lambda: np.zeros(0))
    follow_through_steps: int = 0


@dataclass(frozen=True)
class EpisodeTargetPreparation:
    """准备阶段后半段的目标事实（不可变快照）：击打窗口/IK/Tube/方向。

    全部字段都在**隔离查询环境**上计算；``hit_info is None`` 表示球不可达，
    此时其余目标字段保持缺省占位，不能被当作零向量/第 0 步目标使用。
    到期发球不依赖本记录成功与否（有限等待语义）。

    Attributes:
        hit_info: 击打点字典；``None`` 表示不可达。
        k_hit_total: 命中步（IK 过滤后的最终值）。
        p_hit: 击打点位置。
        v_ball_hit: 击球点来球速度。
        n_des_single: 单候选期望拍面法向。
        near_threshold: near 阶段阈值（组合时写入 ``mpc_cfg`` 副本）。
        far_threshold: far 阶段阈值（组合时写入 ``mpc_cfg`` 副本）。
        d_follow: 随挥方向单位向量。
        hit_direction_source: 随挥方向实际来源标签。
        target_speed: 期望来球反方向速度标量。
        v_hit_at_contact: 期望击球速度向量。
        racket_speed: 球拍速度阈值。
        ablation_mode: 消融模式字符串。
        need_candidates: 是否需要候选窗口/Tube。
        initial_hitting_tube: 初始 Tube（未搜索到时为 ``None``）。
        hit_window: 候选击打窗口（未搜索到时为 ``None``）。
        query_env_isolated: 本次计算是否在隔离查询环境上完成（证据字段）。
    """

    hit_info: Mapping[str, Any] | None = None
    k_hit_total: int = 0
    p_hit: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_ball_hit: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_des_single: np.ndarray = field(default_factory=lambda: np.zeros(3))
    near_threshold: int = 50
    far_threshold: int = 50
    d_follow: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hit_direction_source: str = "reflect"
    target_speed: float = 1.8
    v_hit_at_contact: np.ndarray = field(default_factory=lambda: np.zeros(3))
    racket_speed: float = 1.8
    ablation_mode: str = "full"
    need_candidates: bool = True
    initial_hitting_tube: HittingTube | None = None
    hit_window: HitWindow | None = None
    query_env_isolated: bool = False
    # S3：本次目标计算的同一估计快照与起点（真值路径 None/0，输入不变）。
    ball_estimate: BallEstimate | None = None
    origin_step: int = 0

    @property
    def k_hit_absolute(self) -> int:
        """命中绝对物理步 ``origin_step + k_hit_total``（换算只发生一次）。"""
        return int(self.origin_step) + int(self.k_hit_total)


def _resolve_config_ball_initial_state(
    config: ResolvedV12Config,
    explicit_state: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """合并配置 fixed 输入与 API 显式初态，返回唯一 ``ball_initial_state``。

    ``serve.mode="fixed"`` 时固定 (p0, v0) 从配置提取一次（经
    :func:`resolve_fixed_serve_initial_state` 单一提取点），随后复用既有固定
    初态分支；普通与 timed 路径最终都经 :func:`prepare_episode_world`，因此
    只有这一处消费固定初态。API 显式 ``ball_initial_state`` 与 fixed 配置
    同时给出时拒绝双重来源（不比较值）；非 fixed 时保持原 API 行为。

    Args:
        config: 已解析配置（fixed 字段来自其 serve 配置）。
        explicit_state: 调用方显式传入的来球初态；None 表示未提供。

    Returns:
        唯一来球初态 ``(p0, v0)``；None 表示继续走既有来球采样分支。

    Raises:
        ValueError: fixed 配置与显式 ``ball_initial_state`` 同时给出。
    """
    fixed_state = resolve_fixed_serve_initial_state(dict(config.serve_config))
    if fixed_state is not None:
        if explicit_state is not None:
            raise ValueError(
                "serve.mode=fixed 配置已给出来球初态，不能再同时传 "
                "ball_initial_state：拒绝双重来源（不比较值/优先级）"
            )
        logger.debug(
            "固定来球初态来自配置：p0=%s v0=%s",
            fixed_state[0].tolist(),
            fixed_state[1].tolist(),
        )
        return fixed_state
    return explicit_state


def prepare_episode_world(
    config: ResolvedV12Config,
    *,
    always_collision: bool | UnsetType = UNSET,
    ball_speed_perturb_pct: float | UnsetType = UNSET,
    fixed_direction: bool | UnsetType = UNSET,
    hit_direction: tuple[float, float, float] | None | UnsetType = UNSET,
    limits_config: Path | None | UnsetType = UNSET,
    max_tcp: float | None | UnsetType = UNSET,
    terminal_exempt_steps: int | None | UnsetType = UNSET,
    dq_max_fraction: float | None | UnsetType = UNSET,
    ball_initial_state: tuple[np.ndarray, np.ndarray] | None = None,
    physics_override: PhysicsOverride | None = None,
    robot_builder: Callable[[ResolvedV12Config], V12RobotBundle] = build_v12_robot,
) -> EpisodeWorld:
    """执行准备阶段前半段：配置/模型/限位 → 唯一 RNG → 来球 → 初始物理状态。

    与旧 ``prepare_episode`` 的区别只在返回值：本函数不计算任何击打目标，
    因此可以在拿到球后立即可用于"到期发球"；重复调用会重新建立环境与 RNG，
    不共享任何回合级可写状态。RNG 消费顺序与旧实现逐字一致。

    Args:
        config: 已解析配置。
        always_collision: 球-拍碰撞常开覆盖（``UNSET`` 继承）。
        ball_speed_perturb_pct: 球速耦合扰动覆盖（``UNSET`` 继承）。
        fixed_direction: 固定随挥方向覆盖（``UNSET`` 继承）。
        hit_direction: 固定击打方向覆盖（``None`` 回落到配置/默认）。
        limits_config: 显式限位文件（``None`` 清除已保存文件层）。
        max_tcp: TCP 上限覆盖（``None`` 清除已保存覆盖）。
        terminal_exempt_steps: 终段豁免步数覆盖（``None`` 清除）。
        dq_max_fraction: 关节增量分数覆盖（``None`` 清除）。
        ball_initial_state: 显式来球初态（不消费发球 RNG）；配置
            ``serve.mode="fixed"`` 时不得同时给出（拒绝双重来源）。
        physics_override: P3 物理覆盖。
        robot_builder: 机器人构建函数。

    Returns:
        :class:`EpisodeWorld`；执行环境处于首次 reset 后的发球前状态。
    """
    # S1/A1：fixed 配置是 World 初态唯一来源；与 API 显式初态双源时在构造
    # 任何环境之前失败，避免“接受后忽略”。
    ball_initial_state = _resolve_config_ball_initial_state(
        config, ball_initial_state
    )

    from src.sim.episode.results import _explicit_runtime_options

    explicit = _explicit_runtime_options(
        always_collision=always_collision,
        ball_speed_perturb_pct=ball_speed_perturb_pct,
        fixed_direction=fixed_direction,
        hit_direction=hit_direction,
        limits_config=limits_config,
        max_tcp=max_tcp,
        terminal_exempt_steps=terminal_exempt_steps,
        dq_max_fraction=dq_max_fraction,
    )
    # F01：显式值 > 已保存覆盖 > 当前默认。必先解析再 build：已保存的
    # limits 内容快照随后由 apply_runtime_limits 重建，不依赖原文件路径。
    config = resolve_runtime_options(config, explicit)
    bundle = robot_builder(config)
    execution = bundle.execution
    planning = bundle.planning
    dt = float(config.dt)
    robot_id = str(bundle.robot_id)
    is_position_mode = str(config.actuator_mode) == "position"
    # F01：把覆盖真正落到 bundle（robot_limits/init_q），并记录实际生效值；
    # 之后 result/metrics/artifact 与快照全部使用该返回值。
    config = apply_runtime_limits(config, bundle)
    runtime = dict(config.runtime_overrides)
    init_q = np.asarray(bundle.init_q, dtype=np.float64).copy()
    limits = bundle.robot_limits
    backend = _effective_backend(planning, bundle)

    # 实际消费值统一取自 apply 后的 runtime_overrides（结果/快照同源）
    always_collision_value = bool(runtime["always_collision"])
    ball_speed_perturb_value = float(runtime["ball_speed_perturb_pct"])
    fixed_direction_value = bool(runtime["fixed_direction"])
    hit_direction_value: list[float] | None = runtime.get("hit_direction")
    # 固定击打方向：runtime > hitting 配置节 > 内置默认（见 _resolve_hit_direction）。
    # 无论 --fixed-direction 是否开启都先校验：非法配置必须早失败，不能等到
    # fixed 分支才暴露，更不能静默回退到硬编码默认值。
    hit_direction_vec, hit_direction_config_source = _resolve_hit_direction(
        hit_direction_value,
        config.hitting_config,
    )

    scene_cfg = dict(config.scene_config)
    serve_cfg = dict(config.serve_config)
    mpc_cfg = dict(config.mpc_config)
    cost_cfg = dict(config.cost_config)
    total_horizon = int(mpc_cfg.get("total_horizon", 200))
    workspace_radius = float(config.workspace_radius)
    target_center = np.asarray(config.target_center, dtype=np.float64).copy()
    target_offset = float(config.target_offset)
    g = scene_cfg.get("ball_gravity")
    tube_cfg = _build_tube_config(cost_cfg)

    # B2/T6：每回合恰一次目标 prepare。必须放在任何早退分支（击打点搜索
    # 失败 → hit_info is None）之前，保证“不可达/到期/取消”回合与正常回合
    # 携带同一份冻结 Inputs；之后工厂/Inputs 原样进入 EpisodePreparation，
    # 组装阶段只做对象透传，本回合不再读取声明输入文件、不跨回合缓存。
    # 关节名优先取本回合 bundle（V12 生产路径）；极简/直接入口 bundle 未注入
    # 时按规划环境模型推导（与工厂 build context 同源），两者都不可用时由
    # 工厂明确报错——首次准备失败不得静默回退到默认目标。
    objective_joint_names = tuple(
        str(name) for name in getattr(bundle, "joint_names", ())
    )
    if not objective_joint_names:
        from src.ilqt.objectives.factory import env_joint_names

        objective_joint_names = env_joint_names(planning)
    objective_factory, objective_inputs = prepare_episode_objective(
        config=config,
        mpc_config=mpc_cfg,
        cost_config=cost_cfg,
        tube_config=tube_cfg,
        dt=dt,
        joint_names=objective_joint_names,
        actuator_mode="position" if is_position_mode else "torque",
    )

    # P3 物理失配：必须在首次 reset/首步前应用，且只改执行模型。规划
    # 模型保持标称估计；快照同时记录两套数组供产物审计。R1-09：快照
    # 身份必须携带与任务声明一致的球物理解析值，否则 v3 生效物理身份
    # 会因 ball_physics 段缺失而与物化派生值不一致。
    physics_snapshot: dict[str, Any] | None = None
    if physics_override is not None:
        physics_snapshot = apply_physics_override(
            bundle,
            physics_override,
            nominal_restitution=float(
                scene_cfg.get("bounce_restitution", 0.75)
            ),
            ball_physics=getattr(bundle, "ball_physics", None),
        )
        logger.info(
            "已应用 P3 物理覆盖 %s：damping×%.3f armature×%.3f mass×%.3f "
            "restitution=%s",
            physics_override.condition_id,
            physics_override.damping_scale,
            physics_override.armature_scale,
            physics_override.racket_mass_scale,
            physics_override.restitution,
        )

    # ── 2. 原发球（RNG 顺序与机器人分支无关）───────────────────────────
    rng = np.random.default_rng(None if config.seed is None else int(config.seed))
    bundle.reset()
    if robot_id == "rm65":
        _set_rm65_left_arm(execution, np.asarray(INIT_Q_LEFT, dtype=np.float64))
    execution.update_kinematics()
    p_racket_init = np.asarray(execution.get_ee_pos(), dtype=np.float64).copy()
    shoulder_pos = _resolve_shoulder_pos(config, bundle)
    shoulder_pos_source = (
        "cli/scene.shoulder_pos"
        if config.scene_config.get("shoulder_pos") is not None
        else f"model:{_shoulder_body_name(bundle)}"
    )

    if ball_initial_state is not None:
        p0 = np.asarray(ball_initial_state[0], dtype=np.float64).copy()
        v0 = np.asarray(ball_initial_state[1], dtype=np.float64).copy()
        if p0.shape != (3,) or v0.shape != (3,):
            raise ValueError(
                "ball_initial_state 必须是 (p0(3,), v0(3,))，收到 "
                f"{p0.shape}/{v0.shape}"
            )
        if not np.all(np.isfinite(p0)) or not np.all(np.isfinite(v0)):
            raise ValueError("ball_initial_state 含 NaN/Inf")
        # 显式 case 注入不消费发球 RNG；后续击打点/IK/Tube 与 serve 路径一致。
    elif str(serve_cfg.get("mode")) == "serve_box":
        p0, v0, _p_hit_expected = generate_ball_from_serve_box(
            serve_box_center=_resolve_serve_box_center(
                robot_id, serve_cfg, target_center
            ),
            serve_box_halfsize=_resolve_serve_box_halfsize(
                robot_id, serve_cfg
            ),
            target_center=target_center,
            target_offset=target_offset,
            shoulder_pos=shoulder_pos,
            workspace_radius=workspace_radius,
            g=g,
            ball_speed=serve_cfg.get("ball_speed"),
            speed_range=tuple(float(x) for x in serve_cfg["speed_range"]),
            use_bounce=bool(scene_cfg.get("use_bounce", True)),
            bounce_restitution=float(scene_cfg.get("bounce_restitution", 0.75)),
            rng=rng,
        )
    else:
        hit_time = total_horizon * dt * rng.uniform(0.3, 0.4)
        p0, v0, _p_hit_expected = generate_ball_to_target_box(
            target_center,
            target_offset,
            hit_time,
            g,
            shoulder_pos=shoulder_pos,
            workspace_radius=workspace_radius,
            ball_speed=serve_cfg.get("ball_speed"),
            ball_distance=serve_cfg.get("ball_distance"),
            approach_angle_deg=float(serve_cfg.get("approach_angle", 0.0) or 0.0),
            rng=rng,
            ball_direction=str(serve_cfg.get("ball_direction", "y")),
            ball_start_y_range=tuple(
                float(x) for x in serve_cfg["ball_start_y_range"]
            ),
            ball_start_z_range=tuple(
                float(x) for x in serve_cfg["ball_start_z_range"]
            ),
        )
    p0 = np.asarray(p0, dtype=np.float64).copy()
    v0 = np.asarray(v0, dtype=np.float64).copy()


    # 跟随段步数是纯配置派生控制事实（到期发球与主控制截止不依赖 Target）。
    if bool(mpc_cfg.get("no_follow_through", False)):
        follow_through_steps = 0
    else:
        follow_through_steps = int(mpc_cfg.get("follow_through_steps", 0) or 0)

    # ── 2b. 球速耦合扰动与初始物理状态（World 事实，不消费 RNG）──────────
    if abs(ball_speed_perturb_value) > 0.01:
        v0_norm = float(np.linalg.norm(v0))
        if v0_norm > 0.1:
            v0_dir = v0 / v0_norm
            offset_m = ball_speed_perturb_value / 100.0 * 2.0
            p0_real = p0 + v0_dir * offset_m
            v0_real = v0.copy()
        else:
            p0_real, v0_real = p0, v0
    else:
        p0_real, v0_real = p0, v0
    x0 = np.zeros(execution.NX)
    x0[:execution.NQ] = init_q
    # R1-01：在本回合唯一的初始 reset 之后、任何物理推进/目标克隆之前，
    # 把真实球初态安装到 live 执行环境；使历史、初始安全观测与规划输入
    # 和物理世界同源（旧路径 compose 的第二次 reset 语义保持不变）。
    execution.set_ball_state(p0_real, v0_real)

    return EpisodeWorld(
        config=config,
        bundle=bundle,
        execution=execution,
        planning=planning,
        dt=dt,
        robot_id=robot_id,
        is_position_mode=is_position_mode,
        runtime=runtime,
        init_q=init_q,
        limits=limits,
        backend=backend,
        always_collision_value=always_collision_value,
        ball_speed_perturb_value=ball_speed_perturb_value,
        fixed_direction_value=fixed_direction_value,
        hit_direction_vec=hit_direction_vec,
        hit_direction_config_source=hit_direction_config_source,
        scene_cfg=scene_cfg,
        serve_cfg=serve_cfg,
        mpc_cfg=mpc_cfg,
        cost_cfg=cost_cfg,
        total_horizon=total_horizon,
        total_steps=total_horizon,
        workspace_radius=workspace_radius,
        target_center=target_center,
        target_offset=target_offset,
        g=g,
        tube_cfg=tube_cfg,
        rng=rng,
        p_racket_init=p_racket_init,
        shoulder_pos=shoulder_pos,
        shoulder_pos_source=shoulder_pos_source,
        p0=p0,
        v0=v0,
        physics_snapshot=physics_snapshot,
        # B-005：工作空间中心走独立字段；RM65 None 保持旧 shoulder_pos 语义
        workspace_center=_mpc_explicit_workspace_center(config),
        # A-004/F-007：目标区域元数据随回合携带（产物层据此写 target_metadata）
        target_metadata=config.target_metadata,
        # B2/T6：本回合目标工厂/冻结输入（同一对象进入 assembly 与结果层）
        objective_factory=objective_factory,
        objective_inputs=objective_inputs,
        p0_real=np.asarray(p0_real, dtype=np.float64).copy(),
        v0_real=np.asarray(v0_real, dtype=np.float64).copy(),
        x0=np.asarray(x0, dtype=np.float64),
        follow_through_steps=int(follow_through_steps),
    )


def prepare_episode_target(
    world: EpisodeWorld,
    *,
    query_env: Any | None = None,
    ball_estimate: BallEstimate | None = None,
    origin_step: int = 0,
) -> EpisodeTargetPreparation:
    """在隔离查询环境上计算击打窗口/IK/Tube/方向（不改写 World）。

    隔离查询环境默认由 :func:`clone_prediction_environment` 从 World 的执行
    环境复制一次（独立 MjModel/MjData），因此这里的所有 IK/预测/状态写入都
    不会触碰 live 执行环境、RNG（除已用过的发球采样外不再消费）或模型动态
    数组。显式传入的 ``query_env`` 必须是隔离副本；传入 World 的 live
    ``execution`` 会被拒绝（fail-closed，不静默污染执行环境）。

    S3 输入合同：``ball_estimate`` 给出感知快照时，目标以该快照的
    ``position``/``velocity`` 为局部起点，可用期限为 ``total_horizon -
    origin_step``（绝对步 ``n=origin_step``）；候选窗口扩窗裁剪到剩余期限。
    真值路径（``None`` 且 ``origin_step=0``）保持原 ``world.p0/v0`` 与全期限，
    逐位不变。命中步在结果里保持**局部** ``k_hit_total``；绝对步只在
    :attr:`EpisodeTargetPreparation.k_hit_absolute` 换算一次。

    Args:
        world: 准备阶段 World 事实。
        query_env: 隔离查询环境；缺省自动克隆一次。
        ball_estimate: 感知快照（``None`` = 真值路径，使用 World 名义球初态）。
        origin_step: 快照相对发球时刻的绝对物理步 ``n``（真值路径必须 0）。

    Returns:
        :class:`EpisodeTargetPreparation`；``hit_info is None`` 表示不可达。

    Raises:
        ValueError: ``query_env`` 就是 World 的 live 执行环境；快照参数与
            真值路径混用或 ``origin_step`` 越界。
    """
    # R1-11：快照数据边界只在这里校验一次（维度/有限值/时间合法性）；
    # 校验抛 ValueError，不悄悄修正调用方提供的非法快照。
    if ball_estimate is not None:
        # 校验器返回 None（纯边界校验）；不重新赋值快照对象。
        validate_ball_estimate(ball_estimate)

    if query_env is None:
        from src.ilqt.components.predictive_safety import (
            clone_prediction_environment,
        )

        query_env = clone_prediction_environment(world.execution)
        isolated = True
    elif query_env is world.execution:
        raise ValueError(
            "prepare_episode_target: query_env 不得为 World 的 live 执行"
            "环境；目标计算必须在隔离查询环境上完成"
        )
    else:
        isolated = True

    # 旧体使用 execution 作为查询环境名；这里重绑定到隔离副本。
    execution = query_env
    mpc_cfg = world.mpc_cfg
    hit_direction_vec = world.hit_direction_vec
    hit_direction_config_source = world.hit_direction_config_source
    fixed_direction_value = world.fixed_direction_value
    total_horizon = world.total_horizon
    p0 = world.p0
    v0 = world.v0
    shoulder_pos = world.shoulder_pos
    workspace_radius = world.workspace_radius
    tube_cfg = world.tube_cfg
    limits = world.limits
    init_q = world.init_q

    # S3：单次估计快照（同一 p/v 同时供目标与首请求），真值路径逐位不变。
    origin_step = int(origin_step)
    if origin_step < 0:
        raise ValueError(
            f"prepare_episode_target: origin_step 不得为负，得到 {origin_step}"
        )
    if ball_estimate is None:
        if origin_step != 0:
            raise ValueError(
                "prepare_episode_target: 真值路径的 origin_step 必须为 0，"
                f"得到 {origin_step}"
            )
        remaining_horizon = int(total_horizon)
    else:
        if origin_step >= int(total_horizon):
            raise ValueError(
                "prepare_episode_target: 快照起点越界，origin_step="
                f"{origin_step}，total_horizon={int(total_horizon)}"
            )
        p0 = np.asarray(ball_estimate.position, dtype=np.float64).copy()
        v0 = np.asarray(ball_estimate.velocity, dtype=np.float64).copy()
        remaining_horizon = max(1, int(total_horizon) - origin_step)

    # ── 3. 击打点 + IK 可达性后过滤（旧 L716-758）───────────────────────
    hit_info = find_hitting_point_physics(
        execution, p0, v0, shoulder_pos, workspace_radius, remaining_horizon,
    )
    if hit_info is None:
        # 不可达：不伪造击打窗口/Tube；到期发球仍由 World 事实决定。
        return EpisodeTargetPreparation(query_env_isolated=isolated)

    k_hit_total = int(hit_info["k_hit"])
    p_hit = np.asarray(hit_info["p_hit"], dtype=np.float64).copy()
    v_ball_hit = np.asarray(hit_info["v_ball_hit"], dtype=np.float64).copy()

    ball_positions_all, ball_velocities_all = execution.predict_ball_trajectory(
        p0, v0, remaining_horizon,
    )
    q_ik_init = np.asarray(
        execution.solve_ik(p_hit, q_init=init_q, max_iter=50, eps=1e-2),
        dtype=np.float64,
    )
    m_low_deg = (q_ik_init - limits.q_lower) * 180.0 / np.pi
    m_up_deg = (limits.q_upper - q_ik_init) * 180.0 / np.pi
    min_margin_deg = float(np.min(np.minimum(m_low_deg, m_up_deg)))
    if min_margin_deg < 3.0:
        search_range = 30
        best_alt_k = k_hit_total
        best_alt_margin = min_margin_deg
        for dk in range(-search_range, search_range + 1):
            kk = k_hit_total + dk
            if kk < 1 or kk > len(ball_positions_all):
                continue
            p_alt = ball_positions_all[kk - 1]
            dist_alt = np.linalg.norm(p_alt - shoulder_pos)
            dz = p_alt[2] - shoulder_pos[2]
            if not (dist_alt < workspace_radius and p_alt[2] > 0.3
                    and -0.60 < dz < 0.55):
                continue
            q_alt = np.asarray(
                execution.solve_ik(p_alt, q_init=init_q, max_iter=30, eps=2e-2),
                dtype=np.float64,
            )
            m_low_a = (q_alt - limits.q_lower) * 180.0 / np.pi
            m_up_a = (limits.q_upper - q_alt) * 180.0 / np.pi
            m_a = float(np.min(np.minimum(m_low_a, m_up_a)))
            if m_a > best_alt_margin:
                best_alt_margin = m_a
                best_alt_k = kk
        if best_alt_k != k_hit_total:
            p_hit = np.asarray(
                ball_positions_all[best_alt_k - 1], dtype=np.float64,
            ).copy()
            v_ball_hit = np.asarray(
                ball_velocities_all[best_alt_k - 1], dtype=np.float64,
            ).copy()
            k_hit_total = best_alt_k

    n_des_single = -v_ball_hit / (np.linalg.norm(v_ball_hit) + 1e-8)
    if bool(mpc_cfg.get("normal_flip", False)):
        n_des_single = -n_des_single

    near_threshold = (
        int(mpc_cfg["near_threshold"])
        if mpc_cfg.get("near_threshold")
        else max(50, k_hit_total // 3)
    )
    far_threshold = (
        int(mpc_cfg["far_threshold"])
        if mpc_cfg.get("far_threshold") is not None
        else 50
    )
    # 不写回 world.mpc_cfg：Target 不得改写 World 事实；由组合函数写入副本。

    d_follow, hit_direction_source = _select_follow_direction(
        fixed_direction=fixed_direction_value,
        configured_direction=hit_direction_vec,
        configured_source=hit_direction_config_source,
        v_ball_hit=v_ball_hit,
    )
    target_speed = float(mpc_cfg.get("target_speed", 1.8) or 1.8)
    v_hit_at_contact = target_speed * d_follow

    racket_speed = float(mpc_cfg.get("racket_speed", 1.8) or 1.8)

    # ── 4. 候选窗口 / 初始 Tube（旧 L788-807）──────────────────────────
    ablation_mode = str(mpc_cfg.get("ablation_mode", "full"))
    need_candidates = ablation_mode in (
        "full", "tube_only", "softmin_only", "select_one",
    )
    initial_hitting_tube: HittingTube | None = None
    hit_window: HitWindow | None = None
    if need_candidates:
        # 真值路径保留原“命中步 + 30”扩窗；感知路径扩窗不得越过剩余期限
        # （局部候选只在本快照坐标内，绝对步由 origin_step 事后加一次）。
        window_horizon = int(k_hit_total) + 30
        if ball_estimate is not None:
            window_horizon = min(window_horizon, remaining_horizon)
        hit_window = search_hit_window(
            execution,
            p0,
            v0,
            shoulder_pos,
            workspace_radius,
            window_horizon,
            tube_cfg,
            ball_direction="y",
            current_step=0,
            robot_limits=limits,
            init_q=init_q,
        )
        if hit_window is not None:
            initial_hitting_tube = build_hitting_tube(
                hit_window, racket_speed, d_follow, tube_cfg,
            )

    return EpisodeTargetPreparation(
        hit_info=hit_info,
        k_hit_total=k_hit_total,
        p_hit=p_hit,
        v_ball_hit=v_ball_hit,
        n_des_single=n_des_single,
        near_threshold=near_threshold,
        far_threshold=far_threshold,
        d_follow=d_follow,
        hit_direction_source=hit_direction_source,
        target_speed=target_speed,
        v_hit_at_contact=v_hit_at_contact,
        racket_speed=racket_speed,
        ablation_mode=ablation_mode,
        need_candidates=need_candidates,
        initial_hitting_tube=initial_hitting_tube,
        hit_window=hit_window,
        query_env_isolated=isolated,
        ball_estimate=ball_estimate,
        origin_step=origin_step,
    )


#: 旧不可达早退路径**不**携带的 World 字段（保持旧 ``EpisodePreparation`` 缺省值）。
_LEGACY_UNREACHABLE_EXCLUDED: frozenset[str] = frozenset(
    {"p0_real", "v0_real", "x0", "follow_through_steps"}
)


def _legacy_unreachable_preparation(world: EpisodeWorld) -> EpisodePreparation:
    """复现旧不可达早退对象：只填旧 ``common`` 字段，其余保持缺省。

    旧实现早退时 ``p0_real/v0_real`` 保持零向量、``x0`` 为空、随挥步数为 0、
    ``mpc_cfg`` 不含 near/far 写回。这些是旧行为的一部分（``timing=None``
    断言依赖），因此由旧路径组合函数显式复现，而不是让 World 事实泄漏进来。
    """
    kwargs = {
        item.name: getattr(world, item.name)
        for item in fields(world)
        if item.name not in _LEGACY_UNREACHABLE_EXCLUDED
    }
    return EpisodePreparation(**kwargs)


def _resolve_main_steps_budget(world: EpisodeWorld) -> int:
    """解析本回合主段实际执行预算（S2/A2 配置→准备的唯一换算点）。

    显式 ``execution.max_steps``（已进入 World.runtime）优先，否则沿用旧
    ``H + 有效随挥步数`` 公式。``no_follow_through=true`` 时有效随挥为 0，
    与 Runner 实际执行口径一致；本函数不修改规划时域 ``H``。

    Args:
        world: 准备阶段 World 事实（含已解析/应用的 runtime 覆盖）。

    Returns:
        主段执行步数上限（正整数）。
    """
    requested = resolve_requested_execution_cap(world.runtime)
    if requested is not None:
        return int(requested)
    follow_through = (
        0
        if bool(world.mpc_cfg.get("no_follow_through", False))
        else int(world.follow_through_steps)
    )
    return int(world.total_horizon) + follow_through


def prepare_ball_state_unavailable(world: EpisodeWorld) -> EpisodePreparation:
    """构造球状态未就绪时的“半可用”准备（R1-02）。

    与旧 ``ball_unreachable`` 早退复现不同：World 的真实 ``p0_real``/
    ``v0_real``/``x0``/``follow_through_steps`` 全部保留，``hit_info`` 保持
    缺省 ``None``。结果层据此输出 ``ball_state_unavailable`` 零执行事实，
    不把“球状态还没就绪”误判为“球不可达”，也不写零初态/假安全值。
    ``total_steps`` 取本回合实际主段预算（显式 cap 优先，否则旧 H+F）。

    Args:
        world: 准备阶段 World 事实。

    Returns:
        保留真实初态的 :class:`EpisodePreparation`（``hit_info is None``）。
    """
    kwargs: dict[str, Any] = {
        item.name: getattr(world, item.name) for item in fields(world)
    }
    kwargs["total_steps"] = _resolve_main_steps_budget(world)
    return EpisodePreparation(**kwargs)


def compose_episode_preparation(
    world: EpisodeWorld,
    target: EpisodeTargetPreparation,
    *,
    reset_env: bool = True,
) -> EpisodePreparation:
    """按旧顺序组合 World/Target 为旧路径 ``EpisodePreparation``。

    顺序与旧 ``prepare_episode`` 完全一致：Target 成功后第二次
    ``bundle.reset()``（RM65 补左臂）→ ``update_kinematics`` →
    ``set_ball_state(p0_real, v0_real)`` → 写回 near/far 阈值副本 → 汇总
    ``total_steps = total_horizon + follow_through_steps``；若配置显式给出
    ``execution.max_steps``，``total_steps`` 改取该执行上限（规划时域
    ``total_horizon`` 字段不变）。不可达时走旧早退复现，不执行第二次 reset。

    Args:
        world: 准备阶段 World 事实。
        target: 目标准备结果。
        reset_env: 是否执行旧路径的第二次 ``bundle.reset()`` 与球初态写回。
            显式 timing 回合在运行结束后仍需保留执行世界时钟（安全观察证据
            依赖 live ``data.time``），因此传 ``False`` 跳过物理复位；结果
            构造阶段由 ``build_result`` 自行复位。旧路径保持默认 ``True``。

    Returns:
        旧路径使用的 :class:`EpisodePreparation`。
    """
    if target.hit_info is None:
        return _legacy_unreachable_preparation(world)

    execution = world.execution
    if reset_env:
        world.bundle.reset()
        if world.robot_id == "rm65":
            _set_rm65_left_arm(
                execution, np.asarray(INIT_Q_LEFT, dtype=np.float64)
            )
        execution.update_kinematics()
        execution.set_ball_state(world.p0_real, world.v0_real)

    mpc_cfg = dict(world.mpc_cfg)
    mpc_cfg["near_threshold"] = int(target.near_threshold)
    mpc_cfg["far_threshold"] = int(target.far_threshold)

    kwargs: dict[str, Any] = {
        item.name: getattr(world, item.name) for item in fields(world)
    }
    kwargs.update(
        {
            item.name: getattr(target, item.name)
            for item in fields(target)
            if item.name != "query_env_isolated"
        }
    )
    kwargs["mpc_cfg"] = mpc_cfg
    # S2/A2：显式 execution.max_steps 优先，否则旧 H+有效随挥；H 字段不变。
    kwargs["total_steps"] = _resolve_main_steps_budget(world)
    return EpisodePreparation(**kwargs)


def prepare_episode(
    config: ResolvedV12Config,
    *,
    always_collision: bool | UnsetType = UNSET,
    ball_speed_perturb_pct: float | UnsetType = UNSET,
    fixed_direction: bool | UnsetType = UNSET,
    hit_direction: tuple[float, float, float] | None | UnsetType = UNSET,
    limits_config: Path | None | UnsetType = UNSET,
    max_tcp: float | None | UnsetType = UNSET,
    terminal_exempt_steps: int | None | UnsetType = UNSET,
    dq_max_fraction: float | None | UnsetType = UNSET,
    ball_initial_state: tuple[np.ndarray, np.ndarray] | None = None,
    physics_override: PhysicsOverride | None = None,
    robot_builder: Callable[[ResolvedV12Config], V12RobotBundle] = build_v12_robot,
) -> EpisodePreparation:
    """执行完整 V12 准备阶段并返回旧路径不可变快照。

    本函数保持旧的调用顺序与对外合同：``prepare_episode_world`` 建立
    World 事实，``prepare_episode_target`` 在隔离查询环境上计算目标，
    ``compose_episode_preparation`` 按旧顺序组合（含不可达早退复现）。
    目标计算不再触碰 live 执行环境，因此旧路径与 ``timing`` 新路径共享同一
    套准备知识，而不是两份实现。

    Args:
        config: 已解析配置。
        always_collision: 球-拍碰撞常开覆盖（``UNSET`` 继承）。
        ball_speed_perturb_pct: 球速耦合扰动覆盖（``UNSET`` 继承）。
        fixed_direction: 固定随挥方向覆盖（``UNSET`` 继承）。
        hit_direction: 固定击打方向覆盖（``None`` 回落到配置/默认）。
        limits_config: 显式限位文件（``None`` 清除已保存文件层）。
        max_tcp: TCP 上限覆盖（``None`` 清除已保存覆盖）。
        terminal_exempt_steps: 终段豁免步数覆盖（``None`` 清除）。
        dq_max_fraction: 关节增量分数覆盖（``None`` 清除）。
        ball_initial_state: 显式来球初态（不消费发球 RNG）。
        physics_override: P3 物理覆盖。
        robot_builder: 机器人构建函数；facade 在调用时注入当前模块属性，使
            monkeypatch 生效。

    Returns:
        :class:`EpisodePreparation`；``hit_info is None`` 表示球不可达。
    """
    world = prepare_episode_world(
        config,
        always_collision=always_collision,
        ball_speed_perturb_pct=ball_speed_perturb_pct,
        fixed_direction=fixed_direction,
        hit_direction=hit_direction,
        limits_config=limits_config,
        max_tcp=max_tcp,
        terminal_exempt_steps=terminal_exempt_steps,
        dq_max_fraction=dq_max_fraction,
        ball_initial_state=ball_initial_state,
        physics_override=physics_override,
        robot_builder=robot_builder,
    )
    target = prepare_episode_target(world)
    return compose_episode_preparation(world, target)
