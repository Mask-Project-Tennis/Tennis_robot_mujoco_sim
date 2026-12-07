"""异步重规划核心编排函数 do_replan。

在后台线程中执行完整的 MPC+iLQR 重规划流程，使用独立的 env_plan（独立 MjData）。
依赖 tube_types、mpc_helpers、tube_builder、tube_cost 等模块，
供仿真主脚本（V11/V12）与真机 runner 共享复用。
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src.ilqt.async_replanner import (
    PlanRequest,
    PlanResult,
    carry_ball_provenance,
)
from src.ilqt.mpc_helpers import (
    _backswing_dispatch,
    _fix_joint5_dispatch,
    _jt_init_dispatch,
    resample_control_sequence,
)
from src.ilqt.objectives import PlanningObjective
from src.ilqt.objectives.factory import (
    DEFAULT_OBJECTIVE_FACTORY,
    ObjectiveBuildContext,
    default_objective_spec,
    env_joint_names,
    objective_settings_from_config,
)
from src.ilqt.objectives.tennis import ABLATION_MODES
from src.ilqt.robot_limits import RobotLimits, strict_braking_check
from src.ilqt.solver import build_solver
from src.ilqt.tube_builder import (
    build_hitting_tube,
    search_hit_window,
)
from src.ilqt.tube_types import ReplanState
from src.tennis.hitting import find_hitting_point_physics

if TYPE_CHECKING:
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.ilqt.solver import ILQTSolver

logger = logging.getLogger(__name__)


def _limit_snapshot(limits: RobotLimits) -> dict[str, object]:
    """把本回合规划限位冻结为字符串键映射（目标构建 context 只读视图）。

    只做只读快照，不改变安全/前向有效性判定所用对象；目标工厂按需读取
    软约束阈值（max_tcp_speed/qdot_max 等），不得把 RobotLimits 对象本身
    当作目标输入（参数层与目标层解耦）。

    Args:
        limits: 本回合 RobotLimits（调用方冻结副本）。

    Returns:
        字符串键只读映射（数组值由 ObjectiveBuildContext 再冻结）。
    """
    snapshot: dict[str, object] = {
        "q_lower": np.asarray(limits.q_lower, dtype=np.float64).copy(),
        "q_upper": np.asarray(limits.q_upper, dtype=np.float64).copy(),
        "qdot_max": np.asarray(limits.qdot_max, dtype=np.float64).copy(),
        "qddot_max": np.asarray(limits.qddot_max, dtype=np.float64).copy(),
        "u_min": np.asarray(limits.u_min, dtype=np.float64).copy(),
        "u_max": np.asarray(limits.u_max, dtype=np.float64).copy(),
        "max_tcp_speed": float(limits.max_tcp_speed),
        "forward_pass_margin": float(limits.forward_pass_margin),
        "forward_pass_q_tol_rad": float(limits.forward_pass_q_tol_rad),
        "terminal_exempt_steps": int(limits.terminal_exempt_steps),
        "qddot_hard_reject": bool(limits.qddot_hard_reject),
    }
    if limits.dq_max is not None:
        snapshot["dq_max"] = np.asarray(limits.dq_max, dtype=np.float64).copy()
    return snapshot


def _resolve_task_terminal_base(value: object) -> np.ndarray | None:
    """把 task cost_config 的 Q_p/Q_v 基准值解析为 (3,3) 矩阵。

    标量 → 标量×I₃；(3,) → 对角；(3,3) → 原样；None → None。
    """
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr) * np.eye(3)
    if arr.ndim == 1:
        return np.diag(arr)
    return arr


def _resolve_cost_bases(
    config: MPCConfig,
    q_p_scale: float,
    q_v_scale: float,
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """解析终端权重基底与 cost_config 覆盖（测试/直接调用辅助，Task 3.8）。

    生产 ``do_replan`` 已改由目标工厂 settings 适配消费 cost_config，不再调用
    本函数；本函数只保留给直接调用与测试。单源纪律（3.6 契约"避免 Q_p_mat 与
    cost_config 同时给"）：task ``cost_config`` 的 ``Q_p``/``Q_v`` 在此提取为
    终端基准并乘上 sigmoid 调度 scale，剩余键原样返回——调用方不会再拿到
    Q_p/Q_v 键，不存在双源覆盖。

    RM65（``cost_config=None``）：与旧实现逐值一致——基底取
    ``config.Q_p_base``/``config.Q_v_base``（None → I₃，(3,) → 对角，
    (3,3) → 原样），透传字典为 None（工厂走缺省路径）。

    Args:
        config: MPCConfig（可能携带 task cost_config）。
        q_p_scale: 位置权重调度 scale（sigmoid far/near）。
        q_v_scale: 速度权重调度 scale。

    Returns:
        (Q_p_mat, Q_v_mat, cost_overrides)：
        前两者为已含 scale 的 (3,3) 终端权重；cost_overrides 为剔除
        Q_p/Q_v 后的工厂覆盖字典（None = 缺省路径）。
    """
    overrides: dict | None = None
    q_p_task: object = None
    q_v_task: object = None
    if config.cost_config is not None:
        overrides = dict(config.cost_config)
        q_p_task = overrides.pop("Q_p", None)
        q_v_task = overrides.pop("Q_v", None)

    base_p = _resolve_task_terminal_base(q_p_task)
    if base_p is None:
        base_p = _resolve_task_terminal_base(config.Q_p_base)
    base_v = _resolve_task_terminal_base(q_v_task)
    if base_v is None:
        base_v = _resolve_task_terminal_base(config.Q_v_base)
    if base_p is None:
        base_p = np.eye(3)
    if base_v is None:
        base_v = np.eye(3)

    return q_p_scale * base_p, q_v_scale * base_v, overrides


def _do_replan_impl(
    request: PlanRequest,
    env_plan: RobotEnv,
    state: ReplanState,
    config: MPCConfig,
    robot_limits: RobotLimits,
    solver: ILQTSolver,
    *,
    objective_factory: Any | None = None,
    objective_inputs: Any | None = None,
    candidate_validator: Callable[[np.ndarray, np.ndarray], str] | None = None,
    candidate_initializer: (
        Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None
    ) = None,
    trace: dict[str, Any] | None = None,
) -> PlanResult:
    """执行完整的重规划流程（同步调用；异步由 AsyncReplanner 后台执行）。

    使用独立的 env_plan（RM65：独立 MjData；R1D：ProfilePlanningEnv
    规划副本），不与主线程共享可变 MuJoCo 状态。维度无关（n=6/7 通吃），
    R1D 策略差异（无 fix_joint5/无后摆/均匀 R 退火/cost_config 透传）
    由 MPCConfig 与环境能力自动分派。

    Args:
        request: 规划请求（球状态、臂状态、击球方向 d_hat 等）。
        env_plan: 独立 MjData 的规划环境。
        state: 当前的重规划状态快照。
        config: MPCConfig（规划参数集，类型安全直接消费；cost_config
            携带 task 代价覆盖时由目标工厂 settings 适配消费）。
        robot_limits: 关节约束 + 安全滤波器实例。
        solver: ILQTSolver 实例（C++ 或 Python 实现）。
        candidate_validator: 可选执行候选准入回调（X, U）-> 拒绝原因；
            空串表示通过。生产组装由 :class:`ExecutionSafetyFacts` 注入；
            直接调用本函数而不注入时不做执行层验证（调用方需明确自己的
            安全边界，禁止在无执行事实时把未验证候选当生产安全结果）。
        candidate_initializer: 可选名义初值修复回调（arm_state, U_init）
            -> 修复后的控制序列或 None；生产组装注入已验证制动修复。

    Returns:
        PlanResult: 规划结果（新控制序列、击打点等）。
    """
    if trace is None:
        trace = {}
    trace["inputs"] = objective_inputs
    trace["spec"] = getattr(objective_inputs, "spec", None)
    trace["requested_backend"] = str(getattr(config, "solver_backend", "auto"))
    result = PlanResult()
    # R3-02：结果一创建即绑定本请求的球输入溯源事实，后续所有出口
    # （不可达/far-JT 降级/正常返回）都携带同一份事实。
    carry_ball_provenance(request, result)
    x_current = request.x_current.copy()
    ball_pos = request.ball_pos.copy()
    ball_vel = request.ball_vel.copy()
    step = request.step
    k_hit_new = state.k_hit_new

    # d_follow 默认回退为 d_hat（与旧 cfg.get("d_follow", cfg["d_hat"]) 一致）
    d_hat = request.d_hat
    d_follow = request.d_follow if request.d_follow is not None else d_hat

    remaining_horizon = config.total_horizon - step

    # 衰减式扰动：计算衰减系数（模拟预测精度随观测逐步提高）
    decay_alpha = 1.0
    if abs(config.time_perturb_s) > 1e-6 or abs(config.space_perturb_m) > 1e-6:
        r_interval = config.replan_interval
        r_total = max(1, request.k_hit_current // r_interval)
        r_count = max(1, (request.k_hit_current - remaining_horizon) // r_interval + 1)
        decay_alpha = max(config.perturb_alpha_min, 1.0 - r_count / r_total)

    # 空间扰动注入口径二选一（chat9 审稿：区分「单点目标偏移」与「共享预测输入偏移」）：
    #   hitpoint（默认，历史口径）：只偏移单点目标 p_hit_new，候选集合与走廊轴
    #     仍由当前球观测重建 —— 几何参照不带该偏移。
    #   ballstate：偏置注入到生成「规划目标」的球状态估计上 —— 单点目标、候选
    #     集合、走廊轴、Jacobian warm start 全部由同一份有偏预测生成，任何代价项
    #     都拿不到无偏的几何参照；而到达时刻预测与可达性门限仍用当前观测，
    #     使空间偏置不串入时间通道、也不会让偏置取消挥拍本身。
    ball_pos_goal = ball_pos
    spatial_offset = np.zeros(3)
    if (config.spatial_perturb_target == "ballstate"
            and abs(config.space_perturb_m) > 1e-6):
        effective_sp = config.space_perturb_m * decay_alpha
        if abs(effective_sp) > 1e-6:
            d_ball = ball_vel / (np.linalg.norm(ball_vel) + 1e-8)
            lateral = np.cross(d_ball, np.array([0.0, 0.0, 1.0]))
            lateral_norm = np.linalg.norm(lateral)
            if lateral_norm > 1e-6:
                lateral /= lateral_norm
            else:
                lateral = np.array([1.0, 0.0, 0.0])
            spatial_offset = lateral * effective_sp
            ball_pos_goal = ball_pos + spatial_offset
            logger.debug(
                "BALLSTATE 空间扰动 step=%d: 偏移 %.3f m", step, effective_sp,
            )

    # 1. 查找击打点（时序/可达性：默认用当前观测，空间偏置只在目标几何生效；
    #    A-104：可达性参考点为 effective_workspace_center（None → 旧 shoulder_pos
    #    语义，逐位等价；R1D 用显式 target_center，肩点不再被工作空间中心占用）；
    #    shared_input_full 时改用受扰球态 —— chat12 审稿 C2 端到端统一输入口径）
    ball_pos_timing = ball_pos_goal if config.shared_input_full else ball_pos
    env_plan.set_ball_state(ball_pos_timing, ball_vel)
    hit_info_new = find_hitting_point_physics(
        env_plan, ball_pos_timing, ball_vel, config.effective_workspace_center, config.workspace_radius,
        remaining_horizon,
    )
    if hit_info_new is None:
        logger.warning(
            "ASYNC 步 %d: 球不可达, ball_pos=%s, ball_vel=%s, remaining_horizon=%d",
            step, ball_pos, ball_vel, remaining_horizon,
        )
        result.ball_unreachable = True
        # B4 §1.4：不可达是终止性出口，必须带分级结果与真实请求步
        result.outcome = "unreachable"
        result.failure_reason = "ball_unreachable"
        result.request_step = step
        result.objective_report = _make_objective_report(
            trace, "unreachable", "ball_unreachable",
            {
                "optimization_state": "not_run",
                "cost_scope": "solver_rollout",
                "far_plan_policy": str(getattr(config, "far_plan_policy", "jt")),
            },
        )
        return result

    k_hit_candidate = hit_info_new["k_hit"]
    # B-008：候选击球时刻抖动限制的参考量改用请求携带的“当前剩余击球步数”。
    # 旧实现用 state.k_hit_new 作参考，但首 plan 时该值为 total_horizon 哨兵，
    # 会把真实击球时刻放大成接近总时域，导致远段错误覆盖；首 plan 没有上一轮
    # 参考，直接跳过本保护。参考量非正时回退到 state.k_hit_new（保持旧兜底）。
    k_hit_guard = (
        request.k_hit_current
        if request.k_hit_current and request.k_hit_current > 0
        else k_hit_new
    )
    if (
        not request.is_first_plan
        and k_hit_guard > 30
        and k_hit_candidate < max(10, k_hit_guard // 4)
    ):
        k_hit_candidate = max(1, k_hit_guard - config.replan_interval)

    # 时间扰动（衰减式）
    if abs(config.time_perturb_s) > 1e-6:
        effective_perturb = config.time_perturb_s * decay_alpha
        perturb_steps = round(effective_perturb / config.dt)
        if perturb_steps != 0:
            k_hit_candidate = k_hit_candidate - perturb_steps
            k_hit_candidate = max(5, min(k_hit_candidate, remaining_horizon - 1))

    p_hit_new = hit_info_new["p_hit"].copy()
    v_ball_hit_new = hit_info_new["v_ball_hit"].copy()
    k_hit_new = k_hit_candidate

    # ballstate 口径：击打点由当前观测给出，但目标叠加偏置
    # （后续 p_follow/warm start/backswing 均基于它 → 四档一致地带偏置）。
    if np.any(spatial_offset != 0.0):
        p_hit_new = p_hit_new + spatial_offset

    # 2. 击球点可执行性后过滤
    q_hit_feas = env_plan.solve_ik(p_hit_new, q_init=x_current[:env_plan.NQ], max_iter=50, eps=1e-2)
    env_plan.set_arm_state(np.concatenate([q_hit_feas, np.zeros(env_plan.NQ)]))
    J_p_feas = env_plan.get_ee_jacp()
    max_ee_v = float(np.linalg.norm(np.abs(J_p_feas) @ robot_limits.qdot_max))
    ball_spd = float(np.linalg.norm(v_ball_hit_new))
    if ball_spd > max_ee_v * 2.0:
        logger.warning("ASYNC 步 %d: 球速 %.1fm/s 超过限速 %.1fm/s", step, ball_spd, max_ee_v)

    # 3. 空间偏移（衰减式；仅 hitpoint 口径在此注入，
    #    ballstate 口径已在击打点搜索之前偏移球状态）
    if (config.spatial_perturb_target != "ballstate"
            and abs(config.space_perturb_m) > 1e-6):
        effective_sp = config.space_perturb_m * decay_alpha
        if abs(effective_sp) > 1e-6:
            d_ball_hit = v_ball_hit_new / (np.linalg.norm(v_ball_hit_new) + 1e-8)
            lateral = np.cross(d_ball_hit, np.array([0.0, 0.0, 1.0]))
            lateral_norm = np.linalg.norm(lateral)
            if lateral_norm > 1e-6:
                lateral /= lateral_norm
            else:
                lateral = np.array([1.0, 0.0, 0.0])
            p_hit_new = p_hit_new + lateral * effective_sp

    # 4. 法向量和随挥目标
    n_des_new = -v_ball_hit_new / (np.linalg.norm(v_ball_hit_new) + 1e-8)
    if config.normal_flip:
        n_des_new = -n_des_new

    # 4.5 select_one 基线（chat12 审稿 C3）：从候选窗口按 IK 可达性硬选单一目标，
    #     再跑标准 point-target MPC —— 检验"目标选择本身是否足够"
    #     （vs. 把候选集合嵌入 softmin 终端代价）。注意本基线只对标称
    #     条件设计：若与时间扰动叠加，此处的 k_hit_new 覆盖会丢弃扰动平移。
    if (config.ablation_mode == "select_one"
            and config.tube_cfg is not None
            and remaining_horizon > 5):
        _ball_save = env_plan.get_ball_state()
        hit_window_sel = search_hit_window(
            env_plan, ball_pos_goal, ball_vel,
            config.effective_workspace_center, config.workspace_radius,
            remaining_horizon, config.tube_cfg,
            ball_direction="y",
            current_step=0,
            robot_limits=robot_limits,
            init_q=x_current[:env_plan.NQ].copy(),
        )
        if hit_window_sel is None and ball_pos_goal is not ball_pos:
            hit_window_sel = search_hit_window(
                env_plan, ball_pos, ball_vel,
                config.effective_workspace_center, config.workspace_radius,
                remaining_horizon, config.tube_cfg,
                ball_direction="y",
                current_step=0,
                robot_limits=robot_limits,
                init_q=x_current[:env_plan.NQ].copy(),
            )
        env_plan.set_ball_state(*_ball_save)
        if hit_window_sel is not None and len(hit_window_sel.p_ball_candidates) > 0:
            # 可达性准则：对每个候选求 IK，取关节限位裕度最大者
            best_i, best_margin = 0, -np.inf
            for i, p_c in enumerate(hit_window_sel.p_ball_candidates):
                q_ik = env_plan.solve_ik(
                    p_c, q_init=x_current[:env_plan.NQ], max_iter=30, eps=2e-2,
                )
                margin_deg = float(np.min(np.minimum(
                    (q_ik - robot_limits.q_lower) * 180.0 / np.pi,
                    (robot_limits.q_upper - q_ik) * 180.0 / np.pi,
                )))
                if margin_deg > best_margin:
                    best_margin, best_i = margin_deg, i
            p_hit_new = hit_window_sel.p_ball_candidates[best_i].copy()
            v_ball_hit_new = hit_window_sel.v_ball_candidates[best_i].copy()
            k_hit_new = int(hit_window_sel.k_candidates[best_i])
            n_des_new = -v_ball_hit_new / (np.linalg.norm(v_ball_hit_new) + 1e-8)
            if config.normal_flip:
                n_des_new = -n_des_new
            logger.debug(
                "SELECT_ONE step=%d: 候选 %d/%d, k=%d, IK裕度 %.1f°",
                step, best_i, len(hit_window_sel.p_ball_candidates),
                k_hit_new, best_margin,
            )

    # v5: 终端目标 = 随挥终点（击球点前方 follow_through_length）
    p_follow_new = p_hit_new + config.follow_through_length * d_hat

    # v6: horizon 仅到击球时刻（不加随挥段）
    horizon_full = k_hit_new
    horizon_plan = min(horizon_full, config.fixed_horizon)

    # v6: 终端目标 = 击球点 + 偏移（arm 穿过击球点）
    # 别名消除：hit_shift == follow_through_length，v_hit_at_contact == v_hit_desired
    p_terminal_v5 = p_hit_new + config.follow_through_length * d_hat
    v_terminal_v5 = request.v_hit_desired

    # v11: 远段 JT 控制（k_hit > far_threshold 且非首次规划时跳过 iLQR）
    # 对齐 V11 主循环 1679-1694 行：远段用雅可比转置初始控制，近段才用 iLQR
    far_threshold_jt = config.far_threshold
    far_plan_policy = getattr(config, "far_plan_policy", "jt")
    if far_plan_policy not in ("jt", "optimize"):
        raise ValueError(
            f"非法 far_plan_policy={far_plan_policy!r}；可选值为 ('jt', 'optimize')"
        )
    if (
        far_plan_policy == "jt"
        and k_hit_new > far_threshold_jt
        and not request.is_first_plan
    ):
        ball_pos_save_jt, ball_vel_save_jt = env_plan.get_ball_state()
        # B-002：JT 控制序列需要覆盖异步规划延迟（U_buffer 仍只取
        # replan_interval 步，U_mpc_full/U_prev 用 2*replan_interval 提供
        # 下一次 warm start 的尾部）。
        jt_horizon = max(2 * config.replan_interval, config.replan_interval)
        u_jt = _jt_init_dispatch(
            env_plan, x_current, p_follow_new, jt_horizon, gain=60.0,
            fix_joint5_angle=config.fix_joint5_angle,
        )
        env_plan.set_ball_state(ball_pos_save_jt, ball_vel_save_jt)
        env_plan.set_arm_state(x_current)

        result.request_step = step
        result.k_hit_new = k_hit_new
        result.p_hit_new = p_hit_new.copy()
        result.v_ball_hit_new = v_ball_hit_new.copy()
        result.n_des_new = n_des_new.copy()
        result.solver_ok = True
        result.iters_plan = 0
        result.horizon_plan = 0
        result.fast_lin = False
        result.fp_limits_was_none = True
        result.U_mpc_full = u_jt.copy()
        result.U_buffer = u_jt[: config.replan_interval].copy()
        result.U_prev = (
            request.U_prev.copy()
            if len(request.U_prev) > 0
            else np.zeros((0, env_plan.NU))
        )
        # 远段 JT 是正常结果的降级路径之一，outcome 保持 ok
        result.outcome = "ok"
        result.failure_reason = None
        result.control_origin = "jt"
        # E4 安装源口径：solver_ok=True 的结果由 controller 安装 U_mpc_full
        # （同步/异步一致），因此 installed hash 必须对应实际安装的
        # U_mpc_full（远段 JT 全序列），而不是仅用于缓冲的 U_buffer 前缀。
        result.installed_source_hash = _array_sha256(result.U_mpc_full)
        result.objective_report = _make_objective_report(
            trace, "not_run", "far_jt",
            {
                "optimization_state": "not_run",
                "cost_scope": "solver_rollout",
                "far_plan_policy": "jt",
                "control_origin": "jt",
                "installed_source_hash": result.installed_source_hash,
            },
        )
        logger.debug("FAR_JT step=%d k_hit=%d (JT gain=60, skip iLQR)", step, k_hit_new)
        return result

    # 7. 迭代策略（与主循环同步策略保持一致）
    near_threshold = config.near_threshold
    iters_plan = config.max_iter_per_plan
    fp_limits = robot_limits
    fast_lin = False

    if request.is_first_plan:
        iters_plan = config.first_plan_iters
        fp_limits = None
    elif k_hit_new <= near_threshold:
        iters_plan = config.near_plan_iters
        fast_lin = True
        fp_limits = None
    else:
        iters_plan = config.max_iter_per_plan
        fast_lin = True

    # A-P1 修复：solver_step_policy 只决定线搜索是否启用，不得被首规划/近段
    # 的既有策略覆盖。line_search 必须把完整 alpha_list 交给 solver（真多步长
    # 搜索）；fixed 沿用既有 α=0.5 固定步长语义（solver 内部 alphas=[0.5]）。
    # 首规划/近段的迭代预算、fp_limits（首/近段不做硬约束前向过滤）与
    # fast_lin 职责保持不变。
    solver_step_policy = getattr(config, "solver_step_policy", "line_search")
    if solver_step_policy not in ("line_search", "fixed"):
        raise ValueError(
            "非法 solver_step_policy="
            f"{solver_step_policy!r}；可选值为 ('line_search', 'fixed')"
        )
    skip_ls = solver_step_policy == "fixed"

    # 8. 计算 warm start
    U_prev = request.U_prev.copy()
    fix_joint5_angle = config.fix_joint5_angle

    if not config.use_backswing:
        if len(U_prev) >= horizon_full // 3:
            U_warm = resample_control_sequence(U_prev, horizon_full)[:horizon_plan]
            if fix_joint5_angle is not None:
                U_warm = _fix_joint5_dispatch(U_warm, x_current, env_plan, fix_joint5_angle)
        else:
            U_warm = _jt_init_dispatch(
                env_plan, x_current, p_follow_new, horizon_full, gain=30.0,
                fix_joint5_angle=fix_joint5_angle,
            )[:horizon_plan]
    else:
        if len(U_prev) >= horizon_full // 3:
            U_warm = resample_control_sequence(U_prev, horizon_full)[:horizon_plan]
            if fix_joint5_angle is not None:
                U_warm = _fix_joint5_dispatch(U_warm, x_current, env_plan, fix_joint5_angle)
        else:
            U_warm_full, _ = _backswing_dispatch(
                env_plan, x_current, p_follow_new, request.v_hit_desired, horizon_full,
                backswing_offset=config.backswing_offset,
                backswing_ratio=config.backswing_ratio,
                fix_joint5_angle=fix_joint5_angle,
                n_des=n_des_new,
            )
            U_warm = U_warm_full[:horizon_plan]

    # 9. 先构建 Tube 候选（走廊/softmin 需要；随后作为目标构建上下文输入）
    # A-P5 修复：ablation_mode="select_one" 是“场景选择”模式而非成本组合：
    # 候选已在第 4.5 步硬选为单一目标，目标装配必须回落到基础组合 none，
    # 不得把它塞进成本组合四模式白名单（否则直接 ValueError），也不得叠加
    # 走廊/softmin 消融项。四模式白名单语义保持不变。
    ablation_mode_config = config.ablation_mode
    if ablation_mode_config == "select_one":
        ablation_mode_replan = "none"
        need_candidates_replan = False
    else:
        ablation_mode_replan = ablation_mode_config
        if ablation_mode_replan not in ABLATION_MODES:
            raise ValueError(
                f"非法 ablation_mode={ablation_mode_replan!r}；"
                f"可选值为 {ABLATION_MODES}"
            )
        need_candidates_replan = ablation_mode_replan in (
            "full", "tube_only", "softmin_only",
        )
    hitting_tube_replan = None
    tube_cfg_replan = config.tube_cfg
    if need_candidates_replan and horizon_full > 5 and tube_cfg_replan is not None:
        # ballstate 口径：候选窗口同样由有偏球态生成（与击打点同源）；
        # 有偏搜索失败时退回真值球态，避免走廊/softmin 因偏置被整段关闭。
        hit_window_replan = search_hit_window(
            env_plan, ball_pos_goal, ball_vel,
            config.effective_workspace_center, config.workspace_radius,
            remaining_horizon, tube_cfg_replan,
            ball_direction="y",
            current_step=0,
            robot_limits=robot_limits,
            init_q=x_current[:env_plan.NQ].copy(),
        )
        if hit_window_replan is None and ball_pos_goal is not ball_pos:
            hit_window_replan = search_hit_window(
                env_plan, ball_pos, ball_vel,
                config.effective_workspace_center, config.workspace_radius,
                remaining_horizon, tube_cfg_replan,
                ball_direction="y",
                current_step=0,
                robot_limits=robot_limits,
                init_q=x_current[:env_plan.NQ].copy(),
            )
        if hit_window_replan is not None:
            hitting_tube_replan = build_hitting_tube(
                hit_window_replan, config.racket_speed, d_follow, tube_cfg_replan,
            )

    # 候选化管道不可用（短地平线/搜索失败）时退化为基础组合：与历史实现
    # “没有候选就不启用走廊/softmin”一致；显式声明 full 却传 None 会被
    # 装配期合同拒绝，因此这里按实际可用管道选择生效消融模式。
    ablation_mode_effective = (
        ablation_mode_replan if hitting_tube_replan is not None else "none"
    )

    # 10. 构建统一目标：所有静态评分参数（R 退火、Qp/Qv 调度、阶段权重、
    # Tube 走廊）都在目标构建期固化到目标对象；规划期不再调用
    # set_R_schedule 等运行时改评分接口。目标由同一工厂入口装配。
    factory = objective_factory
    inputs = objective_inputs
    if factory is None:
        factory = DEFAULT_OBJECTIVE_FACTORY
    if inputs is None:
        spec = getattr(config, "objective_spec", None)
        if spec is None:
            spec = default_objective_spec()
        if spec.id != "tennis_hit":
            raise ValueError(
                f"目标 {spec.id!r} 需要每回合 prepare 得到的 objective_inputs；"
                "直接 do_replan 无 Inputs 时只支持无外部输入的默认 tennis_hit 目标"
            )
        default_joint_names = tuple(
            str(n) for n in getattr(config, "joint_names", ()) or ()
        )
        if not default_joint_names:
            default_joint_names = env_joint_names(env_plan)
        default_settings = objective_settings_from_config(
            config,
            motion_weights=getattr(config, "motion_weights", None),
            tube_config=config.tube_cfg,
        )
        inputs = factory.prepare(
            spec,
            dt=float(env_plan.dt),
            joint_names=default_joint_names,
            actuator_mode="position" if config.is_position_mode else "torque",
            settings=default_settings,
            base_dir=Path.cwd(),
        )
    joint_names = tuple(str(n) for n in getattr(config, "joint_names", ()) or ())
    if not joint_names:
        joint_names = env_joint_names(env_plan)
    context = ObjectiveBuildContext(
        request_step=step,
        dt=float(env_plan.dt),
        horizon=horizon_plan,
        horizon_full=horizon_full,
        nq=env_plan.NQ,
        nx=env_plan.NX,
        nu=env_plan.NU,
        joint_names=joint_names,
        actuator_mode="position" if config.is_position_mode else "torque",
        k_hit=k_hit_new,
        x_current=x_current,
        # A-P3：调度目标用未随挥前移的生产 p_hit_new（含空间扰动/select_one
        # 重选）；终端击球目标 p_hit 仍是随挥前移后的 p_terminal_v5。
        p_schedule=p_hit_new,
        p_hit=p_terminal_v5,
        v_hit=v_terminal_v5,
        n_des=n_des_new,
        tube=hitting_tube_replan,
        ablation_mode=ablation_mode_effective,
        limits=cast(Any, _limit_snapshot(robot_limits)),
    )
    # A-P3 修复：目标工厂的 far/near 权重调度按 FK(env) 与调度目标计算。
    # 第 2/4.5/9 步的 IK 检查、select_one 候选搜索与 Tube 搜索都会临时改写
    # env_plan 的臂状态；构建目标前必须显式恢复到 replan 起点 x_current，
    # 否则调度距离取的是残留 scratch 姿态。球状态与臂状态分别独立，
    # 这里只恢复臂状态（球状态由后续初值成本块统一恢复）。
    env_plan.set_arm_state(x_current)
    env_plan.update_kinematics()
    objective = factory(inputs, context, env_plan)
    if not isinstance(objective, PlanningObjective):
        raise TypeError(
            "ObjectiveFactory 必须返回 PlanningObjective，实际 "
            f"{type(objective).__name__}"
        )
    objective_id = str(inputs.spec.id)
    formula_version = str(inputs.formula_version)
    trace.update(
        spec=inputs.spec,
        inputs=inputs,
        context=context,
        objective=objective,
        far_plan_policy=far_plan_policy,
        solver_step_policy=solver_step_policy,
        objective_id=objective_id,
        formula_version=formula_version,
    )

    # v6: 不设 midpoint（与 v2 一致，避免梯度冲突）

    # 10. 求解 iLQR
    ball_pos_save, ball_vel_save = env_plan.get_ball_state()

    # 每次规划按目标 requirements 选择后端（Python/C++ 整次单后端）。
    active_solver = build_solver(
        env=env_plan,
        backend=config.solver_backend,
        config=config.solver_config,
        objective=objective,
        horizon=horizon_plan,
        candidate_validator=candidate_validator,
        candidate_initializer=candidate_initializer,
    )
    if solver is not None:
        logger.debug(
            "do_replan: 传入 solver 仅作兼容参数；实际后端按目标能力重新选择",
        )
    trace["solver"] = active_solver
    actual_backend = _describe_solver_backend(active_solver)
    requested_backend = str(getattr(config, "solver_backend", "auto"))
    backend_reason = _backend_reason(objective, requested_backend, horizon_plan)
    trace["actual_backend"] = actual_backend
    trace["backend_reason"] = backend_reason

    # 初值成本：用求解器同口径的标称 rollout（U_warm clip 后）真实求值。
    # 不依赖 solver 内部状态，Python/C++ 后端都能给出同一语义。
    cost_initial: float | None = None
    breakdown_initial: Any | None = None
    try:
        U_nominal = _clip_controls(env_plan, U_warm)
        X_nominal = _rollout_controls(env_plan, x_current, U_nominal)
        cost_initial = float(objective.evaluate(X_nominal, U_nominal))
        breakdown_initial = objective.breakdown(X_nominal, U_nominal)
    except Exception:
        logger.warning("do_replan: 初值真实成本求值失败（记为 unknown）", exc_info=True)
    finally:
        env_plan.set_ball_state(ball_pos_save, ball_vel_save)
        env_plan.set_arm_state(x_current)

    X_mpc, U_mpc, _iter_costs, solver_ok = active_solver.solve_few_iters(
        env_plan, None, x_current, U_warm,
        max_iter=iters_plan,
        skip_linesearch=skip_ls,
        limits=fp_limits,
        use_fast_lin=fast_lin,
    )

    env_plan.set_ball_state(ball_pos_save, ball_vel_save)  # type: ignore[attr-defined]
    env_plan.set_arm_state(x_current)
    U_solver_output = U_mpc.copy()
    cost_final: float | None = None
    breakdown_final: Any | None = None
    try:
        cost_final = float(objective.evaluate(X_mpc, U_solver_output))
        breakdown_final = objective.breakdown(X_mpc, U_solver_output)
    except Exception:
        logger.warning("do_replan: 终值真实成本求值失败（记为 unknown）", exc_info=True)

    # 11. 构建 PlanResult
    result.request_step = step
    result.k_hit_new = k_hit_new
    result.p_hit_new = p_hit_new
    result.v_ball_hit_new = v_ball_hit_new
    result.n_des_new = n_des_new
    result.solver_ok = solver_ok
    # B4 §1.4：solver 未收敛时仍走下方既有 JT fallback（非终止），标 degraded；
    # 正常结果标 ok。error 只由 AsyncReplanner 的异常出口产生。
    if solver_ok:
        result.outcome = "ok"
        result.failure_reason = None
    else:
        result.outcome = "degraded"
        result.failure_reason = "solver_not_ok"
    result.iters_plan = iters_plan
    result.horizon_plan = horizon_plan
    result.fast_lin = fast_lin
    result.fp_limits_was_none = (fp_limits is None)
    result.far_plan_policy = far_plan_policy
    result.solver_step_policy = solver_step_policy
    result.objective_id = objective_id
    result.formula_version = formula_version
    result.U_mpc_full = U_mpc.copy()

    if solver_ok:
        if fix_joint5_angle is not None:
            U_mpc = _fix_joint5_dispatch(U_mpc, x_current, env_plan, fix_joint5_angle)
            result.U_mpc_full = U_mpc.copy()

        # U_prev：保存规划尾部，用于下次 warm start
        if len(U_mpc) > config.replan_interval:
            result.U_prev = U_mpc[config.replan_interval:].copy()
        elif len(U_mpc) > 0:
            result.U_prev = U_mpc[1:].copy()

        # U_buffer：异步模式需更长 buffer 覆盖后台规划延迟（≈horizon×0.2ms/步）
        # 远段 horizon~100 → ~200ms ≈ 40步，buffer 取 60步（×1.5余量）
        buffer_interval = config.replan_interval
        if len(U_mpc) >= buffer_interval * 6:
            result.U_buffer = U_mpc[:buffer_interval * 6].copy()
        elif len(U_mpc) >= buffer_interval * 4:
            result.U_buffer = U_mpc[:buffer_interval * 4].copy()
        elif k_hit_new <= 30 and len(U_mpc) >= buffer_interval * 2:
            result.U_buffer = U_mpc[:buffer_interval * 2].copy()
        else:
            result.U_buffer = U_mpc[:min(len(U_mpc), buffer_interval)].copy()
    else:
        # fallback: JT 控制
        u_jt = _jt_init_dispatch(
            env_plan, x_current, p_follow_new, horizon=config.replan_interval, gain=40.0,
        )
        result.U_buffer = u_jt[:config.replan_interval].copy()
        result.U_prev = np.zeros((0, env_plan.NU))

    # T8：目标报告 + 安装来源元数据（真实初末成本/后端/曲率修正/哈希）。
    solver_control_hash = _array_sha256(U_solver_output) if solver_ok else None
    if solver_ok:
        if fix_joint5_angle is not None:
            control_origin = "solver_postprocessed"
            postprocess: dict[str, object] | None = {
                "name": "fix_joint5",
                "fix_joint5_angle": float(fix_joint5_angle),
            }
            installed_source_hash: str | None = _array_sha256(result.U_mpc_full)
        else:
            control_origin = "solver"
            postprocess = None
            installed_source_hash = solver_control_hash
    else:
        control_origin = "jt"
        postprocess = None
        installed_source_hash = _array_sha256(result.U_buffer)

    diagnostics: dict[str, object] = {}
    last_diag = getattr(active_solver, "last_solve_diagnostics", None)
    if last_diag is not None:
        try:
            from dataclasses import asdict

            diagnostics.update(asdict(last_diag))
        except (TypeError, ValueError):
            logger.warning("do_replan: 求解诊断无法转为映射", exc_info=True)
    else:
        diagnostics["diagnostics_available"] = False
    diagnostics.update(
        {
            "requested_backend": requested_backend,
            "actual_backend": actual_backend,
            "backend_reason": backend_reason,
            "far_plan_policy": far_plan_policy,
            "solver_step_policy": solver_step_policy,
            "iterations_requested": int(iters_plan),
            "initial_cost": cost_initial,
            "final_cost": cost_final,
            "initial_cost_breakdown": breakdown_initial,
            "final_cost_breakdown": breakdown_final,
            "cost_scope": "solver_rollout",
            "control_origin": control_origin,
            "solver_control_hash": solver_control_hash,
            "installed_source_hash": installed_source_hash,
            "postprocess": postprocess,
            "postprocess_cost": None,
        }
    )
    trace["diagnostics"] = diagnostics
    result.control_origin = control_origin
    result.solver_control_hash = solver_control_hash
    result.installed_source_hash = installed_source_hash
    result.objective_report = _make_objective_report(
        trace,
        "ok" if solver_ok else "degraded",
        None if solver_ok else "solver_not_ok",
    )
    return result


def do_replan(
    request: PlanRequest,
    env_plan: RobotEnv,
    state: ReplanState,
    config: MPCConfig,
    robot_limits: RobotLimits,
    solver: ILQTSolver,
    *,
    objective_factory: Any | None = None,
    objective_inputs: Any | None = None,
    candidate_validator: Callable[[np.ndarray, np.ndarray], str] | None = None,
    candidate_initializer: (
        Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None
    ) = None,
) -> PlanResult:
    """执行完整重规划流程（公开入口；异常时附带已构建的目标报告）。

    与 ``_do_replan_impl`` 行为一致；额外把构建期/求解期异常包装为可审计的
    ``ObjectiveReport``（挂在异常的 ``objective_report`` 属性上，再原样抛出，
    不吞异常、不改异常类型/traceback）。

    Args:
        request: 规划请求。
        env_plan: 独立规划环境。
        state: 重规划状态快照。
        config: MPC 配置。
        robot_limits: 关节限位 + 安全滤波器。
        solver: 兼容参数（实际后端按目标能力重新选择）。

    Returns:
        PlanResult（携带 objective_report/control_origin/哈希元数据）。
    """
    trace: dict[str, Any] = {}
    try:
        return _do_replan_impl(
            request, env_plan, state, config, robot_limits, solver,
            objective_factory=objective_factory,
            objective_inputs=objective_inputs,
            candidate_validator=candidate_validator,
            candidate_initializer=candidate_initializer,
            trace=trace,
        )
    except BaseException as exc:
        _attach_failure_report(exc, trace)
        raise


def _report_api():
    """延迟导入 reporting 公共 API（避免模块级循环依赖）。"""
    from src.ilqt.objectives.reporting import (
        build_objective_report,
        objective_report_to_mapping,
    )

    return build_objective_report, objective_report_to_mapping


def _make_objective_report(
    trace: dict[str, Any],
    status: str,
    reason: str | None,
    extra: dict[str, object] | None = None,
) -> object | None:
    """按当前 trace 构建目标报告；reporting 不可用或构建失败时返回 None。"""
    try:
        build, _ = _report_api()
    except ImportError:
        logger.debug("do_replan: objectives.reporting 不可用，跳过目标报告")
        return None
    # 构建/求解前失败也要能解释“请求了什么后端”：trace 在入口就冻结了
    # requested_backend，必须先落入诊断再被 solve 阶段细节覆盖。
    diagnostics: dict[str, object] = {
        "requested_backend": str(trace.get("requested_backend", "unknown"))
    }
    diagnostics.update(dict(trace.get("diagnostics") or {}))
    if extra:
        diagnostics.update(extra)
    diagnostics = {key: value for key, value in diagnostics.items() if value is not None}
    spec = trace.get("spec")
    if spec is None:
        spec = getattr(trace.get("inputs"), "spec", None)
    try:
        return build(
            spec,
            trace.get("inputs"),
            trace.get("context"),
            trace.get("objective"),
            diagnostics,
            status,
            reason,
        )
    except Exception:
        logger.warning("do_replan: 目标报告构建失败", exc_info=True)
        return None


def _attach_failure_report(exc: BaseException, trace: dict[str, Any]) -> None:
    """把构建失败的异常上下文固化为目标报告，挂到异常对象上（只读属性）。"""
    reason = f"{type(exc).__name__}: {exc}"
    report = _make_objective_report(
        trace,
        "failed",
        reason,
        {
            "optimization_state": "failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        },
    )
    if report is not None:
        try:
            exc.objective_report = report  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            logger.debug("do_replan: 异常对象不可写 objective_report")


def _describe_solver_backend(solver: object) -> str:
    """求解器实际 effective 后端标签；无法判定时返回 ``"unknown"``。"""
    try:
        from src.ilqt.mpc_controller import describe_solver_backend

        return describe_solver_backend(solver)
    except (ImportError, ValueError, TypeError):
        return "unknown"


def _backend_reason(
    objective: object, requested_backend: str, horizon: int,
) -> str:
    """请求后端与实际选择之间的可解释原因。"""
    supports_cpp: bool | None = None
    try:
        requirements = objective.requirements(horizon)  # type: ignore[attr-defined]
        supports_cpp = bool(getattr(requirements, "supports_cpp", False))
    except (AttributeError, TypeError, ValueError):
        supports_cpp = None
    if requested_backend == "cpp":
        return "显式请求 cpp，目标能力允许" if supports_cpp else "cpp 被目标能力拒绝（需 Python）"
    if requested_backend == "auto":
        return "auto 按目标能力选择后端"
    return f"显式请求 {requested_backend}"


def _clip_controls(env: object, U: np.ndarray) -> np.ndarray:
    """按环境执行器范围裁剪控制序列（求解器标称 rollout 同口径）。"""
    ctrl_range = np.asarray(env.control_range, dtype=np.float64)  # type: ignore[attr-defined]
    return np.clip(np.asarray(U, dtype=np.float64), ctrl_range[:, 0], ctrl_range[:, 1])


def _rollout_controls(
    env: object, x0: np.ndarray, U: np.ndarray,
) -> np.ndarray:
    """按环境步进函数做一次标称 rollout（与求解器前向同口径）。"""
    has_collision = hasattr(env, "set_arm_collision")
    if has_collision:
        env.set_arm_collision(False)  # type: ignore[attr-defined]
    n_steps = len(U)
    nx = int(env.NX)  # type: ignore[attr-defined]
    X = np.zeros((n_steps + 1, nx))
    env.set_arm_state(x0)  # type: ignore[attr-defined]
    X[0] = np.asarray(x0, dtype=np.float64).copy()
    for k in range(n_steps):
        X[k + 1] = env.step_from_state(X[k], U[k])  # type: ignore[attr-defined]
    if has_collision:
        env.set_arm_collision(True)  # type: ignore[attr-defined]
    return X


#: 候选执行准入使用的 k_hit_remaining：固定为 99，避免命中终段豁免把
#: 执行层严格制动检查降级为只查 q/u。该值与执行安全器本案例实际使用
#: 的 k_hit_remaining 一致（见 diagnosis/rm65-position 证据）。
_EXECUTION_CANDIDATE_K_HIT_REMAINING = 99


def _make_execution_candidate_validator(
    env: object,
    limits: RobotLimits,
) -> Callable[[np.ndarray, np.ndarray], str]:
    """构造仅用于测试/独立诊断的规划侧候选准入回调。

    R1-S06：生产路径**不再使用**该 helper。``do_replan`` 的
    ``candidate_validator=None`` 表示调用方没有注入执行安全事实，求解器
    不执行任何执行层准入（不是“回退到保守检查”）；生产组装必须由
    ``assembly`` 注入 ``ExecutionSafetyFacts.validate_trajectory``。
    本函数保留给测试验证旧规划侧事实，不得被描述为生产回退。

    回调对候选轨迹逐步复用 ``strict_braking_check`` 的规划侧事实
    （q/u 硬限、qdot 制动感知），固定 ``k_hit_remaining=99``（不按请求
    递减制造执行不存在的终段豁免）；TCP 依赖执行环境与真实球/时序，
    传 ``env=None`` 不重复裁决。保存/恢复规划环境臂/球状态。

    Args:
        env: 规划环境（独立 MjData），须提供 get/set_arm_state 与 dt。
        limits: 本回合执行用 RobotLimits。

    Returns:
        ``(X, U) -> str`` 回调；空串表示通过，否则为带步索引的拒绝原因。
    """
    dt = float(env.dt)  # type: ignore[attr-defined]
    actuator_mode = int(getattr(env, "actuator_mode", 0))
    nx = int(env.NX)  # type: ignore[attr-defined]
    get_ball_state = getattr(env, "get_ball_state", None)
    set_ball_state = getattr(env, "set_ball_state", None)

    def _validate(X: np.ndarray, U: np.ndarray) -> str:
        X_arr = np.asarray(X, dtype=np.float64)
        U_arr = np.asarray(U, dtype=np.float64)
        n_steps = int(U_arr.shape[0])
        if X_arr.shape != (n_steps + 1, nx):
            return (
                "candidate shape mismatch: "
                f"X={X_arr.shape}, U={U_arr.shape}, NX={nx}"
            )
        saved_arm = np.asarray(env.get_arm_state(), dtype=np.float64).copy()  # type: ignore[attr-defined]
        saved_ball = None
        if get_ball_state is not None:
            ball_pos, ball_vel = get_ball_state()
            saved_ball = (
                np.asarray(ball_pos, dtype=np.float64).copy(),
                np.asarray(ball_vel, dtype=np.float64).copy(),
            )
        try:
            for k in range(n_steps):
                ok, reason = strict_braking_check(
                    X_arr[k],
                    X_arr[k + 1],
                    U_arr[k],
                    limits,
                    dt,
                    k_hit_remaining=_EXECUTION_CANDIDATE_K_HIT_REMAINING,
                    env=None,
                    actuator_mode=actuator_mode,
                )
                if not ok:
                    return f"step {k}: {reason}"
            return ""
        finally:
            env.set_arm_state(saved_arm)  # type: ignore[attr-defined]
            if saved_ball is not None and set_ball_state is not None:
                set_ball_state(saved_ball[0], saved_ball[1])

    return _validate


def _array_sha256(array: object) -> str:
    """控制数组的稳定内容哈希（float64、C 序、含 shape）。"""
    value = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()
