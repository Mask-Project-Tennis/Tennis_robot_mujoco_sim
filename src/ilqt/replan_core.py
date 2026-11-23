"""异步重规划核心编排函数 do_replan。

在后台线程中执行完整的 MPC+iLQR 重规划流程，使用独立的 env_plan（独立 MjData）。
依赖 tube_types、mpc_helpers、tube_builder、tube_cost 等模块，
供仿真主脚本（V11/V12）与真机 runner 共享复用。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from src.ilqt.async_replanner import PlanRequest, PlanResult
from src.ilqt.cost import build_production_cost
from src.ilqt.tube_types import ReplanState
from src.ilqt.mpc_helpers import (
    _is_bound_env,
    _jt_init_dispatch,
    _backswing_dispatch,
    _fix_joint5_dispatch,
    resample_control_sequence,
    compute_r_schedule,
)
from src.ilqt.tube_builder import (
    search_hit_window,
    build_hitting_tube,
)
from src.ilqt.tube_cost import (
    TubeHittingCostWrapper,
    TubeOnlyCost,
    SoftminOnlyCost,
)
from src.tennis.hitting import find_hitting_point_physics

if TYPE_CHECKING:
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.ilqt.robot_limits import RobotLimits
    from src.ilqt.solver import ILQTSolver

logger = logging.getLogger(__name__)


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
    config: "MPCConfig",
    q_p_scale: float,
    q_v_scale: float,
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """解析终端权重基底与工厂透传的 cost_config 覆盖（Task 3.8）。

    单源纪律（3.6 契约"避免 Q_p_mat 与 cost_config 同时给"）：
    task ``cost_config`` 的 ``Q_p``/``Q_v`` 在此提取为终端基准并乘上
    sigmoid 调度 scale，剩余键原样透传 ``build_production_cost``——
    工厂不会再收到 Q_p/Q_v 键，不存在双源覆盖。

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


def do_replan(
    request: PlanRequest,
    env_plan: "RobotEnv",
    state: ReplanState,
    config: "MPCConfig",
    robot_limits: "RobotLimits",
    solver: ILQTSolver,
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
            携带 task 代价覆盖时透传 build_production_cost）。
        robot_limits: 关节约束 + 安全滤波器实例。
        solver: ILQTSolver 实例（C++ 或 Python 实现）。

    Returns:
        PlanResult: 规划结果（新控制序列、击打点等）。
    """
    result = PlanResult()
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
        perturb_steps = int(round(effective_perturb / config.dt))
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
    if k_hit_new > far_threshold_jt and not request.is_first_plan:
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
        logger.debug("FAR_JT step=%d k_hit=%d (JT gain=60, skip iLQR)", step, k_hit_new)
        return result

    # 6. 位置误差 → 权重调度
    env_plan.set_arm_state(x_current)
    env_plan.update_kinematics()
    pos_err_now = float(np.linalg.norm(env_plan.get_ee_pos() - p_hit_new))

    _tc = 0.10
    _tw = 0.03
    _s = 1.0 / (1.0 + np.exp(-(pos_err_now - _tc) / _tw))
    Q_p_scale = config.Q_p_scale_near + (config.Q_p_scale_far - config.Q_p_scale_near) * _s
    Q_v_scale = config.Q_v_scale_near + (config.Q_v_scale_far - config.Q_v_scale_near) * _s

    # 7. 迭代策略（与主循环同步策略保持一致）
    near_threshold = config.near_threshold
    iters_plan = config.max_iter_per_plan
    skip_ls = True
    fp_limits = robot_limits
    fast_lin = False

    if request.is_first_plan:
        iters_plan = config.first_plan_iters
        skip_ls = True
        fp_limits = None
    elif k_hit_new <= near_threshold:
        iters_plan = config.near_plan_iters
        if k_hit_new > 30:
            fast_lin = True
            fp_limits = None
        else:
            fast_lin = True
            fp_limits = None
    else:
        iters_plan = config.max_iter_per_plan
        fast_lin = True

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

    # 9. 构建 cost_fn（使用临时 cost_fn，env_plan 独立 MjData）
    # v12: 使用配置中的 Q_p_base/Q_v_base（对齐 V11 base_cost_fn 的权重基底）
    # Task 3.8: task cost_config 的 Q_p/Q_v 提取为终端基准（乘调度 scale），
    # 其余键（R/Q_qdot_base/tube 等）透传工厂——Q_p_mat 与 cost_config
    # 不同时给 Q_p/Q_v（3.6 单源纪律）
    Q_p_mat, Q_v_mat, cost_overrides = _resolve_cost_bases(
        config, Q_p_scale, Q_v_scale,
    )
    # 工厂函数仅组装代价项，不负责权重调度；R_schedule 在工厂返回后由下方设置
    cost_fn_plan = build_production_cost(
        env_plan, config, robot_limits,
        p_hit=p_terminal_v5, v_hit=v_terminal_v5, n_des=n_des_new,
        Q_p_mat=Q_p_mat, Q_v_mat=Q_v_mat,
        cost_config=cost_overrides,
    )

    if config.use_r_decay and not config.is_position_mode:
        # Task 3.8: R1D（绑定环境）均匀关节 R 比例（无关节 1 特殊衰减）；
        # RM65 环境保持原值原行为（n=6 + joint1_extra_decay=10）。
        # 退火基底 = 配置覆盖后的有效 R（task cost_config 的 R 优先于
        # config.R，与 build_production_cost 的 R 解析同源；否则退火
        # 调度会以 config.R 为基底覆盖机器人专属代价权重）
        effective_R = (
            float(cost_overrides.get("R", config.R))
            if cost_overrides is not None else config.R
        )
        R_schedule = compute_r_schedule(
            horizon_full, effective_R,
            decay_ratio=config.r_decay_ratio,
            n_joints=env_plan.NU,
            uniform_decay=_is_bound_env(env_plan),
        )[:horizon_plan]
        cost_fn_plan.set_R_schedule(R_schedule)

    # v11: do_replan 中也构建 Tube/Softmin 代价（与主循环一致）
    ablation_mode_replan = config.ablation_mode
    need_candidates_replan = ablation_mode_replan in ("full", "tube_only", "softmin_only")
    if need_candidates_replan and horizon_full > 5:
        tube_cfg_replan = config.tube_cfg
        if tube_cfg_replan is not None:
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
                racket_speed_replan = config.racket_speed
                hitting_tube_replan = build_hitting_tube(
                    hit_window_replan, racket_speed_replan, d_follow, tube_cfg_replan,
                )
                if ablation_mode_replan == "full":
                    cost_fn_plan = TubeHittingCostWrapper(
                        env_plan, cost_fn_plan, hitting_tube_replan, k_hit_new, tube_cfg_replan,
                    )
                elif ablation_mode_replan == "tube_only":
                    cost_fn_plan = TubeOnlyCost(
                        env_plan, cost_fn_plan, hitting_tube_replan, k_hit_new, tube_cfg_replan,
                    )
                elif ablation_mode_replan == "softmin_only":
                    cost_fn_plan = SoftminOnlyCost(
                        env_plan, cost_fn_plan, hitting_tube_replan, k_hit_new, tube_cfg_replan,
                    )

    # v6: 不设 midpoint（与 v2 一致，避免梯度冲突）

    # 分阶段软平滑权重调度
    if hasattr(cost_fn_plan, 'set_smoothness_scale'):
        if k_hit_new > 50:
            sq = config.smooth_far
        elif k_hit_new > 20:
            sq = config.smooth_mid
        else:
            sq = config.smooth_near
        cost_fn_plan.set_smoothness_scale(
            float(sq["Q_qdot_mult"]), float(sq["Q_qddot_mult"]), float(sq["Q_du_mult"]),
        )

    # 10. 求解 iLQR
    ball_pos_save, ball_vel_save = env_plan.get_ball_state()

    X_mpc, U_mpc, iter_costs, solver_ok = solver.solve_few_iters(
        env_plan, cost_fn_plan, x_current, U_warm,
        max_iter=iters_plan,
        skip_linesearch=skip_ls,
        limits=fp_limits,
        use_fast_lin=fast_lin,
    )

    env_plan.set_ball_state(ball_pos_save, ball_vel_save)
    env_plan.set_arm_state(x_current)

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

    return result
