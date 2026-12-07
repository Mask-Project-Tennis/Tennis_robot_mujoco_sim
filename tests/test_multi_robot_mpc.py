"""多机器人 MPC 消费链测试（阶段 3 · Task 3.8）。

核心断言组（brief + 施工计划 Task 3.8 / §Global Constraints）：
1. 七维 warm-start：力矩 JT / 位置 JT 在 R1D（n=7）上输出 (N,7) 有限解，
   控制界来自环境（env.control_range，按 binding 执行器序）；
2. R1D 策略决定：不用 fix_joint5、不继承"索引 0 必是后摆轴"（后摆
   warm-start 明确拒绝）、R 退火均匀（无关节 1 特殊衰减）；
   RM65（PlanningEnv，无 binding）同接口保持原行为（回归锁定）；
3. 工作空间中心/半径显式来自当前侧配置（task YAML）并对模型校验
   （中心 IK 可达 + 限位内），不能读 RM65 SHOULDER_POS；生产数值以
   configs/r1d_sim_left.yaml 为单源（本测试不复制具体数值；旧中心
   [0.25, 0.25, 1.35] 属底座 z=1.0/球拍偏置 0.25m 时代，其 IK 解曾超
   wrist_pitch 限位），可达性夹具统一由 _reachable_workspace_center
   用实际 FK + 限位验证生成；
4. IK 结果检查：solve_ik_checked 校验误差与限位，失败报告（ValueError）
   而不是带坏初值继续；随挥位置模式 IK 失败回退 hold 并告警；
5. 同步七维短规划：有限解、成本不发散；滚动轨迹移位（buffer 消费 +
   重规划触发）；消费预测结果后显式恢复臂状态（不依赖 step_from_state
   副作用）；
6. 同序重排关节/执行器/参数后输出物理意义一致（JT warm-start 与
   1 次迭代 iLQR 均按重排列反演一致）；
7. async 决定：本阶段不实现 R1D 异步 —— 入口（MPCController 构造 /
   AsyncReplanner 直接构造）明确拒绝，不静默改同步；
8. use_fast_lin=True + FD 后端回退分支补测（3.5 评审指针）：
   与 use_fast_lin=False（完整 FD）结果一致。

测试环境：R1D 左侧 profile + 阶段 3 仿真 runtime + 任务配置（真实
YAML 文件，provisional 数值不在此复制）；RM65 回归对照用 PlanningEnv。
"""

from __future__ import annotations

import dataclasses
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from src.ilqt.async_replanner import AsyncReplanner, PlanRequest
from src.ilqt.jt_init import (
    compute_jacobian_init_control_position,
    solve_ik_checked,
)
from src.ilqt.mpc_controller import MPCConfig, MPCController, MPCStepResult
from src.ilqt.mpc_helpers import (
    _backswing_dispatch,
    _fix_joint5_dispatch,
    _jt_init_dispatch,
    compute_jacobian_init_control,
    compute_r_schedule,
    validate_workspace_against_model,
)
from src.ilqt.objectives import PlanningObjective
from src.ilqt.objectives.factory import (
    DefaultObjectiveFactory,
    default_objective_spec,
)
from src.ilqt.objectives.types import ObjectiveBuildContext
from src.ilqt.profile_planning_env import ProfilePlanningEnv
from src.ilqt.replan_core import _resolve_cost_bases, do_replan
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import ILQTSolver, build_solver
from src.ilqt.strategies.follow_through import FollowContext, PlannedFollowThrough
from src.robot.model_factory import load_robot_model
from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.robot.runtime_parameters import (
    RobotRuntimeParameters,
    load_runtime_parameters,
)
from src.sim.sim_config import SimTaskConfig, load_sim_task_config

REPO_ROOT = Path(__file__).resolve().parent.parent

_PROFILE_YAML = REPO_ROOT / "configs" / "robots" / "r1d_left.yaml"
_SIM_RUNTIME_YAML = REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_left.yaml"
_TASK_YAML = REPO_ROOT / "configs" / "r1d_sim_left.yaml"

# 重排（同序重排一致性测试用）：B 的第 k 关节 = A 的第 PERM[k] 关节
_PERM = (3, 0, 5, 1, 6, 2, 4)


# ---------- 只读配置加载（进程内缓存） ----------


@lru_cache(maxsize=1)
def _profile() -> RobotProfile:
    """加载左侧 RobotProfile。"""
    return load_robot_profile(_PROFILE_YAML)


@lru_cache(maxsize=1)
def _parameters() -> RobotRuntimeParameters:
    """加载左侧仿真 runtime 参数（完整显式，provisional）。"""
    return load_runtime_parameters(_SIM_RUNTIME_YAML, _profile())


@lru_cache(maxsize=1)
def _task() -> SimTaskConfig:
    """加载左侧 SimTaskConfig。"""
    return load_sim_task_config(_TASK_YAML, _profile())


# ---------- 测试辅助构造 ----------


def _planning_env() -> ProfilePlanningEnv:
    """构建左侧规划环境（裸模型 + 虚拟球，力矩模式构造默认）。"""
    bundle = load_robot_model(_profile(), _parameters())
    return ProfilePlanningEnv(bundle)


def _make_limits(env: ProfilePlanningEnv) -> RobotLimits:
    """从环境同源参数构造 7 维 RobotLimits（不依赖 3.7 的新工厂）。"""
    params = env._parameters  # 同源参数，测试内构造限位
    return RobotLimits(
        q_lower=np.array(params.q_lower, dtype=np.float64),
        q_upper=np.array(params.q_upper, dtype=np.float64),
        qdot_max=np.array(params.qdot_max, dtype=np.float64),
        qddot_max=np.array(params.qddot_max, dtype=np.float64),
        u_min=-np.array(params.torque_max, dtype=np.float64),
        u_max=np.array(params.torque_max, dtype=np.float64),
        max_tcp_speed=float(params.max_tcp_speed),
    )


def _make_config(**overrides: object) -> MPCConfig:
    """构建 R1D 测试用 MPCConfig（工作空间显式来自当前侧 task 配置）。"""
    task = _task()
    values: dict[str, object] = dict(
        dt=0.005,
        total_horizon=200,
        fixed_horizon=16,
        replan_interval=10,
        max_iter_per_plan=2,
        first_plan_iters=2,
        near_plan_iters=2,
        near_threshold=80,
        far_threshold=50,
        R=1.0e-4,
        normal_weight=2.0e5,
        racket_speed=1.2,
        target_speed=1.2,
        shoulder_pos=np.array(task.workspace_center, dtype=np.float64),
        workspace_radius=float(task.workspace_radius),
        cost_config=dict(task.cost_config),
    )
    values.update(overrides)
    return MPCConfig(**values)


def _step_ball_analytic(
    ball_pos: np.ndarray, ball_vel: np.ndarray, dt: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """解析推进球一步（重力抛物线，镜像真实感知回路的来球推进）。

    控制器测试不能把球冻结在初位置——find_hitting_point_physics 按
    remaining_horizon 预测，球不前进会在窗口收缩后判不可达。
    """
    pos = ball_pos + ball_vel * dt
    vel = ball_vel.copy()
    vel[2] -= 9.81 * dt
    return pos, vel


def _first_plan_request(env: ProfilePlanningEnv) -> PlanRequest:
    """构建来自 task YAML 球初态的首次规划请求。"""
    task = _task()
    x0 = env.get_arm_state()
    return PlanRequest(
        x_current=x0.copy(),
        ball_pos=np.array(task.initial_ball_position, dtype=np.float64),
        ball_vel=np.array(task.initial_ball_velocity, dtype=np.float64),
        step=0,
        k_hit_current=200,
        U_prev=np.zeros((0, env.NU)),
        p_hit_current=np.array(task.initial_ball_position, dtype=np.float64),
        v_hit_desired=np.array([1.0, 0.0, 0.0]),
        n_des_current=np.array([1.0, 0.0, 0.0]),
        d_hat=np.array([1.0, 0.0, 0.0]),
        is_first_plan=True,
    )


# ---------- 短求解目标装配（唯一默认工厂；S2 测试数据显式冻结） ----------
#
# 三个短求解测试的科学合同（测试数据，不是产品默认）：终端基底
# Qp=2000·I、Qv=100·I，R=1e-4；速度权重 20.001（原夹具
# 0.001 + 0.0005/dt²，此处直接固化测试数据，不在 helper 内复算旧迁移公式）、
# 控制差分 0.001、加速度 0；三个阶段填相同有效权重，终端四个调度比例显式
# 全 1，R 退火关闭。这样冻结的是原测试的有效目标，不随 k_hit 改目标。
# 原 n_des=None 的用例改为 normal_weight=0 并给合法三维法向向量，法向贡献
# 仍保持关闭。

_SHORT_SOLVE_PHASE_WEIGHTS: dict[str, float] = {
    "Q_velocity": 20.001,
    "Q_control_difference": 1.0e-3,
    "Q_acceleration": 0.0,
}


def _short_solve_settings(*, normal_weight: float) -> dict[str, object]:
    """构造短求解测试的显式目标 settings（经白名单规范化校验）。

    Args:
        normal_weight: 终端法向对齐权重；原 n_des=None 用例显式传 0 以保持
            法向贡献关闭。

    Returns:
        可直接交给 ``DefaultObjectiveFactory.prepare`` 的 settings 映射；
        覆盖三个阶段、终端基底、全 1 调度与关闭的 R 退火。
    """
    return {
        "R": 1.0e-4,
        "normal_weight": normal_weight,
        "Q_p_base": np.eye(3, dtype=np.float64) * 2000.0,
        "Q_v_base": np.eye(3, dtype=np.float64) * 100.0,
        "terminal_schedule": {
            "Q_p_scale_far": 1.0,
            "Q_v_scale_far": 1.0,
            "Q_p_scale_near": 1.0,
            "Q_v_scale_near": 1.0,
            "sigmoid_center": 0.10,
            "sigmoid_width": 0.03,
        },
        "phases": {
            stage: dict(_SHORT_SOLVE_PHASE_WEIGHTS)
            for stage in ("far", "mid", "near")
        },
        "r_decay": {"use_r_decay": False, "ratio": 0.40},
    }


def _env_joint_names(env: ProfilePlanningEnv) -> tuple[str, ...]:
    """按绑定顺序返回主动关节名（与状态/控制向量行序一致）。"""
    return tuple(
        str(env.model.joint(int(joint_id)).name)
        for joint_id in env.binding.joint_ids
    )


def _limits_snapshot(limits: RobotLimits) -> dict[str, object]:
    """把 RobotLimits 投影为 context 限位快照（数组保持环境绑定顺序）。"""
    return {
        "max_tcp_speed": float(limits.max_tcp_speed),
        "qdot_max": np.array(limits.qdot_max, dtype=np.float64),
    }


def _build_factory_objective(
    env: ProfilePlanningEnv,
    *,
    horizon: int,
    k_hit: int,
    x_current: np.ndarray,
    p_hit: np.ndarray,
    p_schedule: np.ndarray,
    v_hit: np.ndarray,
    n_des: np.ndarray,
    normal_weight: float,
    limits: dict[str, object],
) -> PlanningObjective:
    """经唯一默认目标工厂构建短求解目标（每次调用返回独占实例）。

    冻结事实走 ``DefaultObjectiveFactory.prepare``（每环境各自的绑定关节序），
    动态快照走 ``ObjectiveBuildContext``；``p_hit`` 为含随挥偏移的终端击打
    目标，``p_schedule`` 为未偏移的调度目标。

    Args:
        env: 规划环境（提供维度/dt/FK 与绑定关节序）。
        horizon: 本次短求解窗口步数 N。
        k_hit: 击球剩余步数（三阶段测试权重同值，仅作 context 事实）。
        x_current: 线性化起点状态，形状 (NX,)。
        p_hit: 终端击打位置目标，形状 (3,)。
        p_schedule: 终端权重调度的未偏移目标，形状 (3,)。
        v_hit: 终端击打速度目标，形状 (3,)。
        n_des: 合法三维期望法向；法向权重为 0 时不计。
        normal_weight: 终端法向权重。
        limits: 本回合规划限位快照。

    Returns:
        本次调用独占的 ``PlanningObjective``。
    """
    joint_names = _env_joint_names(env)
    factory = DefaultObjectiveFactory()
    inputs = factory.prepare(
        default_objective_spec(),
        dt=env.dt,
        joint_names=joint_names,
        actuator_mode="torque",
        settings=_short_solve_settings(normal_weight=normal_weight),
        base_dir=Path("."),
    )
    context = ObjectiveBuildContext(
        request_step=0,
        dt=env.dt,
        horizon=horizon,
        horizon_full=horizon,
        nq=env.NQ,
        nx=env.NX,
        nu=env.NU,
        joint_names=joint_names,
        actuator_mode="torque",
        k_hit=k_hit,
        x_current=x_current,
        p_hit=p_hit,
        p_schedule=p_schedule,
        v_hit=v_hit,
        n_des=n_des,
        tube=None,
        ablation_mode="none",
        limits=limits,
    )
    return factory(inputs, context, env)


# ---------- 可达工作空间中心夹具（B-003） ----------
#
# configs/r1d_sim_left.yaml 的 workspace_center 以该生产配置为单源（本测试不复制
# 具体数值）。旧中心 [0.25, 0.25, 1.35]（底座 z=1.0/球拍偏置 0.25m 时代）的 IK 解
# 需要 wrist_pitch（joint 5）约 -1.05 rad，超出模型限位 ±0.5236 rad，故不能作为
# “模型校验通过”的夹具目标。这里在测试侧用模型自身 FK 生成目标点，并用
# solve_ik_checked + RobotLimits 复核其 IK 可达且限位内；不修改任何生产配置/限位
# 来迁就测试。

# 可达目标关节偏移：肩 pitch +0.35 rad、肘 +0.45 rad（均在 jnt_range 内）
_REACHABLE_Q_OFFSET = np.array([0.35, 0.0, 0.0, 0.45, 0.0, 0.0, 0.0], dtype=np.float64)


def _reachable_workspace_center(env: ProfilePlanningEnv) -> np.ndarray:
    """返回由实际 FK 生成、并经实际 IK + 关节限位验证的可达工作空间中心。

    构造与验证步骤：
    1. 在配置初值 init_q 上叠加 ``_REACHABLE_Q_OFFSET`` 得到限位内的关节目标
       q_goal，并断言其在 RobotLimits 的 q_lower/q_upper 内（限位验证）；
    2. 用模型 FK（set_arm_state + get_ee_pos）计算 q_goal 对应的末端位置 target；
    3. 以当前臂态为初值调用 solve_ik_checked，要求 IK 收敛（误差 < 2 cm）且解
       在关节限位内（实际可达性验证）；
    4. 断言 target 相对当前末端位置移动 > 0.3 m，保证下游收敛/预算断言有信号。

    Args:
        env: 规划环境；返回前恢复调用前的臂状态。

    Returns:
        世界系可达目标点，shape (3,)，单位 m。
    """
    limits = _make_limits(env)
    x_restore = env.get_arm_state().copy()
    q_init = x_restore[: env.NQ]
    ee_init = env.get_ee_pos().copy()
    try:
        params = env._parameters  # 同源参数，测试内构造目标
        q_goal = np.array(params.init_q, dtype=np.float64) + _REACHABLE_Q_OFFSET
        # 限位验证：目标关节先验必须在模型 jnt_range 内（超限即夹具失效）
        assert np.all(q_goal >= limits.q_lower), "可达夹具关节目标低于关节下界"
        assert np.all(q_goal <= limits.q_upper), "可达夹具关节目标高于关节上界"

        # 实际 FK：由模型前向运动学得到目标末端位置（球拍面中心）
        env.set_arm_state(np.concatenate([q_goal, np.zeros(env.NQ)]))
        target = env.get_ee_pos().copy()

        # 实际 IK + 限位验证：以当前臂态为初值求解必须收敛且落在限位内
        q_ik = solve_ik_checked(
            env, target, q_init=q_init, robot_limits=limits, pos_tol=0.02,
        )
        assert q_ik.shape == (env.NQ,)
        assert np.all(np.isfinite(q_ik))
        assert np.all(q_ik >= limits.q_lower - 1e-9)
        assert np.all(q_ik <= limits.q_upper + 1e-9)

        # 目标须距当前末端足够远，否则下游“误差显著缩小”断言没有信号
        assert np.linalg.norm(target - ee_init) > 0.3, "可达夹具目标离当前末端过近"
    finally:
        env.set_arm_state(x_restore)
    return target


# ==============================================================================
# 1. 七维 warm-start
# ==============================================================================


class TestSevenDimWarmStart:
    """七维 JT warm-start：形状/有限性/控制界/趋近目标。"""

    def test_torque_jt_shape_and_bounds(self) -> None:
        """力矩 JT：输出 (N,7)，有限且在 env.control_range（±torque_max）内。"""
        env = _planning_env()
        x0 = env.get_arm_state()
        p_hit = np.array(_task().workspace_center, dtype=np.float64)

        U = compute_jacobian_init_control(env, x0, p_hit, horizon=8)

        assert U.shape == (8, env.NU)
        assert np.all(np.isfinite(U))
        cr = env.control_range
        assert np.all(U >= cr[:, 0] - 1e-12)
        assert np.all(U <= cr[:, 1] + 1e-12)

    def test_torque_jt_moves_toward_target(self) -> None:
        """力矩 JT：仿真后末端向击球点趋近（误差单调下降量级）。"""
        env = _planning_env()
        x0 = env.get_arm_state()
        p_hit = np.array(_task().workspace_center, dtype=np.float64)
        env.set_arm_state(x0)
        err_before = np.linalg.norm(env.get_ee_pos() - p_hit)

        U = compute_jacobian_init_control(env, x0, p_hit, horizon=12)
        x = x0.copy()
        for k in range(len(U)):
            x = env.step_from_state(x, U[k])
        env.set_arm_state(x)
        err_after = np.linalg.norm(env.get_ee_pos() - p_hit)

        assert err_after < err_before

    def test_position_jt_shape_and_bounds(self) -> None:
        """位置 JT：输出 q_desired (N,7)，裁剪到关节限位（control_range）。"""
        env = _planning_env()
        params = env._parameters  # noqa: SLF001
        env.configure_actuator_mode(
            "position",
            np.array(params.kp, dtype=np.float64),
            np.array(params.kd, dtype=np.float64),
        )
        env.reset()
        x0 = env.get_arm_state()
        p_hit = np.array(_task().workspace_center, dtype=np.float64)

        U = compute_jacobian_init_control_position(env, x0, p_hit, horizon=8)

        assert U.shape == (8, env.NQ)
        assert np.all(np.isfinite(U))
        cr = env.control_range  # 位置模式 = 关节 jnt_range
        assert np.all(U >= cr[:, 0] - 1e-12)
        assert np.all(U <= cr[:, 1] + 1e-12)

    def test_position_jt_converges(self) -> None:
        """位置 JT：合理时域预算（40 步）后末端位置误差显著缩小。

        B-004：目标点距初值约 0.50 m，位置模式受 max_tcp_speed=1.2 m/s 约束，
        20 步（0.10 s）预算不足以满足 err_after < 0.5 * err_before（实测比值
        约 0.64）；40 步（0.20 s）预算下比值约 0.23，保留原严格收敛断言。
        短预算退化作为预算敏感性证据由 test_position_jt_short_budget_degrades
        覆盖；不通过放宽阈值迁就旧预算。
        """
        env = _planning_env()
        params = env._parameters  # noqa: SLF001
        env.configure_actuator_mode(
            "position",
            np.array(params.kp, dtype=np.float64),
            np.array(params.kd, dtype=np.float64),
        )
        env.reset()
        x0 = env.get_arm_state()
        p_hit = np.array(_task().workspace_center, dtype=np.float64)
        env.set_arm_state(x0)
        err_before = np.linalg.norm(env.get_ee_pos() - p_hit)

        U = compute_jacobian_init_control_position(env, x0, p_hit, horizon=40)
        x = x0.copy()
        for k in range(len(U)):
            x = env.step_from_state(x, U[k])
        env.set_arm_state(x)
        err_after = np.linalg.norm(env.get_ee_pos() - p_hit)

        assert err_after < 0.5 * err_before

    def test_position_jt_short_budget_degrades(self) -> None:
        """预算敏感性负例：短预算（12 步）不满足 40 步的严格收敛判据。

        2026-11-25 S6 左臂准备姿态重定值后，初始拍心距目标约 0.306 m
        （旧姿态约 0.50 m），同一距离下 20 步预算已能严格收敛（误差比约
        0.32），故把短预算缩到 12 步（0.06 s）：误差比约 0.66，仍不满足
        err_after < 0.5 * err_before；40 步（0.20 s）预算比值约 0.17，
        满足严格判据。这是“预算不足会退化”的确定性证据，不是要求短预算
        本身失败；断言分别覆盖“短预算仍改善”“合理预算严格更优”“短预算
        不满足严格判据”。
        """
        env = _planning_env()
        params = env._parameters  # noqa: SLF001
        env.configure_actuator_mode(
            "position",
            np.array(params.kp, dtype=np.float64),
            np.array(params.kd, dtype=np.float64),
        )
        env.reset()
        x0 = env.get_arm_state()
        p_hit = np.array(_task().workspace_center, dtype=np.float64)
        env.set_arm_state(x0)
        err_before = np.linalg.norm(env.get_ee_pos() - p_hit)
        assert err_before > 0.3, "目标距离足够远，预算差异才有信号"

        def rollout(horizon: int) -> float:
            """按位置 JT 控制序列前推，返回末端到目标的最终误差。"""
            U = compute_jacobian_init_control_position(
                env, x0, p_hit, horizon=horizon,
            )
            x = x0.copy()
            for k in range(len(U)):
                x = env.step_from_state(x, U[k])
            env.set_arm_state(x)
            return float(np.linalg.norm(env.get_ee_pos() - p_hit))

        err_short = rollout(12)
        err_long = rollout(40)

        assert err_short < err_before, "12 步短预算仍应改善误差"
        assert err_long < err_short, "40 步预算应严格优于 12 步预算"
        # 确定性负例：短预算不满足严格收敛判据，合理预算满足
        assert err_short >= 0.5 * err_before
        assert err_long < 0.5 * err_before


# ==============================================================================
# 2. R1D 策略决定（fix_joint5 / 后摆 / R 退火）+ RM65 回归锁定
# ==============================================================================


class TestR1DPolicyDecisions:
    """R1D 不继承 RM65 专属策略；RM65 原行为保持。"""

    def test_fix_joint5_rejected_on_bound_env(self) -> None:
        """R1D（绑定环境）+ fix_joint5 → ValueError（明确拒绝）。"""
        env = _planning_env()
        x0 = env.get_arm_state()
        p_hit = np.array(_task().workspace_center, dtype=np.float64)
        with pytest.raises(ValueError, match="fix_joint5"):
            _jt_init_dispatch(env, x0, p_hit, 4, fix_joint5_angle=0.1)
        with pytest.raises(ValueError, match="fix_joint5"):
            _fix_joint5_dispatch(
                np.zeros((4, env.NU)), x0, env, 0.1,
            )

    def test_backswing_rejected_on_bound_env(self) -> None:
        """R1D 不继承"索引 0 必是后摆轴"：后摆 warm-start 明确拒绝。"""
        env = _planning_env()
        x0 = env.get_arm_state()
        p_hit = np.array(_task().workspace_center, dtype=np.float64)
        with pytest.raises(ValueError, match="后摆"):
            _backswing_dispatch(
                env, x0, p_hit, np.array([1.0, 0.0, 0.0]), 4,
            )

    def test_rm65_fix_joint5_and_backswing_still_work(self) -> None:
        """RM65（PlanningEnv，无 binding）：fix_joint5/后摆保持原行为。"""
        from src.ilqt.planning_env import PlanningEnv
        from src.real.runner_factory import DT, INIT_Q, INIT_Q_LEFT, KD, KP

        env = PlanningEnv(dt=DT)
        env.init_q_left = INIT_Q_LEFT.copy()
        env.configure_actuator_mode("position", kp=KP, kd=KD)
        env.reset(INIT_Q)
        env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left
        env.update_kinematics()

        x0 = env.get_arm_state()
        env.set_arm_state(x0)
        p_hit = env.get_ee_pos() + np.array([0.02, 0.02, 0.0])

        # 位置模式 JT + fix_joint5：第 6 关节被钉住
        U = _jt_init_dispatch(env, x0, p_hit, 4, fix_joint5_angle=0.1)
        assert U.shape == (4, 6)
        assert np.allclose(U[:, 5], 0.1)

        # 位置模式后摆 warm-start：仍可生成（关节 0 五次多项式路径）
        U_bs, q_des = _backswing_dispatch(
            env, x0, p_hit, np.array([0.0, 1.0, 0.0]), 4,
        )
        assert U_bs.shape == (4, 6)
        assert q_des.shape == (4, 6)

    def test_r_schedule_uniform_for_r1d(self) -> None:
        """R1D：R 退火均匀（无关节 1 特殊衰减），形状 (N, n)。"""
        sched = compute_r_schedule(40, 1.0e-4, n_joints=7, uniform_decay=True)
        assert sched.shape == (40, 7)
        # 所有关节同列（均匀）
        for j in range(1, 7):
            assert np.allclose(sched[:, j], sched[:, 0])
        # 退火末端趋近 0
        assert sched[-1, 0] < 0.05 * 1.0e-4 + 1e-12

    def test_r_schedule_rm65_default_unchanged(self) -> None:
        """RM65 缺省：形状 (N,6)，关节 1（索引 0）保留特殊衰减。"""
        sched = compute_r_schedule(40, 1.0e-4, decay_ratio=0.40)
        assert sched.shape == (40, 6)
        x = np.linspace(0.0, 1.0, 40 - 24)  # decay_start=40*(1-0.4)=24
        expected_joint0 = 1.0e-4 * (1.0 - x) ** 10.0
        expected_other = 1.0e-4 * (1.0 - x)
        assert np.allclose(sched[24:, 0], expected_joint0)
        for j in range(1, 6):
            assert np.allclose(sched[24:, j], expected_other)
        assert np.allclose(sched[:24], 1.0e-4)


# ==============================================================================
# 3. 工作空间显式配置 + 模型校验
# ==============================================================================


class TestWorkspaceValidation:
    """工作空间中心/半径来自当前侧配置并对模型校验。"""

    def test_valid_side_config_passes(self) -> None:
        """模型 FK/限位验证的可达中心通过工作空间校验（B-003 夹具整改）。

        生产 task YAML 的 workspace_center 以 configs/r1d_sim_left.yaml 为单源
        （本测试不复制具体数值）；旧中心 [0.25, 0.25, 1.35] 的 IK 解曾超
        wrist_pitch 限位，不能作为“校验通过”的夹具目标，故此处改用
        _reachable_workspace_center 生成并经实际 IK + 限位复核的目标，
        保留“合法中心通过模型校验”的原意。不可达中心负例见下一个测试。
        """
        env = _planning_env()
        task = _task()
        target = _reachable_workspace_center(env)
        validate_workspace_against_model(
            env,
            target,
            float(task.workspace_radius),
            robot_limits=_make_limits(env),
        )

    def test_unreachable_center_rejected(self) -> None:
        """中心远离模型可达域 → ValueError（报告而非静默）。"""
        env = _planning_env()
        with pytest.raises(ValueError, match="工作空间中心"):
            validate_workspace_against_model(
                env, np.array([5.0, 5.0, 5.0]), 0.45,
                robot_limits=_make_limits(env),
            )

    def test_nonpositive_radius_rejected(self) -> None:
        """半径非正 → ValueError。"""
        env = _planning_env()
        task = _task()
        with pytest.raises(ValueError, match="半径"):
            validate_workspace_against_model(
                env,
                np.array(task.workspace_center, dtype=np.float64),
                0.0,
                robot_limits=_make_limits(env),
            )

    def test_controller_rejects_bad_workspace(self) -> None:
        """MPCController 构造时用错误工作区 → ValueError（R1D 路径校验）。"""
        env = _planning_env()
        bad = _make_config(
            shoulder_pos=np.array([5.0, 5.0, 5.0]),
        )
        with pytest.raises(ValueError, match="工作空间中心"):
            MPCController(env, bad, robot_limits=_make_limits(env))


# ==============================================================================
# 4. IK 结果检查（误差 + 限位，失败报告）
# ==============================================================================


class TestIKChecked:
    """solve_ik_checked：误差与限位校验，失败报告。"""

    def test_reachable_target_within_limits(self) -> None:
        """可达目标：返回 q 有限、误差 < 容差、关节限位内。

        B-003：目标改由模型 FK 生成并经实际 IK + 限位复核（task YAML 中心的
        IK 解超 wrist_pitch 限位，不可作为“可达”夹具）。
        """
        env = _planning_env()
        limits = _make_limits(env)
        target = _reachable_workspace_center(env)

        q = solve_ik_checked(
            env, target, q_init=env.get_arm_state()[: env.NQ],
            robot_limits=limits, pos_tol=0.02,
        )

        assert q.shape == (env.NQ,)
        assert np.all(np.isfinite(q))
        assert np.all(q >= limits.q_lower - 1e-9)
        assert np.all(q <= limits.q_upper + 1e-9)
        env.set_arm_state(np.concatenate([q, np.zeros(env.NQ)]))
        assert np.linalg.norm(env.get_ee_pos() - target) < 0.02

    def test_unreachable_target_reports(self) -> None:
        """不可达目标：ValueError 报告（含误差信息），不带坏解继续。"""
        env = _planning_env()
        with pytest.raises(ValueError, match="误差"):
            solve_ik_checked(
                env, np.array([5.0, 5.0, 5.0]),
                q_init=env.get_arm_state()[: env.NQ],
                robot_limits=_make_limits(env), pos_tol=0.02,
            )


# ==============================================================================
# 5. 同步七维短规划 + 滚动轨迹移位 + 重规划
# ==============================================================================


class TestSevenDimReplan:
    """do_replan 七维链路：有限解、成本不发散、显式恢复臂状态。"""

    def test_first_plan_finite_and_cost_nondecreasing(self) -> None:
        """首次规划：解有限；直接求解器成本不发散。"""
        env = _planning_env()
        limits = _make_limits(env)
        config = _make_config()
        solver = build_solver(env=env, backend="python")
        assert isinstance(solver, ILQTSolver)
        assert solver.use_analytical is False  # R1D 强制 Python FD

        task = _task()
        request = _first_plan_request(env)
        from src.ilqt.tube_types import ReplanState

        state = ReplanState(
            k_hit_new=200,
            p_hit_new=np.array(task.initial_ball_position, dtype=np.float64),
            v_ball_hit_new=np.array(task.initial_ball_velocity, dtype=np.float64),
            current_n_des=np.array([1.0, 0.0, 0.0]),
            U_prev=np.zeros((0, env.NU)),
            is_first_plan=True,
        )
        result = do_replan(request, env, state, config, limits, solver)

        assert not result.ball_unreachable
        assert result.k_hit_new > 0
        assert result.U_mpc_full.shape[1] == env.NU
        assert np.all(np.isfinite(result.U_mpc_full))
        assert np.all(np.isfinite(result.U_buffer))

        # 消费预测结果后显式恢复臂状态（不依赖 step_from_state 副作用）
        assert np.allclose(env.get_arm_state(), request.x_current, atol=1e-9)

        # 成本不发散：短视野直接求解（首算成本 vs 终算成本有限且受控）
        p_follow = result.p_hit_new + config.follow_through_length * request.d_hat
        x0 = request.x_current
        U_warm = compute_jacobian_init_control(
            env, x0, p_follow, horizon=6, gain=30.0,
        )[:6]
        # 旧工厂/legacy 适配已退休：直接经唯一默认目标工厂构建独占目标，
        # Qdu 由规划目标自身承担（不再静默丢弃，也不再需要测试侧适配）。
        # 显式测试 settings 冻结原有效权重（Qp=2000·I/Qv=100·I/R=1e-4，
        # 速度 20.001、Qdu=1e-3、Qacc=0，全 1 调度、R 退火关闭）；
        # 终端位置用含随挥偏移的 p_follow，p_schedule 用未偏移 p_hit_new。
        objective = _build_factory_objective(
            env,
            horizon=len(U_warm),
            k_hit=int(result.k_hit_new),
            x_current=x0,
            p_hit=p_follow,
            p_schedule=result.p_hit_new,
            v_hit=request.v_hit_desired,
            n_des=result.n_des_new,
            normal_weight=2.0e5,
            limits=_limits_snapshot(limits),
        )
        objective_solver = build_solver(
            env=env, backend="python", objective=objective, horizon=len(U_warm),
        )
        X1, U1, c1, ok1 = objective_solver.solve_few_iters(
            env, None, x0, U_warm, max_iter=2, use_fast_lin=False,
        )
        assert np.all(np.isfinite(X1)) and np.all(np.isfinite(U1))
        assert np.all(np.isfinite(c1))
        assert ok1
        assert c1[-1] < c1[0] * 10.0 + 1.0  # 不发散

    def test_far_jt_path_replan(self) -> None:
        """远段重规划：k_hit > far_threshold 时走 JT 快路径（iters=0）。"""
        env = _planning_env()
        limits = _make_limits(env)
        config = _make_config()
        solver = build_solver(env=env, backend="python")
        request = _first_plan_request(env)
        from src.ilqt.tube_types import ReplanState

        state = ReplanState(is_first_plan=False)
        # k_hit_current 大 → 重规划得 k_hit≈88 > far_threshold=50 → JT 快路径
        request_far = dataclasses.replace(
            request, is_first_plan=False, step=10, k_hit_current=190,
        )
        result = do_replan(request_far, env, state, config, limits, solver)
        assert not result.ball_unreachable
        assert result.k_hit_new > config.far_threshold
        assert result.iters_plan == 0  # JT 快路径：未跑 iLQR 迭代
        assert result.U_mpc_full.shape[1] == env.NU
        assert np.all(np.isfinite(result.U_mpc_full))


class TestMPCControllerR1D:
    """MPCController 七维消费链：start/step/滚动 buffer/重规划触发。"""

    def test_start_step_buffer_and_replan(self) -> None:
        """start → step×N：u_cmd (7,) 有限，重规划触发，阶段合法。"""
        env = _planning_env()
        limits = _make_limits(env)
        # B-003：工作空间中心须为模型 FK/限位验证的可达目标
        # （生产中心数值以 configs/r1d_sim_left.yaml 为单源；此处用实际 FK 生成）
        config = _make_config(shoulder_pos=_reachable_workspace_center(env))
        mpc = MPCController(env, config, robot_limits=limits)

        task = _task()
        ball_pos = np.array(task.initial_ball_position, dtype=np.float64)
        ball_vel = np.array(task.initial_ball_velocity, dtype=np.float64)
        arm_state = env.get_arm_state()

        mpc.start(ball_pos, ball_vel, arm_state)
        assert mpc._solver.use_analytical is False  # noqa: SLF001 — env 注入生效

        phases: set[str] = set()
        replanned_count = 0
        n_steps = config.replan_interval * 2 + 2
        arm = arm_state.copy()
        for sc in range(n_steps):
            result = mpc.step(ball_pos, ball_vel, arm)
            assert isinstance(result, MPCStepResult)
            assert result.u_cmd.shape == (env.NU,)
            assert np.all(np.isfinite(result.u_cmd))
            phases.add(result.phase)
            if result.replanned:
                replanned_count += 1
            # 来球按物理推进（冻结球会在窗口收缩后被判不可达）
            ball_pos, ball_vel = _step_ball_analytic(ball_pos, ball_vel)
        assert replanned_count >= 1, "滚动窗口内应至少触发一次重规划"
        assert phases <= {"far", "mid", "near", "follow_through", "done"}
        mpc.stop()

    def test_follow_through_seven_dim(self) -> None:
        """随挥触发：k_hit 递减到 1 后进入 follow_through，u_cmd (7,) 有限。"""
        env = _planning_env()
        limits = _make_limits(env)
        # total_horizon 需覆盖来球到达（k_hit≈88 步），随挥由 planned 触发
        config = _make_config(
            # B-003：可达工作空间中心（task YAML 中心 IK 解超 wrist_pitch 限位）
            shoulder_pos=_reachable_workspace_center(env),
            follow_through_steps=4,
            total_horizon=100,
            follow_trigger="planned",
        )
        mpc = MPCController(env, config, robot_limits=limits)

        task = _task()
        ball_pos = np.array(task.initial_ball_position, dtype=np.float64)
        ball_vel = np.array(task.initial_ball_velocity, dtype=np.float64)
        arm_state = env.get_arm_state()

        mpc.start(ball_pos, ball_vel, arm_state)
        assert not mpc.ball_unreachable
        seen_follow = False
        result = None
        for _ in range(config.total_horizon + 6):
            result = mpc.step(ball_pos, ball_vel, arm_state)
            assert result.u_cmd.shape == (env.NU,)
            assert np.all(np.isfinite(result.u_cmd))
            if result.phase == "follow_through":
                seen_follow = True
                break
            # 来球按物理推进（冻结球会在窗口收缩后被判不可达）
            ball_pos, ball_vel = _step_ball_analytic(ball_pos, ball_vel)
        assert seen_follow, "应在 k_hit<=1 或 horizon 结束时触发随挥"
        mpc.stop()


class TestFollowThroughSevenDim:
    """PlannedFollowThrough 七维：位置模式 IK 校验 + 力矩模式控制界。"""

    def _position_env(self) -> ProfilePlanningEnv:
        """构建位置模式规划环境。"""
        env = _planning_env()
        params = env._parameters  # noqa: SLF001
        env.configure_actuator_mode(
            "position",
            np.array(params.kp, dtype=np.float64),
            np.array(params.kd, dtype=np.float64),
        )
        env.reset()
        return env

    def _ctx(
        self, env: ProfilePlanningEnv, k_hit: int = 1,
        robot_limits: object = None,
    ) -> FollowContext:
        arm = env.get_arm_state()
        return FollowContext(
            step_count=50, mpc_horizon=250, k_hit=k_hit,
            arm_state=arm,
            ball_pos=np.array([0.3, 0.3, 1.4]),
            d_follow=np.array([1.0, 0.0, 0.0]),
            v_hit_desired=np.array([1.2, 0.0, 0.0]),
            env=env,
            robot_limits=robot_limits,
        )

    def test_position_mode_control_within_bounds(self) -> None:
        """位置模式随挥：u=(7,) 且在 control_range（关节限位）内。"""
        env = self._position_env()
        limits = _make_limits(env)
        policy = PlannedFollowThrough(
            follow_through_steps=6, follow_trigger="planned",
            dt=env.dt, is_position_mode=True, NQ=env.NQ, NU=env.NU,
        )
        ctx = self._ctx(env, robot_limits=limits)
        assert policy.should_trigger(ctx) is True
        for step_in in range(3):
            u = policy.compute_control(ctx, step_in)
            assert u.shape == (env.NU,)
            cr = env.control_range
            assert np.all(u >= cr[:, 0] - 1e-9)
            assert np.all(u <= cr[:, 1] + 1e-9)

    def test_position_mode_ik_failure_falls_back_to_hold(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """IK 目标不可达：告警并回退 hold（不带坏指令继续）。"""
        env = self._position_env()
        limits = _make_limits(env)
        policy = PlannedFollowThrough(
            follow_through_steps=6, follow_trigger="planned",
            dt=env.dt, is_position_mode=True, NQ=env.NQ, NU=env.NU,
        )
        ctx = self._ctx(env, robot_limits=limits)
        policy.should_trigger(ctx)
        # 篡改触发位置到不可达远处 → p_des 随挥方向继续远离
        policy._p_ee_at_hit = np.array([10.0, 0.0, 1.5])  # noqa: SLF001
        with caplog.at_level("WARNING"):
            u = policy.compute_control(ctx, 1)
        assert np.allclose(u, ctx.arm_state[: env.NQ])  # hold 回退
        assert any("随挥 IK" in r.message for r in caplog.records)

    def test_torque_mode_control_finite(self) -> None:
        """力矩模式随挥：u=(7,) J^T PD，有限且在 ±torque_max 内。"""
        env = _planning_env()
        policy = PlannedFollowThrough(
            follow_through_steps=6, follow_trigger="planned",
            dt=env.dt, is_position_mode=False, NQ=env.NQ, NU=env.NU,
        )
        ctx = self._ctx(env)
        policy.should_trigger(ctx)
        u = policy.compute_control(ctx, 0)
        assert u.shape == (env.NU,)
        assert np.all(np.isfinite(u))
        cr = env.control_range
        assert np.all(u >= cr[:, 0] - 1e-9)
        assert np.all(u <= cr[:, 1] + 1e-9)


# ==============================================================================
# 6. 同序重排一致性
# ==============================================================================


class TestPermutationConsistency:
    """同序重排关节/执行器/参数后，输出物理意义一致。"""

    @staticmethod
    def _permuted_profile() -> RobotProfile:
        """按 _PERM 重排 active_joint_names/actuator_names 的 profile。"""
        prof = _profile()
        return dataclasses.replace(
            prof,
            active_joint_names=tuple(prof.active_joint_names[i] for i in _PERM),
            actuator_names=tuple(prof.actuator_names[i] for i in _PERM),
        )

    @staticmethod
    def _permuted_parameters() -> RobotRuntimeParameters:
        """按 _PERM 重排关节序参数（数值数组同序重排）。"""
        params = _parameters()
        perm = np.array(_PERM)

        def p(arr: object) -> object:
            if arr is None:
                return None
            arr_np = np.asarray(arr, dtype=np.float64)
            if arr_np.size == 0:
                return arr  # 空数组（如 held_q=[]）原样返回
            return arr_np[perm]  # type: ignore[index]

        return dataclasses.replace(
            params,
            joint_names=tuple(params.joint_names[i] for i in _PERM),
            init_q=p(params.init_q),
            held_q=p(params.held_q) if params.held_q is not None else params.held_q,
            kp=p(params.kp) if params.kp is not None else params.kp,
            kd=p(params.kd) if params.kd is not None else params.kd,
            qdot_max=p(params.qdot_max),
            qddot_max=p(params.qddot_max),
            torque_max=p(params.torque_max),
        )

    def test_binding_addresses_permuted(self) -> None:
        """重排后绑定地址按名称解析（B 第 k 行 = A 第 PERM[k] 关节）。"""
        env_a = _planning_env()
        bundle_b = load_robot_model(
            self._permuted_profile(), self._permuted_parameters(),
        )
        env_b = ProfilePlanningEnv(bundle_b)

        name_by_qpos_a = {}
        for k, jid in enumerate(env_a.binding.joint_ids):
            name_by_qpos_a[k] = env_a.model.joint(jid).name
        import mujoco  # 局部导入：仅重排测试需要按名反查

        for k in range(env_b.NQ):
            jid_b = env_b.binding.joint_ids[k]
            name_b = mujoco.mj_id2name(
                env_b.model, mujoco.mjtObj.mjOBJ_JOINT, jid_b
            )
            assert name_b == name_by_qpos_a[_PERM[k]]

    def test_jt_warm_start_permutation_invariant(self) -> None:
        """JT warm-start：U_B[:, PERM] ≈ U_A（物理意义一致）。"""
        env_a = _planning_env()
        env_b = ProfilePlanningEnv(
            load_robot_model(self._permuted_profile(), self._permuted_parameters())
        )
        p_hit = np.array(_task().workspace_center, dtype=np.float64)

        x0_a = env_a.get_arm_state()
        x0_b = x0_a.copy()
        perm = np.array(_PERM)
        x0_b[: env_a.NQ] = x0_a[: env_a.NQ][perm]
        x0_b[env_a.NQ :] = x0_a[env_a.NQ :][perm]

        U_a = compute_jacobian_init_control(env_a, x0_a, p_hit, horizon=6)
        U_b = compute_jacobian_init_control(env_b, x0_b, p_hit, horizon=6)

        # 方向：B 的第 k 列 = A 的第 PERM[k] 列 ⇒ U_A = U_B[:, argsort(PERM)]
        perm_inv = np.argsort(perm)
        assert U_a.shape == U_b.shape == (6, 7)
        assert np.allclose(U_a, U_b[:, perm_inv], atol=1e-9)

    def test_ilqr_one_iter_permutation_invariant(self) -> None:
        """1 次迭代 iLQR（FD 线性化）：控制序列按重排列反演一致。"""
        env_a = _planning_env()
        env_b = ProfilePlanningEnv(
            load_robot_model(self._permuted_profile(), self._permuted_parameters())
        )
        perm = np.array(_PERM)
        task = _task()
        p_hit = np.array(task.workspace_center, dtype=np.float64)

        def build_inputs(env: ProfilePlanningEnv) -> tuple:
            # get_arm_state() 已按各环境的关节序返回（env_b 重排后 init_q
            # 同步重排），无需再次置换
            x0 = env.get_arm_state()
            U_warm = compute_jacobian_init_control(env, x0, p_hit, horizon=4)
            limits = RobotLimits(
                q_lower=np.array(env._parameters.q_lower),  # noqa: SLF001
                q_upper=np.array(env._parameters.q_upper),  # noqa: SLF001
                qdot_max=np.full(7, 30.0),
                qddot_max=np.full(7, np.inf),
                u_min=-np.array(env._parameters.torque_max),  # noqa: SLF001
                u_max=np.array(env._parameters.torque_max),  # noqa: SLF001
            )
            # 两环境各自按自己的绑定关节序 prepare/context/build；目标实例与
            # 求解器均独占（本函数每次调用新构建）。原 n_des=None 的科学含义
            # 是法向贡献关闭：显式 normal_weight=0 + 合法三维法向向量。
            objective = _build_factory_objective(
                env,
                horizon=len(U_warm),
                k_hit=10,
                x_current=x0,
                p_hit=p_hit,
                p_schedule=p_hit,
                v_hit=np.array([1.0, 0.0, 0.0]),
                n_des=np.array([0.0, 0.0, 1.0]),
                normal_weight=0.0,
                limits=_limits_snapshot(limits),
            )
            solver = build_solver(
                env=env, backend="python", objective=objective,
                horizon=len(U_warm),
            )
            return x0, U_warm, objective, solver

        x0_a, u_a, _objective_a, solver_a = build_inputs(env_a)
        x0_b, u_b, _objective_b, solver_b = build_inputs(env_b)

        _, U_out_a, _, ok_a = solver_a.solve_few_iters(
            env_a, None, x0_a, u_a, max_iter=1, limits=None,
            use_fast_lin=True,
        )
        _, U_out_b, _, ok_b = solver_b.solve_few_iters(
            env_b, None, x0_b, u_b, max_iter=1, limits=None,
            use_fast_lin=True,
        )
        assert ok_a and ok_b
        assert np.allclose(U_out_a, U_out_b[:, np.argsort(perm)], atol=1e-6)


# ==============================================================================
# 7. async 决定：本阶段明确拒绝 R1D 异步
# ==============================================================================


class TestAsyncRejection:
    """R1D + async → 入口明确拒绝（不静默改同步）。"""

    def test_controller_rejects_async_on_bound_env(self) -> None:
        """MPCController（R1D + async_mode=True）→ ValueError（明确异步拒绝）。

        B-003：构造器先校验工作空间中心（mpc_controller.py 中 validate 先于
        async 分支），故必须先给模型 FK/限位验证的可达中心，才能命中“异步”
        拒绝路径，而不是工作空间校验错误。
        """
        env = _planning_env()
        config = _make_config(
            async_mode=True,
            shoulder_pos=_reachable_workspace_center(env),
        )
        with pytest.raises(ValueError, match="异步"):
            MPCController(env, config, robot_limits=_make_limits(env))

    def test_async_replanner_rejects_bound_env(self) -> None:
        """AsyncReplanner 直接构造（绑定环境）→ ValueError。"""
        from src.ilqt.robot_limits import RobotLimits as _RL
        from src.ilqt.solver import build_solver as _bs

        env = _planning_env()
        with pytest.raises(ValueError, match="绑定环境"):
            AsyncReplanner(
                env, do_replan, _make_config(), _RL(
                    q_lower=np.zeros(7), q_upper=np.zeros(7),
                    qdot_max=np.zeros(7), qddot_max=np.zeros(7),
                    u_min=np.zeros(7), u_max=np.zeros(7),
                ), _bs(env=env, backend="python"),
            )


# ==============================================================================
# 8. use_fast_lin=True + FD 后端回退分支补测（3.5 评审指针）
# ==============================================================================


class TestFastLinFDFallback:
    """FD 后端下 use_fast_lin 快捷路径回退完整 FD：结果一致。"""

    def test_fast_lin_equals_full_fd(self) -> None:
        """use_fast_lin=True 与 False 在 FD 后端下输出一致。"""
        env = _planning_env()
        task = _task()
        p_hit = np.array(task.workspace_center, dtype=np.float64)
        x0 = env.get_arm_state()
        U_warm = compute_jacobian_init_control(env, x0, p_hit, horizon=4)

        limits = RobotLimits(
            q_lower=np.zeros(7) - 10.0, q_upper=np.zeros(7) + 10.0,
            qdot_max=np.full(7, 100.0), qddot_max=np.full(7, np.inf),
            u_min=-np.full(7, 1e6), u_max=np.full(7, 1e6),
        )
        def make_objective() -> PlanningObjective:
            """构造独立的短求解目标（fast/full 各一份，不共享可写缓冲）。

            所有权说明：目标工厂每次调用返回独占 ``PlanningObjective``，
            其局部/终端项与控制差分权重都由本次目标实例拥有；
            ``solve_few_iters`` 只消费该目标，不会把 Δu 记忆写回共享 cost
            对象。因此两次真实 solve 比较的确实是求解路径本身；这里保留
            两次独立构建与两次真实求解，不把结果缓存成一次求解的别名。
            """
            return _build_factory_objective(
                env,
                horizon=len(U_warm),
                k_hit=10,
                x_current=x0,
                p_hit=p_hit,
                p_schedule=p_hit,
                v_hit=np.array([1.0, 0.0, 0.0]),
                n_des=np.array([0.0, 0.0, 1.0]),  # 原 n_des=None：法向关闭
                normal_weight=0.0,
                limits=_limits_snapshot(limits),
            )

        def make_solver() -> ILQTSolver:
            """每个目标实例独立构建求解器（不共享可写缓冲）。"""
            return build_solver(
                env=env, backend="python", objective=make_objective(),
                horizon=len(U_warm),
            )

        solver_fast = make_solver()
        solver_full = make_solver()
        assert solver_fast.use_analytical is False
        assert solver_full.use_analytical is False

        X_fast, U_fast, c_fast, ok_fast = solver_fast.solve_few_iters(
            env, None, x0, U_warm.copy(), max_iter=1, use_fast_lin=True,
        )
        X_full, U_full, c_full, ok_full = solver_full.solve_few_iters(
            env, None, x0, U_warm.copy(), max_iter=1, use_fast_lin=False,
        )
        assert ok_fast and ok_full
        assert np.allclose(X_fast, X_full, atol=1e-12)
        assert np.allclose(U_fast, U_full, atol=1e-12)
        assert np.allclose(c_fast, c_full, atol=1e-9)


# ==============================================================================
# 9. cost_config 透传（replan_core._resolve_cost_bases 终端基底与剩余键）
# ==============================================================================


class TestCostConfigPassthrough:
    """cost_config 键提取与透传（Q_p/Q_v 进调度基底，其余透传工厂）。"""

    def test_resolve_cost_bases_with_task_config(self) -> None:
        """R1D：Q_p/Q_v 从 cost_config 提取为基底，其余键透传。"""
        cost_cfg = {
            "Q_p": 2000.0, "Q_v": 100.0, "R": 1.0e-2,
            "tube": {"window_half_ms": 50.0},
        }
        config = _make_config(cost_config=cost_cfg)
        q_p_mat, q_v_mat, overrides = _resolve_cost_bases(config, 8.0, 120.0)

        # 终端基准 = cost_config Q_p/Q_v × 调度 scale
        assert np.allclose(q_p_mat, 8.0 * 2000.0 * np.eye(3))
        assert np.allclose(q_v_mat, 120.0 * 100.0 * np.eye(3))
        # Q_p/Q_v 已从透传字典提取（避免与 Q_p_mat 双源）
        assert overrides is not None
        assert "Q_p" not in overrides and "Q_v" not in overrides
        assert overrides.get("R") == 1.0e-2
        assert "tube" in overrides

    def test_resolve_cost_bases_yaml_task_config(self) -> None:
        """真实 task YAML cost_config（Q_p/Q_v/tube）：提取后仅剩 tube。"""
        config = _make_config()  # cost_config=dict(task.cost_config)
        _, _, overrides = _resolve_cost_bases(config, 8.0, 120.0)
        assert overrides is not None
        assert set(overrides) == {"tube"}

    def test_resolve_cost_bases_rm65_default(self) -> None:
        """RM65（cost_config=None）：走 Q_p_base 调度，透传 None。"""
        config = MPCConfig(
            Q_p_base=np.array([1e5, 1e5, 1e5]), Q_v_base=None,
        )
        q_p_mat, q_v_mat, overrides = _resolve_cost_bases(config, 5.0, 3.0)
        assert np.allclose(q_p_mat, 5.0 * np.diag(np.array([1e5, 1e5, 1e5])))
        assert np.allclose(q_v_mat, 3.0 * np.eye(3))  # Q_v_base=None → I₃
        assert overrides is None

    def test_replan_accepts_task_cost_config(self) -> None:
        """do_replan 全链消费 task cost_config（含 tube 子字典）不报错。"""
        env = _planning_env()
        limits = _make_limits(env)
        config = _make_config()
        solver = build_solver(env=env, backend="python")
        request = _first_plan_request(env)
        from src.ilqt.tube_types import ReplanState

        state = ReplanState(is_first_plan=True)
        result = do_replan(request, env, state, config, limits, solver)
        assert not result.ball_unreachable
        assert np.all(np.isfinite(result.U_mpc_full))

    def test_r_decay_base_uses_effective_r(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R 退火基底 = cost_config 覆盖后的有效 R（审查 P2 组合测试）。

        cost_config.R=7、config.R=1e-4 且 use_r_decay 时，退火调度须以
        7 为基底——修复前以 config.R 为基底，七维全一控制代价 0.00035
        （正确值 24.5），机器人专属 R 被退火调度静默覆盖。
        """
        from src.ilqt import mpc_helpers
        from src.ilqt.tube_types import ReplanState

        env = _planning_env()
        limits = _make_limits(env)
        task_cfg = dict(_task().cost_config)
        task_cfg["R"] = 7.0
        config = _make_config(
            cost_config=task_cfg, use_r_decay=True, R=1.0e-4,
        )
        solver = build_solver(env=env, backend="python")
        request = _first_plan_request(env)

        captured: dict[str, float] = {}
        real = mpc_helpers.compute_r_schedule

        def _spy(steps_remaining: int, base_R: float, **kwargs: object):
            captured.setdefault("base_R", float(base_R))
            return real(steps_remaining, base_R, **kwargs)

        # R 退火已移入目标构建期（工厂惰性 import 本模块函数）。
        monkeypatch.setattr(mpc_helpers, "compute_r_schedule", _spy)
        result = do_replan(request, env, ReplanState(is_first_plan=True),
                           config, limits, solver)
        assert not result.ball_unreachable
        assert captured.get("base_R") == 7.0, (
            "R 退火基底应为 cost_config.R（有效 R），"
            f"实际 {captured.get('base_R')}"
        )

    def test_r_decay_base_falls_back_to_config_r(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RM65（cost_config=None）退火基底仍为 config.R（回归锁定）。"""
        from src.ilqt import mpc_helpers
        from src.ilqt.tube_types import ReplanState

        env = _planning_env()
        limits = _make_limits(env)
        config = _make_config(cost_config=None, use_r_decay=True, R=1.0e-4)
        solver = build_solver(env=env, backend="python")
        request = _first_plan_request(env)

        captured: dict[str, float] = {}
        real = mpc_helpers.compute_r_schedule

        def _spy(steps_remaining: int, base_R: float, **kwargs: object):
            captured.setdefault("base_R", float(base_R))
            return real(steps_remaining, base_R, **kwargs)

        monkeypatch.setattr(mpc_helpers, "compute_r_schedule", _spy)
        result = do_replan(request, env, ReplanState(is_first_plan=True),
                           config, limits, solver)
        assert not result.ball_unreachable
        assert captured.get("base_R") == pytest.approx(1.0e-4)
