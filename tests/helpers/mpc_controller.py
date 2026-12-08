"""MPCController 正常构造测试辅助。

多个测试文件共用同一套“真实规划环境 + 真实 MPCConfig/RobotLimits +
正常 :class:`MPCController` 构造”的测试台。本模块只组织构造输入与场景
入口：

- 不复制控制器私有默认字段表，不提供任意字段注入器；
- 不持有共享可变环境；环境/控制器由调用方持有并负责 ``stop``/释放；
- 受控 ``do_replan`` 只替换昂贵求解边界，候选接纳、投影与安全检查仍走
  生产路径。

普通状态测试应从 :func:`make_ordinary_mpc`（正常 ``start`` + 真实安装）
开始；timed 测试用 :func:`make_timed_mpc` 或
:func:`configure_timed`/:func:`begin_timed`/:func:`activate_timed`/
:func:`accept_timed` 原语组合。R1D 7/7 用例用
:func:`prepare_r1d_right_world` + :func:`make_r1d_right_mpc`（生产
``EpisodeWorld`` 与 ``_build_mpc_config`` 装配，不复制配置字段表）。
"""

from __future__ import annotations

import argparse
import copy
from typing import Any, Literal

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanResult
from src.ilqt.mpc_controller import MPCConfig, MPCController
from src.ilqt.plan_timing import PlanTiming, TimingExperimentSpec
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.strategy_config import StrategyConfig
from src.real.config import RealRobotConfig
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_robot_limits,
)

#: RM65 位置模式测试使用的真机参数配置（与既有测试同一来源）。
REAL_ROBOT_CONFIG = RealRobotConfig()
#: 测试用球初位（RM65/R1D 公共场景）。
BALL_POS = np.array([0.0, -1.5, 1.8])
#: 测试用球初速（RM65/R1D 公共场景）。
BALL_VEL = np.array([0.0, 2.0, 1.0])

#: R1D 右臂 V12 配置相对路径（与既有 R1D 测试同一入口）。
R1D_RIGHT_PROFILE = "configs/robots/r1d_right.yaml"
_R1D_RESOLVE_FLAGS = frozenset({"--robot-config", "--seed", "--no-plot"})


def build_rm65_env() -> PlanningEnv:
    """构建位置模式 :class:`PlanningEnv`（左臂维持零位）。

    Returns:
        已完成执行器模式、前馈与初态配置的 RM65 规划环境。
    """
    env = PlanningEnv(dt=DT)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left
    env.update_kinematics()
    return env


def build_mpc_config(**overrides: Any) -> MPCConfig:
    """构建测试用 :class:`MPCConfig`（短 horizon 加速测试）。

    Args:
        **overrides: 覆盖默认测试字段（仅配置值，不涉及控制器私有状态）。

    Returns:
        测试配置对象；调用方可在构造控制器前继续修改。
    """
    values: dict[str, Any] = {
        "is_position_mode": True,
        "dt": DT,
        "total_horizon": 200,
        "fixed_horizon": 60,
        "replan_interval": 20,
        "max_iter_per_plan": 3,
        "first_plan_iters": 5,
        "near_plan_iters": 2,
        "near_threshold": 80,
    }
    values.update(overrides)
    return MPCConfig(**values)


def build_rm65_limits(
    env: PlanningEnv, robot_config: RealRobotConfig | None = None
) -> RobotLimits:
    """从真机参数与执行器限位构建测试 ``RobotLimits``。

    Args:
        env: 规划环境（读取执行器控制范围）。
        robot_config: 真机参数；缺省使用 :data:`REAL_ROBOT_CONFIG`。

    Returns:
        与生产 ``build_robot_limits`` 同一实现的限位对象。
    """
    config = REAL_ROBOT_CONFIG if robot_config is None else robot_config
    return build_robot_limits(env, config)


def make_mpc(
    env: Any,
    config: MPCConfig,
    *,
    robot_limits: RobotLimits | None = None,
    strategies: StrategyConfig | None = None,
    planning_env_factory: Any | None = None,
    objective_factory: Any | None = None,
    objective_inputs: Any | None = None,
    objective_evidence: Any | None = None,
    execution_candidate_validator: Any | None = None,
    execution_candidate_initializer: Any | None = None,
    execution_safety_factory: Any | None = None,
) -> MPCController:
    """正常构造 :class:`MPCController`（构造后才能启动/激活）。

    Args:
        env: 规划环境（RM65 ``PlanningEnv`` 或 R1D 绑定环境）。
        config: 测试配置；构造时控制器会深拷贝。
        robot_limits: 显式限位；缺省按 RM65 真机参数构建。
        strategies: 策略注入容器；None 使用配置驱动默认实现。
        planning_env_factory: 异步 worker 环境工厂；None 时不构造 replanner。
        objective_factory: 目标工厂；None 表示无目标外壳。
        objective_inputs: 目标冻结输入；None 表示无。
        objective_evidence: 证据记录器；None 表示不记录。
        execution_candidate_validator: 执行层候选校验器。
        execution_candidate_initializer: 执行层候选初始化器。
        execution_safety_factory: worker 专属执行安全上下文工厂。

    Returns:
        正常构造、尚未 start/activate 的控制器。
    """
    limits = build_rm65_limits(env) if robot_limits is None else robot_limits
    return MPCController(
        env,
        config,
        robot_limits=limits,
        strategies=strategies,
        planning_env_factory=planning_env_factory,
        objective_factory=objective_factory,
        objective_inputs=objective_inputs,
        objective_evidence=objective_evidence,
        execution_candidate_validator=execution_candidate_validator,
        execution_candidate_initializer=execution_candidate_initializer,
        execution_safety_factory=execution_safety_factory,
    )


def install_controlled_replan(
    monkeypatch: pytest.MonkeyPatch,
    plan: PlanResult | list[PlanResult],
    *,
    submitted: list[int] | None = None,
) -> None:
    """用受控 ``PlanResult`` 队列替换 ``do_replan``，可选记录提交的物理步。

    传入单个 ``PlanResult`` 时每次都返回同一计划（旧节点语义）；传入列表时
    按序消费、队尾重复，用于构造“边界 k 可见新候选”等跨计划场景。被替换的
    只有昂贵求解边界；候选接纳/投影/安全仍由生产代码执行。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        plan: 受控计划或计划队列。
        submitted: 可选列表，按调用顺序记录请求物理步。
    """
    queue = [plan] if isinstance(plan, PlanResult) else list(plan)
    assert queue, "受控规划结果队列不得为空"

    def fake_do_replan(
        request: Any,
        env_plan: Any,
        state: Any,
        cfg: Any,
        robot_limits: Any,
        solver: Any,
        **objective_injection: Any,
    ) -> PlanResult:
        del env_plan, state, cfg, robot_limits, solver, objective_injection
        if submitted is not None:
            submitted.append(int(request.step))
        result = copy.deepcopy(queue[0] if len(queue) == 1 else queue.pop(0))
        result.request_step = int(request.step)
        return result

    monkeypatch.setattr("src.ilqt.mpc_controller.do_replan", fake_do_replan)


def make_ordinary_mpc(
    monkeypatch: pytest.MonkeyPatch,
    plan: PlanResult,
    *,
    replan_interval: int = 200,
    submitted: list[int] | None = None,
    config: MPCConfig | None = None,
    no_follow_through: bool = True,
    strategies: StrategyConfig | None = None,
    objective_evidence: Any | None = None,
) -> tuple[MPCController, np.ndarray]:
    """构造并 ``start`` 真实 MPC（可选禁用/记录周期重规划）。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        plan: 受控首计划结果。
        replan_interval: 周期重规划间隔；默认 200 使得测试内不触发重规划。
        submitted: 可选列表，记录周期重规划提交的物理步。
        config: 显式测试配置；None 使用 :func:`build_mpc_config`。
        no_follow_through: 是否禁用随挥（默认 True，保持旧节点语义）。
        strategies: 策略注入容器。
        objective_evidence: 证据记录器。

    Returns:
        ``(已 start 的控制器, 臂状态)``；调用方负责 ``stop``。
    """
    env = build_rm65_env()
    mpc_config = build_mpc_config() if config is None else config
    mpc_config.replan_interval = int(replan_interval)
    mpc_config.no_follow_through = bool(no_follow_through)
    install_controlled_replan(monkeypatch, plan, submitted=submitted)
    controller = make_mpc(
        env,
        mpc_config,
        strategies=strategies,
        objective_evidence=objective_evidence,
    )
    arm_state = env.get_arm_state()
    controller.start(BALL_POS, BALL_VEL, arm_state)
    return controller, arm_state


def configure_timed(
    controller: MPCController,
    *,
    delays: tuple[float, ...] = (0.0,),
    exhaustion_policy: Literal["jt", "stop"] = "jt",
) -> None:
    """配置显式 timing 模式（不激活、不安装首计划）。

    Args:
        controller: 正常构造的控制器。
        delays: 周期重规划虚拟延迟序列。
        exhaustion_policy: 预算耗尽的停止策略。
    """
    controller.configure_timed_mode(
        TimingExperimentSpec(
            prepare_wait_s=None,
            first_response_delay_s=0.0,
            replan_delay_cycle_s=tuple(delays),
            exhaustion_policy=exhaustion_policy,
        )
    )


def begin_timed(
    controller: MPCController,
    ball_pos: np.ndarray,
    ball_vel: np.ndarray,
    arm_state: np.ndarray,
) -> Any:
    """完成 timed 回合的延迟首响应起点（只初始化并交付首请求）。

    Args:
        controller: 已 :func:`configure_timed` 的控制器。
        ball_pos: 观测球位。
        ball_vel: 观测球速。
        arm_state: 当前臂状态 ``[q, qdot]``。

    Returns:
        生产代码构造的首请求对象。
    """
    return controller.begin_deferred_start(ball_pos, ball_vel, arm_state)


def activate_timed(
    controller: MPCController,
    release_runtime_s: float = 0.0,
    *,
    main_cutoff_step: int | None = None,
) -> None:
    """在虚拟发球时刻激活 timed 服务。

    Args:
        controller: 已 :func:`begin_timed` 的控制器。
        release_runtime_s: 发球虚拟时刻（秒）。
        main_cutoff_step: 主控制截止物理步；None 按控制器 horizon。
    """
    controller.activate_timed_serving(
        release_runtime_s, main_cutoff_step=main_cutoff_step
    )


def accept_timed(
    controller: MPCController,
    result: PlanResult,
    *,
    physical_step: int = 0,
    host_runtime_s: float | None = None,
) -> str:
    """经生产路径接纳 timed 结果（含重复/代际/窗口/投影与真实安装）。

    Args:
        controller: 已激活的 timed 控制器。
        result: 待接纳计划结果（须自带 ``timing``）。
        physical_step: 接纳发生的绝对物理步。
        host_runtime_s: 可选宿主运行时时刻。

    Returns:
        生产接纳状态字符串（如 ``applied``/``ignored``/``rejected``）。
    """
    return controller.accept_timed_result(
        result, physical_step=physical_step, host_runtime_s=host_runtime_s
    )


def make_timed_mpc(
    monkeypatch: pytest.MonkeyPatch,
    plan: PlanResult,
    *,
    replan_interval: int = 20,
    delays: tuple[float, ...] = (0.0,),
    submitted: list[int] | None = None,
    exhaustion_policy: Literal["jt", "stop"] = "jt",
    no_follow_through: bool = True,
    strategies: StrategyConfig | None = None,
    main_cutoff_step: int | None = None,
    replan_plans: list[PlanResult] | None = None,
    config: MPCConfig | None = None,
) -> tuple[MPCController, np.ndarray]:
    """构造已接纳受控首结果（origin_step=0）的真实 timed MPC。

    默认参数保持旧节点语义（jt 耗尽策略、禁用随挥）；可选参数用于缺拍/
    耗尽/同边界候选/随挥触发验收。``replan_plans`` 指定后续提交返回的计划
    队列（缺省时与首计划相同）；``main_cutoff_step`` 传给发球激活，缺省按
    ``total_horizon``。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        plan: 受控首计划结果。
        replan_interval: 周期重规划间隔。
        delays: 周期重规划虚拟延迟序列。
        submitted: 可选列表，记录周期重规划提交的物理步。
        exhaustion_policy: 预算耗尽停止策略。
        no_follow_through: 是否禁用随挥（默认 True）。
        strategies: 策略注入容器。
        main_cutoff_step: 主控制截止物理步；None 按 horizon。
        replan_plans: 后续重规划返回的计划队列；None 复用首计划。
        config: 显式测试配置；None 使用 :func:`build_mpc_config`。

    Returns:
        ``(已接纳首计划的控制器, 臂状态)``；调用方负责 ``stop``。
    """
    env = build_rm65_env()
    mpc_config = build_mpc_config() if config is None else config
    mpc_config.replan_interval = int(replan_interval)
    mpc_config.no_follow_through = bool(no_follow_through)
    install_controlled_replan(
        monkeypatch,
        plan if replan_plans is None else replan_plans,
        submitted=submitted,
    )
    controller = make_mpc(env, mpc_config, strategies=strategies)
    arm_state = env.get_arm_state()
    configure_timed(
        controller, delays=delays, exhaustion_policy=exhaustion_policy
    )
    begin_timed(controller, BALL_POS, BALL_VEL, arm_state)
    activate_timed(controller, 0.0, main_cutoff_step=main_cutoff_step)
    accepted = copy.deepcopy(plan)
    accepted.timing = PlanTiming(
        request_id=0,
        submitted_runtime_s=0.0,
        ready_runtime_s=0.0,
        origin_step=0,
    )
    assert accept_timed(controller, accepted, physical_step=0) == "applied"
    return controller, arm_state


def resolve_r1d_right_config() -> Any:
    """解析 R1D 右臂 V12 配置（与既有 R1D 测试同一入口与 seed）。

    Returns:
        ``ResolvedV12Config``。
    """
    from src.sim.v12_config import resolve_v12_config

    return resolve_v12_config(
        argparse.Namespace(
            robot_config=R1D_RIGHT_PROFILE,
            seed=42,
            no_plot=True,
        ),
        _R1D_RESOLVE_FLAGS,
    )


def prepare_r1d_right_world(config: Any | None = None) -> Any:
    """构建真实 R1D 右臂 World 事实（模型只读加载，不计算目标）。

    Args:
        config: 可选的已解析配置；None 时调用 :func:`resolve_r1d_right_config`。

    Returns:
        生产准备阶段返回的 ``EpisodeWorld``（含 planning/limits/bundle 等）。
    """
    from src.sim.episode.preparation import prepare_episode_world

    resolved = resolve_r1d_right_config() if config is None else config
    return prepare_episode_world(resolved)


def build_r1d_right_mpc_config(
    world: Any,
    *,
    total_horizon: int = 100,
    replan_interval: int = 5,
    near_threshold: int = 80,
) -> MPCConfig:
    """用生产 ``_build_mpc_config`` 从 R1D World 装配测试配置。

    生产装配负责肩点/工作空间/球拍/目标外壳映射；本函数只覆盖测试场景的
    horizon 与重规划周期，不复制配置字段表。

    Args:
        world: :func:`prepare_r1d_right_world` 返回的 World。
        total_horizon: 测试用控制总步数。
        replan_interval: 测试用重规划间隔。
        near_threshold: 阶段切换近阈值（生产组装参数）。

    Returns:
        R1D 7/7 的 :class:`MPCConfig`。
    """
    from src.sim.episode.assembly import _build_mpc_config

    config = _build_mpc_config(
        world.config,
        near_threshold=int(near_threshold),
        shoulder_pos=np.asarray(world.shoulder_pos, dtype=np.float64).copy(),
        workspace_center=world.workspace_center,
        workspace_radius=float(world.workspace_radius),
        tube_cfg=world.tube_cfg,
        async_mode=False,
        joint_names=tuple(world.bundle.joint_names),
        objective_spec=getattr(world.config, "objective_spec", None),
    )
    config.total_horizon = int(total_horizon)
    config.replan_interval = int(replan_interval)
    return config


def make_r1d_right_mpc(
    world: Any,
    *,
    total_horizon: int = 100,
    replan_interval: int = 5,
    near_threshold: int = 80,
    strategies: StrategyConfig | None = None,
    objective_evidence: Any | None = None,
) -> tuple[MPCController, MPCConfig]:
    """正常构造 R1D 右臂 7/7 :class:`MPCController`。

    Args:
        world: :func:`prepare_r1d_right_world` 返回的 World。
        total_horizon: 测试用控制总步数。
        replan_interval: 测试用重规划间隔。
        near_threshold: 阶段切换近阈值。
        strategies: 策略注入容器。
        objective_evidence: 证据记录器。

    Returns:
        ``(正常构造的控制器, 使用中的 MPCConfig)``；调用方负责 ``stop``。
    """
    config = build_r1d_right_mpc_config(
        world,
        total_horizon=total_horizon,
        replan_interval=replan_interval,
        near_threshold=near_threshold,
    )
    controller = MPCController(
        world.planning,
        config,
        robot_limits=world.limits,
        strategies=strategies,
        objective_evidence=objective_evidence,
    )
    return controller, config
