"""MPCController 规划模块测试。

从 V11 main() 提取的完整规划逻辑的端到端验证。
复用 runner_factory 工厂函数构建 PlanningEnv + MPCConfig + 球数据。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanResult
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCConfig, MPCController, MPCStepResult
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.strategies.follow_through import FollowContext, PlannedFollowThrough
from src.real.config import RealRobotConfig
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_robot_limits,
)

_CFG = RealRobotConfig()


def _build_env() -> PlanningEnv:
    """构建位置模式 PlanningEnv（左臂维持零位）。"""
    env = PlanningEnv(dt=DT)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left
    env.update_kinematics()
    return env


def _build_config() -> MPCConfig:
    """构建测试用 MPCConfig（短 horizon 加速测试）。"""
    return MPCConfig(
        is_position_mode=True,
        dt=DT,
        total_horizon=200,
        fixed_horizon=60,
        replan_interval=20,
        max_iter_per_plan=3,
        first_plan_iters=5,
        near_plan_iters=2,
        near_threshold=80,
    )


class TestMPCControllerSmoke:
    """轮 1：start → step 烟雾测试。"""

    def test_mpc_start_step_basic(self) -> None:
        """start + step × 1 返回 MPCStepResult，不崩溃。"""
        env = _build_env()
        config = _build_config()
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

        ball_pos = np.array([0.0, -1.5, 1.8])
        ball_vel = np.array([0.0, 2.0, 1.0])
        arm_state = env.get_arm_state()

        mpc.start(ball_pos, ball_vel, arm_state)
        result = mpc.step(ball_pos, ball_vel, arm_state)

        assert isinstance(result, MPCStepResult)
        assert result.u_cmd.shape == (6,)
        assert result.phase in ("far", "mid", "near", "follow_through", "done")
        mpc.stop()


class TestMPCControllerReachable:
    """轮 2：可达球 → k_hit > 0, u_cmd 非零。"""

    def test_mpc_reachable_ball(self) -> None:
        """可达球应有 k_hit > 0 且 u_cmd 非零。"""
        env = _build_env()
        config = _build_config()
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

        ball_pos = np.array([0.0, -1.5, 1.8])
        ball_vel = np.array([0.0, 2.0, 1.0])
        arm_state = env.get_arm_state()

        mpc.start(ball_pos, ball_vel, arm_state)
        result = mpc.step(ball_pos, ball_vel, arm_state)

        assert result.k_hit > 0, "可达球应有 k_hit > 0"
        assert np.any(np.abs(result.u_cmd) > 1e-6), "u_cmd 不应全零"
        mpc.stop()


class TestMPCControllerFollowThrough:
    """轮 3：step_count > total_horizon → phase='follow_through'。"""

    def test_mpc_follow_through(self) -> None:
        """step_count 超过 mpc_horizon → 触发随挥。"""
        env = _build_env()
        config = _build_config()
        config.follow_through_steps = 5  # 启用随挥
        config.total_horizon = 15  # 短 horizon 加速测试
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

        # 用接近工作空间的球（确保短 horizon 内可达）
        ball_pos = np.array([0.0, -0.6, 1.4])
        ball_vel = np.array([0.0, 0.5, 0.0])
        arm_state = env.get_arm_state()

        mpc.start(ball_pos, ball_vel, arm_state)
        # 执行超过 total_horizon 步
        for _ in range(config.total_horizon + 1):
            result = mpc.step(ball_pos, ball_vel, arm_state)
            if result.phase == "follow_through":
                break
        assert result.phase == "follow_through"
        mpc.stop()


class TestMPCControllerUnreachable:
    """轮 4：远球 → ball_unreachable=True 或 done=True。"""

    def test_mpc_unreachable(self) -> None:
        """球在 [10,10,10]（远离工作空间）→ 不可达。"""
        env = _build_env()
        config = _build_config()
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

        ball_far = np.array([10.0, 10.0, 10.0])
        ball_vel_zero = np.array([0.0, 0.0, 0.0])
        arm_state = env.get_arm_state()

        mpc.start(ball_far, ball_vel_zero, arm_state)
        # start 可能就标记不可达
        if not mpc.done:
            result = mpc.step(ball_far, ball_vel_zero, arm_state)
            assert result.ball_unreachable or mpc.done
        else:
            assert mpc.done
        mpc.stop()


class TestDependencyDirection:
    """轮 5：依赖方向修复 — build_solver 迁入 src.ilqt.solver，robot_limits 必传。"""

    def test_build_solver_importable_from_ilqt(self) -> None:
        """build_solver 可从 src.ilqt.solver 导入（移出 runner_factory）。"""
        from src.ilqt.solver import build_solver

        solver = build_solver()
        assert solver is not None

    def test_robot_limits_injected(self) -> None:
        """MPCController 接受并使用注入的 robot_limits（Minor #4）。"""
        env = _build_env()
        config = _build_config()
        custom_rl = build_robot_limits(env, _CFG)
        mpc = MPCController(env, config, robot_limits=custom_rl)
        assert mpc._robot_limits is custom_rl
        mpc.stop()

    def test_no_src_real_imports_in_mpc_controller(self) -> None:
        """src.ilqt.mpc_controller 不应导入 src.real（依赖方向）。"""
        import ast
        from pathlib import Path

        source = Path("src/ilqt/mpc_controller.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("src.real"):
                    violations.append(node.module)
        assert not violations, f"发现 src.real 导入: {violations}"


# ────────────────────────────────────────────────────────────────────────
# E2a/S1 新增：E2a 修复来自编排层主段预算，而非控制器/策略实现改写
# ────────────────────────────────────────────────────────────────────────


class _StaticPerception:
    """EpisodeRunner 感知替换：始终返回固定球状态。"""

    def __init__(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> None:
        self._ball_pos = ball_pos
        self._ball_vel = ball_vel

    def reset(self) -> None:
        """无内部状态，空操作。"""

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """返回固定球状态。"""
        return self._ball_pos.copy(), self._ball_vel.copy()


class _RecordingExecutor:
    """EpisodeRunner 执行组件替换：记录 execute 指令。"""

    def __init__(self, arm_state: np.ndarray) -> None:
        self._arm_state = arm_state
        self.executed: list[np.ndarray] = []

    def get_arm_state(self) -> np.ndarray:
        """返回固定臂状态。"""
        return self._arm_state.copy()

    def execute(self, u_cmd: np.ndarray) -> None:
        """记录本步执行指令。"""
        self.executed.append(np.asarray(u_cmd, dtype=np.float64).copy())

    def get_metrics(self) -> dict[str, object]:
        """返回替身指标（供 Runner 合并 metrics）。"""
        return {"fake_executor": True}


class _RecordingSafety:
    """EpisodeRunner 安全组件替换：记录 filter 调用并原样放行。"""

    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """记录本步安全滤波输入并放行。"""
        self.calls.append(np.asarray(u_cmd, dtype=np.float64).copy())
        return u_cmd, True


def _reachable_plan(buffer_len: int, nu: int = 6) -> PlanResult:
    """构造一次确定性的“可达”规划结果。

    ``k_hit_new=10`` 小于 HybridRefiner 的 locked 阈值（60），refine 直接锁定，
    避免真实 IK/规划计算，只审计控制器编排行为。
    """
    return PlanResult(
        U_buffer=np.zeros((buffer_len, nu), dtype=np.float64),
        k_hit_new=10,
        p_hit_new=np.array([0.0, -0.4, 1.2]),
        n_des_new=np.array([0.0, 1.0, 0.0]),
        nu=nu,
    )


def test_real_mpc_fallback_after_disabled_follow_through_horizon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """禁用随挥 + horizon=3：规划时域结束后 step 仍走非 done 的 fallback。

    E2a 修复只改编排层主段预算（Runner 的 max_steps），不改 MPC 控制器：
    控制器在 ``_mpc_horizon`` 之后依旧按旧规则消费 buffer 耗尽 fallback，
    不会自行结束；因此评价模式必须把主段预算截回准备预算，而不是扩大到
    协议总步数（否则会一直 fallback 到总预算耗尽）。
    """
    env = _build_env()
    config = MPCConfig(
        is_position_mode=True,
        dt=DT,
        total_horizon=3,
        fixed_horizon=3,
        replan_interval=100,
        max_iter_per_plan=2,
        first_plan_iters=2,
        near_plan_iters=1,
        near_threshold=80,
        follow_through_steps=0,
    )
    plan_first_flags: list[bool] = []

    def fake_do_replan(
        request: object,
        env_plan: object,
        state: object,
        cfg: object,
        robot_limits: object,
        solver: object,
    ) -> PlanResult:
        plan_first_flags.append(bool(getattr(request, "is_first_plan", False)))
        return _reachable_plan(buffer_len=int(config.total_horizon))

    monkeypatch.setattr("src.ilqt.mpc_controller.do_replan", fake_do_replan)
    mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

    ball_pos = np.array([0.0, -1.5, 1.8])
    ball_vel = np.array([0.0, 2.0, 1.0])
    arm_state = env.get_arm_state()
    mpc.start(ball_pos, ball_vel, arm_state)
    assert mpc.done is False

    # 前 3 步消费 U_buffer；第 4 次调用时 sc 已达 horizon，buffer 也已耗尽。
    results = [mpc.step(ball_pos, ball_vel, arm_state) for _ in range(4)]
    for result in results[:3]:
        assert result.phase in ("far", "mid", "near")
        assert mpc.done is False
    fallback = results[3]
    assert fallback.replanned is False
    assert fallback.u_cmd.shape == (6,)
    assert fallback.phase in ("far", "mid", "near")
    assert mpc.done is False

    # 继续调用仍不会自行 done：主段何时结束由 Runner 预算决定。
    extra = mpc.step(ball_pos, ball_vel, arm_state)
    assert extra.phase in ("far", "mid", "near")
    assert mpc.done is False
    assert plan_first_flags == [True, False]  # 首次规划 + sc=0 同步重规划
    mpc.stop()


def test_planned_follow_through_80_boundary() -> None:
    """配置 follow_through_steps=80：is_done 使用严格 >（80 未结束，81 结束）。"""
    policy = PlannedFollowThrough(
        follow_through_steps=80,
        follow_trigger="planned",
        dt=DT,
        is_position_mode=True,
        NQ=6,
        NU=6,
    )
    ctx = FollowContext(
        step_count=0,
        mpc_horizon=200,
        k_hit=200,
        arm_state=np.zeros(12),
        ball_pos=np.zeros(3),
        d_follow=np.array([0.0, 1.0, 0.0]),
        v_hit_desired=np.zeros(3),
        env=None,
    )
    assert policy.is_done(80, ctx) is False
    assert policy.is_done(81, ctx) is True


def test_budget_capacity_for_follow_through_trigger_timing() -> None:
    """horizon+80 主预算能容纳的随挥输出索引随触发时刻不同（既有事实）。

    预算口径见 ``preparation.py``：``total_steps = total_horizon +
    follow_through_steps``；Runner 循环只执行 ``step_count = 0 .. budget-1``。
    因此最后一个主段步是 ``budget-1``，随挥输出索引上限 =
    ``budget - 1 - 随挥起始步``：
    - 直到 horizon 才强制触发：起点 = horizon，最多容纳索引 0..79；
    - planned 模式提前一步触发（k_hit<=1）：起点 = horizon-1，可容纳到索引 80。
    E2a 按既有预算截断，不宣称 80 步随挥必定完整执行。
    """
    horizon = 200
    follow_steps = 80
    budget = horizon + follow_steps
    env = _build_env()

    def _policy() -> PlannedFollowThrough:
        return PlannedFollowThrough(
            follow_through_steps=follow_steps,
            follow_trigger="planned",
            dt=DT,
            is_position_mode=True,
            NQ=6,
            NU=6,
        )

    def _ctx(step_count: int, k_hit: int) -> FollowContext:
        return FollowContext(
            step_count=step_count,
            mpc_horizon=horizon,
            k_hit=k_hit,
            arm_state=env.get_arm_state(),
            ball_pos=np.zeros(3),
            d_follow=np.array([0.0, 1.0, 0.0]),
            v_hit_desired=np.zeros(3),
            env=env,
        )

    # 场景 A：直到 horizon 才强制触发（step_count >= mpc_horizon）。
    policy_horizon = _policy()
    ctx_horizon = _ctx(horizon, k_hit=horizon)
    assert policy_horizon.should_trigger(ctx_horizon) is True
    start_horizon = policy_horizon.follow_through_start
    assert start_horizon == horizon
    last_idx_horizon = budget - 1 - start_horizon
    assert last_idx_horizon == follow_steps - 1  # 79
    assert policy_horizon.is_done(last_idx_horizon, ctx_horizon) is False
    # 索引 80 在主预算之外（该触发时刻无法容纳完整 81 次输出）
    assert follow_steps > last_idx_horizon

    # 场景 B：planned 模式提前一步触发（k_hit <= 1）。
    policy_planned = _policy()
    ctx_planned = _ctx(horizon - 1, k_hit=1)
    assert policy_planned.should_trigger(ctx_planned) is True
    start_planned = policy_planned.follow_through_start
    assert start_planned == horizon - 1
    last_idx_planned = budget - 1 - start_planned
    assert last_idx_planned == follow_steps  # 80
    assert policy_planned.is_done(last_idx_planned, ctx_planned) is False
    assert policy_planned.is_done(last_idx_planned + 1, ctx_planned) is True
    assert last_idx_planned - last_idx_horizon == 1


def test_synchronous_unreachable_hold_still_goes_through_runner_safety_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同步重规划当步不可达：step 返回 hold，Runner 仍做一次安全检查与执行。

    这是 E2a 不改变的共享 legacy 行为：不可达当步返回的 hold 指令照旧经
    ``safety.filter`` 后 ``execute`` 一次，下一轮循环因 ``mpc.done`` 退出；
    恢复段门禁在 evaluation.py（S2 范围），不在 Runner 内丢弃该当步。
    """
    env = _build_env()
    config = MPCConfig(
        is_position_mode=True,
        dt=DT,
        total_horizon=200,
        fixed_horizon=60,
        replan_interval=20,
        max_iter_per_plan=2,
        first_plan_iters=2,
        near_plan_iters=1,
        near_threshold=80,
    )
    plan_first_flags: list[bool] = []

    def fake_do_replan(
        request: object,
        env_plan: object,
        state: object,
        cfg: object,
        robot_limits: object,
        solver: object,
    ) -> PlanResult:
        is_first = bool(getattr(request, "is_first_plan", False))
        plan_first_flags.append(is_first)
        if is_first:
            return _reachable_plan(buffer_len=int(config.total_horizon))
        return PlanResult(
            ball_unreachable=True,
            request_step=int(getattr(request, "step", -1)),
            nu=6,
        )

    monkeypatch.setattr("src.ilqt.mpc_controller.do_replan", fake_do_replan)
    mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

    ball_pos = np.array([0.0, -1.5, 1.8])
    ball_vel = np.array([0.0, 2.0, 1.0])
    arm_state = env.get_arm_state()
    perception = _StaticPerception(ball_pos, ball_vel)
    executor = _RecordingExecutor(arm_state)
    safety = _RecordingSafety()
    runner = EpisodeRunner(mpc, perception, safety, executor)

    metrics = runner.run(max_steps=10)

    # 首次规划（Runner 内 mpc.start）可达；sc=0 同步重规划不可达 → hold。
    assert plan_first_flags == [True, False]
    assert mpc.done is True
    assert mpc.ball_unreachable is True
    # 不可达当步仍恰好一次进入 safety.filter 与 execute
    assert len(safety.calls) == 1
    assert len(executor.executed) == 1
    # 位置模式 hold = 当前关节角（arm_state 前 NQ 维）
    assert np.allclose(executor.executed[0], arm_state[: env.NQ])
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 1
    assert metrics["stop_reason"] == "mpc_done"
