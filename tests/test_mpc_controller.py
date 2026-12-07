"""MPCController 规划模块测试。

从 V11 main() 提取的完整规划逻辑的端到端验证。
复用 runner_factory 工厂函数构建 PlanningEnv + MPCConfig + 球数据。
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanResult
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCConfig, MPCController, MPCStepResult
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.strategies.follow_through import FollowContext, PlannedFollowThrough
from src.ilqt.strategy_config import StrategyConfig
from src.perception.types import BallEstimate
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

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        """接纳本步观测（测试替身：无滤波，只记录步/时刻）。"""
        del step, now

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """返回纯读估计（测试替身：把固定球态映射为 BallEstimate）。"""
        state = self.get_ball_state(step=step)
        if state is None:
            return None
        position, velocity = state
        return BallEstimate(
            sample_id=(0, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.asarray(position, dtype=np.float64).copy(),
            velocity=np.asarray(velocity, dtype=np.float64).copy(),
            source="truth",
        )


class _RecordingExecutor:
    """EpisodeRunner 执行组件替换：记录 execute 指令。"""

    def __init__(self, arm_state: np.ndarray) -> None:
        self._arm_state = arm_state
        self.executed: list[np.ndarray] = []
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = types.SimpleNamespace(dt=0.005)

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
        **objective_injection: object,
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
        **objective_injection: object,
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


# ────────────────────────────────────────────────────────────────────────
# MC-04：同一 MPCController 跨回合生命周期（重复 start 拒绝 / 重置回合级状态）
# ────────────────────────────────────────────────────────────────────────


class _RecordingRefiner:
    """记录 reset/refine 调用的 refine 替身（MC-04 只审计编排，不做真实 IK）。"""

    def __init__(self) -> None:
        self.reset_calls: int = 0
        self.refine_calls: int = 0
        self.last_result: types.SimpleNamespace | None = None

    def reset(self) -> None:
        """记录一次重置调用（回合级状态清零）。"""
        self.reset_calls += 1

    def refine(self, **kwargs: object) -> types.SimpleNamespace:
        """返回确定性的 refine 建议替身，并记录调用次数。"""
        self.refine_calls += 1
        self.last_result = types.SimpleNamespace(
            p_hit=np.zeros(3), k_hit=10, log="fake-refine",
        )
        return self.last_result


def _install_fake_replan(
    monkeypatch: pytest.MonkeyPatch,
    results: list[PlanResult],
    fallback_buffer_len: int,
) -> None:
    """按序返回给定 PlanResult；列表耗尽后返回可达结果（避免真实规划耗时）。"""
    queue = list(results)

    def fake_do_replan(
        request: object,
        env_plan: object,
        state: object,
        cfg: object,
        robot_limits: object,
        solver: object,
        **objective_injection: object,
    ) -> PlanResult:
        if queue:
            return queue.pop(0)
        return _reachable_plan(buffer_len=fallback_buffer_len)

    monkeypatch.setattr("src.ilqt.mpc_controller.do_replan", fake_do_replan)


def test_repeated_start_rejected_without_corrupting_current_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """运行中重复 start 被拒：沿用既有合同，且拒绝前不得改写当前回合状态。

    MC-04(a)：拒绝必须发生在任何回合级字段被重置/覆盖之前；否则一次误调用
    就会让正在运行的回合握着他人的 `_replan_state`/`_d_hat`/`_x_current`。
    """
    env = _build_env()
    config = _build_config()
    _install_fake_replan(monkeypatch, [], fallback_buffer_len=int(config.total_horizon))
    mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

    ball_pos = np.array([0.0, -1.5, 1.8])
    ball_vel = np.array([0.0, 2.0, 1.0])
    arm_state = env.get_arm_state()
    try:
        mpc.start(ball_pos, ball_vel, arm_state)
        state_before = mpc._replan_state
        k_before = mpc._k_hit
        p_before = mpc._p_hit.copy()
        d_hat_before = mpc._d_hat.copy()
        x_before = mpc._x_current.copy()
        mpc_horizon_before = mpc._mpc_horizon

        # 不同来球 + 不同臂状态：只要发生任何覆盖，下面的逐项断言就会变红
        with pytest.raises(RuntimeError, match="上一代规划线程尚未退出"):
            mpc.start(
                np.array([0.0, -0.8, 1.4]),
                np.array([0.0, -2.0, 1.0]),
                arm_state + 0.01,
            )

        assert mpc._replan_state is state_before, "拒绝的 start 覆盖了 _replan_state"
        assert mpc._replanner._state is state_before, "拒绝的 start 改写了 replanner 状态"
        assert mpc._k_hit == k_before
        assert mpc._mpc_horizon == mpc_horizon_before
        np.testing.assert_allclose(mpc._p_hit, p_before)
        np.testing.assert_allclose(mpc._d_hat, d_hat_before)
        np.testing.assert_allclose(mpc._x_current, x_before)

        # 当前回合仍可继续：拒绝不破坏本回合的 buffer / 规划现场
        result = mpc.step(ball_pos, ball_vel, arm_state)
        assert result.phase in ("far", "mid", "near", "follow_through")
        assert mpc._step_count == 1
        assert mpc.done is False
    finally:
        mpc.stop()


def test_start_after_stop_resets_previous_round_failure_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上一回合规划失败 → stop → 下一回合成功：失败事实/异步残留/策略状态不得泄漏。

    MC-04(b)：重置只在新 start 被接受时发生，且覆盖
    `_planning_failed/_planning_error/_last_plan_outcome/_refine_suggestion/
    _async_short_prefix` 及同类回合级状态。
    """
    env = _build_env()
    config = _build_config()
    error_result = PlanResult(
        outcome="error",
        error="injected planner failure",
        failure_reason="planner_exception",
        nu=6,
    )
    _install_fake_replan(
        monkeypatch, [error_result], fallback_buffer_len=int(config.total_horizon),
    )
    mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

    ball_pos = np.array([0.0, -1.5, 1.8])
    ball_vel = np.array([0.0, 2.0, 1.0])
    arm_state = env.get_arm_state()
    try:
        # 第一回合：首次规划异常 → 可见终止
        mpc.start(ball_pos, ball_vel, arm_state)
        assert mpc.planning_failed is True
        assert mpc.planning_error == "injected planner failure"
        assert mpc.done is True
        assert mpc._last_plan_outcome == "error"

        # 制造上一回合的异步/建议/策略残留（真实异步回合也会留下这些字段）
        mpc._async_short_prefix = True
        mpc._async_prefix_len = 5
        mpc._last_applied_generation = 7
        mpc._refine_suggestion = "stale-suggestion"
        mpc._replan_mode._result = error_result
        mpc._follow_through._follow_through_start = 3
        recording_refiner = _RecordingRefiner()
        mpc._refiner = recording_refiner

        mpc.stop()

        # 第二回合：规划成功（fake 队列耗尽后返回可达结果）
        mpc.start(ball_pos, ball_vel, arm_state)

        # 上一回合的失败事实不得泄漏
        assert mpc.done is False
        assert mpc.planning_failed is False
        assert mpc.planning_error is None
        assert mpc.ball_unreachable is False
        assert mpc._last_plan_outcome == "ok"
        # 异步应用状态/建议/重规划模式残留不得泄漏
        assert mpc._async_short_prefix is False
        assert mpc._async_prefix_len == 0
        assert mpc._last_applied_generation == 0
        assert mpc._replan_mode._result is None
        assert recording_refiner.reset_calls == 1
        assert recording_refiner.refine_calls == 1
        assert mpc._refine_suggestion is recording_refiner.last_result
        # 策略内部回合级状态已重置
        assert mpc._follow_through.is_active is False
        assert mpc._follow_through.follow_through_start == -1
        # 本回合计数/缓冲从头开始
        assert mpc._step_count == 0
        assert mpc._buffer_idx == 0
        assert len(mpc._U_buffer) > 0
        assert mpc._replan_state is not None
        assert mpc._replan_state.is_first_plan is False
    finally:
        mpc.stop()


def test_start_after_stop_with_async_mode_still_rejects_while_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """异步模式：运行中重复 start 同样被拒绝，且不重置当前回合的异步状态。

    只审计拒绝路径，不启动真实后台规划（AsyncReplanner.submit 在无忙时提交，
    但本用例不调用 step，故不会产生真实计算）。
    """
    env = _build_env()
    config = _build_config()
    config.async_mode = True
    _install_fake_replan(monkeypatch, [], fallback_buffer_len=int(config.total_horizon))
    mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))

    ball_pos = np.array([0.0, -1.5, 1.8])
    ball_vel = np.array([0.0, 2.0, 1.0])
    arm_state = env.get_arm_state()
    try:
        mpc.start(ball_pos, ball_vel, arm_state)
        state_before = mpc._replan_state
        # 异步模式 start 末尾会首次提交请求；后台线程可能正在规划，状态仍属本回合
        with pytest.raises(RuntimeError, match="上一代规划线程尚未退出"):
            mpc.start(np.array([0.0, -1.2, 1.6]), ball_vel, arm_state)
        assert mpc._replan_state is state_before
        assert mpc._planning_failed is False
        assert mpc._planning_error is None
        assert mpc._async_short_prefix is False
    finally:
        mpc.stop()

# ────────────────────────────────────────────────────────────────────────
# S1：ExecutionTarget 只读执行目标合同
# ────────────────────────────────────────────────────────────────────────


class _AlwaysTriggerFollowThrough:
    """随挥策略替身：首个 step 立即触发，控制为零（只审计结果边界窗口）。"""

    def __init__(self) -> None:
        self._start: int = -1

    @property
    def is_active(self) -> bool:
        """是否已触发随挥。"""
        return self._start >= 0

    @property
    def follow_through_start(self) -> int:
        """随挥起始步索引（未触发为 -1）。"""
        return self._start

    def should_trigger(self, ctx: FollowContext) -> bool:
        """首个调用即触发；触发后不再重复触发。"""
        if self._start >= 0:
            return False
        self._start = int(ctx.step_count)
        return True

    def compute_control(
        self, ctx: FollowContext, step_in_follow: int,
    ) -> np.ndarray:
        """随挥控制替身：零指令（本用例只校验窗口，不校验控制）。"""
        del ctx, step_in_follow
        return np.zeros(6, dtype=np.float64)

    def is_done(self, step_in_follow: int, ctx: FollowContext) -> bool:
        """随挥替身不主动结束（本用例只走触发步）。"""
        del step_in_follow, ctx
        return False

    def reset(self) -> None:
        """重置替身内部触发状态（回合级 reset 合同）。"""
        self._start = -1


def _controlled_plan(
    *,
    k_hit_new: int,
    p_hit: tuple[float, float, float] = (0.4, 0.2, 0.8),
    n_des: tuple[float, float, float] = (0.0, 1.0, 0.0),
    row_value: float = 0.25,
    buffer_len: int = 20,
) -> PlanResult:
    """构造人工可辨目标的可达 PlanResult（U_buffer 每行非零且可区分）。"""
    buffer = np.full((buffer_len, 6), float(row_value), dtype=np.float64)
    buffer[:, 0] = np.arange(buffer_len, dtype=np.float64) * float(row_value)
    return PlanResult(
        U_buffer=buffer,
        k_hit_new=int(k_hit_new),
        p_hit_new=np.array(p_hit, dtype=np.float64),
        n_des_new=np.array(n_des, dtype=np.float64),
        nu=6,
    )


def _seq_replan(
    monkeypatch: pytest.MonkeyPatch, plans: list[PlanResult],
) -> None:
    """按序返回受控 PlanResult；队列耗尽后重复最后一项（避免真实规划）。"""
    queue = list(plans)

    def fake_do_replan(
        request: object,
        env_plan: object,
        state: object,
        cfg: object,
        robot_limits: object,
        solver: object,
        **objective_injection: object,
    ) -> PlanResult:
        del request, env_plan, state, cfg, robot_limits, solver
        del objective_injection
        if len(queue) > 1:
            return queue.pop(0)
        return queue[0]

    monkeypatch.setattr("src.ilqt.mpc_controller.do_replan", fake_do_replan)


class TestExecutionTargetContract:
    """S1：MPC 发布只读执行目标；窗口与旧遥测/相位标记解耦的全合同。"""

    def test_window_is_not_phase_marker(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """普通步 target.k_hit 随真实窗口递减；随挥遥测为 0 但目标仍保留窗口。"""
        env = _build_env()
        config = _build_config()
        plan = _controlled_plan(k_hit_new=7)
        ball_pos = np.array([0.0, -1.5, 1.8])
        ball_vel = np.array([0.0, 2.0, 1.0])
        arm_state = env.get_arm_state()

        _seq_replan(monkeypatch, [plan])
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))
        try:
            mpc.start(ball_pos, ball_vel, arm_state)
            target = mpc.execution_target_snapshot()
            assert isinstance(target, ExecutionTarget)
            assert target.k_hit == 7
            np.testing.assert_array_equal(target.p_hit, [0.4, 0.2, 0.8])
            np.testing.assert_array_equal(target.n_des, [0.0, 1.0, 0.0])

            result = mpc.step(ball_pos, ball_vel, arm_state)
            assert result.k_hit == 6
            assert isinstance(result.execution_target, ExecutionTarget)
            assert result.execution_target.k_hit == 6
            np.testing.assert_array_equal(
                result.execution_target.p_hit, [0.4, 0.2, 0.8],
            )
        finally:
            mpc.stop()

        # 同一真实窗口在随挥触发步的旧遥测被置 0，执行目标仍是触发前窗口 7。
        strategy = _AlwaysTriggerFollowThrough()
        _seq_replan(monkeypatch, [plan])
        mpc_follow = MPCController(
            env, config,
            robot_limits=build_robot_limits(env, _CFG),
            strategies=StrategyConfig(follow_through=strategy),
        )
        try:
            mpc_follow.start(ball_pos, ball_vel, arm_state)
            follow_result = mpc_follow.step(ball_pos, ball_vel, arm_state)
            assert follow_result.phase == "follow_through"
            assert follow_result.k_hit == 0
            assert isinstance(follow_result.execution_target, ExecutionTarget)
            assert follow_result.execution_target.k_hit == 7
            np.testing.assert_array_equal(
                follow_result.execution_target.p_hit, [0.4, 0.2, 0.8],
            )
            np.testing.assert_array_equal(
                follow_result.execution_target.n_des, [0.0, 1.0, 0.0],
            )
        finally:
            mpc_follow.stop()

    def test_targets_share_read_only_installed_storage(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A/B 两次真实安装：目标共享 MPC 自有存储、只读，换装不污染旧快照。"""
        env = _build_env()
        config = _build_config()
        plan_a = _controlled_plan(
            k_hit_new=7, p_hit=(0.4, 0.2, 0.8), n_des=(0.0, 1.0, 0.0),
            row_value=0.5,
        )
        plan_b = _controlled_plan(
            k_hit_new=9, p_hit=(-0.3, 0.1, 1.05), n_des=(0.0, 0.0, 1.0),
            row_value=-0.25, buffer_len=30,
        )
        _seq_replan(monkeypatch, [plan_a, plan_b])
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))
        ball_pos = np.array([0.0, -1.5, 1.8])
        ball_vel = np.array([0.0, 2.0, 1.0])
        arm_state = env.get_arm_state()
        try:
            mpc.start(ball_pos, ball_vel, arm_state)  # 安装 A
            target_a = mpc.execution_target_snapshot()
            assert isinstance(target_a, ExecutionTarget)
            installed_a_p = mpc._p_hit
            installed_a_n = mpc._n_des
            assert np.shares_memory(target_a.p_hit, installed_a_p)
            assert np.shares_memory(target_a.n_des, installed_a_n)
            # 源 PlanResult 数组的后续修改不影响 MPC 已安装 copy。
            plan_a.p_hit_new[0] = 9.0
            np.testing.assert_array_equal(mpc._p_hit, [0.4, 0.2, 0.8])

            result_b = mpc.step(ball_pos, ball_vel, arm_state)  # 安装 B
            assert isinstance(result_b.execution_target, ExecutionTarget)
            np.testing.assert_array_equal(
                result_b.execution_target.p_hit, [-0.3, 0.1, 1.05],
            )
            np.testing.assert_array_equal(
                result_b.execution_target.n_des, [0.0, 0.0, 1.0],
            )
            assert result_b.execution_target.k_hit == 8
            assert np.shares_memory(result_b.execution_target.p_hit, mpc._p_hit)
            # 旧快照保持 A 的存储与数值，不与当前新安装存储共享。
            assert np.shares_memory(target_a.p_hit, installed_a_p)
            assert not np.shares_memory(target_a.p_hit, mpc._p_hit)
            assert not np.shares_memory(target_a.n_des, mpc._n_des)
            np.testing.assert_array_equal(target_a.p_hit, [0.4, 0.2, 0.8])
            np.testing.assert_array_equal(target_a.n_des, [0.0, 1.0, 0.0])
            assert target_a.k_hit == 7
            # 安装后的存储只读：经目标或直接经 MPC 写都抛 ValueError。
            with pytest.raises(ValueError):
                target_a.p_hit[0] = 1.0
            with pytest.raises(ValueError):
                mpc._p_hit[0] = 1.0
            np.testing.assert_array_equal(target_a.p_hit, [0.4, 0.2, 0.8])
            # B 的源数组修改同样不影响已安装 B。
            plan_b.p_hit_new[0] = -9.0
            np.testing.assert_array_equal(mpc._p_hit, [-0.3, 0.1, 1.05])
        finally:
            mpc.stop()

    def test_replacement_and_reset_preserve_old_snapshot(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """换装新计划、stop 后重新 start（reset）均不改变旧快照数值。"""
        env = _build_env()
        config = _build_config()
        plan_a = _controlled_plan(
            k_hit_new=7, p_hit=(0.4, 0.2, 0.8), n_des=(0.0, 1.0, 0.0),
            row_value=0.5,
        )
        plan_b = _controlled_plan(
            k_hit_new=9, p_hit=(-0.3, 0.1, 1.05), n_des=(0.0, 0.0, 1.0),
            row_value=-0.25, buffer_len=30,
        )
        error_plan = PlanResult(
            outcome="error",
            error="injected s1 plan failure",
            failure_reason="planner_exception",
            nu=6,
        )
        _seq_replan(monkeypatch, [plan_a, plan_b, error_plan])
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))
        ball_pos = np.array([0.0, -1.5, 1.8])
        ball_vel = np.array([0.0, 2.0, 1.0])
        arm_state = env.get_arm_state()
        try:
            mpc.start(ball_pos, ball_vel, arm_state)
            target_a = mpc.execution_target_snapshot()
            assert isinstance(target_a, ExecutionTarget)
            result_b = mpc.step(ball_pos, ball_vel, arm_state)
            target_b = result_b.execution_target
            assert isinstance(target_b, ExecutionTarget)
            np.testing.assert_array_equal(target_b.p_hit, [-0.3, 0.1, 1.05])
            assert target_b.k_hit == 8

            mpc.stop()
            mpc.start(ball_pos, ball_vel, arm_state)  # 第二回合：规划异常，未接纳
            assert mpc.execution_target_snapshot() is None
            assert mpc.done is True
            # reset 只清理本回合字段，已交付的旧快照仍是旧事实。
            np.testing.assert_array_equal(target_a.p_hit, [0.4, 0.2, 0.8])
            np.testing.assert_array_equal(target_a.n_des, [0.0, 1.0, 0.0])
            assert target_a.k_hit == 7
            np.testing.assert_array_equal(target_b.p_hit, [-0.3, 0.1, 1.05])
            assert target_b.k_hit == 8
        finally:
            mpc.stop()

    def test_hook_copies_do_not_mutate_target_or_buffer(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """hook 对诊断副本/指令副本的修改不改 target、快照与已安装 U_buffer。"""
        env = _build_env()
        config = _build_config()
        plan_a = _controlled_plan(k_hit_new=7)
        plan_b = _controlled_plan(
            k_hit_new=8, p_hit=(-0.3, 0.1, 1.05), n_des=(0.0, 0.0, 1.0),
            row_value=-0.25, buffer_len=30,
        )
        _seq_replan(monkeypatch, [plan_a, plan_b])
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))
        ball_pos = np.array([0.0, -1.5, 1.8])
        ball_vel = np.array([0.0, 2.0, 1.0])
        arm_state = env.get_arm_state()
        try:
            mpc.start(ball_pos, ball_vel, arm_state)
            result = mpc.step(ball_pos, ball_vel, arm_state)
            target = result.execution_target
            assert isinstance(target, ExecutionTarget)
            assert result.p_hit is not None
            assert not np.shares_memory(result.p_hit, target.p_hit)
            assert not np.shares_memory(result.u_cmd, mpc._U_buffer)
            target_p_before = target.p_hit.copy()
            target_n_before = target.n_des.copy()
            buffer_before = mpc._U_buffer.copy()
            snapshot_before = mpc.execution_target_snapshot()
            assert isinstance(snapshot_before, ExecutionTarget)
            snapshot_p_before = snapshot_before.p_hit.copy()

            # hook 可写诊断副本/指令副本：修改后旧事实必须不变。
            hook_p = result.p_hit.copy()
            hook_p[0] = 123.0
            hook_u = result.u_cmd.copy()
            hook_u[0] = 456.0
            # 旧 hook 允许原地改 result 自带诊断字节（MPCStepResult 不冻结）。
            result.p_hit[0] = 321.0
            result.u_cmd[0] = 654.0

            np.testing.assert_array_equal(target.p_hit, target_p_before)
            np.testing.assert_array_equal(target.n_des, target_n_before)
            np.testing.assert_array_equal(mpc._U_buffer, buffer_before)
            np.testing.assert_array_equal(
                mpc.execution_target_snapshot().p_hit, snapshot_p_before,
            )
        finally:
            mpc.stop()

    def test_snapshot_survives_stop_and_is_none_before_acceptance(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """start 前无窗口为 None；stop 后仍可查询已安装目标且数值不变。"""
        env = _build_env()
        config = _build_config()
        plan = _controlled_plan(k_hit_new=7)
        _seq_replan(monkeypatch, [plan])
        mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))
        ball_pos = np.array([0.0, -1.5, 1.8])
        ball_vel = np.array([0.0, 2.0, 1.0])
        arm_state = env.get_arm_state()
        try:
            assert mpc.execution_target_snapshot() is None
            mpc.start(ball_pos, ball_vel, arm_state)
            target = mpc.execution_target_snapshot()
            assert isinstance(target, ExecutionTarget)
            assert target.k_hit == 7
            target_p = target.p_hit.copy()
            target_n = target.n_des.copy()

            mpc.stop()
            after_stop = mpc.execution_target_snapshot()
            assert isinstance(after_stop, ExecutionTarget)
            assert after_stop.k_hit == 7
            np.testing.assert_array_equal(after_stop.p_hit, target_p)
            np.testing.assert_array_equal(after_stop.n_des, target_n)
            assert np.shares_memory(after_stop.p_hit, target.p_hit)
        finally:
            mpc.stop()
