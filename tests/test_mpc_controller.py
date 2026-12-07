"""MPCController 规划模块测试。

从 V11 main() 提取的完整规划逻辑的端到端验证。
复用 runner_factory 工厂函数构建 PlanningEnv + MPCConfig + 球数据。
"""

from __future__ import annotations

import copy
import types
from typing import Any, Literal

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanResult
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCConfig, MPCController, MPCStepResult
from src.ilqt.plan_timing import PlanTiming, TimingExperimentSpec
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
    """随挥策略替身：首个 step 立即触发，控制为零（只审计结果边界窗口）。

    ``trigger_at`` 可把首次触发推迟到指定物理边界之后（默认 0 等价旧语义），
    用于构造“缺拍直接跨过随挥触发边界”的首次触发场景。``should_trigger``
    记录每一步收到的 :class:`FollowContext`，供断言触发使用了本步当前值。
    """

    def __init__(self, trigger_at: int = 0) -> None:
        self._start: int = -1
        self.trigger_at: int = int(trigger_at)
        self.trigger_contexts: list[FollowContext] = []

    @property
    def is_active(self) -> bool:
        """是否已触发随挥。"""
        return self._start >= 0

    @property
    def follow_through_start(self) -> int:
        """随挥起始步索引（未触发为 -1）。"""
        return self._start

    def should_trigger(self, ctx: FollowContext) -> bool:
        """记录本步上下文；到达 ``trigger_at`` 边界后首次调用即触发。"""
        self.trigger_contexts.append(ctx)
        if self._start >= 0:
            return False
        if int(ctx.step_count) < self.trigger_at:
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
        self.trigger_contexts.clear()


def _controlled_plan(
    *,
    k_hit_new: int,
    p_hit: tuple[float, float, float] = (0.4, 0.2, 0.8),
    n_des: tuple[float, float, float] = (0.0, 1.0, 0.0),
    row_value: float = 0.25,
    buffer_len: int = 20,
    row_base: float = 0.0,
) -> PlanResult:
    """构造人工可辨目标的可达 PlanResult（U_buffer 每行非零且可区分）。

    ``row_base`` 只平移第 0 列首行值（默认 0 保持旧节点语义），便于让两个
    计划连第 0 行都可区分。
    """
    buffer = np.full((buffer_len, 6), float(row_value), dtype=np.float64)
    buffer[:, 0] = row_base + np.arange(
        buffer_len, dtype=np.float64,
    ) * float(row_value)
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


# ──────────────────────────────────────────────────────────────────────
# S3/S4：显式物理边界、活动计划消费锚点与缺拍周期（time-plan-handoff-v1）
# ──────────────────────────────────────────────────────────────────────
_BALL_POS = np.array([0.0, -1.5, 1.8])
_BALL_VEL = np.array([0.0, 2.0, 1.0])


def _controlled_replan(
    monkeypatch: pytest.MonkeyPatch,
    plan: PlanResult | list[PlanResult],
    *,
    submitted: list[int] | None = None,
) -> None:
    """用受控 PlanResult 队列替换 ``do_replan``，可选记录每次提交的物理步。

    传入单个 PlanResult 时每次都返回同一计划（旧节点语义）；传入列表时按序
    消费、队尾重复，用于构造“边界 k 可见新候选”等跨计划场景。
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


def _make_ordinary_mpc(
    monkeypatch: pytest.MonkeyPatch,
    plan: PlanResult,
    *,
    replan_interval: int = 200,
    submitted: list[int] | None = None,
) -> tuple[MPCController, np.ndarray]:
    """构造并 start 真实 MPC；禁用随挥，可选禁用/记录周期重规划。"""
    env = _build_env()
    config = _build_config()
    config.replan_interval = int(replan_interval)
    config.no_follow_through = True
    _controlled_replan(monkeypatch, plan, submitted=submitted)
    mpc = MPCController(env, config, robot_limits=build_robot_limits(env, _CFG))
    arm_state = env.get_arm_state()
    mpc.start(_BALL_POS, _BALL_VEL, arm_state)
    return mpc, arm_state


def _make_timed_mpc(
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
) -> tuple[MPCController, np.ndarray]:
    """构造已接纳受控首结果（origin_step=0）的真实 timed MPC。

    默认参数保持旧节点语义（jt 耗尽策略、禁用随挥）；可选参数用于 S4 缺拍/
    耗尽/同边界候选/随挥触发验收。``replan_plans`` 指定后续提交返回的计划队列
    （缺省时与首计划相同）；``main_cutoff_step`` 传给发球激活，缺省按
    ``total_horizon``。
    """
    env = _build_env()
    config = _build_config()
    config.replan_interval = int(replan_interval)
    config.no_follow_through = bool(no_follow_through)
    _controlled_replan(
        monkeypatch,
        plan if replan_plans is None else replan_plans,
        submitted=submitted,
    )
    mpc = MPCController(
        env, config, robot_limits=build_robot_limits(env, _CFG),
        strategies=strategies,
    )
    arm_state = env.get_arm_state()
    mpc.configure_timed_mode(
        TimingExperimentSpec(
            prepare_wait_s=None,
            first_response_delay_s=0.0,
            replan_delay_cycle_s=tuple(delays),
            exhaustion_policy=exhaustion_policy,
        )
    )
    mpc.begin_deferred_start(_BALL_POS, _BALL_VEL, arm_state)
    mpc.activate_timed_serving(0.0, main_cutoff_step=main_cutoff_step)
    accepted = copy.deepcopy(plan)
    accepted.timing = PlanTiming(
        request_id=0,
        submitted_runtime_s=0.0,
        ready_runtime_s=0.0,
        origin_step=0,
    )
    assert mpc.accept_timed_result(accepted, physical_step=0) == "applied"
    return mpc, arm_state


def test_active_plan_skips_elapsed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3：活动计划行号由物理边界投影；n=0 后跳到 n=3 必须取源第 3 行。

    证据只记录真实产出的两个边界（0 与 3）选择的行，不伪造 1/2 已执行。
    """
    plan = _controlled_plan(k_hit_new=7, row_value=1.0, buffer_len=20)
    mpc, arm_state = _make_ordinary_mpc(monkeypatch, plan)
    try:
        first = mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=0)
        assert float(first.u_cmd[0]) == 0.0
        assert first.accepted_buffer_index == 0

        fourth = mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=3)
        assert float(fourth.u_cmd[0]) == 3.0, (
            "显式物理边界 n=3 必须消费受控源第 3 行；取到第 1 行说明行号"
            "仍按调用次数自增而非按物理边界投影"
        )
        assert fourth.accepted_buffer_index == 3
        assert fourth.plan_id == first.plan_id
        assert fourth.plan_id is not None
    finally:
        mpc.stop()


def test_explicit_and_continuous_step_calls_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3/S4：显式连续 n 与 None 连续调用在两种执行模式下逐项一致。

    除两条调用面互相比较外，同一张人工预期表（行号/k_hit/窗口）同时钉住
    普通与 timed 两种模式：只比较新实现的两条路径不足以证明原行为保留。
    """
    expected_rows = [0.0, 1.0, 2.0, 3.0]
    expected_k_hit = [6, 5, 4, 3]
    expected_indices = [0, 1, 2, 3]

    def collect(steps: list[int | None], *, timed: bool) -> list[dict[str, Any]]:
        plan = _controlled_plan(k_hit_new=7, row_value=1.0, buffer_len=20)
        if timed:
            mpc, arm_state = _make_timed_mpc(monkeypatch, plan)
        else:
            mpc, arm_state = _make_ordinary_mpc(monkeypatch, plan)
        rows: list[dict[str, Any]] = []
        try:
            for physical_step in steps:
                result = mpc.step(
                    _BALL_POS, _BALL_VEL, arm_state,
                    physical_step=physical_step,
                )
                target = result.execution_target
                assert isinstance(target, ExecutionTarget)
                rows.append(
                    {
                        "u": float(result.u_cmd[0]),
                        "phase": result.phase,
                        "k_hit": int(result.k_hit),
                        "index": result.accepted_buffer_index,
                        "plan_id": result.plan_id,
                        "target_k_hit": int(target.k_hit),
                        "target_p_hit": target.p_hit.copy(),
                        "target_n_des": target.n_des.copy(),
                    }
                )
        finally:
            mpc.stop()
        return rows

    explicit_ordinary = collect([0, 1, 2, 3], timed=False)
    continuous_ordinary = collect([None, None, None, None], timed=False)
    explicit_timed = collect([0, 1, 2, 3], timed=True)
    continuous_timed = collect([None, None, None, None], timed=True)

    # 人工预期（两种模式共用同一套安装行与倒计时表）。
    for rows in (
        explicit_ordinary, continuous_ordinary, explicit_timed, continuous_timed,
    ):
        assert [item["u"] for item in rows] == expected_rows
        assert [item["k_hit"] for item in rows] == expected_k_hit
        assert [item["index"] for item in rows] == expected_indices
        assert [item["target_k_hit"] for item in rows] == expected_k_hit
        assert [item["phase"] for item in rows] == ["near"] * 4
        plan_ids = [item["plan_id"] for item in rows]
        assert None not in plan_ids
        assert len(set(plan_ids)) == 1
        for item in rows:
            np.testing.assert_array_equal(
                item["target_p_hit"], np.array([0.4, 0.2, 0.8]),
            )
            np.testing.assert_array_equal(
                item["target_n_des"], np.array([0.0, 1.0, 0.0]),
            )

    # 调用面一致：显式连续 n 与 None 连续调用逐项相同（含 plan_id 序列）。
    for explicit, continuous in (
        (explicit_ordinary, continuous_ordinary),
        (explicit_timed, continuous_timed),
    ):
        for left, right in zip(explicit, continuous):
            assert left["u"] == right["u"]
            assert left["phase"] == right["phase"]
            assert left["k_hit"] == right["k_hit"]
            assert left["index"] == right["index"]
            assert left["plan_id"] == right["plan_id"]
            assert left["target_k_hit"] == right["target_k_hit"]
            np.testing.assert_array_equal(
                left["target_p_hit"], right["target_p_hit"],
            )
            np.testing.assert_array_equal(
                left["target_n_des"], right["target_n_des"],
            )


def test_missed_replan_periods_submit_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4：缺拍周期只在当前边界提交一次；busy 不排队；连续调用与基点一致。"""
    # (1) ordinary 同步：上一边界 n=2，当前 n=8，只提交 step8 一次。
    submitted_ordinary: list[int] = []
    plan = _controlled_plan(k_hit_new=30, row_value=1.0, buffer_len=40)
    mpc, arm_state = _make_ordinary_mpc(
        monkeypatch, plan, replan_interval=3, submitted=submitted_ordinary,
    )
    try:
        assert submitted_ordinary == [0], "start 的首计划提交"
        for n in (0, 2):
            mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=n)
        assert submitted_ordinary == [0, 0], "n=0 与旧 sc%ri==0 基点一致"
        mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=8)
        assert submitted_ordinary == [0, 0, 8], (
            "缺拍 2→8 只按当前状态提交一次 step8，不补 3/6"
        )
    finally:
        mpc.stop()

    # (2) timed 连续调用：请求时机与 n%ri==0 基点一致。
    submitted_continuous: list[int] = []
    plan_continuous = _controlled_plan(k_hit_new=200, row_value=1.0, buffer_len=40)
    timed_continuous, arm_continuous = _make_timed_mpc(
        monkeypatch,
        plan_continuous,
        replan_interval=3,
        submitted=submitted_continuous,
    )
    try:
        for n in range(10):
            timed_continuous.step(
                _BALL_POS, _BALL_VEL, arm_continuous, physical_step=n,
            )
        assert submitted_continuous == [3, 6, 9]
    finally:
        timed_continuous.stop()

    # (3) timed busy：`ri=3` 下请求要 0.3s 后才可见；跨周期边界零提交，
    # 忙清除后也不补发 3/6/…，只按当前边界提交。
    submitted_busy: list[int] = []
    plan_busy = _controlled_plan(k_hit_new=200, row_value=1.0, buffer_len=80)
    timed_busy, arm_busy = _make_timed_mpc(
        monkeypatch,
        plan_busy,
        replan_interval=3,
        delays=(0.3,),
        submitted=submitted_busy,
    )
    try:
        for n in (0, 1, 2):
            timed_busy.step(_BALL_POS, _BALL_VEL, arm_busy, physical_step=n)
        timed_busy.step(_BALL_POS, _BALL_VEL, arm_busy, physical_step=8)
        assert submitted_busy == [8], "2→8 只提交当前边界 step8 一次"
        for n in range(9, 69):  # 请求在 n=68（0.34s）才可见
            timed_busy.step(_BALL_POS, _BALL_VEL, arm_busy, physical_step=n)
        assert submitted_busy == [8], "busy 期间零提交且不排队补 3/6/…"
        timed_busy.step(_BALL_POS, _BALL_VEL, arm_busy, physical_step=69)
        assert submitted_busy == [8, 69], (
            "忙清除后只按当前边界提交，不回放 busy 期间错过的周期"
        )
    finally:
        timed_busy.stop()


def _invalid_step_state(
    mpc: MPCController,
    submitted: list[int],
) -> dict[str, Any]:
    """采集非法 physical_step 前后必须不变的副作用状态。"""
    return {
        "step_count": int(mpc._step_count),
        "buffer_idx": int(mpc._buffer_idx),
        "k_hit": int(mpc._k_hit),
        "submitted": list(submitted),
        "active_plan_id": getattr(mpc, "_active_plan_id", None),
        "active_buffer_start_step": getattr(
            mpc, "_active_buffer_start_step", None,
        ),
        "active_hit_step": getattr(mpc, "_active_hit_step", None),
        "warm_start_installed_step": mpc._warm_start_installed_step,
        "replan_busy": bool(mpc._replan_mode.is_busy()),
        "u_buffer": mpc._U_buffer.copy(),
        "x_current": mpc._x_current.copy(),
        "diagnostic_repr": repr(mpc.diagnostic_snapshot()),
    }


def _assert_invalid_step_has_no_side_effects(
    before: dict[str, Any],
    after: dict[str, Any],
) -> None:
    """断言非法 physical_step 在任何状态更新/轮询/提交之前被拒绝。"""
    for key in (
        "step_count",
        "buffer_idx",
        "k_hit",
        "submitted",
        "active_plan_id",
        "active_buffer_start_step",
        "active_hit_step",
        "warm_start_installed_step",
        "replan_busy",
        "diagnostic_repr",
    ):
        assert after[key] == before[key], (
            f"非法 physical_step 失败后 {key} 发生变化："
            f"{before[key]!r} -> {after[key]!r}"
        )
    np.testing.assert_array_equal(after["u_buffer"], before["u_buffer"])
    np.testing.assert_array_equal(after["x_current"], before["x_current"])


def test_invalid_physical_step_has_no_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4：bool/负数/回退/重复在提交/取结果/推进状态前拒绝；np.integer 可用。"""
    submitted: list[int] = []
    plan = _controlled_plan(k_hit_new=30, row_value=1.0, buffer_len=40)
    # ri=3：n=3 是重规划边界，可在出现非法物理步时观察是否被提前提交。
    mpc, arm_state = _make_ordinary_mpc(
        monkeypatch, plan, replan_interval=3, submitted=submitted,
    )
    try:
        mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=0)
        mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=1)
        mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=2)
        assert submitted == [0, 0], "n=0 已按基点提交；n=1/2 无周期提交"

        invalid_calls: list[tuple[int | float | bool, type[Exception], str]] = [
            (-1, ValueError, "physical_step|物理步"),
            (0, ValueError, "physical_step|物理步"),   # 回退
            (2, ValueError, "physical_step|物理步"),   # 重复已消费边界
            (3.0, TypeError, "physical_step"),  # 不得把非整数强转成边界
            (True, TypeError, "physical_step"),
        ]
        for bad_value, expected_error, message in invalid_calls:
            before = _invalid_step_state(mpc, submitted)
            with pytest.raises(expected_error, match=message):
                mpc.step(
                    _BALL_POS, _BALL_VEL, arm_state,
                    physical_step=bad_value,  # type: ignore[arg-type]
                )
            after = _invalid_step_state(mpc, submitted)
            _assert_invalid_step_has_no_side_effects(before, after)

        # 合法 np.integer 边界可用：n=3 按基点提交一次并推进状态。
        valid = mpc.step(
            _BALL_POS, _BALL_VEL, arm_state, physical_step=np.int64(3),
        )
        assert mpc._step_count == 4
        assert submitted == [0, 0, 3], "n=3 的周期提交只发生一次"
        assert valid.accepted_buffer_index == 0, "新安装计划从边界 n=3 的第 0 行开始"
    finally:
        mpc.stop()


def test_timed_active_plan_skips_missed_physical_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4/I4：timed 缺拍只按物理边界消费；10→13 必须取源第 13 行而非调用计数。

    受控首计划 ``origin_step=0``、``buffer_len=30``、``k_hit_new=20``，真实调用
    n=0..10 后直接 n=13（不调用 11/12）。若行号仍按“每调用自增”，第 12 次
    控制选择会取源第 11 行；断言取到第 13 行才证明缺拍不重放已跳过的 11/12。

    k_hit 口径：安装击球边界 ``_active_hit_step=20``；边界 13 的决策剩余量为
    ``20-13=7``，按原返回边界语义“产出控制后先递减再发布”，公开返回与执行
    窗口为 ``20-(13+1)=6``。
    """
    plan = _controlled_plan(k_hit_new=20, row_value=1.0, buffer_len=30)
    mpc, arm_state = _make_timed_mpc(monkeypatch, plan, replan_interval=200)
    try:
        first = mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=0)
        assert first.accepted_buffer_index == 0
        assert float(first.u_cmd[0]) == 0.0
        plan_id = first.plan_id
        assert plan_id is not None
        assert mpc._active_hit_step == 20

        for n in range(1, 11):
            result = mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=n)
            assert result.accepted_buffer_index == n
            assert float(result.u_cmd[0]) == float(n), (
                f"边界 {n} 必须取源第 {n} 行"
            )

        missed = mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=13)
        assert missed.accepted_buffer_index == 13
        assert float(missed.u_cmd[0]) == 13.0, (
            "缺拍 10→13 必须消费源第 13 行；取到第 11 行说明行号仍按调用次数"
            "自增，把未调用的 11/12 也当作已执行"
        )
        assert float(missed.u_cmd[0]) != 11.0
        assert missed.k_hit == 6
        target = missed.execution_target
        assert isinstance(target, ExecutionTarget)
        assert target.k_hit == 6
        assert missed.plan_id == plan_id
    finally:
        mpc.stop()


def test_short_buffer_jt_and_stop_policies_cross_last_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4/I4：短缓冲在仍有余行时缺拍越过末行，按 exhaustion_policy 真实回退。

    首计划 ``buffer_len=5``、``k_hit_new=100``：n=0 消费第 0 行后直接 n=8，
    跳过 1–7（其中 1–4 是尚未消费的计划行，5–7 已越过末行），再 n=9 复查。
    若行号仍按调用次数自增，n=8 会取到第 1 行而不是判耗尽。``jt`` 策略必须
    产出真实 JT 控制（与 ``_jt_control`` 相等、不复用未消费计划行、非 hold），
    ``_timed_jt_active=True`` 且未 done；``stop`` 策略必须锁存
    ``plan_exhausted`` 且只发 hold，后续边界不再补控制、不重放计划行。
    k_hit 口径：安装击球边界 ``_active_hit_step=100``；边界 8 产出控制后按
    原返回边界语义递减为 ``100-(8+1)=91``，边界 9 为 90。
    """
    # (a) 耗尽后 JT：真实控制输出 + 持续回退。
    plan_jt = _controlled_plan(k_hit_new=100, row_value=1.0, buffer_len=5)
    mpc_jt, arm_jt = _make_timed_mpc(
        monkeypatch, plan_jt, replan_interval=200, exhaustion_policy="jt",
    )
    try:
        first = mpc_jt.step(_BALL_POS, _BALL_VEL, arm_jt, physical_step=0)
        assert first.accepted_buffer_index == 0
        assert float(first.u_cmd[0]) == 0.0
        assert mpc_jt._active_hit_step == 100

        # 直接跳到 8：1–4 是未消费计划行，5–7 已越过末行。
        jt_step = mpc_jt.step(_BALL_POS, _BALL_VEL, arm_jt, physical_step=8)
        assert jt_step.accepted_buffer_index is None
        assert jt_step.control_source == "buffer_fallback"
        assert bool(jt_step.info["timed_jt_active"]) is True
        assert mpc_jt._timed_jt_active is True
        assert mpc_jt.done is False
        np.testing.assert_array_equal(jt_step.u_cmd, mpc_jt._jt_control(arm_jt))
        # 未消费的计划行 1–4 不会被重放，也不是停车 hold。
        assert float(jt_step.u_cmd[0]) not in {1.0, 2.0, 3.0, 4.0}
        assert not np.array_equal(jt_step.u_cmd, mpc_jt._hold_control(arm_jt))
        assert jt_step.k_hit == 91
        assert jt_step.execution_target.k_hit == 91
        # 继续缺拍仍走 JT 回退，不因跨末行停止，也不重放未消费行。
        jt_next = mpc_jt.step(_BALL_POS, _BALL_VEL, arm_jt, physical_step=9)
        assert jt_next.accepted_buffer_index is None
        assert jt_next.control_source == "buffer_fallback"
        assert bool(jt_next.info["timed_jt_active"]) is True
        assert mpc_jt.done is False
        np.testing.assert_array_equal(jt_next.u_cmd, mpc_jt._jt_control(arm_jt))
        assert float(jt_next.u_cmd[0]) not in {1.0, 2.0, 3.0, 4.0}
        assert jt_next.k_hit == 90
    finally:
        mpc_jt.stop()

    # (b) 耗尽后 stop：锁存停止且不补控制。
    plan_stop = _controlled_plan(k_hit_new=100, row_value=1.0, buffer_len=5)
    mpc_stop, arm_stop = _make_timed_mpc(
        monkeypatch, plan_stop, replan_interval=200, exhaustion_policy="stop",
    )
    try:
        first_stop = mpc_stop.step(
            _BALL_POS, _BALL_VEL, arm_stop, physical_step=0,
        )
        assert first_stop.accepted_buffer_index == 0
        assert float(first_stop.u_cmd[0]) == 0.0

        stopped = mpc_stop.step(
            _BALL_POS, _BALL_VEL, arm_stop, physical_step=8,
        )
        assert stopped.phase == "policy_stop"
        assert stopped.control_source == "policy_stop"
        assert stopped.accepted_buffer_index is None
        assert stopped.info["timed_stop_reason"] == "plan_exhausted"
        assert mpc_stop.timed_stop_reason == "plan_exhausted"
        np.testing.assert_array_equal(
            stopped.u_cmd, mpc_stop._hold_control(arm_stop),
        )
        # 未消费计划行 1–4 不被重放为控制输出。
        assert float(stopped.u_cmd[0]) not in {1.0, 2.0, 3.0, 4.0}
        latched = mpc_stop.step(
            _BALL_POS, _BALL_VEL, arm_stop, physical_step=9,
        )
        assert latched.phase == "policy_stop"
        assert latched.control_source == "policy_stop"
        assert mpc_stop.timed_stop_reason == "plan_exhausted"
        np.testing.assert_array_equal(
            latched.u_cmd, mpc_stop._hold_control(arm_stop),
        )
    finally:
        mpc_stop.stop()


def test_same_boundary_visible_candidate_precedes_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4/I4：旧缓冲耗尽与零延迟新候选同边界可见时，先消费新结果再判耗尽。

    ``replan_interval=3``、首缓冲 3 行（origin=0）：n=0..2 消费第 0/1/2 行；
    n=3 行号 3 恰为末行之后，同时 ``3//3 > 2//3`` 触发本周期请求。零延迟
    候选在 ``_timed_step`` 的“提交后立即消费可见结果”分支先安装（安装锚点
    =3、新缓冲第 0 行），随后才提取控制，因此不得进入 JT/停止。受控第二
    计划把第 0 行设为可辨的 -7.0，避免与首计划第 0 行（0.0）混淆。
    """
    plan_first = _controlled_plan(k_hit_new=50, row_value=1.0, buffer_len=3)
    plan_next = _controlled_plan(
        k_hit_new=50, row_value=2.0, buffer_len=20, row_base=-7.0,
        p_hit=(-0.3, 0.1, 1.05), n_des=(0.0, 0.0, 1.0),
    )
    submitted: list[int] = []
    mpc, arm_state = _make_timed_mpc(
        monkeypatch,
        plan_first,
        replan_interval=3,
        replan_plans=[plan_next],
        submitted=submitted,
    )
    try:
        plan_ids: list[int | None] = []
        for n in range(3):
            result = mpc.step(
                _BALL_POS, _BALL_VEL, arm_state, physical_step=n,
            )
            assert result.accepted_buffer_index == n
            assert float(result.u_cmd[0]) == float(n)
            assert result.control_source == "accepted_plan"
            plan_ids.append(result.plan_id)
        assert all(plan_id is not None for plan_id in plan_ids)

        applied = mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=3)
        assert submitted == [3], "边界 3 只提交当前请求一次，不补发过去的周期"
        assert applied.control_source == "accepted_plan"
        assert applied.accepted_buffer_index == 0, (
            "跨末行同边界的新计划从安装边界 3 的第 0 行开始"
        )
        assert float(applied.u_cmd[0]) == -7.0, (
            "控制必须取自新计划缓冲第 0 行；-7.0 在首计划中不存在"
        )
        assert applied.plan_id is not None
        assert applied.plan_id not in plan_ids
        assert applied.k_hit == 49
        assert mpc._timed_jt_active is False
        assert mpc.timed_stop_reason is None
        target = applied.execution_target
        assert isinstance(target, ExecutionTarget)
        assert target.k_hit == 49
        np.testing.assert_array_equal(target.p_hit, [-0.3, 0.1, 1.05])
        np.testing.assert_array_equal(target.n_des, [0.0, 0.0, 1.0])
    finally:
        mpc.stop()


def test_first_follow_trigger_uses_current_arm_and_ball_without_extending_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4/I4：缺拍跨过随挥触发边界时，首次触发用本步当前臂/球且不延长预算。

    随挥替身在 ``trigger_at=13`` 后才首次触发；真实调用 n=0 后直接 n=13
    （跳过 1..12），触发时 ``FollowContext`` 必须等于本步传入的 arm/ball
    （而非发球安装时的旧值），且发球激活的绝对 ``main_cutoff_step=25`` 在
    触发前后不变；随挥后续步也不得重置该截止。
    """
    policy = _AlwaysTriggerFollowThrough(trigger_at=13)
    plan = _controlled_plan(k_hit_new=60, row_value=1.0, buffer_len=40)
    mpc, arm_state = _make_timed_mpc(
        monkeypatch,
        plan,
        replan_interval=200,
        strategies=StrategyConfig(follow_through=policy),
        no_follow_through=False,
        main_cutoff_step=25,
    )
    try:
        assert mpc.timed_main_cutoff_step == 25
        first = mpc.step(_BALL_POS, _BALL_VEL, arm_state, physical_step=0)
        assert first.control_source == "accepted_plan"
        assert policy.is_active is False
        assert len(policy.trigger_contexts) == 1
        assert mpc.timed_main_cutoff_step == 25

        step_ball_pos = np.array([1.0, -1.0, 2.0])
        step_arm_state = arm_state + 0.05
        triggered = mpc.step(
            step_ball_pos, _BALL_VEL, step_arm_state, physical_step=13,
        )
        assert triggered.phase == "follow_through"
        assert triggered.control_source == "follow_through"
        assert triggered.info["follow_step"] == 0
        assert policy.is_active is True
        assert policy.follow_through_start == 13
        assert len(policy.trigger_contexts) == 2, (
            "n=0 未触发、n=13 首次触发；触发前不重放 1..12"
        )
        ctx = policy.trigger_contexts[-1]
        assert ctx.step_count == 13
        np.testing.assert_array_equal(ctx.arm_state, step_arm_state)
        np.testing.assert_array_equal(ctx.ball_pos, step_ball_pos)
        assert not np.array_equal(ctx.arm_state, arm_state)
        assert not np.array_equal(ctx.ball_pos, _BALL_POS)
        assert ctx.k_hit == 47
        assert mpc.timed_main_cutoff_step == 25, (
            "首次随挥触发不得把宿主绝对 main_cutoff_step 从新触发点重新起算"
        )

        next_follow = mpc.step(
            step_ball_pos, _BALL_VEL, step_arm_state, physical_step=14,
        )
        assert next_follow.phase == "follow_through"
        assert next_follow.info["follow_step"] == 1
        assert mpc.timed_main_cutoff_step == 25
    finally:
        mpc.stop()
