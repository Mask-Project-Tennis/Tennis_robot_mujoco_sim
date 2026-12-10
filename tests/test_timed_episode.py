"""R1D 显式 timing 实验的准备隔离与延迟首响应测试（S2）。

本文件只覆盖 S2 的窄接口合同：
- ``EpisodeWorld`` / ``EpisodeTargetPreparation`` 的字段所有权与"目标是
  在隔离查询环境上计算、不改写 live World"；
- ``prepare_initial_response`` 的整包延迟可见（D0 覆盖目标准备+首求解+
  结果准备），以及"交付前不得安装任何计划状态"；
- 执行端以无 MPC 对象构造时不得读取候选 MPC 事实；timed 首输入只经
  ``install_initial_hitting_tube`` 交付一次（显式 ``None`` 也计一次），
  重复安装被拒绝；
- 旧 ``prepare_episode``（timing=None）仍只准备一次目标工厂/冻结输入。
- S2：timed 观察相位与观察事实只经执行器公开入口（``begin_execution_phase``/
  ``begin_recovery_phase``/``get_observation_facts``）消费；替身显式实现公开
  接口，私有 ``_env``/``contact_observer`` 穿透由 RED 用例锁定。

测试用真实 R1D 世界模型构建 World（模型只读加载），但首计划求解与目标准备
在纯接口用例中用注入替身替代，避免依赖重量级求解；安装/裁剪语义用真实
``MPCController`` + 注入结果验证。
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanResult
from src.ilqt.mpc_controller import MPCController
from src.ilqt.plan_timing import PlanTiming, TimingExperimentSpec
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.strategies.follow_through import PlannedFollowThrough
from src.ilqt.strategy_config import StrategyConfig
from src.perception.types import BallEstimate
from src.sim.episode import preparation as preparation_module
from src.sim.episode.assembly import (
    InitialResponse,
    _construct_mpc,
    prepare_initial_response,
)
from src.sim.episode.preparation import (
    EpisodeTargetPreparation,
    EpisodeWorld,
    prepare_episode,
    prepare_episode_target,
    prepare_episode_world,
)
from src.sim.v12_config import resolve_v12_config

_NU = 7


def _make_config() -> Any:
    """构建 R1D 右臂 seed=42 解析配置（与既有测试同一入口）。"""
    return resolve_v12_config(
        argparse.Namespace(
            robot_config="configs/robots/r1d_right.yaml",
            seed=42,
            no_plot=True,
        ),
        frozenset({"--robot-config", "--seed", "--no-plot"}),
    )


def _make_world() -> EpisodeWorld:
    """构建真实 R1D World 事实（不计算任何目标）。"""
    return prepare_episode_world(_make_config())


def _make_result(*, k_hit_new: int = 15, steps: int = 20) -> PlanResult:
    """构建首计划结果替身（7 维控制，U_buffer 为可执行序列）。"""
    u_buffer = np.arange(steps * _NU, dtype=np.float64).reshape(steps, _NU) * 0.01
    return PlanResult(
        nu=_NU,
        U_buffer=u_buffer,
        U_prev=np.zeros((5, _NU)),
        U_mpc_full=np.ones((40, _NU)) * 0.5,
        k_hit_new=k_hit_new,
        p_hit_new=np.array([0.1, -0.2, 1.1]),
        v_ball_hit_new=np.array([-1.0, 0.0, 0.0]),
        n_des_new=np.array([0.0, 1.0, 0.0]),
        request_step=0,
    )


@dataclass
class _FakeTarget:
    """满足 InitialResponse 最小读取面的目标替身。"""

    hit_info: dict[str, Any] | None = field(
        default_factory=lambda: {"k_hit": 15}
    )
    near_threshold: int = 50


class _FakeController:
    """记录调用顺序的最小控制器替身（只用于可见性/顺序测试）。"""

    def __init__(self, result: PlanResult, events: list[str]) -> None:
        self._result = result
        self._events = events
        self.begin_calls = 0
        self.solve_calls = 0

    def begin_deferred_start(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
    ) -> Any:
        self._events.append("begin")
        self.begin_calls += 1
        return SimpleNamespace(step=0)

    def solve_deferred_start(
        self,
        request: Any,
        *,
        frozen_state: Any | None = None,
    ) -> PlanResult:
        self._events.append("solve")
        self.solve_calls += 1
        return copy.deepcopy(self._result)


# ----------------------------------------------------------------------
# 规范 S2 失败测试
# ----------------------------------------------------------------------


def test_target_preparation_does_not_mutate_live_world() -> None:
    """目标准备只在隔离查询环境计算，不改写 World 的 live 执行环境。"""
    world = _make_world()
    execution = world.execution
    qpos_before = execution.data.qpos.copy()
    qvel_before = execution.data.qvel.copy()
    time_before = float(execution.data.time)

    target = prepare_episode_target(world)

    assert target.query_env_isolated is True
    assert target.hit_info is not None  # seed=42 右臂可达
    np.testing.assert_array_equal(execution.data.qpos, qpos_before)
    np.testing.assert_array_equal(execution.data.qvel, qvel_before)
    assert float(execution.data.time) == time_before
    # World 自己的 RNG/发球事实不受目标计算影响（同一对象未被替换）。
    assert world.rng is not None

    # fail-closed：直接把 live execution 当查询环境必须拒绝。
    with pytest.raises(ValueError):
        prepare_episode_target(world, query_env=execution)


def test_unreachable_target_does_not_cancel_finite_release() -> None:
    """目标不可达时首响应仍按 D0 交付有来源终态包，不取消有限发球调度。"""
    world = _make_world()

    def unreachable(_world: EpisodeWorld) -> EpisodeTargetPreparation:
        return EpisodeTargetPreparation()

    response = prepare_initial_response(
        world,
        target_preparer=unreachable,
        delay_s=0.25,
        start_runtime_s=1.0,
    )
    assert response.outcome == "unreachable"
    assert response.release_runtime_s == pytest.approx(1.25)
    assert response.error == "target_unreachable"

    response.advance_to(1.24)
    assert response.has_result() is False
    assert response.release() is None

    response.advance_to(1.25)
    package = response.release()
    assert package is not None
    assert package.outcome == "unreachable"
    assert package.target is not None
    assert package.mpc is None
    assert package.request is None
    assert package.result is None
    # 只交付一次，迟到查询不得复活。
    assert response.release() is None


def test_first_delay_includes_target_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    """D0 覆盖目标准备+候选构造+首求解+结果准备：构造时算完但到期才可见。"""
    world = _make_world()
    events: list[str] = []
    result = _make_result()

    def target_preparer(_world: EpisodeWorld) -> _FakeTarget:
        events.append("target")
        return _FakeTarget()

    def controller_factory(_world: EpisodeWorld, _target: Any) -> _FakeController:
        events.append("controller")
        return _FakeController(result, events)

    response = prepare_initial_response(
        world,
        target_preparer=target_preparer,
        controller_factory=controller_factory,
        delay_s=0.4,
        start_runtime_s=0.1,
    )

    # 内部顺序固定：目标 → 候选 controller → 首请求 → 求解 → 结果准备。
    assert events == ["target", "controller", "begin", "solve"]
    assert response.outcome == "ok"
    assert response.release_runtime_s == pytest.approx(0.5)
    # 准备+求解已真实发生（wall 耗时非负），但虚拟时刻未到前不可见。
    assert response.preparation_wall_s >= 0.0
    response.advance_to(0.49)
    assert response.has_result() is False
    response.advance_to(0.5)
    assert response.has_result() is True


class _CountingCandidate:
    """首响应候选清理替身：只记录 stop 次数，可按需让清理自身抛错。"""

    def __init__(self, *, fail_stop: bool = False) -> None:
        self.stop_calls = 0
        self.fail_stop = fail_stop

    def stop(self) -> None:
        self.stop_calls += 1
        if self.fail_stop:
            raise RuntimeError("cleanup boom")


def _make_initial_response(
    *,
    mpc: Any | None,
    release_runtime_s: float | None = 0.2,
    outcome: str = "ok",
    request: Any | None = None,
    result: Any | None = None,
) -> InitialResponse:
    """构造真实 InitialResponse（测试只注入最小事实，不实现第二份协议）。"""
    return InitialResponse(
        target=SimpleNamespace(initial_hitting_tube=None),
        mpc=mpc,
        request=request if request is not None else SimpleNamespace(step=0),
        result=result if result is not None else SimpleNamespace(),
        outcome=outcome,
        release_runtime_s=release_runtime_s,
        error=None if outcome == "ok" else "fake_error",
        preparation_wall_s=0.0,
    )


def test_initial_response_close_before_visibility_stops_once() -> None:
    """S1：未可见即关闭时只尝试一次 stop，且关闭不产生交付/接纳事实。"""
    candidate = _CountingCandidate()
    response = _make_initial_response(mpc=candidate)

    assert response.has_result() is False
    response.close()
    response.close()

    assert candidate.stop_calls == 1
    # 关闭不是交付：到期后仍拿不到整包，也不能再接管。
    response.advance_to(0.2)
    assert response.has_result() is False
    assert response.release() is None
    with pytest.raises(RuntimeError):
        response.take_controller()
    assert candidate.stop_calls == 1

    # 关闭不改写历史准备事实：controller_created / ready 仍是既有值。
    snapshot = response.timing_snapshot()
    assert snapshot["controller_created"] is True
    assert snapshot["ready_runtime_s"] == pytest.approx(0.2)


def test_initial_response_take_transfers_cleanup_without_rewriting_facts() -> None:
    """S1：接管返回同一候选并转移清理责任；take/close 不改写时序事实。"""
    candidate = _CountingCandidate()
    response = _make_initial_response(mpc=candidate)

    # 未交付/未可见时不能提前接管。
    with pytest.raises(RuntimeError):
        response.take_controller()
    response.advance_to(0.19)
    assert response.has_result() is False
    with pytest.raises(RuntimeError):
        response.take_controller()

    response.advance_to(0.2)
    snapshot_before = response.timing_snapshot()
    package = response.release()
    assert package is not None
    assert package.mpc is candidate
    taken = response.take_controller()
    assert taken is candidate
    # 重复接管非法；已移交后 close 不得再次 stop。
    with pytest.raises(RuntimeError):
        response.take_controller()
    response.close()
    assert candidate.stop_calls == 0
    # 调用方接管后自行停止一次。
    taken.stop()
    assert candidate.stop_calls == 1
    # take/close 不改写历史事实，快照前后一致。
    assert response.timing_snapshot() == snapshot_before

    # 无候选可接管同样是非法的。
    empty = _make_initial_response(mpc=None, release_runtime_s=0.0)
    empty.advance_to(0.0)
    assert empty.release() is not None
    with pytest.raises(RuntimeError):
        empty.take_controller()
    empty.close()


def test_initial_response_cleanup_failure_is_not_retried() -> None:
    """S1：候选 stop 抛错时只尝试一次、不重试、不再可交付。"""
    candidate = _CountingCandidate(fail_stop=True)
    response = _make_initial_response(mpc=candidate)

    response.close()
    response.close()

    assert candidate.stop_calls == 1
    response.advance_to(0.2)
    assert response.release() is None
    with pytest.raises(RuntimeError):
        response.take_controller()


def test_deferred_first_result_does_not_install_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """首响应交付前不得安装计划状态；宿主在可见后显式接纳才安装。"""
    world = _make_world()
    target = prepare_episode_target(world)
    canned = _make_result()
    controllers: list[MPCController] = []

    def fake_solve_first_plan(
        self: MPCController,
        request: Any,
        *,
        frozen_state: Any | None = None,
    ) -> PlanResult:
        return copy.deepcopy(canned)

    monkeypatch.setattr(
        MPCController, "_solve_first_plan", fake_solve_first_plan,
    )

    def controller_factory(_world: EpisodeWorld, _target: Any) -> MPCController:
        mpc, _mpc_config = _construct_mpc(
            _world, near_threshold=int(_target.near_threshold),
        )
        controllers.append(mpc)
        return mpc

    response = prepare_initial_response(
        world,
        target_preparer=lambda _world: target,
        controller_factory=controller_factory,
        delay_s=0.5,
        start_runtime_s=0.2,
        arm_state=world.x0,
    )
    assert response.outcome == "ok"
    assert len(controllers) == 1
    mpc = controllers[0]

    # 初始化已发生（首请求已构造），但任何计划字段都未被安装。
    assert mpc._episode_started is True
    assert mpc._k_hit == 0
    assert len(mpc._U_buffer) == 0
    assert mpc._step_count == 0

    response.advance_to(0.69)
    assert response.release() is None
    assert mpc._k_hit == 0
    assert len(mpc._U_buffer) == 0

    response.advance_to(0.7)
    package = response.release()
    assert package is not None
    assert package.mpc is mpc
    assert package.result is not None
    # 交付本身仍不安装：宿主在门禁通过后才显式接纳。
    assert mpc._k_hit == 0
    assert len(mpc._U_buffer) == 0

    outcome = mpc.accept_timed_result(package.result, physical_step=2)
    assert outcome == "applied"
    expected_prefix = package.result.U_buffer[2:]
    np.testing.assert_array_equal(mpc._U_buffer, expected_prefix)
    assert mpc._k_hit == max(1, package.result.k_hit_new - 2)
    # R1-03：接纳只安装事实，不回拨/回填绝对物理步；步由宿主显式驱动。
    assert mpc._step_count == 0
    assert mpc._buffer_idx == 0
    assert package.result.timing is not None
    assert package.result.timing.origin_step == 0


def test_legacy_start_uses_same_objective_inputs_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """旧 prepare_episode 仍只准备一次目标工厂/冻结输入，World 与组合共享同对象。"""
    calls: list[tuple[Any, Any]] = []
    real = preparation_module.prepare_episode_objective

    def counting(**kwargs: Any) -> tuple[Any, Any]:
        factory, inputs = real(**kwargs)
        calls.append((factory, inputs))
        return factory, inputs

    monkeypatch.setattr(
        preparation_module, "prepare_episode_objective", counting,
    )
    prep = prepare_episode(_make_config())
    assert len(calls) == 1
    factory, inputs = calls[0]
    assert prep.objective_factory is factory
    assert prep.objective_inputs is inputs
    # 旧路径组合出的快照仍保留 World 的全部事实（同一批对象身份）。
    assert prep.hit_info is not None


def test_unbound_world_never_reads_candidate_mpc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """执行端以无 MPC 对象构造：只读安全诊断，不触碰候选规划器事实。

    S2 契约：执行端不再绑定/反查规划器。首输入 Tube 只经
    ``install_initial_hitting_tube`` 交付一次（首次显式 ``None`` 也计一次、
    重复安装报错）；执行窗口只来自 ``prepare_execution_step`` 显式交付的
    只读目标，普通执行在无准备时严格拒绝。
    """
    from src.ilqt.components.sim_component import SimComponent
    from tests.test_active_dof_addressing import (
        _NU as _FAKE_NU,
    )
    from tests.test_active_dof_addressing import (
        _FakeR1DExecutionEnv,
    )

    def _build_sim(initial_hitting_tube: object | None) -> Any:
        env = _FakeR1DExecutionEnv()
        return SimComponent(
            env=env,
            robot_limits=SimpleNamespace(
                qdot_max=np.full(_FAKE_NU, 10.0),
            ),
            init_q=np.zeros(env.NQ),
            is_position_mode=False,
            hard_x_body_ids=[],
            initial_hitting_tube=initial_hitting_tube,
            tube_cfg=SimpleNamespace(),  # prediction_facts 不读 tube 配置
            dt=env.dt,
        )

    sim = _build_sim(None)
    facts = sim.prediction_facts()
    # S4：无已交付执行目标时 k_hit=None，不得以 0/99 伪装窗口。
    assert facts.k_hit is None
    with pytest.raises(RuntimeError):
        sim.execute(np.zeros(_FAKE_NU))
    # 首输入恰好一次交付；首次显式 None 也计一次真实交付。
    sim.install_initial_hitting_tube(None)
    with pytest.raises(RuntimeError):
        sim.install_initial_hitting_tube(None)
    # 执行窗口只来自显式准备的目标（与规划器对象无关）。
    sim.prepare_execution_step(
        ExecutionTarget(
            k_hit=12,
            p_hit=np.array([0.2, -0.1, 1.0]),
            n_des=np.array([0.0, 1.0, 0.0]),
        )
    )
    assert sim.prediction_facts().k_hit == 12
    # 构造阶段已提供非空 Tube 的路径不得被 timed 首输入入口覆盖。
    prefilled = _build_sim(SimpleNamespace())
    with pytest.raises(RuntimeError):
        prefilled.install_initial_hitting_tube(None)


# ── S4：无计划物理步进、等待/停止相位与有限恢复 None 语义 ─────────────


class _FakeFilterEnv:
    """PredictiveSafetyFilter 无真实 MjModel 的有限恢复回放替身。"""

    def __init__(self, nq: int = 3, nu: int = 3, dt: float = 0.01) -> None:
        self.NQ = nq
        self.NU = nu
        self.NX = 2 * nq
        self.NV = nu
        self.dt = dt
        self.control_range = np.tile(
            np.array([-10.0, 10.0], dtype=np.float64), (nu, 1)
        )
        self.data = SimpleNamespace(ncon=0)

    def step_from_state(self, arm_state: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray(arm_state, dtype=np.float64).copy()


def _make_limits(nq: int = 3) -> Any:
    from src.ilqt.robot_limits import RobotLimits

    return RobotLimits(
        q_lower=np.full(nq, -3.0),
        q_upper=np.full(nq, 3.0),
        qdot_max=np.full(nq, 1.0),
        qddot_max=np.full(nq, 100.0),
        u_min=np.full(nq, -50.0),
        u_max=np.full(nq, 50.0),
    )


def test_timed_braking_continuation_uses_none_after_first_step(monkeypatch):
    """timed 有限恢复：候选步用当前窗口事实，进入制动续段后 k_hit=None。"""
    import src.ilqt.components.predictive_safety as safety_module
    from src.ilqt.components.predictive_safety import (
        PredictiveSafetyFilter,
        RecoveryWindow,
    )

    calls: list[int | None] = []

    def fake_strict_braking_check(
        x_prev, x_next, u_try, limits, dt, k_hit_remaining=99, env=None,
        actuator_mode=0,
    ):
        calls.append(k_hit_remaining)
        return True, ""

    monkeypatch.setattr(safety_module, "strict_braking_check", fake_strict_braking_check)
    env = _FakeFilterEnv(nq=3)
    safety = PredictiveSafetyFilter(
        env,
        _make_limits(3),
        is_position_mode=True,
        arm_nq=3,
        enable_x_wall=False,
        recovery_tail_control=lambda arm: np.zeros(3, dtype=np.float64),
        x_wall_body_names=(),
    )
    safety.k_hit_remaining = 11
    safety.set_timed_braking_continuation(True)
    reason = safety._finite_recovery_reason(
        np.zeros(3), np.zeros(6), RecoveryWindow(0, 3, 0)
    )
    assert reason is None
    # R1-06：timed 相位全程禁止把真实窗口倒计时当作终段豁免预算；
    # 候选步与制动续段一律以 None（无窗口）验证，仅做限位/接触检查。
    assert calls == [None, None, None]


def test_zero_tail_does_not_skip_finite_recovery(monkeypatch):
    """remaining_post_hit_steps=0 时仍须执行有限恢复检查（不跳过）。"""
    import src.ilqt.components.predictive_safety as safety_module
    from src.ilqt.components.predictive_safety import (
        PredictiveSafetyFilter,
        RecoveryWindow,
    )

    calls: list[int | None] = []

    def fake_strict_braking_check(
        x_prev, x_next, u_try, limits, dt, k_hit_remaining=99, env=None,
        actuator_mode=0,
    ):
        calls.append(k_hit_remaining)
        return True, ""

    monkeypatch.setattr(safety_module, "strict_braking_check", fake_strict_braking_check)
    env = _FakeFilterEnv(nq=3)
    safety = PredictiveSafetyFilter(
        env,
        _make_limits(3),
        is_position_mode=True,
        arm_nq=3,
        enable_x_wall=False,
        recovery_tail_control=lambda arm: np.zeros(3, dtype=np.float64),
        x_wall_body_names=(),
    )
    safety.k_hit_remaining = 4
    safety.set_timed_braking_continuation(True)
    reason = safety._finite_recovery_reason(
        np.zeros(3), np.zeros(6), RecoveryWindow(0, 1, 0)
    )
    assert reason is None
    # R1-06：timed 候选步不把真实倒计时当豁免预算（None 仍做限位/接触/
    # 续段有限预算检查）；window=(0,1,0) 时仅候选一步参与硬检查。
    assert calls == [None]


def test_unplanned_step_shares_physics_with_planned_execute():
    """无计划步进与普通 execute 共用同一物理步/接触/记录原语（不读规划器）。"""
    from src.ilqt.components.sim_component import SimComponent
    from src.ilqt.tube_types import TubeConfig
    from tests.test_active_dof_addressing import _FakeR1DExecutionEnv

    def build() -> Any:
        env = _FakeR1DExecutionEnv()
        return SimComponent(
            env=env,
            robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
            init_q=np.zeros(_NU),
            is_position_mode=True,
            hard_x_body_ids=[],
            initial_hitting_tube=None,
            tube_cfg=TubeConfig(),
            dt=env.dt,
        )

    planned = build()
    # 普通 execute 只消费本步显式准备的目标（真实窗口数值）。
    planned.prepare_execution_step(
        ExecutionTarget(
            k_hit=2,
            p_hit=np.array([0.25, 0.0, 1.0]),
            n_des=np.array([0.0, -1.0, 0.0]),
        )
    )
    unplanned = build()
    u_cmd = np.linspace(0.1, 0.7, _NU)

    planned.execute(u_cmd)
    unplanned.execute_unplanned(
        u_cmd, control_source="startup_hold", physical_step=0
    )

    np.testing.assert_array_equal(planned.X_history[0], unplanned.X_history[0])
    np.testing.assert_array_equal(planned.U_history[0], unplanned.U_history[0])
    np.testing.assert_array_equal(
        planned.ball_pos_history[0], unplanned.ball_pos_history[0]
    )
    np.testing.assert_array_equal(
        planned.ball_vel_history[0], unplanned.ball_vel_history[0]
    )
    np.testing.assert_array_equal(
        planned.tcp_speed_history[0], unplanned.tcp_speed_history[0]
    )
    np.testing.assert_array_equal(planned.tau_history[0], unplanned.tau_history[0])
    assert len(planned.distances_history) == len(unplanned.distances_history) == 1
    # 已准备目标给出真实窗口；无计划相位不得读取任何目标/窗口事实。
    assert planned.prediction_facts().k_hit == 2
    assert unplanned.prediction_facts().k_hit is None
    assert unplanned.prediction_facts().step == 1
    # 物理步计数推进、逻辑控制步计数不推进（等待/停止相位由物理步驱动）。
    assert unplanned._physical_step == 1
    assert unplanned._step_count == 0


def test_unplanned_requires_known_control_source():
    """execute_unplanned 只接受规范列出的三种控制来源，且步号必须一致。"""
    from src.ilqt.components.sim_component import SimComponent
    from src.ilqt.tube_types import TubeConfig
    from tests.test_active_dof_addressing import _FakeR1DExecutionEnv

    env = _FakeR1DExecutionEnv()
    comp = SimComponent(
        env=env,
        robot_limits=SimpleNamespace(qdot_max=np.full(_NU, 10.0)),
        init_q=np.zeros(_NU),
        is_position_mode=True,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
    )
    with pytest.raises(ValueError):
        comp.execute_unplanned(np.zeros(_NU), control_source="unknown", physical_step=0)
    with pytest.raises(RuntimeError):
        comp.execute_unplanned(
            np.zeros(_NU), control_source="startup_hold", physical_step=3
        )



# ── S5：timed runner 驱动（虚拟延迟/有限发球/停止观察） ──


class _TimedFakeExecutor:
    """runner 级替身执行器：物理步只记录，不加载 MuJoCo。"""

    def __init__(self, *, cancel_after: int | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._physical_step = 0
        self.cancel_after = cancel_after
        self.cancellation = None
        # S2：首输入只经 install_initial_hitting_tube 交付；本步执行目标只经
        # prepare_execution_step 显式准备，替身只记录、不改变控制/停止断言。
        self.installed: list[object] = []
        self.prepared: list[tuple[object, str | None, int | None]] = []
        self.contact_summary: dict[str, object] = {
            "events": [],
            "physical_hit_type": None,
        }
        # S2：观察相位/事实只经公开入口消费；替身显式实现并记录调用，
        # 用于断言 runner 不再穿透 _env/contact_observer。
        self.phase_calls: list[tuple[str, bool | None]] = []
        self.fact_reads = 0
        self.observation_facts: dict[str, bool] = {}

    def install_initial_hitting_tube(self, tube: object) -> None:
        """记录 timed 首输入交付（显式 None 也计一次真实交付）。"""
        self.installed.append(tube)

    def prepare_execution_step(
        self,
        target: object,
        *,
        phase: str | None = None,
        physical_step: int | None = None,
    ) -> None:
        """记录本步执行目标与相位事实；不改变执行/停止行为。"""
        self.prepared.append((target, phase, physical_step))

    def get_arm_state(self) -> np.ndarray:
        return np.concatenate([np.full(_NU, 0.5), np.zeros(_NU)])

    def hold_target(self, arm_state: np.ndarray) -> np.ndarray:
        return np.asarray(arm_state, dtype=float)[:_NU].copy()

    def wait_hold_control(
        self, arm_state: np.ndarray, *, q_hold: np.ndarray
    ) -> np.ndarray:
        return np.asarray(q_hold, dtype=float).copy()

    def stop_braking_control(self, arm_state: np.ndarray) -> np.ndarray:
        return np.full(_NU, -0.1)

    @property
    def execution_stop_reason(self) -> str | None:
        return None

    # S2：公开观察接口（runner 只消费这三项，不再定位 _env/观察器）。
    def begin_execution_phase(self, *, timed_serving: bool = False) -> None:
        """记录公开执行相位入口（timed_serving 由 runner 显式声明）。"""
        self.phase_calls.append(("execution", bool(timed_serving)))

    def begin_recovery_phase(self) -> bool:
        """记录公开恢复相位入口；返回是否真实推进（替身恒推进 True）。"""
        self.phase_calls.append(("recovery", None))
        return True

    def get_observation_facts(self) -> dict[str, bool]:
        """返回只读观察事实副本（默认无观察器 → 空字典，不新增键）。"""
        self.fact_reads += 1
        return dict(self.observation_facts)

    def execute(self, u: np.ndarray) -> None:
        self._record("planned")

    def execute_unplanned(
        self,
        u: np.ndarray,
        *,
        control_source: str,
        physical_step: int,
    ) -> None:
        assert int(physical_step) == self._physical_step
        self._record(control_source)

    def _record(self, source: str) -> None:
        self.calls.append({"source": source, "physical_step": self._physical_step})
        self._physical_step += 1
        if (
            self.cancel_after is not None
            and self.cancellation is not None
            and len(self.calls) >= self.cancel_after
        ):
            self.cancellation._cancelled = True

    def get_metrics(self) -> dict[str, object]:
        return {"contact_summary": dict(self.contact_summary)}


class _TimedFakeSafety:
    def __init__(self) -> None:
        self.windows: list[object] = []
        self.timed_enabled: bool | None = None

    def set_recovery_window(self, window: object) -> None:
        self.windows.append(window)

    def set_timed_braking_continuation(self, enabled: bool) -> None:
        self.timed_enabled = bool(enabled)

    def bind_execution_physics(self, view: object) -> None:
        self.view = view

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        return np.asarray(u_cmd, dtype=float).copy(), True


class _TimedFakePerception:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def get_ball_state(self, step: int = 0):
        return np.array([0.0, 1.0, 0.0]), np.array([0.0, -3.0, 0.0])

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


class _TimedFakeMpc:
    def __init__(
        self,
        *,
        stop_at: int | None = None,
        stop_reason: str | None = None,
        done_at: int | None = None,
    ) -> None:
        self._config = SimpleNamespace(total_horizon=40)
        self._replan_mode = SimpleNamespace(
            request_log=[],
            advance_to=lambda runtime_s: None,
            is_busy=lambda: False,
        )
        self.activations: list[dict[str, object]] = []
        self.accepted_steps: list[int] = []
        self.step_calls = 0
        self.stopped = False
        self.stop_calls = 0
        self.timed_stop_reason: str | None = None
        self._stop_at = stop_at
        self._stop_reason = stop_reason
        self._done_at = done_at

    def activate_timed_serving(
        self,
        release_runtime_s: float,
        *,
        physical_step: int = 0,
        main_cutoff_step: int | None = None,
        first_response_pending: bool = True,
    ) -> None:
        self.activations.append(
            {
                "release_runtime_s": float(release_runtime_s),
                "physical_step": int(physical_step),
                "main_cutoff_step": main_cutoff_step,
                "first_response_pending": bool(first_response_pending),
            }
        )

    def accept_timed_result(
        self,
        result: object,
        *,
        physical_step: int,
        host_runtime_s: float | None = None,
    ) -> str:
        del result, host_runtime_s
        self.accepted_steps.append(int(physical_step))
        return "applied"

    def step(self, ball_pos, ball_vel, arm_state, *, physical_step=None,
             ball_estimate=None):
        del ball_estimate
        # R1-03：timed 宿主显式传入发球后绝对物理步；fake 记录以便断言。
        self.physical_steps: list[int | None] = getattr(
            self, "physical_steps", []
        )
        self.physical_steps.append(physical_step)
        n = self.step_calls
        self.step_calls += 1
        phase = "near"
        control_source = "accepted_plan"
        if self._stop_at is not None and n >= self._stop_at:
            phase = "policy_stop"
            self.timed_stop_reason = self._stop_reason
        elif self._done_at is not None and n >= self._done_at:
            phase = "done"
            control_source = "hold"
        # active 计划步交付真实窗口数值的执行目标；停止/收尾相位允许 None。
        execution_target = (
            ExecutionTarget(
                k_hit=7,
                p_hit=np.array([0.0, -0.5, 1.2]),
                n_des=np.array([0.0, 1.0, 0.0]),
            )
            if control_source == "accepted_plan"
            else None
        )
        if execution_target is not None:
            self._last_execution_target = execution_target
        return SimpleNamespace(
            phase=phase,
            control_source=control_source,
            plan_id=n + 1,
            accepted_buffer_index=0,
            u_cmd=np.full(_NU, 0.01),
            execution_target=execution_target,
        )

    def execution_target_snapshot(self) -> object | None:
        """返回最近一次 active 计划步交付的只读执行目标快照。"""
        return getattr(self, "_last_execution_target", None)

    def stop(self) -> None:
        self.stopped = True
        self.stop_calls += 1

    def diagnostic_snapshot(self) -> dict[str, object]:
        return {"step_calls": self.step_calls}


class _TimedResponse(InitialResponse):
    """真实 InitialResponse 子类：只记录 release 调用（测试观测用）。

    S2：响应替身以真实 ``InitialResponse`` 承载轻量事实，不在 tests 重复
    实现资源交接协议；``released`` 仅保留给既有断言观测。
    """

    def __init__(
        self,
        *,
        release_runtime_s: float | None,
        outcome: str = "ok",
        mpc: object | None = None,
        preparation_wall_s: float = 0.01,
    ) -> None:
        self.released = False
        super().__init__(
            target=SimpleNamespace(initial_hitting_tube=None),
            mpc=mpc,
            request=None if mpc is None else SimpleNamespace(),
            result=None if mpc is None else SimpleNamespace(outcome=outcome),
            outcome=outcome,
            release_runtime_s=release_runtime_s,
            error=None if outcome == "ok" else f"timed_first_response_{outcome}",
            preparation_wall_s=preparation_wall_s,
        )

    def release(self) -> Any:
        package = super().release()
        if package is not None:
            self.released = True
        return package


class _TimedCancellation:
    def __init__(self) -> None:
        self._cancelled = False

    def is_cancelled(self) -> bool:
        return self._cancelled


def _make_timed_runner(
    *,
    executor=None,
    safety=None,
    timing=None,
    perception=None,
    on_done_hooks=None,
):
    from src.ilqt.episode_runner import EpisodeRunner

    executor = executor if executor is not None else _TimedFakeExecutor()
    safety = safety if safety is not None else _TimedFakeSafety()
    runner = EpisodeRunner(
        mpc=None,
        perception=(
            perception if perception is not None else _TimedFakePerception()
        ),
        safety=safety,
        executor=executor,
        on_done_hooks=on_done_hooks,
    )
    return runner, executor, safety


class _RaisingInstallExecutor(_TimedFakeExecutor):
    """首输入安装抛错：验证接管后安装失败保留原异常并只 stop 一次。"""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._install_error = error

    def install_initial_hitting_tube(self, tube: object) -> None:
        del tube
        raise self._install_error


class _RaisingActivateMpc(_TimedFakeMpc):
    """activate_timed_serving 抛错：验证发球激活失败保留原异常并只 stop 一次。"""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._activate_error = error

    def activate_timed_serving(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise self._activate_error


def test_timed_parameter_validation_failure_leaves_response_to_caller() -> None:
    """S2：纯参数校验失败不取得响应资源，响应仍归调用方可交付。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    candidate = _CountingCandidate()
    response = _make_initial_response(mpc=candidate, release_runtime_s=0.0)
    runner, _executor, _safety = _make_timed_runner()

    with pytest.raises(ValueError):
        runner.run_timed(
            response=response,
            timing=TimingExperimentSpec(None, 0.0, (0.0,), "jt"),
            serve_runtime_s=0.0,
            observation_steps=0,
            main_cutoff_step=40,
            dt=0.1,
        )

    assert candidate.stop_calls == 0
    response.advance_to(0.0)
    package = response.release()
    assert package is not None
    assert package.mpc is candidate
    assert response.take_controller() is candidate


@pytest.mark.parametrize("failure", ("install", "activate"))
def test_timed_handoff_failure_preserves_original_error_and_stops_once(
    failure: str,
) -> None:
    """S2：接管后 install/activate 抛错只 stop 一次，原异常对象原样保留。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    error = RuntimeError(f"{failure} boom")
    mpc = _RaisingActivateMpc(error) if failure == "activate" else _TimedFakeMpc()
    executor = (
        _RaisingInstallExecutor(error) if failure == "install" else _TimedFakeExecutor()
    )
    runner, _executor, _safety = _make_timed_runner(executor=executor)
    response = _TimedResponse(release_runtime_s=0.0, mpc=mpc)

    with pytest.raises(RuntimeError) as caught:
        runner.run_timed(
            response=response,
            timing=TimingExperimentSpec(None, 0.0, (0.0,), "jt"),
            serve_runtime_s=0.0,
            observation_steps=4,
            main_cutoff_step=40,
            dt=0.1,
        )

    assert caught.value is error
    # 接管后 clean-up 只属于 Runner：恰好一次 stop，响应 close 不再重复。
    assert mpc.stop_calls == 1


# ── R1-fix R1-01：run_timed 已取得资源后的异常/清理覆盖 ──


def _timed_spec() -> Any:
    """R1-fix 紧凑 spec：W 由调用方传入，首响应延迟由响应 D0 决定。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    return TimingExperimentSpec(None, 0.0, (0.0,), "jt")


class _RaisingResetPerception(_TimedFakePerception):
    """感知 reset 抛错：主 try 内、预建响应尚未交付时的清理边界。"""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    def reset(self) -> None:
        raise self._error


class _RaisingEstimatePerception(_TimedFakePerception):
    """初始估计读取抛错：非工厂路径的主 try 内读取边界。"""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        del step, state_at
        raise self._error


class _DelayedEstimatePerception(_TimedFakePerception):
    """前 ``none_calls`` 次估计读取返回 None，随后返回固定估计（晚到工厂分支）。"""

    def __init__(self, *, none_calls: int = 1) -> None:
        super().__init__()
        self._none_calls = int(none_calls)
        self.estimate_calls = 0

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        self.estimate_calls += 1
        if self.estimate_calls <= self._none_calls:
            return None
        return super().get_ball_estimate(step=step, state_at=state_at)


class _NoBallPerception(_TimedFakePerception):
    """初始观测无球：验证 no_ball 早退不把未交付响应当正常收尾。"""

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        del step, state_at
        return None


class _RaisingArmStateExecutor(_TimedFakeExecutor):
    """执行器初态读取抛错：主 try 内、预建响应尚未交付。"""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    def get_arm_state(self) -> np.ndarray:
        raise self._error


class _RaisingReleaseResponse(_TimedResponse):
    """release 抛错：交付未完成，响应仍持有候选。"""

    def __init__(
        self,
        *,
        release_runtime_s: float | None,
        mpc: object,
        error: BaseException,
    ) -> None:
        super().__init__(release_runtime_s=release_runtime_s, mpc=mpc)
        self._error = error

    def release(self) -> Any:
        raise self._error


class _RaisingCloseResponse(_TimedResponse):
    """close 在正常关闭候选后再抛错：验证主异常不被清理失败覆盖。"""

    def __init__(
        self,
        *,
        release_runtime_s: float | None,
        mpc: object,
        error: BaseException,
    ) -> None:
        super().__init__(release_runtime_s=release_runtime_s, mpc=mpc)
        self._error = error

    def close(self) -> None:
        super().close()
        raise self._error


class _RaisingAcceptMpc(_TimedFakeMpc):
    """accept_timed_result 抛错：保留原异常且不接管候选。"""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error
        self.accept_calls = 0

    def accept_timed_result(
        self,
        result: object,
        *,
        physical_step: int,
        host_runtime_s: float | None = None,
    ) -> str:
        del result, physical_step, host_runtime_s
        self.accept_calls += 1
        raise self._error


class _RaisingAcceptStopMpc(_TimedFakeMpc):
    """accept 抛主异常，stop 记录一次并可再抛清理异常（同时失败场景）。"""

    def __init__(
        self,
        accept_error: BaseException,
        stop_error: BaseException | None = None,
    ) -> None:
        super().__init__()
        self._accept_error = accept_error
        self._stop_error = stop_error

    def accept_timed_result(
        self,
        result: object,
        *,
        physical_step: int,
        host_runtime_s: float | None = None,
    ) -> str:
        del result, physical_step, host_runtime_s
        raise self._accept_error

    def stop(self) -> None:
        self.stop_calls += 1
        if self._stop_error is not None:
            raise self._stop_error


class _RecordingStopMpc(_TimedFakeMpc):
    """stop 记录共享事件序列；可让 stop 自身抛错（正常收尾失败）。"""

    def __init__(
        self,
        events: list[str],
        error: BaseException | None = None,
    ) -> None:
        super().__init__()
        self._events = events
        self._error = error

    def stop(self) -> None:
        self.stop_calls += 1
        self._events.append("stop")
        if self._error is not None:
            raise self._error


class _RecordingMetricsExecutor(_TimedFakeExecutor):
    """get_metrics 记录共享事件序列；可抛 BaseException（metrics 汇总失败）。"""

    def __init__(
        self,
        events: list[str],
        error: BaseException | None = None,
    ) -> None:
        super().__init__()
        self._events = events
        self._error = error
        self.get_metrics_calls = 0

    def get_metrics(self) -> dict[str, object]:
        self.get_metrics_calls += 1
        self._events.append("metrics")
        if self._error is not None:
            raise self._error
        return super().get_metrics()


@pytest.mark.parametrize("site", ("reset", "arm_state", "initial_read"))
def test_timed_prologue_exception_closes_prebuilt_response_once(
    site: str,
) -> None:
    """R1-01：预建响应在 reset/初态读取/初始读取故障时恰一次关闭。"""
    error = KeyboardInterrupt(f"{site} boom")
    candidate = _CountingCandidate()
    response = _TimedResponse(release_runtime_s=0.0, mpc=candidate)
    done: list[str] = []
    perception: Any = _TimedFakePerception()
    executor: _TimedFakeExecutor = _TimedFakeExecutor()
    if site == "reset":
        perception = _RaisingResetPerception(error)
    elif site == "arm_state":
        executor = _RaisingArmStateExecutor(error)
    else:
        perception = _RaisingEstimatePerception(error)
    runner, executor, _safety = _make_timed_runner(
        executor=executor,
        perception=perception,
        on_done_hooks=[lambda _view: done.append("done")],
    )

    with pytest.raises(KeyboardInterrupt) as caught:
        runner.run_timed(
            response=response,
            timing=_timed_spec(),
            serve_runtime_s=0.0,
            observation_steps=2,
            main_cutoff_step=40,
            dt=0.1,
        )

    assert caught.value is error
    assert candidate.stop_calls == 1
    # 未交付、未安装首输入、未执行、未进入正常 on_done 收尾。
    assert response.released is False
    assert executor.installed == []
    assert executor.calls == []
    assert done == []
    assert runner._mpc is None


def test_timed_no_ball_early_exit_does_not_run_done_hooks() -> None:
    """R1-01：no_ball 早退只关闭未交付响应，不调用 on_done。"""
    candidate = _CountingCandidate()
    response = _TimedResponse(release_runtime_s=0.2, mpc=candidate)
    done: list[str] = []
    runner, executor, _safety = _make_timed_runner(
        perception=_NoBallPerception(),
        on_done_hooks=[lambda _view: done.append("done")],
    )

    metrics = runner.run_timed(
        response=response,
        timing=_timed_spec(),
        serve_runtime_s=0.0,
        observation_steps=2,
        main_cutoff_step=40,
        dt=0.1,
    )

    assert metrics["stop_reason"] == "no_ball"
    assert metrics["error"] == "no_ball"
    assert metrics["total_steps"] == 0
    assert candidate.stop_calls == 1
    assert response.released is False
    assert executor.installed == []
    assert executor.calls == []
    assert done == []


@pytest.mark.parametrize(
    ("branch", "invalid_release", "expected_message"),
    (
        pytest.param("first_frame", None, "W=None", id="first_frame"),
        pytest.param("late", -1.0, "release_runtime_s", id="late"),
    ),
)
def test_timed_factory_return_validation_fault_closes_response_once(
    branch: str,
    invalid_release: float | None,
    expected_message: str,
) -> None:
    """R1-01：工厂返回后的校验故障覆盖首帧/晚到两分支，候选恰一次关闭。"""
    created: list[_TimedResponse] = []
    candidate = _CountingCandidate()
    perception: Any = (
        _TimedFakePerception()
        if branch == "first_frame"
        else _DelayedEstimatePerception()
    )
    done: list[str] = []

    def _factory(*_args: object) -> _TimedResponse:
        response = _TimedResponse(
            release_runtime_s=invalid_release, mpc=candidate
        )
        created.append(response)
        return response

    runner, executor, _safety = _make_timed_runner(
        perception=perception,
        on_done_hooks=[lambda _view: done.append("done")],
    )
    with pytest.raises(ValueError) as caught:
        runner.run_timed(
            first_response_factory=_factory,
            timing=_timed_spec(),
            serve_runtime_s=(None if branch == "first_frame" else 0.0),
            observation_steps=2,
            main_cutoff_step=40,
            dt=0.1,
        )

    assert expected_message in str(caught.value)
    assert len(created) == 1
    assert candidate.stop_calls == 1
    assert created[0].released is False
    assert executor.installed == []
    assert executor.calls == []
    assert done == []
    assert runner._mpc is None


@pytest.mark.parametrize("site", ("release", "accept"))
def test_timed_release_or_accept_fault_preserves_original_and_stops_once(
    site: str,
) -> None:
    """R1-01：release/accept 抛 BaseException 保留原对象，候选恰一次关闭。"""
    error = KeyboardInterrupt(f"{site} boom")
    done: list[str] = []
    if site == "release":
        mpc: _TimedFakeMpc = _TimedFakeMpc()
        response: _TimedResponse = _RaisingReleaseResponse(
            release_runtime_s=0.0, mpc=mpc, error=error
        )
    else:
        mpc = _RaisingAcceptMpc(error)
        response = _TimedResponse(release_runtime_s=0.0, mpc=mpc)
    runner, executor, _safety = _make_timed_runner(
        on_done_hooks=[lambda _view: done.append("done")],
    )

    with pytest.raises(KeyboardInterrupt) as caught:
        runner.run_timed(
            response=response,
            timing=_timed_spec(),
            serve_runtime_s=0.0,
            observation_steps=2,
            main_cutoff_step=40,
            dt=0.1,
        )

    assert caught.value is error
    assert mpc.stop_calls == 1
    assert executor.installed == []
    assert executor.calls == []
    assert done == []
    if site == "release":
        # 交付未完成；未进入 accept/activate。
        assert response.released is False
        assert mpc.activations == []
        assert mpc.accepted_steps == []
    else:
        # 交付已完成（release 事实保留），但未接纳、未安装首输入、未激活。
        assert response.released is True
        assert mpc.activations == []
        assert mpc.accepted_steps == []


@pytest.mark.parametrize(
    ("site", "cleanup"),
    (
        pytest.param("reset", "stop_fails", id="reset-stop-fails"),
        pytest.param("reset", "close_fails", id="reset-close-fails"),
        pytest.param("accept", "stop_fails", id="accept-stop-fails"),
        pytest.param("accept", "close_fails", id="accept-close-fails"),
    ),
)
def test_timed_primary_exception_survives_cleanup_failure(
    site: str, cleanup: str
) -> None:
    """R1-01：主异常为 BaseException 且清理同时失败时仍保留原异常/一次清理。"""
    primary = KeyboardInterrupt(f"{site} primary")
    cleanup_error = RuntimeError(f"{cleanup} boom")
    done: list[str] = []
    stop_error = cleanup_error if cleanup == "stop_fails" else None
    if site == "reset":
        candidate = _CountingCandidate(
            fail_stop=(cleanup == "stop_fails")
        )
        response: _TimedResponse
        if cleanup == "close_fails":
            response = _RaisingCloseResponse(
                release_runtime_s=0.0, mpc=candidate, error=cleanup_error
            )
        else:
            response = _TimedResponse(release_runtime_s=0.0, mpc=candidate)
        perception: Any = _RaisingResetPerception(primary)
    else:
        candidate = _RaisingAcceptStopMpc(primary, stop_error)
        if cleanup == "close_fails":
            response = _RaisingCloseResponse(
                release_runtime_s=0.0, mpc=candidate, error=cleanup_error
            )
        else:
            response = _TimedResponse(release_runtime_s=0.0, mpc=candidate)
        perception = _TimedFakePerception()
    runner, executor, _safety = _make_timed_runner(
        perception=perception,
        on_done_hooks=[lambda _view: done.append("done")],
    )

    with pytest.raises(KeyboardInterrupt) as caught:
        runner.run_timed(
            response=response,
            timing=_timed_spec(),
            serve_runtime_s=0.0,
            observation_steps=2,
            main_cutoff_step=40,
            dt=0.1,
        )

    assert caught.value is primary
    assert candidate.stop_calls == 1
    assert executor.installed == []
    assert executor.calls == []
    assert done == []


@pytest.mark.parametrize("failure", ("stop", "done_hook", "metrics"))
def test_timed_normal_cleanup_order_and_no_double_stop(failure: str) -> None:
    """R1-01：正常 stop→on_done→metrics 次序保留，任一失败不二次 stop。"""
    events: list[str] = []
    errors: dict[str, BaseException] = {
        "stop": RuntimeError("stop boom"),
        "done_hook": RuntimeError("done boom"),
        "metrics": KeyboardInterrupt("metrics boom"),
    }
    error = errors[failure]
    mpc = _RecordingStopMpc(
        events, error if failure == "stop" else None
    )
    executor = _RecordingMetricsExecutor(
        events, error if failure == "metrics" else None
    )

    def _done_hook(_view: object) -> None:
        events.append("done")
        if failure == "done_hook":
            raise error

    runner, executor, _safety = _make_timed_runner(
        executor=executor, on_done_hooks=[_done_hook]
    )
    response = _TimedResponse(release_runtime_s=0.0, mpc=mpc)

    with pytest.raises(type(error)) as caught:
        runner.run_timed(
            response=response,
            timing=_timed_spec(),
            serve_runtime_s=0.0,
            observation_steps=2,
            main_cutoff_step=40,
            dt=0.1,
        )

    assert caught.value is error
    assert mpc.stop_calls == 1
    assert len(executor.calls) == 2
    if failure == "stop":
        assert events == ["stop"]
    elif failure == "done_hook":
        assert events == ["stop", "done"]
        assert executor.get_metrics_calls == 0
    else:
        assert events == ["stop", "done", "metrics"]
        assert executor.get_metrics_calls == 1


def test_finite_release_happens_while_first_plan_busy():
    """有限等待到期发球；D0 未到时只做无计划 WAIT，D0 到期才安装首输入/接纳。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    timing = TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.2,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )
    mpc = _TimedFakeMpc()
    response = _TimedResponse(release_runtime_s=0.2, mpc=mpc)
    runner, executor, _safety = _make_timed_runner()
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.05,
        observation_steps=6,
        main_cutoff_step=40,
        dt=0.1,
        plan_deadline_step=40,
    )
    assert metrics["served"] is True
    assert metrics["serve_runtime_s"] == pytest.approx(0.05)
    assert metrics["release_physical_step"] == 2
    assert executor.calls[0]["source"] == "startup_hold"
    assert executor.calls[1]["source"] == "startup_hold"
    assert all(call["source"] == "planned" for call in executor.calls[2:])
    assert metrics["total_steps"] == 6
    assert metrics["observation_complete"] is True
    # R2-11：fake 控制器从未返回 done，观察窗口结束只表示观察完整，
    # 真实规划终态仍是“未结束”（mpc_done=False，stop_reason=max_steps）。
    assert metrics["stop_reason"] == "max_steps"
    assert metrics["mpc_done"] is False
    # 延迟激活使用发球后的绝对物理步，而不是把时间轴重置为 0。
    assert mpc.activations[-1]["physical_step"] == 2
    assert mpc.accepted_steps == [2]
    # S2：applied 接管后由 Runner 唯一负责停止，正常收尾恰一次。
    assert mpc.stop_calls == 1


@pytest.mark.parametrize(
    ("delay_s", "serve_s"),
    (
        pytest.param(0.2, 0.5, id="D0_lt_W"),
        pytest.param(0.5, 0.5, id="D0_eq_W"),
        pytest.param(0.8, 0.5, id="D0_gt_W"),
        pytest.param(0.2, None, id="W_none"),
    ),
)
def test_virtual_events_are_identical_without_host_wait(
    delay_s: float,
    serve_s: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2/R1-03：D0/W 的虚拟事件与完整控制序列不随准备墙钟改变。

    覆盖 D0<W、D0=W、D0>W 与 W=None；同一用例内对比
    ``preparation_wall_s`` 为 0/0.01/5 的三次运行：发球/可见/停止事实与
    完整 ``timed_control_trace``（控制来源/计划/物理步/时间边界）逐项相等；
    准备墙钟只作为证据，宿主不得为虚拟等待而 sleep。
    """
    from src.ilqt.plan_timing import TimingExperimentSpec

    def _forbidden_sleep(_seconds: float) -> None:
        raise AssertionError("timed 虚拟等待不得调用 time.sleep")

    monkeypatch.setattr("time.sleep", _forbidden_sleep)
    serve_at = delay_s if serve_s is None else serve_s
    expected_release_step = (
        0 if delay_s <= serve_at else round((delay_s - serve_at) / 0.1)
    )
    traces: list[list[dict[str, object]]] = []
    for preparation_wall_s in (0.0, 0.01, 5.0):
        timing = TimingExperimentSpec(serve_s, delay_s, (0.0,), "jt")
        mpc = _TimedFakeMpc()
        response = _TimedResponse(
            release_runtime_s=delay_s,
            mpc=mpc,
            preparation_wall_s=preparation_wall_s,
        )
        runner, executor, _safety = _make_timed_runner()
        metrics = runner.run_timed(
            response=response,
            timing=timing,
            serve_runtime_s=serve_s,
            observation_steps=4,
            main_cutoff_step=40,
            dt=0.1,
        )
        assert metrics["served"] is True
        assert metrics["release_physical_step"] == expected_release_step
        assert mpc.activations[0]["physical_step"] == expected_release_step
        assert len(executor.calls) == 4
        assert len(metrics["timed_control_trace"]) == 4
        # R2-05：控制/轨迹时间边界统一为 serve + n·dt（首步 n=0）。
        assert metrics["timed_control_trace"][0]["runtime_s"] == pytest.approx(
            serve_at
        )
        assert metrics["stop_reason"] == "max_steps"
        assert metrics["mpc_done"] is False
        traces.append(metrics["timed_control_trace"])
    # R1-03：完整控制序列（含来源/计划/物理步）跨准备墙钟逐项相等，
    # 不仅是长度/首步 runtime。
    assert traces[0] == traces[1] == traces[2]


def test_preparation_overrun_real_deadline_prevents_release_without_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2：准备结束已过真实截止时，不释放、不发球、不 sleep。"""
    import time

    from src.ilqt.plan_timing import TimingExperimentSpec

    def _forbidden_sleep(_seconds: float) -> None:
        raise AssertionError("真实截止早于释放边界时不得 sleep")

    monkeypatch.setattr("time.sleep", _forbidden_sleep)
    timing = TimingExperimentSpec(0.5, 0.2, (0.0,), "jt")
    response = _TimedResponse(release_runtime_s=0.2, mpc=_TimedFakeMpc())
    runner, executor, safety = _make_timed_runner()
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.5,
        observation_steps=4,
        main_cutoff_step=40,
        dt=0.1,
        deadline_monotonic=time.monotonic() - 1.0,
    )
    assert response.released is False
    assert metrics["served"] is False
    assert metrics["total_steps"] == 0
    assert metrics["stop_reason"] == "timeout"
    assert executor.calls == []
    assert safety.windows == []


def test_cancelled_after_preparation_prevents_release_and_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2：准备结束后取消仍有效，不释放、不发球。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    def _forbidden_sleep(_seconds: float) -> None:
        raise AssertionError("取消边界不得 sleep")

    monkeypatch.setattr("time.sleep", _forbidden_sleep)
    timing = TimingExperimentSpec(0.5, 0.2, (0.0,), "jt")
    response = _TimedResponse(release_runtime_s=0.2, mpc=_TimedFakeMpc())
    cancel_token = _TimedCancellation()
    cancel_token._cancelled = True
    runner, executor, _safety = _make_timed_runner()
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.5,
        observation_steps=4,
        main_cutoff_step=40,
        dt=0.1,
        cancellation=cancel_token,
    )
    assert response.released is False
    assert metrics["served"] is False
    assert metrics["total_steps"] == 0
    assert metrics["cancelled"] is True
    assert metrics["stop_reason"] == "cancelled"
    assert executor.calls == []


def test_full_observation_window_is_shared_by_policies():
    """JT 与停止策略共用同一完整观察窗口 T。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    stop_timing = TimingExperimentSpec(None, 0.0, (0.0,), "stop")
    jt_timing = TimingExperimentSpec(None, 0.0, (0.0,), "jt")

    stop_runner, stop_executor, _ = _make_timed_runner()
    stop_metrics = stop_runner.run_timed(
        response=_TimedResponse(release_runtime_s=0.0, mpc=_TimedFakeMpc(stop_at=1, stop_reason="plan_exhausted")),
        timing=stop_timing,
        serve_runtime_s=0.0,
        observation_steps=8,
        main_cutoff_step=40,
        dt=0.1,
    )
    jt_runner, jt_executor, _ = _make_timed_runner()
    jt_metrics = jt_runner.run_timed(
        response=_TimedResponse(release_runtime_s=0.0, mpc=_TimedFakeMpc()),
        timing=jt_timing,
        serve_runtime_s=0.0,
        observation_steps=8,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert stop_metrics["total_steps"] == 8
    assert jt_metrics["total_steps"] == 8
    assert stop_metrics["observation_complete"] is True
    assert jt_metrics["observation_complete"] is True
    assert stop_metrics["stop_reason"] == "plan_exhausted"
    assert jt_metrics["stop_reason"] == "max_steps"
    assert jt_metrics["mpc_done"] is False
    assert stop_executor.calls[1]["source"] == "policy_stop"
    assert jt_executor.calls[0]["source"] == "planned"


def test_censored_no_contact_is_not_claimed_complete_miss():
    """中途取消的回合 observation_complete=False，不被当成完整未命中。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    timing = TimingExperimentSpec(None, 0.0, (0.0,), "jt")
    executor = _TimedFakeExecutor(cancel_after=2)
    cancellation = _TimedCancellation()
    executor.cancellation = cancellation
    runner, _executor, _safety = _make_timed_runner(executor=executor)
    metrics = runner.run_timed(
        response=_TimedResponse(release_runtime_s=0.0, mpc=_TimedFakeMpc()),
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=6,
        main_cutoff_step=40,
        dt=0.1,
        cancellation=cancellation,
    )
    assert metrics["cancelled"] is True
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["observation_complete"] is False
    assert metrics["total_steps"] < 6
    assert metrics["contact_summary"]["physical_hit_type"] is None


def test_default_artifact_has_no_timing_fields():
    """timing=None 的旧产物不新增 timing_report 键；显式写入时才出现。"""
    from dataclasses import replace

    from src.sim.artifacts.serialization import build_episode_payload
    from src.sim.episode.preparation import _legacy_unreachable_preparation
    from src.sim.episode.results import build_unreachable_result

    config = _make_config()
    world = prepare_episode_world(config)
    prep = _legacy_unreachable_preparation(world)
    result = build_unreachable_result(prep)
    payload = build_episode_payload(result)
    assert "timing_report" not in payload
    timed = replace(result, timing_report={"schema": "r1d_timing_v1", "served": False})
    timed_payload = build_episode_payload(timed)
    assert timed_payload["timing_report"]["schema"] == "r1d_timing_v1"


def test_unsupported_timing_combinations_fail_before_step():
    """不支持的 timing 组合在模型推进前明确报错。"""
    from dataclasses import replace
    from pathlib import Path

    from src.ilqt.plan_timing import TimingExperimentSpec
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.v12_episode import run_v12_episode

    config = _make_config()
    protocol = EvaluationProtocol()
    timing = TimingExperimentSpec(None, 0.0, (0.0,), "jt")
    with pytest.raises(ValueError, match="dump_trajectory"):
        run_v12_episode(config, timing=timing, evaluation_protocol=protocol, dump_trajectory=Path("x.json"))
    with pytest.raises(ValueError, match="physics_override"):
        run_v12_episode(
            config,
            timing=timing,
            evaluation_protocol=protocol,
            physics_override=SimpleNamespace(),
        )
    async_config = replace(
        config,
        mpc_config={**config.mpc_config, "async_mode": True},
    )
    with pytest.raises(ValueError, match="async_mode"):
        run_v12_episode(async_config, timing=timing, evaluation_protocol=protocol)
    # B2/S6：首规划飞行已退休，旧 Python 参数按正常参数错误失败，
    # 不再作为“不支持的 timing 组合”被生产校验接受/拒绝。
    with pytest.raises(TypeError, match="first_plan_flight"):
        run_v12_episode(
            config,
            timing=timing,
            evaluation_protocol=protocol,
            first_plan_flight=True,  # type: ignore[call-arg]
        )


def test_unlimited_wait_ends_unserved_on_terminal_response():
    """W=None 遇首响应 error：未发球结束，不做任何物理步。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    timing = TimingExperimentSpec(None, 0.1, (0.0,), "jt")
    response = _TimedResponse(release_runtime_s=0.1, outcome="error", mpc=None)
    runner, executor, safety = _make_timed_runner()
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=None,
        observation_steps=5,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert metrics["served"] is False
    assert metrics["total_steps"] == 0
    assert metrics["stop_reason"] == "planner_error"
    assert executor.calls == []
    assert safety.windows == []


def test_planner_failure_cannot_be_hidden_by_later_contact():
    """规划失败锁存后，后续物理接触不得覆盖失败原因。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    timing = TimingExperimentSpec(None, 0.0, (0.0,), "jt")
    executor = _TimedFakeExecutor()
    executor.contact_summary = {
        "events": [{"hit_type": "active", "physical_contact": True}],
        "physical_hit_type": "active",
    }
    runner, _executor, _safety = _make_timed_runner(executor=executor)
    metrics = runner.run_timed(
        response=_TimedResponse(release_runtime_s=0.0, mpc=_TimedFakeMpc(stop_at=1, stop_reason="planner_error")),
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=5,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert metrics["stop_reason"] == "planner_error"
    assert metrics["observation_complete"] is True
    assert metrics["contact_summary"]["physical_hit_type"] == "active"


def test_initial_response_not_visible_before_release_runtime():
    """真实 InitialResponse 的可见时钟由 runner 推进，未到 D0 不得交付。"""
    from src.ilqt.plan_timing import TimingExperimentSpec
    from src.sim.episode.assembly import InitialResponse

    timing = TimingExperimentSpec(0.0, 0.1, (0.0,), "jt")
    mpc = _TimedFakeMpc()
    response = InitialResponse(
        target=SimpleNamespace(initial_hitting_tube=None),
        mpc=mpc,
        request=SimpleNamespace(),
        result=SimpleNamespace(outcome="ok"),
        outcome="ok",
        release_runtime_s=0.1,
        preparation_wall_s=0.0,
    )
    runner, executor, _safety = _make_timed_runner()
    metrics = runner.run_timed(
        response=response,
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=6,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert metrics["served"] is True
    # 发球后 r = 0 + n*0.1；n=1 时 r=0.1 达到 D0，安装首输入/接纳发生。
    assert metrics["release_physical_step"] == 1
    assert executor.calls[0]["source"] == "startup_hold"
    assert all(call["source"] == "planned" for call in executor.calls[1:])
    assert mpc.accepted_steps == [1]


class _PublicObservationExecutor(_TimedFakeExecutor):
    """S2 公开观察边界替身：只公开接口；私有 ``_env`` 访问即记录并报错。

    旧 runner 通过 ``_env.contact_observer`` 推进观察相位、补查初态事实并
    读取采样完整性；本替身把该私有字段变成显式失败点，使“只经公开入口
    消费观察事实”的合同可以被真实 RED 验证。
    """

    def __init__(self, *, initial_stop_reason: str | None = None) -> None:
        super().__init__()
        self._stop_reason = initial_stop_reason
        self.private_accesses: list[str] = []
        self.on_done_called = False
        self.facts_read_after_done: bool | None = None

    @property
    def _env(self) -> object:
        """记录并拒绝执行器私有环境访问（公开观察边界合同）。"""
        self.private_accesses.append("_env")
        raise AttributeError(
            "timed runner 不得读取执行器私有 _env（应走公开观察接口）"
        )

    @property
    def execution_stop_reason(self) -> str | None:
        """返回构造时锁存的执行侧停止原因（替身不读真实环境）。"""
        return self._stop_reason

    def get_observation_facts(self) -> dict[str, bool]:
        """返回父替身事实字典，并记录是否在 ``on_done`` 之后读取。"""
        self.facts_read_after_done = bool(self.on_done_called)
        return super().get_observation_facts()


class _LatchingPublicObservationExecutor(_PublicObservationExecutor):
    """首帧真实执行后锁存执行侧禁止接触（验证 execute 后检查未删除）。"""

    def __init__(self) -> None:
        super().__init__()
        self._latch_armed = True

    def _record(self, source: str) -> None:
        super()._record(source)
        if self._latch_armed:
            self._latch_armed = False
            self._stop_reason = "observed_forbidden_contact"


def test_timed_runner_uses_public_observation_boundary() -> None:
    """S2：timed 回合只经公开入口声明相位/读取事实，不穿透私有环境。

    覆盖旧实现的三处穿透：served 后与制动观察入口的相位推进、初始/执行后
    停止事实读取、on_done 之后的观察事实写 metrics。旧实现会在 ``_env``
    留下 private_accesses，并使 phase_calls/facts 断言失败。
    """
    # 场景 A：发球 → 策略停止 → 制动观察（execution+recovery 相位）→
    # on_done 之后读取事实并写入两个既有 metrics 键。
    executor = _PublicObservationExecutor()
    executor.observation_facts = {
        "sampling_complete": True,
        "initial_forbidden_contact": False,
    }
    done: list[object] = []

    def _mark_done(view: object) -> None:
        done.append(view)
        executor.on_done_called = True

    runner, _executor, _safety = _make_timed_runner(
        executor=executor, on_done_hooks=[_mark_done]
    )
    metrics = runner.run_timed(
        response=_TimedResponse(
            release_runtime_s=0.0,
            mpc=_TimedFakeMpc(stop_at=1, stop_reason="plan_exhausted"),
        ),
        timing=_timed_spec(),
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert metrics["served"] is True
    assert [call["source"] for call in executor.calls] == [
        "planned",
        "policy_stop",
        "policy_stop",
        "policy_stop",
    ]
    assert metrics["stop_reason"] == "plan_exhausted"
    assert metrics["observation_complete"] is True
    # 相位只经公开入口声明：发球后 execution，制动观察再声明 execution →
    # recovery（同相重复合法，单调性由执行端保证）。
    assert executor.phase_calls == [
        ("execution", True),
        ("execution", True),
        ("recovery", None),
    ]
    # on_done 之后才读取事实；两个既有键按已知值写入（键集合不变）。
    assert len(done) == 1
    assert executor.fact_reads == 1
    assert executor.facts_read_after_done is True
    assert metrics["sampling_complete"] is True
    assert metrics["initial_forbidden_contact"] is False
    assert executor.private_accesses == []

    # 场景 B：装配阶段已锁存初始禁止接触 → 未发球、零执行；停止原因直接
    # 来自 execution_stop_reason（不再二次补查观察器初态标志）。
    initial_executor = _PublicObservationExecutor(
        initial_stop_reason="observed_forbidden_contact"
    )
    initial_executor.observation_facts = {
        "initial_forbidden_contact": True,
    }
    initial_runner, _executor_b, _safety_b = _make_timed_runner(
        executor=initial_executor
    )
    initial_metrics = initial_runner.run_timed(
        response=_TimedResponse(release_runtime_s=0.0, mpc=None),
        timing=_timed_spec(),
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert initial_metrics["served"] is False
    assert initial_metrics["total_steps"] == 0
    assert initial_metrics["stop_reason"] == "execution_stop"
    assert (
        initial_metrics["execution_stop_reason"]
        == "observed_forbidden_contact"
    )
    assert initial_executor.calls == []
    assert initial_metrics["initial_forbidden_contact"] is True
    assert initial_executor.private_accesses == []

    # 场景 C：执行后锁存 → 该步计 total 不计 safe；execute 后检查保留。
    latching_executor = _LatchingPublicObservationExecutor()
    latching_runner, _executor_c, _safety_c = _make_timed_runner(
        executor=latching_executor
    )
    latching_metrics = latching_runner.run_timed(
        response=_TimedResponse(
            release_runtime_s=0.0, mpc=_TimedFakeMpc()
        ),
        timing=_timed_spec(),
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert latching_metrics["served"] is True
    assert latching_metrics["total_steps"] == 1
    assert latching_metrics["safe_steps"] == 0
    assert latching_metrics["stop_reason"] == "execution_stop"
    assert (
        latching_metrics["execution_stop_reason"]
        == "observed_forbidden_contact"
    )
    assert len(latching_executor.calls) == 1
    assert latching_executor.private_accesses == []


@pytest.mark.parametrize(
    ("facts", "expected"),
    (
        pytest.param(None, {}, id="no_observer"),
        pytest.param(
            {"sampling_complete": False},
            {"sampling_complete": False},
            id="single_known_false",
        ),
        pytest.param(
            {
                "sampling_complete": False,
                "initial_forbidden_contact": False,
            },
            {
                "sampling_complete": False,
                "initial_forbidden_contact": False,
            },
            id="known_pair_false",
        ),
    ),
)
def test_timed_runner_observation_fact_key_matrix(
    facts: dict[str, bool] | None,
    expected: dict[str, bool],
) -> None:
    """S2：无观察器/单字段 False/双字段 False 时键存在性与原输出口径一致。

    ``no_observer`` 用合同完整、无观察器的 timed 替身（事实查询返回空
    dict），对应真实组件无观察器时的 no-op/空字典；不以“缺少 timed 合同
    方法”的旧执行器建模，也不重复同一空字典替身的参数场景。
    """
    if facts is None:
        executor: _PublicObservationExecutor = _PublicObservationExecutor()
    else:
        executor = _PublicObservationExecutor()
        executor.observation_facts = dict(facts)
    runner, _executor, _safety = _make_timed_runner(executor=executor)
    metrics = runner.run_timed(
        response=_TimedResponse(
            release_runtime_s=0.0, mpc=_TimedFakeMpc()
        ),
        timing=_timed_spec(),
        serve_runtime_s=0.0,
        observation_steps=2,
        main_cutoff_step=40,
        dt=0.1,
    )
    for key in ("sampling_complete", "initial_forbidden_contact"):
        assert (key in metrics) is (key in expected), (
            f"{key} 存在性与原输出键矩阵不一致：facts={facts!r}，"
            f"expected={expected!r}"
        )
        if key in expected:
            assert metrics[key] is expected[key], (
                f"{key} 值应为 {expected[key]!r}，实际 {metrics[key]!r}"
            )
    assert executor.fact_reads == 1
    assert executor.private_accesses == []


def test_real_initial_contact_stops_timed_before_serving() -> None:
    """S2：真实 R1D 初态禁止接触经真实 SimComponent 阻止 timed 发球。

    最小夹具组合：真实 ``EpisodeWorld``（``prepare_episode_world``）→ 在预测
    发起前把右肩 pitch 关节折入机身，使初始位形真实接触配置的
    ``protected_contacts`` → 真实 ``build_episode_contact_observer`` 挂接 →
    真实 ``check_initial``（真实 ``mj_forward`` 扫描）→ 真实
    ``SimComponent.execution_stop_reason`` → ``run_timed``。不伪造执行侧
    停止原因，也不直接手写观察相位。
    """
    import mujoco

    from src.ilqt.components.sim_component import SimComponent
    from src.ilqt.episode_runner import EpisodeRunner
    from src.sim.episode.assembly import build_episode_contact_observer

    world = _make_world()
    env = world.execution
    model = env.model
    joint_id = int(
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "right_shoulder_pitch_joint",
        )
    )
    assert joint_id >= 0
    # 预测发起前的初始位形接触：右肩 pitch 折入机身（真实几何接触，非伪造）。
    env.data.qpos[int(model.jnt_qposadr[joint_id])] = np.pi / 2
    observer = build_episode_contact_observer(
        SimpleNamespace(
            robot_id=world.robot_id,
            bundle=world.bundle,
            execution=env,
        )
    )
    env.set_contact_observer(observer)
    assert observer.check_initial(np.array(env.data.qpos, copy=True)) is True
    component = SimComponent(
        env=env,
        robot_limits=world.limits,
        init_q=world.init_q,
        is_position_mode=world.is_position_mode,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=world.tube_cfg,
        dt=world.dt,
        active_dof_indices=world.bundle.active_dof_indices,
    )
    assert component.execution_stop_reason == "observed_forbidden_contact"
    done: list[str] = []
    runner = EpisodeRunner(
        mpc=None,
        perception=_TimedFakePerception(),
        safety=_TimedFakeSafety(),
        executor=component,
        on_done_hooks=[lambda _view: done.append("done")],
    )
    time_before = float(env.data.time)
    steps_before = int(component.completed_execute_count)
    metrics = runner.run_timed(
        response=_TimedResponse(release_runtime_s=0.0, mpc=None),
        timing=_timed_spec(),
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=40,
        dt=0.1,
    )
    assert done == ["done"]
    # 未发球、停止原因来自真实执行端、初态事实按原键写入。
    assert metrics["served"] is False
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["initial_forbidden_contact"] is True
    # 发球后零 execute：真实执行端从未推进物理时刻/物理步。
    assert steps_before == 0
    assert component.completed_execute_count == 0
    assert observer.executed_physical_steps == 0
    assert float(env.data.time) == time_before


def test_timed_report_preserves_planning_stop_and_separates_execution_stop() -> None:
    """S7/F-01：timing_report 的 stop 语义（规划终态与执行停止分栏）。

    R1-01：恢复段安全停止（如零步 tcp_speed 拒绝）必须进入最终执行归一，
    ``stop.reason`` / ``timed_stop.reason`` 优先反映归一后的执行停止原因，
    恢复前主段规划终态（mpc_done）保留在 ``planning_terminal.reason``；
    ``unsafe`` 不因恢复失败被改写，观察完整/恢复成功各自独立。
    """
    from src.ilqt.plan_timing import TimingExperimentSpec
    from src.sim.episode.execution import (
        _build_timing_report,
        _timing_request_facts,
    )

    metrics: dict[str, object] = {
        "total_steps": 2,
        "safe_steps": 2,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
        "completed_execute_calls": 2,
        "execution_stop_reason": "tcp_speed",
        "recovery_failed": True,
        "recovery_steps": 0,
        "recovery_attempted": True,
        "recovery_start_step": 2,
        "recovery_end_step": 2,
        "recovery_hold_steps": 0,
        "recovery_terminal_fact": None,
        "observation_complete": False,
        "recovery_hold_completed": False,
        "timing_request_log": [],
        "timed_control_trace": [],
        # R1-02：最终 metrics 是采样/接触三态的唯一权威；即使嵌套评价
        # 携带冲突的采样/接触来源，报告也只能服从最终 metrics。
        "sampling_complete": False,
        "contact_outcome": "unknown",
        # C3：报告只消费最终 metrics；发球/释放/评价/末状态随证据投影携带。
        "served": True,
        "serve_runtime_s": 0.0,
        "release_outcome": "applied",
        "release_runtime_s": 0.0,
        "timing_events": {"schema": "r1d_timing_v1", "preparation_wall_s": 0.0},
        "timing_request_facts": _timing_request_facts([], None),
        "timing_evaluation": {
            "contact_success": False,
            "safety_evidence": {"sampling_complete": True},
        },
    }
    # R1-02：输入快照必须在首次报告调用前取得，才能检查首次调用是否
    # 修改了 metrics。
    import copy

    snapshot = copy.deepcopy(metrics)
    report = _build_timing_report(
        metrics=metrics,
        timing=TimingExperimentSpec(
            prepare_wait_s=0.0,
            first_response_delay_s=0.02,
            replan_delay_cycle_s=(0.0,),
            exhaustion_policy="stop",
        ),
        world=SimpleNamespace(dt=0.005, total_horizon=270, follow_through_steps=60),
        observation_steps=5,
        main_cutoff_step=330,
        wall_time_s=0.0,
    )
    # R1-01：stop/timed_stop.reason 优先反映最终归一执行停止原因；
    # 恢复前主段规划终态保留在 planning_terminal。
    assert report["stop"]["reason"] == "tcp_speed"
    assert report["stop"]["execution_stop_reason"] == "tcp_speed"
    assert report["stop"]["planning_stop_reason"] == "mpc_done"
    assert report["planning_terminal"]["reason"] == "mpc_done"
    assert report["timed_stop"]["reason"] == "tcp_speed"
    assert report["stop"]["execution_stop_reason"] == "tcp_speed"
    assert report["timed_stop"]["execution_stop_reason"] == "tcp_speed"
    # R1-01：恢复边界/终了事实直接来自最终 metrics 投影。
    assert report["recovery"]["start_step"] == 2
    assert report["recovery"]["end_step"] == 2
    assert report["recovery"]["hold_steps"] == 0
    assert report["recovery"]["terminal_fact"] is None
    # R1-02：嵌套评价的冲突采样/接触来源不得覆盖最终 metrics 投影。
    assert report["sampling_complete"] is False
    assert report["contact_outcome"] == "unknown"
    # C3：报告是纯投影——重复调用结果一致，且不修改输入 metrics。
    repeat = _build_timing_report(
        metrics=metrics,
        timing=TimingExperimentSpec(
            prepare_wait_s=0.0,
            first_response_delay_s=0.02,
            replan_delay_cycle_s=(0.0,),
            exhaustion_policy="stop",
        ),
        world=SimpleNamespace(dt=0.005, total_horizon=270, follow_through_steps=60),
        observation_steps=5,
        main_cutoff_step=330,
        wall_time_s=0.0,
    )
    assert repeat == report
    assert metrics == snapshot
    assert report["stop"]["unsafe"] is False
    assert report["recovery"]["failed"] is True
    assert report["recovery"]["steps"] == 0


# ===========================================================================
# R2-01/S7：真实 timed 正常分支 → run_recovery_hold → build_result →
# build_episode_payload → timing_report 的恢复失败矩阵（真实接线用例）
#
# 约束（review.md R2-01 第 1/2 条）：不得 mock ``finalize_execution_status`` /
# ``_build_timing_report`` / ``build_episode_payload``，也不得直接构造最终
# metrics。下面用例全部经公共入口 ``run_v12_episode_impl`` 的真实装配
# （真实 ProfileSimEnv / SimComponent / PredictiveSafetyFilter）、真实
# ``_run_timed_v12_episode`` 正常分支（served and mpc and target and
# target.hit_info is not None）、真实 ``run_recovery_hold`` 与真实结果构造，
# 只在“计划控制器”（控制决策来源）、“安全代理拒绝”与“执行器已定义失败”
# 等窄依赖处注入可控事实。
# ===========================================================================

#: 主段计划步数（2 步后控制器报告 phase="done"，产生真实 mpc_done）。
_R201_MAIN_STEPS = 2
#: 用例 A/C：恢复窗口第 1 步（绝对物理步 2）触发安全拒绝。
_R201_REJECT_FROM_STEP = 2
#: 用例 B：真实执行器在第 5 次完整执行（主段 2 + 恢复 3）后锁存失败。
_R201_LATCH_AFTER_STEPS = 5
_R201_LATCH_REASON = "observed_forbidden_contact"

#: 模块级复用缓存（仅缓存真实 SimComponent 子类，避免重复构造类）。
_R201_CACHE: dict[str, Any] = {}

def _r201_protocol(total_steps: int) -> Any:
    """短回合评价协议：T=total_steps，主段截止 T-1（不要求接触后步）。"""
    from src.sim.episode.evaluation_protocol import EvaluationProtocol

    return EvaluationProtocol(
        total_steps=int(total_steps),
        min_post_contact_steps=0,
        contact_deadline_step=max(0, int(total_steps) - 1),
        settle_window_steps=1,
        k_hit_remaining=99,
    )


def _r201_timing(
    *,
    first_response_delay_s: float | None = 0.0,
    prepare_wait_s: float | None = 0.0,
) -> Any:
    """显式 timing：默认 W=0、D0=0（发球前释放首响应），重规划耗尽即停。

    R1-04/S7：``prepare_wait_s=None`` 用于覆盖 W=None 的有限 D0 分支。
    """
    from src.ilqt.plan_timing import TimingExperimentSpec

    return TimingExperimentSpec(
        prepare_wait_s=prepare_wait_s,
        first_response_delay_s=first_response_delay_s,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="stop",
    )


class _R201FrozenClock:
    """可显式推进的冻结单调时钟（超时边界不依赖真实 sleep）。"""

    def __init__(self, value: float = 1000.0) -> None:
        self.value = float(value)
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.value

    def advance(self, delta: float) -> None:
        self.value = float(self.value) + float(delta)


class _R201TimedPlanController:
    """公共 timed 用例的窄计划控制器替身（只注入控制决策，不伪造结果归一）。

    真实控制器由 :func:`_default_timed_controller_factory` 注入本类；
    首响应准备链、timed 相位对接、控制步均走 ``MPCController`` 的公开窄协议，
    但控制内容固定为“保持零力矩”（R1D 右臂默认为力矩模式）。
    """

    def __init__(self, planning: Any, mpc_config: Any, **kwargs: Any) -> None:
        self.planning = planning
        self._config = mpc_config
        self.factory_kwargs = kwargs
        self.timed_generation = 0
        self.timed_has_accepted_plan = False
        self.timed_stop_reason: str | None = None
        self.ball_unreachable = False
        self.step_calls: list[int] = []
        self.accepted_steps: list[int] = []
        self.activations: list[dict[str, Any]] = []
        self.stop_calls = 0
        # SimComponent ACTIVE 相位读取的执行窗口/目标事实（真实契约输入）。
        self._k_hit = 99
        self._p_hit = np.zeros(3, dtype=np.float64)
        self._n_des = np.zeros(3, dtype=np.float64)
        self.validator: Any = None
        self.initializer: Any = None
        self.safety_factory: Any = None
        self.timing: Any = None

    # ── 装配期注入（_default_timed_controller_factory）──────────────────
    def set_execution_candidate_validator(self, validator: Any) -> None:
        """接收执行准入校验器（真实装配注入，本替身不使用）。"""
        self.validator = validator

    def set_execution_candidate_initializer(self, initializer: Any) -> None:
        """接收执行准入初始猜测修复器（真实装配注入，本替身不使用）。"""
        self.initializer = initializer

    def set_execution_safety_factory(self, factory: Any) -> None:
        """接收安全上下文克隆工厂（真实装配注入，本替身不使用）。"""
        self.safety_factory = factory

    def configure_timed_mode(self, timing: Any) -> None:
        """接收显式 timing 规格（真实装配注入）。"""
        self.timing = timing

    # ── 首响应准备链（prepare_initial_response 真实调用）───────────────
    def begin_deferred_start(self, *args: Any) -> Any:
        """构造首计划请求（返回带真实 step 事实的窄对象）。"""
        self.deferred_start_args = args
        return SimpleNamespace(step=0)

    def solve_deferred_start(self, request: Any) -> Any:
        """返回首计划结果对象（可写，供真实准备链写入 PlanTiming）。"""
        return SimpleNamespace(request=request)

    # ── EpisodeRunner timed 协议 ────────────────────────────────────────
    def activate_timed_serving(
        self,
        serve_runtime_s: float,
        *,
        physical_step: int,
        main_cutoff_step: int,
        first_response_pending: bool,
    ) -> None:
        """记录发球激活事实（真实 runner 在发球边界调用）。"""
        self.activations.append(
            {
                "serve_runtime_s": float(serve_runtime_s),
                "physical_step": int(physical_step),
                "main_cutoff_step": int(main_cutoff_step),
                "first_response_pending": bool(first_response_pending),
            }
        )

    def accept_timed_result(
        self,
        result: Any,
        *,
        physical_step: int,
        host_runtime_s: float,
    ) -> str:
        """接纳首计划结果（返回 "applied" 走真实绑定/执行路径）。"""
        self.timed_has_accepted_plan = True
        self.accepted_steps.append(int(physical_step))
        return "applied"

    def step(
        self,
        ball_pos: Any,
        ball_vel: Any,
        arm_state: Any,
        *,
        physical_step: int,
        ball_estimate: Any = None,
    ) -> Any:
        """主段返回 ACTIVE 计划步；第 3 个物理步起报告 phase="done"。"""
        del ball_estimate
        n = int(physical_step)
        self.step_calls.append(n)
        if n >= _R201_MAIN_STEPS:
            return SimpleNamespace(
                phase="done",
                control_source="done",
                plan_id=None,
                accepted_buffer_index=None,
                u_cmd=np.zeros(_NU, dtype=np.float64),
                info={"plan_outcome": ""},
                # S2：done 结果同样显式携带正式执行目标字段（本相位无
                # 击球窗口，交付 None），Runner 不得用旧字段补齐。
                execution_target=None,
            )
        return SimpleNamespace(
            phase="active",
            control_source="planned",
            plan_id=0,
            accepted_buffer_index=0,
            u_cmd=np.zeros(_NU, dtype=np.float64),
            info={},
            # S2：active 计划步必须交付只读执行目标；真实 SimComponent.execute
            # 会严格校验本步准备，缺目标即拒绝执行。
            execution_target=ExecutionTarget(
                k_hit=int(self._k_hit),
                p_hit=self._p_hit,
                n_des=self._n_des,
            ),
        )

    def execution_target_snapshot(self) -> ExecutionTarget | None:
        """返回已接纳计划的执行目标快照（timed 恢复段 legacy 路径契约）。"""
        if not self.timed_has_accepted_plan:
            return None
        return ExecutionTarget(
            k_hit=int(self._k_hit),
            p_hit=self._p_hit.view(),
            n_des=self._n_des.view(),
        )

    def stop(self) -> None:
        """回合结束回调（真实 runner 收尾调用）。"""
        self.stop_calls += 1

    def diagnostic_snapshot(self) -> dict[str, Any]:
        """返回空诊断快照（真实 runner 收集请求日志用）。"""
        return {}


def _r201_install_rejecting_safety(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reject_from_step: int,
    on_reject: Any = None,
) -> dict[str, Any]:
    """主段用真实安全滤波、恢复窗口首步拒绝的窄安全代理。

    本用例以确定性窄安全注入验证“恢复边界拒绝 → 结果归一/报告/载荷”接线；
    不推断真实 ``PredictiveSafetyFilter`` 在当前物理配置下会自然产生 TCP 拒绝
    （该物理不可能推断不成立：TCP 速度受轨迹与状态影响）。按验收合同允许的
    “安全代理窄替身”注入：主段窗口委托真实 filter，恢复窗口
    （physical_step>=reject_from_step）直接拒绝并给出 ``tcp_speed`` 原因；
    结果归一/报告/载荷仍全部走真实实现。
    """
    from src.ilqt.components import predictive_safety as predictive_safety_module
    from src.sim.episode import assembly as assembly_module

    real_cls = predictive_safety_module.PredictiveSafetyFilter
    captured: dict[str, Any] = {
        "rejections": 0,
        "main_calls": 0,
        "reasons": [],
    }

    class _R201RejectingSafety:
        """委托真实 filter 的安全代理（恢复边界拒绝）。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            object.__setattr__(self, "_real", real_cls(*args, **kwargs))
            object.__setattr__(self, "_window", None)

        def __getattr__(self, name: str) -> Any:
            return getattr(object.__getattribute__(self, "_real"), name)

        def __setattr__(self, name: str, value: Any) -> None:
            setattr(object.__getattribute__(self, "_real"), name, value)

        def set_recovery_window(self, window: Any) -> None:
            """同步记录窗口并转发给真实 filter（主段真实校验）。"""
            object.__setattr__(self, "_window", window)
            self._real.set_recovery_window(window)

        def filter(self, u_cmd: Any, arm_state: Any) -> tuple[np.ndarray, bool]:
            """恢复窗口拒绝，其余窗口委托真实 filter。"""
            window = object.__getattribute__(self, "_window")
            object.__setattr__(self, "_window", None)
            step = int(getattr(window, "physical_step", -1))
            if window is not None and step >= reject_from_step:
                captured["rejections"] += 1
                if on_reject is not None:
                    on_reject()
                self._real.last_stop_reason = "tcp_speed"
                captured["reasons"].append("tcp_speed")
                return (
                    np.zeros_like(np.asarray(u_cmd, dtype=np.float64)),
                    False,
                )
            captured["main_calls"] += 1
            return self._real.filter(u_cmd, arm_state)

    monkeypatch.setattr(
        assembly_module,
        "PredictiveSafetyFilter",
        _R201RejectingSafety,
    )
    return captured


def _r201_latching_component_cls() -> type:
    """真实 SimComponent 子类：第 5 次完整执行后锁存已定义执行失败。

    只覆盖“执行器在真实 execute 边界锁存已定义失败原因”这一窄执行事实，
    物理推进、接触观测、步计数全部委托真实 ``SimComponent``。
    """
    cached = _R201_CACHE.get("latching_component_cls")
    if cached is not None:
        return cached
    from src.ilqt.components.sim_component import SimComponent

    class _R201LatchingSimComponent(SimComponent):
        """在真实执行边界锁存 observed_forbidden_contact 的执行器子类。"""

        def execute(self, u_cmd: Any) -> Any:
            """委托真实执行，并在第 5 次完整执行后锁存失败原因。"""
            result = super().execute(u_cmd)
            if int(self.completed_execute_count) >= _R201_LATCH_AFTER_STEPS:
                self._execution_stop_reason = _R201_LATCH_REASON
            return result

    _R201_CACHE["latching_component_cls"] = _R201LatchingSimComponent
    return _R201LatchingSimComponent


def _r201_run_public_episode(
    *,
    total_steps: int,
    monkeypatch: pytest.MonkeyPatch | None = None,
    reject_from_step: int | None = None,
    on_reject: Any = None,
    sim_component_cls: Any = None,
    soft_deadline_s: float | None = None,
    cancellation: Any = None,
    mpc_controller_cls: Any = None,
    prepare_wait_s: float | None = 0.0,
) -> Any:
    """经公共入口运行一次真实 timed 回合（真实 R1D 装配 + 真实恢复编排）。"""
    from src.sim.episode.execution import run_v12_episode_impl

    if reject_from_step is not None:
        assert monkeypatch is not None
        _r201_install_rejecting_safety(
            monkeypatch,
            reject_from_step=int(reject_from_step),
            on_reject=on_reject,
        )
    kwargs: dict[str, Any] = {
        "timing": _r201_timing(prepare_wait_s=prepare_wait_s),
        "evaluation_protocol": _r201_protocol(int(total_steps)),
        "mpc_controller_cls": mpc_controller_cls or _R201TimedPlanController,
    }
    if sim_component_cls is not None:
        kwargs["sim_component_cls"] = sim_component_cls
    if soft_deadline_s is not None:
        kwargs["soft_deadline_s"] = float(soft_deadline_s)
    if cancellation is not None:
        kwargs["cancellation"] = cancellation
    return run_v12_episode_impl(_make_config(), **kwargs)


def _r201_assert_payload_matches_result(result: Any) -> dict[str, Any]:
    """构造序列化载荷并断言与 result/timing_report 同源，返回 payload。"""
    from src.sim.episode_artifacts import build_episode_payload

    payload = build_episode_payload(result)
    metrics = result.metrics
    report = result.timing_report
    assert isinstance(payload, dict)
    assert payload["status"] == metrics["status"]
    assert payload["execution_outcome"] == metrics["execution_outcome"]
    assert payload["failure_reason"] == metrics["failure_reason"]
    assert payload["episode"]["failure_reason"] == metrics["failure_reason"]
    assert payload["episode"]["total_steps"] == metrics["total_steps"]
    assert payload["episode"]["safe_steps"] == metrics["safe_steps"]
    assert payload["episode"]["mpc_done"] is metrics["mpc_done"]
    payload_report = payload["timing_report"]
    assert payload_report["stop"]["reason"] == report["stop"]["reason"]
    assert (
        payload_report["stop"]["execution_stop_reason"]
        == metrics["execution_stop_reason"]
    )
    assert (
        payload_report["timed_stop"]["execution_stop_reason"]
        == metrics["execution_stop_reason"]
    )
    assert (
        payload_report["planning_terminal"]["reason"]
        == report["planning_terminal"]["reason"]
    )
    # R1-02：接触三态与采样完整性由最终 metrics 唯一拥有，报告只投影。
    assert "contact_outcome" in metrics
    assert payload_report["contact_outcome"] == metrics["contact_outcome"]
    assert payload_report["sampling_complete"] is metrics["sampling_complete"]
    # R1-01/S7：恢复四字段必须来自真实最终 metrics 并贯穿 payload/report。
    for key in (
        "recovery_start_step",
        "recovery_end_step",
        "recovery_hold_steps",
        "recovery_terminal_fact",
    ):
        assert key in metrics, f"最终 metrics 缺恢复事实键 {key}"
        report_key = key.removeprefix("recovery_")
        assert payload_report["recovery"][report_key] == metrics[key]
    return payload


# R2-01：公共入口恢复矩阵的公共期望（每键一行，场景只覆盖差异）。
_R201_MATRIX_BASE: dict[str, Any] = {
    "total": 2,
    "safe": 2,
    "rec_steps": 0,
    "rec_safe": 0,
    "rec_start": 2,
    "rec_end": 2,
    "rec_hold": 0,
    "rec_fail": "tcp_speed",
    "obs": None,
    "cancelled": False,
    "timed_out": False,
}


@pytest.mark.parametrize(
    "scenario",
    [
        "reject_zero",
        "last_step_T5",
        "last_step_T6",
        "reject_cancel",
        "reject_timeout",
    ],
)
def test_r2_01_public_timed_recovery_matrix(
    scenario: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-01/R1-01：公共入口恢复矩阵（参数化，统一重复设置）。

    保留五类证明责任：恢复首步 tcp_speed 拒绝（零恢复步）、2 + 3 末步
    违规（T=5 观察完整 / T>5 截断）、拒绝 + 同边界取消、拒绝 + 同边界
    超时。全部经真实 ``run_v12_episode_impl`` 正常分支、真实恢复循环、
    真实结果/载荷/报告；只在窄控制决策、安全拒绝、执行器锁存处注入。
    """
    import time as time_module

    from src.ilqt.run_control import CancelToken

    clock: _R201FrozenClock | None = None
    overrides: dict[str, Any] = {}
    if scenario == "reject_zero":
        kwargs: dict[str, Any] = {
            "total_steps": 5,
            "reject_from_step": _R201_REJECT_FROM_STEP,
        }
    elif scenario.startswith("last_step"):
        total_steps = 5 if scenario.endswith("T5") else 6
        kwargs = {
            "total_steps": total_steps,
            "sim_component_cls": _r201_latching_component_cls(),
        }
        overrides = {
            "total": 5,
            "safe": 4,
            "rec_steps": 3,
            "rec_safe": 2,
            "rec_end": 5,
            "rec_hold": 3,
            "rec_fail": _R201_LATCH_REASON,
            "obs": scenario.endswith("T5"),
        }
    elif scenario == "reject_cancel":
        token = CancelToken()
        kwargs = {
            "total_steps": 5,
            "reject_from_step": _R201_REJECT_FROM_STEP,
            "on_reject": token.cancel,
            "cancellation": token,
        }
        overrides = {
            "cancelled": True,
        }
    else:
        frozen_clock = _R201FrozenClock(1000.0)
        clock = frozen_clock
        monkeypatch.setattr(time_module, "monotonic", frozen_clock)
        kwargs = {
            "total_steps": 5,
            "reject_from_step": _R201_REJECT_FROM_STEP,
            "on_reject": lambda: frozen_clock.advance(1.0),
            "soft_deadline_s": 0.5,
        }
        overrides = {
            "timed_out": True,
        }
    expected = dict(_R201_MATRIX_BASE, **overrides)
    result = _r201_run_public_episode(monkeypatch=monkeypatch, **kwargs)
    metrics = result.metrics
    report = result.timing_report
    assert report is not None
    reason = expected["rec_fail"]

    # 执行终态归一：安全失败优先，unsafe 不冒充。
    assert metrics["total_steps"] == expected["total"]
    assert metrics["safe_steps"] == expected["safe"]
    assert metrics["mpc_done"] is True
    assert metrics["recovery_attempted"] is True
    assert metrics["recovery_failed"] is True
    assert metrics["recovery_hold_completed"] is False
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["execution_stop_reason"] == reason
    assert metrics["failure_reason"] == reason
    assert metrics["unsafe"] is False

    # 报告：执行停止原因优先；恢复前主段规划终态独立保留。
    assert report["stop"]["reason"] == reason
    assert report["stop"]["execution_stop_reason"] == reason
    assert report["stop"]["planning_stop_reason"] == "mpc_done"
    assert report["stop"]["mpc_done"] is True
    assert report["stop"]["unsafe"] is False
    assert report["stop"]["recovery_attempted"] is True
    assert report["timed_stop"]["reason"] == reason
    assert report["timed_stop"]["execution_stop_reason"] == reason
    assert report["planning_terminal"]["reason"] == "mpc_done"
    assert report["planning_terminal"]["mpc_done"] is True
    assert report["recovery"]["attempted"] is True
    assert report["recovery"]["steps"] == expected["rec_steps"]
    assert report["recovery"]["safe_steps"] == expected["rec_safe"]
    assert report["recovery"]["failed"] is True
    assert report["recovery"]["failure_reason"] == reason
    assert report["execution"]["total_steps"] == expected["total"]
    assert report["execution"]["safe_steps"] == expected["safe"]
    assert report["execution"]["recovery_hold_steps"] == expected["rec_hold"]
    # R1-01：恢复四字段来自真实最终 metrics 并贯穿报告/载荷。
    assert metrics["recovery_start_step"] == expected["rec_start"]
    assert metrics["recovery_end_step"] == expected["rec_end"]
    assert metrics["recovery_hold_steps"] == expected["rec_hold"]
    assert metrics["recovery_terminal_fact"] is None
    assert report["recovery"]["start_step"] == expected["rec_start"]
    assert report["recovery"]["end_step"] == expected["rec_end"]
    assert report["recovery"]["hold_steps"] == expected["rec_hold"]
    assert report["recovery"]["terminal_fact"] is None
    if expected["obs"] is not None:
        assert metrics["observation_complete"] is expected["obs"]
        assert report["stop"]["observation_complete"] is expected["obs"]

    # 独立协作事实与硬安全并存。
    if expected["cancelled"]:
        assert metrics["cancelled"] is True
        assert report["stop"]["cancelled"] is True
    else:
        assert metrics.get("cancelled") is not True
    if expected["timed_out"]:
        assert metrics["timed_out"] is True
        assert report["stop"]["timed_out"] is True
        assert clock is not None
        assert clock.value > 1000.5
    else:
        assert metrics.get("timed_out") is not True
    assert isinstance(metrics["sampling_complete"], bool)
    assert report["sampling_complete"] is metrics["sampling_complete"]
    safety_evidence = getattr(result, "evaluation", None)
    if isinstance(safety_evidence, dict):
        final_safety = safety_evidence.get("safety_evidence")
        if isinstance(final_safety, dict) and "sampling_complete" in final_safety:
            assert metrics["sampling_complete"] == final_safety["sampling_complete"]

    payload = _r201_assert_payload_matches_result(result)
    assert payload["cancelled"] is expected["cancelled"]
    assert payload["timed_out"] is expected["timed_out"]


@pytest.mark.parametrize(
    ("terminal_event", "prepare_wait_s"),
    [
        pytest.param("cancel", 0.5, id="cancel-W0.5"),
        pytest.param("cancel", None, id="cancel-WNone"),
        pytest.param("timeout", 0.5, id="timeout-W0.5"),
        pytest.param("timeout", None, id="timeout-WNone"),
    ],
)
def test_r1_04_terminal_event_during_first_response_release_does_not_serve(
    terminal_event: str,
    prepare_wait_s: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-04/R2-02：release/accept 期间取消或超时 → 未发球，交付事实保留。

    ``_timed_release`` 内部完成 accept/bind 后、serve/activate 前，协作
    取消或软截止必须生效：served=False、0 步、无 activate/主段执行，但
    released/visible/release_outcome/disposition 仍保留真实交付事实。
    取消分支在 accept 返回前置位令牌；超时分支在 accept 返回前推进冻结
    时钟越过 ``soft_deadline_s=0.5`` 截止，由 release 后置检查 latch。
    覆盖有限 W（D0<W）与 W=None 两种释放分支。
    """
    import time as time_module

    from src.ilqt.run_control import CancelToken
    from src.sim.episode_artifacts import build_episode_payload

    token = CancelToken()
    clock: _R201FrozenClock | None = None
    if terminal_event == "timeout":
        frozen_clock = _R201FrozenClock(1000.0)
        clock = frozen_clock
        monkeypatch.setattr(time_module, "monotonic", frozen_clock)

    class _TerminalOnAcceptController(_R201TimedPlanController):
        """真实窄协议替身：在首响应 accept 返回前触发取消或截止。"""

        instances: ClassVar[list[Any]] = []

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            type(self).instances.append(self)

        def accept_timed_result(
            self,
            result: Any,
            *,
            physical_step: int,
            host_runtime_s: float,
        ) -> str:
            outcome = super().accept_timed_result(
                result,
                physical_step=physical_step,
                host_runtime_s=host_runtime_s,
            )
            if terminal_event == "cancel":
                token.cancel()
            else:
                assert clock is not None
                clock.advance(1.0)
            return outcome

    _TerminalOnAcceptController.instances = []
    result = _r201_run_public_episode(
        total_steps=5,
        prepare_wait_s=prepare_wait_s,
        mpc_controller_cls=_TerminalOnAcceptController,
        cancellation=token,
        soft_deadline_s=(0.5 if terminal_event == "timeout" else None),
    )
    metrics = result.metrics
    report = result.timing_report
    assert report is not None
    assert len(_TerminalOnAcceptController.instances) == 1
    controller = _TerminalOnAcceptController.instances[0]

    # 已发生交付事实保留，但终态事件发生在发球前 → 未发球、零物理步。
    delivery = metrics["timing_first_response_delivery"]
    assert delivery["released"] is True
    assert delivery["release_outcome"] == "applied"
    assert delivery["release_physical_step"] == 0
    assert delivery["served"] is False
    assert delivery["disposition"] == "released_not_served"
    assert metrics["served"] is False
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0

    # 不得 activate timed 模式、不得进入主段执行。
    assert controller.activations == []
    assert controller.step_calls == []
    assert controller.accepted_steps == [0]

    # 终态按真实产品语义归一：取消 vs 截止，二者互斥。
    if terminal_event == "cancel":
        assert metrics["cancelled"] is True
        assert metrics["timed_out"] is False
        assert metrics["stop_reason"] == "cancelled"
        assert metrics["execution_outcome"] == "cancelled"
        assert metrics["execution_stop_reason"] == "cancelled"
        assert metrics["failure_reason"] == "cancelled"
    else:
        assert metrics["timed_out"] is True
        assert metrics["cancelled"] is False
        assert metrics["stop_reason"] == "timeout"
        assert metrics["execution_outcome"] == "timed_out"
        assert metrics["execution_stop_reason"] == "wall_timeout"
        assert metrics["failure_reason"] == "wall_timeout"
        assert metrics["planning_stop_reason"] == "timeout"
        assert clock is not None
        assert clock.value > 1000.5

    # 报告只做最终 metrics 事实的纯投影（reason 优先归一执行停止原因）。
    assert report["served"] is False
    assert report["stop"]["reason"] == metrics["execution_stop_reason"]
    assert (
        report["stop"]["execution_stop_reason"]
        == metrics["execution_stop_reason"]
    )
    assert (
        report["stop"]["planning_stop_reason"]
        == metrics["planning_stop_reason"]
    )
    assert report["stop"]["cancelled"] is metrics["cancelled"]
    assert report["stop"]["timed_out"] is metrics["timed_out"]
    assert report["release"]["outcome"] == "applied"
    assert report["release"]["physical_step"] == 0

    # 序列化载荷与 metrics 同源。
    payload = build_episode_payload(result)
    assert payload["status"] == metrics["status"]
    assert payload["execution_outcome"] == metrics["execution_outcome"]
    assert payload["failure_reason"] == metrics["failure_reason"]
    assert payload["timed_out"] is metrics["timed_out"]
    assert payload["cancelled"] is metrics["cancelled"]


# ──────────────────────────────────────────────────────────────────────
# S3/S4：late first 安装与 timed 随挥消费边界（time-plan-handoff-v1）
# ──────────────────────────────────────────────────────────────────────
def _timed_experiment_spec() -> TimingExperimentSpec:
    """显式 timing 的最小合法配置（零延迟循环，JT 耗尽策略）。"""
    return TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="jt",
    )


def _timed_install_result(
    *, k_hit_new: int, length: int = 25, origin_step: int = 0,
) -> PlanResult:
    """构造可辨行号（首列 = 行号）且带 timing 事实的受控首结果。"""
    u_buffer = np.zeros((length, _NU), dtype=np.float64)
    u_buffer[:, 0] = np.arange(length, dtype=np.float64)
    result = PlanResult(
        U_buffer=u_buffer,
        U_prev=np.zeros((3, _NU)),
        U_mpc_full=u_buffer.copy(),
        k_hit_new=int(k_hit_new),
        p_hit_new=np.array([0.10, -0.20, 1.10]),
        v_ball_hit_new=np.array([-1.0, 0.0, 0.0]),
        n_des_new=np.array([0.0, 1.0, 0.0]),
        request_step=int(origin_step),
        nu=_NU,
    )
    result.timing = PlanTiming(
        request_id=0,
        submitted_runtime_s=0.0,
        ready_runtime_s=0.0,
        origin_step=int(origin_step),
    )
    return result


def test_late_initial_install_is_not_aged_twice() -> None:
    """S3：n=5 外部接纳后再 step(5)，余量只扣源延迟一次，本拍再扣一拍。"""
    world = _make_world()
    mpc, _ = _construct_mpc(world, near_threshold=80)
    try:
        mpc.configure_timed_mode(_timed_experiment_spec())
        mpc.begin_deferred_start(world.p0_real, world.v0_real, world.x0)
        mpc.activate_timed_serving(0.0)
        # 真实 late-first 语义：回合已空转推进到边界 5，首结果此时才外部接纳。
        for n in range(5):
            mpc.step(
                world.p0_real, world.v0_real, world.x0, physical_step=n,
            )
        assert mpc._step_count == 5
        result = _timed_install_result(
            k_hit_new=20, length=25, origin_step=0,
        )
        assert mpc.accept_timed_result(result, physical_step=5) == "applied"

        # 源延迟 5 行在接纳时裁掉并扣一次：余量 15，安装缓冲从源第 5 行起。
        assert mpc._k_hit == 15
        np.testing.assert_array_equal(mpc._U_buffer, result.U_buffer[5:])
        assert mpc._U_buffer.shape == (20, _NU)

        step = mpc.step(
            world.p0_real, world.v0_real, world.x0, physical_step=5,
        )
        # 本拍取安装缓冲第 0 行（源第 5 行），不是源第 0 行。
        assert float(step.u_cmd[0]) == 5.0
        assert step.accepted_buffer_index == 0
        # 余量 15 → 14：只在本拍输出后再扣一拍，不重复扣源延迟。
        assert step.k_hit == 14
        assert step.execution_target is not None
        assert step.execution_target.k_hit == 14
    finally:
        mpc.stop()


def test_follow_uses_elapsed_step_and_keeps_target_window() -> None:
    """S4：timed 随挥用 n-start 计算 follow_step；严格 is_done 与冻结窗口不变。"""
    world = _make_world()
    policy = PlannedFollowThrough(
        follow_through_steps=4,
        follow_trigger="planned",
        dt=world.dt,
        is_position_mode=world.is_position_mode,
        NQ=world.planning.NQ,
        NU=world.planning.NU,
    )

    def factory(env: Any, config: Any, **kwargs: Any) -> MPCController:
        return MPCController(
            env,
            config,
            strategies=StrategyConfig(follow_through=policy),
            **kwargs,
        )

    mpc, _ = _construct_mpc(
        world, near_threshold=80, mpc_controller_cls=factory,
    )
    try:
        mpc.configure_timed_mode(_timed_experiment_spec())
        mpc.begin_deferred_start(world.p0_real, world.v0_real, world.x0)
        mpc.activate_timed_serving(0.0)
        result = _timed_install_result(
            k_hit_new=11, length=25, origin_step=0,
        )
        assert mpc.accept_timed_result(result, physical_step=0) == "applied"

        # R1-fix R1-02：只调用真实发生的边界；11/12 被跳过，不产生控制选择。
        steps: dict[int, Any] = {}
        for n in (*range(11), 13):
            steps[n] = mpc.step(
                world.p0_real, world.v0_real, world.x0, physical_step=n,
            )
        assert sorted(steps) == [*range(11), 13]

        # 随挥在 n=10 触发（k_hit 投影到 1），follow_step 按 n-start 计算：
        # 13-10=3 来自绝对边界差，而非调用次数（跳过 11/12 后仍为 3）。
        assert policy.follow_through_start == 10
        assert steps[10].info.get("follow_step") == 0
        assert steps[13].info.get("follow_step") == 3
        assert steps[13].info.get("follow_step") == 13 - policy.follow_through_start
        assert steps[13].phase == "follow_through"
        # 已激活随挥后，执行目标窗口保持触发前冻结值（不按物理边界投影，
        # 不因跳过 11/12 而变化）。
        for n in (10, 13):
            assert steps[n].execution_target is not None
            assert steps[n].execution_target.k_hit == 1
            np.testing.assert_array_equal(
                steps[n].execution_target.p_hit,
                np.array([0.10, -0.20, 1.10]),
            )

        # 原严格 is_done `>`：随挥内第 4 步仍执行，第 5 步才完成。
        follow_step4 = mpc.step(
            world.p0_real, world.v0_real, world.x0, physical_step=14,
        )
        assert follow_step4.phase == "follow_through"
        assert follow_step4.info.get("follow_step") == 4
        done_step = mpc.step(
            world.p0_real, world.v0_real, world.x0, physical_step=15,
        )
        assert done_step.phase == "done"
        assert done_step.info.get("timed_stop_reason") == "follow_through_done"
    finally:
        mpc.stop()


# ── R1-fix R1-01：run_timed WAIT 路径的取消/截止已完成事实（真实 SimComponent） ──
#
# B2/S6 退休首飞的 ``SimComponent.advance_ball`` 后，原“首步内取消/截止恰一
# 物理步、末步取消保留全部已完成步、取消优先且同一绝对 deadline 不续期”的
# 精确验收改由唯一真实无计划入口承接：run_timed 等待首计划相位逐步调用
# ``wait_hold_control`` → ``execute_unplanned(control_source="startup_hold")``。
# 这里使用真实 ``SimComponent`` + 确定性半隐式欧拉环境（不播种 history），
# 因此六类 history 的帧数就是真实已完成物理步数。


class _WaitPathExecutor:
    """包装真实 SimComponent：记录无计划执行，可按次数置位取消令牌。

    仅转发执行端协议方法（``__getattr__``）；不复制物理实现、不伪造 history。
    """

    def __init__(
        self,
        component: Any,
        *,
        cancel_token: Any | None = None,
        cancel_after: int | None = None,
    ) -> None:
        self._component = component
        self._cancel_token = cancel_token
        self._cancel_after = cancel_after
        self.unplanned_calls: list[int] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._component, name)

    def execute_unplanned(
        self,
        u_cmd: np.ndarray,
        *,
        control_source: str,
        physical_step: int,
    ) -> None:
        self._component.execute_unplanned(
            u_cmd,
            control_source=control_source,
            physical_step=physical_step,
        )
        self.unplanned_calls.append(int(physical_step))
        if (
            self._cancel_token is not None
            and self._cancel_after is not None
            and len(self.unplanned_calls) >= int(self._cancel_after)
        ):
            self._cancel_token._cancelled = True


def _wait_path_component() -> tuple[Any, Any]:
    """构造真实 SimComponent 与半隐式欧拉环境（初态与速度均非零）。"""
    from tests.test_sim_components import (
        _HOLD_Q0,
        _HOLD_QDOT0,
        _integrating_component,
        _IntegratingHoldEnv,
    )

    env = _IntegratingHoldEnv(_HOLD_Q0, _HOLD_QDOT0)
    return env, _integrating_component(env)


def _wait_timing(delay_s: float) -> Any:
    """W 有限、首响应 D0 未可见的 timing spec（等待相位覆盖首步）。"""
    from src.ilqt.plan_timing import TimingExperimentSpec

    return TimingExperimentSpec(
        prepare_wait_s=0.0,
        first_response_delay_s=float(delay_s),
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="stop",
    )


def _run_wait_path(
    executor: Any,
    env: Any,
    *,
    cancellation: Any | None = None,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """经真实 run_timed WAIT 路径执行，返回 metrics。"""
    runner, _executor, _safety = _make_timed_runner(executor=executor)
    return runner.run_timed(
        response=_TimedResponse(
            release_runtime_s=float(env.dt) * 4,
            mpc=_TimedFakeMpc(),
        ),
        timing=_wait_timing(float(env.dt) * 4),
        serve_runtime_s=0.0,
        observation_steps=10,
        main_cutoff_step=40,
        dt=float(env.dt),
        deadline_monotonic=deadline_monotonic,
        cancellation=cancellation,
    )


def _six_history_lengths(component: Any) -> list[int]:
    """按设计合同顺序返回六类逐物理步 history 的帧数。"""
    return [
        len(component.X_history),
        len(component.U_history),
        len(component.ball_pos_history),
        len(component.ball_vel_history),
        len(component.tcp_speed_history),
        len(component.tau_history),
    ]


def test_wait_hold_cancel_after_first_step_keeps_single_recorded_step() -> None:
    """R1-01：首步内取消后恰一物理步、六类各一帧、无额外物理步。"""
    env, component = _wait_path_component()
    token = _TimedCancellation()
    executor = _WaitPathExecutor(component, cancel_token=token, cancel_after=1)

    metrics = _run_wait_path(executor, env, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 1
    assert executor.unplanned_calls == [0]
    assert env.step_full_calls == 1
    assert component.completed_execute_calls == 1
    assert component.physical_step == 1
    assert _six_history_lengths(component) == [1, 1, 1, 1, 1, 1]
    assert len(component.distances_history) == 1
    assert len(component.normal_align_history) == 1


def test_wait_hold_cancel_before_run_advances_no_physics() -> None:
    """R1-01：预取消零物理步、零执行、六类 history 为空。"""
    env, component = _wait_path_component()
    token = _TimedCancellation()
    token._cancelled = True
    executor = _WaitPathExecutor(component)

    metrics = _run_wait_path(executor, env, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 0
    assert executor.unplanned_calls == []
    assert env.step_full_calls == 0
    assert component.completed_execute_calls == 0
    assert component.physical_step == 0
    assert _six_history_lengths(component) == [0, 0, 0, 0, 0, 0]


def test_wait_hold_deadline_after_first_step_keeps_single_recorded_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-01：首步内绝对 deadline 到期后恰一物理步且 timeout 归因。"""
    import src.ilqt.episode_runner as runner_module

    env, component = _wait_path_component()
    deadlines: list[float | None] = []

    def _deadline_after_first_step(
        deadline: float | None, *, clock: Any = None,
    ) -> bool:
        del clock
        deadlines.append(deadline)
        return env.step_full_calls >= 1

    monkeypatch.setattr(
        runner_module, "deadline_reached", _deadline_after_first_step
    )
    executor = _WaitPathExecutor(component)

    metrics = _run_wait_path(
        executor, env, deadline_monotonic=5.0,
    )

    assert metrics["stop_reason"] == "timeout"
    assert metrics["total_steps"] == 1
    assert executor.unplanned_calls == [0]
    assert env.step_full_calls == 1
    assert _six_history_lengths(component) == [1, 1, 1, 1, 1, 1]
    # 同一绝对 deadline 在所有协作边界上不被重置。
    assert deadlines
    assert set(deadlines) == {5.0}


def test_wait_hold_deadline_expired_before_serve_advances_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-01：进入前已到期零物理步、零执行、六类 history 为空。"""
    import src.ilqt.episode_runner as runner_module

    env, component = _wait_path_component()

    def _deadline_always_expired(
        deadline: float | None, *, clock: Any = None,
    ) -> bool:
        del deadline, clock
        return True

    monkeypatch.setattr(
        runner_module, "deadline_reached", _deadline_always_expired
    )
    executor = _WaitPathExecutor(component)

    metrics = _run_wait_path(executor, env, deadline_monotonic=0.0)

    assert metrics["stop_reason"] == "timeout"
    assert metrics["total_steps"] == 0
    assert executor.unplanned_calls == []
    assert env.step_full_calls == 0
    assert _six_history_lengths(component) == [0, 0, 0, 0, 0, 0]


def test_wait_hold_cancel_on_final_planned_step_keeps_all_four_steps() -> None:
    """R1-01：末步取消保留全部已完成四步事实，不丢帧、不补步。"""
    env, component = _wait_path_component()
    token = _TimedCancellation()
    # D0=4*dt：n=0..3 为等待步，第 4 次执行后取消尚未进入首计划接纳。
    executor = _WaitPathExecutor(component, cancel_token=token, cancel_after=4)

    metrics = _run_wait_path(executor, env, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 4
    assert executor.unplanned_calls == [0, 1, 2, 3]
    assert env.step_full_calls == 4
    assert component.completed_execute_calls == 4
    assert _six_history_lengths(component) == [4, 4, 4, 4, 4, 4]


def test_wait_hold_cancel_takes_priority_over_deadline_without_clock_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-01：取消置位时绝不读取 deadline 时钟（取消优先）。"""
    import src.ilqt.episode_runner as runner_module

    env, component = _wait_path_component()
    token = _TimedCancellation()
    token._cancelled = True
    calls: list[float | None] = []

    def _forbidden_deadline(
        deadline: float | None, *, clock: Any = None,
    ) -> bool:
        del clock
        calls.append(deadline)
        raise AssertionError("取消优先：不应读取绝对 deadline")

    monkeypatch.setattr(runner_module, "deadline_reached", _forbidden_deadline)
    executor = _WaitPathExecutor(component)

    metrics = _run_wait_path(executor, env, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 0
    assert calls == []
    assert env.step_full_calls == 0


def test_wait_hold_without_termination_keeps_all_wait_steps() -> None:
    """R1-01：无取消/无 deadline 时等待相位仍逐物理步推进全部步。"""
    env, component = _wait_path_component()
    executor = _WaitPathExecutor(component)
    runner, _executor, _safety = _make_timed_runner(executor=executor)

    metrics = runner.run_timed(
        response=_TimedResponse(
            release_runtime_s=float(env.dt) * 4,
            mpc=_TimedFakeMpc(),
        ),
        timing=_wait_timing(float(env.dt) * 4),
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=40,
        dt=float(env.dt),
    )

    # 前四步全部是等待首计划的无计划步；观察窗口 T 满即正常结束。
    assert metrics["total_steps"] == 4
    assert executor.unplanned_calls == [0, 1, 2, 3]
    assert env.step_full_calls == 4
    assert component.completed_execute_calls == 4
    assert _six_history_lengths(component) == [4, 4, 4, 4, 4, 4]


def test_wait_hold_cancel_without_deadline_never_reads_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-01：deadline=None 时取消路径不读取单调时钟。"""
    import src.ilqt.episode_runner as runner_module

    env, component = _wait_path_component()
    token = _TimedCancellation()
    executor = _WaitPathExecutor(component, cancel_token=token, cancel_after=1)

    def _forbidden_clock() -> float:
        raise AssertionError("deadline=None 时不得读取单调时钟")

    monkeypatch.setattr(runner_module.time, "monotonic", _forbidden_clock)

    metrics = _run_wait_path(executor, env, cancellation=token)

    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 1
    assert _six_history_lengths(component) == [1, 1, 1, 1, 1, 1]


# ===========================================================================
# S2/A2：execution.max_steps 进入准备预算与 timed 主段截止（H/T 独立）
# ===========================================================================


def test_execution_cap_enters_preparation_budget_without_moving_horizon() -> None:
    """显式 cap 在准备阶段成为主段预算；规划时域 H 与 F 字段保持独立。"""
    from dataclasses import replace

    from src.sim.episode.preparation import prepare_ball_state_unavailable

    config = replace(_make_config(), runtime_overrides={"max_steps": 123})
    world = prepare_episode_world(config)
    # runtime 解析/应用后仍保留唯一请求值（不写 None、不丢键）。
    assert int(world.runtime["max_steps"]) == 123
    # H 仍是规划时域，不因执行 cap 改变；World.total_steps 原语义（H）不变。
    assert int(world.total_horizon) == int(world.total_steps)
    assert int(world.total_steps) != 123
    # 准备快照的主段预算取同一 cap（零执行半可用准备也记录实际预算）。
    prep = prepare_ball_state_unavailable(world)
    assert int(prep.total_steps) == 123
    assert int(prep.total_horizon) == int(world.total_horizon)
    assert int(prep.follow_through_steps) == int(world.follow_through_steps)


class _AlwaysActiveTimedController(_R201TimedPlanController):
    """主段永不完结的窄计划控制器替身：用于证明主段截止由 cap 控制。"""

    def step(
        self,
        ball_pos: Any,
        ball_vel: Any,
        arm_state: Any,
        *,
        physical_step: int,
        ball_estimate: Any = None,
    ) -> Any:
        """始终返回 ACTIVE 计划步（不报告 done）。"""
        del ball_pos, ball_vel, arm_state, ball_estimate
        n = int(physical_step)
        self.step_calls.append(n)
        return SimpleNamespace(
            phase="active",
            control_source="planned",
            plan_id=0,
            accepted_buffer_index=0,
            u_cmd=np.zeros(_NU, dtype=np.float64),
            info={},
            execution_target=ExecutionTarget(
                k_hit=99,
                p_hit=np.zeros(3, dtype=np.float64),
                n_des=np.zeros(3, dtype=np.float64),
            ),
        )


def test_timed_explicit_cap_controls_main_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """timed：显式 cap 时 main_cutoff=min(B,T)；H/T/首计划期限保持独立。

    断言真实 ``run_timed`` 实参、timing_report 与实际执行计数；默认无 cap
    回合保持现行 ``H+F`` 截止合同。
    """
    from dataclasses import replace

    from src.ilqt.episode_runner import EpisodeRunner
    from src.sim.episode.execution import run_v12_episode_impl

    observation_steps = 6
    cap = 3
    captured: dict[str, Any] = {}
    real_run_timed = EpisodeRunner.run_timed

    def _spy_run_timed(self: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return real_run_timed(self, **kwargs)

    monkeypatch.setattr(EpisodeRunner, "run_timed", _spy_run_timed)
    config = replace(
        _make_config(), runtime_overrides={"max_steps": int(cap)}
    )
    result = run_v12_episode_impl(
        config,
        timing=_r201_timing(),
        evaluation_protocol=_r201_protocol(observation_steps),
        mpc_controller_cls=_AlwaysActiveTimedController,
    )
    horizon = int(config.mpc_config["total_horizon"])
    follow = int(config.mpc_config["follow_through_steps"])
    report = result.timing_report
    # 实际预算同源：运行实参、报告字段、执行计数一致。
    assert captured["main_cutoff_step"] == min(cap, observation_steps) == 3
    assert report["main_cutoff_step"] == 3
    assert report["effective_parameters"]["main_cutoff_step"] == 3
    # 观察窗口仍按 T 计数（主段截止不被 T 扩成观察预算，也不截断观察证据）。
    assert int(result.metrics["total_steps"]) == observation_steps
    # H 与 T 保持独立：规划期限仍是 H，观察窗口仍是 T。
    assert captured["plan_deadline_step"] == horizon
    assert captured["observation_steps"] == observation_steps
    assert int(report["effective_parameters"]["total_horizon"]) == horizon
    assert int(report["observation_steps"]) == observation_steps

    # 默认无 cap：main_cutoff 仍为 H+F（旧合同逐字不变）。
    captured.clear()
    default = run_v12_episode_impl(
        _make_config(),
        timing=_r201_timing(),
        evaluation_protocol=_r201_protocol(observation_steps),
        mpc_controller_cls=_AlwaysActiveTimedController,
    )
    assert captured["main_cutoff_step"] == horizon + follow
    assert default.timing_report["main_cutoff_step"] == horizon + follow
    assert int(default.metrics["total_steps"]) == observation_steps


# ===========================================================================
# S1：回合预算事实与准备交接（World/Prep 同一 budget 对象）
# ===========================================================================


def test_preparation_keeps_budget_identity_and_legacy_fields() -> None:
    """准备各路径携带同一预算对象：正常/未就绪取 B，legacy 不可达仍为 H。

    真实 R1D World →（正常 target + compose）/ 未就绪 / legacy 不可达三条
    路径都验证 ``budget`` 是同一对象，并保留各自的既有初态与 ``total_steps``
    语义：正常/未就绪 = ``budget.main_steps``；legacy 不可达仍为规划期限 H，
    原零初态/零随挥例外不变。
    """
    from dataclasses import replace as _replace

    from src.sim.episode.preparation import (
        _legacy_unreachable_preparation,
        compose_episode_preparation,
        prepare_ball_state_unavailable,
    )

    cap = 123
    world = prepare_episode_world(
        _replace(_make_config(), runtime_overrides={"max_steps": cap})
    )
    budget = world.budget
    horizon = int(world.total_horizon)

    # World 只投影预算记录：H/F 与预算同源，cap 使 B 与 H 可区分。
    assert budget.total_horizon == horizon
    assert budget.requested_cap == cap
    assert budget.main_steps == cap
    assert budget.main_steps != horizon
    assert int(world.follow_through_steps) == int(budget.follow_through_steps)

    # 正常路径（真实 target + 旧顺序组合）：budget 同对象，total_steps=B。
    target = prepare_episode_target(world)
    assert target.hit_info is not None
    normal = compose_episode_preparation(world, target)
    assert normal.budget is budget
    assert normal.total_horizon == world.total_horizon == budget.total_horizon
    assert normal.total_steps == budget.main_steps == cap
    assert int(normal.follow_through_steps) == int(budget.follow_through_steps)
    np.testing.assert_array_equal(normal.p0_real, world.p0_real)
    np.testing.assert_array_equal(normal.v0_real, world.v0_real)

    # 未就绪路径：budget 同对象，预算=B，真实初态/随挥事实保留。
    unavailable = prepare_ball_state_unavailable(world)
    assert unavailable.budget is budget
    assert unavailable.total_steps == budget.main_steps == cap
    assert int(unavailable.follow_through_steps) == int(budget.follow_through_steps)
    np.testing.assert_array_equal(unavailable.p0_real, world.p0_real)
    np.testing.assert_array_equal(unavailable.v0_real, world.v0_real)
    np.testing.assert_array_equal(unavailable.x0, world.x0)

    # legacy 不可达：budget 同对象，total_steps 仍为 H，零初态例外保持。
    legacy = _legacy_unreachable_preparation(world)
    assert legacy.budget is budget
    assert legacy.total_steps == horizon == budget.total_horizon
    assert legacy.total_steps != budget.main_steps
    np.testing.assert_array_equal(legacy.p0_real, np.zeros(3))
    np.testing.assert_array_equal(legacy.v0_real, np.zeros(3))
    assert legacy.x0.shape == (0,)
    assert int(legacy.follow_through_steps) == 0


# ===========================================================================
# S2：预算事实（EpisodeBudgetFacts）真正到达普通/早退/timed 消费者
# ===========================================================================


def _budget_facts(
    *,
    total_horizon: int,
    follow_through_steps: int,
    requested_cap: int | None,
    main_steps: int,
    legacy_early_max_steps: int,
) -> Any:
    """手写预算事实替身：期望值全部由用例显式给出，不调用被测投影。"""
    from src.sim.episode_runtime import EpisodeBudgetFacts

    return EpisodeBudgetFacts(
        total_horizon=int(total_horizon),
        follow_through_steps=int(follow_through_steps),
        requested_cap=requested_cap,
        main_steps=int(main_steps),
        legacy_early_max_steps=int(legacy_early_max_steps),
    )


def _budget_prep(facts: Any, *, total_steps: int, execution: Any) -> Any:
    """普通编排准备替身：旧 ``total_steps`` 故意与预算事实不同。

    真实准备阶段（S1）``total_steps == budget.main_steps``；这里故意让二者
    不一致，用于锁定消费者只读 ``prep.budget`` 投影，而不是旧 ``total_steps``
    或重新推导的配置公式。
    """
    return SimpleNamespace(
        hit_info=object(),
        total_steps=int(total_steps),
        limits=SimpleNamespace(terminal_exempt_steps=0),
        physics_snapshot=object(),
        execution=execution,
        is_position_mode=True,
        bundle=SimpleNamespace(),
        budget=facts,
    )


def test_budget_facts_reach_early_and_timed_consumers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S2：普通、未就绪早退与 timed 编排只消费 budget 事实投影。

    预算事实替身故意与旧字段（``prep.total_steps``/配置公式）不同：普通
    Runner 实参、恢复窗初值、实际执行步数、结果 ``main_budget``，未就绪
    零执行早退的 ``main_budget``，以及 timed 的 ``main_cutoff_step`` 都必须
    来自 ``prep.budget``/``world.budget``。期望值全部手写，不调用被测预算
    方法计算期望；H（``plan_deadline_step``）与 T（``observation_steps``）
    互不替代。
    """
    from dataclasses import replace as dataclass_replace

    from src.ilqt.episode_runner import EpisodeRunner
    from src.sim.episode import execution as execution_module
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.execution import run_v12_episode_impl
    from tests.test_episode_decomposition import (
        _install_s4_stage_spies,
        _resolved_config,
        _s4_assembly,
        _S4FakeMpc,
        _S4FakeSim,
    )

    protocol_total = 12
    protocol = EvaluationProtocol(
        total_steps=protocol_total,
        min_post_contact_steps=0,
        contact_deadline_step=protocol_total - 1,
    )

    # ── 1. 普通编排：Runner 实参 / 恢复窗初值 / 实际执行步数 / 结果预算 ──
    # (事实, 期望主段步数)；覆盖无 cap T<H+F、no_follow_through、cap B=T、cap B>T。
    ordinary_cases = [
        # 无 cap、有效 F=4：B=H+F=14，T=12 < B → 普通主段截到 T。
        (
            _budget_facts(
                total_horizon=10,
                follow_through_steps=4,
                requested_cap=None,
                main_steps=14,
                legacy_early_max_steps=14,
            ),
            12,
        ),
        # 无 cap、no_follow_through：B=H=10 < T=12 → 主段是 B，不是 T。
        (
            _budget_facts(
                total_horizon=10,
                follow_through_steps=0,
                requested_cap=None,
                main_steps=10,
                legacy_early_max_steps=14,
            ),
            10,
        ),
        # 显式 cap 且 B=T=12。
        (
            _budget_facts(
                total_horizon=10,
                follow_through_steps=4,
                requested_cap=12,
                main_steps=12,
                legacy_early_max_steps=14,
            ),
            12,
        ),
        # 显式 cap 且 B=15 > T=12 → 主段截到 T。
        (
            _budget_facts(
                total_horizon=10,
                follow_through_steps=4,
                requested_cap=15,
                main_steps=15,
                legacy_early_max_steps=14,
            ),
            12,
        ),
    ]
    for facts, expected_main_steps in ordinary_cases:
        sim = _S4FakeSim()
        # 旧字段 total_steps=9 故意与 budget.main_steps 不同。
        prep = _budget_prep(facts, total_steps=9, execution=sim)
        mpc = _S4FakeMpc()
        assembly, _safety, sim = _s4_assembly(mpc, executor=sim)
        # 装配初值故意给错：编排必须在 Runner 之前覆写成实际主段预算。
        assembly.recovery_window_state = {"max_steps": 0}
        captured: dict[str, Any] = {}
        real_run = assembly.runner.run

        def _spy_run(
            *args: Any,
            _captured: dict[str, Any] = captured,
            _assembly: Any = assembly,
            _real_run: Any = real_run,
            **kwargs: Any,
        ) -> Any:
            """记录 Runner 实参与本步恢复窗口状态后转交真实 runner。"""
            _captured["max_steps"] = int(kwargs["max_steps"])
            _captured["window"] = dict(_assembly.recovery_window_state)
            return _real_run(*args, **kwargs)

        monkeypatch.setattr(assembly.runner, "run", _spy_run)
        recorded: dict[str, Any] = {}
        _install_s4_stage_spies(monkeypatch, prep, assembly, recorded)

        result = run_v12_episode_impl(
            _resolved_config(), evaluation_protocol=protocol
        )

        assert result.kind == "built"
        assert captured["max_steps"] == expected_main_steps
        # 恢复窗初值：Runner 看到的是编排覆写后的同一个实际预算整数。
        assert captured["window"] == {"max_steps": expected_main_steps}
        metrics = recorded["build_result"]["run_metrics"]
        assert metrics["total_steps"] == expected_main_steps
        assert recorded["build_result"]["main_budget"] == expected_main_steps
        # 真实执行计数：主段 = 预算，剩余预算由恢复保持补到 T。
        assert len(sim.executed) == protocol_total
        recovery = recorded["capture"]["recovery"]
        assert recovery.start_step == expected_main_steps
        assert recovery.steps == protocol_total - expected_main_steps

    # 普通编排替身（准备/装配/结果入口）退出，避免污染后续真实 timed 路径。
    monkeypatch.undo()

    # ── 2. 感知未就绪零执行早退：legacy=H+rawF；有协议=min(B,T) ──
    class _UnreadyPerception:
        """未就绪感知替身：首帧只有位置、估计恒 None。"""

        def reset(self) -> None:
            """记录一次接纳前重置（本测试不校验次数）。"""

        def observe(self, step: int = 0, *, now: float = 0.0) -> None:
            """记录首帧观测时刻（本测试不产生估计）。"""

        def get_ball_estimate(
            self, step: int = 0, *, state_at: float = 0.0
        ) -> None:
            """恒返回 None：模拟首帧尚不足形成完整估计。"""

    perception = _UnreadyPerception()
    unready_facts = _budget_facts(
        total_horizon=10,
        follow_through_steps=4,
        requested_cap=None,
        main_steps=14,
        legacy_early_max_steps=14,
    )
    unready_prep = SimpleNamespace(
        budget=unready_facts,
        # 旧字段与 budget 故意不同：零执行结果必须读 budget 投影。
        total_steps=9,
        limits=SimpleNamespace(terminal_exempt_steps=0),
        runtime={},
        config=_resolved_config(),
        physics_snapshot=None,
        execution=SimpleNamespace(dt=0.005),
    )
    monkeypatch.setattr(
        execution_module,
        "prepare_episode_world",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        execution_module, "build_episode_perception", lambda world: perception
    )
    monkeypatch.setattr(
        execution_module,
        "prepare_ball_state_unavailable",
        lambda world: unready_prep,
    )
    monkeypatch.setattr(
        execution_module,
        "_finalize_unreachable_safety_evidence",
        lambda prep: None,
    )
    early_captured: dict[str, Any] = {}

    def _spy_unready(prep_arg: Any, **kwargs: Any) -> Any:
        """记录零执行未就绪结果层的预算实参，不构造真实结果。"""
        early_captured["main_budget"] = kwargs["main_budget"]
        early_captured["prep"] = prep_arg
        return SimpleNamespace(kind="unready")

    monkeypatch.setattr(
        execution_module, "build_ball_state_unavailable_result", _spy_unready
    )
    perception_config = dataclass_replace(
        _resolved_config(), perception_config={"obs_freq_effective": 200.0}
    )

    # 无评价协议、无 cap：旧结果层口径 H+rawF=14（显式 int，不再传 None）。
    unready_result = run_v12_episode_impl(perception_config)
    assert unready_result.kind == "unready"
    assert early_captured["prep"] is unready_prep
    assert early_captured["main_budget"] == 14

    # 有评价协议：ordinary 早退取 min(B=14, T=12)=12。
    unready_result = run_v12_episode_impl(
        perception_config, evaluation_protocol=protocol
    )
    assert unready_result.kind == "unready"
    assert early_captured["main_budget"] == 12

    # 未就绪零执行替身退出，timed 段使用真实 World/装配/执行链路。
    monkeypatch.undo()

    # ── 3. timed 编排：main_cutoff_step 来自 world.budget；H/T 互不替代 ──
    timed_total = 6
    timed_protocol = _r201_protocol(timed_total)
    captured_timed: dict[str, Any] = {}
    real_run_timed = EpisodeRunner.run_timed

    def _spy_run_timed(self: Any, **kwargs: Any) -> Any:
        """记录真实 timed Runner 收到的预算与观察/规划期限实参。"""
        captured_timed.clear()
        captured_timed.update(kwargs)
        return real_run_timed(self, **kwargs)

    monkeypatch.setattr(EpisodeRunner, "run_timed", _spy_run_timed)
    base_config = _make_config()
    horizon = int(base_config.mpc_config["total_horizon"])
    assert horizon == 200
    follow_mpc = {
        **base_config.mpc_config,
        "follow_through_steps": 4,
        "no_follow_through": False,
    }
    no_follow_mpc = {**follow_mpc, "no_follow_through": True}
    timed_cases = [
        # 无 cap、有效 F=4：timed 主段截止仍 H+F=204（不被 T=6 截断）。
        (dataclass_replace(base_config, mpc_config=follow_mpc), horizon + 4),
        # 无 cap、no_follow_through：有效 F=0 → 截止 H=200。
        (dataclass_replace(base_config, mpc_config=no_follow_mpc), horizon),
        # 显式 cap 且 B=T=6。
        (dataclass_replace(base_config, runtime_overrides={"max_steps": 6}), 6),
        # 显式 cap 且 B=9 > T=6 → 截止截到 T=6。
        (dataclass_replace(base_config, runtime_overrides={"max_steps": 9}), 6),
    ]
    for config, expected_main_cutoff in timed_cases:
        result = run_v12_episode_impl(
            config,
            timing=_r201_timing(),
            evaluation_protocol=timed_protocol,
            mpc_controller_cls=_AlwaysActiveTimedController,
        )
        report = result.timing_report
        # 实际预算同源：Runner 实参、报告字段、结果记录一致。
        assert captured_timed["main_cutoff_step"] == expected_main_cutoff
        assert report["main_cutoff_step"] == expected_main_cutoff
        assert (
            report["effective_parameters"]["main_cutoff_step"]
            == expected_main_cutoff
        )
        # H 与 T 不互相替代：规划期限仍是 H，观察窗口仍是 T。
        assert captured_timed["plan_deadline_step"] == horizon
        assert captured_timed["observation_steps"] == timed_total
        assert captured_timed["max_steps"] == timed_total
        assert int(result.metrics["total_steps"]) == timed_total
        assert int(report["effective_parameters"]["total_horizon"]) == horizon
        assert int(report["observation_steps"]) == timed_total
