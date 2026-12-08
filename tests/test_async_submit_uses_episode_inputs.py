"""AsyncReplanner 使用"已冻结回合输入"的行为测试（T6 消费端）。

本文件只新增测试，不修改 ``src/``。覆盖：

1. ``submit`` 深拷贝：提交后修改调用方请求的嵌套数组，不影响后台规划；
2. ``AsyncReplanner`` 构造期冻结 ``config``/``robot_limits`` 快照：构造后
   修改外部对象不改变后台线程看到的参数；
3. 目标工厂注入：``prepare`` 不在 ``AsyncReplanner`` 内发生；工厂/inputs
   以构造期引用快照传递（外部替换工厂对象不影响已保存引用）；
4. ``MPCController`` 构造期 ``prepare`` 恰一次（start + 多次 step 后不变）；
5. 两个 ``AsyncReplanner`` 各自持有独立规划环境（env_plan 不同、
   规划结果/缓冲互不串扰）。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
from src.ilqt.mpc_controller import MPCController
from src.ilqt.objectives.factory import (
    DefaultObjectiveFactory,
    default_objective_spec,
    env_joint_names,
    objective_settings_from_config,
)
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.tube_types import ReplanState
from src.real.config import RealRobotConfig
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_real_robot_mpc_config,
    build_robot_limits,
    build_solver,
)
from tests.helpers.mpc_controller import (
    BALL_POS,
    BALL_VEL,
    build_mpc_config,
    build_rm65_env,
    install_controlled_replan,
    make_mpc,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_CFG = RealRobotConfig()


# ---------- RM65 执行/规划环境与请求夹具 ----------


def _configure_env(env: PlanningEnv) -> None:
    """配置 RM65 位置模式环境并复位到初始位姿。"""
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left


def _build_env() -> PlanningEnv:
    """构建 RM65 位置模式环境。"""
    env = PlanningEnv(dt=DT)
    _configure_env(env)
    return env


def _fresh_planning_env() -> PlanningEnv:
    """构造独立规划环境（AsyncReplanner.planning_env_factory 用）。"""
    env = PlanningEnv(dt=DT)
    _configure_env(env)
    return env


def _build_request(
    env: PlanningEnv,
    *,
    step: int = 7,
    k_hit_current: int = 120,
) -> PlanRequest:
    """构建请求（嵌套数组均新建，便于测试外部篡改）。"""
    ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)
    ball_vel = np.array([0.0, 2.0, 1.0], dtype=np.float64)
    d_hat = -ball_vel / float(np.linalg.norm(ball_vel))
    return PlanRequest(
        x_current=env.get_arm_state().copy(),
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        step=step,
        k_hit_current=k_hit_current,
        U_prev=np.zeros((0, env.NU), dtype=np.float64),
        p_hit_current=ball_pos.copy(),
        v_hit_desired=1.8 * d_hat,
        n_des_current=d_hat.copy(),
        d_hat=d_hat.copy(),
        is_first_plan=True,
    )


def _wait_for(predicate, *, timeout_s: float = 10.0) -> bool:
    """轮询等待谓词成立（5 ms 粒度）。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


# ---------- 测试替身 ----------


class _BlockingReplan:
    """阻塞式 replan_fn：进入后等待 release，再记录后台线程看到的参数。"""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.observed: dict[str, object] = {}
        self.checksum = 0.0

    def __call__(
        self,
        request: PlanRequest,
        env_plan: object,
        state: object,
        config: object,
        robot_limits: object,
        solver: object,
        **injection: object,
    ) -> PlanResult:
        self.entered.set()
        if not self.release.wait(timeout=10.0):
            raise RuntimeError("测试未按预期释放阻塞式 replan_fn")
        # 记录的是 AsyncReplanner.submit 深拷贝后的后台副本
        self.observed = {
            "step": int(request.step),
            "k_hit_current": int(request.k_hit_current),
            "ball_pos": np.array(request.ball_pos, copy=True),
            "x_current": np.array(request.x_current, copy=True),
            "u_prev_shape": tuple(request.U_prev.shape),
            "config_R": float(config.R),  # type: ignore[attr-defined]
            "limits_q_upper": np.array(robot_limits.q_upper, copy=True),  # type: ignore[attr-defined]
            "env_plan": env_plan,
            "injection": dict(injection),
        }
        self.checksum = float(
            np.sum(request.ball_pos) + np.sum(request.x_current)
        )
        return PlanResult(
            nu=int(env_plan.NU),  # type: ignore[attr-defined]
            solver_ok=True,
            iters_plan=1,
            k_hit_new=round(self.checksum),
            U_buffer=np.full((3, int(env_plan.NU)), 5.0),  # type: ignore[attr-defined]
            request_step=int(request.step),
        )


class _ImmediateReplan:
    """立即返回的 replan_fn：记录收到参数，并以固定标记填缓冲。"""

    def __init__(self, marker: float) -> None:
        self.marker = float(marker)
        self.calls = 0
        self.env_plans: list[object] = []
        self.injection: dict[str, object] = {}

    def __call__(
        self,
        request: PlanRequest,
        env_plan: object,
        state: object,
        config: object,
        robot_limits: object,
        solver: object,
        **injection: object,
    ) -> PlanResult:
        self.calls += 1
        self.env_plans.append(env_plan)
        self.injection = dict(injection)
        return PlanResult(
            nu=int(env_plan.NU),  # type: ignore[attr-defined]
            solver_ok=True,
            iters_plan=1,
            U_buffer=np.full((2, int(env_plan.NU)), self.marker),  # type: ignore[attr-defined]
            request_step=int(request.step),
        )


class _CountingFactory:
    """包装生产默认工厂，只统计 prepare/__call__ 次数（不改行为）。"""

    def __init__(self) -> None:
        self.prepare_calls = 0
        self.call_calls = 0
        self._inner = DefaultObjectiveFactory()

    def prepare(self, spec: object, **kwargs: object):
        self.prepare_calls += 1
        return self._inner.prepare(spec, **kwargs)

    def __call__(self, inputs: object, context: object, env: object):
        self.call_calls += 1
        return self._inner(inputs, context, env)


def _make_planner(
    env: PlanningEnv,
    replan_fn: object,
    *,
    config: object | None = None,
    robot_limits: object | None = None,
    **kwargs: object,
) -> AsyncReplanner:
    """构造 AsyncReplanner（默认使用独立规划环境工厂）。"""
    cfg = config if config is not None else build_real_robot_mpc_config(_CFG)
    limits = (
        robot_limits if robot_limits is not None else build_robot_limits(env, _CFG)
    )
    return AsyncReplanner(
        env,
        replan_fn,
        cfg,
        limits,
        build_solver(),
        state=ReplanState(),
        planning_env_factory=_fresh_planning_env,
        **kwargs,
    )


# ---------- 用例 1：submit 深拷贝 + 构造期冻结 config/limits ----------


def test_submit_deep_copies_request_and_freezes_snapshots() -> None:
    """提交后篡改原请求/外部配置，后台规划仍使用提交时冻结输入。"""
    env = _build_env()
    config = build_real_robot_mpc_config(_CFG)
    robot_limits = build_robot_limits(env, _CFG)
    gate = _BlockingReplan()
    planner = _make_planner(
        env, gate, config=config, robot_limits=robot_limits
    )
    planner.start()
    try:
        original_r = float(config.R)
        original_q_upper = robot_limits.q_upper.copy()
        original_ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)

        request = _build_request(env, step=7, k_hit_current=120)
        frozen_ball_pos = request.ball_pos.copy()
        frozen_x_current = request.x_current.copy()

        # 构造后修改外部 config/limits：AsyncReplanner 内应保持构造期快照
        config.R = 9.99
        robot_limits.q_upper = robot_limits.q_upper + 1.0

        assert planner.submit(request) is True
        assert gate.entered.wait(timeout=10.0), "后台规划未进入 replan_fn"

        # 后台已在执行：此时篡改"提交者"的请求嵌套数组/标量
        request.ball_pos[:] = 99.0
        request.x_current[:] = -1.0
        request.step = 999
        request.k_hit_current = 1

        gate.release.set()
        assert _wait_for(planner.has_new_plan), "后台规划未产出结果"
        result = planner.apply_new_plan()
        assert result is not None

        observed = gate.observed
        # 后台看到的是提交时（深拷贝）值，不是篡改后的值
        assert observed["step"] == 7
        assert observed["k_hit_current"] == 120
        assert np.allclose(np.asarray(observed["ball_pos"]), frozen_ball_pos)
        assert np.allclose(np.asarray(observed["x_current"]), frozen_x_current)
        assert tuple(observed["u_prev_shape"]) == (0, env.NU)  # type: ignore[arg-type]
        # 外部 config/limits 修改不进入后台（构造期 deepcopy 快照）
        assert float(observed["config_R"]) == pytest.approx(original_r)  # type: ignore[arg-type]
        assert np.allclose(
            np.asarray(observed["limits_q_upper"]), original_q_upper
        )
        # 结果值由冻结输入推导（checksum 与提交时值一致）
        expected_checksum = float(
            np.sum(original_ball_pos) + np.sum(frozen_x_current)
        )
        assert gate.checksum == pytest.approx(expected_checksum)
        assert result.k_hit_new == round(expected_checksum)
        assert result.request_step == 7
        assert result.generation == planner.generation
        assert observed["env_plan"] is planner.env_plan
    finally:
        planner.stop()


# ---------- 用例 2：工厂/inputs 以构造期快照传递，AsyncReplanner 不 prepare ----------


def test_async_replanner_forwards_factory_snapshot_without_prepare() -> None:
    """AsyncReplanner 只转发构造期保存的工厂/inputs 引用，不自行 prepare。"""
    env = _build_env()
    factory = _CountingFactory()
    spec = default_objective_spec()
    config = build_real_robot_mpc_config(_CFG)
    settings = objective_settings_from_config(config, tube_config=config.tube_cfg)
    inputs = factory.prepare(
        spec,
        dt=float(env.dt),
        joint_names=env_joint_names(env),
        actuator_mode="position",
        settings=settings,
        base_dir=REPO_ROOT,
    )
    assert factory.prepare_calls == 1

    recorder = _ImmediateReplan(marker=7.0)
    planner = _make_planner(
        env,
        recorder,
        objective_factory=factory,
        objective_inputs=inputs,
    )

    # 构造后把外部工厂变量替换成另一个对象：已保存引用不变
    replaced_factory = _CountingFactory()
    factory_snapshot = factory
    factory = replaced_factory  # type: ignore[assignment]

    assert planner._objective_factory is factory_snapshot
    assert planner._objective_inputs is inputs
    assert factory_snapshot.prepare_calls == 1
    assert replaced_factory.prepare_calls == 0

    planner.start()
    try:
        assert planner.submit(_build_request(env)) is True
        assert _wait_for(planner.has_new_plan)
        result = planner.apply_new_plan()
        assert result is not None
        # 注入到 replan_fn 的是同一对象引用（未重新 prepare / 未替换）
        assert recorder.injection["objective_factory"] is factory_snapshot
        assert recorder.injection["objective_inputs"] is inputs
        assert factory_snapshot.prepare_calls == 1
        assert replaced_factory.prepare_calls == 0
    finally:
        planner.stop()


def test_async_replanner_never_prepares_objective() -> None:
    """只传 factory 不传 inputs 时，AsyncReplanner 不调用任何 prepare。"""
    env = _build_env()
    factory = _CountingFactory()
    recorder = _ImmediateReplan(marker=1.0)
    planner = _make_planner(env, recorder, objective_factory=factory)
    assert factory.prepare_calls == 0
    planner.start()
    try:
        assert planner.submit(_build_request(env)) is True
        assert _wait_for(planner.has_new_plan)
        assert planner.apply_new_plan() is not None
        assert recorder.injection["objective_factory"] is factory
        assert recorder.injection["objective_inputs"] is None
        assert factory.prepare_calls == 0
        assert factory.call_calls == 0
    finally:
        planner.stop()


# ---------- 用例 3：MPCController 构造期 prepare 恰一次 ----------


def test_mpc_controller_prepares_objective_once() -> None:
    """MPCController 构造时 prepare 一次，start + 多次 step 后仍为一次。"""
    env = _build_env()
    config = build_real_robot_mpc_config(_CFG)
    robot_limits = build_robot_limits(env, _CFG)
    factory = _CountingFactory()
    controller = MPCController(
        env,
        config,
        robot_limits=robot_limits,
        objective_factory=factory,
    )
    # 构造期已完成一次 prepare（冻结回合输入），尚未构建目标
    assert factory.prepare_calls == 1
    assert factory.call_calls == 0
    assert controller._objective_factory is factory
    assert controller._objective_inputs is not None
    prepared_inputs = controller._objective_inputs

    ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)
    ball_vel = np.array([0.0, 2.0, 1.0], dtype=np.float64)
    controller.start(ball_pos, ball_vel, env.get_arm_state())
    try:
        assert factory.prepare_calls == 1
        # 首次规划走真实统一工厂路径，目标确实被构建
        assert factory.call_calls >= 1
        assert controller._objective_inputs is prepared_inputs

        n_steps = config.replan_interval * 2 + 2
        replanned_count = 0
        for _ in range(n_steps):
            step_result = controller.step(ball_pos, ball_vel, env.get_arm_state())
            assert step_result.u_cmd.shape == (env.NU,)
            assert np.isfinite(step_result.u_cmd).all()
            replanned_count += int(step_result.replanned)
            ball_pos = ball_pos + ball_vel * config.dt
            ball_vel = np.array(
                [ball_vel[0], ball_vel[1], ball_vel[2] - 9.81 * config.dt]
            )
        assert replanned_count >= 1
        # start + 多次 step 后 prepare 仍恰一次（冻结输入不重读/不重建）
        assert factory.prepare_calls == 1
        assert controller._objective_inputs is prepared_inputs
    finally:
        controller.stop()


# ---------- 用例 4：两个 AsyncReplanner 的独立规划环境与结果 ----------


def test_two_replanners_have_independent_planning_envs() -> None:
    """两个 AsyncReplanner 各自规划环境/结果/缓冲互不串扰。"""
    env_a = _build_env()
    env_b = _build_env()
    config = build_real_robot_mpc_config(_CFG)
    limits_a = build_robot_limits(env_a, _CFG)
    limits_b = build_robot_limits(env_b, _CFG)
    recorder_a = _ImmediateReplan(marker=111.0)
    recorder_b = _ImmediateReplan(marker=222.0)
    planner_a = _make_planner(
        env_a, recorder_a, config=config, robot_limits=limits_a
    )
    planner_b = _make_planner(
        env_b, recorder_b, config=config, robot_limits=limits_b
    )
    planner_a.start()
    planner_b.start()
    try:
        assert planner_a.submit(_build_request(env_a, step=1)) is True
        assert planner_b.submit(_build_request(env_b, step=2)) is True
        assert _wait_for(
            lambda: planner_a.has_new_plan() and planner_b.has_new_plan()
        )
        result_a = planner_a.apply_new_plan()
        result_b = planner_b.apply_new_plan()
        assert result_a is not None
        assert result_b is not None

        env_plan_a = planner_a.env_plan
        env_plan_b = planner_b.env_plan
        assert env_plan_a is not None
        assert env_plan_b is not None
        # 规划环境对象互不相同，也不是执行环境本身
        assert env_plan_a is not env_plan_b
        assert env_plan_a is not env_a
        assert env_plan_a is not env_b
        assert env_plan_b is not env_a
        assert env_plan_b is not env_b
        # replan_fn 各自拿到自己的规划环境
        assert recorder_a.env_plans == [env_plan_a]
        assert recorder_b.env_plans == [env_plan_b]
        # 结果/缓冲互不影响
        assert result_a.request_step == 1
        assert result_b.request_step == 2
        assert np.allclose(result_a.U_buffer, 111.0)
        assert np.allclose(result_b.U_buffer, 222.0)
        assert not np.allclose(result_a.U_buffer, result_b.U_buffer)
        assert planner_a.submit_count == 1
        assert planner_b.submit_count == 1
    finally:
        planner_a.stop()
        planner_b.stop()


def test_mpc_controller_records_attempt_accept_and_step_control_source() -> None:
    """MPCController 把规划尝试/接受计划写入证据，并在 step 返回控制来源。"""
    from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder

    env = _build_env()
    config = build_real_robot_mpc_config(_CFG)
    robot_limits = build_robot_limits(env, _CFG)
    factory = _CountingFactory()
    recorder = ObjectiveEvidenceRecorder()
    controller = MPCController(
        env,
        config,
        robot_limits=robot_limits,
        objective_factory=factory,
        objective_evidence=recorder,
    )
    ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)
    ball_vel = np.array([0.0, 2.0, 1.0], dtype=np.float64)
    try:
        controller.start(ball_pos, ball_vel, env.get_arm_state())
        snapshot = recorder.snapshot()
        assert snapshot["schema_version"] == 1
        attempts = snapshot["plan_attempts"]
        accepted = snapshot["accepted_plans"]
        assert attempts, "start 的首个规划必须记录 plan_attempt"
        assert accepted, "首规划真实安装 buffer 后必须记录 accepted_plan"
        attempt = attempts[0]
        assert attempt["plan_id"] == accepted[0]["plan_id"]
        assert attempt["objective_report"] is not None
        accepted_plan = accepted[0]
        assert accepted_plan["objective_id"]
        assert accepted_plan["formula_version"]
        assert accepted_plan["objective_report"] is not None

        first = controller.step(ball_pos, ball_vel, env.get_arm_state())
        assert first.control_source == "accepted_plan"
        # RM65 配置每步重规划：首步可能已接受新计划，plan_id 必须指向当前
        # 已安装的最新计划（不是旧 start 计划）。
        latest_accepted = recorder.snapshot()["accepted_plans"][-1]
        assert first.plan_id == latest_accepted["plan_id"]
        assert first.accepted_buffer_index == 0
        second = controller.step(ball_pos, ball_vel, env.get_arm_state())
        assert second.control_source in {"accepted_plan", "buffer_fallback"}
        if second.control_source == "accepted_plan":
            assert second.accepted_buffer_index == 1
    finally:
        controller.stop()


# ---------- R3-02 后半：async 结果/记录携带球输入四溯源标量 ----------


class _RaisingReplan:
    """worker 规划替身：进入即抛异常（驱动 AsyncReplanner 收敛 error 结果）。"""

    def __call__(
        self, request: PlanRequest, *args: object, **kwargs: object
    ) -> PlanResult:
        del request, args, kwargs
        raise RuntimeError("controlled worker planner failure")


def _tag_provenance(target: object) -> None:
    """给请求/结果对象写入 R3-02 四溯源标量（固定不可变事实）。"""
    target.ball_sample_id = (4, 19)  # type: ignore[attr-defined]
    target.ball_observed_at = 0.1  # type: ignore[attr-defined]
    target.ball_state_at = 0.2  # type: ignore[attr-defined]
    target.ball_source = "extrapolated"  # type: ignore[attr-defined]


def test_async_worker_error_result_carries_ball_provenance() -> None:
    """R3-02：worker 异常自建的 error PlanResult 携带请求四溯源标量。"""
    env = _build_env()
    planner = _make_planner(env, _RaisingReplan())
    planner.start()
    try:
        request = _build_request(env, step=7)
        _tag_provenance(request)
        assert planner.submit(request) is True
        assert _wait_for(planner.has_new_plan), "worker 异常结果未发布"
        result = planner.apply_new_plan()
    finally:
        planner.stop()

    assert result is not None
    assert result.outcome == "error"
    assert result.ball_sample_id == (4, 19)
    assert result.ball_observed_at == pytest.approx(0.1)
    assert result.ball_state_at == pytest.approx(0.2)
    assert result.ball_source == "extrapolated"


def test_controller_records_ball_provenance_for_async_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3-02：async 结果经正常构造 controller 记录时 attempt/accepted 均带四溯源标量。"""
    from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder

    env = build_rm65_env()
    planner = _make_planner(env, _RaisingReplan())
    planner.start()
    try:
        request = _build_request(env, step=7)
        _tag_provenance(request)
        assert planner.submit(request) is True
        assert _wait_for(planner.has_new_plan), "worker 异常结果未发布"
        error_result = planner.apply_new_plan()
    finally:
        planner.stop()
    assert error_result is not None

    # 受控首计划只替换昂贵求解边界：控制序列/溯源标量由测试给定，真实
    # 安装（写 _U_buffer）与 attempt/accepted 证据仍由生产 start 路径完成。
    success = PlanResult(
        nu=int(env.NU),
        k_hit_new=50,
        U_buffer=np.zeros((3, int(env.NU))),
        request_step=8,
    )
    _tag_provenance(success)
    install_controlled_replan(monkeypatch, success)

    recorder = ObjectiveEvidenceRecorder()
    # 正常构造：状态/证据字段全部来自 __init__，不再需要测试替身补默认值。
    controller = make_mpc(env, build_mpc_config(), objective_evidence=recorder)
    try:
        # worker 异常结果：控制器已完整构造，本方法只登记已观察到的规划事实。
        attempt_plan_id = controller._record_plan_attempt(error_result, 7)
        # 首计划尝试 + 接纳走生产安装路径（真实写入 buffer 并登记证据）。
        controller.start(BALL_POS, BALL_VEL, env.get_arm_state())

        snapshot = recorder.snapshot()
        attempts = snapshot["plan_attempts"]
        accepted = snapshot["accepted_plans"]
        # 原断言“attempt 两条、accepted 一条”：worker 失败一次 + start 首计划一次。
        assert len(attempts) == 2
        assert len(accepted) == 1

        first_attempt_plan_id = attempts[0]["plan_id"]
        second_attempt_plan_id = attempts[1]["plan_id"]
        accepted_plan_id = accepted[0]["plan_id"]
        # plan_id 顺序：先登记的 worker 失败尝试在前、首计划在后；生产首计划的
        # attempt 与 accepted 共用同一 plan_id（同一次真实安装事实）。
        assert first_attempt_plan_id == attempt_plan_id
        assert second_attempt_plan_id == accepted_plan_id
        assert first_attempt_plan_id != second_attempt_plan_id
        # accepted 只登记真实安装的成功计划（worker 失败结果不被接受）。
        assert accepted[0]["outcome"] == "ok"

        for record in attempts:
            assert tuple(record["ball_sample_id"]) == (4, 19)
            assert record["ball_observed_at"] == pytest.approx(0.1)
            assert record["ball_state_at"] == pytest.approx(0.2)
            assert record["ball_source"] == "extrapolated"

        # accepted 记录与安装来源 result 同源，携带同一份四溯源标量。
        assert tuple(accepted[0]["ball_sample_id"]) == (4, 19)
        assert accepted[0]["ball_observed_at"] == pytest.approx(0.1)
        assert accepted[0]["ball_state_at"] == pytest.approx(0.2)
        assert accepted[0]["ball_source"] == "extrapolated"
    finally:
        controller.stop()
