"""R1-fix replan 策略与安装来源契约测试（A-P1/A-P3/A-P5/M6/E4）。

用真实 RM65 规划环境 + 真实工厂/求解器验证 ``do_replan`` 的对外契约，避免
只测外壳：

- A-P1：``solver_step_policy`` 必须真实传到 solver（line_search →
  ``skip_linesearch=False``，fixed → ``True``）；首规划/近段/远段既有的迭代
  预算、``fp_limits``、``use_fast_lin`` 职责不变；并用真实二次目标验证
  line_search 的候选步长集合与 fixed 的固定步长在输出上确实不同。
- A-P3：目标构建前 ``env_plan`` 必须摆到 replan 起点 ``x_current``；
  ``context.x_current`` 是 replan 起点、``context.p_schedule`` 是生产
  ``p_hit_new``（调度目标）、``context.p_hit`` 是 ``p_terminal_v5``（含
  follow_through 前移）；前序 scratch 状态不得改变目标与成本。
- A-P5：``ablation_mode="select_one"`` 是场景选择模式，保留单候选硬选且不
  叠加走廊/softmin，不得被成本组合四模式白名单拒绝。
- M6：``PlanResult``/``ObjectiveReport`` 的初始/最终成本必须与其 breakdown
  同口径（``sum(breakdown) == evaluate``），softmin 生效时 replan 侧不得复制
  普通 terminal 分项。
- E4：``control_origin``/``solver_control_hash``/``installed_source_hash``
  必须对应“实际安装进 buffer 的序列”；degraded 时安装 JT fallback 序列，
  不得把失败的 solver 输出标成 JT。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ilqt import replan_core
from src.ilqt.async_replanner import PlanRequest
from src.ilqt.objectives import PlanningObjective
from src.ilqt.objectives.factory import DEFAULT_OBJECTIVE_FACTORY
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.replan_core import _array_sha256, do_replan
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import ILQTSolver
from src.ilqt.solver import build_solver as build_solver_impl
from src.ilqt.tube_types import HitWindow, ReplanState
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

_CFG = RealRobotConfig()
_BALL_POS = np.array([0.0, -1.5, 1.8])
_BALL_VEL = np.array([0.0, 2.0, 1.0])
_BALL_SPEED = float(np.linalg.norm(_BALL_VEL))
_D_HAT = -_BALL_VEL / _BALL_SPEED
_V_HIT_DESIRED = 1.8 * _D_HAT
_DEFAULT_ALPHAS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.01)


# ---------------------------------------------------------------------------
# 环境 / 请求 / 配置夹具
# ---------------------------------------------------------------------------


def _build_env() -> PlanningEnv:
    """构建位置模式 PlanningEnv（左臂位姿已设置，与 test_replan_core 同源）。"""
    env = PlanningEnv(dt=DT)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left
    return env


def _build_request(
    env: PlanningEnv,
    *,
    step: int = 0,
    is_first_plan: bool = True,
    k_hit_current: int = 0,
    u_prev: np.ndarray | None = None,
) -> PlanRequest:
    """构建与生产同源的规划请求（真实球观测 + 真实当前臂状态）。"""
    return PlanRequest(
        x_current=env.get_arm_state(),
        ball_pos=_BALL_POS.copy(),
        ball_vel=_BALL_VEL.copy(),
        step=int(step),
        k_hit_current=int(k_hit_current),
        U_prev=np.zeros((0, 6)) if u_prev is None else np.array(u_prev, copy=True),
        p_hit_current=_BALL_POS.copy(),
        v_hit_desired=_V_HIT_DESIRED.copy(),
        n_des_current=_D_HAT.copy(),
        d_hat=_D_HAT.copy(),
        is_first_plan=bool(is_first_plan),
    )


def _make_config(**overrides: object) -> object:
    """构建小预算真实 MPC 配置，聚焦策略/语义而非单次求解规模。"""
    config = build_real_robot_mpc_config(_CFG)
    config.solver_backend = "python"
    config.far_plan_policy = "optimize"
    config.far_threshold = 10_000
    config.near_threshold = 1
    config.fixed_horizon = 30
    config.first_plan_iters = 2
    config.near_plan_iters = 1
    config.max_iter_per_plan = 1
    config.ablation_mode = "none"
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def _run_replan(
    config: object,
    *,
    env_plan: PlanningEnv | None = None,
    request: PlanRequest | None = None,
    state: ReplanState | None = None,
    objective_factory: object | None = None,
    objective_inputs: object | None = None,
):
    """运行一次真实 do_replan，返回 (result, env_plan)。"""
    env = _build_env()
    plan_env = _build_env() if env_plan is None else env_plan
    robot_limits = build_robot_limits(env, _CFG)
    plan_request = _build_request(env) if request is None else request
    result = do_replan(
        plan_request,
        plan_env,
        ReplanState() if state is None else state,
        config,
        robot_limits,
        build_solver(),
        objective_factory=objective_factory,
        objective_inputs=objective_inputs,
    )
    return result, plan_env


# ---------------------------------------------------------------------------
# 观测钩子：solver 参数、线搜索候选、目标构建上下文
# ---------------------------------------------------------------------------


class _SolverSpy:
    """包装真实求解器，记录 do_replan 实际传入的 solve_few_iters 参数。"""

    def __init__(self, inner: object) -> None:
        self._inner = inner
        self.calls: list[dict[str, object]] = []

    def solve_few_iters(self, env, cost_fn, x0, U_init, **kwargs):
        self.calls.append(
            {
                "max_iter": kwargs.get("max_iter"),
                "skip_linesearch": kwargs.get("skip_linesearch"),
                "limits": kwargs.get("limits"),
                "use_fast_lin": kwargs.get("use_fast_lin"),
            }
        )
        return self._inner.solve_few_iters(env, cost_fn, x0, U_init, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def _install_solver_spy(monkeypatch) -> list[_SolverSpy]:
    """替换 replan_core.build_solver，返回已创建的 spy 列表（按调用顺序）。"""
    created: list[_SolverSpy] = []
    real_build = build_solver_impl

    def _spy(**kwargs):
        wrapper = _SolverSpy(real_build(**kwargs))
        created.append(wrapper)
        return wrapper

    monkeypatch.setattr(replan_core, "build_solver", _spy)
    return created


def _install_forward_spy(monkeypatch) -> list[dict[str, object]]:
    """记录 iLQR 前向候选的 alpha_list 与实际接受 alpha（真实求解路径）。"""
    recorded: list[dict[str, object]] = []
    original = ILQTSolver._forward_objective

    def _spy(self, env, problem, X_nom, U_nom, Ks, ks, alpha_list, limits, lo, hi,
             baseline, *, accept_any_valid=False):
        result = original(
            self, env, problem, X_nom, U_nom, Ks, ks, alpha_list, limits, lo, hi,
            baseline, accept_any_valid=accept_any_valid,
        )
        recorded.append(
            {
                "alpha_list": tuple(float(a) for a in alpha_list),
                "accepted_alpha": (
                    None if result.get("alpha") is None else float(result["alpha"])
                ),
                "valid": bool(result.get("valid")),
            }
        )
        return result

    monkeypatch.setattr(ILQTSolver, "_forward_objective", _spy)
    return recorded


class _RecordingFactory:
    """包装真实目标工厂，记录构建目标瞬间的 context 与环境状态。"""

    def __init__(self) -> None:
        self.inner = DEFAULT_OBJECTIVE_FACTORY
        self.records: list[dict[str, object]] = []

    def prepare(self, *args, **kwargs):
        return self.inner.prepare(*args, **kwargs)

    def __call__(self, inputs, context, env):
        self.records.append(
            {
                "context": context,
                "arm_state": np.asarray(env.get_arm_state(), dtype=np.float64).copy(),
                "ee_pos": np.asarray(env.get_ee_pos(), dtype=np.float64).copy(),
            }
        )
        return self.inner(inputs, context, env)


# ---------------------------------------------------------------------------
# A-P1：solver_step_policy 真实传参 + 线搜索/固定步长语义
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["line_search", "fixed"])
@pytest.mark.parametrize("path", ["first", "near", "far"])
def test_solver_step_policy_reaches_solver(monkeypatch, policy: str, path: str) -> None:
    """A-P1：三种路径 × 两种 policy 的真实 solve_few_iters 参数。"""
    if path == "first":
        config = _make_config(solver_step_policy=policy, first_plan_iters=2)
        request = _build_request(_build_env(), is_first_plan=True)
        expected_max_iter = 2
        expected_limits_none = True
        expected_fast_lin = False
    elif path == "near":
        config = _make_config(
            solver_step_policy=policy, near_plan_iters=1, near_threshold=1000,
        )
        request = _build_request(
            _build_env(), is_first_plan=False, step=10, k_hit_current=100,
            u_prev=np.zeros((30, 6)),
        )
        expected_max_iter = 1
        expected_limits_none = True
        expected_fast_lin = True
    else:
        config = _make_config(
            solver_step_policy=policy, max_iter_per_plan=1, near_threshold=1,
        )
        request = _build_request(
            _build_env(), is_first_plan=False, step=10, k_hit_current=100,
            u_prev=np.zeros((30, 6)),
        )
        expected_max_iter = 1
        expected_limits_none = False
        expected_fast_lin = True

    solver_spies = _install_solver_spy(monkeypatch)
    forward_calls = _install_forward_spy(monkeypatch)

    result, _env_plan = _run_replan(config, request=request)

    assert result.outcome == "ok"
    assert len(solver_spies) == 1, "do_replan 必须真实调用内部 build_solver"
    call = solver_spies[0].calls[-1]
    assert call["skip_linesearch"] == (policy == "fixed")
    assert call["max_iter"] == expected_max_iter
    assert call["use_fast_lin"] is expected_fast_lin
    if expected_limits_none:
        assert call["limits"] is None, "首/近段的 fp_limits 既有职责必须保留"
    else:
        assert isinstance(call["limits"], RobotLimits)

    assert forward_calls, "真实求解路径必须发生前向候选评估"
    if policy == "fixed":
        assert all(rec["alpha_list"] == (0.5,) for rec in forward_calls)
        # fixed 语义：只尝试 0.5 固定步长（可接受成本高于基线的有效候选）
        assert any(rec["accepted_alpha"] == 0.5 for rec in forward_calls)
    else:
        assert any(rec["alpha_list"] == _DEFAULT_ALPHAS for rec in forward_calls), (
            "line_search 必须把完整 alpha_list 交给 solver（真多步长搜索）"
        )
        tried = {float(a) for rec in forward_calls for a in rec["alpha_list"]}
        assert set(_DEFAULT_ALPHAS) <= tried


class _QuadLocalCost:
    """局部二次代价 ``0.5 * w * ||q - c||^2``（实现 LocalCost 协议，导入手算）。"""

    def __init__(self, nq: int, weight: float, center: np.ndarray) -> None:
        self.nq = int(nq)
        self.weight = float(weight)
        self.center = np.asarray(center, dtype=np.float64).copy()

    def _q(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)[: self.nq]

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        diff = self._q(x) - self.center
        return 0.5 * self.weight * float(diff @ diff)

    def running_derivatives(self, x, u, k):
        xi = np.asarray(x, dtype=np.float64)
        nx = int(xi.size)
        nu = int(np.asarray(u).size)
        lx = np.zeros(nx, dtype=np.float64)
        lx[: self.nq] = self.weight * (xi[: self.nq] - self.center)
        lu = np.zeros(nu, dtype=np.float64)
        lxx = np.zeros((nx, nx), dtype=np.float64)
        lxx[: self.nq, : self.nq] = self.weight * np.eye(self.nq)
        lux = np.zeros((nu, nx), dtype=np.float64)
        luu = np.zeros((nu, nu), dtype=np.float64)
        return lx, lu, lxx, lux, luu

    def terminal_cost(self, x: np.ndarray) -> float:
        return 0.0

    def terminal_derivatives(self, x: np.ndarray):
        nx = int(np.asarray(x, dtype=np.float64).size)
        return np.zeros(nx, dtype=np.float64), np.zeros((nx, nx), dtype=np.float64)

    def breakdown(self, X, U):
        Xa = np.asarray(X, dtype=np.float64)
        total = 0.0
        for k in range(np.asarray(U).shape[0]):
            total += self.running_cost(Xa[k], np.asarray(U)[k], k)
        return {"test_quad": float(total)}

    def describe(self):
        from src.ilqt.objectives.terms import TermDescriptor

        return (
            TermDescriptor(
                id="test_quad",
                role="running",
                enabled=True,
                weight_values=(self.weight,),
                weight_shape=(self.nq,),
                units="1/rad2",
                gradient_method="analytic",
                hessian_method="analytic",
            ),
        )


def test_line_search_and_fixed_outputs_differ_on_fixed_quadratic(monkeypatch) -> None:
    """A-P1：真实固定二阶问题上 line_search 与 fixed 的候选/输出差异合理。"""
    env = _build_env()
    x0 = env.get_arm_state()
    horizon = 8
    U_init = np.zeros((horizon, env.NU), dtype=np.float64)
    center = np.asarray(x0[: env.NQ], dtype=np.float64) + 0.25
    objective = PlanningObjective(_QuadLocalCost(env.NQ, 200.0, center))

    forward_calls = _install_forward_spy(monkeypatch)

    solver_fixed = build_solver_impl(
        env=env, backend="python", objective=objective, horizon=horizon,
    )
    mark = len(forward_calls)
    _X_f, U_fixed, cost_fixed, ok_fixed = solver_fixed.solve_few_iters(
        env, None, x0, U_init, max_iter=2, skip_linesearch=True,
    )
    fixed_calls = forward_calls[mark:]

    solver_line = build_solver_impl(
        env=env, backend="python", objective=objective, horizon=horizon,
    )
    mark = len(forward_calls)
    _X_l, U_line, cost_line, ok_line = solver_line.solve_few_iters(
        env, None, x0, U_init, max_iter=2, skip_linesearch=False,
    )
    line_calls = forward_calls[mark:]

    assert ok_fixed and ok_line
    # fixed 只尝试 0.5 固定步长；候选接受即返回（不要求严格下降）
    assert fixed_calls
    assert all(rec["alpha_list"] == (0.5,) for rec in fixed_calls)
    assert all(rec["accepted_alpha"] == 0.5 for rec in fixed_calls)
    # line_search 尝试完整 alpha_list，并从下降候选中选优
    assert line_calls
    assert any(rec["alpha_list"] == _DEFAULT_ALPHAS for rec in line_calls)
    assert any(rec["accepted_alpha"] != 0.5 for rec in line_calls), (
        "line_search 的接受步长不应被强制成 fixed 的 0.5"
    )
    # 两种语义的真实输出不同，且都产生有限成本
    assert not np.allclose(U_fixed, U_line), "line_search 与 fixed 输出不应相同"
    assert np.isfinite(cost_fixed[-1]) and np.isfinite(cost_line[-1])
    assert float(cost_line[-1]) <= float(cost_fixed[-1]) + 1e-9, (
        "line_search 在候选集合内选优，成本不应高于 fixed 固定步长"
    )


# ---------------------------------------------------------------------------
# A-P3：ObjectiveBuildContext 起点语义（x_current / p_schedule / p_hit）
# ---------------------------------------------------------------------------


def test_factory_builds_from_replan_start_state() -> None:
    """A-P3：构建目标时 env_plan 已摆到 replan 起点，context 字段语义正确。"""
    factory = _RecordingFactory()
    env = _build_env()
    request = _build_request(env, is_first_plan=True)
    config = _make_config(follow_through_length=0.4)

    result, _env_plan = _run_replan(
        config, request=request, objective_factory=factory, objective_inputs=None,
    )

    assert factory.records, "必须真实调用目标工厂"
    record = factory.records[-1]
    context = record["context"]
    # context.x_current 必须是 replan 起点（请求携带的当前臂状态）
    assert np.allclose(np.asarray(context.x_current), request.x_current)
    # 目标构建瞬间 env_plan 必须已恢复/摆到 x_current（IK/warm-start/Tube 不残留）
    assert np.allclose(np.asarray(record["arm_state"]), request.x_current), (
        "目标构建前必须把 env_plan 摆到 context.x_current 并 update_kinematics"
    )
    # 调度目标 p_schedule = 生产 p_hit_new；终端目标 p_hit = p_terminal_v5
    assert np.allclose(
        np.asarray(getattr(context, "p_schedule", None)), result.p_hit_new,
    ), "context.p_schedule 必须是生产 p_hit_new（不含 follow_through 前移）"
    expected_terminal = np.asarray(result.p_hit_new) + 0.4 * _D_HAT
    assert np.allclose(np.asarray(context.p_hit), expected_terminal), (
        "context.p_hit 必须是 p_terminal_v5（含 follow_through 前移）"
    )
    # 真实工厂构建出的目标与求解仍然可用
    assert result.solver_ok
    assert len(result.U_buffer) > 0


def test_target_build_is_invariant_to_scratch_env_state() -> None:
    """A-P3：同一 replan 条件下，前序 scratch 环境状态不得影响目标/成本。"""
    factory = _RecordingFactory()
    env = _build_env()
    request = _build_request(env, is_first_plan=True)
    config = _make_config(follow_through_length=0.4)

    env_plan_a = _build_env()
    env_plan_b = _build_env()
    scratch = env_plan_b.get_arm_state()
    env_plan_b.set_arm_state(scratch + 0.05 * np.arange(scratch.size, dtype=np.float64))
    env_plan_b.update_kinematics()

    result_a, _ = _run_replan(
        config, env_plan=env_plan_a, request=request,
        objective_factory=factory, objective_inputs=None,
    )
    record_a = factory.records[-1]
    result_b, _ = _run_replan(
        config, env_plan=env_plan_b, request=request,
        objective_factory=factory, objective_inputs=None,
    )
    record_b = factory.records[-1]

    context_a = record_a["context"]
    context_b = record_b["context"]
    assert np.allclose(np.asarray(context_a.x_current), np.asarray(context_b.x_current))
    assert np.allclose(np.asarray(context_a.p_hit), np.asarray(context_b.p_hit))
    if getattr(context_a, "p_schedule", None) is not None:
        assert np.allclose(
            np.asarray(context_a.p_schedule), np.asarray(context_b.p_schedule),
        )
    # 目标构建瞬间的环境状态只由请求定义的 x_current 决定
    assert np.allclose(np.asarray(record_a["arm_state"]), np.asarray(record_b["arm_state"]))
    assert np.allclose(np.asarray(record_a["ee_pos"]), np.asarray(record_b["ee_pos"]))
    # 同一请求的真实初/末成本与安装序列一致（scratch 不改变规划结果）
    assert result_a.installed_source_hash == result_b.installed_source_hash
    assert np.allclose(result_a.U_buffer, result_b.U_buffer)
    assert np.allclose(result_a.U_mpc_full, result_b.U_mpc_full)


# ---------------------------------------------------------------------------
# A-P5：select_one 场景选择不被成本组合白名单拒绝
# ---------------------------------------------------------------------------


def test_select_one_scenario_mode_builds_base_objective() -> None:
    """A-P5：select_one 保留单候选硬选，向工厂传基础成本模式 none。"""
    factory = _RecordingFactory()
    config = _make_config(ablation_mode="select_one")

    result, _env_plan = _run_replan(
        config, objective_factory=factory, objective_inputs=None,
    )

    assert result.outcome == "ok"
    assert result.solver_ok, "select_one 必须完成真实目标构建与求解"
    assert result.iters_plan > 0
    record = factory.records[-1]
    context = record["context"]
    # 场景选择模式不得作为成本组合传入目标装配，也不得叠加走廊/softmin
    assert context.ablation_mode == "none"
    report = result.objective_report
    assert report is not None
    ids = [str(term.get("id", "")) for term in report.terms]
    assert not any("tube_corridor" in term_id for term_id in ids)
    assert not any("softmin" in term_id.lower() for term_id in ids)
    assert report.context.get("ablation_mode") == "none"
    # select_one 仍是单点硬选（真实硬选候选来自窗口，只规划一个目标）
    assert result.solver_ok and result.k_hit_new > 0


# ---------------------------------------------------------------------------
# M6：初始/最终成本与 breakdown 同一 evaluate 口径
# ---------------------------------------------------------------------------


def _synthetic_three_candidate_window(ball_pos: np.ndarray, ball_vel: np.ndarray) -> HitWindow:
    """构造 3 候选合成击球窗口（暴露 softmin 终端分项与 evaluate 口径差异）。"""
    k_candidates = np.array([10, 20, 30], dtype=np.int64)
    gravity = np.array([0.0, 0.0, -9.81])
    times = k_candidates.astype(np.float64) * DT
    p_ball = (
        np.asarray(ball_pos, dtype=np.float64)[None, :]
        + np.asarray(ball_vel, dtype=np.float64)[None, :] * times[:, None]
        + 0.5 * gravity[None, :] * (times[:, None] ** 2)
    )
    v_ball = (
        np.asarray(ball_vel, dtype=np.float64)[None, :]
        + gravity[None, :] * times[:, None]
    )
    return HitWindow(
        best_k=20,
        k_candidates=k_candidates,
        p_ball_candidates=p_ball,
        v_ball_candidates=v_ball,
        weights=np.ones(3, dtype=np.float64),
    )


def _install_synthetic_window(monkeypatch) -> dict[str, int]:
    """替换 replan_core.search_hit_window，返回 3 候选合成窗口（记录调用次数）。"""
    counts = {"calls": 0}

    def _fake_search(env, ball_pos, ball_vel, shoulder_pos, workspace_radius,
                     horizon, config, ball_direction="y", current_step=0,
                     robot_limits=None, init_q=None):
        counts["calls"] += 1
        return _synthetic_three_candidate_window(ball_pos, ball_vel)

    monkeypatch.setattr(replan_core, "search_hit_window", _fake_search)
    return counts


def _assert_breakdown_matches_evaluate(report) -> None:
    """断言报告初始/最终成本与 breakdown 同口径，且 softmin 生效时不复制普通终端。"""
    assert report is not None
    assert report.final_cost is not None and report.initial_cost is not None
    final_sum = float(sum(float(v) for v in report.final_cost_breakdown.values()))
    initial_sum = float(sum(float(v) for v in report.initial_cost_breakdown.values()))
    assert final_sum == pytest.approx(float(report.final_cost), rel=1e-9, abs=1e-9), (
        "最终成本与 breakdown 必须使用同一 evaluate 语义"
    )
    assert initial_sum == pytest.approx(float(report.initial_cost), rel=1e-9, abs=1e-9), (
        "初始成本与 breakdown 必须使用同一 evaluate 语义"
    )


@pytest.mark.parametrize("mode", ["none", "tube_only", "softmin_only", "full"])
def test_replan_cost_breakdown_matches_evaluate(monkeypatch, mode: str) -> None:
    """M6：四消融模式下真实工厂 do_replan 的 sum(breakdown)==evaluate。"""
    _install_synthetic_window(monkeypatch)
    config = _make_config(ablation_mode=mode, fixed_horizon=40)
    result, _env_plan = _run_replan(config)

    report = result.objective_report
    _assert_breakdown_matches_evaluate(report)
    breakdown = dict(report.final_cost_breakdown)
    ids = [str(term.get("id", "")) for term in report.terms]
    if mode in ("softmin_only", "full"):
        # softmin 生效：普通 terminal 分项必须被剔除，加入实际 softmin 分项
        assert not any("TerminalHitTerm" in key for key in breakdown), (
            "softmin 生效时 replan 侧不得复制普通 terminal 分项"
        )
        assert any("softmin" in key.lower() for key in breakdown), (
            "softmin 生效时必须出现实际 softmin 终端分项"
        )
        assert any("softmin" in term_id.lower() for term_id in ids)
    else:
        assert not any("softmin" in key.lower() for key in breakdown)
    if mode in ("tube_only", "full"):
        assert any("tube_corridor" in term_id for term_id in ids)
    else:
        assert not any("tube_corridor" in term_id for term_id in ids)


def test_replan_cost_breakdown_matches_evaluate_without_candidates() -> None:
    """M6：0 候选（无 Tube）时降级为 none 模式，成本/breakdown 仍同口径。"""
    config = _make_config(ablation_mode="full", tube_cfg=None)
    result, _env_plan = _run_replan(config)

    report = result.objective_report
    _assert_breakdown_matches_evaluate(report)
    assert report.context.get("ablation_mode") == "none"
    ids = [str(term.get("id", "")) for term in report.terms]
    assert not any("tube_corridor" in term_id for term_id in ids)
    assert not any("softmin" in term_id.lower() for term_id in ids)


# ---------------------------------------------------------------------------
# E4：PlanResult 安装源字段语义（solver / solver_postprocessed / jt fallback）
# ---------------------------------------------------------------------------


class _DegradedSolver:
    """始终失败的真实求解器替身：返回固定“失败 solver 输出”并置 usable=False。"""

    last_solve_diagnostics = None

    def solve_few_iters(self, env, cost_fn, x0, U_init, **kwargs):
        horizon = int(np.asarray(U_init).shape[0])
        U_fail = np.full((horizon, env.NU), 7.0, dtype=np.float64)
        X_fail = np.zeros((horizon + 1, env.NX), dtype=np.float64)
        return X_fail, U_fail, [], False


def test_solver_ok_install_source_fields(monkeypatch) -> None:
    """E4：solver_ok 时安装源=solver 序列，两 hash 与安装序列一致。"""
    result, _env_plan = _run_replan(_make_config())

    assert result.solver_ok and result.outcome == "ok"
    assert result.control_origin == "solver"
    assert result.solver_control_hash is not None
    assert len(result.solver_control_hash) == 64
    assert len(result.installed_source_hash or "") == 64
    # controller 按 solver_ok=True 安装 U_mpc_full → 哈希必须对应它
    assert result.solver_control_hash == _array_sha256(result.U_mpc_full)
    assert result.installed_source_hash == _array_sha256(result.U_mpc_full)
    # U_buffer 是安装序列的前缀（现行 replan 安装规则）
    assert np.array_equal(result.U_buffer, result.U_mpc_full[: len(result.U_buffer)])
    report = result.objective_report
    assert report is not None
    assert report.control_origin == result.control_origin
    assert report.solver_control_hash == result.solver_control_hash
    assert report.installed_source_hash == result.installed_source_hash


def test_degraded_solver_installs_jt_fallback(monkeypatch) -> None:
    """E4：solver_ok=False 时安装真正 JT fallback 序列，并把来源标成 jt。"""
    monkeypatch.setattr(
        replan_core, "build_solver", lambda **kwargs: _DegradedSolver(),
    )
    result, _env_plan = _run_replan(_make_config())

    assert result.solver_ok is False
    assert result.outcome == "degraded"
    # 失败 solver 输出被保留在 U_mpc_full；真正安装的是 JT fallback 序列
    assert np.allclose(result.U_mpc_full, 7.0), "U_mpc_full 必须保留失败 solver 原始输出"
    assert not np.allclose(result.U_buffer, 7.0), "U_buffer 必须是 JT fallback 序列"
    assert len(result.U_buffer) > 0
    assert np.all(np.isfinite(result.U_buffer))
    # 来源与哈希必须描述“实际安装序列”，不得把失败 solver 输出标成 JT
    assert result.control_origin == "jt"
    assert result.solver_control_hash is None, (
        "degraded 时不得把失败 solver 输出记为 solver_control_hash"
    )
    assert result.installed_source_hash == _array_sha256(result.U_buffer)
    report = result.objective_report
    assert report is not None
    assert report.status == "degraded"
    assert report.control_origin == "jt"
    assert report.solver_control_hash is None
    assert report.installed_source_hash == result.installed_source_hash


def test_far_jt_install_source_matches_controller_install_rule() -> None:
    """E4：far JT（solver_ok=True）时 controller 安装 U_mpc_full，哈希须对应它。"""
    env = _build_env()
    request = _build_request(
        env, is_first_plan=False, step=10, k_hit_current=100,
        u_prev=np.zeros((0, 6)),
    )
    config = _make_config(far_plan_policy="jt", far_threshold=5)

    result, _env_plan = _run_replan(config, request=request)

    assert result.iters_plan == 0, "far JT 捷径不应执行 solver"
    assert result.solver_ok is True
    assert result.control_origin == "jt"
    # solver_ok=True → controller 安装 U_mpc_full；installed hash 必须对应它
    assert result.installed_source_hash == _array_sha256(result.U_mpc_full)
    assert np.array_equal(result.U_buffer, result.U_mpc_full[: len(result.U_buffer)])
    report = result.objective_report
    assert report is not None
    assert report.control_origin == "jt"
    assert report.installed_source_hash == result.installed_source_hash
