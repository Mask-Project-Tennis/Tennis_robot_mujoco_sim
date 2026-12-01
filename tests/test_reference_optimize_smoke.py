"""关节参考目标真实优化冒烟测试（B3 / T9 切片）。

本文件只新增测试，不修改 ``src/`` 与既有测试。覆盖 T9 对真实生产入口的要求：

1. 以 ``schema_version=1`` 的关节参考输入（``q_ref`` 为回合绝对时序，共
   ``N+1`` 行）经 ``resolve_mpc_config_motion_weights`` →
   ``objective_settings_from_config`` → ``DEFAULT_OBJECTIVE_FACTORY.prepare``
   得到冻结的 ``ObjectiveInputs``；
2. 在 RM65 六维位置模式规划环境上调用真实 ``do_replan``，config 显式设置
   ``far_plan_policy="optimize"``、``solver_step_policy="line_search"``、
   ``far_threshold`` 极小，solver 后端分别用 ``python`` 与 ``auto`` 两跑；
   首规划之后接一次同回合非首 far 规划（``k_hit`` 落在远段），保证非首规划
   真实进入优化而非 ``far_jt`` 早退；
3. 断言优化真实发生（``iters_plan>0``、成本下降、候选被接受）且
   ``objective_report`` 字段完整（目标身份、状态、实际后端、参考项权重、
   有限成本、安装来源哈希）；
4. 断言参考窗口按 ``request_step`` 对齐：两轮规划选帧不同，窗口逐行等于
   参考文件原始行，不插值、不补帧。

证据（pytest 输出、``probe_result_*.json``、窗口首行数值）由同源探针
``_b3work/ref_smoke/probe_optimize_smoke.py`` 与
``_b3work/ref_smoke/pytest_run.log`` 保存。
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from src.ilqt import replan_core
from src.ilqt.async_replanner import PlanRequest, PlanResult
from src.ilqt.mpc_controller import MPCConfig
from src.ilqt.objectives.core import PlanningObjective
from src.ilqt.objectives.factory import (
    DEFAULT_OBJECTIVE_FACTORY,
    FORMULA_VERSION,
    DefaultObjectiveFactory,
    env_joint_names,
    objective_settings_from_config,
    objective_spec_from_mapping,
)
from src.ilqt.objectives.reference import (
    JointReference,
    JointReferenceRunningTerm,
    JointReferenceTerminalTerm,
)
from src.ilqt.objectives.reporting import ObjectiveReport
from src.ilqt.objectives.types import ObjectiveInputs, ObjectiveSpec
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.replan_core import do_replan
from src.ilqt.solver import TERMINATION_VALUES, build_solver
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
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_CFG = RealRobotConfig()

#: 参考输入的行数、权重与两个 request_step；行数需覆盖 far 窗口
#: ``request_step + horizon_plan + 1``。
_REFERENCE_ROWS = 400
_REFERENCE_WEIGHT = 5.0
_TERMINAL_REFERENCE_WEIGHT = 2.0
_FIRST_STEP = 0
_FAR_STEP = 10
#: far_threshold 取极小值，让非首规划必然落在 far 段。
_FAR_THRESHOLD = 1
#: ``auto`` 若 C++ 扩展在本工作树编译可用会选 ``cpp``，否则回退 Python。
_BACKENDS = ("python", "auto")
_ALLOWED_ACTUAL_BACKENDS = frozenset({"cpp", "python-analytic", "python-fd"})


# ---------- RM65 六维夹具（与 tests/test_objective_pipeline.py 同源） ----------


def _configure_env(env: PlanningEnv, mode: str) -> None:
    """按执行器模式配置环境并复位到 RM65 初始位姿。"""
    if mode == "position":
        env.configure_actuator_mode("position", kp=KP, kd=KD)
    elif mode == "torque":
        env.configure_actuator_mode("torque")
    else:  # pragma: no cover - 参数化只接受两种模式
        raise ValueError(f"未知执行器模式：{mode!r}")
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left


def _build_env(mode: str = "position") -> PlanningEnv:
    """构建 RM65 规划环境（六维，指定执行器模式）。"""
    env = PlanningEnv(dt=DT)
    _configure_env(env, mode)
    return env


def _build_request(
    env: PlanningEnv,
    *,
    step: int = 0,
    is_first_plan: bool = True,
    k_hit_current: int = 0,
    u_prev: np.ndarray | None = None,
) -> PlanRequest:
    """构建可达球首次/滚动规划请求（与 tests/test_replan_core.py 同源）。"""
    ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)
    ball_vel = np.array([0.0, 2.0, 1.0], dtype=np.float64)
    d_hat = -ball_vel / float(np.linalg.norm(ball_vel))
    controls = (
        np.zeros((0, env.NU), dtype=np.float64) if u_prev is None else u_prev
    )
    return PlanRequest(
        x_current=env.get_arm_state().copy(),
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        step=step,
        k_hit_current=k_hit_current,
        U_prev=controls,
        p_hit_current=ball_pos.copy(),
        v_hit_desired=1.8 * d_hat,
        n_des_current=d_hat.copy(),
        d_hat=d_hat.copy(),
        is_first_plan=is_first_plan,
    )


# ---------- 关节参考输入（schema_version=1，q_ref 绝对时序 N+1 行） ----------


def _write_reference_yaml(
    path: Path,
    *,
    names: tuple[str, ...],
    dt: float,
    rows: int = _REFERENCE_ROWS,
) -> Path:
    """写一份 schema_version=1 的关节参考输入（JSON 是 YAML 子集）。"""
    k = np.arange(rows, dtype=np.float64)[:, None]
    cols = np.arange(len(names), dtype=np.float64)[None, :]
    q_ref = 0.02 * np.sin(0.05 * k + 0.15 * cols)
    payload = {
        "schema_version": 1,
        "dt": float(dt),
        "joint_names": list(names),
        "q_ref": q_ref.tolist(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _reference_spec(path: Path) -> ObjectiveSpec:
    """由输入文件构造 T7 目标规格（严格白名单参数）。"""
    return objective_spec_from_mapping(
        {
            "spec_version": 1,
            "id": "tennis_joint_reference",
            "params": {
                "reference_path": str(path),
                "reference_weight": _REFERENCE_WEIGHT,
                "terminal_reference_weight": _TERMINAL_REFERENCE_WEIGHT,
            },
        }
    )


def _reference_inputs(
    env_plan: PlanningEnv,
    mode: str,
    config: MPCConfig,
    path: Path,
    base_dir: Path,
) -> ObjectiveInputs:
    """走生产 settings 适配入口 prepare 一次参考目标输入。"""
    from src.sim.configuration.objectives import (
        resolve_mpc_config_motion_weights,
    )

    factory: DefaultObjectiveFactory = DEFAULT_OBJECTIVE_FACTORY
    dt = float(env_plan.dt)
    motion_weights, _ = resolve_mpc_config_motion_weights(
        config, getattr(config, "cost_config", None), dt=dt
    )
    settings = objective_settings_from_config(
        config,
        motion_weights=motion_weights,
        tube_config=getattr(config, "tube_cfg", None),
    )
    return factory.prepare(
        _reference_spec(path),
        dt=dt,
        joint_names=env_joint_names(env_plan),
        actuator_mode=mode,
        settings=settings,
        base_dir=base_dir,
    )


class _BuildSolverSpy:
    """捕获 ``do_replan`` 实际构建的目标，再转调真实 ``build_solver``。

    只观察，不替换求解器实现；真实求解仍由生产 ``build_solver`` 完成。
    """

    def __init__(self) -> None:
        self.objectives: list[PlanningObjective] = []
        self._real_build_solver = replan_core.build_solver

    def __call__(self, **kwargs: object) -> object:
        objective = kwargs.get("objective")
        assert isinstance(objective, PlanningObjective)
        self.objectives.append(objective)
        return self._real_build_solver(**kwargs)


def _extract_reference_terms(
    objective: PlanningObjective,
) -> tuple[JointReferenceRunningTerm, JointReferenceTerminalTerm]:
    """从成本路径解包出唯一的参考运行项与参考终端项。"""
    local_cost = objective.local_cost
    base_cost = getattr(local_cost, "base_cost", local_cost)
    running = [
        term
        for term in base_cost.running_terms
        if isinstance(term, JointReferenceRunningTerm)
    ]
    terminal = [
        term
        for term in base_cost.terminal_terms
        if isinstance(term, JointReferenceTerminalTerm)
    ]
    assert len(running) == 1, f"参考运行项数量应为 1，实际 {len(running)}"
    assert len(terminal) == 1, f"参考终端项数量应为 1，实际 {len(terminal)}"
    return running[0], terminal[0]


# ---------- 断言辅助 ----------


def _assert_plan_result(
    result: PlanResult,
    *,
    env_plan: PlanningEnv,
    config: MPCConfig,
    expected_step: int,
) -> None:
    """断言 PlanResult 的 T7/T8 关键事实（优化真实发生且未走 far_jt）。"""
    assert result.outcome in ("ok", "degraded")
    assert result.request_step == expected_step
    assert result.objective_id == "tennis_joint_reference"
    assert result.formula_version == FORMULA_VERSION == "2"
    assert result.far_plan_policy == "optimize"
    assert result.solver_step_policy == "line_search"
    assert result.iters_plan > 0, "非首优化路径必须真实迭代"
    assert result.horizon_plan > 0
    # far_threshold 极小，本请求必须落在远段（> far_threshold 且 > near_threshold）。
    assert result.k_hit_new > int(config.far_threshold)
    assert np.asarray(result.U_buffer).ndim == 2
    assert np.asarray(result.U_buffer).shape[1] == int(env_plan.NU)
    assert np.isfinite(result.U_buffer).all()
    assert np.isfinite(result.U_mpc_full).all()
    if result.solver_ok:
        assert result.control_origin in ("solver", "solver_postprocessed")


def _assert_report_contract(
    report: ObjectiveReport,
    *,
    result: PlanResult,
    config: MPCConfig,
    inputs: ObjectiveInputs,
    env_plan: PlanningEnv,
    expected_step: int,
    backend: str,
) -> None:
    """只读断言 ``ObjectiveReport`` 的 T8 合同字段。"""
    assert isinstance(report, ObjectiveReport)
    # 目标身份与输入来源
    assert report.spec_id == "tennis_joint_reference"
    assert report.spec_version == 1
    assert report.formula_version == FORMULA_VERSION == "2"
    expected_sources = [
        {"role": "joint_reference", "sha256": inputs.sources[0].sha256}
    ]
    assert [dict(source) for source in report.sources] == expected_sources
    # 状态与优化结论
    assert report.status == result.outcome
    assert report.status in ("ok", "degraded")
    assert report.optimization_state == "optimized"
    if result.solver_ok:
        assert report.reason is None
    else:
        assert report.reason == "solver_not_ok"
    # 后端选择明确：请求后端来自 config，实际后端必须是已知标签。
    assert report.requested_backend == backend
    assert report.actual_backend in _ALLOWED_ACTUAL_BACKENDS
    if backend == "python":
        assert report.actual_backend.startswith("python-")
    assert isinstance(report.backend_reason, str) and report.backend_reason
    # 策略、构建上下文与参考窗口起点
    assert report.policy["far_plan_policy"] == "optimize"
    assert report.policy["solver_step_policy"] == "line_search"
    assert report.context["request_step"] == expected_step
    assert report.context["horizon"] == int(result.horizon_plan)
    assert report.context["k_hit"] == int(result.k_hit_new)
    assert report.context["actuator_mode"] == "position"
    assert report.context["ablation_mode"] == "full"
    assert report.context["dt"] == pytest.approx(float(env_plan.dt))
    assert list(report.context["joint_names"]) == list(env_joint_names(env_plan))
    assert report.reference["window_start"] == expected_step
    assert report.reference["has_source"] is True
    assert [dict(source) for source in report.reference["sources"]] == (
        expected_sources
    )
    # 目标项：JointReference 运行项 + 终端项，权重为正且与参考参数一致。
    reference_rows = [
        row for row in report.terms if "JointReference" in str(row["id"])
    ]
    assert len(reference_rows) == 2, (
        f"报告应同时含参考运行项与终端项，实际 {[row['id'] for row in reference_rows]}"
    )
    rows_by_role = {str(row["role"]): row for row in reference_rows}
    assert set(rows_by_role) == {"running", "terminal"}
    expected_weights = {
        "running": _REFERENCE_WEIGHT,
        "terminal": _TERMINAL_REFERENCE_WEIGHT,
    }
    for role, row in rows_by_role.items():
        assert row["enabled"] is True
        weights = [float(weight) for weight in row["weight_values"]]
        assert len(weights) == 1
        assert math.isfinite(weights[0]) and weights[0] > 0
        assert weights[0] == pytest.approx(expected_weights[role])
        assert row["units"] == "rad"
        effective = report.effective_weights[str(row["id"])]
        assert effective["enabled"] is True
        assert [float(weight) for weight in effective["weight_values"]] == (
            pytest.approx(weights)
        )
    # 成本与优化证据：有限、下降、候选被接受。
    assert isinstance(report.initial_cost, float)
    assert isinstance(report.final_cost, float)
    assert math.isfinite(report.initial_cost)
    assert math.isfinite(report.final_cost)
    assert report.initial_cost > 0
    assert report.final_cost < report.initial_cost, "优化后成本必须低于初值"
    assert report.candidate_accepted is True
    assert isinstance(report.candidate_cost, float)
    assert math.isfinite(report.candidate_cost)
    assert report.candidate_cost == pytest.approx(report.final_cost)
    assert report.usable is True
    assert report.termination in TERMINATION_VALUES
    assert report.iterations_requested == int(result.iters_plan)
    assert report.curvature_contract == "psd_local_model"
    assert report.unknown_fields == ()
    for breakdown in (
        report.cost_breakdown,
        report.initial_cost_breakdown,
        report.final_cost_breakdown,
    ):
        assert isinstance(breakdown, Mapping)
    # 安装来源与求解后端哈希：无 fix_joint5 后处理时安装的就是求解器输出。
    assert report.cost_scope == "solver_rollout"
    if result.solver_ok:
        assert report.control_origin == "solver"
        assert result.control_origin == "solver"
        assert report.solver_control_hash == result.solver_control_hash
        assert report.installed_source_hash == result.installed_source_hash
        assert report.solver_control_hash == report.installed_source_hash
        assert isinstance(report.solver_control_hash, str)
        assert len(report.solver_control_hash) == 64
        assert report.postprocess is None
        assert report.postprocess_cost is None


# ---------- 真实优化冒烟用例 ----------


@pytest.mark.parametrize("backend", _BACKENDS)
def test_reference_objective_drives_real_optimize_with_report_and_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    """关节参考目标经生产工厂入口真实优化，并按 request_step 选帧。"""
    mode = "position"
    env = _build_env(mode)
    names = env_joint_names(env)
    reference_path = _write_reference_yaml(
        tmp_path / "joint_reference.yaml", names=names, dt=float(env.dt)
    )

    # 生产 config：显式优化策略 + 极小 far_threshold；后端 python/auto 两跑。
    config = build_real_robot_mpc_config(_CFG)
    config.far_plan_policy = "optimize"
    config.solver_step_policy = "line_search"
    config.solver_backend = backend
    config.far_threshold = _FAR_THRESHOLD
    robot_limits = build_robot_limits(env, _CFG)
    compat_solver = build_solver(env=env, backend=backend)

    inputs = _reference_inputs(env, mode, config, reference_path, tmp_path)
    assert [source.role for source in inputs.sources] == ["joint_reference"]
    reference = JointReference.from_snapshot(inputs.sources[0])
    assert reference.rows == _REFERENCE_ROWS

    # 只观察目标构建；真实求解器仍由生产 build_solver 构造。
    spy = _BuildSolverSpy()
    monkeypatch.setattr(replan_core, "build_solver", spy)

    # 首规划：真实求解，request_step=0。
    first = do_replan(
        _build_request(env),
        env,
        ReplanState(),
        config,
        robot_limits,
        compat_solver,
        objective_factory=DEFAULT_OBJECTIVE_FACTORY,
        objective_inputs=inputs,
    )
    _assert_plan_result(first, env_plan=env, config=config, expected_step=_FIRST_STEP)
    assert first.iters_plan == int(config.first_plan_iters)

    # 同回合非首 far 规划：沿用首规划的命中步与控制序列，request_step=10。
    far_request = dataclasses.replace(
        _build_request(
            env,
            step=_FAR_STEP,
            is_first_plan=False,
            k_hit_current=int(first.k_hit_new),
            u_prev=first.U_prev.copy(),
        )
    )
    far = do_replan(
        far_request,
        env,
        ReplanState(),
        config,
        robot_limits,
        compat_solver,
        objective_factory=DEFAULT_OBJECTIVE_FACTORY,
        objective_inputs=inputs,
    )
    _assert_plan_result(far, env_plan=env, config=config, expected_step=_FAR_STEP)
    # 远段非首规划必须走优化分支的真实迭代，而不是 far_jt 早退。
    assert far.k_hit_new > int(config.near_threshold)
    assert far.iters_plan == int(config.max_iter_per_plan)
    assert far.horizon_plan == min(int(far.k_hit_new), int(config.fixed_horizon))

    # 两轮规划各构建一次目标，且报告完整。
    assert len(spy.objectives) == 2
    for result, expected_step in (
        (first, _FIRST_STEP),
        (far, _FAR_STEP),
    ):
        report = result.objective_report
        assert isinstance(report, ObjectiveReport)
        _assert_report_contract(
            report,
            result=result,
            config=config,
            inputs=inputs,
            env_plan=env,
            expected_step=expected_step,
            backend=backend,
        )

    # ---------- 参考窗口按 request_step 对齐（真实入口证据） ----------
    first_running, first_terminal = _extract_reference_terms(spy.objectives[0])
    far_running, far_terminal = _extract_reference_terms(spy.objectives[1])
    for result, running, terminal in (
        (first, first_running, first_terminal),
        (far, far_running, far_terminal),
    ):
        start = int(result.request_step)
        horizon = int(result.horizon_plan)
        expected_window = reference.q_ref[start : start + horizon + 1].copy()
        assert running.q_ref_window.shape == (horizon + 1, len(names))
        # 逐行等于参考文件原始行：不插值、不补帧、不重读文件。
        assert np.array_equal(running.q_ref_window, expected_window)
        # 终端项只保留窗口末帧（q_ref[start+horizon]），与运行窗口末帧一致。
        assert terminal.terminal_reference.shape == (len(names),)
        assert np.array_equal(terminal.terminal_reference, expected_window[-1])
        assert np.array_equal(
            running.q_ref_window[-1], terminal.terminal_reference
        )
        assert np.array_equal(running.q_ref_window[0], reference.q_ref[start])
        assert np.array_equal(
            running.q_ref_window[-1], reference.q_ref[start + horizon]
        )
        # 与参考合同 window() 的逐帧切片完全一致（含 dt/joint_names 校验）。
        assert np.array_equal(
            running.q_ref_window,
            reference.window(start, horizon, float(env.dt), names),
        )

    # 不同绝对步选帧不同：首行分别对应参考文件第 0 行与第 10 行。
    assert np.array_equal(first_running.q_ref_window[0], reference.q_ref[0])
    assert np.array_equal(far_running.q_ref_window[0], reference.q_ref[_FAR_STEP])
    assert not np.array_equal(
        first_running.q_ref_window[0], far_running.q_ref_window[0]
    )
    # 若把首规划窗口整体平移到反方向，far 窗口应不同：证明不是沿用起始帧。
    assert not np.array_equal(first_running.q_ref_window, far_running.q_ref_window)
