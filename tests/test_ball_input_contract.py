"""S3 球输入合同：单次估计快照、绝对/局部步换算、请求溯源与快照隔离。

覆盖：
- 真值路径（``ball_estimate=None``/``origin_step=0``）输入逐位不变；
- 感知路径目标/首请求共用同一估计快照，绝对步 ``n`` 与剩余期限只换算一次；
- 候选窗口在感知路径裁剪到 ``H-n``，且候选仍是局部步（不叠加偏移）；
- ``PlanRequest`` 最小溯源标量经既有 ``deepcopy`` 快照隔离，提交后修改源
  数组不影响后台求解输入。
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanRequest
from src.ilqt.mpc_controller import MPCController
from src.perception.types import BallEstimate
from src.sim.episode.assembly import prepare_initial_response
from src.sim.episode.preparation import (
    EpisodeTargetPreparation,
    prepare_episode_target,
)

_TOTAL_HORIZON = 200


def _estimate(*, origin_step: int = 7) -> BallEstimate:
    """构造一个固定估计快照（位置/速度与 World 名义 p0/v0 明显不同）。"""
    return BallEstimate(
        sample_id=(2, 17),
        observed_at=0.5,
        state_at=0.5 + origin_step * 0.005,
        position=np.array([1.0, 2.0, 3.0]),
        velocity=np.array([0.0, -5.0, 1.0]),
        source="filtered",
    )


class _FakeExecution:
    """目标计算依赖的最小查询环境替身（记录预测期限）。"""

    def __init__(self) -> None:
        self.predicted_horizons: list[int] = []
        self.ik_calls: list[tuple[np.ndarray, np.ndarray]] = []

    def predict_ball_trajectory(
        self, p0: np.ndarray, v0: np.ndarray, horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.predicted_horizons.append(int(horizon))
        t = np.arange(1, int(horizon) + 1, dtype=np.float64)[:, None] * 0.005
        positions = np.asarray(p0, dtype=np.float64) + t * np.asarray(v0)
        velocities = np.repeat(
            np.asarray(v0, dtype=np.float64)[None, :], int(horizon), axis=0,
        )
        return positions, velocities

    def solve_ik(
        self, target: np.ndarray, *, q_init: np.ndarray,
        max_iter: int, eps: float,
    ) -> np.ndarray:
        self.ik_calls.append((np.asarray(target), np.asarray(q_init)))
        return np.asarray(q_init, dtype=np.float64)


def _world(execution: _FakeExecution) -> SimpleNamespace:
    """构造 prepare_episode_target 需要的最小 World 字段集。"""
    limits = SimpleNamespace(
        q_lower=np.full(7, -2.0), q_upper=np.full(7, 2.0),
    )
    return SimpleNamespace(
        # live 执行环境与查询环境必须是不同对象（fail-closed 合同）。
        execution=SimpleNamespace(name="live"),
        mpc_cfg={
            "near_threshold": 50,
            "far_threshold": 50,
            "target_speed": 1.8,
            "racket_speed": 1.8,
            "ablation_mode": "full",
            "normal_flip": False,
        },
        hit_direction_vec=np.array([0.0, 1.0, 0.0]),
        hit_direction_config_source="test",
        fixed_direction_value=False,
        total_horizon=_TOTAL_HORIZON,
        p0=np.array([0.5, -6.0, 1.1]),
        v0=np.array([0.0, 6.0, -0.2]),
        shoulder_pos=np.array([0.0, 0.0, 1.2]),
        workspace_radius=0.9,
        tube_cfg=object(),
        limits=limits,
        init_q=np.zeros(7),
    )


def _patched_target_deps(
    monkeypatch: Any,
    execution: _FakeExecution,
) -> tuple[list[dict[str, Any]], object]:
    """把击打点/候选窗口替换成可控事实，并记录实际入参。

    Returns:
        ``(调用记录, 候选窗口哨兵)``；记录按真实调用顺序追加。
    """
    import src.sim.episode.preparation as prep

    window_calls: list[dict[str, Any]] = []
    sentinel_window = object()

    def fake_find(
        env: Any, p0: np.ndarray, v0: np.ndarray,
        shoulder: np.ndarray, radius: float, horizon: int,
    ) -> dict[str, Any]:
        window_calls.append(
            {"find_horizon": int(horizon), "p0": np.asarray(p0).copy()},
        )
        return {
            "k_hit": 5,
            "p_hit": np.array([1.0, 0.4, 1.2]),
            "v_ball_hit": np.array([0.0, -5.0, 0.0]),
        }

    def fake_search(
        env: Any, p0: np.ndarray, v0: np.ndarray,
        shoulder: np.ndarray, radius: float, horizon: int,
        config: Any, *, ball_direction: str, current_step: int,
        robot_limits: Any, init_q: np.ndarray,
    ) -> Any:
        window_calls.append(
            {
                "search_horizon": int(horizon),
                "search_p0": np.asarray(p0).copy(),
                "current_step": int(current_step),
            },
        )
        return sentinel_window

    monkeypatch.setattr(prep, "find_hitting_point_physics", fake_find)
    monkeypatch.setattr(prep, "search_hit_window", fake_search)
    monkeypatch.setattr(prep, "build_hitting_tube", lambda *a, **k: "tube")
    return window_calls, sentinel_window


def test_truth_path_inputs_unchanged(monkeypatch: Any) -> None:
    """真值路径仍用 World 名义 p0/v0、全期限与原扩窗。"""
    execution = _FakeExecution()
    world = _world(execution)
    calls, _sentinel = _patched_target_deps(monkeypatch, execution)

    target = prepare_episode_target(world, query_env=execution)

    find_call = calls[0]
    search_call = calls[1]
    assert find_call["find_horizon"] == _TOTAL_HORIZON
    np.testing.assert_array_equal(find_call["p0"], world.p0)
    assert execution.predicted_horizons == [_TOTAL_HORIZON]
    assert search_call["search_horizon"] == 5 + 30
    np.testing.assert_array_equal(search_call["search_p0"], world.p0)
    assert search_call["current_step"] == 0
    assert target.ball_estimate is None
    assert target.origin_step == 0
    assert target.k_hit_total == 5
    assert target.k_hit_absolute == 5
    assert target.hit_info is not None and target.hit_info["k_hit"] == 5


def test_late_estimate_hit_window_uses_one_absolute_offset(
    monkeypatch: Any,
) -> None:
    """晚到快照：局部预测/命中步保持局部，绝对步只在属性上加一次。"""
    execution = _FakeExecution()
    world = _world(execution)
    estimate = _estimate(origin_step=7)
    calls, sentinel = _patched_target_deps(monkeypatch, execution)

    target = prepare_episode_target(
        world,
        query_env=execution,
        ball_estimate=estimate,
        origin_step=7,
    )

    find_call = calls[0]
    search_call = calls[1]
    assert find_call["find_horizon"] == _TOTAL_HORIZON - 7
    np.testing.assert_array_equal(find_call["p0"], estimate.position)
    assert execution.predicted_horizons == [_TOTAL_HORIZON - 7]
    # 感知路径扩窗裁剪到剩余期限，但仍是局部窗口。
    assert search_call["search_horizon"] == min(5 + 30, _TOTAL_HORIZON - 7)
    np.testing.assert_array_equal(search_call["search_p0"], estimate.position)
    assert search_call["current_step"] == 0
    assert target.ball_estimate is estimate
    assert target.origin_step == 7
    assert target.k_hit_total == 5
    assert target.k_hit_absolute == 12
    assert target.hit_window is sentinel


def test_initial_target_and_solve_share_estimate(monkeypatch: Any) -> None:
    """首响应：目标与首请求引用同一快照，origin/溯源字段进入时序事实。"""
    import src.sim.episode.assembly as asm

    estimate = _estimate(origin_step=7)
    target = EpisodeTargetPreparation(
        hit_info={"k_hit": 5},
        k_hit_total=5,
        ball_estimate=estimate,
        origin_step=7,
    )
    prep_calls: list[dict[str, Any]] = []

    def fake_prepare_target(world_obj: Any, **kwargs: Any) -> Any:
        prep_calls.append({"world": world_obj, **kwargs})
        return target

    class _FakeMpc:
        timed_generation = 4

        def __init__(self) -> None:
            self.begin_calls: list[dict[str, Any]] = []

        def begin_deferred_start(
            self,
            ball_pos: np.ndarray,
            ball_vel: np.ndarray,
            arm_state: np.ndarray,
            *,
            ball_estimate: BallEstimate | None = None,
            origin_step: int = 0,
        ) -> Any:
            self.begin_calls.append(
                {
                    "ball_pos": np.asarray(ball_pos).copy(),
                    "ball_vel": np.asarray(ball_vel).copy(),
                    "ball_estimate": ball_estimate,
                    "origin_step": origin_step,
                },
            )
            return SimpleNamespace(step=int(origin_step))

        def solve_deferred_start(self, request: Any) -> Any:
            return SimpleNamespace(timing=None, request=request)

    fake_mpc = _FakeMpc()

    def fake_controller_factory(world_obj: Any, target_obj: Any) -> Any:
        assert target_obj is target
        return fake_mpc

    monkeypatch.setattr(asm, "prepare_episode_target", fake_prepare_target)
    world = SimpleNamespace(p0=np.zeros(3), v0=np.zeros(3), x0=np.zeros(7))

    response = prepare_initial_response(
        world,
        controller_factory=fake_controller_factory,
        ball_estimate=estimate,
        origin_step=7,
        delay_s=0.5,
    )

    assert response.outcome == "ok"
    response.advance_to(0.5)
    package = response.release()
    assert package is not None
    assert package.target is target
    assert len(prep_calls) == 1
    assert prep_calls[0]["ball_estimate"] is estimate
    assert prep_calls[0]["origin_step"] == 7
    assert len(fake_mpc.begin_calls) == 1
    begin = fake_mpc.begin_calls[0]
    assert begin["ball_estimate"] is estimate
    assert begin["origin_step"] == 7
    np.testing.assert_array_equal(begin["ball_pos"], estimate.position)
    np.testing.assert_array_equal(begin["ball_vel"], estimate.velocity)
    assert package.request.step == 7
    assert package.result.timing.origin_step == 7
    facts = dict(response.timing_snapshot())
    assert facts["origin_step"] == 7
    assert facts["hit_step_absolute"] == 12
    assert facts["ball_sample_id"] == (2, 17)
    assert facts["ball_observed_at"] == 0.5
    assert facts["ball_source"] == "filtered"


def test_plan_request_provenance_and_absolute_step() -> None:
    """真实控制器装配：绝对步 n、剩余期限 H-n、溯源标量同时写入请求。"""
    controller = MPCController.__new__(MPCController)
    controller._config = SimpleNamespace(total_horizon=_TOTAL_HORIZON)
    controller._replan_state = object()
    controller._NU = 6
    controller._d_hat = np.array([1.0, 0.0, 0.0])
    controller._v_hit_desired = np.array([2.0, 0.0, 0.0])
    controller._timed_generation = 4
    estimate = _estimate(origin_step=7)
    arm = np.zeros(12)

    timed_request = controller._build_timed_first_request(
        estimate.position,
        estimate.velocity,
        arm,
        7,
        ball_estimate=estimate,
    )
    assert timed_request.step == 7
    assert timed_request.k_hit_current == _TOTAL_HORIZON - 7
    assert timed_request.generation == 4
    assert timed_request.ball_sample_id == (2, 17)
    assert timed_request.ball_state_at == estimate.state_at
    np.testing.assert_array_equal(timed_request.ball_pos, estimate.position)

    truth_request = controller._build_first_request(
        np.array([0.0, 1.0, 0.0]), np.array([0.0, 2.0, 0.0]), arm,
    )
    assert truth_request.step == 0
    assert truth_request.k_hit_current == _TOTAL_HORIZON
    assert truth_request.ball_sample_id is None
    assert truth_request.ball_source is None


def test_async_request_snapshot_isolates_source_arrays() -> None:
    """worker 既有 deepcopy 快照：提交后修改源数组不影响请求输入。"""
    ball_pos = np.array([1.0, 2.0, 3.0])
    ball_vel = np.array([0.0, -5.0, 1.0])
    arm = np.arange(12, dtype=np.float64)
    request = PlanRequest(
        x_current=arm,
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        step=7,
        k_hit_current=193,
        U_prev=np.zeros((0, 6)),
        p_hit_current=ball_pos,
        v_hit_desired=np.array([2.0, 0.0, 0.0]),
        n_des_current=np.array([1.0, 0.0, 0.0]),
        d_hat=np.array([1.0, 0.0, 0.0]),
        ball_sample_id=(2, 17),
        ball_observed_at=0.5,
        ball_state_at=0.535,
        ball_source="filtered",
    )
    submitted = copy.deepcopy(request)
    ball_pos[0] = 99.0
    ball_vel[1] = 99.0
    arm[0] = 99.0

    assert submitted.ball_pos[0] == 1.0
    assert submitted.ball_vel[1] == -5.0
    assert submitted.x_current[0] == 0.0
    assert submitted.ball_sample_id == (2, 17)
    assert submitted.ball_state_at == 0.535
    assert submitted.ball_source == "filtered"


# ---------------------------------------------------------------------------
# S5：感知闭环证据（KF + 原观测噪声的四条样本与确定性重复）
# ---------------------------------------------------------------------------
#
# 本段复用现有 V12 入口与冻结场景 fixture，只把感知输入按批准合同打开：
# 原观测噪声 0.01/0.1 + ``obs_use_kf``，观测频率沿 resolver 既有 ``1/dt``
# 规则。场景、权重、预算、seed 与冻结真值用例一致；这组用例只收集证据，
# 不以命中率作为指标，也不修改任何默认配置或期望值。
# ---------------------------------------------------------------------------

_PERCEPTION_ARGS = (
    "--obs-noise-pos", "0.01",
    "--obs-noise-vel", "0.1",
    "--obs-use-kf",
)
_S5_ROOT = Path(__file__).resolve().parents[1]
_S5_SCENARIO_PATH = _S5_ROOT / "configs" / "scenarios" / "r1d_v12_active.yaml"
_PERCEPTION_SAMPLES = (
    ("unitree_r1d", "torque"),
    ("unitree_r1d", "position"),
    ("rm65", "torque"),
    ("rm65", "position"),
)


def _s5_override_value(value: Any) -> str:
    """把 YAML 标量格式化为 ``--task-overrides`` 可解析的字符串。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _s5_resolve(argv: list[str], *, overrides: list[str] | None = None) -> Any:
    """按 CLI 语义解析并冻结 V12 配置（复用既有解析器，不另写一套）。"""
    import sys

    scripts_dir = str(_S5_ROOT / "scripts")
    for path in (str(_S5_ROOT), scripts_dir):
        if path not in sys.path:
            sys.path.insert(0, path)
    import rm65_mpc_v12 as v12

    parser = v12._build_parser()
    args = parser.parse_args(argv)
    if overrides is not None:
        args.task_overrides = v12._parse_task_overrides(overrides)
    return v12.resolve_v12_config(args, v12._explicit_cli_actions(parser, argv))


def _s5_r1d_config(mode: str, output: Path, *, async_mode: bool = False) -> Any:
    """构造 R1D 右臂冻结场景 + 感知输入的回合配置（可显式启用异步规划）。"""
    import yaml

    scenario = yaml.safe_load(_S5_SCENARIO_PATH.read_text(encoding="utf-8"))
    common = scenario["common_physical"]
    mode_cfg = scenario["modes"][mode]
    argv = [
        "--robot-config", str(_S5_ROOT / common["robot_profile"]),
        "--seed", str(int(mode_cfg["expected"]["seed"])),
        "--no-plot",
        "--serve-box",
        "--ball-speed", str(common["serve"]["ball_speed"]),
        "--output", str(output),
        *_PERCEPTION_ARGS,
    ]
    if mode_cfg.get("actuator_mode") == "position":
        argv.append("--position-mode")
    if async_mode:
        argv.append("--async-replan")
    overrides = [
        f"{key}={_s5_override_value(value)}"
        for key, value in mode_cfg["overrides"].items()
    ]
    return _s5_resolve(argv, overrides=overrides)


def _s5_rm65_config(mode: str, output: Path) -> Any:
    """构造 RM65 T0 同 fixture + 感知输入的回合配置。"""
    argv = [
        "--serve-box",
        "--ball-speed", "7",
        "--seed", "42",
        "--no-plot",
        "--output", str(output),
        *_PERCEPTION_ARGS,
    ]
    if mode == "position":
        argv.append("--position-mode")
    return _s5_resolve(argv)




@pytest.fixture(scope="module")
def torque_reference(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """R1D torque 感知闭环首跑结果（供证据用例复用，避免重复回合）。"""
    from src.sim.v12_episode import run_v12_episode

    output = tmp_path_factory.mktemp("torque_reference") / "run"
    return run_v12_episode(_s5_r1d_config("torque", output))

@pytest.mark.parametrize(("robot_id", "mode"), _PERCEPTION_SAMPLES)
def test_perception_episode_evidence(
    robot_id: str,
    mode: str,
    tmp_path: Path,
    torque_reference: Any,
) -> None:
    """固定 seed42 的感知闭环回合：首输入来源/时刻与运行动作事实可核对。"""
    import json

    from src.sim.v12_episode import run_v12_episode

    output = tmp_path / f"{robot_id}_{mode}"
    config = (
        _s5_r1d_config(mode, output)
        if robot_id == "unitree_r1d"
        else _s5_rm65_config(mode, output)
    )

    perception = config.perception_config
    assert perception["obs_gate_enabled"] is True
    assert perception["obs_use_kf"] is True
    assert float(perception["obs_noise_pos"]) == pytest.approx(0.01)
    assert float(perception["obs_noise_vel"]) == pytest.approx(0.1)
    assert float(perception["obs_freq_effective"]) > 0.0

    if robot_id == "unitree_r1d" and mode == "torque":
        # R1-12：复用首跑结果；本用例集合共 4 参数化 + 重复性 1 次独立运行。
        result = torque_reference
    else:
        result = run_v12_episode(config)
    metrics = result.metrics

    # 首输入必须来自同一份可溯源估计，且初始采样时刻显式（0.0）。
    initial = metrics.get("initial_ball_estimate")
    assert isinstance(initial, dict), "感知回合必须记录首估计溯源事实"
    assert isinstance(initial.get("sample_id"), tuple)  # 已接纳样本才写入
    assert initial.get("unavailable_reason") is None
    assert initial.get("source") in {"truth", "observed", "filtered", "extrapolated"}
    assert initial.get("observed_at") == pytest.approx(0.0, abs=1e-12)
    assert initial.get("state_at") == pytest.approx(0.0, abs=1e-12)
    sample_id = tuple(initial.get("sample_id") or ())
    assert len(sample_id) == 2
    assert int(sample_id[1]) == 0  # 首个已接纳样本序号固定为 0
    assert int(sample_id[0]) >= 0  # reset 代次由门控维护

    # 原命中事实与安全判定口径保持可读（不新增命中率指标）。
    assert result.hit_type in {"active", "passive", "miss"}
    assert result.hit_step >= -1
    total_steps = int(metrics.get("total_steps", 0))
    safe_steps = int(metrics.get("safe_steps", 0))
    assert total_steps > 0
    assert 0 <= safe_steps <= total_steps
    assert metrics.get("stop_reason")
    # R1-12：支持内原安全判据必须真实执行，不能只断言“有界”。
    assert metrics.get("unsafe") is False
    assert not metrics.get("safety_stop_count")
    assert metrics.get("failure_reason") is None
    assert metrics.get("execution_stop_reason") is None

    evidence = {
        "robot": robot_id,
        "mode": mode,
        "hit_type": result.hit_type,
        "hit_step": int(result.hit_step),
        "active_contact": bool(result.active_contact),
        "passive_contact": bool(result.passive_contact),
        "ball_out_speed": result.ball_out_speed,
        "total_steps": total_steps,
        "safe_steps": safe_steps,
        "stop_reason": metrics.get("stop_reason"),
        "failure_reason": metrics.get("failure_reason"),
        "unsafe": metrics.get("unsafe"),
        "plan_k_hit": metrics.get("k_hit"),
        "hit_window": metrics.get("hit_window"),
        "initial_ball_estimate": {
            key: initial.get(key)
            for key in (
                "available", "source", "observed_at", "state_at",
                "sample_id", "unavailable_reason",
            )
        },
        "timing_initial_estimate": metrics.get("timing_initial_estimate"),
    }
    print(
        "PERCEPTION_EVIDENCE "
        + json.dumps(evidence, ensure_ascii=False, default=str, sort_keys=True)
    )


def test_perception_episode_repeatability(
    torque_reference: Any,
    tmp_path: Path,
) -> None:
    """同一感知输入独立重复一次：轨迹与命中事实逐位一致（计划 4+1 回合）。"""
    from src.sim.v12_episode import run_v12_episode

    first = torque_reference
    second = run_v12_episode(_s5_r1d_config("torque", tmp_path / "repeat_b"))

    assert first.hit_type == second.hit_type
    assert int(first.hit_step) == int(second.hit_step)
    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_array_equal(first.U, second.U)
    np.testing.assert_array_equal(first.ball_pos, second.ball_pos)
    np.testing.assert_array_equal(first.ball_vel, second.ball_vel)
    assert (
        first.metrics.get("initial_ball_estimate", {}).get("sample_id")
        == second.metrics.get("initial_ball_estimate", {}).get("sample_id")
    )


# ===== R1-fix（R1-11/R1-03/R1-14/R1-02）：公开合同与入口边界 =====


def _rm65_episode_config(output: Path, *, async_mode: bool = False) -> Any:
    """构造 RM65 T0 同 fixture + 感知输入（可选异步入口）的回合配置。"""
    argv = [
        "--serve-box",
        "--ball-speed", "7",
        "--seed", "42",
        "--no-plot",
        "--output", str(output),
        *_PERCEPTION_ARGS,
    ]
    if async_mode:
        argv.append("--async-replan")
    return _s5_resolve(argv)


class _UnreadyPerception:
    """位置-only 未就绪感知替身：reset/observe 记录，查询恒 None。"""

    def __init__(self) -> None:
        self.resets = 0
        self.observes: list[tuple[int, float]] = []
        self.queries: list[tuple[int, float]] = []
        self.unavailable_reason = "velocity_warming_up"

    def reset(self) -> None:
        self.resets += 1

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        self.observes.append((int(step), float(now)))

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> Any:
        self.queries.append((int(step), float(state_at)))
        return None


@pytest.mark.parametrize("async_mode", [False, True])
def test_position_only_unready_reports_no_ball_zero_execution(
    tmp_path: Path,
    monkeypatch: Any,
    async_mode: bool,
) -> None:
    """R1-02：普通 sync/async 未就绪沿零执行 no_ball，保留真实初态且非不可达。"""
    import src.sim.episode.execution as execution_mod
    from src.sim.v12_episode import run_v12_episode

    world_capture: dict[str, Any] = {}
    real_prepare_world = execution_mod.prepare_episode_world

    def capture_world(config: Any, **kwargs: Any) -> Any:
        world = real_prepare_world(config, **kwargs)
        world_capture["world"] = world
        return world

    perception = _UnreadyPerception()
    monkeypatch.setattr(execution_mod, "prepare_episode_world", capture_world)
    monkeypatch.setattr(
        execution_mod, "build_episode_perception", lambda world: perception,
    )
    result = run_v12_episode(
        _rm65_episode_config(
            tmp_path / f"unready_{async_mode}", async_mode=async_mode,
        )
    )
    world = world_capture["world"]
    metrics = result.metrics

    assert perception.resets == 1
    assert perception.queries and perception.queries[0] == (0, 0.0)
    assert int(metrics.get("total_steps", -1)) == 0
    assert int(metrics.get("safe_steps", -1)) == 0
    assert metrics.get("stop_reason") == "no_ball"
    assert metrics.get("unreachable") is False
    assert metrics.get("failure_reason") in {"ball_state_unavailable", "no_ball"}
    assert not metrics.get("timed_out")
    assert not metrics.get("cancelled")
    # R1-02：真实世界初态（serve 扰动后）保留，不是名义 p0 或零向量。
    serve = metrics.get("serve") or {}
    np.testing.assert_allclose(
        np.asarray(serve.get("p0"), dtype=float),
        np.asarray(world.p0_real, dtype=float),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(result.ball_pos[0], dtype=float),
        np.asarray(world.p0_real, dtype=float),
        rtol=0.0,
        atol=1e-12,
    )
    assert np.abs(np.asarray(world.p0_real, dtype=float)).sum() > 0.0
    assert result.hit_type == "miss"
    assert int(result.hit_step) == -1


def test_perception_package_exports_snapshot_types_and_isolates_arrays() -> None:
    """R1-11：包导出同对象类型；构造快照与源数组隔离。"""
    import src.perception as perception_pkg
    from src.perception import BallEstimate as exported_estimate
    from src.perception import BallObservation as exported_observation
    from src.perception import types as perception_types

    assert exported_estimate is perception_types.BallEstimate
    assert exported_observation is perception_types.BallObservation
    assert perception_pkg.BallEstimate is perception_types.BallEstimate

    position = np.array([1.0, 2.0, 3.0])
    velocity = np.array([0.0, -5.0, 1.0])
    estimate = exported_estimate(
        sample_id=(1, 2),
        observed_at=0.4,
        state_at=0.5,
        position=position,
        velocity=velocity,
        source="filtered",
    )
    position[0] = 9.0
    velocity[0] = 9.0
    np.testing.assert_array_equal(estimate.position, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(estimate.velocity, [0.0, -5.0, 1.0])

    observation = exported_observation(
        sample_id=(0, 0),
        observed_at=0.0,
        position=position,
        velocity=None,
        velocity_source="unavailable",
    )
    position[1] = 8.0
    np.testing.assert_array_equal(observation.position, [9.0, 2.0, 3.0])


def test_target_boundary_rejects_invalid_estimate() -> None:
    """R1-11：目标边界拒绝倒序/非有限估计（不只在构造期校验）。"""
    execution = _FakeExecution()
    world = _world(execution)
    reversed_estimate = _estimate()
    object.__setattr__(reversed_estimate, "state_at", 0.1)
    with pytest.raises(ValueError, match="observed_at"):
        prepare_episode_target(
            world, query_env=execution, ball_estimate=reversed_estimate,
        )
    forged = _estimate()
    object.__setattr__(forged, "position", np.array([np.nan, 0.0, 1.0]))
    with pytest.raises(ValueError, match="有限"):
        prepare_episode_target(world, query_env=execution, ball_estimate=forged)


def _controller_stub() -> MPCController:
    """轻量构造真实 MPCController（不经 __init__，仅注入 builder 依赖）。"""
    controller = MPCController.__new__(MPCController)
    controller._config = SimpleNamespace(dt=0.004, total_horizon=_TOTAL_HORIZON)
    controller._replan_state = object()
    controller._NU = 6
    controller._d_hat = np.zeros(3)
    controller._v_hit_desired = np.zeros(3)
    controller._timed_generation = 0
    return controller


def test_controller_exposes_narrow_read_only_time_step() -> None:
    """R1-14：时间步以窄只读值暴露，不交出可写配置快照。"""
    controller = _controller_stub()
    assert controller.config_dt == pytest.approx(0.004)
    assert not hasattr(controller, "config")
    with pytest.raises(AttributeError):
        controller.config_dt = 0.01  # type: ignore[misc]


def test_async_and_timed_requests_carry_estimate_provenance() -> None:
    """R1-03：异步首提交与 timed 重试都经真实 MPC 构造器携带来源标量。"""
    estimate = _estimate(origin_step=7)
    controller = _controller_stub()
    submitted: list[Any] = []
    controller._config.async_mode = True
    controller._replan_mode = SimpleNamespace(submit=submitted.append)
    controller._k_hit = 5
    controller._p_hit = np.zeros(3)
    controller._n_des = np.zeros((5, 3))
    controller._warm_start_remaining = lambda step: np.zeros((0, 6))

    controller._submit_async_first_request_if_needed(
        np.array([0.5, -6.0, 1.1]),
        np.array([0.0, 6.0, -0.2]),
        np.zeros(14),
        ball_estimate=estimate,
    )
    assert len(submitted) == 1
    request = submitted[0]
    assert request.ball_sample_id == estimate.sample_id
    assert request.ball_observed_at == pytest.approx(estimate.observed_at)
    assert request.ball_state_at == pytest.approx(estimate.state_at)
    assert request.ball_source == "filtered"
    assert request.step == 0
    # 异步首提交沿用首计划已算出的局部击打步（既有语义，不重新换算）。
    assert request.k_hit_current == controller._k_hit

    retried = controller._build_timed_first_request(
        np.array([0.5, -6.0, 1.1]),
        np.array([0.0, 6.0, -0.2]),
        np.zeros(14),
        7,
        ball_estimate=estimate,
    )
    assert retried.ball_sample_id == estimate.sample_id
    assert retried.step == 7
    assert retried.k_hit_current == _TOTAL_HORIZON - 7


def test_replan_request_carries_ball_estimate_provenance() -> None:
    """R1-03：同步/异步共用 builder 的重规划请求携带最小来源标量。"""
    controller = _controller_stub()
    controller._k_hit = 5
    controller._p_hit = np.zeros(3)
    controller._n_des = np.zeros(3)
    controller._warm_start_remaining = lambda step: np.zeros((0, 6))
    estimate = _estimate(origin_step=0)
    request = controller._build_replan_request(
        estimate.position,
        estimate.velocity,
        np.zeros(12),
        step=7,
        is_first_plan=False,
        ball_estimate=estimate,
    )
    assert request.ball_sample_id == estimate.sample_id
    assert request.ball_observed_at == pytest.approx(estimate.observed_at)
    assert request.ball_state_at == pytest.approx(estimate.state_at)
    assert request.ball_source == estimate.source
    # 未提供估计时保持旧请求字段不变（真值/旧调用兼容）。
    legacy = controller._build_replan_request(
        estimate.position,
        estimate.velocity,
        np.zeros(12),
        step=7,
        is_first_plan=False,
    )
    assert legacy.ball_sample_id is None
    assert legacy.ball_source is None


# ---------------------------------------------------------------------------
# R2-fix：真实接点红测试（先红后绿）
# ---------------------------------------------------------------------------

from src.ilqt.async_replanner import PlanResult
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.strategies.replan_mode import DelayedReplanMode
from tests.test_episode_runner import FakeExecutor, FakeMPC, FakeSafety


class _DirectProviderPerception:
    """R2-03a：直接提供完整快照的感知组件（不接受外部 initial_ball_estimate）。"""

    def __init__(self) -> None:
        self.estimate = BallEstimate(
            sample_id=(4, 9),
            observed_at=0.0,
            state_at=0.0,
            position=np.array([0.0, 1.0, 0.0]),
            velocity=np.array([0.0, -3.0, 0.0]),
            source="truth",
        )
        self.resets = 0
        self.observes = 0
        self.queries = 0

    def reset(self) -> None:
        self.resets += 1

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        del step, now
        self.observes += 1

    def get_ball_estimate(self, step: int = 0, *, state_at: float = 0.0):
        del step, state_at
        self.queries += 1
        return self.estimate


def test_run_estimate_mode_follows_actual_snapshot() -> None:
    """R2-03a：run() 应按实际取到的快照进入 estimate 模式并贯穿 start/step。"""
    perception = _DirectProviderPerception()
    mpc = FakeMPC()
    runner = EpisodeRunner(
        mpc=mpc, perception=perception, safety=FakeSafety(), executor=FakeExecutor()
    )
    metrics = runner.run(max_steps=3)

    assert perception.resets == 1
    assert perception.queries >= 1
    assert mpc.start_estimates and mpc.start_estimates[0] is perception.estimate
    assert mpc.step_estimates and all(
        estimate is perception.estimate for estimate in mpc.step_estimates
    )
    initial = metrics.get("initial_ball_estimate")
    assert isinstance(initial, dict)
    assert initial["sample_id"] == (4, 9)
    assert initial["source"] == "truth"


def test_delayed_replan_log_carries_provenance() -> None:
    """R2-03c：DelayedReplanMode 的 request_log 必须保留四溯源标量。"""
    request = PlanRequest(
        x_current=np.zeros(6),
        ball_pos=np.array([0.0, 1.0, 0.0]),
        ball_vel=np.array([0.0, -3.0, 0.0]),
        step=0,
        k_hit_current=10,
        U_prev=np.zeros((0, 6)),
        p_hit_current=np.array([0.0, 1.0, 0.0]),
        v_hit_desired=np.array([0.0, 1.0, 0.0]),
        n_des_current=np.array([0.0, 1.0, 0.0]),
        d_hat=np.array([0.0, 1.0, 0.0]),
        is_first_plan=True,
        ball_sample_id=(2, 17),
        ball_observed_at=0.1,
        ball_state_at=0.0,
        ball_source="filtered",
    )
    mode = DelayedReplanMode(lambda req: PlanResult(nu=6), [0.0])
    mode.submit(request)

    entry = mode.request_log[0]
    assert tuple(entry["ball_sample_id"]) == (2, 17)
    assert entry["ball_observed_at"] == pytest.approx(0.1)
    assert entry["ball_state_at"] == pytest.approx(0.0)
    assert entry["ball_source"] == "filtered"


@pytest.mark.parametrize("async_mode", [False, True])
def test_unready_r1d_keeps_initial_safety_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    """R2-02：真实 R1D 位置-only 零执行时保留初态安全事实（sync/async）。"""
    from src.sim.episode import execution as execution_module
    from src.sim.v12_episode import run_v12_episode

    unready = _UnreadyPerception()
    monkeypatch.setattr(
        execution_module, "build_episode_perception", lambda world: unready
    )
    config = _s5_r1d_config("torque", tmp_path / "run", async_mode=async_mode)
    result = run_v12_episode(config)
    metrics = result.metrics

    assert metrics["stop_reason"] == "no_ball"
    assert metrics["unreachable"] is False
    assert metrics["failure_reason"] == "ball_state_unavailable"
    safety = metrics["safety_evidence"]
    assert isinstance(safety, dict)
    assert safety["applicability"] == "applicable"
    assert safety["sampling_complete"] is True
    assert int(safety["executed_physical_steps"]) == 0
    assert safety["initial_forbidden_contact"] is False
    assert unready.resets == 1
    assert unready.queries[0] == (0, 0.0)


# ---------------------------------------------------------------------------
# R3-02 后半：plan 记录链携带球输入四溯源标量（先红后绿）
# ---------------------------------------------------------------------------


def _provenance_request() -> PlanRequest:
    """构造携带 R3-02 四溯源标量的重规划请求（固定不可变标量）。"""
    return PlanRequest(
        x_current=np.zeros(6),
        ball_pos=np.array([0.0, 1.0, 0.0]),
        ball_vel=np.array([0.0, -3.0, 0.0]),
        step=7,
        k_hit_current=93,
        U_prev=np.zeros((0, 6)),
        p_hit_current=np.array([0.0, 1.0, 0.0]),
        v_hit_desired=np.array([0.0, 1.0, 0.0]),
        n_des_current=np.array([0.0, 1.0, 0.0]),
        d_hat=np.array([0.0, 1.0, 0.0]),
        is_first_plan=False,
        ball_sample_id=(4, 19),
        ball_observed_at=0.1,
        ball_state_at=0.2,
        ball_source="extrapolated",
    )


def test_do_replan_copies_ball_provenance_to_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3-02：do_replan 的结果必须携带请求四溯源标量（不可达早出口）。

    不可达出口在 ``result = PlanResult()`` 之后立即返回，是最小的
    “成功/失败路径都要复制”探针；成功路径共用同一复制点。
    """
    from src.ilqt import replan_core

    request = _provenance_request()
    env_plan = SimpleNamespace(set_ball_state=lambda pos, vel: None)
    state = SimpleNamespace(k_hit_new=100)
    config = SimpleNamespace(
        total_horizon=200,
        solver_backend="auto",
        time_perturb_s=0.0,
        space_perturb_m=0.0,
        replan_interval=5,
        spatial_perturb_target="hitpoint",
        shared_input_full=False,
        effective_workspace_center=None,
        workspace_radius=1.0,
        far_plan_policy="jt",
    )
    # 强制走“球不可达”早出口：不触发真实求解/代价构建。
    monkeypatch.setattr(
        replan_core, "find_hitting_point_physics", lambda *args, **kwargs: None
    )
    result = replan_core.do_replan(  # type: ignore[arg-type]
        request, env_plan, state, config, None, None
    )

    assert result.outcome == "unreachable"
    assert result.ball_sample_id == (4, 19)
    assert result.ball_observed_at == pytest.approx(0.1)
    assert result.ball_state_at == pytest.approx(0.2)
    assert result.ball_source == "extrapolated"


def test_start_plan_attempt_records_ball_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3-02：真实 start 的首个 plan_attempt 必须记录请求四溯源标量。"""
    from src.ilqt import mpc_controller as mpc_module
    from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder
    from tests.test_async_submit_uses_episode_inputs import (
        _CFG,
        _build_env,
        build_real_robot_mpc_config,
        build_robot_limits,
    )

    env = _build_env()
    recorder = ObjectiveEvidenceRecorder()
    config = build_real_robot_mpc_config(_CFG)
    robot_limits = build_robot_limits(env, _CFG)
    captured: list[PlanRequest] = []

    def _controlled_replan(
        request: PlanRequest, *args: Any, **kwargs: Any
    ) -> PlanResult:
        """受控规划替身：返回 error 结果，并按生产合同从请求复制溯源。"""
        del args, kwargs
        captured.append(request)
        result = PlanResult(
            nu=int(env.NU),
            solver_ok=False,
            outcome="error",
            failure_reason="controlled_planner_error",
            error="controlled planner error",
            request_step=int(request.step),
            generation=int(request.generation),
        )
        result.ball_sample_id = request.ball_sample_id
        result.ball_observed_at = request.ball_observed_at
        result.ball_state_at = request.ball_state_at
        result.ball_source = request.ball_source
        return result

    monkeypatch.setattr(mpc_module, "do_replan", _controlled_replan)
    estimate = BallEstimate(
        sample_id=(4, 19),
        observed_at=0.1,
        state_at=0.2,
        position=np.array([0.0, -1.5, 1.8]),
        velocity=np.array([0.0, 2.0, 1.0]),
        source="extrapolated",
    )
    controller = MPCController(
        env, config, robot_limits=robot_limits, objective_evidence=recorder,
    )
    try:
        controller.start(
            estimate.position,
            estimate.velocity,
            env.get_arm_state(),
            ball_estimate=estimate,
        )
    finally:
        controller.stop()

    assert captured, "受控 do_replan 必须收到首请求"
    attempt = captured[0]
    assert attempt.ball_sample_id == (4, 19)
    assert attempt.ball_observed_at == pytest.approx(0.1)
    assert attempt.ball_state_at == pytest.approx(0.2)
    assert attempt.ball_source == "extrapolated"

    attempts = recorder.snapshot()["plan_attempts"]
    assert len(attempts) == 1
    record = attempts[0]
    assert tuple(record["ball_sample_id"]) == (4, 19)
    assert record["ball_observed_at"] == pytest.approx(0.1)
    assert record["ball_state_at"] == pytest.approx(0.2)
    assert record["ball_source"] == "extrapolated"


def test_delayed_replan_error_result_carries_ball_provenance() -> None:
    """R3-02：DelayedReplanMode 求解异常收敛的 error 结果携带四溯源标量。"""
    request = _provenance_request()

    def _raise_replan(req: PlanRequest) -> PlanResult:
        del req
        raise RuntimeError("controlled delayed failure")

    mode = DelayedReplanMode(_raise_replan, [0.0])
    mode.submit(request)
    result = mode.get_result()

    assert result is not None
    assert result.outcome == "error"
    assert result.ball_sample_id == (4, 19)
    assert result.ball_observed_at == pytest.approx(0.1)
    assert result.ball_state_at == pytest.approx(0.2)
    assert result.ball_source == "extrapolated"
