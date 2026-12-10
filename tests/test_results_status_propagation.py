"""R1-04 回归：运行终态事实从 ``run_metrics`` 到产物 writer 的完整传播。

覆盖三个层次，而不是只断言 helper：

1. ``build_result`` 从完整 ``run_metrics`` 构造 metrics 时保留
   ``execution_stop_reason`` / ``planner_error`` / ``timed_out`` 等终止事实，
   使 ``_inject_execution_status`` 无法把 failed/x_wall_violation 二次归一成
   completed/ok；
2. 失败结果的 metrics 经真实 writer（``write_episode_artifacts``）写出后，
   JSON 产物顶层仍携带 failed/error 与原始 ``execution_stop_reason``；
3. 正常 completed 未命中仍保持 ok，不误报失败。

测试用 fake 的 prep/assembly/execution（不加载 MuJoCo 模型），但走真实的
``build_result`` 与真实产物写入事务，避免只验证某个投影 helper。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.sim.artifacts.snapshot import write_episode_artifacts
from src.sim.episode.results import _inject_execution_status, build_result
from src.sim.episode_runtime import EpisodeBudgetFacts
from src.sim.v12_config import resolve_v12_config

# RM65 运动链的 6 个右臂关节名（仅用于结果对象的 joint_names 字段）。
_JOINT_NAMES = ("r_joint1", "r_joint2", "r_joint3", "r_joint4", "r_joint5", "r_joint6")

# 结果构造用的帧数（X_history 行数）。
_FRAMES = 3

# RM65 执行环境维度：12 个驱动关节 + 6 个左臂关节 = 18。
_NQ = 12
_NV = 12
_NU = 6
_NX = _NQ + 6


class _FakeBundle:
    """最小 bundle 替身：只提供 build_result 读取的字段。"""

    def __init__(self) -> None:
        self.joint_names = _JOINT_NAMES
        # 球自由关节地址：RM65 场景固定在 12。
        self._ball_qpos_start = 12
        self._ball_qvel_start = 12
        # 物理身份缺失时 build_result 不写 physics_identity 键。
        self.physics_identity = None
        self.robot_model_bundle = None
        # 结果对象 racket_id 字段：RM65 场景无独立球拍装配时为 None。
        self.racket = None

    def reset(self) -> None:
        """build_result 重建拍心轨迹前会调用 reset，这里什么都不需要做。"""


class _FakeExecution:
    """最小执行环境替身：提供关节状态/末端位姿访问接口。"""

    NQ = _NQ
    NU = _NU
    NX = _NX
    # S1：普通 run 的球读取时域只消费显式模拟步长（不再反查环境）。
    dt = 0.005

    def __init__(self) -> None:
        self.data = SimpleNamespace(
            qpos=np.zeros(_NX, dtype=np.float64),
            qvel=np.zeros(_NX, dtype=np.float64),
        )
        self._last_state = np.zeros(_NQ, dtype=np.float64)

    def set_arm_state(self, state: np.ndarray) -> None:
        """记录最近一次 arm state（build_result 只用它重建 FK 轨迹）。"""
        self._last_state = np.asarray(state, dtype=np.float64).copy()

    def update_kinematics(self) -> None:
        """fake 无 MuJoCo 数据，无需刷新。"""

    def get_ee_pos(self) -> np.ndarray:
        """返回固定拍心位置（轨迹只用于产物数组，不参与状态判定）。"""
        return np.array([0.10, 0.20, 1.00], dtype=np.float64)

    def get_ee_vel(self) -> np.ndarray:
        """返回零末端速度，使 vel_error 可由固定事实推出。"""
        return np.zeros(3, dtype=np.float64)

    def get_arm_state(self) -> np.ndarray:
        """返回零臂状态（``run_v12_episode_impl`` 结果构造前读取终态）。"""
        return np.zeros(_NQ, dtype=np.float64)


class _FakeSimComponent:
    """最小 SimComponent 替身：提供 history 与接触汇总事实。"""

    def __init__(self) -> None:
        # 产物 writer 要求 X/ball/time 行数 = U 行数 + 1（首帧 + 每步一帧）。
        self.X_history = [
            np.full(_NQ, 0.01 * index, dtype=np.float64)
            for index in range(_FRAMES + 1)
        ]
        self.U_history = [np.zeros(_NU, dtype=np.float64) for _ in range(_FRAMES)]
        self.ball_pos_history = [
            np.array([0.30 - 0.01 * index, 0.0, 1.00], dtype=np.float64)
            for index in range(_FRAMES + 1)
        ]
        self.ball_vel_history = [
            np.array([0.0, -5.0 + 0.1 * index, 0.0], dtype=np.float64)
            for index in range(_FRAMES + 1)
        ]
        # 距离/接触历史长度与帧数一致，避免产物数组形状错位。
        self.distances_history = [0.50 - 0.01 * index for index in range(_FRAMES)]
        self.normal_align_history = [0.90 for _ in range(_FRAMES)]
        self.ball_near_history = [True for _ in range(_FRAMES)]
        self.tube_ready_history = [True for _ in range(_FRAMES)]
        self.pos_error_history = [0.01 for _ in range(_FRAMES)]
        self.hit_step = -1
        self.p_ee_at_hit = None
        self.ball_pos_at_hit = None
        self.v_ee_at_hit = None
        self.active_contact = False
        self.passive_contact = False
        self.max_qdot_ratio = 0.10
        self.max_tcp_speed = 0.20
        self.max_racket_face_speed = 0.30
        self.ball_out_speed = None
        self.ball_out_vy = None

    def contact_summary(self) -> dict[str, Any]:
        """返回新旧命中口径扁平事实（与真实 SimComponent 键集合一致）。"""
        return {
            "physical_hit": False,
            "physical_hit_type": "miss",
            "physical_hit_step": None,
            "legacy_hit": False,
            "legacy_hit_type": "miss",
            "legacy_hit_rule": "miss",
            "physical_hit_rule": "miss",
            "legacy_vs_physical_divergence": None,
            "contact_events": [],
        }


def _make_prep() -> SimpleNamespace:
    """构造 ``build_result`` 与 impl 编排测试共用的最小 ``prep`` 替身。

    Returns:
        持有真实 ``resolve_v12_config()`` 的 prep 替身；字段覆盖
        ``build_result`` 读取的规划/命中事实（robot_id=rm65）。
    """
    config = resolve_v12_config()
    return SimpleNamespace(
        config=config,
        bundle=_FakeBundle(),
        execution=_FakeExecution(),
        robot_id="rm65",
        dt=0.005,
        total_steps=2,
        # S2：编排只消费预算事实投影；替身保持 total_steps == B 的生产形状。
        budget=EpisodeBudgetFacts(
            total_horizon=2,
            follow_through_steps=0,
            requested_cap=None,
            main_steps=2,
            legacy_early_max_steps=2,
        ),
        k_hit_total=2,
        p_hit=np.zeros(3, dtype=np.float64),
        v_ball_hit=np.zeros(3, dtype=np.float64),
        n_des_single=np.zeros(3, dtype=np.float64),
        d_follow=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        hit_direction_source="reflect",
        v_hit_at_contact=np.zeros(3, dtype=np.float64),
        ablation_mode="full",
        shoulder_pos=np.zeros(3, dtype=np.float64),
        shoulder_pos_source="model:base",
        p_racket_init=np.zeros(3, dtype=np.float64),
        p0=np.zeros(3, dtype=np.float64),
        v0=np.array([0.0, -5.0, 0.0], dtype=np.float64),
        p0_real=np.zeros(3, dtype=np.float64),
        v0_real=np.array([0.0, -5.0, 0.0], dtype=np.float64),
        ball_speed_perturb_value=None,
        always_collision_value=False,
        hit_window=None,
        is_position_mode=True,
        serve_cfg={"mode": "serve_box", "ball_speed": 7.0},
    )


def _make_assembly(
    *,
    sim_component: _FakeSimComponent | None = None,
    safety: Any = None,
) -> SimpleNamespace:
    """构造 ``build_result`` 与 impl 编排测试共用的最小 ``assembly`` 替身。

    Args:
        sim_component: 执行组件替身，缺省使用 ``_FakeSimComponent``。
        safety: 安全过滤器替身（impl 编排读取 ``k_hit_remaining`` /
            ``emergency_stop_count``），缺省 None。

    Returns:
        ``build_result`` 读取所需字段的 assembly 替身。
    """
    return SimpleNamespace(
        sim_component=sim_component if sim_component is not None else _FakeSimComponent(),
        recorder=None,
        mpc=SimpleNamespace(ball_unreachable=False),
        backend={"solver": "test"},
        ball_radius=0.033,
        racket_radius=0.08,
        proximity_margin=0.05,
        safety=safety,
    )


def _build_episode_result(
    run_metrics: dict[str, Any],
    *,
    safety_evidence: dict[str, Any] | None = None,
    objective_evidence: dict[str, Any] | None = None,
) -> Any:
    """用真实 ``build_result`` 从完整 run_metrics 构造结果对象。

    Args:
        run_metrics: 模拟 ``EpisodeRunner.run`` 的完整运行指标（含终止事实）。
        safety_evidence: 模拟 ``_finalize_phase_safety`` 投影的安全证据；
            RM65 无观察器时为 None。
        objective_evidence: T8 可选目标证据快照（JSON-safe 中性 mapping）；
            ``None`` 表示旧调用形态，结果 metrics 不写 ``objective`` 键。

    Returns:
        ``V12EpisodeResult``（robot_id=rm65，跳过 R1D artifact 分支）。
    """
    return build_result(
        prep=_make_prep(),
        assembly=_make_assembly(),
        run_metrics=run_metrics,
        x_current=np.zeros(_NQ, dtype=np.float64),
        t_total_start=0.0,
        t_mpc_end=0.01,
        post_hit_steps=0,
        post_hit_skipped_reason=None,
        dump_trajectory=None,
        safety_evidence=safety_evidence,
        objective_evidence=objective_evidence,
    )


def test_lossy_metrics_projection_keeps_failure_reason_status() -> None:
    """R1-04 RED 回归：旧投影丢了 execution_stop_reason 也不得归一成 completed。

    复现 WF/evidence/review-1-fix/red/spec_probes.py 的 ``result_projection``
    探针：只保留 total_steps/safe_steps/mpc_done/stop_reason/unsafe +
    failure_reason 的丢失投影，``_inject_execution_status`` 必须依据
    failure_reason 这一终止事实仍归 failed/error 并保留 x_wall_violation。
    """
    raw = {
        "total_steps": 1,
        "safe_steps": 0,
        "mpc_done": False,
        "stop_reason": "execution_stop",
        "unsafe": False,
        "execution_stop_reason": "x_wall_violation",
    }
    projected = {
        key: raw[key]
        for key in ("total_steps", "safe_steps", "mpc_done", "stop_reason", "unsafe")
    }
    projected["failure_reason"] = "x_wall_violation"

    status = _inject_execution_status(projected, safety_evidence=None)

    assert status["execution_outcome"] == "failed"
    assert status["status"] == "error"
    assert status["execution_stop_reason"] == "x_wall_violation"
    assert projected["execution_outcome"] == "failed"
    assert projected["status"] == "error"
    assert projected["execution_stop_reason"] == "x_wall_violation"


def test_ball_unreachable_failure_reason_stays_completed() -> None:
    """ball_unreachable 属“未达成目标”的解释，不能单独把状态归为 failed。"""
    metrics = {
        "total_steps": 0,
        "safe_steps": 0,
        "mpc_done": False,
        "stop_reason": "ball_unreachable",
        "unsafe": False,
        "failure_reason": "ball_unreachable",
    }

    status = _inject_execution_status(metrics, safety_evidence=None)

    assert status["execution_outcome"] == "completed"
    assert status["status"] == "ok"
    assert status["execution_stop_reason"] is None


def test_build_result_preserves_x_wall_execution_status() -> None:
    """x_wall_violation 的 failed/error 终态不得被投影再归一成 completed/ok。"""
    result = _build_episode_result(
        {
            "total_steps": 1,
            "safe_steps": 0,
            "mpc_done": False,
            "stop_reason": "execution_stop",
            "unsafe": False,
            "execution_stop_reason": "x_wall_violation",
        }
    )

    metrics = result.metrics
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["execution_stop_reason"] == "x_wall_violation"
    # failure_reason 与 execution_stop_reason 必须指向同一终止事实。
    assert metrics["failure_reason"] == "x_wall_violation"


def test_build_result_preserves_planner_error_status() -> None:
    """planner_error 必须保留原始异常文本，并把终态标为 failed/error。"""
    result = _build_episode_result(
        {
            "total_steps": 2,
            "safe_steps": 0,
            "mpc_done": False,
            "stop_reason": "planner_error",
            "unsafe": False,
            "planner_error": "injected planner failure",
        }
    )

    metrics = result.metrics
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["planner_error"] == "injected planner failure"
    assert metrics["execution_stop_reason"] == "planner_error"
    assert metrics["failure_reason"] == "planner_error"


def test_build_result_promotes_timed_out_status() -> None:
    """运行期 soft deadline 超时必须传播为 timed_out/error 且保留 timed_out 键。"""
    result = _build_episode_result(
        {
            "total_steps": 3,
            "safe_steps": 3,
            "mpc_done": False,
            "stop_reason": "timeout",
            "unsafe": False,
            "timed_out": True,
        }
    )

    metrics = result.metrics
    assert metrics["execution_outcome"] == "timed_out"
    assert metrics["status"] == "error"
    assert metrics["timed_out"] is True
    assert metrics["execution_stop_reason"] == "wall_timeout"


def test_build_result_completed_miss_stays_ok() -> None:
    """正常完成但未命中仍是 completed/ok（合法 miss 不误报失败）。"""
    result = _build_episode_result(
        {
            "total_steps": 2,
            "safe_steps": 2,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        }
    )

    metrics = result.metrics
    assert metrics["execution_outcome"] == "completed"
    assert metrics["status"] == "ok"
    assert metrics["execution_stop_reason"] is None
    assert metrics["failure_reason"] is None


def test_failed_result_artifact_keeps_execution_status(tmp_path: Path) -> None:
    """真实产物 writer 必须把 failed/error + execution_stop_reason 落到 JSON 顶层。"""
    result = _build_episode_result(
        {
            "total_steps": 1,
            "safe_steps": 0,
            "mpc_done": False,
            "stop_reason": "execution_stop",
            "unsafe": False,
            "execution_stop_reason": "x_wall_violation",
        }
    )

    payload = write_episode_artifacts(result, tmp_path)

    # write_episode_artifacts 返回的 payload 与实际发布 JSON 一致。
    assert payload["execution_outcome"] == "failed"
    assert payload["status"] == "error"
    assert payload["execution_stop_reason"] == "x_wall_violation"
    assert payload["episode"]["failure_reason"] == "x_wall_violation"

    episode_json = tmp_path / "v12_episode.json"
    assert episode_json.is_file(), "真实 writer 应写出 v12_episode.json"
    on_disk = json.loads(episode_json.read_text(encoding="utf-8"))
    assert on_disk["execution_outcome"] == "failed"
    assert on_disk["status"] == "error"
    assert on_disk["execution_stop_reason"] == "x_wall_violation"


def _completed_run_metrics() -> dict[str, Any]:
    """构造一次正常完成回合的 run_metrics（不含紧急制动键）。"""
    return {
        "total_steps": 2,
        "safe_steps": 2,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }


@pytest.mark.parametrize("count", [0, 3])
def test_build_result_projects_known_emergency_stop_count(
    tmp_path: Path,
    count: int,
) -> None:
    """R2-06 RED：已知 0/正值必须投影到 result.metrics 与落盘 JSON 顶层。

    HEAD 上 build_result 只投影其他终态事实，随后 ``_inject_execution_status``
    以投影后 metrics 为回退来源再解析，RM65（safety_evidence=None）会把
    run_metrics 里已知的计数重新解析成 None。
    """
    result = _build_episode_result(
        {**_completed_run_metrics(), "emergency_stop_count": count}
    )

    # 0 是已知值，不能被归一成 None；正值同理。
    assert result.metrics["emergency_stop_count"] is not None
    assert result.metrics["emergency_stop_count"] == count

    payload = write_episode_artifacts(result, tmp_path)
    assert payload["emergency_stop_count"] == count

    episode_json = tmp_path / "v12_episode.json"
    assert episode_json.is_file(), "真实 writer 应写出 v12_episode.json"
    on_disk = json.loads(episode_json.read_text(encoding="utf-8"))
    assert on_disk["emergency_stop_count"] == count


def test_build_result_unknown_emergency_stop_count_stays_none(
    tmp_path: Path,
) -> None:
    """R2-06：无任何来源的紧急制动计数保持 None，不补 0、不伪造。"""
    result = _build_episode_result(_completed_run_metrics())

    assert result.metrics["emergency_stop_count"] is None

    payload = write_episode_artifacts(result, tmp_path)
    assert "emergency_stop_count" in payload
    assert payload["emergency_stop_count"] is None

    episode_json = tmp_path / "v12_episode.json"
    on_disk = json.loads(episode_json.read_text(encoding="utf-8"))
    assert on_disk["emergency_stop_count"] is None


def test_build_result_r1d_same_source_emergency_count_not_doubled(
    tmp_path: Path,
) -> None:
    """R2-06：R1D 安全证据与 run_metrics 是同一计数的别名，不得相加。"""
    safety_evidence = {
        "safety_stop_count": 1,
        "emergency_stop_count": 3,
        "observed_forbidden_contact_steps": 0,
        "observation_error": None,
        "incomplete_reasons": [],
        "sampling_complete": True,
        "physical_step": 2,
    }
    result = _build_episode_result(
        {**_completed_run_metrics(), "emergency_stop_count": 3},
        safety_evidence=safety_evidence,
    )

    # 单源：安全证据优先，run_metrics 是同一对象计数别名，结果仍为 3（非 6）。
    assert result.metrics["emergency_stop_count"] == 3
    # 安全证据保留原始引用，不做复制/改写。
    assert result.metrics["safety_evidence"] is safety_evidence

    payload = write_episode_artifacts(result, tmp_path)
    assert payload["emergency_stop_count"] == 3
    assert payload["safety_evidence"]["emergency_stop_count"] == 3


def test_observed_safety_stop_is_not_emergency_brake(tmp_path: Path) -> None:
    """R2-06：观测到的禁止接触只计 safety_stop_count，不冒充紧急制动。"""
    safety_evidence = {
        "safety_stop_count": 1,
        "emergency_stop_count": 0,
        "observed_forbidden_contact_steps": 1,
        "observation_error": None,
        "incomplete_reasons": [],
        "sampling_complete": True,
        "physical_step": 1,
    }
    result = _build_episode_result(
        {
            **_completed_run_metrics(),
            "stop_reason": "execution_stop",
            "mpc_done": False,
            "execution_stop_reason": "observed_forbidden_contact",
            "emergency_stop_count": 0,
        },
        safety_evidence=safety_evidence,
    )

    assert result.metrics["emergency_stop_count"] == 0
    assert result.metrics["safety_evidence"]["safety_stop_count"] == 1

    payload = write_episode_artifacts(result, tmp_path)
    assert payload["emergency_stop_count"] == 0
    assert payload["safety_evidence"]["safety_stop_count"] == 1


def test_recovery_added_emergency_brake_reaches_result_and_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R2-06：真实 episode→build_result 路径上，恢复段新增制动必须进最终产物。

    只替换准备/装配/恢复/证据/评分这些外部阶段实现，
    ``_finalize_phase_safety`` 与 ``build_result``/产物 writer 全部走真实实现；
    断言最终 ``result.metrics`` 与落盘 JSON，而不是中间 run_metrics 字典。
    """
    from src.sim.episode import execution as execution_module

    prep = _make_prep()
    # impl 评价分支读取的额外字段（直接 build_result 时不存在）。
    prep.hit_info = object()
    prep.physics_snapshot = None
    prep.limits = SimpleNamespace(terminal_exempt_steps=0)
    safety = SimpleNamespace(k_hit_remaining=0, emergency_stop_count=0)
    assembly = _make_assembly(safety=safety)
    assembly.runner = SimpleNamespace(
        run=lambda **kwargs: {
            **_completed_run_metrics(),
            "first_plan_ms": 0.0,
        }
    )

    def _recovery_with_new_brake(**kwargs: Any) -> Any:
        """模拟恢复保持段经同一 safety.filter 新增一次紧急制动。"""
        safety.emergency_stop_count += 1
        return SimpleNamespace(
            failed=False,
            failure_reason=None,
            safety_stop_reason=None,
        )

    monkeypatch.setattr(
        execution_module, "prepare_episode", lambda config, **kwargs: prep
    )
    monkeypatch.setattr(
        execution_module, "assemble_episode", lambda prep, **kwargs: assembly
    )
    monkeypatch.setattr(
        execution_module, "run_recovery_hold", _recovery_with_new_brake
    )
    monkeypatch.setattr(
        execution_module,
        "evidence_module",
        SimpleNamespace(
            capture_evaluation_evidence=lambda **kwargs: {}
        ),
    )
    monkeypatch.setattr(
        execution_module,
        "scoring_module",
        SimpleNamespace(evaluate_evidence=lambda *args, **kwargs: {}),
    )
    # 防止环境变量把软 deadline 注入本测试。
    monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)
    protocol = SimpleNamespace(total_steps=2, k_hit_remaining=99)

    result = execution_module.run_v12_episode_impl(
        prep.config,
        evaluation_protocol=protocol,
    )

    # 真实 _finalize_phase_safety 从同一 safety 对象读终值 → run_metrics=1；
    # build_result 必须把它提升为投影 metrics 的已知值。
    assert result.metrics["emergency_stop_count"] == 1

    payload = write_episode_artifacts(result, tmp_path)
    assert payload["emergency_stop_count"] == 1

    episode_json = tmp_path / "v12_episode.json"
    assert episode_json.is_file()
    on_disk = json.loads(episode_json.read_text(encoding="utf-8"))
    assert on_disk["emergency_stop_count"] == 1


# ── S3 切片（MC-10/11/13）：记录器帧数合同与早退状态传播 ──────────────────


class _FakeRecorder:
    """最小记录器替身：只暴露 ``build_result`` 落盘前后的帧数/元数据/落盘。

    真实记录器在 ``save`` 里写 NPZ；替身只记录调用，使用例可以断言
    「校验失败时 save 未被调用、目标文件不存在」而无需真实写盘。
    """

    def __init__(self, frames: int) -> None:
        self._frames = int(frames)
        self._metadata: dict[str, Any] = {}
        self.trajectory_calls = 0
        self.save_calls: list[tuple[Path, int]] = []

    def to_trajectory(self, hit_step: int = -1) -> SimpleNamespace:
        """返回只含 ``q_actual`` 的轨迹快照（``build_result`` 只读帧数）。"""
        self.trajectory_calls += 1
        return SimpleNamespace(
            q_actual=np.zeros((self._frames, _NU), dtype=np.float64)
        )

    def save(self, path: Path, hit_step: int = -1) -> None:
        """记录落盘调用（真实实现在此写 NPZ，替身不写文件）。"""
        self.save_calls.append((Path(path), int(hit_step)))


def _build_with_recorder(
    recorder: _FakeRecorder,
    *,
    total_steps: int,
    post_hit_steps: int,
    dump_trajectory: Path,
    run_metrics_extra: dict[str, Any] | None = None,
) -> Any:
    """用真实 ``build_result`` 构造结果，仅替换记录器与产物路径。"""
    assembly = _make_assembly()
    assembly.recorder = recorder
    run_metrics = {
        "total_steps": int(total_steps),
        "safe_steps": int(total_steps),
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    if run_metrics_extra:
        run_metrics.update(run_metrics_extra)
    return build_result(
        prep=_make_prep(),
        assembly=assembly,
        run_metrics=run_metrics,
        x_current=np.zeros(_NQ),
        t_total_start=0.0,
        t_mpc_end=0.01,
        post_hit_steps=int(post_hit_steps),
        post_hit_skipped_reason=None,
        dump_trajectory=dump_trajectory,
    )


@pytest.mark.parametrize(
    ("frames", "total_steps", "post_hit_steps", "label"),
    [
        (2, 2, 0, "正常"),
        (0, 0, 0, "零步"),
        (2, 2, 0, "执行停止"),
        (3, 2, 1, "post-hit"),
        (2, 2, 0, "recovery"),
    ],
)
def test_recorder_frame_contract_accepts_physical_step_count(
    tmp_path: Path,
    frames: int,
    total_steps: int,
    post_hit_steps: int,
    label: str,
) -> None:
    """MC-10：observed 等于「实际被记录的物理步数」E+P 时正常落盘一次。

    等待首计划的无计划步（原首飞 ``advance_ball``，B2/S6 已退休）与评价
    recovery 保持步按设计不进记录器，所以基准是
    ``total_steps + post_hit_steps``，不是含初始帧的 ``X``/``U`` 长度。
    """
    dump = tmp_path / "episode.npz"
    recorder = _FakeRecorder(frames)

    _build_with_recorder(
        recorder,
        total_steps=total_steps,
        post_hit_steps=post_hit_steps,
        dump_trajectory=dump,
    )

    # 落盘只调用一次，参数（路径与 hit_step）与既有合同一致。
    assert recorder.save_calls == [(dump, -1)], label
    # metadata 键序与既有合同逐字一致，不多不少。
    assert list(recorder._metadata) == [
        "hit_type",
        "pos_error",
        "hit_step",
        "post_hit_steps",
    ], label
    assert recorder._metadata["post_hit_steps"] == int(post_hit_steps), label
    # 校验读取一次轨迹帧数，不写文件。
    assert recorder.trajectory_calls == 1, label


@pytest.mark.parametrize(
    ("frames", "expected_frames"),
    [
        (1, 2),  # 少帧
        (4, 2),  # 多帧
    ],
)
def test_recorder_frame_contract_rejects_mismatch_before_save(
    tmp_path: Path,
    frames: int,
    expected_frames: int,
) -> None:
    """MC-10：少帧/多帧在 save 之前抛 ValueError，消息含 observed/expected。

    save 未被调用 → 不会产生半份 NPZ（真实记录器只在 save 内写文件）。
    """
    dump = tmp_path / "episode.npz"
    recorder = _FakeRecorder(frames)

    with pytest.raises(
        ValueError,
        match="recorder 帧数与实际被记录的物理步数不一致",
    ) as excinfo:
        _build_with_recorder(
            recorder,
            total_steps=expected_frames,
            post_hit_steps=0,
            dump_trajectory=dump,
        )

    message = str(excinfo.value)
    assert f"observed={frames}" in message
    assert f"expected={expected_frames}" in message
    assert recorder.save_calls == []
    assert not dump.exists(), "校验失败不得留下半份目标 NPZ"


def _applicable_safety_evidence(**overrides: Any) -> dict[str, Any]:
    """构造一份安全证据（默认：观测到 1 步禁止接触、采样完整）。"""
    evidence: dict[str, Any] = {
        "applicability": "applicable",
        "safety_stop_count": 1,
        "emergency_stop_count": 0,
        "observed_forbidden_contact_steps": 1,
        "initial_forbidden_contact": False,
        "sampling_complete": True,
        "observation_error": None,
        "incomplete_reasons": [],
        "physical_step": 1,
    }
    evidence.update(overrides)
    return evidence


def test_build_result_projects_safety_stop_count_without_double_count(
    tmp_path: Path,
) -> None:
    """MC-11：run_metrics 与安全证据同源 → 结果层取 1（max），绝不累加。"""
    result = _build_episode_result(
        {
            **_completed_run_metrics(),
            "stop_reason": "execution_stop",
            "mpc_done": False,
            "execution_stop_reason": "observed_forbidden_contact",
            "emergency_stop_count": 0,
            "safety_stop_count": 1,
        },
        safety_evidence=_applicable_safety_evidence(),
    )

    assert result.metrics["safety_stop_count"] == 1

    payload = write_episode_artifacts(result, tmp_path)
    assert payload["safety_evidence"]["safety_stop_count"] == 1


def test_build_result_omits_safety_stop_count_when_unknown(
    tmp_path: Path,
) -> None:
    """MC-11：无任何来源时不写 safety_stop_count，不伪造 0。"""
    result = _build_episode_result(_completed_run_metrics())

    assert "safety_stop_count" not in result.metrics

    payload = write_episode_artifacts(result, tmp_path)
    assert "safety_stop_count" not in payload


def test_build_result_propagates_evaluation_skipped_reason(tmp_path: Path) -> None:
    """MC-13：评价被跳过的原因必须从 run_metrics 传播到结果与产物。"""
    result = _build_episode_result(
        {
            **_completed_run_metrics(),
            "timed_out": True,
            "stop_reason": "timeout",
            "evaluation_skipped_reason": "wall_timeout",
        }
    )

    assert result.metrics["evaluation_skipped_reason"] == "wall_timeout"

    payload = write_episode_artifacts(result, tmp_path)
    # MC-13：该事实必须同时进入磁盘产物顶层（serialization extras 透传），
    # 供 worker/CLI 在产物内独立核验，而不是只存在于内存结果对象。
    assert payload["evaluation_skipped_reason"] == "wall_timeout"
    assert result.metrics["timed_out"] is True


def _make_early_stop_prep() -> SimpleNamespace:
    """构造 ``build_early_stop_result``/``build_unreachable_result`` 所需 prep。"""
    prep = _make_prep()
    prep.hit_info = None
    prep.rng = np.random.default_rng(0)
    prep.target_center = np.zeros(3, dtype=np.float64)
    prep.workspace_radius = 0.5
    prep.workspace_center = None
    # _unreachable_result 需要 backend 摘要与 bundle 标识/初始关节位置。
    prep.backend = {"solver": "test"}
    # _unreachable_result 需要 bundle.init_q 与 robot_id 判定 r1d 产物。
    prep.bundle.init_q = np.zeros(_NQ, dtype=np.float64)
    prep.bundle.robot_id = "rm65"
    return prep


def test_early_stop_result_recomputes_failure_reason_from_injected_status() -> None:
    """MC-13：prepare 早退注入安全证据后，failure_reason 必须按统一规则重算。

    禁止接触 + 软超时同现时：执行结果为 failed，安全原因优先诊断，
    但超时事实（timed_out/stop_reason/post_hit_skipped_reason）不得被抹掉。
    """
    from src.sim.episode.results import build_early_stop_result

    result = build_early_stop_result(
        _make_early_stop_prep(),
        cause="timed_out",
        safety_evidence=_applicable_safety_evidence(),
        evaluation_skipped_reason="wall_timeout",
    )

    metrics = result.metrics
    # 安全原因优先：不是只剩 timeout。
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["failure_reason"] == "observed_forbidden_contact"
    # 超时事实保留（调度层分类兼容）。
    assert metrics["timed_out"] is True
    assert metrics["stop_reason"] == "timeout"
    assert metrics["post_hit_skipped_reason"] == "timeout"
    assert metrics["evaluation_skipped_reason"] == "wall_timeout"
    assert metrics["safety_stop_count"] == 1
    # 不伪造轨迹。
    assert result.U.shape[0] == 0


def test_early_stop_result_without_safety_keeps_timeout_diagnostics() -> None:
    """MC-13：无安全证据时仍是 timed_out/wall_timeout，不被误判为 failed。"""
    from src.sim.episode.results import build_early_stop_result

    result = build_early_stop_result(
        _make_early_stop_prep(),
        cause="timed_out",
        safety_evidence=None,
        evaluation_skipped_reason="wall_timeout",
    )

    metrics = result.metrics
    assert metrics["execution_outcome"] == "timed_out"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "wall_timeout"
    assert metrics["timed_out"] is True
    assert "safety_stop_count" not in metrics


# ── T8：目标（objective）证据从构造入口到产物的纵向传播 ──────────────

#: T8 用的一份 JSON-safe 中性目标证据快照（recorder 快照形态）。
_OBJECTIVE_EVIDENCE: dict[str, Any] = {
    "objective_id": "tennis_joint_reference",
    "spec_version": 1,
    "inputs": {
        "joint_reference": {
            "role": "joint_reference",
            "sha256": "a" * 64,
        }
    },
    "target": {"time_window": [0.1, 0.2], "hit_speed": 5.0, "enabled": True},
}


def _assert_objective_section(result: Any) -> None:
    """断言结果 metrics 携带冻结后与输入一致的 ``objective`` 段。"""
    section = result.metrics["objective"]
    assert section["schema_version"] == 1
    assert section["evidence"] == _OBJECTIVE_EVIDENCE
    # 冻结必须是深拷贝：容器与叶子都不与调用方输入共享。
    assert section["evidence"] is not _OBJECTIVE_EVIDENCE
    assert section["evidence"]["inputs"] is not _OBJECTIVE_EVIDENCE["inputs"]
    assert (
        section["evidence"]["target"]["time_window"]
        is not _OBJECTIVE_EVIDENCE["target"]["time_window"]
    )


def test_normal_path_carries_objective_evidence(tmp_path: Path) -> None:
    """正常路径：build_result 携带证据，并经真实 writer 透传到 payload。"""
    result = _build_episode_result(
        _completed_run_metrics(),
        objective_evidence=_OBJECTIVE_EVIDENCE,
    )
    _assert_objective_section(result)

    payload = write_episode_artifacts(result, tmp_path)
    assert payload["objective"] == {
        "schema_version": 1,
        "evidence": _OBJECTIVE_EVIDENCE,
    }


def test_early_stop_path_carries_objective_evidence() -> None:
    """早退（timed_out）路径：同样携带 objective 证据段。"""
    from src.sim.episode.results import build_early_stop_result

    result = build_early_stop_result(
        _make_early_stop_prep(),
        cause="timed_out",
        objective_evidence=_OBJECTIVE_EVIDENCE,
    )
    _assert_objective_section(result)


def test_unreachable_path_carries_objective_evidence() -> None:
    """不可达早退路径：同样携带 objective 证据段。"""
    from src.sim.episode.results import build_unreachable_result

    result = build_unreachable_result(
        _make_early_stop_prep(),
        objective_evidence=_OBJECTIVE_EVIDENCE,
    )
    _assert_objective_section(result)


@pytest.mark.parametrize("entry", ["normal", "early_stop", "unreachable"])
def test_missing_objective_evidence_writes_no_key(entry: str) -> None:
    """三条路径缺省 evidence 时都不写 ``objective`` 键（旧产物兼容）。"""
    if entry == "normal":
        result = _build_episode_result(_completed_run_metrics())
    elif entry == "early_stop":
        from src.sim.episode.results import build_early_stop_result

        result = build_early_stop_result(_make_early_stop_prep(), cause="timed_out")
    else:
        from src.sim.episode.results import build_unreachable_result

        result = build_unreachable_result(_make_early_stop_prep())
    assert "objective" not in result.metrics


if __name__ == "__main__":  # pragma: no cover - 便于本地直接运行
    raise SystemExit(pytest.main([__file__]))
