"""F04 worker 数值失败落盘回归测试（E2b S3 集成切片）。

本文件把 fake ``run_v12_episode`` 注入真实 worker 模块
``scripts.exp._run_r1d_tuning_episode``，让 ``main`` 走完整真实序列化路径：

``load_task`` → ``resolve_v12_config`` → ``EvaluationProtocol.from_dict`` /
``PhysicsOverride.from_dict`` → ``run_v12_episode`` →
``atomic_write_json(evaluation/physics)`` → ``_write_trajectory(npz)`` →
``AttemptResult.save(completion)``。

测试目标（对应计划冻结契约 S3）：

* evaluation/completion/physics 快照都是严格 JSON（无 NaN/Infinity 字面量）；
* 数值失败回合的 completion ``status`` 是科学失败 ``failed``，不是通用 ``error``；
* evaluation v2 的 ``schema``、``safe_complete_success``、``safety.numerical_failure``
  与 ``safety.numerical_failure_sources`` 分类正确且可审计；
* ``trajectory.npz`` 保留原始非有限数组，未被清洗/填 0；
* completion 的 artifact 清单与实际文件一致。

测试不 mock ``atomic_write_json`` / ``AttemptResult.save`` / 轨迹写出器，也不
跳过 worker 的任何关键路径。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import NoneType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.exp import _run_r1d_tuning_episode as worker_module
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    EvaluationProtocol,
    PhysicalCondition,
    TaskSpec,
    build_task_identity,
    compute_candidate_id,
    compute_case_id,
    compute_task_id,
    write_tasks,
)
from src.ilqt.episode_runner import EpisodeRunner
from src.sim.episode.evaluation import (
    RecoveryOutcome,
    evaluate_episode,
    run_recovery_hold,
)

# 假回合规模：N 个执行步（无初始帧），足以让 settle 窗口只落到有限末段。
_N = 64
_NQ = 7
_NU = 7

#: fake 输入的原始数组；测试同时用它们验证「原始非有限数组不被改写/清洗」。
_FAKE_X = np.zeros((_N, 2 * _NQ), dtype=np.float64)
_FAKE_X[2, 3] = np.nan  # 早期帧关节位置 NaN
_FAKE_X[7, 8] = -np.inf  # 早期帧关节速度 -Inf
_FAKE_U = np.zeros((_N, _NU), dtype=np.float64)
_FAKE_BALL_POS = np.tile(
    np.array([0.4, -2.2, 1.1], dtype=np.float64), (_N, 1)
)
_FAKE_BALL_VEL = np.tile(
    np.array([0.0, 6.5, 1.4], dtype=np.float64), (_N, 1)
)
_FAKE_TCP_SPEED = np.zeros(_N, dtype=np.float64)
_FAKE_TCP_SPEED[0] = np.nan  # 早期帧 TCP 速度 NaN（numerical_failure_sources 来源）
_FAKE_TAU = np.zeros((_N, _NU), dtype=np.float64)
_FAKE_TIME = np.arange(_N, dtype=np.float64) * 0.005
_FAKE_RACKET_POS = np.tile(
    np.array([0.6, -1.0, 1.3], dtype=np.float64), (_N, 1)
)

_RUN_METRICS: dict[str, Any] = {
    "total_steps": _N,
    "safe_steps": _N,
    "mpc_done": True,
    "stop_reason": "mpc_done",
    "unsafe": False,
}

#: fake 返回的物理快照（与真实快照同为 JSON 原生结构，便于严格解析断言）。
_FAKE_PHYSICS_SNAPSHOT: dict[str, Any] = {
    "schema": "r1d_tuning_physics_v1",
    "condition": {"condition_id": "nominal", "restitution": None},
    "nominal_restitution": 0.75,
    "applied_restitution": 0.75,
    "execution": {"dof_damping": [0.1] * _NQ},
    "planning": {"dof_damping": [0.1] * _NQ},
}

#: TaskSpec 的 V12 argv（worker 解析器要求的键；配置解析被 fake 替换）。
_ARGV: tuple[str, ...] = (
    "--robot-config",
    "configs/robots/r1d_right.yaml",
    "--runtime-config",
    "configs/robots/r1d_v12_runtime_right.yaml",
    "--racket-config",
    "configs/rackets/blade100_v9_reference.yaml",
    "--seed",
    "42",
    "--no-plot",
)

_IMAGE_PATH_KEYS: tuple[tuple[str, str], ...] = (
    ("trajectory", "trajectory.npz"),
    ("evaluation", "evaluation.json"),
    ("physics_snapshot", "physics_snapshot.json"),
)

_TRAJECTORY_FIELDS: tuple[tuple[str, np.ndarray], ...] = (
    ("X", _FAKE_X),
    ("U", _FAKE_U),
    ("ball_pos", _FAKE_BALL_POS),
    ("ball_vel", _FAKE_BALL_VEL),
    ("time", _FAKE_TIME),
    ("racket_pos", _FAKE_RACKET_POS),
)


def _reject_json_constant(token: str) -> Any:
    """严格 JSON 解析：遇到 NaN/Infinity/-Infinity 字面量立即失败。"""
    raise AssertionError(f"JSON 出现非标准常量：{token}")


def _strict_load(path: Path) -> Any:
    """严格解析 JSON 文件（拒绝 NaN/Infinity 字面量）。"""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)


def _build_task() -> TaskSpec:
    """构造一个字段齐备、身份自洽的合法 TaskSpec。"""
    protocol = EvaluationProtocol()
    physical_condition = PhysicalCondition(
        condition_id="nominal",
        damping_scale=1.0,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
        notes="worker 数值落盘回归",
    )
    p0 = (0.4, -2.2, 1.1)
    v0 = (0.0, 6.5, 1.4)
    candidate_id = compute_candidate_id("torque", {"baseline": True})
    case_id = compute_case_id(
        p0,
        v0,
        generator_version="worker-test-gen-v1",
        noise_protocol="none",
        noise_seed=None,
    )
    identity = build_task_identity(
        code_identity_hash="a" * 64,
        physics_model_hash="b" * 64,
        mode="torque",
        candidate_id=candidate_id,
        case_id=case_id,
        physics_condition=physical_condition,
        evaluation_protocol_hash=protocol.hash,
    )
    return TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(identity),
        campaign_id="worker-test",
        phase="P0",
        mode="torque",
        candidate_id=candidate_id,
        case_id=case_id,
        physics_condition_id=physical_condition.condition_id,
        evaluation_protocol_hash=protocol.hash,
        code_identity_hash="a" * 64,
        physics_model_hash="b" * 64,
        identity=identity,
        argv=_ARGV,
        task_overrides={},
        effective_config={"mode": "torque", "seed": 42},
        ball_initial_state={"p0": p0, "v0": v0},
        physics_condition=physical_condition.to_dict(),
        evaluation_protocol=protocol.to_dict(),
        inputs={
            "robot_profile": "configs/robots/r1d_right.yaml",
            "runtime": "configs/robots/r1d_v12_runtime_right.yaml",
            "racket": "configs/rackets/blade100_v9_reference.yaml",
        },
    )


def _fake_prep() -> SimpleNamespace:
    """构造评价入口读取的准备快照（只含被读取字段）。"""
    execution = SimpleNamespace(
        NQ=_NQ,
        NU=_NU,
        get_arm_state=lambda: np.zeros(2 * _NQ, dtype=np.float64),
    )
    return SimpleNamespace(
        execution=execution,
        limits=SimpleNamespace(
            q_lower=np.full(_NQ, -2.0, dtype=np.float64),
            q_upper=np.full(_NQ, 2.0, dtype=np.float64),
            qdot_max=np.full(_NQ, 10.0, dtype=np.float64),
        ),
        dt=0.005,
        is_position_mode=True,
        bundle=SimpleNamespace(hold_kp=None, hold_kd=None),
    )


def _fake_assembly(*, no_ball: bool = False) -> SimpleNamespace:
    """构造评价入口读取的组装快照（含非有限 TCP 与原始 X/U/ball/tau）。

    Args:
        no_ball: True 时返回真实 ``no_ball`` 早退对应的零执行步空历史快照
            （执行组件从未 execute，评价不得凭空出现数值失败来源）。
    """
    frames = 0 if no_ball else _N
    sim_component = SimpleNamespace(
        X_history=[row.copy() for row in _FAKE_X[:frames]],
        U_history=[row.copy() for row in _FAKE_U[:frames]],
        ball_pos_history=[row.copy() for row in _FAKE_BALL_POS[:frames]],
        ball_vel_history=[row.copy() for row in _FAKE_BALL_VEL[:frames]],
        contact_events=[],
        tcp_speed_history=_FAKE_TCP_SPEED[:frames].tolist(),
        tau_history=[row.copy() for row in _FAKE_TAU[:frames]],
    )
    return SimpleNamespace(
        sim_component=sim_component,
        safety=SimpleNamespace(last_stop_reason=None),
        mpc=SimpleNamespace(ball_unreachable=False),
    )


def _completion_debug(attempt_dir: Path) -> str:
    """返回失败的 attempt 目录摘要，便于红/绿日志定位。"""
    if not attempt_dir.exists():
        return f"attempt_dir 不存在：{attempt_dir}"
    names = sorted(item.name for item in attempt_dir.iterdir())
    completion = attempt_dir / "completion.json"
    if completion.is_file():
        text = completion.read_text(encoding="utf-8")
        return f"文件={names}; completion={text[:1500]}"
    return f"文件={names}; completion.json 未生成"


def _assert_worker_ok(record: SimpleNamespace) -> None:
    """断言真实 worker 主路径返回 0（否则附上 attempt 现场）。"""
    assert record.returncode == 0, (
        f"worker main 返回 {record.returncode}（期望 0）；"
        + _completion_debug(record.attempt_dir)
    )


@pytest.fixture(scope="module")
def worker_run(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """真实 ``main`` 跑一次数值失败假回合，返回 attempt 现场与调用观测。"""
    tmp_path = tmp_path_factory.mktemp("worker-numerical")
    task = _build_task()
    tasks_path = tmp_path / "tasks.jsonl"
    write_tasks(tasks_path, [task])
    attempt_dir = tmp_path / "attempt-0001"
    calls: dict[str, Any] = {}
    sentinel_config = object()

    def fake_resolve_v12_config(namespace: Any, keys: Any) -> object:
        calls["resolve_keys"] = list(keys)
        calls["resolve_output"] = str(namespace.output)
        return sentinel_config

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: tuple[np.ndarray, np.ndarray],
        evaluation_protocol: Any,
        physics_override: Any,
    ) -> SimpleNamespace:
        calls["config_is_sentinel"] = config is sentinel_config
        calls["ball_p0"] = np.asarray(ball_initial_state[0], dtype=np.float64)
        calls["ball_v0"] = np.asarray(ball_initial_state[1], dtype=np.float64)
        calls["protocol_hash"] = evaluation_protocol.hash
        calls["physics_condition_id"] = physics_override.condition_id
        evaluation = evaluate_episode(
            prep=_fake_prep(),
            assembly=_fake_assembly(),
            run_metrics=dict(_RUN_METRICS),
            protocol=evaluation_protocol,
            recovery=RecoveryOutcome(start_step=_N, end_step=_N, steps=0),
            wall_time_s=0.1,
        )
        return SimpleNamespace(
            evaluation=evaluation,
            physics_snapshot=dict(_FAKE_PHYSICS_SNAPSHOT),
            X=_FAKE_X,
            U=_FAKE_U,
            ball_pos=_FAKE_BALL_POS,
            ball_vel=_FAKE_BALL_VEL,
            time=_FAKE_TIME,
            racket_pos=_FAKE_RACKET_POS,
        )

    original_resolve = worker_module.resolve_v12_config
    original_run = worker_module.run_v12_episode
    worker_module.resolve_v12_config = fake_resolve_v12_config
    worker_module.run_v12_episode = fake_run_v12_episode
    try:
        returncode = worker_module.main(
            [
                "--tasks",
                str(tasks_path),
                "--task-id",
                task.task_id,
                "--attempt-dir",
                str(attempt_dir),
            ]
        )
    finally:
        worker_module.resolve_v12_config = original_resolve
        worker_module.run_v12_episode = original_run

    return SimpleNamespace(
        returncode=returncode,
        attempt_dir=attempt_dir,
        task=task,
        calls=calls,
    )


def test_worker_numerical_failure_writes_strict_failed_completion(
    worker_run: SimpleNamespace,
) -> None:
    """数值失败回合：严格 JSON、status=failed（非 error）、v2 数值分类。"""
    _assert_worker_ok(worker_run)
    attempt_dir: Path = worker_run.attempt_dir

    evaluation = _strict_load(attempt_dir / "evaluation.json")
    completion = _strict_load(attempt_dir / "completion.json")
    physics_snapshot = _strict_load(attempt_dir / "physics_snapshot.json")

    # 真实 worker 使用 TaskSpec 的球初态、冻结协议与物理条件。
    task: TaskSpec = worker_run.task
    assert worker_run.calls["config_is_sentinel"] is True
    assert worker_run.calls["protocol_hash"] == task.evaluation_protocol_hash
    assert worker_run.calls["physics_condition_id"] == "nominal"
    assert np.array_equal(worker_run.calls["ball_p0"], task.ball_initial_state["p0"])
    assert np.array_equal(worker_run.calls["ball_v0"], task.ball_initial_state["v0"])

    # 物理快照由 fake 原样返回、经真实 atomic_write_json 落盘。
    assert physics_snapshot == _FAKE_PHYSICS_SNAPSHOT

    # completion 是科学失败，不是通用 worker error。
    assert completion["status"] == "failed"
    assert completion["metrics"]["status"] == "failed"
    assert completion["failure_reason"] == evaluation["failure_reason"]
    assert completion["task_id"] == task.task_id
    assert completion["attempt_id"] == "attempt-0001"

    # evaluation v2 契约：schema / 成功位 / 数值失败分类与来源。
    assert evaluation["schema"] == "r1d_tuning_evaluation_v2"
    assert evaluation["status"] == "failed"
    assert evaluation["safe_complete_success"] is False
    safety = evaluation["safety"]
    assert safety["numerical_failure"] is True
    sources = safety["numerical_failure_sources"]
    assert "tcp_speed_history" in sources
    assert "X_history" in sources
    assert len(sources) == len(set(sources)), f"numerical_failure_sources 有重复：{sources}"
    assert sources.index("X_history") < sources.index("tcp_speed_history")

    # completion 顶层 metrics 携带同一 safety 字典。
    assert completion["metrics"]["safety"]["numerical_failure"] is True
    assert completion["metrics"]["safety"]["numerical_failure_sources"] == sources


def test_worker_numerical_failure_preserves_raw_trajectory_nonfinite(
    worker_run: SimpleNamespace,
) -> None:
    """trajectory.npz 保留原始非有限数组，未 sanitize/填 0。"""
    _assert_worker_ok(worker_run)
    trajectory_path: Path = worker_run.attempt_dir / "trajectory.npz"
    assert trajectory_path.is_file(), "trajectory.npz 未生成"

    with np.load(trajectory_path, allow_pickle=False) as data:
        assert set(data.files) == {name for name, _ in _TRAJECTORY_FIELDS}
        for name, expected in _TRAJECTORY_FIELDS:
            loaded = np.asarray(data[name])
            assert loaded.shape == expected.shape, f"{name} 形状={loaded.shape}"
            assert loaded.dtype == expected.dtype, f"{name} dtype={loaded.dtype}"
            assert np.array_equal(loaded, expected, equal_nan=True), (
                f"{name} 与 fake 原始输入不一致（疑似被清洗）"
            )
            # 逐位比较，覆盖 NaN 位模式；原始输入不得被就地改写。
            assert loaded.tobytes() == expected.tobytes(), (
                f"{name} 字节级与 fake 原始输入不一致"
            )

    # 至少确认输入确实含非有限值，否则本回归没有覆盖目标路径。
    assert np.isnan(_FAKE_X[2, 3])
    assert np.isneginf(_FAKE_X[7, 8])
    with np.load(trajectory_path, allow_pickle=False) as data:
        loaded_x = np.asarray(data["X"])
    assert np.isnan(loaded_x[2, 3])
    assert np.isneginf(loaded_x[7, 8])


def test_worker_artifact_manifest_matches_written_files(
    worker_run: SimpleNamespace,
) -> None:
    """completion 的 artifact 清单与实际落盘文件的摘要/大小一致。"""
    _assert_worker_ok(worker_run)
    completion = _strict_load(worker_run.attempt_dir / "completion.json")
    artifacts = completion["artifacts"]
    for key, name in _IMAGE_PATH_KEYS:
        entry = artifacts[key]
        path = worker_run.attempt_dir / name
        assert path.is_file(), f"artifact 文件缺失：{name}"
        assert entry["path"] == name
        assert entry["size"] == path.stat().st_size
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert entry["sha256"] == digest


# R2-01：真实 EpisodeRunner ``no_ball`` 早退字典（Runner 契约逐字固定，不含
# ``mpc_done``；评价侧按旧 None 语义归一，不得伪造 False）。
_NO_BALL_RUN_METRICS: dict[str, Any] = {
    "total_steps": 0,
    "safe_steps": 0,
    "error": "no_ball",
    "stop_reason": "no_ball",
    "unsafe": False,
}

# 评价归一后应透传的 run_metrics（五键；mpc_done 缺失归一为 None）。
_NO_BALL_NORMALIZED_RUN_METRICS: dict[str, Any] = {
    "total_steps": 0,
    "safe_steps": 0,
    "mpc_done": None,
    "stop_reason": "no_ball",
    "unsafe": False,
}


class _NoBallMpc:
    """初始球不可用时不得被调用的 MPC 替身（记录调用后抛 AssertionError）。"""

    def __init__(self) -> None:
        self.done = False
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0

    def start(self, *args: Any, **kwargs: Any) -> None:
        """记录并拒绝 start 调用。"""
        self.start_calls += 1
        raise AssertionError("no_ball 早退不得调用 mpc.start")

    def step(self, *args: Any, **kwargs: Any) -> Any:
        """记录并拒绝 step 调用。"""
        self.step_calls += 1
        raise AssertionError("no_ball 早退不得调用 mpc.step")

    def stop(self) -> None:
        """记录 stop 调用（真实早退发生在 start 之前，不应被调用）。"""
        self.stop_calls += 1


class _NoBallPerception:
    """初始球状态恒不可用的感知替身，触达真实 ``no_ball`` 早退分支。"""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        """记录 reset 调用（Runner 入口会重置感知门控）。"""
        self.reset_calls += 1

    def get_ball_state(self, step: int = 0) -> None:
        """始终返回 None，等价于仿真开始即无球。"""


class _NoBallExecutor:
    """初始球不可用时应只被读取臂状态的执行器替身。"""

    def __init__(self) -> None:
        self.arm_state_calls = 0
        self.execute_calls = 0

    def get_arm_state(self) -> np.ndarray:
        """返回真实维数的零位形（7 关节位置 + 速度）。"""
        self.arm_state_calls += 1
        return np.zeros(2 * _NQ, dtype=np.float64)

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """记录并拒绝 execute 调用。"""
        self.execute_calls += 1
        raise AssertionError("no_ball 早退不得调用 executor.execute")


class _NoBallSafety:
    """初始球不可用时不得被调用的安全滤波替身。"""

    def __init__(self) -> None:
        self.filter_calls = 0

    def filter(self, *args: Any, **kwargs: Any) -> Any:
        """记录并拒绝 filter 调用。"""
        self.filter_calls += 1
        raise AssertionError("no_ball 早退不得调用 safety.filter")


@pytest.fixture(scope="module")
def worker_no_ball_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> SimpleNamespace:
    """真实 ``main`` 跑一次真实 ``no_ball`` 早退链路，返回 attempt 现场与观测。"""
    tmp_path = tmp_path_factory.mktemp("worker-no-ball")
    task = _build_task()
    tasks_path = tmp_path / "tasks.jsonl"
    write_tasks(tasks_path, [task])
    attempt_dir = tmp_path / "attempt-0001"
    calls: dict[str, Any] = {}
    sentinel_config = object()

    def fake_resolve_v12_config(namespace: Any, keys: Any) -> object:
        calls["resolve_keys"] = list(keys)
        calls["resolve_output"] = str(namespace.output)
        return sentinel_config

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: tuple[np.ndarray, np.ndarray],
        evaluation_protocol: Any,
        physics_override: Any,
    ) -> SimpleNamespace:
        calls["config_is_sentinel"] = config is sentinel_config
        calls["ball_p0"] = np.asarray(ball_initial_state[0], dtype=np.float64)
        calls["ball_v0"] = np.asarray(ball_initial_state[1], dtype=np.float64)
        calls["protocol_hash"] = evaluation_protocol.hash
        calls["physics_condition_id"] = physics_override.condition_id

        # 真实链路①：真实 EpisodeRunner + 本地替身组件。不手工补 mpc_done，
        # 也不 mock 后续的 run_recovery_hold / evaluate_episode。
        mpc = _NoBallMpc()
        perception = _NoBallPerception()
        executor = _NoBallExecutor()
        safety = _NoBallSafety()
        runner = EpisodeRunner(
            mpc=mpc,
            perception=perception,
            safety=safety,
            executor=executor,
        )
        run_metrics = runner.run(max_steps=evaluation_protocol.total_steps)
        calls["raw_run_metrics"] = dict(run_metrics)
        calls["mpc_calls"] = (mpc.start_calls, mpc.step_calls, mpc.stop_calls)
        calls["executor_calls"] = (
            executor.arm_state_calls,
            executor.execute_calls,
        )
        calls["perception_reset_calls"] = perception.reset_calls
        calls["safety_filter_calls"] = safety.filter_calls
        assert "mpc_done" not in run_metrics, (
            f"真实 no_ball 早退字典意外含 mpc_done：{run_metrics!r}"
        )

        assembly = _fake_assembly(no_ball=True)
        # 真实链路②：真实恢复保持门禁，结构化拒绝（不虚构任何恢复步）。
        recovery = run_recovery_hold(
            prep=_fake_prep(),
            assembly=assembly,
            protocol=evaluation_protocol,
            run_metrics=run_metrics,
        )
        assert recovery.failed is True, f"恢复场景应 failed：{recovery!r}"
        assert recovery.failure_reason == "main_stop_no_ball", (
            f"恢复失败原因={recovery.failure_reason!r}"
        )
        calls["recovery"] = recovery.to_dict()

        # 真实链路③：真实评价。缺失 mpc_done 归一 None，不得抛 TypeError。
        evaluation = evaluate_episode(
            prep=_fake_prep(),
            assembly=assembly,
            run_metrics=run_metrics,
            protocol=evaluation_protocol,
            recovery=recovery,
            wall_time_s=0.1,
        )
        # 评价只读 run_metrics：原始早退字典不得被回填 mpc_done。
        calls["run_metrics_after_evaluation"] = dict(run_metrics)
        assert "mpc_done" not in run_metrics, f"评价不得回填 mpc_done：{run_metrics!r}"
        return SimpleNamespace(
            evaluation=evaluation,
            physics_snapshot=dict(_FAKE_PHYSICS_SNAPSHOT),
            X=_FAKE_X,
            U=_FAKE_U,
            ball_pos=_FAKE_BALL_POS,
            ball_vel=_FAKE_BALL_VEL,
            time=_FAKE_TIME,
            racket_pos=_FAKE_RACKET_POS,
        )

    original_resolve = worker_module.resolve_v12_config
    original_run = worker_module.run_v12_episode
    worker_module.resolve_v12_config = fake_resolve_v12_config
    worker_module.run_v12_episode = fake_run_v12_episode
    try:
        returncode = worker_module.main(
            [
                "--tasks",
                str(tasks_path),
                "--task-id",
                task.task_id,
                "--attempt-dir",
                str(attempt_dir),
            ]
        )
    finally:
        worker_module.resolve_v12_config = original_resolve
        worker_module.run_v12_episode = original_run

    return SimpleNamespace(
        returncode=returncode,
        attempt_dir=attempt_dir,
        task=task,
        calls=calls,
    )


def test_worker_no_ball_early_exit_writes_structured_failed_completion(
    worker_no_ball_run: SimpleNamespace,
) -> None:
    """真实 no_ball 早退链路：worker 落盘结构化 failed completion，而非 error。"""
    run = worker_no_ball_run
    _assert_worker_ok(run)
    attempt_dir: Path = run.attempt_dir

    # 1) 真实 worker 成功路径的四个产物文件齐全（无临时残留）。
    expected_names = {"completion.json", *(name for _, name in _IMAGE_PATH_KEYS)}
    written_names = {item.name for item in attempt_dir.iterdir()}
    assert written_names == expected_names, (
        f"attempt 目录文件={sorted(written_names)}，期望={sorted(expected_names)}"
    )

    # 2) completion/evaluation/physics 是严格 JSON（无 NaN/Infinity 字面量）。
    evaluation = _strict_load(attempt_dir / "evaluation.json")
    completion = _strict_load(attempt_dir / "completion.json")
    physics_snapshot = _strict_load(attempt_dir / "physics_snapshot.json")

    # 3) worker 使用 TaskSpec 的球初态、冻结协议与物理条件。
    task: TaskSpec = run.task
    assert run.calls["config_is_sentinel"] is True
    assert run.calls["protocol_hash"] == task.evaluation_protocol_hash
    assert run.calls["physics_condition_id"] == "nominal"
    assert np.array_equal(run.calls["ball_p0"], task.ball_initial_state["p0"])
    assert np.array_equal(run.calls["ball_v0"], task.ball_initial_state["v0"])

    # 4) 真实 Runner 早退：组件零调用，原始指标不含 mpc_done 且未被回填。
    assert run.calls["raw_run_metrics"] == _NO_BALL_RUN_METRICS
    assert "mpc_done" not in run.calls["raw_run_metrics"]
    assert run.calls["run_metrics_after_evaluation"] == _NO_BALL_RUN_METRICS
    assert "mpc_done" not in run.calls["run_metrics_after_evaluation"]
    assert run.calls["mpc_calls"] == (0, 0, 0)
    assert run.calls["executor_calls"] == (1, 0)
    assert run.calls["perception_reset_calls"] == 1
    assert run.calls["safety_filter_calls"] == 0

    # 5) 真实恢复门禁：结构化拒绝且不推进任何恢复步。
    recovery = run.calls["recovery"]
    assert recovery["failed"] is True
    assert recovery["failure_reason"] == "main_stop_no_ball"
    assert recovery["numerical_failure"] is False
    assert (recovery["start_step"], recovery["end_step"], recovery["steps"]) == (
        0,
        0,
        0,
    )

    # 6) 物理快照经真实 atomic_write_json 原样落盘。
    assert physics_snapshot == _FAKE_PHYSICS_SNAPSHOT

    # 7) completion 是科学失败 failed，不是通用 error（无 TypeError 消息）。
    assert completion["status"] == "failed"
    assert completion["status"] != "error"
    assert completion["metrics"]["status"] == "failed"
    assert completion["failure_reason"] == "no_qualified_contact:no_physical_contact"
    assert completion["failure_reason"] == evaluation["failure_reason"]
    assert not str(completion["failure_reason"]).startswith("TypeError")
    assert "TypeError" not in str(completion["failure_reason"])
    assert completion["task_id"] == task.task_id
    assert completion["attempt_id"] == "attempt-0001"

    # 8) evaluation v2：真实 no_ball 语义（失败但非数值失败）。
    assert evaluation["schema"] == "r1d_tuning_evaluation_v2"
    assert evaluation["status"] == "failed"
    assert evaluation["safe_complete_success"] is False
    assert evaluation["failure_reason"] == "no_qualified_contact:no_physical_contact"
    assert evaluation["contact_success"] is False
    assert evaluation["evaluated_steps"] == 0
    assert evaluation["post_contact_steps"] == 0
    safety = evaluation["safety"]
    assert safety["stop_reason"] == "no_ball"
    assert safety["recovery_failed"] is True
    assert safety["recovery_failure_reason"] == "main_stop_no_ball"
    assert safety["numerical_failure"] is False
    assert safety["numerical_failure_sources"] == []

    # 9) 缺失 mpc_done 按旧 None 语义透传（不是 False，也不是 TypeError）。
    run_metrics = evaluation["run_metrics"]
    assert run_metrics == _NO_BALL_NORMALIZED_RUN_METRICS
    assert run_metrics["mpc_done"] is None
    assert type(run_metrics["mpc_done"]) is NoneType

    # 10) completion 顶层 metrics 携带与 evaluation 同源的 safety 字典。
    assert completion["metrics"]["safety"] == safety
