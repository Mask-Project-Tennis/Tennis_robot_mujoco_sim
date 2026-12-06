"""F04 worker 数值失败落盘回归测试（E2d S4 证据集成切片）。

本文件把 fake ``run_v12_episode`` 注入真实 worker 模块
``scripts.exp._run_r1d_tuning_episode``，让 ``main`` 走完整真实序列化路径：

``assert_task_executable`` → 执行前真实输入校验（真实 campaign/task/attempt
目录，不 mock ``resolve_v12_config``）→ 原子写 ``input_validation.json`` →
``run_v12_episode``（fake；返回与 evaluation 同源的 ``evaluation_evidence``）→
同步写 ``evidence.json`` / ``evidence.npz`` →
``atomic_write_json(evaluation/physics)`` → ``_write_trajectory(npz)`` →
``AttemptResult.save(completion)``。

测试目标（对应计划冻结契约 B/D 与 S2 证据接口）：

* evaluation/completion/physics 快照都是严格 JSON（无 NaN/Infinity 字面量）；
* 数值失败回合的 completion ``status`` 是科学失败 ``failed``，不是通用 ``error``；
* evaluation 与 evidence 同源：``evaluation_evidence`` 经真实
  ``capture_evaluation_evidence`` + ``evaluate_evidence`` 产生；
* evaluation v2 的 ``schema``、``safe_complete_success``、``safety.numerical_failure``
  与 ``safety.numerical_failure_sources`` 分类正确且可审计；
* ``trajectory.npz`` 保留原始非有限数组，未被清洗/填 0；
* completion 的 artifact 清单与实际文件一致，且包含证据条目。

测试不 mock ``atomic_write_json`` / ``AttemptResult.save`` / 轨迹写出器 /
证据写出器，也不跳过 worker 的任何关键路径（含执行前输入校验）。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from types import NoneType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.exp import _run_r1d_tuning_episode as worker_module
from scripts.exp import r1d_tuning_gates as gates_module
from scripts.exp.episode_process import (
    ProcessOutcome,
    ProcessRegistry,
    resolve_attempt_outcome,
    run_episode_subprocess,
)
from scripts.exp.r1d_tuning_cases import materialize_campaign
from scripts.exp.r1d_tuning_evidence import (
    read_attempt_resolution,
    read_input_validation,
    verify_attempt_evidence,
    write_input_validation,
)
from scripts.exp.r1d_tuning_schema import (
    EvaluationProtocol,
    TaskSpec,
    compute_task_id,
    load_campaign,
    read_tasks,
    sha256_file,
    sha256_payload,
)
from src.ilqt.episode_runner import EpisodeRunner
from src.perception.types import BallEstimate
from src.sim.artifacts.dependencies import _derive_dependency_entries
from src.sim.artifacts.serialization import build_episode_payload
from src.sim.episode.assessment.evidence import capture_evaluation_evidence
from src.sim.episode.assessment.scoring import evaluate_evidence, evaluate_unreachable
from src.sim.episode.evaluation import (
    RecoveryOutcome,
    run_recovery_hold,
)
from src.sim.episode.types import V12EpisodeResult

#: 真实 campaign 配置（P0 物化只依赖配置，不跑仿真、不加载 MuJoCo）。
_CONFIG_PATH = _REPO_ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml"

#: 固定测试 code identity，避免自动整仓哈希随并发写工作区抖动。
_FAKE_CODE_IDENTITY: dict[str, Any] = {"schema": "test", "files": {}}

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

_IMAGE_PATH_KEYS: tuple[tuple[str, str], ...] = (
    ("trajectory", "trajectory.npz"),
    ("evaluation", "evaluation.json"),
    ("physics_snapshot", "physics_snapshot.json"),
)

#: fake 结果遵守 v2 产物的形状关系：X 行数 == U 行数 + 1（``_arrays_from_result``
#: 契约），故 64 帧 X 对应 63 帧 U；trajectory.npz 原样保存该结果。
_TRAJECTORY_FIELDS: tuple[tuple[str, np.ndarray], ...] = (
    ("X", _FAKE_X),
    ("U", _FAKE_U[: _N - 1]),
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


def _materialize_worker_campaign(tmp_path: Path) -> SimpleNamespace:
    """物化真实 P0 campaign 并返回 root 与任务列表。

    使用真实配置与真实物化流程，使 worker 的执行前校验（配置解析、球初态重采样、
    物理模型哈希、输入清单）走真实代码路径，而不是被 mock 绕过。

    Args:
        tmp_path: 隔离的临时目录。

    Returns:
        含 ``root`` 与 ``tasks`` 的命名空间。
    """
    config = load_campaign(_CONFIG_PATH)
    local = dataclasses.replace(
        config,
        code_identity=dict(_FAKE_CODE_IDENTITY),
        paths={**config.paths, "root": str(tmp_path / "campaigns")},
    )
    materialized = materialize_campaign(local, "P0")
    root = Path(materialized["root"])
    tasks_path = Path(materialized["tasks_path"])
    tasks = read_tasks(tasks_path)
    assert tasks, "P0 物化未生成任务"
    return SimpleNamespace(root=root, tasks=tasks, tasks_path=tasks_path, config=local)


def _fake_evaluation(
    *,
    protocol: EvaluationProtocol,
    assembly: SimpleNamespace,
    run_metrics: dict[str, Any],
    recovery: RecoveryOutcome,
) -> tuple[dict[str, Any], Any]:
    """用真实证据捕获+纯评分生成与 evidence 同源的 evaluation。

    Args:
        protocol: 冻结评价协议。
        assembly: 评价入口读取的组装快照。
        run_metrics: Runner 返回指标。
        recovery: 恢复门禁结果。

    Returns:
        ``(evaluation 字典, EvaluationEvidence)`` 二元组。
    """
    evidence = capture_evaluation_evidence(
        prep=_fake_prep(),
        assembly=assembly,
        run_metrics=dict(run_metrics),
        recovery=recovery,
        wall_time_s=0.1,
    )
    evaluation = evaluate_evidence(evidence, protocol)
    return dict(evaluation), evidence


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
        no_ball: True 时返回与真实零执行步装配一致的快照：X/球历史各含一帧
            初态且 ``history_includes_initial_state=True``，U/tau/TCP 为空列表
            （执行组件从未 execute），评价不得凭空出现数值失败来源。
    """
    if no_ball:
        sim_component = SimpleNamespace(
            X_history=[np.zeros(2 * _NQ, dtype=np.float64)],
            U_history=[],
            ball_pos_history=[np.zeros(3, dtype=np.float64)],
            ball_vel_history=[np.zeros(3, dtype=np.float64)],
            history_includes_initial_state=True,
            contact_events=[],
            tcp_speed_history=[],
            tau_history=[],
        )
    else:
        sim_component = SimpleNamespace(
            X_history=[row.copy() for row in _FAKE_X],
            U_history=[row.copy() for row in _FAKE_U],
            ball_pos_history=[row.copy() for row in _FAKE_BALL_POS],
            ball_vel_history=[row.copy() for row in _FAKE_BALL_VEL],
            contact_events=[],
            tcp_speed_history=_FAKE_TCP_SPEED.tolist(),
            tau_history=[row.copy() for row in _FAKE_TAU],
        )
    return SimpleNamespace(
        sim_component=sim_component,
        safety=SimpleNamespace(last_stop_reason=None),
        mpc=SimpleNamespace(ball_unreachable=False),
    )


def _with_dependency_manifest(result: V12EpisodeResult) -> V12EpisodeResult:
    """为 fake 回合结果补真实模型依赖闭包（与真实装配同源推导）。

    真实 ``run_v12_episode`` 从装配 bundle 记录闭包；测试绕过装配，因此用
    artifacts 层真实推导函数从同一解析配置重建清单，不伪造条目、也不放宽
    R1D 结果“必须有装配依赖清单”的硬校验。
    """
    payload = build_episode_payload(result)
    entries, missing = _derive_dependency_entries(payload)
    assert not missing, f"依赖闭包存在无法解析的引用：{missing}"
    return dataclasses.replace(result, model_dependency_manifest=entries)


def _fake_v12_result(
    config: Any,
    *,
    evaluation: dict[str, Any],
    evidence: Any,
    trajectory: dict[str, np.ndarray],
    metrics: dict[str, Any],
) -> V12EpisodeResult:
    """构造与真实 ``V12EpisodeResult`` 同字段的 fake 回合结果（供 v2 writer）。

    Args:
        config: worker 解析后的真实 ``ResolvedV12Config``。
        evaluation: 真实评分结果字典。
        evidence: 真实捕获的 ``EvaluationEvidence``。
        trajectory: ``X/U/ball_pos/ball_vel/time/racket_pos`` 六数组。
        metrics: 回合指标（JSON 原生值）。

    Returns:
        已补齐真实装配依赖清单的 ``V12EpisodeResult``。
    """
    result = V12EpisodeResult(
        config=config,
        robot_id=str(config.robot_id),
        mode=str(config.actuator_mode),
        joint_names=tuple(f"joint_{index + 1}" for index in range(_NU)),
        dt=float(config.dt),
        racket_id=None,
        **trajectory,
        hit_type="miss",
        hit_step=-1,
        active_contact=False,
        passive_contact=False,
        v_ee_at_hit=None,
        p_ee_at_hit=None,
        ball_pos_at_hit=None,
        ball_out_speed=None,
        ball_out_vy=None,
        metrics=dict(metrics),
        evaluation=evaluation,
        physics_snapshot=dict(_FAKE_PHYSICS_SNAPSHOT),
        evaluation_evidence=evidence,
    )
    return _with_dependency_manifest(result)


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
def worker_campaign(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """模块级物化一次真实 P0 campaign（tmp_path 隔离，固定测试 code identity）。"""
    tmp_path = tmp_path_factory.mktemp("worker-campaign")
    return _materialize_worker_campaign(tmp_path)


def _run_worker(
    *,
    campaign: SimpleNamespace,
    task: TaskSpec,
    fake_run_v12_episode: Any,
) -> SimpleNamespace:
    """以真实 worker ``main`` 跑一次指定任务，返回 attempt 现场与调用观测。

    Args:
        campaign: 已物化 campaign（root/tasks/tasks_path）。
        task: 要执行的 v2 TaskSpec。
        fake_run_v12_episode: 注入的 fake 回合函数。

    Returns:
        含 ``returncode``/``attempt_dir``/``task``/``calls`` 的命名空间。
    """
    attempt_dir = campaign.root / "raw" / task.task_id / "attempt-0001"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    original_run = worker_module.run_v12_episode
    worker_module.run_v12_episode = fake_run_v12_episode
    try:
        returncode = worker_module.main(
            [
                "--tasks",
                str(campaign.tasks_path),
                "--task-id",
                task.task_id,
                "--attempt-dir",
                str(attempt_dir),
            ]
        )
    finally:
        worker_module.run_v12_episode = original_run
    return SimpleNamespace(
        returncode=returncode,
        attempt_dir=attempt_dir,
        task=task,
        calls=getattr(fake_run_v12_episode, "calls", {}),
    )


@pytest.fixture(scope="module")
def worker_run(
    worker_campaign: SimpleNamespace,
) -> SimpleNamespace:
    """真实 ``main`` 跑一次数值失败假回合，返回 attempt 现场与调用观测。"""
    task: TaskSpec = worker_campaign.tasks[0]
    calls: dict[str, Any] = {}

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: tuple[np.ndarray, np.ndarray],
        evaluation_protocol: Any,
        physics_override: Any,
    ) -> SimpleNamespace:
        calls["config"] = config
        calls["ball_p0"] = np.asarray(ball_initial_state[0], dtype=np.float64)
        calls["ball_v0"] = np.asarray(ball_initial_state[1], dtype=np.float64)
        calls["protocol_hash"] = evaluation_protocol.hash
        calls["physics_condition_id"] = physics_override.condition_id
        recovery = RecoveryOutcome(start_step=_N, end_step=_N, steps=0)
        evaluation, evidence = _fake_evaluation(
            protocol=evaluation_protocol,
            assembly=_fake_assembly(),
            run_metrics=dict(_RUN_METRICS),
            recovery=recovery,
        )
        # 真实 V12EpisodeResult：v2 writer 会因 X 含 NaN/Inf 拒绝物化，worker
        # 必须显式跳过 v2 而保留科学失败（trajectory.npz 仍保存原始非有限数组）。
        return _fake_v12_result(
            config,
            evaluation=evaluation,
            evidence=evidence,
            trajectory=dict(_TRAJECTORY_FIELDS),
            metrics=dict(_RUN_METRICS),
        )

    fake_run_v12_episode.calls = calls
    return _run_worker(
        campaign=worker_campaign,
        task=task,
        fake_run_v12_episode=fake_run_v12_episode,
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
    config = worker_run.calls["config"]
    assert config is not None, "worker 未使用真实解析后的配置"
    assert config.actuator_mode == task.mode
    assert Path(str(config.output_dir)).resolve() == worker_run.attempt_dir.resolve()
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

    # 非有限数组不可物化 v2：worker 仅捕获专用 NonFiniteArtifactContentError，
    # 显式跳过并记录原因，保持 failed，不升级为 artifact_integrity_error，
    # 也不清洗原始非有限数组。
    v2_artifacts = completion["execution_metadata"]["v2_artifacts"]
    assert v2_artifacts["written"] is False
    assert v2_artifacts["reason"].startswith("NonFiniteArtifactContentError: ")
    assert "含非有限值" in v2_artifacts["reason"]
    assert not any(
        key.startswith("v12_episode") for key in completion["artifacts"]
    ), f"跳过 v2 时 completion 不应声明 v2 产物：{sorted(completion['artifacts'])}"
    v2_dir = attempt_dir / "v12_episode"
    produced = (
        {item.name for item in v2_dir.rglob("*") if item.is_file()}
        if v2_dir.is_dir()
        else set()
    )
    assert produced == set(), f"跳过 v2 时 v12_episode 下不应有文件：{sorted(produced)}"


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
    # 证据条目必须是真实文件条目（S2：evaluation kind 需要 json+npz 两条）。
    assert "evidence_json" in artifacts and "evidence_npz" in artifacts
    for key, name in (*_IMAGE_PATH_KEYS, ("evidence_json", "evidence.json"), ("evidence_npz", "evidence.npz")):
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
    worker_campaign: SimpleNamespace,
) -> SimpleNamespace:
    """真实 ``main`` 跑一次真实 ``no_ball`` 早退链路，返回 attempt 现场与观测。"""
    task: TaskSpec = worker_campaign.tasks[1]
    calls: dict[str, Any] = {}

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: tuple[np.ndarray, np.ndarray],
        evaluation_protocol: Any,
        physics_override: Any,
    ) -> SimpleNamespace:
        calls["config"] = config
        calls["ball_p0"] = np.asarray(ball_initial_state[0], dtype=np.float64)
        calls["ball_v0"] = np.asarray(ball_initial_state[1], dtype=np.float64)
        calls["protocol_hash"] = evaluation_protocol.hash
        calls["physics_condition_id"] = physics_override.condition_id

        # 真实链路①：真实 EpisodeRunner + 本地替身组件。不手工补 mpc_done，
        # 也不 mock 后续的 run_recovery_hold / 证据捕获+评分。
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

        # 真实链路③：证据捕获与纯评分同源（不得伪造/手工 reshape evidence）。
        # 零步 capture 原样借用装配快照：X/ball 各一帧初态、U/tau/TCP 为空
        # 列表；空历史规范化为 (0, nu)/(0, 2*nq)/(0, 3) 由真实 writer 负责。
        evaluation, evidence = _fake_evaluation(
            protocol=evaluation_protocol,
            assembly=assembly,
            run_metrics=run_metrics,
            recovery=recovery,
        )
        calls["evidence_shapes"] = {
            "x_history": np.asarray(evidence.x_history).shape,
            "u_history": np.asarray(evidence.u_history).shape,
            "ball_pos_history": np.asarray(evidence.ball_pos_history).shape,
            "ball_vel_history": np.asarray(evidence.ball_vel_history).shape,
            "tcp_speed_history": np.asarray(evidence.tcp_speed_history).shape,
            "tau_history": np.asarray(evidence.tau_history).shape,
            "history_includes_initial_state": (
                evidence.history_includes_initial_state
            ),
        }
        # 评价只读 run_metrics：原始早退字典不得被回填 mpc_done。
        calls["run_metrics_after_evaluation"] = dict(run_metrics)
        assert "mpc_done" not in run_metrics, f"评价不得回填 mpc_done：{run_metrics!r}"
        # 真实零步轨迹形状与 build_result 的零步分支一致。
        # 真实零步轨迹形状与 build_result 的零步分支一致；fake 结果用真实
        # V12EpisodeResult 承载，v2 writer 必须成功落盘（数组有限、闭包完整）。
        zero_step_trajectory = {
            "X": np.zeros((1, 2 * _NQ), dtype=np.float64),
            "U": np.zeros((0, _NU), dtype=np.float64),
            "ball_pos": np.zeros((1, 3), dtype=np.float64),
            "ball_vel": np.zeros((1, 3), dtype=np.float64),
            "time": np.zeros((1,), dtype=np.float64),
            "racket_pos": np.zeros((1, 3), dtype=np.float64),
        }
        return _fake_v12_result(
            config,
            evaluation=evaluation,
            evidence=evidence,
            trajectory=zero_step_trajectory,
            metrics=dict(run_metrics),
        )

    fake_run_v12_episode.calls = calls
    return _run_worker(
        campaign=worker_campaign,
        task=task,
        fake_run_v12_episode=fake_run_v12_episode,
    )


def test_worker_no_ball_early_exit_writes_structured_failed_completion(
    worker_no_ball_run: SimpleNamespace,
) -> None:
    """真实 no_ball 早退链路：worker 落盘结构化 failed completion，而非 error。"""
    run = worker_no_ball_run
    _assert_worker_ok(run)
    attempt_dir: Path = run.attempt_dir

    # 1) 真实 worker 成功路径的产物文件齐全（含输入验证与证据条目）。
    expected_names = {
        "completion.json",
        "input_validation.json",
        "evidence.json",
        "evidence.npz",
        "v12_episode",
        *(name for _, name in _IMAGE_PATH_KEYS),
    }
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
    config = run.calls["config"]
    assert config is not None, "worker 未使用真实解析后的配置"
    assert config.actuator_mode == task.mode
    assert Path(str(config.output_dir)).resolve() == run.attempt_dir.resolve()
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

    # 7b) 真实零步空历史：capture 原样给出空列表，writer 按字段角色规范化
    # 落盘，读回证据形状明确（U/tau→(0,nu)，X/ball 为初态帧，TCP 保持一维）。
    assert run.calls["evidence_shapes"] == {
        "x_history": (1, 2 * _NQ),
        "u_history": (0,),
        "ball_pos_history": (1, 3),
        "ball_vel_history": (1, 3),
        "tcp_speed_history": (0,),
        "tau_history": (0,),
        "history_includes_initial_state": True,
    }
    with np.load(attempt_dir / "evidence.npz", allow_pickle=False) as stored:
        assert stored["X"].shape == (1, 2 * _NQ)
        assert stored["U"].shape == (0, _NU)
        assert stored["tau"].shape == (0, _NU)
        assert stored["ball_pos"].shape == (1, 3)
        assert stored["ball_vel"].shape == (1, 3)
        assert stored["TCP"].shape == (0,)
    evidence_payload = _strict_load(attempt_dir / "evidence.json")
    assert evidence_payload["history_includes_initial_state"] is True
    assert evidence_payload["arrays_presence"]["U"] is True
    assert evidence_payload["arrays_presence"]["tau"] is True
    assert evidence_payload["arrays_presence"]["TCP"] is True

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

    # 11) 有限零步回合必须成功写 v2 产物（显式记录 written=True），且 JSON/NPZ
    #     与 completion artifact 清单闭合；v2 是独立于证据链的回合快照。
    assert completion["execution_metadata"]["v2_artifacts"] == {"written": True}
    v2_dir = attempt_dir / "v12_episode"
    v2_json_path = v2_dir / "v12_episode.json"
    v2_npz_path = v2_dir / "v12_episode.npz"
    v2_snapshot_path = v2_dir / "snapshot" / "manifest.json"
    for path in (v2_json_path, v2_npz_path, v2_snapshot_path):
        assert path.is_file(), f"v2 产物缺失：{path}"
    v2_payload = _strict_load(v2_json_path)
    assert v2_payload["schema"] == "v12_episode_v2"
    assert v2_payload["robot_id"] == "unitree_r1d"
    assert v2_payload["input_sha256"], "v2 payload 必须记录输入闭包摘要"
    with np.load(v2_npz_path, allow_pickle=False) as v2_arrays:
        assert v2_arrays["X"].shape == (1, 2 * _NQ)
        assert v2_arrays["U"].shape == (0, _NU)
        assert v2_arrays["ball_pos"].shape == (1, 3)
        assert v2_arrays["ball_vel"].shape == (1, 3)
        assert v2_arrays["time"].shape == (1,)
        assert v2_arrays["racket_pos"].shape == (1, 3)
    for key, relative in (
        ("v12_episode", "v12_episode/v12_episode.json"),
        ("v12_episode_npz", "v12_episode/v12_episode.npz"),
        ("v12_episode_snapshot", "v12_episode/snapshot/manifest.json"),
    ):
        entry = completion["artifacts"][key]
        path = attempt_dir / relative
        assert entry["path"] == relative
        assert entry["size"] == path.stat().st_size
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_worker_unreachable_episode_writes_kind_unreachable_evidence(
    tmp_path: Path,
) -> None:
    """真实 main 的不可达回合：写 ``kind=unreachable`` 专门证据，不伪造轨迹。

    覆盖 lead 审查发现的缺陷：``evaluate_unreachable`` 返回的评价字典没有
    ``kind`` 键，旧 ``_serialize_evidence`` 误判为“未返回证据”而退化成通用
    error completion。本用例走真实 worker ``main``（真实输入校验 + 原子
    ``input_validation.json``），只用 fake ``run_v12_episode`` 返回不可达结果，
    然后接真实 ``resolve_attempt_outcome`` + ``verify_attempt_evidence``，
    证明该回合在统一终态分类中是 ``kind=unreachable`` 的已知科学失败。
    """
    campaign = _materialize_worker_campaign(tmp_path)
    task: TaskSpec = campaign.tasks[0]

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: tuple[np.ndarray, np.ndarray],
        evaluation_protocol: Any,
        physics_override: Any,
    ) -> SimpleNamespace:
        # 真实不可达结果形状：固定失败字典 + 无数组证据 + 真实物理快照。
        return SimpleNamespace(
            evaluation=evaluate_unreachable(evaluation_protocol),
            evaluation_evidence=None,
            physics_snapshot=dict(_FAKE_PHYSICS_SNAPSHOT),
        )

    record = _run_worker(
        campaign=campaign,
        task=task,
        fake_run_v12_episode=fake_run_v12_episode,
    )
    _assert_worker_ok(record)
    attempt_dir: Path = record.attempt_dir

    # 1) 只写专门证据：不伪造 trajectory.npz / evidence.npz，physics 快照是真实的。
    written_names = {item.name for item in attempt_dir.iterdir()}
    expected_names = {
        "completion.json",
        "input_validation.json",
        "evidence.json",
        "evaluation.json",
        "physics_snapshot.json",
    }
    assert written_names == expected_names, (
        f"attempt 目录文件={sorted(written_names)}，期望={sorted(expected_names)}"
    )

    # 2) completion 是科学失败 failed（不是通用 error），且证据类型明确。
    completion = _strict_load(attempt_dir / "completion.json")
    assert completion["status"] == "failed"
    assert completion["failure_reason"] == "ball_unreachable"
    assert completion["artifacts"].keys() == {
        "evidence_json",
        "evaluation",
        "physics_snapshot",
    }
    assert completion["execution_metadata"]["evidence_kind"] == "unreachable"

    # 3) evidence.json 自身 kind=unreachable，并与 evaluation/physics 同源。
    evidence_payload = _strict_load(attempt_dir / "evidence.json")
    assert evidence_payload["kind"] == "unreachable"
    evaluation = _strict_load(attempt_dir / "evaluation.json")
    protocol = EvaluationProtocol.from_dict(task.evaluation_protocol)
    assert evaluation == evaluate_unreachable(protocol, reason="ball_unreachable")
    assert evidence_payload["evaluation"] == evaluation
    assert _strict_load(attempt_dir / "physics_snapshot.json") == _FAKE_PHYSICS_SNAPSHOT

    # 4) 正常退出 → 不可变 resolution → canonical 行是 known 的不可达失败。
    outcome = ProcessOutcome(
        exit_code=0,
        timed_out=False,
        wall_time_s=0.1,
        error=None,
        started_utc="2026-01-01T00:00:00Z",
        finished_utc="2026-01-01T00:00:01Z",
    )
    resolved = resolve_attempt_outcome(task, attempt_dir, outcome)
    assert resolved.status == "failed"
    row = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert row["kind"] == "unreachable"
    assert row["effective_status"] == "failed"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["success"] is False
    assert row["safe_complete_success"] is False
    assert row["failure_reason"] == "ball_unreachable"


# ---------------------------------------------------------------------------
# R1-C §4.2/§4.3：运行判定优先级、进程取消与 worker 产物完整性
# ---------------------------------------------------------------------------


def _build_p1_task(campaign: SimpleNamespace, task: TaskSpec) -> TaskSpec:
    """由 P0 任务派生同科学载荷的 P1 任务（case/argv/task_id 同步改写）。"""
    absolute_case = campaign.root / Path(task.inputs["case"])
    case_payload = json.loads(absolute_case.read_text(encoding="utf-8"))
    case_payload["phase"] = "P1"
    p1_case = campaign.root / "p1_case.json"
    p1_case.write_text(json.dumps(case_payload), encoding="utf-8")

    p1_payload = task.to_dict()
    p1_payload["phase"] = "P1"
    p1_payload["identity"] = {**p1_payload["identity"], "phase": "P1"}
    p1_payload["task_id"] = compute_task_id(p1_payload["identity"])
    p1_payload["argv"] = [
        argument.replace(task.task_id, p1_payload["task_id"])
        for argument in p1_payload["argv"]
    ]
    p1_payload["inputs"] = {
        **p1_payload["inputs"],
        "case": p1_case.relative_to(campaign.root).as_posix(),
    }
    return TaskSpec.from_dict(p1_payload)


def _write_synthetic_freeze(
    campaign: SimpleNamespace, task: TaskSpec
) -> Path:
    """用真实 gates 清单构建器合成 Q0 freeze（tmp_path 合成 fixture，非生产）。"""
    fixed = gates_module.build_fixed_input_manifest(
        campaign.config,
        repo_root=_REPO_ROOT,
        campaign_root=campaign.root,
    )
    candidate = gates_module.build_candidate_manifest(campaign.config)
    reports = campaign.root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fixed_path = reports / "fixed_input_manifest.json"
    candidate_path = reports / "candidate_manifest.json"
    summary_path = reports / "P0_summary.json"
    evidence_path = reports / "check_evidence.json"
    fixed_path.write_text(json.dumps(fixed), encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    summary_path.write_text(json.dumps({"summary": "synthetic"}), encoding="utf-8")
    evidence_path.write_text(json.dumps({"synthetic": True}), encoding="utf-8")

    evidence_sha = sha256_file(evidence_path)
    checks = {
        name: {
            "passed": True,
            "evidence": [{"path": evidence_path.name, "sha256": evidence_sha}],
        }
        for name in gates_module.FREEZE_CHECKS
    }
    tasks_path = Path(campaign.tasks_path)
    tasks_rel = tasks_path.relative_to(campaign.root)
    payload: dict[str, Any] = {
        "schema": gates_module.FREEZE_SCHEMA,
        "campaign_id": campaign.config.campaign_id,
        "status": "passed",
        "created_utc": "2026-11-22T00:00:00Z",
        "code_commit": "a" * 40,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "candidate_manifest_hash": sha256_payload(candidate),
        "input_manifest_hash": sha256_payload(fixed),
        "p0_tasks_sha256": sha256_file(tasks_path),
        "p0_summary_sha256": sha256_file(summary_path),
        "manifests": {
            "fixed_input_manifest": {
                "path": fixed_path.relative_to(campaign.root).as_posix(),
                "sha256": sha256_file(fixed_path),
            },
            "candidate_manifest": {
                "path": candidate_path.relative_to(campaign.root).as_posix(),
                "sha256": sha256_file(candidate_path),
            },
            "p0_tasks": {
                "path": tasks_rel.as_posix(),
                "sha256": sha256_file(tasks_path),
            },
            "p0_summary": {
                "path": summary_path.relative_to(campaign.root).as_posix(),
                "sha256": sha256_file(summary_path),
            },
        },
        "environment": gates_module.installed_environment(),
        "run_parameters": {"workers": 1, "timeout_s": 600.0},
        "checks": checks,
    }
    payload["record_sha256"] = gates_module._payload_digest(
        payload, field="record_sha256"
    )
    freeze_path = reports / "freeze.json"
    freeze_path.write_text(json.dumps(payload), encoding="utf-8")
    return freeze_path


def _run_task_attempt(
    campaign: SimpleNamespace,
    *,
    task: TaskSpec,
    attempt_dir: Path,
    fake_run_v12_episode: Any,
) -> int:
    """在指定 attempt 目录跑一次真实 worker ``main``（任务由 patch 注入）。"""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    original_load_task = worker_module.load_task
    original_run = worker_module.run_v12_episode
    worker_module.load_task = lambda *_args, **_kwargs: task
    worker_module.run_v12_episode = fake_run_v12_episode
    try:
        return worker_module.main(
            [
                "--tasks",
                str(campaign.tasks_path),
                "--task-id",
                task.task_id,
                "--attempt-dir",
                str(attempt_dir),
            ]
        )
    finally:
        worker_module.load_task = original_load_task
        worker_module.run_v12_episode = original_run



def _process_outcome(
    *,
    exit_code: int | None = 0,
    timed_out: bool = False,
    interrupted: bool = False,
    error: str | None = None,
) -> ProcessOutcome:
    """构造一次子进程执行结果（UTC 时间固定，确定性断言用）。"""
    return ProcessOutcome(
        exit_code=exit_code,
        timed_out=timed_out,
        wall_time_s=1.0,
        error=error,
        started_utc="2026-11-22T00:00:00Z",
        finished_utc="2026-11-22T00:00:01Z",
        interrupted=interrupted,
    )


def _attempt_dir(campaign: SimpleNamespace, name: str) -> tuple[TaskSpec, Path]:
    """在已物化 campaign 下创建指定 attempt 目录并返回 (task, 目录)。"""
    task = campaign.tasks[0]
    attempt_dir = campaign.root / "raw" / task.task_id / name
    attempt_dir.mkdir(parents=True, exist_ok=True)
    return task, attempt_dir


def _fake_success_episode() -> Any:
    """返回一个成功的 fake ``run_v12_episode``（与既有 worker_run 同源）。"""

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: tuple[np.ndarray, np.ndarray],
        evaluation_protocol: Any,
        physics_override: Any,
    ) -> SimpleNamespace:
        recovery = RecoveryOutcome(start_step=_N, end_step=_N, steps=0)
        evaluation, evidence = _fake_evaluation(
            protocol=evaluation_protocol,
            assembly=_fake_assembly(),
            run_metrics=dict(_RUN_METRICS),
            recovery=recovery,
        )
        # 真实 V12EpisodeResult：v2 writer 会因 X 含 NaN/Inf 拒绝物化，worker
        # 必须显式跳过 v2 而保留科学失败（trajectory.npz 仍保存原始非有限数组）。
        return _fake_v12_result(
            config,
            evaluation=evaluation,
            evidence=evidence,
            trajectory=dict(_TRAJECTORY_FIELDS),
            metrics=dict(_RUN_METRICS),
        )

    return fake_run_v12_episode


def test_resolve_corrupt_completion_without_input_is_invalid(
    tmp_path: Path,
) -> None:
    """无 input_validation + 坏 completion → invalid/artifact_integrity_error，非 unknown。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task, attempt_dir = _attempt_dir(campaign, "attempt-0001")
    (attempt_dir / "completion.json").write_text("{broken", encoding="utf-8")

    result = resolve_attempt_outcome(task, attempt_dir, _process_outcome())
    metadata = result.execution_metadata
    assert result.status == "interrupted"  # AttemptResult 无 invalid 状态，非终态承载
    assert metadata["effective_status"] == "invalid"
    assert metadata["validation_status"] == "invalid"
    assert metadata["error_kind"] == "artifact_integrity_error"

    resolution = read_attempt_resolution(attempt_dir)
    assert resolution is not None
    assert resolution["effective_status"] == "invalid"
    assert resolution["validation_status"] == "invalid"
    assert resolution["error_kind"] == "artifact_integrity_error"
    assert resolution["interrupted"] is False

    # 运行判定单次不可变：再次 resolve 复用既有记录，不覆盖为科学失败。
    again = resolve_attempt_outcome(task, attempt_dir, _process_outcome())
    assert again.execution_metadata == metadata


def test_resolve_interrupted_takes_precedence_over_exit_code(
    tmp_path: Path,
) -> None:
    """主动中断优先于非零退出码/缺 completion：interrupted 非终态。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task, attempt_dir = _attempt_dir(campaign, "attempt-0001")
    write_input_validation(task, attempt_dir, input_manifest_hash="a" * 64)

    result = resolve_attempt_outcome(
        task,
        attempt_dir,
        _process_outcome(exit_code=-15, interrupted=True, error="interrupted"),
    )
    assert result.status == "interrupted"
    resolution = read_attempt_resolution(attempt_dir)
    assert resolution is not None
    assert resolution["effective_status"] == "interrupted"
    assert resolution["validation_status"] == "validated"
    assert resolution["error_kind"] == "interrupted"
    assert resolution["interrupted"] is True


def test_resolve_timeout_and_nonzero_require_validated_input(tmp_path: Path) -> None:
    """timeout/非零退出：有 validated 输入才给 timeout/error，否则 unknown。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task, bare_dir = _attempt_dir(campaign, "attempt-0001")
    no_input = resolve_attempt_outcome(
        task, bare_dir, _process_outcome(exit_code=None, timed_out=True, error="timeout")
    )
    bare_resolution = read_attempt_resolution(bare_dir)
    assert bare_resolution is not None
    assert bare_resolution["effective_status"] == "unknown"
    assert bare_resolution["validation_status"] == "unknown"
    assert no_input.execution_metadata["validation_status"] == "unknown"

    task, timeout_dir = _attempt_dir(campaign, "attempt-0002")
    write_input_validation(task, timeout_dir, input_manifest_hash="b" * 64)
    timed_out = resolve_attempt_outcome(
        task, timeout_dir, _process_outcome(exit_code=None, timed_out=True, error="timeout")
    )
    assert timed_out.status == "timeout"
    timeout_resolution = read_attempt_resolution(timeout_dir)
    assert timeout_resolution is not None
    assert timeout_resolution["effective_status"] == "timeout"
    assert timeout_resolution["validation_status"] == "validated"
    assert timeout_resolution["error_kind"] == "timeout"

    task, nonzero_dir = _attempt_dir(campaign, "attempt-0003")
    nonzero = resolve_attempt_outcome(
        task, nonzero_dir, _process_outcome(exit_code=1, error="exit 1")
    )
    nonzero_resolution = read_attempt_resolution(nonzero_dir)
    assert nonzero_resolution is not None
    assert nonzero_resolution["effective_status"] == "unknown"
    assert nonzero.execution_metadata["validation_status"] == "unknown"


def test_resolve_prepare_early_stop_timeout_exit_nonzero_is_timeout(
    tmp_path: Path,
) -> None:
    """零步 prepare 软超时：worker 非零退出但调度层仍按 timeout 分类。

    MC-16/19 原验收同时要求“未形成合法轨迹 → 非零失败退出”与“调度层超时
    分类兼容”。worker 以 ``status="timeout"`` 写结构化 completion 后返回 1；
    resolver 不得仅凭退出码非零降级为 ``error`` + ``execution_error``，否则
    零步超时会被调度层误计为通用执行失败。
    """
    campaign = _materialize_worker_campaign(tmp_path)
    task: TaskSpec = campaign.tasks[0]

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: tuple[np.ndarray, np.ndarray],
        evaluation_protocol: Any,
        physics_override: Any,
    ) -> SimpleNamespace:
        # 真实 prepare 早退形状：零物理步、评价被跳过、未形成合法轨迹。
        return SimpleNamespace(
            metrics={
                "status": "error",
                "total_steps": 0,
                "safe_steps": 0,
                "execution_outcome": "timed_out",
                "execution_stop_reason": "wall_timeout",
                "failure_reason": "wall_timeout",
                "post_hit_skipped_reason": "timeout",
                "timed_out": True,
                "evaluation_skipped_reason": "wall_timeout",
                "safety_stop_count": 0,
            }
        )

    record = _run_worker(
        campaign=campaign,
        task=task,
        fake_run_v12_episode=fake_run_v12_episode,
    )
    assert record.returncode == 1, "prepare 早退未形成合法轨迹必须非零退出"

    completion = _strict_load(record.attempt_dir / "completion.json")
    assert completion["status"] == "timeout"
    assert completion["metrics"]["timed_out"] is True
    assert completion["metrics"]["evaluation_skipped_reason"] == "wall_timeout"
    assert completion["execution_metadata"]["error_stage"] == "prepare_early_stop"

    resolved = resolve_attempt_outcome(
        task, record.attempt_dir, _process_outcome(exit_code=1)
    )
    resolution = read_attempt_resolution(record.attempt_dir)
    assert resolution is not None
    assert resolution["effective_status"] == "timeout"
    assert resolution["validation_status"] == "validated"
    assert resolution["error_kind"] == "timeout"
    # 非零退出码仍作为事实保留，不被分类改写。
    assert resolution["exit_code"] == 1
    assert resolution["timed_out"] is False
    assert resolved.status == "timeout"


def _real_prepare_early_stop_result(
    cause: str, *, safety_evidence: Any = None
) -> Any:
    """用真实 ``build_early_stop_result`` 构造 prepare 早退回合结果。

    与 ``worker-boundary-probe.py`` 一致：结果不是手写 metrics，而是由结果层
    真实归一（``_inject_execution_status`` + ``_resolve_failure_reason``），
    使「安全×超时」下 ``execution_outcome="failed"`` 与 ``timed_out=True`` 同现。
    """
    import test_results_status_propagation as result_helpers

    from src.sim.episode.results import build_early_stop_result

    prep = result_helpers._make_early_stop_prep()
    return build_early_stop_result(
        prep,
        cause=cause,
        safety_evidence=safety_evidence,
        evaluation_skipped_reason=(
            "wall_timeout" if cause == "timed_out" else "cancelled"
        ),
    )


def _assert_no_complete_artifacts(attempt_dir: Path) -> None:
    """prepare 早退 attempt 不得写任何可回放/可核验完整产物。"""
    for name in (
        "trajectory.npz",
        "v12_episode",
        "evaluation.json",
        "physics_snapshot.json",
        "evidence.json",
    ):
        assert not (attempt_dir / name).exists(), f"早退不得写 {name}"


def _resolve_real_early_stop(
    tmp_path: Path,
    cause: str,
    *,
    safety_evidence: Any = None,
) -> tuple[SimpleNamespace, dict[str, Any], dict[str, Any], Any]:
    """跑真实 worker 早退链路并交由真实 resolver 判定，返回现场四元组。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task: TaskSpec = campaign.tasks[0]
    result = _real_prepare_early_stop_result(
        cause, safety_evidence=safety_evidence
    )
    record = _run_worker(
        campaign=campaign,
        task=task,
        fake_run_v12_episode=lambda *_args, **_kwargs: result,
    )
    completion = _strict_load(record.attempt_dir / "completion.json")
    resolved = resolve_attempt_outcome(
        task, record.attempt_dir, _process_outcome(exit_code=record.returncode)
    )
    resolution = read_attempt_resolution(record.attempt_dir)
    assert resolution is not None
    return record, completion, resolution, resolved


def test_real_prepare_early_stop_timeout_resolves_timeout(tmp_path: Path) -> None:
    """真实单超时早退：completion=timeout 且调度层仍判 timeout。"""
    record, completion, resolution, resolved = _resolve_real_early_stop(
        tmp_path, "timed_out"
    )

    assert record.returncode == 1, "prepare 早退未形成合法轨迹必须非零退出"
    assert completion["status"] == "timeout"
    assert completion["failure_reason"] == "wall_timeout"
    assert completion["metrics"]["timed_out"] is True
    assert completion["metrics"]["execution_outcome"] == "timed_out"
    assert completion["execution_metadata"]["error_kind"] == "execution_error"
    assert completion["execution_metadata"]["error_stage"] == "prepare_early_stop"
    assert completion["artifacts"] == {}

    assert resolution["effective_status"] == "timeout"
    assert resolution["validation_status"] == "validated"
    assert resolution["error_kind"] == "timeout"
    assert resolution["reason"] == "wall_timeout"
    assert resolution["exit_code"] == 1
    assert resolved.status == "timeout"
    _assert_no_complete_artifacts(record.attempt_dir)


def test_real_prepare_early_stop_safety_and_timeout_keeps_both_facts(
    tmp_path: Path,
) -> None:
    """真实安全×超时早退：超时分类成立，安全原因/证据与产物边界都不丢。

    这是 C1-02 的核心回归：结果层在「初始即禁止接触」时把
    ``execution_outcome`` 归一为 ``failed``（安全优先），但 worker 必须按
    独立超时事实写 ``completion.status="timeout"``，否则非零退出后 resolver
    会把该 attempt 误判成 ``error``/``execution_error``（探针
    ``safety_and_timeout`` 的既有缺陷）。
    """
    import test_results_status_propagation as result_helpers

    safety_evidence = result_helpers._applicable_safety_evidence(
        observed_forbidden_contact_steps=0,
        initial_forbidden_contact=True,
        physical_step=0,
    )
    record, completion, resolution, resolved = _resolve_real_early_stop(
        tmp_path, "timed_out", safety_evidence=safety_evidence
    )

    assert record.returncode == 1
    assert completion["status"] == "timeout"
    assert completion["failure_reason"] == "observed_forbidden_contact"
    metrics = completion["metrics"]
    assert metrics["timed_out"] is True
    assert metrics["execution_outcome"] == "failed"
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["evaluation_skipped_reason"] == "wall_timeout"
    assert metrics["safety_stop_count"] == 1
    assert metrics["safety_evidence"]["safety_stop_count"] == 1
    assert metrics["safe_complete_success"] is False
    assert completion["artifacts"] == {}

    assert resolution["effective_status"] == "timeout"
    assert resolution["validation_status"] == "validated"
    assert resolution["error_kind"] == "timeout"
    assert resolution["reason"] == "observed_forbidden_contact"
    assert resolution["exit_code"] == 1
    assert resolved.status == "timeout"
    # resolver 结果的 metrics 直接来自 completion，安全诊断事实不能丢。
    assert resolved.metrics["safety_stop_count"] == 1
    assert resolved.metrics["safety_evidence"]["safety_stop_count"] == 1
    _assert_no_complete_artifacts(record.attempt_dir)


def test_real_prepare_early_stop_cancelled_stays_error(tmp_path: Path) -> None:
    """真实取消早退：status=failed，resolver 仍判 error/execution_error。

    防止修复把「非超时失败」也一并改写成 timeout 分类。
    """
    record, completion, resolution, resolved = _resolve_real_early_stop(
        tmp_path, "cancelled"
    )

    assert record.returncode == 1
    assert completion["status"] == "failed"
    assert completion["failure_reason"] == "cancelled"
    assert completion["metrics"]["cancelled"] is True
    assert completion["metrics"]["execution_outcome"] == "cancelled"
    assert completion["metrics"].get("timed_out") is not True
    assert completion["execution_metadata"]["error_kind"] == "execution_error"
    assert completion["artifacts"] == {}

    assert resolution["effective_status"] == "error"
    assert resolution["validation_status"] == "validated"
    assert resolution["error_kind"] == "execution_error"
    assert resolution["reason"] == "子进程退出码 1"
    assert resolved.status == "error"
    _assert_no_complete_artifacts(record.attempt_dir)


def test_worker_writer_failure_marks_artifact_integrity(tmp_path: Path) -> None:
    """fake 成功回合后 writer OSError → error completion + invalid/artifact_integrity。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task = campaign.tasks[0]

    def failing_serialize(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("artifact disk write failed")

    original = worker_module._serialize_evidence
    worker_module._serialize_evidence = failing_serialize
    try:
        run = _run_worker(
            campaign=campaign,
            task=task,
            fake_run_v12_episode=_fake_success_episode(),
        )
    finally:
        worker_module._serialize_evidence = original

    assert run.returncode == 1
    completion = _strict_load(run.attempt_dir / "completion.json")
    assert completion["status"] == "error"
    metadata = completion["execution_metadata"]
    assert metadata["error_kind"] == "artifact_integrity_error"
    assert metadata["error_stage"] == "serialize_evidence"
    assert completion["artifacts"] == {}
    # 输入校验记录已落盘（半成品保留），不是整个目录被清理。
    assert (run.attempt_dir / "input_validation.json").is_file()

    result = resolve_attempt_outcome(task, run.attempt_dir, _process_outcome(exit_code=1))
    assert result.execution_metadata["validation_status"] == "invalid"
    assert result.execution_metadata["effective_status"] == "invalid"
    assert result.execution_metadata["error_kind"] == "artifact_integrity_error"
    resolution = read_attempt_resolution(run.attempt_dir)
    assert resolution is not None
    assert resolution["effective_status"] == "invalid"

    row = verify_attempt_evidence(task, run.attempt_dir / "completion.json")
    assert row["status"] == "invalid"
    assert row["validation_status"] == "invalid"
    assert row["error_kind"] == "artifact_integrity_error"
    assert row["success"] is False


def test_worker_partial_artifacts_then_failure_is_invalid(tmp_path: Path) -> None:
    """部分文件落盘后异常同样 invalid/artifact_integrity_error，且保留半成品。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task = campaign.tasks[0]

    def failing_trajectory(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("trajectory write failed")

    original = worker_module._write_trajectory
    worker_module._write_trajectory = failing_trajectory
    try:
        run = _run_worker(
            campaign=campaign,
            task=task,
            fake_run_v12_episode=_fake_success_episode(),
        )
    finally:
        worker_module._write_trajectory = original

    assert run.returncode == 1
    completion = _strict_load(run.attempt_dir / "completion.json")
    assert completion["status"] == "error"
    assert completion["execution_metadata"]["error_kind"] == "artifact_integrity_error"
    assert completion["execution_metadata"]["error_stage"] == "trajectory"
    assert completion["artifacts"] == {}
    # 已写出的半成品（input_validation/evaluation/evidence）必须保留。
    assert (run.attempt_dir / "input_validation.json").is_file()
    assert (run.attempt_dir / "evaluation.json").is_file()
    assert (run.attempt_dir / "evidence.json").is_file()
    assert (run.attempt_dir / "evidence.npz").is_file()
    assert not (run.attempt_dir / "trajectory.npz").exists()

    result = resolve_attempt_outcome(task, run.attempt_dir, _process_outcome(exit_code=1))
    assert result.execution_metadata["validation_status"] == "invalid"
    assert result.execution_metadata["error_kind"] == "artifact_integrity_error"


def test_worker_episode_exception_is_validated_execution_error(tmp_path: Path) -> None:
    """真正 run_v12_episode 抛异常 → 合法 validated execution_error（不是 invalid）。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task = campaign.tasks[0]

    def failing_run(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("episode exploded")

    run = _run_worker(
        campaign=campaign,
        task=task,
        fake_run_v12_episode=failing_run,
    )
    assert run.returncode == 1
    completion = _strict_load(run.attempt_dir / "completion.json")
    assert completion["status"] == "error"
    assert completion["execution_metadata"]["error_kind"] == "execution_error"
    assert completion["execution_metadata"]["error_stage"] == "run_v12_episode"
    assert completion["artifacts"] == {}

    result = resolve_attempt_outcome(task, run.attempt_dir, _process_outcome(exit_code=1))
    assert result.status == "error"
    assert result.execution_metadata["validation_status"] == "validated"
    assert result.execution_metadata["effective_status"] == "error"
    assert result.execution_metadata["error_kind"] == "execution_error"
    resolution = read_attempt_resolution(run.attempt_dir)
    assert resolution is not None
    assert resolution["validation_status"] == "validated"
    assert resolution["effective_status"] == "error"

    row = verify_attempt_evidence(task, run.attempt_dir / "completion.json")
    assert row["status"] == "error"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "unknown"


def test_worker_input_validation_failure_is_input_integrity_error(tmp_path: Path) -> None:
    """执行前校验失败 → validated=False 隔离记录 + invalid/input_integrity_error。"""
    campaign = _materialize_worker_campaign(tmp_path)
    task = campaign.tasks[0]

    def failing_validate(*_args: Any, **_kwargs: Any) -> Any:
        raise worker_module.InputValidationError("输入清单漂移")

    original = worker_module._validate_and_prepare
    worker_module._validate_and_prepare = failing_validate
    try:
        run = _run_worker(
            campaign=campaign,
            task=task,
            fake_run_v12_episode=_fake_success_episode(),
        )
    finally:
        worker_module._validate_and_prepare = original

    assert run.returncode == 2
    record = read_input_validation(run.attempt_dir)
    assert record is not None
    assert record["validated"] is False
    assert "输入清单漂移" in record["failure_reason"]
    assert not (run.attempt_dir / "completion.json").exists()
    assert not (run.attempt_dir / "evidence.json").exists()

    result = resolve_attempt_outcome(task, run.attempt_dir, _process_outcome(exit_code=2))
    assert result.execution_metadata["validation_status"] == "invalid"
    assert result.execution_metadata["effective_status"] == "invalid"
    assert result.execution_metadata["error_kind"] == "input_integrity_error"

    row = verify_attempt_evidence(task, run.attempt_dir / "completion.json")
    assert row["status"] == "invalid"
    assert row["validation_status"] == "invalid"
    assert row["error_kind"] == "input_integrity_error"
    assert row["success"] is False


def test_worker_p1_without_freeze_is_input_integrity_error(tmp_path: Path) -> None:
    """P1 缺失 freeze 清单 → 拒绝执行并写 validated=False（input_integrity_error）。"""
    campaign = _materialize_worker_campaign(tmp_path)
    p1_task = _build_p1_task(campaign, campaign.tasks[0])
    attempt_dir = campaign.root / "raw" / p1_task.task_id / "attempt-0001"
    returncode = _run_task_attempt(
        campaign,
        task=p1_task,
        attempt_dir=attempt_dir,
        fake_run_v12_episode=_fake_success_episode(),
    )

    assert returncode == 2
    record = read_input_validation(attempt_dir)
    assert record is not None
    assert record["validated"] is False
    assert "冻结清单" in record["failure_reason"]
    result = resolve_attempt_outcome(p1_task, attempt_dir, _process_outcome(exit_code=2))
    assert result.execution_metadata["error_kind"] == "input_integrity_error"


def test_worker_freeze_rejects_input_drift(tmp_path: Path) -> None:
    """真实 gates 合成 freeze：首次通过后篡改输入文件 → 第二次 attempt 拒绝执行。"""
    campaign = _materialize_worker_campaign(tmp_path)
    p1_task = _build_p1_task(campaign, campaign.tasks[0])
    _write_synthetic_freeze(campaign, p1_task)

    first_dir = campaign.root / "raw" / p1_task.task_id / "attempt-0001"
    first_returncode = _run_task_attempt(
        campaign,
        task=p1_task,
        attempt_dir=first_dir,
        fake_run_v12_episode=_fake_success_episode(),
    )
    assert first_returncode == 0
    first_validation = read_input_validation(first_dir)
    assert first_validation is not None
    assert first_validation["validated"] is True
    assert first_validation["source"] == "freeze_manifest"

    # 篡改执行清单直接比对的输入文件：protocol.json（role evaluation →
    # 冻结 campaign_files protocol），追加空白只改摘要不改语义。
    protocol_path = campaign.root / p1_task.inputs["evaluation"]
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    second_dir = campaign.root / "raw" / p1_task.task_id / "attempt-0002"
    second_returncode = _run_task_attempt(
        campaign,
        task=p1_task,
        attempt_dir=second_dir,
        fake_run_v12_episode=_fake_success_episode(),
    )
    assert second_returncode == 2
    record = read_input_validation(second_dir)
    assert record is not None
    assert record["validated"] is False
    assert "freeze 清单校验失败" in record["failure_reason"]

    result = resolve_attempt_outcome(
        p1_task, second_dir, _process_outcome(exit_code=2)
    )
    assert result.execution_metadata["validation_status"] == "invalid"
    assert result.execution_metadata["error_kind"] == "input_integrity_error"


def test_process_registry_cancel_interrupts_subprocess(tmp_path: Path) -> None:
    """cancel_event → interrupted outcome + process.json 收尾（不留 running marker）。"""
    registry = ProcessRegistry()
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    timer = threading.Timer(0.3, registry.cancel)
    timer.start()
    try:
        outcome = run_episode_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_s=30.0,
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            registry=registry,
            attempt_dir=attempt_dir,
        )
    finally:
        timer.cancel()

    assert outcome.interrupted is True
    assert outcome.timed_out is False
    assert outcome.error == "interrupted"
    assert registry.cancelled is True

    record = _strict_load(attempt_dir / "process.json")
    assert record["state"] == "finished"
    assert record["interrupted"] is True
