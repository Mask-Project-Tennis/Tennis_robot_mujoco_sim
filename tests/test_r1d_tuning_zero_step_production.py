"""RV1-SP06：零执行步证据的真实生产链闭合测试（首步安全拒绝 / no_ball）。

背景（E01/P1）：生产侧 ``SimComponent`` 在零执行步时没有任何
``U_history``/``tau_history`` 帧，证据捕获原样借用空列表，序列化时列宽
不可判定。合同要求写入端按 nq/nu/字段角色把合法一维空历史规范化为明确的
二维存储，而不是放宽校验；读回/复评/completion/提取必须闭合，且原始
``U_history=[]``/``tau_history=[]`` 不得在测试 fixture 中被手工 reshape。

本模块用受控的外部感知/执行替身驱动**真实** ``EpisodeRunner``，再用真实
``run_recovery_hold`` → ``capture_evaluation_evidence`` → ``evaluate_evidence``
生成证据与评价，最后经真实 worker ``main`` 落盘（真实输入校验、真实
``write_evaluation_evidence``、真实 completion）。两个场景分别是：

* ``unsafe``：首步安全滤波拒绝，``stop_reason="unsafe"``、``unsafe=True``；
* ``no_ball``：初始球不可用，真实 ``EpisodeRunner`` 的 no_ball 早退字典。

全程不运行任何真实 MuJoCo 回合，也不 mock 证据写出器/原子写/completion。
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import _run_r1d_tuning_episode as worker_module
from scripts.exp.r1d_tuning_cases import materialize_campaign
from scripts.exp.r1d_tuning_evidence import (
    EVIDENCE_NPZ_ARTIFACT,
    EVIDENCE_NPZ_NAME,
    EvidenceIdentityError,
    EvidenceIntegrityError,
    read_evaluation_evidence,
    verify_attempt_evidence,
    write_attempt_resolution,
)
from scripts.exp.r1d_tuning_schema import (
    EvaluationProtocol,
    TaskSpec,
    load_campaign,
    read_tasks,
    sha256_file,
)
from src.ilqt.episode_runner import EpisodeRunner
from src.perception.types import BallEstimate
from src.sim.episode.assessment.evidence import capture_evaluation_evidence
from src.sim.episode.assessment.scoring import evaluate_evidence
from src.sim.episode.evaluation import RecoveryOutcome, run_recovery_hold
from src.sim.episode.types import V12EpisodeResult

#: 与真实 R1D 单侧执行模型一致的维数（仅作为受控替身尺寸）。
_NQ = 7
_NU = 7
_DT = 0.005

_CONFIG_PATH = REPO_ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml"
_FAKE_CODE_IDENTITY: dict[str, Any] = {"schema": "test", "files": {}}

#: worker 评价回合必须落盘的顶层文件（R5 v2 writer 另写 v12_episode/ 目录）。
_ATTEMPT_REQUIRED_FILES = frozenset(
    {
        "completion.json",
        "input_validation.json",
        "evidence.json",
        "evidence.npz",
        "trajectory.npz",
        "evaluation.json",
        "physics_snapshot.json",
    }
)
#: 顶层允许出现的全部条目（目录 = R5 的 v2 回合产物）。
_ATTEMPT_ALLOWED_ENTRIES = _ATTEMPT_REQUIRED_FILES | {"v12_episode"}

#: 受控替身“真实物理快照”的替代：JSON 原生结构，只用于证明真实落盘。
_FAKE_PHYSICS_SNAPSHOT: dict[str, Any] = {
    "schema": "r1d_tuning_physics_v1",
    "condition": {"condition_id": "nominal", "restitution": None},
    "nominal_restitution": 0.75,
    "applied_restitution": 0.75,
    "execution": {"dof_damping": [0.1] * _NQ},
    "planning": {"dof_damping": [0.1] * _NQ},
}


# ---------------------------------------------------------------------------
# 严格 JSON 与 campaign 物化
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    """严格 JSON 解析：遇到 NaN/Infinity 字面量立即失败。"""
    raise AssertionError(f"JSON 出现非标准常量：{token}")


def _strict_load(path: Path) -> Any:
    """严格解析 JSON 文件（拒绝 NaN/Infinity 字面量）。"""
    return json.loads(
        path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )


@pytest.fixture(scope="module")
def production_campaign(
    tmp_path_factory: pytest.TempPathFactory,
) -> SimpleNamespace:
    """模块级物化一次真实 P0 campaign（固定测试 code identity，隔离 root）。"""
    config = load_campaign(_CONFIG_PATH)
    local = dataclasses.replace(
        config,
        code_identity=dict(_FAKE_CODE_IDENTITY),
        paths={**config.paths, "root": str(tmp_path_factory.mktemp("prod") / "campaigns")},
    )
    materialized = materialize_campaign(local, "P0")
    tasks_path = Path(materialized["tasks_path"])
    tasks = read_tasks(tasks_path)
    assert tasks, "P0 物化未生成任务"
    return SimpleNamespace(
        root=Path(materialized["root"]),
        tasks=tasks,
        tasks_path=tasks_path,
        config=local,
    )


# ---------------------------------------------------------------------------
# 受控替身：真实 EpisodeRunner + 零执行步
# ---------------------------------------------------------------------------


class _NoBallMpc:
    """no_ball 早退时不得启动/步进 MPC 的替身。"""

    def __init__(self) -> None:
        self.done = False
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0

    def start(self, *args: Any, **kwargs: Any) -> None:
        """记录并拒绝启动。"""
        self.start_calls += 1
        raise AssertionError("no_ball 早退不得调用 mpc.start")

    def step(self, *args: Any, **kwargs: Any) -> Any:
        """记录并拒绝规划。"""
        self.step_calls += 1
        raise AssertionError("no_ball 早退不得调用 mpc.step")

    def stop(self) -> None:
        """记录清理调用。"""
        self.stop_calls += 1


class _NoBallPerception:
    """初始球不可用的感知替身。"""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        """记录 reset。"""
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
    """no_ball 早退时只允许读取初始臂状态的执行器替身。"""

    def __init__(self) -> None:
        self.arm_state_calls = 0
        self.execute_calls = 0
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)

    def get_arm_state(self) -> np.ndarray:
        """返回真实维数的零位形（7 关节位置 + 速度）。"""
        self.arm_state_calls += 1
        return np.zeros(2 * _NQ, dtype=np.float64)

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """记录并拒绝执行。"""
        self.execute_calls += 1
        raise AssertionError("no_ball 早退不得调用 executor.execute")


class _NoBallSafety:
    """no_ball 早退时不得调用安全滤波的替身。"""

    def __init__(self) -> None:
        self.filter_calls = 0

    def filter(self, *args: Any, **kwargs: Any) -> Any:
        """记录并拒绝滤波。"""
        self.filter_calls += 1
        raise AssertionError("no_ball 早退不得调用 safety.filter")


class _UnsafeMpc:
    """首步规划正常、随后被安全滤波拒绝的 MPC 替身。"""

    def __init__(self) -> None:
        self.done = False
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0

    def start(self, ball_pos: Any, ball_vel: Any, arm_state: Any, *, ball_estimate: object | None = None) -> None:
        """记录启动，不推进内部状态。"""
        self.start_calls += 1

    def step(self, ball_pos: Any, ball_vel: Any, arm_state: Any, *, ball_estimate: object | None = None) -> Any:
        """返回零控制，供安全滤波拒绝。"""
        self.step_calls += 1
        return SimpleNamespace(u_cmd=np.zeros(_NU, dtype=np.float64))

    def stop(self) -> None:
        """记录清理调用。"""
        self.stop_calls += 1


class _BallPerception:
    """始终提供固定球状态的感知替身（球可用，因此会进入主循环）。"""

    def __init__(self) -> None:
        self.reset_calls = 0
        self.ball_calls = 0

    def reset(self) -> None:
        """记录 reset。"""
        self.reset_calls += 1

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """返回固定位置/速度（零执行步时不会被物理推进）。"""
        self.ball_calls += 1
        return (
            np.array([0.4, -2.2, 1.1], dtype=np.float64),
            np.array([0.0, 6.5, 1.4], dtype=np.float64),
        )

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


class _UnsafeExecutor:
    """首步被拒绝时只允许读取臂状态的执行器替身。"""

    def __init__(self) -> None:
        self.arm_state_calls = 0
        self.execute_calls = 0
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)

    def get_arm_state(self) -> np.ndarray:
        """返回真实维数的零位形。"""
        self.arm_state_calls += 1
        return np.zeros(2 * _NQ, dtype=np.float64)

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """记录并拒绝执行（首步不安全不得执行）。"""
        self.execute_calls += 1
        raise AssertionError("首步安全拒绝不得调用 executor.execute")


class _UnsafeSafety:
    """首步返回不安全的真实安全滤波替身。"""

    def __init__(self) -> None:
        self.filter_calls = 0

    def filter(self, u_cmd: Any, arm_state: Any) -> tuple[np.ndarray, bool]:
        """记录调用并明确拒绝控制。"""
        self.filter_calls += 1
        return np.zeros(_NU, dtype=np.float64), False


# ---------------------------------------------------------------------------
# 生产零执行步装配快照（与真实 assembly 的零步语义一致）
# ---------------------------------------------------------------------------


def _zero_step_assembly() -> SimpleNamespace:
    """构造评价入口读取的零执行步装配快照。

    真实装配在 ``SimComponent`` 未执行时：X/球历史各含一帧初态且
    ``history_includes_initial_state=True``，U/tau/TCP 为空列表。这里保持同一
    语义，不补任何执行步或伪造数值。
    """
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
    return SimpleNamespace(
        sim_component=sim_component,
        safety=SimpleNamespace(last_stop_reason=None),
        mpc=SimpleNamespace(ball_unreachable=False),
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
        dt=_DT,
        is_position_mode=True,
        bundle=SimpleNamespace(hold_kp=None, hold_kd=None),
    )


def _zero_step_evaluation(
    *,
    protocol: EvaluationProtocol,
    run_metrics: dict[str, Any],
    recovery: RecoveryOutcome,
) -> tuple[dict[str, Any], Any]:
    """真实 capture → score 生成零执行步证据与评价（同源）。"""
    evidence = capture_evaluation_evidence(
        prep=_fake_prep(),
        assembly=_zero_step_assembly(),
        run_metrics=dict(run_metrics),
        recovery=recovery,
        wall_time_s=0.1,
    )
    evaluation = evaluate_evidence(evidence, protocol)
    return dict(evaluation), evidence


def _zero_step_trajectory() -> dict[str, np.ndarray]:
    """与 ``build_result`` 零步分支一致的轨迹数组（不另造形状）。"""
    return {
        "X": np.zeros((1, 2 * _NQ), dtype=np.float64),
        "U": np.zeros((0, _NU), dtype=np.float64),
        "ball_pos": np.zeros((1, 3), dtype=np.float64),
        "ball_vel": np.zeros((1, 3), dtype=np.float64),
        "time": np.zeros((1,), dtype=np.float64),
        "racket_pos": np.zeros((1, 3), dtype=np.float64),
    }


def _v12_episode_result(
    config: Any,
    *,
    evaluation: dict[str, Any],
    evidence: Any,
    run_metrics: dict[str, Any],
) -> V12EpisodeResult:
    """构造真实 ``V12EpisodeResult``（零执行步数组，fake episode 边界）。

    worker 的 ``_write_v12_episode_artifacts`` 只接受该真实类型；除零步轨迹
    数组、评价结果与受控物理快照外不伪造任何回合内容。
    """
    trajectory = _zero_step_trajectory()
    metrics = dict(run_metrics)
    metrics.setdefault("wall_time_s", 0.1)
    metrics["failure_reason"] = evaluation.get("failure_reason")
    joint_names = tuple(f"joint_{index + 1}" for index in range(_NU))
    return V12EpisodeResult(
        config=config,
        robot_id=str(config.robot_id),
        mode=str(config.actuator_mode),
        joint_names=joint_names,
        dt=float(config.dt),
        racket_id=None,
        X=trajectory["X"],
        U=trajectory["U"],
        ball_pos=trajectory["ball_pos"],
        ball_vel=trajectory["ball_vel"],
        time=trajectory["time"],
        racket_pos=trajectory["racket_pos"],
        hit_type="miss",
        hit_step=-1,
        active_contact=False,
        passive_contact=False,
        v_ee_at_hit=None,
        p_ee_at_hit=None,
        ball_pos_at_hit=None,
        ball_out_speed=None,
        ball_out_vy=None,
        metrics=metrics,
        evaluation=evaluation,
        physics_snapshot=dict(_FAKE_PHYSICS_SNAPSHOT),
        evaluation_evidence=evidence,
    )


def _with_dependency_manifest(result: V12EpisodeResult) -> V12EpisodeResult:
    """为 fake episode 边界补真实模型依赖闭包（与真实装配同源推导）。

    真实 ``run_v12_episode`` 从装配 bundle 记录闭包；测试绕过装配，因此用
    artifacts 层真实的推导函数从同一解析配置重建清单，不伪造条目、也不放宽
    R1D 结果“必须有装配依赖清单”的硬校验。
    """
    from src.sim.artifacts.dependencies import _derive_dependency_entries
    from src.sim.artifacts.serialization import build_episode_payload

    payload = build_episode_payload(result)
    entries, missing = _derive_dependency_entries(payload)
    assert not missing, f"依赖闭包存在无法解析的引用：{missing}"
    return dataclasses.replace(result, model_dependency_manifest=entries)


def _attempt_identity(attempt_name: str, task: TaskSpec) -> dict[str, str]:
    """由 TaskSpec 构造证据身份六键（读回路径需要）。"""
    return {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": attempt_name,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": str(task.task_payload_sha256),
    }


def _run_worker(
    *,
    campaign: SimpleNamespace,
    task: TaskSpec,
    fake_run_v12_episode: Any,
) -> SimpleNamespace:
    """以真实 worker ``main`` 跑一次指定任务，返回 attempt 现场与调用观测。"""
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


def _fake_run_no_ball(protocol: EvaluationProtocol) -> tuple[dict, Any, dict]:
    """真实 ``EpisodeRunner`` 的 no_ball 早退 → 真实恢复门禁 → 真实 capture/score。"""
    calls: dict[str, Any] = {}
    mpc = _NoBallMpc()
    perception = _NoBallPerception()
    executor = _NoBallExecutor()
    safety = _NoBallSafety()
    runner = EpisodeRunner(
        mpc=mpc, perception=perception, safety=safety, executor=executor
    )
    run_metrics = runner.run(max_steps=protocol.total_steps)
    calls["run_metrics"] = dict(run_metrics)
    calls["mpc_calls"] = (mpc.start_calls, mpc.step_calls, mpc.stop_calls)
    calls["executor_calls"] = (executor.arm_state_calls, executor.execute_calls)
    calls["perception_reset_calls"] = perception.reset_calls
    calls["safety_filter_calls"] = safety.filter_calls
    assert "mpc_done" not in run_metrics, (
        f"真实 no_ball 早退字典意外含 mpc_done：{run_metrics!r}"
    )
    recovery = run_recovery_hold(
        prep=_fake_prep(),
        assembly=_zero_step_assembly(),
        protocol=protocol,
        run_metrics=run_metrics,
    )
    assert recovery.failed is True
    assert recovery.failure_reason == "main_stop_no_ball"
    calls["recovery"] = recovery.to_dict()
    evaluation, evidence = _zero_step_evaluation(
        protocol=protocol, run_metrics=run_metrics, recovery=recovery
    )
    calls["evidence_shapes"] = {
        "x_history": np.asarray(evidence.x_history).shape,
        "u_history": np.asarray(evidence.u_history).shape,
        "ball_pos_history": np.asarray(evidence.ball_pos_history).shape,
        "ball_vel_history": np.asarray(evidence.ball_vel_history).shape,
        "tcp_speed_history": np.asarray(evidence.tcp_speed_history).shape,
        "tau_history": np.asarray(evidence.tau_history).shape,
        "history_includes_initial_state": evidence.history_includes_initial_state,
    }
    return evaluation, evidence, calls


def _fake_run_unsafe(protocol: EvaluationProtocol) -> tuple[dict, Any, dict]:
    """真实 ``EpisodeRunner`` 首步安全拒绝 → 真实恢复门禁 → 真实 capture/score。"""
    calls: dict[str, Any] = {}
    mpc = _UnsafeMpc()
    perception = _BallPerception()
    executor = _UnsafeExecutor()
    safety = _UnsafeSafety()
    runner = EpisodeRunner(
        mpc=mpc, perception=perception, safety=safety, executor=executor
    )
    run_metrics = runner.run(max_steps=protocol.total_steps)
    calls["run_metrics"] = dict(run_metrics)
    calls["mpc_calls"] = (mpc.start_calls, mpc.step_calls, mpc.stop_calls)
    calls["executor_calls"] = (executor.arm_state_calls, executor.execute_calls)
    calls["perception_reset_calls"] = perception.reset_calls
    calls["safety_filter_calls"] = safety.filter_calls
    assert run_metrics["stop_reason"] == "unsafe"
    assert run_metrics["unsafe"] is True
    assert run_metrics["total_steps"] == 0
    assert run_metrics["safe_steps"] == 0
    recovery = run_recovery_hold(
        prep=_fake_prep(),
        assembly=_zero_step_assembly(),
        protocol=protocol,
        run_metrics=run_metrics,
    )
    assert recovery.failed is True
    assert recovery.failure_reason == "main_stop_unsafe"
    calls["recovery"] = recovery.to_dict()
    evaluation, evidence = _zero_step_evaluation(
        protocol=protocol, run_metrics=run_metrics, recovery=recovery
    )
    calls["evidence_shapes"] = {
        "x_history": np.asarray(evidence.x_history).shape,
        "u_history": np.asarray(evidence.u_history).shape,
        "ball_pos_history": np.asarray(evidence.ball_pos_history).shape,
        "ball_vel_history": np.asarray(evidence.ball_vel_history).shape,
        "tcp_speed_history": np.asarray(evidence.tcp_speed_history).shape,
        "tau_history": np.asarray(evidence.tau_history).shape,
        "history_includes_initial_state": evidence.history_includes_initial_state,
    }
    return evaluation, evidence, calls


_SCENARIOS = {
    "unsafe": (_fake_run_unsafe, _UnsafeMpc),
    "no_ball": (_fake_run_no_ball, _NoBallMpc),
}


@pytest.fixture(scope="module")
def zero_step_runs(
    production_campaign: SimpleNamespace,
) -> dict[str, SimpleNamespace]:
    """分别以真实 worker ``main`` 跑两个零执行步场景，返回 attempt 现场。"""
    runs: dict[str, SimpleNamespace] = {}
    for index, (scenario, (builder, _unused)) in enumerate(_SCENARIOS.items()):
        task: TaskSpec = production_campaign.tasks[index]

        def fake_run_v12_episode(
            config: Any,
            *,
            ball_initial_state: tuple[np.ndarray, np.ndarray],
            evaluation_protocol: Any,
            physics_override: Any,
            _builder: Any = builder,
        ) -> SimpleNamespace:
            evaluation, evidence, calls = _builder(evaluation_protocol)
            calls["config"] = config
            calls["ball_p0"] = np.asarray(
                ball_initial_state[0], dtype=np.float64
            )
            calls["ball_v0"] = np.asarray(
                ball_initial_state[1], dtype=np.float64
            )
            calls["protocol_hash"] = evaluation_protocol.hash
            calls["physics_condition_id"] = physics_override.condition_id
            fake_run_v12_episode.calls = calls
            return _with_dependency_manifest(
                _v12_episode_result(
                    config,
                    evaluation=evaluation,
                    evidence=evidence,
                    run_metrics=calls["run_metrics"],
                )
            )

        fake_run_v12_episode.calls = {}
        run = _run_worker(
            campaign=production_campaign,
            task=task,
            fake_run_v12_episode=fake_run_v12_episode,
        )
        runs[scenario] = run
    return runs


def _read_completion_artifacts(attempt_dir: Path) -> dict[str, Any]:
    """从 completion.json 读取 artifact 清单（读回证据的摘要来源）。"""
    completion = _strict_load(attempt_dir / "completion.json")
    artifacts = completion["artifacts"]
    assert isinstance(artifacts, dict), f"completion artifacts 非映射：{artifacts!r}"
    return artifacts


def _write_validated_resolution(task: TaskSpec, attempt_dir: Path) -> None:
    """按 worker 产物写真实运行判定记录，使 verify 能晋级 validated 终态。"""
    input_validation_path = attempt_dir / "input_validation.json"
    completion_path = attempt_dir / "completion.json"
    write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": attempt_dir.name,
            "input_validation_sha256": sha256_file(input_validation_path),
            "completion_sha256": sha256_file(completion_path),
            "exit_code": 0,
            "timed_out": False,
            "interrupted": False,
            "effective_status": "failed",
            "validation_status": "validated",
            "error_kind": None,
            "reason": None,
        },
    )


@pytest.mark.parametrize("scenario", tuple(_SCENARIOS))
def test_zero_step_production_evidence_roundtrip(
    scenario: str, zero_step_runs: dict[str, SimpleNamespace]
) -> None:
    """零执行步生产链：真实 Runner→capture→score→writer→read→verify 闭合。

    ``unsafe``（首步安全拒绝）与 ``no_ball``（初始球不可用）都必须在真实
    worker ``main`` 中落盘科学失败证据；原始 capture 的 ``U/tau`` 为空列表
    （本测试不手工 reshape），写入端按字段角色规范化为 ``(0,nu)``；读回 →
    复评与 ``evaluation.json`` 全字典相等，completion/verify 提取闭合且仍为
    failed；坏 shape/hash/identity 负例仍被拒绝。
    """
    run = zero_step_runs[scenario]
    assert run.returncode == 0, (
        f"{scenario} 场景 worker main 返回 {run.returncode}（期望 0）"
    )
    attempt_dir: Path = run.attempt_dir
    task: TaskSpec = run.task
    calls = run.calls

    # 1) 真实 worker 产物齐全，且不存在通用 error completion。
    written = {item.name for item in attempt_dir.iterdir()}
    assert _ATTEMPT_REQUIRED_FILES <= written <= _ATTEMPT_ALLOWED_ENTRIES, (
        f"{scenario} attempt 目录文件={sorted(written)}"
    )
    completion = _strict_load(attempt_dir / "completion.json")
    evaluation = _strict_load(attempt_dir / "evaluation.json")
    # R5 共享接线：有限零步回合的 v2 产物必须真实写出（与科学失败并行）。
    assert completion["execution_metadata"]["v2_artifacts"] == {"written": True}
    assert (attempt_dir / "v12_episode" / "v12_episode.json").is_file()
    completion_status = completion["status"]
    failure_reason = completion["failure_reason"]
    assert completion_status == "failed"
    assert completion_status != "error"
    assert completion["metrics"]["status"] == "failed"
    assert completion["failure_reason"] == evaluation["failure_reason"]
    assert completion["task_id"] == task.task_id
    assert completion["attempt_id"] == "attempt-0001"

    # 2) 真实 Runner 观测：零执行步（两种终止原因分别对应两个场景）。
    expected_run_metrics = calls["run_metrics"]
    if scenario == "no_ball":
        assert expected_run_metrics == {
            "total_steps": 0,
            "safe_steps": 0,
            "error": "no_ball",
            "stop_reason": "no_ball",
            "unsafe": False,
        }
        assert calls["mpc_calls"] == (0, 0, 0)
        assert calls["executor_calls"] == (1, 0)
        assert calls["perception_reset_calls"] == 1
        assert calls["safety_filter_calls"] == 0
        expected_recovery_reason = "main_stop_no_ball"
        expected_stop_reason = "no_ball"
    else:
        assert expected_run_metrics["total_steps"] == 0
        assert expected_run_metrics["safe_steps"] == 0
        assert expected_run_metrics["stop_reason"] == "unsafe"
        assert expected_run_metrics["unsafe"] is True
        assert expected_run_metrics["mpc_done"] is False
        assert calls["mpc_calls"] == (1, 1, 1)
        assert calls["executor_calls"] == (2, 0)
        assert calls["perception_reset_calls"] == 1
        assert calls["safety_filter_calls"] == 1
        expected_recovery_reason = "main_stop_unsafe"
        expected_stop_reason = "unsafe"

    # 3) 原始 capture 仍是生产零步形态：U/tau/TCP 为空列表，X/ball 为初态帧。
    assert calls["evidence_shapes"] == {
        "x_history": (1, 2 * _NQ),
        "u_history": (0,),
        "ball_pos_history": (1, 3),
        "ball_vel_history": (1, 3),
        "tcp_speed_history": (0,),
        "tau_history": (0,),
        "history_includes_initial_state": True,
    }
    assert calls["recovery"]["failed"] is True
    assert calls["recovery"]["failure_reason"] == expected_recovery_reason

    # 4) 证据 JSON：同一份评价、真实 run_metrics、初态 flag 与 presence 保持。
    #    capture 只投影主控制段六键中“存在”的键：不补默认值（缺失 mpc_done
    #    不伪造 None），也不丢弃 error 等既有键；此处按真实投影断言。
    evidence_payload = _strict_load(attempt_dir / "evidence.json")
    assert evidence_payload["kind"] == "evaluation"
    assert evidence_payload["history_includes_initial_state"] is True
    projected_run_metrics = {
        name: expected_run_metrics[name]
        for name in (
            "total_steps",
            "safe_steps",
            "mpc_done",
            "stop_reason",
            "unsafe",
            "error",
        )
        if name in expected_run_metrics
    }
    assert evidence_payload["run_metrics"] == projected_run_metrics
    for name in ("X", "U", "ball_pos", "ball_vel", "TCP", "tau"):
        assert evidence_payload["arrays_presence"][name] is True, name
    assert evidence_payload["recovery"]["failure_reason"] == expected_recovery_reason
    assert evaluation["status"] == "failed"
    assert evaluation["safe_complete_success"] is False
    assert evaluation["evaluated_steps"] == 0
    assert evaluation["post_contact_steps"] == 0
    safety = evaluation["safety"]
    assert safety["stop_reason"] == expected_stop_reason
    assert safety["recovery_failed"] is True
    assert safety["recovery_failure_reason"] == expected_recovery_reason
    assert safety["numerical_failure"] is False
    assert safety["numerical_failure_sources"] == []

    # 5) 写入端规范化：原始 U/tau=[] 落盘为明确 (0,nu)，X/ball 保持初态帧，
    #    TCP 按合同保持一维 (0,)。
    with np.load(attempt_dir / EVIDENCE_NPZ_NAME, allow_pickle=False) as stored:
        stored_shapes = {name: stored[name].shape for name in stored.files}
    assert stored_shapes == {
        "X": (1, 2 * _NQ),
        "U": (0, _NU),
        "ball_pos": (1, 3),
        "ball_vel": (1, 3),
        "TCP": (0,),
        "tau": (0, _NU),
        "q_lower": (_NQ,),
        "q_upper": (_NQ,),
        "qdot_max": (_NQ,),
    }

    # 6) 读回 → 复评：与 completion 记录的 evaluation.json 全字典相等。
    identity = _attempt_identity(attempt_dir.name, task)
    artifacts = _read_completion_artifacts(attempt_dir)
    readback, read_protocol = read_evaluation_evidence(
        attempt_dir, identity=identity, artifacts=artifacts
    )
    assert np.asarray(readback.x_history).shape == (1, 2 * _NQ)
    assert np.asarray(readback.u_history).shape == (0, _NU)
    assert np.asarray(readback.tau_history).shape == (0, _NU)
    assert np.asarray(readback.ball_pos_history).shape == (1, 3)
    assert np.asarray(readback.ball_vel_history).shape == (1, 3)
    assert np.asarray(readback.tcp_speed_history).shape == (0,)
    assert readback.history_includes_initial_state is True
    rescored = evaluate_evidence(readback, read_protocol)
    assert rescored == evaluation
    json.dumps(rescored, allow_nan=False)  # 严格 JSON 可序列化

    # 7) completion/提取闭合：写真实运行判定后 verify 晋级 validated failed。
    _write_validated_resolution(task, attempt_dir)
    row = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert row["status"] == "failed"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["success"] is False
    assert row["error_kind"] is None
    assert row["failure_reason"] == failure_reason

    # 8) 负例：坏摘要仍拒绝（不因合法空历史放宽 artifact 校验）。
    tampered = dict(artifacts)
    tampered[EVIDENCE_NPZ_ARTIFACT] = {
        **artifacts[EVIDENCE_NPZ_ARTIFACT],
        "sha256": "0" * 64,
    }
    with pytest.raises(EvidenceIntegrityError):
        read_evaluation_evidence(
            attempt_dir, identity=identity, artifacts=tampered
        )

    # 9) 负例：坏身份仍拒绝（attempt 与目录不符）。
    bad_identity = dict(identity)
    bad_identity["attempt"] = "attempt-9999"
    with pytest.raises(EvidenceIdentityError):
        read_evaluation_evidence(
            attempt_dir, identity=bad_identity, artifacts=artifacts
        )

    # 10) 负例：读端不规范化，旧 (0,) 存储冒充数组必须拒绝。重写 NPZ 后同步
    #     更新 artifact 摘要，确保拒绝来自 shape 校验而不是摘要校验。
    npz_path = attempt_dir / EVIDENCE_NPZ_NAME
    with np.load(npz_path, allow_pickle=False) as stored:
        legacy_arrays = {name: stored[name] for name in stored.files}
    legacy_arrays["U"] = np.zeros((0,), dtype=np.float64)
    np.savez_compressed(npz_path, **legacy_arrays)
    legacy_artifacts = dict(artifacts)
    legacy_artifacts[EVIDENCE_NPZ_ARTIFACT] = {
        "path": EVIDENCE_NPZ_NAME,
        "sha256": sha256_file(npz_path),
        "size": npz_path.stat().st_size,
    }
    with pytest.raises(ValueError, match="读取证据时 U 形状"):
        read_evaluation_evidence(
            attempt_dir, identity=identity, artifacts=legacy_artifacts
        )
