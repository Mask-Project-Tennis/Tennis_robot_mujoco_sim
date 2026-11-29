"""S5 端到端轻量证据流水线测试（E2d B1）。

不使用真实 MuJoCo 仿真：用 fake 子进程走真实 S2 证据链（``write_input_validation``
→ ``write_evaluation_evidence`` → ``evaluate_evidence`` → completion），由真实
scheduler/runner/evidence/gates/extractor 公开 API 端到端验证：

- 正常 ok / failed / unreachable / 数值失败的可重评分与分母保留；
- interrupted 非终态与 resume 追加 attempt；
- CSV 与证据冲突阻断、CSV 无证据不 verified；
- P0→P1 freeze 门禁（含全部反例：缺检查/false/摘要不符/参数不匹配）；
- P1 决策 v2 被 P2 物化实际消费（候选集合、空列表停止、篡改拒绝）；
- 物化幂等与不同内容拒绝、不覆盖 P0 冻结证据；
- 任务载荷/阶段复用 ID 拒绝、worker 输入漂移在仿真前拒绝；
- limit→resume 与一次跑完的 attempts/CSV 行一致且旧 attempt 不被覆写；
- 旧 v1 数据只读标记 legacy/insufficient_evidence。

所有 fixture 都在 ``tmp_path`` 下物化，不写真实 campaign root，也不伪造生产
freeze 通过（合成 freeze 仅用于验证门禁的接受/拒绝语义）。
"""

from __future__ import annotations

import csv
import dataclasses
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import r1d_tuning_evidence as evidence_module
from scripts.exp import r1d_tuning_gates as gates
from scripts.exp.r1d_tuning_cases import (
    generate_candidates,
    materialize_campaign,
)
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION_V2,
    PhysicalCondition,
    TaskSpec,
    assert_task_executable,
    atomic_write_json,
    build_task_identity,
    compute_task_id,
    load_campaign,
    read_tasks,
    sha256_file,
    write_tasks,
)
from scripts.exp.run_r1d_tuning import run_campaign
from scripts.extract.extract_r1d_tuning_results import (
    ExtractError,
    load_campaign_data,
    summarize_campaign,
)
from src.sim.episode.assessment.scoring import evaluate_evidence

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"

#: 固定测试代码身份：R1 的 P0 启动门禁要求干净 checkout（dirty=False）且
#: 存在 git_commit；同时避免 ``code_identity: auto`` 采集整棵工作树。
FAKE_CODE_IDENTITY = {
    "schema": "test",
    "files": {},
    "dirty": False,
    "git_commit": "test-commit",
}

#: fake 子进程场景开关。
SCENARIO_ENV = "R1D_PIPE_SCENARIO"


@pytest.fixture(autouse=True)
def _pin_fake_code_identity(monkeypatch):
    """把门禁采集的代码身份固定为测试身份。

    R1-A 起 P0 启动门禁会调用 ``gates.collect_code_identity`` 并要求
    ``dirty=False``；测试工作区是 dirty 的，因此统一固定为同一测试身份，
    使 campaign 配置与物化任务的 ``code_identity_hash`` 保持一致。
    """
    monkeypatch.setattr(
        gates,
        "collect_code_identity",
        lambda *args, **kwargs: dict(FAKE_CODE_IDENTITY),
    )

PIPE_FAKE_EPISODE = r'''
"""S5 流水线测试用 fake 回合：真实 S2 证据链，不导入 MuJoCo。"""

import argparse
import dataclasses
import hashlib
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.exp.r1d_tuning_evidence import (
    write_evaluation_evidence,
    write_input_validation,
    write_unreachable_evidence,
)
from scripts.exp.r1d_tuning_schema import (
    AttemptResult,
    EvaluationProtocol,
    atomic_write_json,
    load_task,
    sha256_payload,
)
from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.assessment.scoring import (
    evaluate_evidence,
    evaluate_unreachable,
)

_NQ = 7
_NU = 7
_DT = 0.005


def _utc_now() -> str:
    """返回 UTC ISO 时间串。"""
    return datetime.now(timezone.utc).isoformat()


def _artifact(path: Path) -> dict:
    """构造 completion artifact 条目。"""
    data = path.read_bytes()
    return {
        "path": path.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": path.stat().st_size,
    }


def _make_evidence(protocol, *, steps: int, with_contact: bool) -> EvaluationEvidence:
    """构造完整九数组评价证据（可缩短步数/去掉接触以产生 failed）。"""
    contact_events = (
        (
            ContactEvidence(
                step=89,
                time_s=89 * _DT,
                ball_geom_name="ball",
                other_geom_name="racket_face",
                surface_kind="face",
                distance_m=0.0,
                face_speed_m_s=1.0,
                physical_contact=True,
                hit_type="active",
            ),
        )
        if with_contact
        else ()
    )
    return EvaluationEvidence(
        nq=_NQ,
        nu=_NU,
        dt=_DT,
        history_includes_initial_state=False,
        x_history=np.zeros((steps, 2 * _NQ), dtype=float),
        u_history=np.zeros((steps, _NU), dtype=float),
        ball_pos_history=np.zeros((steps, 3), dtype=float),
        ball_vel_history=np.zeros((steps, 3), dtype=float),
        tcp_speed_history=np.zeros(steps, dtype=float),
        tau_history=np.zeros((steps, _NU), dtype=float),
        contact_events=contact_events,
        q_lower=np.full(_NQ, -1.0),
        q_upper=np.full(_NQ, 1.0),
        qdot_max=np.full(_NQ, 2.0),
        run_metrics={
            "total_steps": steps,
            "safe_steps": steps,
            "mpc_done": steps == int(protocol.total_steps),
            "stop_reason": "mpc_done",
            "unsafe": False,
        },
        last_stop_reason=None,
        recovery=RecoveryOutcome(start_step=0, end_step=steps, steps=steps),
        wall_time_s=0.5,
    )


def _write_completion(
    *,
    attempt_dir: Path,
    task,
    status: str,
    failure_reason,
    metrics: dict,
    artifacts: dict,
    started_utc: str,
    started_perf: float,
) -> None:
    """按 AttemptResult 契约原子写 completion.json。"""
    result = AttemptResult(
        schema_version="r1d_tuning_attempt_v1",
        task_id=task.task_id,
        attempt_id=attempt_dir.name,
        status=status,
        failure_reason=failure_reason,
        metrics=metrics,
        artifacts=artifacts,
        wall_time_s=max(0.0, time.time() - started_perf),
        started_utc=started_utc,
        finished_utc=_utc_now(),
        execution_metadata={
            "fake": True,
            "exit_code": 0,
            "mode": task.mode,
            "candidate_id": task.candidate_id,
            "case_id": task.case_id,
            "physics_condition_id": task.physics_condition_id,
        },
    )
    result.save(attempt_dir / "completion.json")


def _write_full_attempt(
    *,
    attempt_dir: Path,
    task,
    evidence: EvaluationEvidence,
    protocol,
    identity: dict,
    started_utc: str,
    started_perf: float,
) -> None:
    """写完整证据 → evaluation → trajectory/physics → completion。"""
    evaluation = evaluate_evidence(evidence, protocol)
    artifacts = write_evaluation_evidence(
        evidence, protocol, attempt_dir, identity=identity
    )
    atomic_write_json(attempt_dir / "evaluation.json", evaluation)
    atomic_write_json(attempt_dir / "physics_snapshot.json", {"fake": True})
    trajectory = attempt_dir / "trajectory.bin"
    trajectory.write_bytes(b"r1d-pipeline-evidence")
    artifacts.update(
        {
            "trajectory": _artifact(trajectory),
            "evaluation": _artifact(attempt_dir / "evaluation.json"),
            "physics_snapshot": _artifact(attempt_dir / "physics_snapshot.json"),
        }
    )
    _write_completion(
        attempt_dir=attempt_dir,
        task=task,
        status=str(evaluation["status"]),
        failure_reason=evaluation.get("failure_reason"),
        metrics={
            "status": evaluation["status"],
            "safe_complete_success": evaluation["safe_complete_success"],
            "failure_reason": evaluation.get("failure_reason"),
            "total_steps": int(evaluation["evaluated_steps"]),
            "safe_steps": int(evaluation["evaluated_steps"]),
        },
        artifacts=artifacts,
        started_utc=started_utc,
        started_perf=started_perf,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    args = parser.parse_args()
    args.attempt_dir.mkdir(parents=True, exist_ok=True)
    started_utc = _utc_now()
    started_perf = time.time()
    task = load_task(args.tasks, args.task_id)
    protocol = EvaluationProtocol.from_dict(task.evaluation_protocol)
    scenario = os.environ.get("R1D_PIPE_SCENARIO", "ok")
    identity = {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": args.attempt_dir.name,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": task.task_payload_sha256,
    }
    # 除明确模拟“无输入证明”外，都在进入回合前写真实 input_validation。
    if scenario != "no_validation":
        write_input_validation(
            task,
            args.attempt_dir,
            input_manifest_hash=sha256_payload({"fake_inputs": task.task_id}),
        )
    time.sleep(float(os.environ.get("R1D_PIPE_SLEEP", "0.0")))

    if scenario == "invalid":
        (args.attempt_dir / "completion.json").write_text(
            "{not valid json", encoding="utf-8"
        )
        return 0
    if scenario == "interrupted":
        _write_completion(
            attempt_dir=args.attempt_dir,
            task=task,
            status="interrupted",
            failure_reason="interrupted by test",
            metrics={"safe_complete_success": False},
            artifacts={},
            started_utc=started_utc,
            started_perf=started_perf,
        )
        return 0
    if scenario == "unreachable":
        evaluation = evaluate_unreachable(protocol, "ball_unreachable")
        artifacts = write_unreachable_evidence(
            evaluation, protocol, args.attempt_dir, identity=identity
        )
        atomic_write_json(args.attempt_dir / "evaluation.json", evaluation)
        _write_completion(
            attempt_dir=args.attempt_dir,
            task=task,
            status=str(evaluation["status"]),
            failure_reason=evaluation.get("failure_reason"),
            metrics={
                "status": evaluation["status"],
                "safe_complete_success": False,
                "failure_reason": evaluation.get("failure_reason"),
                "total_steps": int(evaluation["evaluated_steps"]),
                "safe_steps": 0,
            },
            artifacts=artifacts,
            started_utc=started_utc,
            started_perf=started_perf,
        )
        return 0

    if scenario == "failed":
        evidence = _make_evidence(protocol, steps=50, with_contact=False)
    elif scenario == "numeric":
        base = _make_evidence(
            protocol, steps=int(protocol.total_steps), with_contact=True
        )
        x_history = base.x_history.copy()
        # 原始 NaN 只落在 NPZ；JSON 侧必须仍严格可序列化。
        x_history[0, 0] = float("nan")
        evidence = dataclasses.replace(base, x_history=x_history)
    else:
        evidence = _make_evidence(
            protocol, steps=int(protocol.total_steps), with_contact=True
        )
    _write_full_attempt(
        attempt_dir=args.attempt_dir,
        task=task,
        evidence=evidence,
        protocol=protocol,
        identity=identity,
        started_utc=started_utc,
        started_perf=started_perf,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 公共 fixture / helper
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _base_campaign():
    """加载真实 campaign 配置（进程内只读缓存，避免重复采集代码身份）。"""
    return load_campaign(CONFIG_PATH)


def _make_campaign(tmp_path: Path, sub: str = "campaigns"):
    """物化 P0 到 tmp_path 下的真实 campaign root，返回 (config, root)。"""
    base = _base_campaign()
    config = dataclasses.replace(
        base,
        code_identity=FAKE_CODE_IDENTITY,
        paths={**base.paths, "root": str(tmp_path / sub)},
    )
    result = materialize_campaign(config, "P0")
    return config, Path(result["root"])


def _campaign_with_root(config, tmp_path: Path, sub: str):
    """返回同一 campaign 内容、不同输出根的配置（用于多根对比）。"""
    return dataclasses.replace(
        config, paths={**config.paths, "root": str(tmp_path / sub)}
    )


def _write_fake_episode(tmp_path: Path) -> Path:
    """写 fake 子进程脚本。"""
    script = tmp_path / "fake_pipeline_episode.py"
    script.write_text(PIPE_FAKE_EPISODE, encoding="utf-8")
    return script


def _run_phase0(
    config,
    root: Path,
    fake: Path,
    *,
    limit: int,
    resume: bool = False,
    workers: int = 1,
    timeout_s: float = 60.0,
) -> int:
    """用 fake 子进程运行 P0 阶段。"""
    return run_campaign(
        config,
        workers=workers,
        resume=resume,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=timeout_s,
        limit=limit,
    )


def _read_rows(root: Path) -> list[dict[str, str]]:
    """读取调度器 results.csv。"""
    with (root / "results.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _tasks(config, root: Path, phase: str = "P0") -> list[TaskSpec]:
    """读取阶段任务清单。"""
    return read_tasks(root / config.paths["tasks"] / f"{phase}.jsonl")


def _attempt_dir(root: Path, task_id: str, name: str = "attempt-0001") -> Path:
    """返回 attempt 目录。"""
    return root / "raw" / task_id / name


def _identity(task: TaskSpec, attempt_dir: Path) -> dict[str, str]:
    """构造 S2 证据读取所需的六键 identity。"""
    return {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": attempt_dir.name,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": task.task_payload_sha256,
    }


def _completion(root: Path, task_id: str, name: str = "attempt-0001") -> dict:
    """读取 completion.json。"""
    path = _attempt_dir(root, task_id, name) / "completion.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _csv_header(root: Path) -> list[str]:
    """读取调度器 CSV 表头。"""
    with (root / "results.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle).fieldnames or [])


def _rewrite_csv(root: Path, mutate) -> None:
    """读取、修改并重写调度器 results.csv（模拟外部篡改）。"""
    path = root / "results.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    mutate(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _terminal_row(task: TaskSpec, status: str = "ok") -> dict:
    """构造满足阶段闭包要求的规范行（供 gates 决策测试使用）。"""
    return {
        "row_schema": "r1d_tuning_evidence_row_v1",
        "task_id": task.task_id,
        "attempt_id": "attempt-0001",
        "campaign_id": task.campaign_id,
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "status": status,
        "effective_status": status,
        "validation_status": "validated",
        "error_kind": None,
        "diagnostic_status": "known",
        "failure_reason": None,
        "safe_complete_success": status == "ok",
        "success": status == "ok",
        "verified": True,
        "legacy": False,
        "insufficient_evidence": False,
        "csv_unverified": False,
        "resolution_sha256": "a" * 64,
        "input_validation_sha256": "b" * 64,
        "evidence_sha256": "c" * 64,
        "task_payload_sha256": task.task_payload_sha256,
    }


def _relabel_task(
    task: TaskSpec,
    *,
    phase: str = "P1",
    candidate_id: str | None = None,
) -> TaskSpec:
    """派生一个改阶段/候选的任务（同时重建 identity 与 task_id，保持 v2 自洽）。"""
    def build(candidate: str) -> TaskSpec:
        identity = build_task_identity(
            code_identity_hash=task.code_identity_hash,
            physics_model_hash=task.physics_model_hash,
            mode=task.mode,
            candidate_id=candidate,
            case_id=task.case_id,
            physics_condition=PhysicalCondition.from_dict(task.physics_condition),
            evaluation_protocol_hash=task.evaluation_protocol_hash,
            phase=phase,
            campaign_id=task.campaign_id,
            payload_sha256=task.task_payload_sha256,
        )
        return dataclasses.replace(
            task,
            phase=phase,
            candidate_id=candidate,
            identity=identity,
            task_id=compute_task_id(identity),
        )

    return build(candidate_id if candidate_id is not None else task.candidate_id)


def _p1_fixture_tasks(config, root: Path) -> tuple[list[TaskSpec], dict[str, object]]:
    """派生 P1 决策所需的最小任务集与候选 ID。

    用 P0 任务改阶段/候选（重建 identity），避免生成 3840 个 P1 任务；
    门禁/决策消费语义与真实任务一致。
    """
    p0_tasks = _tasks(config, root, "P0")
    torque_tasks = [task for task in p0_tasks if task.mode == "torque"][:2]
    position_tasks = [task for task in p0_tasks if task.mode == "position"][:2]
    candidates = generate_candidates(config)
    non_baseline = candidates["torque"][1].candidate_id
    baseline_torque = candidates["torque"][0].candidate_id
    p1_tasks = [
        _relabel_task(task) for task in [*torque_tasks, *position_tasks]
    ] + [
        _relabel_task(task, candidate_id=non_baseline) for task in torque_tasks
    ]
    return p1_tasks, {
        "baseline_torque": baseline_torque,
        "non_baseline_torque": non_baseline,
    }


def _write_p1_decision(root: Path, config, tasks, selected) -> dict:
    """写 P1 阶段决策 v2（任务/行均为临时合成 fixture）。

    R1 起决策消费方（``cases._decision_selected_for_phase``）会用前序任务
    清单与全部规范行重核 ``source_tasks_sha256``/``source_evidence_sha256``，
    因此这里同时写 ``tasks/P1.jsonl`` 并传入 ``tasks_path``。
    """
    tasks_path = root / config.paths["tasks"] / "P1.jsonl"
    write_tasks(tasks_path, tasks)
    return gates.write_phase_decision(
        root / config.paths["decisions"] / "P1.json",
        campaign_id=config.campaign_id,
        phase="P1",
        tasks=tasks,
        rows=[_terminal_row(task) for task in tasks],
        selected=selected,
        tasks_path=tasks_path,
    )


def _freeze_kwargs(
    root: Path, config, *, workers: int = 4, timeout_s: float = 900.0
) -> dict:
    """构造 R1 新签名 ``write_freeze`` 的全部输入（清单用生产 helper 生成）。"""
    p0_tasks_path = root / config.paths["tasks"] / "P0.jsonl"
    report_dir = root / config.paths["reports"]
    report_dir.mkdir(parents=True, exist_ok=True)
    p0_summary_path = report_dir / "P0_summary.json"
    if not p0_summary_path.is_file():
        atomic_write_json(
            p0_summary_path,
            {
                "schema": "r1d_tuning_summary_v1",
                "campaign_id": config.campaign_id,
                "phase": "P0",
                "phase_closed": False,
            },
        )
    digest = sha256_file(p0_tasks_path)
    checks = {
        name: {
            "passed": True,
            "evidence": [{"path": "tasks/P0.jsonl", "sha256": digest}],
        }
        for name in gates.FREEZE_CHECKS
    }
    return {
        "campaign_id": config.campaign_id,
        "campaign": config,
        "code_identity": dict(FAKE_CODE_IDENTITY),
        "fixed_input_manifest": gates.build_fixed_input_manifest(
            config, repo_root=REPO_ROOT, campaign_root=root
        ),
        "candidate_manifest": gates.build_candidate_manifest(config),
        "p0_tasks_path": p0_tasks_path,
        "p0_summary_path": p0_summary_path,
        "checks": checks,
        "run_parameters": {"workers": workers, "timeout_s": timeout_s},
        "campaign_root": root,
        "repo_root": REPO_ROOT,
    }


def _write_valid_freeze(
    root: Path, config, *, workers: int = 4, timeout_s: float = 900.0
) -> dict:
    """在 tmp campaign root 合成合法 Q0 冻结记录（7 检查均指向真实任务清单）。"""
    return gates.write_freeze(
        root / config.paths["reports"] / "freeze.json",
        **_freeze_kwargs(root, config, workers=workers, timeout_s=timeout_s),
    )


# ---------------------------------------------------------------------------
# 1) 正常 ok / failed / unreachable / 数值失败的可重评分与分母
# ---------------------------------------------------------------------------


def test_p0_normal_ok_roundtrips_rescore_and_extractor_verifies(tmp_path):
    """fake ok：真实证据可重评分、CSV verified、计划分母完整。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert _run_phase0(config, root, fake, limit=1) == 0
    rows = _read_rows(root)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "ok"
    assert row["validation_status"] == "validated"
    assert row["safe_complete_success"] == "1"
    task = next(item for item in _tasks(config, root) if item.task_id == row["task_id"])
    attempt = _attempt_dir(root, task.task_id)
    completion = _completion(root, task.task_id)

    # 独立重评分：读回 NPZ/JSON 证据必须与 evaluation.json 全字典相等。
    evidence, protocol = evidence_module.read_evaluation_evidence(
        attempt,
        identity=_identity(task, attempt),
        artifacts=completion["artifacts"],
    )
    recorded = json.loads((attempt / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluate_evidence(evidence, protocol) == recorded
    canonical = evidence_module.verify_attempt_evidence(
        task, attempt / "completion.json"
    )
    assert canonical["status"] == "ok"
    assert canonical["success"] is True
    assert canonical["safe_complete_success"] is True

    # extractor 只采信规范行；计划分母仍是 100（P0 两模式各 50 case）。
    data = load_campaign_data(root / "catalog.json", "P0")
    assert len(data.tasks) == 100
    selected = data.selected[task.task_id]
    assert selected["status"] == "ok"
    assert selected["verified"] is True
    assert selected["safe_complete_success"] is True
    summary = summarize_campaign(root / "catalog.json", "P0")
    assert summary["overall"]["torque"]["planned"] == 50
    assert summary["overall"]["torque"]["observed"] == 1
    assert summary["phase_closed"] is False
    assert summary["stage"]["P0"]["status"] == "progress"


def test_p0_failed_evidence_kept_in_planned_denominator(tmp_path):
    """fake failed：完整证据支撑失败、仍留在计划分母、不晋级。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(SCENARIO_ENV, "failed")
        assert _run_phase0(config, root, fake, limit=1) == 0
    rows = _read_rows(root)
    row = rows[0]
    assert row["status"] == "failed"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["safe_complete_success"] == "0"
    task = next(item for item in _tasks(config, root) if item.task_id == row["task_id"])
    attempt = _attempt_dir(root, task.task_id)
    canonical = evidence_module.verify_attempt_evidence(
        task, attempt / "completion.json"
    )
    assert canonical["status"] == "failed"
    assert canonical["success"] is False
    assert canonical["safe_complete_success"] is False

    data = load_campaign_data(root / "catalog.json", "P0")
    selected = data.selected[task.task_id]
    assert selected["status"] == "failed"
    assert selected["verified"] is True
    summary = summarize_campaign(root / "catalog.json", "P0")
    overall = summary["overall"]["torque"]
    # 失败留在计划分母：planned 不变，observed 计入，safe 不增加。
    assert overall["planned"] == 50
    assert overall["observed"] == 1
    assert overall["safe_complete_success"] == 0
    assert overall["missing"] == 49
    assert summary["phase_closed"] is False


def test_p0_unreachable_evidence_never_success(tmp_path):
    """fake unreachable：专门格式、无轨迹数组、成功必为 false。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(SCENARIO_ENV, "unreachable")
        assert _run_phase0(config, root, fake, limit=1) == 0
    row = _read_rows(root)[0]
    assert row["status"] == "failed"
    assert row["safe_complete_success"] == "0"
    task = next(item for item in _tasks(config, root) if item.task_id == row["task_id"])
    attempt = _attempt_dir(root, task.task_id)
    assert not (attempt / "evidence.npz").exists()
    payload = json.loads((attempt / "evidence.json").read_text(encoding="utf-8"))
    assert payload["kind"] == "unreachable"
    canonical = evidence_module.verify_attempt_evidence(
        task, attempt / "completion.json"
    )
    assert canonical["kind"] == "unreachable"
    assert canonical["success"] is False
    assert canonical["diagnostic_status"] == "known"
    assert canonical["evaluation_schema"] == "r1d_tuning_evaluation_v2"
    assert canonical["failure_reason"] == "ball_unreachable"


def test_verify_unreachable_row_keeps_unreachable_kind(tmp_path):
    """不可达证据的规范行 kind 必须是 unreachable（S2 task-6 已修复回归）。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(SCENARIO_ENV, "unreachable")
        assert _run_phase0(config, root, fake, limit=1) == 0
    row = _read_rows(root)[0]
    task = next(item for item in _tasks(config, root) if item.task_id == row["task_id"])
    attempt = _attempt_dir(root, task.task_id)
    canonical = evidence_module.verify_attempt_evidence(
        task, attempt / "completion.json"
    )
    assert canonical["kind"] == "unreachable"


def test_p0_numeric_failure_keeps_raw_nan_and_strict_json(tmp_path):
    """fake 数值失败：NPZ 保留原始 NaN、JSON 严格可序列化、不得成功。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(SCENARIO_ENV, "numeric")
        assert _run_phase0(config, root, fake, limit=1) == 0
    row = _read_rows(root)[0]
    assert row["status"] == "failed"
    assert row["safe_complete_success"] == "0"
    task = next(item for item in _tasks(config, root) if item.task_id == row["task_id"])
    attempt = _attempt_dir(root, task.task_id)

    # NPZ 保留原始 NaN（不得被清洗/替换）。
    with np.load(attempt / "evidence.npz", allow_pickle=False) as handle:
        x_history = handle["X"]
    assert np.isnan(x_history).any()
    # JSON 侧（evidence/evaluation）不含 NaN 字面量，严格解析/序列化成功。
    evidence_payload = json.loads(
        (attempt / "evidence.json").read_text(encoding="utf-8")
    )
    json.dumps(evidence_payload, allow_nan=False)
    evaluation_payload = json.loads(
        (attempt / "evaluation.json").read_text(encoding="utf-8")
    )
    json.dumps(evaluation_payload, allow_nan=False)
    assert evaluation_payload["status"] == "failed"
    assert evaluation_payload["safe_complete_success"] is False
    assert evaluation_payload["safety"]["numerical_failure"] is True

    completion = _completion(root, task.task_id)
    evidence, protocol = evidence_module.read_evaluation_evidence(
        attempt,
        identity=_identity(task, attempt),
        artifacts=completion["artifacts"],
    )
    assert evaluate_evidence(evidence, protocol) == evaluation_payload
    canonical = evidence_module.verify_attempt_evidence(
        task, attempt / "completion.json"
    )
    assert canonical["status"] == "failed"
    assert canonical["success"] is False
    assert canonical["numerical_failure"] is True


# ---------------------------------------------------------------------------
# 2) interrupt / resume 与 CSV 冲突
# ---------------------------------------------------------------------------


def test_interrupted_resolution_is_non_terminal_and_resume_appends_attempt(
    tmp_path,
):
    """interrupted 非终态：resume 新开 attempt，旧 attempt 摘要不变。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(SCENARIO_ENV, "interrupted")
        assert _run_phase0(config, root, fake, limit=1) == 0
    rows = _read_rows(root)
    assert len(rows) == 1
    assert rows[0]["status"] == "interrupted"
    task = next(item for item in _tasks(config, root) if item.task_id == rows[0]["task_id"])
    first_attempt = _attempt_dir(root, task.task_id, "attempt-0001")
    resolution_before = json.loads(
        (first_attempt / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution_before["effective_status"] == "interrupted"
    completion_before = (
        first_attempt / "completion.json"
    ).read_bytes()

    # resume：interrupted 不阻塞，新开 attempt-0002 正常完成。
    assert _run_phase0(config, root, fake, limit=1, resume=True) == 0
    attempts = sorted(
        path.name for path in (root / "raw" / task.task_id).glob("attempt-*")
    )
    assert attempts == ["attempt-0001", "attempt-0002"]
    rows = _read_rows(root)
    assert {row["status"] for row in rows} == {"interrupted", "ok"}
    # 旧 attempt 的运行判定/completion 未被覆写。
    assert (
        first_attempt / "completion.json"
    ).read_bytes() == completion_before
    resolution_after = json.loads(
        (first_attempt / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution_after == resolution_before
    # 规范行：interrupted 不是终态、success=False。
    canonical_first = evidence_module.verify_attempt_evidence(
        task, first_attempt / "completion.json"
    )
    assert canonical_first["status"] == "interrupted"
    assert canonical_first["success"] is False


def test_csv_conflict_with_evidence_blocks_extractor(tmp_path):
    """CSV 与证据冲突（status/safe）必须 ExtractError，绝不 best-of。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert _run_phase0(config, root, fake, limit=1) == 0

    def flip_status(rows):
        rows[0]["status"] = "failed"

    _rewrite_csv(root, flip_status)
    with pytest.raises(ExtractError, match="CSV 与证据冲突"):
        load_campaign_data(root / "catalog.json", "P0")

    def restore_and_flip_safe(rows):
        rows[0]["status"] = "ok"
        rows[0]["safe_complete_success"] = "0"

    _rewrite_csv(root, restore_and_flip_safe)
    with pytest.raises(ExtractError, match="CSV 与证据冲突"):
        load_campaign_data(root / "catalog.json", "P0")


def test_csv_success_without_completion_not_verified(tmp_path):
    """CSV 有成功但无 completion/证据：该行不 verified、阶段不闭合。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert _run_phase0(config, root, fake, limit=1) == 0
    tasks = _tasks(config, root)
    ran_ids = {row["task_id"] for row in _read_rows(root)}
    pending = next(task for task in tasks if task.task_id not in ran_ids)
    header = _csv_header(root)
    extra = {name: "" for name in header}
    extra.update(
        {
            "task_id": pending.task_id,
            "attempt_id": "attempt-0001",
            "phase": pending.phase,
            "mode": pending.mode,
            "candidate_id": pending.candidate_id,
            "case_id": pending.case_id,
            "physics_condition_id": pending.physics_condition_id,
            "status": "ok",
            "safe_complete_success": "1",
            "validation_status": "validated",
        }
    )
    with (root / "results.csv").open(
        "a", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writerow(extra)

    data = load_campaign_data(root / "catalog.json", "P0")
    unverified = [
        row
        for row in data.rows
        if row["task_id"] == pending.task_id and row.get("csv_unverified")
    ]
    assert unverified and unverified[0]["verified"] is False
    assert unverified[0]["success"] is False
    # 选择行不回退成“成功/已验证失败”，而是缺证据占位；阶段不闭合。
    selected = data.selected[pending.task_id]
    assert selected.get("verified") is not True
    assert selected["status"] in ("missing", "unknown", "invalid")
    assert data.phase_closed is False


def test_no_input_validation_phase_never_closes(tmp_path):
    """输入验证缺失：行 unknown，阶段不闭合、无 selected/决策。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(SCENARIO_ENV, "no_validation")
        assert _run_phase0(config, root, fake, limit=1) == 1
    row = _read_rows(root)[0]
    assert row["status"] == "unknown"
    assert row["validation_status"] == "unknown"
    assert row["safe_complete_success"] == "0"
    task = next(item for item in _tasks(config, root) if item.task_id == row["task_id"])
    canonical = evidence_module.verify_attempt_evidence(
        task, _attempt_dir(root, task.task_id) / "completion.json"
    )
    assert canonical["status"] == "unknown"
    assert canonical["success"] is False

    data = load_campaign_data(root / "catalog.json", "P0")
    assert data.phase_closed is False
    summary = summarize_campaign(root / "catalog.json", "P0")
    assert summary["phase_closed"] is False
    assert summary["stage"]["P0"]["status"] == "progress"
    assert "selected" not in summary["stage"]["P0"]
    assert summary["decisions"] == {}
    assert not list((root / "decisions").glob("*.json"))


# ---------------------------------------------------------------------------
# 3) P0→P1 freeze 门禁与 P1 决策被 P2 实际消费
# ---------------------------------------------------------------------------


def test_p0_p1_freeze_gate_accepts_real_record_and_rejects_tamper(tmp_path):
    """P1 启动/物化必须通过真实 7 检查冻结；缺检查/false/摘要不符必须拒绝。"""
    config, root = _make_campaign(tmp_path)
    p1_tasks, _ids = _p1_fixture_tasks(config, root)
    assert len(p1_tasks) == 6
    # 未写 freeze：P1 物化/启动都必须拒绝（不能假通过）。
    with pytest.raises(ValueError, match="冻结"):
        materialize_campaign(config, "P1")
    with pytest.raises(gates.FreezeError):
        gates.validate_phase_start(
            config, root, "P1", p1_tasks, workers=4, timeout_s=900.0
        )

    report_dir = root / config.paths["reports"]
    freeze_path = report_dir / "freeze.json"
    freeze_kwargs = _freeze_kwargs(root, config, workers=4, timeout_s=900.0)
    freeze = gates.write_freeze(freeze_path, **freeze_kwargs)
    assert freeze["status"] == "passed"
    # 真实冻结语义：P0→P1 物化与启动门禁都接受（测试内合成 fixture，非生产冻结）。
    p1_materialized = materialize_campaign(config, "P1")
    assert p1_materialized["task_count"] == 2 * 48 * 40
    validated = gates.validate_freeze(
        freeze_path,
        campaign_id=config.campaign_id,
        campaign=config,
        campaign_root=root,
    )
    assert set(validated["checks"]) == set(gates.FREEZE_CHECKS)
    start = gates.validate_phase_start(
        config, root, "P1", p1_tasks, workers=4, timeout_s=900.0
    )
    assert start["ok"] is True
    assert start["p0_tasks_sha256"] == sha256_file(
        root / config.paths["tasks"] / "P0.jsonl"
    )
    # workers/timeout 必须与冻结严格一致（P1）。
    with pytest.raises(gates.GateError, match="workers"):
        gates.validate_phase_start(
            config, root, "P1", p1_tasks, workers=2, timeout_s=900.0
        )
    with pytest.raises(gates.GateError, match="timeout"):
        gates.validate_phase_start(
            config, root, "P1", p1_tasks, workers=4, timeout_s=899.0
        )

    # 反例一：缺一个 checks 键（门禁在写盘前拒绝，不覆盖既有冻结）。
    good_checks = json.loads(json.dumps(freeze_kwargs["checks"]))
    missing = dict(good_checks)
    missing.pop(gates.FREEZE_CHECKS[0])
    with pytest.raises(gates.FreezeError, match="键集合"):
        gates.write_freeze(
            freeze_path, **{**freeze_kwargs, "checks": missing}
        )
    # 反例二：某项 passed=false。
    failed_checks = json.loads(json.dumps(good_checks))
    failed_checks[gates.FREEZE_CHECKS[1]]["passed"] = False
    with pytest.raises(gates.FreezeError, match="passed"):
        gates.write_freeze(
            freeze_path, **{**freeze_kwargs, "checks": failed_checks}
        )
    # 反例三：证据文件摘要不符。
    bad_checks = json.loads(json.dumps(good_checks))
    bad_checks[gates.FREEZE_CHECKS[2]]["evidence"][0]["sha256"] = "0" * 64
    with pytest.raises(gates.FreezeError, match="摘要不符"):
        gates.write_freeze(
            freeze_path, **{**freeze_kwargs, "checks": bad_checks}
        )
    # 反例四：直接篡改已写 freeze（checks 改 false / 参数改 workers）必须校验失败。
    tampered = json.loads(freeze_path.read_text(encoding="utf-8"))
    tampered["checks"][gates.FREEZE_CHECKS[3]]["passed"] = False
    atomic_write_json(freeze_path, tampered)
    with pytest.raises(gates.FreezeError):
        gates.validate_freeze(
            freeze_path,
            campaign_id=config.campaign_id,
            campaign=config,
            campaign_root=root,
        )
    tampered = json.loads(freeze_path.read_text(encoding="utf-8"))
    tampered["checks"][gates.FREEZE_CHECKS[3]]["passed"] = True
    tampered["run_parameters"]["workers"] = 2
    atomic_write_json(freeze_path, tampered)
    with pytest.raises(gates.FreezeError, match="record_sha256"):
        gates.validate_freeze(
            freeze_path,
            campaign_id=config.campaign_id,
            campaign=config,
            campaign_root=root,
        )


def test_p1_decision_consumed_by_p2_materialization_and_tamper_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 决策 v2 被 P2 物化实际消费：候选集合/空列表停止/篡改拒绝。"""
    config, root = _make_campaign(tmp_path)
    p1_tasks, ids = _p1_fixture_tasks(config, root)
    p1_rows = [_terminal_row(task) for task in p1_tasks]
    p1_tasks_path = root / config.paths["tasks"] / "P1.jsonl"
    _write_p1_decision(
        root,
        config,
        p1_tasks,
        {"torque": [ids["non_baseline_torque"]], "position": []},
    )
    # R1：决策消费方必须能重核前序任务/证据摘要（不只查 hash 外形）。
    validated = gates.validate_phase_decision(
        root / config.paths["decisions"] / "P1.json",
        campaign_id=config.campaign_id,
        source_phase="P1",
        source_tasks_sha256=sha256_file(p1_tasks_path),
        source_tasks=p1_tasks,
        source_rows=p1_rows,
        require_source_verification=True,
    )
    assert validated["selected"]["torque"] == [ids["non_baseline_torque"]]
    assert validated["selected"]["position"] == []

    # P2 物化由 cases 重核前序证据；用真实写决策时同一批规范行喂回。
    monkeypatch.setattr(
        evidence_module,
        "collect_phase_canonical_rows",
        lambda tasks_path, tasks, *, campaign_root: [
            _terminal_row(task) for task in tasks
        ],
    )

    # P2 物化必须真实消费决策：非空 mode 才补 baseline，空列表 mode 完全跳过。
    result = materialize_campaign(config, "P2")
    assert result["reused"] is False
    p2_tasks = _tasks(config, root, "P2")
    assert all(task.mode == "torque" for task in p2_tasks)
    assert {task.candidate_id for task in p2_tasks} == {
        ids["baseline_torque"],
        ids["non_baseline_torque"],
    }
    assert len(p2_tasks) == 2 * 200
    assert not any(task.mode == "position" for task in p2_tasks)
    # 同内容重复物化幂等复用。
    reused = materialize_campaign(config, "P2")
    assert reused["reused"] is True
    assert reused["content_sha256"] == result["content_sha256"]

    # R1-05：同一 root 已成功物化 P2 后，篡改真实决策文件（只改 selected，
    # 不更新 payload/摘要），重试必须在幂等复用判定之前重新验签真实决策；
    # 拒绝期间旧任务文件与物化记录不得被改写。
    p2_tasks_path = root / config.paths["tasks"] / "P2.jsonl"
    p2_manifest_path = root / "manifests" / "P2.materialized.json"
    p2_tasks_sha = sha256_file(p2_tasks_path)
    p2_manifest_sha = sha256_file(p2_manifest_path)
    real_decision_path = root / config.paths["decisions"] / "P1.json"
    original_decision_bytes = real_decision_path.read_bytes()
    same_root_tampered = json.loads(original_decision_bytes.decode("utf-8"))
    same_root_tampered["selected"]["torque"] = [ids["baseline_torque"]]
    atomic_write_json(real_decision_path, same_root_tampered)
    try:
        with pytest.raises(ValueError, match="决策校验失败|摘要"):
            materialize_campaign(config, "P2")
    finally:
        real_decision_path.write_bytes(original_decision_bytes)
    assert sha256_file(p2_tasks_path) == p2_tasks_sha
    assert sha256_file(p2_manifest_path) == p2_manifest_sha

    # 显式传入与决策不一致的候选集合必须拒绝。
    with pytest.raises(ValueError, match="不一致"):
        materialize_campaign(
            config,
            "P2",
            selected_candidates={"torque": ["f" * 64], "position": []},
        )

    # 篡改决策 selected（不更新 payload hash）→ 后续物化必须拒绝且不写产物。
    config2 = _campaign_with_root(config, tmp_path, "campaigns2")
    root2 = Path(materialize_campaign(config2, "P0")["root"])
    p1_tasks2, ids2 = _p1_fixture_tasks(config2, root2)
    _write_p1_decision(
        root2,
        config2,
        p1_tasks2,
        {"torque": [ids2["non_baseline_torque"]], "position": []},
    )
    decision_path = root2 / config2.paths["decisions"] / "P1.json"
    tampered = json.loads(decision_path.read_text(encoding="utf-8"))
    tampered["selected"]["torque"] = [ids2["baseline_torque"]]
    atomic_write_json(decision_path, tampered)
    with pytest.raises(ValueError, match="决策校验失败|摘要"):
        materialize_campaign(config2, "P2")
    assert not (root2 / "manifests" / "P2.materialized.json").exists()

    # 新阶段物化不得覆盖 P0 冻结证据（任务清单 / 物化记录 / freeze 记录）。
    freeze = _write_valid_freeze(root, config)
    freeze_sha = sha256_file(root / config.paths["reports"] / "freeze.json")
    p0_tasks_sha = sha256_file(root / config.paths["tasks"] / "P0.jsonl")
    materialized_path = root / "manifests" / "P0.materialized.json"
    materialized_sha = sha256_file(materialized_path)
    assert freeze["status"] == "passed"
    materialize_campaign(config, "P0")  # 幂等复用，不改旧证据
    assert sha256_file(root / config.paths["reports"] / "freeze.json") == freeze_sha
    assert sha256_file(root / config.paths["tasks"] / "P0.jsonl") == p0_tasks_sha
    assert sha256_file(materialized_path) == materialized_sha


def test_materialization_idempotent_and_conflict_rejected(tmp_path):
    """同内容幂等复用；不同内容 MaterializationError，且不覆盖旧任务文件。"""
    config, root = _make_campaign(tmp_path)
    tasks_path = root / config.paths["tasks"] / "P0.jsonl"
    tasks_sha = sha256_file(tasks_path)
    record_path = root / "manifests" / "P0.materialized.json"
    record_sha = sha256_file(record_path)
    again = materialize_campaign(config, "P0")
    assert again["reused"] is True
    assert sha256_file(tasks_path) == tasks_sha
    assert sha256_file(record_path) == record_sha

    changed_baseline = {
        mode: dict(overrides) for mode, overrides in config.baseline.items()
    }
    changed_baseline["torque"]["mpc.racket_speed"] = 3.5
    conflicting = dataclasses.replace(config, baseline=changed_baseline)
    with pytest.raises(Exception) as excinfo:
        materialize_campaign(conflicting, "P0")
    # 数据生成层可能先用 ValueError 包装，错误语义必须明确拒绝覆盖。
    assert "MaterializationError" in type(excinfo.value).__name__ or "拒绝覆盖" in str(
        excinfo.value
    )
    assert sha256_file(tasks_path) == tasks_sha
    assert sha256_file(record_path) == record_sha


def test_payload_tamper_with_reused_task_id_rejected(tmp_path):
    """改科学载荷却复用旧 task_id：from_dict 必须拒绝；阶段重标同样拒绝。"""
    config, root = _make_campaign(tmp_path)
    task = _tasks(config, root)[0]
    payload = task.to_dict()
    assert payload["schema_version"] == TASK_SCHEMA_VERSION_V2

    tampered_ball = json.loads(json.dumps(payload))
    tampered_ball["ball_initial_state"]["p0"] = list(
        tampered_ball["ball_initial_state"]["p0"]
    )
    tampered_ball["ball_initial_state"]["p0"][0] = float(
        tampered_ball["ball_initial_state"]["p0"][0]
    ) + 0.5
    with pytest.raises(ValueError):
        TaskSpec.from_dict(tampered_ball)

    tampered_config = json.loads(json.dumps(payload))
    tampered_config["effective_config"]["__tamper__"] = True
    with pytest.raises(ValueError):
        TaskSpec.from_dict(tampered_config)

    tampered_protocol = json.loads(json.dumps(payload))
    tampered_protocol["evaluation_protocol"]["total_steps"] = (
        int(tampered_protocol["evaluation_protocol"]["total_steps"]) + 1
    )
    with pytest.raises(ValueError):
        TaskSpec.from_dict(tampered_protocol)

    # P0 任务重标 P1 但不重建 identity/task_id → 必须拒绝。
    tampered_phase = json.loads(json.dumps(payload))
    tampered_phase["phase"] = "P1"
    with pytest.raises(ValueError):
        TaskSpec.from_dict(tampered_phase)

    # 旧 v1 任务只读、不可执行。
    v1_identity = build_task_identity(
        code_identity_hash=task.code_identity_hash,
        physics_model_hash=task.physics_model_hash,
        mode=task.mode,
        candidate_id=task.candidate_id,
        case_id=task.case_id,
        physics_condition=PhysicalCondition.from_dict(task.physics_condition),
        evaluation_protocol_hash=task.evaluation_protocol_hash,
    )
    v1_task = TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(v1_identity),
        campaign_id=task.campaign_id,
        phase=task.phase,
        mode=task.mode,
        candidate_id=task.candidate_id,
        case_id=task.case_id,
        physics_condition_id=task.physics_condition_id,
        evaluation_protocol_hash=task.evaluation_protocol_hash,
        code_identity_hash=task.code_identity_hash,
        physics_model_hash=task.physics_model_hash,
        identity=v1_identity,
        argv=task.argv,
        task_overrides=task.task_overrides,
        effective_config=task.effective_config,
        ball_initial_state=task.ball_initial_state,
        physics_condition=task.physics_condition,
        evaluation_protocol=task.evaluation_protocol,
        inputs=task.inputs,
    )
    with pytest.raises(ValueError, match="v1|重新物化|不可执行"):
        assert_task_executable(v1_task)


def test_worker_rejects_runtime_input_drift_before_episode(tmp_path):
    """worker 在 run_v12_episode 之前拒绝输入清单漂移/argv 不一致（不写 input_validation）。"""
    config, root = _make_campaign(tmp_path)
    task = _tasks(config, root)[0]
    worker = REPO_ROOT / "scripts" / "exp" / "_run_r1d_tuning_episode.py"
    env = dict(os.environ)
    env.update({"MPLBACKEND": "Agg", "MUJOCO_GL": "egl", "PYTHONUTF8": "1"})
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        if not existing_path
        else str(REPO_ROOT) + os.pathsep + existing_path
    )

    def run_worker(tasks_payload: dict, attempt_name: str):
        tasks_path = tmp_path / f"tampered_{attempt_name}.jsonl"
        tasks_path.write_text(
            json.dumps(tasks_payload, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        attempt_dir = _attempt_dir(root, task.task_id, attempt_name)
        attempt_dir.mkdir(parents=True, exist_ok=True)
        return subprocess.run(
            [
                sys.executable,
                str(worker),
                "--tasks",
                str(tasks_path),
                "--task-id",
                task.task_id,
                "--attempt-dir",
                str(attempt_dir),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        ), attempt_dir


    def assert_isolated(attempt_dir: Path) -> None:
        """R1：输入校验失败必须落 validated=False 隔离记录，且绝无完成/证据。"""
        assert sorted(path.name for path in attempt_dir.iterdir()) == [
            "input_validation.json"
        ]
        validation = json.loads(
            (attempt_dir / "input_validation.json").read_text(encoding="utf-8")
        )
        assert validation["validated"] is False
        assert validation["failure_reason"]
        assert validation.get("input_manifest_hash") in (None, "")
        assert not (attempt_dir / "completion.json").exists()
        assert not (attempt_dir / "evidence.json").exists()
        assert not (attempt_dir / "evaluation.json").exists()

    # 运行时输入文件缺失（漂移）→ 返回码 2，只写 validated=False 隔离记录。
    drifted = task.to_dict()
    drifted["inputs"] = dict(drifted["inputs"])
    drifted["inputs"]["config"] = "missing-config.yaml"
    completed, attempt = run_worker(drifted, "attempt-0101")
    assert completed.returncode == 2, completed.stderr
    assert_isolated(attempt)

    # argv 与任务覆盖不一致（torque 任务被塞入 --position-mode）→ 同样拒绝。
    mismatched = task.to_dict()
    mismatched["argv"] = list(mismatched["argv"]) + ["--position-mode"]
    completed, attempt = run_worker(mismatched, "attempt-0102")
    assert completed.returncode == 2, completed.stderr
    assert_isolated(attempt)


# ---------------------------------------------------------------------------
# 5) limit→resume 一致性与旧数据 legacy
# ---------------------------------------------------------------------------


def _struct_rows(root: Path) -> list[dict[str, str]]:
    """提取跨 root 可比较的 CSV 行列（忽略绝对路径与时间）。"""
    fields = (
        "task_id",
        "attempt_id",
        "mode",
        "status",
        "validation_status",
        "error_kind",
        "diagnostic_status",
        "safe_complete_success",
        "task_payload_sha256",
    )
    return sorted(
        ({field: row.get(field, "") for field in fields} for row in _read_rows(root)),
        key=lambda item: (item["task_id"], item["attempt_id"]),
    )


def test_limit_then_resume_matches_single_run(tmp_path):
    """limit→多次 resume 与一次跑完的 attempts/CSV 行一致，旧 attempt 不覆写。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert _run_phase0(config, root, fake, limit=2) == 0
    attempts_first = sorted(
        (path.parent.name, path.name) for path in (root / "raw").glob("*/attempt-*")
    )
    first_shas = {
        str(path): sha256_file(path / "completion.json")
        for path in (root / "raw").glob("*/attempt-*")
    }
    # R1-04：--limit 只限制执行数量，不裁剪计划清单/物化任务数。
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["planned_task_count"] == 100
    assert manifest["task_count"] == 100
    assert manifest["limit"] == 2
    p0_tasks_sha = sha256_file(root / config.paths["tasks"] / "P0.jsonl")
    assert _run_phase0(config, root, fake, limit=2, resume=True) == 0
    resumed_manifest = json.loads(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    assert resumed_manifest["planned_task_count"] == 100
    assert resumed_manifest["task_count"] == 100
    assert sha256_file(root / config.paths["tasks"] / "P0.jsonl") == p0_tasks_sha
    run_records = list((root / "manifests" / "P0" / "runs").glob("*.json"))
    assert len(run_records) == 2
    assert all(
        json.loads(record.read_text(encoding="utf-8"))["planned_task_count"] == 100
        for record in run_records
    )
    # 旧 attempt 文件未被覆写。
    for path_text, digest in first_shas.items():
        assert (
            sha256_file(Path(path_text) / "completion.json") == digest
        ), f"旧 attempt 被覆写：{path_text}"
    attempts_after = sorted(
        (path.parent.name, path.name) for path in (root / "raw").glob("*/attempt-*")
    )
    assert len(attempts_after) == 4
    # 第一次运行的两个 attempt 必须仍集合于最终 attempts（未被新 attempt 覆盖）。
    assert set(attempts_first).issubset(set(attempts_after))

    # 一次跑完 4 个任务：attempts 与 CSV 结构行必须与分段运行一致。
    config_b = _campaign_with_root(config, tmp_path, "campaigns_b")
    root_b = Path(materialize_campaign(config_b, "P0")["root"])
    assert _run_phase0(config_b, root_b, fake, limit=4) == 0
    attempts_single = sorted(
        (path.parent.name, path.name) for path in (root_b / "raw").glob("*/attempt-*")
    )
    assert attempts_single == attempts_after
    assert _struct_rows(root_b) == _struct_rows(root)


def test_legacy_v1_rows_marked_insufficient_evidence(tmp_path):
    """旧 v1 任务只读：CSV 历史值保留展示，但 verified/success 恒 false、不闭合。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    # limit=0 只写 catalog/CSV 骨架，不跑子进程。
    assert _run_phase0(config, root, fake, limit=0) == 0
    task = _tasks(config, root)[0]
    v1_identity = build_task_identity(
        code_identity_hash=task.code_identity_hash,
        physics_model_hash=task.physics_model_hash,
        mode=task.mode,
        candidate_id=task.candidate_id,
        case_id=task.case_id,
        physics_condition=PhysicalCondition.from_dict(task.physics_condition),
        evaluation_protocol_hash=task.evaluation_protocol_hash,
    )
    v1_task = TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(v1_identity),
        campaign_id=task.campaign_id,
        phase=task.phase,
        mode=task.mode,
        candidate_id=task.candidate_id,
        case_id=task.case_id,
        physics_condition_id=task.physics_condition_id,
        evaluation_protocol_hash=task.evaluation_protocol_hash,
        code_identity_hash=task.code_identity_hash,
        physics_model_hash=task.physics_model_hash,
        identity=v1_identity,
        argv=task.argv,
        task_overrides=task.task_overrides,
        effective_config=task.effective_config,
        ball_initial_state=task.ball_initial_state,
        physics_condition=task.physics_condition,
        evaluation_protocol=task.evaluation_protocol,
        inputs=task.inputs,
    )
    tasks_path = root / config.paths["tasks"] / "P0.jsonl"
    tasks_path.write_text(
        json.dumps(v1_task.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    header = _csv_header(root)
    legacy_row = {name: "" for name in header}
    legacy_row.update(
        {
            "task_id": v1_task.task_id,
            "attempt_id": "attempt-0001",
            "phase": v1_task.phase,
            "mode": v1_task.mode,
            "status": "ok",
            "safe_complete_success": "1",
        }
    )
    with (root / "results.csv").open("a", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=header).writerow(legacy_row)

    data = load_campaign_data(root / "catalog.json", "P0")
    assert data.legacy is True
    assert data.phase_closed is False
    legacy_rows = [row for row in data.rows if row.get("legacy")]
    assert legacy_rows
    assert all(row["verified"] is False for row in legacy_rows)
    assert all(row["success"] is False for row in legacy_rows)
    assert all(row["insufficient_evidence"] is True for row in legacy_rows)
    assert all(row["validation_status"] == "unknown" for row in legacy_rows)
    summary = summarize_campaign(root / "catalog.json", "P0")
    assert summary["legacy"] is True
    assert summary["insufficient_evidence"] is True
    assert summary["legacy_tasks"] >= 1
    assert summary["phase_closed"] is False
    assert summary["decisions"] == {}
