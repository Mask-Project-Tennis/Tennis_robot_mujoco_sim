"""T2 调度器测试：mock 单回合、并发上限、超时、resume、锁与错误隔离。"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import episode_process
from scripts.exp import run_r1d_tuning as runner_module
from scripts.exp.episode_process import (
    CompletionValidationError,
    episode_environment,
    scan_existing_attempt,
    validate_artifact_manifest,
)
from scripts.exp.r1d_tuning_cases import materialize_campaign
from scripts.exp.r1d_tuning_evidence import (
    EvidenceIntegrityError,
    read_attempt_resolution,
    read_input_validation,
    verify_attempt_evidence,
    write_input_validation,
)
from scripts.exp.r1d_tuning_schema import (
    MODES,
    CampaignConfig,
    TaskSpec,
    load_campaign,
    read_tasks,
    write_tasks,
)
from scripts.exp.run_catalog import load_catalog
from scripts.exp.run_r1d_tuning import (
    RAW_CSV_FIELDS,
    CoordinatorLock,
    CoordinatorLockError,
    SchedulerError,
    run_campaign,
)

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"

# 测试固定代码身份：避免 ``code_identity: auto`` 采集整个工作区导致 task_id 抖动。
FAKE_CODE_IDENTITY = {
    "schema": "test",
    "files": {},
    "dirty": False,
    "git_commit": "test-commit",
}

FAKE_EPISODE = r'''
"""T2 测试用假回合：走真实 S2 证据/评分链路，不导入 MuJoCo。"""

import argparse
import hashlib
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.exp.r1d_tuning_evidence import (
    write_evaluation_evidence,
    write_input_validation,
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
from src.sim.episode.assessment.scoring import evaluate_evidence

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


def _fake_evidence(protocol, *, steps=None, with_contact=True) -> EvaluationEvidence:
    """构造完整评价证据；可缩短步数/去掉接触以得到 status=failed。"""
    steps = int(protocol.total_steps) if steps is None else int(steps)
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
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        },
        last_stop_reason=None,
        recovery=RecoveryOutcome(start_step=0, end_step=steps, steps=steps),
        wall_time_s=1.5,
    )


def _write_trajectory(attempt_dir: Path) -> Path:
    """写一个假的轨迹文件（调度器只校验摘要，不解析内容）。"""
    path = attempt_dir / "trajectory.bin"
    path.write_bytes(b"r1d-tuning-t2-evidence")
    return path


def _write_completion(
    *,
    attempt_dir: Path,
    task,
    status: str,
    failure_reason: str | None,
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


def _mark_end(concurrency_dir: str | None) -> None:
    """记录子进程结束时刻（并发统计用）。"""
    if concurrency_dir:
        (Path(concurrency_dir) / (str(os.getpid()) + ".end")).write_text(
            str(time.time()), encoding="utf-8"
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

    concurrency_dir = os.environ.get("R1D_FAKE_CONCURRENCY_DIR")
    if concurrency_dir:
        loop_dir = Path(concurrency_dir)
        loop_dir.mkdir(parents=True, exist_ok=True)
        (loop_dir / (str(os.getpid()) + ".start")).write_text(
            str(started_perf), encoding="utf-8"
        )

    task = load_task(args.tasks, args.task_id)
    protocol = EvaluationProtocol.from_dict(task.evaluation_protocol)
    attempt_id = args.attempt_dir.name
    identity = {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": attempt_id,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": task.task_payload_sha256,
    }

    if os.environ.get("R1D_FAKE_NO_VALIDATION") != "1":
        write_input_validation(
            task,
            args.attempt_dir,
            input_manifest_hash=sha256_payload({"fake_inputs": task.task_id}),
        )

    # 先写输入验证再进入"仿真"阶段：超时/崩溃场景才能被判为 validated。
    time.sleep(float(os.environ.get("R1D_FAKE_SLEEP", "0.02")))

    if os.environ.get("R1D_FAKE_INVALID") == "1":
        # 已写输入验证但 completion 损坏：应判定 artifact_integrity_error。
        (args.attempt_dir / "completion.json").write_text(
            "{not valid json", encoding="utf-8"
        )
        _mark_end(concurrency_dir)
        return 0

    if os.environ.get("R1D_FAKE_INTERRUPTED") == "1":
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
        _mark_end(concurrency_dir)
        return 0

    if os.environ.get("R1D_FAKE_NO_EVIDENCE") == "1":
        # 声称 ok 但没有任何证据：verify 必须拒绝晋级。
        artifact = _write_trajectory(args.attempt_dir)
        _write_completion(
            attempt_dir=args.attempt_dir,
            task=task,
            status="ok",
            failure_reason=None,
            metrics={"status": "ok", "safe_complete_success": True},
            artifacts={"trajectory": _artifact(artifact)},
            started_utc=started_utc,
            started_perf=started_perf,
        )
        _mark_end(concurrency_dir)
        return 0

    # R1D_FAKE_FAILED：缩短执行步数且无合格接触，得到完整证据支撑的 failed。
    failed = os.environ.get("R1D_FAKE_FAILED") == "1"
    evidence = _fake_evidence(
        protocol,
        steps=50 if failed else None,
        with_contact=not failed,
    )
    evaluation = evaluate_evidence(evidence, protocol)
    artifacts = write_evaluation_evidence(
        evidence, protocol, args.attempt_dir, identity=identity
    )
    atomic_write_json(args.attempt_dir / "evaluation.json", evaluation)
    atomic_write_json(args.attempt_dir / "physics_snapshot.json", {"fake": True})
    trajectory = _write_trajectory(args.attempt_dir)
    artifacts.update(
        {
            "trajectory": _artifact(trajectory),
            "evaluation": _artifact(args.attempt_dir / "evaluation.json"),
            "physics_snapshot": _artifact(
                args.attempt_dir / "physics_snapshot.json"
            ),
        }
    )
    _write_completion(
        attempt_dir=args.attempt_dir,
        task=task,
        status=str(evaluation["status"]),
        failure_reason=evaluation.get("failure_reason"),
        metrics={
            "status": evaluation["status"],
            "safe_complete_success": evaluation["safe_complete_success"],
            "failure_reason": evaluation.get("failure_reason"),
            "total_steps": evidence.run_metrics["total_steps"],
            "safe_steps": evidence.run_metrics["safe_steps"],
        },
        artifacts=artifacts,
        started_utc=started_utc,
        started_perf=started_perf,
    )
    _mark_end(concurrency_dir)
    if os.environ.get("R1D_FAKE_TIMEOUT_AFTER_COMPLETION") == "1":
        # 完整 completion 已落盘后继续睡，让调度器按超时隔离。
        time.sleep(float(os.environ.get("R1D_FAKE_SLEEP_AFTER", "5.0")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''




def _write_fake_episode(tmp_path: Path) -> Path:
    """写一个 exec 用的 fake 单回合脚本。"""
    script = tmp_path / "fake_r1d_episode.py"
    script.write_text(FAKE_EPISODE, encoding="utf-8")
    return script


def _make_campaign(tmp_path: Path):
    """物化 P0 到临时 root；返回 (config, root)。"""
    config = load_campaign(CONFIG_PATH)
    local = dataclasses.replace(
        config,
        code_identity=FAKE_CODE_IDENTITY,
        paths={**config.paths, "root": str(tmp_path / "campaigns")},
    )
    result = materialize_campaign(local, "P0")
    return local, Path(result["root"])


def _read_rows(root: Path) -> list[dict[str, str]]:
    """读取 T2 results.csv。"""
    with (root / "results.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle))


def _max_overlap(concurrency_dir: Path) -> int:
    """由每个子进程的 start/end 文件计算最大并发数。"""
    events: list[tuple[float, int]] = []
    for start_file in concurrency_dir.glob("*.start"):
        pid = start_file.stem
        end_file = concurrency_dir / f"{pid}.end"
        if not end_file.is_file():
            continue
        events.append((float(start_file.read_text()), 1))
        events.append((float(end_file.read_text()), -1))
    # 同一时刻先结束后开始，得到半开区间 [start, end) 的最大重叠。
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    maximum = 0
    for _, delta in events:
        active += delta
        maximum = max(maximum, active)
    return maximum


def test_workers_bounded_and_100_mock_tasks(tmp_path, monkeypatch):
    """workers=4 跑完 100 个 mock 任务，并发不超 4，catalog 可加载。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    concurrency = tmp_path / "concurrency"
    monkeypatch.setenv("R1D_FAKE_CONCURRENCY_DIR", str(concurrency))
    code = run_campaign(
        config,
        workers=4,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=60.0,
    )
    assert code == 0
    rows = _read_rows(root)
    assert len(rows) == 100
    assert {row["status"] for row in rows} == {"ok"}
    assert len({row["task_id"] for row in rows}) == 100
    assert _max_overlap(concurrency) <= 4
    assert _max_overlap(concurrency) >= 2
    catalog = load_catalog(root / "catalog.json")
    assert catalog.schema_version == 1
    assert catalog.runs_csv.name == "results.csv"
    assert catalog.manifest_path.name == "manifest.json"
    assert (root / "manifest.json").is_file()
    assert (root / "journal.jsonl").is_file()


def test_timeout_does_not_hang_batch_and_kills_process(tmp_path, monkeypatch):
    """一个回合超时只产生 timeout 行，不挂住整批，子进程被清理。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    concurrency = tmp_path / "concurrency"
    monkeypatch.setenv("R1D_FAKE_CONCURRENCY_DIR", str(concurrency))
    monkeypatch.setenv("R1D_FAKE_SLEEP", "5.0")
    code = run_campaign(
        config,
        workers=2,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=0.5,
        limit=2,
    )
    # timeout 是计划内终态，不是基础设施 error。
    assert code == 0
    rows = _read_rows(root)
    assert len(rows) == 2
    assert {row["status"] for row in rows} == {"timeout"}
    for row in rows:
        assert row["error"]
        completion = root / row["completion_path"]
        assert completion.is_file()
        result = json.loads(completion.read_text(encoding="utf-8"))
        assert result["status"] == "timeout"
        assert result["metrics"]["safe_complete_success"] is False
    for start_file in concurrency.glob("*.start"):
        pid = int(start_file.stem)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_resume_backfills_completion_without_csv(tmp_path, monkeypatch):
    """completion 已落盘但 journal/CSV 被删，resume 应补记且不新开 attempt。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_SLEEP", "0.005")
    assert (
        run_campaign(
            config,
            workers=8,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
        )
        == 0
    )
    attempts_before = sorted((root / "raw").glob("*/attempt-*"))
    assert len(attempts_before) == 100
    (root / "journal.jsonl").unlink()
    (root / "results.csv").unlink()
    assert (
        run_campaign(
            config,
            workers=8,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
        )
        == 0
    )
    attempts_after = sorted((root / "raw").glob("*/attempt-*"))
    assert attempts_after == attempts_before
    rows = _read_rows(root)
    assert len(rows) == 100
    assert {row["status"] for row in rows} == {"ok"}
    assert {row["recovered"] for row in rows} == {"1"}


def test_workers_one_and_four_give_same_statuses(tmp_path, monkeypatch):
    """workers=1/4 对同一批任务给出相同 task_id → status 映射。"""
    monkeypatch.setenv("R1D_FAKE_SLEEP", "0.005")
    fake = _write_fake_episode(tmp_path)
    roots: list[Path] = []
    for index, workers in enumerate((1, 4)):
        local = load_campaign(CONFIG_PATH)
        config = dataclasses.replace(
            local,
            code_identity=FAKE_CODE_IDENTITY,
            paths={**local.paths, "root": str(tmp_path / f"campaigns_{index}")},
        )
        result = materialize_campaign(config, "P0")
        root = Path(result["root"])
        assert (
            run_campaign(
                config,
                workers=workers,
                resume=False,
                phase="P0",
                campaign_root=root,
                episode_command=[sys.executable, str(fake)],
                timeout_s=60.0,
                limit=20,
            )
            == 0
        )
        roots.append(root)
    first = {row["task_id"]: row["status"] for row in _read_rows(roots[0])}
    second = {row["task_id"]: row["status"] for row in _read_rows(roots[1])}
    assert first == second
    assert len(first) == 20


def test_build_summary_records_workers_concurrency_status(tmp_path):
    """E-103：summary 记录 workers 与并发正确性状态，旧键保持不变。"""
    config = load_campaign(CONFIG_PATH)
    base = {
        "run_id": "run-e103",
        "phase": "P0",
        "counts": {"failed": 1, "timeout": 2, "unknown": 3, "skipped": 4},
        "attempted": 5,
        "succeeded": 4,
        "strict": True,
    }
    summary_one = runner_module._build_summary(config, workers=1, **base)
    assert summary_one["schema"] == "r1d_tuning_summary_v1"
    assert summary_one["workers"] == 1
    assert summary_one["concurrency_verified"] is True
    # 旧键集合不变，只新增 workers/concurrency_verified 两键。
    assert set(summary_one) == {
        "schema",
        "event",
        "run_id",
        "campaign_id",
        "phase",
        "workers",
        "concurrency_verified",
        "attempted",
        "succeeded",
        "failed",
        "timed_out",
        "cancelled",
        "error",
        "invalid",
        "unknown",
        "skipped_resumed",
        "zero_attempted",
        "strict",
        "interrupted_run",
    }
    summary_four = runner_module._build_summary(config, workers=4, **base)
    assert summary_four["workers"] == 4
    assert summary_four["concurrency_verified"] is False
    # 旧调用不传 workers：默认按单 worker 处理（兼容既有直接调用）。
    legacy = runner_module._build_summary(config, **base)
    assert legacy["workers"] == 1
    assert legacy["concurrency_verified"] is True


def test_workers_gt_one_warns_and_manifest_records_unverified(
    tmp_path, caplog, capsys
):
    """E-103：workers>1 告警，summary/manifest 标记并发未验证，退出码不变。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with caplog.at_level(logging.WARNING):
        code = run_campaign(
            config,
            workers=2,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
    assert code == 0
    concurrency_warnings = [
        record.getMessage()
        for record in caplog.records
        if "多进程并发未经本项目并发正确性验证" in record.getMessage()
    ]
    assert len(concurrency_warnings) == 1
    assert "workers=2" in concurrency_warnings[0]
    manifest = json.loads(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    summary = manifest["summary"]
    assert summary["schema"] == "r1d_tuning_summary_v1"
    assert summary["workers"] == 2
    assert summary["concurrency_verified"] is False
    assert manifest["workers"] == 2
    # stdout 单行摘要与 manifest.summary 同源（同一 dict 序列化）。
    stdout_events = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith('{"schema": "r1d_tuning_summary_v1"')
    ]
    assert len(stdout_events) == 1
    assert stdout_events[0] == summary


def test_workers_one_emits_no_concurrency_warning(tmp_path, caplog):
    """E-103：workers=1 不告警，summary 记录并发已验证。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with caplog.at_level(logging.WARNING):
        code = run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
    assert code == 0
    assert not [
        record
        for record in caplog.records
        if "多进程并发未经本项目并发正确性验证" in record.getMessage()
    ]
    manifest = json.loads(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["summary"]["workers"] == 1
    assert manifest["summary"]["concurrency_verified"] is True


def test_coordinator_lock_rejects_second_runner(tmp_path, monkeypatch):
    """同一 campaign root 已持锁时，第二个协调器必须失败。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    with CoordinatorLock(root), pytest.raises(CoordinatorLockError):
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )


def test_interrupted_completion_retries_new_attempt(tmp_path, monkeypatch):
    """interrupted 不是终态；下次 resume 必须新建 attempt，不覆盖旧记录。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_INTERRUPTED", "1")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    rows = _read_rows(root)
    assert len(rows) == 1
    assert rows[0]["status"] == "interrupted"
    first_attempts = sorted((root / "raw").glob("*/attempt-*"))
    assert [path.name for path in first_attempts] == ["attempt-0001"]

    monkeypatch.delenv("R1D_FAKE_INTERRUPTED")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    rows = _read_rows(root)
    assert len(rows) == 2
    assert {row["status"] for row in rows} == {"interrupted", "ok"}
    second_attempts = sorted((root / "raw").glob("*/attempt-*"))
    assert [path.name for path in second_attempts] == [
        "attempt-0001",
        "attempt-0002",
    ]


def test_invalid_completion_is_isolated_not_success(tmp_path, monkeypatch):
    """损坏 completion 必须隔离为 invalid，不能覆盖原件或自动成功。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_INVALID", "1")
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=60.0,
        limit=1,
    )
    assert code == 1
    rows = _read_rows(root)
    assert len(rows) == 1
    assert rows[0]["status"] == "invalid"
    assert rows[0]["validation_status"] == "invalid"
    assert rows[0]["error_kind"] == "artifact_integrity_error"
    assert "completion" in rows[0]["error"]
    attempt_dir = root / rows[0]["attempt_dir"]
    assert (attempt_dir / "completion.json").read_text(
        encoding="utf-8"
    ) == "{not valid json"
    assert (attempt_dir / "attempt_resolution.json").is_file()
    assert (attempt_dir / "scheduler_error.json").is_file()

    # invalid 不重试：resume 也必须保持 invalid 且不新开 attempt。
    resume_code = run_campaign(
        config,
        workers=1,
        resume=True,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=60.0,
        limit=1,
    )
    assert resume_code == 1
    attempts = sorted((root / "raw").glob("*/attempt-*"))
    assert len(attempts) == 1
    assert {row["status"] for row in _read_rows(root)} == {"invalid"}


def test_dry_run_does_not_start_simulation(tmp_path, monkeypatch):
    """dry-run 只校验清单，不创建 attempt/日志/CSV。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    concurrency = tmp_path / "concurrency"
    monkeypatch.setenv("R1D_FAKE_CONCURRENCY_DIR", str(concurrency))
    assert (
        run_campaign(
            config,
            workers=4,
            resume=False,
            phase="P0",
            campaign_root=root,
            dry_run=True,
            episode_command=[sys.executable, str(fake)],
        )
        == 0
    )
    assert not concurrency.exists()
    assert not (root / "journal.jsonl").exists()
    assert not (root / "results.csv").exists()
    assert not list((root / "raw").glob("*/attempt-*"))


def test_episode_environment_sets_single_thread_libraries():
    """子进程环境必须固定 BLAS/OpenMP 线程数。"""
    env = episode_environment(REPO_ROOT)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert env[key] == "1"
    assert env["PYTHONUTF8"] == "1"
    assert str(REPO_ROOT) in env["PYTHONPATH"]


def test_artifact_manifest_rejects_path_escape(tmp_path):
    """artifact 路径逃逸 attempt 目录必须拒绝。"""
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    with pytest.raises(CompletionValidationError, match="逃逸"):
        validate_artifact_manifest(
            attempt_dir, {"bad": {"path": "../outside.bin"}}
        )
    assert RAW_CSV_FIELDS[0] == "task_id"
    assert RAW_CSV_FIELDS[-1] == "task_payload_sha256"
    # 旧 16 列顺序必须原样保留，新列只追加在尾部。
    assert RAW_CSV_FIELDS[:16] == (
        "task_id",
        "attempt_id",
        "phase",
        "mode",
        "candidate_id",
        "case_id",
        "physics_condition_id",
        "status",
        "failure_reason",
        "safe_complete_success",
        "wall_time_s",
        "exit_code",
        "attempt_dir",
        "completion_path",
        "error",
        "recovered",
    )
    assert RAW_CSV_FIELDS[16:] == (
        "validation_status",
        "error_kind",
        "diagnostic_status",
        "resolution_sha256",
        "input_validation_sha256",
        "evidence_sha256",
        "task_payload_sha256",
    )


# ---------------------------------------------------------------------------
# 运行判定（attempt_resolution）优先级：未知/超时/崩溃恢复/证据缺失
# ---------------------------------------------------------------------------


def test_missing_input_validation_is_unknown_not_success(tmp_path, monkeypatch):
    """缺少 input_validation 时即使 completion 声称 ok，也只能是 unknown。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_NO_VALIDATION", "1")
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=60.0,
        limit=1,
    )
    assert code == 1
    rows = _read_rows(root)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "unknown"
    assert row["validation_status"] == "unknown"
    assert row["safe_complete_success"] == "0"
    attempt_dir = root / row["attempt_dir"]
    # 没有输入验证记录；completion 即使自称 ok 也不得晋级。
    assert not (attempt_dir / "input_validation.json").exists()
    completion = json.loads(
        (attempt_dir / "completion.json").read_text(encoding="utf-8")
    )
    assert completion["status"] == "ok"


def test_completion_then_timeout_is_terminal_failure(tmp_path, monkeypatch):
    """完整 ok completion 先落盘、随后超时：判定 timeout 而非成功。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_TIMEOUT_AFTER_COMPLETION", "1")
    monkeypatch.setenv("R1D_FAKE_SLEEP_AFTER", "5.0")
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=0.6,
        limit=1,
    )
    # timeout 是计划内终态，不是基础设施错误。
    assert code == 0
    rows = _read_rows(root)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "timeout"
    assert row["validation_status"] == "validated"
    assert row["error_kind"] == "timeout"
    # 完整证据保留诊断（known），但主成功列必须为 0。
    assert row["diagnostic_status"] == "known"
    assert row["safe_complete_success"] == "0"
    attempt_dir = root / row["attempt_dir"]
    completion = json.loads(
        (attempt_dir / "completion.json").read_text(encoding="utf-8")
    )
    assert completion["status"] == "ok"
    resolution = json.loads(
        (attempt_dir / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution["effective_status"] == "timeout"
    assert resolution["validation_status"] == "validated"

    # resume 必须继续认为失败，且不新开 attempt。
    monkeypatch.delenv("R1D_FAKE_TIMEOUT_AFTER_COMPLETION")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    rows = _read_rows(root)
    first_task_id = rows[0]["task_id"]
    first_task_rows = [row for row in rows if row["task_id"] == first_task_id]
    assert len(first_task_rows) == 1
    assert first_task_rows[0]["status"] == "timeout"
    assert sorted(
        path.name for path in (root / "raw" / first_task_id).glob("attempt-*")
    ) == ["attempt-0001"]


def test_timeout_without_validation_without_completion_is_unknown(
    tmp_path, monkeypatch
):
    """S4：超时且无输入验证、未写 completion 时只能 unknown（保留原场景）。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_NO_VALIDATION", "1")
    monkeypatch.setenv("R1D_FAKE_SLEEP", "5.0")
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=0.5,
        limit=1,
    )
    assert code == 1
    rows = _read_rows(root)
    assert len(rows) == 1
    assert rows[0]["status"] == "unknown"
    assert rows[0]["validation_status"] == "unknown"
    attempt_dir = root / rows[0]["attempt_dir"]
    resolution = json.loads(
        (attempt_dir / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution["timed_out"] is True
    assert resolution["validation_status"] == "unknown"


def test_no_evidence_completion_is_invalid(tmp_path, monkeypatch):
    """completion 声称 ok 但缺证据：verify 必须隔离为 invalid 并阻断晋级。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_NO_EVIDENCE", "1")
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=60.0,
        limit=1,
    )
    assert code == 1
    rows = _read_rows(root)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "invalid"
    assert row["error_kind"] == "artifact_integrity_error"
    assert "证据" in row["error"]
    assert (root / row["attempt_dir"] / "scheduler_error.json").is_file()


def test_scan_recovers_crashed_attempt_as_interrupted(tmp_path, monkeypatch):
    """协调器崩溃（resolution 未落盘）：恢复为 interrupted 并新开 attempt。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    rows = _read_rows(root)
    first_attempt = root / rows[0]["attempt_dir"]
    # 模拟"子进程正常结束但协调器在写判定前崩溃"。
    (first_attempt / "attempt_resolution.json").unlink()
    (root / "journal.jsonl").unlink()
    (root / "results.csv").unlink()

    assert (
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    resolution = json.loads(
        (first_attempt / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution["effective_status"] == "interrupted"
    assert resolution["reason"] == "coordinator_crashed_recovery"
    assert resolution["validation_status"] == "validated"
    # 崩溃 attempt 不被猜测为正常退出，必须新开 attempt 重新执行。
    attempts = sorted((root / "raw").glob("*/attempt-*"))
    assert [path.name for path in attempts] == ["attempt-0001", "attempt-0002"]
    rows = _read_rows(root)
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["attempt_id"] == "attempt-0002"


def test_scan_rejects_still_running_process(tmp_path, monkeypatch):
    """process.json 显示进程仍存活时，resume 必须拒绝并发。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    tasks = read_tasks(root / config.paths["tasks"] / "P0.jsonl")
    task_dir = root / "raw" / tasks[0].task_id
    attempt_dir = task_dir / "attempt-0001"
    attempt_dir.mkdir(parents=True)
    (attempt_dir / "process.json").write_text(
        json.dumps(
            {
                "schema": "r1d_tuning_process_v1",
                "pid": os.getpid(),
                "started_utc": "2026-01-01T00:00:00+00:00",
                "state": "running",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SchedulerError, match="拒绝并发"):
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )


def test_resume_with_existing_resolution_still_rejects_live_tree(tmp_path: Path) -> None:
    """RV2/RV1-SP01 残留：既有运行判定不能绕过存活/未确认清理门禁。

    旧调度器只在 resolution 缺失时才调用 scan；attempt 已有判定且
    进程组仍存活（leader 已死但后代活）时会被直接复用。这里保留有效
    resolution、清掉 journal/results，再伪造 running marker，resume 必须
    拒绝并发而不是凭旧判定续跑。
    """
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    episode_command = [sys.executable, str(fake)]
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=episode_command,
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    rows = _read_rows(root)
    attempt_dir = root / rows[0]["attempt_dir"]
    assert (attempt_dir / "attempt_resolution.json").is_file()
    # 模拟“崩溃恢复复核”：保留既有判定，清空 journal/results 后重扫。
    (root / "journal.jsonl").unlink()
    (root / "results.csv").unlink()
    (attempt_dir / "process.json").write_text(
        json.dumps(
            {
                "schema": "r1d_tuning_process_v1",
                "pid": os.getpid(),
                "started_utc": "2026-01-01T00:00:00+00:00",
                "state": "running",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SchedulerError, match="拒绝并发"):
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=episode_command,
            timeout_s=60.0,
            limit=1,
        )


def _write_unconfirmed_process_marker(attempt_dir: Path, *, pid: int) -> None:
    """写 running + 无 pgid + cleanup_error 的 process.json（RV3-SP01 marker）。"""
    (attempt_dir / "process.json").write_text(
        json.dumps(
            {
                "schema": "r1d_tuning_process_v1",
                "pid": pid,
                "started_utc": "2026-01-01T00:00:00+00:00",
                "state": "running",
                "cleanup_error": "清理未确认：无法捕获所属进程组",
            }
        ),
        encoding="utf-8",
    )


def test_resume_blocks_missing_pgid_unconfirmed_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01：resume 遇无 pgid+cleanup_error（leader 已死）必须拒绝并发。

    覆盖“保留既有有效 resolution”与“无 resolution”两种情形：门禁先于读取/
    复用既有判定，拒绝时不得覆盖既有判定、不得写 journal/results 行、
    不得新开 attempt。
    """
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    episode_command = [sys.executable, str(fake)]
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=episode_command,
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    rows = _read_rows(root)
    attempt_dir = root / rows[0]["attempt_dir"]
    resolution_path = attempt_dir / "attempt_resolution.json"
    assert resolution_path.is_file()
    resolution_before = resolution_path.read_bytes()
    # 模拟“子进程已死但清理未确认”的崩溃恢复现场：清空 journal/results 后重扫。
    (root / "journal.jsonl").unlink()
    (root / "results.csv").unlink()
    leader_pid = 123456
    _write_unconfirmed_process_marker(attempt_dir, pid=leader_pid)

    # 精确 mock：只对 marker 中登记的 leader pid 返回“已退出”。
    real_pid_is_alive = episode_process._pid_is_alive

    def _liveness(pid: int) -> bool:
        if pid == leader_pid:
            return False
        return real_pid_is_alive(pid)

    monkeypatch.setattr(episode_process, "_pid_is_alive", _liveness)

    def _resume() -> int:
        """以 resume 方式重跑同一 campaign（期望抛 SchedulerError）。"""
        return run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=episode_command,
            timeout_s=60.0,
            limit=1,
        )

    # 段 A：保留既有有效 resolution，仍拒绝并发且不覆盖原判定。
    with pytest.raises(SchedulerError, match="拒绝并发"):
        _resume()
    assert resolution_path.read_bytes() == resolution_before
    assert not (root / "journal.jsonl").exists()
    assert not (root / "results.csv").exists()
    attempts = sorted((root / "raw").glob("*/attempt-*"))
    assert [path.name for path in attempts] == ["attempt-0001"]

    # 段 B：无既有 resolution 同样阻断，不得凭空写判定或新开 attempt。
    resolution_path.unlink()
    with pytest.raises(SchedulerError, match="拒绝并发"):
        _resume()
    assert not resolution_path.exists()
    assert not (root / "journal.jsonl").exists()
    assert not (root / "results.csv").exists()
    attempts = sorted((root / "raw").glob("*/attempt-*"))
    assert [path.name for path in attempts] == ["attempt-0001"]


def _crash_recovery_attempt(
    root: Path, task, *, attempt: str = "attempt-0001"
) -> Path:
    """在 campaign root 下建一个崩溃恢复场景的 attempt 目录（无运行判定）。"""
    attempt_dir = root / "raw" / task.task_id / attempt
    attempt_dir.mkdir(parents=True, exist_ok=True)
    return attempt_dir


def _read_resolution(attempt_dir: Path) -> dict:
    """读取 attempt 的运行判定并断言存在。"""
    resolution = read_attempt_resolution(attempt_dir)
    assert resolution is not None
    return resolution


def test_crash_recovery_unvalidated_input_is_invalid_not_interrupted(tmp_path):
    """R2-02：崩溃恢复遇到 validated=False 的输入必须隔离为 invalid。"""
    config, root = _make_campaign(tmp_path)
    task = read_tasks(root / config.paths["tasks"] / "P0.jsonl")[0]
    attempt_dir = _crash_recovery_attempt(root, task)
    validation_path = write_input_validation(
        task,
        attempt_dir,
        validated=False,
        failure_reason="frozen input changed",
        source="validation_failed",
    )
    original = validation_path.read_bytes()

    result = scan_existing_attempt(task, attempt_dir)

    resolution = _read_resolution(attempt_dir)
    assert resolution["effective_status"] == "invalid"
    assert resolution["validation_status"] == "invalid"
    assert resolution["error_kind"] == "input_integrity_error"
    assert "coordinator_crashed_recovery" in resolution["reason"]
    assert "input_validation_integrity_error" in resolution["reason"]
    assert "frozen input changed" in resolution["reason"]
    # 调度器消费的非终态映射仍是 interrupted，但元数据必须说明 invalid。
    assert result.status == "interrupted"
    assert result.execution_metadata["effective_status"] == "invalid"
    assert result.execution_metadata["error_kind"] == "input_integrity_error"
    # 原始输入验证文件不得被删除或改写。
    assert validation_path.is_file()
    assert validation_path.read_bytes() == original
    record = read_input_validation(attempt_dir)
    assert record is not None
    assert record["validated"] is False


def test_runner_crash_recovery_blocks_unvalidated_input_without_relaunch(
    tmp_path,
):
    """R2-02：真实 runner resume 遇到 unvalidated 输入必须阻断、不重开 attempt。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    task = read_tasks(root / config.paths["tasks"] / "P0.jsonl")[0]
    attempt_dir = _crash_recovery_attempt(root, task)
    write_input_validation(
        task,
        attempt_dir,
        validated=False,
        failure_reason="frozen input changed",
        source="validation_failed",
    )

    code = run_campaign(
        config,
        workers=1,
        resume=True,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=60.0,
        limit=1,
    )
    assert code == 1
    resolution = _read_resolution(attempt_dir)
    assert resolution["effective_status"] == "invalid"
    assert resolution["validation_status"] == "invalid"
    assert resolution["error_kind"] == "input_integrity_error"
    # blocked_invalid：不得启动新 attempt，也不得伪造成功行。
    attempts = sorted((root / "raw" / task.task_id).glob("attempt-*"))
    assert [path.name for path in attempts] == ["attempt-0001"]
    rows = _read_rows(root)
    assert len(rows) == 1
    row = rows[0]
    assert row["attempt_id"] == "attempt-0001"
    assert row["status"] == "invalid"
    assert row["validation_status"] == "invalid"
    assert row["error_kind"] == "input_integrity_error"
    assert row["recovered"] == "1"


def test_extractor_marks_crash_recovered_unvalidated_input_invalid(tmp_path):
    """R2-02：extractor 必须把崩溃恢复的 unvalidated 输入标 invalid 且不晋级。"""
    from scripts.extract.extract_r1d_tuning_results import (
        load_campaign_data,
        summarize_campaign,
    )

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    task = read_tasks(root / config.paths["tasks"] / "P0.jsonl")[0]
    attempt_dir = root / "raw" / task.task_id / "attempt-0001"
    record = read_input_validation(attempt_dir)
    assert record is not None
    # 模拟“输入验证失败已落盘、协调器在写判定前崩溃”：删掉旧判定/CSV/journal，
    # 保留原 completion，把输入验证改写为 validated=False 后 resume。
    (attempt_dir / "attempt_resolution.json").unlink()
    write_input_validation(
        task,
        attempt_dir,
        input_manifest_hash=record.get("input_manifest_hash"),
        validated=False,
        failure_reason="frozen input changed",
        source="validation_failed",
    )
    (root / "journal.jsonl").unlink()
    (root / "results.csv").unlink()

    assert (
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 1
    )
    catalog_path = root / "catalog.json"
    assert catalog_path.is_file()
    data = load_campaign_data(catalog_path, "P0")
    row = next(item for item in data.rows if item["task_id"] == task.task_id)
    assert row["status"] == "invalid"
    assert row["validation_status"] == "invalid"
    assert row["error_kind"] == "input_integrity_error"
    assert task.task_id in data.completion_status["invalid_task_ids"]
    assert data.phase_closed is False

    summary = summarize_campaign(catalog_path, "P0")
    assert summary["phase_closed"] is False
    assert task.task_id in summary["completion_status"]["invalid_task_ids"]
    assert summary["stage"]["P0"]["status"] == "progress"
    # 诊断阶段 P0 且阶段未闭合：不得产生任何晋级决策文件。
    decisions_dir = root / "decisions"
    assert not decisions_dir.exists() or not list(decisions_dir.glob("*.json"))


def test_crash_recovery_missing_input_still_interrupted_or_unknown(tmp_path):
    """R2-02：真实缺失 input_validation 仍为 interrupted/unknown，不得猜 invalid。"""
    config, root = _make_campaign(tmp_path)
    task = read_tasks(root / config.paths["tasks"] / "P0.jsonl")[0]

    # 1) 空 attempt（worker 未写任何标记）：非终态 interrupted，不写伪造判定。
    empty = _crash_recovery_attempt(root, task, attempt="attempt-0001")
    result = scan_existing_attempt(task, empty)
    assert result.status == "interrupted"
    assert result.failure_reason == "empty_attempt"
    assert not (empty / "attempt_resolution.json").exists()

    # 2) 有已结束 process marker 但真实缺 input_validation/completion：
    #    仍是 interrupted/unknown（非 invalid），不得把缺失当成损坏。
    marked = _crash_recovery_attempt(root, task, attempt="attempt-0002")
    (marked / "process.json").write_text(
        json.dumps(
            {
                "schema": "r1d_tuning_process_v1",
                "pid": None,
                "started_utc": "2026-01-01T00:00:00+00:00",
                "state": "finished",
                "finished_utc": "2026-01-01T00:00:01+00:00",
                "exit_code": None,
                "timed_out": False,
                "interrupted": False,
                "wall_time_s": 0.0,
                "error": None,
            }
        ),
        encoding="utf-8",
    )
    scan_existing_attempt(task, marked)
    resolution = _read_resolution(marked)
    assert resolution["effective_status"] == "interrupted"
    assert resolution["validation_status"] == "unknown"
    assert resolution["effective_status"] != "invalid"
    assert resolution["validation_status"] != "invalid"


# ---------------------------------------------------------------------------
# S5 独立具名用例（plan L71）：超时 / 重评分 / 运行判定缺失与摘要冲突
# ---------------------------------------------------------------------------


def _first_task_and_attempt(config, root: Path):
    """读取 P0 任务与首条 CSV 行，返回 (tasks, row, task, attempt_dir)。"""
    tasks = read_tasks(root / config.paths["tasks"] / "P0.jsonl")
    rows = _read_rows(root)
    assert rows, "results.csv 不能为空"
    row = rows[0]
    task = next(item for item in tasks if item.task_id == row["task_id"])
    attempt_dir = root / row["attempt_dir"]
    return tasks, row, task, attempt_dir


def _fake_episode_identity(task, attempt_dir: Path) -> dict[str, str]:
    """构造 S2 证据读取所需的六键 identity。"""
    return {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": attempt_dir.name,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": task.task_payload_sha256,
    }


def test_timeout_after_validated_input_is_terminal_failure(
    tmp_path, monkeypatch
):
    """命名用例：输入已验证后的子进程超时是有效终态失败，不晋级。"""
    from scripts.exp.r1d_tuning_evidence import verify_attempt_evidence
    from scripts.exp.r1d_tuning_gates import phase_completion_status

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_SLEEP", "5.0")
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=0.5,
        limit=1,
    )
    # timeout 是计划内终态，不是基础设施 error。
    assert code == 0
    _tasks, row, task, attempt_dir = _first_task_and_attempt(config, root)
    assert row["status"] == "timeout"
    assert row["validation_status"] == "validated"
    assert row["error_kind"] == "timeout"
    assert row["safe_complete_success"] == "0"
    resolution = json.loads(
        (attempt_dir / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution["effective_status"] == "timeout"
    assert resolution["validation_status"] == "validated"
    assert resolution["timed_out"] is True
    canonical = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert canonical["validation_status"] == "validated"
    assert canonical["status"] == "timeout"
    assert canonical["success"] is False
    status = phase_completion_status([task], [row])
    assert status["phase_closed"] is False
    assert task.task_id in status["unknown_task_ids"]


def test_timeout_without_validation_is_unknown(tmp_path, monkeypatch):
    """命名用例：无输入验证记录的超时只能 unknown，completion 自称 ok 也不成功。"""
    from scripts.exp.r1d_tuning_evidence import verify_attempt_evidence
    from scripts.exp.r1d_tuning_gates import phase_completion_status

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_NO_VALIDATION", "1")
    monkeypatch.setenv("R1D_FAKE_TIMEOUT_AFTER_COMPLETION", "1")
    monkeypatch.setenv("R1D_FAKE_SLEEP_AFTER", "5.0")
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=0.6,
        limit=1,
    )
    # unknown 阻断阶段，基础设施结果码为 1。
    assert code == 1
    _tasks, row, task, attempt_dir = _first_task_and_attempt(config, root)
    assert row["status"] == "unknown"
    assert row["validation_status"] == "unknown"
    assert row["safe_complete_success"] == "0"
    # completion 即使自称 ok，也不能被当作成功或已观测失败。
    completion = json.loads(
        (attempt_dir / "completion.json").read_text(encoding="utf-8")
    )
    assert completion["status"] == "ok"
    resolution = json.loads(
        (attempt_dir / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution["validation_status"] == "unknown"
    assert resolution["timed_out"] is True
    canonical = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert canonical["status"] == "unknown"
    assert canonical["validation_status"] == "unknown"
    assert canonical["success"] is False
    assert canonical["diagnostic_status"] == "unknown"
    status = phase_completion_status([task], [row])
    assert status["phase_closed"] is False
    assert status["status_counts"].get("failed", 0) == 0
    assert task.task_id in status["unknown_task_ids"]
    assert task.task_id not in status["missing_task_ids"]


def test_completion_then_timeout_resume_keeps_failure(tmp_path, monkeypatch):
    """命名用例：先写 ok completion 再超时，resume 仍为 timeout 且旧记录不变。"""
    from scripts.exp.r1d_tuning_evidence import verify_attempt_evidence

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_TIMEOUT_AFTER_COMPLETION", "1")
    monkeypatch.setenv("R1D_FAKE_SLEEP_AFTER", "5.0")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=0.6,
            limit=1,
        )
        == 0
    )
    _tasks, row, task, attempt_dir = _first_task_and_attempt(config, root)
    assert row["status"] == "timeout"
    completion_path = attempt_dir / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert completion["status"] == "ok"
    completion_sha = hashlib.sha256(completion_path.read_bytes()).hexdigest()
    resolution_path = attempt_dir / "attempt_resolution.json"
    resolution_sha = hashlib.sha256(resolution_path.read_bytes()).hexdigest()

    monkeypatch.delenv("R1D_FAKE_TIMEOUT_AFTER_COMPLETION")
    monkeypatch.setenv("R1D_FAKE_SLEEP_AFTER", "0.0")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    rows = _read_rows(root)
    # resume 不得把 timeout 升级为 ok，也不得新增 attempt。
    task_rows = [item for item in rows if item["task_id"] == task.task_id]
    assert len(task_rows) == 1
    assert task_rows[0]["status"] == "timeout"
    assert task_rows[0]["safe_complete_success"] == "0"
    attempts = sorted(path.name for path in attempt_dir.parent.glob("attempt-*"))
    assert attempts == ["attempt-0001"]
    # 旧 completion / 运行判定逐字节不变（摘要一致）。
    assert hashlib.sha256(completion_path.read_bytes()).hexdigest() == completion_sha
    assert hashlib.sha256(resolution_path.read_bytes()).hexdigest() == resolution_sha
    canonical = verify_attempt_evidence(task, completion_path)
    assert canonical["status"] == "timeout"
    assert canonical["diagnostic_status"] == "known"
    assert canonical["success"] is False


def test_failed_evaluation_requires_full_rescore(tmp_path, monkeypatch):
    """命名用例：failed 必须有完整证据且重评分全字典相等，篡改后必须抛错。"""
    from scripts.exp import r1d_tuning_evidence as evidence_module
    from scripts.exp.r1d_tuning_evidence import (
        read_evaluation_evidence,
        verify_attempt_evidence,
    )
    from scripts.exp.r1d_tuning_schema import atomic_write_json
    from src.sim.episode.assessment.scoring import evaluate_evidence

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_FAILED", "1")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    _tasks, row, task, attempt_dir = _first_task_and_attempt(config, root)
    assert row["status"] == "failed"
    assert row["validation_status"] == "validated"
    assert row["diagnostic_status"] == "known"
    assert row["safe_complete_success"] == "0"
    completion_path = attempt_dir / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert completion["status"] == "failed"
    canonical = verify_attempt_evidence(task, completion_path)
    assert canonical["status"] == "failed"
    assert canonical["success"] is False

    # 独立重评分：读回证据 → evaluate_evidence 必须与 completion 的 evaluation.json 全字典相等。
    evidence, protocol = read_evaluation_evidence(
        attempt_dir,
        identity=_fake_episode_identity(task, attempt_dir),
        artifacts=completion["artifacts"],
    )
    rescored = evaluate_evidence(evidence, protocol)
    recorded = json.loads(
        (attempt_dir / "evaluation.json").read_text(encoding="utf-8")
    )
    assert rescored == recorded

    # 篡改一：只改 NPZ 数组但不更新 completion 摘要 → 证据链摘要校验失败。
    npz_path = attempt_dir / "evidence.npz"
    with np.load(npz_path, allow_pickle=False) as handle:
        arrays = {name: handle[name].copy() for name in handle.files}
    arrays["X"][0, 0] = float(arrays["X"][0, 0]) + 1.0
    np.savez(npz_path, **arrays)
    with pytest.raises(evidence_module.EvidenceIntegrityError):
        verify_attempt_evidence(task, completion_path)

    # 篡改二：完整链（更新 completion artifact 摘要并重建运行判定绑定）后，
    # 必须由“重评分与 evaluation.json 不一致”抛出错误，绝不降级为普通 failed。
    npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    completion["artifacts"]["evidence_npz"]["sha256"] = npz_sha
    completion["artifacts"]["evidence_npz"]["size"] = npz_path.stat().st_size
    atomic_write_json(completion_path, completion)
    resolution_path = attempt_dir / "attempt_resolution.json"
    resolution_path.unlink()
    evidence_module.write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": attempt_dir.name,
            "input_validation_sha256": hashlib.sha256(
                (attempt_dir / "input_validation.json").read_bytes()
            ).hexdigest(),
            "completion_sha256": hashlib.sha256(
                completion_path.read_bytes()
            ).hexdigest(),
            "exit_code": 0,
            "timed_out": False,
            "interrupted": False,
            "effective_status": "failed",
            "validation_status": "validated",
            "error_kind": None,
            "reason": None,
        },
    )
    with pytest.raises(evidence_module.EvidenceIntegrityError, match="重评分"):
        verify_attempt_evidence(task, completion_path)

    # 篡改三：改 evidence.json 的运行指标但不更新摘要 → 摘要校验失败。
    evidence_json_path = attempt_dir / "evidence.json"
    payload = json.loads(evidence_json_path.read_text(encoding="utf-8"))
    payload["run_metrics"]["mpc_done"] = not payload["run_metrics"]["mpc_done"]
    atomic_write_json(evidence_json_path, payload)
    with pytest.raises(evidence_module.EvidenceIntegrityError):
        verify_attempt_evidence(task, completion_path)


def test_resolution_missing_never_promotes_completion(tmp_path):
    """命名用例：运行判定缺失时 ok completion 只能 unknown，阶段不闭合、不写决策。"""
    from scripts.exp import r1d_tuning_gates as gates
    from scripts.exp.r1d_tuning_evidence import verify_attempt_evidence
    from scripts.extract.extract_r1d_tuning_results import (
        load_campaign_data,
        summarize_campaign,
        write_results_csv,
    )

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    _tasks, row, task, attempt_dir = _first_task_and_attempt(config, root)
    assert row["status"] == "ok"
    # 删除运行判定；completion 仍然存在且自称 ok。
    (attempt_dir / "attempt_resolution.json").unlink()
    assert (attempt_dir / "completion.json").is_file()
    canonical = verify_attempt_evidence(task, attempt_dir / "completion.json")
    assert canonical["status"] == "unknown"
    assert canonical["validation_status"] == "unknown"
    assert canonical["success"] is False
    assert canonical["diagnostic_status"] == "unknown"
    assert canonical["failure_reason"] == "resolution_missing"
    assert canonical["completion_status"] is None

    data = load_campaign_data(root / "catalog.json", "P0")
    assert data.phase_closed is False
    status = gates.phase_completion_status(
        list(data.tasks), [data.selected[item.task_id] for item in data.tasks]
    )
    assert status["phase_closed"] is False
    # 提取器把未验证行标为 verified=False，归入 unverified 计数（status_counts 仍记 unknown）。
    assert task.task_id in status["unverified_task_ids"]
    assert status["status_counts"].get("unknown") == 1
    # 提取后的 CSV 不能出现该任务成功。
    out_csv = tmp_path / "extracted" / "results.csv"
    write_results_csv(out_csv, data)
    with out_csv.open(encoding="utf-8", newline="") as handle:
        extracted = list(csv.DictReader(handle))
    target_rows = [
        item for item in extracted if item["task_id"] == task.task_id
    ]
    assert target_rows
    assert all(item["status"] != "ok" for item in target_rows)
    assert all(item["safe_complete_success"] in ("0", "") for item in target_rows)
    # 未闭合阶段不产生正式决策文件。
    summary = summarize_campaign(root / "catalog.json", "P0")
    assert summary["phase_closed"] is False
    assert not list((root / "decisions").glob("*.json"))
    assert "selected" not in summary.get("stage", {}).get("P0", {})


def test_resolution_digest_conflict_blocks_phase(tmp_path, monkeypatch):
    """命名用例：运行判定摘要/绑定冲突必须报错阻断，不能当普通失败。"""
    from scripts.exp import r1d_tuning_evidence as evidence_module
    from scripts.exp import r1d_tuning_gates as gates
    from scripts.exp.r1d_tuning_schema import atomic_write_json
    from scripts.extract.extract_r1d_tuning_results import load_campaign_data

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    _tasks, row, task, attempt_dir = _first_task_and_attempt(config, root)
    assert row["status"] == "ok"
    resolution_path = attempt_dir / "attempt_resolution.json"
    completion_path = attempt_dir / "completion.json"

    # 一、摘要自洽但与实际 completion 摘要冲突（绑定校验必须抛错）。
    payload = json.loads(resolution_path.read_text(encoding="utf-8"))
    payload["completion_sha256"] = "0" * 64
    payload["record_sha256"] = evidence_module._record_digest(
        payload, record_field="record_sha256"
    )
    atomic_write_json(resolution_path, payload)
    with pytest.raises(
        evidence_module.EvidenceIntegrityError, match="绑定|摘要"
    ):
        evidence_module.verify_attempt_evidence(task, completion_path)

    # 二、改内容但不更新 record_sha256：读取/verify 必须抛证据完整性错误。
    payload = json.loads(resolution_path.read_text(encoding="utf-8"))
    payload["effective_status"] = "failed"
    atomic_write_json(resolution_path, payload)
    with pytest.raises(evidence_module.EvidenceIntegrityError):
        evidence_module.read_attempt_resolution(attempt_dir)
    with pytest.raises(evidence_module.EvidenceIntegrityError):
        evidence_module.verify_attempt_evidence(task, completion_path)
    # extractor 将其隔离为 invalid（不采信、不晋级），而非当普通失败。
    data = load_campaign_data(root / "catalog.json", "P0")
    invalid_rows = [
        item
        for item in data.rows
        if item["task_id"] == task.task_id
        and item.get("validation_status") == "invalid"
    ]
    assert invalid_rows and all(item.get("verified") is False for item in invalid_rows)
    assert data.phase_closed is False
    status = gates.phase_completion_status(
        list(data.tasks), [data.selected[item.task_id] for item in data.tasks]
    )
    assert status["phase_closed"] is False
    # runner 的 resume 扫描必须阻断（SchedulerError），不能忽略冲突继续跑。
    with pytest.raises(SchedulerError):
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
    # 冲突未修复前不得凭空产生阶段决策或伪造冻结通过。
    assert not list((root / "decisions").glob("*.json"))
    with pytest.raises(gates.FreezeError):
        gates.validate_freeze(root / "reports" / "freeze.json")


# ---------------------------------------------------------------------------
# R1-04 / R1-06 / R1-09 / R1-10：统一展开计划、停止模式、limit 与取消/resume
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _pin_fake_code_identity(monkeypatch):
    """把门禁代码身份固定为测试身份（A 切片新 P0 门禁会比对真实 git）。

    旧 gates 没有该符号；``raising=False`` 让 fixture 在 A/C 落地前后都能用。
    """
    from scripts.exp import r1d_tuning_gates as gates

    monkeypatch.setattr(
        gates,
        "collect_code_identity",
        lambda *args, **kwargs: dict(FAKE_CODE_IDENTITY),
        raising=False,
    )


def _campaign_candidate_ids(root: Path) -> dict[str, tuple[str, ...]]:
    """从已物化的 P0 记录读取各模式候选 ID，不重跑候选生成。

    物化时 ``manifests/P0.materialized.json`` 的 ``candidate_ids`` 按
    ``r1d_tuning_cases._expand_phase`` 的生成顺序记录各模式候选。生成规则
    保证每个模式第 0 项是 baseline（``generate_candidates`` 的 docstring 与
    ``preflight`` 的 ``candidates[0].is_baseline`` 检查）；这里再从磁盘读
    第 0 项对应的 ``candidates/<id>.json`` 的 ``is_baseline`` 做交叉验证，
    避免 manifest 结构或生成顺序变化时测试静默选错 baseline。

    Args:
        root: 本测试刚物化得到的 campaign 根目录。

    Returns:
        各模式的候选 ID 元组，顺序与生成顺序一致（第 0 项为 baseline）。

    Raises:
        TypeError: ``candidate_ids`` 不是字典结构。
        ValueError: 物化记录缺少候选，或首项不是 baseline。
    """
    manifest_path = root / "manifests" / "P0.materialized.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_ids = payload.get("candidate_ids")
    if not isinstance(raw_ids, dict):
        raise TypeError(f"P0 物化记录缺少 candidate_ids：{manifest_path}")
    candidate_ids: dict[str, tuple[str, ...]] = {}
    for mode in MODES:
        raw = raw_ids.get(mode)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"P0 物化记录缺少 {mode} 候选：{manifest_path}")
        ids = tuple(str(candidate_id) for candidate_id in raw)
        candidate_ids[mode] = ids
        baseline_path = root / "candidates" / f"{ids[0]}.json"
        baseline_payload = json.loads(
            baseline_path.read_text(encoding="utf-8")
        )
        if baseline_payload.get("is_baseline") is not True:
            raise ValueError(
                f"P0 候选顺序假设失效（首项不是 baseline）：{baseline_path}"
            )
    return candidate_ids


def _p2_selected(
    candidate_ids: dict[str, tuple[str, ...]],
) -> dict[str, list[str]]:
    """为每个模式选第一个非 baseline 候选，构成合法 P2 决策。

    ``candidate_ids`` 由 :func:`_campaign_candidate_ids` 从物化记录读出，
    按生成顺序排列且第 0 项已从磁盘验证为 baseline，因此
    ``candidate_ids[mode][1]`` 就是该模式第一个非 baseline 候选。

    Args:
        candidate_ids: 各模式的候选 ID 元组。

    Returns:
        各模式选中的候选 ID 列表（每模式 1 个）。
    """
    selected: dict[str, list[str]] = {}
    for mode in MODES:
        ids = candidate_ids.get(mode, ())
        if len(ids) < 2:
            raise ValueError(f"{mode} 候选不足，无法选非 baseline 候选")
        selected[mode] = [ids[1]]
    return selected


def _patch_p2_modules(monkeypatch, selected: dict[str, list[str]]):
    """只替换跨模块 I/O：决策文件读取、前序规范行、门禁启动校验。

    返回 ``captured`` 字典，记录 runner 传给门禁的 ``previous_rows``。
    """
    from scripts.exp import r1d_tuning_cases as cases_module
    from scripts.exp import r1d_tuning_evidence as evidence_module
    from scripts.exp import r1d_tuning_gates as gates

    def _fake_decision(campaign, phase, *, root=None):
        del campaign, phase, root
        return {mode: list(selected.get(mode, [])) for mode in MODES}

    monkeypatch.setattr(
        cases_module, "_decision_selected_for_phase", _fake_decision
    )
    monkeypatch.setattr(
        evidence_module,
        "collect_phase_canonical_rows",
        lambda *args, **kwargs: [],
        raising=False,
    )
    captured: dict[str, object] = {}

    def _fake_validate_phase_start(
        config,
        root,
        phase,
        tasks,
        *,
        workers,
        timeout_s,
        repo_root=None,
        previous_rows=None,
    ):
        del config, root, phase, tasks, workers, timeout_s, repo_root
        captured["previous_rows"] = previous_rows
        return {
            "previous": "P1",
            "decision": {
                "selected": {
                    mode: list(selected.get(mode, [])) for mode in MODES
                },
                "source_evidence_sha256": "0" * 64,
            },
            "decision_sha256": "1" * 64,
        }

    monkeypatch.setattr(
        gates, "validate_phase_start", _fake_validate_phase_start
    )
    return captured


def _prime_p2(
    config: CampaignConfig,
    root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selected: dict[str, list[str]],
) -> tuple[CampaignConfig, Path, Path, list[TaskSpec], dict[str, Any]]:
    """在已物化的 campaign root 上构造合法 P2 准备状态。

    调用方先经 :func:`_make_campaign` 物化一次 P0，并用
    :func:`_campaign_candidate_ids` / :func:`_p2_selected` 从同一 root 的
    物化记录派生 selected；本函数不再重复物化 campaign，只写 fake 回合
    脚本、清空 P1 任务清单（停止语义）、替换跨模块 I/O，并用真实
    ``build_tasks`` 生成本阶段任务清单。

    Args:
        config: 已加载的 campaign 配置（来自 :func:`_make_campaign`）。
        root: 本测试唯一的 campaign 根目录（来自 :func:`_make_campaign`）。
        tmp_path: pytest 临时目录，用于写 fake 回合脚本。
        monkeypatch: pytest monkeypatch，用于替换跨模块 I/O。
        selected: 各模式的决策选中候选 ID 列表。

    Returns:
        ``(config, root, fake, tasks, captured)``；``captured`` 由
        :func:`_patch_p2_modules` 返回，用于断言门禁收到的前序规范行。
    """
    from scripts.exp import r1d_tuning_cases as cases_module

    fake = _write_fake_episode(tmp_path)
    tasks_dir = root / config.paths["tasks"]
    # P2 门禁需要已物化的 P1 任务清单；空清单代表前一阶段停止（合法）。
    (tasks_dir / "P1.jsonl").write_text("", encoding="utf-8")
    captured = _patch_p2_modules(monkeypatch, selected)
    tasks = cases_module.build_tasks(
        config, "P2", selected_candidates=selected, root=root
    )
    write_tasks(tasks_dir / "P2.jsonl", tasks)
    return config, root, fake, tasks, captured


def _run(
    config,
    root: Path,
    fake: Path,
    *,
    phase: str,
    dry_run: bool = False,
    resume: bool = False,
    limit: int | None = None,
    timeout_s: float = 60.0,
):
    """调用调度器的小包装，统一注入 fake 单回合脚本。"""
    return run_campaign(
        config,
        workers=1,
        resume=resume,
        phase=phase,
        campaign_root=root,
        dry_run=dry_run,
        episode_command=[sys.executable, str(fake)],
        timeout_s=timeout_s,
        limit=limit,
    )


def test_p2_decision_selected_plus_baseline_dry_run_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-04：P2 决策 selected 非空时展开为 baseline+selected，合法通过。"""
    config, root = _make_campaign(tmp_path)
    candidate_ids = _campaign_candidate_ids(root)
    selected = _p2_selected(candidate_ids)
    config, root, fake, tasks, captured = _prime_p2(
        config, root, tmp_path, monkeypatch, selected
    )
    assert captured == {}
    code = _run(config, root, fake, phase="P2", dry_run=True)
    assert code == 0
    # 门禁必须收到前序阶段规范行（空列表也要显式传入，不能是 None）。
    assert captured["previous_rows"] == []
    for mode in MODES:
        mode_candidates = {
            task.candidate_id for task in tasks if task.mode == mode
        }
        # 计划 = baseline + 决策 selected（去重、baseline 在前）；baseline 即
        # 物化记录中该模式候选顺序的第 0 项。
        assert mode_candidates == {
            candidate_ids[mode][0],
            selected[mode][0],
        }


def test_p2_missing_candidate_case_pair_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-04/R1-10：少一个 candidate×case 配对（非整候选缺失）必须拒绝。"""
    config, root = _make_campaign(tmp_path)
    candidate_ids = _campaign_candidate_ids(root)
    selected = _p2_selected(candidate_ids)
    config, root, fake, tasks, _captured = _prime_p2(
        config, root, tmp_path, monkeypatch, selected
    )
    # 只删一个 (candidate, case) 任务，保留同候选其他 case → 数量不对。
    write_tasks(
        root / config.paths["tasks"] / "P2.jsonl", tasks[:1] + tasks[2:]
    )
    with pytest.raises(SchedulerError, match="任务数|多重集"):
        _run(config, root, fake, phase="P2", dry_run=True)


def test_p2_mismatched_tuples_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-04/R1-10：任务文件整批合法但元组错配（另一组候选）必须拒绝。"""
    config, root = _make_campaign(tmp_path)
    candidate_ids = _campaign_candidate_ids(root)
    selected_a = _p2_selected(candidate_ids)
    # manifest 第 1、2 项都是非 baseline：A 取第 1 项，B 取第 2 项。
    selected_b = {mode: [candidate_ids[mode][2]] for mode in MODES}
    assert selected_a != selected_b
    config, root, fake, tasks_a, _captured = _prime_p2(
        config, root, tmp_path, monkeypatch, selected_a
    )
    assert tasks_a
    # 运行时的决策/计划切到 B：任务文件本身合法，但 tuple 集合与计划错配。
    _patch_p2_modules(monkeypatch, selected_b)
    with pytest.raises(SchedulerError, match="多重集|任务数"):
        _run(config, root, fake, phase="P2", dry_run=True)


def test_p2_decision_selected_mismatch_plan_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-04：门禁返回的 decision.selected 必须等于计划候选去掉 baseline。"""
    config, root = _make_campaign(tmp_path)
    candidate_ids = _campaign_candidate_ids(root)
    selected = _p2_selected(candidate_ids)
    config, root, fake, _tasks, _captured = _prime_p2(
        config, root, tmp_path, monkeypatch, selected
    )
    from scripts.exp import r1d_tuning_gates as gates

    # 前两个非 baseline 候选（manifest 第 1、2 项）与计划 selected 不同。
    wrong = {mode: list(candidate_ids[mode][1:3]) for mode in MODES}

    def _wrong_decision(
        config: CampaignConfig,
        root: Path,
        phase: str,
        tasks: list[TaskSpec],
        **kwargs: Any,
    ) -> dict[str, Any]:
        del config, root, phase, tasks, kwargs
        return {
            "previous": "P1",
            "decision": {
                "selected": {mode: list(wrong[mode]) for mode in MODES},
                "source_evidence_sha256": "0" * 64,
            },
            "decision_sha256": "1" * 64,
        }

    monkeypatch.setattr(gates, "validate_phase_start", _wrong_decision)
    with pytest.raises(SchedulerError, match="selected 与展开计划"):
        _run(config, root, fake, phase="P2", dry_run=True)


def test_p2_stopped_mode_expands_zero_tasks_other_mode_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-09：一个模式停止→该模式 0 任务；另一模式仍跑满 baseline+selected。"""
    config, root = _make_campaign(tmp_path)
    candidate_ids = _campaign_candidate_ids(root)
    selected = _p2_selected(candidate_ids)
    selected["torque"] = []
    config, root, fake, tasks, captured = _prime_p2(
        config, root, tmp_path, monkeypatch, selected
    )
    code = _run(config, root, fake, phase="P2", dry_run=True)
    assert code == 0
    assert captured["previous_rows"] == []
    assert tasks
    assert {task.mode for task in tasks} == {"position"}
    plans = {
        mode: {task.candidate_id for task in tasks if task.mode == mode}
        for mode in MODES
    }
    baseline = {mode: candidate_ids[mode][0] for mode in MODES}
    assert plans["torque"] == set()
    assert plans["position"] == {baseline["position"], selected["position"][0]}


def test_p2_all_modes_stopped_returns_zero_without_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-09：两模式都停止→展开 0 任务，直接返回 0，不启动任何子进程。"""
    config, root = _make_campaign(tmp_path)
    # 所有模式停止时 selected 必须是空列表（不是缺省/None）。候选仍从物化
    # 记录读取并断言存在，排除“候选缺失”造成的伪停止。
    candidate_ids = _campaign_candidate_ids(root)
    assert all(len(candidate_ids[mode]) >= 2 for mode in MODES)
    selected = {mode: [] for mode in MODES}
    config, root, fake, tasks, captured = _prime_p2(
        config, root, tmp_path, monkeypatch, selected
    )
    assert tasks == []
    code = _run(config, root, fake, phase="P2", dry_run=False)
    assert code == 0
    assert captured["previous_rows"] == []
    assert not (root / "results.csv").exists()
    assert not (root / "journal.jsonl").exists()
    raw = root / "raw"
    assert not list(raw.iterdir()) if raw.is_dir() else True


def test_limit_only_caps_execution_not_plan(tmp_path, monkeypatch):
    """R1-04：--limit 只限制本次执行，manifest 的计划任务数仍是全集。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    code = run_campaign(
        config,
        workers=1,
        resume=False,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=60.0,
        limit=1,
    )
    assert code == 0
    manifest = json.loads(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["planned_task_count"] == 100
    assert manifest["task_count"] == 100
    assert manifest["counts"]["ok"] == 1
    assert len(_read_rows(root)) == 1


def test_keyboard_interrupt_marks_interrupted_and_resume_recovers(
    tmp_path, monkeypatch
):
    """R1-03/R1-06：Ctrl-C→interrupted 行（非 execution_error），resume 补跑。"""
    import _thread
    import threading
    import time

    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_SLEEP", "5.0")
    # 不能再用固定 1.0s 计时器：阶段门禁/物化耗时是机器负载相关的，慢机上
    # 中断可能早于 _run_locked 进入 writer 上下文，导致没有任何 attempt 启动、
    # 也就不存在 results.csv；该竞争会让本测试伪失败。也不能只等第一个
    # attempt 目录出现：目录在子进程真正启动、输入验证落盘之前就已创建，
    # 且 _thread.interrupt_main() 是异步投递的（主线程阻塞在 wait 上时要等
    # 它返回才生效）。孤立运行时子进程写 input_validation.json（约 110ms）
    # 快于中断投递（约 210-260ms），全量负载下子进程启动变慢就会越过投递
    # 窗口，取消落在“目录已建、输入验证未落盘”的间隙；interrupted 判定的
    # validation_status 按合同只能是 unknown，于是本测试伪失败。
    # 因此把中断边界定在“attempt 已具备可核验的输入验证事实”：等
    # input_validation.json 落盘且 validated is True 后再中断。语义不变
    # （中断在途 attempt；此时 R1D_FAKE_SLEEP=5.0 仍未结束），结果确定。
    stop_polling = threading.Event()

    def _interrupt_after_first_attempt_starts() -> None:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            attempt_dir = next((root / "raw").glob("*/attempt-*"), None)
            if attempt_dir is not None:
                try:
                    validation = json.loads(
                        (attempt_dir / "input_validation.json").read_text(
                            encoding="utf-8"
                        )
                    )
                except (OSError, ValueError):
                    validation = {}
                if validation.get("validated") is True:
                    _thread.interrupt_main()
                    return
            if stop_polling.wait(0.01):
                return
        _thread.interrupt_main()  # 兜底：超时仍中断，让断言暴露真实问题

    interrupter = threading.Thread(
        target=_interrupt_after_first_attempt_starts, daemon=True
    )
    interrupter.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            run_campaign(
                config,
                workers=1,
                resume=False,
                phase="P0",
                campaign_root=root,
                episode_command=[sys.executable, str(fake)],
                timeout_s=30.0,
                limit=2,
            )
    finally:
        stop_polling.set()
        interrupter.join(timeout=5.0)
    rows = _read_rows(root)
    assert len(rows) == 1  # 第二个任务尚未启动，不得出行
    assert rows[0]["status"] == "interrupted"
    assert rows[0]["error_kind"] != "execution_error"
    manifest = json.loads(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["validation"]["interrupted"] >= 1
    assert manifest["planned_task_count"] == 100
    task_id = rows[0]["task_id"]
    attempt_dir = root / rows[0]["attempt_dir"]
    resolution = json.loads(
        (attempt_dir / "attempt_resolution.json").read_text(encoding="utf-8")
    )
    assert resolution["effective_status"] == "interrupted"
    assert resolution["validation_status"] == "validated"

    monkeypatch.setenv("R1D_FAKE_SLEEP", "0.01")
    code = run_campaign(
        config,
        workers=1,
        resume=True,
        phase="P0",
        campaign_root=root,
        episode_command=[sys.executable, str(fake)],
        timeout_s=30.0,
        limit=2,
    )
    assert code == 0
    resumed = _read_rows(root)
    statuses = {
        (row["task_id"], row["attempt_id"]): row["status"] for row in resumed
    }
    assert statuses[(task_id, "attempt-0001")] == "interrupted"
    assert statuses[(task_id, "attempt-0002")] == "ok"
    # 旧 interrupted 判定保留，不被 resume 覆盖。
    assert json.loads(
        (attempt_dir / "attempt_resolution.json").read_text(encoding="utf-8")
    )["effective_status"] == "interrupted"


def test_resume_detects_corruption_after_first_terminal_attempt(
    tmp_path, monkeypatch
):
    """R1-06：首个终态之后又损坏的 attempt 仍须阻断阶段晋级。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_SLEEP", "0.01")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 0
    )
    task_id = _read_rows(root)[0]["task_id"]
    # 第二个 attempt 损坏：必须在 resume 扫描时被发现，不能停在首个终态。
    monkeypatch.setenv("R1D_FAKE_INVALID", "1")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=False,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 1
    )
    monkeypatch.delenv("R1D_FAKE_INVALID")
    assert (
        run_campaign(
            config,
            workers=1,
            resume=True,
            phase="P0",
            campaign_root=root,
            episode_command=[sys.executable, str(fake)],
            timeout_s=60.0,
            limit=1,
        )
        == 1
    )
    attempts = sorted(
        path.name for path in (root / "raw" / task_id).iterdir()
    )
    assert attempts == ["attempt-0001", "attempt-0002"]
    rows = _read_rows(root)
    by_attempt = {(row["task_id"], row["attempt_id"]): row for row in rows}
    assert by_attempt[(task_id, "attempt-0001")]["status"] == "ok"
    assert by_attempt[(task_id, "attempt-0002")]["status"] == "invalid"



def _manifest_validation_count(root: Path, name: str) -> int:
    """读取 manifest.json 的 validation 统计（runner 阻断语义的权威口径）。"""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return int(manifest["validation"][name])


def _attempt_names(root: Path) -> list[str]:
    """按名字排序返回所有任务的 attempt 目录名（跨任务相同编号无影响）。"""
    return sorted(path.name for path in (root / "raw").glob("*/attempt-*"))


def _patch_execute_attempt(monkeypatch) -> list[str]:
    """替换真实回合执行器：一旦被调用即记录并抛错，用于证明未重跑。"""
    executed: list[str] = []

    def _must_not_run(*args, **kwargs):
        executed.append("called")
        raise RuntimeError("BAD_ATTEMPT_RELAUNCHED")

    monkeypatch.setattr(runner_module, "_execute_attempt", _must_not_run)
    return executed


def test_runner_blocks_interrupted_attempt_with_corrupt_input_validation_before_relaunch(
    tmp_path, monkeypatch
):
    """R2-01：中断 attempt 的 input_validation 被覆盖后，resume 必须阻断且不重跑。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_INTERRUPTED", "1")
    assert _run(config, root, fake, phase="P0", limit=1) == 0
    rows = _read_rows(root)
    assert [row["status"] for row in rows] == ["interrupted"]
    _tasks, _row, task, attempt_dir = _first_task_and_attempt(config, root)
    input_path = attempt_dir / "input_validation.json"
    assert input_path.is_file()
    assert read_input_validation(attempt_dir) is not None

    # 旧中断记录的输入证明被替换：底层 verifier 必须先拒绝该 attempt。
    broken = "{}"
    input_path.write_text(broken, encoding="utf-8")
    with pytest.raises(EvidenceIntegrityError):
        verify_attempt_evidence(task, attempt_dir / "completion.json")

    monkeypatch.delenv("R1D_FAKE_INTERRUPTED")
    executed = _patch_execute_attempt(monkeypatch)
    assert _run(config, root, fake, phase="P0", resume=True, limit=1) == 1
    assert executed == []
    assert _attempt_names(root) == ["attempt-0001"]
    assert _manifest_validation_count(root, "invalid") == 1
    # 损坏记录与旧完成证据都保留，等待人工处置，不得被洗掉。
    assert input_path.read_text(encoding="utf-8") == broken
    assert (attempt_dir / "completion.json").is_file()
    assert (attempt_dir / "attempt_resolution.json").is_file()


def test_verifier_rejects_corrupt_declared_artifact_on_unknown_attempt(
    tmp_path, monkeypatch
):
    """R2-01：unknown attempt 已声明的证据产物损坏时，verifier/runner 都不得降级。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_NO_VALIDATION", "1")
    assert _run(config, root, fake, phase="P0", limit=1) == 1
    rows = _read_rows(root)
    assert [row["status"] for row in rows] == ["unknown"]
    assert [row["validation_status"] for row in rows] == ["unknown"]
    _tasks, _row, task, attempt_dir = _first_task_and_attempt(config, root)
    completion = json.loads(
        (attempt_dir / "completion.json").read_text(encoding="utf-8")
    )
    assert {"evidence_json", "evidence_npz"} <= set(completion["artifacts"])
    npz_path = attempt_dir / "evidence.npz"
    original = npz_path.read_bytes()
    npz_path.write_bytes(original + b"tamper")

    with pytest.raises(EvidenceIntegrityError):
        verify_attempt_evidence(task, attempt_dir / "completion.json")

    monkeypatch.delenv("R1D_FAKE_NO_VALIDATION")
    executed = _patch_execute_attempt(monkeypatch)
    assert _run(config, root, fake, phase="P0", resume=True, limit=1) == 1
    assert executed == []
    assert _attempt_names(root) == ["attempt-0001"]
    assert _manifest_validation_count(root, "invalid") == 1
    # 半成品保留：损坏的 NPZ 不被删除/重写。
    assert npz_path.read_bytes() == original + b"tamper"
    assert (attempt_dir / "completion.json").is_file()


def test_runner_blocks_later_corrupt_attempt_after_valid_terminal(
    tmp_path, monkeypatch
):
    """R2-01：首个合法终态之后损坏的 attempt 仍须阻断阶段，不新开 attempt。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_SLEEP", "0.01")
    assert _run(config, root, fake, phase="P0", limit=1) == 0
    task_id = _read_rows(root)[0]["task_id"]

    monkeypatch.setenv("R1D_FAKE_INVALID", "1")
    assert _run(config, root, fake, phase="P0", resume=False, limit=1) == 1
    monkeypatch.delenv("R1D_FAKE_INVALID")

    executed = _patch_execute_attempt(monkeypatch)
    assert _run(config, root, fake, phase="P0", resume=True, limit=1) == 1
    assert executed == []
    assert _attempt_names(root) == ["attempt-0001", "attempt-0002"]
    assert _manifest_validation_count(root, "invalid") == 1
    by_attempt = {
        (row["task_id"], row["attempt_id"]): row["status"]
        for row in _read_rows(root)
    }
    assert by_attempt[(task_id, "attempt-0001")] == "ok"
    assert by_attempt[(task_id, "attempt-0002")] == "invalid"


def test_runner_relaunches_legit_interrupted_attempt_without_declared_artifacts(
    tmp_path, monkeypatch
):
    """R2-01：合法中断且未声明产物时，resume 仍应补跑新 attempt（不误判 invalid）。"""
    config, root = _make_campaign(tmp_path)
    fake = _write_fake_episode(tmp_path)
    monkeypatch.setenv("R1D_FAKE_INTERRUPTED", "1")
    assert _run(config, root, fake, phase="P0", limit=1) == 0
    rows = _read_rows(root)
    assert [row["status"] for row in rows] == ["interrupted"]
    attempt_dir = root / rows[0]["attempt_dir"]
    completion = json.loads(
        (attempt_dir / "completion.json").read_text(encoding="utf-8")
    )
    assert completion["artifacts"] == {}
    resolution = read_attempt_resolution(attempt_dir)
    assert resolution is not None
    assert resolution["interrupted"] is True

    monkeypatch.delenv("R1D_FAKE_INTERRUPTED")
    original = runner_module._execute_attempt
    executed: list[str] = []

    def _spy(*args, **kwargs):
        executed.append("called")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner_module, "_execute_attempt", _spy)
    assert _run(config, root, fake, phase="P0", resume=True, limit=1) == 0
    assert len(executed) == 1
    assert _attempt_names(root) == ["attempt-0001", "attempt-0002"]
    assert {row["status"] for row in _read_rows(root)} == {
        "interrupted",
        "ok",
    }
    assert _manifest_validation_count(root, "invalid") == 0
