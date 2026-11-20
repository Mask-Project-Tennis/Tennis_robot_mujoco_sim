"""T2 调度器测试：mock 单回合、并发上限、超时、resume、锁与错误隔离。"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp.episode_process import (
    CompletionValidationError,
    episode_environment,
    validate_artifact_manifest,
)
from scripts.exp.r1d_tuning_cases import materialize_campaign
from scripts.exp.r1d_tuning_schema import load_campaign
from scripts.exp.run_catalog import load_catalog
from scripts.exp.run_r1d_tuning import (
    RAW_CSV_FIELDS,
    CoordinatorLock,
    CoordinatorLockError,
    run_campaign,
)

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"

FAKE_EPISODE = r'''
"""T2 测试用假回合：写 completion，不导入 MuJoCo。"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--tasks", type=Path, required=True)
parser.add_argument("--task-id", required=True)
parser.add_argument("--attempt-dir", type=Path, required=True)
args = parser.parse_args()
args.attempt_dir.mkdir(parents=True, exist_ok=True)
started = datetime.now(timezone.utc).isoformat()
started_perf = time.time()
attempt_id = args.attempt_dir.name

concurrency_dir = os.environ.get("R1D_FAKE_CONCURRENCY_DIR")
if concurrency_dir:
    loop_dir = Path(concurrency_dir)
    loop_dir.mkdir(parents=True, exist_ok=True)
    (loop_dir / (str(os.getpid()) + ".start")).write_text(
        str(started_perf), encoding="utf-8"
    )

sleep_s = float(os.environ.get("R1D_FAKE_SLEEP", "0.02"))
time.sleep(sleep_s)

if concurrency_dir:
    (Path(concurrency_dir) / (str(os.getpid()) + ".end")).write_text(
        str(time.time()), encoding="utf-8"
    )

if os.environ.get("R1D_FAKE_INVALID") == "1":
    (args.attempt_dir / "completion.json").write_text(
        "{not valid json", encoding="utf-8"
    )
    raise SystemExit(0)

artifact = args.attempt_dir / "trajectory.bin"
artifact.write_bytes(b"r1d-tuning-t2")
interrupted = os.environ.get("R1D_FAKE_INTERRUPTED") == "1"
payload = {
    "schema_version": "r1d_tuning_attempt_v1",
    "task_id": args.task_id,
    "attempt_id": attempt_id,
    "status": "interrupted" if interrupted else "ok",
    "failure_reason": "interrupted by test" if interrupted else None,
    "metrics": {
        "safe_complete_success": False if interrupted else True,
        "total_steps": 500,
        "safe_steps": 500,
    },
    "artifacts": {
        "trajectory": {
            "path": artifact.name,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "size": artifact.stat().st_size,
        }
    },
    "wall_time_s": max(0.0, time.time() - started_perf),
    "started_utc": started,
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "execution_metadata": {"fake": True, "exit_code": 0},
}
tmp = args.attempt_dir / "completion.json.tmp"
tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
os.replace(tmp, args.attempt_dir / "completion.json")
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
        config, paths={**config.paths, "root": str(tmp_path / "campaigns")}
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
    """损坏 completion 必须记为 error，不能覆盖原件或自动成功。"""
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
    assert rows[0]["status"] == "error"
    assert "completion" in rows[0]["error"]
    attempt_dir = root / rows[0]["attempt_dir"]
    assert (attempt_dir / "completion.json").read_text(
        encoding="utf-8"
    ) == "{not valid json"
    assert (attempt_dir / "scheduler_error.json").is_file()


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
    assert RAW_CSV_FIELDS[-1] == "recovered"
