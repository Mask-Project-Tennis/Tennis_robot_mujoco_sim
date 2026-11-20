"""T2 有界多 worker 调度器：单写入者 journal/CSV、resume 与协调器锁。

设计要点（对应施工方案 §6.5 / T2）：

- 主进程用有界 ``ThreadPoolExecutor`` 管理 ``Popen``，线程只等待，不仿真；
- 每个回合一个独立子进程，worker 只写自己的 ``attempt-XXXX/``；
- 主进程验证 completion 后才写 ``journal.jsonl`` / ``results.csv``；
- 同一 campaign root 只允许一个协调器持锁；
- 超时从子进程实际启动时刻计算，POSIX 杀进程组、Windows 用 Job Object；
- ``--dry-run`` 只验证本阶段清单，不启动仿真。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Self

from scripts.exp.episode_process import (
    CompletionValidationError,
    ProcessOutcome,
    ProcessRegistry,
    build_episode_command,
    episode_environment,
    run_episode_subprocess,
    save_scheduler_error,
    validate_completion,
    write_infrastructure_completion,
)
from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    PHASES,
    AttemptResult,
    CampaignConfig,
    TaskSpec,
    atomic_write_json,
    canonical_json,
    code_identity_digest,
    load_campaign,
    read_tasks,
    sha256_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EPISODE_SCRIPT = Path(__file__).with_name("_run_r1d_tuning_episode.py")

#: T2 原始结果列；T3 再在其上生成统计表（不在这里伪造科学排名）。
RAW_CSV_FIELDS: tuple[str, ...] = (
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


class SchedulerError(RuntimeError):
    """调度器前置条件、清单或状态机错误。"""


class CoordinatorLockError(SchedulerError):
    """同一 campaign root 已有协调器持锁。"""


class JournalError(SchedulerError):
    """journal 损坏或字段冲突。"""


@dataclass
class TaskRecord:
    """一次 attempt 的调度结果；主线程据此写 journal/CSV。"""

    task: TaskSpec
    attempt_id: str
    attempt_dir: Path
    result: AttemptResult
    outcome: ProcessOutcome | None = None
    error: str | None = None
    recovered: bool = False


def _utc_now() -> str:
    """返回带时区的 UTC ISO 时间。"""
    return datetime.now(timezone.utc).isoformat()


def resolve_campaign_root(
    config: CampaignConfig, campaign_root: Path | str | None = None
) -> Path:
    """解析 campaign 根目录；默认是 ``<paths.root>/<campaign_id>``。"""
    if campaign_root is not None:
        return Path(campaign_root)
    base = Path(config.paths["root"])
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return base / config.campaign_id


def phase_tasks_path(
    config: CampaignConfig, root: Path, phase: str
) -> Path:
    """返回某阶段的不可变任务清单路径。"""
    if phase not in PHASES:
        raise SchedulerError(f"未知阶段：{phase!r}")
    return root / config.paths["tasks"] / f"{phase}.jsonl"


class CoordinatorLock:
    """campaign root 单协调器锁（PID/身份/心跳写入 JSON）。"""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.path = self.root / "coordinator.lock"
        self._file: Any = None
        self._locked = False

    def __enter__(self) -> Self:
        """非阻塞获取锁；失败说明另一个协调器仍存活。"""
        self.root.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(
                    self._file.fileno(), msvcrt.LK_NBLCK, 1
                )
            else:
                import fcntl

                fcntl.flock(
                    self._file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
        except OSError as exc:
            self._file.close()
            self._file = None
            raise CoordinatorLockError(
                f"campaign root 已有协调器持锁：{self.path}"
            ) from exc
        self._locked = True
        payload = {
            "schema": "r1d_tuning_coordinator_lock_v1",
            "pid": os.getpid(),
            "hostname": os.uname().nodename if hasattr(os, "uname") else "",
            "campaign_root": str(self.root),
            "acquired_utc": _utc_now(),
        }
        self._file.seek(0)
        self._file.truncate()
        self._file.write(canonical_json(payload))
        self._file.flush()
        os.fsync(self._file.fileno())
        return self

    def __exit__(self, *exc_info: object) -> None:
        """释放锁并关闭文件；锁文件保留供审计。"""
        if self._file is not None:
            try:
                if self._locked:
                    if os.name == "nt":
                        import msvcrt

                        self._file.seek(0)
                        msvcrt.locking(
                            self._file.fileno(), msvcrt.LK_UNLCK, 1
                        )
                    else:
                        import fcntl

                        fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
            finally:
                self._file.close()
                self._file = None
                self._locked = False


class JournalWriter:
    """单写入者 JSONL journal；每条记录 flush + fsync。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")  # noqa: SIM115

    def append(self, payload: Mapping[str, Any]) -> None:
        """追加一行规范 JSON 并落盘。"""
        self._file.write(canonical_json(dict(payload)) + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())

    def close(self) -> None:
        """关闭 journal。"""
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def load_journal_keys(path: Path) -> set[tuple[str, str]]:
    """读取已有 journal 的 ``(task_id, attempt_id)`` 键。"""
    keys: set[tuple[str, str]] = set()
    path = Path(path)
    if not path.is_file():
        return keys
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise JournalError(
                f"journal 第 {line_number} 行不是合法 JSON：{exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise JournalError(
                f"journal 第 {line_number} 行不是对象"
            )
        task_id = payload.get("task_id")
        attempt_id = payload.get("attempt_id")
        if not isinstance(task_id, str) or not isinstance(attempt_id, str):
            raise JournalError(
                f"journal 第 {line_number} 行缺少 task_id/attempt_id"
            )
        keys.add((task_id, attempt_id))
    return keys


class ResultWriter:
    """单写入者 results.csv；已有行按 ``(task_id, attempt_id)`` 去重。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: set[tuple[str, str]] = set()
        if self.path.is_file() and self.path.stat().st_size > 0:
            with self.path.open(
                "r", encoding="utf-8", newline=""
            ) as existing:
                reader = csv.DictReader(existing)
                if tuple(reader.fieldnames or ()) != RAW_CSV_FIELDS:
                    raise JournalError(
                        f"results.csv 表头不符合 T2 契约：{self.path}"
                    )
                for row in reader:
                    self._keys.add(
                        (row.get("task_id", ""), row.get("attempt_id", ""))
                    )
            mode = "a"
            write_header = False
        else:
            mode = "w"
            write_header = True
        self._file = open(  # noqa: SIM115
            self.path, mode, encoding="utf-8", newline=""
        )
        self._writer = csv.DictWriter(
            self._file, fieldnames=list(RAW_CSV_FIELDS)
        )
        if write_header:
            self._writer.writeheader()
            self._file.flush()

    def append(self, row: Mapping[str, Any]) -> bool:
        """追加一行；已存在则跳过并返回 False。"""
        key = (str(row["task_id"]), str(row["attempt_id"]))
        if key in self._keys:
            return False
        self._writer.writerow({field: row.get(field, "") for field in RAW_CSV_FIELDS})
        self._file.flush()
        os.fsync(self._file.fileno())
        self._keys.add(key)
        return True

    def close(self) -> None:
        """关闭 CSV。"""
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _attempt_number(name: str) -> int | None:
    """从 ``attempt-0001`` 解析序号。"""
    if not name.startswith("attempt-"):
        return None
    try:
        return int(name.split("-", 1)[1])
    except ValueError:
        return None


def _attempt_dirs(task_dir: Path) -> list[Path]:
    """按序号返回已有 attempt 目录。"""
    if not task_dir.is_dir():
        return []
    items: list[tuple[int, Path]] = []
    for path in task_dir.iterdir():
        if not path.is_dir():
            continue
        number = _attempt_number(path.name)
        if number is not None:
            items.append((number, path))
    items.sort(key=lambda item: item[0])
    return [path for _, path in items]


def _next_attempt_number(task_dir: Path) -> int:
    """返回下一个 attempt 序号；不覆盖旧 attempt。"""
    numbers = [
        number
        for number in (_attempt_number(path.name) for path in _attempt_dirs(task_dir))
        if number is not None
    ]
    return max(numbers, default=0) + 1


def _find_terminal_attempt(
    task_dir: Path, task: TaskSpec
) -> tuple[Path | None, AttemptResult | None, str | None]:
    """查找最早的可用终态；interrupted 继续向后找，损坏 completion 报错。"""
    for attempt_dir in _attempt_dirs(task_dir):
        completion = attempt_dir / "completion.json"
        if not completion.is_file():
            continue
        try:
            loaded = AttemptResult.load(completion)
        except Exception as exc:  # noqa: BLE001 - 损坏 JSON/字段类型都按隔离错误处理
            return attempt_dir, None, f"completion.json 无法解析：{exc}"
        if loaded.status == "interrupted":
            continue
        if not loaded.is_terminal:
            return attempt_dir, None, f"completion 状态未知：{loaded.status!r}"
        try:
            result = validate_completion(attempt_dir, task, attempt_dir.name)
        except CompletionValidationError as exc:
            return attempt_dir, None, str(exc)
        return attempt_dir, result, None
    return None, None, None


def _relative(path: Path, root: Path) -> str:
    """尽量返回相对 campaign root 的可搬移路径。"""
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def _safe_success_value(result: AttemptResult) -> str:
    """把主指标转成 CSV 友好的 ``1``/``0``/空。"""
    if "safe_complete_success" not in result.metrics:
        return ""
    return "1" if bool(result.metrics["safe_complete_success"]) else "0"


def _row_from_result(
    task: TaskSpec,
    attempt_dir: Path,
    root: Path,
    result: AttemptResult,
    *,
    error: str = "",
    recovered: bool = False,
) -> dict[str, Any]:
    """把 AttemptResult 转成 journal/CSV 共用行。"""
    completion_path = attempt_dir / "completion.json"
    return {
        "task_id": task.task_id,
        "attempt_id": attempt_dir.name,
        "phase": task.phase,
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
        "status": result.status,
        "failure_reason": result.failure_reason or "",
        "safe_complete_success": _safe_success_value(result),
        "wall_time_s": ""
        if result.wall_time_s is None
        else f"{result.wall_time_s:.6f}",
        "exit_code": result.execution_metadata.get("exit_code", ""),
        "attempt_dir": _relative(attempt_dir, root),
        "completion_path": _relative(completion_path, root)
        if completion_path.exists()
        else "",
        "error": error,
        "recovered": "1" if recovered else "0",
    }


def _journal_payload(row: Mapping[str, Any], *, recovered: bool) -> dict[str, Any]:
    """给 CSV 行附加 journal 元数据。"""
    return {
        "schema": "r1d_tuning_journal_v1",
        **dict(row),
        "recovered": bool(recovered),
        "recorded_utc": _utc_now(),
    }


def _synthetic_error_result(
    task: TaskSpec,
    *,
    attempt_id: str,
    reason: str,
    outcome: ProcessOutcome | None,
) -> AttemptResult:
    """构造内存中的错误结果；用于无法保存 completion 的损坏/冲突场景。"""
    return AttemptResult(
        schema_version=ATTEMPT_SCHEMA_VERSION,
        task_id=task.task_id,
        attempt_id=attempt_id,
        status="error",
        failure_reason=reason,
        metrics={"safe_complete_success": False},
        artifacts={},
        wall_time_s=None if outcome is None else outcome.wall_time_s,
        started_utc=None if outcome is None else outcome.started_utc,
        finished_utc=None if outcome is None else outcome.finished_utc,
        execution_metadata={
            "scheduler": "r1d_tuning_t2",
            "exit_code": None if outcome is None else outcome.exit_code,
            "timed_out": None if outcome is None else outcome.timed_out,
        },
    )


def _execute_attempt(
    task: TaskSpec,
    *,
    attempt_number: int,
    root: Path,
    tasks_path: Path,
    episode_command: Sequence[str],
    timeout_s: float,
    env: Mapping[str, str],
    registry: ProcessRegistry,
) -> TaskRecord:
    """在一个 worker 线程里启动/等待一个回合；线程本身不做仿真。"""
    attempt_id = f"attempt-{attempt_number:04d}"
    attempt_dir = task.attempt_dir(root, attempt_number)
    try:
        attempt_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        reason = f"attempt 目录已存在，拒绝覆盖：{attempt_dir}"
        return TaskRecord(
            task=task,
            attempt_id=attempt_id,
            attempt_dir=attempt_dir,
            result=_synthetic_error_result(
                task, attempt_id=attempt_id, reason=reason, outcome=None
            ),
            error=reason,
        )

    command = build_episode_command(
        episode_command,
        tasks_path=tasks_path,
        task_id=task.task_id,
        attempt_dir=attempt_dir,
    )
    outcome = run_episode_subprocess(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        timeout_s=timeout_s,
        stdout_path=attempt_dir / "stdout.log",
        stderr_path=attempt_dir / "stderr.log",
        registry=registry,
    )
    completion = attempt_dir / "completion.json"
    if completion.is_file():
        try:
            result = validate_completion(attempt_dir, task, attempt_id)
        except CompletionValidationError as exc:
            reason = f"invalid completion: {exc}"
            save_scheduler_error(
                attempt_dir,
                task=task,
                attempt_id=attempt_id,
                reason=reason,
                outcome=outcome,
            )
            return TaskRecord(
                task=task,
                attempt_id=attempt_id,
                attempt_dir=attempt_dir,
                result=_synthetic_error_result(
                    task, attempt_id=attempt_id, reason=reason, outcome=outcome
                ),
                outcome=outcome,
                error=reason,
            )
        if outcome.timed_out:
            reason = "completion 已写但子进程超时，按 timeout 隔离"
            save_scheduler_error(
                attempt_dir,
                task=task,
                attempt_id=attempt_id,
                reason=reason,
                outcome=outcome,
            )
            return TaskRecord(
                task=task,
                attempt_id=attempt_id,
                attempt_dir=attempt_dir,
                result=_synthetic_error_result(
                    task, attempt_id=attempt_id, reason=reason, outcome=outcome
                ),
                outcome=outcome,
                error=reason,
            )
        return TaskRecord(
            task=task,
            attempt_id=attempt_id,
            attempt_dir=attempt_dir,
            result=result,
            outcome=outcome,
            error=outcome.error or "",
        )

    status = "timeout" if outcome.timed_out else "error"
    reason = outcome.error or "子进程未写 completion.json"
    result = write_infrastructure_completion(
        attempt_dir,
        task=task,
        attempt_id=attempt_id,
        status=status,
        failure_reason=reason,
        outcome=outcome,
    )
    if result is None:
        reason = f"无法写入基础设施 completion：{reason}"
        result = _synthetic_error_result(
            task, attempt_id=attempt_id, reason=reason, outcome=outcome
        )
        save_scheduler_error(
            attempt_dir,
            task=task,
            attempt_id=attempt_id,
            reason=reason,
            outcome=outcome,
        )
    return TaskRecord(
        task=task,
        attempt_id=attempt_id,
        attempt_dir=attempt_dir,
        result=result,
        outcome=outcome,
        error=reason,
    )


def _check_phase_inputs(
    config: CampaignConfig, root: Path, phase: str, tasks: Sequence[TaskSpec]
) -> None:
    """dry-run 的阶段输入检查；P4 额外要求锁参记录。"""
    if not tasks:
        raise SchedulerError(f"{phase} 任务清单为空")
    if len({task.task_id for task in tasks}) != len(tasks):
        raise SchedulerError(f"{phase} 任务清单出现重复 task_id")
    if any(task.phase != phase for task in tasks):
        raise SchedulerError(f"{phase} 任务清单混入其他阶段")
    if phase == "P4":
        lock_record = root / "decisions" / "P4_lock.json"
        if not lock_record.is_file():
            raise SchedulerError(
                f"P4 dry-run 需要锁参记录：{lock_record}"
            )


def _write_manifest(
    config: CampaignConfig,
    root: Path,
    phase: str,
    tasks: Sequence[TaskSpec],
    tasks_path: Path,
    counts: Mapping[str, int],
    *,
    workers: int,
    timeout_s: float,
    resume: bool,
    limit: int | None,
    started_utc: str,
) -> dict[str, Any]:
    """写阶段 run manifest（T2 的 catalog.manifest_path）。"""
    manifest = {
        "schema": "r1d_tuning_run_manifest_v1",
        "campaign_id": config.campaign_id,
        "phase": phase,
        "task_count": len(tasks),
        "task_file": _relative(tasks_path, root),
        "task_file_sha256": sha256_file(tasks_path),
        "counts": dict(counts),
        "workers": workers,
        "timeout_s": timeout_s,
        "resume": resume,
        "limit": limit,
        "started_utc": started_utc,
        "finished_utc": _utc_now(),
        "code_identity_hash": code_identity_digest(config.code_identity),
        "evaluation_protocol_hash": config.evaluation_protocol.hash,
        "candidate_ids": sorted({task.candidate_id for task in tasks}),
        "case_ids": sorted({task.case_id for task in tasks}),
    }
    atomic_write_json(root / "manifest.json", manifest)
    return manifest


def _write_catalog(
    config: CampaignConfig,
    root: Path,
    phase: str,
    manifest: Mapping[str, Any],
) -> None:
    """写 RunCatalog v1（路径相对 run_root，整棵 campaign 可搬移）。"""
    payload = {
        "schema_version": 1,
        "synthetic": False,
        "robot_id": "unitree_r1d",
        "run_root": ".",
        "data_root": ".",
        "runs_csv": "results.csv",
        "manifest_path": "manifest.json",
        "path_base": "run_root",
        "source_sets": {"r1d_v12_tuning": phase},
        "generated_utc": _utc_now(),
        "config_hash": code_identity_digest(config.code_identity),
        "manifest_schema": manifest["schema"],
    }
    atomic_write_json(root / "catalog.json", payload)


def _run_locked(
    config: CampaignConfig,
    *,
    root: Path,
    phase: str,
    tasks_path: Path,
    tasks: Sequence[TaskSpec],
    workers: int,
    resume: bool,
    episode_command: Sequence[str],
    timeout_s: float,
    limit: int | None,
) -> int:
    """持锁后的主流程；主线程是 journal/CSV 的唯一写入者。"""
    started_utc = _utc_now()
    journal_path = root / "journal.jsonl"
    csv_path = root / "results.csv"
    journal_keys = load_journal_keys(journal_path)
    counts: Counter[str] = Counter()
    jobs: list[tuple[TaskSpec, int]] = []

    with JournalWriter(journal_path) as journal, ResultWriter(csv_path) as csv_writer:
        for task in tasks:
            task_dir = root / "raw" / task.task_id
            terminal_dir, result, error = _find_terminal_attempt(task_dir, task)
            if resume and terminal_dir is not None:
                if result is not None:
                    row = _row_from_result(
                        task, terminal_dir, root, result, recovered=True
                    )
                    key = (task.task_id, terminal_dir.name)
                    if key not in journal_keys:
                        journal.append(_journal_payload(row, recovered=True))
                        journal_keys.add(key)
                    csv_writer.append(row)
                    counts["skipped"] += 1
                    continue
                # 损坏/冲突的 completion：隔离报错，不自动选成功。
                synthetic = _synthetic_error_result(
                    task,
                    attempt_id=terminal_dir.name,
                    reason=error or "completion 损坏",
                    outcome=None,
                )
                row = _row_from_result(
                    task,
                    terminal_dir,
                    root,
                    synthetic,
                    error=error or "completion 损坏",
                    recovered=True,
                )
                key = (task.task_id, terminal_dir.name)
                if key not in journal_keys:
                    journal.append(_journal_payload(row, recovered=True))
                    journal_keys.add(key)
                csv_writer.append(row)
                counts["error"] += 1
                continue
            jobs.append((task, _next_attempt_number(task_dir)))

        if limit is not None:
            jobs = jobs[: max(0, int(limit))]
        if jobs:
            registry = ProcessRegistry()
            env = episode_environment(PROJECT_ROOT)
            futures: list[Future[TaskRecord]] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for task, attempt_number in jobs:
                    futures.append(
                        pool.submit(
                            _execute_attempt,
                            task,
                            attempt_number=attempt_number,
                            root=root,
                            tasks_path=tasks_path,
                            episode_command=episode_command,
                            timeout_s=timeout_s,
                            env=env,
                            registry=registry,
                        )
                    )
                try:
                    for future in as_completed(futures):
                        record = future.result()
                        row = _row_from_result(
                            record.task,
                            record.attempt_dir,
                            root,
                            record.result,
                            error=record.error or "",
                            recovered=record.recovered,
                        )
                        journal.append(
                            _journal_payload(row, recovered=record.recovered)
                        )
                        journal_keys.add(
                            (record.task.task_id, record.attempt_id)
                        )
                        csv_writer.append(row)
                        counts[record.result.status] += 1
                except KeyboardInterrupt:
                    registry.terminate_all()
                    for future in futures:
                        future.cancel()
                    counts["interrupted"] += 1
                    raise

    manifest = _write_manifest(
        config,
        root,
        phase,
        tasks,
        tasks_path,
        counts,
        workers=workers,
        timeout_s=timeout_s,
        resume=resume,
        limit=limit,
        started_utc=started_utc,
    )
    _write_catalog(config, root, phase, manifest)
    return 1 if counts.get("error", 0) else 0


def run_campaign(
    config: CampaignConfig,
    *,
    workers: int,
    resume: bool,
    phase: str = "P0",
    campaign_root: Path | str | None = None,
    dry_run: bool = False,
    episode_command: Sequence[str] | None = None,
    timeout_s: float | None = None,
    limit: int | None = None,
) -> int:
    """运行一个阶段；返回 0 表示无基础设施错误，1 表示存在 error。

    Args:
        config: 冻结 campaign 配置。
        workers: 最多同时运行的仿真子进程数。
        resume: 是否跳过有效终态；False 时每个任务新建 attempt。
        phase: P0–P4。
        campaign_root: 覆盖默认 ``<paths.root>/<campaign_id>``。
        dry_run: 只校验任务清单，不启动仿真。
        episode_command: 测试注入的子进程命令；默认 T1 脚本。
        timeout_s: 覆盖配置的 900s。
        limit: 只运行前 N 个待跑任务（调试用）。
    """
    if phase not in PHASES:
        raise SchedulerError(f"未知阶段：{phase!r}")
    if workers <= 0:
        raise SchedulerError("workers 必须为正整数")
    root = resolve_campaign_root(config, campaign_root)
    tasks_path = phase_tasks_path(config, root, phase)
    if not tasks_path.is_file():
        raise SchedulerError(f"任务清单不存在：{tasks_path}")
    tasks = read_tasks(tasks_path)
    _check_phase_inputs(config, root, phase, tasks)
    if dry_run:
        return 0

    if episode_command is None:
        episode_command = [sys.executable, str(DEFAULT_EPISODE_SCRIPT)]
    if not episode_command:
        raise SchedulerError("episode_command 不能为空")
    script = Path(
        episode_command[-1] if len(episode_command) == 1 else episode_command[1]
    )
    if not script.is_file():
        raise SchedulerError(f"单回合脚本不存在：{script}")
    timeout = float(config.timeout_s if timeout_s is None else timeout_s)
    if timeout <= 0:
        raise SchedulerError("timeout_s 必须为正")

    with CoordinatorLock(root):
        return _run_locked(
            config,
            root=root,
            phase=phase,
            tasks_path=tasks_path,
            tasks=tasks,
            workers=int(workers),
            resume=bool(resume),
            episode_command=episode_command,
            timeout_s=timeout,
            limit=limit,
        )


def _build_parser() -> argparse.ArgumentParser:
    """构造 CLI。"""
    parser = argparse.ArgumentParser(
        description="R1D V12 T7 调参 campaign 调度器（T2）"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/r1d_v12_tuning.yaml"),
        help="冻结 campaign YAML",
    )
    parser.add_argument(
        "--phase", choices=list(PHASES), required=True, help="阶段"
    )
    parser.add_argument(
        "--workers", type=int, default=None, help="并发子进程数"
    )
    parser.add_argument(
        "--resume", action="store_true", help="跳过有效终态"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="只校验阶段清单"
    )
    parser.add_argument(
        "--campaign-root", type=Path, default=None, help="覆盖 campaign 根"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="只跑前 N 个待跑任务"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。"""
    args = _build_parser().parse_args(argv)
    try:
        config = load_campaign(args.config)
        workers = (
            int(args.workers)
            if args.workers is not None
            else int(config.workers_default)
        )
        return run_campaign(
            config,
            workers=workers,
            resume=bool(args.resume),
            phase=args.phase,
            campaign_root=args.campaign_root,
            dry_run=bool(args.dry_run),
            limit=args.limit,
        )
    except (SchedulerError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
