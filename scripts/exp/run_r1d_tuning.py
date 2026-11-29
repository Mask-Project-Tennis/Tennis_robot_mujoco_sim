"""T2 有界多 worker 调度器：单写入者 journal/CSV、resume 与运行判定。

设计要点（对应施工方案 §6.5 / T2 与 E2d 运行集成合同）：

- 主进程用有界 ``ThreadPoolExecutor`` 管理 ``Popen``，线程只等待，不仿真；
- 每个回合一个独立子进程，worker 只写自己的 ``attempt-XXXX/``；
- 子进程结束后主进程统一写一次不可变 ``attempt_resolution.json``，再据此
  构造 journal/CSV 行；CSV 永远不覆盖运行判定；
- ``validation_status`` / ``error_kind`` 区分 ``validated`` / ``invalid`` /
  ``unknown``；``invalid`` 阻断阶段晋级，``unknown``/``interrupted`` 不成功；
- 同一 campaign root 只允许一个协调器持锁；
- 超时从子进程实际启动时刻计算，POSIX 杀进程组、Windows 用 Job Object；
- 启动时消费门禁（``validate_phase_start``）：P1 要求 P0 冻结，P2–P4 要求
  上一阶段决策并核对候选/case/condition 展开集合；
- 每次 run 写不可变 ``manifests/{phase}/runs/{run_id}.json``，旧 run 记录绝不覆写；
- ``--dry-run`` 只验证本阶段清单与门禁，不启动仿真；
- 显式准备前置：``tasks/<phase>.jsonl`` 缺失时任何模式都直接报错，不生成
  任务清单、不启动 worker；合法准备由既有
  ``r1d_tuning_cases.materialize_campaign`` 在独立临时目录完成，生成结果再用
  ``--dry-run`` 只校验配置、门禁与任务清单；
- 直接脚本入口（``python scripts/exp/run_r1d_tuning.py``）与模块入口
  （``python -m scripts.exp.run_r1d_tuning``）等价：顶部仅在直接运行时补充仓库根。
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Self

# 允许直接以脚本方式运行（``python scripts/exp/run_r1d_tuning.py``）：直接运行时
# sys.path[0] 是 ``scripts/exp`` 而非仓库根，这里补充仓库根，使 ``from scripts.exp``
# 与模块入口（``python -m scripts.exp.run_r1d_tuning``）保持一致；模块入口下
# ``__package__`` 非空，不插入任何路径，入口语义不变。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.exp import r1d_tuning_cases as cases_module
from scripts.exp import r1d_tuning_evidence as evidence_module
from scripts.exp import r1d_tuning_gates as gates
from scripts.exp.episode_process import (
    ConcurrentAttemptError,
    ProcessOutcome,
    ProcessRegistry,
    attempt_process_block_reason,
    build_episode_command,
    episode_environment,
    resolve_attempt_outcome,
    run_episode_subprocess,
    save_scheduler_error,
    scan_existing_attempt,
    write_infrastructure_completion,
)
from scripts.exp.r1d_tuning_evidence import (
    ATTEMPT_RESOLUTION_NAME,
    EVIDENCE_JSON_NAME,
    INPUT_VALIDATION_NAME,
    EvidenceError,
    read_attempt_resolution,
    verify_attempt_evidence,
)
from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    MODES,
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

#: 模块日志器；CLI 入口只打印错误，阶段级信息走 logging。
LOGGER = logging.getLogger(__name__)

#: T2 原始结果列；T3 再在其上生成统计表（不在这里伪造科学排名）。
#: 旧版 16 列（只读识别用）；遇到该表头必须明确报错而不是静默兼容。
LEGACY_CSV_FIELDS: tuple[str, ...] = (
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

#: T2 原始结果列：保留旧 16 列顺序，追加运行判定/证据摘要列。
RAW_CSV_FIELDS: tuple[str, ...] = LEGACY_CSV_FIELDS + (
    "validation_status",
    "error_kind",
    "diagnostic_status",
    "resolution_sha256",
    "input_validation_sha256",
    "evidence_sha256",
    "task_payload_sha256",
)

#: 单次 run 不可变记录的 schema。
RUN_RECORD_SCHEMA = "r1d_tuning_run_record_v1"

#: 规范行中视为有效终态的 effective_status 集合。
_TERMINAL_EFFECTIVE = ("ok", "failed", "timeout", "error")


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
    resolution: dict[str, Any] | None = None
    canonical: dict[str, Any] | None = None
    verify_error: str | None = None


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
                fieldnames = tuple(reader.fieldnames or ())
                if fieldnames == LEGACY_CSV_FIELDS:
                    raise JournalError(
                        "旧版 results.csv 表头不兼容，请使用新 campaign root "
                        f"或重新物化：{self.path}"
                    )
                if fieldnames != RAW_CSV_FIELDS:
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


def _resolution_path(attempt_dir: Path) -> Path:
    """返回 attempt 的运行判定路径。"""
    return Path(attempt_dir) / ATTEMPT_RESOLUTION_NAME


def _load_resolution(attempt_dir: Path) -> dict[str, Any] | None:
    """读取运行判定；缺失返回 None，损坏/摘要冲突抛 SchedulerError。"""
    try:
        return read_attempt_resolution(attempt_dir)
    except EvidenceError as exc:
        raise SchedulerError(
            f"attempt 运行判定损坏：{attempt_dir}：{exc}"
        ) from exc


def _canonical_row(
    task: TaskSpec, attempt_dir: Path
) -> tuple[dict[str, Any] | None, str | None]:
    """用 S2 ``verify_attempt_evidence`` 构造规范行；失败返回 (None, 原因)。

    R2-01：验证不因 ``completion.json`` 缺失而提前短路——verifier 自己会对
    缺失 completion 给出 unknown/interrupted 非终态行或（validated 终态缺
    completion 时）抛 ``EvidenceError``。调度器对每个已存在 attempt 都调用本
    函数，因此首跑/resume/extractor 对同一 attempt 的损坏分类保持一致。
    """
    try:
        return verify_attempt_evidence(task, attempt_dir / "completion.json"), None
    except EvidenceError as exc:
        return None, f"证据校验失败：{exc}"


def _invalid_resume_row(
    task: TaskSpec,
    attempt_dir: Path,
    root: Path,
    *,
    failure_reason: str,
    error_kind: str = "artifact_integrity_error",
) -> dict[str, Any]:
    """构造 resume 扫描的 invalid 行；不依赖运行判定是否存在。

    损坏 attempt 可能没有可解析的 ``attempt_resolution.json``（或根本没写），
    因此 invalid 行只由任务身份、attempt 目录与错误原因构造，绝不伪造
    success/diagnostic 值，也不依赖 stub 运行判定。
    """
    result = AttemptResult(
        schema_version=ATTEMPT_SCHEMA_VERSION,
        task_id=task.task_id,
        attempt_id=attempt_dir.name,
        status="interrupted",
        failure_reason=failure_reason,
        metrics={"safe_complete_success": False},
        artifacts={},
        execution_metadata={
            "scheduler": "r1d_tuning_t2",
            "validation_status": "invalid",
            "error_kind": error_kind,
        },
    )
    row = _legacy_row_base(
        task,
        attempt_dir,
        root,
        result,
        error=failure_reason,
        recovered=True,
    )
    completion_path = attempt_dir / "completion.json"
    resolution_path = _resolution_path(attempt_dir)
    input_validation_path = attempt_dir / INPUT_VALIDATION_NAME
    evidence_path = attempt_dir / EVIDENCE_JSON_NAME
    row.update(
        {
            "status": "invalid",
            "failure_reason": failure_reason,
            "validation_status": "invalid",
            "error_kind": error_kind,
            "diagnostic_status": "unknown",
            "resolution_sha256": (
                sha256_file(resolution_path)
                if resolution_path.is_file()
                else ""
            ),
            "input_validation_sha256": (
                sha256_file(input_validation_path)
                if input_validation_path.is_file()
                else ""
            ),
            "evidence_sha256": (
                sha256_file(evidence_path) if evidence_path.is_file() else ""
            ),
            "task_payload_sha256": task.task_payload_sha256 or "",
            "completion_path": (
                _relative(completion_path, root)
                if completion_path.is_file()
                else ""
            ),
        }
    )
    return row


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


def _legacy_row_base(
    task: TaskSpec,
    attempt_dir: Path,
    root: Path,
    result: AttemptResult,
    *,
    error: str = "",
    recovered: bool = False,
) -> dict[str, Any]:
    """构造与旧 16 列一一对应的一行（新列随后补充）。"""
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


def _row_from_result(
    task: TaskSpec,
    attempt_dir: Path,
    root: Path,
    result: AttemptResult,
    *,
    error: str = "",
    recovered: bool = False,
) -> dict[str, Any]:
    """把 AttemptResult 转成 journal/CSV 共用行（无运行判定时的兜底）。"""
    row = _legacy_row_base(
        task, attempt_dir, root, result, error=error, recovered=recovered
    )
    row.update(
        {
            "validation_status": "",
            "error_kind": "",
            "diagnostic_status": "unknown",
            "resolution_sha256": "",
            "input_validation_sha256": "",
            "evidence_sha256": "",
            "task_payload_sha256": task.task_payload_sha256 or "",
        }
    )
    return row


def _row_from_resolution(
    task: TaskSpec,
    attempt_dir: Path,
    root: Path,
    result: AttemptResult,
    resolution: Mapping[str, Any],
    *,
    canonical: Mapping[str, Any] | None = None,
    error: str = "",
    recovered: bool = False,
    force_status: str | None = None,
    force_error_kind: str | None = None,
) -> dict[str, Any]:
    """由运行判定（可选 S2 规范行）构造 CSV/journal 行。

    规范行只由 ``verify_attempt_evidence`` 在运行判定有效时返回；没有规范行
    时按运行判定原样映射状态，绝不伪造成 ok。
    """
    row = _legacy_row_base(
        task, attempt_dir, root, result, error=error, recovered=recovered
    )
    resolution_path = _resolution_path(attempt_dir)
    if canonical is not None:
        status = str(canonical.get("effective_status") or "")
        failure_reason = canonical.get("failure_reason") or ""
        # CSV 主成功列唯一的 1 口径是规范行的 ``success``（validated 且
        # ok/failed 且评分为安全完成）。timeout/unknown/invalid 即使证据完整也
        # 必须是 0；旧规范行没有 success 字段时才退回 safe_complete+终态判断。
        if "success" in canonical:
            safe_complete = bool(canonical.get("success"))
        else:
            safe_complete = bool(canonical.get("safe_complete_success")) and (
                status in ("ok", "failed")
            )
        wall_time = canonical.get("wall_time_s")
        validation_status = str(canonical.get("validation_status") or "")
        error_kind = canonical.get("error_kind")
        diagnostic_status = str(canonical.get("diagnostic_status") or "unknown")
        evidence_sha256 = canonical.get("evidence_sha256")
        resolution_sha256 = canonical.get("resolution_sha256")
        input_validation_sha256 = canonical.get("input_validation_sha256")
        row["failure_reason"] = failure_reason
        row["safe_complete_success"] = "1" if safe_complete else "0"
        row["wall_time_s"] = (
            "" if wall_time is None else f"{float(wall_time):.6f}"
        )
    else:
        status = str(resolution.get("effective_status") or "")
        validation_status = str(resolution.get("validation_status") or "")
        error_kind = resolution.get("error_kind")
        diagnostic_status = (
            "known" if validation_status == "validated" else "unknown"
        )
        evidence_sha256 = None
        resolution_sha256 = None
        input_validation_sha256 = resolution.get("input_validation_sha256")
        row["failure_reason"] = str(
            resolution.get("reason") or row["failure_reason"]
        )
    if force_status is not None:
        status = force_status
    if force_error_kind is not None:
        error_kind = force_error_kind
    row["status"] = status
    row["validation_status"] = validation_status
    row["error_kind"] = error_kind or ""
    row["diagnostic_status"] = diagnostic_status
    row["resolution_sha256"] = (
        resolution_sha256
        or (sha256_file(resolution_path) if resolution_path.is_file() else "")
    )
    row["input_validation_sha256"] = input_validation_sha256 or ""
    row["evidence_sha256"] = evidence_sha256 or ""
    row["task_payload_sha256"] = task.task_payload_sha256 or ""
    return row


def _row_from_record(record: TaskRecord, root: Path) -> dict[str, Any]:
    """把一次 attempt 的调度记录转成 CSV/journal 行。"""
    error = record.error or ""
    if record.resolution is None:
        return _row_from_result(
            record.task,
            record.attempt_dir,
            root,
            record.result,
            error=error,
            recovered=record.recovered,
        )
    if record.verify_error is not None:
        # 运行判定声称 validated，但证据无法重新验证：隔离为 invalid，不晋级。
        return _row_from_resolution(
            record.task,
            record.attempt_dir,
            root,
            record.result,
            record.resolution,
            error=error or record.verify_error,
            recovered=record.recovered,
            force_status="invalid",
            force_error_kind="artifact_integrity_error",
        )
    row = _row_from_resolution(
        record.task,
        record.attempt_dir,
        root,
        record.result,
        record.resolution,
        canonical=record.canonical,
        error=error,
        recovered=record.recovered,
    )
    if not error and row["status"] not in ("ok", "failed"):
        row["error"] = str(record.resolution.get("reason") or "")
    return row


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


def _write_interrupted_completion(
    attempt_dir: Path,
    *,
    task: TaskSpec,
    attempt_id: str,
    outcome: ProcessOutcome,
) -> None:
    """协调器取消且子进程未写 completion 时，落 ``interrupted`` completion。

    ``interrupted`` 不是有效终态，也不计入科学失败；它只用于让运行判定能够
    绑定一次完整摘要，resume 时会保留旧记录并为同一任务补跑新 attempt。
    该 completion 不携带轨迹证据，因此不会被当作 ``success``。
    """
    result = AttemptResult(
        schema_version=ATTEMPT_SCHEMA_VERSION,
        task_id=task.task_id,
        attempt_id=attempt_id,
        status="interrupted",
        failure_reason="coordinator_interrupted",
        metrics={"safe_complete_success": False},
        artifacts={},
        wall_time_s=outcome.wall_time_s,
        started_utc=outcome.started_utc,
        finished_utc=outcome.finished_utc,
        execution_metadata={
            "scheduler": "r1d_tuning_t2",
            "exit_code": outcome.exit_code,
            "timed_out": False,
            "interrupted": True,
        },
    )
    result.save(attempt_dir / "completion.json")


def _run_episode_subprocess_with_cancel(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    stdout_path: Path,
    stderr_path: Path,
    registry: ProcessRegistry,
    attempt_dir: Path,
    cancel_event: threading.Event,
) -> ProcessOutcome:
    """调用 ``run_episode_subprocess``；证据层未提供 cancel_event 时降级。

    C 切片把 ``cancel_event`` 加入 ``run_episode_subprocess``；它尚未落地时
    仍能运行（只是取消要等 ``terminate_all`` 或超时），一旦落地即自动传入。
    """
    kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "timeout_s": timeout_s,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "registry": registry,
        "attempt_dir": attempt_dir,
    }
    parameters = inspect.signature(run_episode_subprocess).parameters
    if "cancel_event" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        kwargs["cancel_event"] = cancel_event
    return run_episode_subprocess(command, **kwargs)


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
    cancel_event: threading.Event,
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
    # 软预算：在硬超时之前给 worker 一个确定性的软截止时间（0.9×timeout），
    # 由 execution 层在协作检查点读取 R1D_SOFT_DEADLINE_S 并写 timeout completion；
    # 此处仅对真实子进程注入，不影响 argv / build_episode_command 的既有校验。
    child_env = dict(env)
    child_env["R1D_SOFT_DEADLINE_S"] = f"{max(1.0, float(timeout_s) * 0.9):.6f}"
    outcome = _run_episode_subprocess_with_cancel(
        command,
        cwd=PROJECT_ROOT,
        env=child_env,
        timeout_s=timeout_s,
        stdout_path=attempt_dir / "stdout.log",
        stderr_path=attempt_dir / "stderr.log",
        registry=registry,
        attempt_dir=attempt_dir,
        cancel_event=cancel_event,
    )

    # 协调器主动取消：把结果标注为 interrupted（非终态、不计科学失败），
    # 并在子进程尚未写 completion 时补一个 interrupted completion 供运行判定
    # 绑定摘要。已写出的 completion 保持原样（可能只是来不及启动）。
    if cancel_event.is_set() or outcome.interrupted:
        outcome = replace(
            outcome, interrupted=True, timed_out=False, exit_code=0
        )
        if not (attempt_dir / "completion.json").is_file():
            _write_interrupted_completion(
                attempt_dir,
                task=task,
                attempt_id=attempt_id,
                outcome=outcome,
            )

    # 子进程未写 completion 时先写基础设施 completion，让运行判定能绑定摘要。
    completion = attempt_dir / "completion.json"
    if not completion.is_file():
        status = "timeout" if outcome.timed_out else "error"
        reason = outcome.error or "子进程未写 completion.json"
        written = write_infrastructure_completion(
            attempt_dir,
            task=task,
            attempt_id=attempt_id,
            status=status,
            failure_reason=reason,
            outcome=outcome,
        )
        if written is None and not completion.is_file():
            reason = f"无法写入基础设施 completion：{reason}"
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

    try:
        result = resolve_attempt_outcome(task, attempt_dir, outcome)
        resolution = _load_resolution(attempt_dir)
    except (EvidenceError, ConcurrentAttemptError, ValueError, OSError) as exc:
        # 运行判定无法落盘：隔离为基础设施错误，不伪造成功也不补写输入验证。
        reason = f"运行判定失败：{exc}"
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
    if resolution is None:  # 理论上 write_attempt_resolution 已落盘
        reason = "运行判定缺失（attempt_resolution.json 未写出）"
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

    # 统一由 verifier 生成规范行：即使运行判定是 unknown/interrupted，也要
    # 核验其 completion 已声明的产物（R2-01）；validated 终态缺 completion 会
    # 由 verifier 抛 EvidenceError，同样隔离为 invalid 而不是伪造成功。
    canonical, verify_error = _canonical_row(task, attempt_dir)
    validation_status = str(resolution.get("validation_status") or "")
    if validation_status == "invalid" or verify_error is not None:
        # invalid/证据不可验证：写审计记录并阻断本阶段晋级（不重试）。
        save_scheduler_error(
            attempt_dir,
            task=task,
            attempt_id=attempt_id,
            reason=str(
                resolution.get("reason")
                if verify_error is None
                else f"{resolution.get('reason')} / {verify_error}"
            ),
            outcome=outcome,
        )
    return TaskRecord(
        task=task,
        attempt_id=attempt_id,
        attempt_dir=attempt_dir,
        result=result,
        outcome=outcome,
        error=outcome.error or "",
        resolution=dict(resolution),
        canonical=canonical,
        verify_error=verify_error,
    )


def _check_phase_inputs(
    config: CampaignConfig, root: Path, phase: str, tasks: Sequence[TaskSpec]
) -> None:
    """启动前阶段输入检查；P2–P4 允许空清单（所有模式停止）。

    P0/P1 任务清单必须非空；P2–P4 若上游决策把两个模式都停止，则展开为
    0 个任务，这是合法的“不启动空实验”，由门禁校验后直接返回 0。
    """
    if not tasks and phase in ("P0", "P1"):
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


def _previous_phase_rows(
    config: CampaignConfig, root: Path, phase: str
) -> list[dict[str, Any]] | None:
    """收集前一阶段全部规范行，供 P2–P4 门禁重核前序证据。

    门禁不接受“决策文件自述”作为证据；这里逐 attempt 调
    ``evidence.collect_phase_canonical_rows``（无效 attempt 会折叠成 invalid
    行而不是抛错），再由门禁按行摘要重核决策来源。前一阶段可能合法地展开为
    0 个任务（所有模式已停止），此时返回空列表而不是报错。
    """
    if phase not in ("P2", "P3", "P4"):
        return None
    predecessor = cases_module.phase_predecessor(phase)
    if predecessor is None:
        return None
    previous_tasks_path = phase_tasks_path(config, root, predecessor)
    if not previous_tasks_path.is_file():
        raise SchedulerError(
            f"{phase} 需要已物化的 {predecessor} 任务清单："
            f"{previous_tasks_path}"
        )
    previous_tasks = read_tasks(previous_tasks_path)
    collect_rows = getattr(evidence_module, "collect_phase_canonical_rows", None)
    if collect_rows is None:
        raise SchedulerError(
            "P2–P4 阶段门禁需要 "
            "r1d_tuning_evidence.collect_phase_canonical_rows（证据层未就绪）"
        )
    return list(
        collect_rows(
            previous_tasks_path,
            previous_tasks,
            campaign_root=root,
        )
    )


def _verify_phase_expansion(
    phase: str,
    tasks: Sequence[TaskSpec],
    phase_start: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
) -> None:
    """用已展开的阶段计划精确核对任务展开（多重集，不只看集合）。

    调用方（:func:`_validate_phase_gates`）已在真实门禁通过后只展开一次，
    本函数复用同一 ``plan``，不再重复生成候选/case。比较
    ``(mode, candidate_id, case_id, physics_condition_id)`` 的完整多重集：
    数量不符、缺失、多余、重复、错配一律拒绝。停止模式（决策 selected 为空）
    合法展开为 0 个任务，不再要求该模式跑满 case/条件全集；P2–P4 的决策
    selected 必须等于计划候选去掉 baseline（计划候选非空时第一项按展开规则
    即 baseline）。

    Args:
        phase: P2–P4。
        tasks: 调度器读到的任务清单。
        phase_start: 真实门禁返回的阶段启动记录（含 ``decision``）。
        plan: 已展开的阶段计划（``expand_phase_plan`` 的返回值）。

    Raises:
        SchedulerError: 任务清单与计划不一致，或决策与计划候选不符。
    """
    expected = [tuple(item) for item in plan["expected_tuples"]]
    actual = [
        (
            task.mode,
            task.candidate_id,
            task.case_id,
            task.physics_condition_id,
        )
        for task in tasks
    ]
    if len(tasks) != int(plan["task_count"]):
        raise SchedulerError(
            f"{phase} 任务数与展开计划不一致："
            f"tasks={len(tasks)} planned={plan['task_count']}"
        )
    expected_counter = Counter(expected)
    actual_counter = Counter(actual)
    if actual_counter != expected_counter:
        missing = expected_counter - actual_counter
        extra = actual_counter - expected_counter
        raise SchedulerError(
            f"{phase} 任务展开不是计划精确多重集："
            f"缺失 {sum(missing.values())} 个 {list(missing)[:3]}，"
            f"多余 {sum(extra.values())} 个 {list(extra)[:3]}"
        )
    duplicates = [
        item for item, count in actual_counter.items() if count > 1
    ]
    if duplicates:
        raise SchedulerError(
            f"{phase} 任务展开出现重复元组：{duplicates[:3]}"
        )
    if phase in ("P2", "P3", "P4"):
        decision = phase_start.get("decision")
        if not isinstance(decision, Mapping):
            raise SchedulerError(f"{phase} 启动门禁没有返回上一阶段决策")
        selected = decision.get("selected")
        if not isinstance(selected, Mapping):
            raise SchedulerError(
                f"{phase} 决策缺少 selected(mode→候选列表)"
            )
        for mode in MODES:
            planned = [
                str(candidate_id)
                for candidate_id in plan["candidates"][mode]
            ]
            # 计划候选非空时第一项由展开规则固定为 baseline，其余为晋级候选。
            plan_chosen = planned[1:] if planned else []
            chosen = [
                str(candidate_id)
                for candidate_id in selected.get(mode, ()) or ()
            ]
            if sorted(chosen) != sorted(plan_chosen):
                raise SchedulerError(
                    f"{phase}/{mode} 决策 selected 与展开计划不一致："
                    f"decision={sorted(chosen)} planned={sorted(plan_chosen)}"
                )


def _validate_phase_gates(
    config: CampaignConfig,
    root: Path,
    phase: str,
    tasks: Sequence[TaskSpec],
    *,
    workers: int,
    timeout_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """调用 S3 门禁；P2–P4 传入前序规范行并核对精确展开计划。

    真实门禁成功之后只展开一次；P2–P4 复用同一份 ``plan`` 做精确多重集
    校验，不再重复生成候选/case。

    Returns:
        ``(phase_start, plan)``；P2–P4 的 plan 已用于精确多重集校验。
    """
    previous_rows = _previous_phase_rows(config, root, phase)
    kwargs: dict[str, Any] = {
        "workers": workers,
        "timeout_s": timeout_s,
    }
    if previous_rows is not None:
        parameters = inspect.signature(
            gates.validate_phase_start
        ).parameters
        supports_previous_rows = "previous_rows" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if not supports_previous_rows:
            raise SchedulerError(
                f"{phase} 阶段门禁需要 gates.validate_phase_start("
                "previous_rows=...)，当前安装的 A 切片 API 未就绪"
            )
        kwargs["previous_rows"] = previous_rows
    try:
        phase_start = gates.validate_phase_start(
            config, root, phase, tasks, **kwargs
        )
    except gates.GateError as exc:
        raise SchedulerError(f"{phase} 阶段启动门禁未通过：{exc}") from exc
    plan = cases_module.expand_phase_plan(config, phase, root=root)
    if phase in ("P2", "P3", "P4"):
        _verify_phase_expansion(phase, tasks, phase_start, plan=plan)
    return dict(phase_start), plan


def _new_run_id() -> str:
    """生成有序且不重复的 run_id（时间戳 + uuid4 前缀）。"""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{stamp}-{uuid.uuid4().hex[:12]}"


def _stub_result_from_resolution(
    task: TaskSpec, attempt_dir: Path, resolution: Mapping[str, Any]
) -> AttemptResult:
    """把运行判定映射成仅用于行构造的 AttemptResult（resume 路径）。"""
    validation = str(resolution.get("validation_status") or "")
    effective = str(resolution.get("effective_status") or "")
    terminal = validation == "validated" and effective in _TERMINAL_EFFECTIVE
    return AttemptResult(
        schema_version=ATTEMPT_SCHEMA_VERSION,
        task_id=task.task_id,
        attempt_id=attempt_dir.name,
        status=effective if terminal else "interrupted",
        failure_reason=str(resolution.get("reason") or "") or None,
        metrics={"safe_complete_success": False},
        artifacts={},
        wall_time_s=None,
        execution_metadata={
            "scheduler": "r1d_tuning_t2",
            "exit_code": resolution.get("exit_code"),
            "timed_out": resolution.get("timed_out"),
            "interrupted": resolution.get("interrupted"),
            "validation_status": validation,
            "error_kind": resolution.get("error_kind"),
            "resolution_reason": resolution.get("reason"),
        },
    )


def _build_summary(
    config: CampaignConfig,
    *,
    run_id: str,
    phase: str,
    counts: Mapping[str, int],
    attempted: int,
    succeeded: int,
    strict: bool,
    workers: int = 1,
    dry_run: bool = False,
    interrupted_run: bool = False,
    cancelled_extra: int = 0,
) -> dict[str, Any]:
    """构造 ``r1d_tuning_summary_v1`` 结束摘要。

    该摘要同时用于两类出口：stdout 单行 JSON 事件（供上层消费者按行解析）
    与 manifest.json 的 ``summary`` 附加键。``attempted`` 只统计本次实际启动
    的新 attempt（resume 扫描出的跳过/复用行不计），``zero_attempted`` 单独
    暴露“零尝试”，避免把 0 attempt 误读成全部成功。

    E-103：``workers``/``concurrency_verified`` 记录本次并发设置与“并发正确性
    是否已由本项目验证”。多 worker 并发尚未验证，``workers>1`` 时
    ``concurrency_verified=False``；默认参数 1 兼容既有直接调用（
    ``run_campaign`` 总是显式传入实际值）。
    """
    summary: dict[str, Any] = {
        "schema": "r1d_tuning_summary_v1",
        "event": "r1d_tuning_summary",
        "run_id": run_id,
        "campaign_id": config.campaign_id,
        "phase": phase,
        "workers": int(workers),
        "concurrency_verified": bool(workers <= 1),
        "attempted": int(attempted),
        "succeeded": int(succeeded),
        "failed": int(counts.get("failed", 0)),
        "timed_out": int(counts.get("timeout", 0)),
        "cancelled": int(counts.get("interrupted", 0)) + int(cancelled_extra),
        "error": int(counts.get("error", 0)),
        "invalid": int(counts.get("invalid", 0)),
        "unknown": int(counts.get("unknown", 0)),
        "skipped_resumed": int(counts.get("skipped", 0)),
        "zero_attempted": int(attempted) == 0,
        "strict": bool(strict),
        "interrupted_run": bool(interrupted_run),
    }
    if dry_run:
        summary["dry_run"] = True
    return summary


def _print_summary(summary: Mapping[str, Any]) -> None:
    """把 summary 作为单行 JSON 打到 stdout（stdout 是 CLI 用户界面）。"""
    print(json.dumps(dict(summary), ensure_ascii=False))


def _write_manifest(
    config: CampaignConfig,
    root: Path,
    phase: str,
    tasks: Sequence[TaskSpec],
    tasks_path: Path,
    counts: Mapping[str, int],
    *,
    run_id: str,
    workers: int,
    timeout_s: float,
    resume: bool,
    limit: int | None,
    started_utc: str,
    phase_start: Mapping[str, Any],
    plan: Mapping[str, Any],
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """写阶段 run manifest（root/manifest.json，保留最新一次）。

    ``planned_task_count`` 来自统一展开计划：``--limit`` 只限制本次实际执行的
    attempt 数，不允许改变阶段计划规模；两者同时记录以便审计“少跑了多少”。
    """
    validation_stats = {
        "validated": int(counts.get("ok", 0))
        + int(counts.get("failed", 0))
        + int(counts.get("timeout", 0))
        + int(counts.get("error", 0)),
        "invalid": int(counts.get("invalid", 0)),
        "unknown": int(counts.get("unknown", 0)),
        "interrupted": int(counts.get("interrupted", 0)),
        "skipped": int(counts.get("skipped", 0)),
    }
    decision = phase_start.get("decision")
    source_evidence_sha256 = (
        decision.get("source_evidence_sha256")
        if isinstance(decision, Mapping)
        else None
    )
    manifest = {
        "schema": "r1d_tuning_run_manifest_v1",
        "run_id": run_id,
        "campaign_id": config.campaign_id,
        "phase": phase,
        # 阶段计划任务数（统一展开规则）与本次物化任务数分开记录。
        "planned_task_count": int(plan.get("task_count", len(tasks))),
        "task_count": len(tasks),
        "task_file": _relative(tasks_path, root),
        "task_file_sha256": sha256_file(tasks_path),
        "counts": dict(counts),
        "validation": validation_stats,
        "workers": workers,
        "timeout_s": timeout_s,
        "resume": resume,
        "limit": limit,
        "started_utc": started_utc,
        "finished_utc": _utc_now(),
        "code_identity_hash": code_identity_digest(config.code_identity),
        "evaluation_protocol_hash": config.evaluation_protocol.hash,
        "candidate_manifest_hash": phase_start.get("candidate_manifest_hash")
        or config.code_identity.get("candidate_manifest_hash")
        if isinstance(config.code_identity, Mapping)
        else None,
        "input_manifest_hash": phase_start.get("input_manifest_hash"),
        "phase_decision_sha256": phase_start.get("decision_sha256"),
        "phase_previous": phase_start.get("previous"),
        "source_evidence_sha256": source_evidence_sha256,
        "candidate_ids": sorted({task.candidate_id for task in tasks}),
        "case_ids": sorted({task.case_id for task in tasks}),
        "physics_condition_ids": sorted(
            {task.physics_condition_id for task in tasks}
        ),
    }
    # summary 仅在调用方显式提供时附加：旧 manifest 缺该键即 legacy（不写 null）。
    if summary is not None:
        manifest["summary"] = dict(summary)
    atomic_write_json(root / "manifest.json", manifest)
    return manifest


def _write_run_record(
    config: CampaignConfig,
    root: Path,
    phase: str,
    manifest: Mapping[str, Any],
) -> Path:
    """写一次 run 的不可变记录；已存在同名 run_id 时拒绝覆盖。"""
    run_id = str(manifest["run_id"])
    path = root / "manifests" / phase / "runs" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": RUN_RECORD_SCHEMA,
        "run_id": run_id,
        "campaign_id": config.campaign_id,
        "phase": phase,
        "planned_task_count": manifest.get(
            "planned_task_count", manifest["task_count"]
        ),
        "task_count": manifest["task_count"],
        "task_file": manifest["task_file"],
        "task_file_sha256": manifest["task_file_sha256"],
        "workers": manifest["workers"],
        "timeout_s": manifest["timeout_s"],
        "counts": manifest["counts"],
        "validation": manifest["validation"],
        "started_utc": manifest["started_utc"],
        "finished_utc": manifest["finished_utc"],
        "code_identity_hash": manifest["code_identity_hash"],
        "evaluation_protocol_hash": manifest["evaluation_protocol_hash"],
        "phase_decision_sha256": manifest.get("phase_decision_sha256"),
        "candidate_ids": manifest.get("candidate_ids", []),
        "case_ids": manifest.get("case_ids", []),
    }
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(canonical_json(payload))
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise SchedulerError(f"run 记录已存在，拒绝覆盖：{path}") from exc
    return path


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


def _cancel_registry(registry: ProcessRegistry) -> None:
    """取消在途子进程：优先证据层 ``cancel()``，再兜底 ``terminate_all()``。

    ``cancel()`` 由 C 切片提供（设置取消事件并轮询退出）；它尚未落地时仍能
    通过 ``terminate_all()`` 停止进程，保证 Ctrl-C 不会留下继续写产物的子进程。
    取消兜底本身不得掩盖 ``KeyboardInterrupt``，异常只记录不抛出。
    """
    cancel = getattr(registry, "cancel", None)
    if callable(cancel):
        try:
            cancel()
        except Exception:
            # 取消路径只记日志，不遮蔽 KeyboardInterrupt。
            LOGGER.exception("registry.cancel() 失败，回退 terminate_all()")
    registry.terminate_all()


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
    phase_start: Mapping[str, Any],
    plan: Mapping[str, Any],
    fail_on_zero_success: bool = False,
) -> int:
    """持锁后的主流程；主线程是 journal/CSV 的唯一写入者。

    resume 扫描会遍历一个任务的全部 attempt（按 attempt_id 升序），任何无效
    attempt 立即阻断本阶段；否则记录首个有效终态行，并继续扫描后续 attempt
    以发现“终态之后又损坏”的历史，绝不因为找到第一个终态就停止核对。

    ``fail_on_zero_success`` 只改变退出码：默认 False 时保持既有语义；
    启用时若本 run 实际尝试了任务但 0 个成功（或零尝试），返回 1。
    """
    run_id = _new_run_id()
    started_utc = _utc_now()
    journal_path = root / "journal.jsonl"
    csv_path = root / "results.csv"
    journal_keys = load_journal_keys(journal_path)
    counts: Counter[str] = Counter()
    resume_rows: list[dict[str, Any]] = []
    resume_keys: list[str] = []
    planned: list[tuple[TaskSpec, int]] = []
    blocked_invalid = False
    # 只统计本次实际启动的新 attempt；resume 扫描出的跳过/复用行不计入。
    attempted = 0
    succeeded = 0

    # 先做 resume/崩溃恢复：所有已存在 attempt 都先交给统一 verifier 分类。
    # R2-01：不能因为运行判定是 unknown/interrupted 就直接补跑；已声明产物
    # 损坏必须 invalid 阻断。首跑（resume=False）与 resume 都扫描历史 attempt，
    # 保证同一 attempt 在 runner/extractor 中分类一致。
    for task in tasks:
        task_dir = root / "raw" / task.task_id
        terminal_row: dict[str, Any] | None = None
        invalid_row: dict[str, Any] | None = None
        for attempt_dir in _attempt_dirs(task_dir):
            # RV2/RV1-SP01 残留：既有运行判定的复用入口也必须先过存活/
            # 未确认清理门禁（leader 已死但后代仍活时不得凭旧判定续跑）。
            block_reason = attempt_process_block_reason(attempt_dir)
            if block_reason is not None:
                raise SchedulerError(
                    "attempt 仍有未确认清理或存活进程占用（拒绝并发）："
                    f"{block_reason}"
                )
            # 运行判定损坏属于不可恢复的记录冲突：沿用 R1 的硬错误语义，
            # 让协调器停下等待人工处置（不改写、不掩盖）。
            resolution = _load_resolution(attempt_dir)
            if resolution is None:
                try:
                    scan_existing_attempt(task, attempt_dir)
                except ConcurrentAttemptError as exc:
                    raise SchedulerError(
                        f"attempt 仍被存活进程占用（拒绝并发）：{exc}"
                    ) from exc
                except (EvidenceError, ValueError, OSError) as exc:
                    raise SchedulerError(
                        f"崩溃恢复扫描失败：{attempt_dir}：{exc}"
                    ) from exc
                resolution = _load_resolution(attempt_dir)
            canonical, verify_error = _canonical_row(task, attempt_dir)
            if verify_error is not None:
                # 证据数据损坏/身份冲突：由 verifier 的拒绝构造 invalid 行，
                # 不依赖运行判定 stub（resolution 可能缺失或不可解析）。
                invalid_row = _invalid_resume_row(
                    task,
                    attempt_dir,
                    root,
                    failure_reason=verify_error,
                    error_kind="artifact_integrity_error",
                )
                break
            if canonical is None:  # 防御：verifier 不应返回空行
                invalid_row = _invalid_resume_row(
                    task,
                    attempt_dir,
                    root,
                    failure_reason="verifier 未返回规范行",
                    error_kind="artifact_integrity_error",
                )
                break
            row_validation = str(canonical.get("validation_status") or "")
            row_status = str(canonical.get("status") or "")
            if row_validation == "invalid" or row_status == "invalid":
                error_reason = str(
                    canonical.get("failure_reason")
                    or canonical.get("resolution_reason")
                    or ""
                )
                if resolution is not None:
                    stub = _stub_result_from_resolution(
                        task, attempt_dir, resolution
                    )
                    invalid_row = _row_from_resolution(
                        task,
                        attempt_dir,
                        root,
                        stub,
                        resolution,
                        canonical=canonical,
                        error=error_reason,
                        recovered=True,
                    )
                else:
                    invalid_row = _invalid_resume_row(
                        task,
                        attempt_dir,
                        root,
                        failure_reason=error_reason,
                        error_kind=str(
                            canonical.get("error_kind")
                            or "artifact_integrity_error"
                        ),
                    )
                break
            if (
                row_validation == "validated"
                and row_status in _TERMINAL_EFFECTIVE
            ):
                # 首个合法终态只在 resume 时用于 skip；无论是否选中都继续
                # 扫描后续 attempt，以便发现“终态之后又损坏”的历史。
                if resume and terminal_row is None and resolution is not None:
                    stub = _stub_result_from_resolution(
                        task, attempt_dir, resolution
                    )
                    terminal_row = _row_from_resolution(
                        task,
                        attempt_dir,
                        root,
                        stub,
                        resolution,
                        canonical=canonical,
                        recovered=True,
                    )
                continue
            # 合法 interrupted/unknown（已声明产物已核验）：非终态，可补跑。
            continue
        if invalid_row is not None:
            resume_rows.append(invalid_row)
            resume_keys.append("invalid")
            blocked_invalid = True
        elif terminal_row is not None:
            resume_rows.append(terminal_row)
            resume_keys.append("skipped")
        else:
            planned.append((task, _next_attempt_number(task_dir)))

    if blocked_invalid:
        # 任何 invalid attempt 阻断本阶段晋级：resume 时也不得再启动新回合，
        # 等待人工处置后重新物化/恢复。
        planned.clear()
    if limit is not None:
        # limit 只限制本次实际执行数，计划规模仍由统一展开规则决定。
        planned = planned[: max(0, int(limit))]

    cancel_event = threading.Event()
    futures: dict[Future[TaskRecord], tuple[str, str]] = {}
    pool: ThreadPoolExecutor | None = None
    registry: ProcessRegistry | None = None

    def _emit_record(record: TaskRecord) -> None:
        """把一次完成的 attempt 写入 journal/CSV 并累计状态。"""
        nonlocal blocked_invalid, attempted, succeeded
        key = (record.task.task_id, record.attempt_id)
        row = _row_from_record(record, root)
        if key not in journal_keys:
            journal.append(_journal_payload(row, recovered=record.recovered))
            journal_keys.add(key)
        csv_writer.append(row)
        counts[str(row["status"])] += 1
        attempted += 1
        if str(row.get("safe_complete_success", "0")) == "1":
            succeeded += 1
        if row["status"] == "invalid":
            blocked_invalid = True

    try:
        with JournalWriter(journal_path) as journal, ResultWriter(
            csv_path
        ) as csv_writer:
            for row, key in zip(resume_rows, resume_keys, strict=True):
                journal_key = (str(row["task_id"]), str(row["attempt_id"]))
                if journal_key not in journal_keys:
                    journal.append(_journal_payload(row, recovered=True))
                    journal_keys.add(journal_key)
                csv_writer.append(row)
                counts[key] += 1

            if planned:
                registry = ProcessRegistry()
                env = episode_environment(PROJECT_ROOT)
                pool = ThreadPoolExecutor(max_workers=workers)
                for task, attempt_number in planned:
                    future = pool.submit(
                        _execute_attempt,
                        task,
                        attempt_number=attempt_number,
                        root=root,
                        tasks_path=tasks_path,
                        episode_command=episode_command,
                        timeout_s=timeout_s,
                        env=env,
                        registry=registry,
                        cancel_event=cancel_event,
                    )
                    futures[future] = (task.task_id, f"attempt-{attempt_number:04d}")
                try:
                    # 用带超时的 wait 轮询而不是 as_completed：后者在无超时
                    # 条件变量上阻塞，主线程收到 SIGINT 也要等某个回合结束才
                    # 能抛出 KeyboardInterrupt，取消会被拖到在途回合自然结束。
                    pending = set(futures)
                    while pending:
                        done, pending = wait(pending, timeout=0.2)
                        for future in done:
                            _emit_record(future.result())
                except KeyboardInterrupt:
                    # Ctrl-C：请求取消 → 停止排队 → 等在途线程收尾 → 落
                    # interrupted 行（非终态、不计科学失败）→ 写产物后重抛。
                    LOGGER.warning("收到中断，正在取消在途 attempt")
                    # 先取消排队中的 future，再置取消事件：单 worker 时排队
                    # 任务不可能在取消成功前被取走，确保“未启动任务不出行”。
                    for pending in futures:
                        pending.cancel()
                    cancel_event.set()
                    _cancel_registry(registry)
                    pool.shutdown(wait=True, cancel_futures=True)
                    for pending in futures:
                        if pending.cancelled() or not pending.done():
                            continue
                        try:
                            record = pending.result()
                        except Exception:
                            # 收尾尽力：单个 attempt 收集失败不遮蔽中断。
                            LOGGER.exception("收集中断 attempt 失败")
                            continue
                        key = (record.task.task_id, record.attempt_id)
                        if key in journal_keys:
                            continue
                        _emit_record(record)
                    raise
                finally:
                    if not cancel_event.is_set():
                        pool.shutdown(wait=True)
    except KeyboardInterrupt:
        # 中断也写 manifest/run record/catalog（counts 含 interrupted），
        # 但绝不把它伪装成终态成功；随后把 KeyboardInterrupt 继续向上抛。
        summary = _build_summary(
            config,
            run_id=run_id,
            phase=phase,
            counts=counts,
            attempted=attempted,
            succeeded=succeeded,
            strict=bool(fail_on_zero_success),
            workers=int(workers),
            interrupted_run=True,
            # 排队未启动的 attempt 也计入 cancelled，便于区分“已中断”与“未开始”。
            cancelled_extra=sum(1 for future in futures if future.cancelled()),
        )
        _print_summary(summary)
        manifest = _write_manifest(
            config,
            root,
            phase,
            tasks,
            tasks_path,
            counts,
            run_id=run_id,
            workers=workers,
            timeout_s=timeout_s,
            resume=resume,
            limit=limit,
            started_utc=started_utc,
            phase_start=phase_start,
            plan=plan,
            summary=summary,
        )
        _write_run_record(config, root, phase, manifest)
        _write_catalog(config, root, phase, manifest)
        raise

    summary = _build_summary(
        config,
        run_id=run_id,
        phase=phase,
        counts=counts,
        attempted=attempted,
        succeeded=succeeded,
        strict=bool(fail_on_zero_success),
        workers=int(workers),
    )
    _print_summary(summary)
    manifest = _write_manifest(
        config,
        root,
        phase,
        tasks,
        tasks_path,
        counts,
        run_id=run_id,
        workers=workers,
        timeout_s=timeout_s,
        resume=resume,
        limit=limit,
        started_utc=started_utc,
        phase_start=phase_start,
        plan=plan,
        summary=summary,
    )
    _write_run_record(config, root, phase, manifest)
    _write_catalog(config, root, phase, manifest)
    if blocked_invalid or counts.get("error", 0) or counts.get("unknown", 0):
        return 1
    # --fail-on-zero-success（opt-in）：默认语义不变；启用时零成功/零尝试即失败。
    if fail_on_zero_success and (attempted == 0 or succeeded == 0):
        return 1
    return 0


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
    fail_on_zero_success: bool = False,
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
        fail_on_zero_success: opt-in 严格退出：本 run 零尝试或零成功时返回 1；
            默认 False 时退出码语义完全不变。
    """
    if phase not in PHASES:
        raise SchedulerError(f"未知阶段：{phase!r}")
    if workers <= 0:
        raise SchedulerError("workers 必须为正整数")
    # E-103：多 worker 并发路径尚未做本项目范围内的并发正确性验证。默认保留
    # 兼容行为（不改变并发/退出码），但显式告警，避免把未验证并发当成已实测。
    if workers > 1:
        LOGGER.warning(
            "workers=%d：多进程并发未经本项目并发正确性验证；"
            "默认保留兼容行为，本次运行不宣称并发性能/正确性实测"
            "（见 scripts/exp/README.md）",
            workers,
        )
    root = resolve_campaign_root(config, campaign_root)
    tasks_path = phase_tasks_path(config, root, phase)
    if not tasks_path.is_file():
        # 显式准备前置：本入口在任何模式下都不生成任务清单、不启动 worker。
        # 合法准备流程由既有 materialize_campaign API 在独立临时目录完成，
        # 生成结果通过 --dry-run 只校验，确认真实运行是用户的后续显式动作。
        raise SchedulerError(
            f"任务清单不存在：{tasks_path}；本入口不会自动生成阶段任务清单，"
            "也不会因此启动 worker（含 --dry-run）。请先安全准备：把 config.yaml "
            "的 paths.root 指向全新临时目录，调用既有 "
            "scripts.exp.r1d_tuning_cases.materialize_campaign(config, phase) 独立"
            "生成候选/case/物理条件/协议/任务清单（物化幂等，已存在且内容不一致时"
            "拒绝覆盖），再用本入口 --dry-run 只校验配置、门禁与任务清单。"
        )
    tasks = read_tasks(tasks_path)
    _check_phase_inputs(config, root, phase, tasks)

    if episode_command is None:
        episode_command = [sys.executable, str(DEFAULT_EPISODE_SCRIPT)]
    if not episode_command:
        raise SchedulerError("episode_command 不能为空")
    script = Path(
        episode_command[-1] if len(episode_command) == 1 else episode_command[1]
    )
    timeout = float(config.timeout_s if timeout_s is None else timeout_s)
    if timeout <= 0:
        raise SchedulerError("timeout_s 必须为正")
    if not dry_run and not script.is_file():
        raise SchedulerError(f"单回合脚本不存在：{script}")

    with CoordinatorLock(root):
        # 门禁必须在锁内、真正启动任何子进程之前完成：P1 需要 P0 冻结，
        # P2–P4 需要上一阶段决策并通过精确展开计划核对。
        phase_start, plan = _validate_phase_gates(
            config,
            root,
            phase,
            tasks,
            workers=int(workers),
            timeout_s=timeout,
        )
        planned_task_count = int(plan["task_count"])
        if planned_task_count != len(tasks):
            raise SchedulerError(
                f"{phase} 任务清单与展开计划规模不一致："
                f"tasks={len(tasks)} planned={planned_task_count}"
            )
        if planned_task_count == 0:
            # 两个模式都停止：不启动空实验，也不写 run record（避免伪造一次
            # 什么都没跑的 run）；dry-run 与真实运行都直接成功返回（除非
            # --fail-on-zero-success 显式要求零尝试即失败）。
            LOGGER.info(
                "%s 阶段展开为 0 个任务（所有模式已停止），跳过执行",
                phase,
            )
            summary = _build_summary(
                config,
                run_id=_new_run_id(),
                phase=phase,
                counts={},
                attempted=0,
                succeeded=0,
                strict=bool(fail_on_zero_success),
                workers=int(workers),
                dry_run=bool(dry_run),
            )
            _print_summary(summary)
            if fail_on_zero_success and not dry_run:
                return 1
            return 0
        if dry_run:
            summary = _build_summary(
                config,
                run_id=_new_run_id(),
                phase=phase,
                counts={},
                attempted=0,
                succeeded=0,
                strict=bool(fail_on_zero_success),
                workers=int(workers),
                dry_run=True,
            )
            _print_summary(summary)
            return 0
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
            phase_start=phase_start,
            plan=plan,
            fail_on_zero_success=bool(fail_on_zero_success),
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
    parser.add_argument(
        "--fail-on-zero-success",
        action="store_true",
        default=False,
        help="本 run 零尝试或零成功时以退出码 1 结束（默认关闭，行为不变）",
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
            fail_on_zero_success=bool(args.fail_on_zero_success),
        )
    except (SchedulerError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
