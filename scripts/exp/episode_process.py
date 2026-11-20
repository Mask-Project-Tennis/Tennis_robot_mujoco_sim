"""T2 调度器的子进程执行、进程树管理与 completion 验证。

调度器只负责“启动一个回合的子进程并等它结束”，不在这里导入 MuJoCo。
每个子进程写自己的 attempt 目录；本模块负责：

- 构造 ``_run_r1d_tuning_episode.py`` 的命令行；
- 固定单线程数值库环境；
- POSIX 独立进程组 / Windows Job Object 的进程树清理；
- 从实际启动时刻计算超时；
- 验证 ``completion.json`` 的身份、schema、终态与 artifact 摘要。
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    AttemptResult,
    TaskSpec,
    atomic_write_json,
    sha256_file,
)

#: 子进程导入数值库前必须固定的线程环境；避免 W 个进程各自开满 BLAS 线程。
THREAD_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONUTF8": "1",
    "PYTHONHASHSEED": "0",
}


class CompletionValidationError(RuntimeError):
    """completion.json 缺失、损坏、身份不符或 artifact 摘要不一致。"""


@dataclass(frozen=True)
class ProcessOutcome:
    """一次子进程启动的可审计结果。"""

    exit_code: int | None
    timed_out: bool
    wall_time_s: float
    error: str | None
    started_utc: str
    finished_utc: str


class ProcessRegistry:
    """记录本协调器拥有的子进程，取消时只杀这些进程。"""

    def __init__(self) -> None:
        self._processes: set[subprocess.Popen[bytes]] = set()

    def register(self, process: subprocess.Popen[bytes]) -> None:
        """登记一个刚启动的子进程。"""
        self._processes.add(process)

    def unregister(self, process: subprocess.Popen[bytes]) -> None:
        """子进程等待结束后注销。"""
        self._processes.discard(process)

    def terminate_all(self) -> None:
        """终止本协调器拥有的全部子进程树（不触碰其他 python 进程）。"""
        for process in list(self._processes):
            _terminate_process_tree(process, job=None)
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            self._processes.discard(process)


def _utc_now() -> str:
    """返回带时区的 UTC ISO 时间。"""
    return datetime.now(timezone.utc).isoformat()


def episode_environment(repo_root: Path) -> dict[str, str]:
    """构造子进程环境：继承当前环境并固定数值库线程数。"""
    env = dict(os.environ)
    env.update(THREAD_ENV)
    existing = env.get("PYTHONPATH", "")
    root = str(Path(repo_root).resolve())
    env["PYTHONPATH"] = root if not existing else root + os.pathsep + existing
    return env


def build_episode_command(
    episode_command: Sequence[str],
    *,
    tasks_path: Path,
    task_id: str,
    attempt_dir: Path,
) -> list[str]:
    """构造 ``_run_r1d_tuning_episode.py`` 的完整命令行。

    子进程从任务清单按 ``task_id`` 读取 TaskSpec，而不是重新推导配置；
    ``attempt_dir`` 是唯一写入根，避免多 worker 共享 CSV。
    """
    if not episode_command:
        raise ValueError("episode_command 不能为空")
    return [
        *[str(item) for item in episode_command],
        "--tasks",
        str(tasks_path),
        "--task-id",
        task_id,
        "--attempt-dir",
        str(attempt_dir),
    ]


def _terminate_process_tree(
    process: subprocess.Popen[bytes], *, job: Any | None
) -> None:
    """终止子进程及其派生进程；只作用于本次启动的进程树。"""
    if os.name == "nt":
        if job is not None:
            job.terminate()
        if process.poll() is None:
            process.kill()
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class _WindowsJob:
    """带 KILL_ON_JOB_CLOSE 的 Windows Job Object（仅 Windows 使用）。"""

    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("Job Object 只能在 Windows 上创建")
        from ctypes import wintypes

        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._handle = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())

        class _BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class _ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimits),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        ok = self._kernel32.SetInformationJobObject(
            self._handle,
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            self._kernel32.CloseHandle(self._handle)
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, pid: int) -> None:
        """把子进程加入 Job Object；失败时关闭容器并抛错。"""
        process_handle = self._kernel32.OpenProcess(0x0100 | 0x1000, False, pid)
        if not process_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            ok = self._kernel32.AssignProcessToJobObject(
                self._handle, process_handle
            )
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self._kernel32.CloseHandle(process_handle)

    def terminate(self) -> None:
        """终止 Job Object 中的全部进程。"""
        if self._handle:
            self._kernel32.TerminateJobObject(self._handle, 1)

    def close(self) -> None:
        """关闭句柄；KILL_ON_JOB_CLOSE 会清理仍存活的子进程。"""
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


def run_episode_subprocess(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    stdout_path: Path,
    stderr_path: Path,
    registry: ProcessRegistry | None = None,
) -> ProcessOutcome:
    """启动一个回合并等待；超时从实际启动时刻计算。"""
    started_utc = _utc_now()
    started = time.monotonic()
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    process: subprocess.Popen[bytes] | None = None
    job: _WindowsJob | None = None
    timed_out = False
    error: str | None = None
    exit_code: int | None = None
    try:
        with open(stdout_path, "wb") as stdout_file, open(
            stderr_path, "wb"
        ) as stderr_file:
            popen_kwargs: dict[str, Any] = {
                "cwd": str(cwd),
                "env": dict(env),
                "stdin": subprocess.DEVNULL,
                "stdout": stdout_file,
                "stderr": stderr_file,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = (
                    subprocess.CREATE_NEW_PROCESS_GROUP
                )
            else:
                popen_kwargs["start_new_session"] = True
            process = subprocess.Popen(list(command), **popen_kwargs)
            if registry is not None:
                registry.register(process)
            if os.name == "nt":
                job = _WindowsJob()
                job.assign(process.pid)
            try:
                process.wait(timeout=max(0.001, float(timeout_s)))
                exit_code = process.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_tree(process, job=job)
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                exit_code = process.returncode
                error = f"timeout after {timeout_s:.3f}s"
            finally:
                if registry is not None:
                    registry.unregister(process)
    except OSError as exc:
        error = f"启动子进程失败：{exc}"
    finally:
        if job is not None:
            job.close()
    wall = time.monotonic() - started
    if error is None and not timed_out and exit_code not in (0, None):
        error = f"子进程退出码 {exit_code}"
    return ProcessOutcome(
        exit_code=exit_code,
        timed_out=timed_out,
        wall_time_s=wall,
        error=error,
        started_utc=started_utc,
        finished_utc=_utc_now(),
    )


def _resolve_artifact_path(attempt_dir: Path, relative: str) -> Path:
    """解析 artifact 路径并拒绝逃逸 attempt 目录。"""
    root = attempt_dir.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise CompletionValidationError(
            f"artifact 路径逃逸 attempt 目录：{relative!r}"
        )
    return path


def validate_artifact_manifest(
    attempt_dir: Path, artifacts: Mapping[str, Any]
) -> None:
    """校验 completion 中的 artifact manifest。

    manifest 支持两种形式：

    - ``{"trajectory": "trajectory.npz"}``；
    - ``{"trajectory": {"path": "trajectory.npz", "sha256": "...", "size": 123}}``。
    """
    if not isinstance(artifacts, Mapping):
        raise CompletionValidationError("artifacts 必须是映射")
    for name, item in artifacts.items():
        if isinstance(item, str):
            relative = item
            expected_sha256 = None
            expected_size = None
        elif isinstance(item, Mapping):
            relative = item.get("path")
            expected_sha256 = item.get("sha256")
            expected_size = item.get("size")
            if not isinstance(relative, str) or not relative:
                raise CompletionValidationError(
                    f"artifact {name!r} 缺少 path"
                )
        else:
            raise CompletionValidationError(
                f"artifact {name!r} 的 manifest 类型不支持"
            )
        path = _resolve_artifact_path(attempt_dir, relative)
        if not path.is_file():
            raise CompletionValidationError(
                f"artifact 不存在：{name!r} -> {relative!r}"
            )
        if expected_size is not None and path.stat().st_size != int(
            expected_size
        ):
            raise CompletionValidationError(
                f"artifact 大小不符：{name!r} -> {relative!r}"
            )
        if expected_sha256 is not None:
            actual = sha256_file(path)
            if actual != str(expected_sha256):
                raise CompletionValidationError(
                    f"artifact SHA256 不符：{name!r} -> {relative!r}"
                )


def validate_completion(
    attempt_dir: Path, task: TaskSpec, attempt_id: str
) -> AttemptResult:
    """读取并验证一个 attempt 的 completion.json。"""
    completion_path = attempt_dir / "completion.json"
    if not completion_path.is_file():
        raise CompletionValidationError(
            f"缺少 completion.json：{completion_path}"
        )
    try:
        result = AttemptResult.load(completion_path)
    except Exception as exc:  # JSON/schema 错误统一转成可审计异常
        raise CompletionValidationError(
            f"completion.json 无法解析：{exc}"
        ) from exc
    if result.task_id != task.task_id:
        raise CompletionValidationError(
            f"completion task_id 不匹配：{result.task_id!r} != {task.task_id!r}"
        )
    if result.attempt_id != attempt_id:
        raise CompletionValidationError(
            f"completion attempt_id 不匹配：{result.attempt_id!r} != {attempt_id!r}"
        )
    if not result.is_terminal:
        if result.status != "interrupted":
            raise CompletionValidationError(
                f"completion 不是终态：{result.status!r}"
            )
        # interrupted 表示本次 attempt 被取消/中断，允许保留半成品，
        # 由后续 resume 新建 attempt；不校验可能不完整的 artifact。
        return result
    validate_artifact_manifest(attempt_dir, result.artifacts)
    return result


def write_infrastructure_completion(
    attempt_dir: Path,
    *,
    task: TaskSpec,
    attempt_id: str,
    status: str,
    failure_reason: str,
    outcome: ProcessOutcome,
    metadata: Mapping[str, Any] | None = None,
) -> AttemptResult | None:
    """在子进程没有写 completion 时，由协调器补一条基础设施失败记录。

    只有 ``completion.json`` 不存在时才写；已有损坏 completion 不覆盖，
    避免把不可审计的半成品伪装成成功。返回已写结果或 ``None``。
    """
    if status not in {"timeout", "error"}:
        raise ValueError(f"非法基础设施状态：{status!r}")
    completion_path = attempt_dir / "completion.json"
    if completion_path.exists():
        return None
    attempt_dir.mkdir(parents=True, exist_ok=True)
    result = AttemptResult(
        schema_version="r1d_tuning_attempt_v1",
        task_id=task.task_id,
        attempt_id=attempt_id,
        status=status,
        failure_reason=failure_reason,
        metrics={"safe_complete_success": False},
        artifacts={},
        wall_time_s=outcome.wall_time_s,
        started_utc=outcome.started_utc,
        finished_utc=outcome.finished_utc,
        execution_metadata={
            "scheduler": "r1d_tuning_t2",
            "exit_code": outcome.exit_code,
            "timed_out": outcome.timed_out,
            **dict(metadata or {}),
        },
    )
    result.save(completion_path)
    return result


def save_scheduler_error(
    attempt_dir: Path,
    *,
    task: TaskSpec,
    attempt_id: str,
    reason: str,
    outcome: ProcessOutcome | None,
) -> None:
    """把无法变成有效 completion 的错误写到独立文件，不覆盖原 completion。"""
    payload = {
        "schema": "r1d_tuning_scheduler_error_v1",
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "reason": reason,
        "outcome": None
        if outcome is None
        else {
            "exit_code": outcome.exit_code,
            "timed_out": outcome.timed_out,
            "wall_time_s": outcome.wall_time_s,
            "error": outcome.error,
        },
        "saved_utc": _utc_now(),
    }
    atomic_write_json(attempt_dir / "scheduler_error.json", payload)


def artifact_manifest_entry(path: Path) -> dict[str, Any]:
    """构造一个带 SHA256/size 的 artifact manifest 条目。"""
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }
