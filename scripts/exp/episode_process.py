"""T2 调度器的子进程执行、进程树管理与 completion 验证。

调度器只负责“启动一个回合的子进程并等它结束”，不在这里导入 MuJoCo。
每个子进程写自己的 attempt 目录；本模块负责：

- 构造 ``_run_r1d_tuning_episode.py`` 的命令行；
- 固定单线程数值库环境；
- POSIX 独立进程组 / Windows Job Object 的进程树清理；
- 从实际启动时刻计算超时；
- 验证 ``completion.json`` 的身份、schema、终态与 artifact 摘要；
- 写 ``process.json`` 进程记录，供崩溃恢复时判定是否仍有存活进程；
- 按 plan L68 优先级写**一次不可变** ``attempt_resolution.json``，
  把运行判定统一成 ``validated`` / ``invalid`` / ``unknown`` 三种输入证明。

本模块不导入 MuJoCo、不加载模型；运行判定只读文件事实，不猜正常退出。
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_evidence import (
    INPUT_VALIDATION_NAME,
    AttemptResolutionError,
    EvidenceError,
    EvidenceIdentityError,
    read_attempt_resolution,
    read_input_validation,
    write_attempt_resolution,
)
from scripts.exp.r1d_tuning_schema import (
    AttemptResult,
    TaskSpec,
    assert_task_executable,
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


#: 进程记录文件名与 schema（崩溃恢复用；只有 worker 进程本身写/删）。
PROCESS_NAME = "process.json"
PROCESS_SCHEMA = "r1d_tuning_process_v1"


class CompletionValidationError(RuntimeError):
    """completion.json 缺失、损坏、身份不符或 artifact 摘要不一致。"""


class ConcurrentAttemptError(RuntimeError):
    """崩溃恢复时发现 attempt 仍被存活进程占用，拒绝并发写同一个 attempt。"""


@dataclass(frozen=True)
class ProcessOutcome:
    """一次子进程启动的可审计结果。"""

    exit_code: int | None
    timed_out: bool
    wall_time_s: float
    error: str | None
    started_utc: str
    finished_utc: str
    #: 协调器主动中断（KeyboardInterrupt/取消）标记；默认 False 保持旧构造兼容。
    interrupted: bool = False


class ProcessRegistry:
    """记录本协调器拥有的子进程，取消时只杀这些进程。"""

    def __init__(self) -> None:
        self._processes: set[subprocess.Popen[bytes]] = set()
        #: 协调器主动取消信号：置位后 run_episode_subprocess 会终止子进程树。
        self._cancel_event = threading.Event()

    @property
    def cancel_event(self) -> threading.Event:
        """返回可传给 :func:`run_episode_subprocess` 的取消事件。"""
        return self._cancel_event

    @property
    def cancelled(self) -> bool:
        """是否已请求取消（KeyboardInterrupt/信号处理路径用）。"""
        return self._cancel_event.is_set()

    def cancel(self) -> None:
        """请求取消；已在等待中的子进程会在 0.1s 轮询内终止。"""
        self._cancel_event.set()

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


def _wait_process_exit(
    process: subprocess.Popen[bytes], timeout_s: float
) -> None:
    """等待已终止进程退出；超时仍不强杀（树已被 terminate）只记录。"""
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _LOGGER.warning("终止后进程仍未退出（pid=%s）", process.pid)


def run_episode_subprocess(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    stdout_path: Path,
    stderr_path: Path,
    registry: ProcessRegistry | None = None,
    attempt_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
) -> ProcessOutcome:
    """启动一个回合并等待；超时从实际启动时刻计算。

    ``attempt_dir`` 提供时，Popen 成功后立即原子写 ``process.json``
    （``pid`` + 启动时刻），等待结束再原子更新为终态（含 ``interrupted``）。
    崩溃恢复据此判断是否仍有存活进程，禁止并发写同一个 attempt。

    取消语义（R1-03）：``cancel_event`` 置位（或未显式传入时使用
    ``registry.cancel_event``）后，0.1s 轮询会终止子进程树、等待退出、
    以 ``interrupted=True`` 写 ``process.json`` 终态并返回主动中断结果；
    ``KeyboardInterrupt`` 同样收尾后重新抛出，绝不留 running marker。
    """
    started_utc = _utc_now()
    started = time.monotonic()
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    process: subprocess.Popen[bytes] | None = None
    job: _WindowsJob | None = None
    timed_out = False
    interrupted = False
    finished_written = False
    error: str | None = None
    exit_code: int | None = None
    if cancel_event is None and registry is not None:
        cancel_event = registry.cancel_event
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
            _write_process_started(attempt_dir, process.pid, started_utc)
            if os.name == "nt":
                job = _WindowsJob()
                job.assign(process.pid)
            try:
                deadline = time.monotonic() + max(0.001, float(timeout_s))
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        interrupted = True
                        error = "interrupted"
                        _terminate_process_tree(process, job=job)
                        _wait_process_exit(process, 5.0)
                        exit_code = process.returncode
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        timed_out = True
                        error = f"timeout after {timeout_s:.3f}s"
                        _terminate_process_tree(process, job=job)
                        _wait_process_exit(process, 5.0)
                        exit_code = process.returncode
                        break
                    try:
                        exit_code = process.wait(timeout=min(0.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except KeyboardInterrupt:
                interrupted = True
                error = "interrupted"
                _terminate_process_tree(process, job=job)
                _wait_process_exit(process, 5.0)
                exit_code = process.returncode
                _write_process_finished(
                    attempt_dir,
                    exit_code=exit_code,
                    timed_out=False,
                    wall_time_s=time.monotonic() - started,
                    error=error,
                    started_utc=started_utc,
                    interrupted=True,
                )
                finished_written = True
                raise
            finally:
                if registry is not None:
                    registry.unregister(process)
    except OSError as exc:
        error = f"启动子进程失败：{exc}"
    finally:
        if job is not None:
            job.close()
    wall = time.monotonic() - started
    if not finished_written:
        if error is None and not timed_out and exit_code not in (0, None):
            error = f"子进程退出码 {exit_code}"
        _write_process_finished(
            attempt_dir,
            exit_code=exit_code,
            timed_out=timed_out,
            wall_time_s=wall,
            error=error,
            started_utc=started_utc,
            interrupted=interrupted,
        )
    return ProcessOutcome(
        exit_code=exit_code,
        timed_out=timed_out,
        wall_time_s=wall,
        error=error,
        started_utc=started_utc,
        finished_utc=_utc_now(),
        interrupted=interrupted,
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


# ---------------------------------------------------------------------------
# process.json 进程记录（只在协调器进程里读写；worker 不感知）
# ---------------------------------------------------------------------------

_LOGGER = logging.getLogger(__name__)


def process_record_path(attempt_dir: Path) -> Path:
    """返回 attempt 目录下的进程记录路径。"""
    return Path(attempt_dir) / PROCESS_NAME


def read_process_record(attempt_dir: Path) -> dict[str, Any] | None:
    """读取 ``process.json``；缺失返回 None，损坏抛 ValueError。"""
    path = process_record_path(attempt_dir)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"process.json 无法解析：{path}：{exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"process.json 顶层必须是对象：{path}")
    return payload


def _pid_is_alive(pid: int) -> bool:
    """判断 pid 是否仍存活；只做存在性探测，不发送任何实际信号。"""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":  # Windows 上 os.kill(pid, 0) 会真的终止进程，不能这样探测
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # 进程存在但属于其它用户
        return True
    except OSError:
        return False
    return True


def _write_process_started(
    attempt_dir: Path | None, pid: int, started_utc: str
) -> None:
    """Popen 成功后写 ``process.json``（state=running）；失败只告警不中断回合。"""
    if attempt_dir is None:
        return
    payload = {
        "schema": PROCESS_SCHEMA,
        "pid": pid,
        "started_utc": started_utc,
        "state": "running",
    }
    try:
        atomic_write_json(process_record_path(attempt_dir), payload)
    except OSError as exc:  # 审计记录写失败不应掩盖仿真本身的失败路径
        _LOGGER.warning("写 process.json 失败：%s（%s）", attempt_dir, exc)


def _write_process_finished(
    attempt_dir: Path | None,
    *,
    exit_code: int | None,
    timed_out: bool,
    wall_time_s: float,
    error: str | None,
    started_utc: str,
    interrupted: bool = False,
) -> None:
    """把 ``process.json`` 更新为终态；保留 pid 供崩溃恢复判断。"""
    if attempt_dir is None:
        return
    payload: dict[str, Any] = {
        "schema": PROCESS_SCHEMA,
        "pid": None,
        "started_utc": started_utc,
        "state": "finished",
        "finished_utc": _utc_now(),
        "exit_code": exit_code,
        "timed_out": bool(timed_out),
        "interrupted": bool(interrupted),
        "wall_time_s": float(wall_time_s),
        "error": error,
    }
    started = read_process_record(attempt_dir)
    if started is not None and isinstance(started.get("pid"), int):
        payload["pid"] = started["pid"]
    try:
        atomic_write_json(process_record_path(attempt_dir), payload)
    except OSError as exc:
        _LOGGER.warning("更新 process.json 失败：%s（%s）", attempt_dir, exc)


# ---------------------------------------------------------------------------
# attempt 运行判定（attempt_resolution.json）
# ---------------------------------------------------------------------------


def _attempt_identifier(attempt_dir: Path) -> str:
    """取出并校验 attempt 目录名（``attempt-<数字>``）。"""
    name = Path(attempt_dir).name
    prefix = "attempt-"
    if not name.startswith(prefix) or not name[len(prefix):].isdigit():
        raise ValueError(f"attempt 目录名必须形如 attempt-0001：{attempt_dir}")
    return name


def _check_resolution_identity(
    payload: Mapping[str, Any], task: TaskSpec, attempt_id: str
) -> None:
    """校验运行判定记录绑定的任务/attempt 身份。"""
    if payload.get("task") != task.task_id:
        raise EvidenceIdentityError(
            "attempt_resolution.task 与任务不一致："
            f"{payload.get('task')!r} != {task.task_id!r}"
        )
    if payload.get("attempt") != attempt_id:
        raise EvidenceIdentityError(
            "attempt_resolution.attempt 与目录不一致："
            f"{payload.get('attempt')!r} != {attempt_id!r}"
        )


def _input_validation_state(
    attempt_dir: Path, task: TaskSpec, attempt_id: str
) -> dict[str, Any]:
    """读取并校验 ``input_validation.json``，返回判定所需状态。

    Returns:
        dict: ``state`` 取 ``validated`` / ``unvalidated`` / ``missing`` /
        ``corrupt``，另含 ``digest``（文件存在时的真实摘要）、``record`` 与
        ``detail``（损坏原因）。
    """
    path = Path(attempt_dir) / INPUT_VALIDATION_NAME
    if not path.exists():
        return {
            "state": "missing",
            "digest": None,
            "record": None,
            "detail": "input_validation_missing",
        }
    digest = sha256_file(path)
    try:
        record = read_input_validation(attempt_dir)
    except (EvidenceError, OSError) as exc:
        return {
            "state": "corrupt",
            "digest": digest,
            "record": None,
            "detail": str(exc),
        }
    if record is None:  # 理论上不会发生（文件存在）
        return {
            "state": "corrupt",
            "digest": digest,
            "record": None,
            "detail": "read_input_validation 返回 None",
        }
    expected = {
        "campaign_id": task.campaign_id,
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "code_identity_hash": task.code_identity_hash,
        "task_payload_hash": task.task_payload_sha256,
        "protocol_hash": task.evaluation_protocol_hash,
    }
    for field, wanted in expected.items():
        actual = record.get(field)
        if actual != wanted:
            return {
                "state": "corrupt",
                "digest": digest,
                "record": record,
                "detail": f"input_validation.{field} 与任务不一致：{actual!r} != {wanted!r}",
            }
    if record.get("validated") is not True:
        return {
            "state": "unvalidated",
            "digest": digest,
            "record": record,
            "detail": "input_validation_not_validated"
            + (
                f"：{record.get('failure_reason')}"
                if isinstance(record.get("failure_reason"), str)
                else ""
            ),
        }
    return {"state": "validated", "digest": digest, "record": record, "detail": None}


def _completion_state(
    attempt_dir: Path, task: TaskSpec, attempt_id: str
) -> dict[str, Any]:
    """读取并校验 ``completion.json``，返回判定所需状态。

    Returns:
        dict: ``state`` 取 ``valid`` / ``missing`` / ``corrupt``，另含
        ``digest``、``result``（有效时的 AttemptResult）与 ``detail``。
    """
    path = Path(attempt_dir) / "completion.json"
    if not path.exists():
        return {"state": "missing", "digest": None, "result": None, "detail": None}
    digest = sha256_file(path)
    try:
        result = validate_completion(attempt_dir, task, attempt_id)
    except (CompletionValidationError, ValueError, OSError) as exc:
        return {
            "state": "corrupt",
            "digest": digest,
            "result": None,
            "detail": str(exc),
        }
    return {"state": "valid", "digest": digest, "result": result, "detail": None}


def _resolution_payload(
    task: TaskSpec,
    attempt_id: str,
    *,
    input_validation_sha256: str | None,
    completion_sha256: str | None,
    outcome: ProcessOutcome,
    effective_status: str,
    validation_status: str,
    error_kind: str | None,
    reason: str | None,
    interrupted: bool | None = None,
) -> dict[str, Any]:
    """构造 ``write_attempt_resolution`` 所需的 13 个基础字段。

    ``interrupted`` 显式给出时覆盖 ``outcome.interrupted``（例如主动中断
    分支即使 outcome 来自崩溃恢复 stub 也要记为中断事实）。
    """
    return {
        "task": task.task_id,
        "attempt": attempt_id,
        "input_validation_sha256": input_validation_sha256,
        "completion_sha256": completion_sha256,
        "exit_code": outcome.exit_code,
        "timed_out": bool(outcome.timed_out),
        "interrupted": (
            bool(outcome.interrupted) if interrupted is None else bool(interrupted)
        ),
        "effective_status": effective_status,
        "validation_status": validation_status,
        "error_kind": error_kind,
        "reason": reason,
    }


def _attempt_result_from_resolution(
    task: TaskSpec,
    attempt_id: str,
    payload: Mapping[str, Any],
    *,
    completion_result: AttemptResult | None = None,
    wall_time_s: float | None = None,
) -> AttemptResult:
    """把运行判定映射成调度器可消费的 AttemptResult。

    只有 ``validation_status == "validated"`` 且终态状态为
    ``ok/failed/timeout/error`` 时才是终态；``invalid`` / ``unknown`` /
    ``interrupted`` 一律返回非终态 ``status="interrupted"``，强制调度器在
    resume 时开新 attempt 或阻断阶段，不能被当成成功。
    """
    effective = str(payload.get("effective_status"))
    validation = str(payload.get("validation_status"))
    terminal = validation == "validated" and effective in (
        "ok",
        "failed",
        "timeout",
        "error",
    )
    metadata = {
        "scheduler": "r1d_tuning_t2",
        "exit_code": payload.get("exit_code"),
        "timed_out": payload.get("timed_out"),
        "interrupted": payload.get("interrupted"),
        "validation_status": validation,
        "effective_status": effective,
        "error_kind": payload.get("error_kind"),
        "resolution_reason": payload.get("reason"),
    }
    if completion_result is not None:
        metadata["completion_status"] = completion_result.status
    resolved_wall = wall_time_s
    if resolved_wall is None and completion_result is not None:
        resolved_wall = completion_result.wall_time_s
    if resolved_wall is None:
        resolved_wall = 0.0
    if terminal:
        return AttemptResult(
            schema_version="r1d_tuning_attempt_v1",
            task_id=task.task_id,
            attempt_id=attempt_id,
            status=effective,
            failure_reason=payload.get("reason")
            if effective in ("failed", "timeout", "error")
            else None,
            metrics=dict(completion_result.metrics)
            if completion_result is not None
            else {"safe_complete_success": False},
            artifacts=dict(completion_result.artifacts)
            if completion_result is not None
            else {},
            wall_time_s=max(0.0, float(resolved_wall)),
            started_utc=completion_result.started_utc
            if completion_result is not None
            else None,
            finished_utc=completion_result.finished_utc
            if completion_result is not None
            else None,
            execution_metadata=metadata,
        )
    return AttemptResult(
        schema_version="r1d_tuning_attempt_v1",
        task_id=task.task_id,
        attempt_id=attempt_id,
        status="interrupted",
        failure_reason=str(payload.get("reason") or effective),
        metrics={"safe_complete_success": False},
        artifacts={},
        wall_time_s=max(0.0, float(resolved_wall)),
        execution_metadata=metadata,
    )


_INTEGRITY_ERROR_KINDS = frozenset(
    {"input_integrity_error", "artifact_integrity_error"}
)


def _completion_integrity_error_kind(
    completion: AttemptResult,
) -> str | None:
    """读取 completion 显式声明的输入/产物完整性故障类别。

    worker 在“回合已运行但证据序列化/校验失败”时写
    ``execution_metadata.error_kind="artifact_integrity_error"``；resolver
    必须把它升级为 ``invalid``，不能只凭已 validated 的输入与 exit=1 标成
    合法执行失败（R1-07）。
    """
    metadata = completion.execution_metadata
    if not isinstance(metadata, Mapping):
        return None
    kind = metadata.get("error_kind")
    if isinstance(kind, str) and kind in _INTEGRITY_ERROR_KINDS:
        return kind
    return None


def resolve_attempt_outcome(
    task: TaskSpec, attempt_dir: Path, outcome: ProcessOutcome
) -> AttemptResult:
    """按合同 §4.2 严格优先级写一次不可变运行判定并返回调度器用结果。

    优先级（高→低）：

    1. 已有 ``attempt_resolution.json`` → 身份校验后复用（不可覆盖）；
    2. ``input_validation`` 损坏/身份不符/``validated=False`` → ``invalid`` +
       ``input_integrity_error``（禁止降级 unknown，禁止重试成科学失败）；
    3. ``completion`` 损坏/校验失败 → ``invalid`` + ``artifact_integrity_error``
       （损坏优先，即使输入缺失也阻断）；
    4. ``completion`` 有效但显式声明 ``error_kind`` 属完整性故障 → ``invalid``
       + 该 kind（worker 已运行完但证据不可核验）；
    5. 主动中断（outcome.interrupted 或 completion.status=="interrupted"）→
       ``interrupted``（非终态；validation 仅在有 validated 输入时成立）；
    6. 超时 → 有 validated 输入证明则 ``timeout``，否则 ``unknown``；
    7. 非零退出码 → 有 validated 输入证明则 ``error`` + ``execution_error``，
       否则 ``unknown``；
    8. completion 有效 + 输入 validated → 沿用 completion 状态；
    9. completion 缺失：输入 validated → ``error`` + ``execution_error``，
       否则 ``unknown``。

    Args:
        task: v2 可执行任务（v1 会抛 ValueError）。
        attempt_dir: attempt 目录（``attempt-<数字>``）。
        outcome: 子进程执行结果。

    Returns:
        AttemptResult: 已写出的运行判定对应的调度器结果。

    Raises:
        ValueError: 任务不可执行或目录名不合规。
        EvidenceIdentityError/EvidenceIntegrityError: 既有判定损坏或身份冲突。
        AttemptResolutionError: 既有判定不可覆盖且无法解析。
    """
    attempt_dir = Path(attempt_dir)
    attempt_id = _attempt_identifier(attempt_dir)
    assert_task_executable(task)
    existing = read_attempt_resolution(attempt_dir)
    if existing is not None:
        _check_resolution_identity(existing, task, attempt_id)
        return _attempt_result_from_resolution(task, attempt_id, existing)

    input_state = _input_validation_state(attempt_dir, task, attempt_id)
    completion_state = _completion_state(attempt_dir, task, attempt_id)
    input_digest = input_state["digest"]
    completion_digest = completion_state["digest"]
    completion_result = completion_state["result"]
    input_validated = input_state["state"] == "validated"

    if input_state["state"] in ("corrupt", "unvalidated"):
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=outcome,
            effective_status="invalid",
            validation_status="invalid",
            error_kind="input_integrity_error",
            reason=f"input_validation_integrity_error：{input_state['detail']}",
        )
    elif completion_state["state"] == "corrupt":
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=outcome,
            effective_status="invalid",
            validation_status="invalid",
            error_kind="artifact_integrity_error",
            reason=f"completion_integrity_error：{completion_state['detail']}",
        )
    elif (
        completion_result is not None
        and (integrity_kind := _completion_integrity_error_kind(completion_result))
        is not None
    ):
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=outcome,
            effective_status="invalid",
            validation_status="invalid",
            error_kind=integrity_kind,
            reason=(
                f"completion_error_kind：{integrity_kind}"
                + (
                    f"：{completion_result.failure_reason}"
                    if completion_result.failure_reason
                    else ""
                )
            ),
        )
    elif outcome.interrupted or (
        completion_result is not None and completion_result.status == "interrupted"
    ):
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=outcome,
            effective_status="interrupted",
            validation_status="validated" if input_validated else "unknown",
            error_kind="interrupted",
            reason="outcome_interrupted"
            if outcome.interrupted
            else "completion_interrupted",
            interrupted=True,
        )
    elif outcome.timed_out:
        if input_validated:
            base = _resolution_payload(
                task,
                attempt_id,
                input_validation_sha256=input_digest,
                completion_sha256=completion_digest,
                outcome=outcome,
                effective_status="timeout",
                validation_status="validated",
                error_kind="timeout",
                reason=outcome.error or "wall_timeout",
            )
        else:
            base = _resolution_payload(
                task,
                attempt_id,
                input_validation_sha256=input_digest,
                completion_sha256=completion_digest,
                outcome=outcome,
                effective_status="unknown",
                validation_status="unknown",
                error_kind=None,
                reason="timeout_without_validated_input",
            )
    elif outcome.exit_code not in (0, None):
        if input_validated:
            base = _resolution_payload(
                task,
                attempt_id,
                input_validation_sha256=input_digest,
                completion_sha256=completion_digest,
                outcome=outcome,
                effective_status="error",
                validation_status="validated",
                error_kind="execution_error",
                reason=outcome.error or f"子进程退出码 {outcome.exit_code}",
            )
        else:
            base = _resolution_payload(
                task,
                attempt_id,
                input_validation_sha256=input_digest,
                completion_sha256=completion_digest,
                outcome=outcome,
                effective_status="unknown",
                validation_status="unknown",
                error_kind=None,
                reason="nonzero_exit_without_validated_input",
            )
    elif completion_result is not None and input_validated:
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=outcome,
            effective_status=completion_result.status,
            validation_status="validated",
            error_kind=None,
            reason=None,
        )
    elif completion_result is None and input_validated:
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=None,
            outcome=outcome,
            effective_status="error",
            validation_status="validated",
            error_kind="execution_error",
            reason=outcome.error or "completion_missing",
        )
    else:
        # completion 有效但输入未 validated，或两边都缺失：无 validated 证据。
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=outcome,
            effective_status="unknown",
            validation_status="unknown",
            error_kind=None,
            reason=(
                "completion_without_validated_input"
                if completion_result is not None
                else str(input_state["detail"])
            ),
        )

    try:
        payload = write_attempt_resolution(attempt_dir, base)
    except AttemptResolutionError:
        # 并发写者已先落盘：复用既有记录（不可变，不覆盖）
        payload = read_attempt_resolution(attempt_dir)
        if payload is None:
            raise
        _check_resolution_identity(payload, task, attempt_id)
    return _attempt_result_from_resolution(
        task,
        attempt_id,
        payload,
        completion_result=completion_result
        if str(payload.get("validation_status")) == "validated"
        else None,
        wall_time_s=outcome.wall_time_s,
    )


def scan_existing_attempt(task: TaskSpec, attempt_dir: Path) -> AttemptResult:
    """崩溃恢复扫描：读取既有判定，或在确认无存活进程后写 interrupted 判定。

    - 已有 ``attempt_resolution.json`` → 读取校验后返回（invalid 仍是 invalid）；
    - ``process.json`` 指示的进程仍存活 → 抛 ``ConcurrentAttemptError`` 拒绝并发；
    - input_validation 损坏或 ``validated=False`` → 写 ``invalid`` +
      ``input_integrity_error``（与 ``resolve_attempt_outcome`` 一致，保留原文件）；
    - completion 损坏 → 写 ``invalid`` + ``artifact_integrity_error``；
    - 其它未落盘判定的情况 → 写一次 ``interrupted`` 判定（不猜正常退出）。

    Returns:
        AttemptResult: 恢复出的结果；``interrupted``/``unknown`` 均为非终态。
    """
    attempt_dir = Path(attempt_dir)
    attempt_id = _attempt_identifier(attempt_dir)
    assert_task_executable(task)
    existing = read_attempt_resolution(attempt_dir)
    if existing is not None:
        _check_resolution_identity(existing, task, attempt_id)
        return _attempt_result_from_resolution(task, attempt_id, existing)

    process = read_process_record(attempt_dir)
    if process is not None and process.get("state") == "running":
        pid = process.get("pid")
        if _pid_is_alive(pid):  # type: ignore[arg-type]
            raise ConcurrentAttemptError(
                f"attempt 仍被存活进程占用（pid={pid}）：{attempt_dir}"
            )
    has_marker = (
        (attempt_dir / INPUT_VALIDATION_NAME).exists()
        or (attempt_dir / "completion.json").exists()
        or process is not None
    )
    if not has_marker:
        # 空 attempt（worker 尚未写任何标记）：直接返回非终态，交给调度器开新 attempt
        return AttemptResult(
            schema_version="r1d_tuning_attempt_v1",
            task_id=task.task_id,
            attempt_id=attempt_id,
            status="interrupted",
            failure_reason="empty_attempt",
            metrics={"safe_complete_success": False},
            artifacts={},
            wall_time_s=0.0,
            execution_metadata={"scheduler": "r1d_tuning_t2", "reason": "empty_attempt"},
        )

    input_state = _input_validation_state(attempt_dir, task, attempt_id)
    completion_state = _completion_state(attempt_dir, task, attempt_id)
    input_digest = input_state["digest"]
    completion_digest = completion_state["digest"]
    started_utc = (
        process.get("started_utc")
        if process is not None and isinstance(process.get("started_utc"), str)
        else _utc_now()
    )
    finished_utc = _utc_now()
    stub_outcome = ProcessOutcome(
        exit_code=process.get("exit_code")
        if process is not None and isinstance(process.get("exit_code"), int)
        else None,
        timed_out=bool(process.get("timed_out")) if process is not None else False,
        wall_time_s=float(process.get("wall_time_s", 0.0))
        if process is not None and isinstance(process.get("wall_time_s"), (int, float))
        else 0.0,
        error=None,
        started_utc=started_utc,
        finished_utc=finished_utc,
        interrupted=True,
    )
    # 协调器崩溃恢复与 resolve_attempt_outcome 同口径：损坏或明确
    # validated=False 的输入都是完整性阻断，不能洗成 interrupted/unknown。
    # 真实缺失 input_validation 不在此列（保持 interrupted/unknown）。
    if input_state["state"] in ("corrupt", "unvalidated"):
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=stub_outcome,
            effective_status="invalid",
            validation_status="invalid",
            error_kind="input_integrity_error",
            reason="coordinator_crashed_recovery："
            f"input_validation_integrity_error：{input_state['detail']}",
        )
    elif completion_state["state"] == "corrupt":
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=stub_outcome,
            effective_status="invalid",
            validation_status="invalid",
            error_kind="artifact_integrity_error",
            reason="coordinator_crashed_recovery："
            f"completion_integrity_error：{completion_state['detail']}",
        )
    elif (
        completion_state["state"] == "valid"
        and completion_state["result"] is not None
        and (
            integrity_kind := _completion_integrity_error_kind(
                completion_state["result"]
            )
        )
        is not None
    ):
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=stub_outcome,
            effective_status="invalid",
            validation_status="invalid",
            error_kind=integrity_kind,
            reason="coordinator_crashed_recovery："
            f"completion_error_kind：{integrity_kind}",
        )
    else:
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=stub_outcome,
            effective_status="interrupted",
            validation_status="validated"
            if input_state["state"] == "validated"
            else "unknown",
            error_kind="interrupted",
            reason="coordinator_crashed_recovery",
        )
    try:
        payload = write_attempt_resolution(attempt_dir, base)
    except AttemptResolutionError:
        payload = read_attempt_resolution(attempt_dir)
        if payload is None:
            raise
        _check_resolution_identity(payload, task, attempt_id)
    return _attempt_result_from_resolution(
        task,
        attempt_id,
        payload,
        completion_result=completion_state["result"]
        if str(payload.get("validation_status")) == "validated"
        and str(payload.get("effective_status")) in ("ok", "failed", "timeout", "error")
        else None,
        wall_time_s=stub_outcome.wall_time_s,
    )
