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
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from ctypes import wintypes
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


@dataclass
class _RegisteredProcess:
    """注册表条目：本次进程的进程组身份与 Windows Job 所有权。

    只有确认整棵进程树退出后才允许丢弃该条目/关闭 Job 句柄；清理未确认时
    必须保留它，供 :meth:`ProcessRegistry.terminate_all` 重试（唯一可重试身份）。
    """

    #: POSIX 独立进程组 id；Windows 或捕获失败时为 None。
    pgid: int | None = None
    #: 本次进程绑定的 Windows Job Object；POSIX 上恒为 None。
    job: _WindowsJob | None = None


class ProcessRegistry:
    """记录本协调器拥有的子进程及其所属进程组，取消时只杀这些进程。

    RV2/RV1-SP01 残留：注册项只有在**确认整棵进程树已退出**后才注销；
    清理无法确认时保留注册（连同捕获到的进程组身份），供协调器后续
    ``terminate_all`` 重试，不能凭 leader 退出就丢掉唯一可重试身份。
    """

    def __init__(self) -> None:
        #: 本协调器拥有的子进程 → 进程组身份与 Windows Job 所有权。
        self._processes: dict[
            subprocess.Popen[bytes], _RegisteredProcess
        ] = {}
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

    def register(
        self,
        process: subprocess.Popen[bytes],
        *,
        pgid: int | None = None,
    ) -> None:
        """登记一个刚启动的子进程及其所属进程组身份。

        Args:
            process: 已启动的子进程（POSIX 上通常是 supervisor）。
            pgid: Popen 成功后立即捕获的进程组 id；None 时在此刻尝试捕获。
        """
        if process in self._processes:
            return
        captured = pgid if pgid is not None else _capture_process_group(process)
        self._processes[process] = _RegisteredProcess(pgid=captured)

    def unregister(self, process: subprocess.Popen[bytes]) -> None:
        """确认整棵进程树已退出后注销子进程。"""
        self._processes.pop(process, None)

    def attach_job(self, process: subprocess.Popen[bytes], job: _WindowsJob) -> None:
        """把本次进程绑定的 Windows Job Object 所有权登记到注册条目。

        只有该 Job 句柄能在协调器退出/重试时确认整树是否清空；清理未确认时
        必须保留它，不能随 ``run_episode_subprocess`` 外层 finally 关闭。

        条目缺失（未注册/已被注销）时只记告警并**静默跳过**，不抛错；该
        路径不会触发 :meth:`retain_job` 兜底，因此 Job 句柄没有持久所有者
        （已知缺口，见 ``scripts/exp/README.md`` 的未验证边界）。

        Args:
            process: 已注册的子进程。
            job: 成功创建并绑定本次子进程（``assigned=True``）的 Job Object。
        """
        entry = self._processes.get(process)
        if entry is None:
            _LOGGER.warning(
                "注册表缺少该子进程，无法登记 Windows Job Object（pid=%s）",
                process.pid,
            )
            return
        entry.job = job

    def retain_job(
        self, process: subprocess.Popen[bytes], job: _WindowsJob
    ) -> None:
        """把 Job 句柄交给 registry **持久持有**（登记失败时的兜底所有者）。

        ``attach_job`` 这种登记动作本身也可能抛错（内存错误等）；若此时让
        异常直接逃逸，``run_episode_subprocess`` 局部变量里的 Job 句柄会随
        栈帧销毁而没人持有，既无法在清理未确认时支持 ``terminate_all``
        重试，也无法保证只关闭一次（MC-25）。

        因此登记抛错路径统一调用本方法：条目已存在则直接写入 ``entry.job``
        （幂等，重复调用不重复登记）；条目意外缺失时补一条注册记录，避免
        句柄再次无主。本方法只转移所有权，不关闭句柄。

        所有权缺口：``attach_job`` 因条目缺失而静默跳过（详见其 docstring）
        时不会走到本方法；本方法自身失败时同样无法建立持久所有者。这两种
        情况下 Job 句柄没有持久所有者，属已知未闭合缺口（见 README 未验证
        边界），不得表述为“已由 registry 持有”。

        Args:
            process: 本次子进程（注册表键）。
            job: 需要持久持有的 Windows Job Object 句柄。
        """
        entry = self._processes.get(process)
        if entry is None:
            entry = _RegisteredProcess()
            self._processes[process] = entry
            _LOGGER.warning(
                "注册表缺少该子进程，已补充登记以持久持有 Windows Job "
                "Object（pid=%s）",
                process.pid,
            )
        entry.job = job

    def terminate_all(self) -> None:
        """终止本协调器拥有的全部子进程树（不触碰其他 python 进程）。

        清理无法确认（进程组内仍有存活成员、Windows Job 未清空、或 leader
        未被回收）时**保留注册（含 Job 句柄）**，使协调器退出路径/下一轮还能
        重试；只有确认整树退出且 leader 已回收后才注销并关闭 Job 句柄，
        避免丢失唯一可重试身份。
        """
        for process, entry in list(self._processes.items()):
            # 优先使用注册时捕获的进程组身份；leader 退出后 pid 不可再解析。
            confirmed, cleanup_error = _terminate_process_tree_detailed(
                process, job=entry.job, pgid=entry.pgid
            )
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            except Exception:  # 单进程等待失败不能中断其它清理
                _LOGGER.warning(
                    "协调器退出时等待子进程失败（pid=%s）",
                    process.pid,
                    exc_info=True,
                )
            reaped = process.poll() is not None
            if confirmed and reaped:
                self._processes.pop(process, None)
                _close_windows_job(entry.job)
                continue
            detail = f"：{cleanup_error}" if cleanup_error else ""
            _LOGGER.warning(
                "协调器退出时进程树清理未确认（pid=%s）%s，保留注册以便重试",
                process.pid,
                detail,
            )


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


#: 进程树清理宽限：先 SIGTERM 让协作进程退出，再 SIGKILL 清理顽固后代。
#: 必须覆盖 supervisor 自身的清理窗口（worker 先退出 / 父死亡路径），
#: 否则协调器可能在 supervisor 还在清理时就误判“整树已退出”。
_TREE_TERM_GRACE_S = 1.5
_TREE_KILL_GRACE_S = 1.0
_TREE_POLL_S = 0.02

#: Windows Job Object 整树确认：活动进程数轮询上限与间隔。
#: 超时即视为“未确认”，绝不宣布清理完成（保守失败）。
_WINDOWS_JOB_EMPTY_TIMEOUT_S = 2.0
_WINDOWS_JOB_POLL_S = 0.02
#: Job Object / OpenProcess 的 Win32 常量（数值来自 Windows SDK 头文件）。
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
#: F-R2-SP01：AssignProcessToJobObject 需要目标进程的终止权限；缺该位时
#: 部分 Windows 配置会直接拒绝绑定，且 Job 无法可靠承担整树终止责任。
_PROCESS_TERMINATE = 0x0001
#: 打开目标进程时申请的最小访问掩码：SET_QUOTA | QUERY_LIMITED_INFORMATION |
#: PROCESS_TERMINATE = 0x1101。
_WINDOWS_JOB_PROCESS_ACCESS = (
    _PROCESS_SET_QUOTA
    | _PROCESS_QUERY_LIMITED_INFORMATION
    | _PROCESS_TERMINATE
)

#: Windows 启动闸门协议字节：父进程在 Job 绑定/登记完成后写该字节放行，
#: 闸门只有在读到它之后才启动真实 worker。
_WINDOWS_LAUNCH_GATE_GO = b"G"
#: 闸门未收到 GO（EOF/父进程死亡/绑定失败）时的退出码。
_WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE = 125
#: 闸门收到 GO 但无法启动真实命令时的退出码。
_WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE = 127
#: 未放行阶段失败的闸门回收宽限（EOF 后闸门应立即退出）。
_WINDOWS_LAUNCH_GATE_CONFIRM_TIMEOUT_S = 5.0


def _is_windows() -> bool:
    """是否运行在 Windows 上（平台分支的统一可注入判定点）。

    拆成函数而不是直接读 ``os.name``，是为了让单测能在 POSIX 上注入
    Windows 分支（用假 kernel32/假 Job），**不篡改全局 os.name** 影响其它
    测试；生产语义与 ``os.name == "nt"`` 完全一致。
    """
    return os.name == "nt"


def _capture_process_group(process: subprocess.Popen[bytes]) -> int | None:
    """捕获本次启动子进程所属的进程组 id（POSIX）。

    ``start_new_session=True`` 使 supervisor 成为独立 session/进程组 leader，
    worker 及其后代默认继承该组；这就是“本次所属进程树”的所有权边界。

    Returns:
        进程组 id；Windows、无法解析、或解析结果竟是协调器自身进程组时
        返回 None（调用方必须按“无法确认”处理，不能凭 leader 退出判整树退出）。
    """
    if _is_windows():
        return None
    try:
        pgid = os.getpgid(process.pid)
    except (ProcessLookupError, PermissionError, OSError):
        return None
    if pgid <= 0 or pgid == os.getpgrp():
        # 防御：绝不把协调器自身进程组当成本次清理目标。
        return None
    return pgid


def _process_group_exists(pgid: int) -> bool:
    """进程组是否仍有成员（信号 0 探测）。"""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def _process_group_members(pgid: int) -> list[int] | None:
    """扫描 ``/proc`` 返回进程组内的存活成员 pid（僵尸不算存活）。

    Returns:
        存活成员 pid 列表；平台无法枚举（非 Linux）时返回 None，
        调用方必须保守处理，不能当作“已清空”。
    """
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    members: list[int] = []
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text(encoding="utf-8")
        except OSError:
            continue
        # comm 可能含空格/括号：取最后一个 ')' 之后的字段，
        # 即 state(0) ppid(1) pgrp(2) session(3) ...
        tail = stat.rsplit(")", 1)[-1].split()
        if len(tail) < 3:
            continue
        try:
            state = tail[0]
            group = int(tail[2])
        except (IndexError, ValueError):
            continue
        if group != pgid or state == "Z":
            continue
        members.append(int(entry))
    return members


def _process_group_is_gone(pgid: int) -> bool:
    """进程组是否已无存活成员。

    组存在但无法枚举成员时按“未确认”返回 False（保守），
    绝不因为“看不见”就宣布清理完成。
    """
    if not _process_group_exists(pgid):
        return True
    members = _process_group_members(pgid)
    if members is None:
        return False
    return not members


def _wait_process_group_gone(pgid: int, timeout_s: float) -> bool:
    """在给定宽限内轮询等待进程组清空。"""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        if _process_group_is_gone(pgid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_TREE_POLL_S)


def _signal_process_group(pgid: int, sig: int) -> bool:
    """向指定进程组发信号；拒绝非法 id 与协调器自身进程组。"""
    if isinstance(pgid, bool) or not isinstance(pgid, int) or pgid <= 0:
        return False
    if _is_windows() or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


def _terminate_posix_tree(
    process: subprocess.Popen[bytes], *, pgid: int | None
) -> bool:
    """终止 POSIX 独立进程组并确认组内无存活成员（RV1-SP01 原语义）。

    Args:
        process: 已启动的子进程（POSIX 上通常是 supervisor）。
        pgid: Popen 成功后捕获的进程组 id；None 时尝试重新解析。

    Returns:
        是否确认整组已无存活成员；无法解析进程组或宽限内仍无法确认时
        返回 False，调用方不得据此写“清理成功”。
    """
    if pgid is None:
        pgid = _capture_process_group(process)
    if pgid is None:
        # 无法解析本次所属进程组：不能凭 leader 退出判整树退出。
        return False
    if _process_group_is_gone(pgid):
        return True
    _signal_process_group(pgid, signal.SIGTERM)
    if _wait_process_group_gone(pgid, _TREE_TERM_GRACE_S):
        return True
    _signal_process_group(pgid, signal.SIGKILL)
    return _wait_process_group_gone(pgid, _TREE_KILL_GRACE_S)


def _terminate_windows_tree(
    process: subprocess.Popen[bytes], job: Any | None
) -> tuple[bool, str | None]:
    """终止 Windows Job Object 并确认整树清空（仅处理本次拥有的进程）。

    整树确认三要件（缺一不可）：
    (a) 本次进程拥有有效绑定的 Job（句柄存在且 ``assigned=True``）；
    (b) ``TerminateJobObject`` 返回 BOOL 非零；
    (c) 轮询 ``QueryInformationJobObject`` 确认 ``ActiveProcesses`` 归零。
    job=None、未绑定、终止失败/异常、未清空、查询失败/超时一律返回 False；
    三者齐全才返回 True。绝不使用全局 taskkill，也不凭 leader 退出推断
    整树完成。

    Args:
        process: 已启动的子进程；确认失败时只尽力终止该 leader（不宣称完成）。
        job: 本次进程绑定成功的 Job Object；None 表示创建/绑定失败。

    Returns:
        ``(是否确认整树已退出, 未确认原因或 None)``。
    """
    reasons: list[str] = []
    job_owned = job is not None and bool(getattr(job, "assigned", False))
    terminate_ok = False
    empty_confirmed = False
    if job is None:
        reasons.append("没有 Job Object 句柄，无法确认整树退出")
    elif not job_owned:
        reasons.append(
            "Job Object 未绑定本次进程（assigned=False），无法确认整树退出"
        )
    else:
        try:
            terminate_ok = bool(job.terminate())
        except Exception as exc:  # noqa: BLE001 - 清理异常必须转为未确认
            reasons.append(f"TerminateJobObject 调用异常：{exc!r}")
        if terminate_ok:
            try:
                empty_confirmed = bool(
                    job.wait_empty(_WINDOWS_JOB_EMPTY_TIMEOUT_S)
                )
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"查询 Job Object 活动进程异常：{exc!r}")
            if not empty_confirmed and not reasons:
                reasons.append(
                    "Job Object 内仍有活动进程或查询未确认"
                    f"（超时 {_WINDOWS_JOB_EMPTY_TIMEOUT_S:.1f}s）"
                )
        elif not reasons:
            reasons.append("TerminateJobObject 返回失败，无法确认整树已终止")
    # 兜底：只终止本次 Popen 的 leader；终止失败不代表整树完成，也不触碰
    # 其它进程（禁止全局 taskkill /T）。
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass
    confirmed = job_owned and terminate_ok and empty_confirmed
    return confirmed, ("；".join(reasons) if reasons else None)


def _terminate_process_tree_detailed(
    process: subprocess.Popen[bytes],
    *,
    job: Any | None,
    pgid: int | None = None,
) -> tuple[bool, str | None]:
    """终止本次启动的进程树，返回 ``(是否确认整树退出, 未确认原因)``。

    Windows 走 Job Object 三要件确认（见 :func:`_terminate_windows_tree`）；
    其它平台保持 RV1-SP01 的独立进程组 SIGTERM→SIGKILL 语义。

    Args:
        process: 已启动的子进程（POSIX 上通常是 supervisor）。
        job: Windows Job Object；POSIX 传 None。
        pgid: Popen 成功后捕获的进程组 id；None 时尝试重新解析。

    Returns:
        ``(确认结果, 原因)``；确认成功时原因为 None。调用方不得把未确认
        结果写成“清理成功”。
    """
    if _is_windows():
        return _terminate_windows_tree(process, job)
    return _terminate_posix_tree(process, pgid=pgid), None


def _terminate_process_tree(
    process: subprocess.Popen[bytes],
    *,
    job: Any | None,
    pgid: int | None = None,
) -> bool:
    """终止本次启动的进程树并返回是否**确认**整树退出（兼容入口）。

    详细未确认原因见 :func:`_terminate_process_tree_detailed`。

    Args:
        process: 已启动的子进程（POSIX 上通常是 supervisor）。
        job: Windows Job Object；POSIX 传 None。
        pgid: Popen 成功后捕获的进程组 id；None 时尝试重新解析。

    Returns:
        是否确认整树已退出；Windows 需 Job 绑定+终止成功+活动进程归零，
        POSIX 需进程组内无存活成员。
    """
    confirmed, _reason = _terminate_process_tree_detailed(
        process, job=job, pgid=pgid
    )
    return confirmed


class _JobBasicLimits(ctypes.Structure):
    """JOBOBJECT_BASIC_LIMIT_INFORMATION 结构（Job Object 配置入参）。"""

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


class _JobIoCounters(ctypes.Structure):
    """IO_COUNTERS 结构（ExtendedLimitInformation 内的 I/O 统计）。"""

    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobExtendedLimits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION 结构（SetInformationJobObject 入参）。"""

    _fields_ = [
        ("BasicLimitInformation", _JobBasicLimits),
        ("IoInfo", _JobIoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JobBasicAccounting(ctypes.Structure):
    """JOBOBJECT_BASIC_ACCOUNTING_INFORMATION 结构（整树确认查询出参）。

    ``ActiveProcesses`` 是 Windows 整树确认的第三要件：只有它归零才说明
    Job 内已无活动进程；查询失败/超时一律按“未确认”处理。
    """

    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong),
        ("TotalKernelTime", ctypes.c_longlong),
        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


def _windows_last_error_code() -> int:
    """读取最近一次 Win32 错误码；平台不支持或读取失败返回 0。"""
    getter = getattr(ctypes, "get_last_error", None)
    if getter is None:
        return 0
    try:
        return int(getter())
    except Exception:  # noqa: BLE001 - 错误码读取失败不能掩盖 API 失败
        return 0


def _windows_error(action: str) -> OSError:
    """构造 Win32 API 失败异常（契约统一且可跨平台单测）。

    运行时（Windows）优先 ``ctypes.WinError(code, message)``：保留
    ``winerror`` 属性/错误码语义，同时保证异常文本含真实 Win32 API 名——
    ``WinError`` 默认使用的本地化 OS 消息（如 ``Access is denied.``）不含
    API 名，单靠它无法定位失败入口（MC-52）。POSIX 单测注入假 kernel32 时
    平台没有 ``ctypes.WinError``，退化为带错误码与 API 名文本的 ``OSError``。

    原生 Windows 上 ``WinError`` 是否把传入消息保留为 ``strerror`` 属待 S8
    原生验证项；Linux 注入替身只证明参数透传。

    Args:
        action: 失败的 API 名称，写入异常文本便于定位。

    Returns:
        待抛出的 ``OSError`` 实例。
    """
    code = _windows_last_error_code()
    message = f"{action} 失败（Win32 错误码 {code}）"
    factory = getattr(ctypes, "WinError", None)
    if factory is not None:
        try:
            return factory(code, message)
        except Exception:  # noqa: BLE001 - 退化为普通 OSError
            return OSError(message)
    return OSError(message)


def _configure_kernel32(kernel32: Any) -> None:
    """为 kernel32 入口标注 restype/argtypes（HANDLE/BOOL 语义显式化）。

    ctypes 默认按 C int 处理返回值：64 位 HANDLE 会被截断，BOOL 也需要固定
    按 4 字节判断。这里一次性标注，避免调用点各自猜测。

    Args:
        kernel32: ``ctypes.WinDLL("kernel32")`` 或单测替身。
    """
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
    ]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    kernel32.OpenProcess.restype = wintypes.HANDLE


def _load_kernel32() -> Any:
    """加载并配置 kernel32（仅 Windows）。

    Raises:
        OSError: 非 Windows 平台，或运行时缺少 ``ctypes.WinDLL``（极罕见）。
    """
    if not _is_windows():
        raise OSError("Job Object 只能在 Windows 上创建")
    factory = getattr(ctypes, "WinDLL", None)
    if factory is None:
        raise OSError(
            "当前 Python 运行时缺少 ctypes.WinDLL，无法创建 Job Object"
        )
    kernel32 = factory("kernel32", use_last_error=True)
    _configure_kernel32(kernel32)
    return kernel32


class _WindowsJob:
    """带 KILL_ON_JOB_CLOSE 的 Windows Job Object（仅 Windows 使用）。

    失败契约（统一并文档化）：
    - 创建/配置/绑定失败抛 ``OSError``（Windows 上为 ``ctypes.WinError``）；
    - ``terminate()`` / ``wait_empty()`` 返回 ``bool``：API 失败、查询异常、
      超时一律 False（保守，不宣布整树已清理）；
    - ``close()`` 幂等，重复调用不会重复 CloseHandle。
    """

    def __init__(self, *, kernel32: Any | None = None) -> None:
        """创建并配置 Job Object。

        Args:
            kernel32: 可注入的 kernel32 替身（单测用）；None 时加载真实
                ``ctypes.WinDLL("kernel32", use_last_error=True)`` 并标注契约。

        Raises:
            OSError: 非 Windows 平台（且未注入 kernel32），或创建/配置失败。
        """
        self._kernel32: Any = (
            kernel32 if kernel32 is not None else _load_kernel32()
        )
        self._assigned = False
        self._handle: Any | None = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise _windows_error("CreateJobObjectW")
        info = _JobExtendedLimits()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        ok = self._kernel32.SetInformationJobObject(
            self._handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            handle = self._handle
            self._handle = None
            self._kernel32.CloseHandle(handle)
            raise _windows_error("SetInformationJobObject")

    @property
    def handle(self) -> Any | None:
        """当前 Job 句柄；关闭后为 None。"""
        return self._handle

    @property
    def assigned(self) -> bool:
        """是否已成功绑定本次子进程（未绑定不得作为整树确认依据）。"""
        return self._assigned and self._handle is not None

    def assign(self, pid: int) -> None:
        """把子进程加入 Job Object，成功后置 ``assigned=True``。

        失败只关闭 ``OpenProcess`` 得到的进程句柄；Job 容器本身仍有效，由
        调用方（:func:`_assign_windows_job`）决定是否关闭半成品容器。

        Args:
            pid: 本次 Popen 启动的子进程 pid。

        Raises:
            OSError: 句柄已关闭、OpenProcess 或 AssignProcessToJobObject 失败。
        """
        if self._handle is None:
            raise OSError("Job Object 句柄已关闭，无法绑定进程")
        # F-R2-SP01：必须同时申请 PROCESS_TERMINATE（0x0001）——仅 SET_QUOTA
        # 与 QUERY_LIMITED_INFORMATION（旧的 0x1100）不足以保证 Job 能可靠地
        # 承担整树终止责任，部分 Windows 配置会直接拒绝绑定。
        process_handle = self._kernel32.OpenProcess(
            _WINDOWS_JOB_PROCESS_ACCESS,
            False,
            pid,
        )
        if not process_handle:
            raise _windows_error("OpenProcess")
        try:
            ok = self._kernel32.AssignProcessToJobObject(
                self._handle, process_handle
            )
            if not ok:
                raise _windows_error("AssignProcessToJobObject")
        finally:
            self._kernel32.CloseHandle(process_handle)
        self._assigned = True

    def terminate(self) -> bool:
        """终止 Job 内全部进程；返回 TerminateJobObject 的 BOOL 结果。

        Returns:
            API 成功（BOOL 非零）返回 True；句柄已关闭、调用异常或返回 0
            一律 False（调用方必须继续做清空确认）。
        """
        if self._handle is None:
            _LOGGER.warning("Job Object 句柄已关闭，无法终止")
            return False
        try:
            ok = self._kernel32.TerminateJobObject(self._handle, 1)
        except Exception:  # 调用异常按失败返回
            _LOGGER.warning("TerminateJobObject 调用异常", exc_info=True)
            return False
        if not ok:
            _LOGGER.warning(
                "TerminateJobObject 返回失败（Win32 错误码=%s）",
                _windows_last_error_code(),
            )
            return False
        return True

    def _query_active_processes(self) -> int | None:
        """查询 Job 内活动进程数；句柄关闭/API 失败/异常返回 None。"""
        if self._handle is None:
            return None
        info = _JobBasicAccounting()
        try:
            ok = self._kernel32.QueryInformationJobObject(
                self._handle,
                _JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
                None,
            )
        except Exception:  # 查询异常按未确认返回
            _LOGGER.warning("QueryInformationJobObject 调用异常", exc_info=True)
            return None
        if not ok:
            _LOGGER.warning(
                "QueryInformationJobObject 返回失败（Win32 错误码=%s）",
                _windows_last_error_code(),
            )
            return None
        return int(info.ActiveProcesses)

    def wait_empty(
        self, timeout_s: float = _WINDOWS_JOB_EMPTY_TIMEOUT_S
    ) -> bool:
        """轮询确认 Job 内活动进程数归零。

        Args:
            timeout_s: 最长等待秒数（默认 2.0s）；超时按未确认处理。

        Returns:
            仅当 ``assigned=True`` 且查询确认 ``ActiveProcesses == 0`` 时
            返回 True；未绑定、查询失败/异常、超时一律 False。
        """
        if not self.assigned:
            return False
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            active = self._query_active_processes()
            if active is None:
                return False
            if active == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(_WINDOWS_JOB_POLL_S)

    def close(self) -> None:
        """幂等关闭 Job 句柄；KILL_ON_JOB_CLOSE 会清理仍存活的子进程。

        CloseHandle 返回失败只告警（句柄已置 None，不重复关闭）。
        """
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        self._assigned = False
        try:
            ok = self._kernel32.CloseHandle(handle)
        except Exception:  # 关闭异常只告警
            _LOGGER.warning("CloseHandle 调用异常", exc_info=True)
            return
        if not ok:
            _LOGGER.warning(
                "CloseHandle 返回失败（句柄=%s，Win32 错误码=%s）",
                handle,
                _windows_last_error_code(),
            )


# ---------------------------------------------------------------------------
# POSIX 父死亡守护（T10 / PT-R4-02 / RV1-SP01）
# ---------------------------------------------------------------------------
#
# 协调器被 SIGKILL 后，普通子进程会变成孤儿继续运行，导致旧 attempt 的
# 进程在恢复时仍占用 attempt 目录。POSIX 上没有可移植的 PDEATHSIG，因此
# 用一个极轻量的 supervisor 作为协调器的直接子进程：
#
# - 协调器在 Popen 前创建一条管道，把读端继承给 supervisor（写端只留在
#   协调器进程里，不传给任何后代）；
# - supervisor 在独立 session/进程组中启动 worker，worker 及其后代默认
#   继承同一进程组；
# - supervisor 的 watchdog 线程阻塞读管道：协调器一旦死亡（无论正常退出
#   还是 SIGKILL），内核关闭写端 → read 返回 EOF → supervisor 向自己所在
#   进程组发 SIGTERM（supervisor 自身忽略）以清理 worker 及全部后代，
#   宽限内未清空再发 SIGKILL；
# - worker 先正常退出时，supervisor 也必须先清掉 worker 留下的后代再退出，
#   不能只转发退出码；
# - 清理完成以“进程组内除 supervisor 外无存活成员（僵尸不算）”为准；
#   ``/proc`` 不可用无法枚举时保留说明并交由协调器在 leader 退出后复核。
#
# 该脚本通过 ``python -c`` 运行，只使用标准库。Windows 继续使用 Job Object。
_POSIX_SUPERVISOR_SOURCE = r"""
import os
import signal
import subprocess
import sys
import threading
import time
import types

_TERM_GRACE_S = 0.5
_KILL_GRACE_S = 1.0
_POLL_S = 0.02


def _watch_parent(read_fd: int, dead: threading.Event) -> None:
    # 阻塞读协调器管道；EOF/读错误都表示协调器已消失。
    try:
        while True:
            chunk = os.read(read_fd, 4096)
            if not chunk:
                break
    except OSError:
        pass
    finally:
        dead.set()


def _group_members_excluding_self(pgid: int) -> list[int] | None:
    # 返回进程组 pgid 中除 supervisor 自身外的存活成员；无法枚举返回 None。
    self_pid = os.getpid()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    members = []
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == self_pid:
            continue
        try:
            with open("/proc/" + entry + "/stat", "r", encoding="utf-8") as fh:
                stat = fh.read()
        except OSError:
            continue
        # comm 可能含空格/括号：取最后一个 ')' 之后的字段，
        # 即 state(0) ppid(1) pgrp(2) session(3) ...
        tail = stat.rsplit(")", 1)[-1].split()
        if len(tail) < 3:
            continue
        try:
            state = tail[0]
            group = int(tail[2])
        except (IndexError, ValueError):
            continue
        if group != pgid or state == "Z":
            continue
        members.append(pid)
    return members


def _group_gone(pgid: int) -> bool | None:
    # True=已空；False=仍有存活成员；None=无法枚举（非 /proc 平台）。
    members = _group_members_excluding_self(pgid)
    if members is None:
        return None
    return not members


def _wait_group_gone(pgid: int, timeout_s: float) -> bool | None:
    deadline = time.monotonic() + timeout_s
    while True:
        state = _group_gone(pgid)
        if state is not False:
            return state
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_S)


def _kill_group(pgid: int, sig: signal.Signals) -> None:
    # 向整组发信号；只用于父死亡路径的最后兜底（supervisor 自身也会被杀）。
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _kill_group_members(pgid: int, sig: signal.Signals) -> list[int] | None:
    # 逐个向组内除自身外的成员发信号。不能对整组 SIGKILL：supervisor 自身
    # 也在组内，会把自己杀掉而无法把 worker 退出码转发给协调器。
    members = _group_members_excluding_self(pgid)
    if members is None:
        return None
    for pid in members:
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    return members


def _cleanup_group(pgid: int) -> bool | None:
    # 清理进程组内除自身外的全部成员；返回 True/False/None。
    state = _group_gone(pgid)
    if state is not False:
        return state
    _kill_group_members(pgid, signal.SIGTERM)
    state = _wait_group_gone(pgid, _TERM_GRACE_S)
    if state is not False:
        return state
    _kill_group_members(pgid, signal.SIGKILL)
    return _wait_group_gone(pgid, _KILL_GRACE_S)


def main() -> int:
    if len(sys.argv) < 3:
        return 127
    read_fd = int(sys.argv[1])
    command = sys.argv[2:]
    pgid = os.getpgrp()
    # 收到协调器终止进程树的 SIGTERM 时先置位，再走与父死亡相同的清理路径。
    # 这里必须用 Python 处理器而不是 SIG_IGN：被 exec 的 worker 会继承“忽略”
    # 语义而无法被 SIGTERM 清理，Python 处理器在 exec 后会恢复默认 SIGTERM。
    stop = threading.Event()

    def _on_term(signum: int, frame: types.FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _on_term)
    dead = threading.Event()
    watchdog = threading.Thread(
        target=_watch_parent, args=(read_fd, dead), daemon=True
    )
    watchdog.start()
    if dead.is_set():
        return 0
    try:
        worker = subprocess.Popen(command)
    except OSError as exc:
        sys.stderr.write("supervisor 启动 worker 失败：%s\n" % (exc,))
        return 127
    while True:
        returncode = worker.poll()
        if returncode is not None:
            # worker 先退出时它可能留下后代：先清理整组再转发退出码，
            # 不能因为 leader 退出就认为本次进程树已结束。
            state = _cleanup_group(pgid)
            if state is not True:
                sys.stderr.write(
                    "supervisor 无法确认进程组已退出（worker 已先退出）\n"
                )
            # 负值表示被信号杀死，映射成 shell 约定退出码，便于审计。
            return returncode if returncode >= 0 else 128 - returncode
        if dead.is_set() or stop.is_set():
            break
        time.sleep(0.05)
    # 清理原因：协调器已死亡或协调器请求终止本进程组；清理 worker 及后代。
    state = _cleanup_group(pgid)
    if state is True:
        return 143
    if state is None:
        # 无法枚举（非 /proc 平台）：退化为旧行为，确保全组退出。
        try:
            worker.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        _kill_group(pgid, signal.SIGKILL)
        return 137
    sys.stderr.write("supervisor 无法确认进程组已退出（协调器已死亡）\n")
    # 父死亡场景没有协调器兜底：对整组 SIGKILL（supervisor 自身也会被杀），
    # 确保不留下孤儿后代。
    _kill_group(pgid, signal.SIGKILL)
    return 137


if __name__ == "__main__":
    sys.exit(main())
"""


def _posix_supervisor_command(
    command: Sequence[str], read_fd: int
) -> list[str] | None:
    """把 worker 命令包进父死亡守护 supervisor。

    Returns:
        完整命令行；``sys.executable`` 不可用（极少数嵌入式环境）时返回 None，
        此时回退为直接启动 worker（父死亡检测不可用，只记录告警）。
    """
    executable = sys.executable
    if not executable:
        return None
    return [
        executable,
        "-c",
        _POSIX_SUPERVISOR_SOURCE,
        str(read_fd),
        *[str(item) for item in command],
    ]


def _reap_started_process(
    process: subprocess.Popen[bytes],
    *,
    job: Any | None,
    pgid: int | None = None,
    timeout_s: float = 5.0,
) -> tuple[bool, str | None]:
    """终止 Popen 成功后的进程树，并确认**整组**退出且 leader 已回收。

    清理异常只收集不抛出，由调用方决定写真实终态还是抛首个异常。

    Args:
        process: 已启动的子进程（POSIX 上通常是 supervisor）。
        job: Windows Job Object；POSIX 传 None。
        pgid: Popen 成功后捕获的本次进程组 id；None 时尝试重新解析。
        timeout_s: 等待 leader 退出的宽限。

    Returns:
        ``(是否确认整棵树已退出, 清理错误文本或 None)``；“确认”要求进程组
        内无存活成员 **且** leader 已被 wait 回收，不能只看 leader 退出。
    """
    errors: list[str] = []
    tree_confirmed = False
    tree_error: str | None = None
    try:
        tree_confirmed, tree_error = _terminate_process_tree_detailed(
            process, job=job, pgid=pgid
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - 清理错误不能掩盖首个异常
        errors.append(f"终止进程树失败：{exc!r}")
    if not tree_confirmed and not errors:
        errors.append(
            tree_error or "进程组内仍有存活进程或无法确认整树退出"
        )
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        errors.append(
            f"等待进程退出超时（pid={process.pid}，{timeout_s:.1f}s）"
        )
        tree_confirmed = False
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:  # noqa: BLE001
        errors.append(f"等待进程退出失败：{exc!r}")
    reaped = process.poll() is not None
    return reaped and tree_confirmed, ("；".join(errors) if errors else None)


def _safe_unregister(
    registry: ProcessRegistry | None, process: subprocess.Popen[bytes]
) -> None:
    """注销子进程；注销失败只告警，绝不掩盖首个异常。"""
    if registry is None:
        return
    try:
        registry.unregister(process)
    except Exception:
        _LOGGER.warning(
            "注销子进程失败（pid=%s）", process.pid, exc_info=True
        )


def _assign_windows_job(
    process: subprocess.Popen[bytes],
) -> _WindowsJob | None:
    """Windows 上创建并绑定 Job Object；其它平台返回 None。

    独立成函数是为了让测试可以注入 Job Object 创建/绑定失败（E03）；
    Windows 原生分支未在本仓库的 Linux CI 上实测。

    Raises:
        OSError: Job 创建或绑定失败。绑定失败时先关闭半成品容器再抛出，
            避免泄漏句柄；调用方必须按“清理未确认”处理（保留 running）。
    """
    if not _is_windows():
        return None
    job = _WindowsJob()
    try:
        job.assign(process.pid)
    except BaseException:
        # 绑定失败时 Job 不能作为整树确认依据：关闭半成品容器
        # （KILL_ON_JOB_CLOSE 只清理已加入的进程），再向上抛出。
        job.close()
        raise
    return job


def _close_windows_job(job: Any | None) -> None:
    """关闭 Job Object 句柄；关闭失败只告警。"""
    if job is None:
        return
    try:
        job.close()
    except Exception:
        _LOGGER.warning("关闭 Windows Job Object 失败", exc_info=True)


def _attach_windows_job_to_registry(
    registry: ProcessRegistry,
    process: subprocess.Popen[bytes],
    job: _WindowsJob,
) -> None:
    """把 Job 所有权登记到 registry，登记失败时转交持久持有后再重抛。

    MC-25：``registry.attach_job`` 自身可能抛错。若直接让异常逃逸，
    ``run_episode_subprocess`` 里的局部 ``job`` 变量会随栈帧销毁，清理未确认
    时就再没人持有该句柄（既不能 ``terminate_all`` 重试，也无法保证只关闭
    一次）。因此失败路径先把句柄交给 ``registry.retain_job`` 这一明确持久
    所有者，再保留**首个异常**重抛，绝不吞掉它。

    注意本 helper 只覆盖“``attach_job`` 抛错”这一条路径：``attach_job``
    条目缺失时静默返回、不会抛错，因此不会触发 ``retain_job``；若
    ``retain_job`` 自身也失败，则句柄仍没有持久所有者（已知缺口，属 README
    “未验证边界”）。

    Args:
        registry: 持久持有 Job 所有权的注册表。
        process: 已登记的子进程。
        job: 已成功创建并绑定本次进程的 Job Object。

    Raises:
        BaseException: 原样重抛 ``registry.attach_job`` 的首个异常。
    """
    try:
        registry.attach_job(process, job)
    except BaseException:
        try:
            registry.retain_job(process, job)
        except BaseException:
            _LOGGER.warning(
                "转交 Windows Job Object 所有权失败", exc_info=True
            )
        raise


#: F-R2-SP03：Windows 启动闸门源码（用 ``sys.executable -I -S -c`` 内嵌执行）。
#:
#: 设计动机：Windows 上必须先 ``CreateProcess`` 才能拿到 pid 去绑定 Job，
#: 而真实 worker 在“启动→绑定”窗口内创建的后代不会被追溯加入 Job，会逃逸
#: 整树清理。闸门把真实 worker 的启动推迟到父进程确认 Job 已创建、绑定并
#: 登记之后：闸门自身在等待期间只有一个阻塞读，没有任何后代；收到放行字节
#: 后它才 ``Popen`` 真实命令，因此真实 worker 及其后代从第一条指令起就在
#: Job 内。
#:
#: 协议（父进程必须是唯一 stdin 写端）：父进程向闸门 stdin 写入单字节
#: ``b"G"``（然后关闭 stdin）即放行；EOF/父进程死亡/绑定失败导致闸门读不到
#: GO 时**绝不启动**真实命令，以
#: :data:`_WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE`（默认 125）退出；收到 GO 但
#: 无法启动真实命令时写 stderr 并以
#: :data:`_WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE`（默认 127）退出；
#: 正常时透传真实 worker 的退出码。默认协议值由契约用例
#: ``test_windows_launch_gate_default_protocol_values_are_pinned`` 守护。
#:
#: 使用 ``-I -S`` 隔离：不读取 PYTHONPATH/USER_SITE/用户 ``site`` 代码，
#: 闸门只依赖标准库 ``sys``/``subprocess``，避免宿主环境影响清理语义。
#:
#: MC-26b：源码是**模板**，协议常量（放行字节/未放行码/启动失败码）由
#: :func:`_windows_launch_gate_source` 从父模块常量注入，闸门内不再手写副本：
#: 模板里再写死常量会被源码常量对比检出（MC-26b），默认协议值另由
#: ``test_windows_launch_gate_default_protocol_values_are_pinned`` 契约用例
#: 守护（MC-50/51）。
#:
#: GLM-R1-01：模板内除 3 个占位符外不得出现字面花括号；若确实需要字面
#: ``{``/``}``，必须按 :meth:`str.format` 规则转义为 ``{{``/``}}``，否则
#: 生成时会立刻抛 ``KeyError``/``ValueError``（响亮失败，测试先于运行期
#: 暴露）。当前仅有 ``{go_byte!r}``/``{no_go_exit_code!r}``/
#: ``{spawn_failed_exit_code!r}`` 三个占位符。
_WINDOWS_LAUNCH_GATE_SOURCE_TEMPLATE = r'''
"""Windows 启动闸门：等待父进程放行后才启动真实 worker 命令。

用法：``python -I -S -c <本源码> <真实命令...>``。
"""

import subprocess
import sys

#: 父进程约定的放行字节（由 episode_process._WINDOWS_LAUNCH_GATE_GO 注入）。
_GO_BYTE: bytes = {go_byte!r}

#: 未收到放行字节（EOF/父进程死亡）时的退出码。
_NO_GO_EXIT_CODE: int = {no_go_exit_code!r}

#: 收到放行字节但无法启动真实命令时的退出码。
_SPAWN_FAILED_EXIT_CODE: int = {spawn_failed_exit_code!r}


def _wait_for_go() -> bool:
    """阻塞读取 stdin 的一个字节；仅当恰为放行字节时返回 True。

    Returns:
        True 表示父进程已放行；False 表示 EOF 或收到非预期字节，此时绝不
        启动真实命令。
    """
    stdin_buffer = getattr(sys.stdin, "buffer", None)
    if stdin_buffer is None:  # pragma: no cover - pythonw 等无标准输入场景
        return False
    try:
        received: bytes = stdin_buffer.read(1)
    except OSError:  # pragma: no cover - 管道异常按未放行处理
        return False
    return received == _GO_BYTE


def _spawn_and_wait(command: list[str]) -> int:
    """启动真实命令并透传其退出码；stdout/stderr 继承闸门的产物文件。

    Args:
        command: 真实 worker 命令行（``sys.argv[1:]``）。

    Returns:
        真实 worker 的退出码；目标启动失败返回 ``_SPAWN_FAILED_EXIT_CODE``
        （默认 127，见父模块同名常量）。
    """
    try:
        worker = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=None,
            stderr=None,
        )
    except OSError as exc:
        sys.stderr.write("启动闸门无法启动目标命令：%r\n" % (exc,))
        sys.stderr.flush()
        return _SPAWN_FAILED_EXIT_CODE
    return worker.wait()


def _to_signed_int32(code: int) -> int:
    """把 Windows 32 位无符号退出码转为有符号 int 再交给 ``sys.exit``。

    Windows 上 ``Popen.returncode`` 是 0..0xFFFFFFFF 的无符号 DWORD，而
    CPython 3.12 及更早版本 ``sys.exit`` 用 ``PyLong_AsLong`` 转换：超过
    ``0x7FFFFFFF`` 会溢出并被静默折叠为 ``0xFFFFFFFF``，导致崩溃码
    （如 ``0xC0000005``）无法原样透传给协调器。这里先按 32 位有符号解释，
    ``ExitProcess`` 再取低 32 位，从而保持位模式不变。

    该转换是按 CPython ≤3.12 在 Windows 上的行为（读 CPython 源码
    ``Python/pythonrun.c`` 与议题 gh-68233 得出，未在本机复现）做的防御性
    转换；原生 Windows 端到端未验证（待 S8）。

    Args:
        code: Windows 退出码（无符号 32 位视角）。

    Returns:
        等价的 32 位有符号整数。
    """
    unsigned = code & 0xFFFFFFFF
    if unsigned > 0x7FFFFFFF:
        return unsigned - 0x100000000
    return unsigned


def main() -> int:
    """闸门主流程：先等放行，再启动真实命令。

    Returns:
        闸门进程退出码：未放行 ``_NO_GO_EXIT_CODE``；启动失败
        ``_SPAWN_FAILED_EXIT_CODE``；否则为真实命令退出码（经 32 位有符号
        转换，避免 CPython ≤3.12 折叠高位退出码）。
    """
    if not _wait_for_go():
        return _NO_GO_EXIT_CODE
    return _spawn_and_wait(list(sys.argv[1:]))


# CPython ≤3.12 的 sys.exit 会把 >0x7FFFFFFF 的值溢出折叠为 0xFFFFFFFF；
# 先转有符号 int32，ExitProcess 再按低 32 位还原，保持原退出码位模式。
# 该行为按 CPython ≤3.12 Windows 行为（读 Python/pythonrun.c 与 gh-68233）
# 推断，属防御性转换；未在本机复现，原生 Windows 端到端未验证（待 S8）。
sys.exit(_to_signed_int32(main()))
'''


def _windows_launch_gate_source() -> str:
    """按父模块协议常量生成 Windows 启动闸门源码（单一事实来源）。

    闸门以 ``python -I -S -c <源码>`` 启动，**不能** import 本项目模块，因此
    协议常量只能以字面量形式写进源码；本函数用 ``str.format`` 把父模块常量
    的 ``repr`` 注入模板，保证放行字节/未放行码/启动失败码在两边完全一致。

    Returns:
        可直接传给 ``-c`` 的完整闸门源码（Python 语法，末尾即执行）。
    """
    return _WINDOWS_LAUNCH_GATE_SOURCE_TEMPLATE.format(
        go_byte=_WINDOWS_LAUNCH_GATE_GO,
        no_go_exit_code=_WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE,
        spawn_failed_exit_code=_WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE,
    )


def _windows_launch_gate_command(
    command: Sequence[str],
) -> list[str]:
    """构造 Windows 启动闸门命令行（闸门源码内嵌在 ``-c`` 参数中）。

    Args:
        command: 真实 worker 命令（作为闸门 ``sys.argv[1:]`` 原样透传）。

    Returns:
        可直接交给 :class:`subprocess.Popen` 的命令列表。

    Raises:
        OSError: 当前解释器没有 ``sys.executable``（嵌入式运行时）。此处选择
            失败关闭而不是退化为直接启动：没有闸门就无法关闭“启动→绑定”
            窗口，宁可不启动也不能让后代逃逸。
    """
    executable = getattr(sys, "executable", None)
    if not executable:  # 嵌入式解释器无 sys.executable（MC-46 测试守护）
        raise OSError(
            "缺少 sys.executable，无法启动 Windows 启动闸门；"
            "拒绝退化为直接启动以避免启动-绑定窗口的后代逃逸"
        )
    return [
        str(executable),
        "-I",
        "-S",
        "-c",
        _windows_launch_gate_source(),
        *[str(item) for item in command],
    ]


def _close_process_stdin(process: subprocess.Popen[bytes]) -> None:
    """尽力关闭闸门 stdin（未写 GO 即 EOF），让闸门按未放行路径退出。

    关闭已关闭/已破损的管道属于正常清理结果，只忽略本进程侧错误。
    """
    stdin = getattr(process, "stdin", None)
    if stdin is None:
        return
    try:
        stdin.close()
    except (OSError, ValueError):
        pass


def _release_windows_launch_gate(
    process: subprocess.Popen[bytes],
) -> None:
    """向闸门 stdin 写入放行字节并关闭管道。

    Raises:
        OSError: stdin 不可用或写/flush 失败（闸门可能已死亡）。
    """
    stdin = getattr(process, "stdin", None)
    if stdin is None:
        raise OSError("启动闸门 stdin 不可用，无法放行目标子进程")
    stdin.write(_WINDOWS_LAUNCH_GATE_GO)
    stdin.flush()
    stdin.close()


def _abort_unreleased_launch_gate(
    process: subprocess.Popen[bytes],
) -> tuple[bool, str | None]:
    """回收**尚未放行**的 Windows 启动闸门，并确认本次整树已清理。

    未放行时闸门只阻塞读 stdin、没有任何后代，因此“闸门 leader 已确认回收”
    就足以证明本次没有逃逸后代，不需要也不应要求 Job 确认（Job 可能因绑定
    失败而根本不存在）。先关闭 stdin 制造 EOF，再在宽限内等待；超时才兜底
    ``kill``。

    Args:
        process: 已启动的闸门进程。

    Returns:
        ``(是否确认整树已清理, 错误文本或 None)``。
    """
    _close_process_stdin(process)
    try:
        process.wait(timeout=_WINDOWS_LAUNCH_GATE_CONFIRM_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pass
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:  # noqa: BLE001 - 清理错误交由调用方决定语义
        return False, f"等待启动闸门退出失败：{exc!r}"
    if process.poll() is None:
        try:
            process.kill()
        except (OSError, ProcessLookupError) as exc:
            return False, f"无法终止启动闸门：{exc}"
        try:
            process.wait(timeout=_TREE_KILL_GRACE_S)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return False, f"启动闸门未在超时内退出：{exc}"
    if process.poll() is None:  # pragma: no cover - 防御：kill 后仍未回收
        return False, "启动闸门仍未被回收"
    return True, None


class _LaunchCancelledBeforeRelease(Exception):
    """Windows 启动闸门在写 GO 之前发现已取消（F-R3-SP01）。

    此时闸门仍只阻塞读 stdin、还没有任何后代，真实 worker 从未启动，因此
    不写 GO，改走“未放行闸门回收”路径（关闭 stdin 制造 EOF，只要求闸门
    leader 回收）；由调用方的专用 ``except`` 分支按主动取消落终态，不进入
    ``except Exception`` 的“启动后设置失败”语义。
    """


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

    父进程死亡语义（PT-R4-02）：POSIX 上 worker 由轻量 supervisor 包裹，
    协调器被 SIGKILL/崩溃时管道 EOF 会触发 supervisor 清理整个进程组，
    worker 及其后代不会变成孤儿；Windows 上由 Job Object 的
    ``KILL_ON_JOB_CLOSE`` 承担同样的责任。

    清理语义（PT-R4-03 / RV1-SP01）：Popen 成功后立即进入清理保护。
    POSIX 上立即捕获本次独立进程组，把它作为“本次所属进程树”的所有权边界；
    ``registry.register`` / ``process.json`` 启动标记 / Job Object 创建或
    绑定失败时要清理该进程组，取消、timeout、worker 先退出、正常退出同样
    必须确认组内无存活成员。清理无法确认（leader 已退出但组内仍有顽固后代，
    或无法解析进程组）时记录 ``state="running"`` + 真实 pid/pgid + 清理错误，
    绝不凭 leader 退出伪造成 finished/pid=None；此时 **registry 保留该子进程
    注册**，供协调器后续 ``terminate_all``/下一轮重试，确认整树退出后才注销。
    OSError 类设置失败转为 ``ProcessOutcome.error`` 返回；其它异常在清理后
    携带清理错误重新抛出，保留首个异常。

    所有权合同（F-R2-SP02/ST01，Windows 专用）：Windows 上调用方必须提供
    非 None 的 ``registry``；Job Object 句柄必须由持久 registry 持有，才能在
    清理未确认时保留唯一可重试句柄（超过函数生命周期的局部变量会随返回丢失
    native handle）。缺失时在创建任何子进程/文件/Job 之前抛 ``ValueError``。
    POSIX 仍允许 ``registry=None``（父死亡语义由 supervisor 承担）。

    启动闸门（F-R2-SP03，Windows 专用）：Windows 上 Popen 的是 ``python -I -S
    -c <闸门源码>`` 启动闸门，它只阻塞读 stdin、没有任何后代；父进程完成
    Job 创建/绑定并登记到 registry 后才写 ``b"G"`` 放行，闸门这时才启动真实
    worker，因此真实 worker 及其后代从第一条指令起就处于 Job 内，关闭
    “启动→绑定”窗口的后代逃逸。放行前若取消已置位（调用前、Job 绑定期间
    或 registry 登记期间取消），绝不写 GO、绝不启动 worker，按“未放行闸门
    回收”清理并以 ``interrupted=True`` 的主动取消终态返回（F-R3-SP01）。
    未放行阶段失败时闸门无后代，关闭 stdin
    （EOF）后以 leader 回收作为整树确认；已放行后（含 GO 写入异常）统一走
    Job/进程组整树确认。确认成功才注销注册并关闭 Job，未确认则保留
    registry 条目与 Job 句柄供 ``terminate_all``/下一轮重试。

    验证边界：本仓库 CI 是 POSIX；Windows 分支通过注入 ``_is_windows`` +
    假 kernel32/假 Job + 真实轻量 Python 启动闸门做“注入 + 真实启动闸门”
    验证（不是纯 mock），**不代表原生 Windows 已验收**；原生 Windows 端到端
    验证属 S8 独立未完成项（见 ``scripts/exp/README.md`` 未验证边界）。
    """
    #: F-R2-SP02/ST01：Windows 前置所有权检查——必须在 mkdir/open/Popen 之前，
    #: 确保缺失 registry 时不产生任何进程、文件或 Job 句柄。
    windows_platform = _is_windows()
    if windows_platform and registry is None:
        raise ValueError(
            "Windows 上启动回合子进程需要非 None 的 ProcessRegistry："
            "Job Object 句柄必须由持久 registry 持有，才能在清理未确认时"
            "保留唯一句柄并支持 terminate_all/重试；POSIX 仍允许 registry=None"
        )
    started_utc = _utc_now()
    started = time.monotonic()
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    process: subprocess.Popen[bytes] | None = None
    job: _WindowsJob | None = None
    #: Popen 成功后捕获的本次进程组（POSIX）；所有清理路径都以它为准。
    process_group: int | None = None
    parent_read_fd: int | None = None
    parent_write_fd: int | None = None
    timed_out = False
    interrupted = False
    finished_written = False
    cleanup_confirmed = True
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
            command_list = [str(item) for item in command]
            if windows_platform:
                # F-R2-SP03：先启动只阻塞读 stdin 的闸门；真实 worker 要等
                # Job 绑定+登记完成、父进程写入 GO 后才由闸门启动。
                # Linux 单测用 _is_windows seam 模拟 Windows 分支时没有该常量；
                # 真实 Windows 上它一定存在（取 0 只为可测试性兜底）。
                popen_kwargs["creationflags"] = getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
                popen_kwargs["stdin"] = subprocess.PIPE
                command_list = _windows_launch_gate_command(command_list)
            else:
                parent_read_fd, parent_write_fd = os.pipe()
                popen_kwargs["start_new_session"] = True
                popen_kwargs["pass_fds"] = (parent_read_fd,)
                supervisor_command = _posix_supervisor_command(
                    command_list, parent_read_fd
                )
                if supervisor_command is not None:
                    command_list = supervisor_command
                else:  # pragma: no cover - 仅在无 sys.executable 的嵌入式环境
                    _LOGGER.warning(
                        "sys.executable 不可用，跳过 POSIX 父死亡守护"
                    )
            try:
                process = subprocess.Popen(command_list, **popen_kwargs)
            except OSError as exc:
                # Popen 自身失败：没有已启动子进程，无需清理。
                error = f"启动子进程失败：{exc}"
            finally:
                if parent_read_fd is not None:
                    try:
                        os.close(parent_read_fd)
                    except OSError:  # pragma: no cover - 双关闭兜底
                        pass
                    parent_read_fd = None
            if process is not None:
                # Popen 成功：从这里开始任何设置失败都必须先清理已启动进程树。
                # F-R2-SP03：Windows 上 Popen 的是启动闸门，此刻它只有阻塞读、
                # 没有任何后代；真实 worker 尚未启动。
                process_group = (
                    None
                    if windows_platform
                    else _capture_process_group(process)
                )
                # 在确认整树退出之前一律按“清理未确认”保守处理：只有某条路径
                # 明确确认后才置回 True；未确认时 registry 保留注册可重试。
                cleanup_confirmed = False
                #: 是否已尝试向闸门写入 GO。写 GO 之前失败时没有后代可逃逸，
                #: 可用“闸门 leader 已回收”确认整树；写 GO 之后（含写入/关管道
                #: 中途异常）必须按已放行处理，走 Job/进程组整树确认。
                release_attempted = False

                def _cleanup_started() -> tuple[bool, str | None]:
                    """清理本次启动的闸门/进程树，返回 (整树确认, 清理错误)。

                    Windows 未放行阶段没有后代：关闭 stdin 制造 EOF，以闸门
                    leader 回收作为整树确认（不要求可能根本不存在的 Job）。
                    已放行阶段与 POSIX 一致，统一走整树确认。
                    """
                    _close_process_stdin(process)
                    if windows_platform and not release_attempted:
                        return _abort_unreleased_launch_gate(process)
                    return _reap_started_process(
                        process, job=job, pgid=process_group
                    )

                try:
                    if registry is not None:
                        registry.register(process, pgid=process_group)
                    _write_process_started(
                        attempt_dir,
                        process.pid,
                        started_utc,
                        pgid=process_group,
                    )
                    # 保持与旧实现的注入 seam 一致：POSIX 上该函数返回 None，
                    # 但测试会替换它来验证“Job/绑定失败→清理”契约，因此必须
                    # 无条件调用；真正的 Windows 专用要求只在 Windows 分支强制。
                    job = _assign_windows_job(process)
                    if job is not None and registry is not None:
                        # F-R2-SP02/ST01：绑定成功后先把 Job 所有权登记到
                        # registry，再由 registry 持有唯一可重试句柄，最后
                        # 才放行真实 worker。MC-25：登记动作本身失败时也必须
                        # 先把句柄转交 registry 持久持有，再保留首异常重抛。
                        _attach_windows_job_to_registry(
                            registry, process, job
                        )
                    if windows_platform:
                        if job is None:  # pragma: no cover - Windows 分支必有 Job
                            raise OSError("Windows 分支未创建 Job Object")
                        # F-R3-SP01：Job 绑定/registry 登记期间可能已被取消，
                        # 而 GO 一旦写出真实 worker 就会启动。因此必须在放行
                        # 之前检查：命中时闸门仍无后代，抛专用异常走“未放行
                        # 闸门回收”路径，绝不写 GO、绝不启动 worker。
                        if (
                            cancel_event is not None
                            and cancel_event.is_set()
                        ):
                            raise _LaunchCancelledBeforeRelease
                        # 先置“已尝试放行”再写 GO：若写/关管道中途异常，worker
                        # 可能已启动，后续清理必须走整树确认而非“无后代”捷径。
                        release_attempted = True
                        _release_windows_launch_gate(process)
                    deadline = (
                        time.monotonic() + max(0.001, float(timeout_s))
                    )
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            interrupted = True
                            error = "interrupted"
                            reaped, cleanup_error = _cleanup_started()
                            exit_code = process.returncode
                            cleanup_confirmed = reaped
                            if not reaped:
                                error = f"{error}；进程清理未确认"
                                if cleanup_error:
                                    error = f"{error}：{cleanup_error}"
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            timed_out = True
                            error = f"timeout after {timeout_s:.3f}s"
                            reaped, cleanup_error = _cleanup_started()
                            exit_code = process.returncode
                            cleanup_confirmed = reaped
                            if not reaped:
                                error = f"{error}；进程清理未确认"
                                if cleanup_error:
                                    error = f"{error}：{cleanup_error}"
                            break
                        try:
                            exit_code = process.wait(
                                timeout=min(0.1, remaining)
                            )
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    # RV1-SP01：正常退出（非取消/超时）同样必须确认整棵树结束；
                    # leader（supervisor）退出不代表它留下的后代已退出。
                    if not interrupted and not timed_out:
                        # F-R2-SP03：清理前先关闸门 stdin（已关时幂等），
                        # 避免未被读取的写端一直悬空。
                        _close_process_stdin(process)
                        tree_confirmed, tree_error = (
                            _terminate_process_tree_detailed(
                                process, job=job, pgid=process_group
                            )
                        )
                        cleanup_confirmed = tree_confirmed
                        if not tree_confirmed:
                            error = (
                                "进程树清理未确认（leader 退出后仍有存活后代）"
                            )
                            if tree_error:
                                error = f"{error}：{tree_error}"
                except _LaunchCancelledBeforeRelease:
                    # F-R3-SP01：GO 之前已取消——真实 worker 从未启动，
                    # 这不是“启动后设置失败”而是主动取消；闸门无后代，走
                    # 未放行闸门回收（关闭 stdin 制造 EOF → 回收 leader）。
                    interrupted = True
                    error = "interrupted"
                    reaped, cleanup_error = _cleanup_started()
                    exit_code = process.returncode
                    cleanup_confirmed = reaped
                    if not reaped:
                        error = f"{error}；进程清理未确认"
                        if cleanup_error:
                            error = f"{error}：{cleanup_error}"
                    _write_process_finished(
                        attempt_dir,
                        exit_code=exit_code,
                        timed_out=False,
                        wall_time_s=time.monotonic() - started,
                        error=error,
                        started_utc=started_utc,
                        interrupted=True,
                        pid=process.pid,
                        pgid=process_group,
                        cleanup_confirmed=reaped,
                    )
                    finished_written = True
                except KeyboardInterrupt:
                    interrupted = True
                    error = "interrupted"
                    reaped, cleanup_error = _cleanup_started()
                    exit_code = process.returncode
                    cleanup_confirmed = reaped
                    if not reaped:
                        error = f"{error}；进程清理未确认"
                        if cleanup_error:
                            error = f"{error}：{cleanup_error}"
                    _write_process_finished(
                        attempt_dir,
                        exit_code=exit_code,
                        timed_out=False,
                        wall_time_s=time.monotonic() - started,
                        error=error,
                        started_utc=started_utc,
                        interrupted=True,
                        pid=process.pid,
                        pgid=process_group,
                        cleanup_confirmed=reaped,
                    )
                    finished_written = True
                    raise
                except Exception as exc:  # 首异常必须保留
                    # PT-R4-03：启动后设置失败（register / started marker /
                    # Windows Job 创建与绑定 / 等待循环内的 OSError）。
                    reaped, cleanup_error = _cleanup_started()
                    exit_code = process.returncode
                    # RV1-SP01：只有确认整树退出才允许注销注册；未确认时由
                    # finally 保留注册，供后续 terminate_all/下一轮重试。
                    cleanup_confirmed = reaped
                    if reaped:
                        error = f"启动后设置失败：{exc}"
                        if cleanup_error:
                            error = (
                                f"{error}；进程清理异常：{cleanup_error}"
                            )
                        _write_process_finished(
                            attempt_dir,
                            exit_code=exit_code,
                            timed_out=False,
                            wall_time_s=time.monotonic() - started,
                            error=error,
                            started_utc=started_utc,
                            pid=process.pid,
                            pgid=process_group,
                        )
                    else:
                        # 清理无法确认：保留可追踪身份与真实原因，不写 finished。
                        error = f"启动后设置失败：{exc}；进程清理未确认"
                        if cleanup_error:
                            error = f"{error}：{cleanup_error}"
                        _write_process_finished(
                            attempt_dir,
                            exit_code=exit_code,
                            timed_out=False,
                            wall_time_s=time.monotonic() - started,
                            error=error,
                            started_utc=started_utc,
                            pid=process.pid,
                            pgid=process_group,
                            cleanup_confirmed=False,
                        )
                    finished_written = True
                    if not isinstance(exc, OSError):
                        # 非 OSError：清理后重新抛出首异常，附清理错误。
                        if cleanup_error:
                            exc.add_note(f"进程清理异常：{cleanup_error}")
                        raise
                finally:
                    if cleanup_confirmed:
                        _safe_unregister(registry, process)
                    else:
                        # RV1-SP01：未确认清理时保留注册（不注销），协调器
                        # 后续 terminate_all 或下一轮重试仍能追踪该进程树。
                        _LOGGER.warning(
                            "进程树清理未确认，保留子进程注册以便后续重试（pid=%s）",
                            process.pid,
                        )
    except OSError as exc:
        # 仅 Popen 之前的文件打开失败会到这里（Popen 后的 OSError 已在
        # 清理保护内处理）；仍做兜底清理，避免任何路径留下无主进程。
        if process is None:
            error = f"启动子进程失败：{exc}"
        else:  # pragma: no cover - 保护内的异常不会传播到这里
            reaped, cleanup_error = _reap_started_process(
                process, job=job, pgid=process_group
            )
            exit_code = process.returncode
            cleanup_confirmed = reaped
            if cleanup_confirmed:
                _safe_unregister(registry, process)
            error = f"启动后设置失败：{exc}"
            if cleanup_error:
                error = f"{error}；进程清理异常：{cleanup_error}"
            if not reaped:
                error = f"{error}；进程清理未确认"
    finally:
        if parent_write_fd is not None:
            try:
                os.close(parent_write_fd)
            except OSError:  # pragma: no cover
                pass
            parent_write_fd = None
        if cleanup_confirmed:
            _close_windows_job(job)
        elif job is not None:
            # MC-25/MC-48：未确认清理时只在“登记成功或登记失败后转交成功”
            # 的情况下 Job 所有权才由 registry 持久持有（供后续 terminate_all/
            # 下一轮重试）；attach_job 条目缺失静默跳过或 retain_job 自身失败
            # 时句柄没有持久所有者。此处绝不关闭唯一可重试的句柄，也绝不
            # 重复关闭；日志不宣称“已持有”。
            _LOGGER.warning(
                "进程树清理未确认，未关闭 Windows Job Object 句柄"
                "（已登记或已转交的由 registry 持有，可供重试；pid=%s）",
                process.pid if process is not None else None,
            )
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
            pid=process.pid if process is not None else None,
            pgid=process_group,
            cleanup_confirmed=cleanup_confirmed,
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
    if _is_windows():
        # Windows 上 os.kill(pid, 0) 会真的终止进程，不能这样探测。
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


def _valid_pid(value: Any) -> int | None:
    """把记录里的 pid 字段规范成正整数；非法/缺失返回 None。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _valid_pgid(value: Any) -> int | None:
    """把记录里的进程组字段规范成正整数；非法/缺失返回 None。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _has_explicit_cleanup_error(process: Mapping[str, Any]) -> bool:
    """判断记录是否带有非空字符串的显式 ``cleanup_error``（清理未确认）。"""
    cleanup_error = process.get("cleanup_error")
    return isinstance(cleanup_error, str) and bool(cleanup_error.strip())


def _attempt_process_block_reason(process: Mapping[str, Any] | None) -> str | None:
    """判断 ``process.json`` 是否仍因存活/未确认清理的进程树而必须阻断恢复。

    门禁语义（RV2/RV1-SP01 + RV3-SP01 收口）：只有 ``state == "running"`` 才
    代表上一次协调器**没有确认清理完成**（正常结束会写 ``finished``）；并且
    只有能**证明整棵进程树已结束**时才允许返回 None（放行）。分支：

    - ``state != "running"``（如 ``finished``）→ 已确认清理，放行；
    - 记录带 ``pgid`` 字段：先校验身份，``bool``/``<=0``/非 int/显式 null
      等非法值 → 保守阻断，绝不静默回退 leader pid（坏身份无法证明进程组
      已退出）；POSIX 且 ``pgid`` 合法 → 只按真实所属进程组判断，组内仍有
      存活成员或无法枚举确认时阻断，组确认消失才放行（leader 已死不能单独
      作为放行依据，后代可能仍在运行）；
    - 无可用 ``pgid``（旧 marker / Windows 原生路径）：leader pid 仍存活 →
      阻断；否则若存在显式非空 ``cleanup_error`` → 阻断（没有进程组身份、
      清理未确认，即使 leader 已退出也无法证明后代已退出）；两者都不满足
      时（无 cleanup_error 的历史 running marker）→ 回退 leader pid，保持
      旧合同、不误伤历史 attempt。

    Args:
        process: :func:`read_process_record` 的返回值（可为 None）。

    Returns:
        阻断原因文本；None 表示能证明进程树已结束（可继续恢复/复用判定）。
    """
    if not isinstance(process, Mapping):
        return None
    if process.get("state") != "running":
        return None
    pid = _valid_pid(process.get("pid"))
    if "pgid" in process:
        pgid = _valid_pgid(process.get("pgid"))
        if pgid is None:
            # 字段存在但身份非法：不能证明整树退出，保守阻断（不回退 leader）。
            return (
                "进程组身份非法或缺失，无法确认整棵进程树退出"
                f"（pgid={process.get('pgid')!r}，leader pid={process.get('pid')}）"
            )
        if not _is_windows():
            if not _process_group_is_gone(pgid):
                return f"进程组仍存活或无法确认退出（pgid={pgid}，leader pid={process.get('pid')}）"
            return None
    if pid is not None and _pid_is_alive(pid):
        return f"存活进程仍占用 attempt（pid={pid}）"
    if _has_explicit_cleanup_error(process):
        # 无可用进程组身份且清理未确认：leader 退出不能证明整棵进程树退出。
        return (
            "进程清理未确认且无可用进程组身份，无法证明整棵进程树已退出"
            f"（leader pid={process.get('pid')}，cleanup_error={process.get('cleanup_error')}）"
        )
    return None


def attempt_process_block_reason(attempt_dir: Path | None) -> str | None:
    """读取 attempt 的 ``process.json``，返回阻断恢复/复用的原因（None=可继续）。

    RV2/RV1-SP01 残留接线：``scan_existing_attempt`` 已在读取既有
    ``attempt_resolution.json`` 之前做存活/未确认清理门禁，但调度器在
    resolution 已存在时不会调用 scan，而是直接消费既有判定。复用既有判定的
    入口同样必须经过这道门禁，否则“leader 已死但后代仍活 + 旧 resolution”
    的历史组合仍会被放行。本函数把同一门禁暴露给调度器 resume 扫描。

    Args:
        attempt_dir: attempt 目录；None 时返回 None（无目录无可阻断）。

    Returns:
        阻断原因文本；None 表示没有证据表明进程树仍存活（可继续复用判定）。

    Raises:
        无；``process.json`` 不可解析/损坏时返回保守阻断原因。
    """
    if attempt_dir is None:
        return None
    try:
        process = read_process_record(Path(attempt_dir))
    except (OSError, ValueError, TypeError) as exc:
        return f"process.json 不可读，无法确认清理状态：{exc}"
    return _attempt_process_block_reason(process)


def _write_process_started(
    attempt_dir: Path | None,
    pid: int,
    started_utc: str,
    pgid: int | None = None,
) -> None:
    """Popen 成功后写 ``process.json``（state=running）。

    ``pgid`` 是本次独立进程组的真实身份（POSIX）；写入后崩溃恢复可据此判断
    “leader 已死但后代仍活”，不能只看 leader pid。旧记录没有该字段时读取端
    回退 leader pid 检查（兼容历史 attempt），因此这里保留可选字段，不升级
    schema 版本。

    写入失败必须向上抛 ``OSError``：调用方已经启动了真实子进程，若不清理
    就会留下没有记录、不受本协调器控制的进程树（E03）。错误本身由调用方
    记录并保留清理结果，不再在这里吞掉。
    """
    if attempt_dir is None:
        return
    payload: dict[str, Any] = {
        "schema": PROCESS_SCHEMA,
        "pid": pid,
        "started_utc": started_utc,
        "state": "running",
    }
    normalized_pgid = _valid_pgid(pgid)
    if normalized_pgid is not None:
        payload["pgid"] = normalized_pgid
    atomic_write_json(process_record_path(attempt_dir), payload)


def _write_process_finished(
    attempt_dir: Path | None,
    *,
    exit_code: int | None,
    timed_out: bool,
    wall_time_s: float,
    error: str | None,
    started_utc: str,
    interrupted: bool = False,
    pid: int | None = None,
    pgid: int | None = None,
    cleanup_confirmed: bool = True,
) -> None:
    """把 ``process.json`` 更新为终态；保留真实 pid/pgid 供崩溃恢复判断。

    ``pid``/``pgid`` 未显式传入时从已有 running 记录读取（记录损坏则保持
    None）。``cleanup_confirmed=False`` 表示无法确认进程树已退出：此时保留
    ``state="running"`` 与真实 pid/pgid，绝不伪造 finished/pid=None 冒充已停止；
    读取端据此按**所属进程组**判断是否仍存活，而不是只看 leader。

    终态记录写失败仍然只告警：该函数常出现在 ``KeyboardInterrupt``/清理
    路径上，抛异常会掩盖真正的失败原因。
    """
    if attempt_dir is None:
        return
    payload: dict[str, Any] = {
        "schema": PROCESS_SCHEMA,
        "pid": pid,
        "started_utc": started_utc,
        "state": "finished",
        "finished_utc": _utc_now(),
        "exit_code": exit_code,
        "timed_out": bool(timed_out),
        "interrupted": bool(interrupted),
        "wall_time_s": float(wall_time_s),
        "error": error,
    }
    normalized_pgid = _valid_pgid(pgid)
    if normalized_pgid is not None:
        payload["pgid"] = normalized_pgid
    if pid is None or normalized_pgid is None:
        try:
            started = read_process_record(attempt_dir)
        except (OSError, ValueError, TypeError):
            started = None
        if isinstance(started, dict):
            if pid is None and _valid_pid(started.get("pid")) is not None:
                payload["pid"] = started["pid"]
            if normalized_pgid is None and _valid_pgid(started.get("pgid")) is not None:
                payload["pgid"] = started["pgid"]
    if not cleanup_confirmed:
        # 未确认清理：记录仍是“运行中”，不能带 finished_utc 冒充已结束。
        payload["state"] = "running"
        payload.pop("finished_utc", None)
        payload["cleanup_error"] = error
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

    RV1-SP01：写判定前先检查 ``process.json``。只要进程/进程组仍存活或清理
    未确认（``cleanup_confirmed=False`` 保留的 ``state="running"``），就抛
    ``ConcurrentAttemptError`` 拒绝写判定，保持阻断；确认整树退出后才继续。
    该门禁同时覆盖“已有 attempt_resolution.json”的复用路径，避免调用方在
    未确认清理时凭既有判定续跑。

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
    7. 非零退出码但 completion 有效声明 ``status="timeout"`` → 有 validated
       输入证明则 ``timeout``（MC-16/19：零步 prepare 软超时按 MC-19 以非零
       退出码结束，调度层仍须按超时分类，不得降级为通用 error）；
    8. 非零退出码 → 有 validated 输入证明则 ``error`` + ``execution_error``，
       否则 ``unknown``；
    9. completion 有效 + 输入 validated → 沿用 completion 状态；
    10. completion 缺失：输入 validated → ``error`` + ``execution_error``，
       否则 ``unknown``。

    Args:
        task: v2 可执行任务（v1 会抛 ValueError）。
        attempt_dir: attempt 目录（``attempt-<数字>``）。
        outcome: 子进程执行结果。

    Returns:
        AttemptResult: 已写出的运行判定对应的调度器结果。

    Raises:
        ValueError: 任务不可执行或目录名不合规。
        ConcurrentAttemptError: attempt 仍有存活进程或清理未确认，拒绝写判定。
        EvidenceIdentityError/EvidenceIntegrityError: 既有判定损坏或身份冲突。
        AttemptResolutionError: 既有判定不可覆盖且无法解析。
    """
    attempt_dir = Path(attempt_dir)
    attempt_id = _attempt_identifier(attempt_dir)
    assert_task_executable(task)
    # RV1-SP01：未确认清理/存活进程时禁止写判定。调度器在已有 resolution 时
    # 不会走 scan，因此复用既有判定的入口也必须经过同一道进程门禁。
    process = read_process_record(attempt_dir)
    block_reason = _attempt_process_block_reason(process)
    if block_reason is not None:
        raise ConcurrentAttemptError(
            "attempt 仍有未确认清理或存活进程占用，拒绝写运行判定"
            f"（{block_reason}）：{attempt_dir}"
        )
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
    elif (
        outcome.exit_code not in (0, None)
        and completion_result is not None
        and input_validated
        and completion_result.status == "timeout"
    ):
        # MC-16/19（B2/S9 按原验收修正）：worker 在“零步 prepare 软超时、未形成
        # 合法轨迹”时按 MC-19 返回非零退出码，同时以 status="timeout" 写结构化
        # completion 保留超时事实。调度层不能仅因退出码非零就把该 attempt 降级为
        # error/execution_error，否则“非零失败退出”与“调度层超时分类兼容”两个
        # 验收无法同时成立。退出码仍原样记录在判定中（见 _resolution_payload）。
        base = _resolution_payload(
            task,
            attempt_id,
            input_validation_sha256=input_digest,
            completion_sha256=completion_digest,
            outcome=outcome,
            effective_status="timeout",
            validation_status="validated",
            error_kind="timeout",
            reason=completion_result.failure_reason or "wall_timeout",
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
    """崩溃恢复扫描：确认进程树全退后，读取既有判定或写 interrupted 判定。

    - ``process.json`` 指示的进程/进程组仍存活或清理未确认 → 抛
      ``ConcurrentAttemptError`` 拒绝恢复（即使已有 resolution 也不放行）；
    - 已有 ``attempt_resolution.json`` → 读取校验后返回（invalid 仍是 invalid）；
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
    # RV1-SP01：门禁必须先于既有判定的返回。leader（supervisor/worker）退出
    # 不代表所属进程组结束，只查 leader pid 会把“leader 已死但后代仍活”的
    # attempt 误判为可恢复；这里按 process.json 的 state/pgid 判断整棵树是否
    # 确认退出，无法确认时保持阻断（ConcurrentAttemptError），确认后才允许
    # 读取既有判定继续。
    process = read_process_record(attempt_dir)
    block_reason = _attempt_process_block_reason(process)
    if block_reason is not None:
        raise ConcurrentAttemptError(
            f"attempt 仍有未确认清理或存活进程占用（{block_reason}）：{attempt_dir}"
        )

    existing = read_attempt_resolution(attempt_dir)
    if existing is not None:
        _check_resolution_identity(existing, task, attempt_id)
        return _attempt_result_from_resolution(task, attempt_id, existing)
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
