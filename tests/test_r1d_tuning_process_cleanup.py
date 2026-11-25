"""R4（PT-R4-03/RV1-SP01）：清理必须确认**整棵进程树**退出，而不是只看 leader。

覆盖 ``process.json`` 启动标记写失败、``ProcessRegistry.register`` 失败、
Windows Job Object 创建/绑定失败（Linux 上以注入方式模拟）、终态写失败，
以及正常退出/取消/timeout 路径不回归。RV1-SP01 追加：worker 派生一个
**忽略 SIGTERM 的孙进程**时，取消/timeout/worker 先退出都必须最终清掉该
孙进程并确认整组退出；无法确认整组退出时必须保留 ``state="running"`` +
真实 pid + 清理错误，绝不凭 leader 退出写 finished。
所有断言只针对本测试自己启动的进程。平台标注（MC-23 拆分，禁止用全局
``skipif(os.name != "posix")`` 把跨平台协议用例一起跳过）：

- 未标注的用例：跨平台（Windows 分支 mock + 真实 ``python`` 子进程 / 纯
  ctypes mock），不依赖 POSIX 进程组与信号语义；
- ``@_POSIX_ONLY``：真实进程组/信号回收与 ``/proc`` 僵尸判定，Windows 上
  不具备等价语义；
- ``@_NATIVE_WINDOWS_ONLY``：真实 Job Object / ``KILL_ON_JOB_CLOSE`` 语义。
  本机 Linux 上跳过，单列为**未验收平台**，不得用 Linux 的 mock 结果冒充。
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import episode_process
from scripts.exp.r1d_tuning_evidence import write_attempt_resolution
from tests._r1d_process_handshake import (
    HANDSHAKE_TEST_BARRIER_ENV,
    HANDSHAKE_WRITE_SOURCE,
)

#: 仅 POSIX 可跑：真实进程组/SIGTERM 回收与 ``/proc`` 僵尸判定依赖 POSIX 语义。
_POSIX_ONLY = pytest.mark.skipif(
    os.name != "posix",
    reason="依赖 POSIX 进程组/信号与 /proc 僵尸判定语义",
)

#: 仅原生 Windows 可跑：真实 Job Object/KILL_ON_JOB_CLOSE 语义（本机未验收）。
_NATIVE_WINDOWS_ONLY = pytest.mark.skipif(
    os.name != "nt",
    reason="依赖原生 Windows Job Object 语义；本机 Linux 未运行，属未验收平台",
)

# 握手文件原子发布源码统一来自 tests/_r1d_process_handshake.py（MC-39）：
# 两份进程测试共享同一份 worker 源码，行为级发布窗口用例是唯一验收口径。


# 轻量 worker：先派生一个孙进程，再写 pid/ready 握手文件并持续心跳。
WORKER_SOURCE = (
    r'''
import os
import sys
import time

root = sys.argv[1]
'''
    + HANDSHAKE_WRITE_SOURCE
    + r'''
grandchild = os.fork()
if grandchild == 0:
    _write("grandchild_pid", str(os.getpid()))
    while True:
        _write("grandchild_beat", str(time.time()))
        time.sleep(0.05)

_write("worker_pid", str(os.getpid()))
_write("ready", "1")
while True:
    _write("heartbeat", str(time.time()))
    time.sleep(0.05)
'''
)



# 变体：worker 派生**忽略 SIGTERM** 的孙进程（只有 SIGKILL 能终止它），
# 用于证明清理不能只等 supervisor/worker 退出。
TERM_RESISTANT_WORKER_SOURCE = (
    r'''
import os
import signal
import sys
import time

root = sys.argv[1]
'''
    + HANDSHAKE_WRITE_SOURCE
    + r'''
def _ignore_term(signum, frame):
    # 故意忽略 SIGTERM：清理方必须升级到 SIGKILL 才能结束它。
    pass


grandchild = os.fork()
if grandchild == 0:
    signal.signal(signal.SIGTERM, _ignore_term)
    _write("grandchild_pid", str(os.getpid()))
    while True:
        _write("grandchild_beat", str(time.time()))
        time.sleep(0.05)

_write("worker_pid", str(os.getpid()))
_write("ready", "1")
while True:
    _write("heartbeat", str(time.time()))
    time.sleep(0.05)
'''
)


# 变体：worker 派生忽略 SIGTERM 的孙进程后**自己先正常退出**（exit 0），
# 用于证明 supervisor 不能在 worker 退出后立即消失而漏掉后代。
EARLY_EXIT_WORKER_SOURCE = (
    r'''
import os
import signal
import sys
import time

root = sys.argv[1]
'''
    + HANDSHAKE_WRITE_SOURCE
    + r'''
def _ignore_term(signum, frame):
    pass


grandchild = os.fork()
if grandchild == 0:
    signal.signal(signal.SIGTERM, _ignore_term)
    _write("grandchild_pid", str(os.getpid()))
    while True:
        _write("grandchild_beat", str(time.time()))
        time.sleep(0.05)

_write("worker_pid", str(os.getpid()))
_write("ready", "1")
time.sleep(0.2)
sys.exit(0)
'''
)



# 仅用于确定性发布窗口回归的最小 worker：写完 worker_pid/ready 后正常退出。
# 配合 ``HANDSHAKE_TEST_BARRIER_ENV`` 可在 os.replace 前暂停，验证发布窗口内
# 正式握手文件不存在、临时文件内容已完整。
MINIMAL_HANDSHAKE_WORKER_SOURCE = (
    r'''
import os
import sys
import time

root = sys.argv[1]

'''
    + HANDSHAKE_WRITE_SOURCE
    + r'''
_write("worker_pid", str(os.getpid()))
_write("ready", "1")
'''
)


def _write_worker(root: Path, source: str = WORKER_SOURCE) -> Path:
    """把轻量 worker 脚本写入 tmp 目录并返回路径。"""
    worker = root / "worker.py"
    worker.write_text(source, encoding="utf-8")
    return worker


def _wait_until(
    predicate: Callable[[], bool], *, timeout_s: float = 20.0, interval_s: float = 0.02
) -> None:
    """有界轮询等待条件成立；超时抛 AssertionError。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    raise AssertionError(f"等待条件超时（{timeout_s:.1f}s）")


def _wait_file(path: Path, *, timeout_s: float = 20.0) -> None:
    """有界等待文件出现。"""
    _wait_until(path.exists, timeout_s=timeout_s)


def _read_int(path: Path) -> int:
    """读取握手文件中的整数 pid。"""
    return int(path.read_text(encoding="utf-8").strip())


def _pid_gone(pid: int) -> bool:
    """pid 已退出并被回收；僵尸进程也视为已退出。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    proc = Path(f"/proc/{pid}/stat")
    if not proc.exists():
        return True
    try:
        return proc.read_text(encoding="utf-8").split()[2] == "Z"
    except (OSError, IndexError):
        return True


def _assert_gone(pids: list[int], *, timeout_s: float = 15.0) -> None:
    """有界断言若干 pid 均已退出并被回收。"""
    _wait_until(
        lambda: all(_pid_gone(pid) for pid in pids), timeout_s=timeout_s
    )


def _collect_handshake_pids(root: Path) -> list[int]:
    """读取 worker 通过握手文件登记过的 pid（用于 finally 兜底清理）。"""
    pids: list[int] = []
    for name in ("worker_pid", "grandchild_pid"):
        path = root / name
        if not path.exists():
            continue
        try:
            pids.append(_read_int(path))
        except (OSError, ValueError):
            continue
    return pids


def _force_cleanup(pids: list[int]) -> None:
    """测试失败兜底：只对本测试记录过的 pid 及其进程组发 SIGKILL。

    仅在 POSIX 上执行：原生 Windows 的 ``os.kill(pid, 0)`` 实际是
    ``TerminateProcess``（会改变目标退出码），且不存在 ``/proc`` 与
    ``os.killpg``。Windows 的进程树清理由产品侧 Job Object
    （``KILL_ON_JOB_CLOSE``）承担，测试替身不应静默终止进程，也不应因
    探测不存在的 pid 抛 ``OSError`` 而失败。原生 Windows 待验见
    ``.workflow/merge-precheck-final-v1/reports/S8-native-windows.md``。
    """
    if os.name != "posix":
        return
    for pid in pids:
        if pid <= 0 or _pid_gone(pid):
            continue
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
            continue
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _run_worker(
    tmp_path: Path,
    worker: Path,
    *,
    timeout_s: float,
    registry: episode_process.ProcessRegistry | None = None,
    attempt: Path | None = None,
) -> tuple[episode_process.ProcessOutcome, Path]:
    """用真实子进程路径执行一次 run_episode_subprocess。"""
    attempt_dir = attempt if attempt is not None else tmp_path / "attempt-0001"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    outcome = episode_process.run_episode_subprocess(
        [sys.executable, str(worker), str(tmp_path)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_s=timeout_s,
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
        registry=registry,
        attempt_dir=attempt_dir,
    )
    return outcome, attempt_dir


@_POSIX_ONLY
def test_process_marker_failure_reaps_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PT-R4-03：process.json 启动标记写失败时先回收进程树再写真实终态。"""
    worker = _write_worker(tmp_path)
    observed: dict[str, int] = {}
    real_finished = episode_process._write_process_finished

    def failing_started(
        attempt_dir: Path | None,
        pid: int,
        started_utc: str,
        *args: object,
        **kwargs: object,
    ) -> None:
        observed["supervisor_pid"] = pid
        _wait_file(tmp_path / "ready")
        raise OSError("注入：process.json 启动标记写失败")

    def checking_finished(*args: object, **kwargs: object) -> None:
        # 顺序证据：写终态之前，worker 与孙进程必须已被确认退出并回收。
        worker_pid = _read_int(tmp_path / "worker_pid")
        grandchild_pid = _read_int(tmp_path / "grandchild_pid")
        _assert_gone([worker_pid, grandchild_pid])
        return real_finished(*args, **kwargs)

    monkeypatch.setattr(episode_process, "_write_process_started", failing_started)
    monkeypatch.setattr(episode_process, "_write_process_finished", checking_finished)
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(tmp_path, worker, timeout_s=60.0)
        pids = _collect_handshake_pids(tmp_path)
        assert outcome.error is not None
        assert "启动后设置失败" in outcome.error
        assert outcome.timed_out is False
        assert outcome.interrupted is False
        assert outcome.exit_code is not None
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "finished"
        assert record["pid"] == observed["supervisor_pid"]
        assert episode_process._pid_is_alive(record["pid"]) is False
        _assert_gone(pids)
    finally:
        _force_cleanup(pids + list(observed.values()))


class _FailingRegistry(episode_process.ProcessRegistry):
    """register 阶段注入 OSError 的注册表；记录已启动子进程 pid。"""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._root = root
        self.supervisor_pid: int | None = None

    def register(
        self, process: subprocess.Popen[bytes], *, pgid: int | None = None
    ) -> None:
        self.supervisor_pid = process.pid
        _wait_file(self._root / "ready")
        raise OSError("注入：registry.register 失败")


@_POSIX_ONLY
def test_registry_register_failure_reaps_child(tmp_path: Path) -> None:
    """PT-R4-03：registry.register 抛 OSError 时也必须回收已启动进程树。"""
    worker = _write_worker(tmp_path)
    registry = _FailingRegistry(tmp_path)
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(
            tmp_path, worker, timeout_s=60.0, registry=registry
        )
        pids = _collect_handshake_pids(tmp_path)
        assert outcome.error is not None
        assert "启动后设置失败" in outcome.error
        assert "registry.register" in outcome.error
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "finished"
        assert registry.supervisor_pid is not None
        assert record["pid"] == registry.supervisor_pid
        assert episode_process._pid_is_alive(record["pid"]) is False
        _assert_gone(pids)
    finally:
        _force_cleanup(pids + [registry.supervisor_pid or 0])


@_POSIX_ONLY
def test_windows_job_failure_reaps_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PT-R4-03：Windows Job Object 绑定失败时清理进程树（Linux 注入模拟）。

    说明：Windows 原生分支未在本环境实测，此测试只验证与平台无关的
    “设置失败→回收→真实终态”契约。
    """
    worker = _write_worker(tmp_path)
    observed: dict[str, int] = {}

    def failing_job(process: subprocess.Popen[bytes]) -> None:
        observed["supervisor_pid"] = process.pid
        _wait_file(tmp_path / "ready")
        raise OSError("注入：Windows Job Object 创建失败（Linux 上模拟）")

    monkeypatch.setattr(episode_process, "_assign_windows_job", failing_job)
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(tmp_path, worker, timeout_s=60.0)
        pids = _collect_handshake_pids(tmp_path)
        assert outcome.error is not None
        assert "启动后设置失败" in outcome.error
        assert "Job Object" in outcome.error
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "finished"
        assert record["pid"] == observed["supervisor_pid"]
        assert episode_process._pid_is_alive(record["pid"]) is False
        _assert_gone(pids)
    finally:
        _force_cleanup(pids + list(observed.values()))


@_POSIX_ONLY
def test_finished_marker_failure_after_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PT-R4-03：终态写失败前进程树已清理；记录保留 running+真实 pid。"""
    worker = _write_worker(tmp_path)
    observed: dict[str, int] = {}
    real_started = episode_process._write_process_started

    def recording_started(
        attempt_dir: Path | None,
        pid: int,
        started_utc: str,
        *args: object,
        **kwargs: object,
    ) -> None:
        observed["supervisor_pid"] = pid
        _wait_file(tmp_path / "ready")
        return real_started(attempt_dir, pid, started_utc, *args, **kwargs)

    def failing_finished(*args: object, **kwargs: object) -> None:
        # 清理必须先于终态写：写终态时进程树已退出。
        worker_pid = _read_int(tmp_path / "worker_pid")
        grandchild_pid = _read_int(tmp_path / "grandchild_pid")
        _assert_gone([worker_pid, grandchild_pid])
        raise OSError("注入：process.json 终态写失败")

    monkeypatch.setattr(episode_process, "_write_process_started", recording_started)
    monkeypatch.setattr(episode_process, "_write_process_finished", failing_finished)
    pids: list[int] = []
    attempt_dir = tmp_path / "attempt-0001"
    try:
        with pytest.raises(OSError, match="终态写失败"):
            _run_worker(tmp_path, worker, timeout_s=0.05)
        pids = _collect_handshake_pids(tmp_path)
        _assert_gone(pids + [observed["supervisor_pid"]])
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        # 启动标记已写、终态写失败：不能冒充 finished/pid=None。
        assert record["state"] == "running"
        assert record["pid"] == observed["supervisor_pid"]
        assert episode_process._pid_is_alive(record["pid"]) is False
    finally:
        _force_cleanup(pids + list(observed.values()))


@_POSIX_ONLY
def test_normal_exit_preserves_semantics(tmp_path: Path) -> None:
    """正常退出路径经 supervisor 转发退出码，且终态记录真实 pid。"""
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    outcome = episode_process.run_episode_subprocess(
        [sys.executable, "-c", "print('worker-ok')"],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_s=60.0,
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
        attempt_dir=attempt_dir,
    )
    assert outcome.exit_code == 0
    assert outcome.error is None
    assert outcome.timed_out is False
    assert outcome.interrupted is False
    assert (tmp_path / "stdout.log").read_text(encoding="utf-8").strip() == "worker-ok"
    record = episode_process.read_process_record(attempt_dir)
    assert record is not None
    assert record["state"] == "finished"
    assert record["pid"] is not None
    assert episode_process._pid_is_alive(record["pid"]) is False
    # RV1-SP01：进程组已空时正常退出不得误报“清理未确认”。
    assert "cleanup_error" not in record


@_POSIX_ONLY
def test_cancel_path_reaps_tree(tmp_path: Path) -> None:
    """取消路径保持 interrupted 语义并回收整棵进程树。"""
    worker = _write_worker(tmp_path)
    registry = episode_process.ProcessRegistry()
    timer = threading.Timer(0.8, registry.cancel)
    timer.start()
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(
            tmp_path, worker, timeout_s=60.0, registry=registry
        )
        pids = _collect_handshake_pids(tmp_path)
        assert outcome.interrupted is True
        assert outcome.error == "interrupted"
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "finished"
        assert record["interrupted"] is True
        assert record["pid"] is not None
        assert episode_process._pid_is_alive(record["pid"]) is False
        _assert_gone(pids)
    finally:
        timer.cancel()
        _force_cleanup(pids)


@_POSIX_ONLY
def test_cancel_path_kills_term_resistant_grandchild(tmp_path: Path) -> None:
    """RV1-SP01：取消时忽略 SIGTERM 的孙进程也必须被清掉并确认整组退出。

    红测：旧实现 supervisor 在 worker 退出后立即消失，协调器只回收 leader，
    孙进程存活但 ``process.json`` 仍写 ``state="finished"``。
    """
    worker = _write_worker(tmp_path, TERM_RESISTANT_WORKER_SOURCE)
    registry = episode_process.ProcessRegistry()
    timer = threading.Timer(0.8, registry.cancel)
    timer.start()
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(
            tmp_path, worker, timeout_s=60.0, registry=registry
        )
        pids = _collect_handshake_pids(tmp_path)
        assert len(pids) == 2
        assert outcome.interrupted is True
        assert outcome.error == "interrupted"
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "finished"
        assert record["interrupted"] is True
        assert "cleanup_error" not in record
        # 整棵树（含忽略 SIGTERM 的孙进程）都必须在短宽限内退出。
        _assert_gone(pids, timeout_s=5.0)
    finally:
        timer.cancel()
        pids = pids or _collect_handshake_pids(tmp_path)
        _force_cleanup(pids)


@_POSIX_ONLY
def test_timeout_path_kills_term_resistant_grandchild(tmp_path: Path) -> None:
    """RV1-SP01：timeout 时忽略 SIGTERM 的孙进程也必须被清掉并确认整组退出。"""
    worker = _write_worker(tmp_path, TERM_RESISTANT_WORKER_SOURCE)
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(tmp_path, worker, timeout_s=0.5)
        pids = _collect_handshake_pids(tmp_path)
        assert len(pids) == 2
        assert outcome.timed_out is True
        assert outcome.error is not None
        assert outcome.error.startswith("timeout after")
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "finished"
        assert record["timed_out"] is True
        assert "cleanup_error" not in record
        _assert_gone(pids, timeout_s=5.0)
    finally:
        pids = pids or _collect_handshake_pids(tmp_path)
        _force_cleanup(pids)


@_POSIX_ONLY
def test_worker_exit_before_grandchild_cleaned(tmp_path: Path) -> None:
    """RV1-SP01：worker 先正常退出时，supervisor 不能丢下 TERM-resistant 后代。

    红测：旧实现 worker.poll() 非 None 立即返回退出码，协调器也不再检查，
    孙进程存活但 outcome 仍为正常退出（error=None）。
    """
    worker = _write_worker(tmp_path, EARLY_EXIT_WORKER_SOURCE)
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(tmp_path, worker, timeout_s=30.0)
        pids = _collect_handshake_pids(tmp_path)
        assert len(pids) == 2
        assert outcome.exit_code == 0
        assert outcome.timed_out is False
        assert outcome.interrupted is False
        assert outcome.error is None
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "finished"
        assert record["exit_code"] == 0
        assert "cleanup_error" not in record
        _assert_gone(pids, timeout_s=5.0)
    finally:
        pids = pids or _collect_handshake_pids(tmp_path)
        _force_cleanup(pids)


@_POSIX_ONLY
def test_unconfirmed_tree_cleanup_keeps_running_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV1-SP01：无法确认整组退出时保留 running + 真实 pid + 清理错误。

    注入“进程组永远仍存活”的观察，模拟无法确认整树终态；此时不得凭
    leader 退出写 finished，但真实进程树仍需被尽力清掉。
    """
    worker = _write_worker(tmp_path)
    observed: dict[str, int] = {}
    real_started = episode_process._write_process_started

    def recording_started(
        attempt_dir: Path | None,
        pid: int,
        started_utc: str,
        *args: object,
        **kwargs: object,
    ) -> None:
        observed["supervisor_pid"] = pid
        return real_started(attempt_dir, pid, started_utc, *args, **kwargs)

    monkeypatch.setattr(episode_process, "_write_process_started", recording_started)
    # seam：注入“进程组始终未退出”的观察，覆盖“无法确认”分支。
    monkeypatch.setattr(
        episode_process, "_process_group_is_gone", lambda pgid: False
    )
    registry = episode_process.ProcessRegistry()
    timer = threading.Timer(0.8, registry.cancel)
    timer.start()
    pids: list[int] = []
    try:
        outcome, attempt_dir = _run_worker(
            tmp_path, worker, timeout_s=60.0, registry=registry
        )
        pids = _collect_handshake_pids(tmp_path)
        assert outcome.interrupted is True
        assert outcome.error is not None
        assert "进程清理未确认" in outcome.error
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        # 不能冒充 finished：保留 running、真实 leader pid 与清理错误。
        assert record["state"] == "running"
        assert record["pid"] == observed["supervisor_pid"]
        assert record["cleanup_error"]
        # 即使无法确认，也要尽力清掉真实进程树（SIGTERM→SIGKILL 已执行）。
        _assert_gone(pids, timeout_s=5.0)
    finally:
        timer.cancel()
        pids = pids or _collect_handshake_pids(tmp_path)
        _force_cleanup(pids + list(observed.values()))


# ---------------------------------------------------------------------------
# RV2（RV1-SP01 残留/P1）：未确认清理必须保留注册身份并阻断恢复/重试判定
# ---------------------------------------------------------------------------


def _scan_task(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """构造轻量任务替身；只让判定路径读取 task_id（不加载真实 campaign）。"""
    monkeypatch.setattr(episode_process, "assert_task_executable", lambda task: None)
    return SimpleNamespace(task_id="task-rv2-scan", campaign_id="campaign-rv2-scan")


def _kill_process_group(pgid: int) -> None:
    """测试兜底：只对测试自己创建的独立进程组发 SIGKILL。"""
    if isinstance(pgid, bool) or not isinstance(pgid, int) or pgid <= 0:
        return
    if pgid == os.getpgrp():
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _wait_group_gone(pgid: int, *, timeout_s: float = 15.0) -> None:
    """有界等待进程组内无存活成员（复用生产判据，独立于被测门禁）。"""
    _wait_until(
        lambda: episode_process._process_group_is_gone(pgid),
        timeout_s=timeout_s,
    )


def _spawn_leader_dead_descendant_alive(tmp_path: Path) -> tuple[int, int, int]:
    """启动独立进程组：leader 退出后仍留下忽略 SIGTERM 的后代。

    Returns:
        ``(leader_pid, pgid, grandchild_pid)``；调用方必须在 finally 里对
        ``pgid`` 兜底 SIGKILL（只杀本测试自己的进程组）。
    """
    worker = _write_worker(tmp_path, EARLY_EXIT_WORKER_SOURCE)
    process = subprocess.Popen(
        [sys.executable, str(worker), str(tmp_path)],
        cwd=str(tmp_path),
        env=dict(os.environ),
        start_new_session=True,
    )
    pgid = os.getpgid(process.pid)
    leader_pid = process.pid
    try:
        _wait_file(tmp_path / "grandchild_pid", timeout_s=20.0)
        process.wait(timeout=20.0)  # leader 正常退出，后代仍存活
        grandchild_pid = _read_int(tmp_path / "grandchild_pid")
        _wait_until(lambda: _pid_gone(leader_pid), timeout_s=10.0)
        _wait_until(lambda: not _pid_gone(grandchild_pid), timeout_s=10.0)
        return leader_pid, pgid, grandchild_pid
    except BaseException:
        _kill_process_group(pgid)
        raise


def _write_process_marker(
    attempt_dir: Path,
    *,
    pid: int | None,
    pgid: int | None = None,
    cleanup_error: str | None = None,
    state: str = "running",
) -> None:
    """写 ``process.json`` 标记；``pgid`` 缺省时不写该字段（模拟旧 marker）。"""
    payload: dict = {
        "schema": "r1d_tuning_process_v1",
        "pid": pid,
        "started_utc": "2026-01-01T00:00:00+00:00",
        "state": state,
    }
    if pgid is not None:
        payload["pgid"] = pgid
    if cleanup_error is not None:
        payload["cleanup_error"] = cleanup_error
    (attempt_dir / "process.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


@_POSIX_ONLY
def test_unconfirmed_cleanup_keeps_registry_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV2/RV1-SP01：清理未确认时 registry 必须保留进程，确认后才注销。

    红测：旧实现 ``finally`` 无条件 ``_safe_unregister``，清理失败也把唯一
    可重试身份移出注册表，协调器后续 ``terminate_all`` 无法再重试。
    """
    worker = _write_worker(tmp_path, TERM_RESISTANT_WORKER_SOURCE)
    real_group_is_gone = episode_process._process_group_is_gone
    # 注入“进程组始终未退出”的观察，覆盖“无法确认清理”分支。
    monkeypatch.setattr(episode_process, "_process_group_is_gone", lambda pgid: False)
    registry = episode_process.ProcessRegistry()
    timer = threading.Timer(0.8, registry.cancel)
    timer.start()
    pids: list[int] = []
    record: dict | None = None
    try:
        outcome, attempt_dir = _run_worker(
            tmp_path, worker, timeout_s=60.0, registry=registry
        )
        pids = _collect_handshake_pids(tmp_path)
        record = episode_process.read_process_record(attempt_dir)
        assert outcome.interrupted is True
        assert outcome.error is not None and "进程清理未确认" in outcome.error
        assert record is not None
        assert record["state"] == "running"
        assert record["cleanup_error"]
        assert episode_process._pid_is_alive(record["pid"]) is False
        # 未确认清理时必须保留注册（旧实现此处为空集 → 红）。
        assert len(registry._processes) == 1
        # 新记录必须持久化真实进程组身份，供跨进程恢复判断。
        assert isinstance(record.get("pgid"), int) and record["pgid"] > 0
        # 恢复真实观察：协调器 terminate_all 重试确认后必须注销。
        monkeypatch.setattr(
            episode_process, "_process_group_is_gone", real_group_is_gone
        )
        registry.terminate_all()
        assert not registry._processes
    finally:
        timer.cancel()
        remaining = pids or _collect_handshake_pids(tmp_path)
        if isinstance(record, dict) and isinstance(record.get("pid"), int):
            remaining = remaining + [record["pid"]]
        _force_cleanup(remaining)
        if isinstance(record, dict):
            pgid = record.get("pgid")
            if isinstance(pgid, int):
                _kill_process_group(pgid)


@_POSIX_ONLY
def test_scan_blocks_leader_dead_but_group_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV2/RV1-SP01：leader 已死但所属进程组仍活时 scan 必须拒绝恢复。

    红测：旧 scan 只查 leader pid，leader 退出后即使后代仍存活也放行。
    """
    task = _scan_task(monkeypatch)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    pgid = 0
    try:
        leader_pid, pgid, grandchild_pid = _spawn_leader_dead_descendant_alive(
            tmp_path
        )
        _write_process_marker(
            attempt_dir,
            pid=leader_pid,
            pgid=pgid,
            cleanup_error="注入：清理未确认",
        )
        with pytest.raises(episode_process.ConcurrentAttemptError, match="进程组"):
            episode_process.scan_existing_attempt(task, attempt_dir)
        # 拒绝恢复时不得抢先写运行判定。
        assert not (attempt_dir / "attempt_resolution.json").exists()
        assert _pid_gone(grandchild_pid) is False
    finally:
        _kill_process_group(pgid)


@_POSIX_ONLY
def test_scan_existing_resolution_cannot_bypass_alive_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV2/RV1-SP01：已有 attempt_resolution.json 也不能绕过存活/未确认门禁。

    红测：旧 scan 先返回既有 resolution，进程组仍活时也会放行恢复。
    """
    task = _scan_task(monkeypatch)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    written = write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": "attempt-0001",
            "input_validation_sha256": None,
            "completion_sha256": None,
            "exit_code": None,
            "timed_out": False,
            "interrupted": True,
            "effective_status": "interrupted",
            "validation_status": "unknown",
            "error_kind": "interrupted",
            "reason": "coordinator_crashed_recovery",
        },
    )
    assert written["attempt"] == "attempt-0001"
    original = (attempt_dir / "attempt_resolution.json").read_bytes()
    pgid = 0
    try:
        leader_pid, pgid, _grandchild = _spawn_leader_dead_descendant_alive(
            tmp_path
        )
        _write_process_marker(
            attempt_dir,
            pid=leader_pid,
            pgid=pgid,
            cleanup_error="注入：清理未确认",
        )
        with pytest.raises(episode_process.ConcurrentAttemptError, match="进程组"):
            episode_process.scan_existing_attempt(task, attempt_dir)
        assert (attempt_dir / "attempt_resolution.json").read_bytes() == original
        # 确认整组退出后才允许读取既有判据继续（既有 resolution 不可覆盖）。
        _kill_process_group(pgid)
        _wait_group_gone(pgid)
        result = episode_process.scan_existing_attempt(task, attempt_dir)
        assert result.attempt_id == "attempt-0001"
        assert result.execution_metadata["effective_status"] == "interrupted"
        assert (attempt_dir / "attempt_resolution.json").read_bytes() == original
    finally:
        _kill_process_group(pgid)


@_POSIX_ONLY
def test_resolve_refuses_unconfirmed_tree_until_group_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV2/RV1-SP01：未确认清理时 resolve 拒绝写判定，确认整组退出后才写。

    红测：旧 resolve 不检查进程门禁，会在后代仍存活时写入运行判定，使下一轮
    resume 凭“已有判定”绕过 scan 阻断。
    """
    task = _scan_task(monkeypatch)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    output = episode_process.ProcessOutcome(
        exit_code=0,
        timed_out=False,
        wall_time_s=0.1,
        error=None,
        started_utc="2026-01-01T00:00:00+00:00",
        finished_utc="2026-01-01T00:00:01+00:00",
    )
    pgid = 0
    try:
        leader_pid, pgid, _grandchild = _spawn_leader_dead_descendant_alive(
            tmp_path
        )
        _write_process_marker(
            attempt_dir,
            pid=leader_pid,
            pgid=pgid,
            cleanup_error="注入：清理未确认",
        )
        with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
            episode_process.resolve_attempt_outcome(task, attempt_dir, output)
        assert not (attempt_dir / "attempt_resolution.json").exists()
        _kill_process_group(pgid)
        _wait_group_gone(pgid)
        result = episode_process.resolve_attempt_outcome(task, attempt_dir, output)
        assert result.status == "interrupted"
        resolution = episode_process.read_attempt_resolution(attempt_dir)
        assert resolution is not None
        assert resolution["effective_status"] == "unknown"
    finally:
        _kill_process_group(pgid)


@_POSIX_ONLY
def test_scan_legacy_marker_without_pgid_falls_back_to_leader_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV2/RV1-SP01 + RV3-SP01：无 pgid 时回退 leader pid，但显式清理未确认必须阻断。

    RV3-SP01 修正：段 1 的 marker 带 ``cleanup_error``（显式清理未确认），
    此时 leader 已退出不能证明**整棵进程树**退出，必须保守阻断。旧实现直接
    返回 None 并放行，等于把“历史未确认 marker”与“捕获进程组失败的新 marker”
    一起放宽，本测试曾把该错误行为固化为断言。
    真正的历史兼容边界（无 pgid 且无 cleanup_error）由
    ``test_scan_legacy_marker_without_cleanup_error_recovers`` 单独覆盖。
    """
    task = _scan_task(monkeypatch)
    # 1) 显式清理未确认且无进程组身份：即使 leader 已退出也必须阻断。
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    finished = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        cwd=str(tmp_path),
        env=dict(os.environ),
        start_new_session=True,
    )
    finished_pid = finished.pid
    finished.wait(timeout=20.0)
    _wait_until(lambda: _pid_gone(finished_pid), timeout_s=10.0)
    _write_process_marker(
        attempt_dir, pid=finished_pid, cleanup_error="历史 marker 无 pgid"
    )
    with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
        episode_process.scan_existing_attempt(task, attempt_dir)
    # 拒绝恢复时不得写运行判定，也不能让旧判定凭空出现。
    assert not (attempt_dir / "attempt_resolution.json").exists()

    # 2) 旧 marker 无 pgid 但 leader 仍存活 → 仍按旧语义拒绝并发。
    blocked = tmp_path / "attempt-0002"
    blocked.mkdir()
    _write_process_marker(blocked, pid=os.getpid(), cleanup_error="历史 marker 无 pgid")
    with pytest.raises(episode_process.ConcurrentAttemptError, match="pid"):
        episode_process.scan_existing_attempt(task, blocked)


@_POSIX_ONLY
def test_scan_legacy_marker_without_cleanup_error_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01 兼容边界：无 pgid 且无 cleanup_error 的历史 marker 回退 leader。

    旧 marker（未捕获进程组但也没有“清理未确认”记录）按原合同回退 leader
    pid：leader 已退出即放行恢复为 interrupted，不误伤历史 attempt。
    """
    task = _scan_task(monkeypatch)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    finished = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        cwd=str(tmp_path),
        env=dict(os.environ),
        start_new_session=True,
    )
    finished_pid = finished.pid
    finished.wait(timeout=20.0)
    _wait_until(lambda: _pid_gone(finished_pid), timeout_s=10.0)
    # 只写 pid/state：无 pgid、无 cleanup_error，模拟旧版本留下的 marker。
    _write_process_marker(attempt_dir, pid=finished_pid)
    result = episode_process.scan_existing_attempt(task, attempt_dir)
    assert result.status == "interrupted"
    resolution = episode_process.read_attempt_resolution(attempt_dir)
    assert resolution is not None
    assert resolution["effective_status"] == "interrupted"


# RV3-SP01：无可用进程组身份且显式清理未确认时，恢复/重试判定必须保守阻断。
_MISSING_PGID_PID = 123456


def _mock_dead_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    """精确 mock：仅对 marker 中登记的 leader pid 返回“已退出”。

    其它 pid 继续走真实存活探测，避免 mock 扩散到无关系统调用。
    """
    real_pid_is_alive = episode_process._pid_is_alive

    def _liveness(pid: int) -> bool:
        if pid == _MISSING_PGID_PID:
            return False
        return real_pid_is_alive(pid)

    monkeypatch.setattr(episode_process, "_pid_is_alive", _liveness)


@_POSIX_ONLY
def test_process_gate_blocks_missing_pgid_unconfirmed_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01：running+无 pgid+cleanup_error 且 leader 已死 → 门禁必须非空。

    对应第三轮 Codex 纯函数探针 ``missing-pgid-probe.json``：旧实现只看
    leader 存活探测，leader 退出即返回 None，忽略显式 ``cleanup_error``。
    """
    _mock_dead_leader(monkeypatch)
    marker = {
        "state": "running",
        "pid": _MISSING_PGID_PID,
        "cleanup_error": "清理未确认：无法捕获所属进程组",
    }
    reason = episode_process._attempt_process_block_reason(marker)
    assert reason is not None
    assert "未确认" in reason
    # 目录级门禁必须复用同一语义（scan/resolve/scheduler 共用）。
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    _write_process_marker(
        attempt_dir,
        pid=_MISSING_PGID_PID,
        cleanup_error="清理未确认：无法捕获所属进程组",
    )
    directory_reason = episode_process.attempt_process_block_reason(attempt_dir)
    assert directory_reason is not None
    assert "未确认" in directory_reason


@_POSIX_ONLY
def test_process_gate_blocks_writer_marker_without_pgid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01：真实写入端“清理未确认且无 pgid”的 marker 必须阻断。

    ``_capture_process_group`` 失败后 ``_write_process_finished`` 会保留
    ``state="running"`` + ``cleanup_error``，且可能完全没有 pgid 字段；
    这正是新 marker（不是历史 marker），不能因 leader 退出而放行。
    """
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    episode_process._write_process_finished(
        attempt_dir,
        exit_code=1,
        timed_out=False,
        wall_time_s=0.1,
        error="进程树清理未确认（leader 退出后仍有存活后代）",
        started_utc="2026-01-01T00:00:00+00:00",
        pid=_MISSING_PGID_PID,
        pgid=None,
        cleanup_confirmed=False,
    )
    record = episode_process.read_process_record(attempt_dir)
    assert record is not None
    assert record["state"] == "running"
    assert "pgid" not in record
    assert record["cleanup_error"]
    _mock_dead_leader(monkeypatch)
    reason = episode_process._attempt_process_block_reason(record)
    assert reason is not None
    assert "未确认" in reason


@_POSIX_ONLY
@pytest.mark.parametrize("bad_pgid", [0, -1, "abc", True, None])
def test_process_gate_blocks_invalid_pgid_identity(
    bad_pgid: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01：pgid 字段存在但非法（缺失/坏身份）→ 保守阻断，不回退 leader。"""
    _mock_dead_leader(monkeypatch)
    marker = {
        "state": "running",
        "pid": _MISSING_PGID_PID,
        "pgid": bad_pgid,
    }
    reason = episode_process._attempt_process_block_reason(marker)
    assert reason is not None
    assert "进程组" in reason


@_POSIX_ONLY
def test_resolve_blocks_missing_pgid_unconfirmed_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01：resolve 对无 pgid 且清理未确认的 marker 拒绝写判定。

    同时覆盖“已有有效 attempt_resolution.json”情形：门禁先于读取既有判定，
    拒绝时不得覆盖原文件。
    """
    task = _scan_task(monkeypatch)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    _write_process_marker(
        attempt_dir,
        pid=_MISSING_PGID_PID,
        cleanup_error="清理未确认：无法捕获所属进程组",
    )
    output = episode_process.ProcessOutcome(
        exit_code=0,
        timed_out=False,
        wall_time_s=0.1,
        error=None,
        started_utc="2026-01-01T00:00:00+00:00",
        finished_utc="2026-01-01T00:00:01+00:00",
    )
    _mock_dead_leader(monkeypatch)
    with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
        episode_process.resolve_attempt_outcome(task, attempt_dir, output)
    assert not (attempt_dir / "attempt_resolution.json").exists()

    # 既有有效判定不能绕过；拒绝时保持原文件逐字节不变。
    written = write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": "attempt-0001",
            "input_validation_sha256": None,
            "completion_sha256": None,
            "exit_code": None,
            "timed_out": False,
            "interrupted": True,
            "effective_status": "interrupted",
            "validation_status": "unknown",
            "error_kind": "interrupted",
            "reason": "coordinator_crashed_recovery",
        },
    )
    assert written["attempt"] == "attempt-0001"
    original = (attempt_dir / "attempt_resolution.json").read_bytes()
    with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
        episode_process.resolve_attempt_outcome(task, attempt_dir, output)
    assert (attempt_dir / "attempt_resolution.json").read_bytes() == original


@_POSIX_ONLY
def test_scan_blocks_missing_pgid_unconfirmed_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01：scan 对无 pgid 且清理未确认的 marker 拒绝恢复。

    同时覆盖既有 resolution 情形：拒绝时不得写新判定、不得覆盖原判定。
    """
    task = _scan_task(monkeypatch)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    _write_process_marker(
        attempt_dir,
        pid=_MISSING_PGID_PID,
        cleanup_error="清理未确认：无法捕获所属进程组",
    )
    _mock_dead_leader(monkeypatch)
    with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
        episode_process.scan_existing_attempt(task, attempt_dir)
    assert not (attempt_dir / "attempt_resolution.json").exists()

    write_attempt_resolution(
        attempt_dir,
        {
            "task": task.task_id,
            "attempt": "attempt-0001",
            "input_validation_sha256": None,
            "completion_sha256": None,
            "exit_code": None,
            "timed_out": False,
            "interrupted": True,
            "effective_status": "interrupted",
            "validation_status": "unknown",
            "error_kind": "interrupted",
            "reason": "coordinator_crashed_recovery",
        },
    )
    original = (attempt_dir / "attempt_resolution.json").read_bytes()
    with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
        episode_process.scan_existing_attempt(task, attempt_dir)
    assert (attempt_dir / "attempt_resolution.json").read_bytes() == original


@_POSIX_ONLY
def test_capture_failure_unconfirmed_cleanup_blocks_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RV3-SP01 端到端：捕获进程组失败 + 清理未确认 → 恢复必须阻断。

    注入 ``_capture_process_group`` 恒为 None，运行一个受控短子进程（自有
    进程组）；正常退出路径重新捕获仍失败，写入真实的
    ``state="running"`` + 无 pgid + ``cleanup_error`` marker。等待 leader
    真实退出后，scan/resolve 仍必须保守阻断（不能凭 leader 退出放行）。
    """
    task = _scan_task(monkeypatch)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    monkeypatch.setattr(
        episode_process, "_capture_process_group", lambda process: None
    )
    registry = episode_process.ProcessRegistry()
    try:
        outcome = episode_process.run_episode_subprocess(
            [sys.executable, "-c", "print('ok')"],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_s=60.0,
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            registry=registry,
            attempt_dir=attempt_dir,
        )
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert outcome.error is not None
        assert "未确认" in outcome.error
        assert record["state"] == "running"
        assert "pgid" not in record
        assert record["cleanup_error"]
        leader_pid = record["pid"]
        _wait_until(lambda: _pid_gone(leader_pid), timeout_s=10.0)
        # leader 已真实退出，但没有任何可用进程组身份证明整树退出。
        assert episode_process._pid_is_alive(leader_pid) is False
        with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
            episode_process.scan_existing_attempt(task, attempt_dir)
        with pytest.raises(episode_process.ConcurrentAttemptError, match="未确认"):
            episode_process.resolve_attempt_outcome(task, attempt_dir, outcome)
        assert not (attempt_dir / "attempt_resolution.json").exists()
    finally:
        # 兜底清理：记录里的 leader 已退出，清理失败不应影响断言结果。
        with contextlib.suppress(Exception):
            registry.terminate_all()


@_POSIX_ONLY
def test_process_gate_releases_confirmed_group_and_finished(
    tmp_path: Path,
) -> None:
    """RV3-SP01 放行边界：有效 pgid 且整组确认消失；state="finished" 已确认。"""
    # 1) 有效 pgid 且进程组确认消失 → 放行（唯一可证明整树退出的路径）。
    child = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        cwd=str(tmp_path),
        env=dict(os.environ),
        start_new_session=True,
    )
    leader_pid = child.pid
    pgid = os.getpgid(child.pid)
    try:
        child.wait(timeout=20.0)
        _wait_group_gone(pgid)
        marker = {"state": "running", "pid": leader_pid, "pgid": pgid}
        assert episode_process._attempt_process_block_reason(marker) is None
    finally:
        _kill_process_group(pgid)

    # 2) state="finished"（已确认清理）→ 放行。
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    _write_process_marker(attempt_dir, pid=_MISSING_PGID_PID, state="finished")
    assert episode_process.attempt_process_block_reason(attempt_dir) is None


@_POSIX_ONLY
def test_confirmed_cleanup_unregisters_and_persists_group(tmp_path: Path) -> None:
    """RV2/RV1-SP01：确认整组退出后注销注册，并持久化真实进程组身份。"""
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    registry = episode_process.ProcessRegistry()
    outcome = episode_process.run_episode_subprocess(
        [sys.executable, "-c", "print('ok')"],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_s=60.0,
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
        registry=registry,
        attempt_dir=attempt_dir,
    )
    assert outcome.error is None
    assert outcome.exit_code == 0
    # 正常路径确认整树退出后才解除注册（不得残留已死身份）。
    assert not registry._processes
    record = episode_process.read_process_record(attempt_dir)
    assert record is not None
    assert record["state"] == "finished"
    assert "cleanup_error" not in record
    pgid = record.get("pgid")
    assert isinstance(pgid, int) and pgid > 0
    assert episode_process._process_group_is_gone(pgid) is True


# ---------------------------------------------------------------------------
# F-SP02（D1）：Windows 进程树“整树确认”合同（纯 mock / 平台分支注入）
#
# 说明：本节用例只在 POSIX CI 上运行（逐用例 @_POSIX_ONLY 标注），用假
# kernel32 / 假 Job Object 验证 ctypes 契约、失败注入与编排分支；Windows
# 原生 Job Object 分支仍需在 Windows 主机实测，本节不构成原生 Windows 验收。
# ---------------------------------------------------------------------------

#: 模拟 Windows 分支时使用的立即退出子进程（忽略 argv，normal-exit 路径用）。
_QUICK_EXIT_SOURCE = "import sys\nsys.exit(0)\n"

# F-R2-SP03：Windows 启动闸门相关测试用的真实目标脚本（只依赖标准库）。
#: 先写 ``*.trace`` 再写 marker，最后按 argv 指定退出码退出。
#: trace 用于在 assign/attach 钩子里证明“真实目标尚未被启动”。
_MARKER_WORKER_SOURCE = r'''
import sys

marker, exit_code = sys.argv[1], int(sys.argv[2])
with open(marker + ".trace", "w", encoding="utf-8") as handle:
    handle.write("started")
with open(marker, "w", encoding="utf-8") as handle:
    handle.write("ran")
sys.exit(exit_code)
'''

#: 启动后把自身 pid 写入文件再长睡（取消/timeout 路径；由 fake Job 模拟整树终止）。
_PID_SLEEP_WORKER_SOURCE = r'''
import os
import sys
import time

pid_path, delay = sys.argv[1], float(sys.argv[2])
with open(pid_path, "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))
time.sleep(delay)
sys.exit(0)
'''

#: 派生一个真实孙进程后自己立即正常退出（正常退出后的整树确认路径用）。
_DESCENDANT_EXIT_WORKER_SOURCE = r'''
import subprocess
import sys

child_pid_path = sys.argv[1]
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60.0)"])
with open(child_pid_path, "w", encoding="utf-8") as handle:
    handle.write(str(child.pid))
sys.exit(0)
'''

#: 先写 marker/trace（证明真实目标已执行），再写自身 pid 后长睡
#: （取消/超时在“已放行”后的整树确认路径用）。
_MARKER_SLEEP_WORKER_SOURCE = r'''
import os
import sys
import time

marker, pid_path, delay = sys.argv[1], sys.argv[2], float(sys.argv[3])
with open(marker + ".trace", "w", encoding="utf-8") as handle:
    handle.write("started")
with open(marker, "w", encoding="utf-8") as handle:
    handle.write("ran")
with open(pid_path, "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))
time.sleep(delay)
sys.exit(0)
'''


def _kill_pid_file(path: Path) -> None:
    """读取 pid 文件并 SIGKILL；用于模拟真实 Job 的整树终止（fake Job 无内核能力）。

    fake Job 只模拟“确认”语义；为了测试不遗留真实子进程，用该钩子代替
    ``TerminateJobObject`` 杀死本测试自己启动的 worker/孙进程。
    """
    try:
        pid = _read_int(path)
    except (OSError, ValueError):
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _wait_pid_file_then_kill(path: Path, *, timeout_s: float = 20.0) -> None:
    """有界等待 pid 文件出现后 SIGKILL 对应进程（fake Job 的 terminate 钩子）。"""
    try:
        _wait_file(path, timeout_s=timeout_s)
    except AssertionError:
        return
    _kill_pid_file(path)


def _run_command(
    tmp_path: Path,
    command: list[str],
    *,
    timeout_s: float,
    registry: episode_process.ProcessRegistry | None = None,
    attempt: Path | None = None,
) -> tuple[episode_process.ProcessOutcome, Path, Path]:
    """用任意命令行执行一次 run_episode_subprocess。

    Returns:
        ``(outcome, attempt 目录, stderr 路径)``。
    """
    attempt_dir = attempt if attempt is not None else tmp_path / "attempt-0001"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = tmp_path / "stdout.log"
    stderr_path = tmp_path / "stderr.log"
    outcome = episode_process.run_episode_subprocess(
        command,
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_s=timeout_s,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        registry=registry,
        attempt_dir=attempt_dir,
    )
    return outcome, attempt_dir, stderr_path


#: Windows ``WaitForSingleObject`` 返回值语义（测试侧按 pid 重新打开的查询用）。
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102
_WAIT_FAILED = 0xFFFFFFFF
#: ``OpenProcess`` 明确表示“pid 不存在”的错误码：只有这两种才允许当作已退出。
_ERROR_INVALID_PARAMETER = 87
_ERROR_NOT_FOUND = 1168
#: ``SYNCHRONIZE``：按 pid 重新打开进程等待句柄所需的最小访问权。
_PROCESS_SYNCHRONIZE = 0x00100000
#: 重新打开进程做“是否已退出”查询时的访问掩码（同步等待 + 有限信息）。
_PID_PROBE_ACCESS = (
    _PROCESS_SYNCHRONIZE | episode_process._PROCESS_QUERY_LIMITED_INFORMATION
)


def _annotate_windows_wait_contract(kernel32: Any) -> None:
    """为测试侧 ``WaitForSingleObject`` 调用标注 ctypes 契约。

    产品代码不使用该 API（它只创建/绑定/终止 Job）；这里由测试助手自行标注，
    不修改产品常量或产品导入面。真实 kernel32 的 HANDLE 是 64 位，缺
    ``argtypes`` 时 ctypes 会按 C int 截断，必须显式声明。
    """
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD


def _windows_process_state(
    pid: int,
    kernel32: Any,
    *,
    last_error: Callable[[], int] | None = None,
    platform: str | None = None,
) -> str:
    """按 pid 重新打开进程查询退出状态，返回带证据的状态字符串。

    ``OpenProcess`` 返回 NULL **只表示调用失败**，不是“进程已退出”的证据：
    权限不足（``ERROR_ACCESS_DENIED``）或未知错误必须返回 ``unknown:*``，由
    调用方判定失败，绝不能静默当作已退出。打开成功时还要用
    ``WaitForSingleObject(handle, 0)`` 区分“已 signaled（进程对象存在但已终止）”
    与“仍存活”；查询句柄在 ``finally`` 中恰好关闭一次。

    Args:
        pid: 待查询进程 pid（只来自本测试自己启动的进程）。
        kernel32: 真实 kernel32 或单测替身。
        last_error: 读取最近 Win32 错误码的可注入函数；None 用产品同款实现。
        platform: 显式平台声明（MC-56）；``None`` 沿用真实平台，显式传入时
            必须是 ``"nt"``，否则立即失败——该助手只实现 Windows 语义。

    Returns:
        ``"exited"`` / ``"absent"``（明确退出证据）、``"alive"``（仍存活）、
        ``"unknown:open=<code>"`` / ``"unknown:wait=<code>"``（不得当作已退出）。

    Raises:
        AssertionError: ``platform`` 显式声明为非 Windows 平台。
    """
    if platform not in (None, "nt"):
        raise AssertionError(
            f"Windows pid 探针只适用于 Windows 语义，收到 platform={platform!r}"
        )
    error_getter = (
        last_error
        if last_error is not None
        else episode_process._windows_last_error_code
    )
    handle = kernel32.OpenProcess(_PID_PROBE_ACCESS, False, pid)
    if handle:
        try:
            wait_result = int(kernel32.WaitForSingleObject(handle, 0))
        finally:
            kernel32.CloseHandle(handle)
        if wait_result == _WAIT_OBJECT_0:
            return "exited"
        if wait_result == _WAIT_TIMEOUT:
            return "alive"
        return f"unknown:wait={wait_result}"
    code = int(error_getter())
    if code in (_ERROR_INVALID_PARAMETER, _ERROR_NOT_FOUND):
        return "absent"
    return f"unknown:open={code}"


def _wait_pid_gone_windows(
    pid: int,
    *,
    timeout_s: float = 10.0,
    kernel32: Any | None = None,
    last_error: Callable[[], int] | None = None,
    platform: str | None = None,
) -> None:
    """Windows 分支：有界等待 pid 退出，且必须拿到“明确退出”证据。

    可注入 ``kernel32``/``last_error`` 的单测入口（Linux 上用替身覆盖
    已终止/存活/不存在/权限错误/未知错误/等待超时），不宣称原生 Windows 验收。
    ``platform`` 由调用方显式声明平台（MC-56），避免测试篡改全局 ``os.name``。

    Raises:
        AssertionError: 权限不足或未知查询失败（立即失败，不当已退出）；
            或存活超过 ``timeout_s``（清理未完成）。
    """
    probe_kernel32 = (
        kernel32 if kernel32 is not None else episode_process._load_kernel32()
    )
    _annotate_windows_wait_contract(probe_kernel32)
    error_getter = (
        last_error
        if last_error is not None
        else episode_process._windows_last_error_code
    )

    def _gone() -> bool:
        state = _windows_process_state(
            pid, probe_kernel32, last_error=error_getter, platform=platform
        )
        if state in ("exited", "absent"):
            return True
        if state == "alive":
            return False
        raise AssertionError(
            f"无法证明进程 {pid} 已退出：{state}"
            "（权限不足/未知错误不得当作已退出）"
        )

    _wait_until(_gone, timeout_s=timeout_s)


def _wait_pid_gone(
    pid: int,
    *,
    timeout_s: float = 10.0,
    platform: str | None = None,
) -> None:
    """有界等待本测试启动的进程退出（跨平台）。

    POSIX 用 ``os.kill(pid, 0)`` + ``/proc`` 僵尸判定；原生 Windows 按 pid
    重新打开进程等待句柄，仅接受“已 signaled”或“pid 明确不存在”证据：
    权限不足/未知错误直接失败，不会因为查询失败而假通过。只查询本测试自己
    记录的 pid，不做全局进程扫描。

    Args:
        pid: 本测试自己启动/记录的进程 pid。
        timeout_s: 有界等待秒数。
        platform: 显式平台（``"posix"``/``"nt"``）；None 用真实 ``os.name``。
            MC-56：单测用显式参数覆盖平台分支，不再 ``monkeypatch.setattr(
            os, "name", ...)`` 篡改全局状态。
    """
    effective = platform if platform is not None else os.name
    if effective == "posix":
        _wait_until(lambda: _pid_gone(pid), timeout_s=timeout_s)
        return
    _wait_pid_gone_windows(pid, timeout_s=timeout_s, platform=platform)


def _assert_success_record_schema(record: dict[str, Any]) -> None:
    """成功回收记录 schema：``finished`` 且**不含** ``cleanup_error`` key。

    产品只在 ``cleanup_confirmed=False`` 时写 ``cleanup_error``；成功记录缺该
    key 是契约（Linux 上由 mock Windows 分支经真实记录写入函数验证，原生
    Windows 成功用例复用同一断言，避免把“缺 key”误当故障）。
    """
    assert record["state"] == "finished"
    assert "cleanup_error" not in record


def _assert_target_not_started(marker: Path, trace: Path) -> None:
    """在 GO 之前的 0.5s 有界观察窗口内断言真实目标尚未执行。

    “GO 早发”实现会让真实 worker 立刻写出 marker/trace，窗口内即可检出；
    固定 sleep 只是有界抽样、**不是**确定性保证，因此调用方还必须同时用
    ``register→assign→attach→go`` 事件序列做确定性顺序断言。
    """
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        assert not trace.exists(), "GO 早于 Job 绑定/登记：真实目标已执行"
        assert not marker.exists(), "GO 早于 Job 绑定/登记：真实目标已执行"
        time.sleep(0.01)


def _gate_source_constants(source: str) -> dict[str, object]:
    """解析闸门源码里协议常量的字面量赋值（AnnAssign/Assign 均支持）。"""
    wanted = {
        "_GO_BYTE",
        "_NO_GO_EXIT_CODE",
        "_SPAWN_FAILED_EXIT_CODE",
    }
    constants: dict[str, object] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in wanted and node.value is not None:
                constants[node.target.id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    constants[target.id] = ast.literal_eval(node.value)
    return constants


def _gate_source_imports(source: str) -> set[str]:
    """返回闸门源码 import 的顶层模块名（证明闸门不依赖项目模块）。"""
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


#: F-R2-SP01：``OpenProcess`` 必须申请的完整访问掩码
#: （``PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION |
#: PROCESS_TERMINATE`` = 0x1101）。测试侧硬编码该值，避免依赖被测实现常量
#: 而失去“掩码缺 PROCESS_TERMINATE”回归检测能力。
_REQUIRED_PROCESS_ACCESS = 0x1101


class _FakeKernel32:
    """严格假 kernel32：按 ctypes 契约记录调用，并**实际校验 access mask**。

    入口以 lambda（普通函数对象）提供：``_configure_kernel32`` 会在其上标注
    ``restype``/``argtypes``，而绑定方法不支持属性赋值。

    ``OpenProcess`` 默认要求 ``access & 0x1101 == 0x1101``：旧实现漏掉
    ``PROCESS_TERMINATE``（0x0001）时返回 0，使 ``AssignProcessToJobObject``
    路径显式失败——这样“access mask 缺位”不会被 fake 静默放过。
    """

    def __init__(
        self,
        *,
        create_handle: int = 0x1000,
        set_info_ok: bool = True,
        assign_ok: bool = True,
        terminate_ok: bool = True,
        open_process_handle: int = 0x2000,
        active_processes: int = 0,
        query_ok: bool = True,
        query_exception: BaseException | None = None,
        require_access_mask: int | None = _REQUIRED_PROCESS_ACCESS,
        wait_result: int = _WAIT_TIMEOUT,
        open_process_error: int = _ERROR_INVALID_PARAMETER,
    ) -> None:
        self.create_handle = create_handle
        self.set_info_ok = set_info_ok
        self.assign_ok = assign_ok
        self.terminate_ok = terminate_ok
        self.open_process_handle = open_process_handle
        self.active_processes = active_processes
        self.query_ok = query_ok
        self.query_exception = query_exception
        self.require_access_mask = require_access_mask
        #: ``WaitForSingleObject`` 返回值（默认 WAIT_TIMEOUT=仍存活）与
        #: ``OpenProcess`` 失败时记录的 Win32 错误码（供严格 pid 查询用例）。
        self.wait_result = wait_result
        self.open_process_error = open_process_error
        self.last_error = 0
        self.calls: list[str] = []
        self.closed_handles: list[Any] = []
        self.terminated_handles: list[Any] = []
        self.open_process_accesses: list[int] = []
        self.rejected_accesses: list[int] = []
        self.wait_handles: list[Any] = []
        self.limit_flags: int | None = None
        self.query_count = 0
        self.CreateJobObjectW = lambda _attributes, _name: self._on_create()
        self.SetInformationJobObject = (
            lambda handle, info_class, info, size: self._on_set_info(info)
        )
        self.AssignProcessToJobObject = (
            lambda job, process: self._on_assign()
        )
        self.TerminateJobObject = (
            lambda handle, exit_code: self._on_terminate(handle)
        )
        self.QueryInformationJobObject = (
            lambda handle, info_class, info, size, ret: self._on_query(info)
        )
        self.CloseHandle = lambda handle: self._on_close(handle)
        self.OpenProcess = lambda access, inherit, pid: self._on_open_process(
            access, inherit, pid
        )
        self.WaitForSingleObject = lambda handle, timeout: self._on_wait(handle)

    def _on_create(self) -> int:
        self.calls.append("CreateJobObjectW")
        return self.create_handle

    def _on_set_info(self, info: Any) -> int:
        self.calls.append("SetInformationJobObject")
        limits = ctypes.cast(
            info, ctypes.POINTER(episode_process._JobExtendedLimits)
        ).contents
        self.limit_flags = int(limits.BasicLimitInformation.LimitFlags)
        return 1 if self.set_info_ok else 0

    def _on_assign(self) -> int:
        self.calls.append("AssignProcessToJobObject")
        return 1 if self.assign_ok else 0

    def _on_terminate(self, handle: Any) -> int:
        self.calls.append("TerminateJobObject")
        self.terminated_handles.append(handle)
        return 1 if self.terminate_ok else 0

    def _on_query(self, info: Any) -> int:
        self.calls.append("QueryInformationJobObject")
        self.query_count += 1
        if self.query_exception is not None:
            raise self.query_exception
        if not self.query_ok:
            return 0
        accounting = ctypes.cast(
            info, ctypes.POINTER(episode_process._JobBasicAccounting)
        ).contents
        accounting.ActiveProcesses = self.active_processes
        return 1

    def _on_close(self, handle: Any) -> int:
        self.calls.append("CloseHandle")
        self.closed_handles.append(handle)
        return 1

    def _on_open_process(self, access: int, inherit: bool, pid: int) -> int:
        """校验 access mask：缺任一必需位时返回 0（失败），并记录被拒掩码。"""
        self.calls.append("OpenProcess")
        self.open_process_accesses.append(access)
        if (
            self.require_access_mask is not None
            and access & self.require_access_mask != self.require_access_mask
        ):
            self.rejected_accesses.append(access)
            return 0
        if not self.open_process_handle:
            #: 模拟 OpenProcess 失败：把注入的 Win32 错误码暴露给严格查询助手。
            self.last_error = self.open_process_error
            return 0
        return self.open_process_handle

    def _on_wait(self, handle: Any) -> int:
        """记录 ``WaitForSingleObject`` 调用并返回配置的等待结果。"""
        self.calls.append("WaitForSingleObject")
        self.wait_handles.append(handle)
        return self.wait_result


class _FakeWindowsProcess:
    """Windows 分支替身进程：只实现 poll/wait/kill 与 pid。"""

    def __init__(
        self, *, pid: int = 430001, returncode: int | None = None
    ) -> None:
        self.pid = pid
        self.returncode = returncode
        self.wait_calls: list[float | None] = []
        self.kill_calls = 0

    def poll(self) -> int | None:
        """返回退出码；None 表示仍存活。"""
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """模拟等待退出；存活时直接标记被杀，避免测试挂起。"""
        self.wait_calls.append(timeout)
        if self.returncode is None:
            self.returncode = -9
        return self.returncode

    def kill(self) -> None:
        """记录尽力终止调用。"""
        self.kill_calls += 1
        self.returncode = -9


class _FakeWindowsJob:
    """假 Job Object：可控 terminate/wait_empty 并记录 close 次数。

    ``terminate_hook`` 用于模拟真实 ``TerminateJobObject`` 的整树终止效果：
    fake Job 没有内核能力，测试用钩子杀掉自己启动的 worker/孙进程，避免
    模拟 Windows 分支时在 POSIX 上遗留真实进程。
    """

    def __init__(
        self,
        *,
        assigned: bool = True,
        terminate_ok: bool = True,
        empty: bool = True,
        terminate_error: BaseException | None = None,
        terminate_hook: Callable[[], None] | None = None,
    ) -> None:
        self.assigned = assigned
        self.terminate_ok = terminate_ok
        self.empty = empty
        self.terminate_error = terminate_error
        self.terminate_hook = terminate_hook
        self.terminate_calls = 0
        self.wait_empty_timeouts: list[float] = []
        self.close_calls = 0

    def terminate(self) -> bool:
        """模拟 TerminateJobObject；可先执行整树终止钩子。"""
        self.terminate_calls += 1
        if self.terminate_hook is not None:
            self.terminate_hook()
        if self.terminate_error is not None:
            raise self.terminate_error
        return self.terminate_ok

    def wait_empty(self, timeout_s: float) -> bool:
        """模拟活动进程数查询确认。"""
        self.wait_empty_timeouts.append(timeout_s)
        return self.empty

    def close(self) -> None:
        """记录句柄关闭。"""
        self.close_calls += 1


def _as_popen_process(fake: _FakeWindowsProcess) -> subprocess.Popen[bytes]:
    """把测试假进程收敛为 ``Popen[bytes]``（仅类型检查用，运行期仍是替身）。"""
    return cast(subprocess.Popen[bytes], fake)


def _as_windows_job(fake: _FakeWindowsJob) -> episode_process._WindowsJob:
    """把测试假 Job 收敛为 ``_WindowsJob``（仅类型检查用，运行期仍是替身）。"""
    return cast(episode_process._WindowsJob, fake)


class _FakeStdinPipe:
    """假闸门 stdin 写端：记录 GO 字节/关闭次数（不产生真实管道）。"""

    def __init__(self) -> None:
        self.written = b""
        self.flush_calls = 0
        self.closed = False

    def write(self, data: bytes) -> int:
        """记录写入的字节。"""
        self.written += data
        return len(data)

    def flush(self) -> None:
        """记录 flush。"""
        self.flush_calls += 1

    def close(self) -> None:
        """记录关闭（幂等）。"""
        self.closed = True


class _InterruptOnFirstWaitProcess:
    """模拟等待循环被 KeyboardInterrupt 打断的 Popen 替身。"""

    def __init__(self, *, pid: int = 424242) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.wait_calls: list[float | None] = []
        self.kill_calls = 0
        #: 新实现会在 Popen 后写 GO 字节；fake 进程需要提供 stdin 写端。
        self.stdin = _FakeStdinPipe()

    def wait(self, timeout: float | None = None) -> int:
        """第一次等待抛 KeyboardInterrupt，之后正常回收。"""
        self.wait_calls.append(timeout)
        if len(self.wait_calls) == 1:
            raise KeyboardInterrupt
        if self.returncode is None:
            self.returncode = -9
        return self.returncode

    def poll(self) -> int | None:
        """返回退出码；None 表示仍存活。"""
        return self.returncode

    def kill(self) -> None:
        """记录尽力终止调用。"""
        self.kill_calls += 1
        self.returncode = -9


def test_load_kernel32_rejects_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """F-SP02：非 Windows 平台不得加载真实 kernel32/创建 Job。"""
    monkeypatch.setattr(episode_process, "_is_windows", lambda: False)
    with pytest.raises(OSError, match="Windows"):
        episode_process._load_kernel32()


def test_load_kernel32_uses_win_dll_with_last_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """F-SP02：WinDLL 必须带 use_last_error=True，并标注 ctypes 契约。"""
    fake = _FakeKernel32()
    captured: dict[str, Any] = {}

    def fake_windll(name: str, **kwargs: object) -> _FakeKernel32:
        captured["name"] = name
        captured["kwargs"] = kwargs
        return fake

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(ctypes, "WinDLL", fake_windll, raising=False)
    loaded = episode_process._load_kernel32()
    assert loaded is fake
    assert captured["name"] == "kernel32"
    assert captured["kwargs"] == {"use_last_error": True}
    assert fake.TerminateJobObject.restype is wintypes.BOOL


def test_configure_kernel32_declares_ctypes_contract() -> None:
    """F-SP02：HANDLE/BOOL/DWORD 的 restype/argtypes 契约显式且准确。"""
    fake = _FakeKernel32()
    episode_process._configure_kernel32(fake)
    assert fake.CreateJobObjectW.restype is wintypes.HANDLE
    assert fake.CreateJobObjectW.argtypes == [
        ctypes.c_void_p,
        wintypes.LPCWSTR,
    ]
    assert fake.SetInformationJobObject.restype is wintypes.BOOL
    assert fake.SetInformationJobObject.argtypes == [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    assert fake.AssignProcessToJobObject.restype is wintypes.BOOL
    assert fake.AssignProcessToJobObject.argtypes == [
        wintypes.HANDLE,
        wintypes.HANDLE,
    ]
    assert fake.TerminateJobObject.restype is wintypes.BOOL
    assert fake.TerminateJobObject.argtypes == [
        wintypes.HANDLE,
        wintypes.UINT,
    ]
    assert fake.QueryInformationJobObject.restype is wintypes.BOOL
    assert fake.QueryInformationJobObject.argtypes == [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    assert fake.CloseHandle.restype is wintypes.BOOL
    assert fake.CloseHandle.argtypes == [wintypes.HANDLE]
    assert fake.OpenProcess.restype is wintypes.HANDLE
    assert fake.OpenProcess.argtypes == [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]


def test_windows_job_creation_failure_raises() -> None:
    """F-SP02：CreateJobObjectW 失败必须抛 OSError，且不 Close 无效句柄。

    MC-52：``_windows_error`` 把含 API 名的消息传给 ``ctypes.WinError``，
    因此已恢复 API 名断言；失败 API 仍由调用序列交叉验证。原生 Windows 上
    异常文本是否保留该消息属待 S8 原生验证项。
    """
    fake = _FakeKernel32(create_handle=0)
    with pytest.raises(OSError, match="CreateJobObjectW"):
        episode_process._WindowsJob(kernel32=fake)
    assert fake.calls == ["CreateJobObjectW"]
    assert fake.closed_handles == []


def test_windows_job_setinfo_failure_closes_handle() -> None:
    """F-SP02：SetInformationJobObject 失败要关闭已创建句柄并抛错。

    MC-52：已恢复 API 名断言；失败 API 同时由调用序列交叉验证。
    """
    fake = _FakeKernel32(set_info_ok=False)
    with pytest.raises(OSError, match="SetInformationJobObject"):
        episode_process._WindowsJob(kernel32=fake)
    # 调用序：CreateJobObjectW → SetInformationJobObject(失败) → CloseHandle。
    assert fake.calls[-2] == "SetInformationJobObject"
    assert fake.closed_handles == [fake.create_handle]
    assert fake.limit_flags == 0x2000  # KILL_ON_JOB_CLOSE


def test_windows_job_assign_failure_does_not_mark_assigned() -> None:
    """F-SP02：AssignProcessToJobObject 失败抛 OSError 且 assigned=False。

    MC-52：已恢复 API 名断言；失败 API 同时由调用序列交叉验证。
    """
    fake = _FakeKernel32(assign_ok=False)
    job = episode_process._WindowsJob(kernel32=fake)
    with pytest.raises(OSError, match="AssignProcessToJobObject"):
        job.assign(1234)
    # 调用序：OpenProcess → AssignProcessToJobObject(失败) → CloseHandle。
    assert fake.calls[-2] == "AssignProcessToJobObject"
    assert job.assigned is False
    # 失败时只关闭 OpenProcess 句柄；Job 仍有效，由调用方决定关闭。
    assert fake.closed_handles == [fake.open_process_handle]
    job.close()
    assert job.handle is None
    assert fake.closed_handles == [fake.open_process_handle, fake.create_handle]


def test_windows_error_factory_receives_code_and_api_name_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MC-52：``_windows_error`` 必须把错误码与含 API 名的消息一起交给工厂。

    基点缺陷：``ctypes.WinError`` 存在时只传 ``code``，原生 Windows 上异常
    文本变成不含 API 名的本地化 OS 消息，5 条既有 ``match="<API 名>"``
    断言只能退化为调用序列断言（少一层验证，MC-52）。修复后传
    ``factory(code, message)``：保留 winerror/错误码语义，同时让 API 名进入
    异常文本。本用例用注入替身证明参数透传（Linux 可复现，非原生验收）；
    原生 Windows 上 ``str(exc)`` 是否保留该消息属待 S8 原生验证项。
    """
    calls: list[tuple[int, str]] = []

    def fake_winerror(code: int, descr: str | None = None) -> OSError:
        """替身：记录 (code, message) 并返回带该消息的 OSError。"""
        assert descr is not None, "MC-52：工厂必须收到含 API 名的消息"
        calls.append((code, descr))
        return OSError(None, descr, None, code)

    monkeypatch.setattr(episode_process, "_windows_last_error_code", lambda: 87)
    monkeypatch.setattr(ctypes, "WinError", fake_winerror, raising=False)

    creation = _FakeKernel32(create_handle=0)
    with pytest.raises(OSError, match="CreateJobObjectW") as creation_error:
        episode_process._WindowsJob(kernel32=creation)
    assert calls, "WinError 工厂未收到 (code, message) 透传参数"
    assert calls[-1] == (87, "CreateJobObjectW 失败（Win32 错误码 87）")
    assert "Win32 错误码 87" in str(creation_error.value)
    assert creation.calls == ["CreateJobObjectW"]
    assert creation.closed_handles == []

    setinfo = _FakeKernel32(set_info_ok=False)
    with pytest.raises(OSError, match="SetInformationJobObject") as setinfo_error:
        episode_process._WindowsJob(kernel32=setinfo)
    assert calls, "WinError 工厂未收到 (code, message) 透传参数"
    assert calls[-1] == (87, "SetInformationJobObject 失败（Win32 错误码 87）")
    assert "Win32 错误码 87" in str(setinfo_error.value)
    assert setinfo.calls[-2] == "SetInformationJobObject"
    assert setinfo.closed_handles == [setinfo.create_handle]

    assign = _FakeKernel32(assign_ok=False)
    job = episode_process._WindowsJob(kernel32=assign)
    try:
        with pytest.raises(OSError, match="AssignProcessToJobObject") as assign_error:
            job.assign(1234)
        assert calls, "WinError 工厂未收到 (code, message) 透传参数"
        assert calls[-1] == (87, "AssignProcessToJobObject 失败（Win32 错误码 87）")
        assert "Win32 错误码 87" in str(assign_error.value)
        assert assign.calls[-2] == "AssignProcessToJobObject"
        assert job.assigned is False
        assert assign.closed_handles == [assign.open_process_handle]
    finally:
        job.close()
    assert assign.closed_handles == [assign.open_process_handle, assign.create_handle]


def test_windows_job_assign_success_and_close_idempotent() -> None:
    """F-SP02：绑定成功置 assigned；close 幂等且第二次不再 CloseHandle。"""
    fake = _FakeKernel32()
    job = episode_process._WindowsJob(kernel32=fake)
    assert job.assigned is False
    job.assign(4321)
    assert job.assigned is True
    assert fake.closed_handles == [fake.open_process_handle]
    job.close()
    assert job.handle is None
    assert job.assigned is False
    assert fake.closed_handles == [fake.open_process_handle, fake.create_handle]
    job.close()
    assert fake.closed_handles.count(fake.create_handle) == 1


def test_windows_job_assign_requires_process_terminate_access() -> None:
    """F-R2-SP01：OpenProcess 掩码必须含 PROCESS_TERMINATE（0x1101）。

    严格 fake kernel 只接受 ``access & 0x1101 == 0x1101``；旧实现的 0x1100
    会被拒并让 assign 抛错，因此本用例在修复前必然失败（红）。
    """
    assert episode_process._PROCESS_TERMINATE == 0x0001
    assert episode_process._PROCESS_SET_QUOTA == 0x0100
    assert episode_process._PROCESS_QUERY_LIMITED_INFORMATION == 0x1000
    fake = _FakeKernel32()
    job = episode_process._WindowsJob(kernel32=fake)
    job.assign(9876)
    assert fake.open_process_accesses == [0x1101]
    assert fake.rejected_accesses == []
    assert job.assigned is True
    job.close()


def test_fixture_fake_kernel32_rejects_access_mask_without_terminate() -> None:
    """MC-49：夹具自检——严格 fake kernel32 必须拒绝缺 PROCESS_TERMINATE 的掩码。

    本用例不验证产品行为，只证明 ``_FakeKernel32`` 这一测试夹具确实在
    强制执行 ``0x1101`` 访问掩码（否则“产品掩码必须含 PROCESS_TERMINATE”
    的正例会被宽松夹具假通过）。产品侧正例见
    ``test_windows_job_assign_requires_process_terminate_access``。
    """
    fake = _FakeKernel32()
    # 0x1100 = SET_QUOTA | QUERY_LIMITED_INFORMATION，缺 PROCESS_TERMINATE。
    assert fake.OpenProcess(0x1100, False, 1) == 0
    assert fake.rejected_accesses == [0x1100]
    # 补齐 PROCESS_TERMINATE 后才返回有效句柄。
    assert fake.OpenProcess(0x1101, False, 1) == fake.open_process_handle
    assert fake.open_process_accesses == [0x1100, 0x1101]


def test_windows_job_terminate_returns_bool() -> None:
    """F-SP02：TerminateJobObject 的 BOOL 返回值必须转成 bool 而非忽略。"""
    fake = _FakeKernel32(terminate_ok=False)
    job = episode_process._WindowsJob(kernel32=fake)
    job.assign(4321)
    assert job.terminate() is False
    fake.terminate_ok = True
    assert job.terminate() is True
    assert fake.terminated_handles == [fake.create_handle, fake.create_handle]
    job.close()
    assert job.terminate() is False


def test_windows_job_wait_empty_requires_assignment() -> None:
    """F-SP02：未绑定 Job 不得查询/宣称清空（Job 无进程时查询会假阳性）。"""
    fake = _FakeKernel32()
    job = episode_process._WindowsJob(kernel32=fake)
    assert job.wait_empty(0.05) is False
    assert "QueryInformationJobObject" not in fake.calls


def test_windows_job_wait_empty_confirms_zero_active_processes() -> None:
    """F-SP02：ActiveProcesses 归零是整树确认的第三要件。"""
    fake = _FakeKernel32(active_processes=0)
    job = episode_process._WindowsJob(kernel32=fake)
    job.assign(4321)
    assert job.wait_empty(0.05) is True
    assert fake.query_count == 1


def test_windows_job_wait_empty_timeout_is_conservative() -> None:
    """F-SP02：宽限内未清空一律返回 False（不宣布完成）。"""
    fake = _FakeKernel32(active_processes=1)
    job = episode_process._WindowsJob(kernel32=fake)
    job.assign(4321)
    started = time.monotonic()
    assert job.wait_empty(0.05) is False
    assert time.monotonic() - started >= 0.04
    assert fake.query_count >= 2


def test_windows_job_wait_empty_query_failures_are_conservative() -> None:
    """F-SP02：查询 API 失败/抛异常都按未确认处理。"""
    fake = _FakeKernel32(query_ok=False)
    job = episode_process._WindowsJob(kernel32=fake)
    job.assign(4321)
    assert job.wait_empty(0.01) is False

    fake_error = _FakeKernel32(
        query_exception=RuntimeError("注入：QueryInformationJobObject 异常")
    )
    job_error = episode_process._WindowsJob(kernel32=fake_error)
    job_error.assign(4321)
    assert job_error.wait_empty(0.01) is False


def test_terminate_windows_tree_without_job_is_unconfirmed() -> None:
    """F-SP02：job=None（创建/绑定失败）绝不得返回整树已完成。"""
    process = _FakeWindowsProcess()
    confirmed, reason = episode_process._terminate_windows_tree(process, None)
    assert confirmed is False
    assert reason is not None and "Job" in reason
    assert process.kill_calls == 1  # 只尽力终止本次 leader，不冒充整树确认


def test_terminate_windows_tree_requires_assigned_job() -> None:
    """F-SP02：未成功绑定的 Job 不能作为整树确认依据（避免空 Job 假阳性）。"""
    process = _FakeWindowsProcess()
    job = _FakeWindowsJob(assigned=False)
    confirmed, reason = episode_process._terminate_windows_tree(process, job)
    assert confirmed is False
    assert reason is not None and "assigned=False" in reason
    assert job.terminate_calls == 0
    assert job.wait_empty_timeouts == []
    assert process.kill_calls == 1


def test_terminate_windows_tree_terminate_failure_is_unconfirmed() -> None:
    """F-SP02：TerminateJobObject 失败→False，不做清空查询、不宣布完成。"""
    process = _FakeWindowsProcess()
    job = _FakeWindowsJob(terminate_ok=False)
    confirmed, reason = episode_process._terminate_windows_tree(process, job)
    assert confirmed is False
    assert reason is not None and "TerminateJobObject" in reason
    assert job.wait_empty_timeouts == []
    assert process.kill_calls == 1


def test_terminate_windows_tree_terminate_exception_is_unconfirmed() -> None:
    """F-SP02：terminate 抛异常→False（不再像旧实现那样 warning 后返回 True）。"""
    process = _FakeWindowsProcess()
    job = _FakeWindowsJob(terminate_error=OSError("注入：terminate 抛错"))
    confirmed, reason = episode_process._terminate_windows_tree(process, job)
    assert confirmed is False
    assert reason is not None and "TerminateJobObject" in reason
    assert process.kill_calls == 1


def test_terminate_windows_tree_uncleared_job_is_unconfirmed() -> None:
    """F-SP02：Job 内仍有活动进程→False（必须查询 ActiveProcesses 归零）。"""
    process = _FakeWindowsProcess()
    job = _FakeWindowsJob(empty=False)
    confirmed, reason = episode_process._terminate_windows_tree(process, job)
    assert confirmed is False
    assert reason is not None and "活动进程" in reason
    assert job.wait_empty_timeouts == [
        episode_process._WINDOWS_JOB_EMPTY_TIMEOUT_S
    ]


def test_terminate_windows_tree_success_confirms() -> None:
    """F-SP02：绑定+终止成功+清空确认三要件齐全才返回 True。"""
    process = _FakeWindowsProcess(returncode=0)
    job = _FakeWindowsJob()
    confirmed, reason = episode_process._terminate_windows_tree(process, job)
    assert confirmed is True
    assert reason is None
    assert job.terminate_calls == 1
    assert process.kill_calls == 0


def test_terminate_process_tree_compat_returns_windows_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-SP02：``_terminate_process_tree`` 兼容入口对 Windows 也返回确认结果。"""
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    process = _FakeWindowsProcess()
    assert episode_process._terminate_process_tree(process, job=None) is False
    job = _FakeWindowsJob()
    assert process.poll() is not None  # 上一分支已尽力终止 leader
    assert episode_process._terminate_process_tree(process, job=job) is True


def test_reap_started_process_windows_requires_job_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    """F-SP02：旧缺陷回归——leader 退出不得让 Windows 清理返回 (True, None)。"""
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    process = _FakeWindowsProcess(returncode=0)
    reaped, error = episode_process._reap_started_process(process, job=None)
    assert reaped is False
    assert error is not None and "Job" in error

    process2 = _FakeWindowsProcess(returncode=0)
    job = _FakeWindowsJob(empty=False)
    reaped2, error2 = episode_process._reap_started_process(process2, job=job)
    assert reaped2 is False
    assert error2 is not None and "活动进程" in error2


def test_registry_keeps_job_until_retry_confirms(monkeypatch: pytest.MonkeyPatch) -> None:
    """F-SP02：未确认不 close、保留进程+Job；重试确认后注销并关闭 Job。"""
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    registry = episode_process.ProcessRegistry()
    process = _FakeWindowsProcess(returncode=0)
    job = _FakeWindowsJob(empty=False)
    registry.register(process, pgid=None)
    registry.attach_job(process, job)

    registry.terminate_all()
    assert len(registry._processes) == 1
    assert job.close_calls == 0
    assert job.wait_empty_timeouts == [
        episode_process._WINDOWS_JOB_EMPTY_TIMEOUT_S
    ]

    job.empty = True
    registry.terminate_all()
    assert not registry._processes
    assert job.close_calls == 1


def _pid_probe_fake(**kwargs: Any) -> _FakeKernel32:
    """构造严格 pid 查询用的 fake kernel32（不校验产品 Job 的 access mask）。"""
    kwargs.setdefault("require_access_mask", None)
    return _FakeKernel32(**kwargs)


def test_windows_process_state_distinguishes_exited_alive_absent_and_unknown() -> None:
    """C-R1-03：按 pid 查询必须区分已终止/存活/不存在/权限或未知错误。

    旧助手把 ``OpenProcess`` 返回 NULL 一律当“已退出”，权限不足时会让测试
    假通过；本用例覆盖全部状态证据，并确认查询句柄恰好关闭一次。
    """
    exited = _pid_probe_fake(
        open_process_handle=0x2000, wait_result=_WAIT_OBJECT_0
    )
    assert (
        _windows_process_state(4242, exited, last_error=lambda: exited.last_error)
        == "exited"
    )
    assert exited.open_process_accesses == [_PID_PROBE_ACCESS]
    assert exited.calls == ["OpenProcess", "WaitForSingleObject", "CloseHandle"]
    assert exited.closed_handles == [0x2000]

    alive = _pid_probe_fake(
        open_process_handle=0x2000, wait_result=_WAIT_TIMEOUT
    )
    assert (
        _windows_process_state(4242, alive, last_error=lambda: alive.last_error)
        == "alive"
    )
    assert alive.closed_handles == [0x2000]

    absent = _pid_probe_fake(
        open_process_handle=0, open_process_error=_ERROR_INVALID_PARAMETER
    )
    assert (
        _windows_process_state(4242, absent, last_error=lambda: absent.last_error)
        == "absent"
    )
    assert absent.calls == ["OpenProcess"]
    assert absent.closed_handles == []

    not_found = _pid_probe_fake(
        open_process_handle=0, open_process_error=_ERROR_NOT_FOUND
    )
    assert (
        _windows_process_state(
            4242, not_found, last_error=lambda: not_found.last_error
        )
        == "absent"
    )

    denied = _pid_probe_fake(open_process_handle=0, open_process_error=5)
    assert (
        _windows_process_state(4242, denied, last_error=lambda: denied.last_error)
        == "unknown:open=5"
    )

    unknown = _pid_probe_fake(open_process_handle=0, open_process_error=42)
    assert (
        _windows_process_state(4242, unknown, last_error=lambda: unknown.last_error)
        == "unknown:open=42"
    )

    wait_failed = _pid_probe_fake(
        open_process_handle=0x2000, wait_result=_WAIT_FAILED
    )
    assert _windows_process_state(
        4242, wait_failed, last_error=lambda: wait_failed.last_error
    ) == f"unknown:wait={_WAIT_FAILED}"
    assert wait_failed.closed_handles == [0x2000]


def test_wait_pid_gone_windows_accepts_exited_or_absent_only() -> None:
    """C-R1-03：只有明确已终止/不存在才放行；权限不足立即失败、不静默通过。"""
    exited = _pid_probe_fake(
        open_process_handle=0x2000, wait_result=_WAIT_OBJECT_0
    )
    _wait_pid_gone_windows(
        4242, timeout_s=1.0, kernel32=exited,
        last_error=lambda: exited.last_error,
    )

    absent = _pid_probe_fake(
        open_process_handle=0, open_process_error=_ERROR_INVALID_PARAMETER
    )
    _wait_pid_gone_windows(
        4242, timeout_s=1.0, kernel32=absent,
        last_error=lambda: absent.last_error,
    )

    denied = _pid_probe_fake(open_process_handle=0, open_process_error=5)
    started = time.monotonic()
    with pytest.raises(AssertionError, match="无法证明进程"):
        _wait_pid_gone_windows(
            4242, timeout_s=10.0, kernel32=denied,
            last_error=lambda: denied.last_error,
        )
    # 立即失败：不得等满 10s 超时，更不得把查询失败当已退出。
    assert time.monotonic() - started < 2.0

    unknown = _pid_probe_fake(open_process_handle=0, open_process_error=42)
    with pytest.raises(AssertionError, match="unknown:open=42"):
        _wait_pid_gone_windows(
            4242, timeout_s=10.0, kernel32=unknown,
            last_error=lambda: unknown.last_error,
        )


def test_wait_pid_gone_windows_alive_times_out_and_closes_handles() -> None:
    """C-R1-03：仍存活必须有界等待后失败；每轮查询句柄都关闭（无泄漏）。"""
    alive = _pid_probe_fake(
        open_process_handle=0x2000, wait_result=_WAIT_TIMEOUT
    )
    with pytest.raises(AssertionError, match="等待条件超时"):
        _wait_pid_gone_windows(
            4242, timeout_s=0.1, kernel32=alive,
            last_error=lambda: alive.last_error,
        )
    assert alive.wait_handles
    assert len(alive.closed_handles) == len(alive.wait_handles)
    assert all(handle == 0x2000 for handle in alive.closed_handles)


def test_wait_pid_gone_dispatches_to_strict_windows_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C-R1-03：Windows 平台分支走严格查询——权限失败不得假通过（红转绿证明）。"""
    denied = _pid_probe_fake(open_process_handle=0, open_process_error=5)
    monkeypatch.setattr(episode_process, "_load_kernel32", lambda: denied)
    # 旧实现会把 OpenProcess 返回 NULL 当“已退出”而直接通过；修复后必须失败。
    # MC-56：显式传 platform="nt"，不篡改全局 os.name。
    with pytest.raises(AssertionError):
        _wait_pid_gone(4242, timeout_s=10.0, platform="nt")


def test_assign_windows_job_closes_partial_job_on_assign_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-SP02：Popen 后 assign 抛 OSError 时关闭半成品 Job 再抛出。"""
    fake = _FakeKernel32(assign_ok=False)
    real_class = episode_process._WindowsJob
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process,
        "_WindowsJob",
        lambda: real_class(kernel32=fake),
    )
    with pytest.raises(OSError, match="AssignProcessToJobObject"):
        episode_process._assign_windows_job(SimpleNamespace(pid=1234))
    # MC-52：API 名断言已恢复；调用序列仍交叉验证失败 API 归属。
    assert fake.calls.count("AssignProcessToJobObject") == 1
    # 先关 OpenProcess 句柄（assign 内），再关半成品 Job（helper 内）。
    assert fake.closed_handles == [fake.open_process_handle, fake.create_handle]


def test_assign_windows_job_propagates_creation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """F-SP02：Job 创建失败原样抛出，不留下可误用的空 Job。"""
    fake = _FakeKernel32(create_handle=0)
    real_class = episode_process._WindowsJob
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process,
        "_WindowsJob",
        lambda: real_class(kernel32=fake),
    )
    with pytest.raises(OSError, match="CreateJobObjectW"):
        episode_process._assign_windows_job(SimpleNamespace(pid=1234))
    # MC-52：API 名断言已恢复；调用序列仍交叉验证失败 API 归属。
    assert fake.calls[-1] == "CreateJobObjectW"
    assert fake.closed_handles == []


def test_windows_requires_registry_before_creating_any_process_or_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R2-SP02/ST01：Windows 缺 registry 必须在任何副作用之前抛 ValueError。

    合同要求：Windows 上 Job 句柄必须有持久 owner（registry）才能支持清理
    未确认时的重试；缺失时不得创建子进程、stdout/stderr 目录、process.json
    或 Job Object。用禁止型 fake 证明 Popen/Job 从未被调用。
    """
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    popen_calls: list[object] = []
    job_calls: list[object] = []

    def forbidden_popen(*args: object, **kwargs: object) -> object:
        popen_calls.append((args, kwargs))
        raise AssertionError("缺少 registry 时不得启动子进程")

    def forbidden_job(*args: object, **kwargs: object) -> object:
        job_calls.append((args, kwargs))
        raise AssertionError("缺少 registry 时不得创建 Job Object")

    monkeypatch.setattr(episode_process.subprocess, "Popen", forbidden_popen)
    monkeypatch.setattr(episode_process, "_WindowsJob", forbidden_job)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    stdout_path = tmp_path / "artifacts" / "stdout.log"
    stderr_path = tmp_path / "artifacts" / "stderr.log"
    with pytest.raises(ValueError, match="ProcessRegistry"):
        episode_process.run_episode_subprocess(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_s=1.0,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            registry=None,
            attempt_dir=attempt_dir,
        )
    assert popen_calls == []
    assert job_calls == []
    assert not stdout_path.parent.exists()
    assert not (attempt_dir / "process.json").exists()


def test_windows_launch_gate_command_requires_sys_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MC-46：缺 ``sys.executable`` 时闸门命令助手必须直接抛 OSError。

    嵌入式解释器等环境下 ``sys.executable`` 为空；此时不得退化为“直接启动
    目标命令”（否则启动→绑定窗口内的后代可逃逸 Job）。用例直接调用内部
    助手，断言错误文案点明原因。
    """
    monkeypatch.setattr(sys, "executable", "")
    with pytest.raises(OSError, match="缺少 sys.executable"):
        episode_process._windows_launch_gate_command(["print('x')"])


def test_windows_missing_sys_executable_returns_failed_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-46：公开入口把缺 ``sys.executable`` 转成失败 ProcessOutcome。

    合同（不改产品运行行为）：``run_episode_subprocess`` 返回
    ``exit_code=None`` 的失败结果，错误前缀“启动子进程失败：缺少
    sys.executable”，且**没有启动任何子进程**（禁止型 Popen 替身证明）。
    """
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(sys, "executable", "")
    popen_calls: list[object] = []

    def forbidden_popen(*args: object, **kwargs: object) -> object:
        popen_calls.append((args, kwargs))
        raise AssertionError("缺 sys.executable 时不得启动子进程")

    monkeypatch.setattr(episode_process.subprocess, "Popen", forbidden_popen)
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    registry = episode_process.ProcessRegistry()
    outcome = episode_process.run_episode_subprocess(
        ["python", "-c", "pass"],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_s=1.0,
        stdout_path=tmp_path / "artifacts" / "stdout.log",
        stderr_path=tmp_path / "artifacts" / "stderr.log",
        registry=registry,
        attempt_dir=attempt_dir,
    )
    assert isinstance(outcome, episode_process.ProcessOutcome)
    assert outcome.exit_code is None
    assert outcome.timed_out is False
    assert outcome.interrupted is False
    assert outcome.error is not None
    assert outcome.error.startswith("启动子进程失败：缺少 sys.executable")
    assert popen_calls == []


@_POSIX_ONLY
def test_posix_registry_none_remains_supported(tmp_path: Path) -> None:
    """F-R2-SP02：POSIX 仍允许 registry=None（保持既有行为，不回归）。"""
    worker = tmp_path / "worker.py"
    worker.write_text(_QUICK_EXIT_SOURCE, encoding="utf-8")
    outcome, attempt_dir = _run_worker(tmp_path, worker, timeout_s=30.0)
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.error is None
    assert outcome.exit_code == 0
    assert record is not None
    assert record["state"] == "finished"
    assert "cleanup_error" not in record


def test_windows_simulated_normal_exit_confirms_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：确认成功→finished+注销+关闭 Job。"""
    worker = tmp_path / "worker.py"
    worker.write_text(_QUICK_EXIT_SOURCE, encoding="utf-8")
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, int] = {}

    def fake_assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        observed["pid"] = process.pid
        return job

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", fake_assign)
    outcome, attempt_dir = _run_worker(
        tmp_path, worker, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.error is None
    assert outcome.exit_code == 0
    assert record is not None
    assert record["pid"] == observed["pid"]
    _assert_success_record_schema(record)
    assert job.terminate_calls == 1
    assert job.close_calls == 1
    assert not registry._processes
    _wait_pid_gone(record["pid"])


@_POSIX_ONLY
def test_windows_simulated_cancel_confirms_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02/F-R2-SP03（平台分支注入）：放行后取消→整树确认→finished+释放。

    用真实 ``sys.executable -c`` worker 写 pid 后长睡，fake Job 的 terminate
    钩子按 pid 杀掉 worker（模拟 TerminateJobObject 的整树终止）；只有在
    worker 真正启动（pid 文件出现）后才触发取消，保证这是“已放行后取消”。
    """
    pid_path = tmp_path / "worker_pid"
    command = [
        sys.executable,
        "-c",
        _PID_SLEEP_WORKER_SOURCE,
        str(pid_path),
        "60.0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob(terminate_hook=lambda: _kill_pid_file(pid_path))
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )

    def _cancel_after_worker_starts() -> None:
        try:
            _wait_file(pid_path, timeout_s=20.0)
        except AssertionError:
            return
        registry.cancel()

    canceller = threading.Thread(
        target=_cancel_after_worker_starts, daemon=True
    )
    canceller.start()
    try:
        outcome, attempt_dir, _ = _run_command(
            tmp_path, command, timeout_s=60.0, registry=registry
        )
    finally:
        canceller.join(timeout=5.0)
        # 兜底：测试失败时只杀本测试记录的 worker（fake Windows 分支没有
        # 独立进程组，绝不能 killpg）。
        _kill_pid_file(pid_path)
    record = episode_process.read_process_record(attempt_dir)
    worker_pid = _read_int(pid_path)
    assert outcome.interrupted is True
    assert outcome.error == "interrupted"
    assert record is not None
    assert record["state"] == "finished"
    assert record["interrupted"] is True
    assert "cleanup_error" not in record
    assert job.close_calls == 1
    assert not registry._processes
    _assert_gone([record["pid"], worker_pid])


@_POSIX_ONLY
def test_windows_simulated_timeout_confirms_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02/F-R2-SP03（平台分支注入）：放行后 timeout→整树确认→释放。"""
    pid_path = tmp_path / "worker_pid"
    command = [
        sys.executable,
        "-c",
        _PID_SLEEP_WORKER_SOURCE,
        str(pid_path),
        "60.0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob(
        terminate_hook=lambda: _wait_pid_file_then_kill(pid_path)
    )
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )
    try:
        outcome, attempt_dir, _ = _run_command(
            tmp_path, command, timeout_s=0.5, registry=registry
        )
    finally:
        _kill_pid_file(pid_path)
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.timed_out is True
    assert outcome.error is not None and "timeout after" in outcome.error
    assert record is not None
    assert record["state"] == "finished"
    assert record["timed_out"] is True
    assert "cleanup_error" not in record
    assert job.close_calls == 1
    assert not registry._processes
    _assert_gone([record["pid"], _read_int(pid_path)])


def test_windows_simulated_keyboard_interrupt_confirms_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：KeyboardInterrupt 路径确认后写 finished 并释放。

    用假 Popen 在首次 wait 时抛 KeyboardInterrupt，验证清理一旦确认仍会
    写终态、注销注册、关闭 Job，然后重新抛出中断。假进程提供 stdin 写端，
    使启动闸门的 GO 放行路径可被走通。
    """
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    process = _InterruptOnFirstWaitProcess()
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda proc: job
    )
    monkeypatch.setattr(
        episode_process.subprocess, "Popen", lambda *args, **kwargs: process
    )
    with pytest.raises(KeyboardInterrupt):
        episode_process.run_episode_subprocess(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_s=5.0,
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            registry=registry,
            attempt_dir=attempt_dir,
        )
    record = episode_process.read_process_record(attempt_dir)
    assert record is not None
    assert record["state"] == "finished"
    assert record["interrupted"] is True
    assert "cleanup_error" not in record
    assert job.close_calls == 1
    assert not registry._processes


def test_windows_simulated_assign_failure_cleans_unreleased_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02/F-R2-SP03：绑定失败（未放行）→目标未执行+闸门回收+不泄漏。

    未放行阶段没有后代可逃逸：关闭 stdin（EOF）后闸门以 125 退出，leader
    回收即可作为整树确认，不得因 job=None 而把清理误判为未确认。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    observed: dict[str, int] = {}

    def failing_assign(process: subprocess.Popen[bytes]) -> None:
        observed["pid"] = process.pid
        assert not marker.exists()
        assert not trace.exists()
        raise OSError("注入：AssignProcessToJobObject 失败")

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", failing_assign
    )
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert not marker.exists()
    assert not trace.exists()
    assert outcome.error is not None
    assert "启动后设置失败" in outcome.error
    assert "进程清理未确认" not in outcome.error
    assert record is not None
    assert record["state"] == "finished"
    assert record["pid"] == observed["pid"]
    assert "cleanup_error" not in record
    assert not registry._processes
    _wait_pid_gone(record["pid"])


@_POSIX_ONLY
def test_windows_simulated_unconfirmed_cleanup_keeps_job_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：未确认不关 Job；重试确认后注销+关闭句柄。"""
    pid_path = tmp_path / "worker_pid"
    command = [
        sys.executable,
        "-c",
        _PID_SLEEP_WORKER_SOURCE,
        str(pid_path),
        "60.0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob(
        empty=False,
        terminate_hook=lambda: _wait_pid_file_then_kill(pid_path),
    )
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )
    try:
        outcome, attempt_dir, _ = _run_command(
            tmp_path, command, timeout_s=0.5, registry=registry
        )
    finally:
        _kill_pid_file(pid_path)
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.timed_out is True
    assert outcome.error is not None and "进程清理未确认" in outcome.error
    assert record is not None
    assert record["state"] == "running"
    assert record["cleanup_error"]
    assert len(registry._processes) == 1
    # 未确认时外层 finally 绝不能关闭唯一可重试的 Job 句柄。
    assert job.close_calls == 0
    # leader（闸门）必须已被兜底终止，不能因为未确认而留下存活 leader。
    _wait_until(lambda: _pid_gone(record["pid"]), timeout_s=10.0)
    # 模拟 Job 已清空后协调器重试 terminate_all：确认→注销+关闭。
    job.empty = True
    registry.terminate_all()
    assert not registry._processes
    assert job.close_calls == 1


def test_windows_launch_gate_blocks_target_until_job_assigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-22/F-R2-SP03：GO 必须晚于 register→assign→attach 全部完成。

    在**真实产品放行点** ``_release_windows_launch_gate`` 上装事件探针（探针
    仍调用真实实现）：任何“GO 早发”实现（提前到 assign 前/attach 前）都会让
    ``go`` 事件提前出现，或绕过该函数直接写 stdin 而缺少 ``go`` 事件，测试
    因此变红。assign/attach 内另设 0.5s 有界负向观察窗口，尽早暴露“目标已
    执行”；固定 sleep 只是有界抽样，顺序仍以事件序列做确定性断言。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "7",
    ]
    attempt_dir = tmp_path / "attempt-0001"
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    events: list[str] = []
    observed: dict[str, Any] = {}
    real_release = episode_process._release_windows_launch_gate
    original_register = registry.register
    original_attach = registry.attach_job

    def release_spy(process: subprocess.Popen[bytes]) -> None:
        """记录真实产品 GO 写入点；仍调用真实实现（真正放行目标）。"""
        events.append("go")
        observed["release_pid"] = process.pid
        real_release(process)

    def register_spy(
        process: subprocess.Popen[bytes], *, pgid: int | None = None
    ) -> None:
        """登记阶段：GO 之前，真实目标不得执行。"""
        events.append("register")
        assert not trace.exists()
        assert not marker.exists()
        original_register(process, pgid=pgid)

    def watching_assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """Job 绑定阶段：GO 之前，真实目标不得执行。"""
        events.append("assign")
        observed["gate_pid"] = process.pid
        assert process.poll() is None
        _assert_target_not_started(marker, trace)
        return job

    def attach_spy(
        process: subprocess.Popen[bytes],
        attached_job: episode_process._WindowsJob,
    ) -> None:
        """Job 登记阶段：GO 之前，闸门 stdin 仍打开、记录仍为 running。"""
        events.append("attach")
        assert process.stdin is not None
        assert process.stdin.closed is False
        running_record = episode_process.read_process_record(attempt_dir)
        assert running_record is not None
        assert running_record["state"] == "running"
        _assert_target_not_started(marker, trace)
        original_attach(process, attached_job)

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", watching_assign)
    monkeypatch.setattr(
        episode_process, "_release_windows_launch_gate", release_spy
    )
    monkeypatch.setattr(registry, "register", register_spy)
    monkeypatch.setattr(registry, "attach_job", attach_spy)
    outcome, run_attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(run_attempt_dir)
    # 确定性顺序断言：GO 必须最后；早发或绕过产品放行点都会破坏该序列。
    assert events == ["register", "assign", "attach", "go"]
    assert observed["gate_pid"] == observed["release_pid"]
    assert trace.exists()
    assert marker.exists()
    assert outcome.exit_code == 7
    assert outcome.error is not None and "退出码 7" in outcome.error
    assert record is not None
    _assert_success_record_schema(record)
    assert record["pid"] == observed["gate_pid"]
    assert job.close_calls == 1
    assert not registry._processes
    _wait_pid_gone(record["pid"])


def test_windows_launch_gate_releases_after_attach_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-22/F-R2-SP03：GO 严格在 register→assign→attach 之后（真实产品路径）。

    与上一用例互补：目标退出码 0，重点验证 attach 完成时记录仍为 running、
    闸门 stdin 未关闭，且放行后真实目标执行并写 finished 终态。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    attempt_dir = tmp_path / "attempt-0001"
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    events: list[str] = []
    real_release = episode_process._release_windows_launch_gate
    original_register = registry.register
    original_attach = registry.attach_job

    def release_spy(process: subprocess.Popen[bytes]) -> None:
        """记录真实产品 GO 写入点；仍调用真实实现。"""
        events.append("go")
        real_release(process)

    def register_spy(
        process: subprocess.Popen[bytes], *, pgid: int | None = None
    ) -> None:
        """登记阶段：目标必须在 GO 之前保持未执行。"""
        events.append("register")
        assert not trace.exists()
        assert not marker.exists()
        original_register(process, pgid=pgid)

    def assign_spy(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """Job 绑定阶段：目标仍不得执行。"""
        events.append("assign")
        assert process.poll() is None
        _assert_target_not_started(marker, trace)
        return job

    def attach_spy(
        process: subprocess.Popen[bytes],
        attached_job: episode_process._WindowsJob,
    ) -> None:
        """登记 Job 所有权阶段：GO 之前，记录 running 且 stdin 未关。"""
        events.append("attach")
        assert process.stdin is not None
        assert process.stdin.closed is False
        running_record = episode_process.read_process_record(attempt_dir)
        assert running_record is not None
        assert running_record["state"] == "running"
        _assert_target_not_started(marker, trace)
        original_attach(process, attached_job)

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", assign_spy)
    monkeypatch.setattr(
        episode_process, "_release_windows_launch_gate", release_spy
    )
    monkeypatch.setattr(registry, "register", register_spy)
    monkeypatch.setattr(registry, "attach_job", attach_spy)
    outcome, run_attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(run_attempt_dir)
    assert events == ["register", "assign", "attach", "go"]
    assert trace.exists()
    assert marker.exists()
    assert outcome.error is None
    assert outcome.exit_code == 0
    assert record is not None
    _assert_success_record_schema(record)
    assert job.close_calls == 1
    assert not registry._processes
    _wait_pid_gone(record["pid"])


def test_windows_launch_gate_eof_before_go_starts_nothing(
    tmp_path: Path,
) -> None:
    """F-R2-SP03：父进程不写 GO 直接 EOF→闸门以 125 退出且绝不启动目标。"""
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    gate_command = episode_process._windows_launch_gate_command(command)
    assert gate_command[1:4] == ["-I", "-S", "-c"]
    assert gate_command[5:] == command
    process = subprocess.Popen(
        gate_command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert process.stdin is not None
        # 不写 GO，直接关闭 stdin 模拟父进程死亡/取消/绑定失败。
        process.stdin.close()
        assert process.wait(timeout=30.0) == (
            episode_process._WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE
        )
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10.0)
    assert process.stdout is not None
    assert process.stderr is not None
    assert process.stdout.read() == b""
    assert process.stderr.read() == b""
    assert not trace.exists()
    assert not marker.exists()


def test_windows_launch_gate_go_starts_target_and_passes_exit_code(
    tmp_path: Path,
) -> None:
    """F-R2-SP03：收到 GO 后闸门启动真实目标并透传其退出码。"""
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "7",
    ]
    gate_command = episode_process._windows_launch_gate_command(command)
    process = subprocess.Popen(
        gate_command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert process.stdin is not None
        process.stdin.write(episode_process._WINDOWS_LAUNCH_GATE_GO)
        process.stdin.flush()
        process.stdin.close()
        assert process.wait(timeout=60.0) == 7
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10.0)
    assert process.stdout is not None
    assert process.stderr is not None
    assert process.stdout.read() == b""
    assert process.stderr.read() == b""
    assert trace.exists()
    assert marker.exists()


def test_windows_real_assign_helper_closes_half_built_job_without_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R2-SP01/F-R2-SP03：真实 _assign_windows_job 绑定失败→关半成品 Job。

    严格 fake kernel 校验 access mask 必须为 0x1101；``assign_ok=False``
    让 AssignProcessToJobObject 返回 0，``_assign_windows_job`` 关闭半成品
    Job 后抛出；编排层按“未放行”清理闸门，真实目标不得执行。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    fake = _FakeKernel32(assign_ok=False)
    real_job_class = episode_process._WindowsJob

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process,
        "_WindowsJob",
        lambda: real_job_class(kernel32=fake),
    )
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert not trace.exists()
    assert not marker.exists()
    assert fake.open_process_accesses == [0x1101]
    assert fake.rejected_accesses == []
    assert fake.closed_handles == [
        fake.open_process_handle,
        fake.create_handle,
    ]
    assert outcome.error is not None
    assert "启动后设置失败" in outcome.error
    assert "进程清理未确认" not in outcome.error
    assert record is not None
    assert record["state"] == "finished"
    assert not registry._processes
    _wait_pid_gone(record["pid"])


def test_windows_registry_register_failure_creates_no_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R2-SP02：registry.register 失败→不创建 Job、目标不执行、无泄漏。"""
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]

    class _FailingRegistry(episode_process.ProcessRegistry):
        """register 即失败的注册表（模拟登记阶段设置失败）。"""

        def register(
            self,
            process: subprocess.Popen[bytes],
            *,
            pgid: int | None = None,
        ) -> None:
            raise OSError("注入：registry.register 失败")

    registry = _FailingRegistry()
    job_calls: list[object] = []

    def forbidden_job(*args: object, **kwargs: object) -> object:
        job_calls.append((args, kwargs))
        raise AssertionError("register 失败时不得创建 Job Object")

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_WindowsJob", forbidden_job)
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert job_calls == []
    assert not trace.exists()
    assert not marker.exists()
    assert outcome.error is not None
    assert "启动后设置失败" in outcome.error
    assert "进程清理未确认" not in outcome.error
    assert record is not None
    assert record["state"] == "finished"
    assert not registry._processes
    _wait_pid_gone(record["pid"])


@_POSIX_ONLY
def test_windows_cancel_after_release_kills_target_and_confirms_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R2-SP03：已放行后取消→真实目标已被杀掉、整树确认、registry 清理。"""
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    pid_path = tmp_path / "worker_pid"
    command = [
        sys.executable,
        "-c",
        _MARKER_SLEEP_WORKER_SOURCE,
        str(marker),
        str(pid_path),
        "60.0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob(terminate_hook=lambda: _kill_pid_file(pid_path))
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )

    def _cancel_after_target_started() -> None:
        try:
            _wait_file(pid_path, timeout_s=20.0)
        except AssertionError:
            return
        registry.cancel()

    canceller = threading.Thread(
        target=_cancel_after_target_started, daemon=True
    )
    canceller.start()
    try:
        outcome, attempt_dir, _ = _run_command(
            tmp_path, command, timeout_s=60.0, registry=registry
        )
    finally:
        canceller.join(timeout=5.0)
        _kill_pid_file(pid_path)
    record = episode_process.read_process_record(attempt_dir)
    # marker 存在证明目标确实在放行之后执行过，随后被整树终止。
    assert trace.exists()
    assert marker.exists()
    assert outcome.interrupted is True
    assert outcome.error == "interrupted"
    assert record is not None
    assert record["state"] == "finished"
    assert record["interrupted"] is True
    assert "cleanup_error" not in record
    assert job.terminate_calls == 1
    assert job.close_calls == 1
    assert not registry._processes
    _assert_gone([record["pid"], _read_int(pid_path)])


@_POSIX_ONLY
def test_windows_normal_exit_confirms_descendant_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R2-SP03：leader 正常退出后仍以后代清理确认整树（真实父子进程）。

    worker 派生一个真实孙进程后立即 exit 0；leader（闸门）随之退出。编排层
    必须调用 Job 整树确认（fake Job 的 terminate 钩子杀掉孙进程模拟
    TerminateJobObject），确认成功才写 finished/注销/关闭 Job。
    """
    child_pid_path = tmp_path / "grandchild_pid"
    command = [
        sys.executable,
        "-c",
        _DESCENDANT_EXIT_WORKER_SOURCE,
        str(child_pid_path),
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob(
        terminate_hook=lambda: _wait_pid_file_then_kill(child_pid_path)
    )
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )
    try:
        outcome, attempt_dir, _ = _run_command(
            tmp_path, command, timeout_s=60.0, registry=registry
        )
    finally:
        _kill_pid_file(child_pid_path)
    record = episode_process.read_process_record(attempt_dir)
    child_pid = _read_int(child_pid_path)
    assert outcome.error is None
    assert outcome.exit_code == 0
    assert record is not None
    assert record["state"] == "finished"
    assert "cleanup_error" not in record
    assert job.terminate_calls == 1
    assert job.close_calls == 1
    assert not registry._processes
    _assert_gone([record["pid"], child_pid])


# ---------------------------------------------------------------------------
# F-R3-SP01/ST01：GO 之前取消绝不写放行字节、绝不启动真实 worker
# ---------------------------------------------------------------------------

#: GO 之前置位取消的三个确定性时点：调用前 / Job 绑定期间 / registry 登记期间。
_CANCEL_BEFORE_GO_POINTS = ("pre_call", "during_bind", "during_register")


def _run_cancel_before_go_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cancel_point: str,
) -> SimpleNamespace:
    """在指定时点置位取消，执行一次真实启动闸门的 Windows 分支。

    使用真实 ``python -I -S -c`` 启动闸门 + 只写 marker 的极小 worker；
    ``_release_windows_launch_gate`` 替换为“记录调用次数后调用真实实现”的
    探针：修复前会被调用并真实发送 GO（真实 worker 执行），修复后必须 0 次。
    取消通过真实 ``registry.cancel()`` 置位（未显式传 cancel_event）。

    Args:
        tmp_path: 本测试独占目录。
        monkeypatch: pytest 注入点。
        cancel_point: ``pre_call`` / ``during_bind`` / ``during_register``。

    Returns:
        含 ``outcome``、``record``、``registry``、``job``、``marker``、
        ``trace``、``gate_pid``、``release_calls`` 的命名空间。
    """
    assert cancel_point in _CANCEL_BEFORE_GO_POINTS
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, Any] = {"gate_pid": None, "release_calls": 0}
    real_release = episode_process._release_windows_launch_gate

    def release_spy(process: subprocess.Popen[bytes]) -> None:
        """记录放行尝试；修复前会真实写 GO，修复后不应被调用。"""
        observed["release_calls"] += 1
        real_release(process)

    def assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """记录闸门真实 pid；绑定期间时点在此置位取消。"""
        observed["gate_pid"] = process.pid
        # 进入绑定时真实目标必须尚未执行（GO 未写），闸门仍在阻塞读。
        assert process.poll() is None
        assert not trace.exists()
        assert not marker.exists()
        if cancel_point == "during_bind":
            registry.cancel()
        return job

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", assign)
    monkeypatch.setattr(
        episode_process, "_release_windows_launch_gate", release_spy
    )
    if cancel_point == "during_register":
        original_register = registry.register

        def register_then_cancel(
            process: subprocess.Popen[bytes], *, pgid: int | None = None
        ) -> None:
            """登记完成后立即置位取消（仍在 GO 之前）。"""
            original_register(process, pgid=pgid)
            registry.cancel()

        monkeypatch.setattr(registry, "register", register_then_cancel)
    if cancel_point == "pre_call":
        registry.cancel()
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    return SimpleNamespace(
        outcome=outcome,
        record=record,
        registry=registry,
        job=job,
        marker=marker,
        trace=trace,
        gate_pid=observed["gate_pid"],
        release_calls=observed["release_calls"],
    )


def _assert_cancel_before_go_confirmed(case: SimpleNamespace) -> None:
    """断言 GO 前取消未放行真实 worker，且清理确认时写主动取消终态。"""
    worker_started = case.marker.exists()
    # 单条聚合断言让红证据一次展示“已写 GO + worker 已执行”两个事实。
    assert case.release_calls == 0 and not worker_started, (
        "GO 前取消必须不放行："
        f"release_calls={case.release_calls}，worker_started={worker_started}"
    )
    assert not case.trace.exists()
    assert case.outcome.interrupted is True
    assert case.outcome.error == "interrupted"
    record = case.record
    assert record is not None
    assert record["state"] == "finished"
    assert record["interrupted"] is True
    # 取消不得被伪装成“启动后设置失败”的 setup error。
    assert record["error"] == "interrupted"
    assert "启动后设置失败" not in (record["error"] or "")
    assert "cleanup_error" not in record
    # PID 为闸门真实 pid；未放行闸门按 EOF 以 125 退出（证明没有收到 GO）。
    assert record["pid"] == case.gate_pid
    assert (
        record["exit_code"]
        == episode_process._WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE
    )
    # 未放行路径不依赖 Job 确认（terminate 0 次），确认清理后仍关闭句柄。
    assert case.job.terminate_calls == 0
    assert case.job.close_calls == 1
    assert not case.registry._processes
    _wait_pid_gone(record["pid"])


def test_windows_cancel_before_go_pre_call_never_releases_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R3-SP01/ST01：调用前已取消→不写 GO、真实 worker 不执行、主动取消。"""
    case = _run_cancel_before_go_case(
        tmp_path, monkeypatch, cancel_point="pre_call"
    )
    _assert_cancel_before_go_confirmed(case)


def test_windows_cancel_during_bind_never_releases_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R3-SP01/ST01：绑定期间取消→同一调用内 GO 前检查生效、不放行。"""
    case = _run_cancel_before_go_case(
        tmp_path, monkeypatch, cancel_point="during_bind"
    )
    _assert_cancel_before_go_confirmed(case)


def test_windows_cancel_during_register_never_releases_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R3-SP01/ST01：registry.register 完成后取消→GO 前检查生效、不放行。"""
    case = _run_cancel_before_go_case(
        tmp_path, monkeypatch, cancel_point="during_register"
    )
    _assert_cancel_before_go_confirmed(case)


def test_windows_cancel_before_go_unconfirmed_cleanup_keeps_registry_and_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-R3-SP01/ST01：未放行回收未确认→保留 registry 与 Job（不误关）。

    注入 ``_abort_unreleased_launch_gate`` 返回未确认：终态必须是
    ``state="running"`` + ``cleanup_error``，registry 保留可重试身份，Job
    句柄不关闭；随后 ``terminate_all`` 确认后才注销并只关闭一次。

    与 ``_assert_success_record_schema`` 互补：产品**仅**在清理未确认
    （``cleanup_confirmed=False``）时写 ``cleanup_error`` key，成功记录必须
    没有该 key；因此“成功记录无 key”才是真实 schema，不能写成取值为空。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, Any] = {"gate_pid": None, "release_calls": 0}
    real_release = episode_process._release_windows_launch_gate

    def release_spy(process: subprocess.Popen[bytes]) -> None:
        """记录放行尝试；修复后不应被调用。"""
        observed["release_calls"] += 1
        real_release(process)

    def assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """记录闸门真实 pid 并返回假 Job。"""
        observed["gate_pid"] = process.pid
        return job

    def unconfirmed_abort(
        process: subprocess.Popen[bytes],
    ) -> tuple[bool, str | None]:
        """模拟未放行闸门未能回收（不等待进程）。"""
        return False, "注入：闸门回收未确认"

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", assign)
    monkeypatch.setattr(
        episode_process, "_release_windows_launch_gate", release_spy
    )
    monkeypatch.setattr(
        episode_process, "_abort_unreleased_launch_gate", unconfirmed_abort
    )
    registry.cancel()
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    try:
        assert observed["release_calls"] == 0, (
            f"GO 前取消仍写 GO：release_calls={observed['release_calls']}"
        )
        assert not trace.exists()
        assert not marker.exists()
        assert outcome.interrupted is True
        assert outcome.error is not None
        assert outcome.error.startswith("interrupted")
        assert "进程清理未确认" in outcome.error
        assert record is not None
        assert record["state"] == "running"
        assert record["interrupted"] is True
        assert record["cleanup_error"]
        assert "启动后设置失败" not in (record["cleanup_error"] or "")
        assert len(registry._processes) == 1
        # 未确认时绝不能关闭唯一可重试的 Job 句柄。
        assert job.close_calls == 0
    finally:
        # 闸门已因关闭 stdin 收到 EOF；重试确认后注销并关闭句柄。
        registry.terminate_all()
    assert not registry._processes
    assert job.close_calls == 1
    assert observed["gate_pid"] is not None
    _wait_pid_gone(observed["gate_pid"])


def test_attach_job_failure_keeps_first_error_and_closes_job_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-23/MC-25：``attach_job`` 失败但未放行闸门可回收→首异常保留且只关一次。

    真实产品路径：登记动作抛错后应关闭 stdin(EOF)、回收未放行闸门；清理确认
    时 Job 句柄只关闭一次，原始异常（首异常）原样重抛，不被清理异常覆盖。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, Any] = {"gate_pid": None}

    def assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """记录闸门真实 pid 并返回假 Job。"""
        observed["gate_pid"] = process.pid
        return job

    def failing_attach(
        process: subprocess.Popen[bytes], attached_job: object
    ) -> None:
        """模拟 registry.attach_job 失败（句柄需转交给 registry 持久持有）。"""
        raise RuntimeError("注入：attach_job 失败")

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", assign)
    monkeypatch.setattr(registry, "attach_job", failing_attach)
    with pytest.raises(RuntimeError, match="注入：attach_job 失败"):
        _run_command(tmp_path, command, timeout_s=60.0, registry=registry)
    record = episode_process.read_process_record(tmp_path / "attempt-0001")
    assert not trace.exists()
    assert not marker.exists()
    assert record is not None
    assert record["state"] == "finished"
    assert record["pid"] == observed["gate_pid"]
    assert not registry._processes
    # 清理确认后 Job 句柄恰好关闭一次（不重复关闭）。
    assert job.close_calls == 1
    _wait_pid_gone(observed["gate_pid"])


def test_attach_job_failure_unconfirmed_cleanup_keeps_job_owned_by_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-25 双故障：attach 抛错 + 未放行闸门回收未确认→Job 句柄归 registry 持有。

    这是“清理未确认时日志声称保留 Job 句柄、实际句柄随异常栈帧销毁”的回归：
    重新抛出前必须把 Job 所有权转交给持久 registry，使 ``terminate_all`` 之后
    的重试路径仍能确认清理并恰好关闭一次。

    范围说明（C-R1 非阻塞修正）：本用例只证明**同一个存活 registry** 的
    ``terminate_all`` 重试路径，不等价于“协调器死亡后重试清理”——后者依赖
    OS 在进程退出时关闭 Job 句柄并由 ``KILL_ON_JOB_CLOSE`` 终止成员，仍属
    原生 Windows 待验收范围，不能由本 mock 用例冒充。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, Any] = {"gate_pid": None}
    real_abort = episode_process._abort_unreleased_launch_gate

    def assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """记录闸门真实 pid 并返回假 Job。"""
        observed["gate_pid"] = process.pid
        return job

    def failing_attach(
        process: subprocess.Popen[bytes], attached_job: object
    ) -> None:
        """模拟 registry.attach_job 失败。"""
        raise RuntimeError("注入：attach_job 失败")

    def unconfirmed_abort(
        process: subprocess.Popen[bytes],
    ) -> tuple[bool, str | None]:
        """先真实回收未放行闸门，再报告“未确认”（制造双故障）。"""
        confirmed, _error = real_abort(process)
        assert confirmed is True
        return False, "注入：闸门回收未确认"

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", assign)
    monkeypatch.setattr(registry, "attach_job", failing_attach)
    monkeypatch.setattr(
        episode_process, "_abort_unreleased_launch_gate", unconfirmed_abort
    )
    with pytest.raises(RuntimeError, match="注入：attach_job 失败"):
        _run_command(tmp_path, command, timeout_s=60.0, registry=registry)
    record = episode_process.read_process_record(tmp_path / "attempt-0001")
    try:
        assert observed["gate_pid"] is not None
        assert not trace.exists()
        assert not marker.exists()
        assert record is not None
        assert record["state"] == "running"
        assert record["cleanup_error"]
        assert len(registry._processes) == 1
        entry = next(iter(registry._processes.values()))
        # 关键：句柄所有权已转交给 registry，而不是随异常栈帧丢失。
        assert entry.job is job
        assert job.close_calls == 0
    finally:
        registry.terminate_all()
    assert not registry._processes
    assert job.close_calls == 1
    registry.terminate_all()
    assert job.close_calls == 1
    _wait_pid_gone(observed["gate_pid"])


def test_windows_launch_gate_death_before_go_preserves_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-23：闸门在 GO 之前死亡→首异常保留（“启动后设置失败”）、目标不执行。

    ``_assign_windows_job`` 阶段闸门被杀：随后写 GO 触发 ``BrokenPipeError``
    （OSError 子类），最终应转为 ``ProcessOutcome.error`` 返回而非挂起或吞掉。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, Any] = {"gate_pid": None}

    def dying_assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """在 Job 绑定阶段直接杀死闸门，模拟 GO 前闸门死亡。"""
        observed["gate_pid"] = process.pid
        process.kill()
        process.wait(timeout=10.0)
        return job

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", dying_assign)
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert not trace.exists()
    assert not marker.exists()
    assert outcome.error is not None
    assert "启动后设置失败" in outcome.error
    assert "进程清理未确认" not in outcome.error
    assert outcome.exit_code is not None and outcome.exit_code != 0
    assert record is not None
    assert record["state"] == "finished"
    assert job.terminate_calls == 1
    assert job.close_calls == 1
    assert not registry._processes
    _wait_pid_gone(observed["gate_pid"])


def test_windows_launch_gate_target_spawn_failure_maps_to_127(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-23/S6：已放行但目标 Popen 失败→闸门返回 127，产品侧透传退出码 127。"""
    missing_target = tmp_path / "definitely-missing-target.py"
    command = [str(missing_target)]
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, Any] = {"gate_pid": None}

    def assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """记录闸门真实 pid 并返回假 Job。"""
        observed["gate_pid"] = process.pid
        return job

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", assign)
    outcome, attempt_dir, stderr_path = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.exit_code == (
        episode_process._WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE
    )
    assert outcome.error is not None
    assert "退出码 127" in outcome.error
    assert record is not None
    _assert_success_record_schema(record)
    # C-R1-02：不按 UTF-8 解码匹配中文 stderr——原生 Windows 上闸门以
    # ``-I -S``（隐含 -E）启动，stderr 编码由系统 locale 决定，可能是
    # cp1252/cp936 且中文会被 backslashreplace 转义。这里只断言确实写了
    # 非空错误输出；“目标启动失败”语义由退出码 127 + record 状态承载。
    assert stderr_path.read_bytes()
    assert job.close_calls == 1
    assert not registry._processes
    _wait_pid_gone(observed["gate_pid"])


def test_windows_launch_gate_stderr_survives_non_utf8_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C-R1-02：闸门 stderr 可能是非 UTF-8 编码（如 cp1252），产品语义不得依赖它。

    Codex 复现：闸门 ``-I -S``（隐含 ``-E``）下 stderr 编码由系统 locale 决定；
    非 UTF-8 时中文消息经 ``backslashreplace`` 转义为 ASCII 形态。这里用真实
    产品路径（``_run_command`` → 闸门子进程）模拟 cp1252 locale，断言退出码
    127/记录状态/清理语义仍成立，且 stderr 不再是可直接 UTF-8 解码的中文。
    """
    gate_source = episode_process._windows_launch_gate_source()
    wrapper = (
        "import sys\n"
        "sys.stderr.reconfigure(encoding='cp1252', errors='backslashreplace')\n"
        + gate_source
    )

    def cp1252_gate_command(command: list[str]) -> list[str]:
        """返回参数布局与产品一致、但 stderr 固定 cp1252 的闸门命令。"""
        return [
            str(sys.executable),
            "-I",
            "-S",
            "-c",
            wrapper,
            *[str(item) for item in command],
        ]

    missing_target = tmp_path / "definitely-missing-target.py"
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    observed: dict[str, Any] = {"gate_pid": None}

    def assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """记录闸门真实 pid 并返回假 Job。"""
        observed["gate_pid"] = process.pid
        return job

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(episode_process, "_assign_windows_job", assign)
    monkeypatch.setattr(
        episode_process, "_windows_launch_gate_command", cp1252_gate_command
    )
    outcome, attempt_dir, stderr_path = _run_command(
        tmp_path, [str(missing_target)], timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.exit_code == (
        episode_process._WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE
    )
    assert outcome.error is not None
    assert "退出码 127" in outcome.error
    assert record is not None
    _assert_success_record_schema(record)
    raw_stderr = stderr_path.read_bytes()
    assert raw_stderr
    # cp1252 + backslashreplace 把中文转义成 ASCII 序列：可被 ascii 解码，
    # 且含 ``\\u`` 转义——证明此 stderr 不是 UTF-8 中文文本。
    # MC-56：这里断言的是 **CPython** ``sys.stderr.reconfigure(errors=
    # "backslashreplace")`` 的转义行为（测试 wrapper 注入），不是产品行为；
    # 产品只负责把闸门 stderr 原样落到文件。
    raw_stderr.decode("ascii")
    assert b"\\u" in raw_stderr
    assert job.close_calls == 1
    assert not registry._processes
    _wait_pid_gone(observed["gate_pid"])


def test_windows_launch_gate_stuck_gate_reclaimed_with_bounded_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-23：未放行且不响应 stdin EOF 的卡死闸门→有界确认后强杀回收。

    卡死闸门在确认超时后必须升级到 kill 并等待退出；整体耗时必须有界（不
    依赖默认 5s 确认窗口），且清理要确认，不能留下“未确认”终态。
    """
    marker = tmp_path / "target.marker"
    trace = Path(str(marker) + ".trace")
    registry = episode_process.ProcessRegistry()
    observed: dict[str, Any] = {"gate_pid": None}

    def stuck_gate_command(command: list[str]) -> list[str]:
        """替换启动命令为忽略 stdin EOF 的长睡闸门（无后代）。"""
        return [sys.executable, "-c", "import time; time.sleep(60.0)"]

    def failing_assign(process: subprocess.Popen[bytes]) -> _FakeWindowsJob:
        """记录真实 pid 后注入绑定失败，触发“未放行闸门”清理路径。"""
        observed["gate_pid"] = process.pid
        raise OSError("注入：绑定失败")

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_windows_launch_gate_command", stuck_gate_command
    )
    monkeypatch.setattr(
        episode_process, "_WINDOWS_LAUNCH_GATE_CONFIRM_TIMEOUT_S", 0.2
    )
    monkeypatch.setattr(episode_process, "_assign_windows_job", failing_assign)
    started = time.monotonic()
    outcome, attempt_dir, _ = _run_command(
        tmp_path, [sys.executable, "-c", "pass"], timeout_s=60.0, registry=registry
    )
    elapsed = time.monotonic() - started
    record = episode_process.read_process_record(attempt_dir)
    assert elapsed < 5.0, f"卡死闸门回收耗时 {elapsed:.2f}s 超出有界上界"
    assert not trace.exists()
    assert not marker.exists()
    assert outcome.error is not None
    assert "启动后设置失败" in outcome.error
    assert "进程清理未确认" not in outcome.error
    assert record is not None
    assert record["state"] == "finished"
    # 绑定阶段即失败、假 Job 从未创建/交给产品：此处不再断言其 close_calls
    # （避免夹具自证）；产品侧“不关闭不存在的句柄”由其他用例覆盖。
    assert not registry._processes
    _wait_pid_gone(observed["gate_pid"])


def test_registry_retain_job_creates_missing_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MC-25：``retain_job`` 对缺失注册项补登记，并随 ``terminate_all`` 只关一次。"""
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    registry = episode_process.ProcessRegistry()
    fake_process = _FakeWindowsProcess()
    job = _FakeWindowsJob()
    registry.retain_job(_as_popen_process(fake_process), _as_windows_job(job))
    entry = registry._processes[_as_popen_process(fake_process)]
    assert entry.job is job
    registry.retain_job(_as_popen_process(fake_process), _as_windows_job(job))
    assert len(registry._processes) == 1
    registry.terminate_all()
    assert not registry._processes
    assert job.close_calls == 1


def test_launch_gate_source_is_generated_from_parent_constants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MC-26b：闸门源码由父模块协议常量生成（单一事实来源）。

    默认常量下生成源码里的协议常量必须与父常量逐项一致；改动父常量后重新
    生成必须同步变化——任何“两份常量各写一份”的漂移都会被检出。
    """
    source = episode_process._windows_launch_gate_source()
    ast.parse(source)
    assert _gate_source_imports(source) <= {"subprocess", "sys"}
    assert _gate_source_constants(source) == {
        "_GO_BYTE": episode_process._WINDOWS_LAUNCH_GATE_GO,
        "_NO_GO_EXIT_CODE": episode_process._WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE,
        "_SPAWN_FAILED_EXIT_CODE": (
            episode_process._WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE
        ),
    }
    command = episode_process._windows_launch_gate_command(["echo"])
    assert command[1:4] == ["-I", "-S", "-c"]
    assert command[4] == source
    assert command[5:] == ["echo"]

    monkeypatch.setattr(episode_process, "_WINDOWS_LAUNCH_GATE_GO", b"X")
    monkeypatch.setattr(episode_process, "_WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE", 131)
    monkeypatch.setattr(
        episode_process, "_WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE", 133
    )
    changed = episode_process._windows_launch_gate_source()
    assert _gate_source_constants(changed) == {
        "_GO_BYTE": b"X",
        "_NO_GO_EXIT_CODE": 131,
        "_SPAWN_FAILED_EXIT_CODE": 133,
    }
    changed_command = episode_process._windows_launch_gate_command(["echo"])
    assert changed_command[4] == changed


def test_windows_launch_gate_default_protocol_values_are_pinned() -> None:
    """MC-50/51：闸门默认协议值（GO/125/127/5s）由契约用例显式守护。

    MC-50：此前改 ``_WINDOWS_LAUNCH_GATE_GO`` 或 125 后测试不报警（127 只是
    被两处用例硬编码“退出码 127”间接覆盖）。MC-51：5 s 未放行闸门回收确认
    窗口无任何守护。这里把四个默认值钉死：任何一方漂移都必须让本用例变红，
    防止生产协议与测试预期悄悄分叉。
    """
    assert episode_process._WINDOWS_LAUNCH_GATE_GO == b"G"
    assert episode_process._WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE == 125
    assert episode_process._WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE == 127
    assert episode_process._WINDOWS_LAUNCH_GATE_CONFIRM_TIMEOUT_S == 5.0


def test_launch_gate_protocol_follows_patched_constants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-26b：协议人为改变必须被真实闸门执行路径检出（行为级契约）。

    把父模块 GO/125/127 常量改成 ``b"X"/131/133`` 后经 ``-I -S`` 真实启动闸门：
    只认新 GO 字节；旧字节 ``b"G"`` 按新 NO_GO 退出；目标启动失败按新
    SPAWN_FAILED 退出。证明父常量与闸门源码确实是同一事实来源。
    """
    monkeypatch.setattr(episode_process, "_WINDOWS_LAUNCH_GATE_GO", b"X")
    monkeypatch.setattr(episode_process, "_WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE", 131)
    monkeypatch.setattr(
        episode_process, "_WINDOWS_LAUNCH_GATE_SPAWN_FAILED_EXIT_CODE", 133
    )
    marker = tmp_path / "patched.marker"
    trace = Path(str(marker) + ".trace")
    target_command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "7",
    ]
    gate_command = episode_process._windows_launch_gate_command(target_command)
    gate = subprocess.Popen(
        gate_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert gate.stdin is not None
        gate.stdin.write(b"X")
        gate.stdin.close()
        assert gate.wait(timeout=60.0) == 7
    finally:
        if gate.poll() is None:
            gate.kill()
            gate.wait(timeout=10.0)
    assert trace.exists()
    assert marker.exists()

    old_marker = tmp_path / "old.marker"
    old_trace = Path(str(old_marker) + ".trace")
    old_target = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(old_marker),
        "7",
    ]
    old_gate_command = episode_process._windows_launch_gate_command(old_target)
    old_gate = subprocess.Popen(
        old_gate_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert old_gate.stdin is not None
        old_gate.stdin.write(b"G")
        old_gate.stdin.close()
        assert old_gate.wait(timeout=60.0) == 131
    finally:
        if old_gate.poll() is None:
            old_gate.kill()
            old_gate.wait(timeout=10.0)
    assert not old_trace.exists()
    assert not old_marker.exists()

    missing = tmp_path / "definitely-missing.py"
    spawn_command = episode_process._windows_launch_gate_command([str(missing)])
    spawn_gate = subprocess.Popen(
        spawn_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert spawn_gate.stdin is not None
        spawn_gate.stdin.write(b"X")
        spawn_gate.stdin.close()
        assert spawn_gate.wait(timeout=60.0) == 133
        # C-R1-02：只断言闸门写了非空 stderr；不按 UTF-8 解码匹配中文
        # 消息（原生 Windows 编码由系统 locale 决定，见 127 用例注释）。
        # MC-56：显式判空，消除 ``IO[Any] | None`` 类型告警。
        spawn_stderr = spawn_gate.stderr
        assert spawn_stderr is not None
        assert spawn_stderr.read()
    finally:
        if spawn_gate.poll() is None:
            spawn_gate.kill()
            spawn_gate.wait(timeout=10.0)


def _gate_signed_int32_converter() -> Callable[[int], int]:
    """从生成的闸门源码里 AST 提取 ``_to_signed_int32`` 并 exec 成可调用对象。

    这样夹具与被测协议来自同一份生成源码（不是另写一份转换实现）；本测试
    只验证“按 CPython ≤3.12 Windows 行为推断出的防御性转换”语义（未在本机
    复现），不宣称验证了原生 Windows 退出码端到端行为（待 S8）。
    """
    source = episode_process._windows_launch_gate_source()
    tree = ast.parse(source)
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_to_signed_int32"
    ]
    assert len(functions) == 1, "闸门源码必须恰好定义一个 _to_signed_int32"
    body: list[ast.stmt] = list(functions)
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {}
    # 只执行从生成源码 AST 中提取的纯整数转换函数，不含 I/O 或外部输入。
    exec(compile(module, "<gate-signed-int32>", "exec"), namespace)  # noqa: S102
    converter = namespace["_to_signed_int32"]
    assert callable(converter)
    return converter


def test_launch_gate_converts_high_exit_codes_to_signed_int32() -> None:
    """MC-26a：闸门把 Windows 无符号高退出码转成有符号 int32 再 sys.exit。

    该转换按 CPython ≤3.12 在 Windows 上的行为（读 CPython 源码
    ``Python/pythonrun.c`` 与议题 gh-68233 得出，未在本机复现）做的防御性
    转换：``sys.exit`` 对 >``0x7FFFFFFF`` 的值溢出折叠为 ``0xFFFFFFFF``，
    闸门内先转有符号 int32 再由 ``ExitProcess`` 取低 32 位，才能保持
    0/7/127/崩溃码位模式不变。原生 Windows 端到端未验证（待 S8）。
    """
    convert = _gate_signed_int32_converter()
    cases = {
        0: 0,
        7: 7,
        127: 127,
        125: 125,
        0x7FFFFFFF: 2147483647,
        0x80000000: -2147483648,
        0xC0000005: -1073741819,
        0xFFFFFFFE: -2,
        0xFFFFFFFF: -1,
        0x100000000: 0,
    }
    for raw, expected in cases.items():
        converted = convert(raw)
        assert converted == expected, f"{raw:#x} 转换错误：{converted}"
        assert -(2**31) <= converted <= 2**31 - 1


def test_launch_gate_exit_uses_signed_conversion() -> None:
    """MC-26a：闸门最后一条语句必须是 ``sys.exit(_to_signed_int32(main()))``。

    防止有人把转换函数加进来却没有接线（只改函数不改出口），也防止回退到
    直接 ``sys.exit(main())`` 的高位折叠实现。
    """
    source = episode_process._windows_launch_gate_source()
    tree = ast.parse(source)
    last = tree.body[-1]
    assert isinstance(last, ast.Expr)
    call = last.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Attribute)
    assert call.func.attr == "exit"
    assert isinstance(call.func.value, ast.Name) and call.func.value.id == "sys"
    assert len(call.args) == 1
    conversion = call.args[0]
    assert isinstance(conversion, ast.Call)
    assert isinstance(conversion.func, ast.Name)
    assert conversion.func.id == "_to_signed_int32"
    assert len(conversion.args) == 1
    inner = conversion.args[0]
    assert isinstance(inner, ast.Call)
    assert isinstance(inner.func, ast.Name) and inner.func.id == "main"


@_NATIVE_WINDOWS_ONLY
def test_native_windows_real_job_reaps_target_on_timeout(tmp_path: Path) -> None:
    """MC-23/原生 Windows（本机未验收，Linux 跳过）：真实 Job 超时回收目标。

    该用例依赖真实 ``CreateJobObject``/``KILL_ON_JOB_CLOSE`` 语义，只能用
    Windows 主机验证；不得用 Linux 上的 fake 内核冒充原生验收。
    """
    command = [sys.executable, "-c", "import time; time.sleep(60.0)"]
    registry = episode_process.ProcessRegistry()
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=1.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.timed_out is True
    assert record is not None
    # C-R1-01：产品只在清理未确认时写 cleanup_error；成功记录必须**无该 key**。
    # 这里复用 Linux 上同样执行的 schema 助手（不是 skip、不是放宽为 get()）。
    _assert_success_record_schema(record)
    assert not registry._processes
    _wait_pid_gone(record["pid"])


@_NATIVE_WINDOWS_ONLY
def test_native_windows_real_job_cancel_before_go_never_starts_target(
    tmp_path: Path,
) -> None:
    """MC-23/原生 Windows（本机未验收，Linux 跳过）：GO 前取消不启动目标。"""
    marker = tmp_path / "native.marker"
    trace = Path(str(marker) + ".trace")
    command = [
        sys.executable,
        "-c",
        _MARKER_WORKER_SOURCE,
        str(marker),
        "0",
    ]
    registry = episode_process.ProcessRegistry()
    registry.cancel()
    outcome, attempt_dir, _ = _run_command(
        tmp_path, command, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert not marker.exists()
    assert not trace.exists()
    assert outcome.interrupted is True
    assert record is not None
    _assert_success_record_schema(record)
    assert record["exit_code"] == (
        episode_process._WINDOWS_LAUNCH_GATE_NO_GO_EXIT_CODE
    )
    assert not registry._processes
    _wait_pid_gone(record["pid"])


def test_handshake_publish_window_is_atomic_through_public_launch_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MC-39/R4 回归：经真实公开启动路径观察握手发布窗口是原子的。

    MC-39 要求不能只搜索 worker 源码字符串（“原子写法只在字符串里、实际
    worker 恢复非原子写”的变异无法被文本断言检出）。这里把
    ``tests/_r1d_process_handshake.py`` 的共享源码交给真实
    ``run_episode_subprocess`` 公开启动路径执行（经由 ``_run_command``），
    并用确定性屏障 ``HANDSHAKE_TEST_BARRIER_ENV=worker_pid`` 让 worker 停在
    ``os.replace`` 之前：

    - 发布前：正式文件不存在、同目录恰好一个完整临时文件；
    - 释放后：正式文件一次性出现且内容等于临时文件里的 pid、无残留临时文件。

    旧实现 ``open(..., "w")`` 直接写正式文件会在“发布前”就被本用例检出。
    """
    worker = tmp_path / "worker.py"
    worker.write_text(MINIMAL_HANDSHAKE_WORKER_SOURCE, encoding="utf-8")
    monkeypatch.setenv(HANDSHAKE_TEST_BARRIER_ENV, "worker_pid")
    registry = episode_process.ProcessRegistry()
    outcomes: list[episode_process.ProcessOutcome] = []
    failures: list[BaseException] = []
    barrier_pid: list[int] = []
    release_path = tmp_path / "worker_pid.release"

    def _launch() -> None:
        """线程内调用公开启动入口（阻塞到 worker 退出）。"""
        try:
            outcome, _attempt_dir, _stderr_path = _run_command(
                tmp_path,
                [sys.executable, str(worker), str(tmp_path)],
                timeout_s=60.0,
                registry=registry,
            )
            outcomes.append(outcome)
        except BaseException as exc:  # noqa: BLE001 - 线程内异常需带回主线程
            failures.append(exc)

    thread = threading.Thread(target=_launch, daemon=True)
    thread.start()
    try:
        _wait_file(tmp_path / "worker_pid.before_replace", timeout_s=20.0)
        # 屏障点正好位于「内容已写完整、os.replace 尚未执行」之间。
        assert not (tmp_path / "worker_pid").exists()
        partials = sorted(tmp_path.glob("worker_pid.partial.*"))
        assert len(partials) == 1
        barrier_pid.append(_read_int(partials[0]))
        assert barrier_pid[0] > 0
        release_path.write_text("1", encoding="utf-8")
        thread.join(timeout=60.0)
        assert not thread.is_alive(), "公开启动路径未在 60s 内返回"
        assert not failures, f"启动路径抛出异常：{failures!r}"
        assert len(outcomes) == 1
        outcome = outcomes[0]
        assert outcome.error is None
        assert outcome.exit_code == 0
        assert _read_int(tmp_path / "worker_pid") == barrier_pid[0]
        assert not list(tmp_path.glob("worker_pid.partial.*"))
    finally:
        # 失败路径也要放行屏障并回收本测试启动的进程树。
        if not release_path.exists():
            release_path.write_text("1", encoding="utf-8")
        thread.join(timeout=20.0)
        if barrier_pid:
            _force_cleanup(barrier_pid)
