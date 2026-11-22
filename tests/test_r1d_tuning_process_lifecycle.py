"""R4（PT-R4-02/RV1-SP01）：协调器被外部 SIGKILL 后 worker 及其后代必须退出。

POSIX 上 ``run_episode_subprocess`` 通过父存活管道 + 轻量 supervisor 实现：
协调器死亡 → 管道 EOF → supervisor 终止 worker 进程组（含全部后代）。
RV1-SP01 追加：后代**忽略 SIGTERM** 时 supervisor 必须升级到 SIGKILL 并
确认整组退出，而不是 worker/leader 一退出就返回。
本测试用真实协调器子进程/真实 worker/真实孙进程验证，Windows Job Object
分支未在 Windows 原生环境实测。
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import episode_process

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="父死亡检测的 POSIX supervisor 依赖进程组语义"
)

# worker 派生一个孙进程，两者都持续写心跳；ready 表示握手完成。
WORKER_SOURCE = r'''
import os
import sys
import time

root = sys.argv[1]


def _write(name, data):
    with open(os.path.join(root, name), "w", encoding="utf-8") as handle:
        handle.write(data)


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

# 协调器：调用真实 run_episode_subprocess，等待 worker 直到自己被杀。
COORDINATOR_SOURCE = r'''
import os
import sys
from pathlib import Path

repo = sys.argv[1]
root = Path(sys.argv[2])
sys.path.insert(0, repo)
from scripts.exp.episode_process import run_episode_subprocess

outcome = run_episode_subprocess(
    [sys.executable, str(root / "worker.py"), str(root)],
    cwd=root,
    env=dict(os.environ),
    timeout_s=60.0,
    stdout_path=root / "stdout.log",
    stderr_path=root / "stderr.log",
    attempt_dir=root / "attempt-0001",
)
sys.exit(0 if outcome.error is None else 3)
'''


# 变体：孙进程**忽略 SIGTERM**（只有 SIGKILL 能终止），worker 仍持续心跳。
TERM_RESISTANT_WORKER_SOURCE = r'''
import os
import signal
import sys
import time

root = sys.argv[1]


def _write(name, data):
    with open(os.path.join(root, name), "w", encoding="utf-8") as handle:
        handle.write(data)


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
while True:
    _write("heartbeat", str(time.time()))
    time.sleep(0.05)
'''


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
    """有界等待握手文件出现。"""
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


def _force_cleanup(pids: list[int]) -> None:
    """测试失败兜底：只对本测试记录过的 pid 及其进程组发 SIGKILL。"""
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


def _find_residual_processes(marker: str) -> list[int]:
    """扫描 /proc/*/cmdline，返回命令行仍引用 marker 的存活进程 pid。"""
    found: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", "replace")
        except OSError:
            continue
        if marker in cmdline:
            pid = int(entry.name)
            if not _pid_gone(pid):
                found.append(pid)
    return found


def test_sigkill_coordinator_terminates_worker_tree(tmp_path: Path) -> None:
    """PT-R4-02：SIGKILL 协调器后 worker+后代退出、无残留、旧 pid 记录不阻塞恢复。"""
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER_SOURCE, encoding="utf-8")
    coordinator = tmp_path / "coordinator.py"
    coordinator.write_text(COORDINATOR_SOURCE, encoding="utf-8")
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    proc = subprocess.Popen(
        [sys.executable, str(coordinator), str(REPO_ROOT), str(tmp_path)],
        cwd=tmp_path,
        env=dict(os.environ),
    )
    worker_pid: int | None = None
    grandchild_pid: int | None = None
    record: dict | None = None
    try:
        _wait_file(tmp_path / "ready", timeout_s=30.0)
        _wait_file(tmp_path / "heartbeat", timeout_s=10.0)
        worker_pid = _read_int(tmp_path / "worker_pid")
        # 孙进程 pid 文件由 fork 出的子进程写、父进程不等待它；ready/heartbeat
        # 只能证明父子握手，不能证明孙进程已完成写入，故此处再做有界等待
        # （避免调度抖动导致偶发 FileNotFoundError，不改变任何后续断言）。
        _wait_file(tmp_path / "grandchild_pid", timeout_s=10.0)
        grandchild_pid = _read_int(tmp_path / "grandchild_pid")
        # 死亡前：worker/后代存活，process.json 标记 running 且 pid 存活。
        assert not _pid_gone(worker_pid)
        assert not _pid_gone(grandchild_pid)
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "running"
        assert record["pid"] is not None
        assert episode_process._pid_is_alive(record["pid"]) is True
        # 模拟协调器被外部 SIGKILL（崩溃场景，清理逻辑不会正常执行）。
        proc.kill()
        proc.wait(timeout=10.0)
        _wait_until(
            lambda: _pid_gone(worker_pid) and _pid_gone(grandchild_pid),
            timeout_s=20.0,
        )
        # 旧 owner 的 pid 已死：scan_existing_attempt 不会再判并发占用。
        _wait_until(
            lambda: not episode_process._pid_is_alive(record["pid"]),
            timeout_s=20.0,
        )
        # 无活跃残留：/proc 中不应再有引用本测试 worker 的进程（含 supervisor）。
        _wait_until(
            lambda: not _find_residual_processes(str(worker)), timeout_s=10.0
        )
        # 心跳冻结：后代确实停止写盘，而不是仍在运行。
        heartbeat_before = (tmp_path / "heartbeat").read_text(encoding="utf-8")
        time.sleep(0.3)
        assert (tmp_path / "heartbeat").read_text(encoding="utf-8") == heartbeat_before
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass
        known = [pid for pid in (worker_pid, grandchild_pid) if pid is not None]
        record_pid = record.get("pid") if isinstance(record, dict) else None
        if isinstance(record_pid, int):
            known.append(record_pid)
        _force_cleanup(known)


def test_sigkill_coordinator_terminates_term_resistant_tree(tmp_path: Path) -> None:
    """RV1-SP01：SIGKILL 协调器后，忽略 SIGTERM 的孙进程也必须退出。

    红测：旧 supervisor 发完 SIGTERM、等 worker 退出就返回，孙进程存活；
    新实现必须升级 SIGKILL 并确认整组退出。
    """
    worker = tmp_path / "worker.py"
    worker.write_text(TERM_RESISTANT_WORKER_SOURCE, encoding="utf-8")
    coordinator = tmp_path / "coordinator.py"
    coordinator.write_text(COORDINATOR_SOURCE, encoding="utf-8")
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    proc = subprocess.Popen(
        [sys.executable, str(coordinator), str(REPO_ROOT), str(tmp_path)],
        cwd=tmp_path,
        env=dict(os.environ),
    )
    worker_pid: int | None = None
    grandchild_pid: int | None = None
    record: dict | None = None
    try:
        _wait_file(tmp_path / "ready", timeout_s=30.0)
        _wait_file(tmp_path / "heartbeat", timeout_s=10.0)
        worker_pid = _read_int(tmp_path / "worker_pid")
        # 孙进程 pid 文件由 fork 出的子进程写、父进程不等待它；ready/heartbeat
        # 只能证明父子握手，不能证明孙进程已完成写入，故此处再做有界等待
        # （避免调度抖动导致偶发 FileNotFoundError，不改变任何后续断言）。
        _wait_file(tmp_path / "grandchild_pid", timeout_s=10.0)
        grandchild_pid = _read_int(tmp_path / "grandchild_pid")
        assert not _pid_gone(worker_pid)
        assert not _pid_gone(grandchild_pid)
        record = episode_process.read_process_record(attempt_dir)
        assert record is not None
        assert record["state"] == "running"
        proc.kill()
        proc.wait(timeout=10.0)
        # 短宽限（8s）内整棵树必须全部退出：忽略 TERM 的后代也不得残留。
        _wait_until(
            lambda: _pid_gone(worker_pid) and _pid_gone(grandchild_pid),
            timeout_s=8.0,
        )
        _wait_until(
            lambda: not episode_process._pid_is_alive(record["pid"]),
            timeout_s=10.0,
        )
        _wait_until(
            lambda: not _find_residual_processes(str(worker)), timeout_s=10.0
        )
        heartbeat_before = (tmp_path / "heartbeat").read_text(encoding="utf-8")
        time.sleep(0.3)
        assert (tmp_path / "heartbeat").read_text(encoding="utf-8") == heartbeat_before
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass
        known = [pid for pid in (worker_pid, grandchild_pid) if pid is not None]
        record_pid = record.get("pid") if isinstance(record, dict) else None
        if isinstance(record_pid, int):
            known.append(record_pid)
        _force_cleanup(known)
