"""R4（PT-R4-02/RV1-SP01）：协调器被外部 SIGKILL 后 worker 及其后代必须退出。

POSIX 上 ``run_episode_subprocess`` 通过父存活管道 + 轻量 supervisor 实现：
协调器死亡 → 管道 EOF → supervisor 终止 worker 进程组（含全部后代）。
RV1-SP01 追加：后代**忽略 SIGTERM** 时 supervisor 必须升级到 SIGKILL 并
确认整组退出，而不是 worker/leader 一退出就返回。
本测试用真实协调器子进程/真实 worker/真实孙进程验证。平台标注（MC-23）：
``@_POSIX_ONLY`` 覆盖真正依赖 POSIX supervisor/进程组语义的用例；握手文件
原子发布用例不依赖信号语义，保持跨平台运行。Windows 原生 Job Object 分支
未在本环境实测，原生 Windows 验收属独立未完成项。
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import episode_process
from tests._r1d_process_handshake import (
    HANDSHAKE_TEST_BARRIER_ENV,
    HANDSHAKE_WRITE_SOURCE,
)

#: 仅 POSIX 可跑：父死亡检测依赖 POSIX supervisor/进程组语义。
_POSIX_ONLY = pytest.mark.skipif(
    os.name != "posix",
    reason="父死亡检测的 POSIX supervisor 依赖进程组语义",
)

# 握手文件原子发布源码统一来自 tests/_r1d_process_handshake.py（MC-39）：
# 两份进程测试共享同一份 worker 源码，行为级发布窗口用例是唯一验收口径。


# worker 派生一个孙进程，两者都持续写心跳；ready 表示握手完成。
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



# 仅用于确定性回归的最小 worker：写完 worker_pid/ready 后正常退出。
# 配合 ``HANDSHAKE_TEST_BARRIER_ENV`` 可在 os.replace 前暂停，验证发布窗口内
# 正式握手文件不存在、临时文件内容已完整。
MINIMAL_ATOMIC_WORKER_SOURCE = (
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


@_POSIX_ONLY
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


@_POSIX_ONLY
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


def test_handshake_publish_window_never_exposes_partial_file(
    tmp_path: Path,
) -> None:
    """MC-39/R4 回归：经真实公开启动路径观察握手发布窗口是原子的。

    MC-39 要求不能只搜索 worker 源码字符串（“原子写法只在字符串里、实际
    worker 恢复非原子写”的变异无法被文本断言检出）。这里通过
    ``episode_process.run_episode_subprocess`` 公开启动路径真实启动最小
    worker，并用确定性屏障 ``HANDSHAKE_TEST_BARRIER_ENV=worker_pid`` 让
    worker 停在 ``os.replace`` 之前：

    - 发布前：正式文件不存在、同目录恰好一个完整临时文件；
    - 释放后：正式文件一次性出现且内容等于临时文件里的 pid、无残留临时文件。

    断言不依赖固定 sleep、宽松重试；旧实现 ``open(..., "w")`` 直接写正式
    文件会在“发布前”就被本用例检出（正式文件提前存在）。
    """
    worker = tmp_path / "worker.py"
    worker.write_text(MINIMAL_ATOMIC_WORKER_SOURCE, encoding="utf-8")
    env = dict(os.environ)
    env[HANDSHAKE_TEST_BARRIER_ENV] = "worker_pid"
    registry = episode_process.ProcessRegistry()
    outcomes: list[episode_process.ProcessOutcome] = []
    failures: list[BaseException] = []
    release_path = tmp_path / "worker_pid.release"
    barrier_pid: list[int] = []

    def _launch() -> None:
        """在线程里调用公开启动入口（阻塞到 worker 退出）。"""
        try:
            outcomes.append(
                episode_process.run_episode_subprocess(
                    [sys.executable, str(worker), str(tmp_path)],
                    cwd=tmp_path,
                    env=env,
                    timeout_s=60.0,
                    stdout_path=tmp_path / "stdout.log",
                    stderr_path=tmp_path / "stderr.log",
                    registry=registry,
                )
            )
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
        # 临时文件内容已经完整（而非旧实现那种空正式文件）。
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
