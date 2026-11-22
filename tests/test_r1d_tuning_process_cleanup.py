"""R4（PT-R4-03/RV1-SP01）：清理必须确认**整棵进程树**退出，而不是只看 leader。

覆盖 ``process.json`` 启动标记写失败、``ProcessRegistry.register`` 失败、
Windows Job Object 创建/绑定失败（Linux 上以注入方式模拟）、终态写失败，
以及正常退出/取消/timeout 路径不回归。RV1-SP01 追加：worker 派生一个
**忽略 SIGTERM 的孙进程**时，取消/timeout/worker 先退出都必须最终清掉该
孙进程并确认整组退出；无法确认整组退出时必须保留 ``state="running"`` +
真实 pid + 清理错误，绝不凭 leader 退出写 finished。
所有断言只针对本测试自己启动的进程；Linux 上验证真实进程树，
Windows 原生 Job Object 分支未在本环境实测。
"""

from __future__ import annotations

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
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import episode_process
from scripts.exp.r1d_tuning_evidence import write_attempt_resolution

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="进程树回收断言依赖 POSIX 进程组语义"
)

# 轻量 worker：先派生一个孙进程，再写 pid/ready 握手文件并持续心跳。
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


# 变体：worker 派生**忽略 SIGTERM** 的孙进程（只有 SIGKILL 能终止它），
# 用于证明清理不能只等 supervisor/worker 退出。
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

# 变体：worker 派生忽略 SIGTERM 的孙进程后**自己先正常退出**（exit 0），
# 用于证明 supervisor 不能在 worker 退出后立即消失而漏掉后代。
EARLY_EXIT_WORKER_SOURCE = r'''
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
time.sleep(0.2)
sys.exit(0)
'''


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
# 说明：本节用例只在 POSIX CI 上运行（复用本模块 pytestmark），用假
# kernel32 / 假 Job Object 验证 ctypes 契约、失败注入与编排分支；Windows
# 原生 Job Object 分支仍需在 Windows 主机实测，本节不构成原生 Windows 验收。
# ---------------------------------------------------------------------------

#: 模拟 Windows 分支时使用的立即退出子进程（忽略 argv，normal-exit 路径用）。
_QUICK_EXIT_SOURCE = "import sys\nsys.exit(0)\n"
#: 模拟 Windows 分支时使用的长驻子进程（cancel/timeout 路径用）。
_QUICK_SLEEP_SOURCE = "import time\ntime.sleep(60.0)\n"


class _FakeKernel32:
    """假 kernel32：按 ctypes 契约记录调用，并可注入失败/活动进程数。

    入口以 lambda（普通函数对象）提供：``_configure_kernel32`` 会在其上标注
    ``restype``/``argtypes``，而绑定方法不支持属性赋值。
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
    ) -> None:
        self.create_handle = create_handle
        self.set_info_ok = set_info_ok
        self.assign_ok = assign_ok
        self.terminate_ok = terminate_ok
        self.open_process_handle = open_process_handle
        self.active_processes = active_processes
        self.query_ok = query_ok
        self.query_exception = query_exception
        self.calls: list[str] = []
        self.closed_handles: list[Any] = []
        self.terminated_handles: list[Any] = []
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
        self.OpenProcess = lambda access, inherit, pid: self._on_open_process()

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

    def _on_open_process(self) -> int:
        self.calls.append("OpenProcess")
        return self.open_process_handle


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
    """假 Job Object：可控 terminate/wait_empty 并记录 close 次数。"""

    def __init__(
        self,
        *,
        assigned: bool = True,
        terminate_ok: bool = True,
        empty: bool = True,
        terminate_error: BaseException | None = None,
    ) -> None:
        self.assigned = assigned
        self.terminate_ok = terminate_ok
        self.empty = empty
        self.terminate_error = terminate_error
        self.terminate_calls = 0
        self.wait_empty_timeouts: list[float] = []
        self.close_calls = 0

    def terminate(self) -> bool:
        """模拟 TerminateJobObject。"""
        self.terminate_calls += 1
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


class _InterruptOnFirstWaitProcess:
    """模拟等待循环被 KeyboardInterrupt 打断的 Popen 替身。"""

    def __init__(self, *, pid: int = 424242) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.wait_calls: list[float | None] = []
        self.kill_calls = 0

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
    """F-SP02：CreateJobObjectW 失败必须抛 OSError，且不 Close 无效句柄。"""
    fake = _FakeKernel32(create_handle=0)
    with pytest.raises(OSError, match="CreateJobObjectW"):
        episode_process._WindowsJob(kernel32=fake)
    assert fake.closed_handles == []


def test_windows_job_setinfo_failure_closes_handle() -> None:
    """F-SP02：SetInformationJobObject 失败要关闭已创建句柄并抛错。"""
    fake = _FakeKernel32(set_info_ok=False)
    with pytest.raises(OSError, match="SetInformationJobObject"):
        episode_process._WindowsJob(kernel32=fake)
    assert fake.closed_handles == [fake.create_handle]
    assert fake.limit_flags == 0x2000  # KILL_ON_JOB_CLOSE


def test_windows_job_assign_failure_does_not_mark_assigned() -> None:
    """F-SP02：AssignProcessToJobObject 失败抛 OSError 且 assigned=False。"""
    fake = _FakeKernel32(assign_ok=False)
    job = episode_process._WindowsJob(kernel32=fake)
    with pytest.raises(OSError, match="AssignProcessToJobObject"):
        job.assign(1234)
    assert job.assigned is False
    # 失败时只关闭 OpenProcess 句柄；Job 仍有效，由调用方决定关闭。
    assert fake.closed_handles == [fake.open_process_handle]
    job.close()
    assert job.handle is None
    assert fake.closed_handles == [fake.open_process_handle, fake.create_handle]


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
    assert fake.closed_handles == []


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
    assert record["state"] == "finished"
    assert record["pid"] == observed["pid"]
    assert "cleanup_error" not in record
    assert job.terminate_calls == 1
    assert job.close_calls == 1
    assert not registry._processes


def test_windows_simulated_cancel_confirms_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：取消路径确认成功→finished+释放。"""
    worker = tmp_path / "worker.py"
    worker.write_text(_QUICK_SLEEP_SOURCE, encoding="utf-8")
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )
    timer = threading.Timer(0.5, registry.cancel)
    timer.start()
    try:
        outcome, attempt_dir = _run_worker(
            tmp_path, worker, timeout_s=60.0, registry=registry
        )
    finally:
        timer.cancel()
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.interrupted is True
    assert outcome.error == "interrupted"
    assert record is not None
    assert record["state"] == "finished"
    assert record["interrupted"] is True
    assert "cleanup_error" not in record
    assert job.close_calls == 1
    assert not registry._processes
    assert _pid_gone(record["pid"]) is True


def test_windows_simulated_timeout_confirms_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：timeout 路径确认成功→finished+释放。"""
    worker = tmp_path / "worker.py"
    worker.write_text(_QUICK_SLEEP_SOURCE, encoding="utf-8")
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob()
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )
    outcome, attempt_dir = _run_worker(
        tmp_path, worker, timeout_s=0.5, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.timed_out is True
    assert outcome.error is not None and "timeout after" in outcome.error
    assert record is not None
    assert record["state"] == "finished"
    assert record["timed_out"] is True
    assert "cleanup_error" not in record
    assert job.close_calls == 1
    assert not registry._processes
    assert _pid_gone(record["pid"]) is True


def test_windows_simulated_keyboard_interrupt_confirms_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：KeyboardInterrupt 路径确认后写 finished 并释放。

    用假 Popen 在首次 wait 时抛 KeyboardInterrupt，验证清理一旦确认仍会
    写终态、注销注册、关闭 Job，然后重新抛出中断。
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


def test_windows_simulated_assign_failure_keeps_unconfirmed_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：Popen 后绑定失败→running+cleanup_error+保留注册。"""
    worker = tmp_path / "worker.py"
    worker.write_text(_QUICK_SLEEP_SOURCE, encoding="utf-8")
    registry = episode_process.ProcessRegistry()
    observed: dict[str, int] = {}

    def failing_assign(process: subprocess.Popen[bytes]) -> None:
        observed["pid"] = process.pid
        raise OSError("注入：AssignProcessToJobObject 失败")

    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", failing_assign
    )
    outcome, attempt_dir = _run_worker(
        tmp_path, worker, timeout_s=60.0, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.error is not None
    assert "启动后设置失败" in outcome.error
    assert "进程清理未确认" in outcome.error
    assert record is not None
    assert record["state"] == "running"
    assert record["pid"] == observed["pid"]
    assert record["cleanup_error"]
    assert "finished_utc" not in record
    # 唯一可重试身份必须保留在注册表中。
    assert len(registry._processes) == 1
    _wait_until(lambda: _pid_gone(record["pid"]), timeout_s=10.0)


def test_windows_simulated_unconfirmed_cleanup_keeps_job_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-SP02（平台分支注入）：未确认不关 Job；重试确认后注销+关闭句柄。"""
    worker = tmp_path / "worker.py"
    worker.write_text(_QUICK_SLEEP_SOURCE, encoding="utf-8")
    registry = episode_process.ProcessRegistry()
    job = _FakeWindowsJob(empty=False)
    monkeypatch.setattr(episode_process, "_is_windows", lambda: True)
    monkeypatch.setattr(
        episode_process, "_assign_windows_job", lambda process: job
    )
    outcome, attempt_dir = _run_worker(
        tmp_path, worker, timeout_s=0.5, registry=registry
    )
    record = episode_process.read_process_record(attempt_dir)
    assert outcome.timed_out is True
    assert outcome.error is not None and "进程清理未确认" in outcome.error
    assert record is not None
    assert record["state"] == "running"
    assert record["cleanup_error"]
    assert len(registry._processes) == 1
    # 未确认时外层 finally 绝不能关闭唯一可重试的 Job 句柄。
    assert job.close_calls == 0
    # 模拟 Job 已清空后协调器重试 terminate_all：确认→注销+关闭。
    job.empty = True
    registry.terminate_all()
    assert not registry._processes
    assert job.close_calls == 1
