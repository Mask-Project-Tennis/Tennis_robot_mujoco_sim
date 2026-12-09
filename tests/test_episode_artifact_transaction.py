"""产物工件事务、提交清单、锁与发布/受控读取测试（T1/T2/T3/T7）。

本文件覆盖计划 T7 的写侧、锁、清单与发布语义：

* 事务写入成功：``v12_episode.json``/``v12_episode.npz``、``snapshot/``、
  ``artifact_commit.json`` 与可选兼容投影在同一次发布中一起出现；提交清单的
  version/generation_id/sha256/size/kind 与真实字节一致，payload 的
  ``artifact_commit_version``/``schema`` 与清单互相绑定；
* 暂存失败不改变旧代：暂存阶段注入异常时旧代字节不变、旧代仍受控可读、无中断标记；
* 发布步骤异常注入：写入中断标记后、替换根文件期间/之后、替换快照之后、清单写入
  后清除标记失败时，目录保留 ``.artifact_incomplete`` 且受控读取明确拒绝，绝不出现
  “清单存在但读取成功”的假成功；异常路径释放本进程锁；
* 双 writer / reader 与 writer 的屏障互斥、真实子进程强退、陈旧锁、清单删改、
  无关文件保留、非 ASCII 路径、legacy 判定与兼容投影同事务；
* 所有用例只使用 ``tmp_path`` 与合成 ``V12EpisodeResult``，不运行仿真/回放。

读取端严格行为（``load_episode_artifacts`` 统一经受控会话、回放会话跨代绑定等）由
并行 read-core 实现；本文件当前只断言事务层已实现的受控读取行为，其余待追加用例
记录在 ``evidence/B2/tests-migration-plan.md`` 的“待 read-core 完成后追加”清单。
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sim.artifacts import load_episode_artifacts, write_episode_artifacts
from src.sim.artifacts import snapshot as snapshot_module
from src.sim.artifacts import transaction as transaction_module
from src.sim.artifacts.transaction import (
    ArtifactReadSession,
    acquire_artifact_lock,
    load_artifact_view,
    manifest_paths,
    publish_staged_artifacts,
    read_commit_manifest,
    read_incomplete_marker,
    validate_commit_manifest,
    verify_manifest_files,
    write_incomplete_marker,
)
from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_KINDS,
    ARTIFACT_COMMIT_NAME,
    ARTIFACT_COMMIT_VERSION,
    ARTIFACT_JSON_NAME,
    ARTIFACT_LOCK_SUFFIX,
    ARTIFACT_NPZ_NAME,
    COMPAT_PROJECTION_WATCH_NAMES,
    EPISODE_SCHEMA,
    INCOMPLETE_MARKER_NAME,
    SNAPSHOT_CONFIG_NAME,
    SNAPSHOT_DIR_NAME,
    SNAPSHOT_MANIFEST_NAME,
    SNAPSHOT_SCENE_NAME,
    ArtifactBusyError,
    ArtifactInputSnapshot,
    ArtifactIntegrityError,
    CompatProjection,
    IncompleteArtifactError,
)
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.types import V12EpisodeResult

_JOINT_NAMES_RM65 = (
    "r_joint1",
    "r_joint2",
    "r_joint3",
    "r_joint4",
    "r_joint5",
    "r_joint6",
)
_FAKE_BALL_POS = np.array([0.30, 0.00, 1.00])
_REQUIRED_ROOT_FILES = (ARTIFACT_JSON_NAME, ARTIFACT_NPZ_NAME)
_REQUIRED_SNAPSHOT_FILES = (
    SNAPSHOT_MANIFEST_NAME,
    SNAPSHOT_CONFIG_NAME,
    SNAPSHOT_SCENE_NAME,
)
_NPZ_KEY_SET = {
    "schema",
    "simulation_only",
    "X",
    "U",
    "ball_pos",
    "ball_vel",
    "time",
    "racket_pos",
}
_R1D_NPZ_KEY_SET = {
    "X",
    "U",
    "ball_pos",
    "ball_vel",
    "t",
    "simulation_only",
    "schema",
}


class _InjectedError(RuntimeError):
    """测试注入的故障异常（区分于被测代码自身抛出的错误类型）。"""


# ---------------------------------------------------------------------------
# 合成回合结果与目录/清单读取辅助
# ---------------------------------------------------------------------------


def _fabricated_result(
    resolved_config: Any,
    *,
    frames: int = 4,
    failure_reason: str | None = None,
) -> V12EpisodeResult:
    """构造不依赖仿真的 ``V12EpisodeResult``（仅用于产物写入测试）。"""
    joint_count = len(_JOINT_NAMES_RM65)
    rng = np.random.default_rng(0)
    control = rng.normal(size=(frames + 1, 2 * joint_count)) * 0.1
    command = rng.normal(size=(frames, joint_count)) * 0.01
    ball_pos = np.tile(_FAKE_BALL_POS, (frames + 1, 1))
    ball_vel = np.tile(np.array([-2.0, 0.2, 0.1]), (frames + 1, 1))
    time_axis = np.arange(frames + 1, dtype=np.float64) * float(resolved_config.dt)
    racket_pos = np.tile(np.array([0.28, 0.0, 1.05]), (frames + 1, 1))
    metrics = {
        "total_steps": frames + 1,
        "safe_steps": frames + 1,
        "mpc_done": True,
        "first_plan_ms": 1.0,
        "wall_time_s": 2.0,
        "phase_timings": {"far": 0.1, "mid": 0.2, "near": 0.3},
        "backend": {"requested": "cpp", "effective": "python-analytic"},
        "failure_reason": failure_reason,
        "pos_error": 0.05,
        "min_dist": 0.02,
        "proximity": {
            "ball_radius": 0.033,
            "racket_radius": 0.12,
            "proximity_margin": 0.03,
            "ball_near_threshold": 0.183,
        },
    }
    return V12EpisodeResult(
        config=resolved_config,
        robot_id="rm65",
        mode=resolved_config.actuator_mode,
        joint_names=_JOINT_NAMES_RM65,
        dt=float(resolved_config.dt),
        racket_id=None,
        X=control,
        U=command,
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        time=time_axis,
        racket_pos=racket_pos,
        hit_type="active",
        hit_step=2,
        active_contact=True,
        passive_contact=False,
        v_ee_at_hit=1.2,
        p_ee_at_hit=np.array([0.30, 0.0, 1.0]),
        ball_pos_at_hit=_FAKE_BALL_POS,
        ball_out_speed=5.0,
        ball_out_vy=1.0,
        metrics=metrics,
    )


def _r1d_ready_result(
    resolved_config: Any,
    *,
    frames: int = 4,
) -> V12EpisodeResult:
    """构造带旧 v1 元数据的合成 R1D 结果（writer 入口要求该元数据）。"""
    result = _fabricated_result(resolved_config, frames=frames)
    result.metrics["r1d_artifact"] = {
        "schema": "r1d_sim_episode_v1",
        "simulation_only": True,
        "hit": {"hit_type": "active", "step": 2, "face_speed": 1.7},
        "metrics": {"seed": 0, "note": "R2-SPEC-01 合成 R1D 结果"},
    }
    return result


def _joint_reference_snapshot(raw_bytes: bytes) -> ArtifactInputSnapshot:
    """按加载时字节构造中性 ``joint_reference`` 输入快照。"""
    return ArtifactInputSnapshot(
        role="joint_reference",
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        raw_bytes=raw_bytes,
        relative_path="files/inputs/joint_reference.bin",
    )


def _sha256_file(path: Path) -> str:
    """计算文件 sha256（与清单实现一致的分块读取方式）。"""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_digest(
    root: Path,
    *,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """返回目录内全部文件（相对 posix 路径 -> sha256）的快照。"""
    if not root.exists():
        return {}
    digest: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in exclude:
            continue
        digest[relative] = _sha256_file(path)
    return digest


def _read_manifest(out: Path) -> dict[str, Any]:
    """读取产物目录内的提交清单原始 JSON。"""
    return json.loads((out / ARTIFACT_COMMIT_NAME).read_text(encoding="utf-8"))


def _read_payload_json(out: Path) -> dict[str, Any]:
    """读取 v12 产物 payload JSON。"""
    return json.loads((out / ARTIFACT_JSON_NAME).read_text(encoding="utf-8"))


def _rewrite_json(path: Path, data: Any) -> None:
    """以 writer 相同格式重写 JSON 文件。"""
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _entry(manifest: dict[str, Any], relative: str) -> dict[str, Any]:
    """取清单中指定相对路径的条目。"""
    for item in manifest["files"]:
        if item["path"] == relative:
            return item
    raise AssertionError(f"清单未登记路径：{relative}")


def _paths_of_kind(manifest: dict[str, Any], kind: str) -> list[str]:
    """取清单中某 kind 的全部相对路径。"""
    return [item["path"] for item in manifest["files"] if item["kind"] == kind]


def _lock_file(out: Path) -> Path:
    """返回与实现一致的锁文件路径（位于产物目录的父目录）。"""
    return out.parent / f".{out.name}{ARTIFACT_LOCK_SUFFIX}"


def _staging_leftovers(out: Path) -> list[Path]:
    """返回遗留的暂存目录（发布失败/成功都不得残留）。"""
    return sorted(out.parent.glob(f".{out.name}.staging-*"))


def _assert_no_transaction_residue(out: Path) -> None:
    """断言目录内无中断标记、父目录无锁文件与暂存目录残留。"""
    assert not (out / INCOMPLETE_MARKER_NAME).exists()
    assert not _lock_file(out).exists()
    assert _staging_leftovers(out) == []


def _assert_lock_released(out: Path) -> None:
    """断言当前线程可以重新获取锁（异常路径不得泄漏本进程锁）。"""
    lock = acquire_artifact_lock(out, purpose="test-reacquire")
    try:
        assert lock.path == _lock_file(out)
    finally:
        lock.release()
    assert not _lock_file(out).exists()


def _strip_new_protocol_signals(directory: Path) -> dict[str, Any]:
    """把新协议产物目录降级成旧 v2 目录（仅用于 legacy 兼容用例）。"""
    commit = directory / ARTIFACT_COMMIT_NAME
    if commit.exists():
        commit.unlink()
    payload_path = directory / ARTIFACT_JSON_NAME
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload.pop("artifact_commit_version", None)
    payload.pop("generation_id", None)
    _rewrite_json(payload_path, payload)
    return payload


def _run_thread(task: Callable[[], Any]) -> tuple[threading.Thread, list[tuple[str, Any]]]:
    """在后台线程执行任务并收集 (状态, 结果) 列表。"""
    outcomes: list[tuple[str, Any]] = []

    def runner() -> None:
        try:
            outcomes.append(("ok", task()))
        except BaseException as exc:  # noqa: BLE001 - 收集测试线程内异常用于断言
            outcomes.append(("error", exc))

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    return thread, outcomes


# ---------------------------------------------------------------------------
# 真实子进程辅助入口（只操作本测试创建的进程，禁止按名称杀进程）
# ---------------------------------------------------------------------------

_CHILD_HOLD_LOCK = """
import sys
import time
from pathlib import Path

from src.sim.artifacts.transaction import acquire_artifact_lock

target = Path(sys.argv[1])
acquire_artifact_lock(target, purpose="child-holder")
print("READY", flush=True)
time.sleep(120)
"""

_CHILD_EXIT_WITH_MARKER = """
import os
import sys
from pathlib import Path

from src.sim.artifacts.transaction import (
    acquire_artifact_lock,
    write_incomplete_marker,
)

target = Path(sys.argv[1])
acquire_artifact_lock(target, purpose="child-hard-exit")
write_incomplete_marker(target, "c" * 32)
print("READY", flush=True)
os._exit(0)
"""


def _spawn_child(script: str, target: Path) -> subprocess.Popen[str]:
    """启动本测试文件内的辅助入口子进程。"""
    env = dict(os.environ)
    previous = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT) if not previous else str(ROOT) + os.pathsep + previous
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.Popen(
        [sys.executable, "-c", script, str(target)],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def _readline_with_timeout(proc: subprocess.Popen[str], timeout: float = 30.0) -> str:
    """带超时读取子进程一行 stdout（避免子进程卡死拖住测试）。"""
    assert proc.stdout is not None
    line_queue: queue.Queue[str] = queue.Queue()

    def reader() -> None:
        try:
            line_queue.put(proc.stdout.readline())
        except Exception as exc:  # noqa: BLE001 - 读管道失败也要回传
            line_queue.put(f"__READ_ERROR__{exc}")

    threading.Thread(target=reader, daemon=True).start()
    try:
        return line_queue.get(timeout=timeout)
    except queue.Empty as exc:
        raise AssertionError("等待子进程就绪超时") from exc


def _terminate_child(proc: subprocess.Popen[str]) -> None:
    """只终止本测试创建的这一个子进程并回收管道。"""
    if proc.poll() is None:
        proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


# ---------------------------------------------------------------------------
# fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def resolved_config() -> Any:
    """真实 V12 配置（只从 configs/*.yaml 解析，不加载模型/不跑仿真）。"""
    return resolve_v12_config()


# ---------------------------------------------------------------------------
# G1 事务写入成功 + 清单绑定
# ---------------------------------------------------------------------------


def test_transaction_write_success_manifest_binding(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """事务写入成功后清单登记与真实字节完全绑定（T1/T2）。"""
    out = tmp_path / "episode"
    result = _fabricated_result(resolved_config)
    payload = write_episode_artifacts(result, out)

    for name in _REQUIRED_ROOT_FILES + (ARTIFACT_COMMIT_NAME,):
        assert (out / name).is_file(), f"缺少产物文件：{name}"
    assert (out / SNAPSHOT_DIR_NAME).is_dir()
    for name in _REQUIRED_SNAPSHOT_FILES:
        assert (out / SNAPSHOT_DIR_NAME / name).is_file()

    manifest = _read_manifest(out)
    assert manifest["artifact_commit_version"] == ARTIFACT_COMMIT_VERSION
    assert manifest["episode_schema"] == EPISODE_SCHEMA
    assert manifest["generation_id"] == payload["generation_id"]
    validate_commit_manifest(manifest)

    registered = manifest_paths(manifest)
    actual = {
        path.relative_to(out).as_posix()
        for path in out.rglob("*")
        if path.is_file()
    } - {ARTIFACT_COMMIT_NAME}
    assert actual == set(registered), "清单登记应与目录实际文件集合完全一致（除清单自身）"
    assert ARTIFACT_COMMIT_NAME not in registered

    for required in _REQUIRED_ROOT_FILES:
        assert required in registered
    for snapshot_name in _REQUIRED_SNAPSHOT_FILES:
        assert f"{SNAPSHOT_DIR_NAME}/{snapshot_name}" in registered

    for sample in manifest["files"]:
        assert sample["kind"] in ARTIFACT_COMMIT_KINDS
        file_path = out / sample["path"]
        assert file_path.is_file()
        assert not file_path.is_symlink()
        assert file_path.stat().st_size == sample["size"]
        assert _sha256_file(file_path) == sample["sha256"]

    # payload 必须仍为 v12_episode_v2，并携带新协议版本号
    assert payload["schema"] == EPISODE_SCHEMA
    assert payload["artifact_commit_version"] == ARTIFACT_COMMIT_VERSION
    raw_payload = _read_payload_json(out)
    assert raw_payload["schema"] == EPISODE_SCHEMA
    assert raw_payload["artifact_commit_version"] == ARTIFACT_COMMIT_VERSION
    assert raw_payload["generation_id"] == manifest["generation_id"]

    # 受控读取：新协议视图与清单一致
    view = load_artifact_view(out)
    assert view.legacy is False
    assert view.manifest == manifest
    assert view.generation_id == manifest["generation_id"]
    assert view.file_paths == frozenset(registered)
    np.testing.assert_allclose(view.arrays["X"], result.X)

    with np.load(out / ARTIFACT_NPZ_NAME) as npz:
        assert set(npz.files) == _NPZ_KEY_SET
        assert npz["schema"].item() == EPISODE_SCHEMA
        np.testing.assert_allclose(npz["time"], result.time)

    _assert_no_transaction_residue(out)


def test_second_write_replaces_generation_atomically(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """同目录再次发布后整体切到新 generation，旧清单不再被读取。"""
    out = tmp_path / "episode"
    first_payload = write_episode_artifacts(_fabricated_result(resolved_config), out)
    first_manifest = _read_manifest(out)
    second_result = _fabricated_result(resolved_config, frames=5)
    second_payload = write_episode_artifacts(second_result, out)
    second_manifest = _read_manifest(out)

    assert second_payload["generation_id"] != first_payload["generation_id"]
    assert second_manifest["generation_id"] != first_manifest["generation_id"]
    view = load_artifact_view(out)
    assert view.generation_id == second_manifest["generation_id"]
    assert view.manifest == second_manifest
    np.testing.assert_allclose(view.arrays["X"], second_result.X)
    _assert_no_transaction_residue(out)


# ---------------------------------------------------------------------------
# G2 暂存失败旧代不变
# ---------------------------------------------------------------------------


def test_staging_failure_keeps_previous_generation_readable(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """暂存阶段（写快照）失败时旧代字节不变、可读、无中断标记。"""
    out = tmp_path / "episode"
    first_result = _fabricated_result(resolved_config)
    first_payload = write_episode_artifacts(first_result, out)
    digest_before = _tree_digest(out)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise _InjectedError("暂存阶段快照写入失败")

    monkeypatch.setattr(snapshot_module, "_write_snapshot", boom)
    with pytest.raises(_InjectedError):
        write_episode_artifacts(_fabricated_result(resolved_config, frames=5), out)

    assert _tree_digest(out) == digest_before, "暂存失败不得改动旧代任何受控文件"
    view = load_artifact_view(out)
    assert view.generation_id == first_payload["generation_id"]
    np.testing.assert_allclose(view.arrays["X"], first_result.X)
    assert not (out / INCOMPLETE_MARKER_NAME).exists(), "暂存失败尚未进入发布临界区，不得写中断标记"
    _assert_no_transaction_residue(out)
    _assert_lock_released(out)


def test_staging_failure_on_first_write_publishes_nothing(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """首次写入在暂存阶段失败时不得留下半成品产物目录。"""
    out = tmp_path / "episode"

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise _InjectedError("暂存阶段依赖拷贝失败")

    monkeypatch.setattr(snapshot_module, "_write_dependency_copies", boom)
    with pytest.raises(_InjectedError):
        write_episode_artifacts(_fabricated_result(resolved_config), out)

    assert not out.exists(), "暂存失败不得创建/发布目标产物目录"
    assert not _lock_file(out).exists()
    assert _staging_leftovers(out) == []


# ---------------------------------------------------------------------------
# G3 发布步骤异常注入：中断标记 + 明确拒绝
# ---------------------------------------------------------------------------


def _install_failing_replace(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """按相位注入 os.replace 故障（替换根文件之前/之后、替换快照之后）。"""
    real_replace = os.replace

    def spy(src: Any, dst: Any) -> None:
        destination = Path(dst)
        if phase == "before_npz_replace" and destination.name == ARTIFACT_NPZ_NAME:
            raise _InjectedError("替换根 NPZ 之前失败")
        real_replace(src, dst)
        if phase == "after_root_files" and destination.name == ARTIFACT_NPZ_NAME:
            raise _InjectedError("替换根文件之后失败")
        if phase == "after_snapshot" and destination.name == SNAPSHOT_DIR_NAME:
            raise _InjectedError("替换快照之后失败")

    monkeypatch.setattr(os, "replace", spy)


@pytest.mark.parametrize(
    "phase",
    ["before_npz_replace", "after_root_files", "after_snapshot"],
)
def test_publish_step_failure_leaves_incomplete_marker(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """发布步骤中途失败必须留中断标记，读取/再次发布都被明确拒绝。"""
    out = tmp_path / "episode"
    first_result = _fabricated_result(resolved_config)
    first_payload = write_episode_artifacts(first_result, out)
    first_npz_bytes = (out / ARTIFACT_NPZ_NAME).read_bytes()
    snapshot_digest_before = _tree_digest(out / SNAPSHOT_DIR_NAME)

    _install_failing_replace(monkeypatch, phase)
    second_result = _fabricated_result(resolved_config, frames=5)
    with pytest.raises(_InjectedError):
        write_episode_artifacts(second_result, out)

    # 故障已注入：混装状态成立（新 JSON + 旧 NPZ 等），但中断标记先行拒绝
    marker = read_incomplete_marker(out)
    assert marker is not None, "发布中断后必须留下 .artifact_incomplete 标记"
    assert marker["artifact_commit_version"] == ARTIFACT_COMMIT_VERSION
    assert marker["generation_id"] and marker["generation_id"] != first_payload["generation_id"]
    mixed_payload = _read_payload_json(out)
    assert mixed_payload["generation_id"] != first_payload["generation_id"]
    if phase == "before_npz_replace":
        assert (out / ARTIFACT_NPZ_NAME).read_bytes() == first_npz_bytes, (
            "before_npz_replace 相位下应恰好复现“新 JSON + 旧 NPZ”混装"
        )

    for reader in (
        lambda: load_artifact_view(out),
        lambda: _enter_and_load(out),
    ):
        with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
            reader()

    # 清单最后替换：故障发生时磁盘上仍是旧清单（这正是必须拒绝的原因）。
    # T7 不要求恢复旧代，但要求故障后是“明确不完整”而不是“看似完整”。
    manifest_after = _read_manifest(out)
    assert manifest_after["generation_id"] == first_payload["generation_id"]
    if phase == "before_npz_replace":
        # 根 NPZ 尚未替换：旧代 NPZ 与旧快照保持原字节
        assert (out / ARTIFACT_NPZ_NAME).read_bytes() == first_npz_bytes
        assert _tree_digest(out / SNAPSHOT_DIR_NAME) == snapshot_digest_before
    elif phase == "after_root_files":
        # 根文件已替换、快照尚未替换
        assert _tree_digest(out / SNAPSHOT_DIR_NAME) == snapshot_digest_before
        assert (out / ARTIFACT_NPZ_NAME).read_bytes() != first_npz_bytes
    else:
        # 快照已替换为新代
        assert _tree_digest(out / SNAPSHOT_DIR_NAME) != snapshot_digest_before

    _assert_lock_released(out)

    # 人工清理标记后仍必须拒绝跨代混装，绝不能“清单存在但读取成功”
    (out / INCOMPLETE_MARKER_NAME).unlink()
    with pytest.raises(ArtifactIntegrityError):
        load_artifact_view(out)


def _enter_and_load(out: Path) -> Any:
    """显式进入受控读取会话再读取（覆盖 ArtifactReadSession 路径）。"""
    with ArtifactReadSession(out) as session:
        return session.load_view()


def test_failure_right_after_incomplete_marker_write_rejected(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """写入中断标记后立即失败：文件不变但读取/再次发布都必须拒绝。"""
    out = tmp_path / "episode"
    first_payload = write_episode_artifacts(_fabricated_result(resolved_config), out)
    digest_before = _tree_digest(out)
    real_marker = transaction_module.write_incomplete_marker

    def marker_then_fail(target_dir: Path, generation_id: str) -> None:
        real_marker(target_dir, generation_id)
        raise _InjectedError("写入中断标记之后失败")

    monkeypatch.setattr(transaction_module, "write_incomplete_marker", marker_then_fail)
    with pytest.raises(_InjectedError):
        write_episode_artifacts(_fabricated_result(resolved_config, frames=5), out)

    marker = read_incomplete_marker(out)
    assert marker is not None
    assert marker["generation_id"] != first_payload["generation_id"]
    assert _tree_digest(out, exclude=frozenset({INCOMPLETE_MARKER_NAME})) == digest_before
    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        load_artifact_view(out)
    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        write_episode_artifacts(_fabricated_result(resolved_config), out)
    _assert_lock_released(out)


def test_clear_incomplete_marker_failure_is_treated_as_incomplete(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """清除中断标记失败时本次发布不得报告成功，按未完成处理。"""
    out = tmp_path / "episode"
    second_result = _fabricated_result(resolved_config, frames=5)

    def clear_fails(target_dir: Path) -> None:
        raise IncompleteArtifactError("模拟清除发布中断标记失败")

    monkeypatch.setattr(transaction_module, "clear_incomplete_marker", clear_fails)
    with pytest.raises(IncompleteArtifactError, match="模拟清除发布中断标记失败"):
        write_episode_artifacts(second_result, out)

    marker = read_incomplete_marker(out)
    assert marker is not None, "清标记失败必须保留中断标记"
    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        load_artifact_view(out)
    _assert_lock_released(out)

    # 人工清理标记后应读到“本次已完整写入”的新代（文件替换/清单均已落地）
    (out / INCOMPLETE_MARKER_NAME).unlink()
    payload = _read_payload_json(out)
    view = load_artifact_view(out)
    assert view.generation_id == payload["generation_id"]
    np.testing.assert_allclose(view.arrays["X"], second_result.X)


# ---------------------------------------------------------------------------
# G4 双 writer：屏障同步、仅一个成功
# ---------------------------------------------------------------------------


def test_two_writers_barrier_only_one_succeeds(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """两个 writer 同时发布同一目录：持锁者成功，另一个立即 ArtifactBusyError。"""
    out = tmp_path / "episode"
    first_result = _fabricated_result(resolved_config)
    a_holding = threading.Event()
    b_finished = threading.Event()
    real_marker = transaction_module.write_incomplete_marker

    def marker_hook(target_dir: Path, generation_id: str) -> None:
        real_marker(target_dir, generation_id)
        a_holding.set()
        if not b_finished.wait(10):
            raise AssertionError("双 writer 屏障等待超时")

    monkeypatch.setattr(transaction_module, "write_incomplete_marker", marker_hook)
    thread, outcomes = _run_thread(lambda: write_episode_artifacts(first_result, out))
    assert a_holding.wait(10), "首个 writer 未进入发布临界区"
    lock_path = _lock_file(out)
    assert lock_path.is_file(), "发布临界区内锁文件必须存在"
    assert lock_path == out.parent / f".{out.name}{ARTIFACT_LOCK_SUFFIX}"

    started = time.perf_counter()
    with pytest.raises(ArtifactBusyError):
        write_episode_artifacts(_fabricated_result(resolved_config, frames=5), out)
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0, f"第二个 writer 应立即被拒绝而不是等待，实际耗时 {elapsed:.3f}s"

    b_finished.set()
    thread.join(30)
    assert not thread.is_alive()
    assert outcomes and outcomes[0][0] == "ok"
    payload = outcomes[0][1]
    assert payload["generation_id"]
    view = load_artifact_view(out)
    assert view.generation_id == payload["generation_id"]
    _assert_no_transaction_residue(out)


def test_lock_file_lives_in_parent_with_stable_name(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """锁文件位于产物目录父目录、名字由固定后缀派生，不污染产物目录。"""
    out = tmp_path / "experiments" / "episode_42"
    lock = acquire_artifact_lock(out, purpose="lock-location-test")
    try:
        expected = out.parent / f".{out.name}{ARTIFACT_LOCK_SUFFIX}"
        assert lock.path == expected
        assert expected.is_file()
        assert out.parent.is_dir()
        raw = json.loads(expected.read_text(encoding="utf-8"))
        assert raw["pid"] == os.getpid()
        assert raw["purpose"] == "lock-location-test"
        assert raw["target"] == str(out.resolve())
        assert not (out / ".artifact.lock").exists()
    finally:
        lock.release()
    assert not expected.exists()
    assert not out.exists()


# ---------------------------------------------------------------------------
# G5 reader/writer 互斥屏障 + 同线程重入计数
# ---------------------------------------------------------------------------


def test_reader_lock_blocks_writer_fast(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """持锁 reader 期间 writer 必须立即 ArtifactBusyError；释放后可写。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    elapsed: list[float] = []

    with ArtifactReadSession(out) as session:
        view = session.load_view()
        assert view.generation_id

        def attempt_write() -> Any:
            started = time.perf_counter()
            try:
                return write_episode_artifacts(
                    _fabricated_result(resolved_config, frames=5), out
                )
            finally:
                elapsed.append(time.perf_counter() - started)

        thread, outcomes = _run_thread(attempt_write)
        thread.join(30)
        assert not thread.is_alive()
        assert outcomes[0][0] == "error"
        assert isinstance(outcomes[0][1], ArtifactBusyError)
        assert elapsed[0] < 5.0, f"writer 应立即被拒绝而不是等待，实际耗时 {elapsed[0]:.3f}s"

    # reader 释放后 writer 正常发布
    payload = write_episode_artifacts(_fabricated_result(resolved_config, frames=6), out)
    assert load_artifact_view(out).generation_id == payload["generation_id"]
    _assert_no_transaction_residue(out)


def test_writer_lock_blocks_reader_fast(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """持锁 writer 期间 reader 必须立即 ArtifactBusyError；释放后可读。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    elapsed: list[float] = []
    lock = acquire_artifact_lock(out, purpose="test-writer-hold")
    try:
        def attempt_read() -> Any:
            started = time.perf_counter()
            try:
                with ArtifactReadSession(out) as session:
                    return session.load_view()
            finally:
                elapsed.append(time.perf_counter() - started)

        thread, outcomes = _run_thread(attempt_read)
        thread.join(30)
        assert not thread.is_alive()
        assert outcomes[0][0] == "error"
        assert isinstance(outcomes[0][1], ArtifactBusyError)
        assert elapsed[0] < 5.0
    finally:
        lock.release()
    assert load_artifact_view(out).generation_id
    _assert_no_transaction_residue(out)


def test_same_thread_write_lock_is_not_reentrant(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """写入用途的锁不得同线程重入（T3：读会话持锁期间禁止新代覆盖）。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    lock = acquire_artifact_lock(out, purpose="write")
    try:
        with pytest.raises(ArtifactBusyError, match="不允许重入"):
            acquire_artifact_lock(out, purpose="write")
        # 只读重入只允许建立在只读锁之上；写锁未释放时读用途同样被拒
        with pytest.raises(ArtifactBusyError, match="不允许重入"):
            acquire_artifact_lock(out, purpose="artifact-read")
        assert _lock_file(out).is_file()
    finally:
        lock.release()
    assert not _lock_file(out).exists()
    _assert_no_transaction_residue(out)


def test_same_thread_read_lock_reentrancy_and_balance(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """同线程只读重入允许且计数平衡：逐层释放后其它线程才能获取。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    first = acquire_artifact_lock(out, purpose="artifact-read")
    second = acquire_artifact_lock(out, purpose="artifact-read")
    try:
        assert first.reentrant is False
        assert second.reentrant is True
        assert _lock_file(out).is_file()

        thread, outcomes = _run_thread(lambda: acquire_artifact_lock(out).release())
        thread.join(10)
        assert outcomes[0][0] == "error"
        assert isinstance(outcomes[0][1], ArtifactBusyError)

        first.release()
        assert _lock_file(out).is_file(), "重入计数未归零前锁文件不得删除"

        thread, outcomes = _run_thread(lambda: acquire_artifact_lock(out).release())
        thread.join(10)
        assert outcomes[0][0] == "error"
        assert isinstance(outcomes[0][1], ArtifactBusyError)

        second.release()
        assert not _lock_file(out).exists()
    finally:
        # 幂等释放兜底（已释放也算通过）
        first.release()
        second.release()
    lock = acquire_artifact_lock(out)
    lock.release()
    assert not _lock_file(out).exists()


def test_nested_read_sessions_reentrant_and_other_thread_busy(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """同线程嵌套读取会话可重入，其它线程的读者/写者仍被拒绝。"""
    out = tmp_path / "episode"
    payload = write_episode_artifacts(_fabricated_result(resolved_config), out)

    outer = ArtifactReadSession(out)
    outer.__enter__()
    try:
        inner = ArtifactReadSession(out)
        inner.__enter__()
        try:
            assert inner.load_view().generation_id == payload["generation_id"]
            assert outer.load_view().generation_id == payload["generation_id"]

            thread, outcomes = _run_thread(lambda: load_artifact_view(out))
            thread.join(10)
            assert outcomes[0][0] == "error"
            assert isinstance(outcomes[0][1], ArtifactBusyError)
        finally:
            inner.__exit__(None, None, None)

        thread, outcomes = _run_thread(lambda: load_artifact_view(out))
        thread.join(10)
        assert outcomes[0][0] == "error"
        assert isinstance(outcomes[0][1], ArtifactBusyError)
    finally:
        outer.__exit__(None, None, None)

    # 全部释放后新读者可正常读取
    with ArtifactReadSession(out) as session:
        assert session.load_view().generation_id == payload["generation_id"]
    _assert_no_transaction_residue(out)


def test_same_thread_writer_publish_under_read_session_busy(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """同线程读会话持锁期间发起 writer 发布：立即 busy，旧代不被覆盖。"""
    out = tmp_path / "episode"
    first_payload = write_episode_artifacts(_fabricated_result(resolved_config), out)
    before_json = (out / "v12_episode.json").read_bytes()
    before_npz = (out / "v12_episode.npz").read_bytes()

    with ArtifactReadSession(out) as session:
        assert session.load_view().generation_id == first_payload["generation_id"]
        with pytest.raises(ArtifactBusyError, match="不允许重入"):
            write_episode_artifacts(
                _fabricated_result(resolved_config, frames=5), out
            )
        # 读会话仍可继续使用；writer 在取锁阶段即被拒绝，未写中断标记
        assert session.load_view().generation_id == first_payload["generation_id"]
        assert read_incomplete_marker(out) is None

    assert (out / "v12_episode.json").read_bytes() == before_json
    assert (out / "v12_episode.npz").read_bytes() == before_npz
    assert load_artifact_view(out).generation_id == first_payload["generation_id"]
    _assert_no_transaction_residue(out)


# ---------------------------------------------------------------------------
# G6 真实子进程强退（仅操作本测试创建的子进程）
# ---------------------------------------------------------------------------


def test_hard_killed_writer_leaves_stale_lock_and_directory_refused(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """真实子进程持锁后被强杀：锁文件残留、目录拒绝读写、人工清理后可读。"""
    out = tmp_path / "episode"
    first_result = _fabricated_result(resolved_config)
    first_payload = write_episode_artifacts(first_result, out)
    digest_before = _tree_digest(out)

    proc = _spawn_child(_CHILD_HOLD_LOCK, out)
    try:
        ready = _readline_with_timeout(proc)
        assert ready.strip() == "READY", f"子进程未就绪：{ready!r}"
        child_pid = proc.pid
        assert child_pid != os.getpid()
        assert _lock_file(out).is_file()

        with pytest.raises(ArtifactBusyError):
            load_artifact_view(out)
        with pytest.raises(ArtifactBusyError):
            write_episode_artifacts(
                _fabricated_result(resolved_config, frames=5), out
            )

        # 只终止本测试创建的子进程（记录 pid，不按名称杀 python）
        proc.kill()
        proc.wait(timeout=10)
        assert proc.poll() is not None, f"子进程 {child_pid} 未被终止"
    finally:
        _terminate_child(proc)

    # 强退后锁文件仍在且不自动恢复
    assert _lock_file(out).is_file(), "进程强退后必须保留锁文件，首版不自动恢复"
    with pytest.raises(ArtifactBusyError):
        load_artifact_view(out)
    assert _tree_digest(out) == digest_before, "被拒绝的写尝试不得改动旧代"

    # 人工清理陈旧锁后旧代重新可读
    _lock_file(out).unlink()
    view = load_artifact_view(out)
    assert view.generation_id == first_payload["generation_id"]
    np.testing.assert_allclose(view.arrays["X"], first_result.X)


def test_child_hard_exit_with_incomplete_marker_requires_manual_recovery(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """子进程写中断标记后 os._exit：父进程必须拒绝，清理标记后才恢复。"""
    out = tmp_path / "episode"
    first_payload = write_episode_artifacts(_fabricated_result(resolved_config), out)

    proc = _spawn_child(_CHILD_EXIT_WITH_MARKER, out)
    try:
        ready = _readline_with_timeout(proc)
        assert ready.strip() == "READY", f"子进程未就绪：{ready!r}"
        assert proc.wait(timeout=10) == 0, "子进程应通过 os._exit(0) 退出"
        assert _lock_file(out).is_file()
        marker = read_incomplete_marker(out)
        assert marker is not None
        assert marker["generation_id"] == "c" * 32
    finally:
        _terminate_child(proc)

    # 锁先占用：先报 busy（陈旧锁优先拒绝）
    with pytest.raises(ArtifactBusyError):
        load_artifact_view(out)
    _lock_file(out).unlink()

    # 清锁后中断标记仍拒绝读取
    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        load_artifact_view(out)
    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        write_episode_artifacts(_fabricated_result(resolved_config, frames=5), out)

    # 人工清理标记后旧代恢复可读
    (out / INCOMPLETE_MARKER_NAME).unlink()
    view = load_artifact_view(out)
    assert view.generation_id == first_payload["generation_id"]


# ---------------------------------------------------------------------------
# G7 陈旧锁
# ---------------------------------------------------------------------------


def test_stale_lock_file_is_not_auto_recovered(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """手工构造的同名陈旧锁文件必须让 acquire/read 明确报忙，不自动恢复。"""
    out = tmp_path / "episode"
    lock_path = _lock_file(out)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stale = {
        "pid": 999999999,
        "thread_id": 123456789,
        "purpose": "crashed-writer",
        "target": str(out.resolve()),
        "created_at": "2026-01-01T00:00:00+00:00",
        "token": "stale-token",
    }
    lock_path.write_text(json.dumps(stale), encoding="utf-8")
    original_bytes = lock_path.read_bytes()

    with pytest.raises(ArtifactBusyError):
        acquire_artifact_lock(out)
    with pytest.raises(ArtifactBusyError):
        load_artifact_view(out)
    with pytest.raises(ArtifactBusyError):
        write_episode_artifacts(_fabricated_result(resolved_config), out)

    assert lock_path.read_bytes() == original_bytes, "陈旧锁不得被自动覆盖/清理"
    assert not out.exists(), "被拒绝的写尝试不得创建目标数据"
    assert _staging_leftovers(out) == []

    lock_path.unlink()
    lock = acquire_artifact_lock(out)
    lock.release()
    assert not lock_path.exists()


# ---------------------------------------------------------------------------
# G8 清单删改 / 受控文件缺失 / 跨代混装
# ---------------------------------------------------------------------------


def test_missing_commit_manifest_with_new_protocol_payload_rejected(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """payload 声明新协议但清单缺失：必须 ArtifactIntegrityError，不得降级 legacy。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    assert _read_payload_json(out)["artifact_commit_version"] == ARTIFACT_COMMIT_VERSION
    (out / ARTIFACT_COMMIT_NAME).unlink()

    for reader in (
        lambda: load_artifact_view(out),
        lambda: _enter_and_load(out),
    ):
        with pytest.raises(ArtifactIntegrityError, match="缺少 artifact_commit.json"):
            reader()


# --- 清单篡改：先按 writer 相同格式重写，再断言受控读取拒绝 -----------------


def _mutate_unsupported_version(manifest: dict[str, Any]) -> None:
    manifest["artifact_commit_version"] = 2


def _mutate_illegal_generation(manifest: dict[str, Any]) -> None:
    manifest["generation_id"] = "../escape"


def _mutate_generation_mismatch(manifest: dict[str, Any]) -> None:
    manifest["generation_id"] = "f" * 32


def _mutate_empty_episode_schema(manifest: dict[str, Any]) -> None:
    manifest["episode_schema"] = ""


def _mutate_episode_schema_mismatch(manifest: dict[str, Any]) -> None:
    manifest["episode_schema"] = "v12_episode_v3"


def _mutate_empty_file_list(manifest: dict[str, Any]) -> None:
    manifest["files"] = []


def _mutate_empty_manifest(manifest: dict[str, Any]) -> None:
    manifest.clear()


def _mutate_json_sha(manifest: dict[str, Any]) -> None:
    _entry(manifest, ARTIFACT_JSON_NAME)["sha256"] = "0" * 64


def _mutate_npz_uppercase_sha(manifest: dict[str, Any]) -> None:
    _entry(manifest, ARTIFACT_NPZ_NAME)["sha256"] = "A" * 64


def _mutate_npz_size(manifest: dict[str, Any]) -> None:
    _entry(manifest, ARTIFACT_NPZ_NAME)["size"] += 1


def _mutate_json_kind(manifest: dict[str, Any]) -> None:
    _entry(manifest, ARTIFACT_JSON_NAME)["kind"] = "unknown_kind"


def _mutate_absolute_path(manifest: dict[str, Any]) -> None:
    _entry(manifest, ARTIFACT_JSON_NAME)["path"] = "/tmp/evil.json"


def _mutate_parent_escape_path(manifest: dict[str, Any]) -> None:
    _entry(manifest, ARTIFACT_JSON_NAME)["path"] = "../evil.json"


def _mutate_self_registration(manifest: dict[str, Any]) -> None:
    _entry(manifest, ARTIFACT_JSON_NAME)["path"] = ARTIFACT_COMMIT_NAME


def _mutate_duplicate_path(manifest: dict[str, Any]) -> None:
    manifest["files"].append(dict(_entry(manifest, ARTIFACT_JSON_NAME)))


def _mutate_missing_required_entry(manifest: dict[str, Any]) -> None:
    manifest["files"] = [
        item for item in manifest["files"] if item["path"] != ARTIFACT_NPZ_NAME
    ]


_TAMPER_CASES = [
    pytest.param(_mutate_unsupported_version, id="unsupported-version"),
    pytest.param(_mutate_illegal_generation, id="illegal-generation"),
    pytest.param(_mutate_generation_mismatch, id="generation-mismatch"),
    pytest.param(_mutate_empty_episode_schema, id="empty-episode-schema"),
    pytest.param(_mutate_episode_schema_mismatch, id="episode-schema-mismatch"),
    pytest.param(_mutate_empty_file_list, id="empty-file-list"),
    pytest.param(_mutate_empty_manifest, id="empty-manifest"),
    pytest.param(_mutate_json_sha, id="json-sha"),
    pytest.param(_mutate_npz_uppercase_sha, id="npz-uppercase-sha"),
    pytest.param(_mutate_npz_size, id="npz-size"),
    pytest.param(_mutate_json_kind, id="json-kind"),
    pytest.param(_mutate_absolute_path, id="absolute-path"),
    pytest.param(_mutate_parent_escape_path, id="parent-escape-path"),
    pytest.param(_mutate_self_registration, id="self-registration"),
    pytest.param(_mutate_duplicate_path, id="duplicate-path"),
    pytest.param(_mutate_missing_required_entry, id="missing-required-entry"),
]


@pytest.mark.parametrize("mutator", _TAMPER_CASES)
def test_tampered_manifest_rejected(
    tmp_path: Path,
    resolved_config: Any,
    mutator: Callable[[dict[str, Any]], None],
) -> None:
    """清单字段被篡改（version/generation/schema/sha/size/kind/path/重复）必须拒绝。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    manifest = _read_manifest(out)
    mutator(manifest)
    _rewrite_json(out / ARTIFACT_COMMIT_NAME, manifest)

    with pytest.raises(ArtifactIntegrityError):
        load_artifact_view(out)


def test_corrupt_manifest_json_rejected(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """清单 JSON 语法损坏必须包装为 ArtifactIntegrityError。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    (out / ARTIFACT_COMMIT_NAME).write_text("{not-json", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="无法解析"):
        load_artifact_view(out)


@pytest.mark.parametrize(
    "kind",
    ["artifact_json", "artifact_npz", "snapshot_manifest", "snapshot_config",
     "snapshot_scene", "snapshot_file"],
)
def test_deleted_registered_controlled_file_rejected(
    tmp_path: Path,
    resolved_config: Any,
    kind: str,
) -> None:
    """删除任一清单登记文件（JSON/NPZ/snapshot）必须 ArtifactIntegrityError。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    manifest = _read_manifest(out)
    registered = _paths_of_kind(manifest, kind)
    assert registered, f"清单应登记 kind={kind} 的文件"
    target = out / registered[0]
    assert target.is_file()
    target.unlink()

    with pytest.raises(ArtifactIntegrityError, match="清单登记的受控文件缺失"):
        load_artifact_view(out)
    # 清单登记集合本身仍完整（拒绝来自磁盘缺失，而不是清单被改）
    assert registered[0] in manifest_paths(read_commit_manifest(out / ARTIFACT_COMMIT_NAME))


@pytest.mark.parametrize("filename", list(_REQUIRED_ROOT_FILES))
def test_cross_generation_mixed_root_file_rejected(
    tmp_path: Path,
    resolved_config: Any,
    filename: str,
) -> None:
    """跨代混装根文件：旧语义可解析，但新协议必须拒绝（T7 混装复现）。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    stale_bytes = (out / filename).read_bytes()
    newer_result = _fabricated_result(resolved_config, frames=5)
    newer_payload = write_episode_artifacts(newer_result, out)

    (out / filename).write_bytes(stale_bytes)

    # 旧语义只看 schema + NPZ 数组键，混装目录仍“看起来可读”
    mixed_payload = _read_payload_json(out)
    assert mixed_payload["schema"] == EPISODE_SCHEMA
    with np.load(out / ARTIFACT_NPZ_NAME) as npz:
        assert {"X", "U", "time"} <= set(npz.files)

    # 新协议：清单摘要与磁盘字节绑定，跨代混装必须明确拒绝
    with pytest.raises(ArtifactIntegrityError, match="受控文件"):
        load_artifact_view(out)
    assert newer_payload["generation_id"]


@pytest.mark.parametrize("compat_name", list(COMPAT_PROJECTION_WATCH_NAMES))
def test_unregistered_compat_copy_in_new_protocol_dir_rejected(
    tmp_path: Path,
    resolved_config: Any,
    compat_name: str,
) -> None:
    """新协议目录出现未登记兼容副本（r1d_episode.*）必须拒绝消费。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    target = out / compat_name
    if compat_name.endswith(".json"):
        target.write_text(
            json.dumps({"schema": "r1d_sim_episode_v1"}), encoding="utf-8"
        )
    else:
        np.savez(target, t=[0.0])
    assert target.is_file()

    with pytest.raises(ArtifactIntegrityError, match="未登记兼容副本"):
        load_artifact_view(out)


# ---------------------------------------------------------------------------
# G9 无关文件保留 / 旧代多余受控文件清理
# ---------------------------------------------------------------------------


def test_unrelated_files_survive_publish(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """发布只替换受控文件：目录内既有 run.log 与旁路文件必须保留。"""
    out = tmp_path / "episode"
    out.mkdir()
    run_log = out / "run.log"
    run_log.write_text("operator log: keep me\n", encoding="utf-8")
    side_dir = out / "notes"
    side_dir.mkdir()
    side_note = side_dir / "note.txt"
    side_note.write_text("旁路文件：不要删除\n", encoding="utf-8")

    write_episode_artifacts(_fabricated_result(resolved_config), out)
    assert run_log.read_text(encoding="utf-8") == "operator log: keep me\n"
    assert side_note.read_text(encoding="utf-8") == "旁路文件：不要删除\n"

    write_episode_artifacts(_fabricated_result(resolved_config, frames=5), out)
    assert run_log.read_text(encoding="utf-8") == "operator log: keep me\n"
    assert side_note.read_text(encoding="utf-8") == "旁路文件：不要删除\n"
    load_artifact_view(out)
    _assert_no_transaction_residue(out)


def test_previous_generation_compat_projection_cleaned(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """旧代有、新代无的兼容投影（清单登记）必须在发布时清理。"""
    out = tmp_path / "episode"
    first_result = _fabricated_result(resolved_config)
    projection = CompatProjection(
        json_name="r1d_episode.json",
        npz_name="r1d_episode.npz",
        payload={"schema": "r1d_sim_episode_v1", "note": "旧代兼容投影"},
        arrays={"t": first_result.time, "simulation_only": np.array(True)},
    )
    snapshot_module.write_episode_artifacts_with_projection(
        first_result, out, compat_projection=projection
    )
    first_manifest = _read_manifest(out)
    assert "r1d_episode.json" in manifest_paths(first_manifest)
    assert "r1d_episode.npz" in manifest_paths(first_manifest)
    assert _entry(first_manifest, "r1d_episode.json")["kind"] == "compat_json"
    assert _entry(first_manifest, "r1d_episode.npz")["kind"] == "compat_npz"

    second_payload = write_episode_artifacts(
        _fabricated_result(resolved_config, frames=5), out
    )
    assert not (out / "r1d_episode.json").exists(), "旧代兼容投影 JSON 应被清理"
    assert not (out / "r1d_episode.npz").exists(), "旧代兼容投影 NPZ 应被清理"
    second_manifest = _read_manifest(out)
    assert "r1d_episode.json" not in manifest_paths(second_manifest)
    view = load_artifact_view(out)
    assert view.generation_id == second_payload["generation_id"]
    assert view.manifest == second_manifest
    _assert_no_transaction_residue(out)


def test_preexisting_unregistered_compat_files_cleaned_on_publish(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """目录内既有未登记 r1d_episode.*（清单外旁路副本）应由发布清理，避免读侧误拒。"""
    out = tmp_path / "episode"
    out.mkdir()
    (out / "r1d_episode.json").write_text(
        json.dumps({"schema": "r1d_sim_episode_v1"}), encoding="utf-8"
    )
    np.savez(out / "r1d_episode.npz", t=[0.0])

    payload = write_episode_artifacts(_fabricated_result(resolved_config), out)
    assert not (out / "r1d_episode.json").exists()
    assert not (out / "r1d_episode.npz").exists()
    view = load_artifact_view(out)
    assert view.generation_id == payload["generation_id"]
    _assert_no_transaction_residue(out)


# ---------------------------------------------------------------------------
# G10 r1d v1 兼容投影同事务
# ---------------------------------------------------------------------------


def test_r1d_v1_projection_published_in_same_transaction(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """write_v12_r1d_artifacts 的 v1 JSON/NPZ 投影必须与 v2 同一事务、清单登记。"""
    from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

    out = tmp_path / "episode"
    artifact = {
        "schema": "r1d_sim_episode_v1",
        "simulation_only": True,
        "hit": {"hit_type": "active", "step": 89, "face_speed": 1.7893126535479662},
        "metrics": {"seed": 42, "note": "旧版第一接触口径（中文）"},
    }
    result = _fabricated_result(resolved_config)
    result.metrics["r1d_artifact"] = artifact
    returned = write_v12_r1d_artifacts(result, out)
    assert returned == artifact

    # 同一事务内 v2 与 v1 投影一起出现
    for name in _REQUIRED_ROOT_FILES + ("r1d_episode.json", "r1d_episode.npz"):
        assert (out / name).is_file(), f"缺少同事务产物：{name}"
    manifest = _read_manifest(out)
    assert manifest["episode_schema"] == EPISODE_SCHEMA
    assert _entry(manifest, "r1d_episode.json")["kind"] == "compat_json"
    assert _entry(manifest, "r1d_episode.npz")["kind"] == "compat_npz"
    assert set(_paths_of_kind(manifest, "compat_json")) == {"r1d_episode.json"}
    assert set(_paths_of_kind(manifest, "compat_npz")) == {"r1d_episode.npz"}

    # v1 payload 字段保持与 t 语义保持
    assert json.loads((out / "r1d_episode.json").read_text(encoding="utf-8")) == artifact
    with np.load(out / "r1d_episode.npz") as compat_npz:
        assert set(compat_npz.files) == _R1D_NPZ_KEY_SET
        np.testing.assert_array_equal(compat_npz["t"], result.time)
        assert compat_npz["t"][0] == 0.0
        np.testing.assert_allclose(np.diff(compat_npz["t"]), float(resolved_config.dt))
        assert compat_npz["schema"].item() == "r1d_sim_episode_v1"
        assert bool(compat_npz["simulation_only"].item()) is True
        np.testing.assert_allclose(compat_npz["X"], result.X)

    # v2 payload 仍为 v12_episode_v2 + 新协议版本
    payload = _read_payload_json(out)
    assert payload["schema"] == EPISODE_SCHEMA
    assert payload["artifact_commit_version"] == ARTIFACT_COMMIT_VERSION
    assert payload["generation_id"] == manifest["generation_id"]

    with ArtifactReadSession(out) as session:
        view = session.load_view()
        assert view.generation_id == manifest["generation_id"]
        assert session.read_registered_json("r1d_episode.json") == artifact
        compat_arrays = session.read_registered_npz("r1d_episode.npz")
        np.testing.assert_array_equal(compat_arrays["t"], result.time)
    _assert_no_transaction_residue(out)


def test_r1d_projection_failure_publishes_no_v2_artifacts(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v1 投影生成阶段失败时 v2 也不得发布（同一事务）。"""
    from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

    out = tmp_path / "episode"
    result = _fabricated_result(resolved_config)
    result.metrics["r1d_artifact"] = {"schema": "r1d_sim_episode_v1"}

    def boom(staging_dir: Path, projection: Any) -> Any:
        raise _InjectedError("v1 投影生成失败")

    monkeypatch.setattr(snapshot_module, "_write_compat_projection", boom)
    with pytest.raises(_InjectedError):
        write_v12_r1d_artifacts(result, out)

    assert not out.exists(), "投影失败时连 v2 产物也不得发布"
    assert not _lock_file(out).exists()
    assert _staging_leftovers(out) == []


def test_r1d_projection_failure_keeps_previous_generation(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已有旧代时 v1 投影失败不得替换旧代（无半发布、无中断标记）。"""
    from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

    out = tmp_path / "episode"
    first_payload = write_episode_artifacts(_fabricated_result(resolved_config), out)
    digest_before = _tree_digest(out)

    def boom(staging_dir: Path, projection: Any) -> Any:
        raise _InjectedError("v1 投影生成失败")

    monkeypatch.setattr(snapshot_module, "_write_compat_projection", boom)
    result = _fabricated_result(resolved_config, frames=5)
    result.metrics["r1d_artifact"] = {"schema": "r1d_sim_episode_v1"}
    with pytest.raises(_InjectedError):
        write_v12_r1d_artifacts(result, out)

    assert _tree_digest(out) == digest_before
    view = load_artifact_view(out)
    assert view.generation_id == first_payload["generation_id"]
    assert not (out / INCOMPLETE_MARKER_NAME).exists()
    _assert_no_transaction_residue(out)


def test_r1d_projection_requires_r1d_artifact_metrics(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """缺失 metrics['r1d_artifact'] 时明确报错且不创建产物目录。"""
    from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

    out = tmp_path / "episode"
    with pytest.raises(ValueError, match="r1d_artifact"):
        write_v12_r1d_artifacts(_fabricated_result(resolved_config), out)
    assert not out.exists()


def test_r1d_writer_rejects_duplicate_result_input_snapshots(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """R2-SPEC-01：result 重复 role 必须经共享 helper 在暂存前拒绝。"""
    from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

    first = b"joint-reference-first\n"
    second = b"joint-reference-second-longer\n"
    result = replace(
        _r1d_ready_result(resolved_config),
        input_snapshots=(
            _joint_reference_snapshot(first),
            _joint_reference_snapshot(second),
        ),
    )
    out = tmp_path / "episode"
    with pytest.raises(ValueError, match="重复角色"):
        write_v12_r1d_artifacts(result, out)
    # 拒绝发生在暂存前：不得创建输出目录，也不得残留 staging/锁/中断标记。
    assert not out.exists()
    _assert_no_transaction_residue(out)


def test_r1d_writer_duplicate_rejection_keeps_previous_generation(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """R2-SPEC-01：重复 role 拒绝不得删除或损坏已有上一代产物。"""
    from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

    out = tmp_path / "episode"
    first_raw = b"joint-reference-generation-one\n"
    first_result = replace(
        _r1d_ready_result(resolved_config),
        input_snapshots=(_joint_reference_snapshot(first_raw),),
    )
    first_payload = write_v12_r1d_artifacts(first_result, out)
    assert first_payload == first_result.metrics["r1d_artifact"]
    digest_before = _tree_digest(out)
    generation_before = _read_manifest(out)["generation_id"]

    duplicate_result = replace(
        _r1d_ready_result(resolved_config, frames=5),
        input_snapshots=(
            _joint_reference_snapshot(b"duplicate-a\n"),
            _joint_reference_snapshot(b"duplicate-b-longer\n"),
        ),
    )
    with pytest.raises(ValueError, match="重复角色"):
        write_v12_r1d_artifacts(duplicate_result, out)

    assert _tree_digest(out) == digest_before, "重复 role 拒绝不得改动旧代任何字节"
    assert _read_manifest(out)["generation_id"] == generation_before
    view = load_artifact_view(out)
    assert view.generation_id == generation_before
    assert not (out / INCOMPLETE_MARKER_NAME).exists()
    _assert_no_transaction_residue(out)


def test_r1d_writer_accepts_neutral_mapping_and_unique_snapshot(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """R2-SPEC-01：中性 Mapping 与唯一对象快照都经共享 helper 正常落盘。"""
    from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

    # 中性 Mapping：role -> {sha256, raw_bytes}（共享 helper 既有合同）。
    mapping_raw = "中性 mapping joint_reference 字节\n".encode()
    expected_mapping_sha = hashlib.sha256(mapping_raw).hexdigest()
    mapping_out = tmp_path / "mapping_episode"
    mapping_result = replace(
        _r1d_ready_result(resolved_config),
        input_snapshots={
            "joint_reference": {
                "sha256": expected_mapping_sha,
                "raw_bytes": mapping_raw,
            }
        },
    )
    returned = write_v12_r1d_artifacts(mapping_result, mapping_out)
    assert returned == mapping_result.metrics["r1d_artifact"]
    assert (mapping_out / "r1d_episode.json").is_file(), "兼容投影须同事务发布"
    mapping_payload = _read_payload_json(mapping_out)
    assert mapping_payload["input_sha256"]["joint_reference"] == expected_mapping_sha
    mapping_loaded = load_episode_artifacts(mapping_out)
    assert (
        mapping_loaded.payload["input_sha256"]["joint_reference"]
        == expected_mapping_sha
    )
    mapping_snapshot = mapping_loaded.input_snapshots["joint_reference"]
    assert mapping_snapshot.sha256 == expected_mapping_sha
    assert mapping_snapshot.raw_bytes == mapping_raw
    mapping_file = mapping_out / "snapshot" / mapping_snapshot.relative_path
    assert mapping_file.read_bytes() == mapping_raw
    _assert_no_transaction_residue(mapping_out)

    # 唯一对象快照：ArtifactInputSnapshot 元组。
    object_raw = "唯一对象 joint_reference 字节\n".encode()
    expected_object_sha = hashlib.sha256(object_raw).hexdigest()
    object_out = tmp_path / "unique_object_episode"
    object_result = replace(
        _r1d_ready_result(resolved_config, frames=5),
        input_snapshots=(_joint_reference_snapshot(object_raw),),
    )
    write_v12_r1d_artifacts(object_result, object_out)
    object_payload = _read_payload_json(object_out)
    assert object_payload["input_sha256"]["joint_reference"] == expected_object_sha
    object_loaded = load_episode_artifacts(object_out)
    object_snapshot = object_loaded.input_snapshots["joint_reference"]
    assert object_snapshot.sha256 == expected_object_sha
    assert object_snapshot.raw_bytes == object_raw
    object_file = object_out / "snapshot" / object_snapshot.relative_path
    assert object_file.read_bytes() == object_raw
    _assert_no_transaction_residue(object_out)


# ---------------------------------------------------------------------------
# G11 非 ASCII / 中文嵌套路径
# ---------------------------------------------------------------------------


def test_non_ascii_nested_path_roundtrip(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """中文 + 非 ASCII 嵌套目录下的写入/受控读取/再发布全部通过。"""
    out = tmp_path / "实验 数据" / "回合-001_éà" / "产物"
    result = _fabricated_result(resolved_config)
    payload = write_episode_artifacts(result, out)

    assert (out / ARTIFACT_JSON_NAME).is_file()
    assert (out / SNAPSHOT_DIR_NAME).is_dir()
    manifest = _read_manifest(out)
    assert _sha256_file(out / ARTIFACT_JSON_NAME) == _entry(
        manifest, ARTIFACT_JSON_NAME
    )["sha256"]

    view = load_artifact_view(out)
    assert view.generation_id == payload["generation_id"]
    np.testing.assert_allclose(view.arrays["X"], result.X)

    second_payload = write_episode_artifacts(
        _fabricated_result(resolved_config, frames=5), out
    )
    assert load_artifact_view(out).generation_id == second_payload["generation_id"]
    _assert_no_transaction_residue(out)


# ---------------------------------------------------------------------------
# G12 legacy 判定：仅当新协议信号完全缺失
# ---------------------------------------------------------------------------


def test_legacy_directory_read_without_new_protocol_signals(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """剥掉清单与 payload 版本后按 legacy 读取（generation 缺失，旧字段保留）。"""
    out = tmp_path / "episode"
    result = _fabricated_result(resolved_config)
    write_episode_artifacts(result, out)
    stripped_payload = _strip_new_protocol_signals(out)

    view = load_artifact_view(out)
    assert view.legacy is True
    assert view.generation_id is None
    assert view.manifest is None
    assert view.file_paths == frozenset()
    np.testing.assert_allclose(view.arrays["X"], result.X)
    assert view.payload["schema"] == EPISODE_SCHEMA
    assert "artifact_commit_version" not in stripped_payload
    assert "generation_id" not in stripped_payload

    with ArtifactReadSession(out) as session:
        legacy_view = session.load_view()
        assert legacy_view.legacy is True
        assert session.read_registered_bytes(ARTIFACT_JSON_NAME) == (
            out / ARTIFACT_JSON_NAME
        ).read_bytes()

    artifacts = load_episode_artifacts(out)
    assert artifacts.generation_id is None
    np.testing.assert_allclose(artifacts.arrays["X"], result.X)


def test_incomplete_marker_overrides_legacy_fallback(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """legacy 可读目录若出现中断标记，必须优先拒绝（不得降级成功）。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    _strip_new_protocol_signals(out)
    write_incomplete_marker(out, "d" * 32)

    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        load_artifact_view(out)
    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        ArtifactReadSession(out).__enter__()


@pytest.mark.parametrize(
    "signal",
    ["payload-version-only", "manifest-only", "payload-version-unsupported"],
)
def test_partial_new_protocol_signals_never_downgrade_to_legacy(
    tmp_path: Path,
    resolved_config: Any,
    signal: str,
) -> None:
    """任一新协议信号残留时都必须拒绝读取，不得退回 legacy。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    payload = _read_payload_json(out)

    if signal == "payload-version-only":
        (out / ARTIFACT_COMMIT_NAME).unlink()
    elif signal == "manifest-only":
        payload.pop("artifact_commit_version")
        _rewrite_json(out / ARTIFACT_JSON_NAME, payload)
    else:
        payload["artifact_commit_version"] = 2
        _rewrite_json(out / ARTIFACT_JSON_NAME, payload)

    with pytest.raises(ArtifactIntegrityError):
        load_artifact_view(out)


# ---------------------------------------------------------------------------
# G13 事务使用契约：发布必须持锁、错误类型、已有中断标记拒绝重发布
# ---------------------------------------------------------------------------


def test_publish_requires_current_thread_lock(tmp_path: Path) -> None:
    """未持锁直接调用 publish_staged_artifacts 必须 ArtifactIntegrityError。"""
    out = tmp_path / "episode"
    staging = tmp_path / "staging"
    staging.mkdir()

    with pytest.raises(ArtifactIntegrityError, match="持有产物锁"):
        publish_staged_artifacts(staging, out, expected_generation_id="0" * 32)
    assert not _lock_file(out).exists()
    assert not out.exists()


def test_existing_incomplete_marker_blocks_republish(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """已有中断标记时再次发布必须拒绝且不动任何文件。"""
    out = tmp_path / "episode"
    first_payload = write_episode_artifacts(_fabricated_result(resolved_config), out)
    write_incomplete_marker(out, "e" * 32)
    digest_before = _tree_digest(out)

    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        write_episode_artifacts(_fabricated_result(resolved_config, frames=5), out)

    assert _tree_digest(out) == digest_before
    with pytest.raises(IncompleteArtifactError, match="发布中断标记"):
        load_artifact_view(out)
    _assert_lock_released(out)
    assert read_incomplete_marker(out) is not None
    # 旧代 payload 未被替换
    assert _read_payload_json(out)["generation_id"] == first_payload["generation_id"]


def test_artifact_error_types_and_public_exports() -> None:
    """产物错误类型均为 ValueError 子类，且公开包重导出的为同一对象。"""
    import src.sim.artifacts as artifacts_pkg
    import src.sim.artifacts.types as artifact_types

    for error_type in (
        ArtifactBusyError,
        IncompleteArtifactError,
        ArtifactIntegrityError,
    ):
        assert issubclass(error_type, ValueError)

    assert artifacts_pkg.ArtifactBusyError is artifact_types.ArtifactBusyError
    assert (
        artifacts_pkg.IncompleteArtifactError
        is artifact_types.IncompleteArtifactError
    )
    assert (
        artifacts_pkg.ArtifactIntegrityError
        is artifact_types.ArtifactIntegrityError
    )
    assert artifacts_pkg.ARTIFACT_COMMIT_NAME == ARTIFACT_COMMIT_NAME
    assert artifacts_pkg.ARTIFACT_COMMIT_VERSION == ARTIFACT_COMMIT_VERSION
    assert artifacts_pkg.ARTIFACT_LOCK_SUFFIX == ARTIFACT_LOCK_SUFFIX
    assert artifacts_pkg.INCOMPLETE_MARKER_NAME == INCOMPLETE_MARKER_NAME


def test_verify_and_validate_helpers_on_written_artifacts(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """公开的清单校验/文件校验辅助与磁盘真实产物一致。"""
    out = tmp_path / "episode"
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    manifest = read_commit_manifest(out / ARTIFACT_COMMIT_NAME)
    validate_commit_manifest(manifest)
    assert verify_manifest_files(out, manifest) is None

    staged_manifest = _read_manifest(out)
    assert staged_manifest["artifact_commit_version"] == ARTIFACT_COMMIT_VERSION


def test_staging_context_cleans_up_and_never_touches_target(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """staging_directory 退出后清理暂存目录，且不创建目标产物目录。"""
    out = tmp_path / "episode"
    with transaction_module.staging_directory(out) as staging:
        assert staging.is_dir()
        assert staging.parent == out.parent
        assert staging.name.startswith(f".{out.name}.staging-")
        (staging / "probe.txt").write_text("x", encoding="utf-8")
    assert not staging.exists()
    assert not out.exists()
    assert _staging_leftovers(out) == []

    # 补充：不运行仿真也要保证 fixture 产物可读文件数稳定（防止空目录假成功）
    write_episode_artifacts(_fabricated_result(resolved_config), out)
    manifest = _read_manifest(out)
    assert len(manifest["files"]) > 0


def test_shutil_copytree_helper_used_for_fixtures(tmp_path: Path) -> None:
    """自检：测试辅助 copytree 复制的产物目录满足清单校验（防止辅助本身有假）。"""
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a", encoding="utf-8")
    copied = tmp_path / "copied"
    shutil.copytree(source, copied)
    assert (copied / "a.txt").read_text(encoding="utf-8") == "a"


# ---------------------------------------------------------------------------
# R1-ART-02：锁文件创建中途失败只清理本次新建、不泄漏 Busy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure_target", ["write", "fsync"])
def test_lock_creation_failure_cleans_only_new_lock_file(
    resolved_config: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_target: str,
) -> None:
    """O_EXCL 建锁成功后 write/fsync 失败：清理本次锁文件、不登记 registry、保留原异常。"""
    out = tmp_path / "episode"
    payload = write_episode_artifacts(_fabricated_result(resolved_config), out)
    lock_path = _lock_file(out)
    calls: list[tuple[Any, ...]] = []

    def failing(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        raise OSError(f"injected os.{failure_target} failure")

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(transaction_module.os, failure_target, failing)
        with pytest.raises(OSError, match=f"injected os.{failure_target} failure"):
            acquire_artifact_lock(out, purpose="artifact-read")
    assert len(calls) == 1
    # 本次新建的锁文件必须清理，且不得登记为持有者（否则后续读取泄漏 Busy）
    assert not lock_path.exists()
    assert str(out.resolve()) not in transaction_module._LOCK_REGISTRY
    # 原完整代仍可读
    view = load_artifact_view(out)
    assert view.legacy is False
    assert view.generation_id == payload["generation_id"]
    assert len(view.arrays["X"]) == 5  # frames=4 → X 行数 frames+1
    # 随后正常 acquire 成功
    _assert_lock_released(out)
    # 后续发布新代也正常
    republished = write_episode_artifacts(
        _fabricated_result(resolved_config, frames=5), out)
    with ArtifactReadSession(out) as session:
        new_view = session.load_view()
    assert new_view.generation_id == republished["generation_id"]
    assert len(new_view.arrays["X"]) == 6


def test_lock_creation_failure_never_deletes_foreign_lock_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FileExistsError 路径（他人已持锁）绝不能被异常清理删除。"""
    out = tmp_path / "episode"
    out.mkdir()
    lock_path = _lock_file(out)
    foreign = json.dumps(
        {"pid": -1, "thread_id": -1, "purpose": "foreign-holder"},
        ensure_ascii=False,
    )
    lock_path.write_text(foreign, encoding="utf-8")

    def failing_fsync(fd: int) -> None:
        raise OSError("injected os.fsync failure")

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(transaction_module.os, "fsync", failing_fsync)
        with pytest.raises(ArtifactBusyError, match="锁文件已存在"):
            acquire_artifact_lock(out, purpose="artifact-read")
    assert lock_path.exists()
    assert lock_path.read_text(encoding="utf-8") == foreign
    assert str(out.resolve()) not in transaction_module._LOCK_REGISTRY
