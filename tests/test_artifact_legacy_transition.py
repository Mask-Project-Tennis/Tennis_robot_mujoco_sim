"""R1-01：legacy→新代覆盖窗口的产物读取互斥与损坏协议判据回归测试。

背景（R1-ART-01）：旧实现先 ``has_protocol_signal`` 判断格式，再另行打开文件
裸读；真实 writer 在 legacy 目录上发布新代时，consumer 可能读到
``legacy=True`` 的旧数组同时 writer 已进入发布（存在中断标记/写锁）。
本文件用真实 writer（``write_episode_artifacts``）与 ``threading.Event`` 屏障
复现该窗口，验证修复后：

* 格式探测与完整物化读取处于同一个 artifact 读锁范围内，读锁存活期间真实
  writer 只能得到 ``ArtifactBusyError``，consumer 绝不返回旧代混合数据；
* writer 发布期间 consumer 明确 busy，发布完成后恢复到完整新代；
* ``artifact_commit_version`` 键存在但值为 null/未知/缺清单时，consumer 与
  core（``load_artifact_view``）都拒绝，不再静默降级 legacy；
* 实际 consumer（paper_smoke metrics、collect_fig_assets、resume 汇总）同样
  走受控入口并拒绝损坏产物；
* 旧格式独立 NPZ 的祖先探测也在读锁内完成。

所有用例只用 ``tmp_path`` 与合成 ``V12EpisodeResult``，不运行仿真/回放。
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_episode_artifact_transaction import (
    _fabricated_result,
    _run_thread,
    _strip_new_protocol_signals,
)

from scripts.exp import collect_fig_assets as collect_module
from scripts.exp.paper_smoke import artifacts as paper_artifacts
from scripts.exp.paper_smoke import resume as resume_module
from src.sim.artifacts import (
    ARTIFACT_JSON_NAME,
    ArtifactBusyError,
    ArtifactIntegrityError,
    consumer_io,
    load_artifact_view,
    write_episode_artifacts,
)
from src.sim.artifacts import transaction as transaction_module
from src.sim.artifacts.consumer_io import (
    has_protocol_signal,
    load_legacy_episode_npz,
    open_consumer_artifacts,
)
from src.sim.artifacts.types import (
    ARTIFACT_LOCK_SUFFIX,
    ARTIFACT_NPZ_NAME,
    INCOMPLETE_MARKER_NAME,
)
from src.sim.configuration.resolution import resolve_v12_config


@pytest.fixture(scope="module")
def resolved_config() -> Any:
    """真实 V12 配置（只从 configs/*.yaml 解析，不加载模型/不跑仿真）。"""
    return resolve_v12_config()


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _publish(
    config: Any,
    output_dir: Path,
    *,
    frames: int = 4,
) -> dict[str, Any]:
    """用真实 writer 发布一版产物并返回 payload。"""
    return write_episode_artifacts(
        _fabricated_result(config, frames=frames), output_dir)


def _legacy_dir(
    tmp_path: Path,
    config: Any,
    *,
    frames: int = 3,
) -> tuple[Path, dict[str, Any]]:
    """构造真正的旧格式目录（真实 writer 发布后剥离新协议信号）。"""
    out = tmp_path / "episode"
    _publish(config, out, frames=frames)
    payload = _strip_new_protocol_signals(out)
    assert has_protocol_signal(out) is False
    return out, payload


def _lock_file(out: Path) -> Path:
    """与实现一致的锁文件路径（位于产物目录的父目录）。"""
    return out.parent / f".{out.name}{ARTIFACT_LOCK_SUFFIX}"


def _write_payload_json(out: Path, payload: dict[str, Any]) -> None:
    """以 writer 相同 JSON 格式重写 payload 文件。"""
    (out / ARTIFACT_JSON_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _corrupt_commit_version(out: Path, value: Any) -> dict[str, Any]:
    """剥离协议信号后，把 artifact_commit_version 键写成指定值。"""
    payload = _strip_new_protocol_signals(out)
    payload["artifact_commit_version"] = value
    _write_payload_json(out, payload)
    return payload


def _patch_signal_probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    wrapper: Any,
) -> None:
    """把 consumer 侧可能存在的 has_protocol_signal 全部替换成探针。

    旧实现里各 consumer 模块直接 ``from ... import has_protocol_signal``，
    因此需要同时替换模块属性才能复现旧窗口；修复后这些属性会消失，
    只保留 ``consumer_io`` 上的一处入口。
    """
    for module in (consumer_io, paper_artifacts, collect_module, resume_module):
        if getattr(module, "has_protocol_signal", None) is not None:
            monkeypatch.setattr(module, "has_protocol_signal", wrapper)


# ---------------------------------------------------------------------------
# 结构约束：探测与完整读取必须在同一个 artifact 读锁内
# ---------------------------------------------------------------------------


def test_legacy_detection_happens_under_read_lock(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """legacy 目录的格式探测必须已持有该目录的读锁（旧实现先探测后加锁）。"""
    out, _payload = _legacy_dir(tmp_path, resolved_config)
    real_signal = consumer_io.has_protocol_signal
    probes: list[Path] = []

    def wrapper(path: Any) -> bool:
        probes.append(Path(path))
        assert str(out.resolve()) in transaction_module._LOCK_REGISTRY, (
            "格式探测发生在读锁之外：旧实现先 has_protocol_signal 再裸读"
        )
        return real_signal(path)

    monkeypatch.setattr(consumer_io, "has_protocol_signal", wrapper)
    with open_consumer_artifacts(out) as access:
        assert access.legacy is True
        # 完整物化读取同样发生在锁内（payload/arrays 已就绪）
        assert access.payload is not None
        assert access.arrays is not None
        assert str(out.resolve()) in transaction_module._LOCK_REGISTRY
    assert probes, "consumer 未探测格式"
    # 退出后锁必须释放
    assert str(out.resolve()) not in transaction_module._LOCK_REGISTRY
    assert not _lock_file(out).exists()


def test_legacy_view_holds_lock_and_blocks_real_writer(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """legacy 读取会话存活期间，真实 writer 立即 busy，绝不覆盖正在读的旧代。"""
    out, payload = _legacy_dir(tmp_path, resolved_config)
    new_result = _fabricated_result(resolved_config, frames=5)
    with open_consumer_artifacts(out) as access:
        assert access.legacy is True
        assert access.payload == payload
        assert _lock_file(out).exists()
        assert str(out.resolve()) in transaction_module._LOCK_REGISTRY
        thread, outcomes = _run_thread(
            lambda: write_episode_artifacts(new_result, out))
        thread.join(30.0)
        assert not thread.is_alive()
        assert outcomes and outcomes[0][0] == "error"
        assert isinstance(outcomes[0][1], ArtifactBusyError)
        # 读到的仍是完整旧代（旧 writer 被互斥挡住，目录未被改动）
        assert has_protocol_signal(out) is False
        assert len(access.arrays["X"]) == 4  # frames=3 -> 4 行
    # 释放后 writer 才能发布新代
    new_payload = write_episode_artifacts(new_result, out)
    with open_consumer_artifacts(out) as access:
        assert access.legacy is False
        assert access.payload is not None
        assert access.payload["generation_id"] == new_payload["generation_id"]
        assert len(access.arrays["X"]) == 6  # frames=5 -> 6 行


def test_consumer_busy_while_real_writer_publishes(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实 writer 发布到一半（已持写锁、已写中断标记）时 consumer 必须 busy。"""
    out, _payload = _legacy_dir(tmp_path, resolved_config)
    new_result = _fabricated_result(resolved_config, frames=5)
    paused = threading.Event()
    release = threading.Event()
    real_replace = transaction_module.os.replace

    def replace_wrapper(src: Any, dst: Any) -> None:
        if Path(dst) == out / ARTIFACT_JSON_NAME and not paused.is_set():
            paused.set()
            release.wait(30.0)
        return real_replace(src, dst)

    monkeypatch.setattr(transaction_module.os, "replace", replace_wrapper)
    thread, outcomes = _run_thread(
        lambda: write_episode_artifacts(new_result, out))
    try:
        assert paused.wait(30.0), "真实 writer 未进入发布阶段"
        # 发布中断标记已由 writer 写入，consumer 必须明确 busy
        assert (out / INCOMPLETE_MARKER_NAME).exists()
        with pytest.raises(ArtifactBusyError), open_consumer_artifacts(out):
            pass
    finally:
        release.set()
        thread.join(30.0)
    assert outcomes and outcomes[0][0] == "ok"
    payload = outcomes[0][1]
    with open_consumer_artifacts(out) as access:
        assert access.legacy is False
        assert access.payload is not None
        assert access.payload["generation_id"] == payload["generation_id"]
        assert len(access.arrays["X"]) == 6
        assert not (out / INCOMPLETE_MARKER_NAME).exists()


# ---------------------------------------------------------------------------
# R1-ART-01 原始窗口：探测与读取之间被真实覆盖
# ---------------------------------------------------------------------------


def test_consumer_never_mixes_legacy_arrays_with_writer_publish(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """复现审查窗口：探测返回 legacy 后 writer 进入发布，consumer 不得读到旧混合数据。"""
    out, _payload = _legacy_dir(tmp_path, resolved_config)
    new_result = _fabricated_result(resolved_config, frames=5)
    go = threading.Event()
    writer_in_publish = threading.Event()
    writer_paused = threading.Event()
    observed_writer_in_publish = threading.Event()
    release = threading.Event()
    real_signal = consumer_io.has_protocol_signal
    real_replace = transaction_module.os.replace

    def signal_wrapper(path: Any) -> bool:
        value = real_signal(path)
        if Path(path).resolve() != out.resolve():
            return value
        if str(out.resolve()) in transaction_module._LOCK_REGISTRY:
            # 修复后：探测时已持读锁，writer 无法进入发布，无需等待
            return value
        # 旧实现：探测发生在锁外，放行 writer 并等它进入发布阶段
        go.set()
        writer_in_publish.wait(10.0)
        observed_writer_in_publish.set()
        return value

    def replace_wrapper(src: Any, dst: Any) -> None:
        if Path(dst) == out / ARTIFACT_JSON_NAME and not writer_paused.is_set():
            writer_paused.set()
            writer_in_publish.set()
            release.wait(30.0)
        return real_replace(src, dst)

    _patch_signal_probe(monkeypatch, wrapper=signal_wrapper)
    monkeypatch.setattr(transaction_module.os, "replace", replace_wrapper)

    def writer_task() -> dict[str, Any]:
        go.wait(30.0)
        return write_episode_artifacts(new_result, out)

    writer, outcomes = _run_thread(writer_task)
    try:
        with open_consumer_artifacts(out) as access:
            legacy_during = access.legacy
            arrays_during = access.arrays
            if arrays_during is not None:
                assert len(arrays_during["X"]) in (4, 6)
    finally:
        release.set()
        go.set()
        writer.join(30.0)
    mixed = observed_writer_in_publish.is_set() and legacy_during
    assert observed_writer_in_publish.is_set() is False, (
        "consumer 读取完成前 writer 已进入发布阶段：探测与读取不在同一读锁内（R1-01）"
    )
    assert mixed is False
    assert outcomes and outcomes[0][0] == "ok"
    payload = outcomes[0][1]
    with open_consumer_artifacts(out) as access:
        assert access.legacy is False
        assert access.payload is not None
        assert access.payload["generation_id"] == payload["generation_id"]
        assert len(access.arrays["X"]) == 6


# ---------------------------------------------------------------------------
# 损坏协议判据：null/未知版本/缺清单不得降级 legacy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("commit_version", [None, 0, 999, "1"])
def test_invalid_commit_version_rejected_by_core_and_consumer(
    tmp_path: Path,
    resolved_config: Any,
    commit_version: Any,
) -> None:
    """artifact_commit_version 键存在但值非法时，core 与 consumer 都必须拒绝。"""
    out = tmp_path / "episode"
    _publish(resolved_config, out, frames=3)
    _corrupt_commit_version(out, commit_version)
    # 键存在即协议信号（null 也算），不得判成 legacy
    assert has_protocol_signal(out) is True
    with pytest.raises(ArtifactIntegrityError), open_consumer_artifacts(out):
        pass
    with pytest.raises(ArtifactIntegrityError):
        load_artifact_view(out)


def test_missing_manifest_with_version_key_rejected(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """payload 声明新协议版本但缺少提交清单时拒绝，不得降级 legacy。"""
    out = tmp_path / "episode"
    _publish(resolved_config, out, frames=3)
    _corrupt_commit_version(out, 1)
    assert has_protocol_signal(out) is True
    with pytest.raises(ArtifactIntegrityError), open_consumer_artifacts(out):
        pass
    with pytest.raises(ArtifactIntegrityError):
        load_artifact_view(out)


def test_corrupt_manifest_rejected(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """提交清单损坏时 consumer 与 core 都拒绝。"""
    out = tmp_path / "episode"
    _publish(resolved_config, out, frames=3)
    (out / "artifact_commit.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError), open_consumer_artifacts(out):
        pass
    with pytest.raises(ArtifactIntegrityError):
        load_artifact_view(out)


def test_pure_legacy_directory_still_readable(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """对照：三个协议信号完全缺失的旧目录仍按 legacy 可读，v1 语义不变。"""
    out, payload = _legacy_dir(tmp_path, resolved_config)
    with open_consumer_artifacts(out) as access:
        assert access.legacy is True
        assert access.generation_id is None
        assert access.payload == payload
        assert access.arrays is not None
        assert set(access.arrays) >= {
            "X", "U", "ball_pos", "ball_vel", "time", "racket_pos"}
        assert access.read_json() == payload
    view = load_artifact_view(out)
    assert view.legacy is True
    assert view.generation_id is None
    assert view.payload == payload


# ---------------------------------------------------------------------------
# 实际 consumer 差分：损坏协议目录不得再按 legacy 成功
# ---------------------------------------------------------------------------


def test_real_consumers_reject_null_commit_version(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """paper_smoke/collect/resume 三个真实 consumer 都必须拒绝 null 版本产物。"""
    out = tmp_path / "episode"
    _publish(resolved_config, out, frames=3)
    _corrupt_commit_version(out, None)

    metrics = paper_artifacts._artifact_metrics(out)
    assert metrics["artifact_error"].startswith("invalid_v12_episode"), metrics

    _, _, npz_bytes, note = collect_module._read_r1d_artifact(out)
    assert note.startswith("产物受控读取失败"), note
    assert npz_bytes is None

    resume_metrics, issues, generation = resume_module._artifact_metrics_and_issues(
        None, out, {}, tmp_path)
    assert resume_metrics["artifact_error"].startswith("invalid_v12_episode")
    assert issues, "resume 汇总必须报告受控读取失败"
    assert generation == ""


def test_real_consumer_legacy_directory_still_supported(
    tmp_path: Path,
    resolved_config: Any,
) -> None:
    """对照：真实 legacy 目录下 paper_smoke metrics 仍能读出旧字段。"""
    out, payload = _legacy_dir(tmp_path, resolved_config)
    hit_payload = payload["hit"]
    metrics = paper_artifacts._artifact_metrics(out)
    assert metrics["artifact_error"] == ""
    assert metrics["physical_hit"] is hit_payload["physical_hit"]
    assert metrics["physical_hit_type"] == hit_payload["physical_hit_type"]
    assert metrics["v_racket_at_hit"] == hit_payload["v_racket_at_hit"]
    assert metrics["ball_out_speed"] == hit_payload["ball_out_speed"]
    resume_metrics, issues, generation = resume_module._artifact_metrics_and_issues(
        None, out, {}, tmp_path)
    assert resume_metrics["artifact_error"] == ""
    assert issues == []
    assert generation == ""
    outcome, hit, _npz_bytes, note = collect_module._read_r1d_artifact(out)
    assert note == ""
    assert outcome == "miss"
    assert hit["physical_hit"] is False


# ---------------------------------------------------------------------------
# 旧格式独立 NPZ：祖先探测与物化读取也在读锁内
# ---------------------------------------------------------------------------


def test_load_legacy_episode_npz_probes_ancestors_under_read_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """独立旧格式 NPZ 的祖先探测必须已持有父目录读锁（禁止无锁裸探测）。"""
    data_dir = tmp_path / "episode_data"
    data_dir.mkdir()
    metadata = {"robot_id": "rm65", "schema": "r1d_sim_episode_v1"}
    npz_path = data_dir / "episode.npz"
    np.savez(
        npz_path,
        metadata=np.array(json.dumps(metadata)),
        X=np.arange(6, dtype=np.float64).reshape(3, 2),
        t=np.arange(3, dtype=np.float64),
    )
    real_signal = consumer_io.has_protocol_signal
    probes: list[Path] = []

    def wrapper(path: Any) -> bool:
        probes.append(Path(path))
        if Path(path).resolve() == data_dir.resolve():
            assert str(data_dir.resolve()) in transaction_module._LOCK_REGISTRY, (
                "旧格式 NPZ 的祖先探测发生在读锁之外"
            )
        return real_signal(path)

    monkeypatch.setattr(consumer_io, "has_protocol_signal", wrapper)
    record = load_legacy_episode_npz(npz_path)
    assert record["X"].shape == (3, 2)
    assert record["t"].shape == (3,)
    assert probes
    assert str(data_dir.resolve()) not in transaction_module._LOCK_REGISTRY
    assert not _lock_file(data_dir).exists()


def test_load_legacy_episode_npz_rejects_protocol_npz_during_publish_window(
    tmp_path: Path,
    resolved_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """legacy→新代覆盖窗口内，协议 NPZ 仍必须被受控入口拒绝裸读。"""
    out, _payload = _legacy_dir(tmp_path, resolved_config)
    new_result = _fabricated_result(resolved_config, frames=5)
    paused = threading.Event()
    release = threading.Event()
    real_replace = transaction_module.os.replace

    def replace_wrapper(src: Any, dst: Any) -> None:
        if Path(dst) == out / ARTIFACT_JSON_NAME and not paused.is_set():
            paused.set()
            release.wait(30.0)
        return real_replace(src, dst)

    monkeypatch.setattr(transaction_module.os, "replace", replace_wrapper)
    thread, outcomes = _run_thread(
        lambda: write_episode_artifacts(new_result, out))
    try:
        assert paused.wait(30.0), "真实 writer 未进入发布阶段"
        # 发布窗口内：要么按协议名拒绝，要么在读锁上得到 busy；都不允许裸读
        with pytest.raises((ArtifactIntegrityError, ArtifactBusyError)):
            load_legacy_episode_npz(out / ARTIFACT_NPZ_NAME)
    finally:
        release.set()
        thread.join(30.0)
    assert outcomes and outcomes[0][0] == "ok"
