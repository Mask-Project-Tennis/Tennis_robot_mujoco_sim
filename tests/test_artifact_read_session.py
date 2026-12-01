"""产物读取会话一致性（R1-E10）回归测试。

审查反例（``reviews/R1-evidence.md`` 133–142 行）：读取端先用
``load_artifact_view`` 拿到 A 的物化视图（返回即释放锁），随后 writer 合法发布
B（仅输入参考字节变化），读取端再按 A 的 ``payload.input_sha256`` 去读 B 的
快照字节，误报 ``ArtifactIntegrityError: 输入快照 'joint_reference' 内容与
声明摘要不一致``——而 A、B 各自都是合法产物。

修复合同：``load_episode_artifacts`` 必须在**同一** ``ArtifactReadSession`` 内
一次性物化 payload/NPZ/输入快照字节；交错时序下只允许返回完整同代的 A 或 B，
或明确 ``ArtifactBusyError``，绝不能返回混代内容，也不能把“混代读取”误报成
完整性损坏。本文件用真实 writer/reader 与线程事件屏障（不使用 sleep 轮询）
复现该时序。
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_episode_artifact_transaction import _fabricated_result, _run_thread

from src.sim.artifacts import ArtifactBusyError, load_episode_artifacts
from src.sim.artifacts import validation as validation_module
from src.sim.artifacts.snapshot import write_episode_artifacts_with_projection
from src.sim.configuration.resolution import resolve_v12_config


@lru_cache(maxsize=1)
def _resolved_config() -> Any:
    """真实 V12 配置（只解析配置、不加载模型、不启动仿真；模块级缓存）。"""
    return resolve_v12_config()


_INPUT_ROLE = "joint_reference"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _reference_bytes(tag: str) -> bytes:
    """构造一份“加载时参考字节”（中性数据，仅用于内容哈希区分 A/B）。"""
    return json.dumps(
        {
            "schema_version": 1,
            "tag": tag,
            "q_ref": [[0.01 * index] for index in range(3)],
        },
        ensure_ascii=False,
    ).encode("utf-8")


def _snapshot_projection(raw_bytes: bytes) -> dict[str, dict[str, Any]]:
    """把原始字节投影成内部 writer 的 ``input_snapshots`` 中性映射。"""
    return {
        _INPUT_ROLE: {
            "role": _INPUT_ROLE,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "raw_bytes": raw_bytes,
        }
    }


def _publish(
    config: Any,
    output_dir: Path,
    *,
    raw_bytes: bytes,
    frames: int,
) -> dict[str, Any]:
    """用真实内部 writer 发布一代产物（frame 数参与 NPZ 形状）。"""
    return write_episode_artifacts_with_projection(
        _fabricated_result(config, frames=frames),
        output_dir,
        input_snapshots=_snapshot_projection(raw_bytes),
    )


def _assert_same_generation(
    loaded: Any,
    *,
    expected_payload: dict[str, Any],
    expected_raw: bytes,
    expected_frames: int,
) -> None:
    """断言读取结果自洽，且与给定代（payload/输入字节/NPZ 形状）同代。"""
    digest = hashlib.sha256(expected_raw).hexdigest()
    assert loaded.generation_id == expected_payload["generation_id"]
    assert loaded.payload["generation_id"] == expected_payload["generation_id"]
    assert loaded.payload["input_sha256"][_INPUT_ROLE] == digest
    snapshot = loaded.input_snapshots[_INPUT_ROLE]
    assert snapshot.role == _INPUT_ROLE
    assert snapshot.sha256 == digest
    assert snapshot.raw_bytes == expected_raw
    assert hashlib.sha256(snapshot.raw_bytes).hexdigest() == digest
    # payload 与 NPZ 必须来自同一代：行数与该代 metrics 的总步数一致。
    assert loaded.arrays["X"].shape[0] == expected_frames + 1
    assert loaded.arrays["X"].shape[0] == loaded.payload["episode"]["total_steps"]


# ---------------------------------------------------------------------------
# E10 反例：物化窗口内合法发布下一代
# ---------------------------------------------------------------------------


def test_overwrite_between_materialization_steps_never_mixes_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """读取窗口内合法发布 B：只允许完整 A 或明确 busy，不得误报完整性损坏。"""
    out = tmp_path / "episode"
    raw_a = _reference_bytes("A")
    raw_b = _reference_bytes("B")
    frames_a, frames_b = 3, 4
    payload_a = _publish(_resolved_config(), out, raw_bytes=raw_a, frames=frames_a)

    writer_started = threading.Event()
    writer_finished = threading.Event()
    observed: dict[str, Any] = {}
    real_loader = validation_module._load_input_snapshots

    def hooked_loader(*args: Any, **kwargs: Any) -> Any:
        # 在“payload 已物化、输入字节尚未物化”的窗口内通知 writer 发布下一代。
        observed["payload"] = args[0] if args else kwargs["payload"]
        observed["session"] = kwargs.get("session")
        writer_started.set()
        assert writer_finished.wait(10), "写线程未在读取窗口内完成发布尝试"
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(validation_module, "_load_input_snapshots", hooked_loader)

    def writer_task() -> dict[str, Any]:
        assert writer_started.wait(10), "读取端未进入输入快照物化窗口"
        try:
            return _publish(_resolved_config(), out, raw_bytes=raw_b, frames=frames_b)
        finally:
            writer_finished.set()

    thread, writer_outcomes = _run_thread(writer_task)
    try:
        loaded = load_episode_artifacts(out)
    finally:
        writer_finished.set()
    thread.join(30)
    assert not thread.is_alive(), "写线程未退出"

    # 契约 1：输入快照必须在受控读取会话内物化（E10 修复点）。
    assert observed["session"] is not None, (
        "load_episode_artifacts 未把 ArtifactReadSession 传入输入快照物化"
    )
    # 契约 2：读取端返回的必须是完整 A 代（payload/NPZ/输入字节同代）。
    assert observed["payload"]["generation_id"] == payload_a["generation_id"]
    _assert_same_generation(
        loaded,
        expected_payload=payload_a,
        expected_raw=raw_a,
        expected_frames=frames_a,
    )

    # 契约 3：读取会话内 writer 无法发布下一代；若实现改用代校验而非持锁，
    # 则 writer 成功时读取端仍必须返回完整 A（上面已断言），此处只校验
    # “读取端返回的 A 不会因为 B 已落盘而失效”。
    assert writer_outcomes, "写线程未记录结果"
    status, value = writer_outcomes[0]
    if status == "ok":
        assert value["generation_id"] != payload_a["generation_id"]
    else:
        assert isinstance(value, ArtifactBusyError), (
            f"写线程在读取窗口内只能得到 busy，实际异常：{value!r}"
        )

    # 契约 4：读取会话结束后，合法 A→B 覆盖必须完整发布并可读，不得残留混代。
    payload_b = _publish(_resolved_config(), out, raw_bytes=raw_b, frames=frames_b)
    loaded_b = load_episode_artifacts(out)
    _assert_same_generation(
        loaded_b,
        expected_payload=payload_b,
        expected_raw=raw_b,
        expected_frames=frames_b,
    )


# ---------------------------------------------------------------------------
# 已返回视图在合法覆盖后保持已物化内容
# ---------------------------------------------------------------------------


def test_materialized_view_keeps_its_generation_after_legal_overwrite(
    tmp_path: Path,
) -> None:
    """A→B 合法覆盖后：旧 A 视图保持已物化内容，新读取得到完整 B 代。"""
    out = tmp_path / "episode"
    raw_a = _reference_bytes("A")
    raw_b = _reference_bytes("B")
    payload_a = _publish(_resolved_config(), out, raw_bytes=raw_a, frames=3)
    loaded_a = load_episode_artifacts(out)

    payload_b = _publish(_resolved_config(), out, raw_bytes=raw_b, frames=4)
    assert payload_b["generation_id"] != payload_a["generation_id"]

    # 旧视图已是内存中物化内容，A→B 覆盖不得改动它。
    _assert_same_generation(
        loaded_a,
        expected_payload=payload_a,
        expected_raw=raw_a,
        expected_frames=3,
    )
    _assert_same_generation(
        load_episode_artifacts(out),
        expected_payload=payload_b,
        expected_raw=raw_b,
        expected_frames=4,
    )


# ---------------------------------------------------------------------------
# 屏障交错压测：只允许一致代或明确 busy
# ---------------------------------------------------------------------------


def test_barrier_interleaved_read_write_returns_only_consistent_generations(
    tmp_path: Path,
) -> None:
    """读/写线程逐轮用 Barrier 交错：结果只能是同代内容或明确 busy。"""
    out = tmp_path / "episode"
    raw_a = _reference_bytes("A")
    raw_b = _reference_bytes("B")
    _publish(_resolved_config(), out, raw_bytes=raw_a, frames=3)

    iterations = 12
    barrier = threading.Barrier(2)
    reader_outcomes: list[tuple[str, Any]] = []
    writer_outcomes: list[tuple[str, Any]] = []

    def reader_task() -> None:
        for _ in range(iterations):
            barrier.wait(20)
            try:
                reader_outcomes.append(("ok", load_episode_artifacts(out)))
            except ArtifactBusyError as exc:
                reader_outcomes.append(("busy", exc))
            except BaseException as exc:  # noqa: BLE001 - 收齐错误用于断言
                reader_outcomes.append(("error", exc))

    def writer_task() -> None:
        for index in range(iterations):
            barrier.wait(20)
            raw_bytes = raw_a if index % 2 == 0 else raw_b
            frames = 3 if index % 2 == 0 else 4
            try:
                writer_outcomes.append(
                    (
                        "ok",
                        _publish(
                            _resolved_config(),
                            out,
                            raw_bytes=raw_bytes,
                            frames=frames,
                        ),
                    )
                )
            except ArtifactBusyError as exc:
                writer_outcomes.append(("busy", exc))
            except BaseException as exc:  # noqa: BLE001 - 收齐错误用于断言
                writer_outcomes.append(("error", exc))

    reader_thread, _ = _run_thread(reader_task)
    writer_thread, _ = _run_thread(writer_task)
    reader_thread.join(120)
    writer_thread.join(120)
    assert not reader_thread.is_alive()
    assert not writer_thread.is_alive()
    assert len(reader_outcomes) == iterations
    assert len(writer_outcomes) == iterations

    reader_errors = [value for status, value in reader_outcomes if status == "error"]
    assert not reader_errors, f"读取端出现非 busy 异常：{reader_errors!r}"
    writer_errors = [value for status, value in writer_outcomes if status == "error"]
    assert not writer_errors, f"写入端出现非 busy 异常：{writer_errors!r}"

    known_digests = {
        hashlib.sha256(raw_a).hexdigest(),
        hashlib.sha256(raw_b).hexdigest(),
    }
    for status, loaded in reader_outcomes:
        if status != "ok":
            continue
        digest = loaded.payload["input_sha256"][_INPUT_ROLE]
        assert digest in known_digests, f"读取到未知输入字节摘要：{digest!r}"
        snapshot = loaded.input_snapshots[_INPUT_ROLE]
        assert snapshot.sha256 == digest
        assert hashlib.sha256(snapshot.raw_bytes).hexdigest() == digest
        # 输入字节摘要、payload 声明、NPZ 形状三者必须同代。
        assert digest == loaded.payload["input_sha256"][_INPUT_ROLE]
        assert loaded.arrays["X"].shape[0] == loaded.payload["episode"]["total_steps"]
        expected_frames = 3 if digest == hashlib.sha256(raw_a).hexdigest() else 4
        assert loaded.arrays["X"].shape[0] == expected_frames + 1

    # 压测结束后目录仍必须是完整可读的一代。
    final_payload = _publish(_resolved_config(), out, raw_bytes=raw_b, frames=4)
    final = load_episode_artifacts(out)
    _assert_same_generation(
        final,
        expected_payload=final_payload,
        expected_raw=raw_b,
        expected_frames=4,
    )
