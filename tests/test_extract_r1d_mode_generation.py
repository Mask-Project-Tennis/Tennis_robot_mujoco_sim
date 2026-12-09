"""R2-02：``collect_case_stats`` 的同一 artifact 目录必须单次读锁、单代取值。

缺陷语义（R2-02）：旧实现先用 ``_artifact_mode`` 持锁预筛执行模式，再用
``_parse_artifact`` 二次持锁读取科学字段；两次读锁之间 writer 若发布了另一
执行模式的新 generation，旧模式的样本池就会被新代样本替换（模式预筛与指标
读取跨代混合）。

本文件用**真实** ``write_v12_r1d_artifacts`` 产物与**真实**
``collect_case_stats`` 复现该竞态：包装器只在真实读锁入口
``open_consumer_artifacts`` 外层计数，并在“首次读锁释放后”发布新代，不 mock
任何私有 helper，也不伪造数据。修复后要求：

* 每个 artifact 目录只持一次读锁（``opens == 1``）；
* 模式判定与 per-seed 科学字段都来自同一代快照（旧代）；
* 另一模式的样本不进入本模式分母/成功数；
* 显式模式冲突目录仍按既有过滤语义丢弃（缺证据原因码不变）。
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_fig_asset_r1d_consumer import _fabricated_r1d_result  # 复用既有真实夹具

from scripts.extract import extract_r1d_smoke_stats as extractor
from src.sim.artifacts.snapshot import write_v12_r1d_artifacts
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.types import V12EpisodeResult

_EXPERIMENT = "exp17d_mechanism"
_CASE = "r2_mode_generation"
_SEED = 42


class _ReadLockPublisher:
    """统计真实 ``open_consumer_artifacts`` 次数，并在首次视图释放后发布新代。

    读锁在 ``open_consumer_artifacts`` 视图存活期间持有；包装器在 ``with`` 块
    退出（锁已释放）之后触发 writer 覆盖同一目录，模拟“预筛读锁释放后、指标
    读锁获取前”的真实竞态窗口。
    """

    def __init__(self) -> None:
        self.opens = 0
        self._published = False
        self._publisher: Callable[[], None] | None = None

    def set_publisher(self, publisher: Callable[[], None]) -> None:
        """登记首次读锁释放后要执行的新代发布函数。"""
        self._publisher = publisher

    def release_hook(self) -> None:
        """首次读锁释放后发布新代；后续读锁不再重复发布。"""
        if self._published or self._publisher is None:
            return
        self._published = True
        self._publisher()


def _install_read_lock_publisher(
    monkeypatch: Any,
) -> _ReadLockPublisher:
    """把真实读锁入口包一层计数/发布包装，返回跟踪器。"""
    tracker = _ReadLockPublisher()
    original = extractor.open_consumer_artifacts

    @contextmanager
    def tracking_open(directory: Any, **kwargs: Any) -> Iterator[Any]:
        tracker.opens += 1
        with original(directory, **kwargs) as access:
            yield access
        tracker.release_hook()

    monkeypatch.setattr(extractor, "open_consumer_artifacts", tracking_open)
    return tracker


def _layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    """构造 ``<run_root>/artifacts/<experiment>/<case>/seed<N>`` 目录布局。"""
    run_root = tmp_path / "run"
    data_root = run_root / "batch"
    seed_dir = (
        run_root / "artifacts" / _EXPERIMENT / _CASE / f"seed{_SEED}"
    )
    return run_root, data_root, seed_dir


def _position_mode_variant(result: V12EpisodeResult) -> V12EpisodeResult:
    """把结果替换成物理 miss 的 position 新代（用于发布新 generation）。"""
    config = dataclasses.replace(result.config, actuator_mode="position")
    artifact = dict(result.metrics["r1d_artifact"])
    artifact["hit"] = {"hit_type": "miss", "step": None, "face_speed": 0.0}
    return dataclasses.replace(
        result,
        config=config,
        mode="position",
        hit_type="miss",
        hit_step=None,
        active_contact=False,
        metrics={
            **result.metrics,
            "physical_hit": False,
            "physical_hit_type": "miss",
            "physical_hit_step": -1,
            "r1d_artifact": artifact,
        },
    )


def _torque_mode_variant(result: V12EpisodeResult) -> V12EpisodeResult:
    """把结果替换成物理 miss 的 torque 新代（用于发布新 generation）。"""
    config = dataclasses.replace(result.config, actuator_mode="torque")
    artifact = dict(result.metrics["r1d_artifact"])
    artifact["hit"] = {"hit_type": "miss", "step": None, "face_speed": 0.0}
    return dataclasses.replace(
        result,
        config=config,
        mode="torque",
        hit_type="miss",
        hit_step=None,
        active_contact=False,
        metrics={
            **result.metrics,
            "physical_hit": False,
            "physical_hit_type": "miss",
            "physical_hit_step": -1,
            "r1d_artifact": artifact,
        },
    )


def _assert_old_torque_snapshot(stats: dict[str, Any], opens: int) -> None:
    """断言统计仍取旧 torque 快照（active、step=2），且只读锁一次。"""
    assert stats["mode"] == "torque"
    assert stats["seeds_found"] == [_SEED]
    entry = stats["per_seed"][0]
    assert entry["status"] == "ok"
    assert entry["valid"] is True
    assert entry["physical_hit"] is True
    assert entry["physical_hit_type"] == "active"
    assert entry["physical_hit_step"] == 2
    assert stats["n_valid"] == 1
    assert stats["n_physical_active"] == 1
    assert stats["physical_active_denominator"] == 1
    assert stats["physical_active_rate"] == 100.0
    assert opens == 1, "同一 artifact 目录必须单次读锁（mode 与指标同代）"


def _assert_old_position_snapshot(stats: dict[str, Any], opens: int) -> None:
    """断言统计仍取旧 position 快照（active、step=2），且只读锁一次。"""
    assert stats["mode"] == "position"
    assert stats["seeds_found"] == [_SEED]
    entry = stats["per_seed"][0]
    assert entry["status"] == "ok"
    assert entry["valid"] is True
    assert entry["physical_hit"] is True
    assert entry["physical_hit_type"] == "active"
    assert entry["physical_hit_step"] == 2
    assert stats["n_valid"] == 1
    assert stats["n_physical_active"] == 1
    assert stats["physical_active_denominator"] == 1
    assert stats["physical_active_rate"] == 100.0
    assert opens == 1, "同一 artifact 目录必须单次读锁（mode 与指标同代）"


def test_torque_snapshot_survives_later_position_generation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """torque 快照物化后发布 position 新代，统计仍按 torque 旧快照。"""
    config = resolve_v12_config()
    torque_old = _fabricated_r1d_result(config)
    position_new = _position_mode_variant(torque_old)
    _, data_root, seed_dir = _layout(tmp_path)
    write_v12_r1d_artifacts(torque_old, seed_dir)

    tracker = _install_read_lock_publisher(monkeypatch)
    tracker.set_publisher(lambda: write_v12_r1d_artifacts(position_new, seed_dir))
    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT, case=_CASE, data_root=data_root, mode="torque"
    )

    _assert_old_torque_snapshot(stats, tracker.opens)
    # 新代确实已发布到磁盘（证明确实触发了跨代竞态窗口）。
    on_disk = json.loads((seed_dir / "v12_episode.json").read_text(encoding="utf-8"))
    assert on_disk["mode"] == "position"
    assert on_disk["hit"]["physical_hit_step"] == -1


def test_position_snapshot_survives_later_torque_generation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """position 快照物化后发布 torque 新代，统计仍按 position 旧快照。"""
    config = resolve_v12_config()
    position_config = dataclasses.replace(config, actuator_mode="position")
    position_old = _fabricated_r1d_result(position_config)
    torque_new = _torque_mode_variant(position_old)
    _, data_root, seed_dir = _layout(tmp_path)
    write_v12_r1d_artifacts(position_old, seed_dir)

    tracker = _install_read_lock_publisher(monkeypatch)
    tracker.set_publisher(lambda: write_v12_r1d_artifacts(torque_new, seed_dir))
    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT, case=_CASE, data_root=data_root, mode="position"
    )

    _assert_old_position_snapshot(stats, tracker.opens)
    on_disk = json.loads((seed_dir / "v12_episode.json").read_text(encoding="utf-8"))
    assert on_disk["mode"] == "torque"
    assert on_disk["hit"]["physical_hit_step"] == -1


def test_single_mode_artifact_still_counts_normally(tmp_path: Path) -> None:
    """无并发发布时，单模式真实产物仍按原语义计入成功率。"""
    config = resolve_v12_config()
    torque_old = _fabricated_r1d_result(config)
    _, data_root, seed_dir = _layout(tmp_path)
    write_v12_r1d_artifacts(torque_old, seed_dir)

    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT, case=_CASE, data_root=data_root, mode="torque"
    )

    assert stats["mode"] == "torque"
    assert stats["seeds_found"] == [_SEED]
    entry = stats["per_seed"][0]
    assert entry["status"] == "ok"
    assert entry["physical_hit_step"] == 2
    assert stats["n_valid"] == 1
    assert stats["n_attempted"] == 1
    assert stats["physical_active_denominator"] == 1
    assert stats["physical_active_rate"] == 100.0
    assert "v12_episode.json" in entry["artifact_files"]
    assert "r1d_episode.json" in entry["artifact_files"]


def test_explicit_mode_conflict_keeps_filter_semantics(tmp_path: Path) -> None:
    """显式模式冲突目录仍被过滤：不构造 seed 行、不进分母/成功数。"""
    config = resolve_v12_config()
    torque_old = _fabricated_r1d_result(config)
    _, data_root, seed_dir = _layout(tmp_path)
    write_v12_r1d_artifacts(torque_old, seed_dir)

    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT, case=_CASE, data_root=data_root, mode="position"
    )

    assert stats["mode"] == "position"
    assert stats["seeds_found"] == []
    assert stats["per_seed"] == []
    assert stats["n_attempted"] == 0
    assert stats["n_valid"] == 0
    assert stats["physical_active_denominator"] == 0
    assert stats["physical_active_rate"] is None
    assert stats["unavailable_reasons"]["physical"] == "physical_missing_data"


def test_materialize_artifact_exposes_single_generation_snapshot(
    tmp_path: Path,
) -> None:
    """``_materialize_artifact`` 单次读锁返回 mode/payloads/generation 等快照。"""
    config = resolve_v12_config()
    torque_old = _fabricated_r1d_result(config)
    _, _, seed_dir = _layout(tmp_path)
    write_v12_r1d_artifacts(torque_old, seed_dir)

    snapshot = extractor._materialize_artifact(seed_dir)

    assert snapshot["mode"] == "torque"
    assert snapshot["legacy"] is False
    assert snapshot["errors"] == []
    assert set(snapshot["files"]) == {"v12_episode.json", "r1d_episode.json"}
    assert snapshot["payloads"][0]["mode"] == "torque"
    assert snapshot["payloads"][1]["schema"] == "r1d_sim_episode_v1"
    assert snapshot["generation_id"] == snapshot["payloads"][0]["generation_id"]
    assert snapshot["v12"]["hit"]["physical_hit_step"] == 2
    # 兼容包装仍可在单次调用时独立物化一次。
    assert extractor._artifact_mode(seed_dir) == "torque"
    parsed = extractor._parse_artifact(seed_dir)
    assert parsed["v12"]["hit"]["physical_hit_step"] == 2
    assert parsed["errors"] == []


def test_materialize_artifact_reads_legacy_directory(tmp_path: Path) -> None:
    """legacy 裸目录（无提交清单）仍可物化，代际为 None、模式可判定。"""
    _, _, seed_dir = _layout(tmp_path)
    seed_dir.mkdir(parents=True)
    (seed_dir / "v12_episode.json").write_text(
        json.dumps(
            {
                "mode": "torque",
                "hit": {
                    "physical_hit": True,
                    "physical_hit_type": "active",
                    "physical_hit_step": 2,
                    "legacy_hit": True,
                    "legacy_hit_type": "active",
                },
            }
        ),
        encoding="utf-8",
    )
    (seed_dir / "r1d_episode.json").write_text(
        json.dumps({"hit": {"type": "active"}}), encoding="utf-8"
    )

    snapshot = extractor._materialize_artifact(seed_dir)

    assert snapshot["mode"] == "torque"
    assert snapshot["legacy"] is True
    assert snapshot["generation_id"] is None
    assert snapshot["errors"] == []
    assert set(snapshot["files"]) == {"v12_episode.json", "r1d_episode.json"}
    assert extractor._artifact_mode(seed_dir) == "torque"
