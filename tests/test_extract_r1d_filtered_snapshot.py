"""R3-01：被模式过滤的 artifact 快照不得经 manifest / CSV seed 回流统计。

缺陷语义（R3-01）：``collect_case_stats`` 物化所有 ``seed<N>`` 目录后按
``resolved_mode`` 过滤 ``artifact_dirs``，但 ``materialized`` 快照未同步过滤；
``all_seeds``（manifest 期望 seed ∪ CSV seed ∪ 目录 seed）中的 seed 仍无条件
``materialized.get(seed)``，于是被拒模式的快照以 ``artifact_dir=""`` /
``source="artifact"`` / ``status="ok"`` 回流，把另一模式的 active 计入本模式
分母与成功数。

本文件全部使用**真实** ``write_v12_r1d_artifacts`` 产物、真实 manifest / ``runs.csv``
与真实 ``collect_case_stats``，不 mock 私有 helper、不伪造命中数据。要求：

* 模式接受/拒绝同时约束产物目录与科学快照；
* 被拒 seed 仍以 missing/error 行保留（不删行），``n_valid=0``、分母 0、
  ``rate=None``，且不得出现另一模式的 physical/legacy 字段；
* manifest 期望 seed 与合规 CSV 的缺失/错误语义保留；
* 同代同模式快照仍按 R2 语义正常计入（正向对照）。
"""

from __future__ import annotations

import csv
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import pytest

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
_CASE = "r3_filtered_snapshot"
_SEED = 42

#: 被拒快照可能回流到 seed 行上的字段（含从 v12 ``hit`` 段派生的度量）。
_REJECTED_ENTRY_FIELDS = (
    "physical_hit",
    "physical_hit_type",
    "physical_hit_step",
    "legacy_hit",
    "legacy_hit_type",
    "backend",
    "pos_error",
    "v_racket_at_hit",
    "ball_out_speed",
    "ball_out_vy",
    "contact_event_count",
    "total_steps",
)


def _layout(
    tmp_path: Path, seeds: tuple[int, ...] = (_SEED,)
) -> tuple[Path, Path, dict[int, Path]]:
    """构造 ``<run_root>/artifacts/<experiment>/<case>/seed<N>`` 目录布局。"""
    run_root = tmp_path / "run"
    data_root = run_root / "batch"
    case_root = run_root / "artifacts" / _EXPERIMENT / _CASE
    dirs = {seed: case_root / f"seed{seed}" for seed in seeds}
    return run_root, data_root, dirs


def _write_artifact(seed_dir: Path, *, mode: str) -> V12EpisodeResult:
    """用真实 writer 发布一份指定执行模式的 R1D 产物目录。"""
    config = dataclasses.replace(resolve_v12_config(), actuator_mode=mode)
    result: V12EpisodeResult = _fabricated_r1d_result(config)
    write_v12_r1d_artifacts(result, seed_dir)
    return result


def _write_manifest(tmp_path: Path, *, seeds: dict[int, str]) -> Path:
    """写真实 manifest（``tasks`` schema），逐 seed 声明期望执行模式。"""
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "experiment": _EXPERIMENT,
                        "case_id": _CASE,
                        "seed": seed,
                        "mode": mode,
                    }
                    for seed, mode in seeds.items()
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _write_runs_csv(
    run_root: Path,
    *,
    mode: str,
    artifact_dir: Path | None,
    seed: int = _SEED,
    extra: dict[str, str] | None = None,
) -> Path:
    """写真实 ``runs.csv``；``extra`` 用于补充非科学的运行簿记列。"""
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "runs.csv"
    row: dict[str, str] = {
        "experiment": _EXPERIMENT,
        "seed": str(seed),
        "mode": mode,
    }
    fieldnames = ["experiment", "seed", "mode"]
    if artifact_dir is not None:
        row["artifact_dir"] = str(artifact_dir)
        fieldnames.append("artifact_dir")
    for name, value in (extra or {}).items():
        row[name] = value
        fieldnames.append(name)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    return path


def _assert_rejected_snapshot_not_counted(
    stats: dict[str, Any], *, requested_mode: str
) -> dict[str, Any]:
    """断言被拒模式的快照既未回流科学字段，也未进入分母/成功数。"""
    assert stats["mode"] == requested_mode
    # 期望 seed / CSV seed 必须保留为一行，不允许删行制造更高成功率。
    assert stats["seeds_found"] == [_SEED]
    assert len(stats["per_seed"]) == 1
    entry = stats["per_seed"][0]
    assert entry["seed"] == _SEED
    assert entry["status"] in {"missing", "error"}
    assert entry["valid"] is False
    assert entry["artifact_dir"] == ""
    assert entry["artifact_files"] == []
    assert entry["source"] in {None, "runs_csv"}
    # 被拒模式的科学快照（含派生度量）一律不得回流。
    for name in _REJECTED_ENTRY_FIELDS:
        assert entry[name] is None, f"被拒模式快照字段 {name} 不得回流"
    assert stats["n_valid"] == 0
    assert stats["n_attempted"] == 1
    assert stats["n_physical_active"] == 0
    assert stats["n_physical_passive"] == 0
    assert stats["n_physical_miss"] == 0
    assert stats["physical_active_denominator"] == 0
    assert stats["physical_active_rate"] is None
    assert stats["physical_hit_semantics_available"] is False
    assert stats["legacy_active_denominator"] == 0
    assert stats["legacy_active_rate"] is None
    assert stats["unavailable_reasons"]["physical"] == "physical_missing_data"
    return entry


@pytest.mark.parametrize(
    ("requested_mode", "actual_mode", "seed_source"),
    [
        ("torque", "position", "manifest"),
        ("torque", "position", "csv"),
        ("position", "torque", "manifest"),
        ("position", "torque", "csv"),
    ],
)
def test_filtered_other_mode_snapshot_does_not_flow_back(
    tmp_path: Path,
    requested_mode: str,
    actual_mode: str,
    seed_source: str,
) -> None:
    """双向模式 × manifest/CSV 四种回流组合：被拒快照不得再参与 seed 合并。"""
    run_root, data_root, dirs = _layout(tmp_path)
    _write_artifact(dirs[_SEED], mode=actual_mode)
    manifest_path: Path | None = None
    if seed_source == "manifest":
        manifest_path = _write_manifest(tmp_path, seeds={_SEED: requested_mode})
    else:
        _write_runs_csv(run_root, mode=requested_mode, artifact_dir=dirs[_SEED])

    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT,
        case=_CASE,
        data_root=data_root,
        manifest_path=manifest_path,
        mode=requested_mode,
    )

    _assert_rejected_snapshot_not_counted(stats, requested_mode=requested_mode)
    if seed_source == "manifest":
        # manifest 期望 seed 语义保留：仍在 seeds_expected / per_seed 中，只是缺证据。
        assert stats["seeds_expected"] == [_SEED]
        assert stats["sources"]["manifest"]["expected_seeds"] == [_SEED]
    else:
        assert stats["sources"]["runs_csv"]["skipped_mode"] == 0


def test_csv_without_science_columns_not_filled_by_other_mode_snapshot(
    tmp_path: Path,
) -> None:
    """CSV 只有运行簿记列、无科学列时，另一模式快照不得填充 physical/legacy。"""
    run_root, data_root, dirs = _layout(tmp_path)
    _write_artifact(dirs[_SEED], mode="position")
    # 无 artifact_dir 列，产物目录由 _find_artifacts 发现；CSV 只有簿记字段。
    _write_runs_csv(
        run_root,
        mode="torque",
        artifact_dir=None,
        extra={"wall_time": "2.0", "exit_code": "0", "timed_out": "false"},
    )

    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT, case=_CASE, data_root=data_root, mode="torque"
    )

    entry = _assert_rejected_snapshot_not_counted(stats, requested_mode="torque")
    # 合规 CSV 簿记列仍保留（不删行），但命中口径不被另一模式快照填充。
    assert entry["wall_time_s"] == 2.0
    assert entry["exit_code"] == 0
    assert entry["timed_out"] is False


@pytest.mark.parametrize("seed_source", ["manifest", "csv"])
def test_same_mode_snapshot_still_counts_after_filter(
    tmp_path: Path, seed_source: str
) -> None:
    """同代同模式快照仍 status=ok 并计入分母（R2 回归 / 不过度过滤）。"""
    run_root, data_root, dirs = _layout(tmp_path)
    _write_artifact(dirs[_SEED], mode="torque")
    manifest_path: Path | None = None
    if seed_source == "manifest":
        manifest_path = _write_manifest(tmp_path, seeds={_SEED: "torque"})
    else:
        _write_runs_csv(run_root, mode="torque", artifact_dir=dirs[_SEED])

    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT,
        case=_CASE,
        data_root=data_root,
        manifest_path=manifest_path,
        mode="torque",
    )

    assert stats["mode"] == "torque"
    assert stats["seeds_found"] == [_SEED]
    entry = stats["per_seed"][0]
    assert entry["status"] == "ok"
    assert entry["valid"] is True
    assert entry["artifact_dir"] != ""
    assert entry["physical_hit"] is True
    assert entry["physical_hit_type"] == "active"
    assert entry["physical_hit_step"] == 2
    assert stats["n_valid"] == 1
    assert stats["physical_active_denominator"] == 1
    assert stats["physical_active_rate"] == 100.0


def test_rejected_seed_does_not_inflate_denominator_mixed(tmp_path: Path) -> None:
    """同 case 合规 seed 仍 ok，被拒 seed 只以 missing 保留，分母不虚增。"""
    other_seed = 43
    _run_root, data_root, dirs = _layout(tmp_path, seeds=(_SEED, other_seed))
    _write_artifact(dirs[_SEED], mode="torque")
    _write_artifact(dirs[other_seed], mode="position")
    manifest_path = _write_manifest(
        tmp_path, seeds={_SEED: "torque", other_seed: "torque"}
    )

    stats = extractor.collect_case_stats(
        experiment=_EXPERIMENT,
        case=_CASE,
        data_root=data_root,
        manifest_path=manifest_path,
        mode="torque",
    )

    assert stats["seeds_expected"] == [_SEED, other_seed]
    assert stats["seeds_found"] == [_SEED, other_seed]
    assert stats["n_attempted"] == 2
    assert stats["n_valid"] == 1
    entries = {entry["seed"]: entry for entry in stats["per_seed"]}
    assert entries[_SEED]["status"] == "ok"
    assert entries[_SEED]["physical_hit_type"] == "active"
    assert entries[other_seed]["status"] == "missing"
    assert entries[other_seed]["artifact_dir"] == ""
    assert entries[other_seed]["physical_hit_type"] is None
    assert entries[other_seed]["physical_hit_step"] is None
    assert stats["physical_active_denominator"] == 1
    assert stats["physical_active_rate"] == 100.0
