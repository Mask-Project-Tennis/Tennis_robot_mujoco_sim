"""B2/T3/T7：产物代际绑定与同代消费回归测试。

contracts.md T3 要求：预构建 replay bundle 必须绑定规范化产物目录与 generation，
绑定只能由受控构建入口产生；跨目录、跨代或无法证明来源的 bundle 必须明确拒绝；
``tuning_replay.py`` 的分次 load/build 必须在同一读取会话内核对代际；论文 smoke
续跑的 metrics 与产物校验必须来自同一次受控读取。

本文件全部使用真实 writer/builder/reader（``write_episode_artifacts`` →
``build_replay_bundle`` → ``replay_episode_artifacts``），不手写 generation_id
字符串；只有“读取旧数据 + 使用新目录”的反向交错用 monkeypatch 注入，用于制造
否则难以复现的替换窗口。线程用例用 join 等待，不 sleep 轮询。
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_episode_artifact_transaction import (  # 复用既有真实发布夹具
    _fabricated_result,
    _run_thread,
    _strip_new_protocol_signals,
)

from scripts.exp import batch_runner
from scripts.exp import tuning_replay as tuning_replay_module
from scripts.exp.paper_smoke import resume as resume_module
from src.sim import artifacts as artifacts_package
from src.sim.artifacts import (
    ArtifactBusyError,
    ArtifactIntegrityError,
    ArtifactReadSession,
    build_replay_bundle,
    load_artifact_view,
    replay_episode_artifacts,
    write_episode_artifacts,
)
from src.sim.artifacts import replay as replay_module
from src.sim.artifacts.consumer_io import has_protocol_signal
from src.sim.artifacts.snapshot import write_episode_artifacts_with_projection
from src.sim.configuration.resolution import resolve_v12_config


@pytest.fixture(scope="module")
def resolved_config() -> Any:
    """真实 V12 配置（只从 configs/*.yaml 解析，不加载模型/不跑仿真）。"""
    return resolve_v12_config()


# ---------------------------------------------------------------------------
# 真实发布与续跑夹具（不复制 writer/reader 实现）
# ---------------------------------------------------------------------------


def _publish(config: Any, output_dir: Path, *, frames: int = 3) -> dict[str, Any]:
    """用真实 writer 发布一版产物并返回 payload（含真实 generation_id）。"""
    return write_episode_artifacts(
        _fabricated_result(config, frames=frames), output_dir)


def _write_resume_case(
    tmp_path: Path,
    config: Any,
    *,
    legacy: bool = False,
    frames: int = 3,
) -> dict[str, Any]:
    """用真实 writer 写一版产物，并构造最小 resolved/results.csv 供续跑汇总。

    Args:
        tmp_path: pytest 临时目录。
        config: 真实 V12 配置（seed 已显式化，payload 身份字段可核对）。
        legacy: 为 True 时去掉全部新协议信号，构造纯旧格式目录。
        frames: 合成回合帧数。

    Returns:
        含 payload/resolved/results_csv/run_root/artifact_dir 的字典。
    """
    run_root = tmp_path / "run"
    artifact_dir = run_root / "artifacts" / "exp_smoke" / "case" / "seed100"
    log_path = run_root / "logs" / "exp_smoke__case__100.log"
    payload = _publish(config, artifact_dir, frames=frames)
    if legacy:
        payload = _strip_new_protocol_signals(artifact_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("# config_id: exp_smoke-case-100\n", encoding="utf-8")
    row = {
        "experiment": "exp_smoke",
        "config_id": "exp_smoke-case-100",
        "seed": "100",
        "hit": "True",
        "hit_type": "active",
        "artifact_dir": str(artifact_dir),
        "log_path": str(log_path),
    }
    task = {
        "experiment": "exp_smoke",
        "config_id": "exp_smoke-case-100",
        "seed": 100,
        "mode": "torque",
        "artifact_dir": "artifacts/exp_smoke/case/seed100",
        "log_path": "logs/exp_smoke__case__100.log",
        "expected_outputs": ["v12_episode.json", "v12_episode.npz"],
        "identity": {"robot_id": "rm65"},
        "argv": {},
    }
    results_csv = run_root / "results" / "exp_smoke" / "results.csv"
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(batch_runner.CSV_FIELDS)
    for extra in ("artifact_dir", "log_path"):
        if extra not in fieldnames:
            fieldnames.append(extra)
    with results_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})
    return {
        "payload": payload,
        "resolved": {"run_root": str(run_root), "tasks": [task], "units": []},
        "results_csv": results_csv,
        "run_root": run_root,
        "artifact_dir": artifact_dir,
    }


def _collect(case: Mapping[str, Any], batch_root: Path) -> dict[str, Any]:
    """调用真实 ``_collect_runs`` 汇总单行 results.csv。"""
    return resume_module._collect_runs(
        case["resolved"],
        batch_root,
        [{"csv": str(case["results_csv"])}],
    )


def _install_resume_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[Path], list[str]]:
    """给续跑的单会话读取与 metrics 裸读装计数器（不 sleep、不轮询）。

    Args:
        monkeypatch: pytest monkeypatch 夹具。

    Returns:
        ``(opened, metrics_calls)``：受控会话打开目录列表、``_artifact_metrics``
        调用列表。
    """
    opened: list[Path] = []
    metrics_calls: list[str] = []
    real_session = resume_module.artifact_read_session
    real_metrics = resume_module._artifact_metrics

    @contextmanager
    def _counting_session(directory: Path) -> Iterator[Any]:
        opened.append(Path(directory))
        with real_session(directory) as session:
            yield session

    def _counting_metrics(artifact_dir: Any) -> dict[str, Any]:
        metrics_calls.append(str(artifact_dir))
        return real_metrics(artifact_dir)

    monkeypatch.setattr(resume_module, "artifact_read_session", _counting_session)
    monkeypatch.setattr(resume_module, "_artifact_metrics", _counting_metrics)
    return opened, metrics_calls


# ---------------------------------------------------------------------------
# A1：受控构建入口产生的 bundle 绑定目录与代际
# ---------------------------------------------------------------------------


def test_registered_bundle_replay_same_generation_ok(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """正向对照：受控构建的 bundle 绑定同目录同代，回放成功且与目录读取一致。"""
    out = tmp_path / "episode"
    generation = _publish(resolved_config, out, frames=3)["generation_id"]
    bundle = build_replay_bundle(out)
    binding = replay_module._BUNDLE_GENERATIONS[id(bundle)]
    assert binding == (replay_module.canonical_target_dir(out), generation)

    replay = replay_episode_artifacts(out, viewer=False, bundle=bundle)
    assert replay.viewer_opened is False
    assert replay.payload["generation_id"] == generation
    assert replay.ball_positions.shape == (4, 3)

    # 只传目录时，回放必须在同一次受控会话内从同一代构建 bundle。
    direct = replay_episode_artifacts(out, viewer=False)
    assert direct.payload["generation_id"] == generation
    assert direct.racket_positions.shape == (4, 3)


# ---------------------------------------------------------------------------
# A2：旧 bundle 在目录被真实新代覆盖后必须拒绝
# ---------------------------------------------------------------------------


def test_old_bundle_rejected_after_directory_overwritten_by_real_writer(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """旧 bundle 构建完 → 同目录被真实 writer 发布新代 → 传旧 bundle 必须拒绝。"""
    out = tmp_path / "episode"
    first = _publish(resolved_config, out, frames=3)
    old_bundle = build_replay_bundle(out)
    second = _publish(resolved_config, out, frames=6)
    assert second["generation_id"] != first["generation_id"]

    with pytest.raises(ArtifactIntegrityError) as excinfo:
        replay_episode_artifacts(out, viewer=False, bundle=old_bundle)
    message = str(excinfo.value)
    assert "新代" in message and "拒绝" in message
    assert first["generation_id"] in message
    assert second["generation_id"] in message

    # 拒绝只针对旧 bundle：不传 bundle 时按当前代重建并成功。
    current = replay_episode_artifacts(out, viewer=False)
    assert current.payload["generation_id"] == second["generation_id"]


# ---------------------------------------------------------------------------
# A3：bundle 绑定目录必须与目标产物目录一致
# ---------------------------------------------------------------------------


def test_bundle_registered_for_other_directory_rejected(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """dir A 的 bundle 不能在 dir B（同内容另一份发布）上回放。"""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    generation_a = _publish(resolved_config, dir_a)["generation_id"]
    bundle = build_replay_bundle(dir_a)
    generation_b = _publish(resolved_config, dir_b)["generation_id"]
    assert generation_b != generation_a

    with pytest.raises(ArtifactIntegrityError) as excinfo:
        replay_episode_artifacts(dir_b, viewer=False, bundle=bundle)
    message = str(excinfo.value)
    assert "绑定目录" in message and "不一致" in message
    assert dir_a.resolve().as_posix() in message
    assert dir_b.resolve().as_posix() in message

    # 原目录同代仍可回放（跨目录拒绝不误伤合法绑定）。
    replay = replay_episode_artifacts(dir_a, viewer=False, bundle=bundle)
    assert replay.payload["generation_id"] == generation_a


# ---------------------------------------------------------------------------
# A4：绕过受控构建入口的 bundle 无法证明来源，必须拒绝
# ---------------------------------------------------------------------------


def test_bypass_controlled_builder_bundle_is_rejected(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """直接调 ``_build_replay_bundle_with_snapshot`` 或伪造对象都不被登记。"""
    out = tmp_path / "episode"
    _publish(resolved_config, out, frames=3)

    view = load_artifact_view(out)
    sources = replay_module._verify_and_resolve_sources(
        view.payload, out, strict=not view.legacy)
    config = replay_module._replay_config(view.payload, sources)
    model_path = replay_module._verify_loaded_model(view.payload, sources)
    artifacts = replay_module._artifacts_from_view(view, out)
    bypass = replay_module._build_replay_bundle_with_snapshot(
        artifacts, sources, config, model_path)
    assert id(bypass) not in replay_module._BUNDLE_GENERATIONS

    with pytest.raises(ArtifactIntegrityError, match="已登记实例"):
        replay_episode_artifacts(out, viewer=False, bundle=bypass)
    with pytest.raises(ArtifactIntegrityError, match="已登记实例"):
        replay_episode_artifacts(out, viewer=False, bundle=object())


# ---------------------------------------------------------------------------
# A5：反向“旧 arrays/EpisodeArtifacts → 新 bundle”必须被受控加载器拒绝
# ---------------------------------------------------------------------------


def test_tuning_replay_rejects_old_arrays_with_new_bundle(
    resolved_config: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """tuning_replay 分次 load/build 在替换窗口内必须拒绝旧数组配新模型。"""
    out = tmp_path / "episode"
    first = _publish(resolved_config, out, frames=3)
    first_copy = tmp_path / "generation_one_copy"
    shutil.copytree(out, first_copy)
    second = _publish(resolved_config, out, frames=5)
    assert second["generation_id"] != first["generation_id"]
    assert has_protocol_signal(out) is True

    real_load_episode_artifacts = artifacts_package.load_episode_artifacts

    def _stale_load(directory: Any) -> Any:
        """故障注入：受控加载器返回上一代真实产物（g1 目录副本）。"""
        assert Path(directory) == out
        return real_load_episode_artifacts(first_copy)

    monkeypatch.setattr(
        "src.sim.artifacts.load_episode_artifacts", _stale_load)

    with pytest.raises(
            tuning_replay_module.TuningReplayGenerationError) as excinfo:
        tuning_replay_module._load_v2_artifacts_controlled(out)
    message = str(excinfo.value)
    # 明确拒绝而不是静默拼接：错误信息同时给出旧数组代与当前清单代。
    assert "不一致" in message and "拒绝旧数组配新模型" in message
    assert first["generation_id"] in message
    assert second["generation_id"] in message


# ---------------------------------------------------------------------------
# A6：reader/overwrite 屏障（持读锁期间真实 writer 立即 busy）
# ---------------------------------------------------------------------------


def test_reader_session_blocks_real_writer_immediately(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """读取会话持锁期间，真实 writer 发布必须立即 ArtifactBusyError。"""
    out = tmp_path / "episode"
    _publish(resolved_config, out, frames=3)

    with ArtifactReadSession(out) as session:
        view = session.load_view()
        assert view.generation_id is not None
        started = time.perf_counter()
        thread, outcomes = _run_thread(
            lambda: write_episode_artifacts(
                _fabricated_result(resolved_config, frames=6), out))
        thread.join(30)
        elapsed = time.perf_counter() - started
        assert not thread.is_alive()
        assert outcomes
        state, result = outcomes[0]
        assert state == "error"
        assert isinstance(result, ArtifactBusyError)
        assert elapsed < 5.0


# ---------------------------------------------------------------------------
# B1：paper_smoke 续跑新协议目录只开一个受控会话并记录代际
# ---------------------------------------------------------------------------


def test_collect_runs_new_protocol_single_session_records_generation(
    resolved_config: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """新协议行：一次会话同时取 metrics 与 issues，generation 写入私有键。"""
    config = dataclasses.replace(resolved_config, seed=100)
    case = _write_resume_case(tmp_path, config)
    expected_metrics = resume_module._metrics_from_payload(case["payload"])
    opened, metrics_calls = _install_resume_counters(monkeypatch)

    result = _collect(case, tmp_path / "batch")
    records = result["records"]
    assert len(records) == 1
    record = records[0]
    assert opened == [case["artifact_dir"]]
    assert metrics_calls == []
    assert record["_artifact_generation"] == case["payload"]["generation_id"]
    for key, value in expected_metrics.items():
        assert record[key] == value
    assert str(record.get("artifact_error") or "") == ""

    header = (case["run_root"] / "runs.csv").read_text(
        encoding="utf-8").splitlines()[0].split(",")
    assert "_artifact_generation" not in header


# ---------------------------------------------------------------------------
# B2：legacy 路径保持原裸读行为与调用次数
# ---------------------------------------------------------------------------


def test_collect_runs_legacy_path_keeps_raw_metrics_read(
    resolved_config: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """legacy 目录：仍由 ``_artifact_metrics`` 裸读，不打开受控会话。"""
    config = dataclasses.replace(resolved_config, seed=100)
    case = _write_resume_case(tmp_path, config, legacy=True)
    assert has_protocol_signal(case["artifact_dir"]) is False
    expected_metrics = resume_module._metrics_from_payload(case["payload"])
    opened, metrics_calls = _install_resume_counters(monkeypatch)

    result = _collect(case, tmp_path / "batch")
    record = result["records"][0]
    assert opened == []
    assert len(metrics_calls) == 1
    assert record["_artifact_generation"] == ""
    for key, value in expected_metrics.items():
        assert record[key] == value
    assert resume_module._validate_completed_artifacts(
        case["resolved"], [record], case["run_root"]) == []


# ---------------------------------------------------------------------------
# B3：后置校验必须发现 metrics 来源代际已被新代覆盖
# ---------------------------------------------------------------------------


def test_validate_completed_artifacts_rejects_changed_generation(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """g1 汇总后目录被真实 writer 覆盖为 g2：后置校验报“产物代际已变化”。"""
    config = dataclasses.replace(resolved_config, seed=100)
    case = _write_resume_case(tmp_path, config, frames=3)
    first_generation = case["payload"]["generation_id"]
    records = _collect(case, tmp_path / "batch")["records"]
    assert records[0]["_artifact_generation"] == first_generation
    assert resume_module._validate_completed_artifacts(
        case["resolved"], records, case["run_root"]) == []

    second = write_episode_artifacts(
        _fabricated_result(config, frames=6), case["artifact_dir"])
    second_generation = second["generation_id"]
    assert second_generation != first_generation

    problems = resume_module._validate_completed_artifacts(
        case["resolved"], records, case["run_root"])
    assert len(problems) == 1
    text = problems[0]
    assert "产物代际已变化" in text and "拒绝拼接" in text
    assert first_generation in text
    assert second_generation in text

    # 缺少 records 代际记录的旧记录不得放行（拒绝无证据拼接）。
    without_generation = [dict(records[0])]
    without_generation[0].pop("_artifact_generation")
    missing = resume_module._validate_completed_artifacts(
        case["resolved"], without_generation, case["run_root"])
    assert any("缺少 metrics 代际记录" in item for item in missing)


# ---------------------------------------------------------------------------
# B2/T7：可选目标输入快照（加载时 raw_bytes + sha256 中性数据）
# ---------------------------------------------------------------------------
#
# 目标实现把“声明输入文件”的加载时原始字节与内容哈希作为中性数据交给
# artifacts；产物层只负责持久化与复核，不知道 joint_reference 等目标语义。
# 关键语义：源文件删除/改写后仍能从产物快照重建；篡改内容必须拒绝；同内容
# 不同来源路径的语义哈希不变；历史产物没有该字段时按“未知”处理、不补填。

_INPUT_SNAPSHOT_ROLE = "joint_reference"
_INPUT_JOINT_NAMES: tuple[str, ...] = (
    "r_joint1",
    "r_joint2",
    "r_joint3",
    "r_joint4",
    "r_joint5",
    "r_joint6",
)


def _reference_yaml_bytes(rows: int = 6) -> bytes:
    """构造 YAML 兼容的参考输入字节（JSON 是 YAML 子集，避免测试依赖转储差异）。"""
    payload = {
        "schema_version": 1,
        "dt": 0.02,
        "joint_names": list(_INPUT_JOINT_NAMES),
        "q_ref": [
            [0.01 * (row + 0.5 * column) for column in range(len(_INPUT_JOINT_NAMES))]
            for row in range(rows)
        ],
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _input_snapshot_entry(
    raw_bytes: bytes,
    source_path: Path | None = None,
) -> dict[str, Any]:
    """构造 artifacts 侧中性输入快照数据（role/sha256/raw_bytes/source_path）。"""
    return {
        "role": _INPUT_SNAPSHOT_ROLE,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "raw_bytes": raw_bytes,
        "source_path": source_path,
    }


def _publish_with_input_snapshot(
    config: Any,
    output_dir: Path,
    *,
    raw_bytes: bytes,
    source_path: Path | None = None,
) -> dict[str, Any]:
    """经真实 writer 发布一回合产物，并携带一个中性输入快照。"""
    return write_episode_artifacts_with_projection(
        _fabricated_result(config, frames=3),
        output_dir,
        input_snapshots={
            _INPUT_SNAPSHOT_ROLE: _input_snapshot_entry(raw_bytes, source_path)
        },
    )


def _load_artifacts(output_dir: Path) -> Any:
    """用公开读取入口加载产物（不做任何手写清单/哈希修复）。"""
    return artifacts_package.load_episode_artifacts(output_dir)


def test_input_snapshot_persisted_and_source_deletion_tolerated(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """raw_bytes 原样落盘、名单登记，源文件删除后仍可读出相同字节与哈希。"""
    config = dataclasses.replace(resolved_config, seed=110)
    raw = _reference_yaml_bytes()
    source = tmp_path / "joint_reference.yaml"
    source.write_bytes(raw)
    output = tmp_path / "episode"

    payload = _publish_with_input_snapshot(
        config, output, raw_bytes=raw, source_path=source
    )
    digest = hashlib.sha256(raw).hexdigest()
    assert payload["input_sha256"][_INPUT_SNAPSHOT_ROLE] == digest

    stored = (
        output / "snapshot" / "files" / "inputs" / f"{_INPUT_SNAPSHOT_ROLE}.bin"
    )
    assert stored.is_file(), "输入快照必须按角色落盘到 snapshot/files/inputs/"
    assert stored.read_bytes() == raw, "落盘必须是加载时原始字节（逐字节一致）"

    manifest = json.loads(
        (output / "snapshot" / "manifest.json").read_text(encoding="utf-8")
    )
    roles = {entry["role"] for entry in manifest["files"]}
    assert _INPUT_SNAPSHOT_ROLE in roles, "输入快照角色必须登记在快照清单中"

    # 源文件删除：仍然可以从产物快照读出加载时字节与哈希。
    source.unlink()
    snapshots = _load_artifacts(output).input_snapshots
    assert set(snapshots) == {_INPUT_SNAPSHOT_ROLE}
    snapshot = snapshots[_INPUT_SNAPSHOT_ROLE]
    assert snapshot.role == _INPUT_SNAPSHOT_ROLE
    assert snapshot.sha256 == digest
    assert snapshot.raw_bytes == raw
    assert snapshot.relative_path.endswith(f"{_INPUT_SNAPSHOT_ROLE}.bin")


def test_input_snapshot_keeps_load_time_bytes_after_source_mutation(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """加载与落盘之间改写源文件不能替换来源：产物保存加载时字节。"""
    config = dataclasses.replace(resolved_config, seed=111)
    raw = _reference_yaml_bytes()
    source = tmp_path / "joint_reference.yaml"
    source.write_bytes(raw)
    output = tmp_path / "episode"
    _publish_with_input_snapshot(config, output, raw_bytes=raw, source_path=source)

    changed = raw.replace(b"0.01", b"9.99")
    source.write_bytes(changed)
    snapshot = _load_artifacts(output).input_snapshots[_INPUT_SNAPSHOT_ROLE]
    assert snapshot.raw_bytes == raw, "产物不得保存落盘后源文件的当前内容"
    assert snapshot.sha256 == hashlib.sha256(raw).hexdigest()


def test_input_snapshot_rebuilds_joint_reference_after_source_deleted(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """B2/T7 端到端：源文件删除后从产物快照字节重建关节参考目标窗口。"""
    config = dataclasses.replace(resolved_config, seed=112)
    raw = _reference_yaml_bytes()
    source = tmp_path / "joint_reference.yaml"
    source.write_bytes(raw)
    output = tmp_path / "episode"
    _publish_with_input_snapshot(config, output, raw_bytes=raw, source_path=source)
    source.unlink()

    from src.ilqt.objectives.reference import (
        JointReference,
        load_joint_reference_from_bytes,
    )

    snapshot = _load_artifacts(output).input_snapshots[_INPUT_SNAPSHOT_ROLE]
    loaded = load_joint_reference_from_bytes(
        snapshot.raw_bytes, source_path=Path(snapshot.relative_path)
    )
    reference = JointReference.from_snapshot(loaded)
    assert reference.snapshot.sha256 == snapshot.sha256
    window = reference.window(
        start_step=2,
        horizon=2,
        dt=0.02,
        joint_names=_INPUT_JOINT_NAMES,
    )
    expected = np.asarray(
        json.loads(raw.decode("utf-8"))["q_ref"], dtype=np.float64
    )[2:5]
    np.testing.assert_array_equal(window, expected)


@pytest.mark.parametrize(
    "tamper",
    (
        pytest.param(lambda raw: raw[::-1], id="same-length-different-content"),
        pytest.param(lambda raw: raw + b"\ntampered: true\n", id="appended-bytes"),
    ),
)
def test_tampered_input_snapshot_rejected(
    resolved_config: Any,
    tmp_path: Path,
    tamper: Any,
) -> None:
    """篡改产物快照内容（同长度或改长度）后读取必须抛 ArtifactIntegrityError。"""
    config = dataclasses.replace(resolved_config, seed=113)
    raw = _reference_yaml_bytes()
    output = tmp_path / "episode"
    _publish_with_input_snapshot(config, output, raw_bytes=raw)

    stored = (
        output / "snapshot" / "files" / "inputs" / f"{_INPUT_SNAPSHOT_ROLE}.bin"
    )
    stored.write_bytes(tamper(raw))
    with pytest.raises(ArtifactIntegrityError):
        _load_artifacts(output)


def test_input_snapshot_declared_sha_mismatch_rejected_on_write(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """声明 sha256 与实际字节不符：writer 在任何发布前就拒绝。"""
    config = dataclasses.replace(resolved_config, seed=114)
    raw = _reference_yaml_bytes()
    output = tmp_path / "episode"
    entry = _input_snapshot_entry(raw)
    entry["sha256"] = "0" * 64
    with pytest.raises(ArtifactIntegrityError):
        write_episode_artifacts_with_projection(
            _fabricated_result(config, frames=3),
            output,
            input_snapshots={_INPUT_SNAPSHOT_ROLE: entry},
        )
    assert not (output / "v12_episode.json").exists(), "失败写入不得发布产物"


def test_unknown_input_snapshot_role_rejected(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """未声明的输入角色不得进入产物（避免无合同的数据通道）。"""
    config = dataclasses.replace(resolved_config, seed=115)
    raw = _reference_yaml_bytes()
    entry = _input_snapshot_entry(raw)
    with pytest.raises(ValueError):
        write_episode_artifacts_with_projection(
            _fabricated_result(config, frames=3),
            tmp_path / "episode",
            input_snapshots={"not_a_declared_role": entry},
        )


def test_absent_input_snapshot_read_as_empty_mapping(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """不携带输入快照时历史语义不变：payload 角色摘要为空、读取得到空映射。"""
    config = dataclasses.replace(resolved_config, seed=116)
    output = tmp_path / "episode"
    payload = write_episode_artifacts(_fabricated_result(config, frames=3), output)
    assert payload["input_sha256"].get(_INPUT_SNAPSHOT_ROLE) in (None, "")
    assert _load_artifacts(output).input_snapshots == {}


def test_input_snapshot_content_hash_survives_path_relocation(
    resolved_config: Any,
    tmp_path: Path,
) -> None:
    """同内容不同来源路径重定位：语义哈希（内容摘要）不变。"""
    raw = _reference_yaml_bytes()
    first_source = tmp_path / "first" / "joint_reference.yaml"
    second_source = tmp_path / "second" / "joint_reference.yaml"
    first_source.parent.mkdir()
    second_source.parent.mkdir()
    first_source.write_bytes(raw)
    second_source.write_bytes(raw)

    first = _publish_with_input_snapshot(
        dataclasses.replace(resolved_config, seed=117),
        tmp_path / "episode_first",
        raw_bytes=raw,
        source_path=first_source,
    )
    second = _publish_with_input_snapshot(
        dataclasses.replace(resolved_config, seed=117),
        tmp_path / "episode_second",
        raw_bytes=raw,
        source_path=second_source,
    )
    digest = hashlib.sha256(raw).hexdigest()
    assert first["input_sha256"][_INPUT_SNAPSHOT_ROLE] == digest
    assert second["input_sha256"][_INPUT_SNAPSHOT_ROLE] == digest
    first_snapshot = _load_artifacts(tmp_path / "episode_first").input_snapshots[
        _INPUT_SNAPSHOT_ROLE
    ]
    second_snapshot = _load_artifacts(tmp_path / "episode_second").input_snapshots[
        _INPUT_SNAPSHOT_ROLE
    ]
    assert first_snapshot.raw_bytes == second_snapshot.raw_bytes == raw
    assert first_snapshot.relative_path == second_snapshot.relative_path
