"""活跃消费者受控产物读取入口（B2/T1）的端到端行为测试。

覆盖 ``src/sim/artifacts/consumer_io.py`` 的公开入口，以及生产消费者
``scripts/exp/paper_smoke/artifacts.py::_artifact_metrics`` 的读取口径：

* 新协议目录同代读取：payload/数组与发布数据一致、代际与提交清单一致、
  同事务发布且已登记的兼容投影可经受控入口读取；
* 未登记兼容副本（磁盘上存在）与未登记名读取均被
  ``ArtifactIntegrityError`` 拒绝；
* 发布中断标记优先于任何 legacy 回退，统一抛 ``IncompleteArtifactError``；
* 另一线程持写锁时消费者立即 ``ArtifactBusyError``，释放后同代可读；
* legacy 目录保持裸读语义（``legacy=True``、``generation_id=None``）；
* ``load_legacy_episode_npz`` 对协议目录/协议文件名/缺 ``metadata`` 的契约；
* 生产消费者三态（新协议/中断/legacy）的 ``artifact_error`` 与数值口径。

全部用例只使用 ``tmp_path`` 与真实 writer/事务 API 发布合成回合产物，
不运行仿真、不 sleep 轮询、不 mock 任何被测消费者逻辑。
"""

from __future__ import annotations

import io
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

from test_episode_artifact_transaction import (  # 复用既有测试夹具
    _fabricated_result,
    _strip_new_protocol_signals,
)

from scripts.exp.paper_smoke.artifacts import _artifact_metrics
from src.sim.artifacts.consumer_io import (
    has_protocol_signal,
    load_legacy_episode_npz,
    open_consumer_artifacts,
)
from src.sim.artifacts.snapshot import (
    write_episode_artifacts,
    write_episode_artifacts_with_projection,
)
from src.sim.artifacts.transaction import (
    acquire_artifact_lock,
    clear_incomplete_marker,
    read_commit_manifest,
    write_incomplete_marker,
)
from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_NAME,
    ARTIFACT_JSON_NAME,
    ARTIFACT_NPZ_NAME,
    ArtifactBusyError,
    ArtifactIntegrityError,
    CompatProjection,
    IncompleteArtifactError,
)
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.types import V12EpisodeResult

#: 新协议 ``v12_episode.npz`` 的数组键集合（与 writer 物化口径一致）。
_NPZ_KEYS = frozenset(
    {
        "schema",
        "simulation_only",
        "X",
        "U",
        "ball_pos",
        "ball_vel",
        "time",
        "racket_pos",
    }
)

#: 兼容投影文件名（与 R1D 运行器一致）。
_COMPAT_JSON_NAME = "r1d_episode.json"
_COMPAT_NPZ_NAME = "r1d_episode.npz"


@pytest.fixture(scope="module")
def resolved_config() -> Any:
    """解析一次 V12 配置（不加载模型、不启动仿真）。"""
    return resolve_v12_config()


def _hit_result(resolved_config: Any) -> V12EpisodeResult:
    """构造带物理命中指标的合成回合结果（仅用于产物写入）。"""
    result = _fabricated_result(resolved_config)
    result.metrics.update(
        {
            "physical_hit": True,
            "physical_hit_type": "active",
            "physical_hit_step": 2,
        }
    )
    return result


def _publish(
    out: Path, resolved_config: Any
) -> tuple[dict[str, Any], V12EpisodeResult]:
    """用真实 writer 发布不带兼容投影的新协议产物。"""
    result = _hit_result(resolved_config)
    return write_episode_artifacts(result, out), result


def _projection(result: V12EpisodeResult) -> CompatProjection:
    """构造与 R1D 运行器同形的 ``r1d_episode.*`` 兼容投影。"""
    return CompatProjection(
        json_name=_COMPAT_JSON_NAME,
        npz_name=_COMPAT_NPZ_NAME,
        payload={"schema": "r1d_sim_episode_v1", "simulation_only": True, "seed": 42},
        arrays={
            "schema": np.array("r1d_sim_episode_v1"),
            "simulation_only": np.array(True),
            "X": result.X,
            "U": result.U,
            "ball_pos": result.ball_pos,
            "ball_vel": result.ball_vel,
            "t": result.time,
            "racket_pos": result.racket_pos,
        },
    )


def _publish_with_projection(
    out: Path, resolved_config: Any
) -> tuple[dict[str, Any], V12EpisodeResult, CompatProjection]:
    """用真实 writer 同事务发布新协议产物与兼容投影。"""
    result = _hit_result(resolved_config)
    projection = _projection(result)
    payload = write_episode_artifacts_with_projection(
        result, out, compat_projection=projection
    )
    return payload, result, projection


def _hold_write_lock(
    target: Path, acquired: threading.Event, release: threading.Event
) -> None:
    """在后台线程持写锁，直到 ``release`` 事件置位（事件同步，不 sleep）。"""
    lock = acquire_artifact_lock(target, purpose="test-writer")
    acquired.set()
    try:
        release.wait(timeout=30)
    finally:
        lock.release()


def _npz_arrays_equal(
    actual: dict[str, np.ndarray], expected: Any
) -> None:
    """逐键断言两个数组字典的数值一致（数组使用 np.testing 比较）。"""
    assert set(actual) == set(expected)
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], np.asarray(value))


# ---------------------------------------------------------------------------
# 1. 新协议同代读取与已登记兼容投影
# ---------------------------------------------------------------------------


def test_new_protocol_same_generation_payload_and_arrays(
    tmp_path: Path, resolved_config: Any
) -> None:
    """新协议目录同代读取：payload/数组与发布数据一致且代际等于清单。"""
    out = tmp_path / "episode"
    payload, result = _publish(out, resolved_config)
    manifest = read_commit_manifest(out / ARTIFACT_COMMIT_NAME)

    assert has_protocol_signal(out) is True
    assert manifest["generation_id"] == payload["generation_id"]

    with open_consumer_artifacts(out) as access:
        assert access.legacy is False
        assert access.generation_id == manifest["generation_id"]
        assert access.payload == payload
        assert access.arrays is not None
        _npz_arrays_equal(
            access.arrays,
            {
                "X": result.X,
                "U": result.U,
                "ball_pos": result.ball_pos,
                "ball_vel": result.ball_vel,
                "time": result.time,
                "racket_pos": result.racket_pos,
                "schema": np.array(access.arrays["schema"]),
                "simulation_only": np.array(access.arrays["simulation_only"]),
            },
        )
        assert access.read_bytes(ARTIFACT_NPZ_NAME) == (
            out / ARTIFACT_NPZ_NAME
        ).read_bytes()
        assert access.read_json() == payload
        assert set(access.read_npz()) == _NPZ_KEYS

    # 退出上下文后读锁必须已释放：当前线程可立即重新取得写锁。
    lock = acquire_artifact_lock(out, purpose="test-reacquire")
    try:
        assert lock.path.exists()
    finally:
        lock.release()


def test_new_protocol_registered_compat_projection(
    tmp_path: Path, resolved_config: Any
) -> None:
    """同事务发布的兼容投影可经受控入口按登记字节读取。"""
    out = tmp_path / "episode"
    payload, result, projection = _publish_with_projection(out, resolved_config)

    with open_consumer_artifacts(out) as access:
        assert access.generation_id == payload["generation_id"]
        assert access.read_json(_COMPAT_JSON_NAME) == projection.payload
        raw = access.read_bytes(_COMPAT_NPZ_NAME)
        assert raw == (out / _COMPAT_NPZ_NAME).read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            _npz_arrays_equal({name: data[name] for name in data.files}, projection.arrays)
        _npz_arrays_equal(access.read_npz(_COMPAT_NPZ_NAME), projection.arrays)

    # 兼容投影中的数组就是发布投影内容（与合成回合结果一致）。
    np.testing.assert_array_equal(projection.arrays["X"], result.X)


# ---------------------------------------------------------------------------
# 2. 未登记兼容副本 / 未登记名读取
# ---------------------------------------------------------------------------


def test_unregistered_compat_copy_on_disk_rejected(
    tmp_path: Path, resolved_config: Any
) -> None:
    """发布后再出现未登记的兼容副本文件时，打开目录必须整体拒绝。"""
    out = tmp_path / "episode"
    _publish(out, resolved_config)
    np.savez(out / _COMPAT_NPZ_NAME, X=np.zeros(2, dtype=np.float64))
    (out / _COMPAT_JSON_NAME).write_text(
        json.dumps({"schema": "r1d_sim_episode_v1"}), encoding="utf-8"
    )

    with pytest.raises(ArtifactIntegrityError), open_consumer_artifacts(out):
        pass


def test_unregistered_compat_name_read_rejected(
    tmp_path: Path, resolved_config: Any
) -> None:
    """未带兼容投影的新协议目录：按兼容投影名读取必须被拒绝（不降级裸读）。"""
    out = tmp_path / "episode"
    payload, _ = _publish(out, resolved_config)

    with open_consumer_artifacts(out) as access:
        with pytest.raises(ArtifactIntegrityError):
            access.read_npz(_COMPAT_NPZ_NAME)
        with pytest.raises(ArtifactIntegrityError):
            access.read_bytes(_COMPAT_NPZ_NAME)
        with pytest.raises(ArtifactIntegrityError):
            access.read_bytes(_COMPAT_JSON_NAME)
        # 协议自身登记文件仍可正常读取。
        assert access.read_json() == payload


# ---------------------------------------------------------------------------
# 3. 发布中断标记优先于 legacy 回退
# ---------------------------------------------------------------------------


def test_incomplete_marker_priority_over_legacy_fallback(
    tmp_path: Path, resolved_config: Any
) -> None:
    """中断标记在真实发布目录与 legacy 形态目录上都优先拒绝并阻止回退。"""
    out = tmp_path / "episode"
    payload, _ = _publish(out, resolved_config)
    write_incomplete_marker(out, payload["generation_id"])
    assert has_protocol_signal(out) is True
    with pytest.raises(IncompleteArtifactError), open_consumer_artifacts(out):
        pass

    # legacy 形态（无清单、payload 无 artifact_commit_version）叠加中断标记时，
    # 必须优先抛 IncompleteArtifactError，绝不能按旧裸读返回数据。
    legacy_out = tmp_path / "legacy-episode"
    legacy_payload, _ = _publish(legacy_out, resolved_config)
    legacy_payload = _strip_new_protocol_signals(legacy_out)
    assert has_protocol_signal(legacy_out) is False
    write_incomplete_marker(legacy_out, payload["generation_id"])
    assert has_protocol_signal(legacy_out) is True
    with pytest.raises(IncompleteArtifactError), open_consumer_artifacts(legacy_out):
        pass

    # 清标记后回到 legacy 裸读语义，验证拒绝确由中断标记触发。
    clear_incomplete_marker(legacy_out)
    with open_consumer_artifacts(legacy_out) as access:
        assert access.legacy is True
        assert access.generation_id is None
        assert access.payload == legacy_payload


# ---------------------------------------------------------------------------
# 4. 写锁占用（busy）与释放
# ---------------------------------------------------------------------------


def test_busy_writer_blocks_consumer_until_release(
    tmp_path: Path, resolved_config: Any
) -> None:
    """另一线程持写锁时消费者立即 busy；释放后同代可读。"""
    out = tmp_path / "episode"
    payload, _ = _publish(out, resolved_config)

    acquired = threading.Event()
    release = threading.Event()
    writer = threading.Thread(
        target=_hold_write_lock,
        args=(out, acquired, release),
        name="b2-consumer-writer",
        daemon=True,
    )
    writer.start()
    try:
        assert acquired.wait(timeout=10), "后台写锁线程未能取得写锁"
        with pytest.raises(ArtifactBusyError), open_consumer_artifacts(out):
            pass
    finally:
        release.set()
        writer.join(timeout=10)
    assert not writer.is_alive()

    with open_consumer_artifacts(out) as access:
        assert access.legacy is False
        assert access.generation_id == payload["generation_id"]


# ---------------------------------------------------------------------------
# 5. legacy 目录裸读语义
# ---------------------------------------------------------------------------


def test_legacy_directory_keeps_bare_read_semantics(
    tmp_path: Path, resolved_config: Any
) -> None:
    """无三信号的 legacy 目录：legacy=True、generation=None，读取直通文件。"""
    out = tmp_path / "episode"
    _publish(out, resolved_config)
    stripped_payload = _strip_new_protocol_signals(out)
    assert has_protocol_signal(out) is False

    with open_consumer_artifacts(out) as access:
        assert access.legacy is True
        assert access.generation_id is None
        assert access.payload == stripped_payload
        assert access.arrays is not None
        assert set(access.arrays) == _NPZ_KEYS
        assert access.read_json() == stripped_payload
        _npz_arrays_equal(access.read_npz(), access.arrays)
        assert access.read_bytes(ARTIFACT_JSON_NAME) == (
            out / ARTIFACT_JSON_NAME
        ).read_bytes()
        assert access.read_bytes(ARTIFACT_NPZ_NAME) == (
            out / ARTIFACT_NPZ_NAME
        ).read_bytes()


# ---------------------------------------------------------------------------
# 6. load_legacy_episode_npz 旧格式契约
# ---------------------------------------------------------------------------


def test_load_legacy_episode_npz_rejects_npz_inside_protocol_dir(
    tmp_path: Path, resolved_config: Any
) -> None:
    """受控新协议目录内的 ``v12_episode.npz`` 禁止被当作旧格式裸读。"""
    out = tmp_path / "episode"
    _publish(out, resolved_config)

    with pytest.raises(ArtifactIntegrityError):
        load_legacy_episode_npz(out / ARTIFACT_NPZ_NAME)


@pytest.mark.parametrize("name", [_COMPAT_NPZ_NAME, ARTIFACT_NPZ_NAME])
def test_load_legacy_episode_npz_rejects_protocol_file_name(
    tmp_path: Path, name: str
) -> None:
    """独立目录中仅因协议文件名（r1d/v12 episode NPZ）也必须拒绝。"""
    standalone_dir = tmp_path / "standalone"
    standalone_dir.mkdir()
    path = standalone_dir / name
    np.savez(path, metadata=np.array('{"seed": 7}'), X=np.zeros(2))

    with pytest.raises(ArtifactIntegrityError):
        load_legacy_episode_npz(path)


def test_load_legacy_episode_npz_reads_old_format_with_metadata(
    tmp_path: Path,
) -> None:
    """真实旧格式（np.savez 含 metadata JSON 字符串）返回完整数组字典。"""
    path = tmp_path / "old_format_episode.npz"
    metadata = {"seed": 42, "source": "legacy"}
    np.savez(
        path,
        metadata=np.array(json.dumps(metadata)),
        X=np.arange(6, dtype=np.float64).reshape(3, 2),
        t=np.arange(3, dtype=np.float64),
    )

    loaded = load_legacy_episode_npz(path)

    assert "metadata" in loaded
    assert json.loads(str(loaded["metadata"])) == metadata
    np.testing.assert_array_equal(
        loaded["X"], np.arange(6, dtype=np.float64).reshape(3, 2)
    )
    np.testing.assert_array_equal(loaded["t"], np.arange(3, dtype=np.float64))


def test_load_legacy_episode_npz_requires_metadata(tmp_path: Path) -> None:
    """缺少 ``metadata`` 的普通 NPZ 不是旧格式 episode，必须报 ValueError。"""
    path = tmp_path / "plain_arrays.npz"
    np.savez(path, X=np.zeros(2, dtype=np.float64))

    with pytest.raises(ValueError):
        load_legacy_episode_npz(path)


# ---------------------------------------------------------------------------
# 7. 生产消费者（paper_smoke）三态行为
# ---------------------------------------------------------------------------


def test_paper_smoke_metrics_new_protocol(
    tmp_path: Path, resolved_config: Any
) -> None:
    """生产消费者对新协议目录返回受控读取的命中数值且无 artifact_error。"""
    out = tmp_path / "episode"
    _publish(out, resolved_config)

    metrics = _artifact_metrics(out)

    assert metrics["artifact_error"] == ""
    assert metrics["physical_hit"] is True
    assert metrics["physical_hit_type"] == "active"
    assert metrics["physical_hit_step"] == 2
    assert metrics["v_racket_at_hit"] == pytest.approx(1.2)
    assert metrics["ball_out_speed"] == pytest.approx(5.0)
    assert metrics["contact_event_count"] == 0


def test_paper_smoke_metrics_incomplete(
    tmp_path: Path, resolved_config: Any
) -> None:
    """中断标记目录：生产消费者显式 artifact_error，绝不返回未校验数值。"""
    out = tmp_path / "episode"
    payload, _ = _publish(out, resolved_config)
    write_incomplete_marker(out, payload["generation_id"])

    metrics = _artifact_metrics(out)

    assert metrics["artifact_error"].startswith("artifact_incomplete")
    assert metrics["physical_hit"] == ""


def test_paper_smoke_metrics_legacy(
    tmp_path: Path, resolved_config: Any
) -> None:
    """legacy 目录：生产消费者保持旧裸读取值且无 artifact_error。"""
    out = tmp_path / "episode"
    _publish(out, resolved_config)
    _strip_new_protocol_signals(out)

    metrics = _artifact_metrics(out)

    assert metrics["artifact_error"] == ""
    assert metrics["physical_hit"] is True
    assert metrics["v_racket_at_hit"] == pytest.approx(1.2)
    assert metrics["ball_out_speed"] == pytest.approx(5.0)


def test_writer_persists_safety_stop_count_and_evaluation_skipped_reason(
    tmp_path: Path, resolved_config: Any
) -> None:
    """真实 writer 落盘：安全停止次数与评价跳过原因可从产物独立核验。

    B2/S9（用户协调事项①）：这两项此前只存在于 metrics（及 safety_evidence
    内层），不随 v2 payload 落盘；补透传后必须能从磁盘产物直接读回，且与
    metrics 单源一致（缺失不写、不伪造）。
    """
    result = _fabricated_result(resolved_config)
    result.metrics.update(
        {
            "safety_stop_count": 1,
            "evaluation_skipped_reason": "wall_timeout",
        }
    )
    out = tmp_path / "episode"
    payload = write_episode_artifacts(result, out)
    assert payload["safety_stop_count"] == 1
    assert payload["evaluation_skipped_reason"] == "wall_timeout"

    on_disk = json.loads((out / ARTIFACT_JSON_NAME).read_text(encoding="utf-8"))
    assert on_disk["schema"] == "v12_episode_v2"
    assert on_disk["safety_stop_count"] == 1
    assert on_disk["evaluation_skipped_reason"] == "wall_timeout"
