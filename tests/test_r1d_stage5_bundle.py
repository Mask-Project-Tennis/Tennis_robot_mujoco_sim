"""R1D 阶段 5A：V12 位置模式轨迹转换与 SHA256 自证 bundle 测试。

覆盖设计规格 §4.2 的写侧/读侧契约：

* 合法 V12 v2 R1D ``position`` 命中回合 → ``convert_v12_episode_to_bundle`` →
  ``write_r1d_replay_bundle`` → ``load_r1d_replay_bundle`` 全链路，数组与
  标量元数据逐项对齐；
* ``actual`` / ``desired`` 两种轨迹来源的精确对齐（``desired`` 必须等于
  ``np.vstack([X[0:1, :7], U])``，时间轴归零、帧数 ``N+1``）；
* 13 个 conversion 拒绝码与 4 个 bundle 拒绝码逐一构造并断言
  ``exc.value.reason_code``（不依赖自然语言）；
* 写盘原子性（已存在非空目标拒绝、失败不留半成品临时目录）、JSON/NPZ
  字节级 SHA256 自证、数组只读、导入零副作用。

全部用例只使用 ``tmp_path`` 与真实 writer 产物，不运行仿真、不连接硬件。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.real.r1d.stage5_bundle import (
    BUNDLE_JSON_NAME,
    BUNDLE_NPZ_NAME,
    R1D_STAGE5_BUNDLE_SCHEMA,
    R1DReplayBundle,
    R1DStage5BundleError,
    R1DStage5ConversionError,
    convert_v12_episode_to_bundle,
    load_r1d_replay_bundle,
    write_r1d_replay_bundle,
)
from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.sim.artifacts import EPISODE_SCHEMA, write_episode_artifacts
from src.sim.artifacts.serialization import build_episode_payload
from src.sim.artifacts.snapshot import write_v12_r1d_artifacts
from src.sim.artifacts.transaction import (
    build_commit_manifest,
    write_commit_manifest,
    write_incomplete_marker,
)
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.types import V12EpisodeResult

_RIGHT_PROFILE_PATH = ROOT / "configs" / "robots" / "r1d_right.yaml"
_LEFT_PROFILE_PATH = ROOT / "configs" / "robots" / "r1d_left.yaml"
_RM65_PROFILE_PATH = ROOT / "configs" / "robots" / "rm65.yaml"
_R1D_ROBOT_ID = "unitree_r1d"
_FRAMES = 5
_ARRAY_KEYS = ("X", "U", "ball_pos", "ball_vel", "time", "racket_pos")
_NPZ_BUNDLE_KEYS = frozenset({"q_model_rad", "t_s", "dq_reference_rad_s"})

#: conversion 拒绝码全集（设计规格 §4.2.1）。
_CONVERSION_CODES = frozenset(
    {
        "not_a_directory",
        "uncommitted_or_legacy_artifact",
        "artifact_integrity_error",
        "schema_mismatch",
        "robot_id_mismatch",
        "joint_layout_mismatch",
        "unsupported_control_mode",
        "incomplete_episode",
        "failed_episode",
        "non_active_hit",
        "invalid_array_shape",
        "non_finite_array",
        "invalid_timeline",
    }
)

#: bundle 读取拒绝码全集（设计规格 §4.2.3 与模块 docstring）。
_BUNDLE_CODES = frozenset(
    {
        "not_a_directory",
        "unconverted_simulation_artifact",
        "symlink_forbidden",
        "bundle_integrity_error",
    }
)

#: 测试异常类型（builder 返回值的结构化说明）。
ConversionCase = tuple[Path, RobotProfile, dict[str, Any]]


@lru_cache(maxsize=1)
def _right_profile() -> RobotProfile:
    """加载 R1D 右臂机器人描述（缓存；只读）。"""
    return load_robot_profile(_RIGHT_PROFILE_PATH)


@lru_cache(maxsize=1)
def _left_profile() -> RobotProfile:
    """加载 R1D 左臂机器人描述（缓存；只读）。"""
    return load_robot_profile(_LEFT_PROFILE_PATH)


@lru_cache(maxsize=1)
def _rm65_profile() -> RobotProfile:
    """加载 RM65 机器人描述（缓存；只读）。"""
    return load_robot_profile(_RM65_PROFILE_PATH)


@lru_cache(maxsize=1)
def _resolved_config() -> Any:
    """解析一次 V12 配置（缓存；只读，用于构造合成回合结果）。"""
    return resolve_v12_config()


def _profile(side: str) -> RobotProfile:
    """按侧别返回 R1D 机器人描述。"""
    return _right_profile() if side == "right" else _left_profile()


def _model_entry(side: str = "right") -> dict[str, Any]:
    """构造 ``model_dependency_manifest`` 条目（真实 R1D 模板文件）。"""
    model_name = f"r1d_model_{side}.xml"
    return {
        "role": "model",
        "source": str(ROOT / "src" / "robot" / model_name),
        "relative_path": f"model/{model_name}",
    }


def _make_result(
    *,
    robot_id: str = _R1D_ROBOT_ID,
    joint_names: tuple[str, ...] | None = None,
    mode: str = "position",
    frames: int = _FRAMES,
    metrics_extra: Mapping[str, Any] | None = None,
    side: str = "right",
) -> V12EpisodeResult:
    """构造不依赖仿真的 R1D ``V12EpisodeResult``（产物写入夹具）。"""
    config = _resolved_config()
    names = tuple(joint_names) if joint_names is not None else _profile(side).active_joint_names
    n = len(names)
    rng = np.random.default_rng(20261212 + frames)
    t = np.arange(frames + 1, dtype=float) * float(config.dt)
    joints = np.arange(1, n + 1, dtype=float)
    q = 0.1 * np.sin(t)[:, None] * joints[None, :] + 0.02 * rng.normal(size=(frames + 1, n))
    dq = 0.5 * np.cos(t)[:, None] * joints[None, :]
    x = np.hstack([q, dq])
    u = 0.1 * np.sin(t[:-1])[:, None] * joints[None, :]
    ball_pos = np.column_stack([0.3 - 2.0 * t, 0.1 + 0.2 * t, 1.0 - 0.5 * t])
    ball_vel = np.tile(np.array([-2.0, 0.2, -0.5]), (frames + 1, 1))
    racket_pos = np.column_stack([0.3 + 0.1 * t, -0.05 + 0.2 * t, 1.05 + 0.3 * t])
    metrics: dict[str, Any] = {
        "total_steps": frames + 1,
        "safe_steps": frames + 1,
        "mpc_done": True,
        "wall_time_s": 1.5,
        "phase_timings": {},
        "backend": {"requested": "cpp", "effective": "python-analytic"},
        "pos_error": 0.02,
        "min_dist": 0.01,
        "proximity": {
            "ball_radius": 0.033,
            "racket_radius": 0.12,
            "proximity_margin": 0.03,
        },
        "physical_hit": True,
        "physical_hit_type": "active",
        "physical_hit_step": 2,
        "physical_hit_rule": "first_physical_face_contact_face_speed_0p3",
    }
    if metrics_extra:
        metrics.update(dict(metrics_extra))
    return V12EpisodeResult(
        config=config,
        robot_id=robot_id,
        mode=mode,
        joint_names=names,
        dt=float(config.dt),
        racket_id="blade100_v9_reference",
        X=x,
        U=u,
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        time=t,
        racket_pos=racket_pos,
        hit_type="active",
        hit_step=2,
        active_contact=True,
        passive_contact=False,
        v_ee_at_hit=1.2,
        p_ee_at_hit=np.array([0.3, 0.0, 1.0]),
        ball_pos_at_hit=np.array([0.3, 0.0, 1.0]),
        ball_out_speed=5.0,
        ball_out_vy=1.0,
        metrics=metrics,
        model_dependency_manifest=[_model_entry(side)],
    )


def _write_episode(
    tmp_path: Path,
    result: V12EpisodeResult | None = None,
    *,
    name: str = "episode",
) -> Path:
    """用真实 writer 发布一份 V12 v2 产物目录。"""
    target = tmp_path / name
    write_episode_artifacts(result if result is not None else _make_result(), target)
    return target


def _write_legacy_episode(tmp_path: Path) -> Path:
    """构造 legacy（无提交清单）的 V12 产物目录。"""
    result = _make_result()
    target = tmp_path / "legacy_episode"
    target.mkdir()
    payload = build_episode_payload(result)
    assert "artifact_commit_version" not in payload
    (target / "v12_episode.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (target / "v12_episode.npz").open("wb") as handle:
        np.savez(
            handle,
            X=np.asarray(result.X, dtype=float),
            U=np.asarray(result.U, dtype=float),
            ball_pos=np.asarray(result.ball_pos, dtype=float),
            ball_vel=np.asarray(result.ball_vel, dtype=float),
            time=np.asarray(result.time, dtype=float),
            racket_pos=np.asarray(result.racket_pos, dtype=float),
        )
    return target


def _rewrite_episode(
    episode_dir: Path,
    *,
    payload_mutator: Callable[[dict[str, Any]], None] | None = None,
    arrays_mutator: Callable[[dict[str, np.ndarray]], None] | None = None,
) -> Path:
    """改写**已提交**产物的 JSON/NPZ 并重建提交清单（测试篡改夹具）。"""
    payload_path = episode_dir / "v12_episode.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    if payload_mutator is not None:
        payload_mutator(payload)
    payload_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if arrays_mutator is not None:
        npz_path = episode_dir / "v12_episode.npz"
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
        arrays_mutator(arrays)
        with npz_path.open("wb") as handle:
            np.savez(handle, **arrays)
    manifest = build_commit_manifest(
        episode_dir,
        generation_id=str(payload["generation_id"]),
        episode_schema=str(payload["schema"]),
    )
    write_commit_manifest(episode_dir, manifest)
    return episode_dir


def _tree_digest(root: Path) -> str:
    """计算目录内全部文件（相对路径 + 字节）的 SHA256 摘要。"""
    hasher = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        hasher.update(path.relative_to(root).as_posix().encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _sha256_file(path: Path) -> str:
    """计算文件字节的 SHA256。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _conversion_reason(
    episode_dir: Path,
    profile: RobotProfile | None = None,
    **kwargs: Any,
) -> str:
    """断言 conversion 拒绝并返回其 ``reason_code``。"""
    with pytest.raises(R1DStage5ConversionError) as exc_info:
        convert_v12_episode_to_bundle(
            episode_dir, profile if profile is not None else _right_profile(), **kwargs
        )
    return exc_info.value.reason_code


def _bundle_reason(bundle_dir: Path) -> str:
    """断言 bundle 读取拒绝并返回其 ``reason_code``。"""
    with pytest.raises(R1DStage5BundleError) as exc_info:
        load_r1d_replay_bundle(bundle_dir)
    return exc_info.value.reason_code


def _make_bundle(tmp_path: Path) -> tuple[Path, R1DReplayBundle]:
    """构造一份转换后的 bundle（不写盘），返回 (产物目录, bundle)。"""
    episode_dir = _write_episode(tmp_path)
    bundle = convert_v12_episode_to_bundle(episode_dir, _right_profile())
    return episode_dir, bundle


def _write_bundle(tmp_path: Path) -> tuple[Path, R1DReplayBundle]:
    """转换并写出 bundle，返回 (bundle 目录, bundle)。"""
    _episode_dir, bundle = _make_bundle(tmp_path)
    target = tmp_path / "bundle"
    written = write_r1d_replay_bundle(bundle, target)
    assert written == target
    return written, bundle


def _symlink(target: Path, link: Path, *, is_directory: bool) -> None:
    """创建符号链接；平台不支持时跳过（Linux 必须真实执行）。"""
    try:
        os.symlink(target, link, target_is_directory=is_directory)
    except (OSError, NotImplementedError) as exc:  # pragma: no cover - 仅非 Linux
        pytest.skip(f"当前平台不支持符号链接：{exc}")


# ---------------------------------------------------------------------------
# 常量与基本契约
# ---------------------------------------------------------------------------


def test_module_constants_are_frozen() -> None:
    """bundle schema 与文件名常量是设计规格约定的冻结字面量。"""
    assert R1D_STAGE5_BUNDLE_SCHEMA == "r1d_stage5_replay_bundle_v1"
    assert BUNDLE_JSON_NAME == "r1d_replay_bundle.json"
    assert BUNDLE_NPZ_NAME == "r1d_replay_bundle.npz"
    assert len(_CONVERSION_CODES) == 13
    assert len(_BUNDLE_CODES) == 4


def test_reason_codes_are_value_errors() -> None:
    """两个拒绝异常类型都是 ValueError 子类且携带 reason_code 属性。"""
    conversion = R1DStage5ConversionError("schema_mismatch", "测试")
    assert isinstance(conversion, ValueError)
    assert conversion.reason_code == "schema_mismatch"
    bundle_error = R1DStage5BundleError("not_a_directory", "测试")
    assert isinstance(bundle_error, ValueError)
    assert bundle_error.reason_code == "not_a_directory"


# ---------------------------------------------------------------------------
# 转换：actual / desired 精确对齐与元数据
# ---------------------------------------------------------------------------


def test_convert_actual_trajectory_matches_episode(tmp_path: Path) -> None:
    """``actual`` 轨迹直接取 ``X[:, :7]``，dq 参考取 ``X[:, 7:14]``。"""
    result = _make_result()
    episode_dir = _write_episode(tmp_path, result)
    bundle = convert_v12_episode_to_bundle(episode_dir, _right_profile())

    assert bundle.schema == R1D_STAGE5_BUNDLE_SCHEMA
    assert bundle.stage5_converted is True
    assert bundle.robot_id == _R1D_ROBOT_ID
    assert bundle.side == "right"
    assert bundle.joint_names == tuple(_right_profile().active_joint_names)
    assert bundle.source_control_mode == "position"
    assert bundle.trajectory_source == "actual"
    assert bundle.n_frames == result.X.shape[0] == _FRAMES + 1
    assert bundle.original_dt_s == pytest.approx(float(result.dt), abs=0.0)
    assert bundle.original_duration_s == pytest.approx(
        float(result.time[-1] - result.time[0]), abs=1e-12
    )

    np.testing.assert_array_equal(
        bundle.q_model_rad, np.asarray(result.X, dtype=float)[:, :7]
    )
    np.testing.assert_array_equal(
        bundle.t_s, np.asarray(result.time, dtype=float) - float(result.time[0])
    )
    np.testing.assert_array_equal(
        bundle.dq_reference_rad_s, np.asarray(result.X, dtype=float)[:, 7:14]
    )
    assert bundle.t_s[0] == 0.0


def test_convert_desired_trajectory_aligns_prefix_and_controls(tmp_path: Path) -> None:
    """``desired`` 轨迹必须等于 ``np.vstack([X[0:1, :7], U])`` 且行数 N+1。"""
    result = _make_result()
    episode_dir = _write_episode(tmp_path, result)
    bundle = convert_v12_episode_to_bundle(
        episode_dir, _right_profile(), trajectory_source="desired"
    )

    assert bundle.trajectory_source == "desired"
    expected = np.vstack(
        [np.asarray(result.X, dtype=float)[0:1, :7], np.asarray(result.U, dtype=float)]
    )
    np.testing.assert_array_equal(bundle.q_model_rad, expected)
    assert bundle.q_model_rad.shape == (_FRAMES + 1, 7)
    assert bundle.n_frames == _FRAMES + 1
    assert bundle.t_s[0] == 0.0
    # dq 参考与轨迹来源无关，始终来自实际状态 X 的后 7 列。
    np.testing.assert_array_equal(
        bundle.dq_reference_rad_s, np.asarray(result.X, dtype=float)[:, 7:14]
    )


def test_bundle_arrays_are_read_only(tmp_path: Path) -> None:
    """bundle 内三个数组拷贝后只读，写入必须抛 ValueError。"""
    _episode_dir, bundle = _make_bundle(tmp_path)
    for array in (bundle.q_model_rad, bundle.t_s, bundle.dq_reference_rad_s):
        assert array.flags.writeable is False
        with pytest.raises(ValueError):
            array[0, ...] = 0.0


def test_convert_provenance_self_evidence_and_kinematics(tmp_path: Path) -> None:
    """provenance 携带源哈希/来源标识，kinematic_summary 是可复算的描述统计。"""
    result = _make_result()
    episode_dir = _write_episode(tmp_path, result)
    bundle = convert_v12_episode_to_bundle(episode_dir, _right_profile())

    from src.sim.artifacts import load_episode_artifacts

    loaded = load_episode_artifacts(episode_dir)
    provenance = bundle.provenance
    assert isinstance(provenance, Mapping)
    assert provenance["source_generation_id"] == loaded.generation_id
    assert provenance["source_episode_schema"] == EPISODE_SCHEMA
    assert provenance["source_simulation_only"] is True
    assert provenance["source_json_sha256"] == _sha256_file(
        episode_dir / "v12_episode.json"
    )
    assert provenance["source_npz_sha256"] == _sha256_file(episode_dir / "v12_episode.npz")
    assert dict(provenance["source_input_sha256"]) == dict(loaded.payload["input_sha256"])
    hit_summary = provenance["source_hit_summary"]
    assert isinstance(hit_summary, Mapping)
    assert hit_summary["physical_hit"] is True
    assert hit_summary["physical_hit_type"] == "active"
    assert provenance["allow_non_hit"] is False
    assert isinstance(provenance["converted_at_utc"], str)
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", provenance["converted_at_utc"]
    )
    code_sha = provenance["code_sha"]
    assert code_sha is None or re.fullmatch(r"[0-9a-f]{40}", code_sha)

    summary = bundle.kinematic_summary
    assert isinstance(summary, Mapping)
    q = np.asarray(result.X, dtype=float)[:, :7]
    t_s = np.asarray(result.time, dtype=float) - float(result.time[0])
    expected_dq_speed = np.diff(q, axis=0) / np.diff(t_s)[:, None]
    racket_speed = np.linalg.norm(
        np.diff(np.asarray(result.racket_pos, dtype=float), axis=0), axis=1
    ) / np.diff(t_s)
    assert summary["q_min_rad"] == pytest.approx(list(np.min(q, axis=0)))
    assert summary["q_max_rad"] == pytest.approx(list(np.max(q, axis=0)))
    assert summary["max_abs_finite_diff_dq_rad_s"] == pytest.approx(
        float(np.max(np.abs(expected_dq_speed))), rel=1e-9
    )
    assert summary["reference_peak_racket_speed_m_s"] == pytest.approx(
        float(np.max(racket_speed)), rel=1e-9
    )


def test_convert_does_not_modify_source_directory(tmp_path: Path) -> None:
    """转换是受控只读操作：源产物目录字节在转换前后不变。"""
    episode_dir = _write_episode(tmp_path)
    before = _tree_digest(episode_dir)
    convert_v12_episode_to_bundle(episode_dir, _right_profile())
    assert _tree_digest(episode_dir) == before


def test_convert_clean_episode_can_be_opted_out(tmp_path: Path) -> None:
    """``require_clean_episode=False`` 时失败回合可转换（元数据如实保留）。"""
    failed = _make_result(metrics_extra={"failure_reason": "ball_unreachable"})
    assert (
        _conversion_reason(_write_episode(tmp_path, failed)) == "failed_episode"
    )
    episode_dir = _write_episode(tmp_path, failed, name="failed_episode")
    bundle = convert_v12_episode_to_bundle(
        episode_dir, _right_profile(), require_clean_episode=False
    )
    assert bundle.trajectory_source == "actual"
    assert bundle.provenance["allow_non_hit"] is False


def test_convert_non_active_hit_can_be_opted_out(tmp_path: Path) -> None:
    """``require_active_hit=False`` 时允许非命中回合并记录 ``allow_non_hit``。"""
    missed = _make_result(
        metrics_extra={"physical_hit": False, "physical_hit_type": "miss"}
    )
    assert _conversion_reason(_write_episode(tmp_path, missed)) == "non_active_hit"
    episode_dir = _write_episode(tmp_path, missed, name="missed_episode")
    bundle = convert_v12_episode_to_bundle(
        episode_dir, _right_profile(), require_active_hit=False
    )
    assert bundle.provenance["allow_non_hit"] is True


# ---------------------------------------------------------------------------
# conversion 拒绝码：逐一构造
# ---------------------------------------------------------------------------


def _case_missing_path(tmp_path: Path) -> ConversionCase:
    return tmp_path / "不存在的目录", _right_profile(), {}


def _case_bare_npz(tmp_path: Path) -> ConversionCase:
    target = tmp_path / "episode.npz"
    np.savez(target, X=np.zeros((2, 14)))
    return target, _right_profile(), {}


def _case_empty_dir(tmp_path: Path) -> ConversionCase:
    target = tmp_path / "empty"
    target.mkdir()
    return target, _right_profile(), {}


def _case_legacy_dir(tmp_path: Path) -> ConversionCase:
    return _write_legacy_episode(tmp_path), _right_profile(), {}


def _case_incomplete_marker(tmp_path: Path) -> ConversionCase:
    from src.sim.artifacts import load_episode_artifacts

    target = _write_episode(tmp_path)
    generation = load_episode_artifacts(target).generation_id
    assert generation is not None
    write_incomplete_marker(target, generation)
    return target, _right_profile(), {}


def _case_tampered_protocol_dir(tmp_path: Path) -> ConversionCase:
    target = _write_episode(tmp_path)
    npz_path = target / "v12_episode.npz"
    npz_path.write_bytes(npz_path.read_bytes() + b"tamper")
    return target, _right_profile(), {}


def _case_schema_mismatch(tmp_path: Path) -> ConversionCase:
    target = _rewrite_episode(
        _write_episode(tmp_path),
        payload_mutator=lambda payload: payload.__setitem__(
            "schema", "v12_episode_v1"
        ),
    )
    return target, _right_profile(), {}


def _case_robot_id_mismatch(tmp_path: Path) -> ConversionCase:
    result = _make_result(robot_id="rm65")
    return _write_episode(tmp_path, result), _right_profile(), {}


def _case_robot_id_not_r1d(tmp_path: Path) -> ConversionCase:
    return _write_episode(tmp_path), _rm65_profile(), {}


def _case_joint_layout_wrong_count(tmp_path: Path) -> ConversionCase:
    result = _make_result(joint_names=_rm65_profile().active_joint_names)
    return _write_episode(tmp_path, result), _right_profile(), {}


def _case_joint_layout_wrong_side(tmp_path: Path) -> ConversionCase:
    result = _make_result(joint_names=_left_profile().active_joint_names)
    return _write_episode(tmp_path, result), _right_profile(), {}


def _case_torque_mode(tmp_path: Path) -> ConversionCase:
    return _write_episode(tmp_path, _make_result(mode="torque")), _right_profile(), {}


def _case_control_section_torque(tmp_path: Path) -> ConversionCase:
    target = _rewrite_episode(
        _write_episode(tmp_path),
        payload_mutator=lambda payload: payload["control"].__setitem__(
            "mode", "torque"
        ),
    )
    return target, _right_profile(), {}


def _case_incomplete_episode(tmp_path: Path) -> ConversionCase:
    result = _make_result(metrics_extra={"incomplete_frames": [2]})
    return _write_episode(tmp_path, result), _right_profile(), {}


def _case_failed_episode(tmp_path: Path) -> ConversionCase:
    result = _make_result(metrics_extra={"failure_reason": "ball_unreachable"})
    return _write_episode(tmp_path, result), _right_profile(), {}


def _case_non_active_hit(tmp_path: Path) -> ConversionCase:
    result = _make_result(
        metrics_extra={"physical_hit": False, "physical_hit_type": "miss"}
    )
    return _write_episode(tmp_path, result), _right_profile(), {}


def _case_invalid_array_shape(tmp_path: Path) -> ConversionCase:
    def mutate(arrays: dict[str, np.ndarray]) -> None:
        arrays["X"] = arrays["X"][:-1]

    target = _rewrite_episode(_write_episode(tmp_path), arrays_mutator=mutate)
    return target, _right_profile(), {}


def _case_non_finite_array(tmp_path: Path) -> ConversionCase:
    def mutate(arrays: dict[str, np.ndarray]) -> None:
        arrays["X"][0, 0] = np.nan

    target = _rewrite_episode(_write_episode(tmp_path), arrays_mutator=mutate)
    return target, _right_profile(), {}


def _case_invalid_timeline_dt(tmp_path: Path) -> ConversionCase:
    target = _rewrite_episode(
        _write_episode(tmp_path),
        payload_mutator=lambda payload: payload.__setitem__("dt", 0.0),
    )
    return target, _right_profile(), {}


def _case_invalid_timeline_duplicate(tmp_path: Path) -> ConversionCase:
    def mutate(arrays: dict[str, np.ndarray]) -> None:
        arrays["time"][2] = arrays["time"][1]

    target = _rewrite_episode(_write_episode(tmp_path), arrays_mutator=mutate)
    return target, _right_profile(), {}


def _case_invalid_timeline_non_uniform(tmp_path: Path) -> ConversionCase:
    def mutate(arrays: dict[str, np.ndarray]) -> None:
        arrays["time"][2] = arrays["time"][2] + 1e-3

    target = _rewrite_episode(_write_episode(tmp_path), arrays_mutator=mutate)
    return target, _right_profile(), {}


_CONVERSION_CASES: tuple[tuple[str, Callable[[Path], ConversionCase]], ...] = (
    ("not_a_directory", _case_missing_path),
    ("not_a_directory_bare_npz", _case_bare_npz),
    ("not_a_directory_empty_dir", _case_empty_dir),
    ("uncommitted_or_legacy_artifact", _case_legacy_dir),
    ("uncommitted_or_legacy_artifact_incomplete", _case_incomplete_marker),
    ("artifact_integrity_error", _case_tampered_protocol_dir),
    ("schema_mismatch", _case_schema_mismatch),
    ("robot_id_mismatch", _case_robot_id_mismatch),
    ("robot_id_mismatch_profile", _case_robot_id_not_r1d),
    ("joint_layout_mismatch_count", _case_joint_layout_wrong_count),
    ("joint_layout_mismatch_side", _case_joint_layout_wrong_side),
    ("unsupported_control_mode_torque", _case_torque_mode),
    ("unsupported_control_mode_control_section", _case_control_section_torque),
    ("incomplete_episode", _case_incomplete_episode),
    ("failed_episode", _case_failed_episode),
    ("non_active_hit", _case_non_active_hit),
    ("invalid_array_shape", _case_invalid_array_shape),
    ("non_finite_array", _case_non_finite_array),
    ("invalid_timeline_dt", _case_invalid_timeline_dt),
    ("invalid_timeline_duplicate", _case_invalid_timeline_duplicate),
    ("invalid_timeline_non_uniform", _case_invalid_timeline_non_uniform),
)


_CONVERSION_EXPECTATIONS: dict[str, str] = {
    "not_a_directory": "not_a_directory",
    "not_a_directory_bare_npz": "not_a_directory",
    "not_a_directory_empty_dir": "not_a_directory",
    "uncommitted_or_legacy_artifact": "uncommitted_or_legacy_artifact",
    "uncommitted_or_legacy_artifact_incomplete": "uncommitted_or_legacy_artifact",
    "artifact_integrity_error": "artifact_integrity_error",
    "schema_mismatch": "schema_mismatch",
    "robot_id_mismatch": "robot_id_mismatch",
    "robot_id_mismatch_profile": "robot_id_mismatch",
    "joint_layout_mismatch_count": "joint_layout_mismatch",
    "joint_layout_mismatch_side": "joint_layout_mismatch",
    "unsupported_control_mode_torque": "unsupported_control_mode",
    "unsupported_control_mode_control_section": "unsupported_control_mode",
    "incomplete_episode": "incomplete_episode",
    "failed_episode": "failed_episode",
    "non_active_hit": "non_active_hit",
    "invalid_array_shape": "invalid_array_shape",
    "non_finite_array": "non_finite_array",
    "invalid_timeline_dt": "invalid_timeline",
    "invalid_timeline_duplicate": "invalid_timeline",
    "invalid_timeline_non_uniform": "invalid_timeline",
}


@pytest.mark.parametrize(
    ("case_id", "builder"),
    _CONVERSION_CASES,
    ids=[case_id for case_id, _builder in _CONVERSION_CASES],
)
def test_convert_rejects_with_reason_codes(
    tmp_path: Path,
    case_id: str,
    builder: Callable[[Path], ConversionCase],
) -> None:
    """每个非法输入都映射到设计规格 §4.2.1 的对应 reason_code。"""
    target, profile, kwargs = builder(tmp_path)
    observed = _conversion_reason(target, profile, **kwargs)
    assert observed == _CONVERSION_EXPECTATIONS[case_id]
    assert observed in _CONVERSION_CODES


def test_conversion_reason_code_coverage_is_complete() -> None:
    """参数化用例必须覆盖全部 13 个 conversion 拒绝码。"""
    assert set(_CONVERSION_EXPECTATIONS.values()) == _CONVERSION_CODES


def test_convert_rejects_busy_directory(tmp_path: Path) -> None:
    """写者持有产物锁时转换立即以 ``uncommitted_or_legacy_artifact`` 拒绝。"""
    from src.sim.artifacts.transaction import acquire_artifact_lock

    episode_dir = _write_episode(tmp_path)
    ready = threading.Event()
    release = threading.Event()

    def holder() -> None:
        lock = acquire_artifact_lock(episode_dir, purpose="test-holder")
        try:
            ready.set()
            release.wait(timeout=30.0)
        finally:
            lock.release()

    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    assert ready.wait(timeout=30.0)
    try:
        assert _conversion_reason(episode_dir) == "uncommitted_or_legacy_artifact"
    finally:
        release.set()
        thread.join(timeout=30.0)
    assert not thread.is_alive()
    # 锁释放后同一目录恢复可转换。
    convert_v12_episode_to_bundle(episode_dir, _right_profile())


# ---------------------------------------------------------------------------
# 写盘：原子性、自证哈希与 JSON 格式
# ---------------------------------------------------------------------------


def test_write_then_load_roundtrip_preserves_bundle(tmp_path: Path) -> None:
    """写盘后加载：标量/数组/元数据完全一致，hash 等于磁盘真实字节。"""
    bundle_dir, bundle = _write_bundle(tmp_path)
    json_path = bundle_dir / BUNDLE_JSON_NAME
    npz_path = bundle_dir / BUNDLE_NPZ_NAME
    assert json_path.is_file()
    assert npz_path.is_file()

    raw_json = json_path.read_bytes()
    assert raw_json.endswith(b"\n")
    metadata = json.loads(raw_json.decode("utf-8"))
    assert metadata["schema"] == R1D_STAGE5_BUNDLE_SCHEMA
    assert metadata["stage5_converted"] is True
    assert metadata["npz_filename"] == BUNDLE_NPZ_NAME
    assert metadata["npz_sha256"] == _sha256_file(npz_path)
    assert set(metadata["joint_names"]) == set(bundle.joint_names)
    assert isinstance(metadata["provenance"], dict)
    assert isinstance(metadata["kinematic_summary"], dict)

    with np.load(npz_path, allow_pickle=False) as archive:
        assert set(archive.files) == _NPZ_BUNDLE_KEYS
        np.testing.assert_array_equal(
            archive["q_model_rad"], bundle.q_model_rad
        )

    loaded = load_r1d_replay_bundle(bundle_dir)
    assert loaded.schema == bundle.schema
    assert loaded.robot_id == bundle.robot_id
    assert loaded.side == bundle.side
    assert loaded.joint_names == bundle.joint_names
    assert loaded.source_control_mode == bundle.source_control_mode
    assert loaded.trajectory_source == bundle.trajectory_source
    assert loaded.n_frames == bundle.n_frames
    assert loaded.original_dt_s == bundle.original_dt_s
    assert loaded.original_duration_s == bundle.original_duration_s
    np.testing.assert_array_equal(loaded.q_model_rad, bundle.q_model_rad)
    np.testing.assert_array_equal(loaded.t_s, bundle.t_s)
    np.testing.assert_array_equal(loaded.dq_reference_rad_s, bundle.dq_reference_rad_s)
    assert dict(loaded.provenance) == dict(bundle.provenance)
    assert dict(loaded.kinematic_summary) == dict(bundle.kinematic_summary)
    assert loaded.npz_sha256 == _sha256_file(npz_path)
    assert loaded.json_sha256 == _sha256_file(json_path)
    assert loaded.q_model_rad.flags.writeable is False
    assert loaded.t_s.flags.writeable is False


def test_write_and_load_desired_trajectory_roundtrip(tmp_path: Path) -> None:
    """``desired`` 轨迹经写盘/加载后语义与数组保持不变。"""
    result = _make_result()
    episode_dir = _write_episode(tmp_path, result)
    bundle = convert_v12_episode_to_bundle(
        episode_dir, _right_profile(), trajectory_source="desired"
    )
    target = tmp_path / "bundle"
    write_r1d_replay_bundle(bundle, target)
    loaded = load_r1d_replay_bundle(target)
    assert loaded.trajectory_source == "desired"
    expected = np.vstack(
        [np.asarray(result.X, dtype=float)[0:1, :7], np.asarray(result.U, dtype=float)]
    )
    np.testing.assert_array_equal(loaded.q_model_rad, expected)


def test_write_json_keeps_unicode_unescaped(tmp_path: Path) -> None:
    """JSON 使用 ``ensure_ascii=False``：中文元数据按 UTF-8 原样落盘。"""
    _episode_dir, bundle = _make_bundle(tmp_path)
    provenance = dict(bundle.provenance)
    provenance["中文说明"] = "自证 bundle"
    customized = replace(bundle, provenance=provenance)
    target = tmp_path / "bundle_utf8"
    write_r1d_replay_bundle(customized, target)
    raw = (target / BUNDLE_JSON_NAME).read_bytes()
    assert "中文说明".encode() in raw
    assert b"\\u4e2d" not in raw
    loaded = load_r1d_replay_bundle(target)
    assert loaded.provenance["中文说明"] == "自证 bundle"


def test_write_rejects_non_empty_existing_target(tmp_path: Path) -> None:
    """目标目录已存在且非空时抛 FileExistsError，且不破坏既有内容。"""
    parent = tmp_path / "输出"
    parent.mkdir()
    target = parent / "bundle"
    target.mkdir()
    marker = target / "既有文件.txt"
    marker.write_text("keep", encoding="utf-8")

    _episode_dir, bundle = _make_bundle(tmp_path)
    with pytest.raises(FileExistsError):
        write_r1d_replay_bundle(bundle, target)
    assert marker.read_text(encoding="utf-8") == "keep"
    assert sorted(item.name for item in parent.iterdir()) == ["bundle"]


def test_write_rejects_existing_file_target(tmp_path: Path) -> None:
    """目标路径已是普通文件时同样拒绝（不得覆盖）。"""
    target = tmp_path / "bundle"
    target.write_text("x", encoding="utf-8")
    _episode_dir, bundle = _make_bundle(tmp_path)
    with pytest.raises(FileExistsError):
        write_r1d_replay_bundle(bundle, target)
    assert target.read_text(encoding="utf-8") == "x"


def test_write_allows_replacing_empty_directory(tmp_path: Path) -> None:
    """目标目录已存在但为空时允许原子替换发布。"""
    target = tmp_path / "bundle"
    target.mkdir()
    _episode_dir, bundle = _make_bundle(tmp_path)
    written = write_r1d_replay_bundle(bundle, target)
    assert written == target
    assert (target / BUNDLE_JSON_NAME).is_file()
    assert (target / BUNDLE_NPZ_NAME).is_file()
    assert sorted(item.name for item in target.iterdir()) == sorted(
        [BUNDLE_JSON_NAME, BUNDLE_NPZ_NAME]
    )


def test_write_failure_leaves_no_partial_output(tmp_path: Path) -> None:
    """JSON 序列化失败时不留下半成品目标目录或暂存目录。"""
    parent = tmp_path / "out"
    parent.mkdir()
    target = parent / "bundle"
    _episode_dir, bundle = _make_bundle(tmp_path)
    broken_provenance = dict(bundle.provenance)
    broken_provenance["非法浮点"] = float("nan")
    broken = replace(bundle, provenance=broken_provenance)
    with pytest.raises(ValueError):
        write_r1d_replay_bundle(broken, target)
    assert not target.exists()
    assert sorted(item.name for item in parent.iterdir()) == []


# ---------------------------------------------------------------------------
# bundle 读取拒绝码：逐一构造
# ---------------------------------------------------------------------------


def _load_case_missing_path(tmp_path: Path) -> Path:
    return tmp_path / "不存在的目录"


def _load_case_plain_file(tmp_path: Path) -> Path:
    target = tmp_path / "普通文件.txt"
    target.write_text("x", encoding="utf-8")
    return target


def _load_case_unconverted_v12(tmp_path: Path) -> Path:
    return _write_episode(tmp_path)


def _load_case_unconverted_r1d(tmp_path: Path) -> Path:
    result = _make_result(
        metrics_extra={
            "r1d_artifact": {
                "schema": "r1d_sim_episode_v1",
                "simulation_only": True,
                "hit": {"hit_type": "active", "step": 2, "face_speed": 1.2},
            }
        }
    )
    target = tmp_path / "r1d_episode"
    write_v12_r1d_artifacts(result, target)
    return target


def _load_case_bare_npz(tmp_path: Path) -> Path:
    target = tmp_path / "artifact.npz"
    np.savez(target, X=np.zeros((2, 14)))
    return target


def _load_case_symlink_dir(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    link = tmp_path / "bundle_link"
    _symlink(bundle_dir, link, is_directory=True)
    return link


def _load_case_symlink_file(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    copy_dir = tmp_path / "bundle_copy"
    copy_dir.mkdir()
    for item in bundle_dir.iterdir():
        (copy_dir / item.name).write_bytes(item.read_bytes())
    (copy_dir / BUNDLE_NPZ_NAME).unlink()
    _symlink(bundle_dir / BUNDLE_NPZ_NAME, copy_dir / BUNDLE_NPZ_NAME, is_directory=False)
    return copy_dir


def _load_case_tampered_npz(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    npz_path = bundle_dir / BUNDLE_NPZ_NAME
    npz_path.write_bytes(npz_path.read_bytes() + b"tamper")
    return bundle_dir


def _load_case_json_field_drift(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    json_path = bundle_dir / BUNDLE_JSON_NAME
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    metadata["n_frames"] = int(metadata["n_frames"]) + 1
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle_dir


def _load_case_json_schema_drift(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    json_path = bundle_dir / BUNDLE_JSON_NAME
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    metadata["schema"] = "r1d_stage5_replay_bundle_v0"
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle_dir


def _load_case_json_npz_sha_drift(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    json_path = bundle_dir / BUNDLE_JSON_NAME
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    metadata["npz_sha256"] = "0" * 64
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle_dir


def _load_case_missing_npz(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    (bundle_dir / BUNDLE_NPZ_NAME).unlink()
    return bundle_dir


def _load_case_invalid_json(tmp_path: Path) -> Path:
    bundle_dir, _bundle = _write_bundle(tmp_path)
    (bundle_dir / BUNDLE_JSON_NAME).write_text("{not-json", encoding="utf-8")
    return bundle_dir


_LOAD_CASES: tuple[tuple[str, str, Callable[[Path], Path]], ...] = (
    ("not_a_directory", "not_a_directory", _load_case_missing_path),
    ("not_a_directory_plain_file", "not_a_directory", _load_case_plain_file),
    (
        "unconverted_simulation_artifact_v12",
        "unconverted_simulation_artifact",
        _load_case_unconverted_v12,
    ),
    (
        "unconverted_simulation_artifact_r1d",
        "unconverted_simulation_artifact",
        _load_case_unconverted_r1d,
    ),
    (
        "unconverted_simulation_artifact_bare_npz",
        "unconverted_simulation_artifact",
        _load_case_bare_npz,
    ),
    ("symlink_forbidden_dir", "symlink_forbidden", _load_case_symlink_dir),
    ("symlink_forbidden_file", "symlink_forbidden", _load_case_symlink_file),
    (
        "bundle_integrity_error_npz_bytes",
        "bundle_integrity_error",
        _load_case_tampered_npz,
    ),
    (
        "bundle_integrity_error_json_field",
        "bundle_integrity_error",
        _load_case_json_field_drift,
    ),
    (
        "bundle_integrity_error_schema",
        "bundle_integrity_error",
        _load_case_json_schema_drift,
    ),
    (
        "bundle_integrity_error_npz_sha",
        "bundle_integrity_error",
        _load_case_json_npz_sha_drift,
    ),
    (
        "bundle_integrity_error_missing_npz",
        "bundle_integrity_error",
        _load_case_missing_npz,
    ),
    ("bundle_integrity_error_invalid_json", "bundle_integrity_error", _load_case_invalid_json),
)


@pytest.mark.parametrize(
    ("case_id", "expected_code", "builder"),
    _LOAD_CASES,
    ids=[case_id for case_id, _code, _builder in _LOAD_CASES],
)
def test_load_rejects_with_reason_codes(
    tmp_path: Path,
    case_id: str,
    expected_code: str,
    builder: Callable[[Path], Path],
) -> None:
    """每个未转换/篡改/越权输入都映射到对应 bundle reason_code。"""
    observed = _bundle_reason(builder(tmp_path))
    assert observed == expected_code
    assert observed in _BUNDLE_CODES


def test_bundle_reason_code_coverage_is_complete() -> None:
    """参数化用例必须覆盖全部 4 个 bundle 拒绝码。"""
    assert {expected for _case_id, expected, _builder in _LOAD_CASES} == _BUNDLE_CODES


def test_load_revalidates_arrays_after_consistent_rewrite(tmp_path: Path) -> None:
    """即使 JSON/NPZ 哈希互相自洽，数组形状/有限性/时间轴漂移也必须拒绝。"""

    def rewrite(bundle_dir: Path, mutator: Callable[[dict[str, np.ndarray]], None]) -> Path:
        npz_path = bundle_dir / BUNDLE_NPZ_NAME
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
        mutator(arrays)
        with npz_path.open("wb") as handle:
            np.savez(handle, **arrays)
        json_path = bundle_dir / BUNDLE_JSON_NAME
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        metadata["npz_sha256"] = _sha256_file(npz_path)
        json_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return bundle_dir

    def drop_row(arrays: dict[str, np.ndarray]) -> None:
        arrays["q_model_rad"] = arrays["q_model_rad"][:-1]

    def inject_nan(arrays: dict[str, np.ndarray]) -> None:
        arrays["q_model_rad"][0, 0] = np.nan

    def break_timeline(arrays: dict[str, np.ndarray]) -> None:
        arrays["t_s"][1] = arrays["t_s"][0]

    mutators = (
        ("shape", drop_row),
        ("non_finite", inject_nan),
        ("timeline", break_timeline),
    )
    for case_id, mutator in mutators:
        bundle_dir, _bundle = _write_bundle(tmp_path / case_id)
        assert _bundle_reason(rewrite(bundle_dir, mutator)) == "bundle_integrity_error"


# ---------------------------------------------------------------------------
# 导入纯度
# ---------------------------------------------------------------------------


_IMPORT_PROBE = """\
import json
import sys
from pathlib import Path

import src.real.r1d.stage5_bundle  # noqa: F401 - 仅导入以观测副作用

_BLOCKED = {
    "src.real.r1d.unitree_r1d_interface",
    "src.real.r1d.r1d_factory",
    "src.real.r1d.acceptance",
    "src.real.r1d.r1d_transport",
    "src.robot.model_building",
    "src.robot.rm65_env",
}
_payload = {
    "sdk_modules": sorted(
        name for name in sys.modules if name.split(".")[0] == "unitree_sdk2py"
    ),
    "mujoco_modules": sorted(
        name for name in sys.modules if name.split(".")[0] == "mujoco"
    ),
    "blocked_modules": sorted(name for name in _BLOCKED if name in sys.modules),
    "cwd_files": sorted(item.name for item in Path.cwd().iterdir()),
}
print(json.dumps(_payload))
"""


def test_import_has_no_side_effects(tmp_path: Path) -> None:
    """导入模块不加载 SDK/MuJoCo/重装配模块，也不在 cwd 写盘。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180.0,
    )
    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload["sdk_modules"] == []
    assert payload["mujoco_modules"] == []
    assert payload["blocked_modules"] == []
    assert payload["cwd_files"] == []
