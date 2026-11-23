"""S13 A-004：目标区域元数据（target metadata）单源与产物落盘测试。

覆盖契约（B5 design §3.2 / analysis-s13 §5.1）：

- R1D overlay 顶层 ``metadata`` 声明 → ``ResolvedV12Config.target_metadata``：
  每个 ``target.*`` 路径记录 ``source/kind/provisional``；未声明路径记
  ``unknown``（不回填、不猜测权威值）；
- 旧 ``target`` 数值数组/标量字段（``target_center``/``target_offset``/
  ``workspace_radius``）保持原值与原类型，元数据与之并存；
- 缺省/历史 overlay（无 ``metadata`` 节）→ ``target_metadata=None``，
  产物不写该键（旧产物字段集不变，读侧按 unknown 处理）；
- overlay 校验：未知路径、未知条目字段、缺 ``source``/``kind``、非法
  ``kind`` 一律 ``ValueError``；
- 产物层：``_r1d_artifact_metadata`` 写出 ``target_metadata``，值取最终
  解析结果；序列化层 ``_target_metadata_section`` 优先 metrics、回退
  ``r1d_artifact``。

全部测试为轻量配置解析/字典构造，不加载 MuJoCo 模型、不跑回合。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from src.robot.robot_profile import load_robot_profile
from src.sim.artifacts.serialization import (
    _target_metadata_section as _payload_target_metadata_section,
)
from src.sim.configuration.selection import _load_task_overlay
from src.sim.configuration.validation import _validate_target_metadata
from src.sim.episode.results import (
    _r1d_artifact_metadata,
)
from src.sim.episode.results import (
    _target_metadata_section as _result_target_metadata_section,
)
from src.sim.episode_artifacts import config_to_dict
from src.sim.v12_config import resolve_v12_config

_R1D_PROFILE_YAML = ROOT / "configs" / "robots" / "r1d_right.yaml"
_R1D_OVERLAY_YAML = ROOT / "configs" / "r1d_v12.yaml"


# ---------------------------------------------------------------- 夹具/辅助


def _r1d_profile():
    """加载 R1D 右侧机器人描述（配置解析不需要模型文件）。"""
    return load_robot_profile(_R1D_PROFILE_YAML)


def _r1d_config():
    """解析注册表内 R1D overlay 配置（不加载模型、不跑回合）。"""
    args = argparse.Namespace(
        robot_config="configs/robots/r1d_right.yaml",
        seed=42,
        no_plot=True,
    )
    explicit = frozenset({"--robot-config", "--seed", "--no-plot"})
    return resolve_v12_config(args, explicit)


def _model_bundle():
    """构造 ``_r1d_artifact_metadata`` 所需的最小模型 bundle（不编译模型）。"""
    from src.robot.runtime_parameters import load_runtime_parameters

    profile = _r1d_profile()
    runtime = load_runtime_parameters(
        ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml", profile
    )
    return SimpleNamespace(
        parameters=runtime,
        profile=SimpleNamespace(
            model_path=ROOT / "src" / "robot" / "r1d_model_right.xml"
        ),
    )


def _rm65_config():
    """解析 RM65 基线配置（无 overlay → 无 target_metadata）。"""
    args = argparse.Namespace(
        serve_box=True,
        ball_speed=7.0,
        seed=42,
        no_plot=True,
    )
    explicit = frozenset({"--serve-box", "--ball-speed", "--seed", "--no-plot"})
    return resolve_v12_config(args, explicit)


def _write_overlay(tmp_path: Path, payload: dict[str, Any]) -> Path:
    """把给定 overlay 内容写入临时 YAML（只读仓库配置，不写仓库 configs）。"""
    path = tmp_path / "overlay.yaml"
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------- overlay 解析


def test_registry_overlay_metadata_parsed() -> None:
    """仓库 R1D overlay 的 metadata 正确进入 ResolvedV12Config。"""
    config = _r1d_config()
    assert config.task_mode == "r1d_overlay"
    metadata = config.target_metadata
    assert metadata is not None
    assert set(metadata) == {
        "target.center",
        "target.offset",
        "target.workspace_radius",
    }
    center = metadata["target.center"]
    assert center["source"] == "configs/r1d_sim_right.yaml"
    assert center["kind"] == "provisional"
    assert center["provisional"] is True
    assert "T4 真机确认前不得转述为权威值" in str(center["note"])
    # 未在 overlay 声明的路径由最终 sources 派生，kind=unknown，不回填权威。
    for path in ("target.offset", "target.workspace_radius"):
        entry = metadata[path]
        assert entry["kind"] == "unknown"
        assert entry["provisional"] is False
        assert str(entry["source"]) not in ("", "unknown-note")
    # 配置来源标签同源记录（便于回溯 metadata 声明来自 overlay）。
    assert config.sources.get("target.center.metadata") == (
        "r1d_v12.yaml:metadata"
    )


def test_legacy_target_numeric_fields_unchanged() -> None:
    """旧 target 数值字段保持原值与类型，metadata 只是附加信息。"""
    config = _r1d_config()
    assert np.array_equal(
        np.asarray(config.target_center, dtype=np.float64),
        np.array([-11.75, -0.9, 1.25]),
    )
    assert float(config.target_offset) == pytest.approx(0.1)
    assert float(config.workspace_radius) == pytest.approx(0.80)
    # 配置序列化：旧字段仍在且为 JSON 原生类型（list/float），未被 metadata 取代。
    serialized = config_to_dict(config)
    assert isinstance(serialized["target_center"], list)
    assert all(isinstance(value, float) for value in serialized["target_center"])
    assert isinstance(serialized["target_offset"], float)
    assert isinstance(serialized["workspace_radius"], float)
    assert serialized["target_metadata"]["target.center"]["kind"] == "provisional"


def test_overlay_without_metadata_gives_none(tmp_path: Path) -> None:
    """历史 overlay（无 metadata 节）→ target_metadata=None（不伪造）。"""
    profile = _r1d_profile()
    path = _write_overlay(
        tmp_path,
        {
            "schema_version": 1,
            "robot_id": "unitree_r1d",
            "overrides": {"target.center": [-11.75, -0.9, 1.25]},
        },
    )
    overrides, task_physics, overlay_metadata = _load_task_overlay(path, profile)
    assert np.array_equal(
        np.asarray(overrides["target.center"], dtype=np.float64),
        np.array([-11.75, -0.9, 1.25]),
    )
    assert task_physics is None
    assert overlay_metadata is None


def test_rm65_config_has_no_target_metadata() -> None:
    """RM65 基线（无 overlay）→ target_metadata=None，产物不写该键。"""
    config = _rm65_config()
    assert config.target_metadata is None
    assert _result_target_metadata_section(config) is None


def test_overlay_metadata_nested_form_accepted() -> None:
    """metadata 支持一层嵌套形式（target: {center: ...}）。"""
    normalized = _validate_target_metadata(
        {
            "target": {
                "center": {
                    "source": "configs/r1d_sim_right.yaml",
                    "kind": "provisional",
                }
            }
        },
        origin="probe.yaml",
    )
    assert set(normalized) == {"target.center"}
    assert normalized["target.center"]["source"] == (
        "configs/r1d_sim_right.yaml"
    )
    assert normalized["target.center"]["provisional"] is True


# ---------------------------------------------------------------- 校验拒绝


def test_unknown_metadata_path_rejected() -> None:
    """metadata 含未知 target.* 路径 → ValueError（列出允许路径）。"""
    with pytest.raises(ValueError) as excinfo:
        _validate_target_metadata(
            {
                "target.foo": {
                    "source": "x.yaml",
                    "kind": "provisional",
                }
            },
            origin="probe.yaml",
        )
    message = str(excinfo.value)
    assert "未知路径" in message
    assert "target.center" in message


def test_unknown_metadata_entry_field_rejected() -> None:
    """metadata 条目含未知字段（如 value）→ ValueError。"""
    with pytest.raises(ValueError, match="未知"):
        _validate_target_metadata(
            {
                "target.center": {
                    "source": "x.yaml",
                    "kind": "provisional",
                    "value": [0.0, 0.0, 0.0],
                }
            },
            origin="probe.yaml",
        )


def test_missing_source_or_kind_rejected() -> None:
    """metadata 条目缺 source 或 kind → ValueError。"""
    for broken in (
        {"kind": "provisional"},
        {"source": "x.yaml"},
    ):
        with pytest.raises(ValueError, match="缺少 source/kind"):
            _validate_target_metadata(
                {"target.center": broken}, origin="probe.yaml"
            )


def test_invalid_metadata_kind_rejected() -> None:
    """kind 不在 provisional/authoritative/unknown → ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        _validate_target_metadata(
            {
                "target.center": {
                    "source": "x.yaml",
                    "kind": "measured",
                }
            },
            origin="probe.yaml",
        )
    message = str(excinfo.value)
    assert "provisional, authoritative, unknown" in message


# ---------------------------------------------------------------- 产物落盘


def test_result_section_uses_final_values() -> None:
    """产物 target_metadata 节的值取最终解析结果（而非 overlay 原始值）。"""
    config = _r1d_config()
    section = _result_target_metadata_section(config)
    assert section is not None
    assert set(section) == {"center", "offset", "workspace_radius"}
    assert section["center"]["value"] == [-11.75, -0.9, 1.25]
    assert section["offset"]["value"] == pytest.approx(0.1)
    assert section["workspace_radius"]["value"] == pytest.approx(0.80)
    assert section["center"]["kind"] == "provisional"
    assert section["center"]["provisional"] is True
    assert section["offset"]["kind"] == "unknown"
    assert section["offset"]["provisional"] is False


def test_artifact_metadata_includes_target_metadata() -> None:
    """``_r1d_artifact_metadata`` 增写 target_metadata，旧 workspace 键不变。"""
    config = _r1d_config()
    ball_initial = (
        np.array([0.3, -0.6, 2.2], dtype=np.float64),
        np.array([-11.5, -0.3, 4.25], dtype=np.float64),
    )
    metadata = _r1d_artifact_metadata(
        config,
        SimpleNamespace(robot_model_bundle=_model_bundle()),
        side="right",
        joint_names=("j1", "j2", "j3", "j4", "j5", "j6", "j7"),
        ball_initial=ball_initial,
        backend={"actual": "python"},
    )
    assert "target_metadata" in metadata
    assert metadata["target_metadata"]["center"]["value"] == [
        -11.75,
        -0.9,
        1.25,
    ]
    # 旧字段保持：workspace.center = config.target_center（逐位等价）。
    assert metadata["workspace"]["center"] == [-11.75, -0.9, 1.25]
    assert metadata["workspace"]["radius"] == pytest.approx(0.80)
    assert metadata["ball_initial"]["position"] == [0.3, -0.6, 2.2]
    assert metadata["schema"] == "r1d_sim_episode_v1"


def test_artifact_workspace_center_override_does_not_touch_metadata() -> None:
    """B-005：workspace.center 可用准备阶段值覆盖，target 元数据仍取配置值。"""
    config = _r1d_config()
    explicit_center = np.array([-11.8, -0.95, 1.3], dtype=np.float64)
    metadata = _r1d_artifact_metadata(
        config,
        SimpleNamespace(robot_model_bundle=_model_bundle()),
        side="right",
        joint_names=("j1",),
        ball_initial=(
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
        ),
        backend={"actual": "python"},
        workspace_center=explicit_center,
    )
    assert metadata["workspace"]["center"] == explicit_center.tolist()
    assert metadata["target_metadata"]["center"]["value"] == [
        -11.75,
        -0.9,
        1.25,
    ]


def test_artifact_omits_target_metadata_for_legacy_config() -> None:
    """历史配置（target_metadata=None）产物不写键，旧字段集不变。"""
    legacy = replace(_r1d_config(), target_metadata=None)
    metadata = _r1d_artifact_metadata(
        legacy,
        SimpleNamespace(robot_model_bundle=_model_bundle()),
        side="right",
        joint_names=("j1",),
        ball_initial=(
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
        ),
        backend={"actual": "python"},
    )
    assert "target_metadata" not in metadata
    assert metadata["workspace"]["center"] == [-11.75, -0.9, 1.25]


# ---------------------------------------------------------------- 序列化层


def test_payload_section_prefers_metrics_then_artifact() -> None:
    """序列化：metrics 优先，回退 r1d_artifact；均无 → None（不写键）。"""
    section = {"center": {"value": [0.0, 0.0, 0.0], "kind": "unknown"}}
    result = SimpleNamespace()
    assert (
        _payload_target_metadata_section(
            result, {"target_metadata": section}
        )
        == section
    )
    assert (
        _payload_target_metadata_section(
            result, {"r1d_artifact": {"target_metadata": section}}
        )
        == section
    )
    assert (
        _payload_target_metadata_section(result, {"r1d_artifact": {}}) is None
    )
    assert _payload_target_metadata_section(result, {}) is None


def test_payload_section_is_jsonable() -> None:
    """序列化产物节必须是 JSON 原生容器（不能残留 numpy 标量）。"""
    import json

    section = _result_target_metadata_section(_r1d_config())
    payload = _payload_target_metadata_section(
        SimpleNamespace(), {"target_metadata": section}
    )
    assert payload is not None
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    assert "center" in text
