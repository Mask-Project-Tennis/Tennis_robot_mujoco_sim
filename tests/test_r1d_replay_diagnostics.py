"""R1D 阶段 5B 重演配置纯校验与零 I/O 评估摘要测试（S2 切片）。

覆盖范围：

- 仓库模板 ``configs/robots/r1d_replay_template.yaml`` 全部业务字段显式 ``null``、
  不含控制周期键，且未冻结模板在构造重演配置前被拒绝；
- ``replay_config.py`` 的严格白名单/控制周期越权/``speed_factor`` 取值域/硬件
  ``purpose="motion"`` 门槛/来源 SHA256 与 ``control_period_s`` 唯一来源；
- ``replay_evaluation.py`` 的 ``pass`` 充要条件矩阵（超 RMS、末帧未到位、静止响应、
  过时反馈、停止未确认/延迟超限、发布超期、SDK 写入失败、``aborted`` 优先）与
  ``r1d_trajectory_replay_v1`` 摘要组装；
- 两个新模块的导入纯度：``replay_evaluation.py`` 零 I/O/零时钟/零驱动（AST 白名单 +
  ``replay_config`` 仅 ``TYPE_CHECKING``；子进程验证不拉入 yaml/SDK/MuJoCo），
  ``replay_config.py`` 的导入集合与导入期无文件 I/O。

全部数据为测试构造的有限数值（非实机参数）；不实例化驱动、不连接硬件、不 sleep。
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.real.r1d.diagnostics import (
    AcceptanceAttemptIdentity,
    AcceptanceProvenance,
    AcceptanceRecords,
    snapshot_acceptance_records,
    snapshot_records,
)
from src.real.r1d.diagnostics.acceptance_config import file_sha256
from src.real.r1d.diagnostics.replay_config import (
    R1D_REPLAY_SCHEMA_VERSION,
    R1DReplayTemplateConfig,
    R1DTrajectoryReplayConfig,
    build_r1d_trajectory_replay_config,
    load_r1d_replay_template,
)
from src.real.r1d.diagnostics.replay_evaluation import (
    R1D_REPLAY_SUMMARY_FILENAME,
    R1D_REPLAY_SUMMARY_SCHEMA,
    R1DReplayPhaseWindow,
    build_replay_summary,
    evaluate_trajectory_replay,
)
from src.real.r1d.r1d_config import R1DHardwareConfig, load_r1d_hardware_config
from src.robot.robot_profile import RobotProfile, load_robot_profile

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATE_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_replay_template.yaml"
_LEFT_PROFILE_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_left.yaml"
_RIGHT_PROFILE_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_right.yaml"
_RIGHT_HW_TEMPLATE_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_hardware_right.yaml"
_REPLAY_CONFIG_MODULE_PATH = (
    _REPO_ROOT / "src" / "real" / "r1d" / "diagnostics" / "replay_config.py"
)
_REPLAY_EVALUATION_MODULE_PATH = (
    _REPO_ROOT / "src" / "real" / "r1d" / "diagnostics" / "replay_evaluation.py"
)

# 左臂模型序 7 关节名（与 configs/robots/r1d_left.yaml 一致）。
_LEFT_JOINT_NAMES: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

# —— 测试专用有限参数（非实机参数；G4 现场冻结前不得作为硬件权威值）——
_TEST_PERIOD_S = 0.002
_TEST_SIGNS: tuple[int, ...] = (1, -1, 1, -1, 1, -1, 1)
_TEST_OFFSETS: tuple[float, ...] = (0.01, -0.02, 0.03, -0.04, 0.05, -0.06, 0.0)
_TEST_FROZEN_AT = "2026-12-12T00:00:00+00:00"
_TEST_FROZEN_BY = "test-fixture"

_TEMPLATE_TOP_KEYS = {
    "schema_version",
    "side",
    "joint_names",
    "replay",
    "thresholds",
    "provenance",
    "notes",
}
_TEMPLATE_REPLAY_KEYS = {
    "speed_factor",
    "sample_period_s",
    "max_initial_deviation_rad",
    "pre_motion_duration_s",
    "stop_hold_duration_s",
}
_TEMPLATE_THRESHOLD_KEYS = {
    "position_reached_rad",
    "tracking_error_limit_rad",
    "stop_confirm_dq_rad_s",
    "stop_latency_limit_s",
    "publish_deadline_s",
}
_TEMPLATE_PROVENANCE_KEYS = {"frozen_at", "frozen_by"}


# ---------------------------------------------------------------------------
# 辅助：模板 / 硬件 / 冻结配置构造（测试专用，不写仓库）
# ---------------------------------------------------------------------------


def _valid_template_data() -> dict[str, Any]:
    """返回全字段给定的合法模板字典（测试专用参数，非实机参数）。"""
    return {
        "schema_version": R1D_REPLAY_SCHEMA_VERSION,
        "side": "left",
        "joint_names": list(_LEFT_JOINT_NAMES),
        "replay": {
            "speed_factor": 0.5,
            "sample_period_s": _TEST_PERIOD_S,
            "max_initial_deviation_rad": 0.05,
            "pre_motion_duration_s": 0.02,
            "stop_hold_duration_s": 0.05,
        },
        "thresholds": {
            "position_reached_rad": 0.02,
            "tracking_error_limit_rad": 0.01,
            "stop_confirm_dq_rad_s": 0.05,
            "stop_latency_limit_s": 0.1,
            "publish_deadline_s": 0.01,
        },
        "provenance": {"frozen_at": _TEST_FROZEN_AT, "frozen_by": _TEST_FROZEN_BY},
        "notes": ["测试专用冻结配置（非实机参数，不代表可上机默认值）"],
    }


def _write_template(
    tmp_path: Path,
    data: Any,
    *,
    filename: str = "r1d_replay_template_test.yaml",
) -> Path:
    """把模板字典写成临时 YAML 文件并返回路径。"""
    path = tmp_path / filename
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _write_motion_hardware(tmp_path: Path) -> Path:
    """写 motion 级测试专用硬件配置 YAML（有限参数，非实机参数）。"""
    slots = {name: 15 + index for index, name in enumerate(_LEFT_JOINT_NAMES)}
    data = {
        "schema_version": 1,
        "robot_id": "unitree_r1d",
        "side": "left",
        "communication": {
            "dds_domain": 0,
            "network_interface": "eth-test",
            "lowcmd_topic": "rt/lowcmd",
            "lowstate_topic": "rt/lowstate",
        },
        "layout": {"layout_verified": True, "joint_slots": slots},
        "calibration": {
            "verified": True,
            "joint_signs": dict(zip(_LEFT_JOINT_NAMES, _TEST_SIGNS)),
            "joint_offsets_rad": dict(zip(_LEFT_JOINT_NAMES, _TEST_OFFSETS)),
        },
        "limits": {
            "verified": True,
            "q_lower_rad": {name: -1.5 for name in _LEFT_JOINT_NAMES},
            "q_upper_rad": {name: 1.5 for name in _LEFT_JOINT_NAMES},
            "dq_limit_rad_s": {name: 2.0 for name in _LEFT_JOINT_NAMES},
            "tau_limit_nm": {name: 30.0 for name in _LEFT_JOINT_NAMES},
            "kp_nm_per_rad": {name: 60.0 for name in _LEFT_JOINT_NAMES},
            "kd_nms_per_rad": {name: 1.0 for name in _LEFT_JOINT_NAMES},
        },
        "timing": {
            "control_period_s": _TEST_PERIOD_S,
            "state_timeout_s": 0.05,
            "diagnostic_duration_s": 5.0,
        },
    }
    path = tmp_path / "r1d_hardware_left_test.yaml"
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


@dataclass(frozen=True)
class _FrozenFixture:
    """冻结测试配置及其来源路径/对象（测试内传递，不修改仓库文件）。"""

    config: R1DTrajectoryReplayConfig
    template: R1DReplayTemplateConfig
    template_path: Path
    hardware: R1DHardwareConfig
    hardware_path: Path
    profile: RobotProfile


@pytest.fixture()
def left_profile() -> RobotProfile:
    """仓库真实 R1D 左臂描述（只读）。"""
    assert _LEFT_PROFILE_PATH.is_file()
    return load_robot_profile(_LEFT_PROFILE_PATH)


@pytest.fixture()
def frozen(
    tmp_path: Path, left_profile: RobotProfile
) -> _FrozenFixture:
    """构造全字段给定的冻结测试配置（motion 级测试硬件 + 模板）。"""
    hardware_path = _write_motion_hardware(tmp_path)
    hardware = load_r1d_hardware_config(hardware_path)
    template_path = _write_template(
        tmp_path, _valid_template_data(), filename="r1d_replay_template_frozen.yaml"
    )
    template = load_r1d_replay_template(template_path)
    config = build_r1d_trajectory_replay_config(
        template,
        hardware=hardware,
        profile=left_profile,
        template_path=template_path,
        hardware_path=hardware_path,
    )
    return _FrozenFixture(
        config=config,
        template=template,
        template_path=template_path,
        hardware=hardware,
        hardware_path=hardware_path,
        profile=left_profile,
    )


# ---------------------------------------------------------------------------
# 仓库模板：加载与 null 字段
# ---------------------------------------------------------------------------


def test_repository_template_yaml_keeps_all_business_values_null() -> None:
    """仓库模板：顶层白名单齐全、硬件/现场字段全 null、无控制周期键。"""
    raw = yaml.safe_load(_TEMPLATE_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    assert set(raw) == _TEMPLATE_TOP_KEYS
    assert raw["schema_version"] == R1D_REPLAY_SCHEMA_VERSION == 1
    assert raw["side"] is None
    assert raw["joint_names"] is None
    assert set(raw["replay"]) == _TEMPLATE_REPLAY_KEYS
    assert all(value is None for value in raw["replay"].values())
    assert set(raw["thresholds"]) == _TEMPLATE_THRESHOLD_KEYS
    assert all(value is None for value in raw["thresholds"].values())
    assert set(raw["provenance"]) == _TEMPLATE_PROVENANCE_KEYS
    assert all(value is None for value in raw["provenance"].values())
    assert raw["notes"] and all(isinstance(note, str) for note in raw["notes"])
    notes_text = "\n".join(raw["notes"])
    assert "null" in notes_text
    assert "未冻结" in notes_text
    assert "hardware.timing.control_period_s" in notes_text

    # 全文件任何层级都不得出现控制周期类键（唯一来源 hardware 配置）。
    forbidden_period_keys = {
        "control_period_s",
        "control_period",
        "period_s",
        "send_period_s",
        "dt",
        "dt_s",
    }
    seen_keys: set[str] = set()

    def _collect(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                seen_keys.add(str(key))
                _collect(value)
        elif isinstance(node, list):
            for item in node:
                _collect(item)

    _collect(raw)
    assert seen_keys & forbidden_period_keys == set()


def test_repository_template_loads_as_unfrozen() -> None:
    """仓库模板可加载，全部业务字段为 None（未冻结）。"""
    template = load_r1d_replay_template(_TEMPLATE_PATH)
    assert template.schema_version == R1D_REPLAY_SCHEMA_VERSION
    business_fields = (
        "side",
        "joint_names",
        "speed_factor",
        "sample_period_s",
        "max_initial_deviation_rad",
        "pre_motion_duration_s",
        "stop_hold_duration_s",
        "position_reached_rad",
        "tracking_error_limit_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
        "frozen_at",
        "frozen_by",
    )
    for name in business_fields:
        assert getattr(template, name) is None, name
    assert template.notes


def test_repository_template_build_rejected_with_real_unfrozen_hardware() -> None:
    """真实未冻结硬件 + 真实未冻结模板：构造重演配置在连接前必拒。"""
    template = load_r1d_replay_template(_TEMPLATE_PATH)
    profile = load_robot_profile(_RIGHT_PROFILE_PATH)
    hardware = load_r1d_hardware_config(_RIGHT_HW_TEMPLATE_PATH)
    with pytest.raises(ValueError) as excinfo:
        build_r1d_trajectory_replay_config(
            template,
            hardware=hardware,
            profile=profile,
            template_path=_TEMPLATE_PATH,
            hardware_path=_RIGHT_HW_TEMPLATE_PATH,
        )
    # 硬件 motion 门槛先于模板未冻结检查：错误文本保留原始原因（purpose=motion）。
    assert "motion" in str(excinfo.value)


def test_repository_template_rejected_with_frozen_hardware(
    frozen: _FrozenFixture,
) -> None:
    """硬件已冻结但模板未冻结：构造仍拒绝（模板 side 未冻结优先暴露）。"""
    template = load_r1d_replay_template(_TEMPLATE_PATH)
    with pytest.raises(ValueError, match="side"):
        build_r1d_trajectory_replay_config(
            template,
            hardware=frozen.hardware,
            profile=frozen.profile,
            template_path=_TEMPLATE_PATH,
            hardware_path=frozen.hardware_path,
        )


# ---------------------------------------------------------------------------
# 模板严格白名单与取值域
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("section", ["root", "replay"])
def test_template_rejects_control_period_keys(
    tmp_path: Path, section: str
) -> None:
    """模板顶层或 replay 节出现 control_period_s：显式拒绝并提示唯一来源。"""
    data = _valid_template_data()
    if section == "root":
        data["control_period_s"] = _TEST_PERIOD_S
    else:
        data["replay"]["control_period_s"] = _TEST_PERIOD_S
    path = _write_template(tmp_path, data)
    with pytest.raises(ValueError, match="控制周期"):
        load_r1d_replay_template(path)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("root", "unknown_key"),
        ("replay", "unknown_key"),
        ("thresholds", "unknown_key"),
        ("provenance", "unknown_key"),
    ],
)
def test_template_rejects_unknown_keys(
    tmp_path: Path, section: str, key: str
) -> None:
    """未知键不得静默变成“未冻结”（含各子节）。"""
    data = _valid_template_data()
    target = data[section] if section != "root" else data
    target[key] = 1
    path = _write_template(tmp_path, data)
    with pytest.raises(ValueError, match="未知键"):
        load_r1d_replay_template(path)


@pytest.mark.parametrize("value", [1.5, 1.0001, 0.0, -0.5, float("nan"), float("inf")])
def test_template_rejects_invalid_speed_factor(tmp_path: Path, value: float) -> None:
    """speed_factor 只接受 (0, 1.0] 的有限数值（>1 一律拒绝）。"""
    data = _valid_template_data()
    data["replay"]["speed_factor"] = value
    path = _write_template(tmp_path, data)
    with pytest.raises(ValueError, match="speed_factor"):
        load_r1d_replay_template(path)


@pytest.mark.parametrize("value", ["middle", "", 1, ["left"]])
def test_template_rejects_invalid_side(tmp_path: Path, value: Any) -> None:
    """side 只接受 left/right 或 null。"""
    data = _valid_template_data()
    data["side"] = value
    path = _write_template(tmp_path, data)
    with pytest.raises((TypeError, ValueError), match="side"):
        load_r1d_replay_template(path)


@pytest.mark.parametrize(
    "joint_names",
    [
        list(_LEFT_JOINT_NAMES[:6]),
        [*_LEFT_JOINT_NAMES[:6], _LEFT_JOINT_NAMES[0]],
        [*_LEFT_JOINT_NAMES[:6], ""],
        "left_shoulder_pitch_joint",
    ],
)
def test_template_rejects_invalid_joint_names(
    tmp_path: Path, joint_names: Any
) -> None:
    """joint_names 若给出必须是 7 个非空唯一字符串。"""
    data = _valid_template_data()
    data["joint_names"] = joint_names
    path = _write_template(tmp_path, data)
    with pytest.raises((TypeError, ValueError), match="joint_names"):
        load_r1d_replay_template(path)


@pytest.mark.parametrize("schema_version", [2, 0, "1", None, True])
def test_template_rejects_invalid_schema_version(
    tmp_path: Path, schema_version: Any
) -> None:
    """schema_version 必须是整数 1。"""
    data = _valid_template_data()
    data["schema_version"] = schema_version
    path = _write_template(tmp_path, data)
    with pytest.raises((TypeError, ValueError), match="schema_version"):
        load_r1d_replay_template(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_period_s", 0.0),
        ("max_initial_deviation_rad", -1.0),
        ("pre_motion_duration_s", float("nan")),
        ("stop_hold_duration_s", float("inf")),
        ("tracking_error_limit_rad", 0.0),
        ("frozen_at", ""),
        ("frozen_by", 123),
    ],
)
def test_template_rejects_invalid_non_null_values(
    tmp_path: Path, field: str, value: Any
) -> None:
    """非 null 的业务值必须在其取值域内（类型/正有限/非空字符串）。"""
    data = _valid_template_data()
    if field in _TEMPLATE_THRESHOLD_KEYS:
        data["thresholds"][field] = value
        message_field = field
    elif field in _TEMPLATE_REPLAY_KEYS:
        data["replay"][field] = value
        message_field = field
    else:
        data["provenance"][field] = value
        message_field = field
    path = _write_template(tmp_path, data)
    with pytest.raises((TypeError, ValueError), match=message_field):
        load_r1d_replay_template(path)


@pytest.mark.parametrize(
    ("section", "value"),
    [
        ("replay", []),
        ("thresholds", "not-a-mapping"),
        ("provenance", 3),
    ],
)
def test_template_rejects_non_mapping_sections(
    tmp_path: Path, section: str, value: Any
) -> None:
    """子节必须是映射（YAML 节）。"""
    data = _valid_template_data()
    data[section] = value
    path = _write_template(tmp_path, data)
    with pytest.raises((TypeError, ValueError)):
        load_r1d_replay_template(path)


def test_template_rejects_non_mapping_root_and_yaml_errors(tmp_path: Path) -> None:
    """根节点必须是映射；YAML 解析失败统一 ValueError。"""
    list_path = _write_template(
        tmp_path, ["not", "a", "mapping"], filename="root_list.yaml"
    )
    with pytest.raises((TypeError, ValueError)):
        load_r1d_replay_template(list_path)
    broken_path = tmp_path / "broken.yaml"
    broken_path.write_text("schema_version: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_r1d_replay_template(broken_path)


def test_template_missing_sections_load_as_unfrozen(tmp_path: Path) -> None:
    """只给 schema_version 时可加载（全部业务字段为 None）。"""
    path = _write_template(tmp_path, {"schema_version": 1}, filename="min.yaml")
    template = load_r1d_replay_template(path)
    assert template.schema_version == 1
    assert template.side is None
    assert template.speed_factor is None
    assert template.position_reached_rad is None
    assert template.frozen_at is None
    assert template.notes == ()


# ---------------------------------------------------------------------------
# build_r1d_trajectory_replay_config：冻结配置成功路径
# ---------------------------------------------------------------------------


def test_build_frozen_config_derives_control_period_and_sources(
    frozen: _FrozenFixture,
) -> None:
    """全字段冻结：构造成功；控制周期只取硬件；来源哈希为真实文件 SHA256。"""
    config = frozen.config
    assert isinstance(config, R1DTrajectoryReplayConfig)
    assert config.control_period_s == frozen.hardware.timing.control_period_s
    assert config.control_period_s == _TEST_PERIOD_S
    assert config.robot_id == "unitree_r1d"
    assert config.side == "left" == frozen.hardware.side
    assert config.joint_names == tuple(frozen.profile.active_joint_names)
    assert config.joint_signs == _TEST_SIGNS
    assert config.joint_offsets_rad == _TEST_OFFSETS
    assert config.speed_factor == 0.5
    assert config.sample_period_s == _TEST_PERIOD_S
    assert config.max_initial_deviation_rad == 0.05
    assert config.pre_motion_duration_s == 0.02
    assert config.stop_hold_duration_s == 0.05
    assert config.position_reached_rad == 0.02
    assert config.tracking_error_limit_rad == 0.01
    assert config.stop_confirm_dq_rad_s == 0.05
    assert config.stop_latency_limit_s == 0.1
    assert config.publish_deadline_s == 0.01
    assert config.frozen_at == _TEST_FROZEN_AT
    assert config.frozen_by == _TEST_FROZEN_BY
    assert config.source_template_path == str(frozen.template_path)
    assert config.source_template_sha256 == file_sha256(frozen.template_path)
    assert config.source_template_sha256 == hashlib.sha256(
        frozen.template_path.read_bytes()
    ).hexdigest()
    assert config.source_hardware_config_path == str(frozen.hardware_path)
    assert config.source_hardware_config_sha256 == file_sha256(frozen.hardware_path)
    assert config.source_hardware_config_sha256 == hashlib.sha256(
        frozen.hardware_path.read_bytes()
    ).hexdigest()
    # 冻结配置为只读视图，防止运行期被就地改写。
    with pytest.raises(FrozenInstanceError):
        config.speed_factor = 1.0  # type: ignore[misc]


def test_build_allows_original_speed_factor_one(
    tmp_path: Path, left_profile: RobotProfile
) -> None:
    """speed_factor == 1.0（原速）允许；不等于 1 的慢放仅标记 time_stretched。"""
    hardware_path = _write_motion_hardware(tmp_path)
    hardware = load_r1d_hardware_config(hardware_path)
    data = _valid_template_data()
    data["replay"]["speed_factor"] = 1.0
    path = _write_template(tmp_path, data, filename="speed1.yaml")
    template = load_r1d_replay_template(path)
    config = build_r1d_trajectory_replay_config(
        template,
        hardware=hardware,
        profile=left_profile,
        template_path=path,
        hardware_path=hardware_path,
    )
    assert config.speed_factor == 1.0


def test_build_control_period_follows_hardware_only(
    frozen: _FrozenFixture, tmp_path: Path
) -> None:
    """硬件控制周期改变时配置跟随硬件（模板没有也不得提供控制周期）。"""
    hardware = replace(
        frozen.hardware,
        timing=replace(frozen.hardware.timing, control_period_s=0.004),
    )
    config = build_r1d_trajectory_replay_config(
        frozen.template,
        hardware=hardware,
        profile=frozen.profile,
        template_path=frozen.template_path,
        hardware_path=frozen.hardware_path,
    )
    assert config.control_period_s == 0.004


# ---------------------------------------------------------------------------
# build_r1d_trajectory_replay_config：硬件运动门槛
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda hw: replace(hw, layout=replace(hw.layout, layout_verified=False)),
        lambda hw: replace(hw, calibration=replace(hw.calibration, verified=False)),
        lambda hw: replace(hw, limits=replace(hw.limits, verified=False)),
        lambda hw: replace(hw, limits=replace(hw.limits, dq_limit_rad_s=None)),
        lambda hw: replace(hw, timing=replace(hw.timing, control_period_s=None)),
        lambda hw: replace(hw, timing=replace(hw.timing, state_timeout_s=None)),
    ],
)
def test_build_rejects_hardware_below_motion_gate(
    frozen: _FrozenFixture, mutate: Any
) -> None:
    """硬件未达 purpose="motion"（null/provisional）时构造必拒且保留原因。"""
    hardware = mutate(frozen.hardware)
    with pytest.raises(ValueError) as excinfo:
        build_r1d_trajectory_replay_config(
            frozen.template,
            hardware=hardware,
            profile=frozen.profile,
            template_path=frozen.template_path,
            hardware_path=frozen.hardware_path,
        )
    assert "motion" in str(excinfo.value)


# ---------------------------------------------------------------------------
# build_r1d_trajectory_replay_config：模板冻结完整性与一致性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "side",
        "joint_names",
        "speed_factor",
        "sample_period_s",
        "max_initial_deviation_rad",
        "pre_motion_duration_s",
        "stop_hold_duration_s",
        "position_reached_rad",
        "tracking_error_limit_rad",
        "stop_confirm_dq_rad_s",
        "stop_latency_limit_s",
        "publish_deadline_s",
        "frozen_at",
        "frozen_by",
    ],
)
def test_build_rejects_unfrozen_template_field(
    frozen: _FrozenFixture, field: str
) -> None:
    """模板任一业务字段为 None（未冻结）时构造必拒，消息含字段名。"""
    template = replace(frozen.template, **{field: None})
    with pytest.raises(ValueError, match=field):
        build_r1d_trajectory_replay_config(
            template,
            hardware=frozen.hardware,
            profile=frozen.profile,
            template_path=frozen.template_path,
            hardware_path=frozen.hardware_path,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("speed_factor", 1.5),
        ("speed_factor", 0.0),
        ("speed_factor", -0.5),
        ("speed_factor", float("nan")),
        ("speed_factor", float("inf")),
        ("sample_period_s", 0.0),
        ("sample_period_s", float("nan")),
        ("max_initial_deviation_rad", -0.1),
        ("pre_motion_duration_s", 0.0),
        ("stop_hold_duration_s", float("inf")),
        ("position_reached_rad", 0.0),
        ("tracking_error_limit_rad", -0.01),
        ("stop_confirm_dq_rad_s", float("nan")),
        ("stop_latency_limit_s", 0.0),
        ("publish_deadline_s", -0.002),
        ("frozen_at", ""),
        ("frozen_by", ""),
    ],
)
def test_build_rejects_illegal_frozen_values(
    frozen: _FrozenFixture, field: str, value: Any
) -> None:
    """直接构造的非法冻结值仍在 build 处二次拒绝（不信任外部对象）。"""
    template = replace(frozen.template, **{field: value})
    with pytest.raises(ValueError, match=field):
        build_r1d_trajectory_replay_config(
            template,
            hardware=frozen.hardware,
            profile=frozen.profile,
            template_path=frozen.template_path,
            hardware_path=frozen.hardware_path,
        )


def test_build_rejects_side_mismatch(frozen: _FrozenFixture) -> None:
    """模板 side 与硬件 side 不一致 → 拒绝。"""
    template = replace(frozen.template, side="right")
    with pytest.raises(ValueError, match="side"):
        build_r1d_trajectory_replay_config(
            template,
            hardware=frozen.hardware,
            profile=frozen.profile,
            template_path=frozen.template_path,
            hardware_path=frozen.hardware_path,
        )


def test_build_rejects_joint_names_mismatch(frozen: _FrozenFixture) -> None:
    """模板 joint_names 必须与 profile 主动关节层序完全一致。"""
    template = replace(frozen.template, joint_names=tuple(reversed(_LEFT_JOINT_NAMES)))
    with pytest.raises(ValueError, match="joint_names"):
        build_r1d_trajectory_replay_config(
            template,
            hardware=frozen.hardware,
            profile=frozen.profile,
            template_path=frozen.template_path,
            hardware_path=frozen.hardware_path,
        )


# ---------------------------------------------------------------------------
# 纯评估：记录/窗口构造辅助
# ---------------------------------------------------------------------------

_ANCHOR = np.array([0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.0], dtype=np.float64)
_START_TARGET = np.zeros(7, dtype=np.float64)
_PRE_STEPS = 3
_REPLAY_STEPS = 10
_T0 = 1.0
_DT = 0.002


def _sdk_from_model(model: np.ndarray, config: R1DTrajectoryReplayConfig) -> np.ndarray:
    """模型序目标 → SDK 槽位值（与驱动换算互逆；使用配置内测试校准）。"""
    signs = np.asarray(config.joint_signs, dtype=np.float64)
    offsets = np.asarray(config.joint_offsets_rad, dtype=np.float64)
    return np.asarray(model, dtype=np.float64) / signs + offsets


def _pre_target(step: int) -> np.ndarray:
    """pre_motion 相位目标：从实测锚点线性收敛到主段首帧。"""
    progress = step / _PRE_STEPS
    return _ANCHOR * (1.0 - progress)


def _replay_target(index: int) -> np.ndarray:
    """replay 主段目标：joint0 0→0.10、joint1 0→-0.05，其余保持。"""
    progress = index / max(1, _REPLAY_STEPS - 1)
    target = _START_TARGET.copy()
    target[0] = 0.10 * progress
    target[1] = -0.05 * progress
    return target


def _send_row(
    *, step: int, started_at: float, target: np.ndarray, code: int = 0
) -> dict[str, Any]:
    """构造一条发送记录行（SendRecord 同构）。"""
    return {
        "step": step,
        "call_started_at": started_at,
        "call_returned_at": started_at + 0.0005,
        "target": np.asarray(target, dtype=np.float64),
        "code": code,
    }


def _publish_row(
    *,
    published_at: float,
    q_sdk: np.ndarray,
    seq: int,
    kind: str = "active",
    success: bool = True,
) -> dict[str, Any]:
    """构造一条发布记录行（PublishRecord 同构）。"""
    return {
        "seq": seq,
        "session_id": 1,
        "kind": kind,
        "published_at": published_at,
        "q_sdk": np.asarray(q_sdk, dtype=np.float64),
        "mode_machine": 1,
        "success": success,
        "error": None if success else "fake publish failure",
    }


def _sample_row(
    *, received_at: float, sequence: int, q: np.ndarray | None
) -> dict[str, Any]:
    """构造一条状态采样行（SampleRecord 同构；q=None 模拟反馈不可用）。"""
    return {
        "t": received_at,
        "q": None if q is None else np.asarray(q, dtype=np.float64),
        "dq": None if q is None else np.zeros(7, dtype=np.float64),
        "full_q": None,
        "full_dq": None,
        "received_at": received_at,
        "source_time": None,
        "sequence": sequence,
        "mode_machine": 1,
        "error": None,
        "model_error": None,
        "full_error": None,
    }


def _stop_info(
    *,
    requested_at_s: float,
    feedback_below_at_s: float | None,
    stop_confirmed: bool | None = True,
    final_phase: str | None = "READ_ONLY",
) -> dict[str, Any]:
    """构造停止信息字典（StopInfo 七键）。"""
    return {
        "requested": True,
        "requested_at_s": requested_at_s,
        "software_detected_at_s": (
            None if requested_at_s is None else requested_at_s + 0.002
        ),
        "feedback_below_threshold_at_s": feedback_below_at_s,
        "stop_confirmed": stop_confirmed,
        "final_phase": final_phase,
        "source": "trajectory_replay",
    }


def _sdk_events(
    *, publish_times: list[float], write_errors: int
) -> list[dict[str, Any]]:
    """构造 publisher_write 原始事件（零/若干失败）供纯评估计数。"""
    events: list[dict[str, Any]] = []
    for published_at in publish_times:
        events.append(
            {
                "sequence": len(events),
                "api": "publisher_write",
                "stage": "publish",
                "outcome": "ok",
                "called_at": published_at,
                "returned_at": published_at + 0.0001,
                "session_id": 1,
                "detail": {"write_result": True},
                "error_type": None,
                "error_message": None,
                "has_payload": True,
            }
        )
    for _ in range(write_errors):
        events.append(
            {
                "sequence": len(events),
                "api": "publisher_write",
                "stage": "publish",
                "outcome": "error",
                "called_at": publish_times[-1] + 0.001 if publish_times else 0.0,
                "returned_at": publish_times[-1] + 0.0011 if publish_times else 0.0001,
                "session_id": 1,
                "detail": {"write_result": False},
                "error_type": "R1DPublishError",
                "error_message": "fake publisher_write failure",
                "has_payload": False,
            }
        )
    return events


@dataclass(frozen=True)
class _Scenario:
    """一次重演尝试的纯评估输入集合。"""

    records: AcceptanceRecords
    initial_alignment: dict[str, Any]
    pre_window: R1DReplayPhaseWindow | None
    replay_window: R1DReplayPhaseWindow | None
    bundle_info: dict[str, Any]
    provenance: AcceptanceProvenance


def _make_scenario(
    config: R1DTrajectoryReplayConfig,
    *,
    feedback_mode: str = "track",
    tracking_offset_rad: float = 0.0,
    final_hold_offset_rad: float = 0.0,
    samples_q_none: bool = False,
    send_code_override: int | None = None,
    sdk_write_errors: int = 0,
    sdk_evidence_available: bool = True,
    extra_publish_gap_s: float | None = None,
    stale_feedback: bool = False,
    stop_confirmed: bool | None = True,
    stop_latency_s: float = 0.005,
    aborted: bool = False,
    aborted_reason: str | None = None,
    completed_normally: bool = True,
    motion_executed: bool = True,
    replay_window_enabled: bool = True,
) -> _Scenario:
    """构造一次重演尝试的完整证据（默认值即全 pass 场景）。

    Args:
        config: 冻结重演配置（阈值/校准决定判定输入）。
        feedback_mode: ``track`` 完美跟踪 / ``ignore`` 反馈恒为锚点 /
            ``last_only`` 仅末帧反馈到位（用于隔离响应比门）。
        tracking_offset_rad: 反馈相对目标的恒定偏差（触发 RMS 超限）。
        final_hold_offset_rad: 仅末帧反馈偏差（触发末帧到位超限）。
        samples_q_none: 主段样本全部无模型序反馈（触发配对不可用）。
        send_code_override: 替换主段某条发送返回码（触发非 SEND_ACCEPTED）。
        sdk_write_errors: 追加若干 publisher_write 失败原始事件。
        sdk_evidence_available: SDK 观察钩子是否可用。
        extra_publish_gap_s: 额外追加一条滞后发布（触发发布间隔超期）。
        stale_feedback: 主段样本插入序交换两帧（触发过时反馈）。
        stop_confirmed: 停止确认值。
        stop_latency_s: 停止请求→反馈降速确认延迟（秒）。
        aborted: 是否标记中止（aborted 优先级最高）。
        aborted_reason: 中止原因文本。
        completed_normally: 流程正常完成标志。
        motion_executed: False 表示没有任何发送/发布/采样记录。
        replay_window_enabled: False 表示主段相位窗口缺失。

    Returns:
        ``_Scenario``：证据快照、相位窗口、来源信息。
    """
    sends: list[dict[str, Any]] = []
    publishes: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    pre_targets: list[np.ndarray] = []
    replay_targets: list[np.ndarray] = []
    publish_times: list[float] = []
    stop_requested_at = _T0 + (_PRE_STEPS + _REPLAY_STEPS) * _DT + 0.004
    sequence = 0

    if motion_executed:
        for step in range(1, _PRE_STEPS + 1):
            target = _pre_target(step)
            send_time = _T0 + (step - 1) * _DT
            pre_targets.append(target)
            sends.append(
                _send_row(step=step - 1, started_at=send_time, target=target)
            )
            publish_times.append(send_time)
            publishes.append(
                _publish_row(
                    published_at=send_time,
                    q_sdk=_sdk_from_model(target, config),
                    seq=sequence,
                )
            )
            sequence += 1
            samples.append(
                _sample_row(
                    received_at=send_time + 0.001,
                    sequence=sequence,
                    q=target.copy(),
                )
            )
        replay_start = _T0 + _PRE_STEPS * _DT
        for index in range(_REPLAY_STEPS):
            target = _replay_target(index)
            send_time = replay_start + index * _DT
            replay_targets.append(target)
            sends.append(
                _send_row(
                    step=_PRE_STEPS + index,
                    started_at=send_time,
                    target=target,
                )
            )
            publish_times.append(send_time)
            publishes.append(
                _publish_row(
                    published_at=send_time,
                    q_sdk=_sdk_from_model(target, config),
                    seq=sequence,
                )
            )
            sequence += 1
            # 反馈生成：主段默认完美跟踪；支持恒定偏差/静态/仅末帧到位三种模式。
            if feedback_mode == "track":
                feedback = target + tracking_offset_rad
            elif feedback_mode in ("ignore", "last_only"):
                feedback = _ANCHOR + tracking_offset_rad
            else:
                raise AssertionError(f"未知反馈模式：{feedback_mode}")
            if index == _REPLAY_STEPS - 1:
                # 末帧反馈独立叠加（可覆盖恒定偏差，用于单独触发到位判定）。
                feedback = target + final_hold_offset_rad
            if samples_q_none:
                samples.append(
                    _sample_row(
                        received_at=send_time + 0.001,
                        sequence=sequence,
                        q=None,
                    )
                )
            else:
                samples.append(
                    _sample_row(
                        received_at=send_time + 0.001,
                        sequence=sequence,
                        q=feedback.copy(),
                    )
                )
        # 主段样本插入序交换两帧：时间戳回退 → 过时反馈证据（配对仍按时间排序）。
        if stale_feedback:
            stale_index = _PRE_STEPS + 8
            samples[stale_index - 1], samples[stale_index] = (
                samples[stale_index],
                samples[stale_index - 1],
            )
        # 额外滞后发布：与上一条间隔 > 1.5×publish_deadline_s（超期证据）。
        if extra_publish_gap_s is not None:
            extra_time = publish_times[-1] + extra_publish_gap_s
            publishes.append(
                _publish_row(
                    published_at=extra_time,
                    q_sdk=_sdk_from_model(replay_targets[-1], config),
                    seq=sequence,
                )
            )
            sequence += 1
        if send_code_override is not None:
            sends[_PRE_STEPS + 5]["code"] = send_code_override

    replay_start = _T0 + _PRE_STEPS * _DT
    replay_end = (
        _T0 + (_PRE_STEPS + _REPLAY_STEPS - 1) * _DT + _DT
        if motion_executed
        else replay_start
    )
    pre_window: R1DReplayPhaseWindow | None = None
    replay_window: R1DReplayPhaseWindow | None = None
    if motion_executed:
        pre_window = R1DReplayPhaseWindow(
            name="pre_motion",
            start_send_index=0,
            end_send_index=_PRE_STEPS,
            start_publish_index=0,
            end_publish_index=_PRE_STEPS,
            start_time_s=_T0,
            end_time_s=replay_start,
            target_positions_model=np.stack(pre_targets),
        )
        if replay_window_enabled:
            replay_window = R1DReplayPhaseWindow(
                name="replay",
                start_send_index=_PRE_STEPS,
                end_send_index=_PRE_STEPS + _REPLAY_STEPS,
                start_publish_index=_PRE_STEPS,
                end_publish_index=_PRE_STEPS + _REPLAY_STEPS,
                start_time_s=replay_start,
                end_time_s=replay_end,
                target_positions_model=np.stack(replay_targets),
            )

    max_abs_deviation = float(np.max(np.abs(_START_TARGET - _ANCHOR)))
    initial_alignment = {
        "anchor_q_model_rad": _ANCHOR.tolist(),
        "target_start_q_model_rad": _START_TARGET.tolist(),
        "max_abs_deviation_rad": max_abs_deviation,
        "limit_rad": config.max_initial_deviation_rad,
        "within_limit": max_abs_deviation <= config.max_initial_deviation_rad,
        "pre_motion_steps": _PRE_STEPS if motion_executed else 0,
        "pre_motion_duration_s": (
            _PRE_STEPS * config.control_period_s if motion_executed else 0.0
        ),
    }

    diagnostic = snapshot_records(
        samples=samples,
        sends=sends,
        publishes=publishes,
        status_events=(),
        stop_info=_stop_info(
            requested_at_s=stop_requested_at if motion_executed else None,
            feedback_below_at_s=(
                stop_requested_at + stop_latency_s if motion_executed else None
            ),
            stop_confirmed=stop_confirmed if motion_executed else None,
        ),
        reasons=(),
        notes=(),
        aborted=aborted,
        aborted_reason=aborted_reason,
        completed_normally=completed_normally,
        shared_clock=True,
        full_state_available=True,
        frame_aligned=True,
    )
    records = snapshot_acceptance_records(
        attempt=AcceptanceAttemptIdentity(
            attempt_id="2026-12-12T00:00:00Z-trajectory_replay-left",
            case="trajectory_replay",
            side=config.side,
            created_at_utc="2026-12-12T00:00:00+00:00",
        ),
        diagnostic=diagnostic,
        sdk_events=_sdk_events(
            publish_times=publish_times, write_errors=sdk_write_errors
        ),
        sdk_payloads=(),
        observer_error_count=0,
        sdk_evidence_available=sdk_evidence_available,
    )
    return _Scenario(
        records=records,
        initial_alignment=initial_alignment,
        pre_window=pre_window,
        replay_window=replay_window,
        bundle_info={
            "bundle_dir": "tests://r1d_replay_bundle",
            "bundle_json_sha256": "a" * 64,
            "bundle_npz_sha256": "b" * 64,
            "trajectory_source": "actual",
            "source_control_mode": "position",
            "provenance": {"source_generation_id": "test-generation"},
        },
        provenance=AcceptanceProvenance(
            generated_at_utc="2026-12-12T00:00:00+00:00",
            code_sha="c" * 40,
            code_sha_error=None,
            sdk_version="unitree_sdk2py@test-identity",
            schema_version=1,
            evidence_kind="fake",
            sdk_identity_expected="unitree_sdk2py@test-identity",
        ),
    )


def _evaluate(
    scenario: _Scenario, config: R1DTrajectoryReplayConfig
) -> Any:
    """以场景输入调用纯评估（测试唯一入口）。"""
    return evaluate_trajectory_replay(
        scenario.records,
        config,
        initial_alignment=scenario.initial_alignment,
        pre_motion_window=scenario.pre_window,
        replay_window=scenario.replay_window,
    )


def _reasons_text(evaluation: Any) -> str:
    """把 reasons 合并为文本，便于稳定子串断言。"""
    return "\n".join(evaluation.reasons)


# ---------------------------------------------------------------------------
# 纯评估：pass 场景与指标
# ---------------------------------------------------------------------------


def test_phase_window_copies_targets_and_is_read_only() -> None:
    """相位窗口复制目标数组并置只读，外部改写不影响窗口内容。"""
    source = np.zeros((3, 7), dtype=np.float64)
    window = R1DReplayPhaseWindow(
        name="replay",
        start_send_index=0,
        end_send_index=3,
        start_publish_index=0,
        end_publish_index=3,
        start_time_s=0.0,
        end_time_s=0.006,
        target_positions_model=source,
    )
    source[0, 0] = 9.0
    assert window.target_positions_model[0, 0] == 0.0
    with pytest.raises(ValueError):
        window.target_positions_model[0, 0] = 1.0


def test_phase_window_rejects_invalid_shape() -> None:
    """目标数组必须是 (K, 7) 且 K >= 1。"""
    with pytest.raises(ValueError):
        R1DReplayPhaseWindow(
            name="replay",
            start_send_index=0,
            end_send_index=1,
            start_publish_index=0,
            end_publish_index=1,
            start_time_s=0.0,
            end_time_s=0.002,
            target_positions_model=np.zeros((1, 6)),
        )


def test_evaluate_pass_scenario(frozen: _FrozenFixture) -> None:
    """全 pass 构造：verdict=pass、reasons 为空且各阶段指标可用。"""
    scenario = _make_scenario(frozen.config)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "pass"
    assert evaluation.reasons == ()
    assert evaluation.motion_executed is True
    assert evaluation.publish_metrics["deadline_overruns"] == 0
    assert evaluation.publish_metrics["unavailable"] is False
    assert evaluation.replay_metrics is not None
    assert evaluation.replay_metrics["n_paired"] == _REPLAY_STEPS
    assert evaluation.replay_metrics["stale_count"] == 0
    assert evaluation.replay_metrics["send_coverage_ratio"] == 1.0
    assert evaluation.replay_metrics["final_position_error_rad"] == pytest.approx(0.0)
    assert evaluation.pre_motion_metrics is not None
    assert evaluation.pre_motion_metrics["n_paired"] == _PRE_STEPS
    assert evaluation.stop_metrics["stop_confirmed"] is True
    assert evaluation.stop_metrics["latency_feedback_s"] == pytest.approx(0.005)
    checks = evaluation.checks
    assert checks["motion_executed"] is True
    assert checks["send"]["all_accepted"] is True
    assert checks["publish"]["deadline_overruns"] == 0
    assert checks["tracking"]["failed_joints"] == []
    assert checks["final_position"]["failed_joints"] == []
    assert checks["stop"]["passed"] is True
    assert checks["response"]["spanned_joints"]


def test_evaluate_is_deterministic_and_does_not_mutate_records(
    frozen: _FrozenFixture,
) -> None:
    """重复评估结果一致，不累积原因、不改写输入记录。"""
    scenario = _make_scenario(frozen.config)
    first = _evaluate(scenario, frozen.config)
    second = _evaluate(scenario, frozen.config)
    assert first.verdict == second.verdict
    assert first.reasons == second.reasons
    assert len(scenario.records.diagnostic.sends) == _PRE_STEPS + _REPLAY_STEPS
    assert len(scenario.records.diagnostic.samples) == _PRE_STEPS + _REPLAY_STEPS


# ---------------------------------------------------------------------------
# 纯评估：失败矩阵（pass 充要条件逐项）
# ---------------------------------------------------------------------------


def test_evaluate_motion_not_executed_fails(frozen: _FrozenFixture) -> None:
    """没有任何发送记录（motion_executed=False）不得判通过。"""
    scenario = _make_scenario(frozen.config, motion_executed=False)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert evaluation.motion_executed is False
    assert "运动未执行" in _reasons_text(evaluation)


def test_evaluate_rejected_send_code_fails(frozen: _FrozenFixture) -> None:
    """任一发送返回码非 SEND_ACCEPTED → fail。"""
    scenario = _make_scenario(frozen.config, send_code_override=1)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "发送未被接受" in _reasons_text(evaluation)
    assert evaluation.checks["send"]["all_accepted"] is False


def test_evaluate_sdk_write_failure_fails(frozen: _FrozenFixture) -> None:
    """SDK publisher_write 原始失败事件 → fail（不因项目侧包装而忽略）。"""
    scenario = _make_scenario(frozen.config, sdk_write_errors=1)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "SDK 写入失败" in _reasons_text(evaluation)
    assert evaluation.checks["sdk"]["publisher_write_failures"] == 1


def test_evaluate_missing_sdk_evidence_fails(frozen: _FrozenFixture) -> None:
    """SDK 原始事件证据不可用 → 不得以“不可验证”通过。"""
    scenario = _make_scenario(frozen.config, sdk_evidence_available=False)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "SDK 原始事件证据不可用" in _reasons_text(evaluation)


def test_evaluate_publish_deadline_overrun_fails(frozen: _FrozenFixture) -> None:
    """发布间隔 > 1.5×publish_deadline_s → fail。"""
    scenario = _make_scenario(frozen.config, extra_publish_gap_s=0.016)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert evaluation.publish_metrics["deadline_overruns"] == 1
    assert "发布间隔超期" in _reasons_text(evaluation)


def test_evaluate_missing_replay_window_fails(frozen: _FrozenFixture) -> None:
    """主段相位窗口缺失 → 无法判定主段反馈，fail。"""
    scenario = _make_scenario(frozen.config, replay_window_enabled=False)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "主段相位窗口缺失" in _reasons_text(evaluation)


def test_evaluate_unavailable_feedback_pairs_fails(frozen: _FrozenFixture) -> None:
    """主段无可用配对样本（反馈不可用）→ fail。"""
    scenario = _make_scenario(frozen.config, samples_q_none=True)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "主段反馈不足" in _reasons_text(evaluation)


def test_evaluate_stale_feedback_frame_fails(frozen: _FrozenFixture) -> None:
    """主段出现发布后倒序/乱序反馈（过时帧）→ fail。"""
    scenario = _make_scenario(frozen.config, stale_feedback=True)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert evaluation.replay_metrics is not None
    assert evaluation.replay_metrics["stale_count"] == 1
    assert "过时帧" in _reasons_text(evaluation)


def test_evaluate_tracking_rms_over_limit_fails(frozen: _FrozenFixture) -> None:
    """主段逐关节跟踪 RMS 超限 → fail。"""
    scenario = _make_scenario(frozen.config, tracking_offset_rad=0.05)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "跟踪误差超限" in _reasons_text(evaluation)
    assert evaluation.checks["tracking"]["failed_joints"]


def test_evaluate_final_position_error_fails(frozen: _FrozenFixture) -> None:
    """主段末帧到位误差超限 → fail（阈值放大以隔离追踪条件）。"""
    config = replace(frozen.config, tracking_error_limit_rad=0.2)
    scenario = _make_scenario(config, final_hold_offset_rad=0.05)
    evaluation = _evaluate(scenario, config)
    assert evaluation.verdict == "fail"
    assert "末帧到位超限" in _reasons_text(evaluation)
    assert evaluation.checks["final_position"]["failed_joints"]


def test_evaluate_static_feedback_response_ratio_fails(
    frozen: _FrozenFixture,
) -> None:
    """反馈几乎不动（响应比 < 0.5）即使 RMS/到位阈值放宽也不得通过。"""
    config = replace(frozen.config, tracking_error_limit_rad=0.2)
    scenario = _make_scenario(config, feedback_mode="last_only")
    evaluation = _evaluate(scenario, config)
    assert evaluation.verdict == "fail"
    assert "实际响应不足" in _reasons_text(evaluation)
    assert evaluation.checks["response"]["failed_joints"]


def test_evaluate_stop_not_confirmed_fails(frozen: _FrozenFixture) -> None:
    """停止未确认 → fail。"""
    scenario = _make_scenario(frozen.config, stop_confirmed=False)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "缺少停止确认" in _reasons_text(evaluation)


def test_evaluate_stop_latency_over_limit_fails(frozen: _FrozenFixture) -> None:
    """停止确认延迟超限 → fail。"""
    scenario = _make_scenario(frozen.config, stop_latency_s=0.5)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "停止延迟超限" in _reasons_text(evaluation)


def test_evaluate_initial_deviation_not_within_limit_fails(
    frozen: _FrozenFixture,
) -> None:
    """起始对齐证据未通过（within_limit 非 True）→ fail。"""
    scenario = _make_scenario(frozen.config)
    initial_alignment = dict(scenario.initial_alignment)
    initial_alignment["within_limit"] = False
    evaluation = evaluate_trajectory_replay(
        scenario.records,
        frozen.config,
        initial_alignment=initial_alignment,
        pre_motion_window=scenario.pre_window,
        replay_window=scenario.replay_window,
    )
    assert evaluation.verdict == "fail"
    assert "起始对齐" in _reasons_text(evaluation)


def test_evaluate_aborted_takes_priority(frozen: _FrozenFixture) -> None:
    """aborted 优先于其它失败条件，原因首条为中止说明。"""
    scenario = _make_scenario(
        frozen.config,
        aborted=True,
        aborted_reason="测试注入的中断",
        send_code_override=1,
        sdk_write_errors=1,
    )
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "aborted"
    assert evaluation.reasons[0] == "中止：测试注入的中断"
    assert "发送未被接受" in _reasons_text(evaluation)


def test_evaluate_aborted_without_reason_uses_stable_text(
    frozen: _FrozenFixture,
) -> None:
    """aborted 未记录原因时使用稳定兜底文案。"""
    scenario = _make_scenario(frozen.config, aborted=True)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "aborted"
    assert evaluation.reasons[0] == "中止：未记录中止原因"


def test_evaluate_incomplete_run_without_reason_fails(
    frozen: _FrozenFixture,
) -> None:
    """流程未正常完成且无失败原因：兜底 fail。"""
    scenario = _make_scenario(frozen.config, completed_normally=False)
    evaluation = _evaluate(scenario, frozen.config)
    assert evaluation.verdict == "fail"
    assert "内部错误" in _reasons_text(evaluation)


# ---------------------------------------------------------------------------
# 摘要组装（r1d_trajectory_replay_v1）
# ---------------------------------------------------------------------------


def test_summary_schema_and_key_fields(frozen: _FrozenFixture) -> None:
    """摘要根键/schema/records_format/replay_semantics/config/provenance 完整。"""
    scenario = _make_scenario(frozen.config)
    evaluation = _evaluate(scenario, frozen.config)
    summary = build_replay_summary(
        scenario.records,
        frozen.config,
        evaluation,
        scenario.provenance,
        bundle_info=scenario.bundle_info,
        initial_alignment=scenario.initial_alignment,
        artifacts={
            "diagnostic_publish_records.csv": "d" * 64,
            "r1d_replay_summary.json": "e" * 64,
        },
    )
    assert R1D_REPLAY_SUMMARY_SCHEMA == "r1d_trajectory_replay_v1"
    assert R1D_REPLAY_SUMMARY_FILENAME == "r1d_replay_summary.json"
    assert summary["schema"] == R1D_REPLAY_SUMMARY_SCHEMA
    assert summary["records_format"] == "r1d_records_v2"
    assert summary["verdict"] == "pass"
    assert summary["reasons"] == []
    assert summary["motion_executed"] is True
    assert summary["generated_at_utc"] == "2026-12-12T00:00:00+00:00"
    assert summary["replay_semantics"] == {
        "speed_factor": 0.5,
        "time_stretched": True,
        "original_speed_hit_reproduction": False,
        "trajectory_source": "actual",
        "source_control_mode": "position",
    }
    assert summary["bundle"]["bundle_json_sha256"] == "a" * 64
    assert summary["bundle"]["provenance"]["source_generation_id"] == "test-generation"
    assert summary["config"]["control_period_s"] == _TEST_PERIOD_S
    assert summary["config"]["side"] == "left"
    assert summary["config"]["speed_factor"] == 0.5
    assert summary["config"]["source_template_sha256"] == file_sha256(
        frozen.template_path
    )
    assert summary["config"]["source_hardware_config_sha256"] == file_sha256(
        frozen.hardware_path
    )
    assert summary["provenance"]["code_sha"] == "c" * 40
    assert summary["provenance"]["sdk_version"] == "unitree_sdk2py@test-identity"
    assert summary["provenance"]["evidence_kind"] == "fake"
    assert summary["initial_alignment"]["within_limit"] is True
    assert set(summary["phases"]) == {"pre_motion", "replay"}
    assert summary["phases"]["replay"]["n_paired"] == _REPLAY_STEPS
    assert summary["publish_metrics"]["deadline_overruns"] == 0
    assert summary["stop"]["stop_confirmed"] is True
    assert summary["checks"]["motion_executed"] is True
    assert summary["artifacts"]["diagnostic_publish_records.csv"] == "d" * 64
    # 摘要必须可被 JSON 序列化（写盘前不产生 NaN/Inf/非串键）。
    json.dumps(summary, ensure_ascii=False, allow_nan=False)


def test_summary_marks_original_speed_not_reproduced(
    frozen: _FrozenFixture,
) -> None:
    """speed_factor == 1.0 时 time_stretched=False，但原速真机复现恒为 False。"""
    config = replace(frozen.config, speed_factor=1.0)
    scenario = _make_scenario(config)
    evaluation = _evaluate(scenario, config)
    summary = build_replay_summary(
        scenario.records,
        config,
        evaluation,
        scenario.provenance,
        bundle_info=scenario.bundle_info,
        initial_alignment=scenario.initial_alignment,
    )
    assert summary["replay_semantics"]["speed_factor"] == 1.0
    assert summary["replay_semantics"]["time_stretched"] is False
    assert summary["replay_semantics"]["original_speed_hit_reproduction"] is False
    assert summary["artifacts"] is None


def test_summary_echoes_fail_and_aborted_verdicts(frozen: _FrozenFixture) -> None:
    """失败/中止摘要的 verdict、reasons、motion_executed 与评估一致。"""
    fail_scenario = _make_scenario(frozen.config, sdk_write_errors=1)
    fail_evaluation = _evaluate(fail_scenario, frozen.config)
    fail_summary = build_replay_summary(
        fail_scenario.records,
        frozen.config,
        fail_evaluation,
        fail_scenario.provenance,
        bundle_info=fail_scenario.bundle_info,
        initial_alignment=fail_scenario.initial_alignment,
    )
    assert fail_summary["verdict"] == "fail"
    assert any("SDK 写入失败" in reason for reason in fail_summary["reasons"])

    aborted_scenario = _make_scenario(
        frozen.config, aborted=True, aborted_reason="测试中止"
    )
    aborted_evaluation = _evaluate(aborted_scenario, frozen.config)
    aborted_summary = build_replay_summary(
        aborted_scenario.records,
        frozen.config,
        aborted_evaluation,
        aborted_scenario.provenance,
        bundle_info=aborted_scenario.bundle_info,
        initial_alignment=aborted_scenario.initial_alignment,
    )
    assert aborted_summary["verdict"] == "aborted"
    assert aborted_summary["reasons"][0] == "中止：测试中止"
    assert aborted_summary["motion_executed"] is True


# ---------------------------------------------------------------------------
# 判定常量与既有实现的同步锁（不 import 驱动/SDK，仅 AST 读取常量定义）
# ---------------------------------------------------------------------------


def test_send_accepted_code_matches_driver_constant_without_importing_driver() -> None:
    """本模块硬编码的 SEND_ACCEPTED 必须与驱动层常量一致（不 import 驱动）。"""
    driver_path = (
        _REPO_ROOT / "src" / "real" / "r1d" / "unitree_r1d_interface.py"
    )
    driver_tree = ast.parse(driver_path.read_text(encoding="utf-8"))
    driver_values: list[int] = []
    for node in driver_tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "SEND_ACCEPTED":
                value = node.value
                if isinstance(value, ast.Constant) and isinstance(value.value, int):
                    driver_values.append(value.value)
    assert driver_values == [0]
    from src.real.r1d.diagnostics import replay_evaluation as module

    assert module._SEND_ACCEPTED_CODE == 0


def test_response_ratio_min_matches_evaluation_constant() -> None:
    """主段响应比下限与既有运动证据下限同值（口径一致，防漂移）。"""
    from src.real.r1d.diagnostics import evaluation as evaluation_module
    from src.real.r1d.diagnostics import replay_evaluation as module

    assert (
        module._RESPONSE_RATIO_MIN
        == evaluation_module._MOTION_EVIDENCE_MIN_RESPONSE_RATIO
        == 0.5
    )


# ---------------------------------------------------------------------------
# 导入纯度：replay_evaluation.py（零 I/O / 零时钟 / 零驱动）
# ---------------------------------------------------------------------------


def _module_runtime_imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    """收集顶层运行期 import 模块与 ``TYPE_CHECKING`` 守卫内的 import 模块。"""
    runtime: set[str] = set()
    type_checking: set[str] = set()

    def _add_from(node: ast.ImportFrom) -> None:
        if node.module is not None:
            type_checking.add(node.module)

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                runtime.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                runtime.add(node.module)
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Name) and (
            node.test.id == "TYPE_CHECKING"
        ):
            for child in ast.walk(node):
                if isinstance(child, ast.ImportFrom):
                    _add_from(child)
                elif isinstance(child, ast.Import):
                    type_checking.update(alias.name for alias in child.names)
    return runtime, type_checking


def test_replay_evaluation_module_imports_are_pure() -> None:
    """replay_evaluation.py：导入白名单精确受限、零 I/O/时钟/驱动/子进程。"""
    tree = ast.parse(_REPLAY_EVALUATION_MODULE_PATH.read_text(encoding="utf-8"))
    runtime_imports, type_checking_imports = _module_runtime_imports(tree)
    assert runtime_imports == {
        "__future__",
        "collections.abc",
        "dataclasses",
        "math",
        "numpy",
        "typing",
        "src.real.r1d.diagnostics.evaluation",
        "src.real.r1d.diagnostics.records",
    }, runtime_imports
    # replay_config 只在 TYPE_CHECKING 下延迟导入，避免把 yaml/pathlib 拉进运行期图。
    assert type_checking_imports == {
        "src.real.r1d.diagnostics.replay_config"
    }, type_checking_imports
    assert any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
        for node in tree.body
    )
    # 禁止任何文件/时钟/子进程/驱动类调用（模块内出现即违反零 I/O 纪律）。
    forbidden_call_names = {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "Path",
    }
    forbidden_attrs = {
        "read_text",
        "read_bytes",
        "write_text",
        "write_bytes",
        "read_csv",
        "to_csv",
        "dump",
        "dumps",
        "load",
        "loads",
        "time",
        "monotonic",
        "now",
        "utcnow",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_call_names, node.func.id
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in forbidden_attrs, node.func.attr


def test_importing_replay_evaluation_keeps_io_and_driver_modules_lazy() -> None:
    """子进程单独 import replay_evaluation：不拉入 yaml/SDK/MuJoCo/驱动模块。"""
    script = (
        "import sys\n"
        "import src.real.r1d.diagnostics.replay_evaluation\n"
        "watched = ('yaml', 'unitree_sdk2py', 'mujoco', "
        "'src.real.r1d.unitree_r1d_interface', 'src.real.r1d.acceptance', "
        "'src.real.r1d.trajectory_replay', 'src.real.r1d.r1d_config')\n"
        "print(','.join(name for name in watched if name in sys.modules))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "", completed.stdout


# ---------------------------------------------------------------------------
# 导入纯度：replay_config.py（有 I/O 但 import 期零副作用）
# ---------------------------------------------------------------------------


def test_replay_config_module_imports_are_bounded() -> None:
    """replay_config.py：允许 yaml/pathlib 但禁止时钟/驱动/子进程/网络导入。"""
    tree = ast.parse(_REPLAY_CONFIG_MODULE_PATH.read_text(encoding="utf-8"))
    runtime_imports, type_checking_imports = _module_runtime_imports(tree)
    assert type_checking_imports == set()
    assert runtime_imports == {
        "__future__",
        "collections.abc",
        "dataclasses",
        "math",
        "pathlib",
        "typing",
        "yaml",
        "src.real.r1d.diagnostics.acceptance_config",
        "src.real.r1d.r1d_config",
        "src.robot.robot_profile",
    }, runtime_imports
    forbidden_modules = {
        "os",
        "io",
        "json",
        "csv",
        "time",
        "datetime",
        "hashlib",
        "subprocess",
        "socket",
        "shutil",
        "unitree_sdk2py",
        "mujoco",
    }
    assert runtime_imports & forbidden_modules == set()
    forbidden_call_names = {"open", "exec", "eval", "compile", "__import__"}
    forbidden_attrs = {
        "read_text",
        "read_bytes",
        "write_text",
        "write_bytes",
        "safe_load",
    }
    # 只检查模块级语句（函数体内允许 read_text/safe_load：加载器本职 I/O）。
    module_level_nodes: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        module_level_nodes.extend(ast.walk(node))
    for node in module_level_nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_call_names, node.func.id
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in forbidden_attrs, node.func.attr
