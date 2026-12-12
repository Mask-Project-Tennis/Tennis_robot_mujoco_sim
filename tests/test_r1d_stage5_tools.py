"""R1D 阶段 5 S4：``08``/``09`` 分项 CLI 的离线测试（全程零连接、零真实 SDK）。

覆盖设计规格 §4.4.2 与施工计划 S4：

* ``08_convert_v12_trajectory.py`` 与 ``09_trajectory_replay.py`` 的 ``--help``
  与 CWD 无关（subprocess，绝对脚本路径，非仓库 cwd 也不写盘）；
* ``08`` 正常路径（真实 V12 ``position`` 产物 → bundle → ``load_r1d_replay_bundle``
  自校验，JSON/NPZ SHA256 与磁盘一致）、``--source desired`` 与 ``--allow-non-hit``
  参数生效、非法输入/已存在输出目录/缺必填参数一律退出码 ``2``；
* ``09`` 连接前失败全部退出码 ``2`` 且**零 attempt 目录**：真实未冻结
  hardware/template、未转换 V12 目录、缺 ``--enable-motion``、非交互未 ``--yes``、
  连接前轨迹预检拒绝；
* ``09 --dry-run``：冻结测试配置 + 合法 bundle + slot 策略 → 退出码 ``0``、
  stdout 含重采样摘要、零 attempt 目录，且以 ``PYTHONPATH`` 前置“导入即抛
  ``RuntimeError``”的 ``unitree_sdk2py`` 桩仍成功（证明 dry-run 不导入真实 SDK）；
* 加载 08/09 模块本身无 SDK/MuJoCo 导入、无线程/文件副作用。

本文件不导入真实 SDK、不建 DDS 通道、不连接硬件；所有 V12 产物与冻结测试配置
都写在 ``pytest`` 的 ``tmp_path`` 内（测试专用数值，非实机参数）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.real.r1d.stage5_bundle import (
    BUNDLE_JSON_NAME,
    BUNDLE_NPZ_NAME,
    R1D_STAGE5_BUNDLE_SCHEMA,
    R1DReplayBundle,
    load_r1d_replay_bundle,
    write_r1d_replay_bundle,
)
from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.sim.artifacts import write_episode_artifacts
from src.sim.artifacts.serialization import build_episode_payload
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.types import V12EpisodeResult

_TOOL_DIR = ROOT / "scripts" / "tools" / "test_unitree_robot"
_SCRIPT_08 = _TOOL_DIR / "08_convert_v12_trajectory.py"
_SCRIPT_09 = _TOOL_DIR / "09_trajectory_replay.py"
_RIGHT_PROFILE_PATH = ROOT / "configs" / "robots" / "r1d_right.yaml"
_RIGHT_REAL_HARDWARE_PATH = ROOT / "configs" / "robots" / "r1d_hardware_right.yaml"
_REPLAY_TEMPLATE_PATH = ROOT / "configs" / "robots" / "r1d_replay_template.yaml"

_R1D_ROBOT_ID = "unitree_r1d"
_FRAMES = 5

#: 右臂模型序 7 关节名（与 ``configs/robots/r1d_right.yaml`` 一致）。
_RIGHT_JOINT_NAMES: tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# —— 测试专用冻结参数（非实机参数；G4 现场冻结前不得作为硬件权威值）——
_TEST_PERIOD_S = 0.002
_TEST_SIGNS: tuple[int, ...] = (1, -1, 1, -1, 1, -1, 1)
_TEST_OFFSETS: tuple[float, ...] = (0.01, -0.02, 0.03, -0.04, 0.05, -0.06, 0.0)
_TEST_FROZEN_AT = "2026-12-12T00:00:00+00:00"
_TEST_FROZEN_BY = "test-fixture"


# ---------------------------------------------------------------------------
# 辅助：子进程与文件
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    """计算文件字节的 SHA256。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_script(
    script: Path,
    args: list[str],
    *,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
    stdin: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """以绝对脚本路径在给定 cwd 运行 CLI，返回完整结果（不抛 CalledProcessError）。"""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(cwd),
        env=env,
        stdin=stdin,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


# ---------------------------------------------------------------------------
# 辅助：真实 V12 产物夹具（与 tests/test_r1d_stage5_bundle.py 同构复制）
# ---------------------------------------------------------------------------


def _load_script_module(script: Path, name: str) -> Any:
    """用 importlib 从绝对路径加载 CLI 脚本模块（只调用内部格式化函数）。

    Args:
        script: CLI 脚本绝对路径。
        name: 注册到 ``sys.modules`` 的唯一模块名，避免重复加载冲突。

    Returns:
        已执行完毕的模块对象。
    """
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _right_profile() -> RobotProfile:
    """加载 R1D 右臂机器人描述（只读缓存）。"""
    return load_robot_profile(_RIGHT_PROFILE_PATH)


@lru_cache(maxsize=1)
def _resolved_config() -> Any:
    """解析一次 V12 配置（只读缓存，用于构造合成回合结果）。"""
    return resolve_v12_config()


def _model_entry() -> dict[str, Any]:
    """构造 ``model_dependency_manifest`` 条目（真实 R1D 右臂模板文件）。"""
    model_name = "r1d_model_right.xml"
    return {
        "role": "model",
        "source": str(ROOT / "src" / "robot" / model_name),
        "relative_path": f"model/{model_name}",
    }


def _make_result(
    *,
    metrics_extra: dict[str, Any] | None = None,
) -> V12EpisodeResult:
    """构造不依赖仿真的 R1D ``position`` V12 回合结果（测试产物夹具）。"""
    config = _resolved_config()
    names = tuple(_right_profile().active_joint_names)
    n = len(names)
    rng = np.random.default_rng(20261212 + _FRAMES)
    t = np.arange(_FRAMES + 1, dtype=float) * float(config.dt)
    joints = np.arange(1, n + 1, dtype=float)
    q = 0.1 * np.sin(t)[:, None] * joints[None, :] + 0.02 * rng.normal(
        size=(_FRAMES + 1, n)
    )
    dq = 0.5 * np.cos(t)[:, None] * joints[None, :]
    x = np.hstack([q, dq])
    u = 0.1 * np.sin(t[:-1])[:, None] * joints[None, :]
    ball_pos = np.column_stack([0.3 - 2.0 * t, 0.1 + 0.2 * t, 1.0 - 0.5 * t])
    ball_vel = np.tile(np.array([-2.0, 0.2, -0.5]), (_FRAMES + 1, 1))
    racket_pos = np.column_stack([0.3 + 0.1 * t, -0.05 + 0.2 * t, 1.05 + 0.3 * t])
    metrics: dict[str, Any] = {
        "total_steps": _FRAMES + 1,
        "safe_steps": _FRAMES + 1,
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
        metrics.update(metrics_extra)
    return V12EpisodeResult(
        config=config,
        robot_id=_R1D_ROBOT_ID,
        mode="position",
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
        model_dependency_manifest=[_model_entry()],
    )


def _write_episode(
    tmp_path: Path,
    result: V12EpisodeResult | None = None,
    *,
    name: str = "episode",
) -> Path:
    """用真实 writer 发布一份受控 V12 v2 产物目录。"""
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


# ---------------------------------------------------------------------------
# 辅助：阶段 5B 冻结测试配置（直接构造 bundle，不依赖 08 的转换链）
# ---------------------------------------------------------------------------


def _write_replay_bundle(tmp_path: Path) -> Path:
    """写一份合法的右臂阶段 5A bundle（测试专用轨迹，非实机参数）。"""
    n_frames = 11
    dt = _TEST_PERIOD_S
    t_s = np.arange(n_frames, dtype=float) * dt
    # 关节位置斜率 1 rad/s：经 speed_factor=0.5 重采样后单周期步长远低于限值。
    q_model = 0.1 + 0.002 * np.arange(n_frames, dtype=float)[:, None] * np.ones(
        (1, 7), dtype=float
    )
    bundle = R1DReplayBundle(
        schema=R1D_STAGE5_BUNDLE_SCHEMA,
        stage5_converted=True,
        robot_id=_R1D_ROBOT_ID,
        side="right",
        joint_names=_RIGHT_JOINT_NAMES,
        source_control_mode="position",
        trajectory_source="actual",
        n_frames=n_frames,
        original_dt_s=dt,
        original_duration_s=float(t_s[-1]),
        q_model_rad=q_model,
        t_s=t_s,
        dq_reference_rad_s=np.ones((n_frames, 7), dtype=float),
        provenance={
            "source_input_sha256": {"fixture": "0" * 64},
            "code_sha": "a" * 40,
            "allow_non_hit": False,
        },
        kinematic_summary={},
    )
    return write_r1d_replay_bundle(bundle, tmp_path / "replay_bundle")


def _write_motion_hardware(tmp_path: Path, *, dq_limit_rad_s: float = 2.0) -> Path:
    """写 motion 级测试专用右臂 hardware 配置 YAML（有限参数，非实机参数）。"""
    base = 22
    slots = {name: base + index for index, name in enumerate(_RIGHT_JOINT_NAMES)}
    data = {
        "schema_version": 1,
        "robot_id": _R1D_ROBOT_ID,
        "side": "right",
        "communication": {
            "dds_domain": 0,
            "network_interface": "eth-test",
            "lowcmd_topic": "rt/lowcmd",
            "lowstate_topic": "rt/lowstate",
        },
        "layout": {"layout_verified": True, "joint_slots": slots},
        "calibration": {
            "verified": True,
            "joint_signs": dict(zip(_RIGHT_JOINT_NAMES, _TEST_SIGNS)),
            "joint_offsets_rad": dict(zip(_RIGHT_JOINT_NAMES, _TEST_OFFSETS)),
        },
        "limits": {
            "verified": True,
            "q_lower_rad": {name: -1.5 for name in _RIGHT_JOINT_NAMES},
            "q_upper_rad": {name: 1.5 for name in _RIGHT_JOINT_NAMES},
            "dq_limit_rad_s": {name: dq_limit_rad_s for name in _RIGHT_JOINT_NAMES},
            "tau_limit_nm": {name: 30.0 for name in _RIGHT_JOINT_NAMES},
            "kp_nm_per_rad": {name: 60.0 for name in _RIGHT_JOINT_NAMES},
            "kd_nms_per_rad": {name: 1.0 for name in _RIGHT_JOINT_NAMES},
        },
        "timing": {
            "control_period_s": _TEST_PERIOD_S,
            "state_timeout_s": 0.05,
            "diagnostic_duration_s": 5.0,
        },
    }
    path = tmp_path / "r1d_hardware_right_test.yaml"
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _write_replay_template(tmp_path: Path) -> Path:
    """写全字段冻结的右臂重演模板 YAML（测试专用参数，非实机参数）。"""
    data = {
        "schema_version": 1,
        "side": "right",
        "joint_names": list(_RIGHT_JOINT_NAMES),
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
    path = tmp_path / "r1d_replay_template_test.yaml"
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _write_slot_policies(tmp_path: Path) -> Path:
    """写覆盖整机非目标 28 槽的 slot 保持策略 YAML（测试专用值）。"""
    base = 22
    target = set(range(base, base + 7))
    lines = ["slot_policies:"]
    for slot in range(35):
        if slot in target:
            continue
        lines.extend(
            [
                f"  {slot}:",
                "    mode: 1",
                "    q: 0.0",
                "    dq: 0.0",
                "    kp: 1.0",
                "    kd: 0.1",
                "    tau: 0.0",
            ]
        )
    path = tmp_path / "slot_policies_test.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class _FrozenTools:
    """阶段 5B ``09`` 所需的全套冻结测试输入路径。"""

    bundle_dir: Path
    hardware: Path
    template: Path
    slot_policies: Path
    output_root: Path

    def args(self, *, extra: tuple[str, ...] = ()) -> list[str]:
        """构造 09 的公共参数列表（不含运动使能/确认参数）。"""
        return [
            "--bundle-dir",
            str(self.bundle_dir),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--hardware-config",
            str(self.hardware),
            "--replay-config",
            str(self.template),
            "--slot-policies",
            str(self.slot_policies),
            "--output-root",
            str(self.output_root),
            *extra,
        ]


def _frozen_tools(tmp_path: Path, *, dq_limit_rad_s: float = 2.0) -> _FrozenTools:
    """构造 ``09`` 的全套冻结测试输入（bundle/硬件/模板/slot 策略）。"""
    return _FrozenTools(
        bundle_dir=_write_replay_bundle(tmp_path),
        hardware=_write_motion_hardware(tmp_path, dq_limit_rad_s=dq_limit_rad_s),
        template=_write_replay_template(tmp_path),
        slot_policies=_write_slot_policies(tmp_path),
        output_root=tmp_path / "replay_attempts",
    )


def _assert_no_attempt_dir(tools: _FrozenTools) -> None:
    """断言连接前失败没有创建 attempt 根目录（零目录）。"""
    assert not tools.output_root.exists(), (
        f"连接前失败不得创建 attempt 目录：{tools.output_root}"
    )


# ---------------------------------------------------------------------------
# 1. ``--help``：CWD 无关、关键参数齐全、不写盘
# ---------------------------------------------------------------------------


def test_08_help_is_cwd_independent(tmp_path: Path) -> None:
    """``08 --help`` 在非仓库 cwd 退出 0 且列出声明的全部参数。"""
    cwd = tmp_path / "cwd08"
    cwd.mkdir()
    result = _run_script(_SCRIPT_08, ["--help"], cwd=cwd)
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()
    for option in (
        "--episode-dir",
        "--robot-config",
        "--output-dir",
        "--source",
        "--allow-non-hit",
        "--log-level",
    ):
        assert option in result.stdout, f"08 --help 缺少参数 {option}"
    assert "Traceback" not in result.stderr
    assert [path.name for path in cwd.iterdir()] == []


def test_09_help_is_cwd_independent(tmp_path: Path) -> None:
    """``09 --help`` 在非仓库 cwd 退出 0 且列出声明的全部参数。"""
    cwd = tmp_path / "cwd09"
    cwd.mkdir()
    result = _run_script(_SCRIPT_09, ["--help"], cwd=cwd)
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()
    for option in (
        "--bundle-dir",
        "--robot-config",
        "--hardware-config",
        "--replay-config",
        "--slot-policies",
        "--enable-motion",
        "--yes",
        "--dry-run",
        "--acquire-timeout-s",
        "--stop-sequence-frames",
        "--expected-mode-machine",
        "--output-root",
        "--attempt-id",
        "--log-level",
    ):
        assert option in result.stdout, f"09 --help 缺少参数 {option}"
    assert "Traceback" not in result.stderr
    assert [path.name for path in cwd.iterdir()] == []


# ---------------------------------------------------------------------------
# 2. ``08`` 正常路径与参数传递
# ---------------------------------------------------------------------------


def test_08_converts_valid_position_episode(tmp_path: Path) -> None:
    """合法 V12 position 命中回合 → 退出码 0，bundle 可加载且 SHA256 自洽。"""
    result = _make_result()
    episode_dir = _write_episode(tmp_path, result)
    output_dir = tmp_path / "bundle_out"
    cwd = tmp_path / "cwd"
    cwd.mkdir()

    proc = _run_script(
        _SCRIPT_08,
        [
            "--episode-dir",
            str(episode_dir),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--output-dir",
            str(output_dir),
        ],
        cwd=cwd,
    )
    assert proc.returncode == 0, proc.stderr
    assert "已通过 load_r1d_replay_bundle 自校验" in proc.stdout
    assert str(output_dir.resolve()) in proc.stdout
    assert [path.name for path in cwd.iterdir()] == []
    # 只写 bundle 输出目录：不存在其它旁路目录。
    assert not (tmp_path / "results").exists()

    bundle = load_r1d_replay_bundle(output_dir)
    assert bundle.schema == R1D_STAGE5_BUNDLE_SCHEMA
    assert bundle.stage5_converted is True
    assert bundle.robot_id == _R1D_ROBOT_ID
    assert bundle.side == "right"
    assert bundle.trajectory_source == "actual"
    assert bundle.n_frames == result.X.shape[0]
    assert bundle.npz_sha256 == _sha256_file(output_dir / BUNDLE_NPZ_NAME)
    assert bundle.json_sha256 == _sha256_file(output_dir / BUNDLE_JSON_NAME)
    metadata = json.loads(
        (output_dir / BUNDLE_JSON_NAME).read_text(encoding="utf-8")
    )
    assert metadata["npz_sha256"] == _sha256_file(output_dir / BUNDLE_NPZ_NAME)
    np.testing.assert_array_equal(
        bundle.q_model_rad, np.asarray(result.X, dtype=float)[:, :7]
    )
    # 打印的 provenance 证据与 bundle 内容一致。
    assert str(bundle.npz_sha256) in proc.stdout
    assert str(bundle.json_sha256) in proc.stdout
    assert str(bundle.provenance["code_sha"]) in proc.stdout
    # R1-01 回归：bundle.provenance 是只读 MappingProxyType；stdout 必须打印
    # 真实的 source_input_sha256 角色哈希 JSON，而不是空对象 ``{}``。
    source_line = next(
        line
        for line in proc.stdout.splitlines()
        if line.startswith("provenance.source_input_sha256: ")
    )
    printed_source_text = source_line.split(": ", 1)[1]
    printed_source = json.loads(printed_source_text)
    expected_source = dict(bundle.provenance["source_input_sha256"])
    assert expected_source, "夹具必须产生非空 source_input_sha256 映射"
    assert printed_source_text != "{}"
    assert printed_source == expected_source
    # 夹具通过真实 V12 writer 落盘：至少模型/资产/机器人描述/场景快照角色
    # 对应真实 64 位十六进制摘要，可证明不是占位空对象。
    assert {"assets", "model", "robot_profile", "scene_snapshot"} <= set(
        printed_source
    )
    for role in ("assets", "model", "robot_profile", "scene_snapshot"):
        digest = printed_source[role]
        assert isinstance(digest, str) and len(digest) == 64, (role, digest)


def test_08_format_provenance_source_accepts_mapping_proxy() -> None:
    """``_format_provenance_source`` 接受只读 ``MappingProxyType`` 输入。

    ``R1DReplayBundle.__post_init__`` 会把 provenance 浅冻结为
    ``MappingProxyType``；格式化函数必须按 ``collections.abc.Mapping``
    判定，否则会在真实 bundle 上退化为空对象（R1-01）。
    """
    module = _load_script_module(_SCRIPT_08, "stage5_tools_08_provenance_probe")
    source = {
        "model": "a" * 64,
        "scene_snapshot": "b" * 64,
    }
    readonly_source = MappingProxyType(dict(source))

    text = module._format_provenance_source(
        MappingProxyType({"source_input_sha256": readonly_source})
    )
    assert text != "{}"
    assert json.loads(text) == source
    assert text == json.dumps(source, sort_keys=True, ensure_ascii=False)
    # 空映射/缺失字段/非映射输入才退化为空对象。
    assert (
        module._format_provenance_source(
            MappingProxyType({"source_input_sha256": MappingProxyType({})})
        )
        == "{}"
    )
    assert module._format_provenance_source(MappingProxyType({})) == "{}"
    assert module._format_provenance_source(
        MappingProxyType({"source_input_sha256": "not-a-mapping"})
    ) == "{}"
    assert module._format_provenance_source(object()) == "{}"


def test_08_desired_source_is_passed_through(tmp_path: Path) -> None:
    """``--source desired`` 传到转换层：轨迹=首状态前缀+控制序列，帧数 N+1。"""
    result = _make_result()
    episode_dir = _write_episode(tmp_path, result)
    output_dir = tmp_path / "bundle_desired"
    cwd = tmp_path / "cwd"
    cwd.mkdir()

    proc = _run_script(
        _SCRIPT_08,
        [
            "--episode-dir",
            str(episode_dir),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--output-dir",
            str(output_dir),
            "--source",
            "desired",
        ],
        cwd=cwd,
    )
    assert proc.returncode == 0, proc.stderr
    assert "轨迹来源: desired" in proc.stdout
    bundle = load_r1d_replay_bundle(output_dir)
    assert bundle.trajectory_source == "desired"
    expected = np.vstack(
        [
            np.asarray(result.X, dtype=float)[0:1, :7],
            np.asarray(result.U, dtype=float),
        ]
    )
    np.testing.assert_array_equal(bundle.q_model_rad, expected)
    assert bundle.n_frames == expected.shape[0]


def test_08_allow_non_hit_opt_out(tmp_path: Path) -> None:
    """非 active 命中默认拒绝（2）；``--allow-non-hit`` 放行并记录 allow_non_hit。"""
    missed = _make_result(
        metrics_extra={"physical_hit": False, "physical_hit_type": "miss"}
    )
    episode_dir = _write_episode(tmp_path, missed, name="missed_episode")
    cwd = tmp_path / "cwd"
    cwd.mkdir()

    rejected_dir = tmp_path / "bundle_rejected"
    proc = _run_script(
        _SCRIPT_08,
        [
            "--episode-dir",
            str(episode_dir),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--output-dir",
            str(rejected_dir),
        ],
        cwd=cwd,
    )
    assert proc.returncode == 2
    assert "non_active_hit" in proc.stderr
    assert not rejected_dir.exists()

    allowed_dir = tmp_path / "bundle_allowed"
    proc = _run_script(
        _SCRIPT_08,
        [
            "--episode-dir",
            str(episode_dir),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--output-dir",
            str(allowed_dir),
            "--allow-non-hit",
        ],
        cwd=cwd,
    )
    assert proc.returncode == 0, proc.stderr
    assert "allow_non_hit: True" in proc.stdout
    bundle = load_r1d_replay_bundle(allowed_dir)
    assert bundle.provenance["allow_non_hit"] is True


# ---------------------------------------------------------------------------
# 3. ``08`` 失败路径：一律退出码 2，且不写半成品
# ---------------------------------------------------------------------------


def test_08_rejects_legacy_episode(tmp_path: Path) -> None:
    """缺提交清单的 legacy 目录 → 退出码 2，stderr 含 reason_code。"""
    legacy_dir = _write_legacy_episode(tmp_path)
    output_dir = tmp_path / "bundle_legacy"
    cwd = tmp_path / "cwd"
    cwd.mkdir()

    proc = _run_script(
        _SCRIPT_08,
        [
            "--episode-dir",
            str(legacy_dir),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--output-dir",
            str(output_dir),
        ],
        cwd=cwd,
    )
    assert proc.returncode == 2
    assert "uncommitted_or_legacy_artifact" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not output_dir.exists()


def test_08_rejects_nonexistent_episode_dir(tmp_path: Path) -> None:
    """不存在的产物目录 → 退出码 2，stderr 含 not_a_directory。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    proc = _run_script(
        _SCRIPT_08,
        [
            "--episode-dir",
            str(tmp_path / "does_not_exist"),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--output-dir",
            str(tmp_path / "bundle_missing"),
        ],
        cwd=cwd,
    )
    assert proc.returncode == 2
    assert "not_a_directory" in proc.stderr
    assert not (tmp_path / "bundle_missing").exists()


def test_08_rejects_existing_nonempty_output_dir(tmp_path: Path) -> None:
    """已存在且非空的输出目录 → 退出码 2，原 bundle 不被覆盖。"""
    result = _make_result()
    episode_dir = _write_episode(tmp_path, result)
    output_dir = tmp_path / "bundle_twice"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    args = [
        "--episode-dir",
        str(episode_dir),
        "--robot-config",
        str(_RIGHT_PROFILE_PATH),
        "--output-dir",
        str(output_dir),
    ]

    first = _run_script(_SCRIPT_08, args, cwd=cwd)
    assert first.returncode == 0, first.stderr
    original_json = _sha256_file(output_dir / BUNDLE_JSON_NAME)

    second = _run_script(_SCRIPT_08, args, cwd=cwd)
    assert second.returncode == 2
    assert "已存在" in second.stderr
    assert "不可覆盖" in second.stderr
    assert _sha256_file(output_dir / BUNDLE_JSON_NAME) == original_json


def test_08_missing_required_arguments_is_usage_error(tmp_path: Path) -> None:
    """缺必填参数 → argparse 退出码 2，不泄漏 traceback。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    proc = _run_script(_SCRIPT_08, [], cwd=cwd)
    assert proc.returncode == 2
    assert "required" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert [path.name for path in cwd.iterdir()] == []


# ---------------------------------------------------------------------------
# 4. ``09`` 连接前失败：退出码 2 且零 attempt 目录
# ---------------------------------------------------------------------------


def test_09_real_unfrozen_config_exits_2_before_attempt_dir(tmp_path: Path) -> None:
    """真实未冻结 hardware/replay 模板 → motion 门槛失败退出 2，零目录/零连接。"""
    tools = _frozen_tools(tmp_path)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    proc = _run_script(
        _SCRIPT_09,
        [
            "--bundle-dir",
            str(tools.bundle_dir),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--hardware-config",
            str(_RIGHT_REAL_HARDWARE_PATH),
            "--replay-config",
            str(_REPLAY_TEMPLATE_PATH),
            "--slot-policies",
            str(tools.slot_policies),
            "--output-root",
            str(tools.output_root),
            "--enable-motion",
            "--yes",
        ],
        cwd=cwd,
    )
    assert proc.returncode == 2, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "motion" in combined
    assert "未冻结" in combined
    _assert_no_attempt_dir(tools)
    assert [path.name for path in cwd.iterdir()] == []


def test_09_unconverted_bundle_exits_2_before_attempt_dir(tmp_path: Path) -> None:
    """未转换 V12 产物目录作为 ``--bundle-dir`` → 退出码 2，stderr 含拒绝码。"""
    tools = _frozen_tools(tmp_path)
    unconverted = _write_episode(tmp_path, name="v12_episode_not_bundle")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    proc = _run_script(
        _SCRIPT_09,
        [
            "--bundle-dir",
            str(unconverted),
            "--robot-config",
            str(_RIGHT_PROFILE_PATH),
            "--hardware-config",
            str(tools.hardware),
            "--replay-config",
            str(tools.template),
            "--slot-policies",
            str(tools.slot_policies),
            "--output-root",
            str(tools.output_root),
            "--enable-motion",
            "--yes",
        ],
        cwd=cwd,
    )
    assert proc.returncode == 2, proc.stderr
    assert "unconverted_simulation_artifact" in proc.stderr
    _assert_no_attempt_dir(tools)


def test_09_requires_enable_motion_flag(tmp_path: Path) -> None:
    """预检通过但缺 ``--enable-motion`` → 退出码 2，零 attempt 目录/零连接。"""
    tools = _frozen_tools(tmp_path)
    proc = _run_script(_SCRIPT_09, tools.args(), cwd=tmp_path)
    assert proc.returncode == 2
    assert "--enable-motion" in proc.stderr
    assert "Traceback" not in proc.stderr
    _assert_no_attempt_dir(tools)


def test_09_rejects_non_interactive_without_yes(tmp_path: Path) -> None:
    """``--enable-motion`` 但非交互且无 ``--yes`` → 退出码 2，零 attempt 目录。"""
    tools = _frozen_tools(tmp_path)
    proc = _run_script(
        _SCRIPT_09,
        tools.args(extra=("--enable-motion",)),
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
    )
    assert proc.returncode == 2
    assert "--yes" in proc.stderr
    _assert_no_attempt_dir(tools)


def test_09_precheck_rejection_exits_2_before_attempt_dir(tmp_path: Path) -> None:
    """冻结硬件 dq 限值极小 → 连接前轨迹预检拒绝（退出码 2，零 attempt 目录）。"""
    tools = _frozen_tools(tmp_path, dq_limit_rad_s=0.05)
    proc = _run_script(
        _SCRIPT_09,
        tools.args(extra=("--enable-motion", "--yes")),
        cwd=tmp_path,
    )
    assert proc.returncode == 2, proc.stderr
    assert "预检" in proc.stderr
    _assert_no_attempt_dir(tools)


# ---------------------------------------------------------------------------
# 5. ``09 --dry-run``：零连接/零目录/不导入真实 SDK
# ---------------------------------------------------------------------------


def test_09_dry_run_passes_offline_without_sdk(tmp_path: Path) -> None:
    """冻结测试配置 ``--dry-run`` → 0、打印重采样摘要、零目录、零 SDK 导入。"""
    tools = _frozen_tools(tmp_path)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    stub_dir = tmp_path / "sdk_stub"
    stub_dir.mkdir()
    # 桩模块在导入期直接抛异常：若 dry-run 真的导入 SDK，CLI 必然非 0 退出。
    (stub_dir / "unitree_sdk2py.py").write_text(
        "raise RuntimeError('dry-run 不得导入真实 unitree_sdk2py')\n",
        encoding="utf-8",
    )
    pythonpath = os.pathsep.join(
        [str(stub_dir), *(filter(None, [os.environ.get("PYTHONPATH", "")]))]
    )

    probe = subprocess.run(
        [sys.executable, "-c", "import unitree_sdk2py"],
        cwd=str(cwd),
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert probe.returncode != 0, "SDK 桩必须使导入失败，才能证明 dry-run 未导入 SDK"

    proc = _run_script(
        _SCRIPT_09,
        tools.args(extra=("--dry-run",)),
        cwd=cwd,
        extra_env={"PYTHONPATH": pythonpath},
    )
    assert proc.returncode == 0, proc.stderr
    assert "重采样帧数" in proc.stdout
    assert "speed_factor" in proc.stdout
    assert "suggested_max_speed_factor" in proc.stdout
    assert "未连接硬件" in proc.stdout
    assert "Traceback" not in proc.stderr
    _assert_no_attempt_dir(tools)
    assert [path.name for path in cwd.iterdir()] == []


# ---------------------------------------------------------------------------
# 6. 模块导入纯度 / 无副作用
# ---------------------------------------------------------------------------


_IMPORT_PROBE = """\
import importlib.util
import json
import sys
import threading
from pathlib import Path

repo = Path(sys.argv[1])


def _load(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


before = threading.active_count()
script_08 = _load("stage5_tools_import_probe_08", repo / "scripts/tools/test_unitree_robot/08_convert_v12_trajectory.py")
script_09 = _load("stage5_tools_import_probe_09", repo / "scripts/tools/test_unitree_robot/09_trajectory_replay.py")
after = threading.active_count()
print(json.dumps({
    "mujoco": "mujoco" in sys.modules,
    "unitree_sdk2py": "unitree_sdk2py" in sys.modules,
    "new_threads": after - before,
    "main_08": callable(getattr(script_08, "main", None)),
    "main_09": callable(getattr(script_09, "main", None)),
}))
"""


def test_scripts_import_without_sdk_or_mujoco_side_effects(tmp_path: Path) -> None:
    """importlib 加载 08/09 模块不导入 SDK/MuJoCo、不起线程、不写文件。"""
    cwd = tmp_path / "import_cwd"
    cwd.mkdir()
    probe = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE, str(ROOT)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    last_line = probe.stdout.strip().splitlines()[-1]
    payload = json.loads(last_line)
    assert payload["mujoco"] is False
    assert payload["unitree_sdk2py"] is False
    assert payload["new_threads"] == 0
    assert payload["main_08"] is True
    assert payload["main_09"] is True
    assert [path.name for path in cwd.iterdir()] == []
