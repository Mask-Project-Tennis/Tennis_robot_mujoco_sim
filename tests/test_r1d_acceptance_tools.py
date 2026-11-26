"""``scripts/tools/test_unitree_robot/`` 分项验收 CLI 的离线测试（全程零连接）。

覆盖：脚本 ``--help``、缺失必填参数退出码、运动脚本未显式使能/未确认时
**不构造传输层**、attempt 目录已存在拒绝覆盖、verdict→退出码映射、
离线探测不可验证时退出非 0、模板用例不符拒绝、slot 策略解析等。

本文件不导入真实 SDK、不建 DDS 通道、不连接硬件；所有硬件相关调用都被
monkeypatch 成记录器或伪造对象。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOL_DIR = _REPO_ROOT / "scripts" / "tools" / "test_unitree_robot"
if str(_TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOL_DIR))

import _common

# 说明：_common 导入时已把仓库根注入 sys.path，故 src 包在其后导入。
from src.real.r1d.r1d_config import load_r1d_hardware_config

_SCRIPT_FILES = (
    "01_sdk_offline.py",
    "02_read_only.py",
    "03_control_hold.py",
    "04_point_to_point.py",
    "05_stop_exit.py",
    "06_single_joint.py",
    "07_multi_joint.py",
    "summarize_attempts.py",
)

_LEFT_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "left_wrist_yaw_joint",
)


def _load_script(filename: str) -> ModuleType:
    """以独立模块名加载一个分项脚本（不执行 ``main``）。"""
    module_name = f"s5_tools_{filename.split('_')[0]}"
    spec = importlib.util.spec_from_file_location(module_name, _TOOL_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # 说明：先登记到 sys.modules，dataclass 等按模块名反查命名空间的工具才能正确解析。
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_SCRIPT_01 = _load_script("01_sdk_offline.py")
_SCRIPT_02 = _load_script("02_read_only.py")
_SCRIPT_03 = _load_script("03_control_hold.py")
_SCRIPT_06 = _load_script("06_single_joint.py")
_SCRIPT_07 = _load_script("07_multi_joint.py")
_SUMMARIZE = _load_script("summarize_attempts.py")


def _fake_config(**overrides: object) -> SimpleNamespace:
    """构造仅含 CLI 摘要/退出码所需属性的伪配置。"""
    values: dict[str, object] = {
        "side": "left",
        "joint_names": _LEFT_JOINT_NAMES,
        "control_period_s": 0.002,
        "duration_s": 0.2,
        "sample_period_s": 0.02,
        "motion_mode": "hold",
        "target_rad": (0.0,) * 7,
        "deltas_rad": None,
        "position_reached_rad": 0.02,
        "tracking_error_limit_rad": 0.05,
        "stop_confirm_dq_rad_s": 0.05,
        "stop_latency_limit_s": 0.2,
        "publish_deadline_s": 0.004,
        "frozen_at": "2026-11-26T00:00:00Z",
        "frozen_by": "tester",
        "source_template_sha256": "a" * 64,
        "source_hardware_config_sha256": "b" * 64,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _fake_hardware(side: str = "left") -> SimpleNamespace:
    """构造与真实 ``R1DHardwareConfig`` 同构的伪硬件配置。

    真实结构是 ``hardware.layout.joint_slots``（``R1DLayoutConfig`` 内的按名
    寻址映射），没有顶层 ``joint_slots`` 属性；伪配置必须保持同构，否则会掩盖
    取错结构的缺陷。
    """
    names = (
        _LEFT_JOINT_NAMES
        if side == "left"
        else tuple(name.replace("left_", "right_") for name in _LEFT_JOINT_NAMES)
    )
    base = 15 if side == "left" else 22
    slots = dict(zip(names, range(base, base + 7)))
    return SimpleNamespace(layout=SimpleNamespace(joint_slots=slots))


def _real_hardware_config(side: str = "left") -> tuple[object, Path]:
    """加载真实 ``configs/robots/r1d_hardware_{side}.yaml``（离线解析，不连硬件）。"""
    path = _REPO_ROOT / "configs" / "robots" / f"r1d_hardware_{side}.yaml"
    return load_r1d_hardware_config(path), path


def _slot_policy_yaml(slots: Iterable[int]) -> str:
    """按给定槽位集合生成合法 slot 策略 YAML（测试专用值，非实机参数）。"""
    lines = ["slot_policies:"]
    for slot in slots:
        lines.extend(
            [
                f"  {int(slot)}:",
                "    mode: 1",
                "    q: 0.0",
                "    dq: 0.0",
                "    kp: 1.0",
                "    kd: 0.1",
                "    tau: 0.0",
            ]
        )
    return "\n".join(lines) + "\n"


def _complete_slot_policies(side: str = "left") -> dict[int, object]:
    """构造覆盖整机非目标 28 槽的策略映射（测试专用值）。"""
    base = 15 if side == "left" else 22
    target = set(range(base, base + 7))
    hold = _common.R1DSlotHold(mode=1, q=0.0, dq=0.0, kp=1.0, kd=0.1, tau=0.0)
    return {slot: hold for slot in range(35) if slot not in target}


def _motion_args(script: ModuleType, *extra: str) -> argparse.Namespace:
    """用真实 argparse 解析运动脚本参数（文件存在性由加载层兜底）。"""
    parser = script._build_parser()
    return parser.parse_args(
        [
            "--robot-config",
            "robot.yaml",
            "--hardware-config",
            "hardware.yaml",
            "--template",
            "template.yaml",
            "--slot-policies",
            "slots.yaml",
            *extra,
        ]
    )


def _patch_pre_connection(
    monkeypatch: pytest.MonkeyPatch,
    config: SimpleNamespace,
    *,
    hardware: SimpleNamespace | None = None,
) -> dict[str, int]:
    """把配置加载替换为伪值，并记录驱动构造/目录生成是否发生。

    ``hardware`` 缺省为与真实结构同构的 :func:`_fake_hardware`；测试可用它注入
    “缺 layout / 空槽位映射”等劣化配置，验证 fail-closed 语义。
    """
    calls = {"arm": 0, "make_dir": 0}
    fake_hardware = _fake_hardware() if hardware is None else hardware

    monkeypatch.setattr(
        _common,
        "load_profile_and_hardware",
        lambda args: (
            SimpleNamespace(),
            fake_hardware,
            Path("hardware.yaml"),
        ),
    )
    monkeypatch.setattr(
        _common, "build_acceptance_config_for_case", lambda *a, **k: config
    )

    original_make_attempt_dir = _common.make_attempt_dir

    def _record_make_attempt_dir(*args: object, **kwargs: object) -> Path:
        calls["make_dir"] += 1
        return original_make_attempt_dir(*args, **kwargs)

    monkeypatch.setattr(_common, "make_attempt_dir", _record_make_attempt_dir)

    def _never_build_arm(*args: object, **kwargs: object) -> None:
        calls["arm"] += 1
        raise AssertionError("非法输入/未确认时不得构造传输层")

    monkeypatch.setattr(_common, "build_r1d_arm", _never_build_arm)
    return calls


def _patch_arm_and_run(
    monkeypatch: pytest.MonkeyPatch, verdict: str
) -> dict[str, object]:
    """替换驱动构造与验收执行，记录调用参数。"""
    record: dict[str, object] = {"built": 0, "case_config": None, "summary": None}
    arm = SimpleNamespace(name="fake-arm")

    def _build_arm(*args: object, **kwargs: object) -> object:
        record["built"] = int(record["built"]) + 1
        return arm

    def _run(arm_obj: object, config_obj: object, output_dir: Path) -> dict[str, object]:
        record["case_config"] = config_obj
        record["summary"] = {"verdict": verdict, "reasons": []}
        return {"verdict": verdict, "reasons": [], "attempt": {"attempt_id": output_dir.name}}

    monkeypatch.setattr(_common, "build_r1d_arm", _build_arm)
    monkeypatch.setattr(_common, "run_r1d_acceptance", _run)
    return record


@pytest.mark.parametrize("filename", _SCRIPT_FILES)
def test_every_script_help_exits_zero(filename: str) -> None:
    """每个分项脚本的 ``--help`` 必须可用且退出 0。"""
    result = subprocess.run(
        [sys.executable, str(_TOOL_DIR / filename), "--help"],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("filename", "extra"),
    [
        ("01_sdk_offline.py", ["--log-level", "BOGUS"]),
        ("02_read_only.py", []),
        ("03_control_hold.py", []),
        ("04_point_to_point.py", []),
        ("05_stop_exit.py", []),
        ("06_single_joint.py", []),
        ("07_multi_joint.py", []),
    ],
)
def test_script_missing_required_arguments_is_usage_error(
    filename: str, extra: list[str]
) -> None:
    """缺少必填参数/非法参数时退出码为 2，且不泄漏 traceback。"""
    result = subprocess.run(
        [sys.executable, str(_TOOL_DIR / filename), *extra],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        timeout=180,
        check=False,
    )
    assert result.returncode == _common.EXIT_USAGE
    assert "Traceback" not in result.stderr


def test_read_only_help_has_no_motion_switch() -> None:
    """只读脚本不提供运动使能/确认参数。"""
    result = subprocess.run(
        [sys.executable, str(_TOOL_DIR / "02_read_only.py"), "--help"],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0
    assert "--enable-motion" not in result.stdout
    assert "--yes" not in result.stdout


def test_motion_without_enable_motion_never_builds_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未给 ``--enable-motion`` 时必须零连接拒绝（退出码 2）。"""
    calls = _patch_pre_connection(monkeypatch, _fake_config())
    args = _motion_args(_SCRIPT_03)
    with pytest.raises(_common.UsageError, match="--enable-motion"):
        _common.run_acceptance_attempt(case="hold", args=args)
    assert calls["arm"] == 0


def test_motion_with_yes_but_without_enable_motion_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--yes`` 不能替代显式 ``--enable-motion``。"""
    calls = _patch_pre_connection(monkeypatch, _fake_config())
    args = _motion_args(_SCRIPT_03, "--yes")
    with pytest.raises(_common.UsageError, match="--enable-motion"):
        _common.run_acceptance_attempt(case="hold", args=args)
    assert calls["arm"] == 0


def test_motion_without_tty_confirmation_never_builds_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """启用运动但非交互且未给 ``--yes`` 时拒绝，且不构造传输层。"""
    calls = _patch_pre_connection(monkeypatch, _fake_config())
    monkeypatch.setattr(
        "sys.stdin", SimpleNamespace(isatty=lambda: False), raising=True
    )
    args = _motion_args(_SCRIPT_03, "--enable-motion")
    with pytest.raises(_common.UsageError, match="--yes"):
        _common.run_acceptance_attempt(case="hold", args=args)
    assert calls["arm"] == 0


def test_motion_with_confirmation_builds_arm_and_maps_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``--enable-motion --yes`` 后才构造驱动，pass→退出码 0。

    说明（语义已变）：slot 策略现须覆盖整机非目标 28 槽（side=left 即
    0..14、22..34），因此本用例从“只写 1 槽”改为写完整槽表；前置校验见
    :func:`test_invalid_slot_coverage_is_rejected_before_attempt_dir`。
    """
    config = _fake_config()
    _patch_pre_connection(monkeypatch, config)
    slots = tmp_path / "slots.yaml"
    slots.write_text(_slot_policy_yaml(_complete_slot_policies()), encoding="utf-8")
    record = _patch_arm_and_run(monkeypatch, "pass")
    args = _motion_args(
        _SCRIPT_03,
        "--enable-motion",
        "--yes",
        "--slot-policies",
        str(slots),
        "--output-root",
        str(tmp_path / "outputs"),
    )
    code = _common.run_acceptance_attempt(case="hold", args=args)
    assert code == _common.EXIT_PASS
    assert record["built"] == 1
    assert record["case_config"] is config


def test_invalid_slot_coverage_is_rejected_before_attempt_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """slot 表不完整时在创建 attempt 目录/构造驱动前拒绝（零目录、零连接）。"""
    config = _fake_config()
    calls = _patch_pre_connection(monkeypatch, config)
    slots = tmp_path / "slots.yaml"
    # 只给 1 个槽：缺 27 个非目标槽，必须在 make_attempt_dir 之前被拒绝。
    slots.write_text(_slot_policy_yaml([0]), encoding="utf-8")
    record = _patch_arm_and_run(monkeypatch, "pass")
    args = _motion_args(
        _SCRIPT_03,
        "--enable-motion",
        "--yes",
        "--slot-policies",
        str(slots),
        "--output-root",
        str(tmp_path / "outputs"),
    )
    with pytest.raises(_common.UsageError, match="非目标"):
        _common.run_acceptance_attempt(case="hold", args=args)
    assert calls["arm"] == 0
    assert record["built"] == 0
    assert not (tmp_path / "outputs").exists()


def test_slot_coverage_rejects_target_slot_overlap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """slot 表若把目标臂槽位当非目标槽给出，也必须前置拒绝。"""
    config = _fake_config()
    calls = _patch_pre_connection(monkeypatch, config)
    target_slot = 15  # side=left 时 15 是目标臂首槽，不能出现在非目标策略里
    slots = tmp_path / "slots.yaml"
    extra = [*_complete_slot_policies(), target_slot]
    slots.write_text(_slot_policy_yaml(extra), encoding="utf-8")
    args = _motion_args(
        _SCRIPT_03,
        "--enable-motion",
        "--yes",
        "--slot-policies",
        str(slots),
        "--output-root",
        str(tmp_path / "outputs"),
    )
    with pytest.raises(_common.UsageError, match="非目标"):
        _common.run_acceptance_attempt(case="hold", args=args)
    assert calls["arm"] == 0
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize(
    ("label", "hardware"),
    [
        ("缺少 layout 属性", SimpleNamespace()),
        ("layout 为 None", SimpleNamespace(layout=None)),
        (
            "joint_slots 为空映射",
            SimpleNamespace(layout=SimpleNamespace(joint_slots={})),
        ),
    ],
)
def test_slot_coverage_missing_layout_mapping_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    label: str,
    hardware: SimpleNamespace,
) -> None:
    """取不到 ``hardware.layout.joint_slots`` 时必须拒绝，不得跳过完整性检查。

    给出完整的 28 槽策略，因此拒绝原因只能是“取不到目标槽位映射”；若实现仍
    按旧写法读顶层 ``joint_slots`` 拿到 ``None`` 后早退，本用例会失败。
    """
    config = _fake_config()
    calls = _patch_pre_connection(monkeypatch, config, hardware=hardware)
    slots = tmp_path / "slots.yaml"
    slots.write_text(_slot_policy_yaml(_complete_slot_policies()), encoding="utf-8")
    record = _patch_arm_and_run(monkeypatch, "pass")
    args = _motion_args(
        _SCRIPT_03,
        "--enable-motion",
        "--yes",
        "--slot-policies",
        str(slots),
        "--output-root",
        str(tmp_path / "outputs"),
    )
    with pytest.raises(_common.UsageError, match="hardware.layout.joint_slots"):
        _common.run_acceptance_attempt(case="hold", args=args)
    assert record["built"] == 0, label
    assert calls["make_dir"] == 0, label
    assert not (tmp_path / "outputs").exists(), label


def test_real_hardware_config_slot_gate_uses_layout_joint_slots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """真实 ``R1DHardwareConfig`` 的槽位门禁必须读 ``layout.joint_slots``。

    真实配置对象没有顶层 ``joint_slots`` 属性；旧写法取值得到 ``None``，会让
    完整性预检总被跳过。本用例用真实 YAML 加载的配置对象覆盖合法全覆盖、
    缺槽、目标槽重叠三种策略，并断言非法项零构造、零目录。
    """
    hardware, hardware_path = _real_hardware_config("left")
    # 结构事实：映射只在 layout.joint_slots，顶层没有该属性。
    assert not hasattr(hardware, "joint_slots")
    assert len(hardware.layout.joint_slots) == 7
    assert set(hardware.layout.joint_slots.values()) == set(range(15, 22))

    config = _fake_config()
    calls = _patch_pre_connection(monkeypatch, config, hardware=hardware)
    # 真实 hardware 对象 + 真实路径（与生产 load_profile_and_hardware 一致）。
    monkeypatch.setattr(
        _common,
        "load_profile_and_hardware",
        lambda args: (SimpleNamespace(), hardware, hardware_path),
    )

    def _args(slots: Path, output_root: Path) -> argparse.Namespace:
        return _motion_args(
            _SCRIPT_03,
            "--enable-motion",
            "--yes",
            "--slot-policies",
            str(slots),
            "--output-root",
            str(output_root),
        )

    # 1) 合法全覆盖：前置门禁通过，进入驱动构造（既有 pass 语义保持）。
    complete = tmp_path / "complete.yaml"
    complete.write_text(
        _slot_policy_yaml(_complete_slot_policies()), encoding="utf-8"
    )
    record = _patch_arm_and_run(monkeypatch, "pass")
    assert (
        _common.run_acceptance_attempt(
            case="hold", args=_args(complete, tmp_path / "outputs")
        )
        == _common.EXIT_PASS
    )
    assert record["built"] == 1
    assert calls["make_dir"] == 1

    # 2) 缺 27 个非目标槽：必须在 make_attempt_dir/build_r1d_arm 之前拒绝。
    missing = tmp_path / "missing.yaml"
    missing.write_text(_slot_policy_yaml([0]), encoding="utf-8")
    record = _patch_arm_and_run(monkeypatch, "pass")
    with pytest.raises(_common.UsageError, match="非目标"):
        _common.run_acceptance_attempt(
            case="hold", args=_args(missing, tmp_path / "outputs-missing")
        )
    assert record["built"] == 0
    assert calls["make_dir"] == 1
    assert not (tmp_path / "outputs-missing").exists()

    # 3) 非目标策略里混入目标臂槽 15（left 首槽）：同样前置拒绝。
    overlap = tmp_path / "overlap.yaml"
    overlap.write_text(
        _slot_policy_yaml([*_complete_slot_policies(), 15]), encoding="utf-8"
    )
    record = _patch_arm_and_run(monkeypatch, "pass")
    with pytest.raises(_common.UsageError, match="非目标"):
        _common.run_acceptance_attempt(
            case="hold", args=_args(overlap, tmp_path / "outputs-overlap")
        )
    assert record["built"] == 0
    assert calls["make_dir"] == 1
    assert not (tmp_path / "outputs-overlap").exists()


def test_control_hold_cli_rejects_invalid_slots_with_exit_two(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """03 CLI ``main`` 层：真实 hardware 配置下非法槽策略返回退出码 2。"""
    hardware, hardware_path = _real_hardware_config("left")
    calls = _patch_pre_connection(monkeypatch, _fake_config(), hardware=hardware)
    monkeypatch.setattr(
        _common,
        "load_profile_and_hardware",
        lambda args: (SimpleNamespace(), hardware, hardware_path),
    )
    slots = tmp_path / "slots.yaml"
    slots.write_text(_slot_policy_yaml([0]), encoding="utf-8")
    code = _SCRIPT_03.main(
        [
            "--robot-config",
            str(tmp_path / "robot.yaml"),
            "--hardware-config",
            str(hardware_path),
            "--template",
            str(tmp_path / "template.yaml"),
            "--slot-policies",
            str(slots),
            "--enable-motion",
            "--yes",
            "--output-root",
            str(tmp_path / "outputs"),
        ]
    )
    assert code == _common.EXIT_USAGE
    captured = capsys.readouterr()
    assert "用法错误" in captured.err
    assert "Traceback" not in captured.err
    assert calls["arm"] == 0
    assert calls["make_dir"] == 0
    assert not (tmp_path / "outputs").exists()


def test_attempt_dir_existing_is_usage_error(tmp_path: Path) -> None:
    """attempt 目录已存在时必须拒绝覆盖。"""
    (tmp_path / "dup").mkdir()
    with pytest.raises(_common.UsageError, match="已存在"):
        _common.make_attempt_dir(
            tmp_path, case="hold", side="left", attempt_id="dup"
        )


def test_attempt_dir_default_name_contains_case_and_side(tmp_path: Path) -> None:
    """缺省 attempt 目录名包含 UTC 时间戳、用例与侧别，且不预创建。"""
    attempt = _common.make_attempt_dir(tmp_path, case="point_to_point", side="left")
    assert attempt.name.endswith("-point_to_point-left")
    assert not attempt.exists()
    assert attempt.parent == tmp_path


def test_attempt_id_with_separator_is_usage_error(tmp_path: Path) -> None:
    """attempt-id 必须是单层目录名。"""
    with pytest.raises(_common.UsageError, match="单层"):
        _common.make_attempt_dir(
            tmp_path, case="hold", side="left", attempt_id="nested/attempt"
        )

def test_attempt_dir_rejects_separator_in_case_or_side(tmp_path: Path) -> None:
    """用例/侧别含 "/" 时必须拒绝，避免 attempt 被拆成多级目录。"""
    with pytest.raises(_common.UsageError, match="单层目录片段"):
        _common.make_attempt_dir(tmp_path, case="hold", side="n/a")
    with pytest.raises(_common.UsageError, match="单层目录片段"):
        _common.make_attempt_dir(tmp_path, case="multi/joint", side="left")


def test_print_attempt_result_maps_verdict(tmp_path: Path) -> None:
    """verdict 到退出码：pass=0，fail/aborted=1。"""
    assert (
        _common._print_attempt_result(tmp_path / "a", {"verdict": "pass"}, "hold")
        == _common.EXIT_PASS
    )
    assert (
        _common._print_attempt_result(
            tmp_path / "b", {"verdict": "fail", "reasons": ["x"]}, "hold"
        )
        == _common.EXIT_FAIL
    )
    assert (
        _common._print_attempt_result(tmp_path / "c", {"verdict": "aborted"}, "hold")
        == _common.EXIT_FAIL
    )


def test_read_only_attempt_returns_verdict_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """只读路径：配置合法时按 verdict 返回退出码。"""
    config = _fake_config()
    _patch_pre_connection(monkeypatch, config)
    _patch_arm_and_run(monkeypatch, "pass")
    parser = _SCRIPT_02._build_parser()
    args = parser.parse_args(
        [
            "--robot-config",
            "robot.yaml",
            "--hardware-config",
            "hardware.yaml",
            "--template",
            "template.yaml",
            "--output-root",
            str(tmp_path),
        ]
    )
    assert _common.run_acceptance_attempt(case="read_only", args=args) == 0

    _patch_arm_and_run(monkeypatch, "fail")
    args = parser.parse_args(
        [
            "--robot-config",
            "robot.yaml",
            "--hardware-config",
            "hardware.yaml",
            "--template",
            "template.yaml",
            "--output-root",
            str(tmp_path),
        ]
    )
    assert _common.run_acceptance_attempt(case="read_only", args=args) == 1


def test_script_main_maps_usage_error_to_exit_two(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """脚本 main 把 UsageError 映射为退出码 2 且只打印一行错误。"""

    def _raise(*args: object, **kwargs: object) -> int:
        raise _common.UsageError("示例用法错误")

    monkeypatch.setattr(_common, "run_acceptance_attempt", _raise)
    code = _SCRIPT_02.main(
        [
            "--robot-config",
            "robot.yaml",
            "--hardware-config",
            "hardware.yaml",
            "--template",
            "template.yaml",
        ]
    )
    assert code == _common.EXIT_USAGE
    captured = capsys.readouterr()
    assert "用法错误" in captured.err
    assert "Traceback" not in captured.err


def test_script_main_maps_unexpected_error_to_exit_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """脚本 main 把未预期异常映射为退出码 1，且不泄漏 traceback。"""

    def _raise(*args: object, **kwargs: object) -> int:
        raise RuntimeError("示例运行时错误")

    monkeypatch.setattr(_common, "run_acceptance_attempt", _raise)
    code = _SCRIPT_02.main(
        [
            "--robot-config",
            "robot.yaml",
            "--hardware-config",
            "hardware.yaml",
            "--template",
            "template.yaml",
        ]
    )
    assert code == _common.EXIT_FAIL
    captured = capsys.readouterr()
    assert "执行失败" in captured.err
    assert "Traceback" not in captured.err


def test_sdk_offline_unverifiable_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """离线探测不可验证时退出非 0，不视为通过。"""
    monkeypatch.setattr(
        _SCRIPT_01,
        "probe_r1d_sdk",
        lambda attempt: {"verdict": "unverifiable", "checks": {}},
    )
    code = _SCRIPT_01.main(["--output-root", str(tmp_path)])
    assert code == _common.EXIT_FAIL


def test_sdk_offline_attempt_dir_is_single_level(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """01 的默认 attempt 目录必须是 output-root 下的一级目录（无子路径）。"""
    captured: list[Path] = []

    def _fake_probe(attempt: Path) -> dict[str, object]:
        captured.append(attempt)
        return {"verdict": "unverifiable", "checks": {}}

    monkeypatch.setattr(_SCRIPT_01, "probe_r1d_sdk", _fake_probe)
    code = _SCRIPT_01.main(["--output-root", str(tmp_path)])
    assert code == _common.EXIT_FAIL
    assert len(captured) == 1
    attempt = captured[0]
    assert attempt.parent == tmp_path
    assert attempt.name.endswith("-sdk_offline-none")
    assert "/" not in attempt.name


def test_sdk_offline_verified_exits_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """离线探测 verified 时退出 0（仍不代表实机通过）。"""
    monkeypatch.setattr(
        _SCRIPT_01,
        "probe_r1d_sdk",
        lambda attempt: {"verdict": "verified", "checks": {}},
    )
    code = _SCRIPT_01.main(["--output-root", str(tmp_path)])
    assert code == _common.EXIT_PASS


def test_sdk_offline_existing_attempt_dir_is_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """01 的 attempt 目录已存在时退出码 2。"""
    (tmp_path / "dup").mkdir()
    monkeypatch.setattr(
        _SCRIPT_01,
        "probe_r1d_sdk",
        lambda attempt: {"verdict": "verified", "checks": {}},
    )
    code = _SCRIPT_01.main(
        ["--output-root", str(tmp_path), "--attempt-id", "dup"]
    )
    assert code == _common.EXIT_USAGE


def _write_template(
    path: Path,
    *,
    case: str,
    side: str = "left",
    joint_names: tuple[str, ...] = _LEFT_JOINT_NAMES,
) -> Path:
    """写一个仅用于加载校验的最小模板（数值可未冻结）。"""
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                f"case: {case}",
                f"side: {side}",
                "joint_names:",
                *[f"  - {name}" for name in joint_names],
                "motion:",
                "  mode: hold",
                "thresholds: {}",
                "provenance: {}",
                "notes: []",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_template_case_mismatch_is_usage_error(tmp_path: Path) -> None:
    """模板 case 与脚本不符时拒绝（不静默改写）。"""
    template = _write_template(tmp_path / "template.yaml", case="hold")
    with pytest.raises(_common.UsageError, match="不符"):
        _common.load_template_for_case(template, expected_case="stop")


def test_template_missing_file_is_usage_error(tmp_path: Path) -> None:
    """模板文件缺失时按用法错误处理。"""
    with pytest.raises(_common.UsageError, match="不存在"):
        _common.load_template_for_case(
            tmp_path / "missing.yaml", expected_case="read_only"
        )


def test_load_slot_policies_parses_valid_file(tmp_path: Path) -> None:
    """合法的 slot 策略文件可解析为 35 槽内整数键映射。"""
    slots = tmp_path / "slots.yaml"
    slots.write_text(
        "slot_policies:\n"
        "  0:\n    mode: 1\n    q: 0.0\n    dq: 0.0\n    kp: 1.0\n    kd: 0.1\n    tau: 0.0\n"
        "  14:\n    mode: 1\n    q: 0.1\n    dq: 0.1\n    kp: 1.0\n    kd: 0.1\n    tau: 0.0\n",
        encoding="utf-8",
    )
    policies = _common.load_slot_policies(slots)
    assert set(policies) == {0, 14}


def test_load_slot_policies_rejects_invalid_entries(tmp_path: Path) -> None:
    """越界槽位、缺字段、未知字段都必须拒绝。"""
    out_of_range = tmp_path / "range.yaml"
    out_of_range.write_text(
        "slot_policies:\n  99:\n    mode: 1\n    q: 0\n    dq: 0\n    kp: 1\n    kd: 0\n    tau: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(_common.UsageError, match="越界"):
        _common.load_slot_policies(out_of_range)

    missing = tmp_path / "missing.yaml"
    missing.write_text(
        "slot_policies:\n  0:\n    mode: 1\n    q: 0\n", encoding="utf-8"
    )
    with pytest.raises(_common.UsageError, match="缺字段"):
        _common.load_slot_policies(missing)

    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(
        "slot_policies:\n"
        "  0:\n    mode: 1\n    q: 0\n    dq: 0\n    kp: 1\n    kd: 0\n    tau: 0\n    extra: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(_common.UsageError, match="未知字段"):
        _common.load_slot_policies(unknown)


def test_positive_float_rejects_invalid_values() -> None:
    """正有限浮点校验拒绝 0/负数/NaN/非数字。"""
    assert _common.positive_float("0.5") == 0.5
    for value in ("0", "-1", "nan", "inf", "abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            _common.positive_float(value)


# ---------------------------------------------------------------------------
# 06/07 关节跟踪脚本：case 固定、--mode 校验与执行语义透传（零连接）
# ---------------------------------------------------------------------------


def _patch_attempt_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, object]:
    """替换配置构造与验收执行，记录 case/执行语义等调用参数（不连硬件）。"""
    record: dict[str, object] = {
        "builder_calls": [],
        "built": 0,
        "run_arm": None,
        "run_config": None,
    }

    def _build_config(*args: object, **kwargs: object) -> object:
        record["builder_calls"].append(kwargs)
        return _fake_config()

    def _build_arm(*args: object, **kwargs: object) -> object:
        record["built"] = int(record["built"]) + 1
        return SimpleNamespace(name="fake-arm")

    def _run(arm_obj: object, config_obj: object, output_dir: Path) -> dict[str, object]:
        record["run_arm"] = arm_obj
        record["run_config"] = config_obj
        return {"verdict": "pass", "reasons": []}

    monkeypatch.setattr(
        _common,
        "load_profile_and_hardware",
        lambda args: (
            SimpleNamespace(),
            _fake_hardware(),
            Path("hardware.yaml"),
        ),
    )
    monkeypatch.setattr(_common, "build_acceptance_config_for_case", _build_config)
    monkeypatch.setattr(_common, "confirm_motion", lambda *a, **k: None)
    monkeypatch.setattr(
        _common,
        "make_attempt_dir",
        lambda root, **kwargs: tmp_path / "attempt-cli",
    )
    # 与真实结构同构的 hardware + 全覆盖策略：这里的用例只关心 case/执行语义
    # 透传，前置 slot 门禁必须能正常通过而不是被绕过。
    monkeypatch.setattr(
        _common, "load_slot_policies", lambda path: _complete_slot_policies()
    )
    monkeypatch.setattr(_common, "build_r1d_arm", _build_arm)
    monkeypatch.setattr(_common, "run_r1d_acceptance", _run)
    return record


def test_single_joint_script_runs_single_joint_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """06 固定 case=single_joint，且不传 joint_sequence_mode（默认 None）。"""
    record = _patch_attempt_runner(monkeypatch, tmp_path)
    args = _motion_args(
        _SCRIPT_06,
        "--enable-motion",
        "--yes",
        "--output-root",
        str(tmp_path / "outputs"),
    )
    assert _common.run_acceptance_attempt(case="single_joint", args=args) == 0
    builder_calls = record["builder_calls"]
    assert isinstance(builder_calls, list) and len(builder_calls) == 1
    assert builder_calls[0]["expected_case"] == "single_joint"
    assert builder_calls[0].get("joint_sequence_mode") is None
    assert record["built"] == 1


def test_multi_joint_script_passes_explicit_sequence_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """07 的 --mode 必须透传到配置构造（显式 sequential/simultaneous 语义）。"""
    record = _patch_attempt_runner(monkeypatch, tmp_path)
    args = _motion_args(
        _SCRIPT_07,
        "--enable-motion",
        "--yes",
        "--mode",
        "simultaneous",
        "--output-root",
        str(tmp_path / "outputs"),
    )
    assert (
        _common.run_acceptance_attempt(
            case="multi_joint", args=args, joint_sequence_mode=args.mode
        )
        == 0
    )
    builder_calls = record["builder_calls"]
    assert isinstance(builder_calls, list) and len(builder_calls) == 1
    assert builder_calls[0]["expected_case"] == "multi_joint"
    assert builder_calls[0]["joint_sequence_mode"] == "simultaneous"
    assert record["built"] == 1


def test_multi_joint_default_mode_is_sequential() -> None:
    """07 缺省执行语义为 sequential（不得静默变成同步）。"""
    args = _motion_args(_SCRIPT_07)
    assert args.mode == "sequential"


def test_existing_motion_scripts_do_not_pass_sequence_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """01–05 既有调用点行为不变：不传 joint_sequence_mode（默认 None）。"""
    record = _patch_attempt_runner(monkeypatch, tmp_path)
    args = _motion_args(
        _SCRIPT_03,
        "--enable-motion",
        "--yes",
        "--output-root",
        str(tmp_path / "outputs"),
    )
    assert _common.run_acceptance_attempt(case="hold", args=args) == 0
    builder_calls = record["builder_calls"]
    assert isinstance(builder_calls, list)
    assert builder_calls[0].get("joint_sequence_mode") is None


def test_multi_joint_invalid_mode_is_usage_error_without_connection() -> None:
    """``--mode`` 非法值由 argparse 以退出码 2 拒绝，且发生在构造驱动之前。"""
    result = subprocess.run(
        [
            sys.executable,
            str(_TOOL_DIR / "07_multi_joint.py"),
            "--robot-config",
            "robot.yaml",
            "--hardware-config",
            "hardware.yaml",
            "--template",
            "template.yaml",
            "--slot-policies",
            "slots.yaml",
            "--mode",
            "bogus",
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        timeout=180,
        check=False,
    )
    assert result.returncode == _common.EXIT_USAGE
    assert "invalid choice" in result.stderr
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# summarize_attempts.py 只读汇总：全部列出、不筛选、关系判定与退出码
# ---------------------------------------------------------------------------


_DEFAULT_EVENTS_TOTAL = 5
_DEFAULT_PAYLOADS_TOTAL = 3


def _default_sdk_observation(
    events_total: int, payloads_total: int
) -> dict[str, object]:
    """构造真实 SDK 事件链的自洽观测块（仅用于测试汇总分类，不是实机证据）。"""
    return {
        "evidence_available": True,
        "events_total": events_total,
        "payloads_total": payloads_total,
        "observer_error_count": 0,
        "events_by_api": {"publisher_write": payloads_total},
    }


def _default_sdk_evidence(
    events_total: int, payloads_total: int
) -> dict[str, object]:
    """构造与观测块计数一致的 evidence.sdk_events 块（测试专用）。"""
    return {
        "sdk_evidence_available": True,
        "sdk_events": {
            "events_total": events_total,
            "payloads_total": payloads_total,
        },
    }


def _write_attempt_summary(
    root: Path,
    name: str,
    *,
    verdict: str = "pass",
    attempt_id: str | None = None,
    case: str = "single_joint",
    side: str = "left",
    template_sha: str = "t" * 64,
    hardware_sha: str = "h" * 64,
    sdk_version: str = "sdk-offline-v1",
    code_sha: str = "c" * 40,
    reasons: list[str] | None = None,
    observation: dict[str, object] | None = None,
    evidence: dict[str, object] | None = None,
    evidence_kind: str | None = "real_sdk",
    installed_sdk_version: str | None = "0.1.0",
    events_total: int = _DEFAULT_EVENTS_TOTAL,
    payloads_total: int = _DEFAULT_PAYLOADS_TOTAL,
    meta: dict[str, object] | None = None,
    raw_summary: str | None = None,
) -> Path:
    """写入一个最小可解析的 attempt 目录（测试专用；可选 attempt_meta.json）。

    默认写入 ``evidence_kind="real_sdk"`` 且事件/负载计数自洽的真实证据链，便于
    既有“全部 pass 即合格”用例保持原语义；需要覆盖 fake/unclassified 的用例可
    显式传 ``evidence_kind=None``/``"unknown"``/``"fake"``、空 ``observation`` 或
    不一致的 ``evidence``。
    """
    directory = root / name
    directory.mkdir(parents=True)
    summary_path = directory / "r1d_acceptance_summary.json"
    if raw_summary is not None:
        summary_path.write_text(raw_summary, encoding="utf-8")
    else:
        sdk_observation = (
            _default_sdk_observation(events_total, payloads_total)
            if observation is None
            else dict(observation)
        )
        sdk_evidence = (
            _default_sdk_evidence(events_total, payloads_total)
            if evidence is None and observation is None
            else (dict(evidence) if evidence is not None else None)
        )
        provenance: dict[str, object] = {
            "sdk_version": sdk_version,
            "code_sha": code_sha,
            "code_sha_error": None,
            "sdk_observation": sdk_observation,
        }
        if evidence_kind is not None:
            provenance["evidence_kind"] = evidence_kind
        if installed_sdk_version is not None:
            provenance["installed_sdk_version"] = installed_sdk_version
        payload: dict[str, object] = {
            "schema": "r1d_acceptance_v1",
            "verdict": verdict,
            "reasons": list(reasons or []),
            "attempt": {
                "attempt_id": attempt_id or name,
                "case": case,
                "side": side,
                "created_at_utc": "2026-11-26T00:00:00+00:00",
            },
            "config": {
                "source_template_sha256": template_sha,
                "source_hardware_config_sha256": hardware_sha,
                "source_hardware_config_path": "hw.yaml",
            },
            "provenance": provenance,
        }
        if sdk_evidence is not None:
            payload["evidence"] = sdk_evidence
        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if meta is not None:
        (directory / "attempt_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return directory


def test_summarize_pass_attempts_qualified_exit_zero(tmp_path: Path) -> None:
    """全部 pass、配置一致、真实记录：合格关系成立，退出码 0。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _write_attempt_summary(tmp_path, "a2", attempt_id="a2")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=2)

    assert report["exit_code"] == _common.EXIT_PASS
    assert report["qualified"] is True
    assert report["problems"] == []
    assert report["schema"] == "r1d_acceptance_attempts_summary_v1"
    assert len(report["attempts"]) == 2
    summary = report["summary"]
    assert summary["actual_attempts"] == 2
    assert summary["pass_attempts"] == 2
    assert summary["missing_attempts"] == 0
    assert summary["real_attempts"] == 2
    assert summary["fake_attempts"] == 0


def test_summarize_insufficient_attempts_is_reported(tmp_path: Path) -> None:
    """次数不足：计划 3 实际 2 → 显式报告缺失，退出码 1。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _write_attempt_summary(tmp_path, "a2", attempt_id="a2")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=3)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert report["summary"]["missing_attempts"] == 1
    assert any("次数不足" in problem for problem in report["problems"])


def test_summarize_without_expected_attempts_is_not_qualified(tmp_path: Path) -> None:
    """A9：未提供计划次数时，即使全部 attempt 是 pass 的 real 记录也不得合格。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=None)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    summary = report["summary"]
    assert summary["expected_attempts_provided"] is False
    assert summary["planned_attempts"] is None
    assert summary["missing_attempts"] is None
    assert summary["actual_attempts"] == 1
    assert summary["real_attempts"] == 1
    assert any("未提供计划次数" in problem for problem in report["problems"])


def test_summarize_without_expected_attempts_text_reports_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """人读报告：未给 --expected-attempts 时显式给出原因并退出 1。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")

    code = _SUMMARIZE.main(["--output-root", str(tmp_path)])
    captured = capsys.readouterr()

    assert code == _common.EXIT_FAIL
    assert "未提供计划次数" in captured.out
    assert "不合格关系" in captured.out
    assert "a1" in captured.out


def test_summarize_without_expected_attempts_json_reports_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """JSON 报告：未给 --expected-attempts 时 qualified=false 且原因机器可读。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")

    code = _SUMMARIZE.main(["--output-root", str(tmp_path), "--json"])
    captured = capsys.readouterr()

    assert code == _common.EXIT_FAIL
    report = json.loads(captured.out)
    assert report["qualified"] is False
    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["summary"]["expected_attempts_provided"] is False
    assert any("未提供计划次数" in problem for problem in report["problems"])


def test_summarize_provided_expected_attempts_keeps_qualified_semantics(
    tmp_path: Path,
) -> None:
    """给出计划次数且实际足够：既有“合格/无问题”语义不变，字段标记已提供。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_PASS
    assert report["qualified"] is True
    assert report["problems"] == []
    summary = report["summary"]
    assert summary["expected_attempts_provided"] is True
    assert summary["planned_attempts"] == 1
    assert summary["missing_attempts"] == 0


def test_summarize_cli_expected_attempts_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI 语义：给出期望次数且足够 → 0；不足 → 1 并报告次数不足。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")

    enough = _SUMMARIZE.main(
        ["--output-root", str(tmp_path), "--expected-attempts", "1"]
    )
    enough_out = capsys.readouterr()
    assert enough == _common.EXIT_PASS
    assert "未提供计划次数" not in enough_out.out
    assert "全部合格关系成立" in enough_out.out

    insufficient = _SUMMARIZE.main(
        ["--output-root", str(tmp_path), "--expected-attempts", "2"]
    )
    insufficient_out = capsys.readouterr()
    assert insufficient == _common.EXIT_FAIL
    assert "次数不足" in insufficient_out.out


def test_summarize_failure_and_aborted_are_not_filtered(tmp_path: Path) -> None:
    """失败/中止记录必须显式报告，且不得被“最好结果”掩盖。"""
    _write_attempt_summary(tmp_path, "pass-1", attempt_id="pass-1")
    _write_attempt_summary(
        tmp_path,
        "fail-1",
        attempt_id="fail-1",
        verdict="fail",
        reasons=["关节跟踪超限：left_knee_joint RMS 0.2 rad > 阈值 0.05 rad"],
    )
    _write_attempt_summary(
        tmp_path, "aborted-1", attempt_id="aborted-1", verdict="aborted"
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=None)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    # 不筛选：三个 attempt 全部列出，一 pass 一 fail 一 aborted 分别计数。
    assert len(report["attempts"]) == 3
    assert report["summary"]["pass_attempts"] == 1
    assert report["summary"]["fail_attempts"] == 1
    assert report["summary"]["aborted_attempts"] == 1
    problems = "；".join(report["problems"])
    assert "存在失败/中止记录" in problems
    assert "fail-1" in problems
    assert "aborted-1" in problems
    assert any("关节跟踪超限" in problem for problem in report["problems"])


def test_summarize_duplicate_attempt_id_is_reported(tmp_path: Path) -> None:
    """重复 attempt id 必须报告（目录名唯一不等于 id 唯一）。"""
    _write_attempt_summary(tmp_path, "dir-a", attempt_id="dup-id")
    _write_attempt_summary(tmp_path, "dir-b", attempt_id="dup-id")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=None)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["summary"]["duplicate_attempt_ids"] == ["dup-id"]
    assert any("重复 attempt id" in problem for problem in report["problems"])


def test_summarize_mixed_configuration_and_side_are_reported(tmp_path: Path) -> None:
    """混合模板/硬件哈希、混合机体 side、混合 SDK/code_sha 都必须显式报告。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _write_attempt_summary(
        tmp_path,
        "a2",
        attempt_id="a2",
        side="right",
        template_sha="u" * 64,
        hardware_sha="k" * 64,
        sdk_version="sdk-offline-v2",
        code_sha="d" * 40,
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=None)

    assert report["exit_code"] == _common.EXIT_FAIL
    problems = "；".join(report["problems"])
    assert "混合机体 side" in problems
    assert "混合模板 sha256" in problems
    assert "混合硬件配置 sha256" in problems
    assert "混合 SDK 版本" in problems
    assert "混合 code_sha" in problems
    assert report["summary"]["sides"] == ["left", "right"]


def test_summarize_fake_records_are_marked_not_promoted(tmp_path: Path) -> None:
    """fake 与真实混用、或全部 fake，都不得聚合为实机通过（退出码 1）。"""
    _write_attempt_summary(tmp_path, "real-1", attempt_id="real-1")
    _write_attempt_summary(
        tmp_path, "fake-1", attempt_id="fake-1", meta={"fake": True}
    )

    mixed = _SUMMARIZE.build_report([tmp_path], expected_attempts=None)
    assert mixed["exit_code"] == _common.EXIT_FAIL
    assert mixed["summary"]["fake_attempts"] == 1
    assert mixed["summary"]["real_attempts"] == 1
    assert any("混用" in problem for problem in mixed["problems"])
    fake_record = next(
        record for record in mixed["attempts"] if record["directory"] == "fake-1"
    )
    assert fake_record["fake"] is True
    assert fake_record["fake_sources"] == ["attempt_meta.json:fake"]

    all_fake_root = tmp_path / "all-fake"
    all_fake_root.mkdir()
    _write_attempt_summary(
        all_fake_root,
        "fake-2",
        attempt_id="fake-2",
        observation={"environment": "fake-transport"},
    )
    all_fake = _SUMMARIZE.build_report([all_fake_root], expected_attempts=None)
    assert all_fake["exit_code"] == _common.EXIT_FAIL
    assert any("全部 attempt 均标记为 fake/离线" in problem for problem in all_fake["problems"])
    assert all_fake["attempts"][0]["fake_sources"] == [
        "provenance.sdk_observation:environment=fake-transport"
    ]


def test_summarize_invalid_attempt_is_reported_not_skipped(tmp_path: Path) -> None:
    """无法解析的 attempt 目录必须显式计为无效，而不是静默跳过。"""
    _write_attempt_summary(tmp_path, "good-1", attempt_id="good-1")
    _write_attempt_summary(tmp_path, "broken-1", raw_summary="{not-json")
    (tmp_path / "empty-1").mkdir()

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=None)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["summary"]["invalid_attempts"] == 1
    assert any("无效 attempt" in problem for problem in report["problems"])
    # empty-1 没有 summary，不算 attempt（缺失由实际计数体现，不被静默计为通过）。
    assert report["summary"]["actual_attempts"] == 2


def test_summarize_root_can_be_attempt_itself(tmp_path: Path) -> None:
    """--output-root 可直接指向单个 attempt 目录（含根本身）。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    report = _SUMMARIZE.build_report([tmp_path / "a1"], expected_attempts=1)
    assert report["exit_code"] == _common.EXIT_PASS
    assert report["summary"]["actual_attempts"] == 1


def test_summarize_missing_root_is_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """汇总根不存在属参数错误：退出码 2，且不输出报告。"""
    code = _SUMMARIZE.main(["--output-root", str(tmp_path / "missing")])
    captured = capsys.readouterr()
    assert code == _common.EXIT_USAGE
    assert "[用法错误]" in captured.err
    assert "R1D 分级验收 attempt 只读汇总" not in captured.out


def test_summarize_expected_attempts_must_be_positive(
    tmp_path: Path,
) -> None:
    """--expected-attempts < 1 属参数错误（argparse 退出码 2）。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    with pytest.raises(SystemExit) as excinfo:
        _SUMMARIZE.main(["--output-root", str(tmp_path), "--expected-attempts", "0"])
    assert excinfo.value.code == _common.EXIT_USAGE


def test_summarize_json_output_is_machine_readable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--json`` 输出机器可读报告，退出码与报告 exit_code 一致。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _write_attempt_summary(tmp_path, "a2", attempt_id="a2")

    code = _SUMMARIZE.main(
        [
            "--output-root",
            str(tmp_path),
            "--output-root",
            str(tmp_path),
            "--expected-attempts",
            "2",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == _common.EXIT_PASS
    report = json.loads(captured.out)
    assert report["schema"] == "r1d_acceptance_attempts_summary_v1"
    assert report["qualified"] is True
    assert report["roots"] == [str(tmp_path)]
    assert len(report["attempts"]) == 2
    assert "不筛选最好结果" in report["note"]


def test_summarize_human_report_lists_every_attempt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """人读报告逐条列出所有 attempt（含失败与 fake 标记）。"""
    _write_attempt_summary(tmp_path, "ok-1", attempt_id="ok-1")
    _write_attempt_summary(
        tmp_path, "bad-1", attempt_id="bad-1", verdict="fail", reasons=["x"]
    )
    _write_attempt_summary(
        tmp_path, "fake-1", attempt_id="fake-1", meta={"offline": True}
    )

    code = _SUMMARIZE.main(["--output-root", str(tmp_path)])
    captured = capsys.readouterr()

    assert code == _common.EXIT_FAIL
    assert "ok-1" in captured.out
    assert "bad-1" in captured.out
    assert "fake-1" in captured.out
    assert "原因: x" in captured.out
    assert "fake 来源: attempt_meta.json:offline" in captured.out
    assert "不合格关系" in captured.out


# ---------------------------------------------------------------------------
# B1：fake/real 分离（三态 real/fake/unclassified；缺失证据不得算实机合格）
# ---------------------------------------------------------------------------


def test_summarize_real_sdk_with_evidence_classifies_real(tmp_path: Path) -> None:
    """evidence_kind=real_sdk 且事件/负载计数自洽 → 分类 real，可合格。"""
    _write_attempt_summary(tmp_path, "real-1", attempt_id="real-1")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_PASS
    assert report["qualified"] is True
    assert report["problems"] == []
    record = report["attempts"][0]
    assert record["classification"] == "real"
    assert record["evidence_kind"] == "real_sdk"
    assert record["classification_reason"] is None
    assert report["summary"]["real_attempts"] == 1
    assert report["summary"]["fake_attempts"] == 0
    assert report["summary"]["unclassified_attempts"] == 0


def test_summarize_fake_evidence_kind_is_not_qualified(tmp_path: Path) -> None:
    """evidence_kind=fake → fake 分类，阻止合格并给出中文说明。"""
    _write_attempt_summary(
        tmp_path, "fake-1", attempt_id="fake-1", evidence_kind="fake"
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert report["summary"]["fake_attempts"] == 1
    assert report["summary"]["real_attempts"] == 0
    record = report["attempts"][0]
    assert record["classification"] == "fake"
    assert record["evidence_kind"] == "fake"
    problems = "；".join(report["problems"])
    assert "fake/离线 attempt 不得算实机合格" in problems
    assert "全部 attempt 均标记为 fake/离线" in problems


def test_summarize_missing_evidence_kind_is_unclassified(tmp_path: Path) -> None:
    """缺失 provenance.evidence_kind（旧 summary）按 unknown 处理 → unclassified。"""
    _write_attempt_summary(
        tmp_path,
        "legacy-1",
        attempt_id="legacy-1",
        evidence_kind=None,
        observation={},
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert report["summary"]["unclassified_attempts"] == 1
    assert report["summary"]["real_attempts"] == 0
    record = report["attempts"][0]
    assert record["classification"] == "unclassified"
    assert record["evidence_kind"] == "unknown"
    problems = "；".join(report["problems"])
    assert "unclassified" in problems
    assert "缺少 provenance.evidence_kind" in problems


def test_summarize_unknown_evidence_kind_is_unclassified(tmp_path: Path) -> None:
    """evidence_kind=unknown（未声明真实传输）→ unclassified，不得当 real。"""
    _write_attempt_summary(
        tmp_path,
        "unknown-1",
        attempt_id="unknown-1",
        evidence_kind="unknown",
        observation={},
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert report["summary"]["unclassified_attempts"] == 1
    record = report["attempts"][0]
    assert record["classification"] == "unclassified"
    assert record["classification_reason"] is not None
    assert "evidence_kind=unknown" in record["classification_reason"]
    assert any(
        "无法证认为真实 SDK" in problem for problem in report["problems"]
    )


def test_summarize_real_sdk_without_sdk_evidence_is_unclassified(
    tmp_path: Path,
) -> None:
    """evidence_kind=real_sdk 但 SDK 证据不可用 → unclassified（不得当 real）。"""
    _write_attempt_summary(
        tmp_path,
        "no-evidence-1",
        attempt_id="no-evidence-1",
        evidence_kind="real_sdk",
        observation={},
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["summary"]["unclassified_attempts"] == 1
    record = report["attempts"][0]
    assert record["classification"] == "unclassified"
    assert "SDK 证据不足" in str(record["classification_reason"])
    assert "缺少 SDK 证据可用标记" in str(record["classification_reason"])


def test_summarize_real_sdk_without_installed_version_is_unclassified(
    tmp_path: Path,
) -> None:
    """evidence_kind=real_sdk 但缺已安装 SDK 版本证据 → unclassified（A4）。"""
    _write_attempt_summary(
        tmp_path,
        "no-installed-1",
        attempt_id="no-installed-1",
        evidence_kind="real_sdk",
        installed_sdk_version=None,
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["qualified"] is False
    assert report["exit_code"] != _common.EXIT_PASS
    record = report["attempts"][0]
    assert record["classification"] == "unclassified"
    assert "installed_sdk_version" in record["classification_reason"]
    assert any(
        "installed_sdk_version" in problem for problem in report["problems"]
    ), report["problems"]


def test_summarize_inconsistent_sdk_evidence_is_unclassified(
    tmp_path: Path,
) -> None:
    """evidence_kind=real_sdk 但两处事件计数不一致 → unclassified。"""
    _write_attempt_summary(
        tmp_path,
        "mismatch-1",
        attempt_id="mismatch-1",
        evidence={"sdk_evidence_available": True, "sdk_events": {"events_total": 4}},
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["summary"]["unclassified_attempts"] == 1
    reason = str(report["attempts"][0]["classification_reason"])
    assert "events_total" in reason
    assert "不一致" in reason


def test_summarize_fake_and_real_mixed_blocks_qualified(tmp_path: Path) -> None:
    """fake 与 real 混用：real 计数保留，但混用阻止合格。"""
    _write_attempt_summary(tmp_path, "real-1", attempt_id="real-1")
    _write_attempt_summary(
        tmp_path, "fake-1", attempt_id="fake-1", evidence_kind="fake"
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=2)

    assert report["qualified"] is False
    assert report["summary"]["real_attempts"] == 1
    assert report["summary"]["fake_attempts"] == 1
    assert any("混用" in problem for problem in report["problems"])


# ---------------------------------------------------------------------------
# M7：模板/硬件哈希按 case 分组（跨 case 混合不再判为不合格）
# ---------------------------------------------------------------------------


def test_summarize_cross_case_templates_do_not_block_qualification(
    tmp_path: Path,
) -> None:
    """不同 case 使用不同模板/硬件 sha（02–07 正常场景）仍可合格。"""
    _write_attempt_summary(
        tmp_path,
        "hold-1",
        attempt_id="hold-1",
        case="hold",
        template_sha="t" * 64,
        hardware_sha="h" * 64,
    )
    _write_attempt_summary(
        tmp_path,
        "point-1",
        attempt_id="point-1",
        case="point_to_point",
        template_sha="u" * 64,
        hardware_sha="k" * 64,
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=2)

    assert report["exit_code"] == _common.EXIT_PASS
    assert report["qualified"] is True
    assert report["problems"] == []
    cases = report["summary"]["cases"]
    assert cases["hold"]["template_sha"] == ["t" * 64]
    assert cases["point_to_point"]["template_sha"] == ["u" * 64]
    assert cases["hold"]["hardware_sha"] == ["h" * 64]
    assert cases["point_to_point"]["hardware_sha"] == ["k" * 64]
    assert cases["hold"]["attempts"] == 1
    assert cases["hold"]["verdicts"] == ["pass"]


def test_summarize_same_case_mixed_templates_are_reported(tmp_path: Path) -> None:
    """同一 case 内不同模板 sha 仍算混合，阻止合格（退出码 1）。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1", case="hold")
    _write_attempt_summary(
        tmp_path,
        "a2",
        attempt_id="a2",
        case="hold",
        template_sha="u" * 64,
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=2)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert any("同一 case 内混合模板 sha256" in problem for problem in report["problems"])
    # 跨 case 允许，但同一 case 不允许：cases 中该 case 列出两个模板 sha。
    assert report["summary"]["cases"]["hold"]["template_sha"] == [
        "t" * 64,
        "u" * 64,
    ]


# ---------------------------------------------------------------------------
# C1-R01：未完成/中断 attempt（有原始产物但无 summary）不得漏报
# ---------------------------------------------------------------------------


def _write_raw_artifact(
    directory: Path, name: str = "diagnostic_send_log.csv"
) -> Path:
    """写入一个白名单原始产物（测试用：模拟写 summary 之前已落盘的证据）。"""
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / name
    artifact.write_text("step,accepted_at\n0,1000.0\n", encoding="utf-8")
    return artifact


def test_summarize_incomplete_attempt_blocks_qualification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """C1-R01：完整 pass + 中断（仅 send 日志）→ invalid≥1、qualified=false、文本列出。"""
    _write_attempt_summary(tmp_path, "completed-1", attempt_id="completed-1")
    _write_raw_artifact(tmp_path / "interrupted-1", "diagnostic_send_log.csv")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    summary = report["summary"]
    assert summary["actual_attempts"] == 2
    assert summary["invalid_attempts"] >= 1
    assert summary["incomplete_attempts"] == 1
    assert summary["real_attempts"] == 1
    assert any("interrupted-1" in problem for problem in report["problems"])
    records = {record["directory"]: record for record in report["attempts"]}
    interrupted = records["interrupted-1"]
    assert interrupted["invalid"] is True
    assert interrupted["incomplete"] is True
    assert interrupted["classification"] == "unclassified"
    assert "diagnostic_send_log.csv" in str(interrupted["invalid_reason"])
    assert interrupted["observed_artifacts"] == ["diagnostic_send_log.csv"]

    code = _SUMMARIZE.main(
        ["--output-root", str(tmp_path), "--expected-attempts", "1"]
    )
    captured = capsys.readouterr()
    assert code == _common.EXIT_FAIL
    assert "interrupted-1" in captured.out
    assert "未完成" in captured.out
    assert "diagnostic_send_log.csv" in captured.out


def test_summarize_raw_only_attempt_is_incomplete(tmp_path: Path) -> None:
    """C1-R01：仅有 diagnostic_raw.npz、无 summary 的目录计为未完成。"""
    _write_raw_artifact(tmp_path / "raw-1", "diagnostic_raw.npz")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert report["summary"]["invalid_attempts"] == 1
    assert report["summary"]["incomplete_attempts"] == 1
    assert any("raw-1" in problem for problem in report["problems"])


def test_summarize_root_with_only_raw_artifact_is_incomplete(
    tmp_path: Path,
) -> None:
    """C1-R01：--output-root 直接指向仅有原始产物的目录也识别为未完成。"""
    root = tmp_path / "attempt"
    _write_raw_artifact(root, "diagnostic_samples.csv")

    report = _SUMMARIZE.build_report([root], expected_attempts=1)

    assert report["qualified"] is False
    assert report["summary"]["incomplete_attempts"] == 1
    assert report["attempts"][0]["directory"] == "attempt"


def test_summarize_unrelated_subdirectories_are_not_attempts(
    tmp_path: Path,
) -> None:
    """C1-R01：无 summary 且无白名单产物的无关/空子目录不计为 attempt。"""
    _write_attempt_summary(tmp_path, "completed-1", attempt_id="completed-1")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "unrelated.txt").write_text("x", encoding="utf-8")
    (tmp_path / "empty").mkdir()

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_PASS
    assert report["qualified"] is True
    assert report["summary"]["actual_attempts"] == 1
    assert report["summary"]["invalid_attempts"] == 0
    assert report["summary"]["incomplete_attempts"] == 0
    assert report["problems"] == []


def test_summarize_all_complete_attempts_still_qualify(tmp_path: Path) -> None:
    """C1-R01 回归 (d)：全部完整成功且次数满足时仍合格（不误杀）。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _write_attempt_summary(tmp_path, "a2", attempt_id="a2")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=2)

    assert report["exit_code"] == _common.EXIT_PASS
    assert report["qualified"] is True
    assert report["summary"]["incomplete_attempts"] == 0
    assert report["problems"] == []


# ---------------------------------------------------------------------------
# C1-R02：缺必要来源身份的摘要不得 real/qualified
# ---------------------------------------------------------------------------


def _rewrite_summary(
    directory: Path,
    *,
    remove: Iterable[str] = (),
    set_values: dict[str, object] | None = None,
) -> None:
    """按点路径删除/覆盖 attempt summary 字段（测试用：模拟来源身份缺失）。"""
    summary_path = directory / "r1d_acceptance_summary.json"
    payload: dict[str, object] = json.loads(
        summary_path.read_text(encoding="utf-8")
    )
    for path in remove:
        parts = path.split(".")
        node: dict[str, object] | None = payload
        for part in parts[:-1]:
            child = node.get(part) if node is not None else None
            node = child if isinstance(child, dict) else None
        if node is not None:
            node.pop(parts[-1], None)
    for path, value in (set_values or {}).items():
        parts = path.split(".")
        node = payload
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = value
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("remove_paths", "expected_problem"),
    [
        (("config",), "缺少 config.source_template_sha256"),
        (("config",), "缺少 config.source_hardware_config_sha256"),
        (("attempt.case",), "缺少 attempt.case"),
        (("attempt.side",), "缺少 attempt.side"),
        (("provenance.code_sha",), "缺少 provenance.code_sha"),
        (("provenance.sdk_version",), "缺少 provenance.sdk_version"),
        (("provenance.evidence_kind",), "缺少 provenance.evidence_kind"),
    ],
)
def test_summarize_missing_required_identity_is_invalid(
    tmp_path: Path,
    remove_paths: tuple[str, ...],
    expected_problem: str,
) -> None:
    """C1-R02：删除任一必要来源身份 → invalid、不得 real/合格，并点名缺失字段。"""
    directory = _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _rewrite_summary(directory, remove=remove_paths)

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert report["summary"]["invalid_attempts"] == 1
    assert report["summary"]["real_attempts"] == 0
    record = report["attempts"][0]
    assert record["invalid"] is True
    assert record["classification"] == "unclassified"
    assert any(expected_problem in problem for problem in report["problems"])
    assert expected_problem in str(record["invalid_reason"])


def test_summarize_missing_code_sha_with_error_is_invalid(tmp_path: Path) -> None:
    """C1-R02：只有 code_sha_error、没有 code_sha → 仍无法归属代码树。"""
    directory = _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _rewrite_summary(
        directory,
        remove=("provenance.code_sha",),
        set_values={"provenance.code_sha_error": "git commit 不可用（测试）"},
    )

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_FAIL
    assert report["qualified"] is False
    assert report["summary"]["invalid_attempts"] == 1
    assert any(
        "缺少 provenance.code_sha" in problem for problem in report["problems"]
    )


@pytest.mark.parametrize(
    ("field", "value", "expected_problem"),
    [
        ("attempt.case", "unimplemented_case", "attempt.case 非法"),
        ("attempt.side", "center", "attempt.side 非法"),
        ("provenance.evidence_kind", "hardware", "provenance.evidence_kind 非法"),
    ],
)
def test_summarize_illegal_required_identity_value_is_invalid(
    tmp_path: Path, field: str, value: str, expected_problem: str
) -> None:
    """C1-R02：必要来源身份取值非法（未知 case/side、非三态 evidence_kind）→ invalid。"""
    directory = _write_attempt_summary(tmp_path, "a1", attempt_id="a1")
    _rewrite_summary(directory, set_values={field: value})

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["qualified"] is False
    assert report["summary"]["invalid_attempts"] == 1
    assert report["summary"]["real_attempts"] == 0
    assert any(expected_problem in problem for problem in report["problems"])


@pytest.mark.parametrize("case", ("read_only", "multi_joint"))
def test_summarize_missing_config_is_invalid_for_any_case(
    tmp_path: Path, case: str
) -> None:
    """C1-R02：read_only 等其它 case 同样要求冻结配置身份，缺 config 即 invalid。"""
    directory = _write_attempt_summary(
        tmp_path, "a1", attempt_id="a1", case=case
    )
    _rewrite_summary(directory, remove=("config",))

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["qualified"] is False
    assert report["summary"]["invalid_attempts"] == 1
    assert any(
        "缺少 config.source_template_sha256" in problem
        for problem in report["problems"]
    )


def test_summarize_complete_identity_still_qualifies(tmp_path: Path) -> None:
    """C1-R02 回归：必要来源身份完整时仍 real 且合格（不误杀合法记录）。"""
    _write_attempt_summary(tmp_path, "a1", attempt_id="a1")

    report = _SUMMARIZE.build_report([tmp_path], expected_attempts=1)

    assert report["exit_code"] == _common.EXIT_PASS
    assert report["qualified"] is True
    record = report["attempts"][0]
    assert record["classification"] == "real"
    assert record["invalid"] is False
    assert record["incomplete"] is False
    assert report["summary"]["real_attempts"] == 1
