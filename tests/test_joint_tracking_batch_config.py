"""J2b S3 验收：批量实验配置默认值/优先级/重建（A5）与批量 CLI 最小 fake 运行。

本文件只写测试，不修改实现。A5 用例直接调用 ``src/joint_test/batch_config.load_batch_config``，
覆盖「默认 < YAML < 显式 CLI 覆盖」优先级、None 不覆盖文件值、未知键拒绝、仅 sim/fake、
J2a 默认分析配置叠加、缺失 YAML 回退默认值，以及「有效计划 → create_run → config.json →
再喂回 create_run」的可重建性。批量 CLI 用例只使用 ``--backend fake`` 与 ``tmp_path``，
不写仓库 ``results/``、不写 ``experiment_data/``、不跑真机。

S2 切片（batch_config 模块与批量 CLI 脚本）尚未落地时，本文件按模块是否可导入动态跳过，
并保留完整测试体；落地后同一测试体直接生效（不做实现复刻）。

覆盖映射：
- ``test_defaults_without_yaml``：A5（默认值）
- ``test_yaml_overrides_defaults``：A5（YAML 优先于默认）
- ``test_explicit_overrides_beat_yaml``：A5（显式覆盖优先于 YAML）
- ``test_none_override_does_not_replace_file_value``：A5（None/缺省不覆盖）
- ``test_unknown_keys_rejected``：A5（未知键 ValueError）
- ``test_real_backend_rejected``：A5（仅 sim/fake）
- ``test_analysis_config_default_and_custom_fields``：A5（J2a 默认与自定义字段）
- ``test_missing_yaml_path_raises_file_not_found``：A5（显式缺失路径报错；``path=None`` 才算缺失并用默认）
- ``test_config_json_plan_can_be_rebuilt``：A5（有效计划可重建）
- ``test_batch_cli_minimal_fake_run``：A5（批量 CLI 最小 fake 单关节单频点）

review1 独立验收（R4/R5/R7，只写测试，不修改实现）：
- ``test_r4_non_monotonic_frequencies_batch_completes``：R4（重复/逆序频点完成不误报 failed）
- ``test_r4_non_monotonic_cutoff_estimate_is_explicit``：R4（非严格递增显式状态/文本，J2a 严格函数不放宽）
- ``test_r4_non_monotonic_with_png_registers_each_sweep_bode``：R4+R7（PNG 开关下每 sweep bode 登记）
- ``test_r5_old_entry_parses_real_argv_and_matches_formal_cli``：R5（旧入口真实子进程解析 argv，配置/计划/布局与正式 CLI 一致）
- ``test_r5_old_entry_help_does_not_run_experiment``：R5（--help 只显示帮助不执行实验）
- ``test_r5_old_entry_rejects_unknown_argument``：R5（未知参数非零且不建运行目录）
- ``test_r7_missing_sweep_bode_cannot_complete``：R7（缺第 1/第 2 个 sweep bode 不能 completed）
- ``test_r7_all_sweep_bode_registered_completes``：R7（全部登记可 completed，config.json 保留 required_artifacts）

review2 独立验收（R5 剩余项，只写测试，不修改实现）：
- ``test_r5_yaml_only_old_and_new_entries_agree``：R5（旧/新入口仅 --experiment-config 时真实解析 YAML，
  config.json 的 plan/analysis/输出开关/来源路径一致且 overrides 为空，运行落在 YAML output_root）
- ``test_r5_yaml_with_explicit_overrides_old_and_new_entries_agree``：R5（文件 + 显式覆盖：CLI 优先、
  其余文件值保留、overrides 仅含显式键、旧新一致）
- ``test_r5_invalid_yaml_config_rejected_by_both_entries``：R5（未知键/real backend 的 YAML 两个入口均非零、不建运行目录）
- ``test_r5_load_batch_config_defaults_layer_priority``：R5（defaults < 文件 < 显式覆盖三层优先级，defaults 层生效但不进来源记录）
- ``test_r5_load_batch_config_defaults_none_and_errors``：R5（defaults 的 None 跳过、未知键 ValueError、
  缺失 YAML 仍 FileNotFoundError、explicit_overrides/overrides 不混入 defaults）
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.joint_test.artifacts import (
    CONFIG_FILE_NAME,
    MANIFEST_FILE_NAME,
    build_point_plan_entry,
    create_run,
)
from src.joint_test.parameters import build_sweep_plan
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    SweepResult,
    WaveformType,
)
from src.robot.constants import DT, INIT_Q

WORKTREE_ROOT: Path = Path(__file__).resolve().parents[1]
BATCH_CLI_SCRIPT: Path = WORKTREE_ROOT / "scripts" / "exp" / "run_rm65_joint_bandwidth.py"
OLD_CLI_SCRIPT: Path = (
    WORKTREE_ROOT / "scripts" / "exp" / "run_exp17_joint_bandwidth.py"
)
DEFAULT_EXPERIMENT_CONFIG: Path = (
    WORKTREE_ROOT / "configs" / "experiments" / "rm65_joint_bandwidth.yaml"
)
# 最小合法 PNG 头（仅用于让 register_artifact 的相对文件存在，不做图像校验）
_PNG_BYTES: bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

# 默认输出根（s0-contract §4 冻结默认值）
DEFAULT_OUTPUT_ROOT: Path = Path("results/rm65_joint_bandwidth")
DEFAULT_FREQUENCIES_HZ: list[float] = [0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
DEFAULT_JOINTS: list[int] = [0, 1, 2, 3, 4, 5]

# S2 交付物是否就绪（模块级动态检测：缺模块时整组 skip，但测试体保留）
BATCH_READY: bool = (
    importlib.util.find_spec("src.joint_test.batch_config") is not None
)
NEEDS_BATCH: Any = pytest.mark.skipif(
    not BATCH_READY,
    reason="S2 batch_config 模块尚未就绪（src/joint_test/batch_config.py 缺失）",
)
BATCH_CLI_READY: bool = BATCH_READY and BATCH_CLI_SCRIPT.is_file()
NEEDS_BATCH_CLI: Any = pytest.mark.skipif(
    not BATCH_CLI_READY,
    reason="S2 批量 CLI 或 batch_config 尚未就绪",
)


# ── 测试工具 ──


def _load_batch_config(
    path: Path | None,
    overrides: Mapping[str, Any] | None = None,
    *,
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """调用 S2 合同冻结入口 load_batch_config(path, overrides, *, defaults)。

    ``overrides`` 只包含调用方显式项；``defaults`` 是可选兜底默认层，二者
    都不在测试侧复制实现逻辑。
    """
    from src.joint_test.batch_config import load_batch_config

    if defaults is None:
        return load_batch_config(path, dict(overrides or {}))
    return load_batch_config(
        path,
        dict(overrides or {}),
        defaults=dict(defaults),
    )


def _pick(config: Mapping[str, Any], *names: str) -> Any:
    """按候选键名读取返回值字段；合同未冻结别名时给出明确失败信息。"""
    for name in names:
        if name in config:
            return config[name]
    raise AssertionError(
        f"batch 配置返回值缺少键，候选 {list(names)}，实际键 {sorted(config)}"
    )


def _backend_name(config: Mapping[str, Any]) -> str:
    """把后端字段归一化为小写字符串（兼容 str / BackendType）。"""
    value = _pick(config, "backend")
    enum_value = getattr(value, "value", value)
    return str(enum_value)


def _joints(config: Mapping[str, Any]) -> list[int]:
    """返回关节列表（int）。"""
    value = _pick(config, "joints")
    assert not isinstance(value, (str, bytes)), f"joints 不能是字符串: {value!r}"
    return [int(item) for item in value]


def _frequencies(config: Mapping[str, Any]) -> list[float]:
    """返回频率列表（float）。"""
    value = _pick(config, "frequencies_hz", "frequencies")
    assert not isinstance(value, (str, bytes)), f"频率列表不能是字符串: {value!r}"
    return [float(item) for item in value]


def _analysis_config(config: Mapping[str, Any]) -> AnalysisConfig:
    """返回已解析的 J2a AnalysisConfig 对象。"""
    value = _pick(config, "analysis_config", "analysis")
    assert isinstance(value, AnalysisConfig), (
        f"返回值 analysis_config 必须是 AnalysisConfig，实际 {type(value)!r}"
    )
    return value


def _output_root(config: Mapping[str, Any]) -> Path:
    """返回输出根路径。"""
    return Path(_pick(config, "output_root", "output_dir"))


def _config_path(config: Mapping[str, Any]) -> Path | None:
    """返回实验配置文件路径（缺失时为 None）。"""
    value = _pick(config, "experiment_config_path", "config_path")
    return None if value is None else Path(value)


def _float_value(config: Mapping[str, Any], *names: str) -> float:
    """读取浮点字段。"""
    return float(_pick(config, *names))


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> Path:
    """写临时批量实验 YAML 配置。"""
    path.write_text(
        yaml.safe_dump(dict(payload), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _cli_environment() -> dict[str, str]:
    """构造 CLI 子进程环境：强制无头 matplotlib 后端。"""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env.setdefault("MUJOCO_GL", "egl")
    return env


def _run_batch_cli(
    args: Sequence[str],
    *,
    timeout_s: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    """运行真实批量 CLI 子进程（cwd 固定为工作树根）。"""
    return subprocess.run(
        [sys.executable, str(BATCH_CLI_SCRIPT), *args],
        cwd=str(WORKTREE_ROOT),
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def _manifest_run_dirs(output_root: Path) -> list[Path]:
    """枚举输出根下所有运行目录（以是否含 manifest.json 判定）。"""
    if not output_root.is_dir():
        return []
    return sorted({path.parent for path in output_root.rglob(MANIFEST_FILE_NAME)})


def _single_run_dir(output_root: Path) -> Path:
    """断言输出根下恰好一个运行目录并返回。"""
    run_dirs = _manifest_run_dirs(output_root)
    assert len(run_dirs) == 1, (
        f"期望输出根下恰好 1 个运行目录，实际 {len(run_dirs)} 个："
        f"{[str(path) for path in run_dirs]}"
    )
    return run_dirs[0]


def _load_json(path: Path) -> Any:
    """读取严格 JSON 文件。"""
    assert path.is_file(), f"JSON 文件不存在: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# ── A5：默认值 / 优先级 / 校验 ──


@NEEDS_BATCH
def test_defaults_without_yaml() -> None:
    """A5：无 YAML、无显式覆盖时返回 s0-contract §4 冻结默认值。"""
    config = _load_batch_config(None, {})
    assert _backend_name(config) == "sim"
    assert _joints(config) == DEFAULT_JOINTS
    assert _frequencies(config) == pytest.approx(DEFAULT_FREQUENCIES_HZ)
    assert _float_value(config, "amplitude_rad", "amplitude") == pytest.approx(0.1)
    assert _float_value(config, "duration_s", "duration") == pytest.approx(3.0)
    assert _float_value(config, "dt") == pytest.approx(DT)
    assert _float_value(config, "speed_ratio", "speed") == pytest.approx(1.0)
    assert bool(_pick(config, "save_npz")) is True
    assert bool(_pick(config, "save_csv")) is False
    assert bool(_pick(config, "save_png")) is True
    assert _output_root(config) == DEFAULT_OUTPUT_ROOT
    assert _config_path(config) is None
    # 空 analysis_config 等价于 J2a 默认（唯一默认值来源是 YAML）
    assert _analysis_config(config) == AnalysisConfig.from_yaml()


@NEEDS_BATCH
def test_yaml_overrides_defaults(tmp_path: Path) -> None:
    """A5：YAML 显式值优先于默认值，未写的键继续用默认值。"""
    yaml_path = _write_yaml(tmp_path / "batch.yaml", {
        "backend": "fake",
        "joints": [1, 2],
        "frequencies_hz": [0.5, 1.5],
        "amplitude_rad": 0.2,
        "duration_s": 1.0,
        "dt": 0.01,
        "speed_ratio": 0.5,
        "save_npz": False,
        "save_csv": True,
        "save_png": False,
        "output_root": "results/custom_batch",
        "analysis_config": {"sine_min_cycles": 4.0},
    })
    config = _load_batch_config(yaml_path, {})
    assert _backend_name(config) == "fake"
    assert _joints(config) == [1, 2]
    assert _frequencies(config) == pytest.approx([0.5, 1.5])
    assert _float_value(config, "amplitude_rad", "amplitude") == pytest.approx(0.2)
    assert _float_value(config, "duration_s", "duration") == pytest.approx(1.0)
    assert _float_value(config, "dt") == pytest.approx(0.01)
    assert _float_value(config, "speed_ratio", "speed") == pytest.approx(0.5)
    assert bool(_pick(config, "save_npz")) is False
    assert bool(_pick(config, "save_csv")) is True
    assert bool(_pick(config, "save_png")) is False
    assert _output_root(config) == Path("results/custom_batch")
    resolved_config_path = _config_path(config)
    assert resolved_config_path is not None
    assert resolved_config_path.resolve() == yaml_path.resolve()
    # 只覆盖 YAML 显式给出的分析字段，其余字段保持 J2a 默认
    analysis = _analysis_config(config)
    default_analysis = AnalysisConfig.from_yaml()
    assert analysis.sine_min_cycles == pytest.approx(4.0)
    assert analysis.sine_min_samples == default_analysis.sine_min_samples
    assert analysis.time_atol_s == pytest.approx(default_analysis.time_atol_s)


@NEEDS_BATCH
def test_explicit_overrides_beat_yaml(tmp_path: Path) -> None:
    """A5：显式覆盖优先于 YAML，未覆盖的 YAML 值保持不变。"""
    yaml_path = _write_yaml(tmp_path / "batch.yaml", {
        "backend": "fake",
        "joints": [1, 2],
        "duration_s": 1.0,
        "amplitude_rad": 0.2,
        "save_csv": True,
    })
    config = _load_batch_config(yaml_path, {
        "backend": "sim",
        "duration_s": 2.0,
        "save_csv": False,
    })
    assert _backend_name(config) == "sim"
    assert _float_value(config, "duration_s", "duration") == pytest.approx(2.0)
    assert bool(_pick(config, "save_csv")) is False
    # 未被显式覆盖的 YAML 值保持
    assert _joints(config) == [1, 2]
    assert _float_value(config, "amplitude_rad", "amplitude") == pytest.approx(0.2)
    # 显式覆盖记录可用于 config.json 的 batch_config_source
    overrides = _pick(config, "overrides", "explicit_overrides")
    assert isinstance(overrides, Mapping)
    assert overrides.get("backend") == "sim"
    assert float(overrides.get("duration_s")) == pytest.approx(2.0)


@NEEDS_BATCH
def test_none_override_does_not_replace_file_value(tmp_path: Path) -> None:
    """A5：None 覆盖与缺省键（argparse.SUPPRESS 语义）都不得覆盖 YAML 值。"""
    yaml_path = _write_yaml(tmp_path / "batch.yaml", {
        "backend": "fake",
        "duration_s": 1.0,
        "amplitude_rad": 0.2,
    })
    config = _load_batch_config(yaml_path, {
        "duration_s": None,
        "amplitude_rad": None,
    })
    assert _float_value(config, "duration_s", "duration") == pytest.approx(1.0)
    assert _float_value(config, "amplitude_rad", "amplitude") == pytest.approx(0.2)
    assert _backend_name(config) == "fake"
    # 缺省键（未出现在 overrides 中）同样不覆盖 YAML
    config_missing = _load_batch_config(yaml_path, {"save_csv": True})
    assert _float_value(config_missing, "duration_s", "duration") == pytest.approx(1.0)


@NEEDS_BATCH
def test_unknown_keys_rejected(tmp_path: Path) -> None:
    """A5：未知 YAML 键与未知显式覆盖键都必须 ValueError。"""
    with pytest.raises(ValueError):
        _load_batch_config(None, {"unknown_option": 1})

    yaml_path = _write_yaml(tmp_path / "unknown.yaml", {
        "backend": "fake",
        "unknown_section": {"a": 1},
    })
    with pytest.raises(ValueError):
        _load_batch_config(yaml_path, {})


@NEEDS_BATCH
def test_real_backend_rejected(tmp_path: Path) -> None:
    """A5：批量配置只允许 sim/fake，real 必须被拒绝（不允许触碰真机）。"""
    with pytest.raises(ValueError):
        _load_batch_config(None, {"backend": "real"})

    yaml_path = _write_yaml(tmp_path / "real.yaml", {"backend": "real"})
    with pytest.raises(ValueError):
        _load_batch_config(yaml_path, {})


@NEEDS_BATCH
def test_analysis_config_default_and_custom_fields(tmp_path: Path) -> None:
    """A5：空 analysis_config 等于 J2a 默认；YAML 显式字段生效且未知字段拒绝。"""
    default_config = _load_batch_config(None, {})
    assert _analysis_config(default_config) == AnalysisConfig.from_yaml()

    empty_yaml = _write_yaml(tmp_path / "empty.yaml", {"analysis_config": {}})
    assert _analysis_config(_load_batch_config(empty_yaml, {})) == (
        AnalysisConfig.from_yaml()
    )

    custom_yaml = _write_yaml(tmp_path / "custom.yaml", {
        "analysis_config": {
            "sine_min_cycles": 5.0,
            "step_confirmation_samples": 7,
        },
    })
    custom = _analysis_config(_load_batch_config(custom_yaml, {}))
    defaults = AnalysisConfig.from_yaml()
    assert custom.sine_min_cycles == pytest.approx(5.0)
    assert custom.step_confirmation_samples == 7
    assert custom.sine_discard_cycles == pytest.approx(defaults.sine_discard_cycles)

    bad_yaml = _write_yaml(tmp_path / "bad_analysis.yaml", {
        "analysis_config": {"unknown_analysis_field": 1.0},
    })
    with pytest.raises(ValueError):
        _load_batch_config(bad_yaml, {})


@NEEDS_BATCH
def test_missing_yaml_path_raises_file_not_found(tmp_path: Path) -> None:
    """A5：显式传入的 YAML 路径不存在时必须报错，不能静默回退默认值。

    ``path=None`` 才表示“无配置文件、使用内置默认值”（由
    ``test_defaults_without_yaml`` 覆盖）；显式路径写错时应报错，避免批量实验
    用了意料之外的默认参数。错误信息须包含原始路径文本，便于定位。
    """
    missing_path = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError) as excinfo:
        _load_batch_config(missing_path, {})
    assert str(missing_path) in str(excinfo.value)


# ── A5：有效计划可重建 ──


def _build_full_plan(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """按批量配置构造完整点计划（各关节 sweep 计划串接，顺序与 CLI 一致）。"""
    backend = BackendType(_backend_name(config))
    dt = _float_value(config, "dt")
    speed_ratio = _float_value(config, "speed_ratio", "speed")
    amplitude_rad = _float_value(config, "amplitude_rad", "amplitude")
    duration_s = _float_value(config, "duration_s", "duration")
    frequencies_hz = _frequencies(config)
    plan: list[dict[str, Any]] = []
    for joint_idx in _joints(config):
        configs = build_sweep_plan(
            joint_idx=joint_idx,
            frequencies_hz=frequencies_hz,
            amplitude_rad=amplitude_rad,
            waveform=WaveformType.SINE,
            duration_s=duration_s,
            offset_rad=0.0,
            dt=dt,
        )
        plan.extend(
            build_point_plan_entry(item, backend, dt, speed_ratio)
            for item in configs
        )
    return plan


@NEEDS_BATCH
def test_config_json_plan_can_be_rebuilt(tmp_path: Path) -> None:
    """A5：有效计划写入 config.json 后，可原样再喂回 create_run 重建。"""
    yaml_path = _write_yaml(tmp_path / "batch.yaml", {
        "backend": "fake",
        "joints": [2],
        "frequencies_hz": [1.0, 2.0],
        "duration_s": 0.2,
        "output_root": "results/plan_rebuild",
    })
    config = _load_batch_config(yaml_path, {})
    plan = _build_full_plan(config)
    assert len(plan) == 2
    assert [entry["effective_config"]["frequency_hz"] for entry in plan] == (
        pytest.approx([1.0, 2.0])
    )
    assert all(entry["backend"] == "fake" for entry in plan)

    metadata: dict[str, Any] = {
        "mode": "batch",
        "plan": plan,
        "output_options": {
            "save_npz": bool(_pick(config, "save_npz")),
            "save_csv": bool(_pick(config, "save_csv")),
            "save_png": bool(_pick(config, "save_png")),
            "print_metrics": True,
            "realtime_plot": False,
        },
        "base_q": [float(value) for value in INIT_Q],
        "analysis_config": asdict(_analysis_config(config)),
    }
    first_context = create_run(tmp_path / "run_first", metadata)
    first_config = _load_json(first_context.path / CONFIG_FILE_NAME)
    stored_plan = first_config["plan"]
    assert stored_plan == plan, "config.json 计划与 load_batch_config 构造的计划不一致"

    # 用 config.json 中冻结的计划/配置重建一份，计划必须逐字段一致
    rebuilt_metadata: dict[str, Any] = {
        "mode": "batch",
        "plan": stored_plan,
        "output_options": first_config["output_options"],
        "base_q": first_config["base_q"],
        "analysis_config": first_config["analysis_config"],
    }
    second_context = create_run(tmp_path / "run_second", rebuilt_metadata)
    second_config = _load_json(second_context.path / CONFIG_FILE_NAME)
    assert second_config["plan"] == stored_plan
    assert second_config["output_options"] == first_config["output_options"]
    assert second_config["analysis_config"] == first_config["analysis_config"]


# ── A5：批量 CLI 最小 fake 运行 ──


@NEEDS_BATCH_CLI
def test_batch_cli_minimal_fake_run(tmp_path: Path) -> None:
    """A5：批量 CLI 以 fake 单关节 2 频点运行 → 一份运行目录 + 汇总产物登记。"""
    yaml_path = _write_yaml(tmp_path / "batch.yaml", {
        "backend": "fake",
        "joints": [2],
        "frequencies_hz": [1.0, 2.0],
        "amplitude_rad": 0.1,
        "duration_s": 0.2,
        "save_npz": False,
        "save_csv": False,
        "save_png": True,
        "output_root": "results/should_be_overridden",
    })
    output_root = tmp_path / "out"
    proc = _run_batch_cli([
        "--experiment-config", str(yaml_path),
        "--output-dir", str(output_root),
    ])
    assert proc.returncode == 0, (
        f"批量 CLI 退出码 {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    run_dir = _single_run_dir(output_root)
    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    config = _load_json(run_dir / CONFIG_FILE_NAME)
    assert manifest["status"] == "completed"
    assert config["run_mode"] == "batch"
    assert len(config["plan"]) == 2
    # 批量配置来源写入 config.json，用于追溯复用
    assert config["batch_config_source"]["path"] is not None

    points = manifest["points"]
    assert isinstance(points, list) and len(points) == 2
    assert all(point["status"] == "completed" for point in points)
    assert len(manifest["sweeps"]) == 1

    artifact_map: dict[str, Mapping[str, Any]] = {
        str(item["name"]): item for item in manifest["artifacts"]
    }
    # 运行级 results.csv 总是登记
    assert "results_csv" in artifact_map, (
        f"缺少运行级 results_csv 登记，实际产物 {sorted(artifact_map)}"
    )
    results_entry = artifact_map["results_csv"]
    assert Path(str(results_entry["relative_path"])).name == "results.csv"
    results_path = run_dir / str(results_entry["relative_path"])
    assert results_path.is_file() and results_path.stat().st_size > 0
    # save_png=True：每个 sweep 的 bode 与运行级汇总图均登记
    bode_entries = [
        item for item in manifest["artifacts"] if item["name"] == "bode"
    ]
    assert {item["sweep_id"] for item in bode_entries} == {"000001"}
    for name in ("all_joints_bode", "bandwidth_summary"):
        assert name in artifact_map, (
            f"缺少运行级汇总图 {name!r}，实际产物 {sorted(artifact_map)}"
        )
        relative_path = str(artifact_map[name]["relative_path"])
        assert relative_path.startswith("figures/"), (
            f"汇总图 {name!r} 应写到 figures/ 下，实际 {relative_path}"
        )
        figure_path = run_dir / relative_path
        assert figure_path.is_file()
        with figure_path.open("rb") as handle:
            assert handle.read(8).startswith(b"\x89PNG")


# ── review1 独立验收工具（R4/R5/R7） ──


def _import_batch_module() -> Any:
    """导入正式批量实现模块，用于进程内直接调用（测试只读公开接口）。"""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from scripts.exp import run_rm65_joint_bandwidth as batch

    return batch


def _make_sweep(
    frequencies: Sequence[float],
    *,
    joint_idx: int = 0,
    amplitude_rad: float = 0.1,
) -> SweepResult:
    """构造最小 SweepResult，用于直接核对截止估计状态（不依赖被测实现）。"""
    freq_list = [float(item) for item in frequencies]
    count = len(freq_list)
    metrics = [
        Metrics(
            waveform=WaveformType.SINE,
            target_joint=joint_idx,
            rmse_rad=0.01,
            max_error_rad=0.02,
            mean_error_rad=0.0,
            amplitude_ratio=1.0,
            phase_lag_deg=0.0,
            analysis_version="joint_tracking_v2",
            analysis_method="sine_lstsq_offset",
            analysis_timebase="synthetic_time",
        )
        for _ in freq_list
    ]
    return SweepResult(
        joint_idx=joint_idx,
        waveform=WaveformType.SINE,
        amplitude_rad=amplitude_rad,
        frequencies_hz=np.asarray(freq_list, dtype=float),
        amplitude_ratios=np.ones(count, dtype=float),
        phase_lags_deg=np.zeros(count, dtype=float),
        rmses_rad=np.full(count, 0.01, dtype=float),
        individual_metrics=metrics,
    )


def _run_script(
    script: Path,
    args: Sequence[str],
    *,
    timeout_s: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    """运行真实脚本子进程（cwd 固定为工作树根，强制无头绘图）。"""
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(WORKTREE_ROOT),
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def _read_run_products(
    output_root: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """读取唯一运行目录的 config.json 与 manifest.json。"""
    run_dir = _single_run_dir(output_root)
    return (
        run_dir,
        _load_json(run_dir / CONFIG_FILE_NAME),
        _load_json(run_dir / MANIFEST_FILE_NAME),
    )


def _plan_frequencies(config: Mapping[str, Any]) -> list[float]:
    """从 config.json 的计划提取频率序列（保序保重复）。"""
    return [
        float(entry["effective_config"]["frequency_hz"])
        for entry in config["plan"]
    ]


# ── R4：非严格递增频点（重复/逆序）不得把已完成运行误标为 failed ──


@pytest.mark.parametrize(
    "frequencies",
    [[1.0, 1.0], [2.0, 1.0]],
    ids=("duplicate", "reversed"),
)
@NEEDS_BATCH
def test_r4_non_monotonic_frequencies_batch_completes(
    tmp_path: Path,
    frequencies: list[float],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R4：重复/逆序频点保留原始顺序并真实完成，manifest 不得误报 failed。

    批量汇总边界对不满足截止估计前提（严格升序）的序列必须保守报告
    ``non_monotonic_frequencies``，而不是在执行完成后抛 ValueError 把运行
    标成 failed；终端也不得伪造越阈。
    """
    batch = _import_batch_module()
    output_root = tmp_path / "out"
    run_dir = batch.run_bandwidth_batch(
        output_root=output_root,
        joint_names=[str(batch.JOINT_NAMES[0])],
        frequencies_hz=frequencies,
        amplitude_rad=0.1,
        duration_s=0.05,
        dt=0.01,
        speed_ratio=1.0,
        backend=BackendType.FAKE,
        joints=[0],
        save_npz=False,
        save_csv=False,
        save_png=False,
    )
    config = _load_json(run_dir / CONFIG_FILE_NAME)
    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    assert manifest["status"] == "completed", (
        f"非严格递增频点不得把已完成运行标为 {manifest['status']!r}；"
        f"error={manifest.get('error')!r}"
    )
    points = manifest["points"]
    assert len(points) == len(frequencies)
    assert [point["status"] for point in points] == ["completed"] * len(frequencies)
    assert len(manifest["sweeps"]) == 1
    # 已完成的真实点必须落盘：results.csv 表头 + 每个频点一行
    results_lines = (run_dir / "results.csv").read_text(encoding="utf-8").splitlines()
    assert len(results_lines) == 1 + len(frequencies)
    # 计划保留原始顺序与重复项（不排序、不合并）
    assert _plan_frequencies(config) == pytest.approx(frequencies)
    # 终端报告只报“非严格递增”，不得伪造越阈
    captured = capsys.readouterr()
    assert "非严格递增" in captured.out, (
        "终端报告缺少非严格递增说明；实际输出：\n" + captured.out
    )
    assert "越阈" not in captured.out, "非严格递增序列不得伪造越阈/穿越报告"


@pytest.mark.parametrize(
    "frequencies",
    [[1.0, 1.0], [2.0, 1.0]],
    ids=("duplicate", "reversed"),
)
@NEEDS_BATCH
def test_r4_non_monotonic_cutoff_estimate_is_explicit(
    frequencies: list[float],
) -> None:
    """R4：非严格递增的截止估计必须是显式状态 + 文本，而非异常。

    同时守住 J2a 严格纯函数合同：``_summarize_cutoff`` 仍拒绝非严格升序，
    批量侧只是在边界处保守包装，不放宽底层契约。
    """
    batch = _import_batch_module()
    sweep = _make_sweep(frequencies)
    amplitude_estimate, phase_estimate = batch._sweep_cutoffs(sweep)
    for estimate in (amplitude_estimate, phase_estimate):
        assert estimate.status == batch.CUTOFF_NON_MONOTONIC, (
            f"非严格递增频点应显式标记 {batch.CUTOFF_NON_MONOTONIC!r}，"
            f"实际 {estimate.status!r}"
        )
        assert estimate.value_hz is None, "非严格递增时不得给出穿越频率"
    text = batch._format_cutoff(amplitude_estimate)
    assert "非严格递增" in text, f"截止估计文本缺少非严格递增说明：{text!r}"
    assert "不排序" in text and "不合并" in text, (
        f"截止估计文本应说明不排序/不合并：{text!r}"
    )
    # J2a 严格函数合同不因批量修复而放宽
    with pytest.raises(ValueError, match="严格升序"):
        batch._summarize_cutoff(
            np.asarray(frequencies, dtype=float),
            np.ones(len(frequencies), dtype=float),
            0.7,
            direction="falling",
        )


@NEEDS_BATCH
def test_r4_non_monotonic_with_png_registers_each_sweep_bode(
    tmp_path: Path,
) -> None:
    """R4+R7：save_png=True 时重复频点仍完成，且每个 sweep 的 bode 都登记。"""
    batch = _import_batch_module()
    output_root = tmp_path / "out"
    run_dir = batch.run_bandwidth_batch(
        output_root=output_root,
        joint_names=[str(batch.JOINT_NAMES[0]), str(batch.JOINT_NAMES[1])],
        frequencies_hz=[1.0, 1.0],
        amplitude_rad=0.1,
        duration_s=0.05,
        dt=0.01,
        speed_ratio=1.0,
        backend=BackendType.FAKE,
        joints=[0, 1],
        save_npz=False,
        save_csv=False,
        save_png=True,
    )
    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    assert manifest["status"] == "completed", (
        f"save_png=True 的重复频点运行必须真实完成，实际 {manifest['status']!r}；"
        f"error={manifest.get('error')!r}"
    )
    sweep_ids = [str(sweep["id"]) for sweep in manifest["sweeps"]]
    assert sweep_ids == ["000001", "000002"]
    bode_entries = [
        item for item in manifest["artifacts"] if item["name"] == "bode"
    ]
    assert {item["sweep_id"] for item in bode_entries} == set(sweep_ids), (
        f"每个 sweep 的 bode 都必须登记，实际 {bode_entries!r}"
    )
    for sweep_id in sweep_ids:
        bode_path = run_dir / "sweeps" / sweep_id / "bode.png"
        assert bode_path.is_file(), f"缺少 sweep {sweep_id} 的 bode.png"
        assert bode_path.read_bytes()[:8].startswith(b"\x89PNG")
    for figure_name in ("all_joints_bode", "bandwidth_summary"):
        figure_path = run_dir / "figures" / f"{figure_name}.png"
        assert figure_path.is_file(), f"缺少运行级汇总图 {figure_name}.png"
        assert figure_path.read_bytes()[:8].startswith(b"\x89PNG")


# ── R5：旧 exp17 入口必须解析真实 sys.argv 并与正式 CLI 同配置 ──


@NEEDS_BATCH_CLI
def test_r5_old_entry_parses_real_argv_and_matches_formal_cli(
    tmp_path: Path,
) -> None:
    """R5：旧入口真实子进程按 CLI 参数运行，配置/计划/布局与正式 CLI 一致。"""
    old_output = tmp_path / "old"
    new_output = tmp_path / "new"
    common_args = [
        "--backend",
        "fake",
        "--joints",
        "0",
        "--frequencies",
        "1",
        "--duration",
        "0.05",
        "--no-save-npz",
        "--no-save-png",
    ]
    old_proc = _run_script(OLD_CLI_SCRIPT, [*common_args, "--output-dir", str(old_output)])
    assert old_proc.returncode == 0, (
        "旧 exp17 入口必须按真实 argv 运行；"
        f"退出码 {old_proc.returncode}\nstdout:\n{old_proc.stdout}\n"
        f"stderr:\n{old_proc.stderr}"
    )
    new_proc = _run_script(
        BATCH_CLI_SCRIPT,
        [
            "--experiment-config",
            str(DEFAULT_EXPERIMENT_CONFIG),
            *common_args,
            "--output-dir",
            str(new_output),
        ],
    )
    assert new_proc.returncode == 0, (
        f"正式批量 CLI 退出码 {new_proc.returncode}\nstdout:\n{new_proc.stdout}\n"
        f"stderr:\n{new_proc.stderr}"
    )

    old_run, old_config, old_manifest = _read_run_products(old_output)
    new_run, new_config, new_manifest = _read_run_products(new_output)

    # 旧入口参数确实生效（pre-fix 硬编码 sim/6 关节/8 频率/3 秒会在此失败）
    for config in (old_config, new_config):
        assert config["run_mode"] == "batch"
        assert len(config["plan"]) == 1, (
            f"应为单关节单频点最小计划，实际 {len(config['plan'])} 点"
        )
        assert config["plan"][0]["backend"] == "fake"
        assert config["plan"][0]["effective_config"]["joint_idx"] == 0
        assert _plan_frequencies(config) == pytest.approx([1.0])
        assert float(config["plan"][0]["effective_config"]["duration_s"]) == (
            pytest.approx(0.05)
        )
        output_options = config["output_options"]
        assert output_options["save_npz"] is False
        assert output_options["save_png"] is False
        assert output_options["save_csv"] is False
    # 旧/新入口在同一组显式参数下，计划与基础配置逐字段一致
    assert old_config["plan"] == new_config["plan"]
    assert old_config["base_q"] == new_config["base_q"]
    assert old_config["analysis_config"] == new_config["analysis_config"]
    assert old_config["output_options"] == new_config["output_options"]
    # 旧入口未加载 YAML：来源 path 为 None；正式 CLI 记录 YAML 路径
    assert old_config["batch_config_source"]["path"] is None
    assert Path(new_config["batch_config_source"]["path"]).resolve() == (
        DEFAULT_EXPERIMENT_CONFIG.resolve()
    )
    # 最小点数/目录布局一致
    for manifest in (old_manifest, new_manifest):
        assert manifest["status"] == "completed"
        assert len(manifest["points"]) == 1
        assert [point["status"] for point in manifest["points"]] == ["completed"]
        assert len(manifest["sweeps"]) == 1
    old_entries = sorted(path.name for path in old_run.iterdir())
    new_entries = sorted(path.name for path in new_run.iterdir())
    assert old_entries == new_entries, (
        f"旧/新入口运行目录布局不一致：{old_entries} vs {new_entries}"
    )
    for expected in ("config.json", "manifest.json", "points", "results.csv", "sweeps"):
        assert expected in old_entries
    assert sorted(path.name for path in (old_run / "points").iterdir()) == [
        "000001"
    ]
    assert sorted(path.name for path in (old_run / "sweeps").iterdir()) == [
        "000001"
    ]
    # 旧入口继续打印运行目录
    assert "运行目录:" in old_proc.stdout
    assert str(old_run) in old_proc.stdout


@NEEDS_BATCH_CLI
def test_r5_old_entry_help_does_not_run_experiment(tmp_path: Path) -> None:
    """R5：``--help`` 只显示帮助（rc=0）且不创建运行目录/不执行实验。"""
    output_root = tmp_path / "out"
    proc = _run_script(
        OLD_CLI_SCRIPT,
        ["--output-dir", str(output_root), "--help"],
    )
    assert proc.returncode == 0, f"--help 应以 0 退出，实际 {proc.returncode}"
    assert "usage" in proc.stdout.lower(), "--help 应打印用法说明"
    assert not output_root.exists(), "--help 不得创建输出目录或执行实验"
    assert _manifest_run_dirs(tmp_path) == []


@NEEDS_BATCH_CLI
def test_r5_old_entry_rejects_unknown_argument(tmp_path: Path) -> None:
    """R5：未知参数必须以非零码退出，且不创建运行目录/不执行实验。"""
    output_root = tmp_path / "out"
    proc = _run_script(
        OLD_CLI_SCRIPT,
        ["--output-dir", str(output_root), "--definitely-not-a-real-option"],
    )
    assert proc.returncode != 0, "未知参数必须以非零码退出"
    combined = (proc.stdout + proc.stderr).lower()
    assert "unrecognized" in combined or "error" in combined
    assert not output_root.exists(), "未知参数不得创建输出目录"
    assert _manifest_run_dirs(tmp_path) == []


# ── R7：save_png 时每个 sweep 的 bode 必须进入 required_artifacts ──


def _make_context_consuming_experiment(
    skipped_sweep_ids: frozenset[int],
) -> type:
    """构造消费共享 RunContext 的实验替身；按需跳过指定 sweep 的 bode 登记。

    Args:
        skipped_sweep_ids: 不登记 bode 的 sweep 序号（1 起，对应 sweep_id 数值）。

    Returns:
        可传给 ``run_bandwidth_batch(experiment_cls=...)`` 的实验类。
    """

    class _ContextConsumingExperiment:
        """按批量入口声明的计划逐点登记的实验替身。"""

        def __init__(
            self,
            adapter: object,
            analyzer: object,
            plotter: object,
            dt: float,
            *,
            base_q: object,
            speed_ratio: float,
            backend: BackendType,
            run_context: object | None = None,
        ) -> None:
            """保存构造参数（与真实 TrackingExperiment 签名一致）。"""
            self._adapter = adapter
            self._analyzer = analyzer
            self._plotter = plotter
            self._dt = float(dt)
            self._base_q = np.asarray(base_q, dtype=float).reshape(-1)
            self._speed_ratio = float(speed_ratio)
            self._backend = backend
            self._run_context = run_context

        def run_sweep(self, **kwargs: object) -> SweepResult:
            """登记 sweep/点并按需（不）登记每 sweep bode。"""
            joint_idx = int(kwargs["joint_idx"])
            frequencies = [float(item) for item in kwargs["frequencies_hz"]]
            amplitude_rad = float(kwargs["amplitude_rad"])
            duration_s = float(kwargs["duration_s"])
            save_png = bool(kwargs.get("save_png", True))
            waveform = kwargs["waveform"]
            if not isinstance(waveform, WaveformType):
                waveform = WaveformType(str(waveform))
            context = self._run_context
            assert context is not None, "批量入口必须注入共享 RunContext"
            configs = build_sweep_plan(
                joint_idx=joint_idx,
                frequencies_hz=frequencies,
                amplitude_rad=amplitude_rad,
                waveform=waveform,
                duration_s=duration_s,
                offset_rad=float(self._base_q[joint_idx]),
                dt=self._dt,
            )
            sweep_id, sweep_dir = context.allocate_sweep(joint_idx)
            metrics: list[Metrics] = []
            for config in configs:
                point = context.allocate_point(
                    config, self._backend, self._dt, self._speed_ratio
                )
                metric = Metrics(
                    waveform=config.waveform,
                    target_joint=config.joint_idx,
                    rmse_rad=0.01,
                    max_error_rad=0.02,
                    mean_error_rad=0.0,
                    amplitude_ratio=1.0,
                    phase_lag_deg=0.0,
                )
                context.complete_point(point, metric, {})
                metrics.append(metric)
            if save_png and configs:
                bode_path = sweep_dir / "bode.png"
                bode_path.write_bytes(_PNG_BYTES)
                if int(sweep_id) not in skipped_sweep_ids:
                    context.register_artifact(
                        "bode",
                        f"sweeps/{sweep_id}/bode.png",
                        sweep_id=sweep_id,
                    )
            return SweepResult(
                joint_idx=joint_idx,
                waveform=waveform,
                amplitude_rad=amplitude_rad,
                frequencies_hz=np.asarray(frequencies, dtype=float),
                amplitude_ratios=np.ones(len(frequencies), dtype=float),
                phase_lags_deg=np.zeros(len(frequencies), dtype=float),
                rmses_rad=np.full(len(frequencies), 0.01, dtype=float),
                individual_metrics=metrics,
            )

    return _ContextConsumingExperiment


@pytest.mark.parametrize("missing_sweep_id", [1, 2], ids=("first", "second"))
@NEEDS_BATCH
def test_r7_missing_sweep_bode_cannot_complete(
    tmp_path: Path,
    missing_sweep_id: int,
) -> None:
    """R7：缺第 1/第 2 个 sweep 的 bode 登记时运行失败，不得 completed。"""
    batch = _import_batch_module()
    output_root = tmp_path / "out"
    experiment_cls = _make_context_consuming_experiment(
        frozenset({missing_sweep_id})
    )
    with pytest.raises(ValueError, match="bode"):
        batch.run_bandwidth_batch(
            output_root=output_root,
            joint_names=[str(batch.JOINT_NAMES[0]), str(batch.JOINT_NAMES[1])],
            frequencies_hz=[1.0],
            amplitude_rad=0.1,
            duration_s=0.05,
            dt=0.01,
            speed_ratio=1.0,
            backend=BackendType.FAKE,
            joints=[0, 1],
            save_npz=False,
            save_csv=False,
            save_png=True,
            experiment_cls=experiment_cls,
        )
    run_dir = _single_run_dir(output_root)
    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    config = _load_json(run_dir / CONFIG_FILE_NAME)
    assert manifest["status"] != "completed", "缺少必需产物时不得标记 completed"
    assert manifest["status"] in {"failed", "aborted"}
    assert manifest["error"], "失败清单必须记录错误摘要"
    assert "bode" in str(manifest["error"]), (
        f"错误摘要应指出缺失的 bode 产物，实际 {manifest['error']!r}"
    )
    # 初始 config.json 仍保留完整必需产物声明（含每 sweep bode），不降低要求
    required = {
        (str(item["name"]), item["sweep_index"])
        for item in config["required_artifacts"]
    }
    assert ("bode", 1) in required
    assert ("bode", 2) in required
    assert ("results_csv", None) in required
    assert ("all_joints_bode", None) in required
    assert ("bandwidth_summary", None) in required


@NEEDS_BATCH
def test_r7_all_sweep_bode_registered_completes(tmp_path: Path) -> None:
    """R7：每个 sweep 的 bode 全部登记时运行 completed，产物逐一可查。"""
    batch = _import_batch_module()
    output_root = tmp_path / "out"
    run_dir = batch.run_bandwidth_batch(
        output_root=output_root,
        joint_names=[str(batch.JOINT_NAMES[0]), str(batch.JOINT_NAMES[1])],
        frequencies_hz=[1.0],
        amplitude_rad=0.1,
        duration_s=0.05,
        dt=0.01,
        speed_ratio=1.0,
        backend=BackendType.FAKE,
        joints=[0, 1],
        save_npz=False,
        save_csv=False,
        save_png=True,
        experiment_cls=_make_context_consuming_experiment(frozenset()),
    )
    config = _load_json(run_dir / CONFIG_FILE_NAME)
    manifest = _load_json(run_dir / MANIFEST_FILE_NAME)
    assert manifest["status"] == "completed", (
        f"全部 bode 登记后应 completed，实际 {manifest['status']!r}；"
        f"error={manifest.get('error')!r}"
    )
    required = {
        (str(item["name"]), item["sweep_index"])
        for item in config["required_artifacts"]
    }
    assert ("bode", 1) in required
    assert ("bode", 2) in required
    bode_entries = [
        item for item in manifest["artifacts"] if item["name"] == "bode"
    ]
    assert {str(item["sweep_id"]) for item in bode_entries} == {
        "000001",
        "000002",
    }
    for sweep in manifest["sweeps"]:
        bode_path = run_dir / str(sweep["relative_dir"]) / "bode.png"
        assert bode_path.is_file(), f"缺少 sweep bode 文件：{bode_path}"
    artifact_names = {str(item["name"]) for item in manifest["artifacts"]}
    assert {"results_csv", "all_joints_bode", "bandwidth_summary"} <= artifact_names


# ── review2 R5：旧入口必须真实解析 --experiment-config，defaults 仅作默认层 ──

# review2 冻结的最小 YAML：fake 后端 / 单关节单频点 / save_png=false /
# analysis.sine_min_cycles=7；output_root 由各用例注入临时目录。
R5_REVIEW2_YAML: dict[str, Any] = {
    "backend": "fake",
    "joints": [0],
    "frequencies_hz": [1.0],
    "amplitude_rad": 0.05,
    "duration_s": 0.05,
    "dt": 0.01,
    "save_npz": True,
    "save_csv": False,
    "save_png": False,
    "analysis_config": {"sine_min_cycles": 7},
}


def _write_r5_review2_yaml(path: Path, output_root: Path) -> Path:
    """写 review2 冻结最小 YAML，并注入临时 ``output_root``。"""
    payload = dict(R5_REVIEW2_YAML)
    payload["output_root"] = str(output_root)
    return _write_yaml(path, payload)


def _new_created_run_dir(output_root: Path, before: set[Path]) -> Path:
    """返回本次子进程新创建的唯一运行目录（同一 root 连续跑旧/新入口时用）。"""
    created = set(_manifest_run_dirs(output_root)) - before
    assert len(created) == 1, (
        f"期望本次新增恰好 1 个运行目录，实际 "
        f"{sorted(str(path) for path in created)}"
    )
    return created.pop()


@NEEDS_BATCH_CLI
def test_r5_yaml_only_old_and_new_entries_agree(tmp_path: Path) -> None:
    """R5：仅 ``--experiment-config`` 时旧/新入口都真实读取 YAML 且配置一致。

    旧入口（pre-fix）会忽略 YAML 并沿用内置旧参数集（sim/6 关节/8 频率/3s）；
    修复后旧/新入口都必须输出同一个最小计划（fake 单关节单频点），config.json
    记录真实 YAML 绝对路径与空显式覆盖，运行目录落在 YAML 的 ``output_root``。
    """
    yaml_output_root = tmp_path / "yaml_runs"
    yaml_path = _write_r5_review2_yaml(tmp_path / "review2.yaml", yaml_output_root)

    before_old = set(_manifest_run_dirs(yaml_output_root))
    old_proc = _run_script(OLD_CLI_SCRIPT, ["--experiment-config", str(yaml_path)])
    assert old_proc.returncode == 0, (
        "旧 exp17 入口必须真实解析 --experiment-config；"
        f"退出码 {old_proc.returncode}\nstdout:\n{old_proc.stdout}\n"
        f"stderr:\n{old_proc.stderr}"
    )
    old_run = _new_created_run_dir(yaml_output_root, before_old)

    before_new = set(_manifest_run_dirs(yaml_output_root))
    new_proc = _run_script(BATCH_CLI_SCRIPT, ["--experiment-config", str(yaml_path)])
    assert new_proc.returncode == 0, (
        f"正式批量 CLI 退出码 {new_proc.returncode}\nstdout:\n{new_proc.stdout}\n"
        f"stderr:\n{new_proc.stderr}"
    )
    new_run = _new_created_run_dir(yaml_output_root, before_new)

    assert old_run != new_run
    # 未显式 --output-dir 时运行必须落在 YAML 的 output_root 下（文件 > 默认层）
    assert old_run.parent == yaml_output_root
    assert new_run.parent == yaml_output_root

    old_config = _load_json(old_run / CONFIG_FILE_NAME)
    old_manifest = _load_json(old_run / MANIFEST_FILE_NAME)
    new_config = _load_json(new_run / CONFIG_FILE_NAME)
    new_manifest = _load_json(new_run / MANIFEST_FILE_NAME)

    for label, config, manifest in (
        ("old", old_config, old_manifest),
        ("new", new_config, new_manifest),
    ):
        assert config["run_mode"] == "batch"
        assert len(config["plan"]) == 1, (
            f"{label} 入口应生成单关节单频点最小计划，实际 {len(config['plan'])} 点"
        )
        assert config["plan"][0]["backend"] == "fake"
        assert config["plan"][0]["effective_config"]["joint_idx"] == 0
        assert _plan_frequencies(config) == pytest.approx([1.0])
        effective = config["plan"][0]["effective_config"]
        assert float(effective["amplitude_rad"]) == pytest.approx(0.05)
        assert float(effective["duration_s"]) == pytest.approx(0.05)
        assert float(config["analysis_config"]["sine_min_cycles"]) == (
            pytest.approx(7.0)
        )
        output_options = config["output_options"]
        assert output_options["save_png"] is False
        assert output_options["save_npz"] is True
        assert output_options["save_csv"] is False
        source = config["batch_config_source"]
        assert Path(source["path"]).resolve() == yaml_path.resolve(), (
            f"{label} 入口必须记录真实 YAML 绝对路径，实际 {source['path']!r}"
        )
        assert source["overrides"] == {}, (
            f"{label} 入口仅给 --experiment-config 时不得把旧默认参数集记成显式覆盖，"
            f"实际 {source['overrides']!r}"
        )
        assert manifest["status"] == "completed", (
            f"{label} 运行应 completed，实际 {manifest['status']!r}；"
            f"error={manifest.get('error')!r}"
        )
        assert [point["status"] for point in manifest["points"]] == ["completed"]
        assert len(manifest["sweeps"]) == 1

    # 旧/新入口对同一 YAML 的完整计划与基础配置逐字段一致
    for key in (
        "plan",
        "base_q",
        "analysis_config",
        "output_options",
        "batch_config_source",
        "required_artifacts",
    ):
        assert old_config[key] == new_config[key], (
            f"旧/新入口 config.json 字段 {key!r} 不一致"
        )
    assert str(old_run) in old_proc.stdout
    assert str(new_run) in new_proc.stdout


@NEEDS_BATCH_CLI
def test_r5_yaml_with_explicit_overrides_old_and_new_entries_agree(
    tmp_path: Path,
) -> None:
    """R5：文件 + 显式 CLI 覆盖时，CLI 优先、其余文件值保留、来源只记显式键。"""
    yaml_output_root = tmp_path / "yaml_runs"
    yaml_path = _write_r5_review2_yaml(tmp_path / "review2.yaml", yaml_output_root)
    old_output = tmp_path / "old_out"
    new_output = tmp_path / "new_out"
    common_args = [
        "--experiment-config",
        str(yaml_path),
        "--frequencies",
        "0.25",
        "--no-save-png",
    ]
    old_proc = _run_script(
        OLD_CLI_SCRIPT, [*common_args, "--output-dir", str(old_output)]
    )
    assert old_proc.returncode == 0, (
        f"旧入口退出码 {old_proc.returncode}\nstdout:\n{old_proc.stdout}\n"
        f"stderr:\n{old_proc.stderr}"
    )
    new_proc = _run_script(
        BATCH_CLI_SCRIPT, [*common_args, "--output-dir", str(new_output)]
    )
    assert new_proc.returncode == 0, (
        f"新入口退出码 {new_proc.returncode}\nstdout:\n{new_proc.stdout}\n"
        f"stderr:\n{new_proc.stderr}"
    )

    old_run, old_config, old_manifest = _read_run_products(old_output)
    new_run, new_config, new_manifest = _read_run_products(new_output)
    assert old_run.parent == old_output
    assert new_run.parent == new_output
    # 显式 --output-dir 必须优先于 YAML output_root：YAML 根不得被创建
    assert not yaml_output_root.exists(), (
        "显式 --output-dir 应覆盖 YAML 的 output_root，YAML 根不应产生运行目录"
    )

    for label, config, manifest, expected_output in (
        ("old", old_config, old_manifest, old_output),
        ("new", new_config, new_manifest, new_output),
    ):
        assert config["run_mode"] == "batch"
        assert len(config["plan"]) == 1
        assert config["plan"][0]["backend"] == "fake"
        assert _plan_frequencies(config) == pytest.approx([0.25])
        effective = config["plan"][0]["effective_config"]
        # 未显式覆盖的字段保留 YAML 文件值
        assert float(effective["amplitude_rad"]) == pytest.approx(0.05)
        assert float(effective["duration_s"]) == pytest.approx(0.05)
        assert float(config["analysis_config"]["sine_min_cycles"]) == (
            pytest.approx(7.0)
        )
        output_options = config["output_options"]
        assert output_options["save_png"] is False  # 显式 --no-save-png
        assert output_options["save_npz"] is True  # YAML 值保留
        assert output_options["save_csv"] is False  # YAML 值保留
        source = config["batch_config_source"]
        assert Path(source["path"]).resolve() == yaml_path.resolve()
        overrides = source["overrides"]
        assert set(overrides) == {"frequencies_hz", "save_png", "output_root"}, (
            f"{label} 入口来源覆盖应只含显式 CLI 键，实际 {sorted(overrides)}"
        )
        assert overrides["frequencies_hz"] == pytest.approx([0.25])
        assert overrides["save_png"] is False
        assert Path(overrides["output_root"]).resolve() == expected_output.resolve()
        assert manifest["status"] == "completed", manifest.get("error")
        assert [point["status"] for point in manifest["points"]] == ["completed"]

    # 旧/新入口除显式 output_root 值外逐字段一致
    for key in ("plan", "base_q", "analysis_config", "output_options"):
        assert old_config[key] == new_config[key], (
            f"旧/新入口 config.json 字段 {key!r} 不一致"
        )
    old_source = old_config["batch_config_source"]
    new_source = new_config["batch_config_source"]
    assert old_source["path"] == new_source["path"]
    assert old_source["overrides"]["frequencies_hz"] == pytest.approx(
        new_source["overrides"]["frequencies_hz"]
    )
    assert old_source["overrides"]["save_png"] is (new_source["overrides"]["save_png"])


@NEEDS_BATCH_CLI
@pytest.mark.parametrize(
    ("payload", "fragment"),
    [
        (
            {
                "backend": "fake",
                "joints": [0],
                "frequencies_hz": [1.0],
                "not_a_batch_key": 1,
            },
            "未知键",
        ),
        (
            {"backend": "real", "joints": [0], "frequencies_hz": [1.0]},
            "backend",
        ),
    ],
    ids=("unknown-key", "real-backend"),
)
def test_r5_invalid_yaml_config_rejected_by_both_entries(
    tmp_path: Path,
    payload: dict[str, Any],
    fragment: str,
) -> None:
    """R5：非法 YAML（未知键 / real 后端）两个入口都必须非零且不建运行目录。"""
    output_root = tmp_path / "runs"
    yaml_path = _write_yaml(
        tmp_path / "invalid.yaml",
        {**payload, "output_root": str(output_root)},
    )
    for script in (OLD_CLI_SCRIPT, BATCH_CLI_SCRIPT):
        proc = _run_script(script, ["--experiment-config", str(yaml_path)])
        assert proc.returncode != 0, (
            f"{script.name} 必须拒绝非法 YAML；退出码 {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert fragment in (proc.stdout + proc.stderr), (
            f"{script.name} 错误信息应包含 {fragment!r}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert not output_root.exists(), "非法 YAML 不得创建输出根/运行目录"
        assert _manifest_run_dirs(tmp_path) == []


@NEEDS_BATCH
def test_r5_load_batch_config_defaults_layer_priority(tmp_path: Path) -> None:
    """R5：``defaults`` 是默认层——低于 YAML 文件与显式覆盖，且不进来源记录。"""
    default_root = tmp_path / "default_root"
    yaml_path = _write_yaml(
        tmp_path / "layer.yaml",
        {
            "backend": "fake",
            "joints": [1],
            "frequencies_hz": [4.0],
            "amplitude_rad": 0.07,
            "duration_s": 2.0,
            "dt": 0.02,
            "save_npz": True,
            "save_csv": True,
            "save_png": True,
            "analysis_config": {"sine_min_cycles": 5},
            # 故意不写 output_root / speed_ratio：应由 defaults 层提供
        },
    )
    defaults: dict[str, Any] = {
        "backend": "sim",
        "joints": [0],
        "frequencies_hz": [2.0],
        "amplitude_rad": 0.03,
        "duration_s": 1.0,
        "dt": 0.01,
        "speed_ratio": 0.5,
        "save_npz": False,
        "save_png": False,
        "output_root": default_root,
    }
    config = _load_batch_config(
        yaml_path,
        {"frequencies_hz": [5.0]},
        defaults=defaults,
    )

    # 显式覆盖 > YAML > defaults > 内置默认值
    assert _frequencies(config) == pytest.approx([5.0])
    assert _joints(config) == [1]
    assert float(config["amplitude_rad"]) == pytest.approx(0.07)
    assert float(config["duration_s"]) == pytest.approx(2.0)
    assert float(config["dt"]) == pytest.approx(0.02)
    assert _backend_name(config) == "fake"
    assert config["save_npz"] is True
    assert config["save_csv"] is True
    assert float(config["speed_ratio"]) == pytest.approx(0.5)  # 仅 defaults 提供
    assert _output_root(config) == default_root  # 仅 defaults 提供
    assert _analysis_config(config).sine_min_cycles == pytest.approx(5.0)
    assert _config_path(config) == yaml_path
    # defaults 只是兜底层：不得被记成显式覆盖/来源记录
    assert _pick(config, "explicit_overrides", "overrides") == {
        "frequencies_hz": [5.0]
    }


@NEEDS_BATCH
def test_r5_load_batch_config_defaults_none_and_errors(tmp_path: Path) -> None:
    """R5：defaults 的 None 跳过、未知键 ValueError、缺失 YAML 仍报错。"""
    yaml_path = _write_yaml(
        tmp_path / "none.yaml",
        {"joints": [2], "amplitude_rad": 0.09},
    )
    config = _load_batch_config(
        yaml_path,
        {"frequencies_hz": [3.0]},
        defaults={
            "backend": None,
            "joints": None,
            "amplitude_rad": None,
            "output_root": None,
            "save_png": None,
        },
    )
    # None 视为“未提供”：不覆盖 YAML 文件值
    assert _joints(config) == [2]
    assert float(config["amplitude_rad"]) == pytest.approx(0.09)
    # 文件与 defaults 都未提供时落到内置默认值
    assert _backend_name(config) == "sim"
    assert _output_root(config) == DEFAULT_OUTPUT_ROOT
    assert config["save_png"] is True
    # defaults 的 None 不得出现在显式覆盖记录中
    assert _pick(config, "explicit_overrides", "overrides") == {
        "frequencies_hz": [3.0]
    }

    with pytest.raises(ValueError, match="未知键"):
        _load_batch_config(None, {}, defaults={"not_a_batch_key": 1})
    # defaults 不得把缺失的 YAML 路径变成“合法配置”
    with pytest.raises(FileNotFoundError):
        _load_batch_config(
            tmp_path / "missing.yaml",
            {},
            defaults={"backend": "fake"},
        )
    # defaults 层的值同样要经过合同校验
    with pytest.raises(ValueError):
        _load_batch_config(None, {}, defaults={"dt": 0.0})
