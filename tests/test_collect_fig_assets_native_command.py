"""S5：图资产收集器迁到正常 V12 配置消费（旧固定任务命令退休）。

覆盖 ``scripts.exp.collect_fig_assets`` 在“旧固定任务命令退休”后的参数面：

* CLI 不再提供 ``--sim-task-config``（argparse 直接拒绝），也不再有
  ``FIXED_TASK_CONFLICT_KEYS`` / ``fixed_task`` 形参，避免旧命令再次进入
  生产 argv；
* R1D 图资产命令使用正常 V12 配置消费：``--robot-config`` /
  ``--runtime-config`` / ``--task-config``（按需 ``--racket-config``）+ 现有
  ``_TARGETS_R1D`` 条件参数（发球正常 V12 flag 与 ``--task-overrides``）+
  ``--output``；不追加 ``--sim-task-config``，也不传 RM65 的
  ``--dump-trajectory``；
* R1-SPEC-01：``--task-config`` 原样透传到每条子进程命令；``main`` 用生产
  解析入口只解析配置面一次得到 ``serve.mode``，fixed 时目标/计时命令不再
  注入 ``--serve-box``/``--ball-speed``（fixed 来球初态由配置定义），默认
  非 fixed 时逐字保留 ``BASE_9MS`` 随机采样行为；fixed 与显式发球采样 CLI
  混用由脚本/生产解析器拒绝（不静默修正）；
* RM65 默认命令面保持旧行为（``--dump-trajectory``，无 R1D 配置参数）；
* canonical NPZ 选择/命中元数据/无命中拒绝逻辑不在本迁移内改变，继续由
  ``tests/test_fig_asset_r1d_consumer.py`` 保护。

除 ``main`` 的假 V12 子进程外（只记录 argv，不进入仿真），全部用例只做命令
构造/参数面断言，不运行 MuJoCo 仿真。
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp import collect_fig_assets as fig_assets

#: 正常 V12 配置消费的 R1D 机器人参数（robot/runtime/racket 三件套）。
_R1D_ROBOT_ARGS = [
    "--robot-config", "configs/robots/r1d_right.yaml",
    "--runtime-config", "configs/robots/r1d_v12_runtime_right.yaml",
    "--racket-config", "configs/rackets/blade100_v9_reference.yaml",
]

#: 旧固定任务命令参数名（迁移后不得再由本消费者生成）。
_LEGACY_FLAG = "--sim-task-config"

#: 固定案例的原生任务配置（阶段 3 右固定案例的 V12 原生表达）。
_FIXED_TASK_CONFIG = "configs/r1d_v12_fixed_right.yaml"

#: fixed 配置面：配套 legacy runtime 提供旧圆盘五项球拍物理，故不传
#: ``--racket-config``（见 configs/r1d_v12_fixed_right.yaml 文件头“配套调用”）。
_R1D_FIXED_CONFIG = {
    "robot_config": "configs/robots/r1d_right.yaml",
    "runtime_config": "configs/robots/r1d_sim_runtime_right.yaml",
    "task_config": _FIXED_TASK_CONFIG,
    "racket_config": None,
}

#: 默认配置面（无 task_config）：注册表 runtime/task + Blade 球拍档案。
_R1D_DEFAULT_CONFIG = {
    "robot_config": "configs/robots/r1d_right.yaml",
    "runtime_config": "configs/robots/r1d_v12_runtime_right.yaml",
    "task_config": None,
    "racket_config": "configs/rackets/blade100_v9_reference.yaml",
}


def _r1d_cmd_for(target: dict[str, object], tmp_path: Path) -> list[str]:
    """按 ``_TARGETS_R1D`` 条件参数构造一条 R1D 图资产命令。"""
    return fig_assets.build_episode_cmd(
        dict(target["params"]),  # type: ignore[arg-type]
        robot_args=_R1D_ROBOT_ARGS,
        is_r1d=True,
        output_dir=tmp_path / "out",
    )


def _fixed_robot_args() -> list[str]:
    """固定案例的机器人配置透传参数（显式 legacy runtime + 原生 task 文件）。"""
    return fig_assets.build_robot_args(
        _R1D_FIXED_CONFIG["robot_config"],
        _R1D_FIXED_CONFIG["runtime_config"],
        _R1D_FIXED_CONFIG["racket_config"],
        False,
        task_config=_R1D_FIXED_CONFIG["task_config"],
    )


def _production_resolve(cmd: list[str]) -> object:
    """用生产 V12 CLI 入口实际解析最终构造的命令。

    去掉 argv 的解释器/脚本前缀后，按 V12 入口的
    ``parse_args`` → ``_parse_task_overrides`` → ``_explicit_cli_actions``
    → ``resolve_v12_config`` 路径解析（与真实子进程完全同一入口，不跑仿真）。
    """
    from scripts import rm65_mpc_v12
    from src.sim.configuration.resolution import resolve_v12_config

    argv = [str(token) for token in cmd[2:]]
    parser = rm65_mpc_v12._build_parser()
    args = parser.parse_args(argv)
    # 生产 main 在解析后把 --task-overrides 列表转成点路径映射再交给配置层。
    args.task_overrides = rm65_mpc_v12._parse_task_overrides(
        args.task_overrides)
    explicit = rm65_mpc_v12._explicit_cli_actions(parser, argv)
    return resolve_v12_config(args, explicit)


def test_parser_retires_legacy_fixed_task_option() -> None:
    """CLI 参数面不再暴露旧固定任务命令；正常 V12 配置参数仍在。"""
    parser = fig_assets._build_parser()
    options = {opt for action in parser._actions for opt in action.option_strings}
    assert _LEGACY_FLAG not in options
    assert {"--robot-config", "--runtime-config", "--racket-config",
            "--output", "--data-root"} <= options


def test_legacy_fixed_task_option_rejected() -> None:
    """显式传旧命令必须由 argparse 拒绝（退出码 2），不得静默降级。"""
    with pytest.raises(SystemExit) as excinfo:
        fig_assets.main([_LEGACY_FLAG, "configs/r1d_sim_right.yaml"])
    assert excinfo.value.code == 2


def test_fixed_task_plumbing_removed() -> None:
    """``FIXED_TASK_CONFLICT_KEYS`` 与 ``fixed_task`` 形参均已删除。"""
    assert not hasattr(fig_assets, "FIXED_TASK_CONFLICT_KEYS")
    for func in (fig_assets.build_episode_cmd, fig_assets.run_episode,
                 fig_assets.collect_series, fig_assets.scan_npz):
        assert "fixed_task" not in inspect.signature(func).parameters


def test_r1d_commands_use_native_config_without_legacy_flag(
    tmp_path: Path,
) -> None:
    """四类 R1D 目标命令：正常 V12 配置 + --output，不含旧命令/旧 dump。"""
    assert len(fig_assets._TARGETS_R1D) == 4
    for target in fig_assets._TARGETS_R1D:
        cmd = _r1d_cmd_for(target, tmp_path)
        assert _LEGACY_FLAG not in cmd, target["name"]
        # 正常 V12 配置消费：显式机器人/运行参数 + 产物目录。
        for flag in ("--robot-config", "--runtime-config", "--racket-config"):
            assert flag in cmd, (target["name"], flag)
        assert cmd[cmd.index("--output") + 1] == str(tmp_path / "out")
        # R1D 不使用 RM65 的 --dump-trajectory。
        assert "--dump-trajectory" not in cmd, target["name"]
        # 现有 _TARGETS_R1D 条件参数保持：正常 V12 发球 flag。
        assert "--serve-box" in cmd, target["name"]
        assert cmd[cmd.index("--ball-speed") + 1] == "9"


def test_r1d_target_conditional_overrides_kept(tmp_path: Path) -> None:
    """R1D 扰动/噪声目标继续用 --task-overrides 表达（条件参数不变）。"""
    by_name = {target["name"]: target for target in fig_assets._TARGETS_R1D}
    expected = {
        "a_hit_clean": [],
        "b_hit_space_perturb": [
            "mpc.space_perturb_m=0.1",
            "mpc.spatial_perturb_target=hitpoint",
        ],
        "c_miss_combined_perturb": [
            "mpc.time_perturb_s=0.05",
            "mpc.space_perturb_m=0.2",
        ],
        "d_hit_noise_kf": [
            "perception.obs_noise_pos=0.02",
            "perception.obs_noise_vel=0.2",
            "perception.obs_use_kf=true",
        ],
    }
    assert set(by_name) == set(expected)
    for name, overrides in expected.items():
        cmd = _r1d_cmd_for(by_name[name], tmp_path)
        actual = [cmd[i + 1] for i, tok in enumerate(cmd)
                  if tok == "--task-overrides"]
        assert actual == overrides, name


def test_rm65_default_command_unchanged(tmp_path: Path) -> None:
    """RM65 默认路径保持旧行为：--dump-trajectory，且无 R1D 配置参数。"""
    cmd = fig_assets.build_episode_cmd(
        dict(fig_assets.BASE_9MS),
        dump_path=tmp_path / "traj.npz",
    )
    assert "--dump-trajectory" in cmd
    assert cmd[cmd.index("--dump-trajectory") + 1] == str(tmp_path / "traj.npz")
    assert "--robot-config" not in cmd
    assert "--runtime-config" not in cmd
    assert "--output" not in cmd
    assert _LEGACY_FLAG not in cmd


def test_production_source_does_not_emit_legacy_flag() -> None:
    """生产源码不再把旧命令拼进 argv（仅 docstring 说明可保留该词）。"""
    source = Path(fig_assets.__file__).read_text(encoding="utf-8")
    assert f'"{_LEGACY_FLAG}"' not in source
    assert f"'{_LEGACY_FLAG}'" not in source


def test_main_r1d_timing_flow_forwards_native_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """端到端：main() 的 R1D 计时序列把正常 V12 配置转发给子进程。

    用假 V12 脚本记录 argv 并输出结果行；只验证命令面与目录/产物写入，
    不运行 MuJoCo 仿真。断言 R1D 计时命令不含旧固定任务命令、不含 RM65
    专属 ``--dump-step-*``/``--async-replan``，配置/输出目录原样透传。
    """
    import json

    argv_dump = tmp_path / "argv.json"
    fake_v12 = tmp_path / "fake_v12.py"
    fake_v12.write_text(
        "import json, os, sys\n"
        "out = os.environ['FAKE_V12_ARGV_OUT']\n"
        "old = json.loads(open(out, encoding='utf-8').read()) "
        "if os.path.exists(out) else []\n"
        "old.append(sys.argv[1:])\n"
        "open(out, 'w', encoding='utf-8').write(json.dumps(old))\n"
        "print('REPLAN step=0 k_hit=-1 iters=40 horizon=80 t=5ms')\n"
        "print('__RESULT__: hit_type=miss pos_error=0.1')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(fig_assets, "V12", fake_v12)
    monkeypatch.setenv("FAKE_V12_ARGV_OUT", str(argv_dump))

    out_dir = tmp_path / "exp18_fig_assets"
    code = fig_assets.main([
        "--timing-episodes", "1",
        "--async-episodes", "0",
        "--skip-npz",
        "--seed-start", "1",
        "--data-root", str(tmp_path / "data"),
        "--output", str(out_dir),
        "--robot-config", "configs/robots/r1d_right.yaml",
        "--runtime-config", "configs/robots/r1d_v12_runtime_right.yaml",
        "--racket-config", "configs/rackets/blade100_v9_reference.yaml",
        "--position-mode",
    ])
    assert code == 0

    timing = json.loads((out_dir / "timing.json").read_text(encoding="utf-8"))
    assert timing["is_r1d"] is True
    robot_args = timing["robot_args"]
    for flag in ("--robot-config", "--runtime-config", "--racket-config",
                 "--position-mode"):
        assert flag in robot_args
    assert _LEGACY_FLAG not in robot_args

    runs = json.loads(argv_dump.read_text(encoding="utf-8"))
    assert len(runs) == 1
    run_argv = runs[0]
    assert _LEGACY_FLAG not in run_argv
    for flag in ("--robot-config", "--runtime-config", "--racket-config",
                 "--serve-box", "--no-plot", "--log-level"):
        assert flag in run_argv, flag
    # R1D 计时：不传 RM65 专属耗时 dump / async 参数。
    assert "--dump-step-timing" not in run_argv
    assert "--dump-step-latencies" not in run_argv
    assert "--async-replan" not in run_argv
    # 单 episode 输出目录透传为 --output（R1D 产物路径），不传 dump。
    assert "--output" in run_argv
    assert "--dump-trajectory" not in run_argv
    assert run_argv[run_argv.index("--output") + 1].endswith(
        "sync_seed01")
    # 计时日志按真实输出目录落盘。
    assert (out_dir / "raw" / "timing_logs" / "sync_seed01.log").is_file()


# ---------------------------------------------------------------------------
# R1-SPEC-01：原生 --task-config 透传与 fixed 来球模式选择
# ---------------------------------------------------------------------------


def test_parser_exposes_native_task_config_option() -> None:
    """CLI 暴露 ``--task-config``（Path 类型中文 help），旧命令仍被拒绝。"""
    parser = fig_assets._build_parser()
    action = next(
        item for item in parser._actions
        if "--task-config" in item.option_strings
    )
    assert action.dest == "task_config"
    assert action.type is Path
    assert action.help and "任务覆盖" in action.help
    parsed = parser.parse_args(["--task-config", _FIXED_TASK_CONFIG])
    assert parsed.task_config == Path(_FIXED_TASK_CONFIG)
    assert _LEGACY_FLAG not in {
        option for item in parser._actions for option in item.option_strings
    }


def test_fixed_task_config_command_resolves_in_production(
    tmp_path: Path,
) -> None:
    """fixed 配置经生产解析器实际解析：来球/预算/球拍事实逐项对应。"""
    # main 的 fixed/非 fixed 判定只解析配置面一次。
    assert fig_assets.resolve_serve_mode(**_R1D_FIXED_CONFIG) == "fixed"

    params = fig_assets.serve_params_for_mode(
        {**fig_assets._TARGETS_R1D[0]["params"], "--seed": 1},  # type: ignore[arg-type]
        fixed_serve=True,
    )
    cmd = fig_assets.build_episode_cmd(
        params,
        robot_args=_fixed_robot_args(),
        is_r1d=True,
        output_dir=tmp_path / "out",
        fixed_serve=True,
    )
    # --task-config 原样透传；fixed 来球由配置定义，不注入默认 serve 采样 CLI。
    assert cmd[cmd.index("--task-config") + 1] == _FIXED_TASK_CONFIG
    assert "--serve-box" not in cmd
    assert "--ball-speed" not in cmd
    assert "--no-plot" in cmd
    assert _LEGACY_FLAG not in cmd

    config = _production_resolve(cmd)
    assert config.serve_config["mode"] == "fixed"
    np.testing.assert_allclose(
        config.serve_config["initial_position"], [0.3, -0.6, 2.2])
    np.testing.assert_allclose(
        config.serve_config["initial_velocity"], [-11.5, -0.3, 4.25])
    assert config.runtime_overrides.get("max_steps") == 900
    assert config.mpc_config["total_horizon"] == 270
    assert config.task_path is not None
    assert config.task_path.name == Path(_FIXED_TASK_CONFIG).name
    # 显式 legacy runtime 的旧圆盘五项是球拍唯一来源：不注入注册表 Blade。
    assert config.racket_path is None
    assert config.sources.get("racket_source") == "runtime-legacy-racket"
    runtime = yaml.safe_load(
        (ROOT / "configs" / "robots" / "r1d_sim_runtime_right.yaml")
        .read_text(encoding="utf-8")
    )
    scene = runtime["scene"]
    assert scene["racket_radius"] == 0.12
    assert scene["racket_mass"] == 0.30
    assert scene["racket_half_thickness"] == 0.005


def test_default_command_keeps_random_sampling_behaviour(
    tmp_path: Path,
) -> None:
    """默认（无 task_config）保留 BASE_9MS 随机采样，配置面来球为 target_box。"""
    # fixed 判定用配置面：注册表任务 → target_box（非 fixed）。
    assert fig_assets.resolve_serve_mode(**_R1D_DEFAULT_CONFIG) == "target_box"

    cmd = fig_assets.build_episode_cmd(
        dict(fig_assets.BASE_9MS),
        robot_args=_R1D_ROBOT_ARGS,
        is_r1d=True,
        output_dir=tmp_path / "out",
    )
    assert "--task-config" not in cmd
    assert "--serve-box" in cmd
    assert cmd[cmd.index("--ball-speed") + 1] == "9"
    assert "--no-plot" in cmd

    # 完整命令的生产解析：显式 --serve-box 的 CLI 优先级不变（非 fixed 随机
    # 采样）；这才是与改动前逐字一致的默认行为。
    config = _production_resolve(cmd)
    assert config.serve_config["mode"] == "serve_box"
    assert config.runtime_overrides.get("max_steps") is None
    assert config.mpc_config["total_horizon"] != 270


def test_fixed_serve_explicit_mix_rejected(tmp_path: Path) -> None:
    """fixed 与显式发球采样 CLI 混用必须拒绝（脚本 helper / 生产解析器）。"""
    # 脚本 helper：fixed 模式下还有其它显式采样参数 → ValueError，不静默丢弃。
    with pytest.raises(ValueError, match="serve.mode=fixed"):
        fig_assets.serve_params_for_mode(
            {**fig_assets.BASE_9MS, "--no-bounce": None}, fixed_serve=True)

    # 生产解析器：fixed 配置 + 目标默认 serve CLI 原样同现 → 拒绝（真实消息）。
    unfiltered = fig_assets.build_episode_cmd(
        dict(fig_assets._TARGETS_R1D[0]["params"]),  # type: ignore[arg-type]
        robot_args=_fixed_robot_args(),
        is_r1d=True,
        output_dir=tmp_path / "out",
    )
    assert "--serve-box" in unfiltered
    with pytest.raises(ValueError, match=r"显式 --serve-box 与之冲突"):
        _production_resolve(unfiltered)


def test_fixed_mode_all_r1d_targets_generate_legal_commands(
    tmp_path: Path,
) -> None:
    """fixed 模式下 4 类 R1D 目标命令均合法（含 task-overrides 三目标）。"""
    assert len(fig_assets._TARGETS_R1D) == 4
    expected_overrides = {
        "a_hit_clean": [],
        "b_hit_space_perturb": [
            "mpc.space_perturb_m=0.1",
            "mpc.spatial_perturb_target=hitpoint",
        ],
        "c_miss_combined_perturb": [
            "mpc.time_perturb_s=0.05",
            "mpc.space_perturb_m=0.2",
        ],
        "d_hit_noise_kf": [
            "perception.obs_noise_pos=0.02",
            "perception.obs_noise_vel=0.2",
            "perception.obs_use_kf=true",
        ],
    }
    by_name = {target["name"]: target for target in fig_assets._TARGETS_R1D}
    assert set(by_name) == set(expected_overrides)
    for name, overrides in expected_overrides.items():
        params = fig_assets.serve_params_for_mode(
            {**by_name[name]["params"], "--seed": 1},  # type: ignore[arg-type]
            fixed_serve=True,
        )
        cmd = fig_assets.build_episode_cmd(
            params,
            robot_args=_fixed_robot_args(),
            is_r1d=True,
            output_dir=tmp_path / name,
            fixed_serve=True,
        )
        assert "--serve-box" not in cmd, name
        assert "--ball-speed" not in cmd, name
        assert "--no-plot" in cmd, name
        actual = [cmd[i + 1] for i, token in enumerate(cmd)
                  if token == "--task-overrides"]
        assert actual == overrides, name

        config = _production_resolve(cmd)
        assert config.serve_config["mode"] == "fixed", name
        assert config.runtime_overrides.get("max_steps") == 900, name
        if name == "c_miss_combined_perturb":
            assert config.mpc_config["time_perturb_s"] == 0.05
            assert config.mpc_config["space_perturb_m"] == 0.2
        if name == "d_hit_noise_kf":
            assert config.perception_config["obs_noise_pos"] == 0.02
            assert config.perception_config["obs_noise_vel"] == 0.2
            assert config.perception_config["obs_use_kf"] is True


def _fake_v12_script(tmp_path: Path) -> Path:
    """写入只记录 argv 并输出结果行的假 V12 脚本（不进入仿真）。"""
    fake = tmp_path / "fake_v12.py"
    fake.write_text(
        "import json, os, sys\n"
        "out = os.environ['FAKE_V12_ARGV_OUT']\n"
        "old = json.loads(open(out, encoding='utf-8').read()) "
        "if os.path.exists(out) else []\n"
        "old.append(sys.argv[1:])\n"
        "open(out, 'w', encoding='utf-8').write(json.dumps(old))\n"
        "print('REPLAN step=0 k_hit=-1 iters=40 horizon=80 t=5ms')\n"
        "print('__RESULT__: hit_type=miss pos_error=0.1')\n",
        encoding="utf-8",
    )
    return fake


def test_main_fixed_task_config_forwarded_and_serve_defaults_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main() R1D fixed：--task-config 透传，计时命令不注入默认 serve 采样。"""
    argv_dump = tmp_path / "argv.json"
    monkeypatch.setattr(fig_assets, "V12", _fake_v12_script(tmp_path))
    monkeypatch.setenv("FAKE_V12_ARGV_OUT", str(argv_dump))

    out_dir = tmp_path / "exp18_fig_assets_fixed"
    code = fig_assets.main([
        "--timing-episodes", "1",
        "--async-episodes", "0",
        "--skip-npz",
        "--seed-start", "1",
        "--data-root", str(tmp_path / "data"),
        "--output", str(out_dir),
        "--robot-config", _R1D_FIXED_CONFIG["robot_config"],
        "--runtime-config", _R1D_FIXED_CONFIG["runtime_config"],
        "--task-config", _FIXED_TASK_CONFIG,
    ])
    assert code == 0

    timing = json.loads((out_dir / "timing.json").read_text(encoding="utf-8"))
    assert timing["is_r1d"] is True
    assert timing["serve_mode"] == "fixed"
    assert timing["config"] == {"--no-plot": None}
    assert _FIXED_TASK_CONFIG in timing["robot_args"]
    assert _LEGACY_FLAG not in timing["robot_args"]

    runs = json.loads(argv_dump.read_text(encoding="utf-8"))
    assert len(runs) == 1
    run_argv = runs[0]
    assert _LEGACY_FLAG not in run_argv
    assert run_argv[run_argv.index("--task-config") + 1] == _FIXED_TASK_CONFIG
    assert run_argv[run_argv.index("--runtime-config") + 1] == (
        _R1D_FIXED_CONFIG["runtime_config"])
    assert "--serve-box" not in run_argv
    assert "--ball-speed" not in run_argv
    assert "--no-plot" in run_argv
    assert "--output" in run_argv
    assert run_argv[run_argv.index("--output") + 1].endswith("sync_seed01")


def test_main_rejects_task_config_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """`--task-config` 脱离 R1D 机器人时 fail-fast（生产解析器语义，退出 2）。"""
    with pytest.raises(SystemExit) as excinfo:
        fig_assets.main([
            "--task-config", _FIXED_TASK_CONFIG,
            "--output", str(tmp_path / "out"),
        ])
    assert excinfo.value.code == 2
    assert "必须与 --robot-config 同时提供" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        fig_assets.main([
            "--task-config", _FIXED_TASK_CONFIG,
            "--robot-config", "configs/robots/rm65.yaml",
            "--output", str(tmp_path / "out"),
        ])
    assert excinfo.value.code == 2
    assert "--task-config" in capsys.readouterr().err
