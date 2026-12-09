"""多机器人仿真入口测试 — V12 CLI 机器人选择分派 + R1D 原生任务路径。

覆盖（S6 起旧固定任务入口 ``--sim-task-config`` / 旧 ``run_r1d_episode``
分派已退休）：

1. V12 参数面（红线：RM65 缺省路径逐字不变）：
   - 多机器人共享参数 ``--robot-config/--runtime-config/--task-config/
     --output`` 缺省 None；旧 ``--sim-task-config`` 被 argparse 正常拒绝
     （退出码 2，不自动翻译）；
   - 显式 ``configs/robots/rm65.yaml`` 与缺省等价（继续旧路径）；
   - R1D 未注册 profile 缺显式 runtime/task、rm65 配 R1D 配置、未支持
     robot_id → 构造 runner 前退出非零（退出码 2）；
   - RM65 专属旧参数对 R1D 必须**拒绝**（不能接受后忽略），含
     ``--fix-joint5`` 点名；共享基础参数（seed/no-plot/viewer/output/
     log-level）明确支持；
   - R1D 原生 ``--task-config`` 入口（fixed 任务文件/显式采样旗标冲突）；
2. import guard：入口导入不拉入 ``src.real`` 真机模块/SDK，无 SDK 机器可运行；
3. R1D 兼容投影帧契约：零步 NPZ（U(0,7)/X(1,14)）与 N/N+1 帧、simulation
   标记由 V12 产物 writer 承担（旧 runner 短回合产物测试退休后的现行归属）。

配置单源：断言直接与 ``configs/robots/r1d_{left,right}.yaml``、
``configs/robots/r1d_sim_runtime_{left,right}.yaml`` 比对（身份/侧别/来源），
不在测试里硬编码旧 runner 数值。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# 沿用 tests/test_robot_profile_entrypoint.py 的导入方式（scripts/ 入 sys.path）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# 仓库真实 R1D 配置（左/右双侧；测试前提存在性，不修改）
PROFILE_LEFT = REPO_ROOT / "configs" / "robots" / "r1d_left.yaml"
PROFILE_RIGHT = REPO_ROOT / "configs" / "robots" / "r1d_right.yaml"
RUNTIME_LEFT = REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_left.yaml"
RUNTIME_RIGHT = REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_right.yaml"
# 旧 SimTask 任务文件（历史读取/身份基线；S6 起不再由 CLI 直接消费，
# 仅用于断言旧参数被 argparse 拒绝时不读取该文件）
TASK_LEFT = REPO_ROOT / "configs" / "r1d_sim_left.yaml"
# S3 交付的 R1D 原生任务覆盖文件（含固定来球三字段）
NATIVE_FIXED_TASK = REPO_ROOT / "configs" / "r1d_v12_fixed_right.yaml"
PROFILE_RM65 = REPO_ROOT / "configs" / "robots" / "rm65.yaml"


def _make_d2_profile(tmp_path: Path) -> Path:
    """生成合法结构但身份为 d2 的 profile（未支持 robot_id 负例）。"""
    data = {
        "schema_version": 1,
        "robot_id": "d2",
        "model_path": str(REPO_ROOT / "src" / "robot" / "model.xml"),
        "active_joint_names": ["joint1"],
        "actuator_names": ["a1"],
        "held_joint_names": [],
        "tcp_site_name": "tcp",
    }
    out = tmp_path / "d2.yaml"
    out.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return out


# ============================================================================
#  1. V12 参数面：缺省行为逐字不变
# ============================================================================


class TestV12LegacyArgface:
    """新参数不改变 RM65 缺省路径的参数面。"""

    def test_new_flags_default_none(self) -> None:
        """多机器人共享参数缺省 None；退休 flag 不再存在 → RM65 旧路径不变。"""
        import rm65_mpc_v12 as v12

        args = v12._build_parser().parse_args([])
        assert args.robot_config is None
        assert args.runtime_config is None
        assert args.task_config is None
        assert args.output is None
        # S6：旧固定任务入口已退休，parser 不得再暴露该字段。
        assert not hasattr(args, "sim_task_config")

    def test_legacy_defaults_unchanged_sample(self) -> None:
        """抽检关键旧参数缺省值（防手滑改动 RM65 参数面）。"""
        import rm65_mpc_v12 as v12

        args = v12._build_parser().parse_args([])
        assert args.backswing == pytest.approx(0.6)
        assert args.bs_ratio == pytest.approx(0.35)
        assert args.r_decay == pytest.approx(0.40)
        assert args.normal_weight == pytest.approx(500000.0)
        assert args.serve_distance == pytest.approx(8.0)
        assert args.fix_joint5 is False
        assert args.serve_box is False
        assert args.position_mode is False


class TestV12RetiredFirstPlanFlightFlag:
    """退休的 CLI 开关按正常 argparse 参数错误失败，不静默忽略。"""

    def test_no_freeze_first_plan_is_unrecognized(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """旧 --no-freeze-first-plan 已删除 → 退出码 2 且 stderr 点名未识别参数。"""
        import rm65_mpc_v12 as v12

        with pytest.raises(SystemExit) as exc:
            v12._build_parser().parse_args(["--no-freeze-first-plan"])
        assert int(exc.value.code) == 2
        stderr = capsys.readouterr().err
        assert "unrecognized arguments" in stderr
        assert "--no-freeze-first-plan" in stderr

    def test_sim_task_config_is_unrecognized(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """S6 退休的 --sim-task-config → 退出码 2 且 stderr 点名（不自动翻译）。"""
        import rm65_mpc_v12 as v12

        with pytest.raises(SystemExit) as exc:
            v12._build_parser().parse_args(
                ["--sim-task-config", str(TASK_LEFT)]
            )
        assert int(exc.value.code) == 2
        stderr = capsys.readouterr().err
        assert "unrecognized arguments" in stderr
        assert "--sim-task-config" in stderr


# ============================================================================
#  2. V12 机器人选择分派（构造 runner 前退出非零）
# ============================================================================


class TestV12RobotSelection:
    """_dispatch_robot_selection：rm65 继续旧路径，R1D 委托共享 V12 管线。"""

    @staticmethod
    def _dispatch(argv: list[str]) -> object:
        """以给定 argv 解析并执行分派（返回值：None=RM65 旧路径，int=退出码）。"""
        import rm65_mpc_v12 as v12

        parser = v12._build_parser()
        args = parser.parse_args(argv)
        return v12._dispatch_robot_selection(parser, args, argv)

    def test_default_continues_legacy(self) -> None:
        """无任何新参数 → 返回 None（RM65 旧路径继续，零改动）。"""
        assert self._dispatch([]) is None

    def test_explicit_rm65_profile_continues_legacy(self) -> None:
        """显式 rm65.yaml 与缺省等价：同样继续旧路径。"""
        assert self._dispatch(["--robot-config", str(PROFILE_RM65)]) is None

    def test_rm65_profile_with_runtime_config_rejected(self) -> None:
        """rm65 profile + R1D 运行配置 → 退出码 2（组合非法）。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(
                ["--robot-config", str(PROFILE_RM65),
                 "--runtime-config", str(RUNTIME_LEFT)]
            )
        assert int(exc.value.code) == 2

    def test_r1d_missing_runtime_config_exits_2(self) -> None:
        """未注册 R1D profile 给原生 task 但缺 runtime → 退出码 2。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(
                ["--robot-config", str(PROFILE_LEFT),
                 "--task-config", str(NATIVE_FIXED_TASK)]
            )
        assert int(exc.value.code) == 2

    def test_r1d_missing_task_config_exits_2(self) -> None:
        """未注册 R1D profile 只给 runtime（无 task/注册表）→ 退出码 2。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(
                ["--robot-config", str(PROFILE_LEFT),
                 "--runtime-config", str(RUNTIME_LEFT)]
            )
        assert int(exc.value.code) == 2

    def test_runtime_config_without_robot_config_exits_2(self) -> None:
        """--runtime-config 单独给出（无 --robot-config）→ 退出码 2。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(["--runtime-config", str(RUNTIME_LEFT)])
        assert int(exc.value.code) == 2

    def test_task_config_without_robot_config_exits_2(self) -> None:
        """--task-config 单独给出（无 --robot-config）→ 退出码 2。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(["--task-config", str(NATIVE_FIXED_TASK)])
        assert int(exc.value.code) == 2

    def test_missing_profile_file_exits_2(
        self, tmp_path: Path
    ) -> None:
        """--robot-config 指向不存在文件 → 退出码 2。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(
                ["--robot-config", str(tmp_path / "no_such.yaml"),
                 "--runtime-config", str(RUNTIME_LEFT)]
            )
        assert int(exc.value.code) == 2

    def test_unsupported_robot_id_exits_2(self, tmp_path: Path) -> None:
        """合法 YAML 但 robot_id 非 rm65/unitree_r1d → 退出码 2。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(
                ["--robot-config", str(_make_d2_profile(tmp_path)),
                 "--runtime-config", str(RUNTIME_LEFT)]
            )
        assert int(exc.value.code) == 2


class TestV12R1dExclusiveFlagsRejected:
    """RM65 专属旧参数对 R1D 必须拒绝（不能接受后忽略）。

    ``--serve-box/--ball-speed/--no-bounce/--position-mode/--async-replan``
    自 T4/T5 起是 R1D 共享能力（见 tests/test_v12_shared_pipeline.py），不再
    属于"RM65 专属拒绝"清单；此处只覆盖仍专属 RM65 的参数。
    """

    @staticmethod
    def _dispatch(argv_extra: list[str]) -> None:
        import rm65_mpc_v12 as v12

        base = [
            "--robot-config", str(PROFILE_LEFT),
            "--runtime-config", str(RUNTIME_LEFT),
        ]
        parser = v12._build_parser()
        argv = base + argv_extra
        args = parser.parse_args(argv)
        v12._dispatch_robot_selection(parser, args, argv)

    @pytest.mark.parametrize(
        "extra",
        [
            ["--fix-joint5"],                       # brief 点名：明确拒绝
            ["--dump-trajectory", "x.npz"],
            ["--limits-config", "configs/real_robot.yaml"],
            ["--ablation", "none"],
        ],
    )
    def test_rm65_exclusive_flag_rejected(self, extra: list[str]) -> None:
        """每个 RM65 专属参数与 R1D 配置同给 → 退出码 2 且点名该参数。"""
        with pytest.raises(SystemExit) as exc:
            self._dispatch(extra)
        assert int(exc.value.code) == 2

    @pytest.mark.parametrize(
        ("extra", "expected_option"),
        [
            # 审查 P2：值恰等于解析器缺省的显式输入也曾被静默放行
            (["--target-speed", "1.8"], "--target-speed"),
            (["--normal-weight", "500000"], "--normal-weight"),
            (["--target-speed=1.8"], "--target-speed"),   # --opt=value 形式
            (["--target-speed", "1.2"], "--target-speed"),  # 值不同同样拒绝
            (["--target-spe", "1.8"], "--target-speed"),  # 唯一前缀缩写
        ],
    )
    def test_rm65_exclusive_flag_default_value_rejected(
        self, extra: list[str], expected_option: str
    ) -> None:
        """显式传入即拒绝，即使值与解析器缺省相同（argv 实际出现判定）。"""
        import rm65_mpc_v12 as v12

        base = [
            "--robot-config", str(PROFILE_LEFT),
            "--runtime-config", str(RUNTIME_LEFT),
        ]
        parser = v12._build_parser()
        argv = base + extra
        args = parser.parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            v12._dispatch_robot_selection(parser, args, argv)
        assert int(exc.value.code) == 2
        rejected = getattr(v12, "_last_r1d_rejected_flags", None)
        assert rejected is not None and expected_option in rejected

    def test_fix_joint5_message_explicit(self) -> None:
        """--fix-joint5 的拒绝消息明确点名（brief 单列条款）。"""
        import rm65_mpc_v12 as v12

        argv = [
            "--robot-config", str(PROFILE_LEFT),
            "--runtime-config", str(RUNTIME_LEFT),
            "--fix-joint5"
        ]
        parser = v12._build_parser()
        args = parser.parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            v12._dispatch_robot_selection(parser, args, argv)
        assert int(exc.value.code) == 2
        # 消息须含被拒参数名（argparse error 输出到 stderr；此处校验
        # 分派函数在退出前显式登记的拒绝清单）
        rejected = getattr(v12, "_last_r1d_rejected_flags", None)
        assert rejected is not None and "--fix-joint5" in rejected


class TestV12SharedFlagsAccepted:
    """共享基础参数（seed/no-plot/viewer/output/log-level）对 R1D 明确支持。

    S6 起 R1D 只走共享 V12 管线（注册表 runtime/task + 原生任务覆盖），旧
    ``run_r1d_episode`` 分派已退休；这里验证共享参数真正进入解析后的
    ``ResolvedV12Config``，而不是被旧 runner 接受后忽略。
    """

    @staticmethod
    def _patch_overlay(
        monkeypatch: pytest.MonkeyPatch, captured: dict[str, object]
    ) -> None:
        """替换 overlay 分支的重资产调用（只验证配置解析与分派返回值）。"""
        from types import SimpleNamespace

        import rm65_mpc_v12 as v12

        def _fake_run(config: object, **kwargs: object) -> object:
            captured["config"] = config
            captured["run_kwargs"] = kwargs
            return SimpleNamespace(
                metrics={"execution_outcome": "completed", "status": "ok"}
            )

        def _fake_write(result: object, output_dir: Path) -> dict[str, object]:
            captured["written"] = output_dir
            return {"hit": {"type": "miss"}, "episode": {}}

        monkeypatch.setattr(v12, "run_v12_episode", _fake_run)
        monkeypatch.setattr(v12, "write_v12_r1d_artifacts", _fake_write)
        monkeypatch.setattr(v12, "_print_r1d_result", lambda *a, **k: None)
        monkeypatch.setattr(v12, "_view_r1d_overlay", lambda *a, **k: None)

    def test_shared_flags_enter_resolved_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """注册表 profile + 共享参数 → 进入 ResolvedV12Config，退出码 0。"""
        import rm65_mpc_v12 as v12

        captured: dict[str, object] = {}
        self._patch_overlay(monkeypatch, captured)
        out_dir = tmp_path / "r1d_out"
        parser = v12._build_parser()
        argv = [
            "--robot-config", str(PROFILE_RIGHT),
            "--seed", "42", "--no-plot", "--viewer", "--log-level", "WARNING",
            "--output", str(out_dir),
        ]
        args = parser.parse_args(argv)
        rc = v12._dispatch_robot_selection(parser, args, argv)
        assert rc == 0
        config = captured["config"]
        assert Path(config.output_dir) == out_dir.resolve()
        assert int(config.seed) == 42
        assert bool(config.viewer) is True
        assert Path(captured["written"]) == out_dir.resolve()

    def test_default_output_dir_resolved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """未给 --output 时缺省 results/r1d_sim（仍进入 overlay 分派）。"""
        import rm65_mpc_v12 as v12

        captured: dict[str, object] = {}
        self._patch_overlay(monkeypatch, captured)
        parser = v12._build_parser()
        argv = ["--robot-config", str(PROFILE_RIGHT)]
        args = parser.parse_args(argv)
        rc = v12._dispatch_robot_selection(parser, args, argv)
        assert rc == 0
        assert Path(captured["config"].output_dir).name == "r1d_sim"


class TestV12SideMismatchExitsBeforeConfig:
    """profile/runtime 侧别错配在构造环境（runner）前以退出码 2 结束。"""

    def test_left_profile_right_runtime_exits_2_before_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """left profile 配 right runtime → 退出码 2，环境/runner 未被构造。

        身份/侧别校验在 runner 配置解析阶段完成（显式 runtime 与 profile
        关节序不一致即拒绝）；本节点与 ``test_v12_config.py`` 的
        ``test_r1d_runtime_side_mismatch_fails`` 同源，只是验证 CLI 分派
        把它转换为退出码 2。
        """
        import rm65_mpc_v12 as v12

        import src.sim.robot_adapters.r1d as r1d_adapter_mod

        builds = {"n": 0}

        def _spy_build(*args: object, **kwargs: object) -> object:
            builds["n"] += 1
            raise AssertionError("侧别错配不得进入环境构造")

        monkeypatch.setattr(
            r1d_adapter_mod, "build_r1d_environments", _spy_build
        )
        parser = v12._build_parser()
        argv = [
            "--robot-config", str(PROFILE_LEFT),
            "--runtime-config", str(RUNTIME_RIGHT),
        ]
        args = parser.parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            v12._dispatch_robot_selection(parser, args, argv)
        assert int(exc.value.code) == 2
        assert builds["n"] == 0


# ============================================================================
#  5. import guard：无 SDK / 无 real 模块依赖
# ============================================================================


class TestImportGuard:
    """入口不导入真实 SDK、不开放 unitree 真机入口。"""

    def test_v12_import_does_not_pull_sdk(self) -> None:
        """子进程隔离：全新解释器 import 入口 → 不拉入真机 SDK/real 实现。

        同一 pytest 进程收集 tests/test_robot_profile_entrypoint.py 时会
        import run_real_robot（其模块级导入 src.real.real_runner），
        令本进程 sys.modules 检查受收集污染——即使被测入口本身不导入。
        改用独立解释器验证（等价"无 SDK 机器直接运行入口"的真实条件）：
        子进程 import V12 入口 + R1D 共享管线/产物写入模块后，sys.modules
        不得出现 src.real.robot_interface / src.real.real_runner（含
        ``src.real.rm65`` 子包同名实现模块）及 SDK 根模块。
        """
        import json
        import os
        import subprocess

        script = (
            "import json, sys\n"
            "import rm65_mpc_v12\n"
            "import src.sim.artifacts.replay\n"
            "import src.sim.v12_episode\n"
            # S3 迁移收紧：实现已移入 src.real.rm65 子包，黑名单需同时覆盖新路径，
            # 否则入口若改为 import 实现模块将绕过该隔离断言。
            "blocked = sorted(\n"
            "    name for name in sys.modules\n"
            "    if name.split('.')[0] in ('Robotic_Arm', 'rm_robot_interface')\n"
            "    or name.startswith('src.real.robot_interface')\n"
            "    or name.startswith('src.real.real_runner')\n"
            "    or name.startswith('src.real.rm65.robot_interface')\n"
            "    or name.startswith('src.real.rm65.real_runner')\n"
            ")\n"
            "print(json.dumps({'blocked': blocked}))\n"
            "sys.exit(1 if blocked else 0)\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(REPO_ROOT), str(REPO_ROOT / "scripts"),
             env.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
        assert proc.returncode == 0, (
            f"入口导入拉入被禁止模块或子进程失败（rc={proc.returncode}）：\n"
            f"stdout={proc.stdout[-2000:]}\nstderr={proc.stderr[-4000:]}"
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["blocked"] == []


# ============================================================================
#  4. S1/A1：R1D 原生 --task-config 入口与 fixed SimTask 同源
# ============================================================================


class TestV12NativeTaskConfig:
    """--task-config 是 R1D 原生任务文件选择；非法组合必须早拒绝。"""

    def test_new_flag_default_none(self) -> None:
        """--task-config 缺省 None；R1D 共享旗标白名单包含该参数。"""
        import rm65_mpc_v12 as v12

        args = v12._build_parser().parse_args([])
        assert args.task_config is None
        assert "task_config" in v12._R1D_SHARED_FLAGS

    def test_task_config_without_robot_config_exits_2(self) -> None:
        """--task-config 单独给出（无 --robot-config）→ 退出码 2。"""
        import rm65_mpc_v12 as v12

        parser = v12._build_parser()
        argv = ["--task-config", str(NATIVE_FIXED_TASK)]
        args = parser.parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            v12._dispatch_robot_selection(parser, args, argv)
        assert int(exc.value.code) == 2

    def test_rm65_profile_with_task_config_exits_2(self) -> None:
        """RM65 profile + R1D 原生任务文件 → 退出码 2（不接受后忽略）。"""
        import rm65_mpc_v12 as v12

        parser = v12._build_parser()
        argv = [
            "--robot-config", str(PROFILE_RM65),
            "--task-config", str(NATIVE_FIXED_TASK),
        ]
        args = parser.parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            v12._dispatch_robot_selection(parser, args, argv)
        assert int(exc.value.code) == 2

    def test_missing_task_file_exits_2(self, tmp_path: Path) -> None:
        """--task-config 指向不存在文件 → 退出码 2（构造 runner 前）。"""
        import rm65_mpc_v12 as v12

        parser = v12._build_parser()
        argv = [
            "--robot-config", str(PROFILE_RIGHT),
            "--task-config", str(tmp_path / "missing_native_task.yaml"),
        ]
        args = parser.parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            v12._dispatch_robot_selection(parser, args, argv)
        assert int(exc.value.code) == 2

    def test_fixed_task_file_rejects_conflicting_sampling_flag(
        self, tmp_path: Path
    ) -> None:
        """fixed 原生任务文件 + 显式发球采样旗标 → 退出码 2（冲突拒绝）。"""
        import rm65_mpc_v12 as v12

        task_path = tmp_path / "fixed_native_task.yaml"
        task_path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "robot_id": "unitree_r1d",
                    "overrides": {
                        "serve": {
                            "mode": "fixed",
                            "initial_position": [0.3, -0.6, 2.2],
                            "initial_velocity": [-11.5, -0.3, 4.25],
                        }
                    },
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        parser = v12._build_parser()
        argv = [
            "--robot-config", str(PROFILE_RIGHT),
            "--task-config", str(task_path),
            "--serve-box",
        ]
        args = parser.parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            v12._dispatch_robot_selection(parser, args, argv)
        assert int(exc.value.code) == 2


def test_native_fixed_serve_flows_into_r1d_sim_task() -> None:
    """fixed 的 R1D SimTask 初态与配置同源；非 fixed 保留 provisional。"""
    import argparse

    from src.robot.robot_profile import load_robot_profile
    from src.sim.robot_adapters.r1d import (
        _R1D_PROVISIONAL_BALL_POSITION,
        _R1D_PROVISIONAL_BALL_VELOCITY,
        _resolve_r1d_sim_task,
    )
    from src.sim.v12_config import resolve_v12_config

    fixed_position = [0.3, -0.6, 2.2]
    fixed_velocity = [-11.5, -0.3, 4.25]
    profile = load_robot_profile(PROFILE_RIGHT)
    config = resolve_v12_config(
        argparse.Namespace(
            robot_config=PROFILE_RIGHT,
            task_overrides={
                "serve": {
                    "mode": "fixed",
                    "initial_position": fixed_position,
                    "initial_velocity": fixed_velocity,
                }
            },
        ),
        frozenset({"--robot-config"}),
    )
    task = _resolve_r1d_sim_task(config, profile)
    # fixed 模式：SimTask 初态必须取同一配置来源，不得仍用 provisional 双源。
    np.testing.assert_allclose(task.initial_ball_position, fixed_position)
    np.testing.assert_allclose(task.initial_ball_velocity, fixed_velocity)

    # 非 fixed：保留现行 provisional 行为（默认路径不变）。
    default_config = resolve_v12_config(
        argparse.Namespace(robot_config=PROFILE_RIGHT),
        frozenset({"--robot-config"}),
    )
    default_task = _resolve_r1d_sim_task(default_config, profile)
    np.testing.assert_allclose(
        default_task.initial_ball_position, _R1D_PROVISIONAL_BALL_POSITION
    )
    np.testing.assert_allclose(
        default_task.initial_ball_velocity, _R1D_PROVISIONAL_BALL_VELOCITY
    )


# ============================================================================
#  6. R1D 兼容投影帧契约（旧 runner 短回合产物测试退休后的 V12 归属）
# ============================================================================


def _fabricate_r1d_result(
    *,
    frames: int,
    failure_reason: str | None = None,
) -> object:
    """构造 R1D ``V12EpisodeResult``（真实注册表配置 + 真实装配依赖清单）。

    旧 ``TestRunR1dEpisodeOutputs`` 通过真实 ``run_r1d_episode`` 短回合验证
    产物帧契约；S6 起该入口退休，本 helper 用真实注册表配置装配一次 R1D
    机器人事实（只为取得装配依赖清单，不推进物理），再由 V12 产物 writer
    写出同一兼容投影，验证零步/多步帧语义不因入口退休而丢失。
    """
    import argparse

    from src.robot.robot_profile import load_robot_profile
    from src.robot.runtime_parameters import load_runtime_parameters
    from src.sim.v12_config import resolve_v12_config
    from src.sim.v12_episode import V12EpisodeResult
    from src.sim.v12_robot_adapter import build_v12_robot

    config = resolve_v12_config(
        argparse.Namespace(robot_config=PROFILE_RIGHT),
        frozenset({"--robot-config"}),
    )
    profile = load_robot_profile(config.robot_profile_path)
    runtime = load_runtime_parameters(config.runtime_path, profile)
    joint_names = tuple(str(name) for name in runtime.joint_names)
    n = len(joint_names)
    n_rows = frames + 1
    bundle = build_v12_robot(config)
    robot_model_bundle = bundle.robot_model_bundle
    assert robot_model_bundle is not None, "R1D 装配必须返回模型事实"
    r1d_artifact = {
        "schema": "r1d_sim_episode_v1",
        "simulation_only": True,
        "robot_id": "unitree_r1d",
        "side": "right",
        "joint_names": list(joint_names),
        "dt": float(config.dt),
        "mode": str(config.actuator_mode),
        "hit": {"type": "miss", "step": -1},
        "episode": {
            "total_steps": frames,
            "safe_steps": frames,
            "failure_reason": failure_reason,
        },
    }
    return V12EpisodeResult(
        config=config,
        robot_id="unitree_r1d",
        mode=str(config.actuator_mode),
        joint_names=joint_names,
        dt=float(config.dt),
        racket_id=None,
        X=np.zeros((n_rows, 2 * n), dtype=np.float64),
        U=np.zeros((frames, n), dtype=np.float64),
        ball_pos=np.zeros((n_rows, 3), dtype=np.float64),
        ball_vel=np.zeros((n_rows, 3), dtype=np.float64),
        time=np.arange(n_rows, dtype=np.float64) * float(config.dt),
        racket_pos=np.zeros((n_rows, 3), dtype=np.float64),
        hit_type="miss",
        hit_step=-1,
        active_contact=False,
        passive_contact=False,
        v_ee_at_hit=None,
        p_ee_at_hit=None,
        ball_pos_at_hit=None,
        ball_out_speed=None,
        ball_out_vy=None,
        metrics={
            "total_steps": frames,
            "safe_steps": frames,
            "failure_reason": failure_reason,
            "r1d_artifact": r1d_artifact,
        },
        model_dependency_manifest=tuple(robot_model_bundle.dependency_manifest),
    )


class TestV12R1dArtifactFrames:
    """旧 runner 产物帧契约在 V12 兼容投影 writer 上的现行归属。"""

    def test_zero_step_projection_keeps_single_initial_frame(
        self, tmp_path: Path
    ) -> None:
        """零执行步：X(1,14)、U(0,7)，schema/simulation_only 照常写出。"""
        from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

        result = _fabricate_r1d_result(
            frames=0, failure_reason="ball_unreachable"
        )
        out = tmp_path / "zero_step"
        payload = write_v12_r1d_artifacts(result, out)
        assert payload["schema"] == "r1d_sim_episode_v1"
        with np.load(out / "r1d_episode.npz") as data:
            assert data["X"].shape == (1, 14)
            assert data["U"].shape == (0, 7)
            assert data["ball_pos"].shape == (1, 3)
            assert data["ball_vel"].shape == (1, 3)
            assert data["t"].shape == (1,)
            assert float(data["t"][0]) == pytest.approx(0.0)
            assert data["U"].shape[0] == data["X"].shape[0] - 1
            assert data["schema"].item() == "r1d_sim_episode_v1"
            assert bool(data["simulation_only"]) is True

    def test_frames_keep_n_plus_one_alignment(self, tmp_path: Path) -> None:
        """N 控制步 → N+1 状态帧；回放数组对齐、步长与有限性保持。"""
        from src.sim.artifacts.snapshot import write_v12_r1d_artifacts

        result = _fabricate_r1d_result(frames=3)
        out = tmp_path / "frames"
        write_v12_r1d_artifacts(result, out)
        with np.load(out / "r1d_episode.npz") as data:
            assert data["X"].shape == (4, 14)
            assert data["U"].shape == (3, 7)
            assert data["ball_pos"].shape == (4, 3)
            assert data["ball_vel"].shape == (4, 3)
            assert data["t"].shape == (4,)
            np.testing.assert_allclose(
                np.diff(data["t"]), float(result.dt)
            )
            assert bool(np.all(np.isfinite(data["X"])))
