# ruff: noqa: N999
# 说明：本目录脚本按分项编号命名（与既有 test_real_robot 序号脚本一致），
# 文件名由任务清单指定，不改成合法标识符形式。
"""R1D 阶段 5B 受限速轨迹重演 CLI：自证 bundle → 连接前预检 → 受控执行。

用途：把阶段 5A 自证重演 bundle 按冻结模板做时间拉伸重采样（``speed_factor``），
先完成连接前的全轨迹限位/步长预检，再在操作员显式确认后连接 R1D 手臂执行一次
重演，并把证据写成独立 attempt 目录。``--dry-run`` 只做离线预检摘要，不连接
硬件、不创建 attempt 目录、不导入真实 SDK。

纪律（设计规格 §4.4.2 / 施工计划 S4）：

- **连接前失败一律零连接、零 attempt 目录、退出码 2**：参数用法错误、hardware
  未达 motion 门槛（未冻结）、模板/配置非法、bundle 未转换/损坏、slot 策略缺失
  或覆盖不全、轨迹预检拒绝、缺 ``--enable-motion``、非交互且未 ``--yes``。
- **``--dry-run`` 无需 ``--enable-motion``**：预检通过打印摘要后退出 0；不构造
  驱动、不建立 DDS、不导入真实 SDK、不写任何 attempt 目录。
- 真实执行只允许位置模式重演；``speed_factor<=1.0`` 只表示时间拉伸，不声称
  原速复现或实机能力已验收；异常/中断由库层走有限停止 + 断开，绝不回起始位。

退出码：``0`` = dry-run 预检通过或实机重演 ``verdict=="pass"``；``1`` =
实机重演 ``fail``/``aborted``（或执行期未预期异常）；``2`` = 连接前任何失败。

用法示例::

    # 离线预检（零连接，最常用）
    python scripts/tools/test_unitree_robot/09_trajectory_replay.py \\
        --bundle-dir results/r1d_replay_bundles/ep_0001 \\
        --hardware-config configs/robots/r1d_hardware_right.yaml \\
        --replay-config configs/robots/r1d_replay_template.yaml \\
        --slot-policies configs/robots/r1d_slot_hold_policies.yaml \\
        --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 说明：先注入同目录路径（``_common`` 会再注入仓库根），故本导入位于路径设置之后。
import _common

from src.real.r1d.diagnostics.replay_config import (
    R1DTrajectoryReplayConfig,
    build_r1d_trajectory_replay_config,
    load_r1d_replay_template,
)
from src.real.r1d.r1d_command_policy import R1DSlotHold
from src.real.r1d.r1d_config import R1DHardwareConfig
from src.real.r1d.stage5_bundle import (
    R1DReplayBundle,
    R1DStage5BundleError,
    R1DStage5ConversionError,
    load_r1d_replay_bundle,
)
from src.real.r1d.trajectory_replay import (
    R1DPlannedReplayTrajectory,
    R1DTrajectoryPrecheckError,
    plan_r1d_replay_trajectory,
    run_r1d_trajectory_replay,
)
from src.real.r1d.unitree_r1d_interface import UnitreeR1DInterface
from src.robot.robot_profile import RobotProfile


def _build_parser() -> argparse.ArgumentParser:
    """构造阶段 5B 轨迹重演 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        description=(
            "R1D 阶段 5B：加载阶段 5A 自证 bundle，做连接前全轨迹预检，"
            "经操作员确认后在真实硬件上限速重演；--dry-run 为零连接离线预检。"
        )
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        required=True,
        help="阶段 5A 自证重演 bundle 目录（非 V12 原始产物目录）",
    )
    parser.add_argument(
        "--robot-config",
        type=Path,
        default=Path("configs/robots/r1d_right.yaml"),
        help="机器人描述 YAML（默认 configs/robots/r1d_right.yaml）",
    )
    parser.add_argument(
        "--hardware-config",
        type=Path,
        required=True,
        help="R1D hardware 配置 YAML（控制周期/校准/限值的唯一来源）",
    )
    parser.add_argument(
        "--replay-config",
        type=Path,
        required=True,
        help="冻结的重演模板 YAML（speed_factor/采样周期/阈值，未冻结则连接前拒绝）",
    )
    parser.add_argument(
        "--slot-policies",
        type=Path,
        required=True,
        help="整机非目标 28 槽的显式保持策略 YAML（缺失/覆盖不全即连接前拒绝）",
    )
    parser.add_argument(
        "--enable-motion",
        action="store_true",
        help="显式使能真实硬件运动重演（缺失时拒绝执行，--dry-run 除外）",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="跳过交互确认（操作员已核对摘要并明确授权本次运动）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只做连接前预检并打印摘要；零连接、零 attempt 目录、不导入真实 SDK",
    )
    parser.add_argument(
        "--acquire-timeout-s",
        type=_common.positive_float,
        default=5.0,
        help="连接/使能阶段等待期限（秒，默认 5.0）",
    )
    parser.add_argument(
        "--stop-sequence-frames",
        type=int,
        default=1,
        help="停止序列连续发布帧数（默认 1；由验收库有限停止流程使用）",
    )
    parser.add_argument(
        "--expected-mode-machine",
        type=int,
        default=None,
        help="打开运动时允许的机器模式（默认 None：由驱动层决定）",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/unitree_replay"),
        help="attempt 输出根目录（默认 results/unitree_replay；连接前不创建）",
    )
    parser.add_argument(
        "--attempt-id",
        type=str,
        default=None,
        help="attempt 目录名（默认时间戳-用例-侧别；已存在则拒绝覆盖）",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="日志级别（默认 WARNING；诊断信息走 stderr，用户界面走 stdout）",
    )
    return parser


def _validate_cli_numbers(args: argparse.Namespace) -> None:
    """连接前校验 CLI 数值参数（避免无效参数在连接后才暴露）。"""
    if int(args.stop_sequence_frames) < 1:
        raise _common.UsageError(
            f"--stop-sequence-frames 必须是 >=1 的整数，实际 {args.stop_sequence_frames!r}"
        )


def _load_replay_config(
    args: argparse.Namespace,
    *,
    profile: RobotProfile,
    hardware: R1DHardwareConfig,
    hardware_path: Path,
) -> R1DTrajectoryReplayConfig:
    """加载并构造冻结重演配置；motion 门槛/未冻结字段在连接前拒绝。"""
    template_path = Path(args.replay_config)
    if not template_path.is_file():
        raise _common.UsageError(f"重演模板不存在：{template_path}")
    try:
        template = load_r1d_replay_template(template_path)
        return build_r1d_trajectory_replay_config(
            template,
            hardware=hardware,
            profile=profile,
            template_path=template_path,
            hardware_path=hardware_path,
        )
    except (OSError, ValueError, TypeError) as error:
        raise _common.UsageError(
            "重演配置不合法（未冻结/字段缺失或 motion 门槛未满足，连接前拒绝）："
            f"{error}"
        ) from error


def _load_bundle(bundle_dir: Path) -> R1DReplayBundle:
    """加载并完整自校验阶段 5A bundle；未转换/损坏在连接前拒绝。"""
    try:
        return load_r1d_replay_bundle(Path(bundle_dir))
    except (R1DStage5BundleError, R1DStage5ConversionError) as error:
        raise _common.UsageError(
            f"bundle 加载失败（reason_code={error.reason_code}，连接前拒绝）：{error}"
        ) from error
    except (OSError, ValueError, TypeError) as error:
        raise _common.UsageError(
            f"bundle 加载失败（{type(error).__name__}，连接前拒绝）：{error}"
        ) from error


def _load_slot_policy_map(
    args: argparse.Namespace, *, hardware: R1DHardwareConfig
) -> dict[int, R1DSlotHold]:
    """加载 slot 保持策略并校验覆盖整机非目标槽位（失败在连接前）。"""
    policies = _common.load_slot_policies(Path(args.slot_policies))
    _common.validate_slot_policy_coverage(
        policies, target_slots=getattr(hardware.layout, "joint_slots", None)
    )
    return policies


def _plan_replay(
    bundle: R1DReplayBundle,
    config: R1DTrajectoryReplayConfig,
    *,
    hardware: R1DHardwareConfig,
    profile: RobotProfile,
    slot_policies: dict[int, R1DSlotHold],
) -> R1DPlannedReplayTrajectory:
    """执行连接前静态重采样与全轨迹限位/步长预检。"""
    try:
        return plan_r1d_replay_trajectory(
            bundle,
            config,
            hardware=hardware,
            profile=profile,
            slot_policies=slot_policies,
        )
    except R1DTrajectoryPrecheckError as error:
        raise _common.UsageError(
            f"连接前轨迹预检拒绝（零连接/零目录）：{error}"
        ) from error
    except (TypeError, ValueError) as error:
        raise _common.UsageError(
            f"连接前轨迹预检拒绝（{type(error).__name__}，零连接/零目录）：{error}"
        ) from error


def _print_plan_summary(
    *,
    bundle: R1DReplayBundle,
    bundle_dir: Path,
    config: R1DTrajectoryReplayConfig,
    planned: R1DPlannedReplayTrajectory,
    template_path: Path,
    hardware_path: Path,
) -> None:
    """打印连接前预检摘要（stdout 为用户界面；非实机通过证据）。"""
    print("==== R1D 轨迹重演连接前预检摘要（--dry-run 可零连接查看） ====")
    print(f"bundle 目录: {Path(bundle_dir).resolve()}")
    print(f"bundle 机器人/侧别: {bundle.robot_id} / {bundle.side}")
    print(
        f"bundle 轨迹来源: {bundle.trajectory_source}"
        f"（源控制模式 {bundle.source_control_mode}）"
    )
    print(
        f"bundle 帧数: {bundle.n_frames}，源步长 {bundle.original_dt_s:.6f} s，"
        f"源时长 {bundle.original_duration_s:.6f} s"
    )
    print(f"bundle npz_sha256: {bundle.npz_sha256}")
    print(f"bundle json_sha256: {bundle.json_sha256}")
    print(f"侧别: {config.side}")
    print(f"关节: {', '.join(config.joint_names)}")
    print(f"控制周期: {config.control_period_s:.6f} s（唯一来源 hardware 配置）")
    print(
        f"速度因子 speed_factor: {config.speed_factor:.6f}"
        "（<1.0 仅表示时间拉伸重演，不承诺原速复现）"
    )
    print(
        f"重采样帧数: {int(planned.q_replay_model.shape[0])}"
        f"（采样周期 {config.sample_period_s:.6f} s）"
    )
    print(f"suggested_max_speed_factor: {planned.suggested_max_speed_factor:.6f}")
    print(
        f"max_abs_sdk_dq_rad_s: {planned.max_abs_sdk_dq_rad_s:.6f} rad/s"
        f"（dq 利用率 {planned.dq_utilization_ratio:.6f}，<=1.0 才允许执行）"
    )
    print(
        f"预运动时长: {config.pre_motion_duration_s:.6f} s；"
        f"停止保持时长: {config.stop_hold_duration_s:.6f} s"
    )
    print(
        f"重演模板: {Path(template_path).resolve()}"
        f" sha256={config.source_template_sha256}"
    )
    print(
        f"hardware 配置: {Path(hardware_path).resolve()}"
        f" sha256={config.source_hardware_config_sha256}"
    )
    print(f"配置冻结: frozen_at={config.frozen_at} frozen_by={config.frozen_by}")


def _print_config_summary(
    config: R1DTrajectoryReplayConfig, *, template_path: Path, hardware_path: Path
) -> None:
    """打印运动前供操作员核对的冻结配置要点与免责声明。"""
    print("==== R1D 轨迹重演执行配置（只读核对，非实机通过证据） ====")
    print(f"侧别: {config.side}；关节: {', '.join(config.joint_names)}")
    print(
        f"控制周期: {config.control_period_s:.6f} s；"
        f"speed_factor: {config.speed_factor:.6f}；"
        f"采样周期: {config.sample_period_s:.6f} s"
    )
    print(
        f"初始偏差上限: {config.max_initial_deviation_rad:.6f} rad；"
        f"跟踪 RMS 上限: {config.tracking_error_limit_rad:.6f} rad；"
        f"末帧到位容差: {config.position_reached_rad:.6f} rad"
    )
    print(
        f"停止确认阈值: {config.stop_confirm_dq_rad_s:.6f} rad/s；"
        f"停止延迟上限: {config.stop_latency_limit_s:.6f} s"
    )
    print(
        f"模板: {Path(config.source_template_path).resolve()}"
        f" sha256={config.source_template_sha256}"
    )
    print(
        f"hardware: {Path(config.source_hardware_config_path).resolve()}"
        f" sha256={config.source_hardware_config_sha256}"
    )
    print(f"配置冻结: frozen_at={config.frozen_at} frozen_by={config.frozen_by}")
    print(
        "注意：本工具未实机验证；G3/G4 未启动前不得用于真实运动；"
        "speed_factor<=1.0 不声称原速复现。"
    )


def _confirm_motion(
    args: argparse.Namespace,
    *,
    config: R1DTrajectoryReplayConfig,
    template_path: Path,
    hardware_path: Path,
) -> None:
    """运动确认：缺 ``--enable-motion`` 拒绝；``--yes`` 或 tty 交互输入 yes 放行。"""
    if not bool(getattr(args, "enable_motion", False)):
        raise _common.UsageError(
            "真实硬件重演必须显式给出 --enable-motion（未给出时拒绝执行，"
            "不连接硬件、不创建 attempt 目录）"
        )
    _print_config_summary(
        config, template_path=template_path, hardware_path=hardware_path
    )
    if bool(getattr(args, "yes", False)):
        print("已通过 --yes 确认执行真实硬件重演（操作员已核对上述配置摘要）。")
        return
    if not sys.stdin.isatty():
        raise _common.UsageError(
            "真实硬件重演需要操作员交互确认；非交互环境请显式传 --yes"
            "（未连接硬件、未创建 attempt 目录）"
        )
    answer = input("确认在真实硬件上执行该受限速重演？输入 yes 继续: ").strip()
    if answer.lower() != "yes":
        raise _common.UsageError(
            f"操作员未确认（输入 {answer!r}），拒绝执行重演（未连接硬件）"
        )


def _print_replay_result(attempt_dir: Path, summary: dict[str, object]) -> int:
    """打印 attempt 结果并映射退出码：pass→0，否则→1。"""
    verdict = str(summary.get("verdict"))
    print("==== R1D 轨迹重演结果 ====")
    print(f"attempt 目录: {attempt_dir}")
    print("用例: trajectory_replay")
    print(f"结论: {verdict}")
    print(f"motion_executed: {summary.get('motion_executed')!r}")
    print(f"replay_semantics: {summary.get('replay_semantics')!r}")
    reasons = summary.get("reasons")
    if isinstance(reasons, (list, tuple)):
        for reason in reasons:
            print(f"- 失败原因: {reason}")
    artifacts = summary.get("artifacts")
    if isinstance(artifacts, dict):
        for name in sorted(str(key) for key in artifacts):
            print(f"- 产物 {name}: {artifacts[name]}")
    if verdict == "pass":
        print(
            "重演通过（仅代表本次证据链完整；不代表原速复现，"
            "也不代表实机能力已验收）。"
        )
        return _common.EXIT_PASS
    print("重演未通过（fail/aborted）；请检查 reasons 与产物，不得据此宣称能力。")
    return _common.EXIT_FAIL


def _run(args: argparse.Namespace) -> int:
    """按“配置 → bundle → 策略 → 预检 → 确认 → 执行”顺序执行一次重演。"""
    _validate_cli_numbers(args)
    profile, hardware, hardware_path = _common.load_profile_and_hardware(args)
    config = _load_replay_config(
        args, profile=profile, hardware=hardware, hardware_path=hardware_path
    )
    bundle = _load_bundle(Path(args.bundle_dir))
    slot_policies = _load_slot_policy_map(args, hardware=hardware)
    planned = _plan_replay(
        bundle,
        config,
        hardware=hardware,
        profile=profile,
        slot_policies=slot_policies,
    )
    _print_plan_summary(
        bundle=bundle,
        bundle_dir=Path(args.bundle_dir),
        config=config,
        planned=planned,
        template_path=Path(args.replay_config),
        hardware_path=hardware_path,
    )
    if bool(args.dry_run):
        print(
            "预检通过（--dry-run）：未连接硬件、未创建 attempt 目录、"
            "未导入真实 SDK。"
        )
        return _common.EXIT_PASS

    _confirm_motion(
        args,
        config=config,
        template_path=Path(args.replay_config),
        hardware_path=hardware_path,
    )
    attempt_dir = _common.make_attempt_dir(
        Path(args.output_root),
        case="trajectory_replay",
        side=config.side,
        attempt_id=args.attempt_id,
    )
    arm: UnitreeR1DInterface = _common.build_arm_for_motion(
        args,
        profile=profile,
        hardware=hardware,
        config=config,  # type: ignore[arg-type]  # 运行期只读 stop_confirm_dq_rad_s
        slot_policies=slot_policies,
    )
    try:
        summary = run_r1d_trajectory_replay(
            arm,
            config,
            bundle,
            attempt_dir,
            hardware=hardware,
            profile=profile,
            slot_policies=slot_policies,
        )
    except R1DTrajectoryPrecheckError as error:
        raise _common.UsageError(
            f"连接前轨迹预检拒绝（未连接硬件、未创建 attempt 目录）：{error}"
        ) from error
    except (TypeError, ValueError) as error:
        raise _common.UsageError(
            f"重演输入在连接前被拒绝（{type(error).__name__}）：{error}"
        ) from error
    return _print_replay_result(attempt_dir, summary)


def main(argv: list[str] | None = None) -> int:
    """解析参数并映射退出码：0=通过，1=执行失败/中止，2=连接前用法错误。"""
    args = _build_parser().parse_args(argv)
    _common.configure_logging(args.log_level)
    try:
        return _run(args)
    except _common.UsageError as error:
        print(f"[用法错误] {error}", file=sys.stderr)
        return _common.EXIT_USAGE
    except KeyboardInterrupt:
        print(
            "[已中止] 操作员中断（Ctrl+C）；如已连接，由库层有限停止并断开，"
            "不回起始位。",
            file=sys.stderr,
        )
        return _common.EXIT_FAIL
    # CLI 边界：兜底捕获并打印一行错误，禁止向操作员泄漏 traceback。
    except Exception as error:  # noqa: BLE001
        print(f"[执行失败] {type(error).__name__}: {error}", file=sys.stderr)
        return _common.EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
