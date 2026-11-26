"""宇树 R1D 分级验收命令行公共设施（只做参数/加载/目录/退出码，不实现驱动）。

本模块是 ``scripts/tools/test_unitree_robot/`` 下各分项脚本的公共层：
参数解析、profile/hardware/模板加载、attempt 目录生成、配置摘要打印、
运动操作员确认、slot 策略加载、驱动构造与 verdict→退出码映射。

纪律：

- **脚本内不实现驱动/生命周期**：连接、激活、分用例执行、停止确认与清理
  全部委托给 ``src.real.r1d.acceptance.run_r1d_acceptance``；本模块只调用库层。
- **非法参数/未确认运动时零连接**：所有用法错误在 ``build_r1d_arm`` 之前抛
  ``UsageError``（退出码 2），不得先建传输层再报错。
- **slot 策略完整性前置**：运动用例先加载 slot 策略并校验整机非目标 28 槽覆盖，
  通过后才创建 attempt 目录/构造驱动；非法 slot 配置零目录、零连接。
- 退出码：0 = pass；1 = fail/aborted（或探测不可验证）；2 = 参数或配置错误。
- 不提供“一键跑全部硬件项”入口：每个脚本只执行一个分项，顺序由操作员掌握。
- 不安装 SDK 观察钩子：单次尝试由验收库自行安装/还原，CLI 不预装。

本文件里的阈值/参数只做命令行传递，不代表任何冻结值；冻结值来自操作员
提供的验收模板与 hardware 配置。
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# 允许以“脚本路径”直接运行：把仓库根加入 sys.path（scripts/ 不是包）。
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.real.r1d.acceptance import (  # 路径注入之后才能导入 src
    R1DAcceptanceConfig,
    build_r1d_acceptance_config,
    run_r1d_acceptance,
)
from src.real.r1d.diagnostics.acceptance_config import (
    R1DAcceptanceTemplateConfig,
    file_sha256,
    load_r1d_acceptance_template,
)
from src.real.r1d.r1d_command_policy import R1DSlotHold
from src.real.r1d.r1d_config import R1DHardwareConfig, load_r1d_hardware_config
from src.real.r1d.r1d_factory import build_r1d_arm
from src.real.r1d.unitree_r1d_interface import UnitreeR1DInterface
from src.robot.robot_profile import RobotProfile, load_robot_profile

EXIT_PASS = 0
"""验收通过（verdict=pass）。"""
EXIT_FAIL = 1
"""验收失败/中止（verdict=fail/aborted），或离线探测不可验证。"""
EXIT_USAGE = 2
"""参数、配置或操作员确认错误（此时保证零连接）。"""

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_SLOT_POLICY_FIELDS = ("mode", "q", "dq", "kp", "kd", "tau")
_SLOT_COUNT = 35
_ATTEMPT_ID_FORMAT = "%Y%m%dT%H%M%SZ"


class UsageError(Exception):
    """命令行用法/配置错误（退出码 2，且必须发生在任何连接之前）。"""


def configure_logging(level: str) -> None:
    """按命令行级别配置日志（诊断信息走 stderr，stdout 留给用户界面）。"""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.WARNING),
        format="%(levelname)s %(name)s: %(message)s",
    )


def positive_float(value: str) -> float:
    """argparse 类型：正有限浮点数（非法值直接触发参数错误）。"""
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"必须是浮点数，实际 {value!r}") from error
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError(f"必须是正有限值，实际 {value!r}")
    return number


def add_output_arguments(parser: argparse.ArgumentParser) -> None:
    """加入 attempt 输出目录与日志级别参数（离线探测脚本共用）。"""
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/unitree_acceptance"),
        help="attempt 根目录（默认 results/unitree_acceptance）",
    )
    parser.add_argument(
        "--attempt-id",
        type=str,
        default=None,
        help="显式 attempt 目录名（缺省按 UTC 时间生成；已存在则报错）",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="WARNING",
        choices=list(_LOG_LEVELS),
        help="日志级别（默认 WARNING）",
    )


def add_common_arguments(
    parser: argparse.ArgumentParser, *, motion: bool
) -> None:
    """加入验收脚本公共参数；运动脚本额外要求显式使能与操作员确认。"""
    parser.add_argument(
        "--robot-config",
        type=Path,
        required=True,
        help="robot profile YAML（关节名/模型序事实来源）",
    )
    parser.add_argument(
        "--hardware-config",
        type=Path,
        required=True,
        help="hardware 配置 YAML（控制周期/标定/限位事实来源）",
    )
    parser.add_argument(
        "--template",
        type=Path,
        required=True,
        help="操作员冻结后的验收模板 YAML（case 必须与脚本一致）",
    )
    parser.add_argument(
        "--acquire-timeout-s",
        type=positive_float,
        default=5.0,
        help="取得控制权的超时（秒，默认 5.0）",
    )
    add_output_arguments(parser)
    if motion:
        parser.add_argument(
            "--enable-motion",
            action="store_true",
            help="显式启用运动（未给出则拒绝执行，且零连接）",
        )
        parser.add_argument(
            "--yes",
            action="store_true",
            help="跳过交互确认（仍需 --enable-motion；仅限已人工核对的场景）",
        )
        parser.add_argument(
            "--slot-policies",
            type=Path,
            required=True,
            help="非目标槽位显式保持策略 YAML（格式同旧诊断 CLI）",
        )
        parser.add_argument(
            "--stop-sequence-frames",
            type=int,
            default=1,
            help="有限停止发布帧数（默认 1）",
        )
        parser.add_argument(
            "--expected-mode-machine",
            type=int,
            default=None,
            help="期望机型字段（可选；给出则激活时校验）",
        )


def load_profile_and_hardware(
    args: argparse.Namespace,
) -> tuple[RobotProfile, R1DHardwareConfig, Path]:
    """加载 robot profile 与 hardware 配置（失败按用法错误处理）。"""
    robot_config = Path(args.robot_config)
    hardware_path = Path(args.hardware_config)
    if not robot_config.is_file():
        raise UsageError(f"robot profile 不存在：{robot_config}")
    if not hardware_path.is_file():
        raise UsageError(f"hardware 配置不存在：{hardware_path}")
    try:
        profile = load_robot_profile(robot_config)
    except (OSError, ValueError) as error:
        raise UsageError(f"加载 robot profile 失败：{error}") from error
    try:
        hardware = load_r1d_hardware_config(hardware_path)
    except (OSError, ValueError) as error:
        raise UsageError(f"加载 hardware 配置失败：{error}") from error
    return profile, hardware, hardware_path


def load_template_for_case(
    template_path: Path, *, expected_case: str
) -> R1DAcceptanceTemplateConfig:
    """加载验收模板并校验用例与脚本一致（不匹配即用法错误）。"""
    path = Path(template_path)
    if not path.is_file():
        raise UsageError(f"验收模板不存在：{path}")
    try:
        template = load_r1d_acceptance_template(path)
    except (OSError, ValueError, TypeError) as error:
        raise UsageError(f"加载验收模板失败：{error}") from error
    if template.case != expected_case:
        raise UsageError(
            f"模板用例与脚本不符：模板 case={template.case!r}，"
            f"本脚本要求 case={expected_case!r}（拒绝静默改写）"
        )
    return template


def build_acceptance_config_for_case(
    args: argparse.Namespace,
    *,
    expected_case: str,
    profile: RobotProfile,
    hardware: R1DHardwareConfig,
    hardware_path: Path,
    joint_sequence_mode: str | None = None,
) -> R1DAcceptanceConfig:
    """构造本次尝试配置；任何冻结值缺失/非法都在连接之前拒绝。

    Args:
        args: 已解析的 CLI 参数（只需 ``template``）。
        expected_case: 本脚本声明的用例（与模板 case 必须一致）。
        profile: 机体 profile（决定模型序关节名与 SDK 槽位）。
        hardware: 硬件配置（控制周期/校准的权威来源）。
        hardware_path: 硬件配置路径（写入来源哈希）。
        joint_sequence_mode: 仅 ``multi_joint`` 使用；``sequential``/
            ``simultaneous`` 二选一；默认 None 时构造行为与 S5 完全一致。

    Returns:
        通过全部构造期校验的 ``R1DAcceptanceConfig``。

    Raises:
        UsageError: 模板缺失/用例不符或配置未冻结/非法（均在连接之前）。
    """
    template = load_template_for_case(args.template, expected_case=expected_case)
    try:
        config = build_r1d_acceptance_config(
            template,
            hardware=hardware,
            profile=profile,
            source_hardware_config_path=hardware_path,
            joint_sequence_mode=joint_sequence_mode,
        )
    except (TypeError, ValueError) as error:
        raise UsageError(f"验收配置不合法（未冻结/非法值）：{error}") from error
    return config


def make_attempt_dir(
    root: Path,
    *,
    case: str,
    side: str,
    attempt_id: str | None = None,
) -> Path:
    """生成 attempt 目录路径；已存在必须报错（每个 attempt 独立目录）。"""
    root_path = Path(root)
    if attempt_id is None:
        # 目录名必须始终是单层：用例/侧别由脚本传入，若误传含 "/" 的值
        # （例如把“不适用”写成 "n/a"）会被拼成多级目录，破坏每次尝试
        # 独立目录与汇总遍历口径（A9）。
        if (
            not case
            or not side
            or Path(case).name != case
            or Path(side).name != side
        ):
            raise UsageError(
                "用例/侧别必须是单层目录片段："
                f"case={case!r} side={side!r}"
            )
        stamp = datetime.now(timezone.utc).strftime(_ATTEMPT_ID_FORMAT)
        name = f"{stamp}-{case}-{side}"
    else:
        name = str(attempt_id).strip()
        if not name or Path(name).name != name:
            raise UsageError(f"attempt-id 必须是单层目录名，实际 {attempt_id!r}")
    attempt = root_path / name
    if attempt.exists():
        raise UsageError(f"attempt 目录已存在，拒绝覆盖：{attempt}")
    return attempt


def print_config_summary(
    *,
    case: str,
    config: R1DAcceptanceConfig,
    template_path: Path,
    hardware_path: Path,
) -> None:
    """打印本次尝试的侧别/关节/冻结配置摘要（运动前供操作员核对）。"""
    lines = [
        "==== R1D 分级验收配置摘要（只读核对，非实机通过证据） ====",
        f"用例: {case}",
        f"侧别: {config.side}",
        f"关节: {', '.join(config.joint_names)}",
        f"控制周期: {config.control_period_s:.6f} s（来源 hardware 配置）",
        f"时长/采样周期: {config.duration_s:.6f} s / {config.sample_period_s:.6f} s",
        f"运动模式: {config.motion_mode}",
        f"目标位姿: {config.target_rad}",
        f"冻结增量: {config.deltas_rad}",
        f"到位容差: {config.position_reached_rad} rad",
        f"跟踪误差阈值: {config.tracking_error_limit_rad} rad",
        f"停止确认速度阈值: {config.stop_confirm_dq_rad_s} rad/s",
        f"停止确认延迟上限: {config.stop_latency_limit_s} s",
        f"发布间隔期限: {config.publish_deadline_s} s",
        f"冻结时间/人: {config.frozen_at} / {config.frozen_by}",
        f"模板: {template_path} sha256={config.source_template_sha256}",
        f"硬件配置: {hardware_path} sha256={config.source_hardware_config_sha256}",
        "提示: 现场物理急停属人工规程；本工具不伪造“已按急停”证据。",
    ]
    print("\n".join(lines))


def confirm_motion(
    args: argparse.Namespace,
    *,
    case: str,
    side: str,
    config: R1DAcceptanceConfig,
    template_path: Path,
    hardware_path: Path,
) -> None:
    """运动前操作员确认；未确认或非交互环境直接拒绝（零连接）。"""
    if not bool(getattr(args, "enable_motion", False)):
        raise UsageError(
            "运动脚本必须显式给出 --enable-motion（未给定时拒绝执行，且不连接硬件）"
        )
    print_config_summary(
        case=case,
        config=config,
        template_path=Path(template_path),
        hardware_path=Path(hardware_path),
    )
    if bool(getattr(args, "yes", False)):
        print("已通过 --yes 确认执行运动（操作员已核对上述摘要）。")
        return
    if not sys.stdin.isatty():
        raise UsageError(
            "运动用例需要操作员交互确认；非交互环境请显式传 --yes（未连接硬件）"
        )
    answer = input("确认在真实硬件上执行该运动用例？输入 yes 继续: ").strip().lower()
    if answer != "yes":
        raise UsageError(f"操作员未确认（输入 {answer!r}），拒绝执行运动用例（未连接硬件）")


def load_slot_policies(path: Path) -> dict[int, R1DSlotHold]:
    """加载非目标槽位显式保持策略（格式与旧诊断 CLI 保持一致）。"""
    policy_path = Path(path)
    if not policy_path.is_file():
        raise UsageError(f"slot 策略文件不存在：{policy_path}")
    try:
        raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise UsageError(f"读取 slot 策略失败：{error}") from error
    if not isinstance(raw, dict) or "slot_policies" not in raw:
        raise UsageError("slot 策略文件必须是映射且包含 slot_policies 键")
    table = raw["slot_policies"]
    if not isinstance(table, dict) or not table:
        raise UsageError("slot_policies 必须是非空映射（slot → 策略字段）")
    policies: dict[int, R1DSlotHold] = {}
    for key, entry in table.items():
        try:
            slot = int(key)
        except (TypeError, ValueError) as error:
            raise UsageError(f"slot 键必须是整数，实际 {key!r}") from error
        if not 0 <= slot < _SLOT_COUNT:
            raise UsageError(f"slot {slot} 越界（整机 {_SLOT_COUNT} 槽）")
        if slot in policies:
            raise UsageError(f"slot {slot} 重复")
        if not isinstance(entry, dict):
            raise UsageError(f"slot {slot} 的策略必须是映射")
        missing = [name for name in _SLOT_POLICY_FIELDS if name not in entry]
        if missing:
            raise UsageError(f"slot {slot} 策略缺字段：{missing}")
        extra = sorted(set(entry) - set(_SLOT_POLICY_FIELDS))
        if extra:
            raise UsageError(f"slot {slot} 策略含未知字段：{extra}")
        try:
            policies[slot] = R1DSlotHold(
                mode=int(entry["mode"]),
                q=float(entry["q"]),
                dq=float(entry["dq"]),
                kp=float(entry["kp"]),
                kd=float(entry["kd"]),
                tau=float(entry["tau"]),
            )
        except (TypeError, ValueError) as error:
            raise UsageError(f"slot {slot} 策略数值非法：{error}") from error
    return policies


def validate_slot_policy_coverage(
    policies: dict[int, R1DSlotHold],
    *,
    target_slots: Mapping[str, int] | None,
) -> None:
    """在创建 attempt 目录/连接硬件前预校验 slot 策略覆盖整机非目标槽位。

    驱动层 ``_resolve_holds`` 只在 activate 阶段才拒绝缺失/重叠槽位；本函数把
    同一完整性检查提前到 CLI 前置校验，保证非法 slot 配置既不留空 attempt 目录，
    也不产生任何连接副作用（fail-closed：取不到槽位映射即拒绝）。

    目标臂 7 槽由真实硬件配置的 ``hardware.layout.joint_slots``
    （``R1DLayoutConfig.joint_slots`` 的按名寻址映射）给出，其余 28 槽必须逐槽
    显式给出策略。``target_slots`` 缺失或为空映射时**不得跳过**检查：无法区分
    “没有目标槽位”与“配置结构被读错”，跳过会让完整性预检被静默绕过。

    Args:
        policies: :func:`load_slot_policies` 解析出的非目标槽位策略。
        target_slots: 目标臂关节名→槽位映射
            （``hardware.layout.joint_slots``）；为 ``None`` 或空映射时抛
            :class:`UsageError`（fail-closed，不跳过检查）。

    Raises:
        UsageError: 无法取得 ``hardware.layout.joint_slots`` 槽位映射，或槽位表
            缺槽、多槽、与目标槽位重叠。
    """
    if target_slots is None or len(target_slots) == 0:
        raise UsageError(
            "无法取得 hardware.layout.joint_slots 槽位映射，"
            "拒绝在核对槽位完整性前创建目录/连接"
        )
    target = {int(slot) for slot in target_slots.values()}
    expected = set(range(_SLOT_COUNT)) - target
    provided = set(policies)
    missing = sorted(expected - provided)
    extra = sorted(provided - expected)
    if not missing and not extra:
        return
    details: list[str] = []
    if missing:
        details.append(f"缺槽 {missing}")
    if extra:
        details.append(f"多余或与目标槽重叠 {extra}")
    raise UsageError(
        "slot 策略未覆盖整机非目标 "
        f"{len(expected)} 槽（{'；'.join(details)}；期望槽位数 {len(expected)}）"
    )


def build_arm_for_motion(
    args: argparse.Namespace,
    *,
    profile: RobotProfile,
    hardware: R1DHardwareConfig,
    config: R1DAcceptanceConfig,
    slot_policies: dict[int, R1DSlotHold],
) -> UnitreeR1DInterface:
    """构造被测驱动（不预装 SDK 观察钩子；由验收库单次尝试自行安装）。"""
    try:
        return build_r1d_arm(
            profile,
            hardware,
            acquire_timeout_s=float(args.acquire_timeout_s),
            slot_policies=slot_policies,
            stop_sequence_frames=int(getattr(args, "stop_sequence_frames", 1)),
            stop_confirm_dq_threshold=config.stop_confirm_dq_rad_s,
            expected_mode_machine=getattr(args, "expected_mode_machine", None),
        )
    except (TypeError, ValueError) as error:
        raise UsageError(f"构造被测驱动失败（配置非法）：{error}") from error


def _print_attempt_result(
    attempt_dir: Path, summary: dict[str, Any], expected_case: str
) -> int:
    """打印并映射 attempt 结果到退出码（pass=0，fail/aborted=1）。"""
    verdict = str(summary.get("verdict"))
    print(f"attempt 目录: {attempt_dir}")
    print(f"用例: {expected_case}")
    print(f"结论: {verdict}")
    reasons = summary.get("reasons") or []
    for reason in reasons:
        print(f"- 失败原因: {reason}")
    if verdict == "pass":
        print("验收通过（仅代表本机本次证据链完整；不代表实机能力已验收）。")
        return EXIT_PASS
    return EXIT_FAIL


def run_acceptance_attempt(
    *,
    case: str,
    args: argparse.Namespace,
    joint_sequence_mode: str | None = None,
) -> int:
    """执行一次分项验收：加载→配置→确认→目录→驱动→库层执行→退出码。

    Args:
        case: 脚本对应验收用例（必须与模板 case 一致）。
        args: 已解析命令行参数。
        joint_sequence_mode: 仅 ``multi_joint`` 使用的执行语义；默认 None。

    Returns:
        进程退出码：0=pass，1=fail/aborted，2=参数/配置/确认错误。

    Raises:
        UsageError: 参数或配置错误（调用方映射为退出码 2，且此前零连接）。
    """
    profile, hardware, hardware_path = load_profile_and_hardware(args)
    config = build_acceptance_config_for_case(
        args,
        expected_case=case,
        profile=profile,
        hardware=hardware,
        hardware_path=hardware_path,
        joint_sequence_mode=joint_sequence_mode,
    )
    if case != "read_only":
        confirm_motion(
            args,
            case=case,
            side=config.side,
            config=config,
            template_path=Path(args.template),
            hardware_path=hardware_path,
        )
    # 顺序约束：先加载并完整性预校验 slot 策略，再创建 attempt 目录、最后构造
    # 驱动；非法 slot 配置必须在零目录、零连接时被拒绝（驱动层 _resolve_holds
    # 的 activate 阶段兜底保持不变）。
    slot_policies: dict[int, R1DSlotHold] | None = None
    if case != "read_only":
        slot_policies = load_slot_policies(Path(args.slot_policies))
        # 真实 ``R1DHardwareConfig`` 的目标槽位映射在 ``layout.joint_slots``
        # （``R1DLayoutConfig``），不在顶层；读错结构会让完整性预检被静默跳过，
        # 因此这里按真实结构取值，缺失时由 validate_slot_policy_coverage 拒绝。
        layout = getattr(hardware, "layout", None)
        validate_slot_policy_coverage(
            slot_policies,
            target_slots=getattr(layout, "joint_slots", None),
        )
    attempt_dir = make_attempt_dir(
        Path(args.output_root),
        case=case,
        side=config.side,
        attempt_id=getattr(args, "attempt_id", None),
    )
    if case != "read_only":
        arm = build_arm_for_motion(
            args,
            profile=profile,
            hardware=hardware,
            config=config,
            slot_policies=slot_policies,
        )
    else:
        try:
            arm = build_r1d_arm(
                profile,
                hardware,
                acquire_timeout_s=float(args.acquire_timeout_s),
            )
        except (TypeError, ValueError) as error:
            raise UsageError(f"构造被测驱动失败（配置非法）：{error}") from error
    summary = run_r1d_acceptance(arm, config, attempt_dir)
    return _print_attempt_result(attempt_dir, summary, case)


def print_template_sha(path: Path) -> str:
    """计算模板文件的 sha256（供摘要与产物溯源核对）。"""
    return file_sha256(Path(path))
