# ruff: noqa: N999
# 说明：本目录脚本按分项编号命名（与既有 test_real_robot 序号脚本一致），
# 文件名由任务清单指定，不改成合法标识符形式。
"""R1D 阶段 5A 离线转换 CLI：受控 V12 位置模式产物 → 自证重演 bundle。

用途：把仿真相位 ``position`` 模式下的一次完整 V12 受控产物目录
（``v12_episode.json`` + ``v12_episode.npz`` 及提交清单）转换为阶段 5A 的
自证重演 bundle（``r1d_replay_bundle.json`` + ``r1d_replay_bundle.npz``）。
转换只做离线数据搬运与降维：一帧不猜、一帧不插、不改变时间轴，写盘后立即
用 :func:`~src.real.r1d.stage5_bundle.load_r1d_replay_bundle` 完整自校验。

纪律（设计规格 §4.4.2）：

- **零硬件配置依赖**：不接收、不加载 R1D hardware 配置，不需要 G3/G4 冻结项；
- **零 SDK 导入**：不 import ``unitree_sdk2py``/DDS，不连接任何设备、不外发指令；
- **只写 bundle 输出目录**：除此之外不写任何路径；失败不留半成品；
- 阶段 3 NPZ（``simulation_only=true``）与 legacy/未提交产物一律拒绝，禁止
  绕过本转换直送真机（AGENTS.md 阶段 4 红线）。

退出码：``0`` = 转换并自校验成功；``2`` = 参数用法/输入不满足 5A 准入/转换/
写盘/自校验任何失败（本脚本不使用退出码 ``1``）。

用法示例::

    python scripts/tools/test_unitree_robot/08_convert_v12_trajectory.py \\
        --episode-dir results/v12_episodes/ep_0001 \\
        --output-dir results/r1d_replay_bundles/ep_0001
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 说明：先注入同目录路径（``_common`` 会再注入仓库根），故本导入位于路径设置之后。
import _common

from src.real.r1d.stage5_bundle import (
    R1DReplayBundle,
    R1DStage5BundleError,
    R1DStage5ConversionError,
    convert_v12_episode_to_bundle,
    load_r1d_replay_bundle,
    write_r1d_replay_bundle,
)
from src.robot.robot_profile import RobotProfile, load_robot_profile


def _build_parser() -> argparse.ArgumentParser:
    """构造阶段 5A 离线转换 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        description=(
            "R1D 阶段 5A：把受控 V12 position 产物转换为自证重演 bundle，"
            "写盘后立即自校验；离线运行，不加载硬件配置、不导入 SDK、不连接设备。"
        )
    )
    parser.add_argument(
        "--episode-dir",
        type=Path,
        required=True,
        help="受控 V12 position 产物目录（含 v12_episode.json/.npz 与提交清单）",
    )
    parser.add_argument(
        "--robot-config",
        type=Path,
        default=Path("configs/robots/r1d_right.yaml"),
        help="机器人描述 YAML（默认 configs/robots/r1d_right.yaml，只读事实来源）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="bundle 输出目录（必须不存在或为空；已存在且非空时拒绝覆盖）",
    )
    parser.add_argument(
        "--source",
        choices=("actual", "desired"),
        default="actual",
        help=(
            "轨迹取值：actual=实际执行状态 X（默认）；desired=首状态前缀+控制序列 U"
        ),
    )
    parser.add_argument(
        "--allow-non-hit",
        action="store_true",
        help=(
            "允许非 active 命中回合转换（默认要求 require_active_hit=True）；"
            "放行时 allow_non_hit 会写入 bundle provenance 作为证据"
        ),
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="日志级别（默认 WARNING；诊断信息走 stderr，用户界面走 stdout）",
    )
    return parser


def _load_profile(path: Path) -> RobotProfile:
    """加载并返回机器人描述；失败按用法错误处理（不泄漏 traceback）。"""
    if not path.is_file():
        raise _common.UsageError(f"机器人描述文件不存在：{path}")
    try:
        return load_robot_profile(path)
    except (OSError, ValueError, TypeError) as error:
        raise _common.UsageError(
            f"机器人描述加载失败（{type(error).__name__}）：{error}"
        ) from error


def _convert_episode(
    episode_dir: Path,
    profile: RobotProfile,
    *,
    source: str,
    allow_non_hit: bool,
) -> R1DReplayBundle:
    """执行阶段 5A 转换；任何准入拒绝都以带 reason_code 的用法错误上抛。"""
    try:
        return convert_v12_episode_to_bundle(
            episode_dir,
            profile,
            trajectory_source=source,  # type: ignore[arg-type]
            require_active_hit=not allow_non_hit,
        )
    except (R1DStage5ConversionError, R1DStage5BundleError) as error:
        raise _common.UsageError(
            f"V12 产物不满足阶段 5A 准入（reason_code={error.reason_code}）：{error}"
        ) from error
    except (OSError, ValueError, TypeError) as error:
        raise _common.UsageError(
            f"阶段 5A 转换失败（{type(error).__name__}）：{error}"
        ) from error


def _write_bundle(bundle: R1DReplayBundle, output_dir: Path) -> Path:
    """把 bundle 原子写入输出目录；失败按用法错误处理（不覆盖已有产物）。"""
    try:
        return write_r1d_replay_bundle(bundle, output_dir)
    except FileExistsError as error:
        raise _common.UsageError(f"输出目录已存在且不可覆盖：{error}") from error
    except (OSError, ValueError, TypeError) as error:
        raise _common.UsageError(
            f"bundle 写盘失败（{type(error).__name__}）：{error}"
        ) from error


def _load_written_bundle(output_dir: Path) -> R1DReplayBundle:
    """从磁盘重新加载并完整自校验刚写入的 bundle（第二道证据）。"""
    try:
        return load_r1d_replay_bundle(output_dir)
    except (R1DStage5BundleError, R1DStage5ConversionError) as error:
        raise _common.UsageError(
            f"写盘后自校验失败（reason_code={error.reason_code}）：{error}"
        ) from error
    except (OSError, ValueError, TypeError) as error:
        raise _common.UsageError(
            f"写盘后自校验失败（{type(error).__name__}）：{error}"
        ) from error


def _to_jsonable(value: Any) -> Any:
    """递归把只读映射/序列转换为 ``json`` 可序列化的普通容器。"""
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _format_provenance_source(provenance: object) -> str:
    """把 provenance.source_input_sha256 稳定格式化为单行 JSON（缺省返回空对象）。

    ``R1DReplayBundle.__post_init__`` 会把 provenance 浅冻结为
    ``types.MappingProxyType``，因此这里按 ``collections.abc.Mapping`` 判定，
    不能只认内置 ``dict``；映射/序列递归转普通容器后再序列化。
    """
    if not isinstance(provenance, Mapping):
        return "{}"
    source = provenance.get("source_input_sha256")
    if not isinstance(source, Mapping) or not source:
        return "{}"
    return json.dumps(_to_jsonable(source), sort_keys=True, ensure_ascii=False)


def _print_bundle_summary(bundle: R1DReplayBundle, *, output_dir: Path) -> None:
    """打印 bundle 摘要与自校验结论（stdout 为用户界面，非日志）。"""
    print("==== R1D 阶段 5A 重演 bundle 摘要（离线包，未连接硬件） ====")
    print(f"输出目录: {Path(output_dir).resolve()}")
    print(f"schema: {bundle.schema}")
    print(f"机器人/侧别: {bundle.robot_id} / {bundle.side}")
    print(f"关节: {', '.join(bundle.joint_names)}")
    print(
        f"轨迹来源: {bundle.trajectory_source}"
        f"（源控制模式 {bundle.source_control_mode}）"
    )
    print(f"帧数: {bundle.n_frames}")
    print(f"源步长: {bundle.original_dt_s!r} s")
    print(f"源时长: {bundle.original_duration_s!r} s")
    print(f"npz_sha256: {bundle.npz_sha256}")
    print(f"json_sha256: {bundle.json_sha256}")
    print(f"provenance.source_input_sha256: {_format_provenance_source(bundle.provenance)}")
    print(f"provenance.code_sha: {bundle.provenance.get('code_sha')}")
    print(f"provenance.allow_non_hit: {bundle.provenance.get('allow_non_hit')}")
    print("已通过 load_r1d_replay_bundle 自校验（离线包，未连接硬件）")


def _run(args: argparse.Namespace) -> int:
    """执行一次 5A 转换流程并返回退出码（成功恒为 0）。"""
    profile = _load_profile(Path(args.robot_config))
    bundle = _convert_episode(
        Path(args.episode_dir),
        profile,
        source=str(args.source),
        allow_non_hit=bool(args.allow_non_hit),
    )
    output_dir = _write_bundle(bundle, Path(args.output_dir))
    loaded = _load_written_bundle(output_dir)
    _print_bundle_summary(loaded, output_dir=output_dir)
    return _common.EXIT_PASS


def main(argv: list[str] | None = None) -> int:
    """解析参数并映射退出码：成功 0，其余一律 2（错误信息写 stderr）。"""
    args = _build_parser().parse_args(argv)
    _common.configure_logging(args.log_level)
    try:
        return _run(args)
    except _common.UsageError as error:
        print(f"[转换失败] {error}", file=sys.stderr)
        return _common.EXIT_USAGE
    # CLI 边界：兜底捕获并打印一行错误，禁止向操作员泄漏 traceback；
    # 本脚本任何失败都使用退出码 2（不使用 1，避免与 09 的 fail/aborted 混淆）。
    except Exception as error:  # noqa: BLE001
        print(f"[转换失败] {type(error).__name__}: {error}", file=sys.stderr)
        return _common.EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
