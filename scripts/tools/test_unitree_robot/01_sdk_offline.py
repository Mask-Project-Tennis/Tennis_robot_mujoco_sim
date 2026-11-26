# ruff: noqa: N999, I001
# 说明：本目录脚本按分项编号命名（与既有 test_real_robot 序号脚本一致），
# 文件名由任务清单指定，不改成合法标识符形式；导入块因 sys.path 注入被注释分隔，
# 顺序规则不适用（导入顺序即路径注入顺序）。
"""R1D 分项验收 01：离线探测已安装的宇树 SDK（不建 DDS 通道、不连硬件）。

本脚本只检查本机 Python 环境中 SDK 是否存在、版本/模块/接口字段是否可用，
不创建 DDS 参与者、不打开通道、不连接任何硬件。探测结论为“不可验证”时
退出码非 0，且不得被当作通过。

退出码：0 = verified；1 = unverifiable / fail；2 = 参数或产物目录错误。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 说明：先注入同目录路径，故本导入位于路径设置之后（导入块顺序规则不适用）。
import _common
# _common 已把仓库根注入 sys.path。
from src.real.r1d.sdk_probe import probe_r1d_sdk


def _build_parser() -> argparse.ArgumentParser:
    """构造 01 脚本参数解析器（离线探测不需要使能参数）。"""
    parser = argparse.ArgumentParser(
        description=(
            "离线探测宇树 SDK 是否可用（不建 DDS 通道、不连接硬件）；"
            "不可验证时退出码非 0，不得视为通过。"
        )
    )
    _common.add_output_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行一次离线 SDK 探测并映射退出码。"""
    args = _build_parser().parse_args(argv)
    _common.configure_logging(args.log_level)
    try:
        # 离线探测没有机械臂侧别；用单层目录片段 "none"（"n/a" 会被
        # Path 当作子目录，把 attempt 拆成多级目录）。
        attempt = _common.make_attempt_dir(
            Path(args.output_root),
            case="sdk_offline",
            side="none",
            attempt_id=args.attempt_id,
        )
        result = probe_r1d_sdk(attempt)
    except _common.UsageError as error:
        print(f"[用法错误] {error}", file=sys.stderr)
        return _common.EXIT_USAGE
    except OSError as error:
        print(f"[产物错误] 无法写入探测结果：{error}", file=sys.stderr)
        return _common.EXIT_USAGE
    # CLI 边界：兜底捕获并打印一行错误，禁止向操作员泄漏 traceback。
    except Exception as error:  # noqa: BLE001
        print(f"[探测失败] {type(error).__name__}: {error}", file=sys.stderr)
        return _common.EXIT_FAIL
    verdict = str(result.get("verdict"))
    checks = result.get("checks") or {}
    print(f"attempt 目录: {attempt}")
    print(f"离线 SDK 探测结论: {verdict}")
    for name, check in checks.items():
        if isinstance(check, dict):
            status = check.get("status")
            detail = check.get("detail")
            if status != "ok":
                print(f"- {name}: {status}（{detail}）")
    print("注意：machine_acceptance 恒为 False；本结论不构成任何实机通过证据。")
    return _common.EXIT_PASS if verdict == "verified" else _common.EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
