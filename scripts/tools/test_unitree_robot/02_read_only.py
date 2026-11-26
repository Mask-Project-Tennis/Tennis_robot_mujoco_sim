# ruff: noqa: N999
# 说明：本目录脚本按分项编号命名（与既有 test_real_robot 序号脚本一致），
# 文件名由任务清单指定，不改成合法标识符形式。
"""R1D 分项验收 02：只读验收（不取得控制权、不发布任何命令）。

流程：加载 profile/hardware/模板并构造本次配置（缺失/非法冻结值在连接前拒绝）
→ 生成独立 attempt 目录 → 由验收库连接、逐拍采集原始反馈 → 清理 → 写证据。

只读用例绝不进入运动阶段：不调用 activate、不发送目标、不发布低层命令；
本脚本不提供 ``--enable-motion``。

退出码：0 = pass；1 = fail/aborted；2 = 参数或配置错误（此时零连接）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 说明：先注入同目录路径，故本导入位于路径设置之后（导入块顺序规则不适用）。
import _common


def _build_parser() -> argparse.ArgumentParser:
    """构造 02 脚本参数解析器（只读，无运动确认参数）。"""
    parser = argparse.ArgumentParser(
        description=(
            "R1D 只读验收：连接后逐拍记录原始反馈，不取得控制权、不发布、"
            "不进入运动阶段。"
        )
    )
    _common.add_common_arguments(parser, motion=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行一次只读验收并映射退出码。"""
    args = _build_parser().parse_args(argv)
    _common.configure_logging(args.log_level)
    try:
        return _common.run_acceptance_attempt(case="read_only", args=args)
    except _common.UsageError as error:
        print(f"[用法错误] {error}", file=sys.stderr)
        return _common.EXIT_USAGE
    # CLI 边界：兜底捕获并打印一行错误，禁止向操作员泄漏 traceback。
    except Exception as error:  # noqa: BLE001
        print(f"[执行失败] {type(error).__name__}: {error}", file=sys.stderr)
        return _common.EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
