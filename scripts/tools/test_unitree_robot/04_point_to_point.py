# ruff: noqa: N999
# 说明：本目录脚本按分项编号命名（与既有 test_real_robot 序号脚本一致），
# 文件名由任务清单指定，不改成合法标识符形式。
"""R1D 分项验收 04：基于实测姿态与冻结增量的受限平滑点对点。

流程：加载并校验冻结配置 → 打印侧别/关节/目标/增量/阈值摘要 → 操作员确认
（``--yes`` 或交互输入 ``yes``）→ 生成独立 attempt 目录 → 由验收库连接、激活、
以激活后实测姿态为锚点按升余弦生成受限增量目标（不回零）→ 采样模型序反馈、
判定方向/到位/跟踪 → 停止确认 → 清理。

未给出 ``--enable-motion``、确认失败或任何参数非法时都在构造传输层之前拒绝
（零连接）。

退出码：0 = pass；1 = fail/aborted；2 = 参数/确认错误（此时零连接）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 说明：先注入同目录路径，故本导入位于路径设置之后（导入块顺序规则不适用）。
import _common


def _build_parser() -> argparse.ArgumentParser:
    """构造 04 脚本参数解析器（运动脚本，必须显式使能）。"""
    parser = argparse.ArgumentParser(
        description=(
            "R1D 受限点对点验收：以实测姿态为锚点叠加冻结增量，"
            "升余弦平滑到目标；验证方向、到位与反馈一致性，不自动回零。"
        )
    )
    _common.add_common_arguments(parser, motion=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行一次点对点验收并映射退出码。"""
    args = _build_parser().parse_args(argv)
    _common.configure_logging(args.log_level)
    try:
        return _common.run_acceptance_attempt(case="point_to_point", args=args)
    except _common.UsageError as error:
        print(f"[用法错误] {error}", file=sys.stderr)
        return _common.EXIT_USAGE
    # CLI 边界：兜底捕获并打印一行错误，禁止向操作员泄漏 traceback。
    except Exception as error:  # noqa: BLE001
        print(f"[执行失败] {type(error).__name__}: {error}", file=sys.stderr)
        return _common.EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
