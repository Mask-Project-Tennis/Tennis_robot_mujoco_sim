# ruff: noqa: N999
# 说明：本目录脚本按分项编号命名（与既有 test_real_robot 序号脚本一致），
# 文件名由任务清单指定，不改成合法标识符形式。
"""R1D 分项验收 07：多关节跟踪（multi_joint）。

流程：加载并校验冻结配置 → 打印侧别/关节/目标/增量/阈值摘要与显式执行语义
（``--mode sequential`` 逐关节依次 / ``simultaneous`` 同臂同步）→ 操作员确认
（``--yes`` 或交互输入 ``yes``）→ 生成独立 attempt 目录 → 由验收库连接、激活、
以激活后实测姿态为锚点，对模板 ``deltas_rad`` 中 ≥2 个非零模型关节施加固定
参数升余弦（未选关节目标恒等于锚点，目标始终是模型序 7 维）→ 逐关节误差按
真实发布/反馈时刻配对、逐关节阈值判定（不取平均）→ 停止确认 → 清理。

纪律：

- ``sequential``：每个相位的失败在相位末立即判定；任一关节失败即终止整条序列，
  后续关节目标不再发送（原因前缀 ``序列中止：``），下一个关节必须由操作员重新
  启动一次新尝试（新新鲜锚点 + 完整预检），本脚本不做自动重试/续跑。
- ``simultaneous``：同臂同步执行，单相位内逐关节分别判定，某个关节超阈值即
  fail，其余关节误差仍分别记录在 ``checks.joint_tracking.phases``。
- 缺配对/乱序过时反馈/目标覆盖不足都不能通过（判定在验收库内完成）。
- 未给出 ``--enable-motion``、确认失败或任何参数非法时都在构造传输层之前拒绝
  （零连接）；``--mode`` 非法值由 argparse 以退出码 2 拒绝，发生在构造驱动之前。
- 单次尝试不足以证明实际跟踪能力，本工具不宣称硬实时或实机验收。

退出码：0 = pass；1 = fail/aborted；2 = 参数/确认错误（此时零连接）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 说明：先注入同目录路径，故本导入位于路径设置之后（导入块顺序规则不适用）。
import _common

_SEQUENCE_MODES = ("sequential", "simultaneous")


def _build_parser() -> argparse.ArgumentParser:
    """构造 07 脚本参数解析器（运动脚本，必须显式使能）。"""
    parser = argparse.ArgumentParser(
        description=(
            "R1D 多关节跟踪验收：以实测姿态为锚点，对模板冻结增量中 ≥2 个"
            "非零模型关节施加升余弦；显式区分 sequential（逐关节依次）与"
            "simultaneous（同臂同步），逐关节判定且任一步失败即终止。"
        )
    )
    _common.add_common_arguments(parser, motion=True)
    parser.add_argument(
        "--mode",
        choices=_SEQUENCE_MODES,
        default="sequential",
        help=(
            "多关节执行语义：sequential=逐关节依次（失败即终止序列），"
            "simultaneous=同臂同步（默认 sequential）"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行一次多关节跟踪验收并映射退出码。"""
    args = _build_parser().parse_args(argv)
    _common.configure_logging(args.log_level)
    print(
        f"多关节执行语义: {args.mode}"
        f"（{'逐关节依次，失败即终止序列' if args.mode == 'sequential' else '同臂同步，逐关节分别判定'}）"
    )
    try:
        return _common.run_acceptance_attempt(
            case="multi_joint", args=args, joint_sequence_mode=args.mode
        )
    except _common.UsageError as error:
        print(f"[用法错误] {error}", file=sys.stderr)
        return _common.EXIT_USAGE
    # CLI 边界：兜底捕获并打印一行错误，禁止向操作员泄漏 traceback。
    except Exception as error:  # noqa: BLE001
        print(f"[执行失败] {type(error).__name__}: {error}", file=sys.stderr)
        return _common.EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
