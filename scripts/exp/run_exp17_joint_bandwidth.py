"""exp17 单关节带宽表征兼容入口（委托 ``run_rm65_joint_bandwidth``）。

本模块历史上是 ``scripts/exp/run_exp17_joint_bandwidth.py`` 的完整实现，
J2b 迁移后只保留兼容 facade：
- 既有可导入名字（常量、``CutoffEstimate``、各纯函数 helper、绘图函数）继续
  从本模块导出，且是与 :mod:`scripts.exp.run_rm65_joint_bandwidth` **同一对象**
  （禁止第二份实现）；
- ``main()`` 以旧参数集（sim 后端、6 关节、8 频率、3 s、0.1 rad）委托新批量
  实现；命令行参数由正式批量 CLI 的同一解析器解析（未知参数非零退出、
  ``--help`` 只显示帮助且不执行实验），不再硬编码忽略 ``sys.argv``；
- 旧参数集与模块级全局只作为“默认层”：``--experiment-config`` 指向的批量 YAML
  与显式 CLI 项会覆盖它们（优先级：内置默认 < 旧默认层 < YAML < 显式 CLI）；
- 模块级 ``OUTPUT_DIR/RM65Env/TrackingExperiment/FREQUENCIES_HZ`` 等全局变量
  在 ``main()`` 调用时读取，供既有测试 monkeypatch 注入替身（接缝冻结）。

布局语义与旧版差异：新运行根形如 ``<OUTPUT_DIR>/<run_id>/``，其中包含
``config.json``、``manifest.json``、``results.csv``、``figures/`` 等产物；
不再把每 sweep 的 ``bode`` 图从 ``raw/`` 复制到 ``figures/``（避免重复产物）。
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from pathlib import Path

# sys.path 注入（脚本位于 scripts/exp/）
_PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT))

from scripts.exp import run_rm65_joint_bandwidth as _batch_impl
from src.joint_test.experiment import TrackingExperiment
from src.robot.constants import DT, INIT_Q
from src.sim.rm65_env import RM65Env

logger = logging.getLogger(__name__)

# 旧模块公开常量/helper 的同对象转发（赋值即同一对象，禁止第二份实现）
AMPLITUDE_CUTOFF_THRESHOLD = _batch_impl.AMPLITUDE_CUTOFF_THRESHOLD
AMPLITUDE_RAD = _batch_impl.AMPLITUDE_RAD
CUTOFF_CROSSED = _batch_impl.CUTOFF_CROSSED
CUTOFF_INSUFFICIENT = _batch_impl.CUTOFF_INSUFFICIENT
CUTOFF_NO_CROSSING = _batch_impl.CUTOFF_NO_CROSSING
CUTOFF_NON_MONOTONIC = _batch_impl.CUTOFF_NON_MONOTONIC
CUTOFF_NOT_APPLICABLE = _batch_impl.CUTOFF_NOT_APPLICABLE
CUTOFF_STARTS_BEYOND = _batch_impl.CUTOFF_STARTS_BEYOND
CSV_COLS = _batch_impl.CSV_COLS
CutoffEstimate = _batch_impl.CutoffEstimate
DURATION_S = _batch_impl.DURATION_S
FREQUENCIES_HZ = _batch_impl.FREQUENCIES_HZ
JOINTS = _batch_impl.JOINTS
JOINT_NAMES = _batch_impl.JOINT_NAMES
METADATA_CSV_COLS = _batch_impl.METADATA_CSV_COLS
OLD_CSV_COLS = _batch_impl.OLD_CSV_COLS
PHASE_CUTOFF_THRESHOLD_DEG = _batch_impl.PHASE_CUTOFF_THRESHOLD_DEG
PHASE_WRAP_BREAK_DEG = _batch_impl.PHASE_WRAP_BREAK_DEG
_as_float_vector = _batch_impl._as_float_vector
_combined_timebase = _batch_impl._combined_timebase
_find_cutoff = _batch_impl._find_cutoff
_format_cutoff = _batch_impl._format_cutoff
_has_direction_crossing = _batch_impl._has_direction_crossing
_interpolate_crossing = _batch_impl._interpolate_crossing
_metric_csv_row = _batch_impl._metric_csv_row
_plot_all_joints_bode = _batch_impl._plot_all_joints_bode
_plot_bandwidth_summary = _batch_impl._plot_bandwidth_summary
_summarize_cutoff = _batch_impl._summarize_cutoff
_sweep_cutoffs = _batch_impl._sweep_cutoffs
_validate_cutoff_inputs = _batch_impl._validate_cutoff_inputs

# 正式批量 CLI 的公开解析/入口函数（同一对象转发，旧入口不再复制编排）
build_arg_parser = _batch_impl.build_arg_parser
collect_overrides = _batch_impl.collect_overrides
run_configured_batch = _batch_impl.run_configured_batch
run_exp17_entry = _batch_impl.run_exp17_entry

# 旧入口默认输出根（J2b 起不再写 experiment_data，落在 results 下）
OUTPUT_DIR = _PROJECT / "results" / "exp17_joint_bandwidth"

# 本脚本文件名：用于区分“真实脚本运行”与 pytest 等程序化调用
_SCRIPT_NAME = "run_exp17_joint_bandwidth.py"


def main(argv: Sequence[str] | None = None) -> Path:
    """以旧参数集执行一次带宽表征（委托新批量实现）。

    命令行参数由正式批量 CLI 的同一解析器解析（未知参数非零退出、
    ``--help`` 只显示帮助不执行实验）；未显式提供的参数沿用旧默认值
    （sim 后端、6 关节、8 频率、3 s、0.1 rad），但 ``--experiment-config``
    指向的 YAML 与显式 CLI 项会覆盖旧默认值（旧参数集只作为默认层）。

    在调用时读取模块级全局变量（``OUTPUT_DIR``/``RM65Env``/
    ``TrackingExperiment``/``JOINT_NAMES``/``INIT_Q``/``FREQUENCIES_HZ`` 等），
    因此既有测试的 monkeypatch 仍然生效（接缝冻结）。

    Args:
        argv: 命令行参数；None 表示真实脚本运行（使用 ``sys.argv``）。
            当 ``sys.argv[0]`` 不是本脚本（pytest 等程序化调用）时按空参数
            解析，与旧版忽略 ``sys.argv`` 的行为保持一致。

    Returns:
        本次运行的运行目录（``<OUTPUT_DIR>/<run_id>``）。

    Raises:
        SystemExit: ``--help``（退出码 0）或未知参数（非零）。
        ValueError: 配置或执行计划校验失败。
        OSError: 运行产物写入失败。
    """
    if argv is None and Path(sys.argv[0]).name != _SCRIPT_NAME:
        # pytest 等程序化调用：忽略进程级 sys.argv，保留旧 monkeypatch 测试语义
        argv = ()
    # 旧参数集在调用时读取模块全局，保证 monkeypatch 注入的替身生效
    legacy_overrides: dict[str, object] = {
        "joints": list(JOINTS),
        "frequencies_hz": list(FREQUENCIES_HZ),
        "amplitude_rad": AMPLITUDE_RAD,
        "duration_s": DURATION_S,
        "dt": DT,
    }
    run_dir = run_exp17_entry(
        argv,
        output_root=Path(OUTPUT_DIR),
        env_cls=RM65Env,
        experiment_cls=TrackingExperiment,
        joint_names=list(JOINT_NAMES),
        base_q=INIT_Q,
        legacy_overrides=legacy_overrides,
    )
    # 打印运行目录绝对路径，便于人工与既有测试定位（不改变旧报告文本）
    print(f"\n运行目录: {run_dir.resolve()}")
    logger.info("exp17 兼容入口完成（已委托 run_rm65_joint_bandwidth）。")
    return run_dir


if __name__ == "__main__":
    main()
