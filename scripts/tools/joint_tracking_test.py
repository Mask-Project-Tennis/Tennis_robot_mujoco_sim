"""单关节跟踪实验 CLI 入口。

组装 src/joint_test/ 下已有的 6 个组件（types/waveform/recorder/safety/
analyzer/plotter/robot_adapter/experiment），按命令行参数构造对应后端，
运行单次或扫频跟踪实验，输出 NPZ/CSV/PNG 与终端指标摘要。

任何归位/运动之前都会完成整组参数解析与安全预检：
  - 波形字段组合、幅值/频率/持续时间、扫频频率列表、偏置角等输入先做
    合法性校验（非法即中文报错并非零退出，不产生未捕获 traceback）；
  - 真机路径在连接后、归位前构造 JointSafetyGuard 并对全部计划频点执行
    check_preconditions，任一失败都拒绝运行。

用法示例:
  # 仿真单次正弦测试
  python scripts/tools/joint_tracking_test.py --backend sim \
      --waveform sine --joint 2 --freq 1.0 --amplitude 0.2 --duration 5.0

  # 仿真 + FakeRobot 对比
  python scripts/tools/joint_tracking_test.py --backend sim --compare-fake \
      --waveform chirp --joint 2 --freq 0.1 --end-freq 5.0 \
      --amplitude 0.2 --duration 10.0

  # 批量扫频（生成 Bode 图）
  python scripts/tools/joint_tracking_test.py --backend sim --sweep \
      --joint 2 --sweep-freqs 0.1,0.2,0.5,1.0,2.0,3.0,5.0 --amplitude 0.1

  # 慢动作（便于观察）
  python scripts/tools/joint_tracking_test.py --backend sim --speed 0.5 \
      --waveform sine --joint 2 --freq 1.0 --amplitude 0.2 --duration 3.0

  # 真机测试（强制安全参数，交互式确认）
  python scripts/tools/joint_tracking_test.py --backend real \
      --i-understand-real-risk \
      --waveform sine --joint 2 --freq 0.5 --amplitude 0.05 --duration 3.0
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

# sys.path 注入（参考 rm65_joint_viewer.py / scan_joint_safety.py 风格）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.artifacts import (
    RunContext,
    build_point_plan_entry,
    build_run_metadata,
    create_run,
)
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.parameters import (
    build_sweep_plan,
    resolve_waveform_config,
)
from src.joint_test.plotter import ResultPlotter
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.safety import JointSafetyGuard
from src.joint_test.types import (
    BackendType,
    TestConfig,
    WaveformConfig,
    WaveformType,
)
from src.robot.constants import DT, INIT_Q, INIT_Q_REAL, KD, KP

logger = logging.getLogger(__name__)


def speed_type(x: str) -> float:
    """argparse 类型校验函数：--speed 必须落在 (0, 1.0] 区间。

    Args:
        x: 命令行原始字符串。

    Returns:
        解析后的浮点速度比例。

    Raises:
        argparse.ArgumentTypeError: 当值不在 (0, 1.0] 时。
    """
    v = float(x)
    if not 0.0 < v <= 1.0:
        raise argparse.ArgumentTypeError(
            f"--speed 必须在 (0, 1.0]，得到 {v}"
        )
    return v


def build_sim_adapter(dt: float) -> RobotAdapter:
    """构造仿真 adapter（RM65Env，位置模式）。

    Args:
        dt: 控制时间步长 (s)。

    Returns:
        RobotAdapter 包装的 MuJoCo 仿真环境。
    """
    from src.sim.rm65_env import RM65Env

    model_path = (
        Path(__file__).resolve().parent.parent.parent
        / "src" / "robot" / "rm65_model.xml"
    )
    env = RM65Env(model_path=model_path, dt=dt)
    try:
        env.configure_actuator_mode("position", kp=KP, kd=KD)
    except Exception as e:  # pragma: no cover - 兜底  # noqa: BLE001
        logger.warning("configure_actuator_mode 失败（可能已默认位置模式）: %s", e)
    return RobotAdapter(env, BackendType.SIM, safety_guard=None)


def build_fake_adapter(dt: float) -> RobotAdapter:
    """构造 FakeRobot adapter（完美跟踪 Mock，零硬件依赖）。

    Args:
        dt: 控制时间步长 (s)。

    Returns:
        RobotAdapter 包装的 FakeRobot 实例。
    """
    from src.real.rm65.fake_robot import FakeRobot

    fake_robot = FakeRobot(INIT_Q.copy(), dt=dt)
    return RobotAdapter(fake_robot, BackendType.FAKE, safety_guard=None)


def _parse_sweep_frequencies(raw: str) -> list[float]:
    """解析 --sweep-freqs，空列表或含非法数值时抛 ValueError。

    Args:
        raw: 逗号分隔的频率字符串。

    Returns:
        按输入顺序排列的频率列表（保留重复值）。

    Raises:
        ValueError: 列表为空、含空项或含非数值项时。
    """
    items = [item.strip() for item in raw.split(",")]
    if len(items) == 0 or any(item == "" for item in items):
        raise ValueError("--sweep-freqs 不能为空，且不能包含空项")
    frequencies: list[float] = []
    for item in items:
        try:
            frequencies.append(float(item))
        except ValueError as exc:
            raise ValueError(f"--sweep-freqs 含非法数值: {item!r}") from exc
    return frequencies


def _resolve_offset(args: argparse.Namespace, base_q: np.ndarray) -> float:
    """解析偏置角：显式 --offset 优先，否则取 base_q[joint]。"""
    if args.offset is not None:
        return float(args.offset)
    return float(base_q[args.joint])


def _prepare_configs(
    args: argparse.Namespace,
    base_q: np.ndarray,
) -> tuple[list[WaveformConfig], list[float] | None]:
    """在任何连接/归位/运动前完成整组参数解析与合法性校验。

    扫频模式用 build_sweep_plan 一次构造并校验全部频点；单次模式用
    resolve_waveform_config 解析出唯一规范化配置。无关字段组合
    （如 SINE + --end-freq）会由解析函数直接拒绝。

    Args:
        args: 解析后的命令行参数。
        base_q: 基础关节角 (6,)，用于计算默认偏置与限位参考。

    Returns:
        (按序排列的规范化配置列表, 扫频频率列表；单次模式为 None)。

    Raises:
        ValueError: 任一参数或组合非法时。
    """
    waveform = WaveformType(args.waveform)
    offset = _resolve_offset(args, base_q)
    if args.sweep:
        frequencies = _parse_sweep_frequencies(args.sweep_freqs)
        plan = build_sweep_plan(
            joint_idx=args.joint,
            frequencies_hz=frequencies,
            amplitude_rad=args.amplitude,
            waveform=waveform,
            duration_s=args.duration,
            offset_rad=offset,
            dt=DT,
            end_frequency_hz=args.end_freq,
            step_target_rad=args.step_target,
        )
        return list(plan), frequencies

    wave_cfg = WaveformConfig(
        waveform=waveform,
        joint_idx=args.joint,
        frequency_hz=args.freq,
        amplitude_rad=args.amplitude,
        offset_rad=offset,
        duration_s=args.duration,
        end_frequency_hz=args.end_freq,
        step_target_rad=args.step_target,
    )
    return [resolve_waveform_config(wave_cfg, DT)], None


def _check_guard(
    planned: list[WaveformConfig],
    guard: JointSafetyGuard,
) -> None:
    """对全部计划频点执行 guard 预检，任一失败即抛 ValueError。

    Args:
        planned: 已解析的规范化波形配置列表。
        guard: 真机安全防护器。

    Raises:
        ValueError: 任一频点预检未通过（消息含具体原因）。
    """
    for index, wave_cfg in enumerate(planned):
        reasons = guard.check_preconditions(wave_cfg, dt=DT)
        if reasons:
            if len(planned) == 1:
                prefix = "安全预检未通过"
            else:
                prefix = f"第 {index} 个频点安全预检未通过"
            raise ValueError(prefix + ": " + "；".join(reasons))


def _build_real_run_metadata(
    planned: list[WaveformConfig],
    args: argparse.Namespace,
    base_q: np.ndarray,
    analyzer: MetricsAnalyzer,
) -> dict[str, Any]:
    """构造真机运行首次运动前持久化的运行级元数据（R6.2 冻结结构）。

    真机单次 CLI 的扫频模式只产生一个 sweep（该关节全部计划频点），因此
    save_png 时其 bode 产物必须进入 required_artifacts；单次模式无必需产物。

    Args:
        planned: 已解析的规范化波形配置列表（即完整执行计划）。
        args: 解析后的命令行参数。
        base_q: 基础关节角 (6,)。
        analyzer: 本次运行实际使用的指标分析器。

    Returns:
        可直接传给 ``create_run`` 的运行级元数据字典。
    """
    backend = BackendType.REAL
    plan_entries = [
        build_point_plan_entry(config, backend, DT, args.speed)
        for config in planned
    ]
    # 扫频模式没有逐点弹窗语义：experiment.run_sweep 的 sweep_output_options
    # 固定 realtime_plot=False，声明必须与之一致，否则会在运动前被
    # validate_execution 以“输出开关不一致”误拒。单次模式保持原实参。
    realtime_plot = (
        False
        if args.sweep
        else bool(args.realtime and not args.no_plot)
    )
    # 运行级元数据（含必需产物声明）统一由共享 builder 推导：sweep 且
    # save_png 时声明该 sweep 的 bode，single 无汇总产物。R6-12/M01。
    return build_run_metadata(
        mode="sweep" if args.sweep else "single",
        plan=plan_entries,
        output_options={
            "save_npz": bool(args.save_npz),
            "save_csv": bool(args.save_csv),
            "save_png": bool(args.save_png),
            "print_metrics": not args.no_metrics,
            "realtime_plot": realtime_plot,
        },
        base_q=base_q,
        analysis_config=analyzer.config,
        sweep_point_counts=(len(plan_entries),) if args.sweep else (),
    )


def _finish_run_best_effort(
    context: RunContext,
    status: str,
    error: str,
) -> None:
    """尽力结束外部注入的运行上下文（失败只记录日志，不掩蔽原始异常）。

    Args:
        context: 已创建的运行上下文。
        status: 目标状态（``aborted``/``failed``）。
        error: 记录到 manifest 的错误/取消原因。
    """
    try:
        context.finish(status=status, error=error)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("运行上下文结束失败 (status=%s): %s", status, exc)


def _finish_run_required(
    context: RunContext,
    status: str,
    error: str,
) -> None:
    """严格结束外部注入的运行上下文（持久化失败必须上抛）。

    用于用户主动取消等必须落盘的终态：若 ``finish`` 写盘失败，异常传播到
    main 并转为非零退出码，避免 CLI 以 0 退出而 manifest 仍停在 running。

    Args:
        context: 已创建的运行上下文。
        status: 目标终态（``aborted``）。
        error: 记录到 manifest 的错误/取消原因。
    """
    context.finish(status=status, error=error)


def _sweep_completion_message(point_count: int, *, save_png: bool) -> str:
    """构造扫频完成提示，仅在确实请求保存 PNG 时才声称 Bode 图已保存。

    Args:
        point_count: 扫频频点数量。
        save_png: 本次运行是否启用 PNG 保存。

    Returns:
        终端提示文本；``save_png=False`` 时不包含“Bode 图已保存”。
    """
    message = f"\n扫频完成: {point_count} 个频率点"
    if save_png:
        message += "，Bode 图已保存"
    return message


def _run_real_backend(args: argparse.Namespace) -> None:
    """真机后端编排：连接 → 参数校验/guard 预检 → 持久化运行配置 → 归位 → 运行实验。

    整个真机操作从连接后到断开前被 try/finally 保护；
    参数/预检失败会抛出 ValueError（由 main 统一转为非零退出），
    finally 仍会执行 safe_disconnect。

    R6.2：在首个 ``home_to_pose``（首次运动）之前必须成功创建并落盘完整
    运行配置（``create_run``），输出目录不可写时在运动前失败；运行成功由
    本函数 finish(completed)，用户取消/异常/中断时尽力 finish(aborted/failed)，
    不遗留伪 completed。

    Args:
        args: 解析后的命令行参数。
    """
    if not args.i_understand_real_risk:
        raise SystemExit(
            "真机模式必须加 --i-understand-real-risk 表示已理解风险"
        )

    from scripts.tools.test_real_robot._connect import (
        home_to_pose,
        init_algo,
        load_and_connect,
        safe_disconnect,
    )

    # A2 兼容边：真机后端仍经旧路径 facade 延迟导入 SafetyMonitor，保留
    # tests/test_joint_tracking_cli_artifacts.py 的历史 monkeypatch 契约。
    from src.real.safety_monitor import SafetyMonitor

    # ① 连接（此后任何异常都必须经过 finally 安全断开）
    ri, cfg = load_and_connect(args.config)
    run_context: RunContext | None = None
    # 终态是否已提交（成功 finish 或严格 aborted 落盘）：一旦提交，后续异常
    # 处理不得再用 best-effort 写 failed 覆盖已持久化的终态。
    context_settled = False
    try:
        # ② 连接后、任何归位/运动前：整组参数解析 + guard 构造 + 全点预检
        base_q = INIT_Q_REAL.copy()
        planned, sweep_freqs = _prepare_configs(args, base_q)
        guard = JointSafetyGuard(
            q_lower=cfg.q_lower,
            q_upper=cfg.q_upper,
            qdot_max=cfg.max_qdot,
            max_amplitude_rad=args.max_real_amplitude,
            max_frequency_hz=args.max_real_freq,
        )
        _check_guard(planned, guard)

        monitor = SafetyMonitor(cfg, ri)
        algo = None if args.no_algo_check else init_algo()

        # ③ 显示当前角度
        state = ri.get_arm_state()
        print(f"\n当前关节角度 (度): {np.degrees(state[:6]).round(2)}")

        # ③.5 首次运动前持久化完整运行配置（R6.2）：analyzer/plotter/RunContext
        # 必须在任何 home_to_pose 之前成功创建并写入磁盘；输出目录不可写时
        # 在此失败，此时 home/reset/step 均为 0，finally 仍会安全断开。
        analyzer = MetricsAnalyzer()
        plotter = ResultPlotter(
            Path(args.output_dir),
            backend="Agg" if args.no_plot else "TkAgg",
        )
        run_context = create_run(
            Path(args.output_dir),
            _build_real_run_metadata(planned, args, base_q, analyzer),
        )
        # 运行目录经 logging/stderr 输出，不污染指标 stdout
        logger.info("运行目录: %s", run_context.path.resolve())

        # ④ YES 确认（归位）
        confirm = input(
            "\n即将归位到 INIT_Q_REAL 并运行跟踪实验，输入 YES 确认: "
        )
        if confirm.strip().upper() != "YES":
            context_settled = True
            _finish_run_required(
                run_context, "aborted", "用户取消（未归位，无运动）",
            )
            return

        # ⑤ 归位
        home_to_pose(ri, monitor, algo, base_q, duration=1.0)

        # ⑥ 确认到位
        final_state = ri.get_arm_state()
        error_deg = np.degrees(final_state[:6] - base_q)
        print(f"\n到位误差 (度): {error_deg.round(2)}")

        # ⑦ 非扫频模式加二次确认（展示的均为已解析规范化配置）
        if not args.sweep:
            resolved = planned[0]
            confirm2 = input(
                f"\n即将运行 {resolved.waveform.value} J{resolved.joint_idx} 跟踪, "
                f"频率 {resolved.frequency_hz} Hz, 幅值 {resolved.amplitude_rad} rad, "
                f"偏置 {resolved.offset_rad:.3f} rad, "
                f"持续 {resolved.duration_s}s. 输入 YES 确认: "
            )
            if confirm2.strip().upper() != "YES":
                context_settled = True
                _finish_run_required(
                    run_context, "aborted", "用户取消（已归位、未运行实验）",
                )
                return

        # ⑧ 构造 adapter 与 experiment（运行上下文已在上方创建并注入）
        adapter = RobotAdapter(ri, BackendType.REAL, safety_guard=guard)
        dt = DT
        experiment = TrackingExperiment(
            adapter, analyzer, plotter, dt, base_q,
            speed_ratio=args.speed, backend=BackendType.REAL,
            run_context=run_context,
        )

        # ⑨ 运行（显式传递 --offset/--end-freq/--step-target 与保存开关）
        if args.sweep:
            sweep = experiment.run_sweep(
                joint_idx=args.joint,
                frequencies_hz=sweep_freqs or [],
                amplitude_rad=args.amplitude,
                waveform=WaveformType(args.waveform),
                duration_s=args.duration,
                compare_fake=args.compare_fake,
                save_npz=args.save_npz,
                save_csv=args.save_csv,
                save_png=args.save_png,
                print_metrics=not args.no_metrics,
                pre_sweep_home=lambda: home_to_pose(ri, monitor, algo, base_q),
                offset_rad=planned[0].offset_rad,
                end_frequency_hz=args.end_freq,
                step_target_rad=args.step_target,
            )
            print(
                _sweep_completion_message(
                    len(sweep.frequencies_hz), save_png=args.save_png
                )
            )
            for f, rmse in zip(sweep.frequencies_hz, sweep.rmses_rad):
                print(f"  f={f:.3f} Hz  RMSE={rmse:.6f} rad")
        else:
            resolved = planned[0]
            cfg_test = TestConfig(
                waveform_cfg=resolved,
                backend=BackendType.REAL,
                realtime_plot=args.realtime and not args.no_plot,
                save_npz=args.save_npz,
                save_csv=args.save_csv,
                save_png=args.save_png,
                print_metrics=not args.no_metrics,
                compare_fake=args.compare_fake,
            )
            _result, metrics = experiment.run_single(cfg_test)
            print(f"\n实验完成: RMSE={metrics.rmse_rad:.6f} rad")

        # ⑩ 运行成功：完成运行记录（注入上下文时由调用方本函数负责 finish）
        run_context.finish(status="completed")
        context_settled = True
    except KeyboardInterrupt:
        if run_context is not None and not context_settled:
            _finish_run_best_effort(
                run_context, "aborted", "用户中断（KeyboardInterrupt）",
            )
        raise
    except BaseException as exc:  # 尽力记录后原样抛出，不掩蔽原始异常
        if run_context is not None and not context_settled:
            _finish_run_best_effort(
                run_context, "failed", f"{type(exc).__name__}: {exc}",
            )
        raise
    finally:
        safe_disconnect(ri)


def _run_sim_backend(args: argparse.Namespace) -> None:
    """sim/fake 后端编排：先解析校验参数 → 构造适配器 → 运行实验。

    Args:
        args: 解析后的命令行参数。
    """
    dt = DT
    backend = BackendType(args.backend)
    base_q = INIT_Q.copy()

    # 运动前（环境构造前）完成整组参数解析与合法性校验
    planned, sweep_freqs = _prepare_configs(args, base_q)

    analyzer = MetricsAnalyzer()
    plotter = ResultPlotter(
        Path(args.output_dir),
        backend="Agg" if args.no_plot else "TkAgg",
    )
    # 运行目录经 logging/stderr 输出，不污染指标 stdout
    logger.info("输出目录: %s", plotter.output_dir.resolve())

    adapter = (
        build_sim_adapter(dt) if backend == BackendType.SIM
        else build_fake_adapter(dt)
    )

    experiment = TrackingExperiment(
        adapter, analyzer, plotter, dt,
        base_q=base_q,
        speed_ratio=args.speed,
        backend=backend,
    )

    if args.sweep:
        sweep = experiment.run_sweep(
            joint_idx=args.joint,
            frequencies_hz=sweep_freqs or [],
            amplitude_rad=args.amplitude,
            waveform=WaveformType(args.waveform),
            duration_s=args.duration,
            compare_fake=args.compare_fake,
            save_npz=args.save_npz,
            save_csv=args.save_csv,
            save_png=args.save_png,
            print_metrics=not args.no_metrics,
            offset_rad=planned[0].offset_rad,
            end_frequency_hz=args.end_freq,
            step_target_rad=args.step_target,
        )
        print(
            _sweep_completion_message(
                len(sweep.frequencies_hz), save_png=args.save_png
            )
        )
        for f, rmse in zip(sweep.frequencies_hz, sweep.rmses_rad):
            print(f"  f={f:.3f} Hz  RMSE={rmse:.6f} rad")
    else:
        cfg_test = TestConfig(
            waveform_cfg=planned[0],
            backend=backend,
            realtime_plot=args.realtime and not args.no_plot,
            save_npz=args.save_npz,
            save_csv=args.save_csv,
            save_png=args.save_png,
            print_metrics=not args.no_metrics,
            compare_fake=args.compare_fake,
        )
        _result, metrics = experiment.run_single(cfg_test)
        print(f"\n实验完成: RMSE={metrics.rmse_rad:.6f} rad")


def main() -> None:
    """CLI 主入口：解析参数 → 构造组件 → 运行实验。

    输入/预检类 ValueError 统一转为中文错误提示 + SystemExit(1)，
    避免把未捕获 traceback 抛给操作员；真机 finally 断开已在
    _run_real_backend 内部保证。
    """
    from scripts.tools.test_real_robot import _connect

    parser = argparse.ArgumentParser(
        description="单关节跟踪实验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── 后端选择 ──
    parser.add_argument(
        "--backend", choices=["sim", "fake", "real"], default="sim",
        help="后端类型（默认 sim）",
    )

    # ── 波形参数 ──
    parser.add_argument(
        "--waveform",
        choices=[w.value for w in WaveformType],
        default="sine",
        help="波形类型（默认 sine）",
    )
    parser.add_argument(
        "--joint", type=int, default=2, choices=range(6),
        help="测试关节编号 0-5（默认 2）",
    )
    parser.add_argument(
        "--freq", type=float, default=1.0,
        help="波形频率 Hz（默认 1.0）",
    )
    parser.add_argument(
        "--amplitude", type=float, default=0.2,
        help="波形幅值 rad（默认 0.2）",
    )
    parser.add_argument(
        "--duration", type=float, default=5.0,
        help="持续时间 s（默认 5.0）",
    )
    parser.add_argument(
        "--end-freq", type=float, default=None,
        help="Chirp 终止频率 Hz",
    )
    parser.add_argument(
        "--step-target", type=float, default=None,
        help="Step 目标角度 rad",
    )
    parser.add_argument(
        "--offset", type=float, default=None,
        help="直流偏置 rad（默认 base_q[joint]）",
    )

    # ── 模式 ──
    parser.add_argument(
        "--sweep", action="store_true",
        help="批量扫频模式（生成 Bode 图）",
    )
    parser.add_argument(
        "--sweep-freqs", type=str,
        default="0.1,0.2,0.5,1.0,2.0,3.0,5.0",
        help="扫频频率列表，逗号分隔",
    )

    # ── 输出 ──
    parser.add_argument(
        "--output-dir", type=str,
        default="results/joint_tracking",
        help="输出目录（默认 results/joint_tracking）",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="不弹窗（CI 友好，强制 Agg backend）",
    )
    parser.add_argument(
        "--realtime", action="store_true",
        help="实验后弹窗显示",
    )
    parser.add_argument(
        "--save-npz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="保存 NPZ（默认开启，可用 --no-save-npz 关闭）",
    )
    parser.add_argument(
        "--save-csv",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="保存 CSV（默认关闭，可用 --save-csv 开启）",
    )
    parser.add_argument(
        "--save-png",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="保存 PNG（默认开启，可用 --no-save-png 关闭）",
    )
    parser.add_argument(
        "--no-metrics", action="store_true",
        help="不打印指标到终端",
    )
    parser.add_argument(
        "--compare-fake", action="store_true",
        help="附加 FakeRobot 完美跟踪基准线",
    )

    # ── 速度控制 ──
    parser.add_argument(
        "--speed", type=speed_type, default=1.0,
        help="速度比例 (0, 1.0]，1.0=最大速度，0.5=半速（默认 1.0）",
    )

    # ── 真机专用 ──
    parser.add_argument(
        "--i-understand-real-risk", action="store_true",
        help="真机模式必须加此 flag 表示已理解风险",
    )
    parser.add_argument(
        "--max-real-amplitude", type=float, default=0.05,
        help="真机模式幅值硬上限 rad（默认 0.05）",
    )
    parser.add_argument(
        "--max-real-freq", type=float, default=1.0,
        help="真机模式频率硬上限 Hz（默认 1.0）",
    )
    _connect.add_config_arg(parser)
    parser.add_argument(
        "--no-algo-check", action="store_true", default=False,
        help="跳过 SDK Algo 自碰撞/奇异性检查",
    )

    # ── 其他 ──
    parser.add_argument(
        "--log-level", default="INFO",
        help="日志级别（默认 INFO）",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    try:
        if args.backend == "real":
            _run_real_backend(args)
        else:
            _run_sim_backend(args)
    except (ValueError, TypeError) as exc:
        # 输入/安全预检错误：中文提示 + 非零退出，不泄漏 traceback
        print(f"\n❌ 输入或安全预检错误: {exc}")
        raise SystemExit(1) from None
    except (OSError, RuntimeError) as exc:
        # 运行期失败（文件系统/内部状态等）：中文提示 + 非零退出
        print(f"\n❌ 实验执行失败: {exc}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
