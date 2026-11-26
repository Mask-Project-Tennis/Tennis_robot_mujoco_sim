"""组合 5 组件，编排单次/批量跟踪实验。

S1 产物集成（冻结合同见 s0-contract §3）：
- 未注入 ``RunContext`` 时，每次顶层 ``run_single`` / ``run_sweep`` 会在
  ``plotter.output_dir`` 下创建一份运行目录，成功结束时 ``finish(completed)``；
  失败/中断时尽力把运行/点标记为 ``failed`` / ``aborted`` 后重抛原始异常。
- 注入共享 ``RunContext`` 时不创建/不结束运行、不写 config，只使用
  ``allocate_point`` / ``complete_point`` / ``fail_point`` 登记结果。
- 点级产物固定写入点目录：``tracking.npz`` / ``tracking.csv`` /
  ``tracking.png``（``metrics.json`` 由 ``complete_point`` 自动补写）；
  扫频汇总图写入 ``sweeps/<sweep_id>/bode.png`` 并登记 ``bode`` 产物。
- 文件账本只在编排器顶层维护一份：每保存成功一个文件就立即登记，后续
  文件保存失败时 ``fail_point`` 收到的是已成功部分（不扫描目录猜测）。
- 共享上下文是运行级声明（分析配置/基础角/输出开关/计划点）；运动前先用
  :meth:`RunContext.validate_execution` 校验实际执行配置，不一致时在任何
  home/step 之前拒绝，绝不改初始 config 迁就。
- 扫频执行期间点必须落在同一个运行：显式 ``run_context`` 与构造上下文
  矛盾时拒绝；``_active_sweep_context`` 优先于构造上下文解析点归属。
- 扫频作用域由 ``RunContext.allocate_sweep`` 打开、``end_sweep`` 关闭：本轮
  扫频结束（正常返回/绘图失败/KeyboardInterrupt）后 ``run_sweep`` 在
  ``finally`` 中关闭作用域，后续单点不再继承旧 ``sweep_id``；关闭失败不得
  覆盖正在传播的首个异常。上一轮作用域未关闭时拒绝嵌套启动扫频。
- 本轮将产出 Bode 时，``run_sweep`` 在分配 sweep/回零/运动之前用
  :meth:`RunContext.validate_sweep_requirements` 核对运行级
  ``required_artifacts`` 已冻结声明；共享上下文不得绕过该清单。
- 运行级元数据统一由 :func:`src.joint_test.artifacts.build_run_metadata`
  构造（experiment 不维护第二份必需产物推导）。
- ``save_png`` 同时控制点级 PNG 与扫频汇总 PNG；``print_metrics`` 只控制
  终端打印；``realtime_plot`` 只控制弹窗（弹窗不落盘）。全部关闭时仍写
  manifest/config/metrics 等 JSON 元数据。
- 不提供断点恢复：中断后已完成的点保留，未执行的点标记 ``not_run``。
"""
from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.artifacts import (
    PointContext,
    RunContext,
    build_point_plan_entry,
    build_run_metadata,
    create_run,
)
from src.joint_test.parameters import (
    build_sweep_plan,
    normalize_joint_idx,
    resolve_waveform_config,
)
from src.joint_test.plotter import ResultPlotter
from src.joint_test.recorder import TrackingRecorder
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.types import (
    BackendType,
    Metrics,
    SweepResult,
    TestConfig,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)
from src.joint_test.waveform import WaveformGenerator
from src.real.adaptive_timer import AdaptiveTimer

logger = logging.getLogger(__name__)

# 点级/扫频级产物的冻结文件名（合同）
_POINT_NPZ_NAME = "tracking.npz"
_POINT_CSV_NAME = "tracking.csv"
_POINT_PNG_NAME = "tracking.png"
_BODE_NAME = "bode.png"


class TrackingExperiment:
    """编排器：依赖注入组件，运行单次或批量实验。

    通过 speed_ratio 控制实验节奏:
        - speed_ratio=1.0 (默认): Sim 无 pacing，Real 实时
        - speed_ratio<1.0: 慢放（用于观察）

    Attributes:
        _adapter: 机器人适配器。
        _analyzer: 指标分析器。
        _plotter: 绘图器。
        _dt: 控制周期（秒）。
        _base_q: 基础关节角（弧度，6 维）。
        _speed_ratio: 时间缩放比例（0, 1.0]。
        _backend: 后端类型。
        _timer: 可选的节奏控制器。
        _run_context: 可选的外部共享运行上下文。
    """

    def __init__(
        self,
        robot_adapter: RobotAdapter,
        analyzer: MetricsAnalyzer,
        plotter: ResultPlotter,
        dt: float,
        base_q: np.ndarray | Sequence[float],
        speed_ratio: float = 1.0,
        backend: BackendType = BackendType.SIM,
        *,
        run_context: RunContext | None = None,
    ) -> None:
        """初始化实验编排器并校验参数。

        Args:
            robot_adapter: 机器人适配器（含后端类型与可选安全守卫）。
            analyzer: 指标分析器（其 ``config`` 会写入产物）。
            plotter: 绘图器（``output_dir`` 作为产物根目录）。
            dt: 控制周期（秒），必须有限正数。
            base_q: 基础关节角（6 维，弧度）。
            speed_ratio: 时间缩放比例，必须在 (0, 1.0]。
            backend: 实验后端类型。
            run_context: 可选外部共享运行上下文。注入时不创建/不结束
                运行、不写 config；由调用方负责 ``finish``。

        Raises:
            ValueError: 任一参数非法。
        """
        try:
            dt_value = float(dt)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"dt 必须是实数，得到 {dt!r}") from exc
        if not np.isfinite(dt_value) or dt_value <= 0:
            raise ValueError(f"dt 必须是有限正数，得到 {dt_value!r}")

        try:
            base_q_arr = np.asarray(base_q, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"base_q 必须是数值数组，得到 {base_q!r}"
            ) from exc
        if base_q_arr.shape != (6,):
            raise ValueError(
                f"base_q 形状必须为 (6,)，得到 {base_q_arr.shape}"
            )
        if not np.all(np.isfinite(base_q_arr)):
            bad = np.where(~np.isfinite(base_q_arr))[0].tolist()
            raise ValueError(f"base_q 含 NaN/Inf，关节 {bad}")

        if not (0.0 < speed_ratio <= 1.0):
            raise ValueError(
                f"speed_ratio 必须在 (0, 1.0]，得到 {speed_ratio}"
            )

        self._adapter = robot_adapter
        self._analyzer = analyzer
        self._plotter = plotter
        self._dt = dt_value
        self._base_q = base_q_arr
        self._speed_ratio = float(speed_ratio)
        self._backend = backend
        self._run_context = run_context
        # 扫频执行期间挂载的共享上下文（不提前 finish，由 run_sweep 统一结束）
        self._active_sweep_context: RunContext | None = None

        # 真机始终实时；仿真/假后端按 speed_ratio<1.0 才启用 pacing
        if backend == BackendType.REAL or self._speed_ratio < 1.0:
            self._timer: AdaptiveTimer | None = AdaptiveTimer(
                target_hz=(1.0 / dt_value) * self._speed_ratio,
            )
        else:
            self._timer = None

    # ── 公共入口 ──

    def run_single(
        self,
        config: TestConfig,
        *,
        _before_motion: Callable[[], None] | None = None,
    ) -> tuple[TrackingResult, Metrics]:
        """运行单次跟踪实验并集成运行目录/产物。

        流程：预检（后端一致、波形解析、安全预检）→（未注入时）创建运行
        → 分配点 →（可选回零钩子）执行采集/分析 → 保存点级产物 → 完成点 →
        （自建运行时）完成运行。注入共享上下文时只分配/完成点，不提前结束运行。

        Args:
            config: 单次实验配置。
            _before_motion: 私有钩子（仅供扫频编排使用）。在运动前配置校验与
                ``allocate_point`` 都成功之后、``_execute_capture``（即
                reset/step/安全监控）之前调用；用于"点已成功归入运行后才回零"。

        Returns:
            (跟踪结果, 指标)。

        Raises:
            ValueError: 预检失败（后端不一致/波形非法/安全预检未通过）。
            KeyboardInterrupt: 用户中断（已尽力标记 aborted 后重抛）。
        """
        adapter_backend = self._adapter.backend
        if (
            config.backend != self._backend
            or adapter_backend != self._backend
        ):
            raise ValueError(
                "后端不一致: TestConfig.backend="
                f"{config.backend.value}, 实验 backend={self._backend.value}, "
                f"adapter.backend={adapter_backend.value}"
            )

        resolved = resolve_waveform_config(config.waveform_cfg, self._dt)

        guard = self._adapter.safety_guard
        if self._backend == BackendType.REAL and guard is None:
            raise ValueError(
                "REAL 后端必须配置 safety_guard，拒绝在无安全预检的情况下运行"
            )
        if guard is not None:
            reasons = guard.check_preconditions(resolved, dt=self._dt)
            if reasons:
                raise ValueError("安全预检未通过: " + "；".join(reasons))

        config = replace(config, waveform_cfg=resolved)

        context, owns_run = self._acquire_context_single(config)
        if context is not None:
            # 运动前校验共享运行的实际执行配置（R2）：分析配置/基础角/输出
            # 开关/计划点必须与运行声明一致，否则拒绝且不产生任何 step/home。
            context.validate_execution(
                analysis_config=asdict(self._analyzer.config),
                base_q=self._base_q,
                output_options=self._config_output_options(config),
                waveform=resolved,
                backend=self._backend,
                dt=self._dt,
                speed_ratio=self._speed_ratio,
            )
        point: PointContext | None = None
        # 唯一文件账本：每成功保存一个文件就登记，失败路径收到已成功部分。
        files: dict[str, str] = {}
        completed = False
        try:
            if context is not None:
                point = context.allocate_point(
                    resolved,
                    self._backend,
                    self._dt,
                    self._speed_ratio,
                )
            if _before_motion is not None:
                # R6.1：本点已成功分配并归入运行后才允许回零，随后才运动。
                _before_motion()
            result, metrics, fake_result = self._execute_capture(config)
            if context is None:
                # 历史绘图器测试桩（无 output_dir）：不落产物，仅保留终端/弹窗
                self._emit_legacy_outputs(result, metrics, config)
            else:
                assert point is not None
                self._save_point_artifacts(
                    context, point, result, metrics, config, fake_result,
                    files=files,
                )
                context.complete_point(point, metrics, files)
                completed = True
                if owns_run:
                    context.finish(status="completed")
            return result, metrics
        except KeyboardInterrupt:
            if context is not None and point is not None and not completed:
                self._fail_point_best_effort(
                    context, point, "KeyboardInterrupt",
                    aborted=True, files=files,
                )
            if context is not None and owns_run:
                self._finish_best_effort(
                    context, status="aborted", error="KeyboardInterrupt",
                )
            raise
        except BaseException as exc:
            message = str(exc) or type(exc).__name__
            if context is not None and point is not None and not completed:
                self._fail_point_best_effort(
                    context, point, message, aborted=False, files=files,
                )
            if context is not None and owns_run:
                self._finish_best_effort(
                    context, status="failed", error=message,
                )
            raise

    def run_sweep(
        self,
        joint_idx: int,
        frequencies_hz: Sequence[float],
        amplitude_rad: float,
        waveform: WaveformType = WaveformType.SINE,
        duration_s: float = 3.0,
        compare_fake: bool = False,
        save_npz: bool = False,
        print_metrics: bool = False,
        pre_sweep_home: Callable[[], None] | None = None,
        *,
        offset_rad: float | None = None,
        end_frequency_hz: float | None = None,
        step_target_rad: float | None = None,
        save_csv: bool = False,
        save_png: bool = True,
        run_context: RunContext | None = None,
    ) -> SweepResult:
        """运行扫频实验并在运行目录集成点级/汇总产物。

        先整组预检并构建完整计划（后项非法时前项也不执行），之后（未注入
        时）创建运行、分配扫频、逐点执行并登记；``save_png`` 为 True 时在
        ``sweeps/<sweep_id>/bode.png`` 写汇总图并登记 ``bode`` 产物。

        Args:
            joint_idx: 目标关节索引（0-5）。
            frequencies_hz: 频率序列（Hz，SINE 等波形）。
            amplitude_rad: 幅值（弧度）。
            waveform: 波形类型。
            duration_s: 单点时长（秒）。
            compare_fake: 是否同时跑 Fake 基准。
            save_npz: 是否保存单点 NPZ。
            print_metrics: 是否在终端打印指标。
            pre_sweep_home: 可选回零回调，**仅 REAL 后端使用**（实际执行
                后端限制）：作为每点 ``_before_motion`` 在该点配置校验与分配
                成功之后、任何 reset/step 之前调用，因此计划不匹配或分配失败
                时不会先回零；SIM/FAKE 后端即使传入也不会调用。
            offset_rad: 可选偏置；None 时取 base_q[joint_idx]。
            end_frequency_hz: CHIRP 终止频率（Hz）。
            step_target_rad: STEP 目标角（弧度）。
            save_csv: 是否保存单点 CSV。
            save_png: 是否保存单点 PNG 与扫频汇总 PNG。
            run_context: 可选外部共享运行上下文（不创建/不结束运行）。

        Returns:
            扫频聚合结果。

        Raises:
            ValueError: 预检失败（关节/后端/安全/波形参数）。
            KeyboardInterrupt: 用户中断（已尽力标记后重抛）。
        """
        joint_idx = normalize_joint_idx(joint_idx)

        adapter_backend = self._adapter.backend
        if self._backend != adapter_backend:
            raise ValueError(
                "后端不一致: 实验 backend="
                f"{self._backend.value}, adapter.backend={adapter_backend.value}"
            )
        if self._backend == BackendType.REAL and self._adapter.safety_guard is None:
            raise ValueError(
                "REAL 后端必须配置 safety_guard，拒绝在无安全预检的情况下运行"
            )

        if offset_rad is None:
            offset = float(self._base_q[joint_idx])
        else:
            try:
                offset = float(offset_rad)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"offset_rad 必须是实数，得到 {offset_rad!r}"
                ) from exc

        plan = build_sweep_plan(
            joint_idx=joint_idx,
            frequencies_hz=frequencies_hz,
            amplitude_rad=amplitude_rad,
            waveform=waveform,
            duration_s=duration_s,
            offset_rad=offset,
            dt=self._dt,
            end_frequency_hz=end_frequency_hz,
            step_target_rad=step_target_rad,
        )

        guard = self._adapter.safety_guard
        if guard is not None:
            for index, planned in enumerate(plan):
                reasons = guard.check_preconditions(planned, dt=self._dt)
                if reasons:
                    raise ValueError(
                        f"扫频第 {index} 个频点安全预检未通过: "
                        + "；".join(reasons)
                    )

        output_dir = self._plotter_output_dir()
        context = run_context if run_context is not None else self._run_context
        # R2：一次扫频只能落在一个运行。显式 run_context 与构造上下文矛盾、
        # 或在其他扫频上下文执行期间注入不同上下文时直接拒绝，
        # 不允许"点 1 写入运行 A、sweep 记在运行 B"的分裂。
        if (
            run_context is not None
            and self._run_context is not None
            and run_context is not self._run_context
        ):
            raise ValueError(
                "run_sweep 的 run_context 与实验构造的 run_context 不一致，"
                "拒绝把一次扫频分裂到两个运行"
            )
        if (
            self._active_sweep_context is not None
            and context is not None
            and context is not self._active_sweep_context
        ):
            raise ValueError(
                "实验已在另一个扫频上下文中执行，"
                "禁止嵌套扫频或矛盾注入运行上下文"
            )
        if context is not None and context.current_sweep_id is not None:
            # A01：上一轮扫频作用域未关闭时拒绝嵌套，避免本轮的点被错误
            # 归属到旧 sweep_id；清理责任在上一轮 run_sweep 的 finally。
            raise ValueError(
                "检测到未结束的扫频作用域 "
                f"{context.current_sweep_id!r}，拒绝嵌套启动扫频"
            )
        # 本扫频统一使用的输出开关（元数据与运动前校验共用同一份声明）。
        sweep_output_options = {
            "save_npz": bool(save_npz),
            "save_csv": bool(save_csv),
            "save_png": bool(save_png),
            "print_metrics": bool(print_metrics),
            "realtime_plot": False,
        }

        # 历史绘图器测试桩（既无注入上下文也无 output_dir）：保持旧语义，
        # 不创建运行目录、不落产物，仅汇总并调用旧签名 plot_bode。
        if context is None and output_dir is None:
            return self._run_sweep_legacy(
                plan,
                joint_idx=joint_idx,
                frequencies_hz=frequencies_hz,
                amplitude_rad=amplitude_rad,
                waveform=waveform,
                compare_fake=compare_fake,
                save_npz=save_npz,
                print_metrics=print_metrics,
                pre_sweep_home=pre_sweep_home,
            )

        owns_run = False
        if context is None:
            entries = [
                build_point_plan_entry(
                    planned, self._backend, self._dt, self._speed_ratio,
                )
                for planned in plan
            ]
            metadata = self._build_run_metadata(
                mode="sweep",
                plan=entries,
                output_options=sweep_output_options,
                sweep_point_counts=(len(plan),),
            )
            # output_dir 在 legacy 分支已排除 None，这里必然存在
            assert output_dir is not None
            context = create_run(output_dir, metadata)
            owns_run = True

        # R2/R6：在分配 sweep、任何 pre_sweep_home 或 step 之前，先校验共享
        # 上下文的运行级声明与整个计划；不一致时此处直接拒绝（此时还没有
        # 任何运动），绝不通过改初始 config 迁就实际执行配置。
        context.validate_execution(
            analysis_config=asdict(self._analyzer.config),
            base_q=self._base_q,
            output_options=sweep_output_options,
        )
        for offset, planned in enumerate(plan):
            context.validate_execution(
                analysis_config=asdict(self._analyzer.config),
                base_q=self._base_q,
                output_options=sweep_output_options,
                waveform=planned,
                backend=self._backend,
                dt=self._dt,
                speed_ratio=self._speed_ratio,
                point_offset=offset,
            )

        # R6/A02：本轮将产出 Bode 时，必须在分配 sweep/回零/step 之前确认
        # 运行级 required_artifacts 已冻结声明；共享上下文也不得绕过清单。
        context.validate_sweep_requirements(
            point_count=len(plan),
            save_png=bool(save_png),
        )

        sweep_id: str | None = None
        try:
            sweep_id, sweep_dir = context.allocate_sweep(joint_idx)
            individual_metrics: list[Metrics] = []
            amp_ratios: list[float] = []
            phase_lags: list[float] = []
            rmses: list[float] = []

            previous_context = self._active_sweep_context
            self._active_sweep_context = context
            try:
                for planned in plan:
                    cfg = TestConfig(
                        waveform_cfg=planned,
                        backend=self._backend,
                        realtime_plot=False,
                        save_npz=save_npz,
                        save_csv=save_csv,
                        save_png=save_png,
                        print_metrics=print_metrics,
                        compare_fake=compare_fake,
                    )
                    if (
                        self._backend == BackendType.REAL
                        and pre_sweep_home is not None
                    ):
                        # R6.1：仅 REAL 后端回零，且作为本点 _before_motion
                        # 在该点 allocate_point 成功之后、开始运动之前调用；
                        # 计划匹配/分配失败时绝不会先回零。
                        _, metrics = self.run_single(
                            cfg, _before_motion=pre_sweep_home,
                        )
                    else:
                        # SIM/FAKE：回零回调不参与执行（保持既有实际行为）。
                        _, metrics = self.run_single(cfg)
                    self._aggregate_sweep_point(
                        metrics, amp_ratios, phase_lags, rmses,
                    )
                    individual_metrics.append(metrics)
            finally:
                self._active_sweep_context = previous_context

            sweep = SweepResult(
                joint_idx=joint_idx,
                waveform=waveform,
                amplitude_rad=amplitude_rad,
                frequencies_hz=np.array(frequencies_hz),
                amplitude_ratios=np.array(amp_ratios),
                phase_lags_deg=np.array(phase_lags),
                rmses_rad=np.array(rmses),
                individual_metrics=individual_metrics,
            )

            if save_png and len(plan) > 0:
                bode_path = sweep_dir / _BODE_NAME
                self._plotter.plot_bode(sweep, output_path=bode_path)
                context.register_artifact(
                    "bode",
                    self._relative_artifact_path(context, bode_path),
                    sweep_id=sweep_id,
                )

            if owns_run:
                context.finish(status="completed")
            return sweep
        except KeyboardInterrupt:
            if owns_run:
                self._finish_best_effort(
                    context, status="aborted", error="KeyboardInterrupt",
                )
            raise
        except BaseException as exc:
            if owns_run:
                self._finish_best_effort(
                    context,
                    status="failed",
                    error=str(exc) or type(exc).__name__,
                )
            raise
        finally:
            if sweep_id is not None:
                self._end_sweep_cleanup(context, sweep_id)

    # ── 运行上下文与元数据 ──

    def _plotter_output_dir(self) -> Path | None:
        """返回绘图器输出根目录；历史测试桩缺少该属性时返回 None。"""
        candidate = getattr(self._plotter, "output_dir", None)
        if isinstance(candidate, Path):
            return candidate
        return None

    def _acquire_context_single(
        self, config: TestConfig,
    ) -> tuple[RunContext | None, bool]:
        """获取本次单点执行的运行上下文并返回 (上下文, 是否本次自建)。

        优先级：正在执行的扫频上下文 > 构造时注入的共享上下文 > 自建运行。
        扫频期间 ``_active_sweep_context`` 必须优先，否则显式
        ``run_sweep(run_context=B)`` 会在构造上下文 A 上分裂出第二个运行。
        """
        if self._active_sweep_context is not None:
            return self._active_sweep_context, False
        if self._run_context is not None:
            return self._run_context, False
        output_dir = self._plotter_output_dir()
        if output_dir is None:
            return None, False
        entry = build_point_plan_entry(
            config.waveform_cfg,
            self._backend,
            self._dt,
            self._speed_ratio,
        )
        metadata = self._build_run_metadata(
            mode="single",
            plan=[entry],
            output_options=self._config_output_options(config),
        )
        return create_run(output_dir, metadata), True

    def _build_run_metadata(
        self,
        *,
        mode: str,
        plan: Sequence[Mapping[str, Any]],
        output_options: Mapping[str, bool],
        sweep_point_counts: Sequence[int] = (),
        batch_config_source: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """委托共享 builder 构造运行级元数据（M01 单点实现）。

        分析配置与实际基础角取自本实验对象；``required_artifacts`` 由
        :func:`build_run_metadata` 按 mode/输出开关/sweep 点数统一推导，
        本类不再维护第二份推导。
        """
        return build_run_metadata(
            mode=mode,
            plan=plan,
            output_options=output_options,
            base_q=self._base_q,
            analysis_config=asdict(self._analyzer.config),
            sweep_point_counts=sweep_point_counts,
            batch_config_source=batch_config_source,
        )

    @staticmethod
    def _end_sweep_cleanup(context: RunContext, sweep_id: str) -> None:
        """尽力关闭扫频作用域，且绝不覆盖正在传播的首个异常。"""
        in_flight = sys.exc_info()[1]
        try:
            context.end_sweep(sweep_id)
        except Exception:
            if in_flight is None:
                raise
            logger.exception(
                "关闭扫频作用域失败（保留首个异常 %s）: sweep_id=%s",
                type(in_flight).__name__,
                sweep_id,
            )

    @staticmethod
    def _relative_artifact_path(
        context: RunContext, path: Path,
    ) -> str:
        """把产物路径规范化为运行目录内的 POSIX 相对路径。"""
        return Path(path).resolve().relative_to(
            context.path.resolve(),
        ).as_posix()

    @staticmethod
    def _config_output_options(config: TestConfig) -> dict[str, bool]:
        """把 TestConfig 的输出开关映射为运行级 output_options。"""
        return {
            "save_npz": bool(config.save_npz),
            "save_csv": bool(config.save_csv),
            "save_png": bool(config.save_png),
            "print_metrics": bool(config.print_metrics),
            "realtime_plot": bool(config.realtime_plot),
        }

    # ── 执行与产物 ──

    def _execute_capture(
        self, config: TestConfig,
    ) -> tuple[TrackingResult, Metrics, TrackingResult | None]:
        """执行轨迹跟踪并返回 (结果, 指标, Fake 基准或 None)。

        Args:
            config: 已解析波形配置的单次实验配置。

        Returns:
            (跟踪结果, 指标, Fake 基准跟踪结果或 None)。

        Raises:
            KeyboardInterrupt: 用户中断（先急停再重抛）。
            RuntimeError: 运行时安全违规。
        """
        wcfg = config.waveform_cfg
        wave_gen = WaveformGenerator(wcfg, self._base_q, self._dt)
        recorder = TrackingRecorder(wcfg, self._dt, config.backend)
        q_traj = wave_gen.generate()

        logger.info(
            "启动跟踪实验: %s j=%d f=%.2fHz A=%.3frad backend=%s",
            wcfg.waveform.value, wcfg.joint_idx, wcfg.frequency_hz,
            wcfg.amplitude_rad, config.backend.value,
        )

        try:
            for k in range(len(q_traj)):
                if self._timer is not None:
                    self._timer.tick_start()
                q_act, qdot_act, wall_ts = self._adapter.step(q_traj[k])
                recorder.record(k * self._dt, q_traj[k], q_act, qdot_act, wall_ts)
                guard = self._adapter.safety_guard
                if guard is not None:
                    ok, reason = guard.check_runtime_state(q_act, qdot_act)
                    if not ok:
                        self._adapter.emergency_stop()
                        raise RuntimeError(f"运行时安全违规: {reason}")
                if self._timer is not None:
                    sleep_dt = self._timer.tick_end()
                    if sleep_dt > 0:
                        time.sleep(sleep_dt)
        except KeyboardInterrupt:
            self._adapter.emergency_stop()
            logger.warning("KeyboardInterrupt 已触发，机器人已急停")
            raise

        result = recorder.finalize()
        metrics = self._analyzer.analyze(result)

        fake_result: TrackingResult | None = None
        if config.compare_fake and config.backend != BackendType.FAKE:
            fake_result = self._run_fake_baseline(config)
        return result, metrics, fake_result

    def _run_fake_baseline(self, config: TestConfig) -> TrackingResult:
        """用 FakeRobot 重放同一波形，返回完美跟踪基准结果。"""
        from src.real.rm65.fake_robot import FakeRobot

        fake = FakeRobot(self._base_q.copy(), dt=self._dt)
        adapter = RobotAdapter(fake, BackendType.FAKE, safety_guard=None)
        wcfg = config.waveform_cfg
        wave_gen = WaveformGenerator(wcfg, self._base_q, self._dt)
        recorder = TrackingRecorder(wcfg, self._dt, BackendType.FAKE)
        q_traj = wave_gen.generate()
        if len(q_traj) > 0:
            adapter.reset(q_traj[0])
        for k in range(len(q_traj)):
            q_act, qdot_act, wall_ts = adapter.step(q_traj[k])
            recorder.record(k * self._dt, q_traj[k], q_act, qdot_act, wall_ts)
        return recorder.finalize()

    def _save_point_artifacts(
        self,
        context: RunContext,
        point: PointContext,
        result: TrackingResult,
        metrics: Metrics,
        config: TestConfig,
        fake_result: TrackingResult | None,
        *,
        files: MutableMapping[str, str],
    ) -> None:
        """保存点级产物，每成功一个就立即登记到调用方账本。

        账本由 ``run_single`` 唯一维护（R1）：本方法不新建映射、不返回值；
        中途抛异常时 ``files`` 保留此前已成功保存（并已登记）的文件，
        失败路径据此写入 ``fail_point``，绝不靠扫描目录猜测。

        Args:
            context: 运行上下文（用于把产物路径规范化为运行内相对路径）。
            point: 已分配的点上下文（其目录为产物根）。
            result: 跟踪结果。
            metrics: 指标。
            config: 本次实验配置（决定保存开关）。
            fake_result: 可选 Fake 基准（用于 PNG 对比线）。
            files: 调用方的唯一文件账本，键为逻辑名、值为运行内相对路径。
        """
        if config.print_metrics:
            ResultPlotter.print_metrics(metrics)
        if config.save_npz:
            npz_path = point.path / _POINT_NPZ_NAME
            TrackingRecorder.save_npz(result, npz_path)
            files["npz"] = self._relative_artifact_path(context, npz_path)
        if config.save_csv:
            csv_path = point.path / _POINT_CSV_NAME
            TrackingRecorder.save_csv(result, csv_path)
            files["csv"] = self._relative_artifact_path(context, csv_path)
        if config.save_png:
            png_path = point.path / _POINT_PNG_NAME
            saved = self._plotter.plot_single(
                result, metrics, fake_result=fake_result, output_path=png_path,
            )
            files["png"] = self._relative_artifact_path(context, saved)
        if config.realtime_plot:
            show_realtime = getattr(self._plotter, "show_realtime", None)
            if callable(show_realtime):
                # 仅显示，不传 output_path，保证弹窗不落盘
                show_realtime(result, metrics, fake_result)

    def _emit_legacy_outputs(
        self,
        result: TrackingResult,
        metrics: Metrics,
        config: TestConfig,
    ) -> None:
        """历史绘图器测试桩路径：只做终端打印/弹窗，不落产物。"""
        if config.print_metrics:
            ResultPlotter.print_metrics(metrics)
        if config.realtime_plot:
            show_realtime = getattr(self._plotter, "show_realtime", None)
            if callable(show_realtime):
                show_realtime(result, metrics)

    # ── 失败收尾与扫频聚合 ──

    def _fail_point_best_effort(
        self,
        context: RunContext,
        point: PointContext,
        error: str,
        *,
        aborted: bool,
        files: Mapping[str, str],
    ) -> None:
        """尽力把点标记为失败/中止；收尾失败只告警，绝不掩盖原始异常。"""
        try:
            context.fail_point(
                point, error, aborted=aborted, files=dict(files),
            )
        except Exception as cleanup_error:  # noqa: BLE001 - 收尾不得掩盖原异常
            logger.warning(
                "点收尾时写入运行清单失败，保留原始异常: %s", cleanup_error,
            )

    def _finish_best_effort(
        self,
        context: RunContext,
        *,
        status: str,
        error: str,
    ) -> None:
        """尽力结束运行；收尾失败只告警，绝不掩盖原始异常。"""
        try:
            context.finish(status=status, error=error)
        except Exception as cleanup_error:  # noqa: BLE001 - 收尾不得掩盖原异常
            logger.warning(
                "运行收尾时写入运行清单失败，保留原始异常: %s", cleanup_error,
            )

    @staticmethod
    def _aggregate_sweep_point(
        metrics: Metrics,
        amp_ratios: list[float],
        phase_lags: list[float],
        rmses: list[float],
    ) -> None:
        """把单点指标聚合进扫频数组列表（None→NaN，保留真实 0.0）。"""
        amp_ratios.append(
            np.nan if metrics.amplitude_ratio is None
            else float(metrics.amplitude_ratio)
        )
        phase_lags.append(
            np.nan if metrics.phase_lag_deg is None
            else float(metrics.phase_lag_deg)
        )
        rmses.append(metrics.rmse_rad)

    def _run_sweep_legacy(
        self,
        plan: Sequence[WaveformConfig],
        *,
        joint_idx: int,
        frequencies_hz: Sequence[float],
        amplitude_rad: float,
        waveform: WaveformType,
        compare_fake: bool,
        save_npz: bool,
        print_metrics: bool,
        pre_sweep_home: Callable[[], None] | None,
    ) -> SweepResult:
        """历史绘图器测试桩路径：不建运行目录，保持旧 run_sweep 语义。"""
        individual_metrics: list[Metrics] = []
        amp_ratios: list[float] = []
        phase_lags: list[float] = []
        rmses: list[float] = []

        for planned in plan:
            cfg = TestConfig(
                waveform_cfg=planned,
                backend=self._backend,
                realtime_plot=False,
                save_npz=save_npz,
                save_png=False,
                print_metrics=print_metrics,
                compare_fake=compare_fake,
            )
            if self._backend == BackendType.REAL and pre_sweep_home is not None:
                pre_sweep_home()
            _, metrics = self.run_single(cfg)
            self._aggregate_sweep_point(
                metrics, amp_ratios, phase_lags, rmses,
            )
            individual_metrics.append(metrics)

        sweep = SweepResult(
            joint_idx=joint_idx,
            waveform=waveform,
            amplitude_rad=amplitude_rad,
            frequencies_hz=np.array(frequencies_hz),
            amplitude_ratios=np.array(amp_ratios),
            phase_lags_deg=np.array(phase_lags),
            rmses_rad=np.array(rmses),
            individual_metrics=individual_metrics,
        )
        if len(frequencies_hz) > 0:
            self._plotter.plot_bode(sweep)
        return sweep

    @property
    def timer(self) -> AdaptiveTimer | None:
        """返回节奏控制器（无 pacing 时为 None）。"""
        return self._timer
