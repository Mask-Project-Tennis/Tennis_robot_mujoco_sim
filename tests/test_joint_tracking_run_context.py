"""R6/A01+A02：运行上下文扫频作用域与运动前必需产物声明的验收测试。

覆盖 repair-ledger 的 PT-R6-06 与 PT-R6-07：

- A01：``RunContext.end_sweep`` 闭合扫频作用域；共享上下文在
  sweep→single→sweep 序列中不把旧 ``sweep_id`` 泄露给后续单点；异常
  （绘图失败/KeyboardInterrupt）退出后作用域仍被关闭；未关闭作用域时拒绝
  嵌套启动扫频；``end_sweep`` 幂等且不修改点/产物/清单。
- A02：``RunContext.validate_sweep_requirements`` 在分配 sweep、回零与任何
  step 之前核对冻结的 ``required_artifacts``；共享上下文不得绕过；PNG 关闭
  或零点扫频不要求不存在的 Bode；图保存失败后调用者不能把运行标 completed。
- ``build_run_metadata`` 的委托接线（M01/R6-12）在 experiment 侧的行为。

全部使用 ``tmp_path`` + FakeRobot/FAKE 编排，不跑真实扫频、不写仓库内目录。
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.artifacts import (
    CONFIG_FILE_NAME,
    MANIFEST_FILE_NAME,
    RunContext,
    build_point_plan_entry,
    create_run,
)
from src.joint_test.experiment import TrackingExperiment
from src.joint_test.parameters import build_sweep_plan
from src.joint_test.plotter import ResultPlotter
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    TestConfig,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)
from src.real.fake_robot import FakeRobot

BASE_Q = np.zeros(6)
DT = 0.01
_BODE_NAME = "bode.png"


def _waveform_config(
    *,
    joint_idx: int = 2,
    frequency_hz: float = 2.0,
    amplitude_rad: float = 0.1,
    duration_s: float = 0.1,
) -> WaveformConfig:
    """构造测试用 SINE 波形配置。"""
    return WaveformConfig(
        waveform=WaveformType.SINE,
        joint_idx=joint_idx,
        frequency_hz=frequency_hz,
        amplitude_rad=amplitude_rad,
        offset_rad=0.0,
        duration_s=duration_s,
    )


def _test_config(**overrides: Any) -> TestConfig:
    """构造默认关闭全部输出开关的 TestConfig。"""
    waveform_overrides: dict[str, float] = {}
    if "duration_s" in overrides:
        waveform_overrides["duration_s"] = float(overrides.pop("duration_s"))
    if "frequency_hz" in overrides:
        waveform_overrides["frequency_hz"] = float(overrides.pop("frequency_hz"))
    params: dict[str, Any] = {
        "waveform_cfg": _waveform_config(**waveform_overrides),
        "backend": BackendType.SIM,
        "realtime_plot": False,
        "save_npz": False,
        "save_csv": False,
        "save_png": False,
        "print_metrics": False,
        "compare_fake": False,
    }
    params.update(overrides)
    return TestConfig(**params)


def _plan_entries(
    configs: list[WaveformConfig],
) -> list[dict[str, Any]]:
    """把波形配置序列转为计划条目。"""
    return [
        build_point_plan_entry(config, BackendType.SIM, DT, 1.0)
        for config in configs
    ]


def _default_output_options() -> dict[str, bool]:
    """五项输出开关默认全关。"""
    return {
        "save_npz": False,
        "save_csv": False,
        "save_png": False,
        "print_metrics": False,
        "realtime_plot": False,
    }


def _make_metadata(
    plan: list[dict[str, Any]],
    *,
    mode: str = "single",
    output_options: dict[str, bool] | None = None,
    required_artifacts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """构造 create_run 的运行级元数据。"""
    options = _default_output_options()
    if output_options is not None:
        options.update(output_options)
    return {
        "mode": mode,
        "plan": list(plan),
        "output_options": options,
        "base_q": BASE_Q.tolist(),
        "analysis_config": asdict(AnalysisConfig.from_yaml()),
        "required_artifacts": list(required_artifacts or []),
    }


def _make_experiment(
    tmp_path: Path,
    *,
    run_context: RunContext | None = None,
    output_subdir: str = "artifacts_output",
) -> tuple[TrackingExperiment, ResultPlotter]:
    """构造真实的 Plotter + FakeRobot 适配器实验实例。"""
    fake = FakeRobot(BASE_Q.copy(), dt=DT)
    fake.step = fake.send_joint_command  # type: ignore[attr-defined]
    adapter = RobotAdapter(fake, backend=BackendType.SIM)
    plotter = ResultPlotter(tmp_path / output_subdir, backend="Agg")
    experiment = TrackingExperiment(
        adapter,
        MetricsAnalyzer(),
        plotter,
        DT,
        BASE_Q.copy(),
        speed_ratio=1.0,
        backend=BackendType.SIM,
        run_context=run_context,
    )
    return experiment, plotter


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    """加载运行清单。"""
    return json.loads((run_dir / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))


def _load_config(run_dir: Path) -> dict[str, Any]:
    """加载运行配置快照。"""
    return json.loads((run_dir / CONFIG_FILE_NAME).read_text(encoding="utf-8"))


def _make_result(*, n: int = 50, frequency_hz: float = 2.0) -> TrackingResult:
    """构造测试用 TrackingResult。"""
    time = np.arange(n) * DT
    q_desired = np.zeros((n, 6))
    q_actual = np.zeros((n, 6))
    q_desired[:, 2] = 0.4 * np.sin(2.0 * np.pi * frequency_hz * time)
    q_actual[:, 2] = 0.36 * np.sin(2.0 * np.pi * frequency_hz * time - 0.3)
    config = _waveform_config(frequency_hz=frequency_hz, duration_s=n * DT)
    return TrackingResult(
        config=config,
        backend=BackendType.SIM,
        dt=DT,
        time=time,
        q_desired=q_desired,
        q_actual=q_actual,
        qdot_actual=np.zeros((n, 6)),
        wall_time=time.copy(),
    )


def _analyze() -> Metrics:
    """用真实分析器计算指标。"""
    return MetricsAnalyzer().analyze(_make_result())


class TestEndSweepScope:
    """A01：end_sweep 闭合作用域且不改变点状态/清单。"""

    def test_end_sweep_clears_scope_for_subsequent_points(
        self, tmp_path: Path,
    ) -> None:
        """sweep→single：关闭后分配的单点不再继承旧 sweep_id。"""
        configs = [
            _waveform_config(frequency_hz=2.0),
            _waveform_config(frequency_hz=3.0),
        ]
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                _plan_entries(configs), mode="sweep",
                output_options={"save_png": True},
                required_artifacts=[{"name": "bode", "sweep_index": 1}],
            ),
        )
        sweep_id, _ = context.allocate_sweep(2)
        first = context.allocate_point(configs[0], BackendType.SIM, DT, 1.0)
        context.complete_point(first, _analyze(), {})
        assert context.current_sweep_id == sweep_id
        context.end_sweep(sweep_id)
        assert context.current_sweep_id is None
        second = context.allocate_point(configs[1], BackendType.SIM, DT, 1.0)
        context.complete_point(second, _analyze(), {})
        manifest = _load_manifest(context.path)
        assert [point["sweep_id"] for point in manifest["points"]] == [
            sweep_id,
            None,
        ]
        # 关闭作用域不宣称产物完成：Bode 未登记时 finish(completed) 仍拒绝。
        with pytest.raises(ValueError, match="未登记"):
            context.finish(status="completed")
        assert context.status == "running"

    def test_end_sweep_is_idempotent_and_preserves_manifest(
        self, tmp_path: Path,
    ) -> None:
        """重复 end_sweep 为 no-op；不重写 config/manifest。"""
        configs = [_waveform_config()]
        context = create_run(
            tmp_path / "runs",
            _make_metadata(_plan_entries(configs), mode="sweep"),
        )
        sweep_id, _ = context.allocate_sweep(2)
        point = context.allocate_point(configs[0], BackendType.SIM, DT, 1.0)
        context.complete_point(point, _analyze(), {})
        config_before = (context.path / CONFIG_FILE_NAME).read_bytes()
        manifest_before = (context.path / MANIFEST_FILE_NAME).read_bytes()
        context.end_sweep(sweep_id)
        # 幂等：第二次关闭同一编号不再报错，也不写盘。
        context.end_sweep(sweep_id)
        assert context.current_sweep_id is None
        assert (context.path / CONFIG_FILE_NAME).read_bytes() == config_before
        assert (
            context.path / MANIFEST_FILE_NAME
        ).read_bytes() == manifest_before
        assert _load_config(context.path)["required_artifacts"] == []

    def test_end_sweep_rejects_unknown_or_out_of_order_scope(
        self, tmp_path: Path,
    ) -> None:
        """未知编号/错序关闭/非字符串必须拒绝，拒绝后作用域保持不变。"""
        configs = [_waveform_config()]
        context = create_run(
            tmp_path / "runs",
            _make_metadata(_plan_entries(configs), mode="batch"),
        )
        first_id, _ = context.allocate_sweep(2)
        with pytest.raises(TypeError):
            context.end_sweep(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="未知的 sweep_id"):
            context.end_sweep("999999")
        assert context.current_sweep_id == first_id
        # 未关闭旧作用域时再分配（宽松兼容）：旧编号不再是当前作用域，
        # 错序关闭必须被拒绝。
        second_id, _ = context.allocate_sweep(3)
        with pytest.raises(ValueError, match="不能结束"):
            context.end_sweep(first_id)
        assert context.current_sweep_id == second_id
        context.end_sweep(second_id)
        assert context.current_sweep_id is None

    def test_end_sweep_allowed_after_finish(self, tmp_path: Path) -> None:
        """运行结束后的清理调用是幂等 no-op（不因 finished 报错）。"""
        context = create_run(
            tmp_path / "runs", _make_metadata([], mode="single"),
        )
        sweep_id, _ = context.allocate_sweep(2)
        context.finish(status="aborted")
        assert context.status == "aborted"
        context.end_sweep(sweep_id)
        assert context.current_sweep_id is None

    def test_nested_sweep_rejected_before_motion(
        self, tmp_path: Path,
    ) -> None:
        """未关闭作用域时 experiment.run_sweep 拒绝嵌套，且不分配新 sweep。"""
        configs = [
            _waveform_config(frequency_hz=2.0),
            _waveform_config(frequency_hz=3.0),
        ]
        context = create_run(
            tmp_path / "runs",
            _make_metadata(_plan_entries(configs), mode="sweep"),
        )
        experiment, _ = _make_experiment(tmp_path, run_context=context)
        sweep_id, _ = context.allocate_sweep(2)
        with pytest.raises(ValueError, match="未结束的扫频作用域"):
            experiment.run_sweep(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                duration_s=0.1,
                save_png=False,
            )
        manifest = _load_manifest(context.path)
        assert len(manifest["sweeps"]) == 1
        assert manifest["points"] == []
        assert context.current_sweep_id == sweep_id


class TestExperimentScopeLifecycle:
    """A01：experiment.run_sweep 在正常/异常退出后关闭作用域。"""

    def test_sweep_then_single_does_not_leak_sweep_id(
        self, tmp_path: Path,
    ) -> None:
        """共享上下文 sweep→single：单点 sweep_id 为 None，运行不提前结束。"""
        sweep_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        single_config = _waveform_config(frequency_hz=3.0)
        plan = _plan_entries(sweep_plan + [single_config])
        context = create_run(
            tmp_path / "runs", _make_metadata(plan, mode="sweep"),
        )
        experiment, _ = _make_experiment(tmp_path, run_context=context)
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[2.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        assert context.current_sweep_id is None
        experiment.run_single(_test_config(frequency_hz=3.0))
        assert context.status == "running"
        manifest = _load_manifest(context.path)
        assert [point["sweep_id"] for point in manifest["points"]] == [
            "000001",
            None,
        ]
        context.finish(status="completed")
        assert context.status == "completed"

    def test_sweep_single_sweep_keeps_membership(
        self, tmp_path: Path,
    ) -> None:
        """sweep→single→sweep：两轮扫频归属各自编号，中间单点不继承。"""
        first = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        middle = _waveform_config(frequency_hz=3.0)
        second = list(
            build_sweep_plan(
                joint_idx=3,
                frequencies_hz=[4.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        plan = _plan_entries(first + [middle] + second)
        context = create_run(
            tmp_path / "runs", _make_metadata(plan, mode="sweep"),
        )
        experiment, _ = _make_experiment(tmp_path, run_context=context)
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[2.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        experiment.run_single(_test_config(frequency_hz=3.0))
        experiment.run_sweep(
            joint_idx=3,
            frequencies_hz=[4.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=False,
        )
        manifest = _load_manifest(context.path)
        assert [point["sweep_id"] for point in manifest["points"]] == [
            "000001",
            None,
            "000002",
        ]
        assert context.current_sweep_id is None

    def test_plot_failure_still_closes_scope(self, tmp_path: Path) -> None:
        """绘图异常退出后作用域关闭，首个异常优先传播。"""
        sweep_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        single_config = _waveform_config(frequency_hz=3.0)
        plan = _plan_entries(sweep_plan + [single_config])
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                plan, mode="sweep", output_options={"save_png": True},
                required_artifacts=[{"name": "bode", "sweep_index": 1}],
            ),
        )
        experiment, plotter = _make_experiment(tmp_path, run_context=context)

        def _boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("bode 绘图失败")

        plotter.plot_bode = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="bode 绘图失败"):
            experiment.run_sweep(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                duration_s=0.1,
                save_png=True,
            )
        assert context.current_sweep_id is None
        # 作用域已关闭：后续单点不继承旧 sweep_id（输出开关需与运行声明一致）。
        experiment.run_single(_test_config(frequency_hz=3.0, save_png=True))
        manifest = _load_manifest(context.path)
        assert [point["sweep_id"] for point in manifest["points"]] == [
            "000001",
            None,
        ]

    def test_keyboard_interrupt_still_closes_scope(
        self, tmp_path: Path,
    ) -> None:
        """KeyboardInterrupt 退出后作用域关闭且原始异常传播。"""
        configs = [
            _waveform_config(frequency_hz=2.0),
            _waveform_config(frequency_hz=3.0),
        ]
        context = create_run(
            tmp_path / "runs",
            _make_metadata(_plan_entries(configs), mode="sweep"),
        )
        experiment, _ = _make_experiment(tmp_path, run_context=context)

        def _interrupt(*args: Any, **kwargs: Any) -> None:
            raise KeyboardInterrupt

        experiment.run_single = _interrupt  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            experiment.run_sweep(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                duration_s=0.1,
                save_png=False,
            )
        assert context.current_sweep_id is None


class TestValidateSweepRequirements:
    """A02：运动前必需产物声明校验（非对称：应产出未声明才拒绝）。"""

    @staticmethod
    def _context(
        tmp_path: Path,
        *,
        required_artifacts: list[dict[str, Any]] | None = None,
        save_png: bool = True,
    ) -> RunContext:
        """构造单 sweep 计划与可选产物声明的共享运行。"""
        configs = [_waveform_config()]
        return create_run(
            tmp_path / "runs",
            _make_metadata(
                _plan_entries(configs),
                mode="sweep",
                output_options={"save_png": save_png},
                required_artifacts=required_artifacts,
            ),
        )

    def test_missing_bode_declaration_rejected(self, tmp_path: Path) -> None:
        """save_png 且有点数但未声明 bode：运动前拒绝且不创建 sweep 目录。"""
        context = self._context(tmp_path)
        with pytest.raises(ValueError, match="required_artifacts|bode"):
            context.validate_sweep_requirements(point_count=1, save_png=True)
        assert _load_manifest(context.path)["sweeps"] == []
        assert not (context.path / "sweeps" / "000001").exists()

    def test_declared_bode_passes(self, tmp_path: Path) -> None:
        """已声明下一 sweep_index 的 bode 时通过。"""
        context = self._context(
            tmp_path, required_artifacts=[{"name": "bode", "sweep_index": 1}],
        )
        context.validate_sweep_requirements(point_count=3, save_png=True)

    def test_wrong_sweep_index_rejected(self, tmp_path: Path) -> None:
        """声明的是其他 sweep 的 bode（索引不匹配）时拒绝。"""
        context = self._context(
            tmp_path, required_artifacts=[{"name": "bode", "sweep_index": 2}],
        )
        with pytest.raises(ValueError, match="sweep_index=1"):
            context.validate_sweep_requirements(point_count=1, save_png=True)

    def test_png_off_or_empty_sweep_needs_no_bode(
        self, tmp_path: Path,
    ) -> None:
        """PNG 关闭或零点扫频不要求不存在的 Bode。"""
        context = self._context(tmp_path)
        context.validate_sweep_requirements(point_count=2, save_png=False)
        context.validate_sweep_requirements(point_count=0, save_png=True)

    def test_second_sweep_requires_its_own_index(
        self, tmp_path: Path,
    ) -> None:
        """第一轮结束后，下一轮要求 sweep_index=2 的声明。"""
        context = self._context(
            tmp_path, required_artifacts=[{"name": "bode", "sweep_index": 1}],
        )
        sweep_id, _ = context.allocate_sweep(2)
        context.end_sweep(sweep_id)
        with pytest.raises(ValueError, match="sweep_index=2"):
            context.validate_sweep_requirements(point_count=1, save_png=True)

    def test_parameter_type_and_range_errors(self, tmp_path: Path) -> None:
        """非法参数类型/点数在运动前报错。"""
        context = self._context(tmp_path)
        with pytest.raises(TypeError):
            context.validate_sweep_requirements(
                point_count=True, save_png=True,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            context.validate_sweep_requirements(
                point_count=1.5, save_png=True,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            context.validate_sweep_requirements(point_count=-1, save_png=True)
        with pytest.raises(TypeError):
            context.validate_sweep_requirements(
                point_count=1, save_png=1,  # type: ignore[arg-type]
            )

    def test_shared_context_run_sweep_rejected_before_motion(
        self, tmp_path: Path,
    ) -> None:
        """共享上下文未声明 bode：run_sweep 在分配 sweep/运动前拒绝。"""
        sweep_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                _plan_entries(sweep_plan),
                mode="sweep",
                output_options={"save_png": True},
            ),
        )
        experiment, _ = _make_experiment(tmp_path, run_context=context)
        with pytest.raises(ValueError, match="required_artifacts|bode"):
            experiment.run_sweep(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                duration_s=0.1,
                save_png=True,
            )
        manifest = _load_manifest(context.path)
        assert manifest["sweeps"] == []
        assert manifest["points"] == []
        assert context.current_sweep_id is None

    def test_figure_failure_cannot_finish_completed(
        self, tmp_path: Path,
    ) -> None:
        """图保存失败后调用者 catch 再 finish(completed) 必须拒绝。"""
        sweep_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                _plan_entries(sweep_plan),
                mode="sweep",
                output_options={"save_png": True},
                required_artifacts=[{"name": "bode", "sweep_index": 1}],
            ),
        )
        experiment, plotter = _make_experiment(tmp_path, run_context=context)

        def _boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("savefig 失败")

        plotter.plot_bode = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="savefig 失败"):
            experiment.run_sweep(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                duration_s=0.1,
                save_png=True,
            )
        with pytest.raises(ValueError, match="未登记"):
            context.finish(status="completed")
        assert context.status == "running"

    def test_valid_png_sweep_completes(self, tmp_path: Path) -> None:
        """合法声明 + 实际登记 Bode 的共享上下文可完成。"""
        sweep_plan = list(
            build_sweep_plan(
                joint_idx=2,
                frequencies_hz=[2.0],
                amplitude_rad=0.1,
                waveform=WaveformType.SINE,
                duration_s=0.1,
                offset_rad=0.0,
                dt=DT,
            )
        )
        context = create_run(
            tmp_path / "runs",
            _make_metadata(
                _plan_entries(sweep_plan),
                mode="sweep",
                output_options={"save_png": True},
                required_artifacts=[{"name": "bode", "sweep_index": 1}],
            ),
        )
        experiment, _ = _make_experiment(tmp_path, run_context=context)
        experiment.run_sweep(
            joint_idx=2,
            frequencies_hz=[2.0],
            amplitude_rad=0.1,
            duration_s=0.1,
            save_png=True,
        )
        assert (context.path / "sweeps" / "000001" / _BODE_NAME).is_file()
        context.finish(status="completed")
        assert context.status == "completed"
