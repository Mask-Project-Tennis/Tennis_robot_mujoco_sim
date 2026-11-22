"""CLI 层运动前预检与参数传递的独立验证（S3 切片）。

本模块以真实 CLI 入口 ``scripts.tools.joint_tracking_test.main()`` 为被测对象，
通过 mock 真实连接、归位、断开与运动来独立验证 J1 验收点：

* A4：real 后端的单次/扫频任一非法参数（含扫频最后一点非法）必须在首次
  ``home_to_pose``／``pre_sweep_home``／发送关节指令前被拒绝，以非零码退出，
  且不产生 traceback 式未处理异常；已连接时仍恰断开一次。
* A6：real 后端合法扫频的 ``--offset``／``--end-freq``／``--step-target``
  必须完整传入 ``TrackingExperiment.run_sweep``；无关波形组合与空扫频列表
  明确失败；重复频率保持顺序；合法单次不得被误拒绝且使用解析后的配置运行。

R6.2 之后单次 CLI 会在首次归位前注入 ``RunContext``，因此本文件中替换
``run_single``／``run_sweep`` 的假实现必须像真实实验一样消费该上下文
（按声明计划逐点 ``allocate_point``＋``complete_point``），否则 CLI 的
``finish(completed)`` 完成门槛会正确拒绝，测试就测不到参数传递本身。

约束：CLI 参数解析、``resolve_waveform_config``／``build_sweep_plan``、
``JointSafetyGuard.check_preconditions`` 与 experiment 校验均使用真实实现，
本文件只 mock 外部副作用（连接/归位/断开/运动/确认输入），不 mock 校验逻辑，
也绝不真实连接硬件。
"""
from __future__ import annotations

import builtins
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.tools import joint_tracking_test as jt
from scripts.tools.test_real_robot import _connect
from src.joint_test.parameters import build_sweep_plan
from src.joint_test.types import (
    BackendType,
    Metrics,
    SweepResult,
    TestConfig,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)
from src.robot.constants import DT, INIT_Q_REAL

# CLI 进程内调用时的 argv[0]（仅用于 argparse 显示 prog 名称，不影响行为）。
_CLI_ARGV0 = str(
    Path(__file__).resolve().parent.parent / "scripts" / "tools" / "joint_tracking_test.py"
)


class _CallRecorder:
    """记录一次 CLI 运行期间各类外部调用的次数。"""

    def __init__(self) -> None:
        self.load_and_connect = 0
        self.init_algo = 0
        self.home_to_pose = 0
        self.safe_disconnect = 0
        self.send_joint_command = 0
        self.step = 0
        self.input = 0


class _FakeRobotInterface:
    """伪真机接口：只实现 CLI 只读/指令路径用到的方法，不连接任何硬件。"""

    def __init__(self, q: np.ndarray, recorder: _CallRecorder) -> None:
        self._q = np.asarray(q, dtype=float).copy()
        self._recorder = recorder
        self.connected = False

    def connect(self) -> None:
        """标记为已连接（不会真实执行）。"""
        self.connected = True

    def get_arm_state(self) -> np.ndarray:
        """返回 12 维状态：前 6 关节角 + 6 关节速度。"""
        return np.concatenate([self._q, np.zeros(6, dtype=float)])

    def send_joint_command(self, q: np.ndarray) -> int:
        """记录关节指令调用并返回成功码。"""
        self._recorder.send_joint_command += 1
        return 0

    def slow_stop(self) -> None:
        """空实现：测试中不产生真实减速动作。"""

    def emergency_stop(self) -> None:
        """空实现：测试中不产生真实急停动作。"""

    def disconnect(self) -> None:
        """标记为已断开（不会真实执行）。"""
        self.connected = False


class _RecordingRobotAdapter:
    """替换 ``jt.RobotAdapter`` 的桩：记录运动调用并返回完美跟踪结果。"""

    def __init__(
        self,
        robot: object,
        backend: BackendType,
        safety_guard: object | None = None,
    ) -> None:
        self._robot = robot
        self._backend = backend
        self._safety_guard = safety_guard
        self.step_calls: list[np.ndarray] = []
        self.reset_calls = 0
        self.emergency_stop_calls = 0

    @property
    def backend(self) -> BackendType:
        """执行后端类型（供 experiment 做一致性校验）。"""
        return self._backend

    @property
    def safety_guard(self) -> object | None:
        """运行期安全 guard（供 experiment 检查 REAL 后端必须存在 guard）。"""
        return self._safety_guard

    def reset(self, q0: np.ndarray) -> None:
        """记录复位调用，不产生真实运动。"""
        self.reset_calls += 1

    def step(self, q_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """记录跟踪步：返回与指令一致的完美跟踪结果。"""
        q = np.asarray(q_des, dtype=float).copy()
        self.step_calls.append(q)
        return q, np.zeros(6, dtype=float), time.perf_counter()

    def get_q_qdot(self) -> tuple[np.ndarray, np.ndarray]:
        """返回零位姿（测试中不使用真实状态）。"""
        return np.zeros(6, dtype=float), np.zeros(6, dtype=float)

    def emergency_stop(self) -> None:
        """记录急停调用，不产生真实动作。"""
        self.emergency_stop_calls += 1


class _CliHarness:
    """一次 real 后端 CLI 调用的 mock 环境与调用记录。"""

    def __init__(self) -> None:
        self.recorder = _CallRecorder()
        self.cfg: types.SimpleNamespace = _make_fake_cfg()
        self.rio = _FakeRobotInterface(INIT_Q_REAL, self.recorder)


def _make_fake_cfg(*, max_qdot: float = 10.0) -> types.SimpleNamespace:
    """构造 CLI 需要的伪真机配置对象（q_lower/q_upper/max_qdot 等字段）。"""
    return types.SimpleNamespace(
        q_lower=np.full(6, -3.0, dtype=float),
        q_upper=np.full(6, 3.0, dtype=float),
        max_qdot=np.full(6, max_qdot, dtype=float),
        max_tcp_speed=1.0,
        robot_ip="192.0.2.10",
        robot_port=8080,
    )


def _install_adapter_stub(
    monkeypatch: pytest.MonkeyPatch,
    recorder: _CallRecorder,
) -> None:
    """把 ``jt.RobotAdapter`` 替换为记录型桩，避免任何真实运动指令。"""

    class _StubAdapter(_RecordingRobotAdapter):
        """记录 step 次数的 RobotAdapter 桩（构造回退到记录基类）。"""

        def step(self, q_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            """记录一次跟踪步。"""
            recorder.step += 1
            return super().step(q_des)

    monkeypatch.setattr(jt, "RobotAdapter", _StubAdapter, raising=False)


def _install_real_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cfg: types.SimpleNamespace | None = None,
) -> _CliHarness:
    """安装 real 后端所需的全部 mock（连接/算法/归位/断开/输入/运动）。

    Args:
        monkeypatch: pytest 的 monkeypatch 夹具。
        cfg: 可选伪配置覆盖（例如调大 ``max_qdot`` 以放行大跳变）。

    Returns:
        记录调用次数与伪对象的 harness。
    """
    harness = _CliHarness()
    if cfg is not None:
        harness.cfg = cfg
    recorder = harness.recorder

    def fake_load_and_connect(
        config_path: str | None = None,
    ) -> tuple[_FakeRobotInterface, types.SimpleNamespace]:
        """替代真实连接：返回伪接口与伪配置。"""
        recorder.load_and_connect += 1
        return harness.rio, harness.cfg

    def fake_init_algo() -> None:
        """替代真实算法初始化：空实现。"""
        recorder.init_algo += 1

    def fake_home_to_pose(*args: Any, **kwargs: Any) -> None:
        """替代真实归位：仅记录调用次数（含 pre_sweep_home 回调）。"""
        recorder.home_to_pose += 1

    def fake_safe_disconnect(robot: object) -> None:
        """替代真实断开：仅记录调用次数。"""
        recorder.safe_disconnect += 1

    def fake_input(prompt: str = "") -> str:
        """替代交互确认：始终返回 YES 并记录次数。"""
        recorder.input += 1
        return "YES"

    # 同时覆盖函数内导入（_connect 模块）与可能的顶层导入（jt 模块），
    # 以适配 S2 对 CLI 导入形式的调整。
    for module in (_connect, jt):
        monkeypatch.setattr(module, "load_and_connect", fake_load_and_connect, raising=False)
        monkeypatch.setattr(module, "init_algo", fake_init_algo, raising=False)
        monkeypatch.setattr(module, "home_to_pose", fake_home_to_pose, raising=False)
        monkeypatch.setattr(module, "safe_disconnect", fake_safe_disconnect, raising=False)

    monkeypatch.setattr(builtins, "input", fake_input)
    _install_adapter_stub(monkeypatch, recorder)
    return harness


def _invoke_cli(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> tuple[int, str]:
    """在进程内调用 CLI 主函数，返回归一化退出码与诊断消息。

    ``SystemExit`` 的整数码原样返回；字符串码按真实进程语义归一化为 1；
    ``None`` 视为成功。非 ``SystemExit`` 的未处理异常属于 traceback 式失败，
    直接让测试失败并给出异常类型与消息。

    Args:
        monkeypatch: pytest 的 monkeypatch 夹具。
        argv: 不含程序名的 CLI 参数列表。

    Returns:
        ``(退出码, SystemExit 字符串消息或空串)``。
    """
    monkeypatch.setattr(sys, "argv", [_CLI_ARGV0, *argv])
    try:
        return_value = jt.main()
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0, ""
        if isinstance(code, int):
            return int(code), ""
        return 1, str(code)
    except Exception as exc:  # noqa: BLE001 - CLI 未捕获异常即 traceback 式失败
        pytest.fail(f"CLI 抛出未处理异常（应转为非零退出）：{type(exc).__name__}: {exc}")
    if return_value is None:
        return 0, ""
    return int(return_value), ""


def _real_base_args(tmp_path: Path, *extra: str) -> list[str]:
    """构造 real 后端基础参数（已带风险确认开关，输出写入临时目录）。"""
    return [
        "--backend",
        "real",
        "--i-understand-real-risk",
        "--joint",
        "2",
        "--no-plot",
        "--no-metrics",
        "--no-save-npz",
        "--no-save-png",
        "--output-dir",
        str(tmp_path),
        *extra,
    ]


def _assert_rejected_without_motion(recorder: _CallRecorder, code: int) -> None:
    """断言非法场景被拒绝且没有归位/运动/关节指令；断开次数与连接次数一致。

    Args:
        recorder: CLI 运行期间的调用记录。
        code: CLI 归一化退出码。
    """
    assert code != 0, f"非法参数必须以非零码退出，实际退出码 {code}"
    assert recorder.home_to_pose == 0, "非法参数不得触发真实归位（含 pre_sweep_home 回调）"
    assert recorder.step == 0, "非法参数不得执行任何跟踪运动步"
    assert recorder.send_joint_command == 0, "非法参数不得发送真机关节指令"
    assert recorder.load_and_connect <= 1, "CLI 最多只应连接一次"
    assert recorder.safe_disconnect == recorder.load_and_connect, (
        "断开次数必须与连接次数一致："
        f"连接 {recorder.load_and_connect} 次、断开 {recorder.safe_disconnect} 次"
    )


def _make_fake_tracking_result(config: TestConfig) -> TrackingResult:
    """构造 2 个采样点的最小 TrackingResult，用于替换真实 run_single。"""
    n = 2
    return TrackingResult(
        config=config.waveform_cfg,
        backend=config.backend,
        dt=DT,
        time=np.arange(n, dtype=float) * DT,
        q_desired=np.zeros((n, 6), dtype=float),
        q_actual=np.zeros((n, 6), dtype=float),
        qdot_actual=np.zeros((n, 6), dtype=float),
        wall_time=None,
    )


def _make_fake_metrics(config: TestConfig) -> Metrics:
    """构造最小 Metrics，供被替换的 run_single 返回。"""
    return Metrics(
        waveform=config.waveform_cfg.waveform,
        target_joint=config.waveform_cfg.joint_idx,
        rmse_rad=0.0,
        max_error_rad=0.0,
        mean_error_rad=0.0,
    )


def _make_fake_waveform_metrics(config: WaveformConfig) -> Metrics:
    """按单个波形配置构造最小 Metrics，供假 run_sweep 完成计划点。"""
    return Metrics(
        waveform=config.waveform,
        target_joint=config.joint_idx,
        rmse_rad=0.0,
        max_error_rad=0.0,
        mean_error_rad=0.0,
    )


def _consume_single_context(experiment: Any, config: TestConfig) -> None:
    """让替换后的 ``run_single`` 消费 CLI 注入的 RunContext（若存在）。

    R6.2 起 CLI 在首个归位前创建并注入 ``RunContext``，运行结束会调用
    ``finish(completed)``；因此测试替身也必须按声明计划分配并完成该点，
    否则完成门槛会正确拒绝，测到的就不是参数传递行为。
    """
    context = getattr(experiment, "_run_context", None)
    if context is None:
        return
    point = context.allocate_point(
        config.waveform_cfg,
        config.backend,
        float(experiment._dt),
        float(experiment._speed_ratio),
    )
    context.complete_point(point, _make_fake_metrics(config), {})


def _consume_sweep_context(
    experiment: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    """让替换后的 ``run_sweep`` 消费 CLI 注入的 RunContext（若存在）。

    用与 CLI ``_prepare_configs`` 相同的 ``build_sweep_plan`` 重建声明计划，
    再逐点分配/完成；保存开关打开时补写并登记每个 sweep 的 bode 产物。
    """
    context = getattr(experiment, "_run_context", None)
    if context is None:
        return
    joint_idx = int(_call_argument(args, kwargs, "joint_idx", 0, 2))
    frequencies = [
        float(item)
        for item in _call_argument(args, kwargs, "frequencies_hz", 1, [])
    ]
    amplitude_rad = float(_call_argument(args, kwargs, "amplitude_rad", 2, 0.02))
    waveform = _call_argument(args, kwargs, "waveform", 3, WaveformType.SINE)
    duration_s = float(_call_argument(args, kwargs, "duration_s", 4, 3.0))
    offset_rad = kwargs.get("offset_rad")
    if offset_rad is None:
        offset_rad = float(experiment._base_q[joint_idx])
    configs = build_sweep_plan(
        joint_idx=joint_idx,
        frequencies_hz=frequencies,
        amplitude_rad=amplitude_rad,
        waveform=waveform,
        duration_s=duration_s,
        offset_rad=float(offset_rad),
        dt=float(experiment._dt),
        end_frequency_hz=kwargs.get("end_frequency_hz"),
        step_target_rad=kwargs.get("step_target_rad"),
    )
    sweep_id, sweep_dir = context.allocate_sweep(joint_idx)
    for config in configs:
        point = context.allocate_point(
            config,
            experiment._backend,
            float(experiment._dt),
            float(experiment._speed_ratio),
        )
        context.complete_point(point, _make_fake_waveform_metrics(config), {})
    if bool(kwargs.get("save_png", False)) and configs:
        bode_path = sweep_dir / "bode.png"
        bode_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
        context.register_artifact(
            "bode",
            f"sweeps/{sweep_id}/bode.png",
            sweep_id=sweep_id,
        )


def _call_argument(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    name: str,
    position: int,
    default: Any = None,
) -> Any:
    """从 run_sweep 调用的位置参数或关键字参数中取值。"""
    if name in kwargs:
        return kwargs[name]
    if len(args) > position:
        return args[position]
    return default


def _make_fake_sweep_result(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> SweepResult:
    """按传入频率构造最小 SweepResult，用于替换真实 run_sweep。"""
    frequencies = np.asarray(
        [float(item) for item in _call_argument(args, kwargs, "frequencies_hz", 1, [])],
        dtype=float,
    )
    count = int(frequencies.size)
    return SweepResult(
        joint_idx=int(_call_argument(args, kwargs, "joint_idx", 0, 2)),
        waveform=_call_argument(args, kwargs, "waveform", 3, WaveformType.SINE),
        amplitude_rad=float(_call_argument(args, kwargs, "amplitude_rad", 2, 0.02)),
        frequencies_hz=frequencies,
        amplitude_ratios=np.ones(count, dtype=float),
        phase_lags_deg=np.zeros(count, dtype=float),
        rmses_rad=np.zeros(count, dtype=float),
        individual_metrics=[],
    )


def _install_run_sweep_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """把 ``run_sweep`` 替换为只记录调用参数的桩，返回调用记录列表。"""
    calls: list[dict[str, Any]] = []

    def fake_run_sweep(self: Any, *args: Any, **kwargs: Any) -> SweepResult:
        """记录一次 run_sweep 调用、消费注入上下文并返回最小聚合结果。"""
        calls.append({"args": args, "kwargs": kwargs})
        _consume_sweep_context(self, args, kwargs)
        return _make_fake_sweep_result(args, kwargs)

    monkeypatch.setattr(jt.TrackingExperiment, "run_sweep", fake_run_sweep)
    return calls


# ---------------------------------------------------------------------------
# A4：real 后端非法参数必须在归位/运动前拒绝
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--waveform", "sine", "--amplitude", "-0.1", "--duration", "0.06"],
        ["--waveform", "sine", "--amplitude", "0.02", "--duration", "0.005"],
        [
            "--waveform",
            "chirp",
            "--freq",
            "1.0",
            "--end-freq",
            "0",
            "--amplitude",
            "0.02",
            "--duration",
            "0.06",
        ],
        ["--waveform", "chirp", "--freq", "1.0", "--amplitude", "0.02", "--duration", "0.06"],
    ],
    ids=(
        "negative-amplitude",
        "insufficient-samples",
        "chirp-end-freq-zero",
        "chirp-default-end-over-max-freq",
    ),
)
def test_real_cli_rejects_invalid_single_before_motion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_args: list[str],
) -> None:
    """A4：real 单次非法参数在首次归位/运动前拒绝，且仍按 finally 断开。"""
    harness = _install_real_mocks(monkeypatch)
    code, _ = _invoke_cli(monkeypatch, _real_base_args(tmp_path, *extra_args))
    _assert_rejected_without_motion(harness.recorder, code)


@pytest.mark.parametrize(
    "extra_args",
    [
        [
            "--sweep",
            "--waveform",
            "sine",
            "--sweep-freqs",
            "0.5,1.0,-1.0",
            "--amplitude",
            "0.02",
            "--duration",
            "0.06",
        ],
        [
            "--sweep",
            "--waveform",
            "chirp",
            "--sweep-freqs",
            "0.1,0.2",
            "--amplitude",
            "0.02",
            "--duration",
            "0.06",
        ],
    ],
    ids=("negative-last-frequency", "chirp-default-end-over-max-freq"),
)
def test_real_cli_rejects_invalid_sweep_point_before_motion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_args: list[str],
) -> None:
    """A4：real 扫频最后一个频点非法时整组拒绝，任何点都未归位/运动。"""
    harness = _install_real_mocks(monkeypatch)
    code, _ = _invoke_cli(monkeypatch, _real_base_args(tmp_path, *extra_args))
    _assert_rejected_without_motion(harness.recorder, code)


# ---------------------------------------------------------------------------
# A6：合法 real 单次的解析后配置与显式参数保留
# ---------------------------------------------------------------------------


def test_real_cli_valid_single_records_resolved_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A6：real 合法单次不被误拒绝，真实运行记录的是解析后配置。

    STEP 波形未显式给 ``--step-target`` 时，解析后目标应等于
    ``offset + amplitude``（CLI 缺省 offset 为 ``INIT_Q_REAL[joint]``）。
    """
    harness = _install_real_mocks(monkeypatch)
    captured: list[TestConfig] = []
    results: list[TrackingResult] = []
    original_run_single = jt.TrackingExperiment.run_single

    def spy_run_single(self: Any, config: TestConfig) -> tuple[TrackingResult, Metrics]:
        """记录传入配置并真实执行，返回原结果。"""
        captured.append(config)
        result, metrics = original_run_single(self, config)
        results.append(result)
        return result, metrics

    monkeypatch.setattr(jt.TrackingExperiment, "run_single", spy_run_single)
    args = _real_base_args(
        tmp_path,
        "--waveform",
        "step",
        "--amplitude",
        "0.02",
        "--duration",
        "0.06",
    )
    code, _ = _invoke_cli(monkeypatch, args)

    assert code == 0, "合法 real 单次不得被误拒绝"
    assert len(captured) == 1, "合法单次应恰好调用一次 run_single"
    assert harness.recorder.load_and_connect == 1
    assert harness.recorder.home_to_pose == 1, "合法单次应恰好归位一次"
    assert harness.recorder.safe_disconnect == 1
    assert harness.recorder.step > 0, "合法单次应真实执行跟踪运动（由桩记录）"
    assert len(results) == 1

    base_offset = float(INIT_Q_REAL[2])
    assert captured[0].waveform_cfg.offset_rad == pytest.approx(base_offset)
    assert results[0].config.offset_rad == pytest.approx(base_offset)
    assert results[0].config.step_target_rad == pytest.approx(base_offset + 0.02), (
        "实验记录/使用的配置应为解析后配置：未显式 --step-target 的 STEP 目标"
        "应等于 offset + amplitude"
    )


def test_real_cli_preserves_explicit_single_targets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A6：real 合法单次的显式 --offset/--step-target 原样传入 run_single。"""
    harness = _install_real_mocks(monkeypatch, cfg=_make_fake_cfg(max_qdot=100.0))
    captured: list[TestConfig] = []

    def fake_run_single(self: Any, config: TestConfig) -> tuple[TrackingResult, Metrics]:
        """记录传入配置、消费注入上下文并返回最小结果（不产生运动）。"""
        captured.append(config)
        _consume_single_context(self, config)
        return _make_fake_tracking_result(config), _make_fake_metrics(config)

    monkeypatch.setattr(jt.TrackingExperiment, "run_single", fake_run_single)
    args = _real_base_args(
        tmp_path,
        "--waveform",
        "step",
        "--amplitude",
        "0.02",
        "--duration",
        "0.06",
        "--offset",
        "0.1",
        "--step-target",
        "0.3",
        "--max-real-amplitude",
        "0.5",
    )
    code, _ = _invoke_cli(monkeypatch, args)

    assert code == 0
    assert len(captured) == 1
    waveform_cfg = captured[0].waveform_cfg
    assert waveform_cfg.offset_rad == pytest.approx(0.1)
    assert waveform_cfg.step_target_rad == pytest.approx(0.3)
    assert waveform_cfg.amplitude_rad == pytest.approx(0.02)
    assert harness.recorder.home_to_pose == 1
    assert harness.recorder.safe_disconnect == 1


# ---------------------------------------------------------------------------
# A6：合法 real 扫频参数完整传递到 run_sweep
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("extra_args", "cfg_max_qdot", "expected"),
    [
        (
            [
                "--waveform",
                "chirp",
                "--sweep-freqs",
                "0.1,0.2",
                "--end-freq",
                "2.0",
                "--offset",
                "0.1",
                "--amplitude",
                "0.02",
                "--duration",
                "0.06",
                "--max-real-freq",
                "3.0",
            ],
            10.0,
            {
                "offset_rad": 0.1,
                "end_frequency_hz": 2.0,
                "step_target_rad": None,
                "frequencies_hz": [0.1, 0.2],
            },
        ),
        (
            [
                "--waveform",
                "step",
                "--sweep-freqs",
                "0.5,1.0",
                "--step-target",
                "0.3",
                "--offset",
                "0.1",
                "--amplitude",
                "0.02",
                "--duration",
                "0.06",
                "--max-real-amplitude",
                "0.5",
            ],
            100.0,
            {
                "offset_rad": 0.1,
                "end_frequency_hz": None,
                "step_target_rad": 0.3,
                "frequencies_hz": [0.5, 1.0],
            },
        ),
    ],
    ids=("chirp-end-freq-and-offset", "step-target-and-offset"),
)
def test_real_cli_passes_sweep_options_to_experiment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_args: list[str],
    cfg_max_qdot: float,
    expected: dict[str, Any],
) -> None:
    """A6：real 合法扫频的 offset/end-freq/step-target 完整传入 run_sweep。"""
    harness = _install_real_mocks(monkeypatch, cfg=_make_fake_cfg(max_qdot=cfg_max_qdot))
    calls = _install_run_sweep_spy(monkeypatch)
    code, _ = _invoke_cli(monkeypatch, _real_base_args(tmp_path, "--sweep", *extra_args))

    assert code == 0, "合法扫频参数不得被误拒绝"
    assert len(calls) == 1, "合法扫频应恰好调用一次 run_sweep"
    kwargs = calls[0]["kwargs"]
    assert kwargs["offset_rad"] == pytest.approx(expected["offset_rad"])
    if expected["end_frequency_hz"] is None:
        assert kwargs.get("end_frequency_hz") is None
    else:
        assert kwargs["end_frequency_hz"] == pytest.approx(expected["end_frequency_hz"])
    if expected["step_target_rad"] is None:
        assert kwargs.get("step_target_rad") is None
    else:
        assert kwargs["step_target_rad"] == pytest.approx(expected["step_target_rad"])
    assert list(kwargs["frequencies_hz"]) == pytest.approx(expected["frequencies_hz"])
    assert harness.recorder.step == 0, "run_sweep 被替换后不得出现真实跟踪运动"


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--waveform", "sine", "--end-freq", "0.5", "--amplitude", "0.02", "--duration", "0.06"],
        [
            "--waveform",
            "sine",
            "--step-target",
            "0.1",
            "--amplitude",
            "0.02",
            "--duration",
            "0.06",
        ],
        ["--waveform", "step", "--end-freq", "0.5", "--amplitude", "0.02", "--duration", "0.06"],
    ],
    ids=("sine-with-end-freq", "sine-with-step-target", "step-with-end-freq"),
)
def test_real_cli_rejects_irrelevant_waveform_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_args: list[str],
) -> None:
    """A6：与波形无关的显式参数必须明确失败且不进入运动。"""
    harness = _install_real_mocks(monkeypatch)
    code, _ = _invoke_cli(monkeypatch, _real_base_args(tmp_path, *extra_args))
    _assert_rejected_without_motion(harness.recorder, code)


def test_real_cli_rejects_empty_sweep_freqs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A6：空 --sweep-freqs 明确失败并给出输入错误诊断。"""
    harness = _install_real_mocks(monkeypatch)
    args = _real_base_args(
        tmp_path,
        "--sweep",
        "--sweep-freqs",
        "",
        "--amplitude",
        "0.02",
        "--duration",
        "0.06",
    )
    code, message = _invoke_cli(monkeypatch, args)
    captured = capsys.readouterr()
    _assert_rejected_without_motion(harness.recorder, code)
    assert message.strip() or captured.out.strip() or captured.err.strip(), (
        "空扫频列表应给出明确的输入错误诊断信息"
    )


def test_real_cli_preserves_duplicate_sweep_frequencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A6：重复频率必须保持输入顺序传入 run_sweep（不排序、不去重）。"""
    harness = _install_real_mocks(monkeypatch)
    calls = _install_run_sweep_spy(monkeypatch)
    args = _real_base_args(
        tmp_path,
        "--sweep",
        "--waveform",
        "sine",
        "--sweep-freqs",
        "0.5,1.0,0.5",
        "--amplitude",
        "0.02",
        "--duration",
        "0.06",
    )
    code, _ = _invoke_cli(monkeypatch, args)

    assert code == 0
    assert len(calls) == 1
    frequencies = list(calls[0]["kwargs"]["frequencies_hz"])
    assert frequencies == pytest.approx([0.5, 1.0, 0.5]), "重复频率必须保序保留"
    assert harness.recorder.step == 0


def test_real_cli_sweep_runs_all_points_after_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A6：real 合法扫频经真实 plan/guard 后才逐点执行，并接好 pre_sweep_home。

    与捕获 ``run_sweep`` 参数的用例不同，本用例让真实 ``run_sweep`` 执行：
    断言 CLI 传入的 ``pre_sweep_home`` 可调用、每个频点执行前都归位一次
    （初始归位 1 次 + 2 个频点各 1 次 = 3 次），且真实跟踪步数大于 0。
    """
    harness = _install_real_mocks(monkeypatch)
    calls: list[dict[str, Any]] = []
    sweeps: list[SweepResult] = []
    original_run_sweep = jt.TrackingExperiment.run_sweep

    def spy_run_sweep(self: Any, *args: Any, **kwargs: Any) -> SweepResult:
        """记录调用后真实执行 run_sweep，并保留返回的聚合结果。"""
        calls.append({"args": args, "kwargs": kwargs})
        sweep = original_run_sweep(self, *args, **kwargs)
        sweeps.append(sweep)
        return sweep

    monkeypatch.setattr(jt.TrackingExperiment, "run_sweep", spy_run_sweep)
    args = _real_base_args(
        tmp_path,
        "--sweep",
        "--waveform",
        "sine",
        "--sweep-freqs",
        "0.5,1.0",
        "--amplitude",
        "0.02",
        "--duration",
        "0.06",
    )
    code, _ = _invoke_cli(monkeypatch, args)

    assert code == 0, "合法 real 扫频不得被误拒绝"
    assert len(calls) == 1, "合法扫频应恰好调用一次 run_sweep"
    pre_sweep_home = calls[0]["kwargs"].get("pre_sweep_home")
    assert callable(pre_sweep_home), "CLI 必须向 run_sweep 传入归位回调"
    assert harness.recorder.home_to_pose == 3, (
        "扫频归位次数应为 初始 1 次 + 每个频点 1 次，实际"
        f" {harness.recorder.home_to_pose} 次"
    )
    assert harness.recorder.step > 0, "合法扫频应真实执行跟踪运动（由桩记录）"
    assert harness.recorder.safe_disconnect == 1
    assert len(sweeps) == 1
    assert list(sweeps[0].frequencies_hz) == pytest.approx([0.5, 1.0])
    assert calls[0]["kwargs"]["offset_rad"] == pytest.approx(float(INIT_Q_REAL[2]))


# ---------------------------------------------------------------------------
# sim/fake 后端回归：普通非法输入同样拒绝，合法短程运行不被过度收紧
# ---------------------------------------------------------------------------


def test_fake_cli_rejects_invalid_amplitude(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A4 回归：fake 后端普通非法输入也非零退出且不进入运动。"""
    recorder = _CallRecorder()
    _install_adapter_stub(monkeypatch, recorder)
    args = [
        "--backend",
        "fake",
        "--waveform",
        "sine",
        "--joint",
        "2",
        "--amplitude",
        "-0.1",
        "--duration",
        "0.06",
        "--no-plot",
        "--no-metrics",
        "--no-save-npz",
        "--no-save-png",
        "--output-dir",
        str(tmp_path),
    ]
    code, _ = _invoke_cli(monkeypatch, args)

    assert code != 0, "fake 后端非法幅值也必须非零退出"
    assert recorder.step == 0, "非法输入不得进入跟踪运动"
    assert recorder.send_joint_command == 0


def test_fake_cli_valid_short_run_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """回归：fake 后端合法短程运行仍成功（防止预检过度收紧）。"""
    args = [
        "--backend",
        "fake",
        "--waveform",
        "sine",
        "--joint",
        "2",
        "--freq",
        "1.0",
        "--amplitude",
        "0.05",
        "--duration",
        "0.5",
        "--no-plot",
        "--no-metrics",
        "--no-save-npz",
        "--no-save-png",
        "--output-dir",
        str(tmp_path),
    ]
    code, _ = _invoke_cli(monkeypatch, args)

    assert code == 0, "fake 后端合法短程运行不得被误拒绝"
