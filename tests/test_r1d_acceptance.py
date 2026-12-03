"""R1D 分级验收执行器测试（S4 切片：只读用例 + 判定纯函数）。

覆盖点：

- 输入驱动必须 CLOSED；输出目录已存在必须拒绝覆盖；未实现用例显式拒绝；
- read_only 用例跑完整“连接 → 采集 → 清理”生命周期，写盘产物与摘要 schema 冻结；
- 未安装 SDK 观察钩子的 fake 驱动不得产出 pass（fake 不能变成实机通过）；
- 观察钩子安装失败不得隐去驱动故障、不得跳过清理；
- 写盘失败时 pass 结论必须降级为 fail；
- 判定层用纯函数直接验证（数据不足、缺停止确认、未知阈值/用例），
  不操纵 ``_DiagnosticCollector`` 私有状态。

所有 sign/offset/限值/幅度/时长/阈值均为**测试专用有限参数，非实机参数**，
仅用于验证流程、判定与 schema，不代表任何实物标定或已核验数值。
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.real.r1d import acceptance as _acceptance_module
from src.real.r1d.acceptance import (
    R1D_ACCEPTANCE_SDK_IDENTITY,
    R1DAcceptanceConfig,
    build_r1d_acceptance_config,
    run_r1d_acceptance,
)
from src.real.r1d.diagnostics.acceptance_config import (
    R1D_ACCEPTANCE_SCHEMA_VERSION,
    R1DAcceptanceTemplateConfig,
    file_sha256,
)
from src.real.r1d.diagnostics.evaluation import (
    evaluate_acceptance,
)
from src.real.r1d.diagnostics.records import (
    AcceptanceAttemptIdentity,
    SdkCallEventRecord,
    StopInfo,
    snapshot_acceptance_records,
    snapshot_records,
)
from src.real.r1d.r1d_command_policy import R1DSlotHold
from src.real.r1d.r1d_config import (
    R1DHardwareConfig,
    load_r1d_hardware_config,
)
from src.real.r1d.r1d_factory import build_r1d_arm
from src.real.r1d.r1d_types import (
    R1DSdkCallEvent,
    R1DSdkPublishPayload,
    R1DStateFrame,
)
from src.robot.robot_profile import RobotProfile, load_robot_profile

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LEFT_PROFILE_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_left.yaml"

_LEFT_JOINT_NAMES = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

# —— 测试专用参数（非实机参数）——
_PERIOD = 0.002
_TIMEOUT = 0.05
_SAMPLE_PERIOD = 0.02
_DURATION = 0.1
_MODE_MACHINE = 7
_STOP_DQ_THRESHOLD = 0.05
_ACQUIRE_TIMEOUT = 1.0
_TEST_SIGNS = (1, -1, 1, -1, 1, -1, 1)
_TEST_OFFSETS = (0.0, 0.05, -0.1, 0.2, -0.3, 0.4, 0.0)
_TEST_KP = (60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0)
_TEST_KD = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
_TEST_DQ_LIMIT = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
_TEST_Q_BOUND = 1.5
_TEST_TAU_LIMIT = 30.0
_TEST_THRESHOLDS: dict[str, float] = {
    "position_reached_rad": 0.02,
    "tracking_error_limit_rad": 0.05,
    "stop_confirm_dq_rad_s": 0.05,
    "stop_latency_limit_s": 0.2,
    "publish_deadline_s": 0.004,
}
_FROZEN_AT = "2026-11-26T00:00:00+00:00"
_FROZEN_BY = "s4-test"


# ---------------------------------------------------------------------------
# 测试基建：fake clock / fake 传输层（含 SDK 事件源替身）/ 驱动与配置构造
# ---------------------------------------------------------------------------


class FakeClock:
    """可注入的可变单调时钟（测试专用）。"""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += float(dt)


class _FakeTransport:
    """测试专用 fake 传输层（默认不是 SDK 事件源）。"""

    def __init__(self) -> None:
        self.open_count = 0
        self.acquire_count = 0
        self.publish_count = 0
        self.release_count = 0
        self.close_count = 0
        self.on_state: Any = None

    def open(self, on_state: Any) -> None:
        self.open_count += 1
        self.on_state = on_state

    def acquire_control(self) -> None:
        self.acquire_count += 1

    def publish(self, command: Any) -> None:
        self.publish_count += 1

    def release_control(self) -> None:
        self.release_count += 1

    def close(self) -> None:
        self.close_count += 1

    def deliver(self, frame: R1DStateFrame) -> None:
        assert self.on_state is not None, "尚未 open"
        self.on_state(frame)


class _EventTransport(_FakeTransport):
    """fake 传输层 + SDK 事件源替身：按实际调用参数产生真实事件合同行。

    事件来自“适配边界每次真实调用”的模拟（open/close 的 api 与参数、失败时
    的错误类型/信息），不是测试脚本另行编造；read_only 用例下若驱动错误地
    acquire/publish，本替身也会如实产生对应事件，供判定层识别。
    """

    def __init__(self, clock: FakeClock) -> None:
        super().__init__()
        self._clock = clock
        self._observer: Any = None
        self._observer_error_count = 0
        self._sequence = 0
        self._session_id = 1
        self.emit_events = True
        self._publisher_created = False

    def set_observer(self, observer: Any) -> None:
        self._observer = observer

    def sdk_event_error_count(self) -> int:
        return self._observer_error_count

    def _emit(
        self,
        api: str,
        stage: str,
        detail: dict[str, object],
        *,
        error: BaseException | None = None,
        payload: R1DSdkPublishPayload | None = None,
    ) -> None:
        if not self.emit_events or self._observer is None:
            return
        now = float(self._clock())
        event = R1DSdkCallEvent(
            sequence=self._sequence,
            api=api,
            stage=stage,
            outcome="error" if error is not None else "ok",
            called_at=now,
            returned_at=now,
            session_id=self._session_id,
            detail=detail,
            error_type=type(error).__name__ if error is not None else None,
            error_message=str(error) if error is not None else None,
            payload=payload,
        )
        self._sequence += 1
        try:
            self._observer(event)
        except Exception:  # noqa: BLE001 - 测试替身模拟真实适配边界：观察钩子异常只计数
            self._observer_error_count += 1

    def open(self, on_state: Any) -> None:
        self._emit(
            "channel_factory_initialize",
            "open",
            {"dds_domain": 0, "network_interface": "eth-test"},
        )
        self._emit("subscriber_create", "open", {"topic": "rt/lowstate"})
        super().open(on_state)
        self._emit("subscriber_init", "open", {"topic": "rt/lowstate"})

    def close(self) -> None:
        # 真实适配边界：只有创建过 publisher 才需要 publisher_close；
        # 只读路径不得出现任何 publisher_* 事件（只读不变式依赖此语义）。
        if self._publisher_created:
            self._emit("publisher_close", "close", {"topic": "rt/lowcmd"})
        self._emit("subscriber_close", "close", {"topic": "rt/lowstate"})
        super().close()

    def acquire_control(self) -> None:
        self._emit("switcher_create", "acquire", {})
        self._emit("switcher_set_timeout", "acquire", {"switcher_timeout_s": 5.0})
        self._emit("switcher_init", "acquire", {})
        self._emit("switcher_check_mode", "acquire", {"return_code": 0})
        self._emit("publisher_create", "acquire", {"topic": "rt/lowcmd"})
        self._emit("publisher_init", "acquire", {"topic": "rt/lowcmd"})
        self._publisher_created = True
        super().acquire_control()

    def publish(self, command: Any) -> None:
        # 真实适配边界在发布前把 LowCmd_ 逐槽转录成负载快照；fake 传输层同样
        # 发出负载，供产物层落盘为 sdk_publish_payloads.npz（35 槽证据）。
        self._emit(
            "publisher_write",
            "publish",
            {"write_result": True, "mode_pr": int(command.mode_pr), "mode_machine": int(command.mode_machine)},
            payload=R1DSdkPublishPayload(
                q=np.array(command.q, dtype=np.float64, copy=True),
                dq=np.array(command.dq, dtype=np.float64, copy=True),
                kp=np.array(command.kp, dtype=np.float64, copy=True),
                kd=np.array(command.kd, dtype=np.float64, copy=True),
                tau=np.array(command.tau, dtype=np.float64, copy=True),
                motor_mode=np.array(command.motor_mode, dtype=np.uint8, copy=True),
                mode_pr=int(command.mode_pr),
                mode_machine=int(command.mode_machine),
                # CRC 属序列化层；测试替身不模拟 CRC 计算，只保留 uint32 合同值。
                crc=0,
            ),
        )
        super().publish(command)

    def release_control(self) -> None:
        self._emit("publisher_close", "release", {"topic": "rt/lowcmd"})
        super().release_control()


class _ObserverRejectingTransport(_EventTransport):
    """观察钩子安装即失败的替身（验证不影响驱动流程）。"""

    def set_observer(self, observer: Any) -> None:
        raise RuntimeError("注入的观察钩子安装失败（测试用）")


class _FeedWait:
    """等待函数替身：推进 fake 时钟到目标时刻并投递一帧状态。"""

    def __init__(self, clock: FakeClock, transport: _FakeTransport) -> None:
        self._clock = clock
        self._transport = transport

    def __call__(self, target: float) -> None:
        self._clock.now = max(self._clock.now, float(target))
        if self._transport.on_state is not None:
            self._transport.deliver(_state_frame(self._clock))


def _state_frame(clock: FakeClock, *, dq: np.ndarray | None = None) -> R1DStateFrame:
    """构造以 fake clock 当前时刻接收的整机状态帧（测试专用）。"""
    return R1DStateFrame(
        q=np.zeros(35, dtype=np.float64),
        dq=dq if dq is not None else np.zeros(35, dtype=np.float64),
        sequence=None,
        source_time=None,
        received_at=clock(),
        mode_machine=_MODE_MACHINE,
        session_id=1,
    )


# 左臂目标槽位（与 _hw_dict 的 joint_slots 一致：15 + 模型序）
_LEFT_SLOTS = tuple(15 + index for index in range(7))
# 测试用实测锚点（模型序 7 关节）；等于 hold 默认 target_rad，便于“锚点一致”通过
_ANCHOR_MODEL = np.array([0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.0], dtype=np.float64)


def _model_to_slot(model_state: np.ndarray) -> np.ndarray:
    """模型序 7 关节 → SDK 目标槽位值（测试专用签/偏置换算）。"""
    signs = np.asarray(_TEST_SIGNS, dtype=np.float64)
    offsets = np.asarray(_TEST_OFFSETS, dtype=np.float64)
    return np.asarray(model_state, dtype=np.float64) / signs + offsets


def _slot_to_model(slot_values: np.ndarray) -> np.ndarray:
    """SDK 目标槽位值 → 模型序 7 关节（与驱动换算互逆）。"""
    signs = np.asarray(_TEST_SIGNS, dtype=np.float64)
    offsets = np.asarray(_TEST_OFFSETS, dtype=np.float64)
    return (np.asarray(slot_values, dtype=np.float64) - offsets) * signs


def _explicit_hold(slot: int) -> R1DSlotHold:
    """构造单个非目标槽位的显式保持策略（测试专用有限值）。"""
    return R1DSlotHold(mode=0, q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=0.0)


def _slot_policies() -> dict[int, R1DSlotHold]:
    """覆盖全部 28 个非目标槽位（运动用例 activate 的停止能力预检要求）。"""
    target = set(_LEFT_SLOTS)
    return {slot: _explicit_hold(slot) for slot in range(35) if slot not in target}


class _Plant:
    """测试用被控对象替身：按模式响应驱动发布的 7 槽目标并给出反馈。

    mode 取值（测试语义，非实机）：
        - ``track``：目标槽位回读命令目标（默认；可叠加 drift）；
        - ``ignore``：完全不动（验证“SDK 返回 0 但不到位”）；
        - ``reverse``：以初始锚点镜像命令方向（验证反方向 fail）；
        - ``drift``：跟踪命令并叠加随时间增长的漂移（验证保持漂移 fail）；
        - ``fast_dq``：跟踪命令但反馈 dq 恒为高值（验证停止未确认 fail）；
        - ``stale``：反馈照常但接收时间滞后（验证反馈过时不可 pass）。
    """

    def __init__(self, *, mode: str = "track", initial_model: np.ndarray | None = None) -> None:
        self.mode = mode
        initial = _ANCHOR_MODEL if initial_model is None else np.asarray(initial_model, dtype=np.float64)
        self.q_sdk = np.zeros(35, dtype=np.float64)
        self.q_sdk[list(_LEFT_SLOTS)] = _model_to_slot(initial)
        self._anchor_sdk = self.q_sdk[list(_LEFT_SLOTS)].copy()
        self._previous_slots = self.q_sdk[list(_LEFT_SLOTS)].copy()
        self._last_time: float | None = None
        self._drift = 0.0

    def apply_command(self, command: Any) -> None:
        """按模式消费一帧命令（publish 时调用）。"""
        if self.mode in ("ignore", "fast_dq"):
            return
        commanded = np.array([float(command.q[slot]) for slot in _LEFT_SLOTS], dtype=np.float64)
        current = self.q_sdk[list(_LEFT_SLOTS)]
        if self.mode == "reverse":
            # 停止帧以实测姿态为锚（命令≈当前反馈）：按“跟踪”处理，
            # 只有真正的运动目标才镜像成反方向，避免停止帧把状态推回目标。
            if np.allclose(commanded, current, atol=1e-9):
                self.q_sdk[list(_LEFT_SLOTS)] = commanded
            else:
                self.q_sdk[list(_LEFT_SLOTS)] = 2.0 * self._anchor_sdk - commanded
        else:
            self.q_sdk[list(_LEFT_SLOTS)] = commanded

    def snapshot(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """返回当前整机 35 槽 q/dq（模型序漂移在槽位层叠加）。"""
        q = self.q_sdk.copy()
        if self.mode == "drift":
            self._drift = min(0.1, self._drift + 0.001)
            model = _slot_to_model(q[list(_LEFT_SLOTS)]) + self._drift
            q[list(_LEFT_SLOTS)] = _model_to_slot(model)
        dt = 0.001 if self._last_time is None else max(1e-6, float(now) - self._last_time)
        dq = np.zeros(35, dtype=np.float64)
        if self.mode == "fast_dq":
            dq[list(_LEFT_SLOTS)] = 0.5
        else:
            dq[list(_LEFT_SLOTS)] = (
                q[list(_LEFT_SLOTS)] - self._previous_slots
            ) / dt
        self._previous_slots = q[list(_LEFT_SLOTS)].copy()
        self._last_time = float(now)
        return q, dq


class _PlantTransport(_EventTransport):
    """fake 传输层 + 被控对象替身：publish 更新模拟状态，pump 投递反馈帧。"""

    def __init__(self, clock: FakeClock, plant: _Plant) -> None:
        super().__init__(clock)
        self.plant = plant

    def publish(self, command: Any) -> None:
        self.plant.apply_command(command)
        super().publish(command)


def _pump(
    clock: FakeClock,
    transport: _PlantTransport,
    done: threading.Event,
    *,
    advance_s: float = 0.001,
    interval_s: float = 0.002,
    feedback_delay_s: float = 0.0,
    timeout_s: float = 8.0,
    tick_metadata: bool = False,
) -> threading.Thread:
    """后台泵：真实小睡后推进 fake 时钟并投递一帧反馈（确定性测试驱动）。

    ``tick_metadata=True`` 时同时投递逐帧递增的 ``sequence`` 与 ``source_time``
    （R1D-R03 验证“同帧原始反馈保真”需要原始帧元数据非空）；默认 False 保持
    既有测试的原始行为（sequence/source_time 为 None）。
    """

    def run() -> None:
        limit = time.monotonic() + timeout_s
        tick = 0
        while not done.is_set() and time.monotonic() < limit:
            time.sleep(interval_s)
            clock.advance(advance_s)
            tick += 1
            q, dq = transport.plant.snapshot(clock())
            on_state = transport.on_state
            if on_state is None:
                continue
            on_state(
                R1DStateFrame(
                    q=q,
                    dq=dq,
                    sequence=tick if tick_metadata else None,
                    source_time=clock() if tick_metadata else None,
                    received_at=clock() - feedback_delay_s,
                    mode_machine=_MODE_MACHINE,
                    session_id=1,
                )
            )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


class _SilentWait:
    """只推进 fake 时钟、不投递反馈的等待替身（验证等待锚点超时）。"""

    def __init__(self, clock: FakeClock) -> None:
        self._clock = clock

    def __call__(self, target: float) -> None:
        self._clock.now = max(self._clock.now, float(target))


def _hw_dict(*, motion: bool) -> dict[str, Any]:
    """构造 hardware 配置字典（测试专用有限参数，非实机参数）。"""
    slots = {name: 15 + i for i, name in enumerate(_LEFT_JOINT_NAMES)}
    data: dict[str, Any] = {
        "schema_version": 1,
        "robot_id": "unitree_r1d",
        "side": "left",
        "communication": {
            "dds_domain": 0,
            "network_interface": "eth-test",
            "lowcmd_topic": "rt/lowcmd",
            "lowstate_topic": "rt/lowstate",
        },
        "layout": {"layout_verified": motion, "joint_slots": slots},
        "calibration": {"verified": motion},
        "limits": {"verified": motion},
        "timing": {
            "control_period_s": _PERIOD,
            "state_timeout_s": _TIMEOUT,
            "diagnostic_duration_s": 5.0,
        },
    }
    if motion:
        data["calibration"]["joint_signs"] = {
            name: sign for name, sign in zip(_LEFT_JOINT_NAMES, _TEST_SIGNS)
        }
        data["calibration"]["joint_offsets_rad"] = {
            name: offset for name, offset in zip(_LEFT_JOINT_NAMES, _TEST_OFFSETS)
        }
        data["limits"].update(
            {
                "q_lower_rad": {name: -_TEST_Q_BOUND for name in _LEFT_JOINT_NAMES},
                "q_upper_rad": {name: _TEST_Q_BOUND for name in _LEFT_JOINT_NAMES},
                "dq_limit_rad_s": {
                    name: limit for name, limit in zip(_LEFT_JOINT_NAMES, _TEST_DQ_LIMIT)
                },
                "tau_limit_nm": {name: _TEST_TAU_LIMIT for name in _LEFT_JOINT_NAMES},
                "kp_nm_per_rad": {
                    name: kp for name, kp in zip(_LEFT_JOINT_NAMES, _TEST_KP)
                },
                "kd_nms_per_rad": {
                    name: kd for name, kd in zip(_LEFT_JOINT_NAMES, _TEST_KD)
                },
            }
        )
    return data


class _Context:
    """一次测试的驱动/配置/传输层上下文。"""

    def __init__(
        self,
        arm: Any,
        transport: _FakeTransport,
        hardware: R1DHardwareConfig,
        profile: RobotProfile,
        hardware_path: Path,
        clock: FakeClock,
    ) -> None:
        self.arm = arm
        self.transport = transport
        self.hardware = hardware
        self.profile = profile
        self.hardware_path = hardware_path
        self.clock = clock


def _make_context(
    tmp_path: Path,
    *,
    transport: _FakeTransport | None = None,
    motion: bool = False,
    slot_policies: dict[int, R1DSlotHold] | None = None,
    clock: FakeClock | None = None,
    stop_sequence_frames: int = 1,
) -> _Context:
    """构造“注入 fake 传输层 + fake clock”的被测驱动（测试专用）。"""
    clock = clock if clock is not None else FakeClock()
    data = _hw_dict(motion=motion)
    hardware_path = tmp_path / "hw_left.yaml"
    hardware_path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    hardware = load_r1d_hardware_config(hardware_path)
    profile = load_robot_profile(_LEFT_PROFILE_PATH)
    fake = transport if transport is not None else _FakeTransport()
    arm = build_r1d_arm(
        profile,
        hardware,
        acquire_timeout_s=_ACQUIRE_TIMEOUT,
        transport=fake,
        clock=clock,
        slot_policies=slot_policies,
        stop_confirm_dq_threshold=_STOP_DQ_THRESHOLD,
        stop_sequence_frames=stop_sequence_frames,
    )
    return _Context(arm, fake, hardware, profile, hardware_path, clock)


def _template(**overrides: Any) -> R1DAcceptanceTemplateConfig:
    """构造验收模板纯数据视图（测试专用）。"""
    values: dict[str, Any] = {
        "source_path": Path("tests://acceptance_template.yaml"),
        "source_sha256": "0" * 64,
        "schema_version": R1D_ACCEPTANCE_SCHEMA_VERSION,
        "case": "read_only",
        "side": "left",
        "joint_names": _LEFT_JOINT_NAMES,
        "motion_mode": None,
        "duration_s": _DURATION,
        "sample_period_s": _SAMPLE_PERIOD,
        "target_rad": None,
        "deltas_rad": None,
        "amplitude_rad": None,
        "frequency_hz": None,
        "position_reached_rad": None,
        "tracking_error_limit_rad": None,
        "stop_confirm_dq_rad_s": None,
        "stop_latency_limit_s": None,
        "publish_deadline_s": None,
        "frozen_at": _FROZEN_AT,
        "frozen_by": _FROZEN_BY,
        "notes": (),
    }
    values.update(overrides)
    return R1DAcceptanceTemplateConfig(**values)


def _read_only_config(context: _Context, **overrides: Any) -> R1DAcceptanceConfig:
    """构造 read_only 验收配置（测试专用）。"""
    template = _template(**overrides)
    return build_r1d_acceptance_config(
        template,
        hardware=context.hardware,
        profile=context.profile,
        source_hardware_config_path=context.hardware_path,
    )


def _hold_config(context: _Context, **overrides: Any) -> R1DAcceptanceConfig:
    """构造 hold 验收配置（测试专用；阈值齐全）。"""
    values: dict[str, Any] = {
        "case": "hold",
        "motion_mode": "hold",
        "target_rad": (0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.0),
    }
    values.update(_TEST_THRESHOLDS)
    values.update(overrides)
    template = _template(**values)
    return build_r1d_acceptance_config(
        template,
        hardware=context.hardware,
        profile=context.profile,
        source_hardware_config_path=context.hardware_path,
    )


_P2P_DELTAS = (0.03, -0.03, 0.03, -0.03, 0.02, -0.02, 0.0)


def _point_to_point_config(
    context: _Context,
    *,
    deltas: tuple[float, ...] = _P2P_DELTAS,
    target_rad: tuple[float, ...] | None = None,
    **overrides: Any,
) -> R1DAcceptanceConfig:
    """构造 point_to_point 验收配置（测试专用；目标=锚点+冻结增量）。"""
    deltas_array = np.asarray(deltas, dtype=np.float64)
    target = (
        tuple(float(value) for value in (_ANCHOR_MODEL + deltas_array))
        if target_rad is None
        else target_rad
    )
    values: dict[str, Any] = {
        "case": "point_to_point",
        "motion_mode": "point_to_point",
        "target_rad": target,
        "deltas_rad": tuple(float(value) for value in deltas_array),
    }
    values.update(_TEST_THRESHOLDS)
    values.update(overrides)
    template = _template(**values)
    return build_r1d_acceptance_config(
        template,
        hardware=context.hardware,
        profile=context.profile,
        source_hardware_config_path=context.hardware_path,
    )


def _stop_config(context: _Context, **overrides: Any) -> R1DAcceptanceConfig:
    """构造 stop 用例配置（测试专用；停止阈值齐全，无到位/跟踪要求）。"""
    values: dict[str, Any] = {
        "case": "stop",
        "motion_mode": "hold",
        "target_rad": tuple(float(value) for value in _ANCHOR_MODEL),
        "stop_confirm_dq_rad_s": _TEST_THRESHOLDS["stop_confirm_dq_rad_s"],
        "stop_latency_limit_s": _TEST_THRESHOLDS["stop_latency_limit_s"],
        "publish_deadline_s": _TEST_THRESHOLDS["publish_deadline_s"],
    }
    values.update(overrides)
    template = _template(**values)
    return build_r1d_acceptance_config(
        template,
        hardware=context.hardware,
        profile=context.profile,
        source_hardware_config_path=context.hardware_path,
    )


# 关节跟踪用例的冻结增量（模型序 7 维；选中集由非零项派生）。
# 幅值取小值：配对规则要求反馈严格晚于发布，固有约一个采样周期的滞后误差；
# 这里让正例 RMS 明显低于冻结阈值，失败负例（_FAIL_JOINT_DELTAS）则明显超限。
_SINGLE_JOINT_DELTAS = (0.0, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0)
_MULTI_JOINT_DELTAS = (0.0, -0.05, 0.0, 0.04, 0.0, 0.0, 0.0)
# 失败负例：冻结增量足够大，冻结关节的 RMS 误差必然超过 tracking_error_limit_rad。
# 失败负例的增量：明显超跟踪阈值，同时峰值速度仍在冻结 dq_limit 内
# （否则驱动会在命令构造期就显式拒绝，测不到判定层）。
_FAIL_JOINT_DELTAS = (0.0, -0.15, 0.0, 0.15, 0.0, 0.0, 0.0)


def _joint_tracking_target_rad(
    deltas: tuple[float, ...],
) -> tuple[float, ...]:
    """由实测锚点 + 冻结增量给出 target_rad（模型序 7 维）。"""
    return tuple(
        float(value)
        for value in np.asarray(_ANCHOR_MODEL, dtype=np.float64)
        + np.asarray(deltas, dtype=np.float64)
    )


def _single_joint_config(
    context: _Context,
    *,
    deltas: tuple[float, ...] = _SINGLE_JOINT_DELTAS,
    target_rad: tuple[float, ...] | None = None,
    joint_sequence_mode: str | None = None,
    **overrides: Any,
) -> R1DAcceptanceConfig:
    """构造 single_joint 验收配置（测试专用；point_to_point + 单个非零增量）。"""
    values: dict[str, Any] = {
        "case": "single_joint",
        "motion_mode": "point_to_point",
        "target_rad": (
            _joint_tracking_target_rad(deltas) if target_rad is None else target_rad
        ),
        "deltas_rad": deltas,
    }
    values.update(_TEST_THRESHOLDS)
    values.update(overrides)
    template = _template(**values)
    return build_r1d_acceptance_config(
        template,
        hardware=context.hardware,
        profile=context.profile,
        source_hardware_config_path=context.hardware_path,
        joint_sequence_mode=joint_sequence_mode,
    )


def _multi_joint_config(
    context: _Context,
    *,
    deltas: tuple[float, ...] = _MULTI_JOINT_DELTAS,
    mode: str | None = "sequential",
    target_rad: tuple[float, ...] | None = None,
    **overrides: Any,
) -> R1DAcceptanceConfig:
    """构造 multi_joint 验收配置（测试专用；≥2 非零增量 + 显式执行语义）。"""
    values: dict[str, Any] = {
        "case": "multi_joint",
        "motion_mode": "point_to_point",
        "target_rad": (
            _joint_tracking_target_rad(deltas) if target_rad is None else target_rad
        ),
        "deltas_rad": deltas,
    }
    values.update(_TEST_THRESHOLDS)
    values.update(overrides)
    template = _template(**values)
    return build_r1d_acceptance_config(
        template,
        hardware=context.hardware,
        profile=context.profile,
        source_hardware_config_path=context.hardware_path,
        joint_sequence_mode=mode,
    )


# ---------------------------------------------------------------------------
# 端到端：read_only 用例（连接 → 采集 → 清理 → 判定 → 写盘）
# ---------------------------------------------------------------------------


def test_read_only_acceptance_passes_with_sdk_evidence(tmp_path: Path) -> None:
    """read_only 用例：证据完整时 pass，产物与摘要 schema 冻结。"""
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(tmp_path, transport=transport)
    config = _read_only_config(context)
    output_dir = tmp_path / "attempt-001"

    summary = run_r1d_acceptance(
        context.arm,
        config,
        output_dir,
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    assert summary["reasons"] == []
    assert summary["attempt"]["attempt_id"] == "attempt-001"
    assert summary["attempt"]["case"] == "read_only"
    assert summary["schema"] == "r1d_acceptance_v1"
    assert summary["config"]["case"] == "read_only"
    assert summary["config"]["control_period_s"] == pytest.approx(_PERIOD)
    assert summary["provenance"]["sdk_version"] == R1D_ACCEPTANCE_SDK_IDENTITY
    assert summary["provenance"]["schema_version"] == R1D_ACCEPTANCE_SCHEMA_VERSION

    evidence = summary["evidence"]
    sdk_events = evidence["sdk_events"]
    assert sdk_events["events_total"] >= 4
    assert evidence["project_side"]["samples"] >= 2
    assert evidence["project_side"]["samples"] == evidence["project_side"]["samples_ok"]
    assert evidence["project_side"]["completed_normally"] is True
    assert summary["checks"]["sdk_evidence"]["missing_events"] == []
    assert summary["checks"]["sdk_evidence"]["read_only_publish_free"] is True
    assert summary["checks"]["sdk_evidence"]["unexpected_control_apis"] == []

    artifacts = summary["artifacts"]
    assert artifacts is not None
    for key in (
        "publish_csv",
        "samples_csv",
        "send_csv",
        "npz",
        "sdk_events_csv",
        "sdk_payloads_npz",
    ):
        assert (output_dir / artifacts[key]).is_file(), key
    summary_path = output_dir / "r1d_acceptance_summary.json"
    assert summary_path.is_file()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk == summary

    # 只读用例：驱动只订阅不接管、不发布；生命周期由验收工具拥有。
    assert transport.open_count == 1
    assert transport.acquire_count == 0
    assert transport.publish_count == 0
    assert transport.release_count == 0
    assert transport.close_count == 1


def test_read_only_acceptance_without_sdk_evidence_cannot_pass(tmp_path: Path) -> None:
    """未安装观察钩子的 fake 驱动不得 pass（fake 不能变成实机通过）。"""
    clock = FakeClock()
    transport = _FakeTransport()
    context = _make_context(tmp_path, transport=transport)
    config = _read_only_config(context)

    summary = run_r1d_acceptance(
        context.arm,
        config,
        tmp_path / "attempt-002",
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )

    assert summary["verdict"] == "fail"
    assert any("SDK 原始事件证据不可用" in reason for reason in summary["reasons"])
    assert summary["checks"]["sdk_evidence"]["sdk_evidence_available"] is False
    # 观察钩子不可用也要完成清理。
    assert transport.close_count == 1
    assert context.arm.get_status().phase == "CLOSED"


def test_observer_install_failure_does_not_hide_driver_fault(tmp_path: Path) -> None:
    """观察钩子安装失败：降级为证据不可用，但驱动仍连接/清理并给出 fail。"""
    clock = FakeClock()
    transport = _ObserverRejectingTransport(clock)
    context = _make_context(tmp_path, transport=transport)
    config = _read_only_config(context)

    summary = run_r1d_acceptance(
        context.arm,
        config,
        tmp_path / "attempt-003",
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )

    assert summary["verdict"] == "fail"
    assert any("SDK 原始事件证据不可用" in reason for reason in summary["reasons"])
    assert transport.open_count == 1
    assert transport.close_count == 1
    assert context.arm.get_status().phase == "CLOSED"


# ---------------------------------------------------------------------------
# 输入校验与配置拒绝（缺失/非法运动参数必须早于传输层构造被拒绝）
# ---------------------------------------------------------------------------


def test_read_only_acceptance_rejects_existing_output_dir(tmp_path: Path) -> None:
    """输出目录已存在必须拒绝覆盖（每个 attempt 独立目录）。"""
    context = _make_context(tmp_path)
    config = _read_only_config(context)
    output_dir = tmp_path / "attempt-004"
    output_dir.mkdir()

    with pytest.raises(FileExistsError):
        run_r1d_acceptance(context.arm, config, output_dir, clock=context.clock)


def test_unimplemented_case_is_rejected_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未登记进实现清单的用例显式 NotImplementedError，不产出伪 pass。

    S6 已实现全部六个用例；本用例用 monkeypatch 把实现清单收窄到 read_only，
    验证兜底拒绝路径仍然存在且发生在连接/建目录之前。
    """
    from src.real.r1d import acceptance as acceptance_module

    context = _make_context(tmp_path, motion=True)
    config = _single_joint_config(context)
    output_dir = tmp_path / "attempt-005"
    monkeypatch.setattr(
        acceptance_module, "R1D_ACCEPTANCE_IMPLEMENTED_CASES", ("read_only",)
    )

    with pytest.raises(NotImplementedError, match="尚未实现"):
        run_r1d_acceptance(context.arm, config, output_dir, clock=context.clock)

    # 显式拒绝发生在连接/建目录之前：不得留下任何 attempt 产物或连接。
    assert not output_dir.exists()
    assert context.transport.open_count == 0


def test_driver_must_be_closed(tmp_path: Path) -> None:
    """输入驱动必须 CLOSED：不接受已运行驱动（生命周期由验收工具拥有）。"""
    context = _make_context(tmp_path)
    config = _read_only_config(context)
    assert context.arm.connect() is True
    try:
        with pytest.raises(RuntimeError, match="CLOSED"):
            run_r1d_acceptance(
                context.arm, config, tmp_path / "attempt-006", clock=context.clock
            )
    finally:
        context.arm.disconnect()
    assert context.arm.get_status().phase == "CLOSED"


# ---------------------------------------------------------------------------
# C2-SP02：公开入口在连接/接管前核对“验收配置 ↔ 被测驱动”身份绑定
# ---------------------------------------------------------------------------


def _right_read_only_config(tmp_path: Path) -> R1DAcceptanceConfig:
    """独立构造合法的右臂 read_only 配置（右 profile + 右硬件 YAML，C2-SP02）。

    复现 codex-review-2 的 wrong-side 证据构造方式：不复用左臂硬件，而是经
    真实 ``build_r1d_acceptance_config`` 走右臂 profile/硬件校验，因此该配置
    本身合法，只是与被测（左臂）驱动不匹配。
    """
    hardware_path = tmp_path / "hw_right.yaml"
    hardware_path.write_text(
        yaml.safe_dump(_hw_dict_right(motion=False), allow_unicode=True),
        encoding="utf-8",
    )
    hardware = load_r1d_hardware_config(hardware_path)
    profile = load_robot_profile(_RIGHT_PROFILE_PATH)
    template = _template(side="right", joint_names=_RIGHT_JOINT_NAMES)
    return build_r1d_acceptance_config(
        template,
        hardware=hardware,
        profile=profile,
        source_hardware_config_path=hardware_path,
    )


def _assert_binding_rejected(
    context: _Context,
    config: R1DAcceptanceConfig,
    *,
    match: str,
    output_name: str,
) -> None:
    """断言绑定校验在连接/建目录前拒绝，且驱动仍 CLOSED、零传输副作用。"""
    output_dir = context.hardware_path.parent / output_name

    with pytest.raises(ValueError, match=match):
        run_r1d_acceptance(
            context.arm, config, output_dir, clock=context.clock
        )

    assert context.arm.get_status().phase == "CLOSED"
    assert not output_dir.exists()
    assert context.transport.open_count == 0
    assert context.transport.acquire_count == 0
    assert context.transport.publish_count == 0
    assert context.arm.publish_records() == ()


def test_acceptance_binding_rejects_wrong_side_config(tmp_path: Path) -> None:
    """错侧配置（合法右臂配置 + 左臂驱动）在连接/接管前拒绝（C2-SP02）。

    这是 codex-review-2 wrong-side 证据的独立复现：右配置本身合法（右 profile
    + 右硬件 YAML 经真实 builder），但与被测左臂驱动的 side 不一致，必须在
    任何连接/接管/发布之前拒绝。
    """
    context = _make_context(tmp_path)
    config = _right_read_only_config(tmp_path)
    assert config.side == "right"
    assert config.joint_names == _RIGHT_JOINT_NAMES
    _assert_binding_rejected(
        context, config, match="侧别不一致", output_name="attempt-binding-side"
    )


def test_acceptance_binding_rejects_joint_order_mismatch(tmp_path: Path) -> None:
    """关节名顺序与驱动映射不一致时拒绝（同一集合但顺序不同也不行）。"""
    context = _make_context(tmp_path)
    config = replace(
        _read_only_config(context),
        joint_names=tuple(reversed(_LEFT_JOINT_NAMES)),
    )
    _assert_binding_rejected(
        context, config, match="关节名顺序不一致", output_name="attempt-binding-order"
    )


def test_acceptance_binding_rejects_control_period_mismatch(tmp_path: Path) -> None:
    """控制周期与驱动生效周期不一致时拒绝（不得按配置周期驱动更快的硬件）。"""
    context = _make_context(tmp_path)
    config = replace(_read_only_config(context), control_period_s=2.0 * _PERIOD)
    _assert_binding_rejected(
        context, config, match="控制周期不一致", output_name="attempt-binding-period"
    )


def test_acceptance_binding_rejects_driver_without_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """驱动未提供 acceptance_identity() 时 fail-closed（不得跳过身份核对）。"""
    context = _make_context(tmp_path)
    config = _read_only_config(context)
    output_dir = tmp_path / "attempt-binding-no-identity"
    # 模拟旧版驱动：类上不存在可调用的 acceptance_identity 只读身份快照。
    monkeypatch.setattr(type(context.arm), "acceptance_identity", None)

    with pytest.raises(ValueError, match="acceptance_identity"):
        run_r1d_acceptance(context.arm, config, output_dir, clock=context.clock)

    assert not output_dir.exists()
    assert context.transport.open_count == 0
    assert context.transport.acquire_count == 0


def test_acceptance_binding_same_source_read_only_passes(tmp_path: Path) -> None:
    """同源同侧 read_only：配置校准未冻结（None）仍合法，绑定校验不得误拒。"""
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(tmp_path, transport=transport, clock=clock)
    config = _read_only_config(context)
    # read_only 边界：不冻结校准（joint_signs/joint_offsets_rad 为 None）。
    assert config.joint_signs is None
    assert config.joint_offsets_rad is None
    output_dir = tmp_path / "attempt-binding-ok"

    summary = run_r1d_acceptance(
        context.arm,
        config,
        output_dir,
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    assert (output_dir / "r1d_acceptance_summary.json").is_file()
    assert context.arm.get_status().phase == "CLOSED"


def test_hold_config_requires_thresholds(tmp_path: Path) -> None:
    """运动用例缺必需阈值时构建即拒绝（不得静默采用默认阈值）。"""
    context = _make_context(tmp_path, motion=True)
    template = _template(
        case="hold",
        motion_mode="hold",
        target_rad=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError, match="缺少必需阈值"):
        build_r1d_acceptance_config(
            template,
            hardware=_motion_hardware(context),
            profile=context.profile,
            source_hardware_config_path=context.hardware_path,
        )


def test_read_only_config_rejects_motion_parameters(tmp_path: Path) -> None:
    """read_only 用例不得携带运动参数（配置构造期拒绝）。"""
    context = _make_context(tmp_path)
    with pytest.raises(ValueError, match="read_only"):
        _read_only_config(context, amplitude_rad=0.1)


def test_acceptance_config_requires_control_period_source(tmp_path: Path) -> None:
    """控制周期唯一来源是 hardware 配置；缺失时必须拒绝而不是给默认值。"""
    context = _make_context(tmp_path)
    data = _hw_dict(motion=False)
    data["timing"]["control_period_s"] = None
    hardware_path = tmp_path / "hw_no_period.yaml"
    hardware_path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    hardware = load_r1d_hardware_config(hardware_path)
    template = _template()

    with pytest.raises(ValueError, match="control_period_s"):
        build_r1d_acceptance_config(
            template,
            hardware=hardware,
            profile=context.profile,
            source_hardware_config_path=hardware_path,
        )


def test_write_failure_downgrades_pass_to_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """产物写盘失败：返回失败结论且不得标 pass。"""
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(tmp_path, transport=transport)
    config = _read_only_config(context)

    def _raise_oserror(*args: Any, **kwargs: Any) -> dict[str, str]:
        raise OSError("模拟磁盘写盘失败（测试用）")

    monkeypatch.setattr(
        _acceptance_module, "write_acceptance_artifacts", _raise_oserror
    )

    summary = run_r1d_acceptance(
        context.arm,
        config,
        tmp_path / "attempt-007",
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )

    assert summary["verdict"] == "fail"
    assert any("产物写盘失败" in reason for reason in summary["reasons"])
    assert summary.get("artifact_write_error")


def _motion_hardware(context: _Context) -> Any:
    """返回与 motion 场景一致的 hardware 配置（测试专用）。"""
    # _make_context(motion=True) 已把 motion 级字段写进同一份 YAML；
    # read_only 场景下需要重新加载，这里直接读取文件保持一致。
    return load_r1d_hardware_config(context.hardware_path)


# ---------------------------------------------------------------------------
# 判定纯函数（evaluate_acceptance）：数据不足 / 缺停止确认 / 未知阈值等
# ---------------------------------------------------------------------------


class _FakeConfigView:
    """判定纯函数测试用的验收配置视图（只提供判定所需字段）。"""

    def __init__(self, *, case: str = "read_only", **overrides: Any) -> None:
        defaults: dict[str, Any] = {
            "case": case,
            "side": "left",
            "joint_names": _LEFT_JOINT_NAMES,
            "motion_mode": None,
            "target_rad": None,
            "deltas_rad": None,
            "amplitude_rad": None,
            "frequency_hz": None,
            "position_reached_rad": None,
            "tracking_error_limit_rad": None,
            "stop_confirm_dq_rad_s": None,
            "stop_latency_limit_s": None,
            "publish_deadline_s": None,
            "joint_signs": None,
            "joint_offsets_rad": None,
            "_expected_samples": 5,
        }
        defaults.update(overrides)
        for name, value in defaults.items():
            setattr(self, name, value)

    def expected_sample_count(self) -> int:
        return int(self._expected_samples)


def _attempt(case: str = "read_only") -> AcceptanceAttemptIdentity:
    """构造判定测试用的尝试身份。"""
    return AcceptanceAttemptIdentity(
        attempt_id="test-attempt",
        case=case,
        side="left",
        created_at_utc=_FROZEN_AT,
    )


def _sdk_row(
    sequence: int,
    api: str,
    stage: str,
    *,
    outcome: str = "ok",
) -> SdkCallEventRecord:
    """构造一行 SDK 原始调用事件（判定输入）。"""
    row: SdkCallEventRecord = {
        "sequence": sequence,
        "api": api,
        "stage": stage,
        "outcome": outcome,
        "called_at": 1.0,
        "returned_at": 1.0,
        "session_id": 1,
        "detail": {},
        "error_type": None,
        "error_message": None,
        "has_payload": False,
    }
    return row


def _base_events() -> list[SdkCallEventRecord]:
    """只读用例必需的 SDK 事件（open/close 基础调用）。"""
    pairs = (
        ("channel_factory_initialize", "open"),
        ("subscriber_create", "open"),
        ("subscriber_init", "open"),
        ("subscriber_close", "close"),
    )
    return [_sdk_row(index, api, stage) for index, (api, stage) in enumerate(pairs)]


def _motion_events() -> list[SdkCallEventRecord]:
    """运动用例必需的 SDK 事件（基础 + acquire/publish/release/close）。"""
    rows = _base_events()
    extra = (
        ("switcher_create", "acquire"),
        ("switcher_set_timeout", "acquire"),
        ("switcher_init", "acquire"),
        ("switcher_check_mode", "acquire"),
        ("publisher_create", "acquire"),
        ("publisher_init", "acquire"),
        ("publisher_write", "publish"),
        ("publisher_close", "release"),
        ("publisher_close", "close"),
    )
    rows.extend(
        _sdk_row(len(rows) + index, api, stage) for index, (api, stage) in enumerate(extra)
    )
    return rows


def _sample_row(
    t: float,
    *,
    q: np.ndarray | None = None,
    dq: np.ndarray | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """构造一行状态样本（判定输入）。"""
    return {
        "t": t,
        "q": q if q is not None else np.zeros(7, dtype=np.float64),
        "dq": dq if dq is not None else np.zeros(7, dtype=np.float64),
        "full_q": None,
        "full_dq": None,
        "received_at": t,
        "source_time": None,
        "sequence": None,
        "mode_machine": _MODE_MACHINE,
        "error": error,
        "model_error": None,
        "full_error": None,
    }


def _publish_row(published_at: float) -> dict[str, Any]:
    """构造一行项目侧发布记录（判定输入）。"""
    return {
        "seq": 0,
        "session_id": 1,
        "kind": "active",
        "published_at": published_at,
        "q_sdk": np.zeros(7, dtype=np.float64),
        "mode_machine": _MODE_MACHINE,
        "success": True,
        "error": None,
    }


def _stop_info(
    *,
    requested: bool = True,
    stop_confirmed: bool = True,
    feedback: bool = True,
    final_phase: str = "READ_ONLY",
) -> StopInfo:
    """构造一份停止信息（判定输入；全部为测试专用时间）。"""
    return {
        "requested": requested,
        "requested_at_s": 10.0 if requested else None,
        "software_detected_at_s": 10.01 if requested else None,
        "feedback_below_threshold_at_s": 10.02 if feedback else None,
        "stop_confirmed": stop_confirmed,
        "final_phase": final_phase,
        "source": "acceptance",
    }


def _diagnostic_records(
    *,
    samples: list[dict[str, Any]] | None = None,
    publishes: list[dict[str, Any]] | None = None,
    stop_info: StopInfo | None = None,
    aborted: bool = False,
    aborted_reason: str | None = None,
    completed_normally: bool = True,
    reasons: list[str] | None = None,
) -> Any:
    """冻结项目侧证据快照（判定输入）。"""
    return snapshot_records(
        samples=samples if samples is not None else [],
        sends=[],
        publishes=publishes if publishes is not None else [],
        status_events=[],
        stop_info=stop_info if stop_info is not None else _stop_info(),
        reasons=[] if reasons is None else reasons,
        notes=[],
        aborted=aborted,
        aborted_reason=aborted_reason,
        completed_normally=completed_normally,
        shared_clock=False,
        full_state_available=False,
        frame_aligned=True,
    )


def _acceptance_records(
    *,
    case: str = "read_only",
    events: list[SdkCallEventRecord] | None = None,
    samples: list[dict[str, Any]] | None = None,
    publishes: list[dict[str, Any]] | None = None,
    stop_info: StopInfo | None = None,
    evidence: bool = True,
    observer_error_count: int = 0,
    aborted: bool = False,
    aborted_reason: str | None = None,
    completed_normally: bool = True,
) -> Any:
    """冻结验收证据快照（判定输入）。"""
    diagnostic = _diagnostic_records(
        samples=samples,
        publishes=publishes,
        stop_info=stop_info,
        aborted=aborted,
        aborted_reason=aborted_reason,
        completed_normally=completed_normally,
    )
    return snapshot_acceptance_records(
        attempt=_attempt(case),
        diagnostic=diagnostic,
        sdk_events=events if events is not None else _base_events(),
        sdk_payloads=[],
        observer_error_count=observer_error_count,
        sdk_evidence_available=evidence,
    )


def _five_samples() -> list[dict[str, Any]]:
    """五个有效样本（判定输入）。"""
    return [_sample_row(1.0 + 0.02 * index) for index in range(5)]


def test_evaluate_acceptance_read_only_passes_with_complete_evidence() -> None:
    """read_only 证据完整（事件 + 采样）时判定为 pass。"""
    evaluation = evaluate_acceptance(
        _acceptance_records(samples=_five_samples()),
        _FakeConfigView(),
    )
    assert evaluation.verdict == "pass", evaluation.reasons
    assert evaluation.reasons == ()


def test_evaluate_acceptance_data_insufficient_fails() -> None:
    """样本不足（数据不足）必须 fail，且不得给 pass。"""
    evaluation = evaluate_acceptance(
        _acceptance_records(samples=[]),
        _FakeConfigView(),
    )
    assert evaluation.verdict == "fail"
    assert any("状态采样不足" in reason for reason in evaluation.reasons)


def test_evaluate_acceptance_missing_sdk_evidence_fails() -> None:
    """未安装观察钩子（无原始 SDK 证据）必须 fail。"""
    evaluation = evaluate_acceptance(
        _acceptance_records(samples=_five_samples(), evidence=False),
        _FakeConfigView(),
    )
    assert evaluation.verdict == "fail"
    assert any("SDK 原始事件证据不可用" in reason for reason in evaluation.reasons)


def test_evaluate_acceptance_unknown_threshold_fails() -> None:
    """运动用例缺必需阈值时必须 fail 并写明缺失项（未知阈值不得默认为通过）。"""
    view = _FakeConfigView(
        case="hold",
        motion_mode="hold",
        target_rad=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    evaluation = evaluate_acceptance(
        _acceptance_records(
            case="hold", events=_motion_events(), samples=_five_samples()
        ),
        view,
    )
    assert evaluation.verdict == "fail"
    assert any("验收阈值缺失" in reason for reason in evaluation.reasons)


def test_evaluate_acceptance_missing_stop_confirmation_fails() -> None:
    """运动用例没有停止请求/停止确认时必须 fail（缺停止确认不得 pass）。"""
    view = _FakeConfigView(
        case="hold",
        motion_mode="hold",
        target_rad=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        position_reached_rad=0.02,
        stop_confirm_dq_rad_s=0.05,
        stop_latency_limit_s=0.2,
        publish_deadline_s=0.004,
    )
    evaluation = evaluate_acceptance(
        _acceptance_records(
            case="hold",
            events=_motion_events(),
            samples=_five_samples(),
            stop_info=_stop_info(requested=False),
        ),
        view,
    )
    assert evaluation.verdict == "fail"
    assert any("缺少停止确认" in reason for reason in evaluation.reasons)


def test_evaluate_acceptance_unknown_case_fails() -> None:
    """未知用例必须 fail 且给出支持列表（不静默当成某已知用例）。"""
    evaluation = evaluate_acceptance(
        _acceptance_records(samples=_five_samples()),
        _FakeConfigView(case="bogus_case"),
    )
    assert evaluation.verdict == "fail"
    assert any("未知验收用例" in reason for reason in evaluation.reasons)


def test_evaluate_acceptance_aborted_has_priority() -> None:
    """中止优先：verdict=aborted 且首条原因为“中止：…”。"""
    evaluation = evaluate_acceptance(
        _acceptance_records(
            samples=_five_samples(),
            aborted=True,
            aborted_reason="用户中断（Ctrl+C）",
            completed_normally=False,
        ),
        _FakeConfigView(),
    )
    assert evaluation.verdict == "aborted"
    assert evaluation.reasons[0].startswith("中止：")


def test_evaluate_acceptance_read_only_control_event_fails() -> None:
    """只读用例出现控制权/发布类 SDK 事件（或发布记录）必须 fail。"""
    events = _base_events() + [_sdk_row(90, "switcher_init", "acquire")]
    evaluation = evaluate_acceptance(
        _acceptance_records(
            events=events,
            samples=_five_samples(),
            publishes=[_publish_row(2.0)],
        ),
        _FakeConfigView(),
    )
    assert evaluation.verdict == "fail"
    assert any("只读用例发生发布" in reason for reason in evaluation.reasons)
    assert any("只读用例出现控制权" in reason for reason in evaluation.reasons)


def test_evaluate_acceptance_observer_errors_fail() -> None:
    """观察钩子自身失败（事件证据不完整）必须 fail。"""
    evaluation = evaluate_acceptance(
        _acceptance_records(samples=_five_samples(), observer_error_count=1),
        _FakeConfigView(),
    )
    assert evaluation.verdict == "fail"
    assert any("SDK 观察钩子自身失败" in reason for reason in evaluation.reasons)


def _raw_frame_row(t: float) -> dict[str, Any]:
    """构造一行只读原始槽位帧样本（q/dq 为空，只有整机 35 槽反馈）。"""
    return {
        "t": t,
        "q": None,
        "dq": None,
        "full_q": np.zeros(35, dtype=np.float64),
        "full_dq": np.zeros(35, dtype=np.float64),
        "received_at": t,
        "source_time": None,
        "sequence": None,
        "mode_machine": _MODE_MACHINE,
        "error": None,
        "model_error": None,
        "full_error": None,
    }


def test_evaluate_acceptance_read_only_raw_frame_samples_are_valid() -> None:
    """只读阶段未冻结校准时，整帧原始槽位反馈可计入采样覆盖。"""
    evaluation = evaluate_acceptance(
        _acceptance_records(
            samples=[_raw_frame_row(1.0 + 0.02 * index) for index in range(5)]
        ),
        _FakeConfigView(),
    )
    assert evaluation.verdict == "pass", evaluation.reasons


def test_evaluate_acceptance_hold_raw_frame_samples_cannot_judge_position() -> None:
    """运动用例只有原始槽位帧时，到位判定不可得（不得当作到位通过）。"""
    view = _FakeConfigView(
        case="hold",
        motion_mode="hold",
        target_rad=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        position_reached_rad=0.02,
        stop_confirm_dq_rad_s=0.05,
        stop_latency_limit_s=0.2,
        publish_deadline_s=0.004,
    )
    evaluation = evaluate_acceptance(
        _acceptance_records(
            case="hold",
            events=_motion_events(),
            samples=[_raw_frame_row(1.0 + 0.02 * index) for index in range(5)],
        ),
        view,
    )
    assert evaluation.verdict == "fail"
    assert any("末帧缺少模型序反馈" in reason for reason in evaluation.reasons)

# ---------------------------------------------------------------------------
# 端到端：运动用例（hold / point_to_point / stop；fake 被控对象 + fake 时钟）
# ---------------------------------------------------------------------------


class _FaultTransport(_PlantTransport):
    """可按阶段注入异常的 fake 运输层（验证清理与原始失败原因保留）。"""

    def __init__(
        self,
        clock: FakeClock,
        plant: _Plant,
        *,
        open_error: bool = False,
        acquire_error: bool = False,
        release_error: bool = False,
        publish_error: bool = False,
    ) -> None:
        super().__init__(clock, plant)
        self.open_error = open_error
        self.acquire_error = acquire_error
        self.release_error = release_error
        self.publish_error = publish_error

    def open(self, on_state: Any) -> None:
        if self.open_error:
            raise RuntimeError("注入 open 失败（测试用）")
        super().open(on_state)

    def acquire_control(self) -> None:
        if self.acquire_error:
            raise RuntimeError("注入 acquire 失败（测试用）")
        super().acquire_control()

    def publish(self, command: Any) -> None:
        if self.publish_error:
            raise RuntimeError("注入 publish 失败（测试用）")
        super().publish(command)

    def release_control(self) -> None:
        if self.release_error:
            raise RuntimeError("注入 release 失败（测试用）")
        super().release_control()


class _InterruptingWait:
    """第 N 次调用即抛 KeyboardInterrupt 的等待替身（模拟 Ctrl+C）。"""

    def __init__(self, limit: int = 5) -> None:
        self._limit = limit
        self.calls = 0

    def __call__(self, target: float) -> None:
        self.calls += 1
        if self.calls >= self._limit:
            raise KeyboardInterrupt
        time.sleep(0.0005)


def _run_motion_acceptance(
    tmp_path: Path,
    *,
    config_factory: Any,
    plant: _Plant | None = None,
    transport: _PlantTransport | None = None,
    feedback_delay_s: float = 0.0,
    wait_until: Any = None,
    attempt_name: str = "attempt-motion",
    pump_metadata: bool = False,
) -> tuple[dict[str, Any], _Context, _PlantTransport, Path]:
    """跑一次运动验收尝试（fake 时钟 + 后台反馈泵），返回摘要/上下文/传输/目录。"""
    clock = FakeClock()
    plant = plant if plant is not None else _Plant()
    transport = transport if transport is not None else _PlantTransport(clock, plant)
    context = _make_context(
        tmp_path,
        transport=transport,
        motion=True,
        slot_policies=_slot_policies(),
        clock=clock,
    )
    config = config_factory(context)
    output_dir = tmp_path / attempt_name
    done = threading.Event()
    thread = _pump(
        clock,
        transport,
        done,
        feedback_delay_s=feedback_delay_s,
        tick_metadata=pump_metadata,
    )
    try:
        summary = run_r1d_acceptance(
            context.arm,
            config,
            output_dir,
            clock=clock,
            wait_until=wait_until,
        )
    finally:
        done.set()
        thread.join(timeout=3.0)
    return summary, context, transport, output_dir


def _read_send_targets(output_dir: Path) -> np.ndarray:
    """读取 send 日志 CSV 的模型序目标（行优先）。"""
    with (output_dir / "diagnostic_send_log.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return np.array(
        [[float(row[f"target_model_{index}"]) for index in range(7)] for row in rows],
        dtype=np.float64,
    )


def _read_publish_kinds(output_dir: Path) -> list[str]:
    """读取发布记录 CSV 的 kind 列（active/stop）。"""
    with (output_dir / "diagnostic_publish_records.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        return [row["kind"] for row in csv.DictReader(handle)]


def test_hold_acceptance_passes_with_measured_anchor(tmp_path: Path) -> None:
    """hold：实测锚点即冻结目标，保持无漂移时 pass，停止证据完整。"""
    summary, context, transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_hold_config
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    assert summary["reasons"] == []
    assert summary["attempt"]["case"] == "hold"
    project = summary["evidence"]["project_side"]
    assert project["send_calls"] > 0
    assert project["publish_records"] > 0
    assert project["samples"] >= 2
    stop = summary["stop"]
    assert stop["requested"] is True
    assert stop["stop_confirmed"] is True
    assert stop["feedback_below_threshold_at_s"] is not None
    assert stop["final_phase"] == "READ_ONLY"
    position_check = summary["checks"]["position_reached"]
    assert position_check["failed_joints"] == []
    assert position_check["max_error_rad"] <= _TEST_THRESHOLDS["position_reached_rad"]
    stop_check = summary["checks"]["stop_confirmation"]
    assert stop_check["stop_confirmed"] is True
    assert stop_check["final_phase"] == "READ_ONLY"
    assert stop_check["latency_feedback_s"] is not None
    assert context.arm.get_status().phase == "CLOSED"
    assert transport.close_count == 1
    # 保持目标全程等于实测锚点（不产生回零/越界目标）。
    targets = _read_send_targets(output_dir)
    assert targets.shape[0] >= 2
    assert np.max(np.abs(targets - _ANCHOR_MODEL)) <= 1e-9


def test_hold_acceptance_drift_fails(tmp_path: Path) -> None:
    """hold：反馈漂移超冻结到位容差必须 fail（不得当作保持成功）。"""
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_hold_config,
        plant=_Plant(mode="drift"),
    )

    assert summary["verdict"] == "fail"
    assert any("保持漂移超限" in reason for reason in summary["reasons"])
    assert context.arm.get_status().phase == "CLOSED"


def test_hold_acceptance_stale_feedback_fails_without_sending(
    tmp_path: Path,
) -> None:
    """hold：反馈始终过时不得 pass，且锚定前绝不发送运动目标。"""
    summary, context, transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_hold_config,
        feedback_delay_s=0.2,
    )

    assert summary["verdict"] == "fail"
    assert any("等待新鲜模型序状态超时" in reason for reason in summary["reasons"])
    assert summary["evidence"]["project_side"]["send_calls"] == 0
    assert transport.acquire_count == 0
    assert context.arm.get_status().phase == "CLOSED"


def test_point_to_point_positive_deltas_reach_target(tmp_path: Path) -> None:
    """point_to_point：正增量升余弦轨迹到冻结目标并 pass（无首步跳变）。"""
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_point_to_point_config
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    targets = _read_send_targets(output_dir)
    assert targets.shape[0] >= 2
    expected_final = _ANCHOR_MODEL + np.asarray(_P2P_DELTAS, dtype=np.float64)
    assert np.max(np.abs(targets[-1] - expected_final)) <= 1e-9
    # 升余弦首步目标贴近锚点（无首步跳变），而不是先跳到锚点再加线性斜率。
    first_step = np.max(np.abs(targets[0] - _ANCHOR_MODEL))
    assert first_step <= 1e-4 * max(1.0, float(np.max(np.abs(_P2P_DELTAS))))
    steps = np.diff(targets, axis=0)
    directions = np.asarray(_P2P_DELTAS, dtype=np.float64)
    assert np.all(steps * directions >= -1e-12), "升余弦轨迹不得出现反向目标"
    position_check = summary["checks"]["position_reached"]
    assert position_check["failed_joints"] == []
    assert position_check["max_error_rad"] <= _TEST_THRESHOLDS["position_reached_rad"]
    assert context.arm.get_status().phase == "CLOSED"


def test_point_to_point_negative_deltas_reach_target(tmp_path: Path) -> None:
    """point_to_point：负增量方向同样到冻结目标并 pass。"""
    deltas = (-0.03, 0.03, -0.03, 0.03, -0.02, 0.02, 0.0)
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda context: _point_to_point_config(context, deltas=deltas),
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    targets = _read_send_targets(output_dir)
    expected_final = _ANCHOR_MODEL + np.asarray(deltas, dtype=np.float64)
    assert np.max(np.abs(targets[-1] - expected_final)) <= 1e-9
    steps = np.diff(targets, axis=0)
    directions = np.asarray(deltas, dtype=np.float64)
    assert np.all(steps * directions >= -1e-12), "负增量轨迹不得出现正方向目标"


def test_point_to_point_reverse_direction_fails(tmp_path: Path) -> None:
    """point_to_point：反馈反方向时到位检查必须 fail。"""
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_point_to_point_config,
        plant=_Plant(mode="reverse"),
    )

    assert summary["verdict"] == "fail"
    assert any("到位检查失败" in reason for reason in summary["reasons"])
    assert context.arm.get_status().phase == "CLOSED"


def test_point_to_point_sdk_accepts_without_motion_fails(tmp_path: Path) -> None:
    """point_to_point：SDK 返回接受但反馈不动必须 fail（不接受 0 返回当到位）。"""
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_point_to_point_config,
        plant=_Plant(mode="ignore"),
    )

    assert summary["verdict"] == "fail"
    assert any("到位检查失败" in reason for reason in summary["reasons"])
    assert context.arm.get_status().phase == "CLOSED"


def test_point_to_point_target_mismatch_rejected_before_motion(tmp_path: Path) -> None:
    """point_to_point：锚点+增量与冻结 target_rad 偏差超容差时零发送。"""
    far_target = tuple(float(value) + 0.1 for value in (_ANCHOR_MODEL + np.asarray(_P2P_DELTAS)))
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda context: _point_to_point_config(
            context, target_rad=far_target
        ),
    )

    assert summary["verdict"] == "fail"
    assert any("点对点目标不一致" in reason for reason in summary["reasons"])
    assert summary["evidence"]["project_side"]["send_calls"] == 0
    assert "active" not in _read_publish_kinds(_output)
    assert context.arm.get_status().phase == "CLOSED"


# ---------------------------------------------------------------------------
# C2-SP01 e2e：基础 point_to_point 的“实际响应”证据门（小增量、阈值不变）
# ---------------------------------------------------------------------------

# 小增量（0.005 rad）：小于到位容差 0.02 与跟踪误差限 0.05，因此“完全不动”
# 与“反向运动”在旧判定下会仅凭 RMS/到位指标判 pass；C2-SP01 要求反馈必须
# 有同向响应（响应比 ≥ 0.5）才可通过。测试专用有限值，非实机动作参数。
_SP01_SMALL_DELTAS = (0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
# 基础 point_to_point 的 checks 根键集合：C2-SP01 只把 motion_response 追加到
# tracking_metrics 子键，不得新增/改动 checks 根键。
_POINT_TO_POINT_CHECK_KEYS = {
    "case",
    "side",
    "thresholds",
    "sdk_evidence",
    "sample_coverage",
    "position_reached",
    "stop_confirmation",
}


def _point_to_point_small_config(context: _Context) -> R1DAcceptanceConfig:
    """构造小增量 point_to_point 配置（C2-SP01 e2e 用；目标=锚点+0.005）。"""
    return _point_to_point_config(context, deltas=_SP01_SMALL_DELTAS)


def _assert_point_to_point_checks_unchanged(
    summary: dict[str, Any], reevaluated: dict[str, Any]
) -> None:
    """断言基础 p2p 的 checks 根键集合不变（在线与重评估两侧）。"""
    assert set(summary["checks"]) == _POINT_TO_POINT_CHECK_KEYS
    assert set(reevaluated["checks"]) == _POINT_TO_POINT_CHECK_KEYS


def test_point_to_point_small_delta_not_moving_fails_motion_response(
    tmp_path: Path,
) -> None:
    """C2-SP01：小增量下反馈完全不动（旧判定会 pass）必须 fail 且给出实际响应不足。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_point_to_point_small_config,
        plant=_Plant(mode="ignore"),
        attempt_name="c2-sp01-ignore",
    )

    assert summary["verdict"] == "fail"
    assert any(
        reason.startswith("实际响应不足：") for reason in summary["reasons"]
    ), summary["reasons"]
    evidence = summary["tracking_metrics"]["motion_response"]
    assert evidence["applicable"] is True
    assert evidence["response_ok"] is False
    assert evidence["per_joint"][0]["delta_rad"] == pytest.approx(0.005)
    ratio = evidence["per_joint"][0]["actual_response_ratio"]
    assert ratio is not None and ratio < 0.5
    assert context.arm.get_status().phase == "CLOSED"

    reevaluated = evaluate_acceptance_artifacts(output_dir)
    assert reevaluated["unverifiable"] is False, reevaluated["reasons"]
    assert reevaluated["verdict"] == summary["verdict"]
    assert reevaluated["matches_summary"] is True, reevaluated["differences"]
    assert reevaluated["reasons"] == summary["reasons"]
    _assert_point_to_point_checks_unchanged(summary, reevaluated)


def test_point_to_point_small_delta_reverse_fails_motion_response(
    tmp_path: Path,
) -> None:
    """C2-SP01：小增量下反馈反向（旧判定会 pass）必须 fail 且响应比为负。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_point_to_point_small_config,
        plant=_Plant(mode="reverse"),
        attempt_name="c2-sp01-reverse",
    )

    assert summary["verdict"] == "fail"
    evidence = summary["tracking_metrics"]["motion_response"]
    ratio = evidence["per_joint"][0]["actual_response_ratio"]
    assert ratio is not None and ratio < 0.0
    assert context.arm.get_status().phase == "CLOSED"

    reevaluated = evaluate_acceptance_artifacts(output_dir)
    assert reevaluated["unverifiable"] is False, reevaluated["reasons"]
    assert reevaluated["verdict"] == summary["verdict"]
    assert reevaluated["matches_summary"] is True, reevaluated["differences"]
    assert (
        reevaluated["tracking_metrics"]["motion_response"]["per_joint"][0][
            "actual_response_ratio"
        ]
        < 0.0
    )
    _assert_point_to_point_checks_unchanged(summary, reevaluated)


def test_point_to_point_small_delta_tracking_passes_motion_response(
    tmp_path: Path,
) -> None:
    """C2-SP01 正例：小增量下真实跟踪（响应比 ≥ 0.5）仍 pass，重评估一致。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_point_to_point_small_config,
        plant=_Plant(mode="track"),
        attempt_name="c2-sp01-track",
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    evidence = summary["tracking_metrics"]["motion_response"]
    assert evidence["response_ok"] is True
    ratio = evidence["per_joint"][0]["actual_response_ratio"]
    assert ratio is not None and ratio >= 0.5
    assert context.arm.get_status().phase == "CLOSED"

    reevaluated = evaluate_acceptance_artifacts(output_dir)
    assert reevaluated["unverifiable"] is False, reevaluated["reasons"]
    assert reevaluated["verdict"] == "pass"
    assert reevaluated["matches_summary"] is True, reevaluated["differences"]
    _assert_point_to_point_checks_unchanged(summary, reevaluated)


def test_stop_acceptance_records_stop_evidence(tmp_path: Path) -> None:
    """stop：请求/有限停止发布/反馈确认/退出阶段证据完整时 pass。"""
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_stop_config
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    stop = summary["stop"]
    assert stop["requested"] is True
    assert stop["source"] == "stop"
    assert stop["requested_at_s"] is not None
    assert stop["stop_confirmed"] is True
    assert stop["feedback_below_threshold_at_s"] is not None
    assert stop["final_phase"] == "READ_ONLY"
    assert "stop" in _read_publish_kinds(output_dir)
    stop_check = summary["checks"]["stop_confirmation"]
    assert stop_check["stop_confirmed"] is True
    assert stop_check["final_phase"] == "READ_ONLY"
    assert stop_check["latency_feedback_s"] is not None
    assert context.arm.get_status().phase == "CLOSED"


def test_stop_acceptance_unconfirmed_fails(tmp_path: Path) -> None:
    """stop：反馈 dq 始终高于阈值时停止未确认必须 fail。"""
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_stop_config,
        plant=_Plant(mode="fast_dq"),
    )

    assert summary["verdict"] == "fail"
    assert any("缺少停止确认" in reason for reason in summary["reasons"])
    assert context.arm.get_status().phase == "CLOSED"


def test_keyboard_interrupt_marks_aborted_and_cleans_up(tmp_path: Path) -> None:
    """Ctrl+C：结论为 aborted（非 pass）且连接被清理、未进入运动发送。"""
    summary, context, transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_hold_config,
        wait_until=_InterruptingWait(limit=2),
    )

    assert summary["verdict"] == "aborted"
    assert any("中止" in reason for reason in summary["reasons"])
    assert summary["evidence"]["project_side"]["aborted"] is True
    # 中断发生在运动早期：只允许中断前已发出的少量目标，不得继续成段下发。
    assert summary["evidence"]["project_side"]["send_calls"] <= 3
    assert context.arm.get_status().phase == "CLOSED"
    assert transport.close_count == 1


def test_activate_failure_does_not_send_targets(tmp_path: Path) -> None:
    """激活失败：不得继续发送任何运动目标，结论 fail 并清理连接。"""
    clock = FakeClock()
    plant = _Plant()
    transport = _FaultTransport(clock, plant, acquire_error=True)
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_hold_config,
        transport=transport,
    )

    assert summary["verdict"] == "fail"
    assert any("激活失败" in reason for reason in summary["reasons"])
    assert summary["evidence"]["project_side"]["send_calls"] == 0
    assert context.arm.get_status().phase == "CLOSED"


def test_connect_failure_cleans_up(tmp_path: Path) -> None:
    """连接失败：结论 fail、原因保留、连接/资源被清理。"""
    clock = FakeClock()
    transport = _FaultTransport(clock, _Plant(), open_error=True)
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_hold_config,
        transport=transport,
    )

    assert summary["verdict"] == "fail"
    assert any("连接失败" in reason for reason in summary["reasons"])
    assert context.arm.get_status().phase == "CLOSED"


def test_anchor_wait_timeout_cleans_up(tmp_path: Path) -> None:
    """等待新鲜反馈锚点超时：fail、零发送、清理连接（不进入运动阶段）。"""
    clock = FakeClock()
    transport = _PlantTransport(clock, _Plant())
    context = _make_context(
        tmp_path,
        transport=transport,
        motion=True,
        slot_policies=_slot_policies(),
        clock=clock,
    )
    config = _hold_config(context)

    summary = run_r1d_acceptance(
        context.arm,
        config,
        tmp_path / "attempt-anchor",
        clock=clock,
        wait_until=_SilentWait(clock),
    )

    assert summary["verdict"] == "fail"
    assert any("等待新鲜模型序状态超时" in reason for reason in summary["reasons"])
    assert summary["evidence"]["project_side"]["send_calls"] == 0
    assert context.arm.get_status().phase == "CLOSED"


def test_publish_failure_is_reported_and_cleaned_up(tmp_path: Path) -> None:
    """发布阶段异常：保留失败原因、不产生 pass，并完成清理。"""
    clock = FakeClock()
    transport = _FaultTransport(clock, _Plant(), publish_error=True)
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_hold_config,
        transport=transport,
    )

    assert summary["verdict"] == "fail"
    assert summary["reasons"]
    assert context.arm.get_status().phase == "CLOSED"


def test_release_failure_during_stop_is_reported(tmp_path: Path) -> None:
    """停止退出阶段异常：停止未确认 → fail，且清理后仍回到 CLOSED。"""
    clock = FakeClock()
    transport = _FaultTransport(clock, _Plant(), release_error=True)
    summary, context, _transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_stop_config,
        transport=transport,
    )

    assert summary["verdict"] == "fail"
    assert context.arm.get_status().phase == "CLOSED"



# ---------------------------------------------------------------------------
# 关节跟踪用例（S6）：single_joint / multi_joint 端到端与逐关节判定
# ---------------------------------------------------------------------------


def _read_payload_q(output_dir: Path) -> np.ndarray:
    """读取 SDK 发布 payload 的 35 槽 q 数组（N×35）。"""
    with np.load(output_dir / "sdk_publish_payloads.npz") as data:
        return np.asarray(data["payload_q"], dtype=np.float64)


def _count_send_rows(output_dir: Path) -> int:
    """统计 send 日志行数（每条模型序 7 维目标一行）。"""
    with (output_dir / "diagnostic_send_log.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _recover_selected_slot(
    payload_q: np.ndarray, model_index: int
) -> np.ndarray:
    """把 payload 中某模型关节对应槽位的 35 槽 q 还原成模型序值。"""
    slot = _LEFT_SLOTS[model_index]
    signs = np.asarray(_TEST_SIGNS, dtype=np.float64)
    offsets = np.asarray(_TEST_OFFSETS, dtype=np.float64)
    values = np.asarray(payload_q[:, slot], dtype=np.float64)
    return (values - offsets[model_index]) * signs[model_index]


def test_single_joint_acceptance_moves_only_selected_joint(
    tmp_path: Path,
) -> None:
    """single_joint：只动冻结增量的唯一非零关节，其余目标保持锚点。"""
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_single_joint_config
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    assert summary["reasons"] == []
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["execution_mode"] == "single"
    assert tracking["selected_joints"] == [_LEFT_JOINT_NAMES[1]]
    assert tracking["selected_indices"] == [1]
    assert tracking["waveform"] == "raised_cosine"
    assert tracking["not_executed_joints"] == []
    assert tracking["all_phases_passed"] is True
    assert len(tracking["phases"]) == 1
    phase = tracking["phases"][0]
    assert phase["joint"] == _LEFT_JOINT_NAMES[1]
    assert phase["passed"] is True
    assert phase["pairs_ok"] is True
    assert phase["coverage_ok"] is True
    assert phase["paired_samples"] >= 1
    assert phase["rms_rad"] is not None
    assert phase["rms_rad"] <= _TEST_THRESHOLDS["tracking_error_limit_rad"]
    # 逐关节阈值判定：跟踪指标按关节名报告（不取平均）。
    per_joint = summary["tracking_metrics"]["per_joint"]
    assert len(per_joint) == 7
    assert per_joint[1]["rms_rad"] is not None
    stop = summary["checks"]["stop_confirmation"]
    assert stop["stop_confirmed"] is True
    assert stop["final_phase"] == "READ_ONLY"
    assert context.arm.get_status().phase == "CLOSED"

    targets = _read_send_targets(output_dir)
    anchor = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
    delta = np.asarray(_SINGLE_JOINT_DELTAS, dtype=np.float64)
    assert targets.shape[1] == 7
    # 未选关节目标恒等于实测锚点（不得被 7 维目标污染）。
    unselected = [index for index in range(7) if index != 1]
    assert np.max(np.abs(targets[:, unselected] - anchor[unselected])) <= 1e-12
    # 升余弦：首步无跳变、末帧到达冻结增量、不回零。
    assert abs(targets[0, 1] - anchor[1]) <= 0.01 * abs(delta[1])
    assert targets[-1, 1] == pytest.approx(anchor[1] + delta[1], abs=1e-9)
    assert abs(targets[-1, 1]) > abs(anchor[1])
    assert np.all(np.diff(targets[:, 1]) <= 1e-12)  # delta<0：单调不回头

    # 7 维目标只落到本臂 7 个冻结槽位；其余 28 槽位保持冻结 slot 策略（0）。
    payload_q = _read_payload_q(output_dir)
    assert payload_q.shape[1] == 35
    other_slots = [slot for slot in range(35) if slot not in _LEFT_SLOTS]
    assert np.all(payload_q[:, other_slots] == 0.0)
    recovered = _recover_selected_slot(payload_q, 1)
    assert recovered[0] == pytest.approx(anchor[1], abs=0.01 * abs(delta[1]))
    assert recovered[-1] == pytest.approx(anchor[1] + delta[1], abs=1e-9)
    assert np.all(np.diff(recovered) <= 1e-12)


def test_single_joint_config_rejects_wrong_nonzero_joint_count(
    tmp_path: Path,
) -> None:
    """选中集由冻结增量派生：0 个或 ≥2 个非零都必须构造期拒绝。"""
    context = _make_context(tmp_path, motion=True)
    with pytest.raises(ValueError, match="非零"):
        _single_joint_config(context, deltas=(0.0,) * 7)
    with pytest.raises(ValueError, match="非零"):
        _single_joint_config(context, deltas=(0.0, 0.05, 0.0, -0.05, 0.0, 0.0, 0.0))
    # single_joint 不得携带执行语义（只有 multi_joint 才显式区分）。
    with pytest.raises(ValueError, match="joint_sequence_mode"):
        _single_joint_config(context, joint_sequence_mode="sequential")


def test_acceptance_config_rejects_duplicate_and_unknown_joint_names(
    tmp_path: Path,
) -> None:
    """重复/未知关节名必须显式拒绝（A6 映射口径：不得静默降级）。"""
    context = _make_context(tmp_path, motion=True)
    # 未知关节名：模板与 profile 的 active_joint_names 不一致 → 构建期拒绝。
    unknown = ("left_unknown_joint", *(_LEFT_JOINT_NAMES[1:]))
    with pytest.raises(ValueError, match="完全一致"):
        _single_joint_config(context, joint_names=unknown)
    # 重复关节名：配置层构造即校验（不进入驱动/预检阶段）。
    config = _single_joint_config(context)
    duplicated = (_LEFT_JOINT_NAMES[0],) * len(_LEFT_JOINT_NAMES)
    with pytest.raises(ValueError, match="不得重复"):
        replace(config, joint_names=duplicated)


def test_multi_joint_requires_explicit_sequence_mode(tmp_path: Path) -> None:
    """multi_joint 缺 joint_sequence_mode 必须构造期 ValueError（A8 前置）。"""
    context = _make_context(tmp_path, motion=True)
    with pytest.raises(ValueError, match="joint_sequence_mode"):
        _multi_joint_config(context, mode=None)
    with pytest.raises(ValueError, match="joint_sequence_mode"):
        _multi_joint_config(context, mode="bogus")
    with pytest.raises(ValueError, match="非零"):
        _multi_joint_config(context, deltas=(0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0))
    # 运行前兜底：绕过构造校验的配置也不得开始（早于建目录/连接）。
    config = _multi_joint_config(context)
    object.__setattr__(config, "joint_sequence_mode", None)
    output_dir = tmp_path / "attempt-multi-bad-mode"
    with pytest.raises(ValueError, match="joint_sequence_mode"):
        run_r1d_acceptance(context.arm, config, output_dir, clock=context.clock)
    assert not output_dir.exists()
    assert context.transport.open_count == 0


def test_joint_tracking_requires_frozen_tracking_threshold(
    tmp_path: Path,
) -> None:
    """未冻结 tracking_error_limit_rad 的单/多关节配置必须构造期拒绝。"""
    context = _make_context(tmp_path, motion=True)
    with pytest.raises(ValueError, match="tracking_error_limit_rad"):
        _single_joint_config(context, tracking_error_limit_rad=None)
    with pytest.raises(ValueError, match="tracking_error_limit_rad"):
        _multi_joint_config(context, tracking_error_limit_rad=None)


def test_joint_tracking_target_mismatch_rejected_before_motion(
    tmp_path: Path,
) -> None:
    """实测锚点+增量与冻结 target_rad 偏差超到位容差：零发送 fail。"""
    mismatched = list(_joint_tracking_target_rad(_SINGLE_JOINT_DELTAS))
    mismatched[1] += 0.5
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _single_joint_config(
            ctx, target_rad=tuple(mismatched)
        ),
    )
    assert summary["verdict"] == "fail"
    assert any("关节跟踪目标不一致" in reason for reason in summary["reasons"])
    assert _count_send_rows(output_dir) == 0
    assert context.arm.get_status().phase == "CLOSED"


class _FrozenJointPlant(_Plant):
    """冻结单个目标槽位的被控对象替身（用于制造逐关节超阈值）。"""

    def __init__(self, *, frozen_slot: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.frozen_slot = frozen_slot

    def apply_command(self, command: Any) -> None:
        held = float(self.q_sdk[self.frozen_slot])
        super().apply_command(command)
        self.q_sdk[self.frozen_slot] = held


def test_multi_joint_sequential_passes_and_records_phases(
    tmp_path: Path,
) -> None:
    """sequential：逐关节依次执行，逐相记录起止比例与逐关节误差。"""
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _multi_joint_config(ctx, mode="sequential"),
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["execution_mode"] == "sequential"
    assert tracking["selected_joints"] == [
        _LEFT_JOINT_NAMES[1],
        _LEFT_JOINT_NAMES[3],
    ]
    assert tracking["selected_indices"] == [1, 3]
    assert [phase["start_ratio"] for phase in tracking["phases"]] == [0.0, 0.5]
    assert [phase["end_ratio"] for phase in tracking["phases"]] == [0.5, 1.0]
    assert all(phase["passed"] is True for phase in tracking["phases"])
    assert tracking["not_executed_joints"] == []
    assert tracking["total_duration_s"] == pytest.approx(2 * _DURATION)

    targets = _read_send_targets(output_dir)
    anchor = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
    deltas = np.asarray(_MULTI_JOINT_DELTAS, dtype=np.float64)
    # 第一阶段：关节 3 静止，关节 1 从锚点走到锚点+增量。
    first_half = targets[: targets.shape[0] // 2]
    assert np.max(np.abs(first_half[:, 3] - anchor[3])) <= 1e-12
    assert first_half[-1, 1] == pytest.approx(anchor[1] + deltas[1], abs=1e-9)
    # 第二阶段：关节 1 保持第一阶段终点，关节 3 从锚点走到锚点+增量。
    second_half = targets[targets.shape[0] // 2 :]
    assert np.max(np.abs(second_half[:, 1] - (anchor[1] + deltas[1]))) <= 1e-12
    assert second_half[0, 3] == pytest.approx(anchor[3], abs=0.01 * abs(deltas[3]))
    assert second_half[-1, 3] == pytest.approx(anchor[3] + deltas[3], abs=1e-9)
    assert context.arm.get_status().phase == "CLOSED"


def test_multi_joint_sequential_stops_after_first_failure(
    tmp_path: Path,
) -> None:
    """sequential：任一关节失败立即终止序列，后续关节目标不得发送。"""
    frozen_slot = _LEFT_SLOTS[1]
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _multi_joint_config(
            ctx, mode="sequential", deltas=_FAIL_JOINT_DELTAS
        ),
        plant=_FrozenJointPlant(frozen_slot=frozen_slot),
    )

    assert summary["verdict"] == "fail"
    reason_text = "；".join(summary["reasons"])
    assert "序列中止" in reason_text
    assert _LEFT_JOINT_NAMES[1] in reason_text
    assert "关节跟踪超限" in reason_text
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["execution_mode"] == "sequential"
    assert tracking["not_executed_joints"] == [_LEFT_JOINT_NAMES[3]]
    assert [phase["joint"] for phase in tracking["phases"]] == [
        _LEFT_JOINT_NAMES[1]
    ]
    assert tracking["phases"][0]["passed"] is False
    assert tracking["all_phases_passed"] is False
    # 只发送了第一阶段（约 0.1 s / 0.002 s = 50 帧）+ 无第二阶段目标。
    assert _count_send_rows(output_dir) <= 55
    targets = _read_send_targets(output_dir)
    anchor = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
    assert np.max(np.abs(targets[:, 3] - anchor[3])) <= 1e-12
    assert context.arm.get_status().phase == "CLOSED"


def test_multi_joint_simultaneous_reports_each_joint_and_fails_one(
    tmp_path: Path,
) -> None:
    """simultaneous：同臂同步执行；单关节超阈值即 fail，其余关节仍分别报告。"""
    frozen_slot = _LEFT_SLOTS[3]
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _multi_joint_config(
            ctx, mode="simultaneous", deltas=_FAIL_JOINT_DELTAS
        ),
        plant=_FrozenJointPlant(frozen_slot=frozen_slot),
    )

    assert summary["verdict"] == "fail"
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["execution_mode"] == "simultaneous"
    assert [phase["start_ratio"] for phase in tracking["phases"]] == [0.0, 0.0]
    assert [phase["end_ratio"] for phase in tracking["phases"]] == [1.0, 1.0]
    phases = {phase["joint"]: phase for phase in tracking["phases"]}
    good = phases[_LEFT_JOINT_NAMES[1]]
    bad = phases[_LEFT_JOINT_NAMES[3]]
    assert good["passed"] is True
    assert good["rms_rad"] <= _TEST_THRESHOLDS["tracking_error_limit_rad"]
    assert bad["passed"] is False
    assert bad["rms_rad"] > _TEST_THRESHOLDS["tracking_error_limit_rad"]
    reason_text = "；".join(summary["reasons"])
    assert f"关节跟踪超限：{_LEFT_JOINT_NAMES[3]}" in reason_text
    assert "逐关节跟踪未通过" in reason_text
    # 两个关节同臂同步移动（末帧都到达各自冻结增量），未选关节保持锚点。
    targets = _read_send_targets(output_dir)
    anchor = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
    deltas = np.asarray(_FAIL_JOINT_DELTAS, dtype=np.float64)
    assert targets[-1, 1] == pytest.approx(anchor[1] + deltas[1], abs=1e-9)
    assert targets[-1, 3] == pytest.approx(anchor[3] + deltas[3], abs=1e-9)
    for index in (0, 2, 4, 5, 6):
        assert np.max(np.abs(targets[:, index] - anchor[index])) <= 1e-12
    assert context.arm.get_status().phase == "CLOSED"


def test_joint_tracking_stale_feedback_cannot_pass(tmp_path: Path) -> None:
    """反馈整体过时：连新鲜锚点都拿不到时不得开始运动（过时反馈不得 pass）。"""
    summary, context, transport, _output = _run_motion_acceptance(
        tmp_path,
        config_factory=_single_joint_config,
        feedback_delay_s=0.25,
    )

    assert summary["verdict"] == "fail"
    # 反馈晚于状态超时：锚定阶段即失败，绝不发送任何关节跟踪目标。
    assert any("等待新鲜模型序状态超时" in reason for reason in summary["reasons"])
    assert summary["evidence"]["project_side"]["send_calls"] == 0
    assert transport.acquire_count == 0
    assert "joint_tracking" not in summary["checks"]
    assert context.arm.get_status().phase == "CLOSED"


def test_pair_phase_feedback_excludes_unattributable_feedback() -> None:
    """相位配对：早于本相首条发布的反馈计为不可归因并排除，不再判 stale（M3）。

    相位起点之前的反馈无法归因到本相任何目标：它既不能算“过时乱序”（那会
    把真实异步发布误判为证据缺陷），也不能静默丢弃，因此单独计数为
    ``unattributed``，不计入 ``stale``。
    """
    from src.real.r1d.diagnostics.evaluation import _pair_phase_feedback

    publishes = [
        {
            "success": True,
            "published_at": 10.0,
            "q_sdk": np.zeros(7, dtype=np.float64),
        }
    ]
    samples = [
        {"received_at": 9.5, "q": np.zeros(7, dtype=np.float64), "error": None},
        {"received_at": 10.2, "q": np.zeros(7, dtype=np.float64), "error": None},
    ]
    pairs, stale, uncovered, unattributed = _pair_phase_feedback(
        publishes,
        samples,
        phase_start_s=9.0,
        phase_end_s=11.0,
        sample_horizon_s=0.04,
        signs=np.ones(7, dtype=np.float64),
        offsets=np.zeros(7, dtype=np.float64),
    )
    assert len(pairs) == 1
    assert stale == 0
    assert uncovered == 0
    assert unattributed == 1


def test_pair_phase_feedback_counts_post_publish_out_of_order_as_stale() -> None:
    """相位配对：本相发布之后仍倒序到达的反馈才计为 stale 并硬 gate（M3）。"""
    from src.real.r1d.diagnostics.evaluation import _pair_phase_feedback

    publishes = [
        {"success": True, "published_at": 10.0, "q_sdk": np.zeros(7, dtype=np.float64)},
        {"success": True, "published_at": 10.5, "q_sdk": np.zeros(7, dtype=np.float64)},
    ]
    samples = [
        {"received_at": 10.2, "q": np.zeros(7, dtype=np.float64), "error": None},
        # 10.1 < 10.2：本相已有配对之后又出现更早的反馈 → 乱序
        {"received_at": 10.1, "q": np.zeros(7, dtype=np.float64), "error": None},
    ]
    _pairs, stale, _uncovered, unattributed = _pair_phase_feedback(
        publishes,
        samples,
        phase_start_s=9.0,
        phase_end_s=11.0,
        sample_horizon_s=0.04,
        signs=np.ones(7, dtype=np.float64),
        offsets=np.zeros(7, dtype=np.float64),
    )
    assert stale == 1
    assert unattributed == 0


# ---------------------------------------------------------------------------
# 右臂映射（禁止硬编码右臂槽位）：用与左臂不对称的槽位/手性/offset 验证
# ---------------------------------------------------------------------------

_RIGHT_PROFILE_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_right.yaml"
_RIGHT_JOINT_NAMES = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
# 右臂槽位 0..6（与左臂 15..21 不对称）、手性/offset 也与左臂不同。
_RIGHT_SLOTS = tuple(range(7))
_RIGHT_SIGNS = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
_RIGHT_OFFSETS = (0.0, -0.02, 0.04, -0.06, 0.08, -0.10, 0.0)


def _right_model_to_slot(model: np.ndarray) -> np.ndarray:
    """模型序 7 关节 → 右臂 SDK 槽位值（仅测试用途，参数来自下方硬件配置）。"""
    return (
        np.asarray(model, dtype=np.float64) * np.asarray(_RIGHT_SIGNS, dtype=np.float64)
        + np.asarray(_RIGHT_OFFSETS, dtype=np.float64)
    )


def _hw_dict_right(*, motion: bool) -> dict[str, Any]:
    """构造右臂 hardware 配置字典（测试专用有限参数，非实机参数）。"""
    slots = {name: _RIGHT_SLOTS[index] for index, name in enumerate(_RIGHT_JOINT_NAMES)}
    data: dict[str, Any] = {
        "schema_version": 1,
        "robot_id": "unitree_r1d",
        "side": "right",
        "communication": {
            "dds_domain": 0,
            "network_interface": "eth-test",
            "lowcmd_topic": "rt/lowcmd",
            "lowstate_topic": "rt/lowstate",
        },
        "layout": {"layout_verified": motion, "joint_slots": slots},
        "calibration": {"verified": motion},
        "limits": {"verified": motion},
        "timing": {
            "control_period_s": _PERIOD,
            "state_timeout_s": _TIMEOUT,
            "diagnostic_duration_s": 5.0,
        },
    }
    if motion:
        data["calibration"]["joint_signs"] = {
            name: int(sign) for name, sign in zip(_RIGHT_JOINT_NAMES, _RIGHT_SIGNS)
        }
        data["calibration"]["joint_offsets_rad"] = {
            name: offset for name, offset in zip(_RIGHT_JOINT_NAMES, _RIGHT_OFFSETS)
        }
        data["limits"].update(
            {
                "q_lower_rad": {name: -_TEST_Q_BOUND for name in _RIGHT_JOINT_NAMES},
                "q_upper_rad": {name: _TEST_Q_BOUND for name in _RIGHT_JOINT_NAMES},
                "dq_limit_rad_s": {
                    name: limit for name, limit in zip(_RIGHT_JOINT_NAMES, _TEST_DQ_LIMIT)
                },
                "tau_limit_nm": {name: _TEST_TAU_LIMIT for name in _RIGHT_JOINT_NAMES},
                "kp_nm_per_rad": {
                    name: kp for name, kp in zip(_RIGHT_JOINT_NAMES, _TEST_KP)
                },
                "kd_nms_per_rad": {
                    name: kd for name, kd in zip(_RIGHT_JOINT_NAMES, _TEST_KD)
                },
            }
        )
    return data


def _slot_policies_right() -> dict[int, R1DSlotHold]:
    """覆盖右臂 7 个目标槽位之外的 28 个槽位（activate 停止能力预检要求）。"""
    target = set(_RIGHT_SLOTS)
    return {slot: _explicit_hold(slot) for slot in range(35) if slot not in target}


class _RightPlant(_Plant):
    """右臂被控对象替身：在 0..6 槽位上响应命令（左臂替身固定在 15..21）。"""

    def __init__(
        self, *, mode: str = "track", initial_model: np.ndarray | None = None
    ) -> None:
        super().__init__(mode=mode, initial_model=initial_model)
        initial = (
            _ANCHOR_MODEL
            if initial_model is None
            else np.asarray(initial_model, dtype=np.float64)
        )
        self.q_sdk = np.zeros(35, dtype=np.float64)
        self.q_sdk[list(_RIGHT_SLOTS)] = _right_model_to_slot(initial)
        self._anchor_sdk = self.q_sdk[list(_RIGHT_SLOTS)].copy()
        self._previous_slots = self.q_sdk[list(_RIGHT_SLOTS)].copy()

    def apply_command(self, command: Any) -> None:
        """按右臂槽位消费一帧命令（保持“跟踪=回读目标”语义）。"""
        self.q_sdk[list(_RIGHT_SLOTS)] = np.array(
            [float(command.q[slot]) for slot in _RIGHT_SLOTS], dtype=np.float64
        )

    def snapshot(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """返回右臂 35 槽 q/dq（dq 由槽位差分得到）。"""
        q = self.q_sdk.copy()
        dt = 0.001 if self._last_time is None else max(1e-6, float(now) - self._last_time)
        dq = np.zeros(35, dtype=np.float64)
        slots = list(_RIGHT_SLOTS)
        dq[slots] = (q[slots] - self._previous_slots) / dt
        self._previous_slots = q[slots].copy()
        self._last_time = float(now)
        return q, dq


def test_right_arm_joint_tracking_uses_profile_slots_signs_offsets(
    tmp_path: Path,
) -> None:
    """右臂：槽位/手性/offset 全部来自 profile 事实，不用左臂常量。"""
    clock = FakeClock()
    plant = _RightPlant()
    transport = _PlantTransport(clock, plant)
    hardware_path = tmp_path / "hw_right.yaml"
    hardware_path.write_text(
        yaml.safe_dump(_hw_dict_right(motion=True), allow_unicode=True),
        encoding="utf-8",
    )
    hardware = load_r1d_hardware_config(hardware_path)
    profile = load_robot_profile(_RIGHT_PROFILE_PATH)
    arm = build_r1d_arm(
        profile,
        hardware,
        acquire_timeout_s=_ACQUIRE_TIMEOUT,
        transport=transport,
        clock=clock,
        slot_policies=_slot_policies_right(),
        stop_confirm_dq_threshold=_STOP_DQ_THRESHOLD,
    )
    config = _single_joint_config(
        _Context(arm, transport, hardware, profile, hardware_path, clock),
        side="right",
        joint_names=_RIGHT_JOINT_NAMES,
    )
    output_dir = tmp_path / "attempt-right-single"
    done = threading.Event()
    thread = _pump(clock, transport, done)
    try:
        summary = run_r1d_acceptance(
            arm,
            config,
            output_dir,
            clock=clock,
        )
    finally:
        done.set()
        thread.join(timeout=3.0)

    assert summary["verdict"] == "pass", summary["reasons"]
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["selected_joints"] == [_RIGHT_JOINT_NAMES[1]]
    targets = _read_send_targets(output_dir)
    anchor = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
    delta = np.asarray(_SINGLE_JOINT_DELTAS, dtype=np.float64)
    assert targets[-1, 1] == pytest.approx(anchor[1] + delta[1], abs=1e-9)
    assert np.max(np.abs(targets[:, 0] - anchor[0])) <= 1e-12
    payload_q = _read_payload_q(output_dir)
    assert payload_q.shape[1] == 35
    # 右臂映射：槽位 0..6 上出现的是 signs*q+offsets；左臂槽位 15..21 全零。
    right_slot = _RIGHT_SLOTS[1]
    recovered = (
        payload_q[:, right_slot] - _RIGHT_OFFSETS[1]
    ) * _RIGHT_SIGNS[1]
    assert recovered[0] == pytest.approx(anchor[1], abs=0.01 * abs(delta[1]))
    assert recovered[-1] == pytest.approx(anchor[1] + delta[1], abs=1e-9)
    assert np.all(np.diff(recovered) <= 1e-12)
    assert np.all(payload_q[:, list(_LEFT_SLOTS)] == 0.0)
    non_right = [slot for slot in range(35) if slot not in _RIGHT_SLOTS]
    assert np.all(payload_q[:, non_right] == 0.0)
    assert arm.get_status().phase == "CLOSED"


# ---------------------------------------------------------------------------
# 纯函数回归：旧用例 checks 键集合不变；joint_tracking 仅新用例 append-only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["read_only", "hold", "point_to_point", "stop"])
def test_legacy_acceptance_checks_keys_unchanged(case: str) -> None:
    """既有四用例的 checks 键集合/顺序与判定结果不得因 S6 追加而变化。"""
    motion = case != "read_only"
    view = _FakeConfigView(
        case=case,
        motion_mode="hold" if motion else None,
        target_rad=(0.0,) * 7 if motion else None,
        deltas_rad=(0.0,) * 7 if case == "point_to_point" else None,
        position_reached_rad=0.02 if case in ("hold", "point_to_point") else None,
        stop_confirm_dq_rad_s=0.05 if motion else None,
        stop_latency_limit_s=0.2 if motion else None,
        publish_deadline_s=0.004 if motion else None,
    )
    records = _acceptance_records(
        case=case,
        events=_motion_events() if motion else _base_events(),
        samples=_five_samples(),
        stop_info=None if case == "read_only" else _stop_info(),
    )
    baseline = evaluate_acceptance(records, view)
    # 旧用例即使误传 joint_tracking 也不得改变 checks 结构（append-only 只限新用例）。
    again = evaluate_acceptance(
        records, view, joint_tracking={"unexpected": True}
    )

    expected_keys = [
        "case",
        "side",
        "thresholds",
        "sdk_evidence",
        "sample_coverage",
        "position_reached",
        "stop_confirmation",
    ]
    assert list(baseline.checks) == expected_keys
    assert list(again.checks) == expected_keys
    assert baseline.verdict == again.verdict
    assert baseline.reasons == again.reasons
    assert baseline.tracking_metrics == again.tracking_metrics
    assert baseline.stop_metrics == again.stop_metrics
    assert "joint_tracking" not in baseline.checks


def test_new_cases_append_joint_tracking_checks_last() -> None:
    """单/多关节用例才在 checks 末尾追加 joint_tracking（不新增根键）。"""
    view = _FakeConfigView(
        case="single_joint",
        motion_mode="point_to_point",
        target_rad=(0.0,) * 7,
        deltas_rad=(0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0),
        tracking_error_limit_rad=0.05,
        stop_confirm_dq_rad_s=0.05,
        stop_latency_limit_s=0.2,
        publish_deadline_s=0.004,
    )
    records = _acceptance_records(
        case="single_joint",
        events=_motion_events(),
        samples=_five_samples(),
        stop_info=_stop_info(),
    )
    evidence = {"execution_mode": "single", "phases": []}
    evaluation = evaluate_acceptance(records, view, joint_tracking=evidence)
    assert list(evaluation.checks)[-1] == "joint_tracking"
    assert evaluation.checks["joint_tracking"] == evidence
    # 不传时保持 S5 结构（即使用例名是新的）。
    without = evaluate_acceptance(records, view)
    assert "joint_tracking" not in without.checks


# ---------------------------------------------------------------------------
# 独立对抗审查修复回归（M1–M6 / m2 / m3 / m6）
# ---------------------------------------------------------------------------


def test_m1_new_case_verdict_only_from_joint_tracking(tmp_path: Path) -> None:
    """M1：single/multi_joint 的 verdict 只由 checks.joint_tracking 决定。

    旧 `_acceptance_tracking_reasons` 会按“发布周期（2 ms）远密于采样周期
    （20 ms）”的错配口径算出结构性放大的 RMS；同一批完美跟踪数据在
    tracking_error_limit_rad=0.005 下会被旧 gate 判 fail。修复后该旧口径只
    保留为 ``tracking_metrics`` 参考字段，不再产生失败原因。
    """
    summary, context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _multi_joint_config(
            ctx, tracking_error_limit_rad=0.005
        ),
        attempt_name="m1-legacy-gate",
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    assert summary["reasons"] == []
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["all_phases_passed"] is True
    assert all(phase["passed"] is True for phase in tracking["phases"])
    # 旧口径字段仍在且数值未变（证明不是靠改小旧口径通过的），但其超阈值
    # 不再 gate 新用例。
    legacy = summary["tracking_metrics"]
    assert legacy is not None
    legacy_rms = [row["rms_rad"] for row in legacy["per_joint"]]
    assert legacy_rms[1] == pytest.approx(0.04139692040059071, abs=1e-12)
    assert legacy_rms[3] == pytest.approx(0.02572038999584692, abs=1e-12)
    assert legacy_rms[1] > 0.005
    assert legacy_rms[3] > 0.005
    assert not any("跟踪误差超限" in reason for reason in summary["reasons"])
    assert context.arm.get_status().phase == "CLOSED"


def test_m2_phase_boundary_frame_never_sends_unjudged_increment(
    tmp_path: Path,
) -> None:
    """M2：相位边界帧先判定再发送，绝不把未判通过关节的增量写进目标。

    复现审查参数：multi sequential、deltas=(0,-0.006,0,0.006,0,0,0)、
    duration_s=0.005、sample_period_s=0.002、limit=0.001、冻结 left 槽 1。
    total_duration=0.01 s / 0.002 s = 5 帧，相位边界落在不可整除的第 3 帧；
    旧实现会先给 left_elbow_joint 发出 9.55% 的幻影增量再声称“未发送其目标”。
    """
    deltas = (0.0, -0.006, 0.0, 0.006, 0.0, 0.0, 0.0)
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _multi_joint_config(
            ctx,
            deltas=deltas,
            duration_s=0.005,
            sample_period_s=0.002,
            tracking_error_limit_rad=0.001,
            mode="sequential",
        ),
        plant=_FrozenJointPlant(frozen_slot=_LEFT_SLOTS[1]),
        attempt_name="m2-boundary",
    )

    assert summary["verdict"] == "fail"
    reason_text = "；".join(summary["reasons"])
    assert "序列中止" in reason_text
    assert "未发送其目标" in reason_text
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["not_executed_joints"] == [_LEFT_JOINT_NAMES[3]]

    targets = _read_send_targets(output_dir)
    anchor = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
    # 边界帧不发送：首相关口只允许发 2 帧（step 0/1）。
    assert targets.shape[0] == 2
    # 未判通过关节的目标恒等于 anchor（误差 ≤1e-12，无幻影增量）。
    assert np.max(np.abs(targets[:, 3] - anchor[3])) <= 1e-12
    # 已判相位关节的跟踪误差只来自被冻结槽位本身，不来自幻影目标。
    assert np.max(np.abs(targets[:, 3] - anchor[3])) == 0.0
    assert context.arm.get_status().phase == "CLOSED"


def test_m3_async_feedback_delay_still_passes_with_frame_received_at(
    tmp_path: Path,
) -> None:
    """M3：真实异步发布下完美跟踪仍 pass，样本 received_at 用帧接收时刻。

    fake 反馈泵给每帧一个固定 4 ms 投递延迟，使相位起点附近的反馈早于该帧
    的 publish 记录。旧实现把“读取完成时刻”当反馈时刻，于是这些反馈被判
    stale 而硬 gate 失败；修复后它们被记为“不可归因”并排除，stale 只统计
    本相发布之后的倒序反馈。
    """
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_single_joint_config,
        feedback_delay_s=0.004,
        attempt_name="m3-delay",
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    project = summary["evidence"]["project_side"]
    assert project["frame_aligned"] is True
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["all_phases_passed"] is True
    phase = tracking["phases"][0]
    assert phase["stale_feedback"] == 0
    assert phase["paired_samples"] >= 1

    # 样本时刻来自帧本身：received_at 可早于读取完成时刻 t（同一帧原子取得）。
    rows = list(
        csv.DictReader(
            (output_dir / "diagnostic_samples.csv").open(encoding="utf-8")
        )
    )
    model_rows = [row for row in rows if row["received_at"] and row["q_model_0"]]
    assert model_rows
    assert any(float(row["received_at"]) < float(row["t"]) for row in model_rows)
    assert context.arm.get_status().phase == "CLOSED"


def test_m4_shared_clock_flag_is_computed_not_hardcoded(tmp_path: Path) -> None:
    """M4：shared_clock 按“采样时钟与传输层时钟是否同源”计算（正/负）。"""
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(tmp_path, transport=transport, clock=clock)

    # 正例：驱动/传输层与验收采样共用同一 clock 实例。
    assert _acceptance_module._resolve_shared_clock(clock, context.arm) is True
    # 负例：显式注入另一个时钟函数 → 跨时基，不得谎称共享。
    assert (
        _acceptance_module._resolve_shared_clock(lambda: 123.0, context.arm)
        is False
    )


def test_m4_full_state_available_flag_is_computed(tmp_path: Path) -> None:
    """M4：full_state_available 只在真的读到完整 35 槽帧时为 True（正/负）。"""
    raw = _raw_frame_row(t=1.0)
    model = _sample_row(1.0)
    assert _acceptance_module._resolve_full_state_available([raw, model]) is True
    assert _acceptance_module._resolve_full_state_available([model]) is False
    assert _acceptance_module._resolve_full_state_available([]) is False


def test_m4_frame_aligned_flag_is_computed() -> None:
    """M4：frame_aligned 按“样本与时间戳同帧”计算（正/负）。"""
    aligned = _sample_row(1.0)
    unaligned = dict(aligned)
    unaligned["received_at"] = None
    assert _acceptance_module._resolve_frame_aligned([aligned]) is True
    assert _acceptance_module._resolve_frame_aligned([unaligned]) is False
    assert _acceptance_module._resolve_frame_aligned([]) is False


def test_m4_read_only_flags_are_factual(tmp_path: Path) -> None:
    """M4：只读用例读到完整 35 槽帧 → full_state_available 必须为 True。"""
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(tmp_path, transport=transport, clock=clock)
    config = _read_only_config(context)
    output_dir = tmp_path / "m4-read-only"

    summary = run_r1d_acceptance(
        context.arm,
        config,
        output_dir,
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    project = summary["evidence"]["project_side"]
    assert project["shared_clock"] is True
    assert project["full_state_available"] is True
    assert project["frame_aligned"] is True


def test_m4_motion_flags_are_factual(tmp_path: Path) -> None:
    """M4：运动用例同样记录同帧 35 槽原始反馈 → full_state_available 为 True。

    R1D-R03 之后运动/停止采样点与只读一致地写入同帧原始反馈（不再只写模型序
    q/dq 而把 full_q/full_dq 留空），因此只要传输层交付了完整帧，该标记就必须
    为 True；标记语义仍是“本轮是否记录到全 35 槽原始反馈”，不是“是否为只读用例”。
    """
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_single_joint_config, attempt_name="m4-motion"
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    project = summary["evidence"]["project_side"]
    assert project["shared_clock"] is True
    assert project["full_state_available"] is True
    assert project["frame_aligned"] is True


def test_m5_worktree_dirty_probe_is_factual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M5：code_dirty 按 `git status --porcelain` 计算（脏/净/失败三态）。"""
    dirty, error = _acceptance_module._git_worktree_dirty()
    assert error is None
    # 断言与仓库事实一致（干净/脏都合法，但不得与 git status 相反）；
    # 这样提交前（脏）与提交后（净）运行都成立，避免把“本批未提交”写成永久期望。
    import subprocess

    actual = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dirty is bool(actual.stdout.strip())

    class _Completed:
        def __init__(self, returncode: int, stdout: bytes, stderr: bytes) -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def _clean(*_args: Any, **_kwargs: Any) -> Any:
        return _Completed(0, b"", b"")

    monkeypatch.setattr(_acceptance_module.subprocess, "run", _clean)
    assert _acceptance_module._git_worktree_dirty() == (False, None)

    def _failing(*_args: Any, **_kwargs: Any) -> Any:
        return _Completed(128, b"", b"not a git repository")

    monkeypatch.setattr(_acceptance_module.subprocess, "run", _failing)
    dirty_unknown, error_text = _acceptance_module._git_worktree_dirty()
    assert dirty_unknown is None
    assert error_text is not None and "git status 返回码 128" in error_text


def test_m5_installed_versions_are_probed_not_hardcoded() -> None:
    """M5：安装版本按实际包探测；本机未安装时必须是 None，不得写死常量。"""
    assert (
        _acceptance_module._installed_distribution_version(
            "definitely-not-installed-distribution-xyz"
        )
        is None
    )
    current = _acceptance_module._installed_distribution_version("numpy")
    assert isinstance(current, str) and current


def test_m5_evidence_kind_three_states() -> None:
    """M5：evidence_kind 三态（real_sdk / fake / unknown）判定且不 import SDK。"""
    class _Declared:
        def __init__(self, kind: str) -> None:
            self.evidence_kind = kind

    assert _acceptance_module._resolve_evidence_kind(_FakeTransport()) == "fake"
    assert _acceptance_module._resolve_evidence_kind(_Declared("real_sdk")) == (
        "real_sdk"
    )
    assert _acceptance_module._resolve_evidence_kind(_Declared("fake")) == "fake"
    assert _acceptance_module._resolve_evidence_kind(None) == "unknown"
    assert (
        _acceptance_module._resolve_evidence_kind(_Declared("something-else"))
        == "unknown"
    )


def test_m5_provenance_records_dirty_and_environment(tmp_path: Path) -> None:
    """M5：summary.provenance 如实写出 dirty/环境/安装版本/证据来源类别。"""
    import platform

    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(tmp_path, transport=transport, clock=clock)
    config = _read_only_config(context)
    output_dir = tmp_path / "m5-provenance"

    summary = run_r1d_acceptance(
        context.arm,
        config,
        output_dir,
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )

    provenance = summary["provenance"]
    assert provenance["sdk_identity_expected"] == R1D_ACCEPTANCE_SDK_IDENTITY
    assert provenance["sdk_version"] == R1D_ACCEPTANCE_SDK_IDENTITY
    assert provenance["python_version"] == platform.python_version()
    assert isinstance(provenance["platform_name"], str)
    assert provenance["platform_name"]
    assert provenance["evidence_kind"] == "fake"
    # code_dirty 必须是布尔事实，并与当前仓库 `git status --porcelain` 一致。
    import subprocess

    actual = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert isinstance(provenance["code_dirty"], bool)
    assert provenance["code_dirty"] is bool(actual.stdout.strip())
    assert provenance["code_dirty_error"] is None
    installed = provenance["installed_sdk_version"]
    assert installed is None or isinstance(installed, str)
    cyclonedds = provenance["cyclonedds_version"]
    assert cyclonedds is None or isinstance(cyclonedds, str)
    # 追加字段不破坏既有键。
    for key in ("code_sha", "code_sha_error", "schema_version", "sdk_observation"):
        assert key in provenance


def test_m6_artifact_reevaluation_matches_summary(tmp_path: Path) -> None:
    """M6：纯证据重评估（hold/single/multi）与在线 summary 逐字段一致。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    cases: list[tuple[str, Any]] = [
        ("hold", _hold_config),
        ("single", _single_joint_config),
        (
            "multi",
            lambda ctx: _multi_joint_config(ctx, mode="sequential"),
        ),
    ]
    for name, factory in cases:
        summary, _context, _transport, output_dir = _run_motion_acceptance(
            tmp_path, config_factory=factory, attempt_name=f"m6-{name}"
        )
        assert summary["verdict"] == "pass", summary["reasons"]
        result = evaluate_acceptance_artifacts(output_dir)
        assert result["unverifiable"] is False, result["differences"]
        assert result["matches_summary"] is True, result["differences"]
        assert result["verdict"] == summary["verdict"]
        assert result["reasons"] == summary["reasons"]
        assert result["checks"] == summary["checks"]


def test_m6_artifact_reevaluation_matches_failed_joint_attempt(
    tmp_path: Path,
) -> None:
    """M6：失败（序列中止）attempt 的执行期原因可剥离，重算仍与 summary 一致。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _multi_joint_config(
            ctx,
            deltas=(0.0, -0.006, 0.0, 0.006, 0.0, 0.0, 0.0),
            duration_s=0.005,
            sample_period_s=0.002,
            tracking_error_limit_rad=0.001,
            mode="sequential",
        ),
        plant=_FrozenJointPlant(frozen_slot=_LEFT_SLOTS[1]),
        attempt_name="m6-failed",
    )
    assert summary["verdict"] == "fail"
    result = evaluate_acceptance_artifacts(output_dir)
    assert result["unverifiable"] is False, result["differences"]
    assert result["matches_summary"] is True, result["differences"]
    assert result["verdict"] == "fail"


def test_m6_artifact_reevaluation_detects_tampered_samples(
    tmp_path: Path,
) -> None:
    """M6：改动一行 CSV 后重评估 verdict 变化（证明是真重算而非复制结论）。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_hold_config, attempt_name="m6-tamper"
    )
    assert summary["verdict"] == "pass"
    samples_path = output_dir / "diagnostic_samples.csv"
    rows = list(csv.DictReader(samples_path.open(encoding="utf-8")))
    q_fields = [name for name in rows[0] if name.startswith("q_model_")]
    assert q_fields
    rows[-1][q_fields[1]] = str(float(rows[-1][q_fields[1]]) + 0.5)
    with samples_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = evaluate_acceptance_artifacts(output_dir)
    assert result["unverifiable"] is False
    assert result["verdict"] == "fail"
    assert result["matches_summary"] is False
    assert any("verdict 不一致" in item for item in result["differences"])
    assert any("到位检查失败" in reason for reason in result["reasons"])


def test_m6_artifact_reevaluation_unverifiable_without_raw_artifacts(
    tmp_path: Path,
) -> None:
    """M6：缺少原始产物时显式 unverifiable，不得伪造 pass/fail。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_hold_config, attempt_name="m6-missing"
    )
    assert summary["verdict"] == "pass"
    (output_dir / "diagnostic_samples.csv").unlink()
    result = evaluate_acceptance_artifacts(output_dir)
    assert result["verdict"] == "unverifiable"
    assert result["unverifiable"] is True
    assert result["matches_summary"] is False

    assert evaluate_acceptance_artifacts(tmp_path / "no-such-dir")["verdict"] == (
        "unverifiable"
    )
    empty = tmp_path / "empty-attempt"
    empty.mkdir()
    assert evaluate_acceptance_artifacts(empty)["verdict"] == "unverifiable"


@pytest.mark.parametrize(
    "field, value",
    [
        ("position_reached_rad", float("nan")),
        ("position_reached_rad", float("inf")),
        ("position_reached_rad", -0.01),
        ("tracking_error_limit_rad", float("nan")),
        ("stop_confirm_dq_rad_s", float("-inf")),
        ("publish_deadline_s", 0.0),
    ],
)
def test_m3_config_rejects_invalid_thresholds(
    tmp_path: Path, field: str, value: float
) -> None:
    """m3：阈值 NaN/Inf/非正必须走正常构造路径抛 ValueError。"""
    context = _make_context(tmp_path, motion=False)
    with pytest.raises(ValueError):
        _hold_config(context, **{field: value})


def test_m3_preflight_rejects_missing_driver_capabilities(
    tmp_path: Path,
) -> None:
    """m3：缺少 slow_stop/get_arm_state 能力时关节跟踪预检必须拒绝。"""
    context = _make_context(tmp_path, motion=True)
    config = _single_joint_config(context)
    indices = config.selected_joint_indices()
    phases = _acceptance_module._joint_ramp_phases(config, indices, "single")
    evidence = _acceptance_module._CaseEvidence(
        samples=[], sends=[], publishes=[], status_events=[], reasons=[]
    )

    class _PartialArm:
        """只有 activate/send_joint_command/get_status 的残缺驱动。"""

        def activate(self) -> None:
            return None

        def send_joint_command(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def get_status(self) -> Any:
            return None

    completed = _acceptance_module._preflight_joint_tracking(
        config, evidence, _PartialArm(), phases, "single"
    )
    assert completed is False
    reason_text = "；".join(evidence.reasons)
    assert "关节跟踪预检失败" in reason_text
    assert "驱动缺少 slow_stop" in reason_text
    assert "驱动缺少 get_arm_state" in reason_text


def test_m3_legacy_tracking_metrics_schema_and_values_snapshot() -> None:
    """m3：旧 tracking_metrics 键 schema 与固定数值快照（防旧口径静默改动）。"""
    from src.real.r1d.diagnostics import evaluation as _evaluation

    publishes = [_publish_row(1.0), _publish_row(2.0)]
    samples = [
        _sample_row(1.0, q=np.full(7, 0.01)),
        _sample_row(1.5, q=np.full(7, 0.02)),
        _sample_row(2.5, q=np.full(7, 0.03)),
    ]
    records = _acceptance_records(
        case="point_to_point", samples=samples, publishes=publishes
    )
    view = _FakeConfigView(
        case="point_to_point",
        motion_mode="point_to_point",
        joint_signs=tuple([1.0] * 7),
        joint_offsets_rad=tuple([0.0] * 7),
    )
    metrics = _evaluation._acceptance_tracking_metrics(records, view)
    assert metrics is not None
    assert set(metrics) == {
        "per_joint",
        "n_matched",
        "unavailable",
        "unavailable_reason",
        "no_match_publishes",
        "alignment_rule",
    }
    assert metrics["n_matched"] == 2
    assert metrics["no_match_publishes"] == 0
    assert metrics["unavailable"] is False
    assert isinstance(metrics["alignment_rule"], str)
    assert len(metrics["per_joint"]) == 7
    expected_rms = float(np.sqrt((0.02**2 + 0.03**2) / 2.0))
    for row in metrics["per_joint"]:
        assert set(row) == {"rms_rad", "max_rad"}
        assert row["rms_rad"] == pytest.approx(expected_rms, abs=1e-12)
        assert row["max_rad"] == pytest.approx(0.03, abs=1e-12)


# ---------------------------------------------------------------------------
# GLM-005：case→motion_mode 校准 + single_joint 连续正弦（wave）
# ---------------------------------------------------------------------------

# 连续正弦用例的测试专用参数（非实机标定）：幅值不超过冻结增量上界，
# 时长内至少一个完整周期，采样能覆盖正弦峰值。
_WAVE_AMPLITUDE = 0.03
_WAVE_FREQUENCY = 10.0
_WAVE_DELTAS = (0.0, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0)


def _wave_config(
    context: _Context,
    *,
    joint_sequence_mode: str | None = None,
    **overrides: Any,
) -> R1DAcceptanceConfig:
    """构造 single_joint 连续正弦验收配置（测试专用；wave）。"""
    values: dict[str, Any] = {
        "case": "single_joint",
        "motion_mode": "wave",
        "deltas_rad": _WAVE_DELTAS,
        "amplitude_rad": _WAVE_AMPLITUDE,
        "frequency_hz": _WAVE_FREQUENCY,
        "duration_s": _DURATION,
        "sample_period_s": _SAMPLE_PERIOD,
    }
    values.update(_TEST_THRESHOLDS)
    values.update(overrides)
    template = _template(**values)
    return build_r1d_acceptance_config(
        template,
        hardware=context.hardware,
        profile=context.profile,
        source_hardware_config_path=context.hardware_path,
        joint_sequence_mode=joint_sequence_mode,
    )


def test_case_motion_mode_is_calibrated(tmp_path: Path) -> None:
    """用例与执行方式必须显式绑定：批准能力之外的组合在构造期拒绝。"""
    context = _make_context(tmp_path, motion=True)
    # stop 只允许 hold：wave 属未批准组合（不得静默按 hold 执行）。
    with pytest.raises(ValueError, match="不允许 motion_mode"):
        _stop_config(context, motion_mode="wave", amplitude_rad=0.01, frequency_hz=10.0)
    # point_to_point 只允许 point_to_point 自身。
    with pytest.raises(ValueError, match="不允许 motion_mode"):
        _point_to_point_config(context, motion_mode="wave")
    # multi_joint 只允许 point_to_point（连续正弦仅属单关节能力）。
    with pytest.raises(ValueError, match="不允许 motion_mode"):
        _multi_joint_config(
            context,
            mode="sequential",
            motion_mode="wave",
            amplitude_rad=0.01,
            frequency_hz=10.0,
            deltas_rad=_MULTI_JOINT_DELTAS,
        )
    # single_joint 允许 point_to_point（既有升余弦）与 wave 两种批准方式。
    assert _single_joint_config(context).motion_mode == "point_to_point"
    assert _wave_config(context).motion_mode == "wave"


def test_single_joint_wave_config_requirements(tmp_path: Path) -> None:
    """wave 参数冻结要求：幅值/频率/单关节增量三者缺一不可且受增量上界约束。"""
    context = _make_context(tmp_path, motion=True)
    # target_rad 属点到点语义，wave 不得携带。
    with pytest.raises(ValueError, match="target_rad"):
        _wave_config(
            context,
            target_rad=tuple(float(value) for value in _ANCHOR_MODEL),
        )
    # 幅值超过被选中关节冻结增量绝对值：无法从冻结事实推出运动范围。
    with pytest.raises(ValueError, match="超过被选中关节冻结增量绝对值"):
        _wave_config(context, amplitude_rad=0.2)
    # 时长内不足一个完整周期：无法区分连续跟踪与常量偏移。
    with pytest.raises(ValueError, match="完整周期"):
        _wave_config(context, frequency_hz=5.0)
    # wave 只接受单关节执行语义。
    with pytest.raises(ValueError, match="joint_sequence_mode"):
        _wave_config(context, joint_sequence_mode="sequential")
    # 必须恰一个非零增量（选中集由冻结增量派生）。
    with pytest.raises(ValueError, match="非零"):
        _wave_config(context, deltas_rad=(0.0, 0.05, 0.0, -0.05, 0.0, 0.0, 0.0))


def test_single_joint_wave_template_is_case_bound(tmp_path: Path) -> None:
    """模板加载期同样校验 case↔motion_mode：stop+wave 必须在读入时拒绝。"""
    from src.real.r1d.diagnostics.acceptance_config import (
        load_r1d_acceptance_template,
    )

    template_path = _REPO_ROOT / "configs" / "robots" / "r1d_acceptance_template.yaml"
    base = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    assert isinstance(base, dict)
    # 先确认批准组合可加载：single_joint + wave（参数仍为 null）。
    allowed = dict(base)
    allowed["case"] = "single_joint"
    allowed["motion"] = dict(base["motion"])
    allowed["motion"]["mode"] = "wave"
    allowed_path = tmp_path / "template-allowed.yaml"
    allowed_path.write_text(
        yaml.safe_dump(allowed, allow_unicode=True), encoding="utf-8"
    )
    loaded = load_r1d_acceptance_template(allowed_path)
    assert loaded.case == "single_joint"
    assert loaded.motion_mode == "wave"
    # 未批准组合：stop 只允许 hold，wave 必须在模板加载期拒绝。
    rejected = dict(base)
    rejected["case"] = "stop"
    rejected["motion"] = dict(base["motion"])
    rejected["motion"]["mode"] = "wave"
    rejected_path = tmp_path / "template-rejected.yaml"
    rejected_path.write_text(
        yaml.safe_dump(rejected, allow_unicode=True), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="不允许 motion.mode"):
        load_r1d_acceptance_template(rejected_path)


def test_single_joint_wave_acceptance_tracks_continuous_sine(
    tmp_path: Path,
) -> None:
    """wave：连续正弦只驱动选中关节，未选关节保持锚点，判定记录 sine_continuous。"""
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_wave_config, attempt_name="wave-pass"
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    assert summary["reasons"] == []
    tracking = summary["checks"]["joint_tracking"]
    assert tracking["execution_mode"] == "single"
    assert tracking["waveform"] == "sine_continuous"
    assert tracking["selected_indices"] == [1]
    assert tracking["all_phases_passed"] is True
    phase = tracking["phases"][0]
    assert phase["waveform"] == "sine_continuous"
    assert phase["passed"] is True
    assert phase["first_step_ok"] is True
    assert phase["target_peak_ratio"] >= 0.5
    assert phase["rms_rad"] is not None
    assert phase["rms_rad"] <= _TEST_THRESHOLDS["tracking_error_limit_rad"]
    # 证据边界：相位行携带本次判定实际可见的发布/采样行数（GLM-003）。
    assert isinstance(phase["evidence_publish_rows"], int)
    assert isinstance(phase["evidence_sample_rows"], int)

    targets = _read_send_targets(output_dir)
    anchor = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
    period = float(context.hardware.timing.control_period_s)
    expected = anchor[1] + _WAVE_AMPLITUDE * np.sin(
        2.0 * np.pi * _WAVE_FREQUENCY * period * np.arange(1, targets.shape[0] + 1)
    )
    assert targets[:, 1] == pytest.approx(expected, abs=1e-9)
    unselected = [index for index in range(7) if index != 1]
    assert np.max(np.abs(targets[:, unselected] - anchor[unselected])) <= 1e-12
    first_step_limit = (
        _WAVE_AMPLITUDE * 2.0 * np.pi * _WAVE_FREQUENCY * period * (1.0 + 1e-9)
    )
    assert abs(targets[0, 1] - anchor[1]) <= first_step_limit + 1e-12

    payload_q = _read_payload_q(output_dir)
    other_slots = [slot for slot in range(35) if slot not in _LEFT_SLOTS]
    assert np.all(payload_q[:, other_slots] == 0.0)


def test_single_joint_wave_reevaluation_matches_summary(tmp_path: Path) -> None:
    """wave：纯证据重评估（相位按证据行数切片）与在线 summary 一致。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_wave_config, attempt_name="wave-reeval"
    )
    assert summary["verdict"] == "pass", summary["reasons"]
    result = evaluate_acceptance_artifacts(output_dir)
    assert result["unverifiable"] is False, result["differences"]
    assert result["matches_summary"] is True, result["differences"]
    assert result["checks"]["joint_tracking"]["waveform"] == "sine_continuous"


def test_single_joint_wave_peak_coverage_cannot_pass(tmp_path: Path) -> None:
    """wave：采样相位恰好落在正弦零点（峰值覆盖不足）不得判 pass。"""
    # 500 Hz × 2 ms 控制周期 = 每帧相位推进 2π 整数倍，目标峰值恒为 0。
    context = _make_context(tmp_path, motion=True)
    assert _wave_config(context, frequency_hz=500.0).frequency_hz == 500.0
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _wave_config(ctx, frequency_hz=500.0),
        attempt_name="wave-no-coverage",
    )
    assert summary["verdict"] == "fail"
    tracking = summary["checks"]["joint_tracking"]
    phase = tracking["phases"][0]
    assert phase["target_peak_ratio"] < 0.5
    assert phase["coverage_ok"] is False
    assert any("目标覆盖不足" in reason for reason in summary["reasons"])


def test_single_joint_wave_tracking_error_cannot_pass(tmp_path: Path) -> None:
    """wave：反馈不跟随连续正弦（误差超限）不得判 pass。"""
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda ctx: _wave_config(
            ctx,
            deltas_rad=(0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0),
            amplitude_rad=0.12,
            frequency_hz=3.0,
            duration_s=0.4,
        ),
        plant=_Plant(mode="ignore"),
        attempt_name="wave-track-error",
    )
    assert summary["verdict"] == "fail"
    phase = summary["checks"]["joint_tracking"]["phases"][0]
    assert phase["passed"] is False
    assert phase["rms_rad"] is not None
    assert phase["rms_rad"] > _TEST_THRESHOLDS["tracking_error_limit_rad"]
    assert any("关节跟踪超限" in reason for reason in summary["reasons"])


# ---------------------------------------------------------------------------
# GLM-003：在线/离线证据边界一致性（延迟可见的发布行不得改变已判定证据集）
# ---------------------------------------------------------------------------


def test_phase_evidence_rows_prefers_recorded_counts_over_time_window(
) -> None:
    """证据边界按判定时实际可见行数切片；时间窗只作旧 schema 兼容回退。"""
    from src.real.r1d.diagnostics.reevaluation import _phase_evidence_rows

    rows = [
        {"published_at": "1.0"},
        {"published_at": "2.0"},
        # 判定后才可见的延迟行：发布时间落在时间窗内，但当时不在证据集里。
        {"published_at": "1.5"},
    ]
    sliced = _phase_evidence_rows(
        rows, count=2, time_key="published_at", cutoff_s=3.0, strict=True
    )
    assert len(sliced) == 2
    fallback = _phase_evidence_rows(
        rows, count=None, time_key="published_at", cutoff_s=3.0, strict=True
    )
    assert len(fallback) == 3


def test_glm003_late_visible_publish_does_not_change_reevaluated_verdict(
    tmp_path: Path,
) -> None:
    """受控负例：发布行在判定后才进入最终产物，重评估仍须复现在线证据集。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_single_joint_config, attempt_name="glm003-late"
    )
    assert summary["verdict"] == "pass", summary["reasons"]
    phase = summary["checks"]["joint_tracking"]["phases"][0]
    evaluated_at = float(phase["evaluated_at_s"])
    visible_publishes = int(phase["evidence_publish_rows"])
    assert visible_publishes >= 1

    publish_path = output_dir / "diagnostic_publish_records.csv"
    with publish_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    assert rows
    late = dict(rows[-1])
    # 延迟行：发布时间落在本相位时间窗内（旧“时间窗过滤”会把它算进来），
    # 但只出现在最终采集结果里（判定时不可见）。
    late["seq"] = str(int(rows[-1]["seq"]) + 1)
    late["published_at"] = repr(float(rows[0]["published_at"]))
    assert float(late["published_at"]) < evaluated_at
    rows.append(late)
    with publish_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    result = evaluate_acceptance_artifacts(output_dir)
    assert result["unverifiable"] is False, result["differences"]
    # 证据集按判定时可见行数重建：延迟行不进入该相位证据 → 结论一致。
    assert result["matches_summary"] is True, result["differences"]
    assert result["verdict"] == "pass"
    assert result["checks"] == summary["checks"]


# ---------------------------------------------------------------------------
# GLM-001/GLM-002/I-3/I-4/I-5：审查指出的判定与证据缺口
# ---------------------------------------------------------------------------


def _publish_series(
    times: list[float], *, kind: str = "active"
) -> list[dict[str, Any]]:
    """按给定时刻构造发布记录（判定输入；全部成功）。"""
    rows: list[dict[str, Any]] = []
    for index, published_at in enumerate(times):
        row = _publish_row(published_at)
        row["seq"] = index
        row["kind"] = kind
        rows.append(row)
    return rows


def _motion_config_view(**overrides: Any) -> _FakeConfigView:
    """运动用例判定视图：位姿/跟踪/停止/发布阈值齐全（测试专用）。"""
    values: dict[str, Any] = {
        "case": "hold",
        "motion_mode": "hold",
        "target_rad": tuple(float(value) for value in _ANCHOR_MODEL),
        "position_reached_rad": 0.05,
        "tracking_error_limit_rad": 0.05,
        "stop_confirm_dq_rad_s": 0.05,
        "stop_latency_limit_s": 0.2,
        "publish_deadline_s": 0.004,
        "joint_signs": _TEST_SIGNS,
        "joint_offsets_rad": _TEST_OFFSETS,
    }
    values.update(overrides)
    return _FakeConfigView(**values)


def test_glm001_publish_interval_overrun_fails_acceptance() -> None:
    """GLM-001：发布间隔超期（>1.5×期限）必须使验收判 fail 并给出原因。"""
    view = _motion_config_view()
    regular = evaluate_acceptance(
        _acceptance_records(
            case="hold",
            events=_motion_events(),
            samples=_five_samples(),
            publishes=_publish_series([1.0, 1.002, 1.004, 1.006]),
        ),
        view,
    )
    assert not any("publish 间隔超期" in reason for reason in regular.reasons)

    overrun = evaluate_acceptance(
        _acceptance_records(
            case="hold",
            events=_motion_events(),
            samples=_five_samples(),
            # 0.02 s > 1.5 × 0.004 s：与旧诊断层同口径判超期。
            publishes=_publish_series([1.0, 1.02, 1.04, 1.06]),
        ),
        view,
    )
    assert overrun.verdict == "fail"
    assert any("publish 间隔超期" in reason for reason in overrun.reasons)
    assert any("1.5×期限" in reason for reason in overrun.reasons)
    # 判定指标仍如实保留（不因判决失败而丢证据）。
    assert overrun.publish_metrics is not None
    assert int(overrun.publish_metrics["deadline_overruns"]) >= 1


def test_i3_publish_metrics_only_count_active_publishes() -> None:
    """I-3：发布间隔指标只统计 kind=active，停止发布不得放大间隔。"""
    view = _motion_config_view()
    publishes = _publish_series([1.0, 1.002, 1.004, 1.006])
    publishes.extend(_publish_series([2.0, 3.0], kind="stop"))
    evaluation = evaluate_acceptance(
        _acceptance_records(
            case="hold",
            events=_motion_events(),
            samples=_five_samples(),
            publishes=publishes,
        ),
        view,
    )
    assert not any("publish 间隔超期" in reason for reason in evaluation.reasons)
    assert int(evaluation.publish_metrics["n_intervals"]) == 3


def test_glm002_publish_write_failure_event_fails_acceptance() -> None:
    """GLM-002：SDK 返回 Write=False 的原始事件必须使验收 fail（不因包装改写）。"""
    events = _motion_events()
    failure = dict(_sdk_row(len(events), "publisher_write", "publish", outcome="error"))
    failure["detail"] = {"topic": "rt/lowcmd", "write_result": False}
    failure["error_type"] = "R1DPublishError"
    failure["error_message"] = (
        "lowcmd Write 返回失败（DDS 写入未成功，命令未确认送达）"
    )
    events.append(failure)  # type: ignore[arg-type]
    evaluation = evaluate_acceptance(
        _acceptance_records(
            case="hold",
            events=events,
            samples=_five_samples(),
            publishes=_publish_series([1.0, 1.002, 1.004]),
        ),
        _motion_config_view(),
    )
    assert evaluation.verdict == "fail"
    assert any("SDK 写入失败" in reason for reason in evaluation.reasons)
    # 原始返回事实（write_result=False）必须出现在原因里，不能被包装掩盖。
    assert any("write_result=False" in reason for reason in evaluation.reasons)
    sdk_evidence = evaluation.checks["sdk_evidence"]
    assert sdk_evidence["publisher_write_failures"] == 1


def test_i4_stop_request_failure_does_not_fake_software_confirmation() -> None:
    """I-4：slow_stop 抛异常时不得把该时刻记为软件确认的停止请求时刻。"""
    clock = FakeClock()

    class _StopFailingArm:
        def slow_stop(self) -> None:
            raise RuntimeError("注入 slow_stop 失败（测试用）")

        def get_status(self) -> Any:
            class _Status:
                # FAULT 阶段：评估层按停止未确认判失败，不会伪造降速证据。
                phase = "FAULT"
                fault_reason = "注入失败"
                stop_confirmed = False
                last_publish_at = None

            return _Status()

        def publish_records(self) -> list[Any]:
            return []

    evidence = _acceptance_module._CaseEvidence(
        samples=[],
        sends=[],
        publishes=[],
        status_events=[],
        reasons=[],
    )
    _acceptance_module._request_stop_with_evidence(
        _StopFailingArm(),  # type: ignore[arg-type]
        _motion_config_view(),  # type: ignore[arg-type]
        clock,
        lambda _target: None,
        evidence,
    )
    assert evidence.stop is not None
    assert evidence.stop["software_detected_at_s"] is None
    assert any("停止请求失败" in reason for reason in evidence.reasons)


def test_i5_non_oserror_artifact_write_failure_downgrades_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I-5：写盘抛非 OSError（如 json ValueError）也必须降级 fail 并留摘要。"""
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(tmp_path, transport=transport)
    config = _read_only_config(context)

    def _raise_value_error(*args: Any, **kwargs: Any) -> dict[str, str]:
        raise ValueError("模拟 json 序列化失败（测试用）")

    monkeypatch.setattr(
        _acceptance_module, "write_acceptance_artifacts", _raise_value_error
    )
    summary = run_r1d_acceptance(
        context.arm,
        config,
        tmp_path / "attempt-i5",
        clock=clock,
        wait_until=_FeedWait(clock, transport),
    )
    assert summary["verdict"] == "fail"
    assert any("产物写盘失败" in reason for reason in summary["reasons"])
    assert "ValueError" in str(summary.get("artifact_write_error"))
    # 清理后仍产出摘要（不是抛到调用方、也不是伪造 pass）。
    assert (tmp_path / "attempt-i5" / "r1d_acceptance_summary.json").is_file()


# ---------------------------------------------------------------------------
# R1D-SP02：整条轨迹运动前预检（late-limit 复现：零运动发布即失败）
# ---------------------------------------------------------------------------

_LATE_LIMIT_ANCHOR = np.array(
    [0.1, -1.54, 0.2, -0.2, 0.05, -0.05, 0.0], dtype=np.float64
)
"""late-limit 复现锚点（joint 1 已贴硬件下限；测试专用，非实机姿态）。"""


def _late_limit_config(context: _Context) -> R1DAcceptanceConfig:
    """late-limit 复现配置：锚点贴下限，冻结增量使轨迹末端越过位置下限。"""
    target = tuple(
        float(value)
        for value in _LATE_LIMIT_ANCHOR + np.asarray(_SINGLE_JOINT_DELTAS)
    )
    return _single_joint_config(context, target_rad=target)


def _read_publish_rows(output_dir: Path) -> list[dict[str, str]]:
    """读取发布记录 CSV 行（kind/success 等列）。"""
    with (output_dir / "diagnostic_publish_records.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle))


def _read_raw_npz(output_dir: Path) -> dict[str, np.ndarray]:
    """读取原始产物 NPZ（键 → 数组副本）。"""
    with np.load(output_dir / "diagnostic_raw.npz") as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


class _NonTrivialPlant(_Plant):
    """非平凡被控对象：非目标槽位也带非零反馈（验证整帧原始反馈保真）。"""

    def __init__(
        self,
        *,
        mode: str = "track",
        initial_model: np.ndarray | None = None,
        non_target_value: float = 0.25,
    ) -> None:
        super().__init__(mode=mode, initial_model=initial_model)
        target_slots = set(_LEFT_SLOTS)
        for slot in range(35):
            if slot not in target_slots:
                self.q_sdk[slot] = float(non_target_value)


def test_whole_trajectory_preflight_blocks_late_limit_before_any_send(
    tmp_path: Path,
) -> None:
    """late-limit 复现：整轨迹预检在首次发送前失败 → 0 运动发送/0 运动发布。

    复现证据（codex-review-1/spec-evidence/late-limit）原先为“已接管并成功发布
    14 帧后才在轨迹末端失败”；R1D-SP02 要求这种情况在发送任何运动目标之前被拒绝。
    """
    plant = _Plant(mode="track", initial_model=_LATE_LIMIT_ANCHOR)
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_late_limit_config,
        plant=plant,
        attempt_name="sp02-late-limit",
    )

    assert summary["verdict"] == "fail"
    assert any("整轨迹预检失败" in reason for reason in summary["reasons"])
    assert any("目标位置限位过界" in reason for reason in summary["reasons"])
    # 判定证据：无任何成功运动发布、无任何运动目标发送。
    publishes = _read_publish_rows(output_dir)
    assert [row for row in publishes if row["kind"] == "active"] == []
    assert _read_send_targets(output_dir).shape[0] == 0


# ---------------------------------------------------------------------------
# C2-SP03：真实“未执行运动”的运动前失败必须能由纯证据重评估重建为 fail
# ---------------------------------------------------------------------------

# 独立锚点（**不复用** _LATE_LIMIT_ANCHOR：其 joint 1 = -1.54 贴下限、增量
# 方向相反）。这里 joint 1 = +1.54 贴上限，正增量 +0.05 使整轨迹末端越过
# 上限，从而在整轨迹预检阶段（首次发送前）被拒绝。测试专用有限值。
_C2_SP03_ANCHOR = np.array(
    [0.1, 1.54, 0.2, -0.2, 0.05, -0.05, 0.0], dtype=np.float64
)
_C2_SP03_DELTAS = (0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0)


def _c2_sp03_config(context: _Context) -> R1DAcceptanceConfig:
    """C2-SP03 复现配置：锚点贴上限 + 正增量，整轨迹预检在首次发送前失败。"""
    target = tuple(
        float(value) for value in _C2_SP03_ANCHOR + np.asarray(_C2_SP03_DELTAS)
    )
    return _single_joint_config(
        context, deltas=_C2_SP03_DELTAS, target_rad=target
    )


def _copy_attempt_dir(source: Path, target: Path) -> Path:
    """复制一份 attempt 产物目录（负例篡改用；不改动原产物语义）。"""
    shutil.copytree(source, target)
    return target


def _rewrite_csv_rows(
    path: Path, mutate: Any
) -> None:
    """读入 CSV → 交给 mutate 追加/删除行 → 原位重写（保留表头与既有语义）。"""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    mutate(rows, fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _append_publish_row(attempt_dir: Path, *, kind: str, success: bool) -> None:
    """向发布 CSV 追加一条记录（负例：制造“运动后证据”）。"""
    path = attempt_dir / "diagnostic_publish_records.csv"

    def _mutate(rows: list[dict[str, str]], fields: list[str]) -> None:
        row = {field: "" for field in fields}
        row.update(
            {
                "seq": str(len(rows) + 1),
                "session_id": "1",
                "kind": kind,
                "published_at": "1000.500",
                "mode_machine": str(_MODE_MACHINE),
                "success": "1" if success else "0",
            }
        )
        for index in range(7):
            row[f"q_sdk_{index}"] = "0.0"
        rows.append(row)

    _rewrite_csv_rows(path, _mutate)


def _append_send_row(attempt_dir: Path) -> None:
    """向 send CSV 追加一条记录（负例：制造“运动指令已接受”证据）。"""
    path = attempt_dir / "diagnostic_send_log.csv"

    def _mutate(rows: list[dict[str, str]], fields: list[str]) -> None:
        row = {field: "" for field in fields}
        row.update(
            {
                "step": "0",
                "code": "0",
                "code_name": "ok",
            }
        )
        # 兼容旧/新两代发送记录表头：旧格式只有 accepted_at，新格式要求真实调用时刻。
        if "call_started_at" in fields:
            row["call_started_at"] = "1000.500"
            row["call_returned_at"] = "1000.501"
        else:
            row["accepted_at"] = "1000.500"
        for index in range(7):
            row[f"target_model_{index}"] = "0.0"
        rows.append(row)

    _rewrite_csv_rows(path, _mutate)


def _force_summary_verdict(attempt_dir: Path, verdict: str) -> None:
    """改写 summary 的在线 verdict（负例：不得据“非 fail”摘要重建失败结论）。"""
    path = attempt_dir / "r1d_acceptance_summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["verdict"] = verdict
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_nonexecuted_motion_failure_reevaluates_as_fail(tmp_path: Path) -> None:
    """C2-SP03：真实未执行运动（整轨迹预检失败）可由纯证据重评估重建 fail。

    在线判定：fail、原因含“整轨迹预检失败”、零 active 发布、零 send；
    重评估：必须重建同一 fail（不是 unverifiable），并显式记录 motion_executed=False
    与证据计数；不伪造相位或起点。
    """
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    plant = _Plant(mode="track", initial_model=_C2_SP03_ANCHOR)
    summary, context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_c2_sp03_config,
        plant=plant,
        attempt_name="c2-sp03-preflight-fail",
    )

    # 在线结论：预检在发送任何运动目标前失败。
    assert summary["verdict"] == "fail"
    assert any(
        "整轨迹预检失败" in reason for reason in summary["reasons"]
    ), summary["reasons"]
    assert any("目标位置限位过界" in reason for reason in summary["reasons"])
    assert [row for row in _read_publish_rows(output_dir) if row["kind"] == "active"] == []
    assert _read_send_targets(output_dir).shape[0] == 0
    # 缺少相位证据：checks 中不得出现 joint_tracking（未被伪造）。
    assert "joint_tracking" not in summary["checks"]

    reevaluated = evaluate_acceptance_artifacts(output_dir)
    assert reevaluated["verdict"] == "fail"
    assert reevaluated["unverifiable"] is False, reevaluated["reasons"]
    assert reevaluated["matches_summary"] is True, reevaluated["differences"]
    assert reevaluated["reasons"] == summary["reasons"]
    assert set(reevaluated["checks"]) == set(summary["checks"])
    assert reevaluated["motion_executed"] is False
    evidence = reevaluated["nonexecution_evidence"]
    assert isinstance(evidence, dict)
    assert evidence["send_rows"] == 0
    assert evidence["active_publishes"] == 0
    assert evidence["publisher_write_ok_events"] == evidence["stop_publishes"]
    assert evidence["stop_publishes"] >= 1
    assert context.arm.get_status().phase == "CLOSED"


def test_nonexecuted_motion_reevaluation_rejects_post_motion_evidence(
    tmp_path: Path,
) -> None:
    """C2-SP03 负例：出现运动后证据 / summary 非 fail 时仍必须 unverifiable。

    三种篡改（追加 active 发布、追加 send 行、summary 改成 pass）都不得被
    重建为 fail：缺相位证据且无法证明“未执行运动”时只能如实判 unverifiable。
    """
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    plant = _Plant(mode="track", initial_model=_C2_SP03_ANCHOR)
    _summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_c2_sp03_config,
        plant=plant,
        attempt_name="c2-sp03-source",
    )

    # (1) 追加一条 active 发布行：出现运动指令证据 → 不得重建 fail。
    active_dir = _copy_attempt_dir(output_dir, tmp_path / "c2-sp03-tamper-active")
    _append_publish_row(active_dir, kind="active", success=True)
    active_result = evaluate_acceptance_artifacts(active_dir)
    assert active_result["verdict"] == "unverifiable"
    assert active_result["unverifiable"] is True

    # (2) 追加一条 send 行：运动目标已被接受 → 不得重建 fail。
    send_dir = _copy_attempt_dir(output_dir, tmp_path / "c2-sp03-tamper-send")
    _append_send_row(send_dir)
    send_result = evaluate_acceptance_artifacts(send_dir)
    assert send_result["verdict"] == "unverifiable"
    assert send_result["unverifiable"] is True

    # (3) summary verdict 改成 pass：摘要本身不再声称失败 → 不得重建 fail。
    pass_dir = _copy_attempt_dir(output_dir, tmp_path / "c2-sp03-tamper-pass")
    _force_summary_verdict(pass_dir, "pass")
    pass_result = evaluate_acceptance_artifacts(pass_dir)
    assert pass_result["verdict"] == "unverifiable"
    assert pass_result["unverifiable"] is True


# ---------------------------------------------------------------------------
# C3-SP01：payload 行数不一致不得泄漏 IndexError；“日志丢失”不得声明未执行运动
# ---------------------------------------------------------------------------


def _run_c3_sp01_reverse_attempt(
    tmp_path: Path, *, attempt_name: str = "c3-sp01-reverse"
) -> tuple[dict[str, Any], Path]:
    """跑一次真实的 single_joint 反向跟踪失败尝试（产生完整原始产物）。

    反向被控对象让反馈朝目标反方向运动，因此真实执行了运动且在线判定 fail；
    该产物同时含 35 槽 payload NPZ、发布/发送/事件 CSV 与 joint_tracking 段，
    是 C3-SP01“日志丢失不得当未执行”的源产物。
    """
    plant = _Plant(mode="reverse")
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_single_joint_config,
        plant=plant,
        attempt_name=attempt_name,
    )
    return summary, output_dir


def _truncate_payload_rows(attempt_dir: Path, key: str) -> None:
    """把 ``sdk_publish_payloads.npz`` 中指定数组截掉最后一行后原位重写。"""
    path = attempt_dir / "sdk_publish_payloads.npz"
    with np.load(path) as data:
        arrays = {name: np.array(data[name], copy=True) for name in data.files}
    arrays[key] = arrays[key][:-1]
    np.savez(path, **arrays)


def _drop_summary_check(attempt_dir: Path, key: str) -> None:
    """从 summary 的 ``checks`` 段删除一个子项后重写（负例：运动日志缺失）。"""
    path = attempt_dir / "r1d_acceptance_summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["checks"].pop(key, None)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _truncate_csv_to_header(path: Path) -> None:
    """把 CSV 截成只有表头（模拟“运动日志丢失”）。"""
    _rewrite_csv_rows(path, lambda rows, _fields: rows.clear())


def test_c3_sp01_reevaluation_rejects_truncated_payload_array(
    tmp_path: Path,
) -> None:
    """C3-SP01：payload_q 比 payload_sequence 少一行时必须 unverifiable。

    旧实现按 ``payload_sequence`` 的行数索引其余数组，``payload_q`` 少一行时
    公开入口会泄漏 ``IndexError: index N is out of bounds ...``。修复后应先做
    首维一致性校验，由 ``_ArtifactError`` 转成 ``verdict="unverifiable"``。
    """
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, output_dir = _run_c3_sp01_reverse_attempt(tmp_path)
    assert summary["verdict"] == "fail", summary["reasons"]
    with np.load(output_dir / "sdk_publish_payloads.npz") as data:
        payload_rows = int(data["payload_sequence"].shape[0])
        assert payload_rows == int(data["payload_q"].shape[0])
    assert payload_rows > 1

    tampered = _copy_attempt_dir(output_dir, tmp_path / "c3-sp01-payload-short")
    _truncate_payload_rows(tampered, "payload_q")

    # 关键：不得抛 IndexError，只能如实判不可验证。
    reevaluated = evaluate_acceptance_artifacts(tampered)
    assert reevaluated["verdict"] == "unverifiable"
    assert reevaluated["unverifiable"] is True
    assert reevaluated.get("motion_executed") is None
    reasons = " ".join(str(reason) for reason in reevaluated["reasons"])
    assert "payload_q" in reasons and "行数不一致" in reasons, reevaluated["reasons"]


def test_c3_sp01_reevaluation_rejects_lost_motion_logs(tmp_path: Path) -> None:
    """C3-SP01：删 joint_tracking 且 send/publish/事件 CSV 截空时不得声明未执行。

    旧实现只看重建后的 CSV（0 行 == 0 行）就判 ``motion_executed=False``，
    把“日志丢失”误当成“没有发生运动”。修复后必须与 summary 自记计数交叉
    核对：summary 记录有 50 次 send/51 条发布/63 条事件，而重建结果为空，
    两者不一致 → 只能 unverifiable。
    """
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, output_dir = _run_c3_sp01_reverse_attempt(
        tmp_path, attempt_name="c3-sp01-logs-source"
    )
    assert summary["verdict"] == "fail", summary["reasons"]
    assert "joint_tracking" in summary["checks"]
    project_side = summary["evidence"]["project_side"]
    sdk_evidence = summary["evidence"]["sdk_events"]
    # 源产物确实记录了运动：有 send、有多次发布、有多条 SDK 事件与 payload。
    assert project_side["send_calls"] > 0
    assert project_side["publish_records"] > 1
    assert sdk_evidence["events_total"] > 0
    assert sdk_evidence["payloads_total"] > 1

    tampered = _copy_attempt_dir(output_dir, tmp_path / "c3-sp01-logs-lost")
    _drop_summary_check(tampered, "joint_tracking")
    for name in (
        "diagnostic_send_log.csv",
        "diagnostic_publish_records.csv",
        "sdk_call_events.csv",
    ):
        _truncate_csv_to_header(tampered / name)

    reevaluated = evaluate_acceptance_artifacts(tampered)
    assert reevaluated["verdict"] == "unverifiable"
    assert reevaluated["unverifiable"] is True
    # 不得声称“明确未执行运动”（false 是不实声明），只能保持 None。
    assert reevaluated.get("motion_executed") is None


def test_c3_sp01_reevaluation_keeps_nonexecuted_preflight_failure(
    tmp_path: Path,
) -> None:
    """C3-SP01 正例：真实整轨迹预检失败仍重建 fail 且证据计数自洽。

    late-limit 风格预检（锚点 joint1=+1.54、增量 +0.05）在首次发送前失败：
    新加的 summary 计数交叉核对必须成立，``motion_executed=False`` 与
    ``nonexecution_evidence`` 保持既有语义。
    """
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    plant = _Plant(mode="track", initial_model=_C2_SP03_ANCHOR)
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_c2_sp03_config,
        plant=plant,
        attempt_name="c3-sp01-preflight",
    )
    assert summary["verdict"] == "fail"
    assert "joint_tracking" not in summary["checks"]

    reevaluated = evaluate_acceptance_artifacts(output_dir)
    assert reevaluated["verdict"] == "fail", reevaluated["reasons"]
    assert reevaluated["matches_summary"] is True, reevaluated["differences"]
    assert reevaluated["unverifiable"] is False
    assert reevaluated["motion_executed"] is False
    evidence = reevaluated["nonexecution_evidence"]
    assert isinstance(evidence, dict)
    assert evidence
    project_side = summary["evidence"]["project_side"]
    sdk_evidence = summary["evidence"]["sdk_events"]
    # 重建计数与 summary 自记计数逐项相等（新交叉核对的可观察结果）。
    assert evidence["sample_rows"] == project_side["samples"]
    assert evidence["send_rows"] == project_side["send_calls"]
    assert evidence["publish_rows"] == project_side["publish_records"]
    assert evidence["payload_rows"] == sdk_evidence["payloads_total"]
    assert evidence["summary_events_total"] == sdk_evidence["events_total"]
    assert (
        evidence["summary_publisher_write_events"]
        == sdk_evidence["events_by_api"]["publisher_write"]
    )


def test_c3_sp01_reevaluation_rejects_tracking_removed_with_intact_logs(
    tmp_path: Path,
) -> None:
    """C3-SP01 负例：只删 joint_tracking 而日志完整时仍必须 unverifiable。

    该产物真实执行过运动（有 send/active 发布证据），删掉阶段证据后不能借
    “未执行运动”通道重建 fail；计数虽一致，但运动指令证据本身即否决。
    """
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    summary, output_dir = _run_c3_sp01_reverse_attempt(
        tmp_path, attempt_name="c3-sp01-tracking-source"
    )
    assert summary["verdict"] == "fail", summary["reasons"]
    assert "joint_tracking" in summary["checks"]

    tampered = _copy_attempt_dir(output_dir, tmp_path / "c3-sp01-tracking-drop")
    _drop_summary_check(tampered, "joint_tracking")

    reevaluated = evaluate_acceptance_artifacts(tampered)
    assert reevaluated["verdict"] == "unverifiable"
    assert reevaluated["unverifiable"] is True
    assert reevaluated.get("motion_executed") is None


def test_whole_trajectory_preflight_is_invoked_before_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """正例：正常配置 pass，且整轨迹预检在驱动前被调用一次（整条序列）。"""
    clock = FakeClock()
    plant = _Plant()
    transport = _PlantTransport(clock, plant)
    context = _make_context(
        tmp_path,
        transport=transport,
        motion=True,
        slot_policies=_slot_policies(),
        clock=clock,
    )
    config = _single_joint_config(context)
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    original = context.arm.preflight_target_sequence

    def _spy(targets: Any, *, start_model_q: Any) -> None:
        calls.append(
            (
                np.array(targets, dtype=np.float64, copy=True),
                np.array(start_model_q, dtype=np.float64, copy=True),
            )
        )
        original(targets, start_model_q=start_model_q)

    monkeypatch.setattr(context.arm, "preflight_target_sequence", _spy)
    output_dir = tmp_path / "sp02-pass"
    done = threading.Event()
    thread = _pump(clock, transport, done)
    try:
        summary = run_r1d_acceptance(
            context.arm, config, output_dir, clock=clock
        )
    finally:
        done.set()
        thread.join(timeout=3.0)

    assert summary["verdict"] == "pass", summary["reasons"]
    assert len(calls) == 1
    targets, start_model_q = calls[0]
    # duration 0.1 s / control period 0.002 s → 50 帧完整序列（含末帧 1.0）。
    assert targets.shape == (50, 7)
    assert np.allclose(start_model_q, _ANCHOR_MODEL, atol=1e-9)
    expected_final = np.asarray(_ANCHOR_MODEL) + np.asarray(_SINGLE_JOINT_DELTAS)
    assert np.allclose(targets[-1], expected_final, atol=1e-9)


# ---------------------------------------------------------------------------
# R1D-SP03：stop 执行时长与采样判据一致（短时长与长时长都要满足覆盖）
# ---------------------------------------------------------------------------


def test_stop_short_duration_sampling_matches_judgement(tmp_path: Path) -> None:
    """短时长 stop：期望样本被抬到至少 2，执行侧必须真的采到 2 个样本。"""
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda context: _stop_config(
            context, duration_s=0.02, sample_period_s=0.02
        ),
        attempt_name="sp03-stop-short",
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    sampling = summary["checks"]["sample_coverage"]
    assert sampling["expected_samples"] == 2
    assert sampling["required_samples"] == 2
    assert sampling["valid_samples"] >= 2


def test_stop_long_duration_sampling_matches_judgement(tmp_path: Path) -> None:
    """长时长 stop：冻结 1 s / 20 ms → 期望 50 样本，执行侧按同一节奏采样。"""
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda context: _stop_config(
            context, duration_s=1.0, sample_period_s=0.02
        ),
        attempt_name="sp03-stop-long",
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    sampling = summary["checks"]["sample_coverage"]
    assert sampling["expected_samples"] == 50
    assert sampling["required_samples"] == 25
    assert sampling["valid_samples"] >= 25
    assert summary["stop"]["requested"] is True
    assert summary["stop"]["stop_confirmed"] is True


def test_stop_unconfirmed_feedback_still_fails(tmp_path: Path) -> None:
    """停止未确认：反馈 dq 始终高于阈值 → 判定仍 fail（判据未被放松）。"""
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_stop_config,
        plant=_Plant(mode="fast_dq"),
        attempt_name="sp03-stop-unconfirmed",
    )

    assert summary["verdict"] == "fail"
    assert any("缺少停止确认" in reason for reason in summary["reasons"])
    assert summary["stop"]["feedback_below_threshold_at_s"] is None


# ---------------------------------------------------------------------------
# R1D-R03：运动/停止采样点同帧原始反馈保真（raw NPZ 真实有限值）
# ---------------------------------------------------------------------------


def _assert_full_feedback_rows(
    raw: dict[str, np.ndarray],
    output_dir: Path,
    *,
    expected_mode_machine: int = _MODE_MACHINE,
) -> None:
    """断言 raw NPZ 的全槽反馈/元数据均为真实值且与模型序一致（左臂）。"""
    full_q = raw["sample_full_q"]
    full_dq = raw["sample_full_dq"]
    assert full_q.ndim == 2 and full_q.shape[1] == 35
    assert full_dq.shape == full_q.shape
    assert full_q.shape[0] == raw["sample_index"].shape[0]
    # 全部为真实有限值（R1D-R03 前这些列整列为 NaN）。
    assert np.all(np.isfinite(full_q))
    assert np.all(np.isfinite(full_dq))
    assert np.all(np.isfinite(raw["sample_received_at"]))
    assert np.all(np.isfinite(raw["sample_source_time"]))
    assert np.all(np.isfinite(raw["sample_sequence"]))
    # mode_machine / sequence 等原始帧元数据同时写入 samples CSV（npz 无该键）。
    with (output_dir / "diagnostic_samples.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [row["mode_machine"] for row in rows] == [
        str(expected_mode_machine)
    ] * len(rows)
    sequences = [int(row["sequence"]) for row in rows]
    assert all(sequence >= 1 for sequence in sequences)
    assert sequences == sorted(sequences)
    assert len(set(sequences)) == len(sequences)
    # 非目标槽位保留原始非零值（不被清零/伪造）。
    non_target = [slot for slot in range(35) if slot not in _LEFT_SLOTS]
    assert np.allclose(full_q[:, non_target], 0.25)
    # raw→model 映射一致（槽位/sign/offset 与模型序样本逐行一致）。
    recovered = _slot_to_model(full_q[:, list(_LEFT_SLOTS)])
    assert np.allclose(raw["sample_q_model"], recovered, atol=1e-6)


def test_motion_samples_carry_same_frame_raw_feedback(tmp_path: Path) -> None:
    """single_joint 运动采样：raw NPZ 的 full_q/full_dq 等于同帧原始反馈。"""
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_single_joint_config,
        plant=_NonTrivialPlant(),
        attempt_name="r03-single",
        pump_metadata=True,
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    raw = _read_raw_npz(output_dir)
    _assert_full_feedback_rows(raw, output_dir)
    # 发送的目标与“原始反馈 → 模型序”互证：最终反馈接近末帧目标。
    targets = _read_send_targets(output_dir)
    assert targets.shape[0] == 50
    final_model = raw["sample_q_model"][-1]
    assert np.allclose(final_model, targets[-1], atol=0.02)


def test_stop_samples_carry_same_frame_raw_feedback(tmp_path: Path) -> None:
    """stop 用例的保持/停止探测采样同样记录同帧原始反馈（含停止阶段）。"""
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_stop_config,
        plant=_NonTrivialPlant(),
        attempt_name="r03-stop",
        pump_metadata=True,
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    raw = _read_raw_npz(output_dir)
    _assert_full_feedback_rows(raw, output_dir)
    # 停止探测样本也计入 raw：样本数不少于冻结期望样本数。
    assert raw["sample_index"].shape[0] >= 2


def test_right_arm_motion_samples_keep_raw_feedback(tmp_path: Path) -> None:
    """右臂：raw 全槽反馈按右臂 profile 的槽位/sign/offset 换算回模型序一致。"""
    clock = FakeClock()
    plant = _RightPlant()
    transport = _PlantTransport(clock, plant)
    hardware_path = tmp_path / "hw_right_r03.yaml"
    hardware_path.write_text(
        yaml.safe_dump(_hw_dict_right(motion=True), allow_unicode=True),
        encoding="utf-8",
    )
    hardware = load_r1d_hardware_config(hardware_path)
    profile = load_robot_profile(_RIGHT_PROFILE_PATH)
    arm = build_r1d_arm(
        profile,
        hardware,
        acquire_timeout_s=_ACQUIRE_TIMEOUT,
        transport=transport,
        clock=clock,
        slot_policies=_slot_policies_right(),
        stop_confirm_dq_threshold=_STOP_DQ_THRESHOLD,
    )
    config = _single_joint_config(
        _Context(arm, transport, hardware, profile, hardware_path, clock),
        side="right",
        joint_names=_RIGHT_JOINT_NAMES,
    )
    output_dir = tmp_path / "r03-right"
    done = threading.Event()
    thread = _pump(clock, transport, done, tick_metadata=True)
    try:
        summary = run_r1d_acceptance(arm, config, output_dir, clock=clock)
    finally:
        done.set()
        thread.join(timeout=3.0)

    assert summary["verdict"] == "pass", summary["reasons"]
    raw = _read_raw_npz(output_dir)
    full_q = raw["sample_full_q"]
    assert np.all(np.isfinite(full_q))
    assert np.all(np.isfinite(raw["sample_source_time"]))
    right_slots = list(_RIGHT_SLOTS)
    recovered = (
        full_q[:, right_slots] - np.asarray(_RIGHT_OFFSETS, dtype=np.float64)
    ) * np.asarray(_RIGHT_SIGNS, dtype=np.float64)
    assert np.allclose(raw["sample_q_model"], recovered, atol=1e-6)
    # 左臂槽位在右臂运行中保持原始 0（未被伪造写入）。
    assert np.all(full_q[:, list(_LEFT_SLOTS)] == 0.0)


# ---------------------------------------------------------------------------
# R1D-R04：协议 manifest 与驱动有效参数溯源
# ---------------------------------------------------------------------------

_MANIFEST_PATH = _REPO_ROOT / "configs" / "robots" / "r1d_protocol_manifest.yaml"


def _run_read_only_with_context(
    tmp_path: Path, context: _Context, attempt_name: str
) -> dict[str, Any]:
    """用给定上下文跑一次 read_only 验收（fake 传输 + fake 时钟）。"""
    transport = context.transport
    config = _read_only_config(context)
    output_dir = tmp_path / attempt_name
    return run_r1d_acceptance(
        context.arm,
        config,
        output_dir,
        clock=context.clock,
        wait_until=_FeedWait(context.clock, transport),
    )


def test_provenance_records_protocol_manifest_and_driver_parameters(
    tmp_path: Path,
) -> None:
    """摘要 provenance 记录协议 manifest 哈希与本次实际生效的驱动参数。"""
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(
        tmp_path,
        transport=transport,
        motion=True,
        slot_policies=_slot_policies(),
        clock=clock,
        stop_sequence_frames=3,
    )
    summary = _run_read_only_with_context(tmp_path, context, "r04-provenance")

    provenance = summary["provenance"]
    assert provenance["protocol_manifest_path"] == str(_MANIFEST_PATH)
    assert provenance["protocol_manifest_sha256"] == file_sha256(_MANIFEST_PATH)
    assert provenance["protocol_manifest_error"] is None
    parameters = provenance["driver_parameters"]
    assert parameters is not None
    assert provenance["driver_parameters_error"] is None
    assert parameters["stop_sequence_frames"] == 3
    assert parameters["control_period_s"] == pytest.approx(_PERIOD)
    assert parameters["stop_confirm_dq_threshold"] == pytest.approx(
        _STOP_DQ_THRESHOLD
    )
    policies = parameters["slot_policies"]
    assert policies["source"] == "inline"
    assert len(policies["sha256"]) == 64
    assert policies["slot_count"] == 28


def test_provenance_distinguishes_different_driver_parameters(
    tmp_path: Path,
) -> None:
    """两组不同驱动构造参数得到可区分的 driver_parameters 快照。"""
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    clock_a = FakeClock()
    transport_a = _EventTransport(clock_a)
    context_a = _make_context(
        first_dir,
        transport=transport_a,
        motion=True,
        slot_policies=_slot_policies(),
        clock=clock_a,
        stop_sequence_frames=1,
    )
    clock_b = FakeClock()
    transport_b = _EventTransport(clock_b)
    context_b = _make_context(
        second_dir,
        transport=transport_b,
        motion=True,
        slot_policies=_slot_policies(),
        clock=clock_b,
        stop_sequence_frames=4,
    )
    summary_a = _run_read_only_with_context(first_dir, context_a, "r04-a")
    summary_b = _run_read_only_with_context(second_dir, context_b, "r04-b")

    params_a = summary_a["provenance"]["driver_parameters"]
    params_b = summary_b["provenance"]["driver_parameters"]
    assert params_a["stop_sequence_frames"] == 1
    assert params_b["stop_sequence_frames"] == 4
    assert params_a != params_b


def test_provenance_records_manifest_error_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """manifest 缺失：路径/哈希为 None 且如实记录 error，绝不编造。"""
    monkeypatch.setattr(
        _acceptance_module,
        "_R1D_PROTOCOL_MANIFEST_PATH",
        tmp_path / "absent_protocol_manifest.yaml",
    )
    clock = FakeClock()
    transport = _EventTransport(clock)
    context = _make_context(
        tmp_path,
        transport=transport,
        motion=True,
        slot_policies=_slot_policies(),
        clock=clock,
    )
    summary = _run_read_only_with_context(tmp_path, context, "r04-missing")

    provenance = summary["provenance"]
    assert provenance["protocol_manifest_path"] is None
    assert provenance["protocol_manifest_sha256"] is None
    assert provenance["protocol_manifest_error"]
    assert "不存在" in provenance["protocol_manifest_error"]


# ---------------------------------------------------------------------------
# R1D-SP01 / C1-R05：实际反馈不足与关节跟踪证据缺失都必须 fail（端到端）
# ---------------------------------------------------------------------------


def test_ignoring_plant_fails_single_ramp_with_insufficient_response(
    tmp_path: Path,
) -> None:
    """SDK 返回 0 但实际不动：single ramp 必须 fail 且指出“实际响应不足”。"""
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_single_joint_config,
        plant=_Plant(mode="ignore"),
        attempt_name="sp01-single-ignore",
    )

    assert summary["verdict"] == "fail"
    assert any("实际响应不足" in reason for reason in summary["reasons"])


def test_ignoring_plant_fails_wave_with_insufficient_response(tmp_path: Path) -> None:
    """SDK 返回 0 但实际不动：连续正弦（wave）必须 fail 且指出实际响应不足。"""
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=_wave_config,
        plant=_Plant(mode="ignore"),
        attempt_name="sp01-wave-ignore",
    )

    assert summary["verdict"] == "fail"
    assert any("实际响应不足" in reason for reason in summary["reasons"])


def test_ignoring_plant_fails_multi_simultaneous(tmp_path: Path) -> None:
    """多关节同步：实际不动必须 fail（不得靠“命令已发布”通过）。"""
    summary, _context, _transport, _output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda context: _multi_joint_config(
            context, mode="simultaneous"
        ),
        plant=_Plant(mode="ignore"),
        attempt_name="sp01-multi-simultaneous",
    )

    assert summary["verdict"] == "fail"
    assert any("实际响应不足" in reason for reason in summary["reasons"])


def test_ignoring_plant_sequential_stops_before_second_joint(tmp_path: Path) -> None:
    """多关节顺序：首关节判定失败后立即终止，第二关节从未收到运动目标。"""
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path,
        config_factory=lambda context: _multi_joint_config(context, mode="sequential"),
        plant=_Plant(mode="ignore"),
        attempt_name="sp01-multi-sequential",
    )

    assert summary["verdict"] == "fail"
    assert any("实际响应不足" in reason for reason in summary["reasons"])
    assert any("序列中止" in reason for reason in summary["reasons"])
    targets = _read_send_targets(output_dir)
    assert targets.shape[0] >= 1
    # 第二关节（模型序 3）全程停在实测锚点：未执行其目标。
    assert np.allclose(targets[:, 3], float(_ANCHOR_MODEL[3]), atol=1e-12)


def test_joint_tracking_case_requires_passing_evidence_r05() -> None:
    """C1-R05：single_joint 缺关节跟踪证据或 all_phases_passed 非 True → fail。"""
    view = _FakeConfigView(
        case="single_joint",
        motion_mode="point_to_point",
        target_rad=(0.0,) * 7,
        deltas_rad=(0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0),
        tracking_error_limit_rad=0.05,
        stop_confirm_dq_rad_s=0.05,
        stop_latency_limit_s=0.2,
        publish_deadline_s=0.004,
    )
    records = _acceptance_records(
        case="single_joint",
        events=_motion_events(),
        samples=_five_samples(),
        stop_info=_stop_info(),
    )
    without_evidence = evaluate_acceptance(records, view)
    assert without_evidence.verdict == "fail"
    assert any(
        "缺少关节跟踪证据" in reason for reason in without_evidence.reasons
    )
    failed_evidence = {
        "execution_mode": "single",
        "all_phases_passed": False,
        "phases": [],
    }
    with_failure = evaluate_acceptance(records, view, joint_tracking=failed_evidence)
    assert with_failure.verdict == "fail"
    assert any("关节跟踪未通过" in reason for reason in with_failure.reasons)


# ===========================================================================
# S3：旧发送记录集中读取、显式格式判定与 evidence_notes（不改旧判据）
# ===========================================================================

def _to_legacy_send_csv(output_dir: Path) -> None:
    """把 v2 发送 CSV 改写为完整旧表头（保留 accepted_at=原调用开始时刻）。"""

    def _mutate(
        fields: list[str], rows: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]]]:
        new_rows: list[dict[str, str]] = []
        for row in rows:
            new_row = {field: "" for field in _LEGACY_SEND_FIELDS}
            new_row.update(
                {
                    "step": row["step"],
                    "accepted_at": row["call_started_at"],
                    "code": row["code"],
                    "code_name": row["code_name"],
                }
            )
            for index in range(7):
                new_row[f"target_model_{index}"] = row[f"target_model_{index}"]
            new_rows.append(new_row)
        return _LEGACY_SEND_FIELDS, new_rows

    _rewrite_send_csv(output_dir, _mutate)


def _attempt_file_hashes(output_dir: Path) -> dict[str, str]:
    """attempt 目录内每个文件的 sha256（验证重评估不改写原件）。"""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output_dir.iterdir())
        if path.is_file()
    }


def _legacy_attempt(tmp_path: Path, name: str) -> Path:
    """跑一次 hold 并改写为“旧格式 attempt”（旧表头 + 摘要缺 records_format）。"""
    output_dir = _new_hold_attempt(tmp_path, name)
    _to_legacy_send_csv(output_dir)
    _rewrite_summary_file(output_dir, lambda data: data.pop("records_format", None))
    return output_dir


_LEGACY_SEND_FIELDS: list[str] = [
    "step",
    "accepted_at",
    "code",
    "code_name",
    *(f"target_model_{index}" for index in range(7)),
]


def _new_hold_attempt(tmp_path: Path, name: str) -> Path:
    """跑一次 hold 验收，返回含 v2 产物的 attempt 目录。"""
    summary, _context, _transport, output_dir = _run_motion_acceptance(
        tmp_path, config_factory=_hold_config, attempt_name=name
    )
    assert summary["verdict"] == "pass", summary["reasons"]
    assert summary["records_format"] == "r1d_records_v2"
    return output_dir


def _rewrite_summary_file(output_dir: Path, mutate: Any) -> None:
    """改写 summary JSON（负例：格式/版本字段篡改）。"""
    path = output_dir / "r1d_acceptance_summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _rewrite_send_csv(
    output_dir: Path, mutate: Any
) -> None:
    """读入 send CSV → 原地改写字段与行（保留 writeheader 语义）。"""
    path = output_dir / "diagnostic_send_log.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    new_fields, new_rows = mutate(fields, rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=new_fields)
        writer.writeheader()
        writer.writerows(new_rows)


def _assert_unverifiable(output_dir: Path, match: str) -> dict[str, Any]:
    """重评估必须给出 unverifiable（不是 pass/fail，也不是静默通过）。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    result = evaluate_acceptance_artifacts(output_dir)
    assert result["unverifiable"] is True, result["differences"]
    assert result["verdict"] == "unverifiable"
    assert result["matches_summary"] is False
    assert any(match in reason for reason in result["reasons"]), result["reasons"]
    return result


def test_legacy_send_times_are_normalized_with_evidence_notes(
    tmp_path: Path,
) -> None:
    """旧格式：accepted_at 保留原值、归一化新时刻为 None，判据/对账不变。"""
    from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts

    output_dir = _new_hold_attempt(tmp_path, "s3-legacy-send")

    def _to_legacy(
        fields: list[str], rows: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]]]:
        new_rows: list[dict[str, str]] = []
        for row in rows:
            new_row = {field: "" for field in _LEGACY_SEND_FIELDS}
            new_row.update(
                {
                    "step": row["step"],
                    "accepted_at": row["call_started_at"],
                    "code": row["code"],
                    "code_name": row["code_name"],
                }
            )
            for index in range(7):
                new_row[f"target_model_{index}"] = row[f"target_model_{index}"]
            new_rows.append(new_row)
        return _LEGACY_SEND_FIELDS, new_rows

    _rewrite_send_csv(output_dir, _to_legacy)
    _rewrite_summary_file(output_dir, lambda data: data.pop("records_format", None))

    result = evaluate_acceptance_artifacts(output_dir)
    assert result["unverifiable"] is False, result["differences"]
    assert result["matches_summary"] is True, result["differences"]
    assert result["verdict"] == "pass"
    assert any(
        "旧格式" in note and "accepted_at" in note
        for note in result["evidence_notes"]
    ), result["evidence_notes"]


def test_unknown_records_format_is_unverifiable(tmp_path: Path) -> None:
    """显式未知 records_format：不得退回旧格式猜测，必须不可验证。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-unknown-format")
    _rewrite_summary_file(
        output_dir, lambda data: data.__setitem__("records_format", "r1d_records_v3")
    )
    _assert_unverifiable(output_dir, "records_format")


def test_explicit_null_records_format_is_unverifiable(tmp_path: Path) -> None:
    """显式 null records_format：格式不可验证（不是旧格式缺失）。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-null-format")
    _rewrite_summary_file(
        output_dir, lambda data: data.__setitem__("records_format", None)
    )
    _assert_unverifiable(output_dir, "records_format")


def test_mixed_send_columns_are_unverifiable(tmp_path: Path) -> None:
    """声明 v2 但表头混合新旧列：不可验证，不按任一格式静默解析。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-mixed-columns")

    def _mix(
        fields: list[str], rows: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]]]:
        new_fields = [
            name if name != "call_started_at" else "accepted_at"
            for name in fields
        ]
        new_rows: list[dict[str, str]] = []
        for row in rows:
            new_row = {}
            for source, target in zip(fields, new_fields, strict=True):
                new_row[target] = (
                    row["call_started_at"]
                    if source == "call_started_at"
                    else row[source]
                )
            new_rows.append(new_row)
        return new_fields, new_rows

    _rewrite_send_csv(output_dir, _mix)
    _assert_unverifiable(output_dir, "表头")


def test_empty_send_csv_is_unverifiable(tmp_path: Path) -> None:
    """空 send CSV：表头缺失即不可验证（现有读取不得只返回空行列表）。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-empty-send")
    (output_dir / "diagnostic_send_log.csv").write_text("", encoding="utf-8")
    _assert_unverifiable(output_dir, "表头缺失")


def test_missing_summary_schema_is_unverifiable(tmp_path: Path) -> None:
    """缺 schema：只接受 r1d_acceptance_v1，不得按未知版本重算判据。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-no-schema")
    _rewrite_summary_file(output_dir, lambda data: data.pop("schema", None))
    _assert_unverifiable(output_dir, "schema")


def test_v2_nonfinite_call_time_is_unverifiable(tmp_path: Path) -> None:
    """v2 发送记录调用时刻非有限：显式不可验证。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-nan-time")

    def _nan_time(
        fields: list[str], rows: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]]]:
        assert rows, "hold 尝试应至少有一条发送记录"
        rows[0]["call_returned_at"] = "nan"
        return fields, rows

    _rewrite_send_csv(output_dir, _nan_time)
    _assert_unverifiable(output_dir, "非有限")

# ===========================================================================
# S3：发送记录格式拒绝矩阵与旧格式归一化证据
# ===========================================================================


def _legacy_missing_format(tmp_path: Path, name: str) -> Path:
    """v2 表头 + 摘要缺 records_format：格式声明与表头不一致。"""
    output_dir = _new_hold_attempt(tmp_path, name)
    _rewrite_summary_file(output_dir, lambda data: data.pop("records_format", None))
    return output_dir


def test_legacy_send_accepted_at_invalid_values_are_unverifiable(
    tmp_path: Path,
) -> None:
    """旧格式 accepted_at=NaN/Inf/空：逐行局部核验，不可验证。"""

    def _mutate_accepted_at(value: str) -> Any:
        def _mutate(
            fields: list[str], rows: list[dict[str, str]]
        ) -> tuple[list[str], list[dict[str, str]]]:
            assert rows, "hold 尝试应至少有一条发送记录"
            rows[0]["accepted_at"] = value
            return fields, rows

        return _mutate

    for tag, value, match in (
        ("nan", "nan", "非有限"),
        ("inf", "inf", "非有限"),
        ("empty", "", "缺少 accepted_at"),
    ):
        output_dir = _legacy_attempt(tmp_path, f"s3-legacy-bad-{tag}")
        _rewrite_send_csv(output_dir, _mutate_accepted_at(value))
        _assert_unverifiable(output_dir, match)


def test_declared_v2_with_legacy_header_is_unverifiable(tmp_path: Path) -> None:
    """摘要声明 v2 但发送 CSV 为旧表头：精确表头不匹配，不可验证。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-v2-declared-legacy-header")
    _to_legacy_send_csv(output_dir)
    _assert_unverifiable(output_dir, "表头不匹配")


def test_undeclared_format_with_v2_header_is_unverifiable(tmp_path: Path) -> None:
    """摘要缺 records_format 但表头为新格式：不得按旧格式猜测，不可验证。"""
    output_dir = _legacy_missing_format(tmp_path, "s3-undeclared-v2-header")
    _assert_unverifiable(output_dir, "不是完整旧格式")


def test_v2_missing_or_reordered_call_times_are_unverifiable(
    tmp_path: Path,
) -> None:
    """v2 缺时刻/逆序：逐行核验真实调用窗口，不可验证。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-v2-missing-time")

    def _missing_time(
        fields: list[str], rows: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]]]:
        assert rows, "hold 尝试应至少有一条发送记录"
        rows[0]["call_returned_at"] = ""
        return fields, rows

    _rewrite_send_csv(output_dir, _missing_time)
    _assert_unverifiable(output_dir, "缺少 call_started_at/call_returned_at")

    reversed_dir = _new_hold_attempt(tmp_path, "s3-v2-reversed-time")

    def _reversed_time(
        fields: list[str], rows: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]]]:
        assert rows, "hold 尝试应至少有一条发送记录"
        rows[0]["call_started_at"] = "10.5"
        rows[0]["call_returned_at"] = "10.4"
        return fields, rows

    _rewrite_send_csv(reversed_dir, _reversed_time)
    _assert_unverifiable(reversed_dir, "早于")


def test_v2_missing_column_is_unverifiable(tmp_path: Path) -> None:
    """v2 缺列：表头不匹配（缺列不等于空值），不可验证。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-v2-missing-column")

    def _drop_column(
        fields: list[str], rows: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]]]:
        new_fields = [name for name in fields if name != "call_returned_at"]
        new_rows = [
            {name: row[name] for name in new_fields} for row in rows
        ]
        return new_fields, new_rows

    _rewrite_send_csv(output_dir, _drop_column)
    _assert_unverifiable(output_dir, "表头不匹配")


def test_unknown_acceptance_schema_is_unverifiable(tmp_path: Path) -> None:
    """未知验收摘要 schema：只接受 r1d_acceptance_v1，不可验证。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-unknown-schema")
    _rewrite_summary_file(
        output_dir, lambda data: data.__setitem__("schema", "r1d_acceptance_v2")
    )
    _assert_unverifiable(output_dir, "schema")


def test_header_only_or_wrong_header_send_csv_is_unverifiable(
    tmp_path: Path,
) -> None:
    """只有表头且表头错误：不得当空记录静默解析，不可验证。"""
    output_dir = _new_hold_attempt(tmp_path, "s3-header-only-wrong")
    (output_dir / "diagnostic_send_log.csv").write_text(
        "step,accepted_at,code\n", encoding="utf-8"
    )
    _assert_unverifiable(output_dir, "表头")

    legacy_dir = _legacy_attempt(tmp_path, "s3-header-only-legacy-short")
    (legacy_dir / "diagnostic_send_log.csv").write_text(
        "step,accepted_at\n", encoding="utf-8"
    )
    _assert_unverifiable(legacy_dir, "不是完整旧格式")


def test_legal_zero_send_rows_keep_verifiable_header() -> None:
    """合法零发送行：表头精确匹配时返回空元组（不是错误）。"""
    from src.real.r1d.diagnostics import reevaluation as _reevaluation

    assert (
        _reevaluation._artifact_send_rows(
            _reevaluation._V2_SEND_HEADER,
            [],
            records_format=_reevaluation.R1D_RECORDS_FORMAT,
        )
        == ()
    )
    assert (
        _reevaluation._artifact_send_rows(
            _reevaluation._LEGACY_SEND_HEADER,
            [],
            records_format=_reevaluation._LEGACY_SEND_FORMAT,
        )
        == ()
    )


def test_legacy_normalization_hash_and_evidence_notes_isolation(
    tmp_path: Path,
) -> None:
    """旧格式：归一化两时刻为 None、原件哈希不变、注记不污染判据。"""
    from src.real.r1d.diagnostics import reevaluation as _reevaluation
    from src.real.r1d.diagnostics.reevaluation import (
        evaluate_acceptance_artifacts,
    )

    output_dir = _new_hold_attempt(tmp_path, "s3-legacy-normalize")
    baseline_result = evaluate_acceptance_artifacts(output_dir)
    _to_legacy_send_csv(output_dir)
    _rewrite_summary_file(output_dir, lambda data: data.pop("records_format", None))
    before_hashes = _attempt_file_hashes(output_dir)

    # 直接对冻结的旧字节解析：两个真实调用时刻归一化为 None，accepted_at 原值
    # 仍保留在原件文本中（不得被归一化动作回写）。
    send_path = output_dir / "diagnostic_send_log.csv"
    header, rows = _reevaluation._read_artifact_csv_with_header(send_path)
    rebuilt = _reevaluation._artifact_send_rows(
        header, rows, records_format=_reevaluation._LEGACY_SEND_FORMAT
    )
    assert rebuilt, "旧格式发送记录应至少一条"
    assert all(row["call_started_at"] is None for row in rebuilt)
    assert all(row["call_returned_at"] is None for row in rebuilt)
    original_text = send_path.read_text(encoding="utf-8")
    assert "accepted_at" in header

    result = evaluate_acceptance_artifacts(output_dir)
    assert result["unverifiable"] is False, result["differences"]
    assert result["matches_summary"] is True, result["differences"]
    assert result["verdict"] == baseline_result["verdict"]
    assert result["reasons"] == baseline_result["reasons"]
    assert result["checks"] == baseline_result["checks"]
    assert result["differences"] == baseline_result["differences"]
    # 注记只进 evidence_notes，不污染判据/原因/差异；旧独立判据结果不变。
    assert len(result["evidence_notes"]) == 1
    note = result["evidence_notes"][0]
    assert "旧格式" in note and "accepted_at" in note
    assert note not in result["reasons"]
    assert all(note not in difference for difference in result["differences"])
    assert note not in original_text
    # 重评估只读：原件逐文件 sha256 不变。
    assert _attempt_file_hashes(output_dir) == before_hashes


# ===========================================================================
# S3：验收用例发送点的调用采时（call_started_at / call_returned_at）
# ===========================================================================


@pytest.mark.parametrize(
    ("code", "code_name"),
    [(0, "SEND_ACCEPTED"), (3, "SEND_REJECT_LATCHED")],
    ids=["accepted", "rejected"],
)
def test_acceptance_send_motion_records_call_window(
    tmp_path: Path, code: int, code_name: str
) -> None:
    """fake send 内部推进时钟：记录 10.0→10.125，拒绝也保留发送行与原因。"""
    from src.real.r1d.diagnostics.writing import write_acceptance_artifacts
    from src.real.unitree_r1d_interface import SEND_ACCEPTED

    clock = FakeClock(10.0)

    class _SendOnlyArm:
        """只实现 send_joint_command 的发送点替身（fake send 推进时钟）。"""

        def __init__(self) -> None:
            self.targets: list[np.ndarray] = []

        def send_joint_command(self, target: Any) -> int:
            self.targets.append(np.array(target, copy=True))
            clock.advance(0.125)
            return code

    arm = _SendOnlyArm()
    evidence = _acceptance_module._CaseEvidence(
        samples=[], sends=[], publishes=[], status_events=[], reasons=[]
    )
    target = np.arange(7, dtype=np.float64) * 0.1
    accepted = _acceptance_module._send_motion_target(
        arm, target, step=0, clock=clock, evidence=evidence
    )

    assert accepted is (code == SEND_ACCEPTED)
    assert len(evidence.sends) == 1
    row = evidence.sends[0]
    assert set(row) == {
        "step",
        "call_started_at",
        "call_returned_at",
        "target",
        "code",
    }
    assert "accepted_at" not in row
    assert row["step"] == 0
    assert row["call_started_at"] == pytest.approx(10.0)
    assert row["call_returned_at"] == pytest.approx(10.125)
    assert row["code"] == code
    assert row["target"].tolist() == target.tolist()
    assert arm.targets[0].tolist() == target.tolist()
    if code == SEND_ACCEPTED:
        assert evidence.reasons == []
    else:
        assert any(
            "发送被拒绝" in reason and code_name in reason
            for reason in evidence.reasons
        ), evidence.reasons

    # 写盘路径同样保存真实调用窗口（验收 writer 复用 raw writer 的列）。
    diagnostic = snapshot_records(
        samples=(),
        sends=tuple(evidence.sends),
        publishes=(),
        status_events=(),
        stop_info=_stop_info(),
        reasons=tuple(evidence.reasons),
        notes=(),
        aborted=False,
        aborted_reason=None,
        completed_normally=True,
        shared_clock=False,
        full_state_available=False,
        frame_aligned=False,
    )
    records = snapshot_acceptance_records(
        attempt=_attempt(),
        diagnostic=diagnostic,
        sdk_events=[],
        sdk_payloads=[],
        observer_error_count=0,
        sdk_evidence_available=True,
    )
    output_dir = tmp_path / "accept-write"
    write_acceptance_artifacts(
        output_dir,
        records,
        send_code_names={0: "SEND_ACCEPTED", 3: "SEND_REJECT_LATCHED"},
    )
    lines = (
        output_dir / "diagnostic_send_log.csv"
    ).read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith(f"0,10.0,10.125,{code},{code_name},")


_FROZEN_LEGACY_SEND_CSV = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "r1d_legacy_records_v1"
    / "diagnostic_send_log.csv"
)
_FROZEN_LEGACY_SEND_SHA256 = (
    "b347276588f0a501fcd247188a15384e740ebbc82f8e6cc2d0dbd685da1b10af"
)


def test_frozen_base_writer_legacy_send_log_is_parsed() -> None:
    """基点旧 writer 真实字节（非新 writer 改写）可被旧格式解析并归一。

    fixture 来源/生成方式/sha256 见
    ``tests/fixtures/r1d_legacy_records_v1/README.md``；本测试只消费冻结字节，
    不用当前 writer 重新生成，避免“用新产物反造旧 oracle”。
    """
    from src.real.r1d.diagnostics import reevaluation

    raw = _FROZEN_LEGACY_SEND_CSV.read_bytes()
    assert len(raw) == 261
    assert hashlib.sha256(raw).hexdigest() == _FROZEN_LEGACY_SEND_SHA256
    # 基点 csv.writer 使用 CRLF；3 行（表头+2 数据行）全部以 CRLF 结尾。
    assert raw.count(b"\r\n") == 3
    assert raw.count(b"\n") == 3
    assert b"\r\r" not in raw
    assert b"accepted_at" in raw

    header, rows = reevaluation._read_artifact_csv_with_header(
        _FROZEN_LEGACY_SEND_CSV
    )
    assert header == list(reevaluation._LEGACY_SEND_HEADER)
    assert [row["accepted_at"] for row in rows] == ["10.0005", "10.0025"]
    assert [row["code_name"] for row in rows] == [
        "SEND_ACCEPTED",
        "SEND_REJECT_LATCHED",
    ]
    # 未声明 records_format 时，真实旧表头被判为 legacy 而不是 v2/未知。
    assert (
        reevaluation._artifact_send_format({"schema": "r1d_acceptance_v1"})
        == reevaluation._LEGACY_SEND_FORMAT
    )
    sends = reevaluation._artifact_send_rows(
        header, rows, records_format=reevaluation._LEGACY_SEND_FORMAT
    )
    assert [row["step"] for row in sends] == [0, 1]
    assert [row["code"] for row in sends] == [0, 3]
    # 旧 accepted_at 只保留在原件中；归一化后的两个新时间必须为 None。
    assert all(row["call_started_at"] is None for row in sends)
    assert all(row["call_returned_at"] is None for row in sends)
    assert np.allclose(
        sends[0]["target"], np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    )
    assert np.allclose(
        sends[1]["target"], np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7])
    )


# ===========================================================================
# R2-S1：单次同帧读取的确定性双帧交错（测试专用）
# ===========================================================================


def _interleaved_feedback_frame(
    clock: FakeClock, *, model_q: np.ndarray, dq: np.ndarray, sequence: int
) -> R1DStateFrame:
    """由模型序 7 维 q/dq 构造 35 槽反馈帧（测试专用有限值）。"""
    slots = np.asarray(_LEFT_SLOTS)
    q = np.zeros(35, dtype=np.float64)
    dq_full = np.zeros(35, dtype=np.float64)
    q[slots] = _model_to_slot(np.asarray(model_q, dtype=np.float64))
    # 速度映射只含符号（extract_velocities = sign * dq_sdk），反向构造 SDK 槽位值。
    signs = np.asarray(_TEST_SIGNS, dtype=np.float64)
    dq_full[slots] = np.asarray(dq, dtype=np.float64) / signs
    return R1DStateFrame(
        q=q,
        dq=dq_full,
        sequence=sequence,
        source_time=clock(),
        received_at=clock(),
        mode_machine=_MODE_MACHINE,
        session_id=1,
    )


def _install_interleaved_frame(
    monkeypatch: pytest.MonkeyPatch,
    arm: Any,
    clock: FakeClock,
    *,
    model_q: np.ndarray,
    dq: np.ndarray,
    sequence: int,
) -> list[R1DStateFrame]:
    """包裹缓存 latest：读取返回后、调用方拼装/落样前插入另一帧 B。"""
    original_latest = arm._buffer.latest
    read_frames: list[R1DStateFrame] = []

    def _latest_then_insert(*args: Any, **kwargs: Any) -> R1DStateFrame:
        frame = original_latest(*args, **kwargs)
        read_frames.append(frame)
        clock.advance(0.001)
        arm._buffer.push(
            _interleaved_feedback_frame(
                clock, model_q=model_q, dq=dq, sequence=sequence
            )
        )
        return frame

    monkeypatch.setattr(arm._buffer, "latest", _latest_then_insert)
    return read_frames


def _assert_frame_sample(
    row: dict[str, Any],
    frame: R1DStateFrame,
    *,
    model_q: np.ndarray,
    dq: np.ndarray,
) -> None:
    """断言样本的 raw 元数据与模型序 q/dq 完整来自给定帧（非 B）。"""
    assert row["error"] is None
    assert row["model_error"] is None
    assert np.array_equal(np.asarray(row["full_q"]), np.asarray(frame.q))
    assert np.array_equal(np.asarray(row["full_dq"]), np.asarray(frame.dq))
    assert float(row["received_at"]) == float(frame.received_at)
    assert row["sequence"] == frame.sequence
    assert np.allclose(np.asarray(row["q"]), np.asarray(model_q), atol=1e-12)
    assert np.allclose(np.asarray(row["dq"]), np.asarray(dq), atol=1e-12)


def test_motion_sampling_uses_frame_read_before_interleaved_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """运动采样：读取后插入 B，样本仍完整来自 A，成功路径只读一次。"""
    clock = FakeClock()
    context = _make_context(tmp_path, motion=True, clock=clock)
    arm = context.arm
    assert arm.connect() is True
    try:
        model_q = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
        dq = np.full(7, 0.01, dtype=np.float64)
        frame_a = _interleaved_feedback_frame(
            clock, model_q=model_q, dq=dq, sequence=7
        )
        context.transport.deliver(frame_a)
        read_frames = _install_interleaved_frame(
            monkeypatch,
            arm,
            clock,
            model_q=model_q + 0.2,
            dq=np.full(7, 9.0, dtype=np.float64),
            sequence=8,
        )
        evidence = _acceptance_module._CaseEvidence(
            samples=[], sends=[], publishes=[], status_events=[], reasons=[]
        )
        state = _acceptance_module._sample_motion_state(
            arm, float(clock()), evidence
        )
        # 成功路径只读一次缓存；模型序与 raw 元数据均来自 A。
        assert len(read_frames) == 1
        assert state is not None
        assert len(evidence.samples) == 1
        _assert_frame_sample(
            evidence.samples[0], frame_a, model_q=model_q, dq=dq
        )
        assert np.allclose(
            np.asarray(state),
            np.concatenate([model_q, dq]),
            atol=1e-12,
        )
        # B 在读取后确已进入缓存：后续读取看到 B，但本次样本未被拼接。
        cached = arm.get_state_frame()
        assert np.allclose(
            np.asarray(cached.q[np.asarray(_LEFT_SLOTS)]),
            _model_to_slot(model_q + 0.2),
            atol=1e-12,
        )
    finally:
        arm.disconnect()


def test_stop_sampling_uses_frame_read_before_interleaved_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """停止采样：读取后插入 B，样本与降速判定仍来自 A，只读一次。"""
    clock = FakeClock()
    context = _make_context(tmp_path, motion=True, clock=clock)
    arm = context.arm
    assert arm.connect() is True
    try:
        model_q = np.asarray(_ANCHOR_MODEL, dtype=np.float64)
        dq = np.full(7, 0.01, dtype=np.float64)  # 低于停止确认阈值
        frame_a = _interleaved_feedback_frame(
            clock, model_q=model_q, dq=dq, sequence=7
        )
        context.transport.deliver(frame_a)
        read_frames = _install_interleaved_frame(
            monkeypatch,
            arm,
            clock,
            model_q=model_q + 0.2,
            dq=np.full(7, 9.0, dtype=np.float64),  # B 高于阈值，不得参与判定
            sequence=8,
        )
        config = _stop_config(context)
        evidence = _acceptance_module._CaseEvidence(
            samples=[], sends=[], publishes=[], status_events=[], reasons=[]
        )

        def _wait_until(target: float) -> None:
            clock.advance(max(0.0, float(target) - float(clock())))

        _acceptance_module._request_stop_with_evidence(
            arm, config, clock, _wait_until, evidence
        )
        assert len(read_frames) == 1
        assert len(evidence.samples) == 1
        _assert_frame_sample(
            evidence.samples[0], frame_a, model_q=model_q, dq=dq
        )
        assert evidence.reasons == []
        stop = evidence.stop
        assert stop is not None
        assert stop["requested"] is True
        # 降速确认按 A 的 dq 判定，时刻为请求时刻 + 一个探测周期（B 不参与）。
        probe_interval = min(
            float(config.control_period_s), float(config.sample_period_s)
        )
        assert stop["feedback_below_threshold_at_s"] == pytest.approx(
            float(stop["requested_at_s"]) + probe_interval
        )
        cached = arm.get_state_frame()
        assert np.allclose(
            np.asarray(cached.q[np.asarray(_LEFT_SLOTS)]),
            _model_to_slot(model_q + 0.2),
            atol=1e-12,
        )
    finally:
        arm.disconnect()
