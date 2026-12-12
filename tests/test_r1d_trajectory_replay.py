"""R1D 阶段 5B 轨迹重演执行器测试（S3 切片：预检/预运动/驱动安全重演）。

覆盖点（与 plan S3 及设计 §4.3.2–§4.4 对应）：

- Review Focus 1：连接前零副作用预检（排序后的首帧/整轨迹限位、槽位覆盖、
  身份/校准/周期一致）——拒绝时零目录、零连接、零发布，且消息含失败关节与
  建议安全 ``speed_factor``；
- Review Focus 3：pre_motion 合流预检失败发生在 activate 之前——摘要 fail、
  ``motion_executed=False``、零发布；
- Review Focus 4：执行中任一失败立即停止发送，只做有限停止，绝不回起始位/
  零位、不重试；停止未确认/反馈过时/跟踪失败均 fail；
- pass 闭环：track 形态替身 + 冻结测试配置 + 合成 bundle → pass、相位证据
  非空、发送帧数 == ``M_pre + M - 1``、产物 6+1 文件与摘要 schema 正确。

所有 sign/offset/限值/幅度/时长/阈值均为**测试专用有限参数，非实机参数**，
仅用于验证流程、判定与 schema，不代表任何实物标定或已核验数值。
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import yaml

from src.real.r1d import trajectory_replay as _replay_module
from src.real.r1d.diagnostics.replay_config import R1DTrajectoryReplayConfig
from src.real.r1d.diagnostics.replay_evaluation import (
    R1D_REPLAY_SUMMARY_FILENAME,
    R1D_REPLAY_SUMMARY_SCHEMA,
)
from src.real.r1d.r1d_command_policy import R1DSlotHold
from src.real.r1d.r1d_config import R1DHardwareConfig, load_r1d_hardware_config
from src.real.r1d.r1d_types import (
    R1DSdkCallEvent,
    R1DSdkPublishPayload,
    R1DStateFrame,
)
from src.real.r1d.stage5_bundle import (
    R1D_STAGE5_BUNDLE_SCHEMA,
    R1DReplayBundle,
)
from src.real.r1d.trajectory_replay import (
    R1DPlannedReplayTrajectory,
    R1DTrajectoryPrecheckError,
    plan_r1d_pre_motion,
    plan_r1d_replay_trajectory,
    run_r1d_trajectory_replay,
)
from src.real.r1d.unitree_r1d_interface import UnitreeR1DInterface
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
_FROZEN_AT = "2026-12-12T00:00:00+00:00"
_FROZEN_BY = "s3-test"

_LEFT_SLOTS = tuple(15 + index for index in range(7))
_ANCHOR_MODEL = np.array([0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# 测试基建：fake clock / fake 传输层（含 SDK 事件源替身）/ 被控对象 / 反馈泵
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
    """fake 传输层 + SDK 事件源替身（按真实调用模拟事件合同）。

    显式声明 ``evidence_kind="fake"``：fake 证据类别必须如实写进摘要，
    不得被当作实机证据。
    """

    evidence_kind = "fake"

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
        self._emit(
            "publisher_write",
            "publish",
            {
                "write_result": True,
                "mode_pr": int(command.mode_pr),
                "mode_machine": int(command.mode_machine),
            },
            payload=R1DSdkPublishPayload(
                q=np.array(command.q, dtype=np.float64, copy=True),
                dq=np.array(command.dq, dtype=np.float64, copy=True),
                kp=np.array(command.kp, dtype=np.float64, copy=True),
                kd=np.array(command.kd, dtype=np.float64, copy=True),
                tau=np.array(command.tau, dtype=np.float64, copy=True),
                motor_mode=np.array(command.motor_mode, dtype=np.uint8, copy=True),
                mode_pr=int(command.mode_pr),
                mode_machine=int(command.mode_machine),
                crc=0,
            ),
        )
        super().publish(command)

    def release_control(self) -> None:
        self._emit("publisher_close", "release", {"topic": "rt/lowcmd"})
        super().release_control()


class _Plant:
    """测试用被控对象替身：按模式响应驱动发布的 7 槽目标并给出反馈。"""

    def __init__(
        self, *, mode: str = "track", initial_model: np.ndarray | None = None
    ) -> None:
        self.mode = mode
        initial = (
            _ANCHOR_MODEL
            if initial_model is None
            else np.asarray(initial_model, dtype=np.float64)
        )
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
        commanded = np.array(
            [float(command.q[slot]) for slot in _LEFT_SLOTS], dtype=np.float64
        )
        current = self.q_sdk[list(_LEFT_SLOTS)]
        if self.mode == "reverse":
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
        dt = (
            0.001
            if self._last_time is None
            else max(1e-6, float(now) - self._last_time)
        )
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


class _FaultTransport(_PlantTransport):
    """发布阶段注入异常（验证执行失败后的停止与清理）。"""

    def __init__(self, clock: FakeClock, plant: _Plant) -> None:
        super().__init__(clock, plant)
        self.publish_error = True

    def publish(self, command: Any) -> None:
        if self.publish_error:
            raise RuntimeError("注入发布失败（测试用）")
        super().publish(command)


def _pump(
    clock: FakeClock,
    transport: _PlantTransport,
    done: threading.Event,
    *,
    advance_s: float = 0.001,
    interval_s: float = 0.002,
    feedback_delay_s: float = 0.0,
    timeout_s: float = 10.0,
) -> threading.Thread:
    """后台泵：真实小睡后推进 fake 时钟并投递一帧反馈（确定性测试驱动）。"""

    def run() -> None:
        limit = time.monotonic() + timeout_s
        while not done.is_set() and time.monotonic() < limit:
            time.sleep(interval_s)
            clock.advance(advance_s)
            q, dq = transport.plant.snapshot(clock())
            on_state = transport.on_state
            if on_state is None:
                continue
            on_state(
                R1DStateFrame(
                    q=q,
                    dq=dq,
                    sequence=None,
                    source_time=None,
                    received_at=clock() - feedback_delay_s,
                    mode_machine=_MODE_MACHINE,
                    session_id=1,
                )
            )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


class _InterruptingWait:
    """等待替身：在指定调用序号抛一次 KeyboardInterrupt，其余正常等待。"""

    def __init__(self, clock: FakeClock, *, limit: int) -> None:
        self._clock = clock
        self._limit = int(limit)
        self.calls = 0
        self._raised = False

    def __call__(self, target: float) -> None:
        self.calls += 1
        if not self._raised and self.calls >= self._limit:
            self._raised = True
            raise KeyboardInterrupt
        while float(target) - float(self._clock()) > 0.0:
            time.sleep(0.0005)


class _InjectingArm(UnitreeR1DInterface):
    """测试用驱动子类：在第 N 次发送时注入异常或提前停止。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fail_at: int | None = None
        self.fail_mode: str = "raise"
        self.send_calls = 0
        self._injected = False

    def send_joint_command(self, q: np.ndarray) -> int:
        self.send_calls += 1
        if (
            self.fail_at is not None
            and not self._injected
            and self.send_calls >= self.fail_at
        ):
            self._injected = True
            if self.fail_mode == "raise":
                raise RuntimeError("注入发送异常（测试用）")
            if self.fail_mode == "phase":
                self.slow_stop()
        return super().send_joint_command(q)


class _IdentityForgedArm(UnitreeR1DInterface):
    """测试用驱动子类：伪造身份快照（验证配置↔驱动绑定失败零副作用）。"""

    identity_overrides: ClassVar[dict[str, Any]] = {}

    def acceptance_identity(self) -> dict[str, Any]:
        identity = dict(super().acceptance_identity())
        identity.update(self.identity_overrides)
        return identity


# ---------------------------------------------------------------------------
# 测试基建：hardware/profile/slot 策略、bundle/config、运行与 CSV 读取
# ---------------------------------------------------------------------------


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
                    name: limit
                    for name, limit in zip(_LEFT_JOINT_NAMES, _TEST_DQ_LIMIT)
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


def _write_hardware(tmp_path: Path, *, motion: bool = True) -> Path:
    """把测试 hardware 配置写入 tmp_path 并返回路径。"""
    hardware_path = tmp_path / "hw_left.yaml"
    hardware_path.write_text(
        yaml.safe_dump(_hw_dict(motion=motion), allow_unicode=True),
        encoding="utf-8",
    )
    return hardware_path


def _load_hardware_profile(
    tmp_path: Path, *, motion: bool = True
) -> tuple[R1DHardwareConfig, RobotProfile, Path]:
    """加载测试 hardware 配置与 R1D 左臂 profile。"""
    hardware_path = _write_hardware(tmp_path, motion=motion)
    hardware = load_r1d_hardware_config(hardware_path)
    profile = load_robot_profile(_LEFT_PROFILE_PATH)
    return hardware, profile, hardware_path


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
    arm_class: type[UnitreeR1DInterface] = UnitreeR1DInterface,
) -> _Context:
    """构造“注入 fake 传输层 + fake clock”的被测驱动（测试专用）。"""
    clock = clock if clock is not None else FakeClock()
    hardware_path = _write_hardware(tmp_path, motion=motion)
    hardware = load_r1d_hardware_config(hardware_path)
    profile = load_robot_profile(_LEFT_PROFILE_PATH)
    fake = transport if transport is not None else _FakeTransport()
    arm = arm_class(
        hardware,
        profile,
        fake,
        clock=clock,
        slot_policies=slot_policies,
        stop_confirm_dq_threshold=_STOP_DQ_THRESHOLD,
        stop_sequence_frames=1,
    )
    return _Context(arm, fake, hardware, profile, hardware_path, clock)


def _t_s(n_frames: int, dt: float = _PERIOD) -> np.ndarray:
    """构造从 0 开始的均匀时间轴。"""
    return np.arange(n_frames, dtype=np.float64) * float(dt)


def _make_bundle(
    q_model_rad: np.ndarray,
    t_s: np.ndarray,
    *,
    side: str = "left",
    joint_names: tuple[str, ...] = _LEFT_JOINT_NAMES,
    robot_id: str = "unitree_r1d",
    trajectory_source: str = "actual",
) -> R1DReplayBundle:
    """直接构造合成重演 bundle（测试专用；不写盘、不依赖 S1 产物）。"""
    q = np.asarray(q_model_rad, dtype=np.float64)
    t = np.asarray(t_s, dtype=np.float64)
    dt = float(t[1] - t[0]) if t.size > 1 else 0.0
    return R1DReplayBundle(
        schema=R1D_STAGE5_BUNDLE_SCHEMA,
        stage5_converted=True,
        robot_id=robot_id,
        side=side,  # type: ignore[arg-type]
        joint_names=tuple(joint_names),
        source_control_mode="position",
        trajectory_source=trajectory_source,  # type: ignore[arg-type]
        n_frames=int(q.shape[0]),
        original_dt_s=dt,
        original_duration_s=float(t[-1]),
        q_model_rad=q,
        t_s=t,
        dq_reference_rad_s=np.zeros_like(q),
        provenance={
            "source_generation_id": "test-generation-001",
            "source_simulation_only": True,
        },
        kinematic_summary={"q_min_rad": q.min(axis=0).tolist()},
    )


def _constant_bundle(
    model_q: np.ndarray, *, n_frames: int = 5, trajectory_source: str = "actual"
) -> R1DReplayBundle:
    """构造常值姿态 bundle（用于限位/预检用例）。"""
    q = np.tile(np.asarray(model_q, dtype=np.float64), (n_frames, 1))
    return _make_bundle(q, _t_s(n_frames), trajectory_source=trajectory_source)


def _synthetic_bundle(
    *,
    trajectory_source: str = "actual",
    ramp_joint: int = 0,
    ramp_rad: float = 0.05,
    n_frames: int = 51,
) -> R1DReplayBundle:
    """构造线性斜坡合成 bundle（时长 0.1 s，首帧等于实测锚点）。"""
    q = np.tile(_ANCHOR_MODEL, (n_frames, 1))
    q[:, ramp_joint] = _ANCHOR_MODEL[ramp_joint] + ramp_rad * np.arange(
        n_frames, dtype=np.float64
    ) / float(n_frames - 1)
    return _make_bundle(q, _t_s(n_frames), trajectory_source=trajectory_source)


def _make_config(**overrides: Any) -> R1DTrajectoryReplayConfig:
    """构造冻结测试重演配置（测试专用有限值，非实机参数）。"""
    values: dict[str, Any] = {
        "robot_id": "unitree_r1d",
        "control_period_s": _PERIOD,
        "side": "left",
        "joint_names": _LEFT_JOINT_NAMES,
        "joint_signs": _TEST_SIGNS,
        "joint_offsets_rad": _TEST_OFFSETS,
        "publish_deadline_s": 0.01,
        "tracking_error_limit_rad": 0.05,
        "position_reached_rad": 0.02,
        "stop_confirm_dq_rad_s": _STOP_DQ_THRESHOLD,
        "stop_latency_limit_s": 0.2,
        "speed_factor": 1.0,
        "sample_period_s": _SAMPLE_PERIOD,
        "max_initial_deviation_rad": 0.05,
        "pre_motion_duration_s": _SAMPLE_PERIOD,
        "stop_hold_duration_s": _SAMPLE_PERIOD,
        "source_template_path": "tests://replay_template.yaml",
        "source_template_sha256": "0" * 64,
        "source_hardware_config_path": "tests://hw_left.yaml",
        "source_hardware_config_sha256": "1" * 64,
        "frozen_at": _FROZEN_AT,
        "frozen_by": _FROZEN_BY,
    }
    values.update(overrides)
    return R1DTrajectoryReplayConfig(**values)


def _plan(
    bundle: R1DReplayBundle,
    config: R1DTrajectoryReplayConfig,
    context: _Context,
    *,
    slot_policies: dict[int, R1DSlotHold] | None = None,
) -> R1DPlannedReplayTrajectory:
    """按测试上下文执行一次重采样预检规划（不触碰驱动）。"""
    return plan_r1d_replay_trajectory(
        bundle,
        config,
        hardware=context.hardware,
        profile=context.profile,
        slot_policies=_slot_policies() if slot_policies is None else slot_policies,
    )


def _expected_send_sequence(
    bundle: R1DReplayBundle,
    config: R1DTrajectoryReplayConfig,
    context: _Context,
    anchor: np.ndarray | None = None,
) -> np.ndarray:
    """按 plan 规格计算期望发送序列（pre_motion + replay[1:]）。"""
    planned = _plan(bundle, config, context)
    start = planned.q_replay_model[0] if anchor is None else np.asarray(anchor)
    q_pre = plan_r1d_pre_motion(
        np.asarray(anchor if anchor is not None else _ANCHOR_MODEL, dtype=np.float64),
        start,
        pre_motion_duration_s=config.pre_motion_duration_s,
        control_period_s=config.control_period_s,
    )
    return np.vstack([q_pre, planned.q_replay_model[1:]])


def _run_replay(
    tmp_path: Path,
    *,
    bundle: R1DReplayBundle | None = None,
    config: R1DTrajectoryReplayConfig | None = None,
    plant: _Plant | None = None,
    transport: _PlantTransport | None = None,
    context: _Context | None = None,
    wait_until: Any = None,
    identity_overrides: dict[str, Any] | None = None,
    fail_at: int | None = None,
    fail_mode: str = "raise",
    feedback_delay_s: float = 0.0,
    attempt_name: str = "attempt-replay",
    output_dir: Path | None = None,
    slot_policies: dict[int, R1DSlotHold] | None = None,
    clock: FakeClock | None = None,
    arm_class: type[UnitreeR1DInterface] = UnitreeR1DInterface,
) -> tuple[dict[str, Any], _Context, _PlantTransport, Path]:
    """跑一次完整重演流程（fake 时钟 + 后台反馈泵）。"""
    clock = clock if clock is not None else FakeClock()
    plant = plant if plant is not None else _Plant()
    policies = _slot_policies() if slot_policies is None else slot_policies
    if context is None:
        transport = (
            transport
            if transport is not None
            else _PlantTransport(clock, plant)
        )
        context = _make_context(
            tmp_path,
            transport=transport,
            motion=True,
            slot_policies=policies,
            clock=clock,
            arm_class=arm_class,
        )
    transport = context.transport
    assert isinstance(transport, _PlantTransport)
    if identity_overrides is not None:
        context.arm.identity_overrides = identity_overrides
    if fail_at is not None:
        context.arm.fail_at = fail_at
        context.arm.fail_mode = fail_mode
    config = config if config is not None else _make_config()
    bundle = bundle if bundle is not None else _synthetic_bundle()
    out = output_dir if output_dir is not None else tmp_path / attempt_name
    done = threading.Event()
    thread = _pump(clock, transport, done, feedback_delay_s=feedback_delay_s)
    try:
        summary = run_r1d_trajectory_replay(
            context.arm,
            config,
            bundle,
            out,
            hardware=context.hardware,
            profile=context.profile,
            slot_policies=policies,
            clock=clock,
            wait_until=wait_until,
        )
    finally:
        done.set()
        thread.join(timeout=3.0)
    return summary, context, transport, out


def _read_send_rows(output_dir: Path) -> list[dict[str, str]]:
    """读取 send 日志 CSV 行。"""
    with (output_dir / "diagnostic_send_log.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle))


def _read_send_targets(output_dir: Path) -> np.ndarray:
    """读取 send 日志 CSV 的模型序目标（行优先）。"""
    rows = _read_send_rows(output_dir)
    return np.array(
        [
            [float(row[f"target_model_{index}"]) for index in range(7)]
            for row in rows
        ],
        dtype=np.float64,
    )


def _read_publish_rows(output_dir: Path) -> list[dict[str, str]]:
    """读取发布记录 CSV 行。"""
    with (output_dir / "diagnostic_publish_records.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle))


def _read_stop_publish_targets(output_dir: Path) -> np.ndarray:
    """读取成功 stop 发布行的 SDK 槽位目标（N×7，按模型序换算）。"""
    rows = _read_publish_rows(output_dir)
    targets: list[np.ndarray] = []
    for row in rows:
        if row["kind"] != "stop" or int(row["success"]) != 1:
            continue
        q_sdk = np.array(
            [float(row[f"q_sdk_{index}"]) for index in range(7)],
            dtype=np.float64,
        )
        targets.append(_slot_to_model(q_sdk))
    if not targets:
        return np.zeros((0, 7), dtype=np.float64)
    return np.vstack(targets)


def _read_summary(output_dir: Path) -> dict[str, Any]:
    """读取重演摘要 JSON。"""
    with (output_dir / R1D_REPLAY_SUMMARY_FILENAME).open(encoding="utf-8") as handle:
        return json.load(handle)


def _assert_no_home_command(output_dir: Path) -> None:
    """断言发送序列从未回零位（安全红线：失败不得追加回位/回零运动）。"""
    sends = _read_send_targets(output_dir)
    assert sends.shape[0] > 0
    zero = np.all(np.abs(sends) < 1e-12, axis=1)
    assert not bool(np.any(zero)), "发送序列出现全零目标（疑似回零位命令）"


# ---------------------------------------------------------------------------
# 1) 导入纯度：import 期不加载 SDK/MuJoCo、不起线程、不写文件
# ---------------------------------------------------------------------------


def test_module_import_is_pure(tmp_path: Path) -> None:
    """子进程导入执行器模块不得加载 SDK/MuJoCo、不得起线程或写文件。"""
    code = (
        "import json, sys, threading\n"
        "from pathlib import Path\n"
        "import src.real.r1d.trajectory_replay as module\n"
        "heavy = [name for name in sys.modules if name.split('.')[0] in "
        "('unitree_sdk2py', 'mujoco', 'cyclonedds')]\n"
        "print(json.dumps({"
        "'heavy': sorted(heavy), "
        "'threads': threading.active_count(), "
        "'files': sorted(path.name for path in Path('.').iterdir()), "
        "'public': sorted(module.__all__), "
        "}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONHOME", None)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["heavy"] == []
    assert payload["threads"] == 1
    assert payload["files"] == []
    assert "run_r1d_trajectory_replay" in payload["public"]


# ---------------------------------------------------------------------------
# 2) plan_r1d_pre_motion 单元：端点、升余弦形状、M_pre 计算、非法参数
# ---------------------------------------------------------------------------


def test_pre_motion_plan_shape_endpoint_and_cosine_profile() -> None:
    """pre_motion：M_pre 计算正确、升余弦单调、末帧精确等于目标。"""
    anchor = _ANCHOR_MODEL.copy()
    target = anchor + np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    duration = 0.02
    period = 0.002
    q_pre = plan_r1d_pre_motion(
        anchor,
        target,
        pre_motion_duration_s=duration,
        control_period_s=period,
    )
    expected_frames = int(np.ceil(duration / period))
    assert q_pre.shape == (expected_frames, 7)
    assert np.all(np.isfinite(q_pre))
    # 首帧按 s(1/M) 前进（不是直接等于锚点），位移不超过半个理论峰值的界
    step_bound = abs(float(target[0] - anchor[0])) * np.pi / (2.0 * expected_frames)
    assert abs(float(q_pre[0, 0] - anchor[0])) <= step_bound + 1e-12
    # 末帧必须**严格等于**目标（精确赋值，不是近似）
    assert np.array_equal(q_pre[-1], target)
    # 升余弦单调（逐点不减）
    assert np.all(np.diff(q_pre[:, 0]) >= -1e-15)
    # 相邻最大差 <= pi*|delta|/(2*M_pre) 量级（升余弦最大斜率 pi/2）
    deltas = np.abs(np.diff(q_pre[:, 0]))
    assert float(np.max(deltas)) <= step_bound + 1e-12


def test_pre_motion_plan_accepts_identical_anchor_and_target() -> None:
    """锚点与目标相同时 pre_motion 恒等于该姿态。"""
    anchor = _ANCHOR_MODEL.copy()
    q_pre = plan_r1d_pre_motion(
        anchor, anchor.copy(), pre_motion_duration_s=0.02, control_period_s=0.002
    )
    assert np.array_equal(q_pre, np.tile(anchor, (10, 1)))


@pytest.mark.parametrize(
    ("duration", "period", "match"),
    [
        (0.0, 0.002, "pre_motion_duration_s"),
        (-0.02, 0.002, "pre_motion_duration_s"),
        (0.02, 0.0, "control_period_s"),
        (float("nan"), 0.002, "pre_motion_duration_s"),
        (0.02, float("inf"), "control_period_s"),
    ],
)
def test_pre_motion_plan_rejects_invalid_parameters(
    duration: float, period: float, match: str
) -> None:
    """pre_motion 参数非法一律 ValueError（不静默截断）。"""
    with pytest.raises(ValueError, match=match):
        plan_r1d_pre_motion(
            _ANCHOR_MODEL,
            _ANCHOR_MODEL,
            pre_motion_duration_s=duration,
            control_period_s=period,
        )


def test_pre_motion_plan_rejects_bad_shapes() -> None:
    """pre_motion 锚点/目标形状错误抛 ValueError。"""
    with pytest.raises(ValueError):
        plan_r1d_pre_motion(
            np.zeros(6), _ANCHOR_MODEL, pre_motion_duration_s=0.02, control_period_s=0.002
        )
    with pytest.raises(ValueError):
        plan_r1d_pre_motion(
            _ANCHOR_MODEL, np.zeros(8), pre_motion_duration_s=0.02, control_period_s=0.002
        )


# ---------------------------------------------------------------------------
# 3) plan_r1d_replay_trajectory 单元：重采样时序、端点、速度指标
# ---------------------------------------------------------------------------


def test_plan_resamples_to_control_period_with_matching_endpoints(
    tmp_path: Path,
) -> None:
    """speed_factor=1.0/0.5 的帧数与时间轴符合 Resampler 语义，端点精确。"""
    hardware, profile, _ = _load_hardware_profile(tmp_path)
    bundle = _synthetic_bundle()
    policies = _slot_policies()

    config_fast = _make_config(speed_factor=1.0)
    planned_fast = plan_r1d_replay_trajectory(
        bundle, config_fast, hardware=hardware, profile=profile, slot_policies=policies
    )
    m_fast = round(bundle.original_duration_s / _PERIOD) + 1
    assert planned_fast.q_replay_model.shape == (m_fast, 7)
    assert planned_fast.t_replay_s.shape == (m_fast,)
    assert float(planned_fast.t_replay_s[0]) == 0.0
    assert float(planned_fast.t_replay_s[-1]) == pytest.approx(
        bundle.original_duration_s, abs=1e-12
    )
    assert float(planned_fast.speed_factor) == 1.0
    # 线性斜坡：重采样后逐帧应为 q0 + 0.5*t（与解析解一致）
    slope = 0.05 / bundle.original_duration_s
    expected = np.tile(_ANCHOR_MODEL, (m_fast, 1))
    expected[:, 0] = _ANCHOR_MODEL[0] + slope * planned_fast.t_replay_s
    assert np.allclose(planned_fast.q_replay_model, expected, atol=1e-12)

    config_slow = _make_config(speed_factor=0.5)
    planned_slow = plan_r1d_replay_trajectory(
        bundle, config_slow, hardware=hardware, profile=profile, slot_policies=policies
    )
    m_slow = round(bundle.original_duration_s / 0.5 / _PERIOD) + 1
    assert planned_slow.q_replay_model.shape == (m_slow, 7)
    assert float(planned_slow.t_replay_s[-1]) == pytest.approx(
        bundle.original_duration_s / 0.5, abs=1e-12
    )
    # 端点必须来自真实采样点（不外推）
    assert np.allclose(planned_slow.q_replay_model[0], bundle.q_model_rad[0], atol=1e-12)
    assert np.allclose(
        planned_slow.q_replay_model[-1], bundle.q_model_rad[-1], atol=1e-12
    )


def test_plan_velocity_metrics_and_arrays_readonly(tmp_path: Path) -> None:
    """SDK 侧峰值速度/利用率/建议 speed_factor 与手算一致，数组只读。"""
    hardware, profile, _ = _load_hardware_profile(tmp_path)
    n_frames = 6
    dt = 0.02
    q = np.tile(_ANCHOR_MODEL, (n_frames, 1))
    step_vec = np.zeros(7)
    step_vec[0] = 0.01  # 0.01 rad / 0.02 s = 0.5 rad/s（关节 0 的 dq 限值 2.0）
    step_vec[6] = 0.03  # 0.03 rad / 0.02 s = 1.5 rad/s（关节 6 的 dq 限值 5.0）
    for index in range(n_frames):
        q[index] = q[index] + step_vec * index
    bundle = _make_bundle(q, np.arange(n_frames) * dt)

    planned = plan_r1d_replay_trajectory(
        bundle,
        _make_config(speed_factor=1.0),
        hardware=hardware,
        profile=profile,
        slot_policies=_slot_policies(),
    )
    # 线性斜坡：重采样步长 = step_vec * (period/dt)
    expected_peak_dq = max(abs(step_vec[0]) / dt, abs(step_vec[6]) / dt)
    assert float(planned.max_abs_sdk_dq_rad_s) == pytest.approx(
        expected_peak_dq, rel=1e-9
    )
    expected_ratio = max(
        (abs(step_vec[0]) / dt) / _TEST_DQ_LIMIT[0],
        (abs(step_vec[6]) / dt) / _TEST_DQ_LIMIT[6],
    )
    assert float(planned.dq_utilization_ratio) == pytest.approx(
        expected_ratio, rel=1e-9
    )
    assert float(planned.suggested_max_speed_factor) == pytest.approx(
        min(1.0, 1.0 / max(expected_ratio, 1e-12)), rel=1e-9
    )
    assert float(planned.suggested_max_speed_factor) <= 1.0
    assert planned.q_replay_model.flags.writeable is False
    assert planned.t_replay_s.flags.writeable is False
    with pytest.raises(ValueError):
        planned.q_replay_model[0, 0] = 0.0


# ---------------------------------------------------------------------------
# 4) 连接前零副作用预检（Review Focus 1）
# ---------------------------------------------------------------------------


def _expect_precheck_no_side_effects(
    tmp_path: Path,
    *,
    bundle: R1DReplayBundle,
    config: R1DTrajectoryReplayConfig,
    context: _Context,
    output_name: str = "attempt-precheck",
) -> str:
    """断言 run 的预检拒绝发生在目录/连接/发布之前，并返回错误消息。"""
    output_dir = tmp_path / output_name
    with pytest.raises(R1DTrajectoryPrecheckError) as excinfo:
        run_r1d_trajectory_replay(
            context.arm,
            config,
            bundle,
            output_dir,
            hardware=context.hardware,
            profile=context.profile,
            slot_policies=_slot_policies(),
            clock=context.clock,
        )
    transport = context.transport
    assert transport.open_count == 0
    assert transport.acquire_count == 0
    assert transport.publish_count == 0
    assert not output_dir.exists()
    return str(excinfo.value)


def test_precheck_rejects_sdk_position_bound_violation(tmp_path: Path) -> None:
    """模型系看似在范围内但 SDK 侧超限（手性/偏置）→ 连接前拒绝。"""
    context = _make_context(tmp_path, transport=_EventTransport(FakeClock()), motion=True, slot_policies=_slot_policies())
    model_q = _ANCHOR_MODEL.copy()
    model_q[5] = -1.2  # sdk = -(-1.2) + 0.4 = 1.6 > 1.5
    bundle = _constant_bundle(model_q)
    message = _expect_precheck_no_side_effects(
        tmp_path, bundle=bundle, config=_make_config(), context=context
    )
    assert "left_wrist_pitch_joint" in message


def test_precheck_speed_violation_suggests_safe_speed_factor(
    tmp_path: Path,
) -> None:
    """重采样后隐含速度超 dq 限值 → 拒绝且消息含超速比与建议 speed_factor。"""
    context = _make_context(tmp_path, transport=_EventTransport(FakeClock()), motion=True, slot_policies=_slot_policies())
    n_frames = 5
    q = np.tile(_ANCHOR_MODEL, (n_frames, 1))
    q[:, 0] = _ANCHOR_MODEL[0] + 0.05 * np.arange(n_frames)
    bundle = _make_bundle(q, _t_s(n_frames, dt=0.002))
    message = _expect_precheck_no_side_effects(
        tmp_path, bundle=bundle, config=_make_config(), context=context
    )
    assert "建议安全 speed_factor" in message
    assert "left_shoulder_pitch_joint" in message
    # 建议值必须落在 (0, 当前 speed_factor]
    suggestion = float(message.split("建议安全 speed_factor ≈")[1].split("（")[0])
    assert 0.0 < suggestion <= 1.0


def test_precheck_rejects_slot_policy_coverage_gaps(tmp_path: Path) -> None:
    """28 个非目标槽位缺失覆盖/覆盖目标槽位 → 连接前拒绝。"""
    hardware, profile, _ = _load_hardware_profile(tmp_path)
    bundle = _synthetic_bundle()
    config = _make_config()

    missing = _slot_policies()
    # 删除一个非目标槽位的显式策略（槽位 0 恒不在左臂目标槽位集内）。
    del missing[0]
    with pytest.raises(R1DTrajectoryPrecheckError, match="槽位"):
        plan_r1d_replay_trajectory(
            bundle, config, hardware=hardware, profile=profile, slot_policies=missing
        )

    overlap = _slot_policies()
    overlap[_LEFT_SLOTS[0]] = _explicit_hold(_LEFT_SLOTS[0])
    with pytest.raises(R1DTrajectoryPrecheckError, match="槽位"):
        plan_r1d_replay_trajectory(
            bundle, config, hardware=hardware, profile=profile, slot_policies=overlap
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "bundle_side",
        "bundle_joint_order",
        "bundle_robot_id",
        "config_side",
        "config_joint_order",
        "config_period",
        "config_signs",
        "config_offsets",
    ],
)
def test_precheck_rejects_identity_mismatch(
    tmp_path: Path, mutation: str
) -> None:
    """bundle/config/hardware 身份、周期、冻结校准不一致 → PrecheckError 且零副作用。"""
    context = _make_context(
        tmp_path, transport=_EventTransport(FakeClock()), motion=True, slot_policies=_slot_policies()
    )
    bundle = _synthetic_bundle()
    config = _make_config()
    if mutation == "bundle_side":
        bundle = replace(bundle, side="right")
    elif mutation == "bundle_joint_order":
        bundle = replace(bundle, joint_names=tuple(reversed(_LEFT_JOINT_NAMES)))
    elif mutation == "bundle_robot_id":
        bundle = replace(bundle, robot_id="rm65")
    elif mutation == "config_side":
        config = replace(config, side="right")
    elif mutation == "config_joint_order":
        config = replace(config, joint_names=tuple(reversed(_LEFT_JOINT_NAMES)))
    elif mutation == "config_period":
        config = replace(config, control_period_s=2.0 * _PERIOD)
    elif mutation == "config_signs":
        config = replace(config, joint_signs=tuple(-value for value in _TEST_SIGNS))
    else:
        config = replace(
            config, joint_offsets_rad=tuple(value + 0.01 for value in _TEST_OFFSETS)
        )
    message = _expect_precheck_no_side_effects(
        tmp_path, bundle=bundle, config=config, context=context
    )
    assert message


def test_precheck_rejects_arm_binding_mismatch_zero_side_effects(
    tmp_path: Path,
) -> None:
    """配置与驱动身份快照不一致 → PrecheckError，仍零目录零连接零发布。"""
    context = _make_context(
        tmp_path,
        transport=_EventTransport(FakeClock()),
        motion=True,
        slot_policies=_slot_policies(),
        arm_class=_IdentityForgedArm,
    )
    context.arm.identity_overrides = {
        "joint_signs": tuple(-value for value in _TEST_SIGNS),
        "joint_offsets_rad": _TEST_OFFSETS,
    }
    _expect_precheck_no_side_effects(
        tmp_path,
        bundle=_synthetic_bundle(),
        config=_make_config(),
        context=context,
        output_name="attempt-binding",
    )


# ---------------------------------------------------------------------------
# 5) run 输入校验：非 CLOSED/目录已存在/类型错误
# ---------------------------------------------------------------------------


def test_run_rejects_non_closed_arm_before_connecting(tmp_path: Path) -> None:
    """输入驱动必须 CLOSED（本模块拥有连接→清理生命周期）。"""
    context = _make_context(
        tmp_path, transport=_EventTransport(FakeClock()), motion=True, slot_policies=_slot_policies()
    )
    assert context.arm.connect()
    output_dir = tmp_path / "attempt-running-arm"
    with pytest.raises(RuntimeError, match="CLOSED"):
        run_r1d_trajectory_replay(
            context.arm,
            _make_config(),
            _synthetic_bundle(),
            output_dir,
            hardware=context.hardware,
            profile=context.profile,
            slot_policies=_slot_policies(),
            clock=context.clock,
        )
    assert not output_dir.exists()
    assert context.transport.publish_count == 0
    context.arm.disconnect()


def test_run_rejects_existing_output_dir_without_connecting(
    tmp_path: Path,
) -> None:
    """输出目录已存在 → FileExistsError，且零连接零发布。"""
    context = _make_context(
        tmp_path, transport=_EventTransport(FakeClock()), motion=True, slot_policies=_slot_policies()
    )
    output_dir = tmp_path / "attempt-exists"
    output_dir.mkdir()
    with pytest.raises(FileExistsError):
        run_r1d_trajectory_replay(
            context.arm,
            _make_config(),
            _synthetic_bundle(),
            output_dir,
            hardware=context.hardware,
            profile=context.profile,
            slot_policies=_slot_policies(),
            clock=context.clock,
        )
    assert context.transport.open_count == 0
    assert context.transport.publish_count == 0


def test_run_rejects_wrong_input_types(tmp_path: Path) -> None:
    """arm/config/bundle/output_dir 类型错误一律 TypeError（不建目录）。"""
    context = _make_context(
        tmp_path, transport=_EventTransport(FakeClock()), motion=True, slot_policies=_slot_policies()
    )
    config = _make_config()
    bundle = _synthetic_bundle()
    kwargs: dict[str, Any] = {
        "hardware": context.hardware,
        "profile": context.profile,
        "slot_policies": _slot_policies(),
        "clock": context.clock,
    }
    with pytest.raises(TypeError):
        run_r1d_trajectory_replay(
            object(), config, bundle, tmp_path / "bad-arm", **kwargs
        )
    with pytest.raises(TypeError):
        run_r1d_trajectory_replay(
            context.arm, object(), bundle, tmp_path / "bad-config", **kwargs
        )
    with pytest.raises(TypeError):
        run_r1d_trajectory_replay(
            context.arm, config, object(), tmp_path / "bad-bundle", **kwargs
        )
    with pytest.raises(TypeError):
        run_r1d_trajectory_replay(
            context.arm, config, bundle, "not-a-path", **kwargs
        )
    for name in ("bad-arm", "bad-config", "bad-bundle"):
        assert not (tmp_path / name).exists()
    assert context.transport.open_count == 0


# ---------------------------------------------------------------------------
# 6) pass 闭环（含 desired 来源 smoke）
# ---------------------------------------------------------------------------


def test_pass_closed_loop_track_plant(tmp_path: Path) -> None:
    """track 形态替身 + 冻结测试配置 → pass、相位非空、帧数正确、产物齐全。"""
    summary, context, transport, output_dir = _run_replay(tmp_path)
    try:
        assert summary["schema"] == R1D_REPLAY_SUMMARY_SCHEMA
        assert summary["verdict"] == "pass", summary["reasons"]
        assert summary["motion_executed"] is True
        assert summary["replay_semantics"]["speed_factor"] == 1.0
        assert summary["bundle"]["trajectory_source"] == "actual"
        phases = summary["phases"]
        assert phases["pre_motion"] is not None
        assert phases["replay"] is not None
        assert phases["pre_motion"]["name"] == "pre_motion"
        assert phases["replay"]["name"] == "replay"
        assert summary["checks"]["stop"]["passed"] is True
        assert summary["initial_alignment"]["within_limit"] is True
        assert summary["initial_alignment"]["max_abs_deviation_rad"] is not None

        # 帧数：pre_motion M_pre 帧 + replay 段 M-1 帧（首帧不重复发）
        bundle = _synthetic_bundle()
        config = _make_config()
        expected = _expected_send_sequence(bundle, config, context)
        sends = _read_send_targets(output_dir)
        assert sends.shape == expected.shape
        assert np.allclose(sends, expected, atol=1e-12)
        assert [int(row["step"]) for row in _read_send_rows(output_dir)] == list(
            range(expected.shape[0])
        )
        m_pre = int(np.ceil(config.pre_motion_duration_s / config.control_period_s))
        assert phases["pre_motion"]["n_send_rows"] == m_pre
        assert phases["replay"]["n_send_rows"] == expected.shape[0] - m_pre

        # 生命周期：恰一次 activate、最终 CLOSED
        assert transport.acquire_count == 1
        assert transport.open_count == 1
        assert context.arm.get_status().phase == "CLOSED"

        # 产物 6 + 1 文件
        artifacts = summary["artifacts"]
        assert artifacts is not None
        expected_files = {
            "publish_csv": "diagnostic_publish_records.csv",
            "samples_csv": "diagnostic_samples.csv",
            "send_csv": "diagnostic_send_log.csv",
            "npz": "diagnostic_raw.npz",
            "sdk_events_csv": "sdk_call_events.csv",
            "sdk_payloads_npz": "sdk_publish_payloads.npz",
            "replay_summary": R1D_REPLAY_SUMMARY_FILENAME,
        }
        for key, name in expected_files.items():
            assert artifacts[key] == name
            assert (output_dir / name).is_file()
        written = _read_summary(output_dir)
        assert written["verdict"] == "pass"
        assert written["schema"] == R1D_REPLAY_SUMMARY_SCHEMA
    finally:
        context.arm.disconnect()


def test_desired_trajectory_source_smoke(tmp_path: Path) -> None:
    """bundle.trajectory_source=desired 与 actual 走同一执行/判定路径（smoke）。"""
    summary, context, _transport, output_dir = _run_replay(
        tmp_path, bundle=_synthetic_bundle(trajectory_source="desired")
    )
    try:
        assert summary["verdict"] == "pass", summary["reasons"]
        assert summary["bundle"]["trajectory_source"] == "desired"
        assert summary["replay_semantics"]["trajectory_source"] == "desired"
        assert (output_dir / R1D_REPLAY_SUMMARY_FILENAME).is_file()
    finally:
        context.arm.disconnect()


# ---------------------------------------------------------------------------
# 7) 起始偏差超限：不 activate、零发布，但摘要/产物仍写出
# ---------------------------------------------------------------------------


def test_initial_deviation_exceeded_does_not_activate(tmp_path: Path) -> None:
    """起始偏差超限 → fail、motion_executed=False、activate/publish 0。"""
    model_q = _ANCHOR_MODEL.copy()
    model_q[0] += 0.02
    bundle = _constant_bundle(model_q)
    summary, context, transport, output_dir = _run_replay(
        tmp_path,
        bundle=bundle,
        config=_make_config(max_initial_deviation_rad=0.001),
        attempt_name="attempt-deviation",
    )
    try:
        assert summary["verdict"] == "fail"
        assert summary["motion_executed"] is False
        assert transport.acquire_count == 0
        assert transport.publish_count == 0
        assert any("初始偏差" in reason for reason in summary["reasons"])
        assert (output_dir / R1D_REPLAY_SUMMARY_FILENAME).is_file()
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


# ---------------------------------------------------------------------------
# 8) Review Focus 3：pre_motion 合流预检失败 → activate 0、publish 0
# ---------------------------------------------------------------------------


def test_pre_motion_preflight_failure_blocks_activation(tmp_path: Path) -> None:
    """pre_motion 升余弦峰值步长超 dq 限值 → 不 activate、零发布、摘要 fail。"""
    model_q = _ANCHOR_MODEL.copy()
    model_q[0] += 0.02
    bundle = _constant_bundle(model_q)
    config = _make_config(
        pre_motion_duration_s=_PERIOD,  # M_pre=1：一步走完 0.02 rad，远超 0.004
        max_initial_deviation_rad=0.05,
    )
    summary, context, transport, output_dir = _run_replay(
        tmp_path,
        bundle=bundle,
        config=config,
        attempt_name="attempt-pre-motion",
    )
    try:
        assert summary["verdict"] == "fail"
        assert summary["motion_executed"] is False
        assert transport.acquire_count == 0
        assert transport.publish_count == 0
        reason_text = "；".join(summary["reasons"])
        assert "pre_motion" in reason_text or "预检" in reason_text
        assert (output_dir / R1D_REPLAY_SUMMARY_FILENAME).is_file()
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


# ---------------------------------------------------------------------------
# 9) Review Focus 4：执行中失败立即停止、绝不回位/回零
# ---------------------------------------------------------------------------


def test_publish_failure_stops_sending_and_keeps_no_home_command(
    tmp_path: Path,
) -> None:
    """发布阶段异常（驱动锁存故障）→ fail、停止发送、不追加回位命令。"""
    clock = FakeClock()
    transport = _FaultTransport(clock, _Plant())
    summary, context, _transport, output_dir = _run_replay(
        tmp_path,
        transport=transport,
        clock=clock,
        attempt_name="attempt-publish-fault",
    )
    try:
        assert summary["verdict"] in ("fail", "aborted")
        assert summary["reasons"]
        _assert_no_home_command(output_dir)
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


def test_send_exception_stops_sending_and_stop_anchors_measured_pose(
    tmp_path: Path,
) -> None:
    """发送异常 → 立即停止；停止帧锚定实测姿态而非初始锚点。"""
    summary, context, _transport, output_dir = _run_replay(
        tmp_path,
        fail_at=40,
        arm_class=_InjectingArm,
        attempt_name="attempt-send-exception",
    )
    try:
        assert summary["verdict"] in ("fail", "aborted")
        assert any("发送异常" in reason for reason in summary["reasons"])
        sends = _read_send_targets(output_dir)
        assert sends.shape[0] == 39
        expected = _expected_send_sequence(
            _synthetic_bundle(), _make_config(), context
        )
        assert np.allclose(sends, expected[:39], atol=1e-12)
        _assert_no_home_command(output_dir)
        # 最后一次已接受目标约在 anchor+0.029；停止帧必须在其附近而非回到锚点
        last_target = sends[-1]
        stop_targets = _read_stop_publish_targets(output_dir)
        assert stop_targets.shape[0] >= 1
        stop_target = stop_targets[-1]
        assert float(np.max(np.abs(stop_target - last_target))) < 0.005
        assert float(np.max(np.abs(stop_target - _ANCHOR_MODEL))) > 0.02
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


def test_phase_left_active_stops_sending(tmp_path: Path) -> None:
    """发送中驱动离开 ACTIVE（注入提前缓停）→ 不再发送后续帧、摘要 fail。"""
    summary, context, _transport, output_dir = _run_replay(
        tmp_path,
        fail_at=40,
        fail_mode="phase",
        arm_class=_InjectingArm,
        attempt_name="attempt-phase-change",
    )
    try:
        assert summary["verdict"] in ("fail", "aborted")
        rows = _read_send_rows(output_dir)
        assert len(rows) == 40
        assert int(rows[-1]["code"]) != 0
        _assert_no_home_command(output_dir)
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


def test_keyboard_interrupt_marks_aborted(tmp_path: Path) -> None:
    """KeyboardInterrupt → aborted 优先于 fail；已有发送证据保留、不追加回位。"""
    clock = FakeClock()
    wait_until = _InterruptingWait(clock, limit=25)
    summary, context, _transport, output_dir = _run_replay(
        tmp_path,
        wait_until=wait_until,
        clock=clock,
        attempt_name="attempt-interrupt",
    )
    try:
        assert summary["verdict"] == "aborted"
        assert summary["motion_executed"] is True
        assert any("用户中断" in reason for reason in summary["reasons"])
        sends = _read_send_targets(output_dir)
        assert 0 < sends.shape[0] < 60
        _assert_no_home_command(output_dir)
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


def test_stop_unconfirmed_with_fast_dq_fails(tmp_path: Path) -> None:
    """反馈速度恒高 → 停止未确认 → fail。"""
    summary, context, _transport, output_dir = _run_replay(
        tmp_path,
        plant=_Plant(mode="fast_dq"),
        attempt_name="attempt-fast-dq",
    )
    try:
        assert summary["verdict"] == "fail"
        assert summary["checks"]["stop"]["stop_confirmed"] is not True
        assert any("停止" in reason for reason in summary["reasons"])
        _assert_no_home_command(output_dir)
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


def test_stale_feedback_fails(tmp_path: Path) -> None:
    """反馈接收时刻持续滞后 → 过时/到位判定不可通过 → fail。"""
    summary, context, _transport, _output_dir = _run_replay(
        tmp_path,
        feedback_delay_s=0.05,
        attempt_name="attempt-stale",
    )
    try:
        assert summary["verdict"] == "fail"
        assert summary["reasons"]
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


@pytest.mark.parametrize("mode", ["ignore", "reverse", "drift"])
def test_tracking_plant_failures_are_reported(
    tmp_path: Path, mode: str
) -> None:
    """反馈不动/反向/漂移 → 证据行真实、窗口有效，但判定 fail。"""
    summary, context, _transport, output_dir = _run_replay(
        tmp_path,
        plant=_Plant(mode=mode),
        attempt_name=f"attempt-{mode}",
    )
    try:
        assert summary["verdict"] == "fail"
        assert summary["motion_executed"] is True
        assert summary["phases"]["replay"] is not None
        sends = _read_send_targets(output_dir)
        assert sends.shape[0] == 60
        _assert_no_home_command(output_dir)
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()


# ---------------------------------------------------------------------------
# 10) 写盘失败：pass 降级 fail、artifact_write_error 存在
# ---------------------------------------------------------------------------


def test_artifact_write_failure_downgrades_pass_to_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """产物写盘抛 OSError → pass 降级 fail 且摘要记录 artifact_write_error。"""
    def _fail_write(*args: Any, **kwargs: Any) -> dict[str, str]:
        raise OSError("注入产物写盘失败（测试用）")

    monkeypatch.setattr(_replay_module, "write_acceptance_artifacts", _fail_write)
    summary, context, _transport, output_dir = _run_replay(
        tmp_path, attempt_name="attempt-write-failure"
    )
    try:
        assert summary["verdict"] == "fail"
        assert summary["artifacts"] is None
        assert "artifact_write_error" in summary
        assert "写盘失败" in str(summary["artifact_write_error"])
        written = _read_summary(output_dir)
        assert written["verdict"] == "fail"
        assert "artifact_write_error" in written
        assert context.arm.get_status().phase == "CLOSED"
    finally:
        context.arm.disconnect()
