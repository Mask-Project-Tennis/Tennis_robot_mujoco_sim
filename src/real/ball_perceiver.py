"""球感知器：设备采样边界 → 观测门控（接纳一次样本 + 只读查询）。

职责边界（与 S2 感知合同一致）：

- :meth:`BallPerceiver.observe` 是球观测进入估计链的唯一入口：轮询
  :class:`~src.real.ball_sensor.BallSensor` 的最新样本，用设备时间戳判断
  「是否为新样本」，把仅位置样本交给
  :class:`~src.perception.ball_obs_gate.BallObservationGate` 接纳一次。重复
  设备时间戳复用同一 ``sample_id``，由门控去重（不二次融合、不消耗噪声）；
  新时间戳才生成新 ``sample_id``。
- :meth:`BallPerceiver.estimate_at` 是纯查询：直接以本回合时域查询门控快照，
  返回带 ``source`` 标记的 :class:`~src.perception.types.BallEstimate`；不触发
  观测、不推进后验。
- :meth:`BallPerceiver.get_latest_filtered` 只是最近一次查询/后验的
  ``(pos, vel)`` 薄读，供旧的 tuple 消费者读取，不触发新观测。

时间与坐标合同（未知映射不得默认有效）：

- **时间映射必须由调用方显式提供**：``device_time_offset`` 为 ``None`` 时设备
  时域未知，感知器只记录设备采样依据（``last_device_timestamp`` /
  ``last_received_at``），不把观测送入门控/估计器，``estimate_at`` 返回
  ``None`` 且 ``unavailable_reason="time_mapping_unknown"``。不再从首帧
  ``device_ts - now`` 自行推断偏移（那是把未知时钟假定为有效）。
- 显式提供 ``device_time_offset`` 时，观测时刻 = 设备时间戳 + 偏移；本回合
  时刻 ``e`` 对应设备时刻 ``e - device_time_offset``。适配边界只做常数偏移，
  不估计时钟频率、延迟或外参标定。
- **位置坐标系必须显式声明**：只有 ``position_frame == "world"`` 才认为位置
  可用；其他取值或 ``None`` 都视为未知坐标系，``estimate_at`` 返回 ``None``
  且 ``unavailable_reason="position_frame_unknown"``。
- 设备时间戳缺失时 ``unavailable_reason="device_time_unavailable"``，同样不猜
  时间、不初始化估计链。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.perception.ball_estimator import BallEstimator
from src.perception.ball_obs_gate import BallObservationGate
from src.perception.types import BallEstimate, BallObservation
from src.real.ball_sensor import BallSensor

logger = logging.getLogger(__name__)


class BallPerceiver:
    """球感知器 — 设备采样边界：显式映射下接纳一次样本，查询只读。

    内部持有 :class:`BallObservationGate`：``obs_freq=0`` 表示不做额外的频率
    门控（每个到达的新样本都算观测窗口，采样节奏由传感器数据到达决定），
    ``rng=None`` 表示真机路径不注入人工观测噪声（传感器测量本身已含噪声）。

    ``estimator_config`` 中的位置测量标准差同时作为**测量**噪声来源：
    ``pos_noise_std`` / ``pos_noise_xyz`` 传给门控的 ``measured_pos_std`` /
    ``measured_pos_std_xyz``，由门控按真实采样间隔做位置差分并设置差分速度
    观测噪声（``σ_v = σ_p·√2/Δt_obs``），不注入人工噪声、不消耗 RNG。

    Args:
        sensor: 球传感器（提供 ``get_latest()`` / ``is_running``）。
        estimator_config: :class:`BallEstimator` 参数字典（``pos_noise_std`` /
            ``vel_noise_std`` / ``pos_noise_xyz`` / ``vel_noise_xyz`` 等），
            原样传给内部 KF；位置噪声同时作为门控的测量标准差。
        dt: 参考观测间隔（s），同时作为 KF 过程噪声参考格距。
        device_time_offset: 设备时域 → 本回合时域的常数偏移（s），
            ``episode_time = device_ts + offset``；``None`` 表示映射未知
            （未知映射不得默认有效，不会从首帧推断）。
        position_frame: 位置坐标系声明；只有 ``"world"`` 才认为位置可用，
            其他取值或 ``None`` 视为未知坐标系。
    """

    def __init__(
        self,
        sensor: BallSensor,
        estimator_config: dict[str, Any] | None = None,
        dt: float = 0.005,
        device_time_offset: float | None = None,
        position_frame: str | None = None,
    ) -> None:
        """初始化球感知器。

        Args:
            sensor: 球传感器实例。
            estimator_config: KF 参数字典；``None`` 表示使用默认参数。
            dt: 参考观测间隔（s）。
            device_time_offset: 显式设备时域偏移（s）；``None`` 表示未知映射。
            position_frame: 显式位置坐标系；仅 ``"world"`` 认为位置可用。

        Raises:
            ValueError: ``device_time_offset`` 不是有限值。
        """
        self._sensor = sensor
        self._dt = float(dt)

        config: dict[str, Any] = dict(estimator_config or {})
        self._estimator = BallEstimator(dt=self._dt, **config)

        # 测量标准差来源：把 KF 配置里的位置测量噪声作为门控的测量标准差
        # （门控据此做位置差分的动态速度 R），不是注入人工噪声。
        measured_pos_std = config.get("pos_noise_std")
        measured_pos_xyz = config.get("pos_noise_xyz")
        measured_pos_std_value: float | None = (
            None if measured_pos_std is None else float(measured_pos_std)
        )
        measured_pos_xyz_value: tuple[float, float, float] | None = None
        if measured_pos_xyz is not None:
            std_x, std_y, std_z = measured_pos_xyz
            measured_pos_xyz_value = (float(std_x), float(std_y), float(std_z))

        # 观测门控：真机采样边界自己决定接纳节奏（obs_freq=0 关频率门控），
        # 不加人工观测噪声（noise 全 0、rng=None），后验由显式时间 KF 维护。
        self._gate = BallObservationGate(
            obs_freq=0.0,
            physics_dt=self._dt,
            noise_pos=0.0,
            noise_vel=0.0,
            kf=self._estimator,
            rng=None,
            measured_pos_std=measured_pos_std_value,
            measured_pos_std_xyz=measured_pos_xyz_value,
        )

        # 显式声明的映射（不随 reset 改变，也不从样本推断）。
        if device_time_offset is not None:
            offset_value = float(device_time_offset)
            if not np.isfinite(offset_value):
                raise ValueError(
                    f"device_time_offset 必须为有限值，实际 {device_time_offset!r}"
                )
            self._device_time_offset: float | None = offset_value
        else:
            self._device_time_offset = None
        self._position_frame: str | None = position_frame

        # 样本身份：代次在 reset 时递增，序号在代次内单调增长。
        self._generation: int = 0
        self._sample_seq: int = 0
        # 最近一次轮询到的设备时间戳（仅用于「是否为新样本」判定与审计）。
        self._last_device_ts: float | None = None
        # 最近一次新样本到达时的主机接收时刻（映射未知时也记录，作为接收依据）。
        self._last_received_at: float | None = None
        # 最近一次查询/后验的 (pos, vel) 薄读缓存（不参与控制决策）。
        self._latest: (
            tuple[NDArray[np.floating], NDArray[np.floating]] | None
        ) = None
        self._unavailable_reason: str | None = "no_observation"

    # ── 采样边界：唯一接纳入口 ──

    def observe(self, *, now: float) -> None:
        """轮询传感器并接纳一个样本（若它是新样本且映射已知）。

        轮询 ``sensor.get_latest()``：

        - 位置为 ``None``：无新数据，不改变估计链；
        - 设备时间戳为 ``None``：时钟未知，不初始化映射、不猜时间，
          记 ``unavailable_reason="device_time_unavailable"``；
        - 时间戳与上次相同：同一设备样本，复用同一 ``sample_id`` 交给门控
          去重（门控忽略，不二次融合、不消耗噪声）；
        - 新时间戳：记录设备采样与主机接收依据；若显式时间映射未知则只记录
          依据、不送入估计器（``time_mapping_unknown``）；若位置坐标系未显式
          声明为 ``"world"`` 同样不送入估计器（``position_frame_unknown``）；
          两者都已知时才构造仅位置观测（``velocity=None``，
          ``velocity_source="difference"``）交给门控，由门控按真实采样间隔做
          位置差分并维护速度观测噪声。

        Args:
            now: 主机当前时刻（s）；映射未知时作为接收依据记录，不作为采样
                时刻使用。

        Raises:
            ValueError: ``now`` 不是有限值。
        """
        now_value = float(now)
        if not np.isfinite(now_value):
            raise ValueError(f"now 必须为有限值，实际 {now!r}")

        pos, device_ts = self._sensor.get_latest()
        if pos is None:
            # 无数据（未启动或尚无样本）：保持历史后验，当前不交付新观测。
            self._unavailable_reason = "no_sensor_sample"
            return
        if device_ts is None or not np.isfinite(float(device_ts)):
            # 设备时钟未知：不得默认有效，也不得用主机时刻冒充设备时刻。
            self._unavailable_reason = "device_time_unavailable"
            logger.debug("BallPerceiver: 设备时间戳未知，跳过本次样本（不猜时间）")
            return

        device_ts_value = float(device_ts)
        if self._last_device_ts is not None and (
            device_ts_value == self._last_device_ts
        ):
            # 同一设备样本：复用同一身份，让门控自己判重（不推进任何基准）。
            sample_id = (self._generation, self._sample_seq)
        else:
            self._last_device_ts = device_ts_value
            self._sample_seq += 1
            self._last_received_at = now_value
            sample_id = (self._generation, self._sample_seq)

        if self._device_time_offset is None:
            # 映射未显式提供：只记录设备采样/接收依据，不初始化估计链，
            # 更不能把接收时刻当作采样对应时刻。
            self._unavailable_reason = "time_mapping_unknown"
            logger.debug(
                "BallPerceiver: 设备→回合时间映射未知（device_ts=%s），"
                "不送入估计器",
                device_ts_value,
            )
            return
        if self._position_frame != "world":
            # 位置坐标系未显式声明为世界系：位置不可用，不送入估计器。
            self._unavailable_reason = "position_frame_unknown"
            logger.debug(
                "BallPerceiver: 位置坐标系未知（position_frame=%r），"
                "不送入估计器",
                self._position_frame,
            )
            return

        observation = BallObservation(
            sample_id=sample_id,
            observed_at=device_ts_value + self._device_time_offset,
            position=np.asarray(pos, dtype=np.float64).copy(),
            velocity=None,
            velocity_source="difference",
        )
        self._gate.observe(observation)
        # 门控的诊断原因（warming up / 乱序等）如实上抛；被接纳后为 None。
        self._unavailable_reason = self._gate.unavailable_reason
        self._refresh_latest()

    # ── 纯查询 ──

    def estimate_at(self, state_at: float) -> BallEstimate | None:
        """只读查询本回合 ``state_at`` 时刻的球估计（不触发观测）。

        观测在接纳时已按显式偏移换算到本回合时域，因此查询直接用
        ``state_at`` 读取门控快照（不再做时域换算）。

        以下情况返回 ``None``（当前不可用，但历史后验保留）：

        - 传感器未运行（``BallSensor.is_running`` 为 ``False``）；
        - 设备时间戳→本回合时域的映射未知（``device_time_offset`` 未显式提供）；
        - 位置坐标系未显式声明为世界系（``position_frame != "world"``）；
        - 查询时刻早于最后已接纳观测（不反演后验、不猜）；
        - 门控尚无可用后验（未观测或速度 warming up）。

        Args:
            state_at: 本回合时域的查询时刻（s）。

        Returns:
            估计快照；当前不可用时返回 ``None``。

        Raises:
            ValueError: ``state_at`` 不是有限值。
        """
        state_at_value = float(state_at)
        if not np.isfinite(state_at_value):
            raise ValueError(f"state_at 必须为有限值，实际 {state_at!r}")

        if not self._sensor.is_running:
            self._unavailable_reason = "sensor_not_running"
            return None
        if self._device_time_offset is None:
            self._unavailable_reason = "time_mapping_unknown"
            return None
        if self._position_frame != "world":
            self._unavailable_reason = "position_frame_unknown"
            return None

        last_observed_at = self._gate.last_observation_time
        if last_observed_at is not None and state_at_value < last_observed_at:
            # 查询时刻早于最后已接纳观测：只读查询不反演后验，也不返回未来状态。
            self._unavailable_reason = "query_before_last_observation"
            return None

        estimate = self._gate.estimate_at(state_at_value)
        if estimate is None:
            self._unavailable_reason = self._gate.unavailable_reason
            return None

        self._latest = (
            np.array(estimate.position, dtype=np.float64, copy=True),
            np.array(estimate.velocity, dtype=np.float64, copy=True),
        )
        self._unavailable_reason = None
        return estimate

    # ── 薄读与生命周期 ──

    def get_latest_filtered(
        self,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]] | None:
        """薄读最近一次查询/后验的 ``(pos, vel)``（不触发新观测）。

        保留给仍消费 tuple 的旧调用者读取历史后验；不得作为新的观测入口。

        Returns:
            ``(pos, vel)`` 或 ``None``（尚未出现可用后验）。
        """
        return self._latest

    @property
    def unavailable_reason(self) -> str | None:
        """当前不可用原因（只读诊断）；有可用后验时为 ``None``。"""
        return self._unavailable_reason

    @property
    def last_observation_time(self) -> float | None:
        """最后已接纳观测在**本回合时域**的时刻；未曾接纳时为 ``None``。"""
        return self._gate.last_observation_time

    @property
    def last_device_timestamp(self) -> float | None:
        """最近一次新设备样本的原始设备时间戳（映射未知时也记录）。"""
        return self._last_device_ts

    @property
    def last_received_at(self) -> float | None:
        """最近一次新设备样本到达时的主机接收时刻（s）。"""
        return self._last_received_at

    def reset(self) -> None:
        """重置感知器（新 episode 时调用，递增样本身份代次）。

        显式声明的 ``device_time_offset`` / ``position_frame`` 保持不变；
        采样依据与后验清空。
        """
        self._gate.reset()
        self._generation += 1
        self._sample_seq = 0
        self._last_device_ts = None
        self._last_received_at = None
        self._latest = None
        self._unavailable_reason = "no_observation"
        logger.debug("BallPerceiver 已重置（新代次=%d）", self._generation)

    def start_sensor(self) -> None:
        """启动底层传感器。"""
        self._sensor.start()

    def stop_sensor(self) -> None:
        """停止底层传感器（保留已建立的历史后验，不伪造新样本）。"""
        self._sensor.stop()

    def _refresh_latest(self) -> None:
        """把门控最新后验刷新到薄读缓存（只读查询，不推进后验）。"""
        last_observed_at = self._gate.last_observation_time
        if last_observed_at is None:
            return
        snapshot = self._gate.estimate_at(last_observed_at)
        if snapshot is None:
            # warming up（位置-only 首帧）或尚无后验：不缓存任何“当前值”。
            return
        self._latest = (
            np.array(snapshot.position, dtype=np.float64, copy=True),
            np.array(snapshot.velocity, dtype=np.float64, copy=True),
        )
