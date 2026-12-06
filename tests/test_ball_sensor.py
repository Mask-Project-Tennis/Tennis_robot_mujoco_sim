"""球感知模块测试。

测试 BallSensor ABC + SimulatedBallSensor + BallPerceiver（设备采样边界）。

BallPerceiver 的合同：``observe(now=...)`` 是唯一接纳入口（重复/乱序/未知
时钟由感知器与观测门控处理），``estimate_at(state_at)`` 是只读查询，
``get_latest_filtered()`` 只是薄读。时间/坐标映射必须由调用方显式声明：
测试默认传 ``device_time_offset=0.0``（设备时间戳与主机时钟同域）与
``position_frame="world"``（位置为世界系），便于断言数值；未声明映射的
用例专门验证「未知映射不得默认有效」。
"""

import numpy as np
import pytest

from src.real.ball_perceiver import BallPerceiver
from src.real.ball_sensor import BallSensor, SimulatedBallSensor

# ── S1-S3: BallSensor ──


class TestSimulatedBallSensor:
    """SimulatedBallSensor 测试。"""

    def test_push_and_get_latest(self):
        """S1: push 后 get_latest 返回正确位置。"""
        sensor = SimulatedBallSensor()
        sensor.start()

        pos = np.array([0.1, 0.2, 1.5])
        sensor.push(pos, timestamp=1.0)

        got_pos, got_ts = sensor.get_latest()
        np.testing.assert_allclose(got_pos, pos)
        assert got_ts == pytest.approx(1.0)

    def test_is_running_after_start_stop(self):
        """S2: is_running 在 start/stop 后正确切换。"""
        sensor = SimulatedBallSensor()
        assert not sensor.is_running
        sensor.start()
        assert sensor.is_running
        sensor.stop()
        assert not sensor.is_running

    def test_returns_none_when_no_data(self):
        """S3: 无数据或未启动时 get_latest 返回 (None, None)。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        pos, ts = sensor.get_latest()
        assert pos is None
        assert ts is None


class _UnknownTimestampSensor(BallSensor):
    """设备时间戳恒为 None 的传感器替身（测试「时钟未知不猜」）。"""

    def __init__(self, pos: np.ndarray) -> None:
        self._pos = np.asarray(pos, dtype=np.float64)
        self._running = False

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def get_latest(self):
        if not self._running:
            return None, None
        return self._pos.copy(), None

    @property
    def is_running(self) -> bool:
        return self._running


# ── S4-S14: BallPerceiver（设备采样边界合同） ──


class TestBallPerceiver:
    """BallPerceiver 测试：接纳一次样本 + 只读查询。"""

    def test_returns_none_before_first_observe(self):
        """S4: 首次 observe 前无后验、无映射、无薄读缓存。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(sensor, dt=0.005)
        assert perceiver.get_latest_filtered() is None
        assert perceiver.estimate_at(0.0) is None
        assert perceiver.unavailable_reason == "time_mapping_unknown"

    def test_first_position_sample_is_warming_up(self):
        """S5: 首帧位置-only 样本只建立差分基准，不赠送速度/不交付估计。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
        )

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)

        # 位置-only 首帧：无速度可交付，估计与薄读都为 None（warming up）。
        assert perceiver.estimate_at(0.0) is None
        assert perceiver.unavailable_reason == "velocity_warming_up"
        assert perceiver.get_latest_filtered() is None
        # 但设备时刻已进入本回合时域（偏移映射已建立）。
        assert perceiver.last_observation_time == pytest.approx(0.0)

    def test_finite_difference_velocity(self):
        """S6: 零噪声直通模式按真实采样间隔做位置差分。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        # 匀速运动: 0.1s 移动 0.1m → vel = [1.0, 0, 0]
        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([0.1, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.1)

        estimate = perceiver.estimate_at(0.1)
        assert estimate is not None
        np.testing.assert_allclose(estimate.position, [0.1, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(estimate.velocity, [1.0, 0.0, 0.0], atol=1e-9)
        # 查询时刻等于最后接纳观测时刻 → source=filtered，而非外推。
        assert estimate.source == "filtered"
        pos, vel = perceiver.get_latest_filtered()
        np.testing.assert_allclose(pos, [0.1, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(vel, [1.0, 0.0, 0.0], atol=1e-9)

    def test_second_irregular_sample_uses_measured_interval(self):
        """S7: 设备时间戳不规则时差分用实测间隔，而非配置/标称 dt。

        设备间隔 0.15 s，而感知器 dt=0.05 s；若误用标称 dt 会得到 3.0 m/s，
        按真实间隔应为 1.0 m/s。
        """
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.05,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([0.15, 0.0, 1.0]), timestamp=0.15)
        perceiver.observe(now=0.15)

        estimate = perceiver.estimate_at(0.15)
        assert estimate is not None
        np.testing.assert_allclose(estimate.velocity, [1.0, 0.0, 0.0], atol=1e-9)

    def test_duplicate_device_timestamp_does_not_refilter(self):
        """S8: 同一设备时间戳重复到达 = 同一样本，不二次融合、不注入零速度。

        等价迁移自「过时数据短路避免零速度注入」：重复轮询不产生新观测，
        估计与薄读都不被重复载荷覆盖。
        """
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([1.0, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.1)
        accepted_time = perceiver.last_observation_time

        # 同一设备时间戳、不同载荷的重复到达：由样本身份去重，不得覆盖后验。
        sensor.push(np.array([5.0, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.2)

        estimate = perceiver.estimate_at(0.1)
        assert estimate is not None
        np.testing.assert_allclose(estimate.position, [1.0, 0.0, 1.0], atol=1e-9)
        # 速度保持非零（未被零速度注入覆盖）。
        np.testing.assert_allclose(estimate.velocity, [10.0, 0.0, 0.0], atol=1e-9)
        assert perceiver.last_observation_time == pytest.approx(accepted_time)
        pos, vel = perceiver.get_latest_filtered()
        np.testing.assert_allclose(pos, [1.0, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(vel, [10.0, 0.0, 0.0], atol=1e-9)

    def test_duplicate_and_out_of_order_samples_preserve_difference_baseline(self):
        """S9: 重复/倒序样本在被接纳覆盖基准前拒绝，差分基线保持。

        重复样本（同时间戳）与倒序样本（更早时间戳）都不得改写差分基准；
        随后到达的有效新样本必须按最后一个**已接纳**样本求差分。
        """
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        # 建立差分基准：p0@0.0 → p1@0.1，速度 10 m/s。
        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([1.0, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.1)
        assert perceiver.last_observation_time == pytest.approx(0.1)

        # 倒序样本（更早设备时间戳）：在覆盖基准前拒绝，后验/基准不变。
        sensor.push(np.array([3.0, 0.0, 1.0]), timestamp=0.05)
        perceiver.observe(now=0.05)
        assert perceiver.last_observation_time == pytest.approx(0.1)
        assert perceiver.unavailable_reason == "out_of_order_observation"
        np.testing.assert_allclose(
            perceiver.get_latest_filtered()[1], [10.0, 0.0, 0.0], atol=1e-9
        )

        # 下一个有效样本按最后已接纳基准差分：Δpos=0.2/0.1 → 2 m/s。
        sensor.push(np.array([1.2, 0.0, 1.0]), timestamp=0.2)
        perceiver.observe(now=0.2)
        estimate = perceiver.estimate_at(0.2)
        assert estimate is not None
        np.testing.assert_allclose(estimate.position, [1.2, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(estimate.velocity, [2.0, 0.0, 0.0], atol=1e-9)
        assert perceiver.last_observation_time == pytest.approx(0.2)

    def test_running_without_new_sample_allows_tagged_projection(self):
        """S10: 传感器运行但无新样本时，允许带 source 标记的只读投影。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([1.0, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.1)

        # 无新样本，仅推进查询时刻：只读投影必须带 extrapolated 标记。
        estimate = perceiver.estimate_at(0.3)
        assert estimate is not None
        assert estimate.source == "extrapolated"
        assert estimate.sample_id == (0, 2)
        dt = 0.2
        # 匀速 x 方向 + z 方向只受重力（不伪造新的速度观测）。
        assert estimate.position[0] == pytest.approx(1.0 + 10.0 * dt, abs=1e-9)
        assert estimate.position[1] == pytest.approx(0.0, abs=1e-12)
        assert estimate.position[2] == pytest.approx(
            1.0 - 0.5 * 9.80665 * dt * dt, abs=1e-9
        )
        assert estimate.velocity[0] == pytest.approx(10.0, abs=1e-9)
        assert estimate.velocity[2] == pytest.approx(-9.80665 * dt, abs=1e-9)
        # 薄读也被最近一次查询刷新（供 tuple 消费者读取历史后验）。
        np.testing.assert_allclose(
            perceiver.get_latest_filtered()[0], estimate.position, atol=1e-9
        )

    def test_stopped_sensor_has_no_current_estimate_but_keeps_history(self):
        """S11: 传感器停止后无当前估计，但历史后验保留；重启后可继续。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([1.0, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.1)
        history_time = perceiver.last_observation_time
        history_pos, history_vel = perceiver.get_latest_filtered()

        sensor.stop()
        # 停止后不交付“当前估计”（不得把历史缓存当新样本），历史仍可读。
        assert perceiver.estimate_at(0.1) is None
        assert perceiver.unavailable_reason == "sensor_not_running"
        assert perceiver.last_observation_time == pytest.approx(history_time)
        np.testing.assert_allclose(perceiver.get_latest_filtered()[0], history_pos)
        np.testing.assert_allclose(perceiver.get_latest_filtered()[1], history_vel)

        # 重启后先给无数据，再给新样本：映射仍在，新样本按实测间隔差分。
        sensor.start()
        perceiver.observe(now=0.2)
        assert perceiver.unavailable_reason == "no_sensor_sample"
        sensor.push(np.array([1.3, 0.0, 1.0]), timestamp=0.2)
        perceiver.observe(now=0.2)
        estimate = perceiver.estimate_at(0.2)
        assert estimate is not None
        assert estimate.source == "filtered"
        np.testing.assert_allclose(estimate.position, [1.3, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(estimate.velocity, [3.0, 0.0, 0.0], atol=1e-9)

    def test_unknown_device_time_does_not_initialize_mapping(self):
        """S12: 设备时间戳未知时不得默认有效：不建映射、不交付估计。"""
        sensor = _UnknownTimestampSensor(np.array([0.0, 0.0, 1.0]))
        sensor.start()
        perceiver = BallPerceiver(sensor, dt=0.1)

        perceiver.observe(now=0.0)
        assert perceiver.unavailable_reason == "device_time_unavailable"
        assert perceiver.last_observation_time is None
        assert perceiver.get_latest_filtered() is None
        # 映射未知 → 查询返回 None（不猜时间、不反推后验）。
        assert perceiver.estimate_at(0.0) is None
        assert perceiver.unavailable_reason == "time_mapping_unknown"

    def test_reset_clears_history_and_accepts_new_generation(self):
        """S13: reset 清空历史并递增样本身份代次，新样本重新被接纳。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([1.0, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.1)
        before = perceiver.estimate_at(0.1)
        assert before is not None
        assert before.sample_id[0] == 0

        perceiver.reset()
        assert perceiver.get_latest_filtered() is None
        # reset 清空后验与样本历史，但构造期显式映射保持不变；
        # 无后验的查询不返回历史缓存（原因来自门控）。
        assert perceiver.estimate_at(0.1) is None
        assert perceiver.last_observation_time is None
        assert perceiver.last_device_timestamp is None
        assert perceiver.last_received_at is None

        # reset 后同一设备时间戳重新作为新样本被接纳（新代次、新序号）。
        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=0.0)
        perceiver.observe(now=0.0)
        sensor.push(np.array([0.1, 0.0, 1.0]), timestamp=0.1)
        perceiver.observe(now=0.1)
        after = perceiver.estimate_at(0.1)
        assert after is not None
        assert after.sample_id[0] == 1

    def test_estimate_returns_none_when_sensor_not_running(self):
        """S14: 传感器未启动时查询返回 None（不初始化、不猜）。"""
        sensor = SimulatedBallSensor()
        # 故意不调用 start()
        perceiver = BallPerceiver(sensor, dt=0.005)
        perceiver.observe(now=0.0)
        assert perceiver.estimate_at(0.0) is None
        assert perceiver.unavailable_reason == "sensor_not_running"


# ── S15-S19: R1-05/R1-06 显式映射与测量标准差 ──


class TestBallPerceiverExplicitMapping:
    """R1-05/R1-06：时间/坐标映射必须显式声明；动态 R 用配置的测量标准差。

    未知映射时感知器只记录「设备采样 + 主机接收」依据，不得初始化估计链；
    只有显式 ``device_time_offset`` 与 ``position_frame="world"`` 同时给出，
    观测才进入门控。门控差分 R 使用 ``estimator_config`` 的位置标准差
    （标量或分轴），而不是把标准差当作观测噪声注入。
    """

    def test_unknown_time_mapping_does_not_initialize_estimator(self):
        """S15: 未给 device_time_offset 时不得用首帧推断映射或初始化估计器。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        # 只声明坐标系、不声明时间映射：设备 ts=100 不能自行锚定到 now=5。
        perceiver = BallPerceiver(sensor, dt=0.1, position_frame="world")

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=100.0)
        perceiver.observe(now=5.0)
        assert perceiver.unavailable_reason == "time_mapping_unknown"
        # 设备采样与主机接收依据仍被保留（只诊断、不进估计链）。
        assert perceiver.last_device_timestamp == pytest.approx(100.0)
        assert perceiver.last_received_at == pytest.approx(5.0)
        # 不得把观测送入估计器：无后验、无薄读、估计器未初始化。
        assert perceiver._estimator.initialized is False
        assert perceiver.last_observation_time is None
        assert perceiver.get_latest_filtered() is None

        sensor.push(np.array([0.1, 0.0, 1.0]), timestamp=100.02)
        perceiver.observe(now=5.02)
        assert perceiver.last_device_timestamp == pytest.approx(100.02)
        assert perceiver.last_received_at == pytest.approx(5.02)
        assert perceiver.estimate_at(5.02) is None
        assert perceiver.unavailable_reason == "time_mapping_unknown"
        assert perceiver._estimator.initialized is False
        assert perceiver.last_observation_time is None

    def test_unknown_position_frame_blocks_planning(self):
        """S16: 时间映射已知但未声明 position_frame="world" 时位置不可用。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(sensor, dt=0.1, device_time_offset=0.0)

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=100.0)
        perceiver.observe(now=5.0)
        sensor.push(np.array([0.1, 0.0, 1.0]), timestamp=100.02)
        perceiver.observe(now=5.02)

        assert perceiver.unavailable_reason == "position_frame_unknown"
        assert perceiver._estimator.initialized is False
        assert perceiver.last_observation_time is None
        assert perceiver.get_latest_filtered() is None
        # 设备时间可映射，但坐标系未知 → 查询仍不可用（不得默认世界系）。
        assert perceiver.estimate_at(100.02) is None
        assert perceiver.unavailable_reason == "position_frame_unknown"

    def test_explicit_mapping_maps_device_time(self):
        """S17: 显式 offset=0/world 时观测时刻按设备时刻映射。

        设备 ts=100/100.02（接收 5/5.02）：观测时刻必须是设备时刻 100/100.02，
        而不是主机接收时刻；延迟接收不改变采样时刻；不规则设备间隔用实测 Δt。
        """
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.1,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.0, "vel_noise_std": 0.0},
        )

        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=100.0)
        perceiver.observe(now=5.0)
        sensor.push(np.array([0.1, 0.0, 1.0]), timestamp=100.02)
        perceiver.observe(now=5.02)
        assert perceiver.last_observation_time == pytest.approx(100.02)
        assert perceiver.last_received_at == pytest.approx(5.02)

        estimate = perceiver.estimate_at(100.02)
        assert estimate is not None
        assert estimate.observed_at == pytest.approx(100.02)
        assert estimate.state_at == pytest.approx(100.02)
        assert estimate.source == "filtered"
        np.testing.assert_allclose(estimate.position, [0.1, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(estimate.velocity, [5.0, 0.0, 0.0], atol=1e-9)

        # 延迟接收：设备采样 100.04 直到主机 8.0 才被轮询到，采样时刻不变。
        sensor.push(np.array([0.2, 0.0, 1.0]), timestamp=100.04)
        perceiver.observe(now=8.0)
        delayed = perceiver.estimate_at(100.04)
        assert delayed is not None
        assert delayed.observed_at == pytest.approx(100.04)
        assert perceiver.last_received_at == pytest.approx(8.0)

        # 不规则设备间隔：100.04 → 100.11（实测 Δt=0.07，接收间隔 1.0 s）。
        sensor.push(np.array([0.35, 0.0, 1.0]), timestamp=100.11)
        perceiver.observe(now=9.0)
        irregular = perceiver.estimate_at(100.11)
        assert irregular is not None
        np.testing.assert_allclose(
            irregular.velocity, [0.15 / 0.07, 0.0, 0.0], atol=1e-9
        )

    def test_real_difference_update_uses_configured_measurement_std(self):
        """S18: 差分 R 使用 estimator_config 的位置标准差（标量 + 分轴）。

        σp=.01、σv=.1、Δt=.02：两帧后 R 速度对角应为 2σp²/Δt² = .5，
        位置 R 仍为 σp²；标准差只用于推导 R，不得把人工噪声注入测量。
        """
        # 标量规则
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.005,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.01, "vel_noise_std": 0.1},
        )
        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=100.0)
        perceiver.observe(now=5.0)
        sensor.push(np.array([0.0, 0.1, 1.0]), timestamp=100.02)
        perceiver.observe(now=5.02)

        R = np.asarray(perceiver._estimator._R, dtype=np.float64)
        np.testing.assert_allclose(np.diag(R)[:3], [1e-4, 1e-4, 1e-4], rtol=1e-12)
        np.testing.assert_allclose(np.diag(R)[3:], [0.5, 0.5, 0.5], rtol=1e-12)
        # 位置测量保持原值：门控差分基准记录的就是原始观测位置。
        np.testing.assert_allclose(
            perceiver._gate._baseline_pos, [0.0, 0.1, 1.0], atol=0.0
        )

        # 分轴规则：σp=(.01,.02,.03) → Rvv=[.5, 2.0, 4.5]
        sensor_xyz = SimulatedBallSensor()
        sensor_xyz.start()
        perceiver_xyz = BallPerceiver(
            sensor_xyz,
            dt=0.005,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={
                "pos_noise_xyz": (0.01, 0.02, 0.03),
                "vel_noise_xyz": (0.1, 0.1, 0.1),
            },
        )
        sensor_xyz.push(np.array([0.0, 0.0, 1.0]), timestamp=100.0)
        perceiver_xyz.observe(now=5.0)
        sensor_xyz.push(np.array([0.0, 0.1, 1.0]), timestamp=100.02)
        perceiver_xyz.observe(now=5.02)

        R_xyz = np.asarray(perceiver_xyz._estimator._R, dtype=np.float64)
        np.testing.assert_allclose(
            np.diag(R_xyz)[:3], [1e-4, 4e-4, 9e-4], rtol=1e-12
        )
        np.testing.assert_allclose(np.diag(R_xyz)[3:], [0.5, 2.0, 4.5], rtol=1e-12)

    def test_real_difference_update_uses_measured_interval(self):
        """S19: 不规则设备间隔下差分 R 随实测 Δt 变化（不用标称 dt）。"""
        sensor = SimulatedBallSensor()
        sensor.start()
        perceiver = BallPerceiver(
            sensor,
            dt=0.005,
            device_time_offset=0.0,
            position_frame="world",
            estimator_config={"pos_noise_std": 0.01, "vel_noise_std": 0.1},
        )
        sensor.push(np.array([0.0, 0.0, 1.0]), timestamp=200.0)
        perceiver.observe(now=5.0)
        sensor.push(np.array([0.15, 0.0, 1.0]), timestamp=200.15)
        perceiver.observe(now=9.0)

        R = np.asarray(perceiver._estimator._R, dtype=np.float64)
        expected_sigma_v2 = 2.0 * 0.01**2 / 0.15**2
        np.testing.assert_allclose(
            np.diag(R)[3:], [expected_sigma_v2] * 3, rtol=1e-12
        )
        # 实测间隔差分速度 = 0.15/0.15 = 1.0 m/s，而非标称 dt=0.005 的 30 m/s。
        estimate = perceiver.estimate_at(200.15)
        assert estimate is not None
        np.testing.assert_allclose(estimate.velocity, [1.0, 0.0, 0.0], atol=1e-9)
