"""BallObservationGate 观测门控单元测试（显式时刻合同）。

合同要点：
- ``observe()`` 是唯一接纳入口：重复 ``sample_id``、乱序/过期样本、未到观测
  间隔的样本都会被忽略，且不消耗噪声、不二次融合；
- ``estimate_at()`` 是纯读查询：把最后一次接纳的后验只读投影到目标物理时刻，
  不改变后验、不消耗随机数、不推进物理；
- 无 KF 时退化为「最近观测 + 抛物线外推」；有 KF 时由 ``BallEstimator``
  维护持久后验，查询只在目标时刻投影。

原用例基于 ``get_state(step, ...)`` 与私有 ``_is_obs_step``/``last_obs_step``；
迁移后统一改为显式采样时刻与物理时刻驱动，科学断言（观测频率门控、无 KF
抛物线精度、噪声只注入一次、KF 协方差收敛）保留。
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.perception.ball_estimator import BallEstimator
from src.perception.ball_obs_gate import BallObservationGate
from src.perception.types import BallObservation

DT = 0.005
G = 9.80665


def _obs(
    sample_id: tuple[int, int],
    observed_at: float,
    position: np.ndarray,
    velocity: np.ndarray | None = None,
) -> BallObservation:
    """构造一个观测样本；``velocity=None`` 表示仅位置样本。"""
    return BallObservation(
        sample_id=sample_id,
        observed_at=float(observed_at),
        position=np.asarray(position, dtype=float),
        velocity=None if velocity is None else np.asarray(velocity, dtype=float),
        velocity_source="measured" if velocity is not None else "unavailable",
    )


def _rng_snapshot(rng: np.random.Generator) -> dict:
    """深拷贝随机数生成器状态（用于断言噪声是否被消耗）。"""
    return copy.deepcopy(rng.bit_generator.state)


def _assert_rng_unchanged(rng: np.random.Generator, snapshot: dict) -> None:
    """断言随机数生成器状态未被推进。"""
    assert rng.bit_generator.state == snapshot


def _parabolic(
    position: np.ndarray, velocity: np.ndarray, dt_total: float
) -> tuple[np.ndarray, np.ndarray]:
    """按项目重力常数做抛物线投影，作为独立解析期望。"""
    expected_pos = np.asarray(position, dtype=float) + np.asarray(
        velocity, dtype=float
    ) * dt_total
    expected_pos = expected_pos.copy()
    expected_pos[2] += 0.5 * (-G) * dt_total**2
    expected_vel = np.asarray(velocity, dtype=float).copy()
    expected_vel[2] += (-G) * dt_total
    return expected_pos, expected_vel


class TestObsInterval:
    """观测间隔计算（公开属性，原断言保留）。"""

    def test_200hz_interval_1(self) -> None:
        gate = BallObservationGate(200, DT)
        assert gate.obs_interval == 1

    def test_60hz_interval(self) -> None:
        gate = BallObservationGate(60, DT)
        assert gate.obs_interval == round(1.0 / (60 * DT))

    def test_30hz_interval_7(self) -> None:
        gate = BallObservationGate(30, DT)
        assert gate.obs_interval == 7

    def test_10hz_interval_20(self) -> None:
        gate = BallObservationGate(10, DT)
        assert gate.obs_interval == 20


class TestExplicitTimeAcceptance:
    """观测频率门控：按显式物理时刻判定，不再按 step 奇偶。"""

    def test_first_sample_accepted(self) -> None:
        """首个样本无论何时到达都被接纳。"""
        gate = BallObservationGate(30, DT)
        gate.observe(_obs((0, 0), 12.3, np.zeros(3), np.zeros(3)))
        assert gate.last_observation_time == 12.3
        assert gate.last_sample_id == (0, 0)
        assert gate.unavailable_reason is None
        assert gate.estimate_at(12.3) is not None

    def test_sample_before_obs_interval_ignored(self) -> None:
        """距上次接纳不足一个观测周期的样本不改变门控基准。"""
        gate = BallObservationGate(30, DT)
        gate.observe(_obs((0, 0), 0.0, np.zeros(3), np.ones(3)))
        # 1/30 s ≈ 0.0333 s：0.03 s 未到期。
        gate.observe(_obs((0, 1), 0.03, np.full(3, 9.0), np.full(3, 9.0)))
        assert gate.last_sample_id == (0, 0)
        assert gate.last_observation_time == 0.0
        # 到期后（0.035 s）被接纳。
        gate.observe(_obs((0, 2), 0.035, np.full(3, 2.0), np.zeros(3)))
        assert gate.last_sample_id == (0, 2)
        assert gate.last_observation_time == 0.035

    def test_30hz_accepts_on_explicit_time_grid(self) -> None:
        """30Hz + 5ms 物理步：50 步内只在 0,7,...,49 步接纳（共 8 次）。"""
        gate = BallObservationGate(30, DT)
        accepted: list[int] = []
        pos = np.array([0.0, 3.0, 2.0])
        vel = np.array([0.0, -5.0, 3.0])
        for step in range(50):
            t = step * DT
            gate.observe(_obs((0, step), t, pos, vel))
            if gate.last_sample_id == (0, step):
                accepted.append(step)
        assert accepted == [0, 7, 14, 21, 28, 35, 42, 49]
        assert len(accepted) == pytest.approx(50 / gate.obs_interval + 1, abs=1)

    def test_200hz_accepts_every_step(self) -> None:
        """200Hz + 5ms 物理步：每个采样边界都被接纳。"""
        gate = BallObservationGate(200, DT)
        for step in range(20):
            gate.observe(_obs((0, step), step * DT, np.zeros(3), np.zeros(3)))
            assert gate.last_sample_id == (0, step)
            assert gate.last_observation_time == pytest.approx(step * DT)

    def test_estimate_at_rejects_query_before_last_observation(self) -> None:
        """查询时刻早于最后接纳观测 → ValueError（查询不反演后验）。"""
        gate = BallObservationGate(200, DT)
        gate.observe(_obs((0, 0), 0.02, np.zeros(3), np.ones(3)))
        with pytest.raises(ValueError, match="早于最后已接纳观测"):
            gate.estimate_at(0.01)

    def test_estimate_at_before_any_observation_returns_none(self) -> None:
        """从未接纳观测时返回 None，并给出 no_observation 原因。"""
        gate = BallObservationGate(200, DT)
        assert gate.estimate_at(0.0) is None
        assert gate.unavailable_reason == "no_observation"
        assert gate.last_observation_time is None
        assert gate.last_sample_id is None


class TestPositionOnlyWarmup:
    """位置-only 样本：首帧 warming up，第二帧用实测间隔做差分。"""

    def test_first_position_sample_is_warming_up(self) -> None:
        """首帧位置-only 样本：进入 warming up，估计不可用但历史保留。"""
        gate = BallObservationGate(200, DT)
        pos = np.array([1.0, 2.0, 3.0])
        gate.observe(_obs((0, 0), 0.0, pos))
        assert gate.estimate_at(0.0) is None
        assert gate.unavailable_reason == "velocity_warming_up"
        # 历史保留：样本身份/时刻仍记录，作为下一帧差分的基准。
        assert gate.last_sample_id == (0, 0)
        assert gate.last_observation_time == 0.0

    def test_warming_up_second_sample_uses_measured_interval(self) -> None:
        """第二帧位置-only 样本用 (t2 - t1) 差分出速度。"""
        gate = BallObservationGate(200, DT)
        p1 = np.array([1.0, 2.0, 3.0])
        p2 = np.array([1.02, 1.97, 3.04])
        dt_obs = 0.007
        gate.observe(_obs((0, 0), 0.0, p1))
        gate.observe(_obs((0, 1), dt_obs, p2))
        estimate = gate.estimate_at(dt_obs)
        assert estimate is not None
        assert estimate.source == "observed"
        assert estimate.observed_at == dt_obs
        np.testing.assert_allclose(estimate.position, p2, atol=1e-12)
        np.testing.assert_allclose(
            estimate.velocity, (p2 - p1) / dt_obs, atol=1e-12
        )
        assert gate.unavailable_reason is None


class TestDifferenceVelocityAndDynamicNoise:
    """差分速度与动态观测噪声：σ_v = σ_p·√2 / Δt_obs（标量/分轴规则）。"""

    def test_second_irregular_sample_uses_measured_interval(self) -> None:
        """第二帧不规则间隔：差分速度使用实测 Δt；查询不改变下次接纳基准。"""
        p1 = np.array([1.0, 2.0, 3.0])
        p2 = np.array([1.01, 1.98, 3.03])
        dt_obs = 0.007

        # 中途查询（warming up 期间）不得建立/覆盖差分基准。
        gate = BallObservationGate(200, DT)
        gate.observe(_obs((0, 0), 0.0, p1))
        assert gate.estimate_at(0.0) is None
        assert gate.estimate_at(0.003) is None
        gate.observe(_obs((0, 1), dt_obs, p2))
        estimate = gate.estimate_at(dt_obs)
        assert estimate is not None
        np.testing.assert_allclose(
            estimate.velocity, (p2 - p1) / dt_obs, atol=1e-12
        )

        # 动态 R（标量规则）：与「同一噪声观测 + 解析 R=σ_p√2/Δt」的
        # 等价 KF 轨迹一致；解析 R 由测试侧独立设置，不读生产私有 _R。
        sigma = 0.02
        gate_noisy, raw_rng = self._noisy_position_gate(sigma=sigma, seed=11)
        gate_noisy.observe(_obs((0, 0), 0.0, p1))
        gate_noisy.observe(_obs((0, 1), dt_obs, p2))
        # 首帧是位置-only 的起点，第二帧差分后只做初始化（R 尚未起作用），
        # 再补第三帧让动态 R 真正进入卡尔曼增益。
        t2 = 0.020
        p3 = np.array([1.04, 1.94, 3.09])
        gate_noisy.observe(_obs((0, 2), t2, p3))

        oracle = self._measured_velocity_oracle(
            raw_rng,
            sigma,
            p1,
            [(dt_obs, p1, p2), (t2 - dt_obs, p2, p3)],
        )
        got = gate_noisy.estimate_at(t2)
        expected = oracle.estimate_at(t2)
        assert got is not None and expected is not None
        # 速度轴对 R 敏感，是动态 R 规则的主要判据。
        np.testing.assert_allclose(got.velocity, expected.velocity, atol=1e-12)
        np.testing.assert_allclose(got.position, expected.position, atol=1e-12)

    def test_second_irregular_sample_per_axis_dynamic_noise(self) -> None:
        """分轴规则：σ_v,i = pos_std_xyz[i]·√2 / Δt_obs。"""
        xyz = (0.01, 0.02, 0.03)
        p1 = np.array([1.0, 2.0, 3.0])
        p2 = np.array([1.02, 1.97, 3.04])
        p3 = np.array([1.05, 1.93, 3.10])
        t1, t2 = 0.007, 0.020

        gate, raw_rng = self._noisy_axis_gate(xyz=xyz, seed=12)
        gate.observe(_obs((0, 0), 0.0, p1))
        gate.observe(_obs((0, 1), t1, p2))
        gate.observe(_obs((0, 2), t2, p3))

        oracle = self._measured_velocity_oracle_axis(
            raw_rng,
            xyz,
            p1,
            [(t1, p1, p2), (t2 - t1, p2, p3)],
        )
        got = gate.estimate_at(t2)
        expected = oracle.estimate_at(t2)
        assert got is not None and expected is not None
        np.testing.assert_allclose(got.velocity, expected.velocity, atol=1e-12)

    @staticmethod
    def _noisy_position_gate(
        sigma: float, seed: int
    ) -> tuple[BallObservationGate, np.random.Generator]:
        """构造标量噪声门控；返回门控与「重放噪声序列」用随机源。"""
        kf = BallEstimator(dt=DT, pos_noise_std=sigma)
        gate = BallObservationGate(
            200, DT, noise_pos=sigma, kf=kf, rng=np.random.default_rng(seed)
        )
        return gate, np.random.default_rng(seed)

    @staticmethod
    def _noisy_axis_gate(
        xyz: tuple[float, float, float], seed: int
    ) -> tuple[BallObservationGate, np.random.Generator]:
        """构造分轴噪声门控；返回门控与「重放噪声序列」用随机源。"""
        gate = BallObservationGate(
            200,
            DT,
            pos_std_xyz=xyz,
            kf=BallEstimator(dt=DT),
            rng=np.random.default_rng(seed),
        )
        return gate, np.random.default_rng(seed)

    @staticmethod
    def _measured_velocity_oracle(
        raw_rng: np.random.Generator,
        sigma: float,
        start_pos: np.ndarray,
        segments: list[tuple[float, np.ndarray, np.ndarray]],
    ) -> BallObservationGate:
        """用解析 R 的等价 KF 复现同一噪声观测，作为独立动态 R 期望。

        生产门控在「差分速度」路径上把观测噪声协方差动态设为
        ``vel = σ_p·√2 / Δt_obs``；这里用同一噪声序列重放，但由测试侧
        显式设置解析 R，因此若生产公式写错（少 √2 或用成 σ/Δt），
        filtered 速度会明显偏移而被判失败。

        Args:
            raw_rng: 与生产门控同种子、尚未消耗的随机源，用于重放位置噪声。
            sigma: 位置噪声标量标准差 σ_p。
            start_pos: 首帧位置-only 样本的位置（建立差分基准）。
            segments: 依次为 (Δt_obs, p_prev, p_cur) 的三元组。

        Returns:
            BallObservationGate: 用解析 R 维护的后验，可只读查询。
        """
        from src.utils.noise import add_observation_noise

        kf = BallEstimator(dt=DT, pos_noise_std=sigma)
        gate = BallObservationGate(200, DT, kf=kf)
        gate.observe(_obs((0, 0), 0.0, start_pos))
        observed_at = 0.0
        for sample_id, (dt_obs, p_prev, p_cur) in enumerate(segments, start=1):
            observed_at += dt_obs
            velocity = (p_cur - p_prev) / dt_obs
            noisy_pos, _ = add_observation_noise(
                p_cur, velocity, raw_rng, pos_std=sigma
            )
            kf.update_noise_params(vel_noise_std=sigma * np.sqrt(2.0) / dt_obs)
            gate.observe(_obs((0, sample_id), observed_at, noisy_pos, velocity))
        return gate

    @staticmethod
    def _measured_velocity_oracle_axis(
        raw_rng: np.random.Generator,
        xyz: tuple[float, float, float],
        start_pos: np.ndarray,
        segments: list[tuple[float, np.ndarray, np.ndarray]],
    ) -> BallObservationGate:
        """分轴版：解析 R 为 ``vel_xyz = pos_std_xyz·√2 / Δt_obs``。"""
        from src.utils.noise import add_observation_noise

        kf = BallEstimator(dt=DT)
        gate = BallObservationGate(200, DT, kf=kf)
        gate.observe(_obs((0, 0), 0.0, start_pos))
        observed_at = 0.0
        for sample_id, (dt_obs, p_prev, p_cur) in enumerate(segments, start=1):
            observed_at += dt_obs
            velocity = (p_cur - p_prev) / dt_obs
            noisy_pos, _ = add_observation_noise(
                p_cur, velocity, raw_rng, pos_std_xyz=xyz
            )
            vel_xyz = tuple(float(s * np.sqrt(2.0) / dt_obs) for s in xyz)
            kf.update_noise_params(vel_noise_xyz=vel_xyz)
            gate.observe(_obs((0, sample_id), observed_at, noisy_pos, velocity))
        return gate


class TestDuplicateAndOrdering:
    """重复 / 乱序 / 未到间隔的样本：不消耗噪声、不覆盖差分基准。"""

    def test_duplicate_sample_does_not_consume_noise_or_refilter(self) -> None:
        """同 sample_id 重复 observe：随机数、后验、差分基准都不变。"""
        rng = np.random.default_rng(7)
        kf = BallEstimator(dt=DT, pos_noise_std=0.05, vel_noise_std=0.5)
        gate = BallObservationGate(
            200, DT, noise_pos=0.05, noise_vel=0.5, kf=kf, rng=rng
        )
        pos0 = np.array([1.0, 2.0, 3.0])
        vel0 = np.array([0.0, -5.0, 2.0])
        gate.observe(_obs((0, 0), 0.0, pos0, vel0))
        assert kf.initialized

        rng_before = _rng_snapshot(rng)
        filtered_before = gate.estimate_at(0.0)
        assert filtered_before is not None
        pos_after_before, vel_after_before = kf.state

        # 同样本身份但内容不同：必须被当作重复样本忽略。
        gate.observe(_obs((0, 0), 0.0, pos0 + 10.0, vel0 + 10.0))
        gate.observe(_obs((0, 0), 0.005, pos0 + 10.0, vel0 + 10.0))

        _assert_rng_unchanged(rng, rng_before)
        filtered_after = gate.estimate_at(0.0)
        pos_after, vel_after = kf.state
        np.testing.assert_array_equal(pos_after, pos_after_before)
        np.testing.assert_array_equal(vel_after, vel_after_before)
        assert filtered_after is not None
        np.testing.assert_array_equal(filtered_after.position, filtered_before.position)
        np.testing.assert_array_equal(filtered_after.velocity, filtered_before.velocity)
        assert gate.last_sample_id == (0, 0)
        assert gate.last_observation_time == 0.0

    def test_out_of_order_sample_keeps_posterior(self) -> None:
        """观测时刻早于等于最后接纳时刻 → 拒绝并标记 out_of_order。"""
        gate = BallObservationGate(200, DT)
        pos0 = np.array([1.0, 2.0, 3.0])
        vel0 = np.zeros(3)
        gate.observe(_obs((0, 5), 0.02, pos0, vel0))
        gate.observe(_obs((0, 6), 0.01, pos0 + 1.0, vel0 + 1.0))
        assert gate.unavailable_reason == "out_of_order_observation"
        assert gate.last_sample_id == (0, 5)
        assert gate.last_observation_time == 0.02
        filtered = gate.estimate_at(0.02)
        assert filtered is not None
        np.testing.assert_array_equal(filtered.position, pos0)
        np.testing.assert_array_equal(filtered.velocity, vel0)

    def test_duplicate_and_out_of_order_samples_preserve_difference_baseline(
        self,
    ) -> None:
        """重复/乱序样本不覆盖差分基准，后续新样本按正确基准差分。"""
        gate = BallObservationGate(200, DT)
        p0 = np.array([0.0, 0.0, 0.0])
        gate.observe(_obs((0, 0), 0.0, p0))  # 首帧 warming up，建立差分基准

        # 同 id 重复样本（内容被篡改）与乱序样本都不得覆盖基准。
        gate.observe(_obs((0, 0), 0.0, np.array([99.0, 0.0, 0.0])))
        gate.observe(_obs((0, 9), -0.01, np.array([-99.0, 0.0, 0.0])))

        t1 = 0.02
        p1 = np.array([2.0, 0.0, 0.0])
        gate.observe(_obs((0, 1), t1, p1))
        estimate = gate.estimate_at(t1)
        assert estimate is not None
        # 若基准被篡改为 (99,0,0) 或 (-99,0,0)，速度会严重偏离 100。
        np.testing.assert_allclose(estimate.velocity, (p1 - p0) / t1, atol=1e-12)
        np.testing.assert_allclose(estimate.position, p1, atol=1e-12)
        assert gate.unavailable_reason is None

    def test_not_due_sample_does_not_consume_noise(self) -> None:
        """未到观测间隔的新样本：不消耗噪声、不改变后验与基准。"""
        rng = np.random.default_rng(3)
        gate = BallObservationGate(30, DT, noise_pos=0.1, noise_vel=1.0, rng=rng)
        gate.observe(_obs((0, 0), 0.0, np.zeros(3), np.ones(3)))
        rng_before = _rng_snapshot(rng)
        filtered_before = gate.estimate_at(0.0)
        gate.observe(_obs((0, 1), 0.01, np.full(3, 5.0), np.full(3, 5.0)))
        _assert_rng_unchanged(rng, rng_before)
        assert gate.last_observation_time == 0.0
        filtered_after = gate.estimate_at(0.0)
        assert filtered_before is not None and filtered_after is not None
        np.testing.assert_array_equal(filtered_after.position, filtered_before.position)


class TestPureQuery:
    """estimate_at 只读投影：跳读/重复查询不改变后验与下次接纳基准。"""

    def test_skipped_queries_use_target_time(self) -> None:
        """跳过中间时刻直接查询目标时刻，与逐步查询一致且等于解析投影。"""
        p0 = np.array([1.0, 2.0, 3.0])
        v0 = np.array([0.5, -5.0, 2.0])
        gate = BallObservationGate(200, DT)
        gate.observe(_obs((0, 0), 0.0, p0, v0))

        # 逐步查询 5ms/10ms/15ms，记录每个目标时刻结果。
        stepwise = [gate.estimate_at(0.005), gate.estimate_at(0.010)]
        direct = gate.estimate_at(0.015)
        assert direct is not None
        assert direct.source == "extrapolated"
        expected_pos, expected_vel = _parabolic(p0, v0, 0.015)
        np.testing.assert_allclose(direct.position, expected_pos, atol=1e-12)
        np.testing.assert_allclose(direct.velocity, expected_vel, atol=1e-12)
        for estimate in stepwise:
            assert estimate is not None
        # 查询不改变后验与下次接纳基准：最后接纳时刻/身份保持。
        assert gate.last_observation_time == 0.0
        assert gate.last_sample_id == (0, 0)
        # 下一个到期样本的差分仍以 (0,0) 为基准（此处用位置-only 验证）。
        p1 = np.array([1.1, 1.9, 3.1])
        gate.observe(_obs((0, 1), 0.02, p1))
        after = gate.estimate_at(0.02)
        assert after is not None
        np.testing.assert_allclose(after.velocity, (p1 - p0) / 0.02, atol=1e-12)

    def test_running_without_new_sample_allows_tagged_projection(self) -> None:
        """无新样本时可只读投影：filtered 在观测时刻、extrapolated 在后续时刻。"""
        kf = BallEstimator(dt=DT, pos_noise_std=0.03, vel_noise_std=0.3)
        gate = BallObservationGate(200, DT, kf=kf)
        pos0 = np.array([1.0, 2.0, 3.0])
        vel0 = np.array([0.0, -5.0, 2.0])
        gate.observe(_obs((0, 0), 0.02, pos0, vel0))

        filtered = gate.estimate_at(0.02)
        assert filtered is not None
        assert filtered.source == "filtered"
        np.testing.assert_allclose(filtered.position, pos0, atol=1e-12)
        np.testing.assert_allclose(filtered.velocity, vel0, atol=1e-12)

        # 只读外推：以 filtered 后验为初值做解析抛物线投影。
        state_pos, state_vel = kf.state
        projected = gate.estimate_at(0.035)
        assert projected is not None
        assert projected.source == "extrapolated"
        expected_pos, expected_vel = _parabolic(state_pos, state_vel, 0.015)
        np.testing.assert_allclose(projected.position, expected_pos, atol=1e-12)
        np.testing.assert_allclose(projected.velocity, expected_vel, atol=1e-12)

        # 查询不推进后验：KF 状态与协方差不变。
        pos_after, vel_after = kf.state
        np.testing.assert_array_equal(pos_after, state_pos)
        np.testing.assert_array_equal(vel_after, state_vel)
        assert gate.last_observation_time == 0.02

        # 未到期新样本被忽略，投影仍以已接纳样本为基准。
        gate.observe(_obs((0, 1), 0.001, pos0 + 1.0, vel0 + 1.0))
        assert gate.last_observation_time == 0.02
        again = gate.estimate_at(0.035)
        assert again is not None
        np.testing.assert_array_equal(again.position, projected.position)

        # 到期样本被接纳后，来源恢复 filtered。
        gate.observe(_obs((0, 1), 0.025, pos0 + 0.01, vel0))
        updated = gate.estimate_at(0.025)
        assert updated is not None
        assert updated.source == "filtered"
        assert updated.sample_id == (0, 1)

    def test_query_does_not_consume_noise_or_move_posterior(self) -> None:
        """重复查询在随机数、KF 状态、协方差上完全只读。"""
        rng = np.random.default_rng(5)
        kf = BallEstimator(dt=DT, pos_noise_std=0.03, vel_noise_std=0.3)
        gate = BallObservationGate(
            200, DT, noise_pos=0.03, noise_vel=0.3, kf=kf, rng=rng
        )
        gate.observe(_obs((0, 0), 0.0, np.array([1.0, 2.0, 3.0]), np.zeros(3)))
        rng_before = _rng_snapshot(rng)
        pos_before, vel_before = kf.state
        covariance_before = kf.covariance

        first = gate.estimate_at(0.01)
        second = gate.estimate_at(0.01)
        assert first is not None and second is not None
        np.testing.assert_array_equal(first.position, second.position)
        np.testing.assert_array_equal(first.velocity, second.velocity)

        _assert_rng_unchanged(rng, rng_before)
        pos_after, vel_after = kf.state
        np.testing.assert_array_equal(pos_after, pos_before)
        np.testing.assert_array_equal(vel_after, vel_before)
        np.testing.assert_array_equal(kf.covariance, covariance_before)


class TestReset:
    """reset：清空门控与滤波器，下个代次的 step=0 样本重新被接纳。"""

    def test_reset_generation_accepts_new_step_zero(self) -> None:
        """reset 后 (代次+1, step=0) 新样本被接纳，旧样本 id 不再被当重复。"""
        kf = BallEstimator(dt=DT, pos_noise_std=0.05, vel_noise_std=0.5)
        gate = BallObservationGate(
            200, DT, noise_pos=0.05, noise_vel=0.5, kf=kf, rng=np.random.default_rng(0)
        )
        gate.observe(
            _obs((0, 0), 0.0, np.array([1.0, 2.0, 3.0]), np.zeros(3))
        )
        assert gate.last_sample_id == (0, 0)
        assert kf.initialized

        gate.reset()
        assert gate.last_observation_time is None
        assert gate.last_sample_id is None
        assert gate.unavailable_reason == "no_observation"
        assert not kf.initialized
        assert gate.estimate_at(0.0) is None

        gate.observe(
            _obs((1, 0), 0.0, np.array([4.0, 5.0, 6.0]), np.zeros(3))
        )
        assert gate.last_sample_id == (1, 0)
        assert gate.last_observation_time == 0.0
        estimate = gate.estimate_at(0.0)
        assert estimate is not None
        assert estimate.source == "filtered"

    def test_reset_clears_gate_state_and_filter(self) -> None:
        """reset 清除门控基准（含差分基准）与 KF 后验。"""
        gate = BallObservationGate(30, DT)
        gate.observe(_obs((0, 0), 0.0, np.zeros(3)))
        assert gate.last_observation_time == 0.0
        gate.reset()
        assert gate.last_observation_time is None
        assert gate.last_sample_id is None
        # 差分基准也被清空：reset 后首帧位置样本重新 warming up。
        gate.observe(_obs((1, 0), 0.0, np.zeros(3)))
        assert gate.unavailable_reason == "velocity_warming_up"
        assert gate.estimate_at(0.0) is None

    def test_reset_allows_same_observed_time_again(self) -> None:
        """reset 后同一观测时刻可以再次被接纳（时间基准已清空）。"""
        gate = BallObservationGate(200, DT)
        gate.observe(_obs((0, 0), 5.0, np.zeros(3), np.ones(3)))
        gate.reset()
        gate.observe(_obs((1, 0), 5.0, np.ones(3), np.zeros(3)))
        assert gate.last_observation_time == 5.0
        assert gate.last_sample_id == (1, 0)


class TestNoKfProjection:
    """无噪声无 KF：观测时刻返回观测值，后续时刻返回抛物线预测（原断言）。"""

    def test_observed_sample_returns_true_value(self) -> None:
        gate = BallObservationGate(30, DT)
        pos = np.array([1.0, 2.0, 3.0])
        vel = np.array([0.1, -5.0, 2.0])
        gate.observe(_obs((0, 0), 0.0, pos, vel))
        estimate = gate.estimate_at(0.0)
        assert estimate is not None
        assert estimate.source == "observed"
        np.testing.assert_allclose(estimate.position, pos, atol=1e-10)
        np.testing.assert_allclose(estimate.velocity, vel, atol=1e-10)

    def test_non_observed_query_parabolic(self) -> None:
        gate = BallObservationGate(30, DT)
        p0 = np.array([0.0, 3.0, 2.0])
        v0 = np.array([0.0, -5.0, 3.0])
        gate.observe(_obs((0, 0), 0.0, p0, v0))

        elapsed = 5
        estimate = gate.estimate_at(elapsed * DT)
        assert estimate is not None
        expected_pos, expected_vel = _parabolic(p0, v0, elapsed * DT)
        np.testing.assert_allclose(estimate.position, expected_pos, atol=1e-10)
        np.testing.assert_allclose(estimate.velocity, expected_vel, atol=1e-10)

    def test_200hz_queries_return_observed_value(self) -> None:
        gate = BallObservationGate(200, DT)
        pos = np.array([1.0, 2.0, 3.0])
        vel = np.array([0.0, -4.0, 1.0])
        for step in range(20):
            gate.observe(_obs((0, step), step * DT, pos, vel))
            estimate = gate.estimate_at(step * DT)
            assert estimate is not None
            assert estimate.source == "observed"
            np.testing.assert_allclose(estimate.position, pos, atol=1e-10)
            np.testing.assert_allclose(estimate.velocity, vel, atol=1e-10)


class TestNoiseInjection:
    """噪声注入：只在被接纳的样本上加一次噪声，查询不再加噪。"""

    def test_accepted_sample_has_noise(self) -> None:
        rng = np.random.default_rng(42)
        gate = BallObservationGate(30, DT, noise_pos=0.1, noise_vel=1.0, rng=rng)
        pos = np.array([1.0, 2.0, 3.0])
        vel = np.array([0.0, -5.0, 2.0])
        gate.observe(_obs((0, 0), 0.0, pos, vel))
        estimate = gate.estimate_at(0.0)
        assert estimate is not None
        assert not np.allclose(estimate.position, pos, atol=1e-6)
        assert not np.allclose(estimate.velocity, vel, atol=1e-6)

    def test_projection_after_observation_adds_no_extra_noise(self) -> None:
        rng = np.random.default_rng(42)
        gate = BallObservationGate(30, DT, noise_pos=0.1, noise_vel=1.0, rng=rng)
        p0 = np.array([1.0, 2.0, 3.0])
        v0 = np.array([0.0, -5.0, 2.0])
        gate.observe(_obs((0, 0), 0.0, p0, v0))
        observed = gate.estimate_at(0.0)
        assert observed is not None
        rng_before = _rng_snapshot(rng)
        # 只读投影以带噪观测为初值做抛物线外推，不重新采样噪声。
        projected = gate.estimate_at(3 * DT)
        assert projected is not None
        expected_pos, expected_vel = _parabolic(
            observed.position, observed.velocity, 3 * DT
        )
        np.testing.assert_allclose(projected.position, expected_pos, atol=1e-10)
        np.testing.assert_allclose(projected.velocity, expected_vel, atol=1e-10)
        _assert_rng_unchanged(rng, rng_before)

    def test_per_axis_noise_respects_axis_std(self) -> None:
        """分轴噪声：std=0 的轴保持真值，仅非零轴被扰动。"""
        rng = np.random.default_rng(42)
        gate = BallObservationGate(
            30,
            DT,
            pos_std_xyz=(0.0, 0.05, 0.0),
            vel_std_xyz=(0.0, 0.5, 0.0),
            rng=rng,
        )
        pos = np.array([1.0, 2.0, 3.0])
        vel = np.array([0.5, -5.0, 2.0])
        gate.observe(_obs((0, 0), 0.0, pos, vel))
        estimate = gate.estimate_at(0.0)
        assert estimate is not None
        # x/z 轴 std=0：噪声严格为零。
        assert estimate.position[0] == pos[0]
        assert estimate.position[2] == pos[2]
        assert estimate.velocity[0] == vel[0]
        assert estimate.velocity[2] == vel[2]
        # y 轴被扰动。
        assert not np.isclose(estimate.position[1], pos[1], atol=1e-6)
        assert not np.isclose(estimate.velocity[1], vel[1], atol=1e-6)


class TestWithKF:
    """KF 模式：接纳时融合一次，查询只在目标时刻投影（原断言迁移）。"""

    def test_kf_update_on_accepted_sample(self) -> None:
        kf = BallEstimator(DT, pos_noise_std=0.02, vel_noise_std=0.2)
        gate = BallObservationGate(
            30, DT, noise_pos=0.02, noise_vel=0.2, kf=kf,
            rng=np.random.default_rng(0),
        )
        gate.observe(
            _obs((0, 0), 0.0, np.array([1.0, 2.0, 3.0]),
                 np.array([0.0, -5.0, 2.0]))
        )
        assert kf.initialized
        estimate = gate.estimate_at(0.0)
        assert estimate is not None
        assert estimate.source == "filtered"

    def test_kf_query_is_pure_projection(self) -> None:
        """非观测时刻查询返回 extrapolated，且不改写 KF 后验/协方差。"""
        kf = BallEstimator(DT, pos_noise_std=0.05, vel_noise_std=0.5)
        gate = BallObservationGate(30, DT, kf=kf)
        gate.observe(
            _obs((0, 0), 0.0, np.array([1.0, 2.0, 3.0]),
                 np.array([0.0, -5.0, 2.0]))
        )
        P_after_obs = kf.covariance
        estimate = gate.estimate_at(3 * DT)
        assert estimate is not None
        assert estimate.source == "extrapolated"
        np.testing.assert_array_equal(kf.covariance, P_after_obs)
        assert np.trace(kf.covariance) > 0.0
        # 外推结果以当前后验为初值的解析投影表达。
        state_pos, state_vel = kf.state
        expected_pos, expected_vel = _parabolic(state_pos, state_vel, 3 * DT)
        np.testing.assert_allclose(estimate.position, expected_pos, atol=1e-12)
        np.testing.assert_allclose(estimate.velocity, expected_vel, atol=1e-12)

    def test_kf_covariance_converges_with_repeated_observation(self) -> None:
        """持续接纳观测时协方差单调收缩并收敛（原「协方差传播」断言迁移）。"""
        kf = BallEstimator(DT, pos_noise_std=0.05, vel_noise_std=0.5)
        gate = BallObservationGate(
            200, DT, noise_pos=0.05, noise_vel=0.5, kf=kf,
            rng=np.random.default_rng(0),
        )
        pos = np.array([1.0, 2.0, 3.0])
        traces: list[float] = []
        for step in range(30):
            gate.observe(_obs((0, step), step * DT, pos, np.zeros(3)))
            traces.append(float(np.trace(kf.covariance)))
        assert traces[0] > 0.0
        assert traces[-1] < traces[0]
        # 后 10 帧的相对变化趋于收敛（不再显著增长）。
        assert traces[-1] <= traces[-10] * 1.01


class TestParabolicAccuracy:
    """抛物线预测精度（原断言保留）。"""

    def test_freefall_accuracy(self) -> None:
        gate = BallObservationGate(30, DT)
        p0 = np.array([0.0, 3.0, 2.0])
        v0 = np.array([0.0, -5.0, 0.0])
        gate.observe(_obs((0, 0), 0.0, p0, v0))

        for elapsed in (1, 3, 6):
            estimate = gate.estimate_at(elapsed * DT)
            assert estimate is not None
            dt_total = elapsed * DT
            expected_z = p0[2] + v0[2] * dt_total + 0.5 * (-G) * dt_total**2
            expected_vz = v0[2] + (-G) * dt_total
            assert abs(estimate.position[2] - expected_z) < 1e-10
            assert abs(estimate.velocity[2] - expected_vz) < 1e-10

    def test_horizontal_motion(self) -> None:
        gate = BallObservationGate(30, DT)
        p0 = np.array([0.0, 3.0, 2.0])
        v0 = np.array([1.0, -5.0, 3.0])
        gate.observe(_obs((0, 0), 0.0, p0, v0))

        elapsed = 4
        estimate = gate.estimate_at(elapsed * DT)
        assert estimate is not None
        dt_total = elapsed * DT
        assert abs(estimate.position[0] - (p0[0] + v0[0] * dt_total)) < 1e-10
        assert abs(estimate.position[1] - (p0[1] + v0[1] * dt_total)) < 1e-10


class TestContinuousSequence:
    """连续序列：模拟完整 MPC 循环（原 30Hz 序列断言迁移）。"""

    def test_30hz_gate_sequence(self) -> None:
        gate = BallObservationGate(30, DT)
        p0 = np.array([0.0, 3.0, 2.0])
        v0 = np.array([0.0, -5.0, 3.0])
        grav = np.array([0.0, 0.0, -G])

        obs_count = 0
        for step in range(50):
            t = step * DT
            true_pos = p0 + v0 * t + 0.5 * grav * t**2
            true_vel = v0 + grav * t
            gate.observe(_obs((0, step), t, true_pos, true_vel))
            estimate = gate.estimate_at(t)
            assert estimate is not None
            np.testing.assert_allclose(estimate.position, true_pos, atol=1e-10)
            if gate.last_sample_id == (0, step):
                obs_count += 1
                assert estimate.source == "observed"
                assert estimate.observed_at == pytest.approx(t)
        assert obs_count == pytest.approx(50 / gate.obs_interval + 1, abs=1)


class TestGenerationBoundary:
    """R1-07：reset 是唯一代次边界，旧代样本在去重边界被拒且不耗噪声。"""

    def test_reset_rejects_old_generation(self) -> None:
        """reset 换代后旧代样本不得覆盖新代最近观测/差分基准/KF 后验。"""
        # 无 KF 复现：旧代样本若被接纳，会把最近观测污染成 99 并前移时间基准。
        plain = BallObservationGate(200, DT)
        plain.observe(_obs((0, 0), 0.0, np.array([1.0, 2.0, 3.0]), np.zeros(3)))
        plain.reset()
        plain.observe(
            _obs((1, 0), 0.0, np.array([4.0, 5.0, 6.0]), np.array([0.0, -1.0, 0.0]))
        )
        assert plain.last_sample_id == (1, 0)
        assert plain.estimate_at(0.0) is not None

        plain.observe(_obs((0, 99), 0.1, np.full(3, 99.0), np.full(3, 99.0)))
        assert plain.unavailable_reason == "stale_generation_observation"
        assert plain.last_sample_id == (1, 0)
        assert plain.last_observation_time == 0.0
        estimate = plain.estimate_at(0.0)
        assert estimate is not None
        np.testing.assert_array_equal(estimate.position, [4.0, 5.0, 6.0])

        # 有 KF + 噪声：重复旧代样本不消耗噪声、不改后验；新代下一帧正常接纳。
        rng = np.random.default_rng(4)
        kf = BallEstimator(dt=DT, pos_noise_std=0.01, vel_noise_std=0.1)
        gate = BallObservationGate(
            200, DT, noise_pos=0.01, noise_vel=0.1, kf=kf, rng=rng
        )
        gate.observe(_obs((0, 0), 0.0, np.array([1.0, 2.0, 3.0]), np.zeros(3)))
        gate.reset()
        gate.observe(
            _obs((1, 0), 0.0, np.array([4.0, 5.0, 6.0]), np.array([0.0, -1.0, 0.0]))
        )
        assert gate.last_sample_id == (1, 0)
        rng_before = _rng_snapshot(rng)
        state_before = kf.state
        estimate_before = gate.estimate_at(0.0)

        for sample_id, observed_at in (
            ((0, 99), 0.1),
            ((0, 99), 0.1),
            ((0, 100), 0.2),
        ):
            gate.observe(
                _obs(sample_id, observed_at, np.full(3, 99.0), np.full(3, 99.0))
            )

        _assert_rng_unchanged(rng, rng_before)
        pos_after, vel_after = kf.state
        np.testing.assert_array_equal(pos_after, state_before[0])
        np.testing.assert_array_equal(vel_after, state_before[1])
        assert gate.last_sample_id == (1, 0)
        assert gate.last_observation_time == 0.0
        estimate_after = gate.estimate_at(0.0)
        assert estimate_before is not None and estimate_after is not None
        np.testing.assert_array_equal(
            estimate_after.position, estimate_before.position
        )
        assert not np.allclose(estimate_after.position, 99.0)

        # 新代下一个到期样本（200Hz：0.005 格点）正常接纳并清掉诊断原因。
        gate.observe(
            _obs((1, 1), 0.005, np.array([4.0, 4.99, 6.0]), np.array([0.0, -1.0, 0.0]))
        )
        assert gate.last_sample_id == (1, 1)
        assert gate.last_observation_time == pytest.approx(0.005, abs=1e-12)
        assert gate.unavailable_reason is None


class TestReferencePeriodScheduling:
    """R1-08：沿参考格点截止调度，恢复原 obs_interval 配置的周期门控时刻。"""

    def test_legacy_reference_period_sampling(self) -> None:
        """60Hz + 5ms 物理步：恢复原 5ms 门控时刻 0/3/6/9/12。"""
        gate = BallObservationGate(60, DT)
        accepted: list[int] = []
        for step in range(13):
            t = step * DT
            position = np.array([1.0, 2.0, 3.0]) + np.array([1.0, -2.0, 0.5]) * t
            gate.observe(_obs((0, step), t, position))
            if gate.last_sample_id == (0, step):
                accepted.append(step)
                assert gate.last_observation_time == pytest.approx(t, abs=1e-12)
            else:
                # 未到期样本不推进门控基准：最近一次接纳的仍是最新 accepted 项。
                assert accepted, "首个样本必须被接纳"
                assert gate.last_sample_id == (0, accepted[-1])
        assert accepted == [0, 3, 6, 9, 12]
        assert gate.obs_interval * DT == pytest.approx(0.015, abs=1e-12)
        assert gate.last_observation_time == pytest.approx(0.060, abs=1e-12)

    def test_non_integer_ratio_uses_deadlines(self) -> None:
        """100Hz + 5ms 步（period=0.010）：按既定截止格点的首次到达接纳。"""
        gate = BallObservationGate(100, DT)
        assert gate.obs_interval == 2
        arrivals = [0.0, 0.007, 0.014, 0.021, 0.028, 0.035, 0.042]
        accepted: list[float] = []
        for index, t in enumerate(arrivals):
            position = np.array([1.0, 2.0, 3.0]) + np.array([1.0, -2.0, 0.5]) * t
            gate.observe(_obs((0, index), t, position))
            if gate.last_sample_id == (0, index):
                accepted.append(gate.last_observation_time)
        np.testing.assert_allclose(
            accepted, [0.0, 0.014, 0.021, 0.035, 0.042], atol=1e-12
        )
        # 不是“距上次实际采样满周期”的漂移序列 [0, .014, .028, .042]。
        assert len(accepted) == 5
        assert gate.obs_interval * DT == pytest.approx(0.010, abs=1e-12)
        assert gate.last_observation_time == pytest.approx(0.042, abs=1e-12)

    def test_skipped_deadlines_do_not_replay(self) -> None:
        """跳过的截止不回放：0 → 0.05 接纳，下一截止 0.060；0.055 拒绝，0.060 接纳。"""
        gate = BallObservationGate(100, DT)

        def position(t: float) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0]) + np.array([1.0, -2.0, 0.5]) * t

        gate.observe(_obs((0, 0), 0.0, position(0.0)))
        gate.observe(_obs((0, 1), 0.05, position(0.05)))
        assert gate.last_sample_id == (0, 1)
        assert gate.last_observation_time == pytest.approx(0.05, abs=1e-12)

        # 下一截止推进到严格大于 0.05 的最小参考格点 0.060：0.055 未到期。
        gate.observe(_obs((0, 2), 0.055, position(0.055)))
        assert gate.last_sample_id == (0, 1)
        assert gate.last_observation_time == pytest.approx(0.05, abs=1e-12)

        gate.observe(_obs((0, 3), 0.060, position(0.060)))
        assert gate.last_sample_id == (0, 3)
        assert gate.last_observation_time == pytest.approx(0.060, abs=1e-12)
        # 记录实际接纳时刻：差分速度用 0.05→0.06 的实测 Δt，不用目标截止冒充。
        estimate = gate.estimate_at(0.060)
        assert estimate is not None
        np.testing.assert_allclose(
            estimate.velocity,
            (position(0.060) - position(0.05)) / (0.060 - 0.05),
            atol=1e-9,
        )


class TestMeasuredPositionStdDynamicR:
    """R1-06 接口：测量标准差只推导动态 R，不注入任何人工噪声。"""

    def test_measured_std_dynamic_r_without_injection(self) -> None:
        """σ_p 推导差分速度 R；位置保持原始测量；不规则 Δt 使 R 随之变化。"""
        sigma = 0.01
        dt_obs = 0.02
        p1 = np.array([1.0, 2.0, 3.0])
        p2 = p1 + np.array([0.02, -0.01, 0.015])

        # 无 KF：位置严格等于原始测量（没有被 add_observation_noise 改写），
        # 速度用实测 Δt 差分。
        plain = BallObservationGate(0.0, DT, measured_pos_std=sigma)
        plain.observe(_obs((0, 0), 0.0, p1))
        plain.observe(_obs((0, 1), dt_obs, p2))
        estimate = plain.estimate_at(dt_obs)
        assert estimate is not None
        np.testing.assert_array_equal(estimate.position, p2)
        np.testing.assert_allclose(
            estimate.velocity, (p2 - p1) / dt_obs, atol=1e-12
        )

        # 有 KF（标量）：R 速度对角=(σ_p·√2/Δt)²，R 位置对角=σ_p²，且 rng 未消费。
        rng = np.random.default_rng(0)
        kf = BallEstimator(dt=DT, pos_noise_std=sigma, vel_noise_std=0.1)
        gate = BallObservationGate(0.0, DT, kf=kf, rng=rng, measured_pos_std=sigma)
        rng_before = _rng_snapshot(rng)
        gate.observe(_obs((0, 0), 0.0, p1))
        gate.observe(_obs((0, 1), dt_obs, p2))
        _assert_rng_unchanged(rng, rng_before)
        expected_vel_r = (sigma * np.sqrt(2.0) / dt_obs) ** 2
        np.testing.assert_allclose(np.diag(kf._R)[3:], expected_vel_r, atol=1e-12)
        np.testing.assert_allclose(np.diag(kf._R)[:3], sigma**2, atol=1e-12)

        # 不规则实测间隔：R 随 Δt 变化，而不是固定用配置周期。
        t3 = dt_obs + 0.015
        p3 = p2 + np.array([0.015, -0.012, 0.010])
        gate.observe(_obs((0, 2), t3, p3))
        expected_vel_r3 = (sigma * np.sqrt(2.0) / 0.015) ** 2
        np.testing.assert_allclose(np.diag(kf._R)[3:], expected_vel_r3, atol=1e-12)

        # 分轴版本优先于标量：R 速度对角逐轴 (σ_i√2/Δt)²、位置对角逐轴 σ_i²。
        xyz = (0.01, 0.02, 0.03)
        kf_axis = BallEstimator(dt=DT)
        gate_axis = BallObservationGate(
            0.0,
            DT,
            kf=kf_axis,
            measured_pos_std=0.9,
            measured_pos_std_xyz=xyz,
        )
        gate_axis.observe(_obs((0, 0), 0.0, p1))
        gate_axis.observe(_obs((0, 1), dt_obs, p2))
        axis = np.asarray(xyz)
        np.testing.assert_allclose(
            np.diag(kf_axis._R)[3:],
            (axis * np.sqrt(2.0) / dt_obs) ** 2,
            atol=1e-12,
        )
        np.testing.assert_allclose(np.diag(kf_axis._R)[:3], axis**2, atol=1e-12)


class TestZeroScalarPositionStdVelocityR:
    """R2-05：标量 σp==0 不得把差分速度 R 覆盖为 0；分轴规则保持原语义。"""

    def test_scalar_zero_pos_std_keeps_construction_velocity_r(self) -> None:
        """σp=0、σv=.1：两帧后速度 R 保持 σv²，重复/乱序观测不再改写。"""
        vel_std = 0.1
        dt_obs = 0.02
        p1 = np.array([0.0, 0.0, 1.0])
        p2 = p1 + np.array([0.0, 0.02, 0.0])

        kf = BallEstimator(dt=DT, pos_noise_std=0.0, vel_noise_std=vel_std)
        gate = BallObservationGate(0.0, DT, kf=kf, measured_pos_std=0.0)
        gate.observe(_obs((0, 0), 0.0, p1))
        gate.observe(_obs((0, 1), dt_obs, p2))

        # 位置 R 由测得 σp=0 写入 0（与真实 BallPerceiver 构造一致）。
        np.testing.assert_allclose(np.diag(kf._R)[:3], 0.0, atol=1e-12)
        # 关键：速度 R 必须保持估计器构造时的 vel_noise_std²，而非被差分规则
        # 用 σp=0 覆盖为 0；重复/乱序样本被拒绝后也不得改写它。
        np.testing.assert_allclose(np.diag(kf._R)[3:], vel_std**2, atol=1e-12)

        gate.observe(_obs((0, 1), dt_obs, p2))
        gate.observe(_obs((0, 0), 0.0, p1))
        gate.observe(_obs((0, 2), dt_obs - DT, p1))
        np.testing.assert_allclose(np.diag(kf._R)[3:], vel_std**2, atol=1e-12)
        assert gate.last_observation_time == pytest.approx(dt_obs, abs=1e-12)

    def test_scalar_positive_pos_std_keeps_difference_rule(self) -> None:
        """σp>0：速度 R 仍按 2σp²/Δt² 更新，原标量规则不变。"""
        sigma = 0.02
        dt_obs = 0.01
        p1 = np.array([1.0, -0.5, 2.0])
        p2 = p1 + np.array([0.01, 0.02, -0.01])

        kf = BallEstimator(dt=DT, pos_noise_std=0.0, vel_noise_std=0.1)
        gate = BallObservationGate(0.0, DT, kf=kf, measured_pos_std=sigma)
        gate.observe(_obs((0, 0), 0.0, p1))
        gate.observe(_obs((0, 1), dt_obs, p2))

        np.testing.assert_allclose(np.diag(kf._R)[:3], sigma**2, atol=1e-12)
        np.testing.assert_allclose(
            np.diag(kf._R)[3:], 2.0 * sigma**2 / dt_obs**2, atol=1e-12
        )

    def test_per_axis_rules_keep_zero_axis_behavior(self) -> None:
        """分轴含零仍按逐轴规则整组更新，不因某轴为 0 而跳过整组。"""
        dt_obs = 0.02
        p1 = np.array([0.0, 0.0, 1.0])
        p2 = p1 + np.array([0.0, 0.02, 0.01])

        # measured_pos_std_xyz 优先于标量 measured_pos_std，含零轴也整组更新。
        measured_xyz = (0.0, 0.01, 0.02)
        kf_measured = BallEstimator(dt=DT)
        gate_measured = BallObservationGate(
            0.0,
            DT,
            kf=kf_measured,
            measured_pos_std=0.9,
            measured_pos_std_xyz=measured_xyz,
        )
        gate_measured.observe(_obs((0, 0), 0.0, p1))
        gate_measured.observe(_obs((0, 1), dt_obs, p2))
        measured_axis = np.asarray(measured_xyz)
        np.testing.assert_allclose(
            np.diag(kf_measured._R)[:3], measured_axis**2, atol=1e-12
        )
        np.testing.assert_allclose(
            np.diag(kf_measured._R)[3:],
            (measured_axis * np.sqrt(2.0) / dt_obs) ** 2,
            atol=1e-12,
        )

        # 旧分轴配置 pos_std_xyz 同规则：含零轴时整组按逐轴公式更新。
        legacy_xyz = (0.0, 0.01, 0.02)
        kf_legacy = BallEstimator(dt=DT)
        gate_legacy = BallObservationGate(
            0.0,
            DT,
            kf=kf_legacy,
            pos_std_xyz=legacy_xyz,
            vel_std_xyz=(0.1, 0.1, 0.1),
        )
        gate_legacy.observe(_obs((0, 0), 0.0, p1))
        gate_legacy.observe(_obs((0, 1), dt_obs, p2))
        legacy_axis = np.asarray(legacy_xyz)
        np.testing.assert_allclose(
            np.diag(kf_legacy._R)[3:],
            (legacy_axis * np.sqrt(2.0) / dt_obs) ** 2,
            atol=1e-12,
        )

        # 全非零 measured 分轴规则（参考既有动态 R 用例）保持不变。
        full_xyz = (0.01, 0.02, 0.03)
        kf_full = BallEstimator(dt=DT)
        gate_full = BallObservationGate(
            0.0, DT, kf=kf_full, measured_pos_std_xyz=full_xyz
        )
        gate_full.observe(_obs((0, 0), 0.0, p1))
        gate_full.observe(_obs((0, 1), dt_obs, p2))
        full_axis = np.asarray(full_xyz)
        np.testing.assert_allclose(
            np.diag(kf_full._R)[:3], full_axis**2, atol=1e-12
        )
        np.testing.assert_allclose(
            np.diag(kf_full._R)[3:],
            (full_axis * np.sqrt(2.0) / dt_obs) ** 2,
            atol=1e-12,
        )

    def test_zero_scalar_measured_std_does_not_inject_noise(self) -> None:
        """σp=0 只参与 R 规则：不注入人工噪声、不消费 rng、后验位置不偏移。"""
        rng = np.random.default_rng(0)
        kf = BallEstimator(dt=DT, pos_noise_std=0.02, vel_noise_std=0.1)
        gate = BallObservationGate(
            0.0, DT, kf=kf, rng=rng, measured_pos_std=0.0
        )
        rng_before = _rng_snapshot(rng)
        p1 = np.array([0.0, 0.0, 1.0])
        p2 = p1 + np.array([0.0, 0.02, 0.0])

        gate.observe(_obs((0, 0), 0.0, p1))
        gate.observe(_obs((0, 1), 0.02, p2))

        _assert_rng_unchanged(rng, rng_before)
        # 差分基准记录原始观测，未被人工噪声偏移。
        np.testing.assert_array_equal(gate._baseline_pos, p2)
        estimate = gate.estimate_at(0.02)
        assert estimate is not None
        np.testing.assert_array_equal(estimate.position, p2)
